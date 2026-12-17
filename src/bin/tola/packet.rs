//! Position-bearing packet parsing shared by recovery, indexing and broadcast.
use super::{AnyResult, Header, Profile, groups, index, native, position};
use std::io::{self, Read};
pub(crate) struct Window<R> {
    input: R,
    bytes: Vec<u8>,
    start: usize,
    pub(crate) offset: u64,
}
impl<R: Read> Window<R> {
    pub(crate) fn new(input: R, offset: u64) -> Self {
        Self {
            input,
            bytes: Vec::new(),
            start: 0,
            offset,
        }
    }
    pub(crate) fn view(&mut self, offset: usize, n: usize) -> io::Result<Option<&[u8]>> {
        let first = self.start + offset;
        let end = first + n;
        while self.bytes.len() < end {
            let mut block = [0; 16384];
            match self.input.read(&mut block) {
                Ok(0) => return Ok(None),
                Ok(n) => self.bytes.extend_from_slice(&block[..n]),
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(Some(&self.bytes[first..end]))
    }
    pub(crate) fn consume(&mut self, n: usize) {
        self.start += n;
        self.offset += n as u64;
        if self.start >= 16384 && self.start >= self.bytes.len() / 2 {
            self.bytes.copy_within(self.start.., 0);
            self.bytes.truncate(self.bytes.len() - self.start);
            self.start = 0;
        }
    }
}

pub(crate) struct Packet {
    pub(crate) symbol: u8,
    frames: u32,
    pub(crate) size: usize,
}
pub(crate) struct Layout<'a> {
    h: &'a Header,
    planes: Vec<groups::Plane>,
    pub(crate) bits: u32,
    full: u64,
}
impl<'a> Layout<'a> {
    pub(crate) fn new(h: &'a Header) -> Self {
        Self {
            h,
            planes: groups::Plane::layout(h),
            bits: if h.native && h.profile != Profile::Live {
                2
            } else {
                6
            },
            full: if h.native {
                if h.profile == Profile::Live {
                    6144
                } else {
                    131072
                }
            } else {
                groups::stripe_limit(h) as u64
            },
        }
    }
    pub(crate) fn first(&self, ordinal: u64) -> Option<u64> {
        if self.h.native {
            return ordinal.checked_mul(self.full);
        }
        if ordinal == 0 {
            return Some(0);
        }
        let n = (ordinal - 1).checked_mul(self.full)?;
        if self.h.aligned && ordinal >= 2 {
            Some(n)
        } else {
            n.checked_add(index::first_limit(self.h) as u64)
        }
    }
    pub(crate) fn frames(&self, ordinal: u64, packet: &Packet) -> Option<(u64, u32)> {
        let first = self.first(ordinal)?;
        let limit = if self.h.native {
            self.full as u32
        } else {
            index::limit_at(self.h, first) as u32
        };
        let n = if let Some(total) = self.h.frames {
            let n = total.checked_sub(first)?.min(u64::from(limit)) as u32;
            if !self.h.native && n != packet.frames {
                return None;
            }
            n
        } else {
            packet.frames
        };
        (n != 0 && n <= limit && first.checked_add(u64::from(n)).is_some()).then_some((first, n))
    }
    pub(crate) fn packet(
        &self,
        w: &mut Window<impl Read>,
        at: usize,
        need_start: bool,
    ) -> io::Result<Option<Packet>> {
        self.read_header(w, at, need_start, false)
    }

    // In partial mode size is a lower bound if EOF cuts off a stripe length
    // table. Only the footerless scan uses that mode, never the PCM reader.
    fn read_header(
        &self,
        w: &mut Window<impl Read>,
        at: usize,
        need_start: bool,
        partial: bool,
    ) -> io::Result<Option<Packet>> {
        let h = self.h;
        if h.native {
            let live = h.profile == Profile::Live;
            let width = if live { 10 } else { 8 };
            let Some(head) = w.view(at, if partial { width - 4 } else { width })? else {
                return Ok(None);
            };
            let body = if live { &head[2..] } else { head };
            let tag = if live { body[3] } else { body[3] >> 4 };
            if need_start && tag & (2 << self.bits) == 0 {
                return Ok(None);
            }
            let channels = h.audio.channels as u8;
            let supported = match h.profile {
                Profile::File => adaptive_stereo_predictor::valid_packet_mode(body[0], channels),
                Profile::Archive => archive_predictor::valid_packet_mode(body[0], channels),
                Profile::Live => live_kernel::valid_packet_mode(body[0], channels),
            };
            if !supported {
                return Ok(None);
            }
            let frames = if live {
                let word = u16::from_le_bytes([head[0], head[1]]);
                if word & 0xe000 != 0xa000 {
                    return Ok(None);
                }
                u32::from(word & 0x1fff)
            } else {
                self.full as u32
            };
            let hi = if live { 0 } else { body[3] & 15 };
            let len = u32::from_le_bytes([body[1], body[2], hi, 0]) as usize;
            if frames == 0
                || u64::from(frames) > self.full
                || len > frames as usize * h.audio.stride()
            {
                return Ok(None);
            }
            return Ok(Some(Packet {
                symbol: tag,
                frames,
                size: width + len,
            }));
        }
        let Some(head) = w.view(at, 4)? else {
            return Ok(None);
        };
        let word = u32::from_le_bytes(head.try_into().unwrap());
        let frames = word & 0x3ffff;
        let tag = (word >> 24) as u8;
        if word & 0xfc0000 != 0xb40000
            || frames == 0
            || u64::from(frames) > self.full
            || need_start && tag & 128 == 0
        {
            return Ok(None);
        }
        let mut size = 4;
        for plane in &self.planes {
            let Some(data) = w.view(at + size, 4)? else {
                return Ok(partial.then_some(Packet {
                    symbol: tag,
                    frames,
                    size: size + 4,
                }));
            };
            let len = u32::from_le_bytes(data.try_into().unwrap()) as usize;
            let bytes = frames as usize * plane.stride();
            if len > bytes + 1024 || (1..9).contains(&len)
                || h.adaptive_multichannel && !super::adaptive_multichannel::valid_length(len, bytes)
            {
                return Ok(None);
            }
            size += 4 + if len == 0 { plane.stride() + 4 } else { len };
        }
        Ok(Some(Packet {
            symbol: tag,
            frames,
            size,
        }))
    }

    // Walk a surviving run without consuming it. A later position word, or
    // the physical end of the packet area, numbers its first packet as well.
    // The caller still verifies each packet's position-bound PCM checksum.
    pub(crate) fn anchor(
        &self,
        w: &mut Window<impl Read>,
        after_loss: bool,
        tail: Option<(u64, u64)>,
    ) -> io::Result<Option<u64>> {
        let mut at = 0;
        let limit = if after_loss {
            position::span(u64::MAX, self.bits) * 2
        } else {
            1
        };
        for distance in 0..limit {
            let Some(p) = self.packet(w, at, !after_loss)? else {
                break;
            };
            if p.symbol & (2 << self.bits) != 0
                && let Some(i) = self.anchor_at(w, at)?
            {
                return Ok(i.checked_sub(u64::from(distance)));
            }
            if !after_loss {
                break;
            }
            at += p.size;
            if let Some((end, packets)) = tail {
                match w.offset.saturating_add(at as u64).cmp(&end) {
                    std::cmp::Ordering::Equal => {
                        return Ok(packets.checked_sub(u64::from(distance) + 1));
                    }
                    std::cmp::Ordering::Greater => break,
                    std::cmp::Ordering::Less => {}
                }
            }
        }
        Ok(None)
    }

    fn anchor_at(&self, w: &mut Window<impl Read>, mut at: usize) -> io::Result<Option<u64>> {
        let bits = self.bits;
        let radix = 1u8 << bits;
        let mut ordinal = 0u64;
        let mut symbols = [0u8; 32];
        for i in 0..position::span(u64::MAX, bits) as usize {
            let Some(p) = self.packet(w, at, i == 0)? else {
                return Ok(None);
            };
            if (p.symbol & (radix << 1) != 0) != (i == 0) {
                return Ok(None);
            }
            let digit = u64::from(p.symbol & (radix - 1));
            let shift = i as u32 * bits;
            if digit != 0 {
                if shift >= 64 || digit > u64::MAX >> shift {
                    return Ok(None);
                }
                ordinal |= digit << shift;
            }
            symbols[i] = p.symbol;
            if p.symbol & radix != 0 {
                if ordinal.checked_add(i as u64).is_some()
                    && symbols[..=i]
                        .iter()
                        .enumerate()
                        .all(|(j, &s)| position::symbol(ordinal + j as u64, bits) == s)
                {
                    return Ok(Some(ordinal));
                }
                return Ok(None);
            }
            at += p.size;
        }
        Ok(None)
    }

    fn live_key(&self, wire: &[u8], frames: u32) -> Option<u32> {
        if self.h.native {
            live_kernel::live_position_key(
                self.h.audio.channels as u8,
                self.h.audio.width,
                self.h.audio.rate,
                frames,
                wire[2],
                &wire[10..],
                u32::from_le_bytes(wire[6..10].try_into().ok()?),
            )
            .ok()
        } else {
            self.planes[0].live_position_key(&wire[4..], frames).ok()
        }
    }

    // At a known packet boundary a whole-packet deletion can leave a singleton.
    // Its neighbours need not carry consecutive position symbols. Bound the
    // ordinal by the verified prefix and tail, then let the caller verify PCM.
    pub(crate) fn isolated_live(
        &self,
        w: &mut Window<impl Read>,
        expected: u64,
        (end, count): (u64, u64),
    ) -> io::Result<Option<u64>> {
        let Some(p) = self.packet(w, 0, false)? else {
            return Ok(None);
        };
        let Some(next_byte) = w.offset.checked_add(p.size as u64) else {
            return Ok(None);
        };
        // The existing tail anchor handles the last packet itself.
        if next_byte >= end {
            return Ok(None);
        }
        let Some(wire) = w.view(0, p.size)? else {
            return Ok(None);
        };
        let Some(key) = self.live_key(wire, p.frames) else {
            return Ok(None);
        };
        Ok(
            (expected.saturating_add(1)..count.saturating_sub(1)).find(|&i| {
                position::symbol(i, self.bits) == p.symbol
                    && position::key(i, p.frames) == key
                    && self.frames(i, &p).is_some_and(|(start, n)| {
                        start.checked_add(u64::from(n)) == self.first(i + 1)
                    })
            }),
        )
    }

    // Bytes before the position symbol can constrain a successor but cannot
    // locate it. The complete preceding packet supplies the position key.
    fn short_prefix_matches(&self, bytes: &[u8], ordinal: u64) -> bool {
        let Some(first) = self.first(ordinal) else {
            return false;
        };
        let limit = if self.h.native {
            self.full as usize
        } else {
            index::limit_at(self.h, first)
        };
        let low = usize::from(bytes[0]);
        if bytes.len() == 1 {
            return (if low == 0 { 256 } else { low }) <= limit;
        }
        let word = usize::from(u16::from_le_bytes([bytes[0], bytes[1]]));
        if !self.h.native {
            // Live stripes are at most 6144 frames, so the upper count bits are zero.
            return (1..=limit).contains(&word) && bytes.get(2).is_none_or(|&b| b == 0xb4);
        }
        let frames = word & 0x1fff;
        if word & 0xe000 != 0xa000
            || !(1..=limit).contains(&frames)
            || bytes.get(2).is_some_and(|&mode| {
                !live_kernel::valid_packet_mode(mode, self.h.audio.channels as u8)
            })
        {
            return false;
        }
        // An absent high byte may be zero. The visible low length bits alone
        // must already fit within the encoder's uncompressed-size limit.
        let len = u16::from_le_bytes([*bytes.get(3).unwrap_or(&0), *bytes.get(4).unwrap_or(&0)]);
        usize::from(len) <= frames * self.h.audio.stride()
    }

    // Search only the last two packet lengths: one complete packet can
    // precede a partial one. Both headers must agree on consecutive positions.
    pub(crate) fn footerless_end(
        &self,
        file: &mut std::fs::File,
        audio: u64,
        end: u64,
        max_frames: u64,
    ) -> AnyResult<Option<(u64, (u64, u64))>> {
        use std::io::{Seek, SeekFrom};
        let capacity = if self.h.native {
            10 + self.full as usize * self.h.audio.stride()
        } else {
            4 + self
                .planes
                .iter()
                .map(|p| 4 + self.full as usize * p.stride() + 1024)
                .sum::<usize>()
        };
        let marker = if self.h.native { 2 } else { 4 };
        let start = end
            .saturating_sub((2 * capacity + marker) as u64)
            .max(audio);
        file.seek(SeekFrom::Start(start))?;
        let mut window = Window::new(file.take(end.saturating_sub(start)), start);
        let mut result = None;
        while window.offset < end && window.view(0, 1)?.is_some() {
            let remaining = end - window.offset;
            if let Some(p) = self.packet(&mut window, 0, false)?
                && p.size as u64 <= remaining
            {
                let extra = (remaining - p.size as u64) as usize;
                let terminal = extra == 0
                    || (extra == marker
                        && window
                            .view(p.size, marker)?
                            .is_some_and(|m| m.iter().all(|&b| b == 0)));
                let short = !terminal && extra < if self.h.native { 6 } else { 4 };
                let successor = if terminal || short {
                    None
                } else if let Some(next) = self.read_header(&mut window, p.size, false, true)?
                    && next.size > extra
                {
                    Some(next)
                } else {
                    window.consume(1);
                    continue;
                };
                let Some(candidate) = window.view(0, p.size + if short { extra } else { 0 })?
                else {
                    break;
                };
                let (wire, prefix) = candidate.split_at(p.size);
                if let Some(key) = self.live_key(wire, p.frames) {
                    // For a fixed frame count the CRC mapping is injective over
                    // 32-bit ordinals. All feasible RIFF ordinals fit that range.
                    let mut i = 0;
                    while let Some(first) = self.first(i)
                        && first + u64::from(p.frames) <= max_frames
                    {
                        if p.symbol == position::symbol(i, self.bits)
                            && position::key(i, p.frames) == key
                            && self.frames(i, &p).is_some()
                            && (!short
                                || (self.first(i + 1) == Some(first + u64::from(p.frames))
                                    && self.short_prefix_matches(prefix, i + 1)))
                            && successor.as_ref().is_none_or(|next| {
                                next.symbol == position::symbol(i + 1, self.bits)
                                    && self.frames(i + 1, next).is_some_and(|(start, _)| {
                                        start == first + u64::from(p.frames)
                                    })
                            })
                            && self.pcm(wire, i, p.frames).is_ok()
                        {
                            if result.is_some() {
                                return Ok(None);
                            }
                            result = Some((
                                first + u64::from(p.frames),
                                (end - remaining + p.size as u64, i + 1),
                            ));
                            break;
                        }
                        i += 1;
                    }
                }
            }
            window.consume(1);
        }
        Ok(result)
    }

    pub(crate) fn pcm(&self, wire: &[u8], ordinal: u64, n: u32) -> AnyResult<Vec<u8>> {
        if self.h.native {
            let live = self.h.profile == Profile::Live;
            let body = if live { &wire[2..] } else { wire };
            let mut header: [u8; 8] = body[..8].try_into()?;
            if !position::native_header(ordinal, n, live, &mut header, false) {
                return Err("packet position mismatch".into());
            }
            let mut data = Vec::with_capacity(body.len() + 1);
            data.extend(&header[..4]);
            data.push(0);
            data.extend(&header[4..]);
            data.extend(&body[8..]);
            native::restore(self.h, n, &data)
        } else {
            let mut input = &wire[4..];
            let pcm = groups::decode_stripe(
                self.h,
                &self.planes,
                &mut input,
                n,
                &mut 0,
                position::key(ordinal, n),
            )?;
            if !input.is_empty() {
                return Err("trailing stripe data".into());
            }
            Ok(pcm)
        }
    }
}

pub(crate) fn valid_live_end(
    h: &Header,
    w: &mut Window<impl Read>,
    ordinal: u64,
    frames: u64,
) -> io::Result<bool> {
    let (marker, crc_at) = live_footer_layout(h, ordinal, frames);
    let Some(bytes) = w.view(0, crc_at + 12)? else {
        return Ok(false);
    };
    let mut crc = crc32fast::Hasher::new();
    crc.update(&bytes[marker..crc_at]);
    crc.update(&frames.to_le_bytes());
    Ok(bytes[..marker].iter().all(|&v| v == 0)
        && bytes[crc_at..crc_at + 4] == crc.finalize().to_le_bytes()
        && bytes[crc_at + 4..crc_at + 12] == frames.to_le_bytes())
}

pub(crate) fn live_footer_layout(h: &Header, ordinal: u64, frames: u64) -> (usize, usize) {
    let (marker, points, digest) = if h.native {
        let spacing = super::native::spacing(ordinal, h.profile);
        (
            2,
            ordinal.saturating_sub(1) / spacing,
            if h.strong { 16 } else { 4 },
        )
    } else {
        let spacing = ordinal.div_ceil(4096).max(1).next_power_of_two();
        (4, ordinal.saturating_sub(1) / spacing, 16)
    };
    (
        marker,
        marker + points as usize * 8 + if frames == 0 { 0 } else { digest },
    )
}
