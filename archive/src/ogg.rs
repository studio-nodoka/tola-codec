//! Incremental reader for the single logical stream in the TolaMap1 Ogg mapping.
use crate::{
    AnyResult, Header, Sample,
    packet::{Layout, Window},
};
use std::{
    collections::VecDeque,
    io::{Read, Seek, SeekFrom},
};

const MAX_HEADER: usize = 64 * 1024 * 1024 + 36;
const MAX_PACKET: usize = MAX_HEADER + 65536 + 24;
const CRC_TABLE: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            v = (v << 1) ^ if v >> 31 != 0 { 0x04c11db7 } else { 0 };
            j += 1;
        }
        table[i] = v;
        i += 1;
    }
    table
};

struct Packet {
    bytes: Vec<u8>,
    granule: Option<u64>,
    eos: bool,
    // A page starting at a packet boundary can be reread without earlier pages.
    restart: Option<(u64, u32)>,
}

struct Pages<R> {
    input: R,
    offset: u64,
    sequence: u32,
    serial: Option<u32>,
    pending: Vec<u8>,
    ready: VecDeque<Packet>,
    restart: Option<(u64, u32)>,
    ended: bool,
}

impl<R: Read> Pages<R> {
    fn next(&mut self) -> AnyResult<Packet> {
        loop {
            if let Some(packet) = self.ready.pop_front() {
                return Ok(packet);
            }
            if self.ended {
                return Err("unexpected Ogg end".into());
            }
            let mut h = [0; 27];
            self.input.read_exact(&mut h)?;
            let flags = h[5];
            let serial = u32::from_le_bytes(h[14..18].try_into()?);
            let seq = u32::from_le_bytes(h[18..22].try_into()?);
            if &h[..5] != b"OggS\0"
                || flags & !7 != 0
                || seq != self.sequence
                || self.serial.is_some_and(|s| s != serial)
                || (flags & 2 != 0) != self.serial.is_none()
                || (flags & 1 != 0) != !self.pending.is_empty()
            {
                return Err("invalid Ogg page sequence or continuation".into());
            }
            let mut laces = vec![0; h[26] as usize];
            self.input.read_exact(&mut laces)?;
            let mut body = vec![0; laces.iter().map(|&n| n as usize).sum()];
            self.input.read_exact(&mut body)?;
            let expected = u32::from_le_bytes(h[22..26].try_into()?);
            h[22..26].fill(0);
            let sum = h.iter().chain(&laces).chain(&body).fold(0u32, |s, b| {
                (s << 8) ^ CRC_TABLE[((s >> 24) as u8 ^ b) as usize]
            });
            if sum != expected {
                return Err("Ogg page CRC mismatch".into());
            }
            if self.pending.is_empty() {
                self.restart = Some((self.offset, seq));
            }
            self.offset += (27 + laces.len() + body.len()) as u64;
            self.sequence = seq.wrapping_add(1);
            self.serial = Some(serial);
            self.ended = flags & 4 != 0;
            let mut pos = 0;
            for lace in laces {
                let n = lace as usize;
                if self.pending.len() + n > MAX_PACKET {
                    return Err("oversized Ogg packet".into());
                }
                self.pending.extend_from_slice(&body[pos..pos + n]);
                pos += n;
                if n < 255 {
                    self.ready.push_back(Packet {
                        bytes: std::mem::take(&mut self.pending),
                        granule: None,
                        eos: false,
                        restart: self.restart.take(),
                    });
                }
            }
            let g = u64::from_le_bytes(h[6..14].try_into()?);
            if let Some(last) = self.ready.back_mut() {
                if g > i64::MAX as u64 {
                    return Err("missing Ogg page granule".into());
                }
                last.granule = Some(g);
                last.eos = self.ended;
            } else if g != u64::MAX || self.ended {
                return Err("invalid empty Ogg page".into());
            }
            if self.ended && !self.pending.is_empty() {
                return Err("unfinished Ogg packet".into());
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Checkpoint {
    frame: u64,
    ordinal: u64,
    offset: u64,
    sequence: u32,
}

pub(crate) struct Playback<R> {
    pages: Pages<R>,
    pub(crate) header: Header,
    pub(crate) frames: u64,
    frame: u64,
    ordinal: u64,
    index: Vec<Checkpoint>,
    pcm: Vec<u8>,
    pcm_start: u64,
    ended: bool,
}

impl<R: Read + Seek> Playback<R> {
    pub(crate) fn open(input: R) -> AnyResult<Self> {
        let mut pages = Pages {
            input,
            offset: 0,
            sequence: 0,
            serial: None,
            pending: Vec::new(),
            ready: VecDeque::new(),
            restart: None,
            ended: false,
        };
        let id = pages.next()?;
        if id.bytes != b"\x7fTOLA\x01" || id.granule.is_some_and(|g| g != 0) || id.eos {
            return Err("invalid Ogg/TOLA identification".into());
        }
        let config = pages.next()?;
        let c = &config.bytes;
        if c.len() < 24
            || &c[..8] != b"TolaMap1"
            || config.eos
            || config.granule.is_some_and(|g| g != 0)
        {
            return Err("invalid Ogg/TOLA configuration".into());
        }
        let h = u32::from_be_bytes(c[8..12].try_into()?) as usize;
        let f = u32::from_be_bytes(c[12..16].try_into()?) as usize;
        let frames = u64::from_be_bytes(c[16..24].try_into()?);
        if !(32..=MAX_HEADER).contains(&h)
            || f > 65536
            || c.len() != 24 + h + f
            || frames > i64::MAX as u64
        {
            return Err("invalid Ogg/TOLA configuration size".into());
        }
        let mut bytes = &c[24..24 + h];
        let header = Header::read(&mut bytes)?;
        if !bytes.is_empty()
            || header.frames.is_some_and(|n| n != frames)
            || header.sample == Sample::Dsd
        {
            return Err("invalid or unsupported Ogg/TOLA PCM configuration".into());
        }
        Ok(Self {
            pages,
            header,
            frames,
            frame: 0,
            ordinal: 0,
            index: Vec::new(),
            pcm: Vec::new(),
            pcm_start: 0,
            ended: false,
        })
    }

    fn emit_pcm(&self, wanted: u64, emit: impl FnOnce(&[u8]) -> AnyResult<()>) -> AnyResult<u32> {
        let stride = self.header.audio.stride();
        let start = (wanted - self.pcm_start) as usize * stride;
        let bytes = &self.pcm[start..];
        let frames = (bytes.len() / stride).min(4096);
        emit(&bytes[..frames * stride])?;
        Ok(frames as u32)
    }

    // Keep large coding packets out of VLC's audio clock and seek queue.
    pub(crate) fn read_at(
        &mut self,
        wanted: u64,
        emit: impl FnMut(&[u8]) -> AnyResult<()>,
    ) -> AnyResult<u32> {
        if wanted > self.frames {
            return Err("seek exceeds recording".into());
        }
        if wanted >= self.pcm_start
            && wanted - self.pcm_start < (self.pcm.len() / self.header.audio.stride()) as u64
        {
            return self.emit_pcm(wanted, emit);
        }
        self.pcm.clear();
        let index = self.index.partition_point(|c| c.frame <= wanted);
        if let Some(c) = index.checked_sub(1).map(|i| self.index[i])
            && (wanted < self.frame || c.frame > self.frame)
        {
            self.pages.input.seek(SeekFrom::Start(c.offset))?;
            self.pages.offset = c.offset;
            self.pages.sequence = c.sequence;
            self.pages.ended = false;
            self.pages.pending.clear();
            self.pages.ready.clear();
            self.pages.restart = None;
            self.frame = c.frame;
            self.ordinal = c.ordinal;
            self.ended = false;
        } else if wanted < self.frame {
            self.pages.input.seek(SeekFrom::Start(0))?;
            self.pages.offset = 0;
            self.pages.sequence = 0;
            self.pages.serial = None;
            self.pages.ended = false;
            self.pages.pending.clear();
            self.pages.ready.clear();
            self.pages.restart = None;
            self.pages.next()?;
            self.pages.next()?;
            self.frame = 0;
            self.ordinal = 0;
            self.ended = false;
        }
        let layout = Layout::new(&self.header);
        while !self.ended {
            let packet = self.pages.next()?;
            if self.frame == self.frames {
                if packet.granule.is_some_and(|g| g != self.frames) {
                    return Err("invalid final granule".into());
                }
                if packet.bytes == [3] && packet.eos {
                    self.ended = true;
                    break;
                }
                if packet.bytes.first() == Some(&2) && !packet.eos {
                    continue;
                }
                return Err("invalid Ogg/TOLA terminal packet".into());
            }
            if packet.bytes.first() != Some(&0) || packet.eos {
                return Err("missing audio packet".into());
            }
            let wire = &packet.bytes[1..];
            let mut window = Window::new(wire, 0);
            let p = layout
                .packet(&mut window, 0, false)?
                .ok_or("invalid TOLA packet")?;
            let (first, n) = layout
                .frames(self.ordinal, &p)
                .ok_or("invalid packet length")?;
            let end = first.checked_add(n.into()).ok_or("frame overflow")?;
            if first != self.frame
                || end > self.frames
                || p.size != wire.len()
                || packet.granule.is_some_and(|g| g != end)
            {
                return Err("Ogg granule or packet size mismatch".into());
            }
            if let Some((offset, sequence)) = packet.restart
                && self.index.last().is_none_or(|c| {
                    first >= c.frame.saturating_add(u64::from(self.header.audio.rate))
                })
            {
                self.index.push(Checkpoint {
                    frame: first,
                    ordinal: self.ordinal,
                    offset,
                    sequence,
                });
            }
            let ordinal = self.ordinal;
            self.ordinal += 1;
            self.frame = end;
            if wanted < end {
                let pcm = layout.pcm(wire, ordinal, n)?;
                let stride = self.header.audio.stride();
                if pcm.len() != n as usize * stride {
                    return Err("incorrect decoded packet size".into());
                }
                self.pcm = pcm;
                self.pcm_start = first;
                return self.emit_pcm(wanted, emit);
            }
        }
        Ok(0)
    }
}
