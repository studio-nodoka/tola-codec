use super::{AnyResult, Header, Profile, index, read_u32};
use std::io::{self, Cursor, Read, Write};

pub(super) fn stripe_limit(h: &Header) -> usize {
    if h.adaptive_dsd() { return 65_536; }
    if h.adaptive_multichannel {
        return super::adaptive_multichannel::frames(h);
    }
    let frames = if h.profile == Profile::Live {
        6144
    } else {
        131_072
    };
    // Bound each stripe to the PCM byte budget of 32 channels at 24 bits.
    frames.min(frames * 32 * 3 / h.audio.stride())
}

pub(super) struct Plane {
    offset: usize,
    channels: u8,
    bytes: usize,
    coded_width: u8,
    sample_width: usize,
    rate: u32,
}

impl Plane {
    pub(super) fn layout(h: &Header) -> Vec<Self> {
        let f = h.audio;
        let width = usize::from(f.width);
        if h.adaptive_multichannel {
            // Seeking and recovery scan one length for the complete channel set.
            return vec![Self {
                offset: 0,
                channels: f.channels as u8,
                bytes: width,
                coded_width: f.width,
                sample_width: width,
                rate: f.rate,
            }];
        }
        let mut planes = Vec::new();
        for first in (0..f.channels).step_by(2) {
            let channels = (f.channels - first).min(2) as u8;
            let mut offset = 0;
            while offset < width {
                let left = width - offset;
                let bytes = if left == 1 {
                    1
                } else if left.is_multiple_of(3) {
                    3
                } else {
                    2
                };
                let coded_width = bytes.max(2) as u8;
                let stride = u32::from(channels) * u32::from(coded_width);
                planes.push(Self {
                    offset: usize::from(first) * width + offset,
                    channels,
                    bytes,
                    coded_width,
                    sample_width: width,
                    rate: f.rate.min(u32::MAX / stride),
                });
                offset += bytes;
            }
        }
        planes
    }

    pub(super) fn stride(&self) -> usize {
        usize::from(self.channels) * usize::from(self.coded_width)
    }

    pub(super) fn live_position_key(&self, data: &[u8], frames: u32) -> AnyResult<u32> {
        let len = u32::from_le_bytes(data[..4].try_into()?) as usize;
        if self.channels > 2 {
            let body = data.get(4..4 + len).ok_or("truncated Adaptive Multichannel packet")?;
            return Ok(super::adaptive_multichannel::position_key(body)?);
        }
        if len == 0 {
            let sample = &data[4..4 + self.stride()];
            let stored = u32::from_le_bytes(data[4+self.stride()..8+self.stride()].try_into()?);
            return Ok(stored ^ crc32fast::hash(sample));
        }
        let body = &data[4..4+len];
        live_kernel::live_position_key(self.channels, self.coded_width, self.rate, frames, body[0],
            &body[9..], u32::from_le_bytes(body[5..9].try_into()?))
    }

    fn packed_stereo32(&self, stride: usize) -> bool {
        stride == 8 && self.channels == 2 && self.sample_width == 4 && self.bytes == 2
    }

    fn gather(&self, pcm: &[u8], stride: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(pcm.len() / stride * self.stride());
        if self.packed_stereo32(stride) {
            out.resize(pcm.len() / 2, 0);
            for (frame, word) in pcm.chunks_exact(8).zip(out.chunks_exact_mut(4)) {
                let p = self.offset;
                word[..2].copy_from_slice(&frame[p..p + 2]);
                word[2..].copy_from_slice(&frame[p + 4..p + 6]);
            }
            return out;
        }
        for frame in pcm.chunks_exact(stride) {
            if self.bytes == self.sample_width && self.sample_width >= 2 {
                out.extend_from_slice(&frame[self.offset..self.offset + self.stride()]);
                continue;
            }
            for ch in 0..usize::from(self.channels) {
                let pos = self.offset + ch * self.sample_width;
                out.extend_from_slice(&frame[pos..pos + self.bytes]);
                if self.bytes == 1 {
                    out.push(0);
                }
            }
        }
        out
    }

    fn scatter(&self, samples: &[u8], pcm: &mut [u8], stride: usize) -> AnyResult<()> {
        if self.packed_stereo32(stride) {
            for (frame, word) in pcm.chunks_exact_mut(8).zip(samples.chunks_exact(4)) {
                let p = self.offset;
                frame[p..p + 2].copy_from_slice(&word[..2]);
                frame[p + 4..p + 6].copy_from_slice(&word[2..]);
            }
            return Ok(());
        }
        for (frame, group) in pcm
            .chunks_exact_mut(stride)
            .zip(samples.chunks_exact(self.stride()))
        {
            if self.bytes == self.sample_width && self.sample_width >= 2 {
                frame[self.offset..self.offset + self.stride()].copy_from_slice(group);
                continue;
            }
            for (ch, word) in group
                .chunks_exact(usize::from(self.coded_width))
                .enumerate()
            {
                let pos = self.offset + ch * self.sample_width;
                if self.bytes == 1 && word[1] != 0 {
                    return Err("invalid 8-bit plane padding".into());
                }
                frame[pos..pos + self.bytes].copy_from_slice(&word[..self.bytes]);
            }
        }
        Ok(())
    }
}

pub(super) fn fill(src: &mut impl Read, mut dst: &mut [u8]) -> io::Result<usize> {
    let size = dst.len();
    while !dst.is_empty() {
        match src.read(dst) {
            Ok(0) => break,
            Ok(n) => dst = &mut dst[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(size - dst.len())
}

pub fn encode(
    h: &Header,
    mut src: impl Read + Send,
    mut dst: impl Write,
    workers: usize,
    fast: bool,
) -> AnyResult<()> {
    if h.adaptive_dsd() { return Err("use the Adaptive DSD encoder".into()); }
    if h.adaptive_multichannel {
        super::adaptive_multichannel::stream(h, src, dst, workers, false)?;
        return Ok(());
    }
    let f = h.audio;
    let planes = Plane::layout(h);
    let mut pcm = vec![0; stripe_limit(h) * f.stride()];
    let mut total = 0u64;
    let mut points = index::Points::default();
    let mut hash = blake3::Hasher::new();
    let mut offset = 0u64;
    loop {
        let capacity = index::limit_at(h, total) * f.stride();
        let n = fill(&mut src, &mut pcm[..capacity])?;
        if n == 0 {
            break;
        }
        if n % f.stride() != 0 {
            return Err("partial multichannel PCM frame".into());
        }
        let frames = n / f.stride();
        let ordinal = index::stripe_number(h, total);
        let tag = super::position::stripe_tag(ordinal);
        let key = super::position::key(ordinal, frames as u32);
        let count = ((frames as u32) | tag).to_le_bytes();
        dst.write_all(&count)?;
        points.push(offset);
        hash.update(&pcm[..n]);
        offset = offset.checked_add(4).ok_or("audio offset overflow")?;
        for plane in &planes {
            let pair = plane.gather(&pcm[..n], f.stride());
            if pair[plane.stride()..] == pair[..pair.len() - plane.stride()] {
                dst.write_all(&0u32.to_le_bytes())?;
                dst.write_all(&pair[..plane.stride()])?;
                dst.write_all(&(crc32fast::hash(&pair[..plane.stride()]) ^ key).to_le_bytes())?;
                offset = offset
                    .checked_add(8 + plane.stride() as u64)
                    .ok_or("audio offset overflow")?;
                continue;
            }
            let mut data = match h.profile {
                Profile::File => {
                    let encode = if fast {
                        adaptive_stereo_predictor::encode_fast_group
                    } else {
                        adaptive_stereo_predictor::encode_group
                    };
                    encode(&pair, plane.channels, plane.coded_width, plane.rate, workers)?
                }
                Profile::Archive => archive_predictor::encode_group(
                    &pair,
                    plane.channels,
                    plane.coded_width,
                    plane.rate,
                    workers,
                )?,
                Profile::Live => {
                    let mut encoded = Vec::new();
                    live_kernel::encode_stream(
                        Cursor::new(pair),
                        &mut encoded,
                        plane.channels,
                        plane.coded_width,
                        plane.rate,
                        Some(1),
                    )?;
                    encoded
                }
            };
            {
                let crc_at = if h.profile == Profile::Live { 22 } else { 18 } + 5;
                super::position::whiten(&mut data[crc_at..crc_at + 4], key);
            }
            let body = if h.profile == Profile::Live {
                // One native region, one block. Its channel header, count and end record are redundant.
                &data[22..data.len() - 16]
            } else {
                &data[18..]
            };
            let len = u32::try_from(body.len())?.to_le_bytes();
            dst.write_all(&len)?;
            dst.write_all(body)?;
            offset = offset
                .checked_add(4 + body.len() as u64)
                .ok_or("audio offset overflow")?;
        }
        total = total
            .checked_add(frames as u64)
            .ok_or("sample count overflow")?;
        if h.profile == Profile::Live {
            dst.flush()?;
        }
    }
    if h.frames.is_some_and(|n| n != total) {
        return Err("truncated PCM input".into());
    }
    dst.write_all(&0u32.to_le_bytes())?;
    h.tags.check_cue_length(total)?;
    points.write(&mut dst, total, index::digest(&hash))?;
    dst.flush()?;
    Ok(())
}

pub(super) fn decode_stripe(
    h: &Header,
    planes: &[Plane],
    src: &mut impl Read,
    n: u32,
    offset: &mut u64,
    key: u32,
) -> AnyResult<Vec<u8>> {
    if h.adaptive_multichannel {
        return super::adaptive_multichannel::read_packet(h, src, n, offset, key);
    }
    let frames = n as usize;
    let f = h.audio;
    let mut pcm = vec![0; frames * f.stride()];
    for plane in planes {
        let width = plane.stride();
        let len = read_u32(src)?;
        *offset = offset.checked_add(4).ok_or("audio offset overflow")?;
        let constant = len == 0;
        let len = if constant { plane.stride() as u32 } else { len };
        if len as usize > frames * width + 1024 {
            return Err("oversized TOLA channel group".into());
        }
        let mut data = vec![0; len as usize];
        src.read_exact(&mut data)?;
        *offset = offset
            .checked_add(u64::from(len))
            .ok_or("audio offset overflow")?;
        if constant {
            if read_u32(src)? ^ key != crc32fast::hash(&data) {
                return Err("constant plane checksum mismatch".into());
            }
            *offset = offset.checked_add(4).ok_or("audio offset overflow")?;
            let mut sample = vec![0; f.stride()];
            plane.scatter(&data, &mut sample, f.stride())?;
            if sample.iter().any(|b| *b != 0) {
                let source = data.repeat(frames);
                plane.scatter(&source, &mut pcm, f.stride())?;
            }
            continue;
        }
        super::position::whiten(
            data.get_mut(5..9).ok_or("short position-bearing plane")?,
            key,
        );
        let restored = match h.profile {
            Profile::File => {
                adaptive_stereo_predictor::decode_plane(&data, plane.channels, plane.coded_width, plane.rate, n)?
            }
            Profile::Archive => {
                archive_predictor::decode_plane(&data, plane.channels, plane.coded_width, plane.rate, n)?
            }
            Profile::Live => {
                live_kernel::decode_plane(&data, plane.channels, plane.coded_width, plane.rate, n)?
            }
        };
        plane.scatter(&restored, &mut pcm, f.stride())?;
    }
    Ok(pcm)
}

fn stripe_count(h: &Header, wire: u32, position: u64) -> AnyResult<(u32, u32)> {
    let ordinal = index::stripe_number(h, position);
    let n = wire & 0x3ffff;
    if n == 0 || wire ^ n != super::position::stripe_tag(ordinal) {
        return Err("invalid stripe position".into());
    }
    Ok((n, super::position::key(ordinal, n)))
}

pub fn decode(
    h: &Header,
    mut src: impl Read + Send,
    mut dst: impl Write,
    workers: usize,
) -> AnyResult<u64> {
    if h.adaptive_dsd() { return Err("use the Adaptive DSD reader".into()); }
    if h.adaptive_multichannel {
        return super::adaptive_multichannel::stream(h, src, dst, workers, true);
    }
    let planes = Plane::layout(h);
    let mut total = 0u64;
    let mut points = index::Points::default();
    let mut hash = blake3::Hasher::new();
    let mut offset = 0u64;
    let mut short = false;
    loop {
        let n = read_u32(&mut src)?;
        if n == 0 {
            break;
        }
        let (n, key) = stripe_count(h, n, total)?;
        let frames = n as usize;
        let limit = index::limit_at(h, total);
        if short || frames > limit {
            return Err("invalid indexed stripe cadence".into());
        }
        short = frames < limit;
        points.push(offset);
        offset = offset.checked_add(4).ok_or("audio offset overflow")?;
        total = total
            .checked_add(u64::from(n))
            .ok_or("sample count overflow")?;
        if h.frames.is_some_and(|v| v < total) {
            return Err("unexpected extra audio".into());
        }
        let pcm = decode_stripe(h, &planes, &mut src, n, &mut offset, key)?;
        hash.update(&pcm);
        dst.write_all(&pcm)?;
        if h.profile == Profile::Live {
            dst.flush()?;
        }
    }
    if h.frames.is_some_and(|n| n != total) {
        return Err("invalid TOLA final sample count".into());
    }
    h.tags.check_cue_length(total)?;
    points.verify(&mut src, total, index::digest(&hash))?;
    Ok(total)
}

pub fn range(
    h: &Header,
    file: &mut (impl Read + std::io::Seek),
    audio_start: u64,
    footer: Option<&index::Footer>,
    start: u64,
    count: u64,
    mut dst: impl Write,
) -> AnyResult<()> {
    if h.adaptive_dsd() { return Err("use the Adaptive DSD reader".into()); }
    use std::io::{BufReader, Seek, SeekFrom};
    let total = h.frames.or_else(|| footer.map(|f| f.frames));
    let end = if let Some(f) = footer {
        f.end
    } else {
        file.seek(SeekFrom::End(0))?
    };
    let stop = start
        .checked_add(count)
        .filter(|n| total.is_none_or(|frames| *n <= frames))
        .ok_or("requested sample range exceeds recording")?;
    if count == 0 && total.is_some() {
        return Ok(());
    }
    let planes = Plane::layout(h);
    let (mut stripe, mut offset) = footer.map_or((0, 0), |f| f.anchor(h, start));
    if footer.is_some() && let Some((frame,pos))=h.seek_anchor(start) {
        let s=index::stripe_number(h,frame);
        if s>stripe && index::first_frame(h,s)==frame && pos<end.saturating_sub(audio_start){stripe=s;offset=pos;}
    }
    file.seek(SeekFrom::Start(audio_start + offset))?;
    let mut r = BufReader::new(file);
    let mut position = index::first_frame(h, stripe);
    while position < stop {
        let (n, key) = stripe_count(h, read_u32(&mut r)?, position)?;
        let limit = index::limit_at(h, position);
        if n == 0
            || n as usize > limit
            || total.is_some_and(|t| u64::from(n) != (t - position).min(limit as u64))
            || ((n as usize) < limit && stop - position > u64::from(n))
        {
            return Err("invalid indexed stripe frame count".into());
        }
        let next = position + u64::from(n);
        if next <= start {
            for plane in &planes {
                let length = read_u32(&mut r)? as usize;
                let bytes = n as usize * plane.stride();
                if length > bytes + 1024 || h.adaptive_multichannel && !super::adaptive_multichannel::valid_length(length, bytes) {
                    return Err("invalid indexed plane length".into());
                }
                let bytes = if length == 0 {
                    plane.stride() + 4
                } else {
                    length
                };
                r.seek_relative(bytes as i64)?;
            }
        } else {
            let pcm = decode_stripe(h, &planes, &mut r, n, &mut 0, key)?;
            let from = start.saturating_sub(position) as usize * h.audio.stride();
            let until = (stop.min(next) - position) as usize * h.audio.stride();
            dst.write_all(&pcm[from..until])?;
        }
        if r.stream_position()? > end {
            return Err("indexed stripe extends into footer".into());
        }
        position = next;
    }
    Ok(())
}
