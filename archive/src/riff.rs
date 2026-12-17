//! Seek past the sample payload. Only the source wrapper consumes metadata space.
use super::{AnyResult, Format, Header, Sample, metadata, read_u32, wave};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};

pub(crate) struct Source {
    pub format: Format,
    pub sample: Sample,
    pub mask: u32,
    pub offset: u64,
    pub bytes: u64,
    pub length: u64,
    pub id3: Option<(u64, u64)>,
}
fn word64(r: &mut impl Read) -> AnyResult<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
pub(crate) fn scan(mut r: impl Read + Seek) -> AnyResult<Source> {
    let length = r.seek(SeekFrom::End(0))?;
    r.rewind()?;
    let mut head = [0; 12];
    r.read_exact(&mut head)?;
    if &head[8..] != b"WAVE" {
        return Err("expected a WAVE program".into());
    }
    let declared = u32::from_le_bytes(head[4..8].try_into()?);
    let large = matches!(&head[..4], b"RF64" | b"BW64");
    if !(large && declared == u32::MAX
        || &head[..4] == b"RIFF" && u64::from(declared) + 8 == length)
    {
        return Err("invalid RIFF/RF64/BW64 size".into());
    }
    let mut sizes = HashMap::<[u8; 4], VecDeque<u64>>::new();
    let mut large_data = None;
    let mut large_frames = 0;
    let mut pos = 12u64;
    if large {
        let mut key = [0; 4];
        r.read_exact(&mut key)?;
        let len = u64::from(read_u32(&mut r)?);
        if key != *b"ds64" || len < 28 || len > metadata::LIMIT as u64 || len + 20 > length {
            return Err("invalid leading ds64 chunk".into());
        }
        if word64(&mut r)?.checked_add(8) != Some(length) {
            return Err("ds64 RIFF length mismatch".into());
        }
        large_data = Some(word64(&mut r)?);
        large_frames = word64(&mut r)?;
        let count = read_u32(&mut r)?;
        if 28 + 12 * u64::from(count) > len {
            return Err("ds64 table exceeds its chunk".into());
        }
        for _ in 0..count {
            r.read_exact(&mut key)?;
            sizes.entry(key).or_default().push_back(word64(&mut r)?);
        }
        pos = 20 + len + (len & 1);
    }
    let mut fmt = None;
    let mut data = None;
    let mut id3 = None;
    while pos < length {
        r.seek(SeekFrom::Start(pos))?;
        let mut id = [0; 4];
        r.read_exact(&mut id)?;
        let len = read_u32(&mut r)?;
        let body = r.stream_position()?;
        let n = if large && len == u32::MAX {
            if &id == b"data" {
                large_data.ok_or("missing ds64 data length")?
            } else {
                sizes
                    .get_mut(&id)
                    .and_then(VecDeque::pop_front)
                    .ok_or("missing ds64 chunk length")?
            }
        } else {
            u64::from(len)
        };
        pos = body
            .checked_add(n)
            .and_then(|x| x.checked_add(n & 1))
            .filter(|x| *x <= length)
            .ok_or("truncated RIFF chunk")?;
        match &id {
            b"fmt " => {
                if fmt.is_some() {
                    return Err("duplicate format chunk".into());
                }
                let mut buf = [0; 40];
                let used = n.min(40) as usize;
                r.read_exact(&mut buf[..used])?;
                fmt = Some(wave::describe(&buf[..used])?);
            }
            b"data" => {
                if data.replace((body, n)).is_some() {
                    return Err("multiple data chunks".into());
                }
                if large_data.is_some_and(|x| x != n) {
                    return Err("ds64 data length mismatch".into());
                }
            }
            b"id3 " | b"ID3 " if id3.is_none() => id3 = Some((body, n)),
            b"LIST" if n >= 4 => {
                let mut kind = [0; 4];
                r.read_exact(&mut kind)?;
                if &kind == b"wavl" {
                    return Err("segmented WAV unsupported".into());
                }
            }
            _ => {}
        }
    }
    if sizes.values().any(|v| !v.is_empty()) {
        return Err("unused ds64 table entry".into());
    }
    let (format, mask, sample) = fmt.ok_or("missing format chunk")?;
    let (offset, bytes) = data.ok_or("missing data chunk")?;
    let stride = format.stride() as u64;
    if bytes % stride != 0 || (large_frames != 0 && large_frames != bytes / stride) {
        return Err("inconsistent PCM frame count".into());
    }
    Ok(Source {
        format,
        mask,
        sample,
        offset,
        bytes,
        length,
        id3,
    })
}

pub(crate) fn canonical(h: &Header, frames: u64) -> AnyResult<Vec<u8>> {
    let mut b = match h.wav(frames) {
        Ok(b) => return Ok(b),
        Err(_) => h.wav(0)?,
    };
    let n = frames
        .checked_mul(h.audio.stride() as u64)
        .ok_or("PCM size overflow")?;
    let riff = n
        .checked_add((n & 1) + b.len() as u64 + 36 - 8)
        .ok_or("RF64 size overflow")?;
    let end = b.len();
    b[end - 4..].fill(255);
    if h.sample == Sample::Float {
        b[end - 12..end - 8]
            .copy_from_slice(&u32::try_from(frames).unwrap_or(u32::MAX).to_le_bytes());
    }
    let mut header = b"RF64\xff\xff\xff\xffWAVEds64".to_vec();
    header.extend(28u32.to_le_bytes());
    header.extend(riff.to_le_bytes());
    header.extend(n.to_le_bytes());
    header.extend(frames.to_le_bytes());
    header.extend(0u32.to_le_bytes());
    header.extend(&b[12..]);
    Ok(header)
}

pub(crate) fn read_part(r: &mut (impl Read + Seek), at: u64, n: u64) -> AnyResult<Vec<u8>> {
    if n > metadata::LIMIT as u64 {
        return Err("source wrapper exceeds TOLA metadata capacity".into());
    }
    r.seek(SeekFrom::Start(at))?;
    let mut buf = vec![0; n as usize];
    r.read_exact(&mut buf)?;
    Ok(buf)
}
impl Source {
    pub fn wrapper(&self, r: &mut (impl Read + Seek), h: &Header) -> AnyResult<Option<Vec<u8>>> {
        let finish = self.offset + self.bytes;
        let tail = self.length - finish;
        if self.offset + tail + 8 > metadata::LIMIT as u64 {
            return Err("source wrapper exceeds TOLA metadata capacity".into());
        }
        let prefix = read_part(r, 0, self.offset)?;
        let suffix = read_part(r, finish, tail)?;
        let pad = &[0u8][..(self.bytes & 1) as usize];
        if prefix == canonical(h, h.frames.unwrap())? && suffix == pad {
            return Ok(None);
        }
        let mut record = self.offset.to_le_bytes().to_vec();
        record.extend(prefix);
        record.extend(suffix);
        Ok(Some(record))
    }
}
