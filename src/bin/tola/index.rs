use super::{AnyResult, Header, Profile, groups, read_u32};
use std::io::{Read, Seek, SeekFrom, Write};

const MAX_POINTS: u64 = 4096;
pub type Digest = [u8; 16];

pub fn digest(hash: &blake3::Hasher) -> Digest {
    hash.finalize().as_bytes()[..16].try_into().unwrap()
}

pub fn first_limit(h: &Header) -> usize {
    let limit = groups::stripe_limit(h);
    if h.profile == Profile::Live && !h.adaptive_multichannel {
        limit.min(4096)
    } else {
        limit
    }
}

pub fn limit_at(h: &Header, position: u64) -> usize {
    let full = groups::stripe_limit(h);
    if position == 0 {
        return first_limit(h);
    }
    if h.aligned && position == first_limit(h) as u64 {
        full - first_limit(h)
    } else {
        full
    }
}

pub fn stripe_number(h: &Header, frame: u64) -> u64 {
    let first = first_limit(h) as u64;
    if h.aligned && frame >= first {
        return 1 + frame / groups::stripe_limit(h) as u64;
    }
    if frame < first {
        0
    } else {
        1 + (frame - first) / groups::stripe_limit(h) as u64
    }
}

pub fn first_frame(h: &Header, stripe: u64) -> u64 {
    if h.aligned && stripe >= 2 {
        return (stripe - 1) * groups::stripe_limit(h) as u64;
    }
    if stripe == 0 {
        0
    } else {
        first_limit(h) as u64 + (stripe - 1) * groups::stripe_limit(h) as u64
    }
}

fn step(stripes: u64) -> u64 {
    stripes.div_ceil(MAX_POINTS).max(1).next_power_of_two()
}

#[derive(Default)]
pub struct Points {
    stripes: u64,
    offsets: Vec<u64>,
}

impl Points {
    pub fn push(&mut self, offset: u64) {
        let stripe = self.stripes;
        self.stripes += 1;
        let spacing = step(self.stripes);
        if spacing != step(stripe) {
            for i in 0..self.offsets.len() / 2 {
                self.offsets[i] = self.offsets[2 * i + 1];
            }
            self.offsets.truncate(self.offsets.len() / 2);
        }
        if stripe != 0 && stripe.is_multiple_of(spacing) {
            self.offsets.push(offset);
        }
    }

    // The zero stripe marker has already been written/read.
    pub fn write(&self, mut dst: impl Write, frames: u64, pcm: Digest) -> AnyResult<()> {
        let mut crc = crc32fast::Hasher::new();
        for &offset in &self.offsets {
            let bytes = offset.to_le_bytes();
            dst.write_all(&bytes)?;
            crc.update(&bytes);
        }
        if frames != 0 {
            dst.write_all(&pcm)?;
            crc.update(&pcm);
        }
        crc.update(&frames.to_le_bytes());
        dst.write_all(&crc.finalize().to_le_bytes())?;
        dst.write_all(&frames.to_le_bytes())?;
        Ok(())
    }

    pub fn verify(&self, mut src: impl Read, frames: u64, pcm: Digest) -> AnyResult<()> {
        let mut expected = Vec::with_capacity(self.offsets.len() * 8 + 28);
        self.write(&mut expected, frames, pcm)?;
        let mut actual = vec![0; expected.len()];
        src.read_exact(&mut actual)?;
        if actual != expected {
            return Err(
                "TOLA seek table, frame count or whole-recording PCM checksum mismatch".into(),
            );
        }
        Ok(())
    }
}

pub struct Footer {
    pub frames: u64,
    pub pcm: Digest,
    pub end: u64,
    spacing: u64,
    offsets: Vec<u64>,
}

pub(super) fn footer_size(stripes: u64, frames: u64) -> u64 {
    16 + 8 * (stripes.saturating_sub(1) / step(stripes)) + if frames == 0 { 0 } else { 16 }
}

impl Footer {
    pub fn read(h: &Header, file: &mut (impl Read + Seek), audio_start: u64) -> AnyResult<Self> {
        let physical = file.seek(SeekFrom::End(-8))? + 8;
        let size = h.audio_end(audio_start, physical)?;
        if size != physical {
            file.seek(SeekFrom::Start(size.checked_sub(8).ok_or("truncated footer")?))?;
        }
        let mut word = [0; 8];
        file.read_exact(&mut word)?;
        let frames = u64::from_le_bytes(word);
        if h.frames.is_some_and(|n| n != frames) {
            return Err("TOLA footer frame count mismatch".into());
        }
        let stripes = if frames == 0 {
            0
        } else {
            stripe_number(h, frames - 1) + 1
        };
        let spacing = step(stripes);
        let count = stripes.saturating_sub(1) / spacing;
        let footer_len = footer_size(stripes, frames);
        let end = size
            .checked_sub(footer_len)
            .filter(|n| *n >= audio_start)
            .ok_or("truncated TOLA footer")?;
        file.seek(SeekFrom::Start(end))?;
        if read_u32(file)? != 0 {
            return Err("invalid TOLA end marker".into());
        }
        let mut crc = crc32fast::Hasher::new();
        let mut offsets = vec![0];
        for _ in 0..count {
            file.read_exact(&mut word)?;
            crc.update(&word);
            let offset = u64::from_le_bytes(word);
            if offset <= *offsets.last().unwrap() || offset >= end - audio_start {
                return Err("invalid TOLA seek offset".into());
            }
            offsets.push(offset);
        }
        let mut pcm = digest(&blake3::Hasher::new());
        if frames != 0 {
            file.read_exact(&mut pcm)?;
            crc.update(&pcm);
        }
        crc.update(&frames.to_le_bytes());
        if read_u32(file)? != crc.finalize() {
            return Err("TOLA footer checksum mismatch".into());
        }
        Ok(Self {
            frames,
            pcm,
            end,
            spacing,
            offsets,
        })
    }

    pub fn anchor(&self, h: &Header, frame: u64) -> (u64, u64) {
        let point = stripe_number(h, frame) / self.spacing;
        (point * self.spacing, self.offsets[point as usize])
    }
}
