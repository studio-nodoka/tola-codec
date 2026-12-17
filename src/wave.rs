use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Format {
    pub channels: u16,
    pub width: u8,
    pub rate: u32,
}

impl Format {
    pub fn stride(self) -> usize {
        usize::from(self.width) * usize::from(self.channels)
    }

    pub fn validate(self) -> Result<()> {
        if !(1..=2).contains(&self.channels)
            || !(2..=3).contains(&self.width)
            || self.rate == 0
            || self.rate.checked_mul(self.stride() as u32).is_none()
        {
            return Err("expected mono or stereo, 16- or 24-bit integer PCM");
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sample {
    Integer(u16),
    Float,
    Dsd,
}

impl Sample {
    pub fn valid_bits(self, width: u8) -> u16 {
        match self {
            Self::Integer(bits) => bits,
            Self::Float => u16::from(width) * 8,
            Self::Dsd => 1,
        }
    }

    pub fn validate(self, width: u8) -> Result<()> {
        match self {
            Self::Integer(bits) if bits > 0 && bits <= u16::from(width) * 8 => Ok(()),
            Self::Float if matches!(width, 4 | 8) => Ok(()),
            Self::Dsd if width == 1 => Ok(()),
            _ => Err("invalid PCM sample width or valid-bit count"),
        }
    }

    pub fn is_native_pcm(self, width: u8) -> bool {
        matches!(width, 2 | 3) && self == Self::Integer(u16::from(width) * 8)
    }
}

fn parse_format(body: &[u8]) -> Result<(Format, u32, Sample)> {
    if body.len() < 16 {
        return Err("invalid WAV format chunk");
    }
    let word = |i| u16::from_le_bytes([body[i], body[i + 1]]);
    let channels = word(2);
    let bits = word(14);
    let mut tag = word(0);
    let mut valid = bits;
    let mut mask = 0;
    if tag == 0xfffe {
        if body.len() < 40
            || word(16) < 22
            || body[26..40] != [0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]
        {
            return Err("unsupported extensible WAV format");
        }
        tag = word(24);
        if word(18) != 0 {
            valid = word(18);
        }
        mask = u32::from_le_bytes(body[20..24].try_into().unwrap());
        if mask.count_ones() > u32::from(channels) {
            return Err("WAV channel mask disagrees with channel count");
        }
    }
    let storage = bits.div_ceil(8);
    if bits == 0
        || (!bits.is_multiple_of(8) && word(0) != 1)
        || storage > u16::from(u8::MAX)
        || !(1..=256).contains(&channels)
    {
        return Err("unsupported WAV channels or bit depth");
    }
    let f = Format {
        channels,
        width: storage as u8,
        rate: u32::from_le_bytes(body[4..8].try_into().unwrap()),
    };
    let sample = match tag {
        1 => Sample::Integer(valid),
        3 if valid == bits => Sample::Float,
        _ => return Err("expected integer PCM or IEEE floating-point WAV"),
    };
    sample.validate(f.width)?;
    if f.rate == 0 || f.rate.checked_mul(f.stride() as u32).is_none() {
        return Err("invalid WAV sample rate");
    }
    if usize::from(word(12)) != f.stride() {
        return Err("inconsistent WAV block alignment");
    }

    Ok((f, mask, sample))
}

pub fn locate<R: std::io::Read + std::io::Seek>(input: &mut R) -> std::io::Result<(Format, u32)> {
    let wave = locate_with_layout(input)?;
    if !wave.sample.is_native_pcm(wave.format.width) {
        return Err(std::io::Error::other(
            "this PCM path expects full 16- or 24-bit integer PCM",
        ));
    }
    wave.format.validate().map_err(std::io::Error::other)?;
    if wave.mask != 0 && !matches!((wave.format.channels, wave.mask), (1, 4) | (2, 3)) {
        return Err(std::io::Error::other("unsupported channel layout"));
    }
    Ok((wave.format, wave.bytes))
}

pub struct Layout {
    pub format: Format,
    pub sample: Sample,
    pub mask: u32,
    pub bytes: u32,
    pub id3: Option<(u64, u32)>,
}

pub fn locate_with_layout<R: std::io::Read + std::io::Seek>(
    input: &mut R,
) -> std::io::Result<Layout> {
    use std::io::{Error, ErrorKind::InvalidData, SeekFrom};
    let bad = |s| Error::new(InvalidData, s);
    let size = input.seek(SeekFrom::End(0))?;
    input.seek(SeekFrom::Start(0))?;
    let mut hdr = [0u8; 12];
    input.read_exact(&mut hdr)?;
    if &hdr[..4] != b"RIFF"
        || &hdr[8..] != b"WAVE"
        || u64::from(u32::from_le_bytes(hdr[4..8].try_into().unwrap())) + 8 != size
    {
        return Err(bad("invalid RIFF/WAVE header"));
    }
    let mut next = 12;
    let mut format = None;
    let mut data = None;
    let mut id3 = None;
    while next < size {
        input.seek(SeekFrom::Start(next))?;
        let mut h = [0; 8];
        input.read_exact(&mut h)?;
        let n = u32::from_le_bytes(h[4..].try_into().unwrap());
        next += 8;
        let pos = next;
        next += u64::from(n) + u64::from(n & 1);
        if next > size {
            return Err(bad("truncated WAV chunk"));
        }
        match &h[..4] {
            b"fmt " => {
                if format.is_some() {
                    return Err(bad("duplicate WAV format"));
                }
                let mut body = [0; 40];
                let len = (n as usize).min(body.len());
                input.read_exact(&mut body[..len])?;
                format = Some(parse_format(&body[..len]).map_err(bad)?);
            }
            b"data" => {
                if data.replace((pos, n)).is_some() {
                    return Err(bad("multiple WAV data chunks"));
                }
            }
            b"id3 " | b"ID3 " if id3.is_none() => id3 = Some((pos, n)),
            b"LIST" if n >= 4 => {
                let mut kind = [0; 4];
                input.read_exact(&mut kind)?;
                if &kind == b"wavl" {
                    return Err(bad("unsupported segmented WAV"));
                }
            }
            _ => {}
        }
    }
    let (f, mask, sample) = format.ok_or_else(|| bad("missing WAV format"))?;
    let (pos, n) = data.ok_or_else(|| bad("missing PCM"))?;
    if !(n as usize).is_multiple_of(f.stride()) {
        return Err(bad("partial PCM frame"));
    }
    input.seek(SeekFrom::Start(pos))?;
    Ok(Layout {
        format: f,
        sample,
        mask,
        bytes: n,
        id3,
    })
}

pub fn writelen(format: Format, frames: u32) -> Result<u32> {
    frames
        .checked_mul(format.stride() as u32)
        .filter(|&n| u64::from(n) + u64::from(n & 1) + 36 <= u64::from(u32::MAX))
        .ok_or("audio exceeds RIFF size limit")
}

pub fn header(format: Format, n: u32) -> Vec<u8> {
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(36 + n + (n & 1)).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&u16::from(format.channels).to_le_bytes());
    out.extend_from_slice(&format.rate.to_le_bytes());
    out.extend_from_slice(&(format.rate * format.stride() as u32).to_le_bytes());
    out.extend_from_slice(&(format.stride() as u16).to_le_bytes());
    out.extend_from_slice(&(u16::from(format.width) * 8).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&n.to_le_bytes());
    out
}
