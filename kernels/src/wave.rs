use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Format {
    pub channels: u8,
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
