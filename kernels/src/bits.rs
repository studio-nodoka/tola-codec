use crate::Result;

// Low-order bits are transmitted first. Keep at most 31 pending bits between writes.
#[derive(Default)]
pub struct Writer {
    pub bytes: Vec<u8>,
    buffer: u64,
    count: u32,
}

impl Writer {
    #[inline]
    pub fn put(&mut self, value: u32, width: u32) {
        debug_assert!(width == 32 || value < 1 << width);
        self.buffer |= u64::from(value) << self.count;
        self.count += width;
        if self.count >= 32 {
            self.bytes
                .extend_from_slice(&(self.buffer as u32).to_le_bytes());
            self.buffer >>= 32;
            self.count -= 32;
        }
    }

    pub fn rice(&mut self, value: u32, k: u32) {
        let mut zeros = value >> k;
        while zeros >= 32 {
            self.put(0, 32);
            zeros -= 32;
        }
        self.put(1 << zeros, zeros + 1);
        self.put(value & ((1 << k) - 1), k);
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.bytes
            .extend_from_slice(&self.buffer.to_le_bytes()[..self.count.div_ceil(8) as usize]);
        self.bytes
    }
}

#[cfg(tola_file)]
#[derive(Clone, Copy)]
pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

#[cfg(not(tola_file))]
pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl Reader<'_> {
    // Zero extension permits a word load at the end. advance() enforces the real length.
    fn window(&self) -> u64 {
        let next = &self.bytes[self.pos / 8..];
        let word = if let Some(bytes) = next.first_chunk::<8>() {
            *bytes
        } else {
            let mut bytes = [0; 8];
            bytes[..next.len()].copy_from_slice(next);
            bytes
        };
        u64::from_le_bytes(word) >> (self.pos & 7)
    }

    fn advance(&mut self, bits: u32) -> Result<()> {
        if bits as usize > self.bytes.len() * 8 - self.pos {
            return Err("truncated bitstream");
        }
        self.pos += bits as usize;
        Ok(())
    }

    #[inline]
    fn read_window(&mut self, width: u32) -> Result<u64> {
        debug_assert!(width <= 56);
        let next = &self.bytes[self.pos / 8..];
        if let Some(word) = next.first_chunk::<8>() {
            // At most 56 requested bits plus at most seven bits of offset.
            let value = u64::from_le_bytes(*word) >> (self.pos & 7);
            self.pos += width as usize;
            Ok(value)
        } else {
            let value = self.window();
            self.advance(width)?;
            Ok(value)
        }
    }

    #[inline]
    pub fn get(&mut self, width: u32) -> Result<u32> {
        Ok(self.read_window(width)? as u32 & ((1u32 << width) - 1))
    }

    pub fn rice(&mut self, k: u32) -> Result<u32> {
        let mut quotient = 0u32;
        loop {
            let window = self.window();
            let zeros = window.trailing_zeros();
            if zeros == 64 {
                // An unaligned window always contains at least 57 physical bits
                // unless this is the end of the payload.
                self.advance(56)?;
                quotient += 56;
                continue;
            }
            quotient += zeros;
            if quotient > u32::MAX >> k {
                return Err("residual exceeds coding range");
            }
            let prefix = zeros + 1;
            if prefix + k <= 56 {
                let suffix = ((window >> prefix) as u32) & ((1 << k) - 1);
                self.advance(prefix + k)?;
                return Ok((quotient << k) | suffix);
            }
            self.advance(prefix)?;
            return Ok((quotient << k) | self.get(k)?);
        }
    }

    pub fn finish(&self) -> Result<()> {
        if self.pos.div_ceil(8) != self.bytes.len() || self.window() != 0 {
            return Err("unexpected frame padding or trailing data");
        }
        Ok(())
    }
}

#[cfg(tola_file)]
impl Reader<'_> {
    // Only quiet groups can occur here. The quotient ends at a one bit.
    // With one suffix bit, consecutive ones terminate alternating symbols.
    // Mark runs beginning at even bit positions by carrying through each
    // such run. A zero stops the carry before the next run begins.
    pub(crate) fn skip_quiet(&mut self, k: u32, mut left: usize) -> Result<()> {
        const EVEN: u64 = 0x5555_5555_5555_5555;
        const LOW: u64 = (1 << 56) - 1;
        debug_assert!(k <= 1);
        while left != 0 {
            let w = self.window() & LOW;
            let stops = if k == 0 {
                w
            } else {
                let starts = w & !(w << 1);
                let even_start = (w + (starts & EVEN)) ^ w;
                w & (even_start ^ !EVEN)
            };
            let n = stops.count_ones() as usize;
            if left <= n {
                let mut mask = stops;
                for _ in 1..left {
                    mask &= mask - 1;
                }
                return self.advance(mask.trailing_zeros() + 1 + k);
            }
            left -= n;
            // A suffix at bit 56 belongs to the final terminator at bit 55.
            self.advance(56 + k * ((stops >> 55) as u32))?;
        }
        Ok(())
    }
}
