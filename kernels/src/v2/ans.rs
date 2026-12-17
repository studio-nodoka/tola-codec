// Byte-renormalized rANS for the high quotient. Low bits and sparse escapes
// are bypassed. The transmitted distribution adapts to each LPC lane.
use crate::{
    Result,
    bits::{Reader, Writer},
};
const SCALE: u32 = 1024;
const LOWER: u32 = 1 << 23;

pub(super) fn tables(hist: &[u32; 16], total: usize) -> ([u32; 16], [u32; 16]) {
    let mut freq = hist.map(|n| {
        if n == 0 {
            0
        } else {
            (n * SCALE / total as u32).max(1)
        }
    });
    let mut sum = freq.iter().sum::<u32>();
    while sum != SCALE {
        if sum < SCALE {
            let i = (0..16)
                .filter(|&i| hist[i] > 0)
                .max_by_key(|&i| i64::from(hist[i] * SCALE) - i64::from(freq[i]) * total as i64)
                .unwrap();
            freq[i] += 1;
            sum += 1;
        } else {
            let i = (0..16)
                .filter(|&i| freq[i] > 1)
                .max_by_key(|&i| i64::from(freq[i]) * total as i64 - i64::from(hist[i] * SCALE))
                .unwrap();
            freq[i] -= 1;
            sum -= 1;
        }
    }
    let mut at = 0;
    let starts = freq.map(|f| {
        let s = at;
        at += f;
        s
    });
    (freq, starts)
}

#[derive(Clone, Copy)]
struct EncoderSymbol {
    reciprocal: u64,
    shift: u32,
    complement: u32,
    start: u32,
    limit: u32,
}

impl EncoderSymbol {
    fn new(frequency: u32, start: u32) -> Self {
        let f = frequency.max(1);
        let shift = 31 + f.next_power_of_two().ilog2();
        // The normalized state is below 2^31. Rounding this reciprocal up
        // changes x/f by less than 1/f, preserving the integer quotient.
        let reciprocal = (1u64 << shift).div_ceil(u64::from(f));
        Self {
            reciprocal,
            shift,
            complement: SCALE - f,
            start,
            limit: ((LOWER >> 10) << 8) * f,
        }
    }

    #[inline]
    fn put(self, mut state: u32, stack: &mut [u8], pos: &mut usize) -> u32 {
        let emit = usize::from(state >= self.limit);
        stack[*pos] = state as u8;
        *pos += emit;
        state = if emit != 0 { state >> 8 } else { state };
        if state >= self.limit {
            stack[*pos] = state as u8;
            *pos += 1;
            state >>= 8;
        }
        let q = ((u64::from(state) * self.reciprocal) >> self.shift) as u32;
        state + self.start + q * self.complement
    }
}

pub(super) fn encode_symbols<const LANES: usize>(
    symbols: &[u8],
    freq: &[u32; 16],
    starts: &[u32; 16],
) -> ([u32; LANES], Vec<u8>) {
    let model: [EncoderSymbol; 16] =
        std::array::from_fn(|i| EncoderSymbol::new(freq[i], starts[i]));
    let mut states = [LOWER; LANES];
    let mut stack = Vec::with_capacity(symbols.len() / 2);
    // With ten frequency bits each symbol emits at most two bytes. Using a
    // small scratch block permits speculative stores without a whole-block buffer.
    const CHUNK: usize = 128;
    let mut scratch = [0; 2 * CHUNK];
    for (block, chunk) in symbols.chunks(CHUNK).enumerate().rev() {
        let mut written = 0;
        for (i, &sym) in chunk.iter().enumerate().rev() {
            let state = &mut states[(block * CHUNK + i) % LANES];
            *state = model[usize::from(sym)].put(*state, &mut scratch, &mut written);
        }
        stack.extend_from_slice(&scratch[..written]);
    }
    (states, stack)
}

// For an adaptive group, k = floor(log2(weighted / 8)) - 1, clamped to 0..29.
#[inline]
fn adaptive_width(weighted: u64) -> u32 {
    59u32.saturating_sub(weighted.leading_zeros()).min(29)
}

#[inline]
pub fn encode(values: &[u32]) -> Vec<u8> {
    let mut hist = [0; 16];
    let mut symbols = Vec::with_capacity(values.len());
    let mut bypass = Writer::default();
    for group in values.chunks(256) {
        let mean = group.iter().map(|&x| u64::from(x)).sum::<u64>() / group.len() as u64;
        let k = mean.max(1).ilog2().saturating_sub(1).min(29);
        bypass.put(k, 5);
        let base = 3u64 << k;
        let mut recent = base;
        for &x in group {
            let k = adaptive_width(recent * 7 + base);
            recent = (recent * 7 + u64::from(x) + 4) >> 3;
            let q = x >> k;
            let sym = q.min(15);
            hist[sym as usize] += 1;
            symbols.push(sym as u8);
            bypass.put(x & ((1 << k) - 1), k);
            if q >= 15 {
                let v = q - 14;
                let n = v.ilog2();
                bypass.put(0, n);
                bypass.put(1, 1);
                bypass.put(v - (1 << n), n);
            }
        }
    }
    let (freq, starts) = tables(&hist, values.len());
    let ([state], renorm) = encode_symbols::<1>(&symbols, &freq, &starts);
    let mut out = Vec::new();
    for &f in &freq[..15] {
        out.extend_from_slice(&(f as u16).to_le_bytes());
    }
    out.extend_from_slice(&state.to_le_bytes());
    out.extend_from_slice(&(renorm.len() as u16).to_le_bytes());
    out.extend(renorm.into_iter().rev());
    out.extend(bypass.finish());
    out
}

#[inline]
pub(super) fn renormalize(state: u32, stack: &[u8], consumed: &mut usize) -> Result<u32> {
    // Speculatively load the next byte: popping it only when needed makes
    // common, single-byte renormalizations independent of a branch prediction.
    // The caller verifies the exact stack length, including a virtual zero.
    let add = usize::from(state < LOWER);
    let byte = stack.get(*consumed).copied().unwrap_or(0);
    *consumed += add;
    let state = if add != 0 {
        (state << 8) | u32::from(byte)
    } else {
        state
    };
    if state < LOWER {
        let byte = *stack.get(*consumed).ok_or("short ANS stack")?;
        *consumed += 1;
        return Ok((state << 8) | u32::from(byte));
    }
    Ok(state)
}

pub fn decode(bytes: &[u8], count: usize) -> Result<Vec<u32>> {
    if bytes.len() < 36 {
        return Err("short ANS header");
    }
    let mut lookup = [0u32; 1024];
    let mut sum = 0;
    for i in 0..16 {
        let f = if i == 15 {
            SCALE - sum
        } else {
            u32::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
        };
        if sum + f > SCALE {
            return Err("invalid ANS model");
        }
        for (off, entry) in lookup[sum as usize..(sum + f) as usize]
            .iter_mut()
            .enumerate()
        {
            *entry = (f << 14) | ((off as u32) << 4) | i as u32;
        }
        sum += f;
    }
    let mut state = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
    if !(LOWER..LOWER * 256).contains(&state) {
        return Err("invalid ANS initial state");
    }
    let len = usize::from(u16::from_le_bytes([bytes[34], bytes[35]]));
    let (stack, bypass) = bytes[36..].split_at_checked(len).ok_or("short ANS stack")?;
    let mut consumed = 0;
    let mut bits = Reader {
        bytes: bypass,
        pos: 0,
    };
    let mut out = vec![0; count];

    for group in out.chunks_mut(256) {
        let k = bits.get(5)?;
        if k > 29 {
            return Err("invalid ANS group scale");
        }
        let base = 3u64 << k;
        let mut recent = base;
        for x in group {
            let k = adaptive_width(recent * 7 + base);
            let slot = state & 1023;
            let entry = lookup[slot as usize];
            let sym = entry & 15;
            state = (entry >> 14) * (state >> 10) + ((entry >> 4) & 1023);
            state = renormalize(state, stack, &mut consumed)?;
            let lo = bits.get(k)?;
            let mut q = sym;
            if sym == 15 {
                let n = bits.rice(0)?;
                if n > 30 {
                    return Err("invalid ANS escape");
                }
                q = 14 + (1 << n) + bits.get(n)?;
            }
            if q > u32::MAX >> k {
                return Err("invalid ANS quotient");
            }
            *x = (q << k) | lo;
            recent = (recent * 7 + u64::from(*x) + 4) >> 3;
        }
    }
    if state != LOWER || consumed != stack.len() {
        return Err("invalid ANS terminal state");
    }
    bits.finish()?;
    Ok(out)
}

// Centered mean absolute reference innovation divided by its group mean (Q8).
// The entire reference channel is already available at decode time.
