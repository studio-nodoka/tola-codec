//! Each of 32 independent streams starts with a literal history. For a bank
//! response, split the prediction into a short impulse evaluated every bit
//! and a smooth tail evaluated every byte. Interpolate the last part using
//! eight neighboring values. Only committed history enters either sum.

#[path = "adapt.rs"]
mod adapt;
pub use adapt::{LEN, select};
const HISTORY: usize = 128;
const WIDTH: usize = 32;
const BITS: usize = 64;
// Seven bytes of zero prefix let add() use one fixed-width vector update.
const ROW: usize = 56 + 256 + BITS;
const FULL: u32 = 1 << 28;
pub struct Model {
    #[cfg(all(target_arch = "x86_64", not(feature = "portable-dsd")))]
    vector: bool,
    #[cfg(all(not(feature = "portable-dsd"), any(target_arch = "x86_64", target_arch = "aarch64")))]
    simd: bool,
    trails: Vec<[i16; ROW]>,
    impulse: [i16; 256],
    far: Vec<[i32; 144]>,
    kernel: [[f32; 8]; 8],
    chance: std::borrow::Cow<'static, [u16]>,
}
impl Model {
    pub fn new(rate: u32, record: &[u8]) -> Self {
        let bank = match rate {
            2822400 => 0,
            5644800 => 1,
            11289600 => 2,
            _ => panic!("expected DSD64 to DSD256"),
        };
        let data = include_bytes!("blend.bin");
        let kernel = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let pos = 32 * i + 4 * j;
                f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) / 64.
            })
        });
        let seed = if record.is_empty() {
            &data[256 + 12800 * bank..]
        } else {
            assert_eq!(record.len(), LEN);
            record
        };
        let get = |i: usize| i16::from_le_bytes([seed[2 * i], seed[2 * i + 1]]);
        let impulse: [i16; 256] = std::array::from_fn(get);
        let mut trails = vec![[0i16; ROW]; 256];
        for (byte, line) in trails.iter_mut().enumerate() {
            for j in 0..8 {
                let s = if byte & (1 << j) != 0 { 1i16 } else { -1 };
                for (v, &k) in line[56 + 1 + j..].iter_mut().zip(&impulse) {
                    *v = v.wrapping_add(s.wrapping_mul(k));
                }
            }
        }
        // Row k summarizes eight contributions to the knot k bytes ahead.
        let mut far = vec![[0i32; 144]; 256];
        for (b, row) in far.iter_mut().enumerate() {
            for j in 0..8 {
                let sign: i32 = if b & (1 << j) != 0 { 1 } else { -1 };
                for k in 1..=128 {
                    let p = 512 + 4 * (8 * k - 1 - j);
                    row[k] = row[k].wrapping_add(
                        (sign as i32)
                            .wrapping_mul(i32::from_le_bytes(seed[p..p + 4].try_into().unwrap())),
                    );
                }
            }
        }
        // The fixed banks use 10 prior bits and a 5-bit score.
        // A recording-specific bank uses the current and third-prior scores.
        // Static banks already include the guard needed by the final 32-bit gather.
        static BANKS: [[u16; 32769]; 3] = {
            let src = include_bytes!("chance.bin");
            let mut data = [[0; 32769]; 3];
            let mut i = 0;
            while i < 3 * 32768 {
                data[i / 32768][i % 32768] = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
                i += 1;
            }
            data
        };
        let chance = if record.is_empty() {
            std::borrow::Cow::Borrowed(&BANKS[bank][..])
        } else {
            let mut table = Vec::with_capacity(4097);
            for i in 0..4096 {
                table.push(get(i + 2304) as u16)
            }
            table.push(0);
            std::borrow::Cow::Owned(table)
        };
        Self {
            #[cfg(all(target_arch = "x86_64", not(feature = "portable-dsd")))]
            vector: has_vector_dsd(),
            #[cfg(all(not(feature = "portable-dsd"), any(target_arch = "x86_64", target_arch = "aarch64")))]
            simd: simd::available(),
            trails,
            impulse,
            chance,
            far,
            kernel,
        }
    }
}
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct State {
    #[allow(dead_code)] // Only the native vector path advances an explicit queue.
    queue: [[i32; 32]; 4],
    prev: [f32; 8],
}
#[inline(always)]
fn add(m: &Model, s: &mut [i16; BITS], k: usize, b: u8) {
    let row = unsafe { m.trails.get_unchecked(b as usize) };
    for j in 0..BITS {
        s[j] = s[j].wrapping_add(row[j + 56 - 8 * k]);
    }
}
#[cold]
fn carry(out: &mut [u8]) {
    for digit in out.chunks_exact_mut(2).rev() {
        let increment = u16::from_le_bytes([digit[0], digit[1]]).wrapping_add(1);
        digit.copy_from_slice(&increment.to_le_bytes());
        if increment != 0 {
            return;
        }
    }
    unreachable!()
}
fn put(out: &mut Vec<u8>, low: &mut u32, begin: usize) {
    if *low >= FULL {
        carry(&mut out[begin..]);
    }
    out.extend_from_slice(&((*low >> 12) as u16).to_le_bytes());
    *low = (*low & 4095) << 16;
}
fn compress(m: &Model, src: &[u8], out: &mut Vec<u8>, literal: bool) {
    if m.chance.len() == 4097 {
        compress_inner::<false>(m, src, out, literal)
    } else {
        compress_inner::<true>(m, src, out, literal)
    }
}
fn compress_inner<const PREFIX: bool>(m: &Model, src: &[u8], out: &mut Vec<u8>, literal: bool) {
    if literal {
        out.extend_from_slice(&src[..HISTORY]);
    }
    let begin = out.len();
    // The interval uses 28 bits and emits little-endian 16-bit digits.
    // Propagate a carry only through the current stream's digits.
    let mut span = FULL - 1;
    let mut low = 0u32;
    let mut delay = [0i16; 3];
    let mut memory = State::default();
    for at in (HISTORY..src.len()).step_by(BITS / 8) {
        let mut s = scores(m, &src[at - HISTORY..at], &mut memory, at);
        for b in 0..8 {
            add(m, &mut s, b, src[at + b]);
        }
        let mut ix = [0u16; BITS];
        if PREFIX {
            for k in 0..8 {
                let b = at + k;
                let past =
                    (src[b - 2] as u32) | ((src[b - 1] as u32) << 8) | ((src[b] as u32) << 16);
                for j in 0..8 {
                    let key = ((past >> (6 + j)) & 1023) as u16;
                    ix[k * 8 + j] = (key << 5) | ((s[k * 8 + j] >> 7) + 16).clamp(0, 31) as u16;
                }
            }
        } else {
            let mut prev = [0i16; BITS];
            prev[..3].copy_from_slice(&delay);
            prev[3..].copy_from_slice(&s[..BITS - 3]);
            delay.copy_from_slice(&s[BITS - 3..]);
            for i in 0..BITS {
                ix[i] = ((s[i] >> 5) + 64).clamp(0, 127) as u16
                    | ((((prev[i] >> 8) + 16).clamp(0, 31) as u16) << 7);
            }
        }
        let bits = u64::from_le_bytes(src[at..at + 8].try_into().unwrap());
        for (i, t) in ix.into_iter().enumerate() {
            // The two index layouts are bounded by their matching model lengths.
            let p = unsafe { *m.chance.get_unchecked(t as usize) } as u32;
            let cut = ((span >> 8) * p) >> 4;
            let one = bits & (1 << i) != 0;
            low += if one { cut } else { 0 };
            span = if one { span - cut } else { cut };
            if span < 4096 {
                span <<= 16;
                put(out, &mut low, begin);
            }
        }
    }
    // A normalized interval contains at least 4096 values. The first
    // multiple of 4096 inside it needs only the high 16 bits on disk.
    // Carry into any earlier digits before writing that final word.
    low = (low + 4095) & !4095;
    put(out, &mut low, begin);
}
pub fn encode(m: &Model, src: &[u8], carry: &[u8]) -> Option<Vec<u8>> {
    let n = src.len() / WIDTH;
    if n < HISTORY {
        return None;
    }
    let mut out = Vec::with_capacity(src.len() / 2);
    out.resize(2 * WIDTH, 0);
    let mut part = Vec::with_capacity(n + HISTORY);
    for lane in 0..WIDTH {
        let c = lane / (WIDTH / 2);
        part.clear();
        if !carry.is_empty() {
            part.extend_from_slice(&carry[lane * HISTORY..(lane + 1) * HISTORY]);
        }
        let seed = part.len();
        let start = (lane % (WIDTH / 2)) * n;
        while part.len() < n + seed {
            let i = start + part.len() - seed;
            let pos = 8192 * (i / 4096) + c * 4096 + i % 4096;
            let count = (n + seed - part.len()).min(4096 - i % 4096);
            part.extend_from_slice(&src[pos..pos + count]);
        }
        let begin = out.len();
        compress(m, &part, &mut out, seed == 0);
        let len = out.len() - begin;
        if len > u16::MAX as usize - 2 {
            return None;
        }
        out[lane * 2..lane * 2 + 2].copy_from_slice(&(len as u16).to_le_bytes());
        if out.len() >= src.len() {
            return None;
        }
    }
    Some(out)
}

#[path = "portable.rs"]
mod portable;
#[cfg(all(target_arch = "x86_64", not(feature = "portable-dsd")))]
#[path = "vector.rs"]
mod vector;

#[cfg(all(not(feature = "portable-dsd"), any(target_arch = "x86_64", target_arch = "aarch64")))]
#[path = "simd.rs"]
mod simd;

// Decide once per recording. Keep the wide implementation first.
// Every feature enabled on either entry point must be available to the OS.
#[cfg(all(target_arch = "x86_64", not(feature = "portable-dsd")))]
fn has_vector_dsd() -> bool {
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vbmi2")
}

#[inline]
fn scores(m: &Model, buf: &[u8], state: &mut State, at: usize) -> [i16; BITS] {
    #[cfg(all(target_arch = "x86_64", not(feature = "portable-dsd")))]
    if m.vector {
        // SAFETY: Model::new checked the vector ISA, buf contains HISTORY bytes.
        return unsafe { vector::scores(m, buf, state, at) };
    }
    #[cfg(all(not(feature = "portable-dsd"), any(target_arch = "x86_64", target_arch = "aarch64")))]
    if m.simd {
        // SAFETY: Model::new checked AVX2 with FMA or AArch64 NEON.
        return unsafe { simd::scores(m, buf, state, at) };
    }
    portable::scores(m, buf, state, at)
}

fn restore<const PREFIX: bool>(
    m: &Model,
    src: &[u8],
    size: usize,
    carry: &[u8],
    plane: Vec<u8>,
) -> std::io::Result<Vec<u8>> {
    #[cfg(all(target_arch = "x86_64", not(feature = "portable-dsd")))]
    if m.vector {
        // SAFETY: Model::new checked the vector ISA. decode validated all lane lengths.
        return unsafe { vector::restore::<PREFIX>(m, src, size, carry, plane) };
    }
    portable::restore::<PREFIX>(m, src, size, carry, plane)
}

// The omitted low word is logically zero. Restore it once per lane,
// outside the hot loop. Validate all lane boundaries before SIMD reads.
pub fn decode(
    m: &Model,
    src: &mut Vec<u8>,
    size: usize,
    carry: &[u8],
    plane: Vec<u8>,
) -> std::io::Result<Vec<u8>> {
    let bad = || std::io::Error::from(std::io::ErrorKind::InvalidData);
    if src.len() < 64 || src.len() >= size {
        return Err(bad());
    }
    let mut end = src.len();
    src.resize(end + 64, 0);
    let min = if carry.is_empty() { HISTORY + 2 } else { 2 };
    for i in (0..32).rev() {
        let len = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as usize;
        if len % 2 != 0 || len < min || len > 65532 || len + 64 > end {
            return Err(bad());
        }
        let start = end - len;
        let dest = start + i * 2;
        if i > 0 {
            src.copy_within(start..end, dest)
        }
        src[dest + len..dest + len + 2].fill(0);
        src[2 * i..2 * i + 2].copy_from_slice(&((len + 2) as u16).to_le_bytes());
        end = start;
    }
    if end != 64 {
        return Err(bad());
    }
    if m.chance.len() == 4097 {
        restore::<false>(m, src, size, carry, plane)
    } else {
        restore::<true>(m, src, size, carry, plane)
    }
}

// Scalar range decoder, also used to reconstruct just the requested
// channel pair when the other thirty lanes are irrelevant to a seek.
fn decode_lane<const PREFIX: bool>(m: &Model, src: &[u8], buf: &mut [u8]) -> std::io::Result<()> {
    let bad = super::invalid;
    let mut code = super::word(src).rotate_left(16);
    let mut pos = 4;
    let mut span = FULL - 1;
    let mut delay = [0i16; 3];
    let mut state = State::default();
    let mut bits = u16::from_le_bytes([buf[HISTORY - 2], buf[HISTORY - 1]]);
    for at in (HISTORY..buf.len()).step_by(8) {
        let mut s = scores(m, &buf[at - HISTORY..at], &mut state, at);
        for k in 0..8 {
            let mut byte = 0u8;
            let mut bias = 0i16;
            let mut v = [0i16; 8];
            for j in 0..8 {
                v[j] = s[k * 8 + j].wrapping_add(bias);
                bias = bias.wrapping_sub(m.impulse[j]);
            }
            for j in 0..8 {
                let h = v[j];
                let idx = if PREFIX {
                    ((bits as usize >> 6) << 5) | ((h >> 7) + 16).clamp(0, 31) as usize
                } else {
                    let idx = ((h >> 5) + 64).clamp(0, 127) as usize
                        | ((((delay[0] >> 8) + 16).clamp(0, 31) as usize) << 7);
                    delay = [delay[1], delay[2], h];
                    idx
                };
                let cut = ((span >> 8) * m.chance[idx] as u32) >> 4;
                let one = code >= cut << 4;
                if one {
                    code -= cut << 4;
                    span -= cut;
                    byte |= 1 << j;
                    for (i, x) in v[j + 1..].iter_mut().enumerate() {
                        *x = x.wrapping_add(m.impulse[i].wrapping_mul(2));
                    }
                } else {
                    span = cut
                }
                bits = (bits >> 1) | ((one as u16) << 15);
                if span < 4096 {
                    let p = src.get(pos..pos + 2).ok_or_else(bad)?;
                    code = (code << 16) | u16::from_le_bytes([p[0], p[1]]) as u32;
                    span <<= 16;
                    pos += 2;
                }
            }
            buf[at + k] = byte;
            add(m, &mut s, k, byte);
        }
    }
    if pos != src.len() || code >= 65536 {
        return Err(bad());
    }
    Ok(())
}

// A seek to one group needs two lanes. Check the directory for all lanes,
// but reconstruct just these two, keeping only their histories.
pub(super) fn seek_pair(
    m: &Model,
    data: &[u8],
    lane: usize,
    hist: &[u8],
    plane: &mut Vec<u8>,
) -> std::io::Result<()> {
    let bad = super::invalid;
    if data.len() < 64 {
        return Err(bad());
    }
    let seed = if hist.is_empty() { 128 } else { 0 };
    plane.resize(2 * (4096 + 128), 0);
    let mut tape = Vec::new();
    let mut offset = 64;
    for i in 0..32 {
        let len = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]) as usize;
        if len < seed + 2 || len % 2 != 0 || len > 65532 || offset + len > data.len() {
            return Err(bad());
        }
        if i % 16 == lane {
            let ch = i / 16;
            let buf = &mut plane[ch * 4224..][..4224];
            let mut at = offset;
            if seed > 0 {
                buf[128..256].copy_from_slice(&data[at..at + 128]);
                at += 128;
            } else {
                buf[..128].copy_from_slice(&hist[ch * 128..ch * 128 + 128]);
            }
            tape.clear();
            tape.extend_from_slice(&data[at..offset + len]);
            tape.extend_from_slice(&[0, 0]);
            let buf = &mut buf[seed..];
            if m.chance.len() == 4097 {
                decode_lane::<false>(m, &tape, buf)?
            } else {
                decode_lane::<true>(m, &tape, buf)?
            }
        }
        offset += len;
    }
    if offset != data.len() {
        return Err(bad());
    }
    Ok(())
}
