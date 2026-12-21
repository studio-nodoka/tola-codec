//! A worker can unpack the next stereo packet over the previous residuals.
//! No state from the old samples is used to make prediction decisions.
use crate::Result;
use std::cell::Cell;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod packed24;

type Lanes = (Vec<i32>, Vec<i32>);
thread_local! {
    static SCRATCH: Cell<Lanes> = const { Cell::new((Vec::new(), Vec::new())) };
}

pub fn recycle(left: Vec<i32>, right: Vec<i32>) {
    SCRATCH.set((left, right));
}

// A stereo24 frame occupies six bytes. After each group of eight we have
// consumed 48 bytes but replaced only 32 of them, so writes stay behind reads.
fn unpack24(x: &mut [i32], y: &mut [i32]) -> i32 {
    assert_eq!(x.len(), (y.len() * 3).div_ceil(2));
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let (i, mut grid) = (0usize, 0);
    #[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", not(target_feature = "avx512bw"))))]
    let (i, mut grid) = if packed24::available() {
        let p = x.as_mut_ptr();
        // SAFETY: x holds the complete input and each store follows its load.
        let (bits, _) = unsafe { packed24::unpack::<false>(p.cast(), p, y) };
        (y.len() / 8 * 8, bits)
    } else {
        (0, 0)
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    let (i, mut grid) = {
        let mut i = 0;
        use std::arch::x86_64::*;
        // SAFETY: each eight-frame group has exactly 12 readable i32s and
        // eight writable slots per lane. The masked load skips its final
        // four dwords. Both stores follow the entire load.
        unsafe {
            // Each group of three words contains L0 L1 | L2 R0 | R1 R2.
            // Gather overlapping 32-bit pairs, then sign-extend both lanes.
            #[rustfmt::skip]
            let order = _mm512_set_epi16(
                23,22,20,19,17,16,14,13,11,10,8,7,5,4,2,1,
                22,21,19,18,16,15,13,12,10, 9,7,6,4,3,1,0,
            );
            let mut bits = _mm256_setzero_si256();
            while i + 8 <= y.len() {
                let raw = _mm512_maskz_loadu_epi32(0xfff, x.as_ptr().add(i / 2 * 3));
                let packed = _mm512_permutexvar_epi16(order, raw);
                let l =
                    _mm256_srai_epi32::<8>(_mm256_slli_epi32::<8>(_mm512_castsi512_si256(packed)));
                let r = _mm256_srai_epi32::<8>(_mm512_extracti64x4_epi64::<1>(packed));
                _mm256_storeu_si256(x.as_mut_ptr().add(i).cast(), l);
                _mm256_storeu_si256(y.as_mut_ptr().add(i).cast(), r);
                bits = _mm256_or_si256(bits, _mm256_or_si256(l, r));
                i += 8;
            }
            let mut lanes = [0i32; 8];
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), bits);
            (i, lanes.into_iter().fold(0, |a, b| a | b))
        }
    };
    // SAFETY: all slots are initialized and all bit patterns are valid i32.
    let raw = unsafe {
        std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(x))
    };
    for (j, right) in y.iter_mut().enumerate().skip(i) {
        let bytes = &raw[6 * j..6 * j + 6];
        let left = crate::sample(&bytes[..3]);
        *right = crate::sample(&bytes[3..]);
        grid |= left | *right;
        raw[4 * j..4 * j + 4].copy_from_slice(&left.to_ne_bytes());
    }
    grid
}

#[cfg(tola_file)]
pub fn read(
    count: usize,
    width: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<(u32, bool, Vec<i32>, Vec<i32>)> {
    debug_assert!(matches!(width, 2 | 3));
    let (mut left, mut right) = SCRATCH.take();
    let bytes = count * 2 * width;
    left.resize(bytes.div_ceil(4), 0);
    right.resize(count, 0);
    // SAFETY: the rounded-up initialized allocation covers all requested
    // bytes. No sample is read before the supplied reader writes it.
    let raw = unsafe { std::slice::from_raw_parts_mut(left.as_mut_ptr().cast(), bytes) };
    fill(raw)?;
    if (8192..=131072).contains(&count) {
        // The last predictor block is padded but the input is not.
        // Stream the padding into the checksum through a shared zero page.
        static ZEROS: [u8; 8192 * 6] = [0; 8192 * 6];
        CHECKS.set(std::array::from_fn(|i| {
            let n = 2048 * 2 * width;
            let at = i * n;
            let bytes = n;
            let valid = &raw[at.min(raw.len())..(at + bytes).min(raw.len())];
            if valid.len() == bytes {
                return checksum(valid);
            }
            let mut hash = crc32fast::Hasher::new();
            hash.update(valid);
            hash.update(&ZEROS[..bytes - valid.len()]);
            hash.finalize()
        }));
    }
    if width == 2 {
        for (x, y) in left.iter_mut().zip(&mut right) {
            let word = i32::from_le(*x);
            *x = i32::from(word as i16);
            *y = word >> 16;
        }
        return Ok((0, false, left, right));
    }
    let shift = unpack24(&mut left, &mut right).trailing_zeros().min(23);
    left.truncate(count);
    let mut wide = false;
    for v in left.iter_mut().chain(&mut right) {
        *v >>= shift;
        wide |= v.unsigned_abs() > 32768;
    }
    Ok((shift, wide, left, right))
}

#[cfg(tola_file)]
thread_local! {
    pub(crate) static CHECKS: Cell<[u32;64]> = const { Cell::new([0;64]) };
    static OUT: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}

#[cfg(not(tola_file))]
pub fn read(
    count: usize,
    width: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<(u32, bool, Vec<i32>, Vec<i32>)> {
    debug_assert!(matches!(width, 2 | 3));
    let (mut left, mut right) = SCRATCH.take();
    let bytes = count * 2 * width;
    left.resize(bytes.div_ceil(4), 0);
    right.resize(count, 0);
    // SAFETY: the rounded-up initialized allocation covers all requested
    // bytes. No sample is read before the supplied reader writes it.
    fill(unsafe { std::slice::from_raw_parts_mut(left.as_mut_ptr().cast(), bytes) })?;
    if width == 2 {
        for (x, y) in left.iter_mut().zip(&mut right) {
            let word = i32::from_le(*x);
            *x = i32::from(word as i16);
            *y = word >> 16;
        }
        return Ok((0, false, left, right));
    }
    let shift = unpack24(&mut left, &mut right).trailing_zeros().min(23);
    left.truncate(count);
    let mut wide = false;
    for v in left.iter_mut().chain(&mut right) {
        *v >>= shift;
        wide |= v.unsigned_abs() > 32768;
    }
    Ok((shift, wide, left, right))
}

#[cfg(not(tola_file))]
thread_local! {
    static OUT: Cell<Vec<u8>> = const { Cell::new(Vec::new()) };
}
pub(crate) fn swap_output(mut out: Vec<u8>) {
    out.clear();
    OUT.set(out);
}
#[cfg(tola_file)]
pub(crate) fn output(size: usize) -> Vec<u8> {
    let mut out = OUT.take();
    // A full packet can temporarily require up to two output bytes per
    // pair token, in addition to low bits, model, refinement and escapes.
    // Keep the same allocation across model changes. Vec may still grow.
    out.reserve(if size >= 3 * 131072 {
        size.max(1048576)
    } else {
        size
    });
    out
}

// Borrow the worker's output allocation until both channel arrays are
// populated. Each half of the input overwrites the same 384 KiB range.
#[cfg(tola_file)]
pub(crate) fn read24(
    mut fill: impl FnMut(usize, &mut [u8]) -> Result<()>,
) -> Result<(u32, bool, Vec<i32>, Vec<i32>)> {
    const HALF: usize = 65536;
    const PAGE: usize = 2048 * 6;
    let mut raw = output(2 * HALF * 5);
    raw.resize(HALF * 6, 0);
    let (mut left, mut right) = SCRATCH.take();
    left.resize(2 * HALF, 0);
    right.resize(2 * HALF, 0);
    let mut checks = [0; 64];
    let mut peak = 0;
    let mut grid = 0;
    for part in 0..2 {
        fill(part * raw.len(), &mut raw)?;
        for (i, chunk) in raw.chunks_exact(PAGE).enumerate() {
            let ix = part * 32 + i;
            checks[ix] = checksum(chunk);
        }
        let at = part * HALF;
        let (bits, max) = read_half(&raw, &mut left[at..at + HALF], &mut right[at..at + HALF]);
        grid |= bits;
        peak = peak.max(max);
    }
    CHECKS.set(checks);
    swap_output(raw);
    let shift = grid.trailing_zeros().min(23);
    // Full-depth PCM needs no second pass through the two 512 KiB lanes.
    if shift == 0 {
        return Ok((0, peak > 32768, left, right));
    }
    let mut wide = false;
    for v in left.iter_mut().chain(&mut right) {
        *v >>= shift;
        wide |= v.unsigned_abs() > 32768;
    }
    Ok((shift, wide, left, right))
}
#[cfg(tola_file)]
fn read_half(raw: &[u8], x: &mut [i32], y: &mut [i32]) -> (i32, i32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx2") {
        // SAFETY: unpack_half checks the lane and source sizes before loading.
        return unsafe { unpack_half(raw, x, y) };
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if packed24::available() {
        assert!(x.len() == y.len() && x.len() % 8 == 0 && raw.len() == x.len() * 6);
        // SAFETY: separate buffers cover the checked number of full frames.
        return unsafe { packed24::unpack::<true>(raw.as_ptr(), x.as_mut_ptr(), y) };
    }
    let (mut bits, mut peak) = (0, 0);
    for (frame, (l, r)) in raw.chunks_exact(6).zip(x.iter_mut().zip(y)) {
        *l = i32::from_le_bytes([0, frame[0], frame[1], frame[2]]) >> 8;
        *r = i32::from_le_bytes([0, frame[3], frame[4], frame[5]]) >> 8;
        bits |= *l | *r;
        peak = peak.max(l.abs()).max(r.abs());
    }
    (bits, peak)
}
#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx2")]
unsafe fn unpack_half(bytes: &[u8], x: &mut [i32], y: &mut [i32]) -> (i32, i32) {
    use std::arch::x86_64::*;
    assert!(x.len() == y.len() && bytes.len() == x.len() * 6 && x.len() % 8 == 0);
    // SAFETY: each load consumes exactly 48 bytes (12 active lanes).
    // Both stores have eight available dwords, including on the last step.
    unsafe {
        #[rustfmt::skip]
        let order=_mm512_set_epi16(
            23,22,20,19,17,16,14,13,11,10,8,7,5,4,2,1,
            22,21,19,18,16,15,13,12,10,9,7,6,4,3,1,0);
        let mut bits = _mm256_setzero_si256();
        let mut peak = bits;
        for i in (0..x.len()).step_by(8) {
            let raw = _mm512_maskz_loadu_epi32(0xfff, bytes.as_ptr().add(6 * i).cast());
            let packed = _mm512_permutexvar_epi16(order, raw);
            let l = _mm256_srai_epi32::<8>(_mm256_slli_epi32::<8>(_mm512_castsi512_si256(packed)));
            let r = _mm256_srai_epi32::<8>(_mm512_extracti64x4_epi64::<1>(packed));
            _mm256_storeu_si256(x.as_mut_ptr().add(i).cast(), l);
            _mm256_storeu_si256(y.as_mut_ptr().add(i).cast(), r);
            bits = _mm256_or_si256(bits, _mm256_or_si256(l, r));
            peak = _mm256_max_epi32(
                peak,
                _mm256_max_epi32(_mm256_abs_epi32(l), _mm256_abs_epi32(r)),
            );
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), bits);
        let union = lanes.into_iter().fold(0, |a, b| a | b);
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), peak);
        (union, lanes.into_iter().max().unwrap())
    }
}

// A full stereo packet is exactly 64 equal-length checksum units. Advance
// the accumulated CRC by one unit, then XOR the next unit CRC. The shift
// is linear over bits, so four byte tables suffice for each PCM width.
#[cfg(tola_file)]
pub(crate) fn packet_crc(width: usize) -> u32 {
    type Shift = [[u32; 256]; 4];
    static TABLES: [std::sync::OnceLock<Shift>; 2] = [const { std::sync::OnceLock::new() }; 2];
    let table = TABLES[width - 2].get_or_init(|| {
        let suffix = crc32fast::Hasher::new_with_initial_len(0, (2048 * 2 * width) as u64);
        std::array::from_fn(|byte| {
            let mut lut = [0; 256];
            for bit in 0..8 {
                let mut h = crc32fast::Hasher::new_with_initial_len(1 << (byte * 8 + bit), 1);
                h.combine(&suffix);
                let v = h.finalize();
                for i in 0..1 << bit {
                    lut[i + (1 << bit)] = v ^ lut[i];
                }
            }
            lut
        })
    });
    CHECKS.get().into_iter().fold(0u32, |crc, next| {
        let [a, b, c, d] = crc.to_le_bytes();
        next ^ table[0][a as usize]
            ^ table[1][b as usize]
            ^ table[2][c as usize]
            ^ table[3][d as usize]
    })
}

// Fold 256 input bytes at a time, leaving the ordinary CRC implementation
// to finalize one block. With LSB-first input, multiplying a 64-bit half by
// a reversed x^(distance + 63) shifts its contribution by distance bits.
// The upper half starts 64 bits later. Reduce powers in the IEEE field.
#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
const fn factor(n: usize) -> u64 {
    let mut i = 0;
    let mut x = 1u32;
    while i < n {
        x = (x << 1) ^ if x >> 31 == 1 { 0x04c11db7 } else { 0 };
        i += 1;
    }
    (x as u64).reverse_bits()
}

#[cfg(tola_file)]
pub(crate) fn checksum(data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if data.len() >= 4096 && data.len().is_multiple_of(256)
        && is_x86_feature_detected!("vpclmulqdq") && is_x86_feature_detected!("avx512f")
    {
        // SAFETY: both required features are present and all blocks are complete.
        return unsafe { checksum_vector(data) };
    }
    crc32fast::hash(data)
}

#[cfg(all(tola_file, target_arch = "x86_64"))]
#[target_feature(enable = "vpclmulqdq,avx512f")]
unsafe fn checksum_vector(data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    const LO: i64 = factor(2048 + 63) as i64;
    const HI: i64 = factor(2048 - 1) as i64;
    let mut tail = [0u8; 256];
    // SAFETY: runtime-checked VPCLMULQDQ and AVX-512F. Each block
    // contains four nonoverlapping 64-byte spans, including the last.
    unsafe {
        let mut chunks = data.as_chunks::<256>().0.iter();
        let first = chunks.next().unwrap();
        let k = _mm512_setr_epi64(LO, HI, LO, HI, LO, HI, LO, HI);
        let mut state: [_; 4] =
            std::array::from_fn(|i| _mm512_loadu_si512(first.as_ptr().add(i * 64).cast()));
        let init = _mm512_maskz_set1_epi32(1, -1);
        state[0] = _mm512_xor_si512(state[0], init);
        for block in chunks {
            for (j, v) in state.iter_mut().enumerate() {
                let lo = _mm512_clmulepi64_epi128::<0x00>(*v, k);
                let hi = _mm512_clmulepi64_epi128::<0x11>(*v, k);
                let x = _mm512_loadu_si512(block.as_ptr().add(64 * j).cast());
                *v = _mm512_ternarylogic_epi32::<0x96>(lo, hi, x);
            }
        }
        // Compensate for the initial all-ones state in crc32fast.
        state[0] = _mm512_xor_si512(state[0], init);
        for (i, v) in state.into_iter().enumerate() {
            _mm512_storeu_si512(tail.as_mut_ptr().add(i * 64).cast(), v);
        }
    }
    crc32fast::hash(&tail)
}
#[cfg(not(tola_file))]
pub(crate) fn output(size: usize) -> Vec<u8> {
    let mut out = OUT.take();
    out.reserve(size);
    out
}
