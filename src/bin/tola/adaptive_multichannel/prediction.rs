//! Adjacent predictions are independent while encoding. Accumulate several
//! outputs per tap and leave the last incomplete batch to the reference loop.
//! The integer filter wraps at 32 bits. The three fractional products must
//! wrap at 64 bits and be summed *before* dropping their bottom 16 bits.

pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn analyze<const N: usize>(
    v: &[i32],
    z: &mut [u32],
    t: &[i32; N],
    q: u32,
    extra: [i32; 3],
    signed: bool,
) -> usize {
    use std::arch::x86_64::*;
    assert!(N >= 3 && z.len() == v.len());
    let mut i = N;
    let one = _mm256_set1_epi32(1);
    let shift = _mm_cvtsi32_si128((q - 1) as i32);
    let w = extra.map(|x| _mm256_set1_epi32(x));
    // SAFETY: at batch start i >= N. Every eight-lane read and store
    // ends by i + 32, including the unaligned windows at the last tap.
    unsafe {
        while i + 32 <= v.len() {
            let mut sums = [_mm256_setzero_si256(); 4];
            let start = v.as_ptr().add(i - N);
            for (j, &tap) in t.iter().enumerate() {
                let k = _mm256_set1_epi32(tap);
                for (b, sum) in sums.iter_mut().enumerate() {
                    let x = _mm256_loadu_si256(start.add(j + 8 * b).cast());
                    *sum = _mm256_add_epi32(*sum, _mm256_mullo_epi32(x, k));
                }
            }
            for sum in sums {
                let load = |d| _mm256_loadu_si256(v.as_ptr().add(i - d).cast());
                let prev = [load(3), load(2), load(1)];
                let mut even = _mm256_setzero_si256();
                let mut odd = even;
                for j in 0..3 {
                    even = _mm256_add_epi64(even, _mm256_mul_epi32(prev[j], w[j]));
                    odd = _mm256_add_epi64(
                        odd,
                        _mm256_mul_epi32(_mm256_srli_epi64::<32>(prev[j]), w[j]),
                    );
                }
                let frac = _mm256_blend_epi32::<0xaa>(
                    _mm256_srli_epi64::<16>(even),
                    _mm256_slli_epi64::<16>(odd),
                );
                let twice = _mm256_sra_epi32(_mm256_add_epi32(sum, frac), shift);
                let delta = _mm256_sub_epi32(prev[2], prev[1]);
                let base =
                    _mm256_add_epi32(prev[0], _mm256_mullo_epi32(delta, _mm256_set1_epi32(3)));
                let pred =
                    _mm256_add_epi32(base, _mm256_srai_epi32::<1>(_mm256_add_epi32(twice, one)));
                let mut err = _mm256_sub_epi32(load(0), pred);
                if !signed {
                    let flip = _mm256_sub_epi32(_mm256_and_si256(twice, one), one);
                    err = _mm256_sub_epi32(_mm256_xor_si256(err, flip), flip);
                }
                let code =
                    _mm256_xor_si256(_mm256_slli_epi32::<1>(err), _mm256_srai_epi32::<31>(err));
                _mm256_storeu_si256(z.as_mut_ptr().add(i).cast(), code);
                i += 8;
            }
        }
    }
    i
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// The same fractional correction and rounding must be used in both directions.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
pub(super) unsafe fn estimate(
    prev: [int32x4_t; 3],
    sum: int32x4_t,
    extra: [i32; 3],
    shift: int32x4_t,
) -> (int32x4_t, int32x4_t) {
    let mut lo = vdupq_n_s64(0);
    let mut hi = lo;
    for j in 0..3 {
        lo = vmlal_n_s32(lo, vget_low_s32(prev[j]), extra[j]);
        hi = vmlal_high_n_s32(hi, prev[j], extra[j]);
    }
    let frac = vshrn_high_n_s64::<16>(vshrn_n_s64::<16>(lo), hi);
    let twice = vshlq_s32(vaddq_s32(sum, frac), shift);
    let base = vmlaq_n_s32(prev[0], vsubq_s32(prev[2], prev[1]), 3);
    let pred = vaddq_s32(base, vrshrq_n_s32::<1>(twice));
    (pred, twice)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn analyze<const N: usize>(
    v: &[i32],
    z: &mut [u32],
    t: &[i32; N],
    q: u32,
    extra: [i32; 3],
    signed: bool,
) -> usize {
    assert!(N >= 3 && z.len() == v.len());
    let mut i = N;
    let shift = vdupq_n_s32(1 - q as i32);
    let one = vdupq_n_s32(1);
    // SAFETY: i >= N and each full batch has four groups of four
    // samples. The oldest tap reads i - N, the newest output is i + 15.
    unsafe {
        while i + 16 <= v.len() {
            let mut sums = [vdupq_n_s32(0); 4];
            let start = v.as_ptr().add(i - N);
            for (j, &tap) in t.iter().enumerate() {
                for (b, sum) in sums.iter_mut().enumerate() {
                    *sum = vmlaq_n_s32(*sum, vld1q_s32(start.add(j + 4 * b)), tap);
                }
            }
            for sum in sums {
                let load = |d| vld1q_s32(v.as_ptr().add(i - d));
                let prev = [load(3), load(2), load(1)];
                let (pred, twice) = estimate(prev, sum, extra, shift);
                let mut err = vsubq_s32(load(0), pred);
                if !signed {
                    let flip = vsubq_s32(vandq_s32(twice, one), one);
                    err = vsubq_s32(veorq_s32(err, flip), flip);
                }
                let code = veorq_s32(vshlq_n_s32::<1>(err), vshrq_n_s32::<31>(err));
                vst1q_u32(z.as_mut_ptr().add(i), vreinterpretq_u32_s32(code));
                i += 4;
            }
        }
    }
    i
}
