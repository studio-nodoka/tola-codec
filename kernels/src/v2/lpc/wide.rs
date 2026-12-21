//! Exact 64-bit FIR subtraction for samples or coefficients too large for
//! a narrow accumulator. Work backwards so each window sees the input PCM.
//! Return the length of the prefix left to the scalar warm-up loop.
use super::Filter;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn subtract<const N: usize>(f: &Filter, samples: &mut [i32]) -> usize {
    use std::arch::x86_64::*;
    let mut end = samples.len();
    let count = _mm_cvtsi32_si128(i32::from(f.shift));
    let limit = _mm256_set1_epi64x(1i64 << (28 + f.shift));
    let lower = _mm256_sub_epi64(_mm256_setzero_si256(), limit);
    let upper = _mm256_sub_epi64(limit, _mm256_set1_epi64x(1));
    let narrow = |sum| {
        // Clamp before shifting. Only the low 32 bits of the shifted
        // result survive, so a logical shift retains all required sign bits.
        let x = _mm256_blendv_epi8(sum, lower, _mm256_cmpgt_epi64(lower, sum));
        let x = _mm256_blendv_epi8(x, upper, _mm256_cmpgt_epi64(x, upper));
        _mm256_srl_epi64(x, count)
    };
    let taps = &f.taps[..N];
    while end >= N + 8 {
        let i = end - 8;
        let mut even = _mm256_setzero_si256();
        let mut odd = even;
        // SAFETY: every 8-sample window lies within [i - N, end).
        // All history reads finish before this batch is overwritten.
        unsafe {
            let src = samples.as_ptr().add(i - N);
            for (j, &tap) in taps.iter().enumerate() {
                let t = _mm256_set1_epi32(i32::from(tap));
                let x = _mm256_loadu_si256(src.add(j).cast());
                even = _mm256_add_epi64(even, _mm256_mul_epi32(x, t));
                odd = _mm256_add_epi64(odd, _mm256_mul_epi32(_mm256_srli_epi64::<32>(x), t));
            }
            let pred =
                _mm256_blend_epi32::<0xaa>(narrow(even), _mm256_slli_epi64::<32>(narrow(odd)));
            let dst = samples.as_mut_ptr().add(i).cast();
            _mm256_storeu_si256(dst, _mm256_sub_epi32(_mm256_loadu_si256(dst), pred));
        }
        end = i;
    }
    end
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn subtract<const N: usize>(f: &Filter, samples: &mut [i32]) -> usize {
    use std::arch::aarch64::*;
    let mut end = samples.len();
    let count = vdupq_n_s64(-i64::from(f.shift));
    let taps = &f.taps[..N];
    while end >= N + 8 {
        let i = end - 8;
        let mut sums = [vdupq_n_s64(0); 4];
        // SAFETY: both groups of four have N preceding samples. Load the
        // entire history before writing either half of the result.
        unsafe {
            let src = samples.as_ptr().add(i - N);
            for (j, &tap) in taps.iter().enumerate() {
                for b in 0..2 {
                    let x = vld1q_s32(src.add(j + 4 * b));
                    sums[2 * b] = vmlal_n_s32(sums[2 * b], vget_low_s32(x), i32::from(tap));
                    sums[2 * b + 1] = vmlal_high_n_s32(sums[2 * b + 1], x, i32::from(tap));
                }
            }
            for b in 0..2 {
                let lo = vshlq_s64(sums[2 * b], count);
                let hi = vshlq_s64(sums[2 * b + 1], count);
                let pred = vqmovn_high_s64(vqmovn_s64(lo), hi);
                let pred = vminq_s32(
                    vmaxq_s32(pred, vdupq_n_s32(-(1 << 28))),
                    vdupq_n_s32((1 << 28) - 1),
                );
                let dst = samples.as_mut_ptr().add(i + 4 * b);
                vst1q_s32(dst, vsubq_s32(vld1q_s32(dst), pred));
            }
        }
        end = i;
    }
    end
}

#[cfg(test)]
#[test]
fn matches_wide_filter() {
    #[cfg(target_arch = "x86_64")]
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if !std::arch::is_aarch64_feature_detected!("neon") {
        return;
    }
    fn check<const N: usize>() {
        for shift in [0, 1, 7, 14] {
            let f = Filter {
                taps: (0..N).map(|i| [32767, -32768, 42, -1][i % 4]).collect(),
                shift,
            };
            for len in [N - 1, N + 7, N + 8, N + 17, 769] {
                let original: Vec<i32> = (0..len)
                    .map(|i| [8388607, -8388608, 0, -1, 10, 2, 21][i % 7])
                    .collect();
                let mut data = original.clone();
                // SAFETY: the enclosing test checks the CPU feature.
                let prefix = unsafe { subtract::<N>(&f, &mut data) };
                assert_eq!(prefix, len - len.saturating_sub(N) / 8 * 8);
                assert_eq!(data[..prefix], original[..prefix]);
                for i in prefix..len {
                    assert_eq!(data[i], original[i] - f.prediction(&original[i - N..i]));
                }
            }
        }
    }
    check::<4>();
    check::<8>();
    check::<12>();
    check::<16>();
}
