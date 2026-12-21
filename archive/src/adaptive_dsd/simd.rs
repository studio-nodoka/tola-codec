//! Eight neighboring interpolation knots share each row lookup. Keep the
//! same wrapping integer sums and fused, ordered interpolation as portable.
use super::*;

pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("neon")
    }
}

// The two windows begin at taps 124 and 128. Entries above 128 are
// zero in every far row. This lets all eight lanes start at the same
// byte even when a later knot would otherwise skip the first few bytes.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
unsafe fn knots(m: &Model, bytes: &[u8], start: usize) -> [f32; 8] {
    assert!(bytes.len() == 124 && (start == 124 || start == 128));
    // SAFETY: start - i is between 1 and 128, leaving at least eight
    // readable i32s in the 144-element row, including the zero padding.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let mut sum = _mm256_setzero_si256();
        for (i, &b) in bytes.iter().enumerate() {
            let row = m.far[b as usize].as_ptr().add(start - i);
            sum = _mm256_add_epi32(sum, _mm256_loadu_si256(row.cast()));
        }
        let mut result = [0.; 8];
        _mm256_storeu_ps(result.as_mut_ptr(), _mm256_cvtepi32_ps(sum));
        result
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut lo = vdupq_n_s32(0);
        let mut hi = lo;
        for (i, &b) in bytes.iter().enumerate() {
            let row = m.far[b as usize].as_ptr().add(start - i);
            lo = vaddq_s32(lo, vld1q_s32(row));
            hi = vaddq_s32(hi, vld1q_s32(row.add(4)));
        }
        let mut result = [0.; 8];
        vst1q_f32(result.as_mut_ptr(), vcvtq_f32_s32(lo));
        vst1q_f32(result.as_mut_ptr().add(4), vcvtq_f32_s32(hi));
        result
    }
}

#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub(super) unsafe fn scores(m: &Model, buf: &[u8], state: &mut State, at: usize) -> [i16; BITS] {
    let mut s = [0i16; BITS];
    for lag in 1..=32 {
        let start = 56 + 8 * lag;
        let row = &m.trails[buf[HISTORY - lag] as usize][start..start + BITS];
        for i in 0..BITS {
            s[i] = s[i].wrapping_add(row[i]);
        }
    }
    let mut points = [0f32; 16];
    // SAFETY: the caller checked the same CPU features as knots.
    unsafe {
        if at == HISTORY {
            state.prev = knots(m, &buf[..124], 124);
        }
        points[..8].copy_from_slice(&state.prev);
        state.prev = knots(m, &buf[4..HISTORY], 128);
        points[8..].copy_from_slice(&state.prev);
    }
    for (i, group) in s.chunks_exact_mut(8).enumerate() {
        let mut acc = [0f32; 8];
        for k in 0..8 {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = m.kernel[k][j].mul_add(points[i + 1 + k], *a);
            }
        }
        for (v, a) in group.iter_mut().zip(acc) {
            *v = v.wrapping_add(a.round_ties_even() as i32 as i16);
        }
    }
    s
}

#[cfg(test)]
#[test]
fn matches_portable_scores() {
    if !available() {
        return;
    }
    let mut seed = 17u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let bytes: Vec<_> = (0..4096).map(|_| next()).collect();
    let custom: Vec<_> = (0..LEN).map(|_| next()).collect();
    for (rate, record) in [
        (2822400, &[][..]),
        (5644800, &[]),
        (11289600, &[]),
        (2822400, custom.as_slice()),
    ] {
        let m = Model::new(rate, record);
        let mut scalar = State::default();
        let mut vector = State::default();
        for at in (HISTORY..bytes.len()).step_by(8) {
            let history = &bytes[at - HISTORY..at];
            let expected = portable::scores(&m, history, &mut scalar, at);
            // SAFETY: checked the CPU features at entry.
            let actual = unsafe { scores(&m, history, &mut vector, at) };
            assert_eq!(actual, expected);
            assert_eq!(vector.prev, scalar.prev);
        }
    }
}
