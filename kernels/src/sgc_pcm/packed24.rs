//! Eight stereo frames occupy 48 bytes. Read the entire group before
//! writing 32 bytes per channel so the left lane can reuse the input buffer.
pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        cfg!(target_endian = "little") && std::arch::is_aarch64_feature_detected!("neon")
    }
}

// SAFETY: src must cover 6 * right.len() bytes. left must hold right.len()
// i32s and either equal src or be disjoint. The caller checks available().
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn unpack<const PEAK: bool>(
    src: *const u8,
    left: *mut i32,
    right: &mut [i32],
) -> (i32, i32) {
    use std::arch::x86_64::*;
    let a = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -1, 0, 1, 2, -1, 6, 7, 8, -1, 3, 4, 5, -1, 9, 10, 11,
    ));
    let b = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -1, 4, 5, 6, -1, 10, 11, 12, -1, 7, 8, 9, -1, 13, 14, 15,
    ));
    let mut bits = _mm256_setzero_si256();
    let mut peak = bits;
    // SAFETY: within each 24-byte half, load bytes 0..16 and 8..24.
    // Shuffling drops the overlap and leaves two left and two right samples.
    unsafe {
        for (i, dst) in right.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let p = src.add(48 * i);
            let load = |k: usize| _mm_loadu_si128(p.add(k).cast());
            let x = _mm256_shuffle_epi8(_mm256_set_m128i(load(24), load(0)), a);
            let y = _mm256_shuffle_epi8(_mm256_set_m128i(load(32), load(8)), b);
            let l = _mm256_srai_epi32::<8>(_mm256_unpacklo_epi64(x, y));
            let r = _mm256_srai_epi32::<8>(_mm256_unpackhi_epi64(x, y));
            _mm256_storeu_si256(left.add(8 * i).cast(), l);
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), r);
            bits = _mm256_or_si256(bits, _mm256_or_si256(l, r));
            if PEAK {
                peak = _mm256_max_epi32(
                    peak,
                    _mm256_max_epi32(_mm256_abs_epi32(l), _mm256_abs_epi32(r)),
                );
            }
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), bits);
        let union = lanes.into_iter().fold(0, |a, b| a | b);
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), peak);
        (union, lanes.into_iter().max().unwrap())
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn unpack<const PEAK: bool>(
    src: *const u8,
    left: *mut i32,
    right: &mut [i32],
) -> (i32, i32) {
    use std::arch::aarch64::*;
    let mut bits = vdupq_n_s32(0);
    let mut peak = bits;
    // SAFETY: all three input vectors fit in one 48-byte group. The
    // out-of-range table indices insert a zero below each 24-bit sample.
    unsafe {
        let first = vld1q_u8([64, 0, 1, 2, 64, 6, 7, 8, 64, 12, 13, 14, 64, 18, 19, 20].as_ptr());
        let second = vaddq_u8(first, vdupq_n_u8(3));
        let third = vaddq_u8(first, vdupq_n_u8(24));
        let fourth = vaddq_u8(first, vdupq_n_u8(27));
        for (i, dst) in right.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let p = src.add(48 * i);
            let block = uint8x16x3_t(vld1q_u8(p), vld1q_u8(p.add(16)), vld1q_u8(p.add(32)));
            let get = |mask| vshrq_n_s32::<8>(vreinterpretq_s32_u8(vqtbl3q_u8(block, mask)));
            for (j, l, r) in [(0, get(first), get(second)), (4, get(third), get(fourth))] {
                vst1q_s32(left.add(8 * i + j), l);
                vst1q_s32(dst.as_mut_ptr().add(j), r);
                bits = vorrq_s32(bits, vorrq_s32(l, r));
                if PEAK {
                    peak = vmaxq_s32(peak, vmaxq_s32(vabsq_s32(l), vabsq_s32(r)));
                }
            }
        }
        let mut lanes = [0i32; 4];
        vst1q_s32(lanes.as_mut_ptr(), bits);
        (lanes.into_iter().fold(0, |a, b| a | b), vmaxvq_s32(peak))
    }
}

#[cfg(test)]
#[test]
fn exact_frames_and_partial_tails() {
    if !available() {
        return;
    }
    for n in 0usize..=65 {
        let samples: Vec<i32> = (0..n * 2)
            .map(|i| [-8388608, 8388607, -32768, 0, -1, 12345, -499][i % 7])
            .collect();
        let mut x = vec![0i32; (n * 3).div_ceil(2)];
        let mut y = vec![0i32; n];
        // SAFETY: all bit patterns are valid and x covers the packed frames.
        let buf = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<u8>(), n * 6) };
        for (dst, &v) in buf.chunks_exact_mut(3).zip(&samples) {
            dst.copy_from_slice(&v.to_le_bytes()[..3]);
        }
        let full = n / 8 * 8;
        let mut left = vec![0i32; n];
        // SAFETY: disjoint buffers meet the length requirements.
        let (mask, peak) = unsafe { unpack::<true>(buf.as_ptr(), left.as_mut_ptr(), &mut y) };
        let prefix = &samples[..2 * full];
        assert_eq!(mask, prefix.iter().fold(0, |a, b| a | b));
        assert_eq!(peak, prefix.iter().map(|x| x.abs()).max().unwrap_or(0));
        for i in 0..full {
            assert_eq!((left[i], y[i]), (samples[2 * i], samples[2 * i + 1]));
        }
        let grid = super::unpack24(&mut x, &mut y);
        assert_eq!(grid, samples.iter().fold(0, |a, b| a | b));
        for i in 0..n {
            assert_eq!((x[i], y[i]), (samples[2 * i], samples[2 * i + 1]));
        }
    }
}
