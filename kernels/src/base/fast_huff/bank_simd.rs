//! Process the same 16-state groups as the portable rANS stream. The mask
//! records which states emit a word, in increasing lane order. For state x
//! after normalization, x < f * 65536 and f <= 255. Therefore
//! (x + 1) * f < 2^32 and the high half of (x + 1) * floor((2^32 - 1) / f)
//! is exactly floor(x / f), including powers of two and f = 1.
use super::{SCALE, Table};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn encode(table: &Table, states: &[u32; 16], ids: &[u8; 16]) -> ([u32; 16], u16) {
    use std::arch::x86_64::*;
    let mut result = [0; 16];
    let mut mask = 0;
    let one = _mm256_set1_epi32(1);
    // SAFETY: both loads and the store span eight lanes. Byte indices
    // select entries from two tables of exactly 256 elements.
    unsafe {
        for i in [0, 8] {
            let id = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ids.as_ptr().add(i).cast()));
            let p = _mm256_i32gather_epi32::<4>(table.params.as_ptr().cast(), id);
            let inv = _mm256_i32gather_epi32::<4>(table.inv.as_ptr().cast(), id);
            let freq = _mm256_srli_epi32::<16>(p);
            let x = _mm256_loadu_si256(states.as_ptr().add(i).cast());
            let hi = _mm256_srli_epi32::<16>(x);
            let emit = _mm256_cmpgt_epi32(hi, _mm256_sub_epi32(freq, one));
            mask |= (_mm256_movemask_ps(_mm256_castsi256_ps(emit)) as u16) << i;
            let x = _mm256_blendv_epi8(x, hi, emit);
            let a = _mm256_add_epi32(x, one);
            let even = _mm256_mul_epu32(a, inv);
            let odd = _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(inv));
            let q = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(even), odd);
            let base = _mm256_and_si256(p, _mm256_set1_epi32(65535));
            let delta = _mm256_sub_epi32(_mm256_set1_epi32(SCALE as i32), freq);
            let next = _mm256_add_epi32(_mm256_add_epi32(x, base), _mm256_mullo_epi32(q, delta));
            _mm256_storeu_si256(result.as_mut_ptr().add(i).cast(), next);
        }
    }
    (result, mask)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn encode(table: &Table, states: &[u32; 16], ids: &[u8; 16]) -> ([u32; 16], u16) {
    use std::arch::aarch64::*;
    let mut result = [0; 16];
    let mut mask = 0;
    // SAFETY: each group and each local lookup has four full lanes.
    unsafe {
        let bits = vld1q_u32([1, 2, 4, 8].as_ptr());
        for (block, codes) in ids.as_chunks::<4>().0.iter().enumerate() {
            let i = block * 4;
            let p = vld1q_u32(codes.map(|b| table.params[b as usize]).as_ptr());
            let inv = vld1q_u32(codes.map(|b| table.inv[b as usize]).as_ptr());
            let freq = vshrq_n_u32::<16>(p);
            let x = vld1q_u32(states.as_ptr().add(i));
            let hi = vshrq_n_u32::<16>(x);
            let emit = vcgeq_u32(hi, freq);
            mask |= (vaddvq_u32(vandq_u32(emit, bits)) as u16) << i;
            let x = vbslq_u32(emit, hi, x);
            let a = vaddq_u32(x, vdupq_n_u32(1));
            let lo_product = vmull_u32(vget_low_u32(a), vget_low_u32(inv));
            let hi_product = vmull_high_u32(a, inv);
            let q = vshrn_high_n_u64::<32>(vshrn_n_u64::<32>(lo_product), hi_product);
            let base = vandq_u32(p, vdupq_n_u32(65535));
            let delta = vsubq_u32(vdupq_n_u32(SCALE), freq);
            vst1q_u32(
                result.as_mut_ptr().add(i),
                vmlaq_u32(vaddq_u32(x, base), q, delta),
            );
        }
    }
    (result, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn decode(
    table: &[i32; 4096],
    states: &mut [u32; 16],
    ids: &mut [u8; 16],
) -> u16 {
    use std::arch::x86_64::*;
    let mut mask = 0;
    // SAFETY: masked indices are in 0..4096. Each half has eight states
    // and eight output bytes. The 12-bit state interval bounds next below 2^28.
    unsafe {
        for i in [0, 8] {
            let ptr = states.as_mut_ptr().add(i).cast();
            let x = _mm256_loadu_si256(ptr);
            let index = _mm256_and_si256(x, _mm256_set1_epi32(4095));
            let p = _mm256_i32gather_epi32::<4>(table.as_ptr(), index);
            let freq = _mm256_and_si256(_mm256_srli_epi32::<8>(p), _mm256_set1_epi32(255));
            let next = _mm256_add_epi32(
                _mm256_mullo_epi32(_mm256_srli_epi32::<12>(x), freq),
                _mm256_srli_epi32::<16>(p),
            );
            _mm256_storeu_si256(ptr, next);
            let refill = _mm256_cmpgt_epi32(_mm256_set1_epi32(SCALE as i32), next);
            mask |= (_mm256_movemask_ps(_mm256_castsi256_ps(refill)) as u16) << i;
            let bytes = _mm256_shuffle_epi8(p, _mm256_set1_epi32(0x0c080400));
            let packed = _mm_unpacklo_epi32(
                _mm256_castsi256_si128(bytes),
                _mm256_extracti128_si256::<1>(bytes),
            );
            _mm_storel_epi64(ids.as_mut_ptr().add(i).cast(), packed);
        }
    }
    mask
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn decode(
    table: &[i32; 4096],
    states: &mut [u32; 16],
    ids: &mut [u8; 16],
) -> u16 {
    use std::arch::aarch64::*;
    let mut mask = 0;
    // SAFETY: each four-element array is exactly one vector. The four
    // narrowed symbol groups together fill the 16-byte output.
    unsafe {
        let bits = vld1q_u32([1, 2, 4, 8].as_ptr());
        let mut symbols = [vdup_n_u16(0); 4];
        for (i, group) in states.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let x = vld1q_u32(group.as_ptr());
            let entries = group.map(|x| table[(x & 4095) as usize] as u32);
            let p = vld1q_u32(entries.as_ptr());
            symbols[i] = vmovn_u32(p);
            let freq = vandq_u32(vshrq_n_u32::<8>(p), vdupq_n_u32(255));
            let next = vmlaq_u32(vshrq_n_u32::<16>(p), vshrq_n_u32::<12>(x), freq);
            vst1q_u32(group.as_mut_ptr(), next);
            let refill = vcltq_u32(next, vdupq_n_u32(SCALE));
            mask |= (vaddvq_u32(vandq_u32(refill, bits)) as u16) << (i * 4);
        }
        let lo = vmovn_u16(vcombine_u16(symbols[0], symbols[1]));
        vst1q_u8(
            ids.as_mut_ptr(),
            vmovn_high_u16(lo, vcombine_u16(symbols[2], symbols[3])),
        );
    }
    mask
}

#[cfg(test)]
#[test]
fn match_integer_division() {
    if !super::has_simd() {
        return;
    }
    let mut seed = 57u32;
    for table in &super::bank().tables {
        for start in (0..256).step_by(16) {
            let ids = std::array::from_fn(|i| (start + i) as u8);
            for trial in 0..128 {
                let states = ids.map(|id| {
                    let f = table.params[usize::from(id)] >> 16;
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    match trial {
                        0 => (f << 16) - 1,
                        1 => f << 16,
                        2 => (SCALE << 16) - 1,
                        3 => SCALE,
                        4 => f * 65535,
                        _ => SCALE + seed % ((SCALE << 16) - SCALE),
                    }
                });
                // SAFETY: has_simd checked the appropriate CPU feature.
                let (result, mask) = unsafe { encode(table, &states, &ids) };
                let mut restored = result;
                let mut symbols = [0u8; 16];
                // SAFETY: same feature check as for encode.
                let refill = unsafe { decode(&table.decode, &mut restored, &mut symbols) };
                assert_eq!(symbols, ids);
                assert_eq!(refill, mask);
                for i in 0..16 {
                    let p = table.params[ids[i] as usize];
                    let f = p >> 16;
                    let emit = states[i] >= f << 16;
                    assert_eq!(mask & (1 << i) != 0, emit);
                    let x = if emit { states[i] >> 16 } else { states[i] };
                    assert_eq!(result[i], x / f * SCALE + x % f + (p & 65535));
                    assert_eq!(restored[i], x);
                }
            }
        }
    }
}
