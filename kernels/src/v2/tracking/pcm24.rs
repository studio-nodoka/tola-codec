// Expand the leading i32 lane to packed stereo in place. Work backwards
// so the six-byte frames never overwrite an unread four-byte sample.
use super::{Result, shear};
use std::arch::x86_64::*;

#[target_feature(enable = "avx512bw,avx512vbmi")]
pub(super) unsafe fn write(
    dst: &mut [u8],
    side: &[i32],
    mode: u8,
    plan: Option<shear::Plan>,
    shift: u8,
) -> Result<()> {
    if !side.len().is_multiple_of(16) || side.len().checked_mul(6) != Some(dst.len()) || shift >= 24
    {
        return Err("invalid stereo output length");
    }
    let limit = 1i32 << (23 - shift);
    let mut invalid = 0;
    // A shuffle selects three low bytes from each i32 of L and R.
    // Its low 48 bytes contain eight complete frames.
    const fn indices(offset: u8) -> [u8; 64] {
        let mut v = [0; 64];
        let mut i = 0;
        while i < 48 {
            v[i] = offset + (i / 6 * 4 + (i / 3 % 2) * 64 + i % 3) as u8;
            i += 1;
        }
        v
    }
    let [lo, hi] =
        [indices(0), indices(32)].map(|ix| unsafe { _mm512_loadu_si512(ix.as_ptr().cast()) });
    let count = _mm_cvtsi32_si128(shift as i32);
    let lift = |v, c| {
        // A 24-bit input multiplied by a signed Q8 coefficient can
        // exceed i32. Keep each product wide until after rounding.
        let part = |x| {
            _mm512_srai_epi64::<8>(_mm512_add_epi64(
                _mm512_mul_epi32(x, _mm512_set1_epi32(c)),
                _mm512_set1_epi64(128),
            ))
        };
        _mm512_mask_blend_epi32(
            0xaaaa,
            part(v),
            _mm512_slli_epi64::<32>(part(_mm512_srli_epi64::<32>(v))),
        )
    };
    macro_rules! unpack {
        ($inverse:expr) => {{
            for i in (0..side.len()).step_by(16).rev() {
                // SAFETY: a step reads 16 i32s from each lane before writing
                // two adjacent 48-byte ranges inside this 96-byte block.
                unsafe {
                    let a = _mm512_loadu_si512(dst.as_ptr().add(i * 4).cast());
                    let b = _mm512_loadu_si512(side.as_ptr().add(i).cast());
                    let (l, r) = $inverse(a, b);
                    let high = _mm512_or_si512(
                        _mm512_add_epi32(l, _mm512_set1_epi32(limit)),
                        _mm512_add_epi32(r, _mm512_set1_epi32(limit)),
                    );
                    invalid |= _mm512_cmpgt_epu32_mask(high, _mm512_set1_epi32(2 * limit - 1));
                    let l = _mm512_sll_epi32(l, count);
                    let r = _mm512_sll_epi32(r, count);
                    let p = dst.as_mut_ptr().add(i * 6);
                    _mm512_mask_storeu_epi32(p.cast(), 0x0fff, _mm512_permutex2var_epi8(l, lo, r));
                    _mm512_mask_storeu_epi32(
                        p.add(48).cast(),
                        0x0fff,
                        _mm512_permutex2var_epi8(l, hi, r),
                    );
                }
            }
        }};
    }
    match mode {
        1 => unpack!(|a, b| (a, b)),
        2 => unpack!(|a, b| {
            let r = _mm512_sub_epi32(a, _mm512_srai_epi32::<1>(b));
            (_mm512_add_epi32(r, b), r)
        }),
        3 => unpack!(|a, b| (a, _mm512_sub_epi32(a, b))),
        4 => unpack!(|a, b| (_mm512_add_epi32(a, b), a)),
        5 | 6 => {
            let (c, m) = plan
                .ok_or("missing stereo lifting coefficients")?
                .coefficients();
            unpack!(|a, b| {
                let l = _mm512_sub_epi32(a, lift(b, m));
                let r = _mm512_add_epi32(b, lift(l, c));
                if mode == 6 { (l, r) } else { (r, l) }
            });
        }
        _ => return Err("invalid stereo basis"),
    }
    if invalid != 0 {
        return Err("invalid reconstructed stereo sample");
    }
    Ok(())
}
