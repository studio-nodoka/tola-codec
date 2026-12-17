use super::{Result, shear};
use std::arch::x86_64::*;
#[target_feature(enable = "avx512f,avx512bw")]
pub(super) unsafe fn write(
    dst: &mut [u8],
    side: &[i32],
    mode: u8,
    plan: Option<shear::Plan>,
) -> Result<()> {
    if dst.len() / 4 != side.len() || dst.len() % 4 != 0 {
        return Err("invalid stereo output length");
    }
    let (c, m) = plan.map(|p| p.coefficients()).unwrap_or_default();
    let count = side.len() / 16 * 16;
    macro_rules! run {
        ($op:expr) => {{
            let mut overflow = 0;
            for i in (0..count).step_by(16) {
                let dst = unsafe { dst.as_mut_ptr().add(i * 4).cast() };
                let a = unsafe { _mm512_loadu_si512(dst) };
                let b = unsafe { _mm512_loadu_si512(side.as_ptr().add(i).cast()) };
                let (l, r) = $op(a, b);
                let valid = _mm512_or_si512(
                    _mm512_add_epi32(l, _mm512_set1_epi32(32768)),
                    _mm512_add_epi32(r, _mm512_set1_epi32(32768)),
                );
                overflow |= _mm512_cmpgt_epu32_mask(valid, _mm512_set1_epi32(65535));
                let stereo = _mm512_or_si512(
                    _mm512_and_si512(l, _mm512_set1_epi32(65535)),
                    _mm512_slli_epi32::<16>(r),
                );
                unsafe { _mm512_storeu_si512(dst, stereo) };
            }
            if overflow != 0 {
                return Err("invalid reconstructed stereo sample");
            }
        }};
    }
    let lift = |x, c| {
        _mm512_srai_epi32::<8>(_mm512_add_epi32(
            _mm512_mullo_epi32(x, _mm512_set1_epi32(c)),
            _mm512_set1_epi32(128),
        ))
    };
    match mode {
        1 => run!(|a, b| (a, b)),
        2 => run!(|a, b| {
            let r = _mm512_sub_epi32(a, _mm512_srai_epi32::<1>(b));
            (_mm512_add_epi32(r, b), r)
        }),
        3 => run!(|a, b| (a, _mm512_sub_epi32(a, b))),
        4 => run!(|a, b| (_mm512_add_epi32(a, b), a)),
        5 | 6 => {
            if plan.is_none() {
                return Err("missing stereo lifting coefficients");
            }
            run!(|a, b| {
                let l = _mm512_sub_epi32(a, lift(b, m));
                let r = _mm512_add_epi32(b, lift(l, c));
                if mode == 6 { (l, r) } else { (r, l) }
            });
        }
        _ => return Err("invalid stereo basis"),
    }
    for (ab, &b) in dst[count * 4..].chunks_exact_mut(4).zip(&side[count..]) {
        let a = i32::from_ne_bytes(ab.try_into().unwrap());
        let (l, r) = match mode {
            1 => (a, b),
            2 => super::super::inverse_stereo::<2>(a, b),
            3 => (a, a - b),
            4 => (a + b, a),
            _ => plan.unwrap().inverse(a, b),
        };
        let l = i16::try_from(l).map_err(|_| "invalid reconstructed stereo sample")?;
        let r = i16::try_from(r).map_err(|_| "invalid reconstructed stereo sample")?;
        ab[..2].copy_from_slice(&l.to_le_bytes());
        ab[2..].copy_from_slice(&r.to_le_bytes());
    }
    Ok(())
}
