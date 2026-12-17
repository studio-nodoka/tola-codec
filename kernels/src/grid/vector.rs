//! Native execution of the same wire layout as the scalar reference.
use super::*;
use std::arch::x86_64::*;

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Plan {
    offsets: [u32; 16],
    gather: [u8; 64],
    scatter: [[u8; 64]; 4],
    valid: [u64; 4],
}

// Pair i starts at bit 2*w*i. Shift the pair into byte alignment first.
// For w >= 4 a byte can touch at most two pairs. The narrowest case needs four.
const fn plans() -> [Plan; 17] {
    let mut all = [Plan {
        offsets: [0; 16],
        gather: [0; 64],
        scatter: [[0; 64]; 4],
        valid: [0; 4],
    }; 17];
    let mut w = 1;
    while w <= 16 {
        // A 30-bit pair starting six bits into a byte needs 36 bits.
        // Split 15-bit strips into 8+7 instead.
        if w == 15 {
            w += 1;
            continue;
        }
        let plan = &mut all[w];
        let mut i = 0;
        while i < 16 {
            let first = i * 2 * w;
            plan.offsets[i] = (first % 8) as u32;
            let mut j = first / 8;
            while j * 8 < first + 2 * w {
                let k = 4 * i + j - first / 8;
                plan.gather[k] = j as u8;
                let mut n = 0;
                while plan.valid[n] & (1 << j) != 0 {
                    n += 1;
                }
                plan.scatter[n][j] = k as u8;
                plan.valid[n] |= 1 << j;
                j += 1;
            }
            i += 1;
        }
        w += 1;
    }
    all
}
static PLANS: [Plan; 17] = plans();

#[inline]
fn write_strip(a: __m512i, b: __m512i, w: u32, dst: &mut [u8]) {
    if w == 15 {
        write_part(a, b, 8, dst);
        unsafe {
            write_part(
                _mm512_srli_epi32::<8>(a),
                _mm512_srli_epi32::<8>(b),
                7,
                &mut dst[32..],
            );
        }
        return;
    }
    write_part(a, b, w, dst)
}

#[inline]
fn write_part(a: __m512i, b: __m512i, w: u32, dst: &mut [u8]) {
    let p = &PLANS[w as usize];
    assert!(dst.len() >= 4 * w as usize);
    // SAFETY: The target has VBMI. Each plan member occupies 64 bytes and
    // valid[0] enables exactly the first 4*w bytes of the checked destination.
    unsafe {
        let keep = _mm512_set1_epi32((1 << w) - 1);
        let pair = _mm512_or_si512(
            _mm512_and_si512(a, keep),
            _mm512_sll_epi32(_mm512_and_si512(b, keep), _mm_cvtsi32_si128(w as i32)),
        );
        let aligned = _mm512_sllv_epi32(pair, _mm512_loadu_si512(p.offsets.as_ptr().cast()));
        let pick = |n: usize| {
            _mm512_maskz_permutexvar_epi8(
                p.valid[n],
                _mm512_loadu_si512(p.scatter[n].as_ptr().cast()),
                aligned,
            )
        };
        let mut out = _mm512_or_si512(pick(0), pick(1));
        if w < 4 {
            out = _mm512_or_si512(out, _mm512_or_si512(pick(2), pick(3)));
        }
        _mm512_mask_storeu_epi8(dst.as_mut_ptr().cast(), p.valid[0], out);
    }
}

#[inline]
fn read_strip(src: &mut &[u8], w: u32) -> Result<(__m512i, __m512i)> {
    if w == 15 {
        let (a, b) = read_part(src, 8)?;
        let (x, y) = read_part(src, 7)?;
        unsafe {
            let join = |lo, hi| {
                _mm512_or_si512(
                    _mm512_and_si512(lo, _mm512_set1_epi32(255)),
                    _mm512_slli_epi32::<8>(hi),
                )
            };
            return Ok((join(a, x), join(b, y)));
        }
    }
    read_part(src, w)
}

#[inline]
fn read_part(src: &mut &[u8], w: u32) -> Result<(__m512i, __m512i)> {
    let p = &PLANS[w as usize];
    let data = take(src, 4 * w as usize)?;
    // SAFETY: The masked load reads precisely the 4*w bytes checked by take.
    unsafe {
        let bytes = _mm512_maskz_loadu_epi8(p.valid[0], data.as_ptr().cast());
        let aligned = _mm512_permutexvar_epi8(_mm512_loadu_si512(p.gather.as_ptr().cast()), bytes);
        let pair = _mm512_srlv_epi32(aligned, _mm512_loadu_si512(p.offsets.as_ptr().cast()));
        let b = _mm512_srl_epi32(pair, _mm_cvtsi32_si128(w as i32));
        Ok((pair, b))
    }
}

#[inline]
pub(super) fn pack<const STYLE: u8>(tile: &[i32; 32], dst: &mut [u8]) -> usize {
    // SAFETY: Each load is one complete half of the 32-element array.
    unsafe {
        let a = _mm512_loadu_si512(tile.as_ptr().cast());
        let b = _mm512_loadu_si512(tile.as_ptr().add(16).cast());
        let ta = _mm512_xor_si512(a, _mm512_add_epi32(a, a));
        let tb = _mm512_xor_si512(b, _mm512_add_epi32(b, b));
        let top = _mm512_reduce_or_epi32(_mm512_or_si512(ta, tb)) as u32;
        let w = (top | 1).ilog2();
        let threshold = _mm512_set1_epi32(1 << w);
        let mask = u32::from(_mm512_test_epi32_mask(ta, threshold))
            | (u32::from(_mm512_test_epi32_mask(tb, threshold)) << 16);
        let pos = header::<STYLE>(w, mask, dst);
        if w <= 16 {
            write_strip(a, b, w, &mut dst[pos..]);
        } else {
            write_strip(a, b, 16, &mut dst[pos..]);
            write_strip(
                _mm512_srli_epi32::<16>(a),
                _mm512_srli_epi32::<16>(b),
                w - 16,
                &mut dst[pos + 64..],
            );
        }
        pos + w as usize * 4
    }
}

#[inline]
pub(super) fn unpack(src: &mut &[u8], tile: &mut [i32; 32]) -> Result<()> {
    let (w, mask) = read_header(src)?;
    // SAFETY: The two stores exactly fill tile, and w is a five-bit field.
    unsafe {
        let (mut a, mut b) = read_strip(src, w.min(16))?;
        if w > 16 {
            let (hi_a, hi_b) = read_strip(src, w - 16)?;
            a = _mm512_mask_blend_epi16(0xaaaaaaaa, a, _mm512_slli_epi32::<16>(hi_a));
            b = _mm512_or_si512(b, _mm512_slli_epi32::<16>(hi_b));
        }
        let shift = _mm_cvtsi32_si128(32 - w as i32);
        let restore = |x, exceptions| {
            let signed = _mm512_sra_epi32(_mm512_sll_epi32(x, shift), shift);
            _mm512_xor_si512(signed, _mm512_maskz_set1_epi32(exceptions, -1 << w))
        };
        _mm512_storeu_si512(tile.as_mut_ptr().cast(), restore(a, mask as u16));
        _mm512_storeu_si512(
            tile.as_mut_ptr().add(16).cast(),
            restore(b, (mask >> 16) as u16),
        );
    }
    Ok(())
}
