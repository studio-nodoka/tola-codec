//! Four independent contiguous stripes share each x86 vector operation. Encoding
//! transposes four time steps before partitioning 16 residuals. Decoding advances
//! four rANS states together and expands just the renormalization words named by
//! their lane mask. The scalar partial-tile paths define the same wire format.
use super::*;

pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512cd")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi2")
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("popcnt")
}
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512dq,avx512cd,avx2,bmi2,popcnt")]
pub(super) unsafe fn prepare(
    tile: &mut [i32],
    priors: &Priors,
    hist: &mut [u32; 16],
    low: &mut Writer,
    esc: &mut Writer,
) {
    use std::arch::x86_64::*;
    #[inline]
    fn transpose(x: [__m128i; 4]) -> [__m128i; 4] {
        unsafe {
            let a = _mm_unpacklo_epi32(x[0], x[1]);
            let b = _mm_unpackhi_epi32(x[0], x[1]);
            let c = _mm_unpacklo_epi32(x[2], x[3]);
            let d = _mm_unpackhi_epi32(x[2], x[3]);
            [
                _mm_unpacklo_epi64(a, c),
                _mm_unpackhi_epi64(a, c),
                _mm_unpacklo_epi64(b, d),
                _mm_unpackhi_epi64(b, d),
            ]
        }
    }
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn combine(v: [__m128i; 4]) -> __m512i {
        let a = _mm512_castsi128_si512(v[0]);
        let a = _mm512_inserti32x4::<1>(a, v[1]);
        let a = _mm512_inserti32x4::<2>(a, v[2]);
        _mm512_inserti32x4::<3>(a, v[3])
    }
    // For y <= 2^27 and r <= 16, the high half of
    // (y+1)*floor((2^32-1)/r) is exactly floor(y/r), including r=1.
    const REC: [u32; 16] = {
        let mut t = [0; 16];
        let mut i = 0;
        while i < 16 {
            t[i] = u32::MAX / (i as u32 + 1);
            i += 1;
        }
        t
    };
    let rec = unsafe { _mm512_loadu_si512(REC.as_ptr().cast()) };
    let mut hist4 = [[0u32; 16]; 4];
    // Initial history is at most 16 * (7 * 2^27 / 4) and then moves
    // toward 16 times the current folded value, bounded by 2^31.
    let mut recent = _mm_slli_epi32::<4>(_mm256_cvtepi64_epi32(unsafe {
        _mm256_loadu_si256(priors[0].as_ptr().cast())
    }));
    for j in (0..GROUP).step_by(4) {
        let base =
            _mm256_cvtepi64_epi32(unsafe { _mm256_loadu_si256(priors[j / 16].as_ptr().cast()) });
        // A complete tile has 256 samples per stripe. All four unaligned loads stay inside it.
        let row = std::array::from_fn(|l| unsafe {
            _mm_loadu_si128(tile.as_ptr().add(l * GROUP + j).cast())
        });
        let xcols =
            transpose(row).map(|x| _mm_xor_si128(_mm_slli_epi32::<1>(x), _mm_srai_epi32::<31>(x)));
        let mut desired = [_mm_setzero_si128(); 4];
        let base = _mm_add_epi32(
            _mm_set1_epi32(4),
            _mm_add_epi32(base, _mm_slli_epi32::<1>(base)),
        );
        for k in 0..4 {
            let r = _mm_srli_epi32::<4>(recent);
            desired[k] = _mm_max_epu32(
                _mm_set1_epi32(1),
                _mm_srli_epi32::<5>(_mm_add_epi32(
                    base,
                    _mm_add_epi32(r, _mm_slli_epi32::<2>(r)),
                )),
            );
            recent = _mm_add_epi32(
                _mm_sub_epi32(
                    recent,
                    _mm_srli_epi32::<4>(_mm_add_epi32(recent, _mm_set1_epi32(7))),
                ),
                xcols[k],
            );
        }
        let x = combine(xcols);
        let d = combine(desired);
        let one = _mm512_set1_epi32(1);
        let w = _mm512_max_epi32(
            _mm512_setzero_si512(),
            _mm512_sub_epi32(_mm512_set1_epi32(28), _mm512_lzcnt_epi32(d)),
        );
        let pow = _mm512_sllv_epi32(one, w);
        let masks = _mm512_sub_epi32(pow, one);
        let r = _mm512_srlv_epi32(_mm512_add_epi32(d, _mm512_srli_epi32::<1>(pow)), w);
        let y = _mm512_srlv_epi32(x, w);
        let dividend = _mm512_add_epi32(y, one);
        let m = _mm512_permutexvar_epi32(_mm512_sub_epi32(r, one), rec);
        let even = _mm512_mul_epu32(dividend, m);
        let odd = _mm512_mul_epu32(
            _mm512_srli_epi64::<32>(dividend),
            _mm512_srli_epi64::<32>(m),
        );
        let q = _mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64::<32>(even), odd);
        let h = _mm512_sub_epi32(y, _mm512_mullo_epi32(q, r));
        let symbols = _mm512_min_epu32(q, _mm512_set1_epi32(15));
        let t = _mm512_srli_epi32::<1>(_mm512_mullo_epi32(r, _mm512_sub_epi32(r, one)));
        let keys = _mm512_add_epi32(
            _mm512_mullo_epi32(symbols, _mm512_set1_epi32(136)),
            _mm512_add_epi32(t, h),
        );
        let c = transpose([
            _mm512_castsi512_si128(keys),
            _mm512_extracti32x4_epi32::<1>(keys),
            _mm512_extracti32x4_epi32::<2>(keys),
            _mm512_extracti32x4_epi32::<3>(keys),
        ]);
        for (l, &keys) in c.iter().enumerate() {
            unsafe {
                _mm_storeu_si128(tile.as_mut_ptr().add(l * GROUP + j).cast(), keys);
            }
        }
        let sy: [u8; 16] = unsafe { std::mem::transmute(_mm512_cvtepi32_epi8(symbols)) };
        for i in 0..16 {
            hist4[i & 3][sy[i] as usize] += 1;
        }
        let mut far = _mm512_cmpge_epu32_mask(q, _mm512_set1_epi32(15));
        if far != 0 {
            let qs: [u32; 16] = unsafe { std::mem::transmute(q) };
            while far != 0 {
                let i = far.trailing_zeros() as usize;
                escape(esc, qs[i]);
                far &= far - 1;
            }
        }
        // PEXT removes the padding between the four little-endian bypass fields.
        if _mm512_cmple_epu32_mask(w, _mm512_set1_epi32(16)) == u16::MAX {
            let mask: [u64; 4] = unsafe { std::mem::transmute(_mm512_cvtepi32_epi16(masks)) };
            let value: [u64; 4] = unsafe { std::mem::transmute(_mm512_cvtepi32_epi16(x)) };
            for k in 0..4 {
                let n = mask[k].count_ones();
                let packed = _pext_u64(value[k], mask[k]);
                if n <= 32 {
                    low.put(packed as u32, n);
                } else {
                    low.put(packed as u32, 32);
                    low.put((packed >> 32) as u32, n - 32);
                }
            }
        } else {
            let widths: [u32; 16] = unsafe { std::mem::transmute(w) };
            let bits: [u32; 16] = unsafe { std::mem::transmute(_mm512_and_si512(x, masks)) };
            for i in 0..16 {
                low.put(bits[i], widths[i]);
            }
        }
    }
    for row in &hist4 {
        for (total, n) in hist.iter_mut().zip(row) {
            *total += n;
        }
    }
}

#[target_feature(enable = "avx2,avx512f,avx512cd,avx512vl,avx512bw,avx512dq,avx512vbmi2")]
pub(super) unsafe fn unpack(
    tile: &mut [i32],
    priors: &Priors,
    states: &mut [u64; 4],
    table: &DecoderTable,
    low: &mut Reader<'_>,
    esc: &mut Reader<'_>,
    data: &mut &[u8],
) -> Result<()> {
    use std::arch::x86_64::*;
    let mut x = unsafe { _mm256_loadu_si256(states.as_ptr().cast()) };
    let one = _mm_set1_epi32(1);
    let mask16 = _mm_set1_epi32(65535);
    // Initial history is at most 16 * (7 * 2^27 / 4) and then moves
    // toward 16 times the current folded value, bounded by 2^31.
    let mut recent = _mm_slli_epi32::<4>(_mm256_cvtepi64_epi32(unsafe {
        _mm256_loadu_si256(priors[0].as_ptr().cast())
    }));
    for j in 0..GROUP {
        let p =
            _mm256_cvtepi64_epi32(unsafe { _mm256_loadu_si256(priors[j / 16].as_ptr().cast()) });
        let base = _mm_add_epi32(_mm_set1_epi32(4), _mm_add_epi32(p, _mm_slli_epi32::<1>(p)));
        let recent16 = _mm_srli_epi32::<4>(recent);
        let d = _mm_max_epu32(
            one,
            _mm_srli_epi32::<5>(_mm_add_epi32(
                base,
                _mm_add_epi32(recent16, _mm_slli_epi32::<2>(recent16)),
            )),
        );
        let w = _mm_max_epi32(
            _mm_setzero_si128(),
            _mm_sub_epi32(_mm_set1_epi32(28), _mm_lzcnt_epi32(d)),
        );
        let pow = _mm_sllv_epi32(one, w);
        let r = _mm_srlv_epi32(_mm_add_epi32(d, _mm_srli_epi32::<1>(pow)), w);
        let r1 = _mm_sub_epi32(r, one);
        let slot = _mm_and_si128(_mm256_cvtepi64_epi32(x), mask16);
        let index = _mm_add_epi32(_mm_slli_epi32::<11>(r1), _mm_srli_epi32::<5>(slot));
        // Slot is the low 16 state bits, radix is in 1..=16. The byte table
        // has three terminal padding bytes for the gather; the high bytes are masked.
        let (q, mut h, mut cell) = {
            let code = _mm_and_si128(
                unsafe { _mm_i32gather_epi32::<1>(table.buckets.as_ptr().cast(), index) },
                _mm_set1_epi32(255),
            );
            let h = _mm_and_si128(code, _mm_set1_epi32(15));
            let q = _mm_srli_epi32::<4>(code);
            let row = _mm_add_epi32(
                _mm_mullo_epi32(q, _mm_set1_epi32(136)),
                _mm_srli_epi32::<1>(_mm_mullo_epi32(r, r1)),
            );
            (q, h, unsafe {
                _mm_i32gather_epi32::<4>(table.cells.as_ptr().cast(), _mm_add_epi32(row, h))
            })
        };
        let wsum = _mm_add_epi32(w, _mm_slli_si128::<4>(w));
        let prefix = _mm_add_epi32(wsum, _mm_slli_si128::<8>(wsum));
        let all = _mm_extract_epi32::<3>(prefix) as usize;
        let bits = if all <= 56
            && let Some(word) = low.bytes[low.pos / 8..].first_chunk::<8>()
        {
            let word = u64::from_le_bytes(*word) >> (low.pos & 7);
            low.pos += all;
            _mm_and_si128(
                _mm256_cvtepi64_epi32(_mm256_srlv_epi64(
                    _mm256_set1_epi64x(word as i64),
                    _mm256_cvtepu32_epi64(_mm_sub_epi32(prefix, w)),
                )),
                _mm_sub_epi32(pow, one),
            )
        } else {
            let widths: [u32; 4] = unsafe { std::mem::transmute(w) };
            let mut bits = [0u32; 4];
            for i in 0..4 {
                bits[i] = low.get(widths[i])?;
            }
            unsafe { _mm_loadu_si128(bits.as_ptr().cast()) }
        };
        let mut boundary = _mm_add_epi32(_mm_and_si128(cell, mask16), _mm_srli_epi32::<16>(cell));
        let mut bump = _mm_cmpgt_epi32_mask(slot, boundary);
        // A 32-slot bucket cannot cross the next quotient, whose boundary is a
        // multiple of 64. Search only as far as the correct digit of this radix.
        if bump != 0 {
            let row = _mm_add_epi32(
                _mm_mullo_epi32(q, _mm_set1_epi32(136)),
                _mm_srli_epi32::<1>(_mm_mullo_epi32(r, r1)),
            );
            loop {
                h = _mm_mask_add_epi32(h, bump, h, one);
                let ix = _mm_add_epi32(row, h);
                cell = unsafe {
                    _mm_mmask_i32gather_epi32::<4>(cell, bump, ix, table.cells.as_ptr().cast())
                };
                boundary = _mm_add_epi32(_mm_and_si128(cell, mask16), _mm_srli_epi32::<16>(cell));
                bump = _mm_cmpgt_epi32_mask(slot, boundary);
                if bump == 0 {
                    break;
                }
            }
        }
        let base = _mm_and_si128(cell, mask16);
        let freq = _mm_add_epi32(_mm_srli_epi32::<16>(cell), one);
        x = _mm256_add_epi64(
            _mm256_mul_epu32(_mm256_srli_epi64::<16>(x), _mm256_cvtepu32_epi64(freq)),
            _mm256_cvtepu32_epi64(_mm_sub_epi32(slot, base)),
        );
        let renorm = _mm256_cmplt_epu64_mask(x, _mm256_set1_epi64x(LOWER as i64));
        if renorm != 0 {
            let size = 2 * renorm.count_ones() as usize;
            let bits = if let Some(b) = data.first_chunk::<8>() {
                let word = u64::from_le_bytes(*b);
                *data = &data[size..];
                word
            } else {
                let b = take(data, size)?;
                let mut bytes = [0; 8];
                bytes[..size].copy_from_slice(b);
                u64::from_le_bytes(bytes)
            };
            let words = _mm_maskz_expand_epi16(renorm, _mm_cvtsi64_si128(bits as i64));
            x = _mm256_mask_or_epi64(
                x,
                renorm,
                _mm256_slli_epi64::<16>(x),
                _mm256_cvtepu16_epi64(words),
            );
        }
        let mut far = _mm_cmpeq_epi32_mask(q, _mm_set1_epi32(15));
        let q = if far != 0 {
            let mut qs: [u32; 4] = unsafe { std::mem::transmute(q) };
            while far != 0 {
                qs[far.trailing_zeros() as usize] = unescape(esc)?;
                far &= far - 1;
            }
            unsafe { _mm_loadu_si128(qs.as_ptr().cast()) }
        } else {
            q
        };
        let high = _mm256_add_epi64(
            _mm256_mul_epu32(_mm256_cvtepu32_epi64(q), _mm256_cvtepu32_epi64(r)),
            _mm256_cvtepu32_epi64(h),
        );
        let folded = _mm256_or_si256(
            _mm256_sllv_epi64(high, _mm256_cvtepu32_epi64(w)),
            _mm256_cvtepu32_epi64(bits),
        );
        if _mm256_cmpgt_epu64_mask(folded, _mm256_set1_epi64x(MAX_CODE as i64)) != 0 {
            return Err("joint residual out of range");
        }
        let folded = _mm256_cvtepi64_epi32(folded);
        recent = _mm_add_epi32(
            _mm_sub_epi32(
                recent,
                _mm_srli_epi32::<4>(_mm_add_epi32(recent, _mm_set1_epi32(7))),
            ),
            folded,
        );
        let samples = _mm_xor_si128(
            _mm_srli_epi32::<1>(folded),
            _mm_sub_epi32(_mm_setzero_si128(), _mm_and_si128(folded, one)),
        );
        tile[j] = _mm_cvtsi128_si32(samples);
        tile[GROUP + j] = _mm_extract_epi32::<1>(samples);
        tile[2 * GROUP + j] = _mm_extract_epi32::<2>(samples);
        tile[3 * GROUP + j] = _mm_extract_epi32::<3>(samples);
    }
    unsafe {
        _mm256_storeu_si256(states.as_mut_ptr().cast(), x);
    }
    Ok(())
}
