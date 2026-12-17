use super::{Result, take};
use crate::base::fold;
use std::arch::x86_64::*;

const N: usize = 128;
const V: usize = 8;
#[derive(Clone, Copy)]
struct Group {
    k: u8,
    ctx: u8,
}
#[cfg(not(tola_archive))]
#[target_feature(enable = "avx512f")]
unsafe fn shape(g: &[i32; N], values: &[__m512i; V]) -> Group {
    let mut sum = _mm512_setzero_si512();
    let mut top = sum;
    for &z in values {
        sum = _mm512_add_epi32(sum, z);
        top = _mm512_or_si512(top, z);
    }
    let mean = if _mm512_test_epi32_mask(top, _mm512_set1_epi32(0xfe000000u32 as i32)) == 0 {
        (_mm512_reduce_add_epi32(sum) as u32) >> 7
    } else {
        (g.iter().map(|&v| u64::from(fold(v))).sum::<u64>() >> 7) as u32
    };
    if mean < 4 {
        let empty = _mm512_test_epi32_mask(top, top) == 0;
        return Group {
            k: if empty {
                112
            } else if mean <= 1 {
                113
            } else {
                114
            },
            ctx: 0,
        };
    }
    let l = mean.ilog2();
    Group {
        k: l.saturating_sub(2).min(27) as u8,
        ctx: (((u64::from(mean) * 4) >> l) - 4) as u8,
    }
}
#[cfg(tola_archive)]
#[target_feature(enable = "avx512f")]
unsafe fn shape(g: &[i32; N], values: &[__m512i; V], prior: u8, movement: i8) -> Group {
    let mut sum = _mm512_setzero_si512();
    let mut top = sum;
    for &z in values {
        sum = _mm512_add_epi32(sum, z);
        top = _mm512_or_si512(top, z);
    }
    let mean = if _mm512_test_epi32_mask(top, _mm512_set1_epi32(0xfe000000u32 as i32)) == 0 {
        (_mm512_reduce_add_epi32(sum) as u32) >> 7
    } else {
        (g.iter().map(|&v| u64::from(fold(v))).sum::<u64>() >> 7) as u32
    };
    if mean < 4 {
        let empty = _mm512_test_epi32_mask(top, top) == 0;
        return Group {
            k: if empty {
                112
            } else if mean <= 1 {
                113
            } else {
                114
            },
            ctx: 0,
        };
    }
    let l = mean.ilog2();
    let base = Group {
        k: l.saturating_sub(2).min(27) as u8,
        ctx: (((u64::from(mean) * 4) >> l) - 4) as u8,
    };
    let tag = crate::extended_stereo::choose_tag(mean, base.k * 4 + base.ctx, prior, movement);
    Group {
        k: tag >> 2,
        ctx: tag & 3,
    }
}
macro_rules! dispatch { ($k:expr,$m:ident,$($arg:expr),+)=>{{
    macro_rules! call {($n:literal)=>{unsafe{$m::<$n>($($arg),+)}}}
    match $k{0=>call!(0),1=>call!(1),2=>call!(2),3=>call!(3),4=>call!(4),5=>call!(5),6=>call!(6),7=>call!(7),8=>call!(8),
      9=>call!(9),10=>call!(10),11=>call!(11),12=>call!(12),13=>call!(13),14=>call!(14),15=>call!(15),16=>call!(16),
      17=>call!(17),18=>call!(18),19=>call!(19),20=>call!(20),21=>call!(21),22=>call!(22),23=>call!(23),24=>call!(24),25=>call!(25),26=>call!(26),27=>call!(27),_=>unreachable!()}
}}}
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack<const K: usize>(values: &[__m512i; V], dest: &mut [u8]) {
    if K == 0 {
        return;
    }
    let mask = _mm512_set1_epi32((1i32 << K) - 1);
    let mut acc = _mm512_setzero_si512();
    let dst = dest.as_mut_ptr();
    for (j, &v) in values.iter().enumerate() {
        let from = j * K % 32;
        let lo = _mm512_and_si512(mask, v);
        acc = _mm512_or_si512(acc, _mm512_sll_epi32(lo, _mm_cvtsi32_si128(from as i32)));
        if from + K >= 32 {
            unsafe {
                _mm512_storeu_si512(dst.add(j * K / 32 * 64).cast(), acc);
            }
            acc = if from + K > 32 {
                _mm512_srl_epi32(lo, _mm_cvtsi32_si128((32 - from) as i32))
            } else {
                _mm512_setzero_si512()
            };
        }
    }
    let end = unsafe { dst.add(K / 4 * 64) };
    unsafe {
        match K % 4 {
            1 => _mm_storeu_si128(end.cast(), _mm512_cvtepi32_epi8(acc)),
            2 => _mm256_storeu_si256(end.cast(), _mm512_cvtepi32_epi16(acc)),
            3 => {
                _mm256_storeu_si256(end.cast(), _mm512_cvtepi32_epi16(acc));
                _mm_storeu_si128(
                    end.add(32).cast(),
                    _mm512_cvtepi32_epi8(_mm512_srli_epi32::<16>(acc)),
                );
            }
            _ => {}
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn unpack<const K: usize>(src: &[u8]) -> [__m512i; V] {
    let mut words = [_mm512_setzero_si512(); 8];
    let p = src.as_ptr();
    for (i, w) in words[..K / 4].iter_mut().enumerate() {
        *w = unsafe { _mm512_loadu_si512(p.add(i * 64).cast()) };
    }
    let end = unsafe { p.add(K / 4 * 64) };
    words[K / 4] = unsafe {
        match K % 4 {
            1 => _mm512_cvtepu8_epi32(_mm_loadu_si128(end.cast())),
            2 => _mm512_cvtepu16_epi32(_mm256_loadu_si256(end.cast())),
            3 => _mm512_or_si512(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(end.cast())),
                _mm512_slli_epi32::<16>(_mm512_cvtepu8_epi32(_mm_loadu_si128(end.add(32).cast()))),
            ),
            _ => _mm512_setzero_si512(),
        }
    };
    let mask = _mm512_set1_epi32((1i32 << K) - 1);
    std::array::from_fn(|j| {
        let from = j * K % 32;
        let w = j * K / 32;
        let mut v = _mm512_srl_epi32(words[w], _mm_cvtsi32_si128(from as i32));
        if from + K > 32 {
            v = _mm512_or_si512(
                v,
                _mm512_sll_epi32(words[w + 1], _mm_cvtsi32_si128((32 - from) as i32)),
            );
        }
        _mm512_and_si512(v, mask)
    })
}
#[cfg(tola_file)]
#[derive(Default)]
pub(super) struct Parts {
    pub tags: Vec<u8>,
    pub boundaries: [([usize; 4], usize); super::PARTS],
    pub bins: [Vec<u8>; 4],
    pub escapes: Vec<u8>,
    pub wide: Vec<u8>,
    pub quiet: Vec<u8>,
}
#[cfg(tola_file)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx2,popcnt")]
pub(super) unsafe fn prepare<'a>(groups: &'a mut [[i32; N]], parts: &mut Parts) -> &'a [u8] {
    parts.tags.clear();
    parts.tags.reserve(groups.len());
    let mut bytes = 0;
    parts.escapes.clear();
    parts.wide.clear();
    for bin in &mut parts.bins {
        bin.clear();
    }
    let mut sparse = crate::bits::Writer::default();
    sparse.bytes = std::mem::take(&mut parts.quiet);
    sparse.bytes.clear();
    let mut last = 0;
    for i in 0..groups.len() {
        if groups.len() == super::PACKET / N && i != 0 && i % super::CHUNK == 0 {
            parts.boundaries[i / super::CHUNK - 1] =
                (parts.bins.each_ref().map(Vec::len), parts.escapes.len());
        }
        let src = &groups[i];
        let vals: [_; 8] = std::array::from_fn(|i| {
            let x = unsafe { _mm512_loadu_si512(src.as_ptr().add(16 * i).cast()) };
            _mm512_xor_si512(_mm512_slli_epi32::<1>(x), _mm512_srai_epi32::<31>(x))
        });
        let g = unsafe { shape(src, &vals) };
        let k = g.k as usize;
        let c = g.ctx as usize;
        if g.k >= 112 {
            parts.tags.push(g.k.wrapping_sub(last));
            last = g.k;
            if g.k > 112 {
                for &v in src {
                    sparse.rice(fold(v), u32::from(g.k - 113));
                }
            }
            continue;
        }
        let tag = g.k * 4 + g.ctx;
        parts.tags.push(tag.wrapping_sub(last));
        last = tag;
        let shift = _mm_cvtsi32_si128(k as i32);
        let bin = &mut parts.bins[c];
        let offset = bin.len();
        bin.resize(offset + 64, 0);
        let pairs = &mut bin[offset..];
        parts.escapes.reserve(128);
        for half in 0..2 {
            let q: [_; 4] = std::array::from_fn(|j| _mm512_srl_epi32(vals[half * 4 + j], shift));
            let bytes = q.map(|v| _mm512_cvtusepi32_epi8(v));
            let mut hi = _mm512_castsi128_si512(bytes[0]);
            hi = _mm512_inserti32x4::<1>(hi, bytes[1]);
            hi = _mm512_inserti32x4::<2>(hi, bytes[2]);
            hi = _mm512_inserti32x4::<3>(hi, bytes[3]);
            let fifteen = _mm512_set1_epi8(15);
            let nibs = _mm512_min_epu8(hi, fifteen);
            let p = _mm512_cvtusepi16_epi8(_mm512_maddubs_epi16(nibs, _mm512_set1_epi16(0x0110)));
            unsafe {
                _mm256_storeu_si256(pairs.as_mut_ptr().add(half * 32).cast(), p);
            }
            let exceptions = _mm512_cmpge_epu8_mask(hi, fifteen);
            if exceptions == 0 {
                continue;
            }
            let may_wide = _mm512_cmpeq_epi8_mask(hi, _mm512_set1_epi8(-1));
            if may_wide == 0 {
                let n = parts.escapes.len();
                unsafe {
                    _mm512_mask_compressstoreu_epi8(
                        parts.escapes.as_mut_ptr().add(n).cast(),
                        exceptions,
                        _mm512_subs_epu8(hi, fifteen),
                    );
                    parts.escapes.set_len(n + exceptions.count_ones() as usize);
                }
            } else {
                for &v in &src[half * 64..half * 64 + 64] {
                    let q = fold(v) >> k;
                    if q >= 15 {
                        parts.escapes.push((q - 15).min(255) as u8);
                        if q >= 270 {
                            parts.wide.extend_from_slice(&q.to_le_bytes());
                        }
                    }
                }
            }
        }
        // Do this after the exception path has consumed the original group.
        // Each group retires 512 bytes and generates at most 432 low bytes.
        let retired = crate::v2::tracking::ingest::lane_bytes(groups[..=i].as_flattened_mut());
        let dst = &mut retired[bytes..bytes + 16 * k];
        dispatch!(k, pack, &vals, dst);
        bytes += 16 * k;
    }
    parts.quiet = sparse.finish();
    &crate::v2::tracking::ingest::lane_bytes(groups.as_flattened_mut())[..bytes]
}
#[cfg(not(tola_file))]
#[derive(Default)]
pub(super) struct Parts {
    pub tags: Vec<u8>,
    pub lows: Vec<u8>,
    pub bins: [Vec<u8>; 4],
    pub escapes: Vec<u8>,
    pub wide: Vec<u8>,
    pub quiet: Vec<u8>,
}
#[cfg(tola_archive)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx2,popcnt")]
pub(super) unsafe fn prepare(groups: &[[i32; N]], parts: &mut Parts) {
    parts.tags.clear();
    parts.tags.reserve(groups.len());
    parts.lows.clear();
    parts.escapes.clear();
    parts.wide.clear();
    for bin in &mut parts.bins {
        bin.clear();
    }
    let mut sparse = crate::bits::Writer::default();
    sparse.bytes = std::mem::take(&mut parts.quiet);
    sparse.bytes.clear();
    let mut last = 0u8;
    let mut movement = 0i8;
    for src in groups {
        let vals: [_; 8] = std::array::from_fn(|i| {
            let x = unsafe { _mm512_loadu_si512(src.as_ptr().add(16 * i).cast()) };
            _mm512_xor_si512(_mm512_slli_epi32::<1>(x), _mm512_srai_epi32::<31>(x))
        });
        let g = unsafe { shape(src, &vals, last, movement) };
        let k = g.k as usize;
        let c = g.ctx as usize;
        if g.k >= 112 {
            parts.tags.push(g.k.wrapping_sub(last));
            last = g.k;
            if g.k > 112 {
                for &v in src {
                    sparse.rice(fold(v), u32::from(g.k - 113));
                }
            }
            continue;
        }
        let tag = g.k * 4 + g.ctx;
        parts.tags.push(tag.wrapping_sub(last));
        movement = (tag as i8) - (last as i8);
        last = tag;
        let offset = parts.lows.len();
        parts.lows.resize(offset + 16 * k, 0);
        dispatch!(k, pack, &vals, &mut parts.lows[offset..]);
        let shift = _mm_cvtsi32_si128(k as i32);
        let bin = &mut parts.bins[c];
        let offset = bin.len();
        bin.resize(offset + 64, 0);
        let pairs = &mut bin[offset..];
        parts.escapes.reserve(128);
        for half in 0..2 {
            let q: [_; 4] = std::array::from_fn(|j| _mm512_srl_epi32(vals[half * 4 + j], shift));
            let bytes = q.map(|v| _mm512_cvtusepi32_epi8(v));
            let mut hi = _mm512_castsi128_si512(bytes[0]);
            hi = _mm512_inserti32x4::<1>(hi, bytes[1]);
            hi = _mm512_inserti32x4::<2>(hi, bytes[2]);
            hi = _mm512_inserti32x4::<3>(hi, bytes[3]);
            let fifteen = _mm512_set1_epi8(15);
            let nibs = _mm512_min_epu8(hi, fifteen);
            let p = _mm512_cvtusepi16_epi8(_mm512_maddubs_epi16(nibs, _mm512_set1_epi16(0x0110)));
            unsafe {
                _mm256_storeu_si256(pairs.as_mut_ptr().add(half * 32).cast(), p);
            }
            let exceptions = _mm512_cmpge_epu8_mask(hi, fifteen);
            if exceptions == 0 {
                continue;
            }
            let may_wide = _mm512_cmpeq_epi8_mask(hi, _mm512_set1_epi8(-1));
            if may_wide == 0 {
                let n = parts.escapes.len();
                unsafe {
                    _mm512_mask_compressstoreu_epi8(
                        parts.escapes.as_mut_ptr().add(n).cast(),
                        exceptions,
                        _mm512_subs_epu8(hi, fifteen),
                    );
                    parts.escapes.set_len(n + exceptions.count_ones() as usize);
                }
            } else {
                for &v in &src[half * 64..half * 64 + 64] {
                    let q = fold(v) >> k;
                    if q >= 15 {
                        parts.escapes.push((q - 15).min(255) as u8);
                        if q >= 270 {
                            parts.wide.extend_from_slice(&q.to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    parts.quiet = sparse.finish();
}
#[cfg(tola_live)]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx2,popcnt")]
pub(super) unsafe fn prepare_stereo(groups: &[[i32; N]], right: &[[i32; N]], parts: &mut Parts) {
    parts.tags.clear();
    parts.tags.reserve(groups.len() + right.len());
    parts.lows.clear();
    parts.escapes.clear();
    parts.wide.clear();
    for bin in &mut parts.bins {
        bin.clear();
    }
    let mut sparse = crate::bits::Writer::default();
    sparse.bytes = std::mem::take(&mut parts.quiet);
    sparse.bytes.clear();
    let mut last = 0;
    for src in groups.iter().chain(right) {
        let vals: [_; 8] = std::array::from_fn(|i| {
            let x = unsafe { _mm512_loadu_si512(src.as_ptr().add(16 * i).cast()) };
            _mm512_xor_si512(_mm512_slli_epi32::<1>(x), _mm512_srai_epi32::<31>(x))
        });
        let g = unsafe { shape(src, &vals) };
        let k = g.k as usize;
        let c = g.ctx as usize;
        if g.k >= 112 {
            parts.tags.push(g.k.wrapping_sub(last));
            last = g.k;
            if g.k > 112 {
                for &v in src {
                    sparse.rice(fold(v), u32::from(g.k - 113));
                }
            }
            continue;
        }
        let tag = g.k * 4 + g.ctx;
        parts.tags.push(tag.wrapping_sub(last));
        last = tag;
        let offset = parts.lows.len();
        parts.lows.resize(offset + 16 * k, 0);
        dispatch!(k, pack, &vals, &mut parts.lows[offset..]);
        let shift = _mm_cvtsi32_si128(k as i32);
        let bin = &mut parts.bins[c];
        let offset = bin.len();
        bin.resize(offset + 64, 0);
        let pairs = &mut bin[offset..];
        parts.escapes.reserve(128);
        for half in 0..2 {
            let q: [_; 4] = std::array::from_fn(|j| _mm512_srl_epi32(vals[half * 4 + j], shift));
            let bytes = q.map(|v| _mm512_cvtusepi32_epi8(v));
            let mut hi = _mm512_castsi128_si512(bytes[0]);
            hi = _mm512_inserti32x4::<1>(hi, bytes[1]);
            hi = _mm512_inserti32x4::<2>(hi, bytes[2]);
            hi = _mm512_inserti32x4::<3>(hi, bytes[3]);
            let fifteen = _mm512_set1_epi8(15);
            let nibs = _mm512_min_epu8(hi, fifteen);
            let p = _mm512_cvtusepi16_epi8(_mm512_maddubs_epi16(nibs, _mm512_set1_epi16(0x0110)));
            unsafe {
                _mm256_storeu_si256(pairs.as_mut_ptr().add(half * 32).cast(), p);
            }
            let exceptions = _mm512_cmpge_epu8_mask(hi, fifteen);
            if exceptions == 0 {
                continue;
            }
            let may_wide = _mm512_cmpeq_epi8_mask(hi, _mm512_set1_epi8(-1));
            if may_wide == 0 {
                let n = parts.escapes.len();
                unsafe {
                    _mm512_mask_compressstoreu_epi8(
                        parts.escapes.as_mut_ptr().add(n).cast(),
                        exceptions,
                        _mm512_subs_epu8(hi, fifteen),
                    );
                    parts.escapes.set_len(n + exceptions.count_ones() as usize);
                }
            } else {
                for &v in &src[half * 64..half * 64 + 64] {
                    let q = fold(v) >> k;
                    if q >= 15 {
                        parts.escapes.push((q - 15).min(255) as u8);
                        if q >= 270 {
                            parts.wide.extend_from_slice(&q.to_le_bytes());
                        }
                    }
                }
            }
        }
    }
    parts.quiet = sparse.finish();
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx2,popcnt")]
pub(super) unsafe fn restore(
    pairs: &[u8],
    low: &[u8],
    k: usize,
    out: &mut [i32; 128],
    esc: &mut &[u8],
    wide: &mut &[u8],
) -> Result<()> {
    dispatch!(k, restore_width, pairs, low, out, esc, wide)
}
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2,avx2,popcnt")]
unsafe fn restore_width<const K: usize>(
    pairs: &[u8],
    low: &[u8],
    out: &mut [i32; 128],
    esc: &mut &[u8],
    wide: &mut &[u8],
) -> Result<()> {
    let k = K;
    let lows = unsafe { unpack::<K>(low) };
    let shift = _mm_cvtsi32_si128(k as i32);
    for j in 0..2 {
        let pairs = unsafe { _mm256_loadu_si256(pairs.as_ptr().add(j * 32).cast()) };
        let words = _mm512_cvtepu8_epi16(pairs);
        let hi = _mm512_or_si512(
            _mm512_srli_epi16::<4>(words),
            _mm512_slli_epi16::<8>(_mm512_and_si512(words, _mm512_set1_epi16(15))),
        );
        let m = _mm512_cmpeq_epi8_mask(hi, _mm512_set1_epi8(15));
        let ext = take(esc, m.count_ones() as usize)?;
        let e = unsafe { _mm512_maskz_expandloadu_epi8(m, ext.as_ptr().cast()) };
        let upper = _mm512_add_epi8(hi, e);
        let chunks = [
            _mm512_castsi512_si128(upper),
            _mm512_extracti32x4_epi32::<1>(upper),
            _mm512_extracti32x4_epi32::<2>(upper),
            _mm512_extracti32x4_epi32::<3>(upper),
        ];
        let exceptional = _mm512_cmpgt_epu8_mask(e, _mm512_set1_epi8(240u8 as i8));
        for (i, chunk) in chunks.into_iter().enumerate() {
            let mut q = _mm512_cvtepu8_epi32(chunk);
            let bad = (exceptional >> (16 * i)) as u16;
            if bad != 0 {
                let mut long = [0u32; 16];
                unsafe {
                    _mm512_storeu_si512(long.as_mut_ptr().cast(), q);
                }
                let mut mask = bad;
                while mask != 0 {
                    let z = mask.trailing_zeros() as usize;
                    let extra = (long[z] as u8).wrapping_sub(15);
                    long[z] = if extra == 255 {
                        u32::from_le_bytes(take(wide, 4)?.try_into().unwrap())
                    } else {
                        15 + u32::from(extra)
                    };
                    mask &= mask - 1;
                }
                q = unsafe { _mm512_loadu_si512(long.as_ptr().cast()) };
            }
            let l = lows[j * 4 + i];
            if (k >= 19 || bad != 0)
                && _mm512_cmpgt_epu32_mask(q, _mm512_set1_epi32(((1u32 << 27) >> k) as i32)) != 0
            {
                return Err("residual out of range");
            }
            let folded = _mm512_or_si512(l, _mm512_sll_epi32(q, shift));
            if (k >= 19 || bad != 0)
                && _mm512_cmpgt_epu32_mask(folded, _mm512_set1_epi32(1 << 27)) != 0
            {
                return Err("residual out of range");
            }
            let signed = _mm512_xor_si512(
                _mm512_srli_epi32::<1>(folded),
                _mm512_sub_epi32(
                    _mm512_setzero_si512(),
                    _mm512_and_si512(folded, _mm512_set1_epi32(1)),
                ),
            );
            unsafe {
                _mm512_storeu_si512(out.as_mut_ptr().add((j * 4 + i) * 16).cast(), signed);
            }
        }
    }
    Ok(())
}
