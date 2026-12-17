//! Interleaved range-ANS states for adjacent paired symbols.
use super::{Result, take};
use std::arch::x86_64::*;
const SCALE: u32 = 4096;
#[cfg(tola_live)]
const LANES: usize = 16;
#[cfg(tola_live)]
const WAYS: usize = 1;
#[cfg(tola_file)]
const LANES: usize = 32;
#[cfg(tola_file)]
const WAYS: usize = 2;
#[cfg(tola_archive)]
const LANES: usize = 64;
#[cfg(tola_archive)]
const WAYS: usize = 4;
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Table {
    params: [u32; 256],
    inv: [f32; 256],
    decode: [i32; 4096],
}
struct Bank {
    tables: [Table; 16],
    costs: [[[u8; 4]; 256]; 4],
}
const fn build_tables() -> Bank {
    let mut tables = [Table {
        params: [0; 256],
        inv: [0.; 256],
        decode: [0; 4096],
    }; 16];
    let mut costs = [[[0u8; 4]; 256]; 4];
    let bytes = include_bytes!("frequencies.bin");
    let scores = include_bytes!("model-costs.bin");
    let mut m = 0;
    while m < 16 {
        let mut base = 0;
        let mut sym = 0;
        while sym < 256 {
            let k = (m * 256 + sym) * 2;
            let f = u16::from_le_bytes([bytes[k], bytes[k + 1]]) as u32;
            assert!(f > 0 && f <= 255);
            let mut inv = 1.0f32 / f as f32;
            if (inv as f64) * (f as f64) < 1.0 {
                inv = inv.next_up();
            }
            assert!(65536.0 * (f as f64) * ((inv as f64) * (f as f64) - 1.0) < 1.0);
            tables[m].params[sym] = (f << 16) | base;
            tables[m].inv[sym] = inv;
            let mut rank = 0;
            while rank < f {
                tables[m].decode[(base + rank) as usize] =
                    (sym as u32 | f << 8 | rank << 16) as i32;
                rank += 1;
            }
            costs[m / 4][sym][m % 4] = scores[(m / 4 * 256 + sym) * 4 + m % 4];
            base += f;
            sym += 1;
        }
        assert!(base == 4096);
        m += 1;
    }
    Bank { tables, costs }
}
static BANK: Bank = build_tables();
fn bank() -> &'static Bank {
    &BANK
}
// Each renormalized state writes one 16-bit word. Compute all offsets before
// touching the output cursor so the independent counts can execute together.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn word_bytes<const N: usize>(masks: [u16; N], popcnt: bool) -> [usize; N] {
    if popcnt {
        masks.map(|mask| {
            let count: u32;
            // SAFETY: callers have checked POPCNT once for the whole stream.
            unsafe {
                std::arch::asm!("popcnt {count:e}, {mask:e}",
                    count = out(reg) count, mask = in(reg) u32::from(mask),
                    options(pure, nomem, nostack));
            }
            2 * count as usize
        })
    } else {
        masks.map(|mask| 2 * mask.count_ones() as usize)
    }
}

#[cfg(tola_file)]
fn model(input: &[u8], context: usize) -> usize {
    // One gathered u32 holds the four model costs for a byte. Accumulate
    // even and odd bytes as separate u16 lanes across the 24 sample runs.
    let table = bank().costs[context].as_ptr().cast::<i32>();
    let scores = unsafe {
        let mut even = _mm512_setzero_si512();
        let mut odd = even;
        let mask = _mm512_set1_epi16(255);
        for j in 0..24 {
            let start = j * (input.len() - 32) / 23;
            for i in [start, start + 16] {
                let ids = _mm512_cvtepu8_epi32(_mm_loadu_si128(input.as_ptr().add(i).cast()));
                let costs = _mm512_i32gather_epi32::<4>(ids, table);
                even = _mm512_add_epi16(even, _mm512_and_si512(costs, mask));
                odd = _mm512_add_epi16(odd, _mm512_srli_epi16::<8>(costs));
            }
        }
        let low = _mm512_set1_epi32(65535);
        [
            _mm512_reduce_add_epi32(_mm512_and_si512(even, low)),
            _mm512_reduce_add_epi32(_mm512_and_si512(odd, low)),
            _mm512_reduce_add_epi32(_mm512_srli_epi32::<16>(even)),
            _mm512_reduce_add_epi32(_mm512_srli_epi32::<16>(odd)),
        ]
    };
    (0..4).min_by_key(|&m| scores[m]).unwrap()
}

// All four contexts share the same terminal states, with no padded context boundaries.
#[cfg(tola_file)]
pub(super) fn choose(bins: &[Vec<u8>; 4]) -> [usize; 4] {
    std::array::from_fn(|c| {
        if bins[c].len() < 32 {
            0
        } else {
            model(&bins[c], c)
        }
    })
}

#[cfg(tola_file)]
pub(super) fn write_all(bins: &[Vec<u8>; 4], out: &mut Vec<u8>) {
    write_with(&bins.each_ref().map(Vec::as_slice), choose(bins), out)
}

#[cfg(tola_file)]
pub(super) fn write_with(bins: &[&[u8]; 4], models: [usize; 4], out: &mut Vec<u8>) {
    if bins.iter().all(|s| s.is_empty()) {
        return;
    }
    let tag = models[0] | (models[1] << 2) | (models[2] << 4) | (models[3] << 6);
    out.push(tag as u8);
    let total: usize = bins.iter().map(|v| v.len()).sum();
    let header = out.len();
    out.extend_from_slice(&[0; 4]);
    let start = out.len();
    // At most two bytes per token, the final states, and one speculative vector store.
    out.reserve(4 * LANES + 2 * total + 32);
    let size = unsafe { encode_all(bins, models, out.as_mut_ptr().add(start)) };
    unsafe {
        out.set_len(start + size);
    }
    out[header..start].copy_from_slice(&((size as u32) | (1 << 31)).to_le_bytes());
}
#[cfg(tola_file)]
pub(super) fn skip(p: &mut &[u8], counts: [usize; 4]) -> Result<()> {
    if counts != [0; 4] {
        let header = take(p, 5)?;
        let length = u32::from_le_bytes(header[1..].try_into().unwrap());
        if length >> 31 == 0 {
            return Err("invalid section header");
        }
        take(p, (length & 0x7fff_ffff) as usize)?;
    }
    Ok(())
}

#[cfg(not(tola_file))]
fn model(input: &[u8], context: usize) -> usize {
    // One gathered u32 holds the four model costs for a byte. Accumulate
    // even and odd bytes as separate u16 lanes across the eight sample runs.
    let table = bank().costs[context].as_ptr().cast::<i32>();
    let scores = unsafe {
        let mut even = _mm512_setzero_si512();
        let mut odd = even;
        let mask = _mm512_set1_epi16(255);
        for j in 0..8 {
            let start = j * (input.len() - 32) / 7;
            for i in [start, start + 16] {
                let ids = _mm512_cvtepu8_epi32(_mm_loadu_si128(input.as_ptr().add(i).cast()));
                let costs = _mm512_i32gather_epi32::<4>(ids, table);
                even = _mm512_add_epi16(even, _mm512_and_si512(costs, mask));
                odd = _mm512_add_epi16(odd, _mm512_srli_epi16::<8>(costs));
            }
        }
        let low = _mm512_set1_epi32(65535);
        [
            _mm512_reduce_add_epi32(_mm512_and_si512(even, low)),
            _mm512_reduce_add_epi32(_mm512_and_si512(odd, low)),
            _mm512_reduce_add_epi32(_mm512_srli_epi32::<16>(even)),
            _mm512_reduce_add_epi32(_mm512_srli_epi32::<16>(odd)),
        ]
    };
    (0..4).min_by_key(|&m| scores[m]).unwrap()
}

// All four contexts share the same terminal states, with no padded context boundaries.
#[cfg(tola_archive)]
pub(super) fn write_all(bins: &[Vec<u8>; 4], out: &mut Vec<u8>) {
    if bins.iter().all(Vec::is_empty) {
        return;
    }
    let models: [usize; 4] = std::array::from_fn(|c| {
        if bins[c].len() < 32 {
            0
        } else {
            model(&bins[c], c)
        }
    });
    let tag = models[0] | (models[1] << 2) | (models[2] << 4) | (models[3] << 6);
    out.push(tag as u8);
    let total: usize = bins.iter().map(Vec::len).sum();
    let header = out.len();
    out.extend_from_slice(&[0; 4]);
    let start = out.len();
    // At most two bytes per token, the final states, and one speculative vector store.
    out.reserve(4 * LANES + 2 * total + 32);
    let size = unsafe { encode_all(bins, models, out.as_mut_ptr().add(start)) };
    unsafe {
        out.set_len(start + size);
    }
    out[header..start].copy_from_slice(&((size as u32) | (1 << 31)).to_le_bytes());
}

#[cfg(not(tola_live))]
pub(super) fn read_all(p: &mut &[u8], counts: [usize; 4], out: &mut [Vec<u8>; 4]) -> Result<()> {
    if counts == [0; 4] {
        return Ok(());
    }
    let tag = usize::from(take(p, 1)?[0]);
    let models = std::array::from_fn(|c| (tag >> (2 * c)) & 3);
    let length = u32::from_le_bytes(take(p, 4)?.try_into().unwrap());
    if length >> 31 == 0 {
        return Err("invalid vector header");
    }
    let src = take(p, (length & 0x7fff_ffff) as usize)?;
    if src.len() < 2 * LANES + LANES / 4 {
        return Err("truncated vector states");
    }
    for (buf, n) in out.iter_mut().zip(counts) {
        buf.resize(n, 0);
    }
    unsafe {
        decode_all(src, models, out)?;
    }
    Ok(())
}
#[cfg(tola_file)]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi2")]
unsafe fn encode_all(bins: &[&[u8]; 4], models: [usize; 4], out: *mut u8) -> usize {
    let mut states = [_mm512_set1_epi32(SCALE as i32); WAYS];
    let selected = (0..4).max_by_key(|&i| bins[i].len()).unwrap();
    let seed_bytes = (bins[selected].len() / LANES).min(2);
    {
        let seed = &bins[selected][bins[selected].len() - seed_bytes * LANES..];
        for (j, state) in states.iter_mut().enumerate() {
            let read = |offset| unsafe {
                _mm512_cvtepu8_epi32(_mm_loadu_si128(seed.as_ptr().add(offset + j * 16).cast()))
            };
            let payload = if seed_bytes == 2 {
                _mm512_or_si512(read(0), _mm512_slli_epi32::<8>(read(LANES)))
            } else {
                read(0)
            };
            *state = _mm512_add_epi32(*state, payload);
        }
    }
    let mut end = 0;
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    for c in (0..4).rev() {
        let t = &bank().tables[c * 4 + models[c]];
        let end_input = bins[c].len() - if c == selected { seed_bytes * LANES } else { 0 };
        for src in bins[c][..end_input].as_chunks::<LANES>().0.iter().rev() {
            let ids: [_; WAYS] = std::array::from_fn(|i| {
                _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(src.as_ptr().add(16 * i).cast()) })
            });
            let params =
                ids.map(|id| unsafe { _mm512_i32gather_epi32::<4>(id, t.params.as_ptr().cast()) });
            let inv = ids.map(|id| unsafe { _mm512_i32gather_ps::<4>(id, t.inv.as_ptr()) });
            let freq = params.map(|v| _mm512_srli_epi32::<16>(v));
            let masks: [_; WAYS] = std::array::from_fn(|j| {
                _mm512_cmpge_epu32_mask(states[j], _mm512_slli_epi32::<16>(freq[j]))
            });
            // SAFETY: popcnt was detected before entering the context loop.
            let sizes = unsafe { word_bytes(masks, popcnt) };
            for j in (0..WAYS).rev() {
                let values =
                    _mm256_maskz_compress_epi16(masks[j], _mm512_cvtepi32_epi16(states[j]));
                // Only the first popcount(mask) words belong to this step. The next store overwrites the unused suffix.
                unsafe {
                    _mm256_storeu_si256(out.add(end).cast(), values);
                }
                end += sizes[j];
            }
            for j in 0..WAYS {
                let x = _mm512_mask_srli_epi32::<16>(states[j], masks[j], states[j]);
                let q = _mm512_cvttps_epi32(_mm512_mul_round_ps::<
                    { _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC },
                >(_mm512_cvtepi32_ps(x), inv[j]));
                let bias = _mm512_and_si512(params[j], _mm512_set1_epi32(65535));
                states[j] = _mm512_add_epi32(
                    _mm512_add_epi32(x, bias),
                    _mm512_mullo_epi32(
                        q,
                        _mm512_sub_epi32(_mm512_set1_epi32(SCALE as i32), freq[j]),
                    ),
                );
            }
        }
    }

    {
        // Save optional bytes in lane order. The final masks locate both planes.
        let mut cursor = end + 64;
        let mut masks = [0u32; 2];
        for (j, &v) in states.iter().enumerate() {
            unsafe {
                _mm256_storeu_si256(out.add(end + j * 32).cast(), _mm512_cvtepi32_epi16(v));
            }
        }
        for (plane, &shift) in [16, 24].iter().enumerate() {
            for (j, &v) in states.iter().enumerate() {
                let hi = _mm512_srl_epi32(v, _mm_cvtsi32_si128(shift));
                let mask = _mm512_cmpneq_epi32_mask(hi, _mm512_setzero_si512());
                masks[plane] |= u32::from(mask) << (16 * j);
                unsafe {
                    _mm_mask_compressstoreu_epi8(
                        out.add(cursor).cast(),
                        mask,
                        _mm512_cvtepi32_epi8(hi),
                    );
                }
                cursor += mask.count_ones() as usize;
            }
        }
        for mask in masks {
            unsafe {
                out.add(cursor).cast::<u32>().write_unaligned(mask.to_le());
            }
            cursor += 4;
        }
        cursor
    }
}
#[cfg(tola_file)]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi2")]
unsafe fn decode_all(src: &[u8], models: [usize; 4], bins: &mut [Vec<u8>; 4]) -> Result<()> {
    let (mut pos, mut states) = {
        let masks = &src[src.len() - 8..];
        let m = u32::from_le_bytes(masks[..4].try_into().unwrap());
        let h = u32::from_le_bytes(masks[4..].try_into().unwrap());
        if h & !m != 0 {
            return Err("invalid terminal state mask");
        }
        let pos = src
            .len()
            .checked_sub(72 + (m.count_ones() + h.count_ones()) as usize)
            .ok_or("short terminal state planes")?;
        let mut st: [_; WAYS] = std::array::from_fn(|j| unsafe {
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(src.as_ptr().add(pos + j * 32).cast()))
        });
        let mut cursor = pos + 64;
        for (plane, mask) in [m, h].into_iter().enumerate() {
            for (j, state) in st.iter_mut().enumerate() {
                let use_mask = (mask >> (16 * j)) as u16;
                let packed = unsafe {
                    _mm_maskz_expandloadu_epi8(use_mask, src.as_ptr().add(cursor).cast())
                };
                let v = _mm512_cvtepu8_epi32(packed);
                *state = _mm512_or_si512(
                    *state,
                    _mm512_sll_epi32(v, _mm_cvtsi32_si128(16 + plane as i32 * 8)),
                );
                cursor += use_mask.count_ones() as usize;
            }
        }
        (pos, st)
    };
    for s in states {
        if _mm512_cmplt_epu32_mask(s, _mm512_set1_epi32(SCALE as i32)) != 0
            || _mm512_cmpge_epu32_mask(s, _mm512_set1_epi32((SCALE << 16) as i32)) != 0
        {
            return Err("bad initial states");
        }
    }
    let selected = (0..4).max_by_key(|&i| bins[i].len()).unwrap();
    let seed_bytes = (bins[selected].len() / LANES).min(2);
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    for c in 0..4 {
        let t = &bank().tables[c * 4 + models[c]];
        let end_output = bins[c].len() - if c == selected { seed_bytes * LANES } else { 0 };
        for out in bins[c][..end_output].as_chunks_mut::<LANES>().0 {
            let entries = states.map(|s| unsafe {
                _mm512_i32gather_epi32::<4>(
                    _mm512_and_si512(s, _mm512_set1_epi32(4095)),
                    t.decode.as_ptr(),
                )
            });
            let next: [_; WAYS] = std::array::from_fn(|j| {
                let e = entries[j];
                let freq = _mm512_and_si512(_mm512_srli_epi32::<8>(e), _mm512_set1_epi32(255));
                unsafe {
                    _mm_storeu_si128(out.as_mut_ptr().add(j * 16).cast(), _mm512_cvtepi32_epi8(e));
                }
                _mm512_add_epi32(
                    _mm512_srli_epi32::<16>(e),
                    _mm512_mullo_epi32(freq, _mm512_srli_epi32::<12>(states[j])),
                )
            });
            let masks = next.map(|v| _mm512_cmplt_epu32_mask(v, _mm512_set1_epi32(SCALE as i32)));
            // SAFETY: popcnt was detected before entering the context loop.
            let sizes = unsafe { word_bytes(masks, popcnt) };
            let total = sizes.iter().sum::<usize>();
            if total > pos {
                return Err("truncated vector words");
            }
            for j in 0..WAYS {
                pos -= sizes[j];
                let w = _mm256_maskz_expand_epi16(masks[j], unsafe {
                    _mm256_loadu_si256(src.as_ptr().add(pos).cast())
                });
                states[j] = _mm512_or_si512(
                    _mm512_mask_slli_epi32::<16>(next[j], masks[j], next[j]),
                    _mm512_cvtepu16_epi32(w),
                );
            }
        }
    }
    {
        if pos != 0 {
            return Err("extra normalization words");
        }
        let end = bins[selected].len();
        let seed = &mut bins[selected][end - seed_bytes * LANES..];
        for (j, &state) in states.iter().enumerate() {
            let data = _mm512_sub_epi32(state, _mm512_set1_epi32(SCALE as i32));
            let limit = if seed_bytes == 2 { 65535 } else { 255 };
            if _mm512_cmpgt_epu32_mask(data, _mm512_set1_epi32(limit)) != 0 {
                return Err("invalid terminal payload");
            }
            unsafe {
                _mm_storeu_si128(
                    seed.as_mut_ptr().add(j * 16).cast(),
                    _mm512_cvtepi32_epi8(data),
                );
                if seed_bytes == 2 {
                    _mm_storeu_si128(
                        seed.as_mut_ptr().add(LANES + j * 16).cast(),
                        _mm512_cvtepi32_epi8(_mm512_srli_epi32::<8>(data)),
                    );
                }
            }
        }
    }
    Ok(())
}
#[cfg(tola_archive)]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi2")]
unsafe fn encode_all(bins: &[Vec<u8>; 4], models: [usize; 4], out: *mut u8) -> usize {
    let mut states = [_mm512_set1_epi32(SCALE as i32); WAYS];
    let selected = (0..4).max_by_key(|&i| bins[i].len()).unwrap();
    let seed_bytes = (bins[selected].len() / LANES).min(2);
    {
        let seed = &bins[selected][bins[selected].len() - seed_bytes * LANES..];
        for (j, state) in states.iter_mut().enumerate() {
            let read = |offset| unsafe {
                _mm512_cvtepu8_epi32(_mm_loadu_si128(seed.as_ptr().add(offset + j * 16).cast()))
            };
            let payload = if seed_bytes == 2 {
                _mm512_or_si512(read(0), _mm512_slli_epi32::<8>(read(LANES)))
            } else {
                read(0)
            };
            *state = _mm512_add_epi32(*state, payload);
        }
    }
    let mut end = 0;
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    for c in (0..4).rev() {
        let t = &bank().tables[c * 4 + models[c]];
        let end_input = bins[c].len() - if c == selected { seed_bytes * LANES } else { 0 };
        for src in bins[c][..end_input].as_chunks::<LANES>().0.iter().rev() {
            let ids: [_; WAYS] = std::array::from_fn(|i| {
                _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(src.as_ptr().add(16 * i).cast()) })
            });
            let params =
                ids.map(|id| unsafe { _mm512_i32gather_epi32::<4>(id, t.params.as_ptr().cast()) });
            let inv = ids.map(|id| unsafe { _mm512_i32gather_ps::<4>(id, t.inv.as_ptr()) });
            let freq = params.map(|v| _mm512_srli_epi32::<16>(v));
            let masks: [_; WAYS] = std::array::from_fn(|j| {
                _mm512_cmpge_epu32_mask(states[j], _mm512_slli_epi32::<16>(freq[j]))
            });
            // SAFETY: popcnt was detected before entering the context loop.
            let sizes = unsafe { word_bytes(masks, popcnt) };
            for j in (0..WAYS).rev() {
                let values =
                    _mm256_maskz_compress_epi16(masks[j], _mm512_cvtepi32_epi16(states[j]));
                // Only the first popcount(mask) words belong to this step. The next store overwrites the unused suffix.
                unsafe {
                    _mm256_storeu_si256(out.add(end).cast(), values);
                }
                end += sizes[j];
            }
            for j in 0..WAYS {
                let x = _mm512_mask_srli_epi32::<16>(states[j], masks[j], states[j]);
                let q = _mm512_cvttps_epi32(_mm512_mul_round_ps::<
                    { _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC },
                >(_mm512_cvtepi32_ps(x), inv[j]));
                let bias = _mm512_and_si512(params[j], _mm512_set1_epi32(65535));
                states[j] = _mm512_add_epi32(
                    _mm512_add_epi32(x, bias),
                    _mm512_mullo_epi32(
                        q,
                        _mm512_sub_epi32(_mm512_set1_epi32(SCALE as i32), freq[j]),
                    ),
                );
            }
        }
    }

    {
        // Save optional bytes in lane order. The final masks locate both planes.
        let mut cursor = end + 128;
        let mut masks = [0u64; 2];
        for (j, &v) in states.iter().enumerate() {
            unsafe {
                _mm256_storeu_si256(out.add(end + j * 32).cast(), _mm512_cvtepi32_epi16(v));
            }
        }
        for (plane, &shift) in [16, 24].iter().enumerate() {
            for (j, &v) in states.iter().enumerate() {
                let hi = _mm512_srl_epi32(v, _mm_cvtsi32_si128(shift));
                let mask = _mm512_cmpneq_epi32_mask(hi, _mm512_setzero_si512());
                masks[plane] |= u64::from(mask) << (16 * j);
                unsafe {
                    _mm_mask_compressstoreu_epi8(
                        out.add(cursor).cast(),
                        mask,
                        _mm512_cvtepi32_epi8(hi),
                    );
                }
                cursor += mask.count_ones() as usize;
            }
        }
        for mask in masks {
            unsafe {
                out.add(cursor).cast::<u64>().write_unaligned(mask.to_le());
            }
            cursor += 8;
        }
        cursor
    }
}
#[cfg(tola_archive)]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi2")]
unsafe fn decode_all(src: &[u8], models: [usize; 4], bins: &mut [Vec<u8>; 4]) -> Result<()> {
    let (mut pos, mut states) = {
        let masks = &src[src.len() - 16..];
        let m = u64::from_le_bytes(masks[..8].try_into().unwrap());
        let h = u64::from_le_bytes(masks[8..].try_into().unwrap());
        if h & !m != 0 {
            return Err("invalid terminal state mask");
        }
        let pos = src
            .len()
            .checked_sub(144 + (m.count_ones() + h.count_ones()) as usize)
            .ok_or("short terminal state planes")?;
        let mut st: [_; WAYS] = std::array::from_fn(|j| unsafe {
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(src.as_ptr().add(pos + j * 32).cast()))
        });
        let mut cursor = pos + 128;
        for (plane, mask) in [m, h].into_iter().enumerate() {
            for (j, state) in st.iter_mut().enumerate() {
                let use_mask = (mask >> (16 * j)) as u16;
                let packed = unsafe {
                    _mm_maskz_expandloadu_epi8(use_mask, src.as_ptr().add(cursor).cast())
                };
                let v = _mm512_cvtepu8_epi32(packed);
                *state = _mm512_or_si512(
                    *state,
                    _mm512_sll_epi32(v, _mm_cvtsi32_si128(16 + plane as i32 * 8)),
                );
                cursor += use_mask.count_ones() as usize;
            }
        }
        (pos, st)
    };
    for s in states {
        if _mm512_cmplt_epu32_mask(s, _mm512_set1_epi32(SCALE as i32)) != 0
            || _mm512_cmpge_epu32_mask(s, _mm512_set1_epi32((SCALE << 16) as i32)) != 0
        {
            return Err("bad initial states");
        }
    }
    let selected = (0..4).max_by_key(|&i| bins[i].len()).unwrap();
    let seed_bytes = (bins[selected].len() / LANES).min(2);
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    for c in 0..4 {
        let t = &bank().tables[c * 4 + models[c]];
        let end_output = bins[c].len() - if c == selected { seed_bytes * LANES } else { 0 };
        for out in bins[c][..end_output].as_chunks_mut::<LANES>().0 {
            let entries = states.map(|s| unsafe {
                _mm512_i32gather_epi32::<4>(
                    _mm512_and_si512(s, _mm512_set1_epi32(4095)),
                    t.decode.as_ptr(),
                )
            });
            let next: [_; WAYS] = std::array::from_fn(|j| {
                let e = entries[j];
                let freq = _mm512_and_si512(_mm512_srli_epi32::<8>(e), _mm512_set1_epi32(255));
                unsafe {
                    _mm_storeu_si128(out.as_mut_ptr().add(j * 16).cast(), _mm512_cvtepi32_epi8(e));
                }
                _mm512_add_epi32(
                    _mm512_srli_epi32::<16>(e),
                    _mm512_mullo_epi32(freq, _mm512_srli_epi32::<12>(states[j])),
                )
            });
            let masks = next.map(|v| _mm512_cmplt_epu32_mask(v, _mm512_set1_epi32(SCALE as i32)));
            // SAFETY: popcnt was detected before entering the context loop.
            let sizes = unsafe { word_bytes(masks, popcnt) };
            let total = sizes.iter().sum::<usize>();
            if total > pos {
                return Err("truncated vector words");
            }
            for j in 0..WAYS {
                pos -= sizes[j];
                let w = _mm256_maskz_expand_epi16(masks[j], unsafe {
                    _mm256_loadu_si256(src.as_ptr().add(pos).cast())
                });
                states[j] = _mm512_or_si512(
                    _mm512_mask_slli_epi32::<16>(next[j], masks[j], next[j]),
                    _mm512_cvtepu16_epi32(w),
                );
            }
        }
    }
    {
        if pos != 0 {
            return Err("extra normalization words");
        }
        let end = bins[selected].len();
        let seed = &mut bins[selected][end - seed_bytes * LANES..];
        for (j, &state) in states.iter().enumerate() {
            let data = _mm512_sub_epi32(state, _mm512_set1_epi32(SCALE as i32));
            let limit = if seed_bytes == 2 { 65535 } else { 255 };
            if _mm512_cmpgt_epu32_mask(data, _mm512_set1_epi32(limit)) != 0 {
                return Err("invalid terminal payload");
            }
            unsafe {
                _mm_storeu_si128(
                    seed.as_mut_ptr().add(j * 16).cast(),
                    _mm512_cvtepi32_epi8(data),
                );
                if seed_bytes == 2 {
                    _mm_storeu_si128(
                        seed.as_mut_ptr().add(LANES + j * 16).cast(),
                        _mm512_cvtepi32_epi8(_mm512_srli_epi32::<8>(data)),
                    );
                }
            }
        }
    }
    Ok(())
}

// Live stores the bank at the end of the packet body, so the packet
// boundary already tells the reader how many bytes are left.
#[cfg(tola_live)]
pub(super) fn write_all(bins: &[Vec<u8>; 4], out: &mut Vec<u8>) {
    if bins.iter().all(Vec::is_empty) {
        return;
    }
    let models: [usize; 4] = std::array::from_fn(|c| {
        if bins[c].len() < 32 {
            0
        } else {
            model(&bins[c], c)
        }
    });
    let tag = models[0] | (models[1] << 2) | (models[2] << 4) | (models[3] << 6);
    out.push(tag as u8);
    let total: usize = bins.iter().map(Vec::len).sum();
    let start = out.len();
    // At most two bytes per token, the final states, and one speculative vector store.
    out.reserve(4 * LANES + 2 * total + 32);
    let size = unsafe { encode_all(bins, models, out.as_mut_ptr().add(start)) };
    unsafe {
        out.set_len(start + size);
    }
}

#[cfg(tola_live)]
pub(super) fn read_all(p: &mut &[u8], counts: [usize; 4], out: &mut [Vec<u8>; 4]) -> Result<()> {
    if counts == [0; 4] {
        return Ok(());
    }
    let tag = usize::from(take(p, 1)?[0]);
    let models = std::array::from_fn(|c| (tag >> (2 * c)) & 3);
    let src = std::mem::take(p);
    if src.len() < 2 * LANES + LANES / 4 {
        return Err("truncated vector states");
    }
    for (buf, n) in out.iter_mut().zip(counts) {
        buf.resize(n, 0);
    }
    unsafe {
        if std::arch::is_x86_feature_detected!("popcnt") {
            decode_popcnt(src, models, out)?;
        } else {
            decode_all(src, models, out)?;
        }
    }
    Ok(())
}
#[cfg(tola_live)]
#[target_feature(enable = "avx512f,avx512vl,avx512bw,avx512vbmi2")]
unsafe fn encode_all(
    bins: &[Vec<u8>; 4],
    models: [usize; 4],
    out: *mut u8,
) -> usize {
    let mut states = [_mm512_set1_epi32(SCALE as i32); WAYS];
    let selected = (0..4).max_by_key(|&i| bins[i].len()).unwrap();
    let seed_bytes = (bins[selected].len() / LANES).min(2);
    {
        let seed = &bins[selected][bins[selected].len() - seed_bytes * LANES..];
        for (j, state) in states.iter_mut().enumerate() {
            let read = |offset| unsafe {
                _mm512_cvtepu8_epi32(_mm_loadu_si128(seed.as_ptr().add(offset + j * 16).cast()))
            };
            let payload = if seed_bytes == 2 {
                _mm512_or_si512(read(0), _mm512_slli_epi32::<8>(read(LANES)))
            } else {
                read(0)
            };
            *state = _mm512_add_epi32(*state, payload);
        }
    }
    let mut end = 0;
    let popcnt = std::arch::is_x86_feature_detected!("popcnt");
    for c in (0..4).rev() {
        let t = &bank().tables[c * 4 + models[c]];
        let end_input = bins[c].len() - if c == selected { seed_bytes * LANES } else { 0 };
        for src in bins[c][..end_input].as_chunks::<LANES>().0.iter().rev() {
            let ids: [_; WAYS] = std::array::from_fn(|i| {
                _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(src.as_ptr().add(16 * i).cast()) })
            });
            let params =
                ids.map(|id| unsafe { _mm512_i32gather_epi32::<4>(id, t.params.as_ptr().cast()) });
            let inv = ids.map(|id| unsafe { _mm512_i32gather_ps::<4>(id, t.inv.as_ptr()) });
            let freq = params.map(|v| _mm512_srli_epi32::<16>(v));
            let masks: [_; WAYS] = std::array::from_fn(|j| {
                _mm512_cmpge_epu32_mask(states[j], _mm512_slli_epi32::<16>(freq[j]))
            });
            // SAFETY: popcnt was detected before entering the context loop.
            let sizes = unsafe { word_bytes(masks, popcnt) };
            for j in (0..WAYS).rev() {
                let values =
                    _mm256_maskz_compress_epi16(masks[j], _mm512_cvtepi32_epi16(states[j]));
                // Only the first popcount(mask) words belong to this step. The next store overwrites the unused suffix.
                unsafe {
                    _mm256_storeu_si256(out.add(end).cast(), values);
                }
                end += sizes[j];
            }
            for j in 0..WAYS {
                let x = _mm512_mask_srli_epi32::<16>(states[j], masks[j], states[j]);
                let q = _mm512_cvttps_epi32(_mm512_mul_round_ps::<
                    { _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC },
                >(_mm512_cvtepi32_ps(x), inv[j]));
                let bias = _mm512_and_si512(params[j], _mm512_set1_epi32(65535));
                states[j] = _mm512_add_epi32(
                    _mm512_add_epi32(x, bias),
                    _mm512_mullo_epi32(
                        q,
                        _mm512_sub_epi32(_mm512_set1_epi32(SCALE as i32), freq[j]),
                    ),
                );
            }
        }
    }

    {
        // Save optional bytes in lane order. The final masks locate both planes.
        let mut cursor = end + 2 * LANES;
        let mut masks = [0u64; 2];
        for (j, &v) in states.iter().enumerate() {
            unsafe {
                _mm256_storeu_si256(out.add(end + j * 32).cast(), _mm512_cvtepi32_epi16(v));
            }
        }
        for (plane, &shift) in [16, 24].iter().enumerate() {
            for (j, &v) in states.iter().enumerate() {
                let hi = _mm512_srl_epi32(v, _mm_cvtsi32_si128(shift));
                let mask = _mm512_cmpneq_epi32_mask(hi, _mm512_setzero_si512());
                masks[plane] |= u64::from(mask) << (16 * j);
                unsafe {
                    _mm_mask_compressstoreu_epi8(
                        out.add(cursor).cast(),
                        mask,
                        _mm512_cvtepi32_epi8(hi),
                    );
                }
                cursor += mask.count_ones() as usize;
            }
        }
        for mask in masks {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mask.to_le_bytes().as_ptr(),
                    out.add(cursor),
                    LANES / 8,
                );
            }
            cursor += LANES / 8;
        }
        cursor
    }
}
// Both versions use the same checked state machine. The feature list controls
// code generation for population counts on the normalization masks.
#[cfg(tola_live)]
macro_rules! decoder {
    ($name:ident, $features:literal) => {
        #[target_feature(enable = $features)]
        unsafe fn $name(
            src: &[u8],
            models: [usize; 4],
            bins: &mut [Vec<u8>; 4],
        ) -> Result<()> {
            let (mut pos, mut states) = {
                let masks = &src[src.len() - LANES / 4..];
                let plane = |bytes: &[u8]| {
                    let mut word = [0u8; 8];
                    word[..LANES / 8].copy_from_slice(bytes);
                    u64::from_le_bytes(word)
                };
                let m = plane(&masks[..LANES / 8]);
                let h = plane(&masks[LANES / 8..]);
                if h & !m != 0 {
                    return Err("invalid terminal state mask");
                }
                let pos = src
                    .len()
                    .checked_sub(
                        (2 * LANES + LANES / 4) + (m.count_ones() + h.count_ones()) as usize,
                    )
                    .ok_or("short terminal state planes")?;
                let mut st: [_; WAYS] = std::array::from_fn(|j| unsafe {
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(src.as_ptr().add(pos + j * 32).cast()))
                });
                let mut cursor = pos + 2 * LANES;
                for (plane, mask) in [m, h].into_iter().enumerate() {
                    for (j, state) in st.iter_mut().enumerate() {
                        let use_mask = (mask >> (16 * j)) as u16;
                        let packed = unsafe {
                            _mm_maskz_expandloadu_epi8(use_mask, src.as_ptr().add(cursor).cast())
                        };
                        let v = _mm512_cvtepu8_epi32(packed);
                        *state = _mm512_or_si512(
                            *state,
                            _mm512_sll_epi32(v, _mm_cvtsi32_si128(16 + plane as i32 * 8)),
                        );
                        cursor += use_mask.count_ones() as usize;
                    }
                }
                (pos, st)
            };
            for s in states {
                if _mm512_cmplt_epu32_mask(s, _mm512_set1_epi32(SCALE as i32)) != 0
                    || _mm512_cmpge_epu32_mask(s, _mm512_set1_epi32((SCALE << 16) as i32)) != 0
                {
                    return Err("bad initial states");
                }
            }
            let selected = (0..4).max_by_key(|&i| bins[i].len()).unwrap();
            let seed_bytes = (bins[selected].len() / LANES).min(2);
            let popcnt = std::arch::is_x86_feature_detected!("popcnt");
            for c in 0..4 {
                let t = &bank().tables[c * 4 + models[c]];
                let end_output = bins[c].len() - if c == selected { seed_bytes * LANES } else { 0 };
                for out in bins[c][..end_output].as_chunks_mut::<LANES>().0 {
                    let entries = states.map(|s| unsafe {
                        _mm512_i32gather_epi32::<4>(
                            _mm512_and_si512(s, _mm512_set1_epi32(4095)),
                            t.decode.as_ptr(),
                        )
                    });
                    let next: [_; WAYS] = std::array::from_fn(|j| {
                        let e = entries[j];
                        let freq =
                            _mm512_and_si512(_mm512_srli_epi32::<8>(e), _mm512_set1_epi32(255));
                        unsafe {
                            _mm_storeu_si128(
                                out.as_mut_ptr().add(j * 16).cast(),
                                _mm512_cvtepi32_epi8(e),
                            );
                        }
                        _mm512_add_epi32(
                            _mm512_srli_epi32::<16>(e),
                            _mm512_mullo_epi32(freq, _mm512_srli_epi32::<12>(states[j])),
                        )
                    });
                    let masks =
                        next.map(|v| _mm512_cmplt_epu32_mask(v, _mm512_set1_epi32(SCALE as i32)));
                    // SAFETY: popcnt was detected before entering the context loop.
                    let sizes = unsafe { word_bytes(masks, popcnt) };
                    let total = sizes.iter().sum::<usize>();
                    if total > pos {
                        return Err("truncated vector words");
                    }
                    for j in 0..WAYS {
                        pos -= sizes[j];
                        let w = _mm256_maskz_expand_epi16(masks[j], unsafe {
                            _mm256_loadu_si256(src.as_ptr().add(pos).cast())
                        });
                        states[j] = _mm512_or_si512(
                            _mm512_mask_slli_epi32::<16>(next[j], masks[j], next[j]),
                            _mm512_cvtepu16_epi32(w),
                        );
                    }
                }
            }
            {
                if pos != 0 {
                    return Err("extra normalization words");
                }
                let end = bins[selected].len();
                let seed = &mut bins[selected][end - seed_bytes * LANES..];
                for (j, &state) in states.iter().enumerate() {
                    let data = _mm512_sub_epi32(state, _mm512_set1_epi32(SCALE as i32));
                    let limit = if seed_bytes == 2 { 65535 } else { 255 };
                    if _mm512_cmpgt_epu32_mask(data, _mm512_set1_epi32(limit)) != 0 {
                        return Err("invalid terminal payload");
                    }
                    unsafe {
                        _mm_storeu_si128(
                            seed.as_mut_ptr().add(j * 16).cast(),
                            _mm512_cvtepi32_epi8(data),
                        );
                        if seed_bytes == 2 {
                            _mm_storeu_si128(
                                seed.as_mut_ptr().add(LANES + j * 16).cast(),
                                _mm512_cvtepi32_epi8(_mm512_srli_epi32::<8>(data)),
                            );
                        }
                    }
                }
            }
            Ok(())
        }
    };
}
#[cfg(tola_live)]
decoder!(decode_all, "avx512f,avx512vl,avx512bw,avx512vbmi2");
#[cfg(tola_live)]
decoder!(
    decode_popcnt,
    "avx512f,avx512vl,avx512bw,avx512vbmi2,popcnt"
);
