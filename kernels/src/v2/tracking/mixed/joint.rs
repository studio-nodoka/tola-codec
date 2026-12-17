//! Joint quotient and high-remainder CDF for four interleaved 40-bit rANS states.
//! Each stripe spans 256 consecutive residuals and carries a separate scale history.
use super::{
    GROUP, MAX_CODE, ans, escape, fold, group_base, read_four, read_frequencies, read_scales,
    read_section, take, unescape, unfold, write_scales, write_section, write_varint,
};
use crate::{
    Result,
    bits::{Reader, Writer},
};

mod compact;
#[cfg(target_arch = "x86_64")]
mod vector;

const STRIPES: usize = 4;
const TILE: usize = STRIPES * GROUP;
const LOWER: u64 = 1 << 24;
const TOTAL: u32 = 1 << 16;
const HIGH_DIGITS: usize = 16 * 17 / 2;
const CELLS: usize = 16 * HIGH_DIGITS;
const BUCKET_SHIFT: usize = 5;
const BUCKETS: usize = (TOTAL as usize) >> BUCKET_SHIFT;

#[derive(Clone, Copy, Default)]
struct Divisor {
    radix: u32,
    low_bits: u32,
}
#[inline]
fn split_divisor(recent: u64, prior: u64) -> Divisor {
    // A four-significant-bit divisor leaves a radix of 1..16.
    let divisor = ((5 * (recent >> 4) + 3 * prior + 4) >> 5).max(1) as u32;
    const SHAPE: [u16; 2048] = {
        let mut table = [0; 2048];
        let mut d = 1usize;
        while d < table.len() {
            let k = d.ilog2().saturating_sub(3);
            let r = if k == 0 { d } else { (d + (1 << (k - 1))) >> k };
            table[d] = (k as usize | ((r - 1) << 5)) as u16;
            d += 1;
        }
        table
    };
    if let Some(&shape) = SHAPE.get(divisor as usize) {
        Divisor {
            low_bits: u32::from(shape & 31),
            radix: u32::from(shape >> 5) + 1,
        }
    } else {
        let low_bits = divisor.ilog2() - 3;
        Divisor {
            radix: (divisor + (1 << (low_bits - 1))) >> low_bits,
            low_bits,
        }
    }
}

type Priors = [[u64; STRIPES]; 16];
fn priors(scales: &[u8], tile: usize, lanes: usize) -> Priors {
    let mut output = [[0; STRIPES]; 16];
    for lane in 0..lanes {
        let i = tile * STRIPES + lane;
        let base = group_base(scales[i]);
        let previous = group_base(scales[i.saturating_sub(1)]).clamp(base.div_ceil(2), 2 * base);
        let next =
            group_base(scales[(i + 1).min(scales.len() - 1)]).clamp(base.div_ceil(2), 2 * base);
        for (k, row) in output.iter_mut().enumerate() {
            let j = k * 16 + 8;
            let neighbor = if j < 128 { previous } else { next };
            let weight = (128 - j.min(255 - j)) as u64;
            row[lane] = (base * (256 - weight) + neighbor * weight + 128) >> 8;
        }
    }
    output
}

#[inline]
fn offset(q: u32, r: u32, h: u32) -> usize {
    (q * HIGH_DIGITS as u32 + (r - 1) * r / 2 + h) as usize
}

fn quotient_strength(freq: &[u32; 16], q: usize) -> u32 {
    let j = q.min(14);
    let left = freq[j.saturating_sub(1)];
    let right = freq[(j + 1).min(14)];
    let scale = if j == 0 || j == 14 { 16 } else { 8 };
    if left > right {
        ((scale * (left - right) + (left + right) / 2) / (left + right)).min(4)
    } else {
        0
    }
}
fn distribution(freq: &[u32; 16], start: &[u32; 16], mut store: impl FnMut(usize, u32, u32)) {
    for (q, &f) in freq.iter().enumerate() {
        if f == 0 {
            continue;
        }
        let strength = quotient_strength(freq, q);
        // Subdivide each normalized quotient interval into r high remainder digits.
        // Its minimum width is 64, giving every digit a positive frequency.
        for r in 1..=16 {
            let mut previous = 0;
            for h in 0..r {
                let t = h + 1;
                let cut = compact::CUT[strength as usize][r as usize - 1][t as usize + 1];
                let next = ((u64::from(f * 64) * u64::from(cut)) >> 30) as u32;
                store(
                    offset(q as u32, r, h),
                    start[q] * 64 + previous,
                    next - previous,
                );
                previous = next;
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Entry {
    base: u32,
    width: u32,
    reciprocal: f64,
}
const RADIX_RECIPROCALS: [u64; 16] = {
    let mut t = [0; 16];
    let mut i = 0;
    while i < 16 {
        t[i] = (1u64 << 32).div_ceil(i as u64 + 1);
        i += 1;
    }
    t
};

pub(in super::super) fn encode(values: &mut [i32], out: &mut Vec<u8>) -> Option<()> {
    if values.is_empty() {
        return Some(());
    }
    let scales: Vec<_> = values
        .chunks(GROUP)
        .map(fused_scale)
        .collect::<Option<_>>()?;
    let prefix = out.len();
    let mut low = Writer::default();
    low.bytes = std::mem::take(out);
    let mut escapes = Writer::default();
    let mut histogram = [0; 16];
    #[cfg(target_arch = "x86_64")]
    let vectorized = vector::available();
    for (i, tile) in values.chunks_mut(TILE).enumerate() {
        let priors = priors(&scales, i, tile.len().div_ceil(GROUP));
        if tile.len() == TILE {
            #[cfg(target_arch = "x86_64")]
            if vectorized {
                // SAFETY: feature detection above, full four-stripe tile and validated residual range.
                unsafe {
                    vector::prepare(tile, &priors, &mut histogram, &mut low, &mut escapes);
                }
                continue;
            }
            prepare::<true>(tile, &priors, &mut histogram, &mut low, &mut escapes)
        } else {
            prepare::<false>(tile, &priors, &mut histogram, &mut low, &mut escapes)
        }
    }
    let (frequency, start) = ans::tables(&histogram, values.len());
    *out = low.finish();
    let end = out.len();
    let mut header = Vec::with_capacity(scales.len() + escapes.bytes.len() + 64);
    for &f in &frequency[..15] {
        write_varint(&mut header, f);
    }
    write_scales(&mut header, &scales);
    write_section(&mut header, &escapes.finish());
    write_varint(&mut header, (end - prefix) as u32);
    out.reserve_exact(header.len() + values.len() * 3 / 4 + 20);
    out.resize(end + header.len(), 0);
    out.copy_within(prefix..end, prefix + header.len());
    out[prefix..prefix + header.len()].copy_from_slice(&header);
    let initial = out.len();
    out.resize(initial + 20, 0);
    let mut states = [LOWER; STRIPES];
    let mut table = vec![Entry::default(); CELLS];
    distribution(&frequency, &start, |i, base, width| {
        let reciprocal = 1.0 / f64::from(width);
        table[i] = Entry {
            width,
            base,
            reciprocal,
        };
    });
    for tile in values.chunks(TILE).rev() {
        if tile.len() == TILE {
            #[cfg(target_arch = "x86_64")]
            if vectorized {
                unsafe {
                    pack_four(tile.try_into().unwrap(), &mut states, &table, out);
                }
                continue;
            }
            pack::<true>(tile, &mut states, &table, out);
        } else {
            pack::<false>(tile, &mut states, &table, out);
        }
    }
    out[initial + 20..].reverse();
    for (i, x) in states.into_iter().enumerate() {
        out[initial + 5 * i..initial + 5 * i + 5].copy_from_slice(&x.to_le_bytes()[..5]);
    }
    Some(())
}

fn prepare<const FULL: bool>(
    tile: &mut [i32],
    priors: &Priors,
    hist: &mut [u32; 16],
    low: &mut Writer,
    escapes: &mut Writer,
) {
    let mut recent = priors[0].map(|b| 16 * b);
    for j in 0..if FULL { GROUP } else { tile.len().min(GROUP) } {
        let lanes = if FULL {
            STRIPES
        } else {
            1 + (tile.len() - 1 - j) / GROUP
        };
        for lane in 0..lanes {
            let shape = split_divisor(recent[lane], priors[j / 16][lane]);
            let value = &mut tile[lane * GROUP + j];
            let x = fold(*value);
            let y = x >> shape.low_bits;
            // y <= 2^27. The rounded-up Q32 reciprocal gives exact division for all 16 radices.
            let q = ((u64::from(y) * RADIX_RECIPROCALS[shape.radix as usize - 1]) >> 32) as u32;
            let digit = y - q * shape.radix;
            let symbol = q.min(15);
            hist[symbol as usize] += 1;
            *value = offset(symbol, shape.radix, digit) as i32;
            low.put(x & ((1 << shape.low_bits) - 1), shape.low_bits);
            if q >= 15 {
                escape(escapes, q);
            }
            recent[lane] = ((recent[lane] * 15 + 8) >> 4) + u64::from(x);
        }
    }
}

// Full stripes can renormalize at most once per symbol. Write the candidate
// word unconditionally at the next free slot and advance only when the current
// state exceeds its threshold. Whole tiles need just one output-vector append.
fn pack<const FULL: bool>(tile: &[i32], states: &mut [u64; 4], table: &[Entry], out: &mut Vec<u8>) {
    let mut words = [0u16; TILE];
    let mut count = 0;
    for j in (0..if FULL { GROUP } else { tile.len().min(GROUP) }).rev() {
        let lanes = if FULL {
            STRIPES
        } else {
            1 + (tile.len() - 1 - j) / GROUP
        };
        for lane in (0..lanes).rev() {
            let entry = table[tile[lane * GROUP + j] as usize];
            let state = states[lane];
            let width = u64::from(entry.width);
            let emit = state >= (width << 24);
            // SAFETY: count is at most the number of samples already processed here.
            unsafe {
                *words.get_unchecked_mut(count) = (state as u16).to_be();
            }
            count += usize::from(emit);
            let normalized = if emit { state >> 16 } else { state };
            let quotient = ((normalized as f64 + 0.5) * entry.reciprocal) as u64;
            states[lane] =
                normalized + quotient * (u64::from(TOTAL) - width) + u64::from(entry.base);
        }
    }
    // SAFETY: u16 has no padding; the first count entries have initialized bytes.
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), count * 2) };
    out.extend_from_slice(bytes);
}
fn fused_scale(group: &[i32]) -> Option<u8> {
    let mut sum = 0u64;
    let mut largest = 0;
    for &sample in group {
        let value = fold(sample);
        sum += u64::from(value);
        largest = largest.max(value);
    }
    if largest > MAX_CODE {
        return None;
    }
    let mean = (sum / group.len().max(1) as u64).max(1);
    let exponent = mean.ilog2();
    Some(exponent as u8 | (((((mean << 1) >> exponent) & 1) as u8) << 7))
}
struct DecoderTable {
    cells: Vec<u32>,
    buckets: Vec<u8>,
}
impl DecoderTable {
    fn new(freq: &[u32; 16], start: &[u32; 16]) -> Self {
        let mut cells = vec![0; CELLS];
        // The vector decoder gathers one byte with a four-byte unaligned read.
        let mut buckets = vec![0; 16 * BUCKETS + 3];
        distribution(freq, start, |i, base, width| {
            cells[i] = ((width - 1) << 16) | base;
        });
        for r in 1..=16 {
            let row = &mut buckets[(r - 1) * BUCKETS..r * BUCKETS];
            for (q, &freq) in freq.iter().enumerate() {
                if freq == 0 {
                    continue;
                }
                for h in 0..r {
                    let cell = cells[offset(q as u32, r as u32, h as u32)];
                    let begin = (cell & 65535) as usize;
                    let end = begin + (cell >> 16) as usize + 1;
                    row[begin.div_ceil(1 << BUCKET_SHIFT)..end.div_ceil(1 << BUCKET_SHIFT)]
                        .fill((q * 16 + h) as u8);
                }
            }
        }
        Self { cells, buckets }
    }
}
struct Header<'a> {
    freq: [u32; 16],
    start: [u32; 16],
    scales: Vec<u8>,
    low: Reader<'a>,
    escapes: Reader<'a>,
    states: [u64; STRIPES],
    data: &'a [u8],
}
impl<'a> Header<'a> {
    fn read(mut data: &'a [u8], count: usize) -> Result<Self> {
        let (freq, start) = read_frequencies(&mut data)?;
        if data.first().is_some_and(|&byte| byte > 5) {
            return Err("invalid joint scale coding");
        }
        let scales = read_scales(&mut data, count.div_ceil(GROUP))?;
        if scales.iter().any(|c| c & 31 > 27 || c & 0x60 != 0) {
            return Err("invalid joint scale");
        }
        let escapes = Reader {
            bytes: read_section(&mut data)?,
            pos: 0,
        };
        let low = Reader {
            bytes: read_section(&mut data)?,
            pos: 0,
        };
        let mut states = [0; STRIPES];
        for state in &mut states {
            let mut word = [0; 8];
            word[..5].copy_from_slice(take(&mut data, 5)?);
            *state = u64::from_le_bytes(word);
            if !(LOWER..(LOWER << 16)).contains(state) {
                return Err("invalid joint entropy state");
            }
        }

        Ok(Self {
            freq,
            start,
            scales,
            low,
            escapes,
            states,
            data,
        })
    }
    fn finish(&self) -> Result<()> {
        if !self.data.is_empty() || self.states != [LOWER; STRIPES] {
            return Err("invalid joint entropy terminator");
        }
        self.escapes.finish()?;
        self.low.finish()
    }
}

pub(in super::super) fn decode_into(data: &[u8], values: &mut [i32]) -> Result<()> {
    if values.is_empty() {
        return if data.is_empty() {
            Ok(())
        } else {
            Err("unexpected joint entropy payload")
        };
    }
    let mut header = Header::read(data, values.len())?;
    let Header {
        freq,
        start,
        scales,
        low,
        escapes,
        states,
        data,
    } = &mut header;
    let table = DecoderTable::new(freq, start);
    #[cfg(target_arch = "x86_64")]
    let vectorized = vector::available();
    for (i, tile) in values.chunks_mut(TILE).enumerate() {
        let priors = priors(scales, i, tile.len().div_ceil(GROUP));
        if tile.len() == TILE {
            #[cfg(target_arch = "x86_64")]
            if vectorized {
                // SAFETY: the table owns the terminal gather padding and the tile is complete.
                unsafe {
                    vector::unpack(tile, &priors, states, &table, low, escapes, data)?;
                }
                continue;
            }
            unpack::<true>(tile, &priors, states, &table, low, escapes, data)?;
        } else {
            unpack::<false>(tile, &priors, states, &table, low, escapes, data)?;
        }
    }
    header.finish()
}
fn unpack<const FULL: bool>(
    tile: &mut [i32],
    priors: &Priors,
    states: &mut [u64; 4],
    table: &DecoderTable,
    low: &mut Reader<'_>,
    escapes: &mut Reader<'_>,
    data: &mut &[u8],
) -> Result<()> {
    let mut recent = priors[0].map(|b| 16 * b);
    for j in 0..if FULL { GROUP } else { tile.len().min(GROUP) } {
        let lanes = if FULL {
            STRIPES
        } else {
            1 + (tile.len() - 1 - j) / GROUP
        };
        let mut shapes = [Divisor::default(); 4];
        for lane in 0..lanes {
            shapes[lane] = split_divisor(recent[lane], priors[j / 16][lane]);
        }
        let low_bits = read_four(low, shapes.map(|d| d.low_bits), lanes)?;
        for lane in 0..lanes {
            let d = shapes[lane];
            let r = d.radix;
            let x = states[lane];
            let slot = x as u32 & 65535;
            let code = table.buckets[(r as usize - 1) * BUCKETS + (slot as usize >> BUCKET_SHIFT)];
            let q = u32::from(code >> 4);
            let mut digit = u32::from(code & 15);
            // Quotient boundaries are multiples of 64, so this 32-slot bucket
            // can only underestimate the digit within the correct quotient.
            let row = offset(q, r, 0);
            let mut cell = table.cells[row + digit as usize];
            while slot > (cell & 65535) + (cell >> 16) {
                digit += 1;
                cell = table.cells[row + digit as usize];
            }
            states[lane] =
                (x >> 16) * u64::from((cell >> 16) + 1) + u64::from(slot - (cell & 65535));
            let q = if q == 15 { unescape(escapes)? } else { q };
            let folded = (u64::from(q) * u64::from(r) + u64::from(digit)) << d.low_bits
                | u64::from(low_bits[lane]);
            if folded > u64::from(MAX_CODE) {
                return Err("joint residual out of range");
            }
            recent[lane] = ((recent[lane] * 15 + 8) >> 4) + folded;
            tile[lane * GROUP + j] = unfold(folded as u32);
        }
        for state in &mut states[..lanes] {
            if *state < LOWER {
                *state = (*state << 16)
                    | u64::from(u16::from_le_bytes(take(data, 2)?.try_into().unwrap()));
            }
        }
    }
    Ok(())
}

// The normalized state is less than width * 2^24. Adding half a unit
// before multiplying by the binary64 reciprocal stays inside its integer
// quotient interval. Its margin is at least 0.5/65536, while even two
// binary64 rounding errors at 2^24 are smaller than 2^-27.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512f,avx512vl,avx512dq,avx512bw,avx512vbmi2")]
unsafe fn pack_four(
    tile: &[i32; TILE],
    states: &mut [u64; 4],
    entries: &[Entry],
    out: &mut Vec<u8>,
) {
    use std::arch::x86_64::*;
    let mut words = [0u16; TILE + 4];
    let mut count = 0;
    let mut x =
        _mm256_permute4x64_epi64::<0x1b>(unsafe { _mm256_loadu_si256(states.as_ptr().cast()) });
    let swap_bytes = _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    for j in (0..GROUP).rev() {
        let ix = _mm_setr_epi32(
            tile[3 * GROUP + j] * 2,
            tile[2 * GROUP + j] * 2,
            tile[GROUP + j] * 2,
            tile[j] * 2,
        );
        // Entry has C layout: base/width, followed by the reciprocal.
        let cells = unsafe { _mm256_i32gather_epi64::<8>(entries.as_ptr().cast(), ix) };
        let inv = unsafe { _mm256_i32gather_pd::<8>(entries.as_ptr().cast::<f64>().add(1), ix) };
        let width = _mm256_srli_epi64::<32>(cells);
        let base = _mm256_and_si256(cells, _mm256_set1_epi64x(u32::MAX as i64));
        let emit = _mm256_cmpge_epu64_mask(x, _mm256_slli_epi64::<24>(width));
        let packed =
            _mm_maskz_compress_epi16(emit, _mm_shuffle_epi8(_mm256_cvtepi64_epi16(x), swap_bytes));
        unsafe {
            _mm_storel_epi64(words.as_mut_ptr().add(count).cast(), packed);
        }
        count += emit.count_ones() as usize;
        let n = _mm256_mask_srli_epi64::<16>(x, emit, x);
        let q = _mm256_cvttpd_epu64(_mm256_mul_pd(
            _mm256_add_pd(_mm256_cvtepu64_pd(n), _mm256_set1_pd(0.5)),
            inv,
        ));
        x = _mm256_add_epi64(
            _mm256_add_epi64(n, base),
            _mm256_mullo_epi64(q, _mm256_sub_epi64(_mm256_set1_epi64x(65536), width)),
        );
    }
    unsafe {
        _mm256_storeu_si256(
            states.as_mut_ptr().cast(),
            _mm256_permute4x64_epi64::<0x1b>(x),
        );
    }
    out.extend_from_slice(unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), count * 2) });
}
