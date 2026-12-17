//! Wide 16-tap FIR. An i32 sample times an i16 tap, summed sixteen
//! times, fits in i64 even when validating a malformed stream.
use super::Filter;
use crate::Result;
use std::arch::x86_64::*;

#[target_feature(enable = "avx512f")]
pub(super) fn subtract(filter: &Filter, samples: &mut [i32]) {
    let taps: &[i16; 16] = filter.taps.as_slice().try_into().unwrap();
    if filter.shift >= 4
        && filter.shift <= 14
        && is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("avx512bw")
        && taps
            .iter()
            .map(|t| u32::from(t.unsigned_abs()))
            .sum::<u32>()
            <= 32767
    {
        // SAFETY: the CPU supports both packed multiplies. Bounds are checked above.
        return unsafe { subtract_split(filter, samples, taps) };
    }
    let shift = _mm_cvtsi32_si128(i32::from(filter.shift));
    let predict = |sum| {
        let x = _mm512_sra_epi64(sum, shift);
        _mm512_min_epi64(
            _mm512_set1_epi64((1 << 28) - 1),
            _mm512_max_epi64(_mm512_set1_epi64(-(1 << 28)), x),
        )
    };
    let mut end = samples.len();
    while end >= 32 {
        let start = end - 32;
        let mut even = _mm512_setzero_si512();
        let mut odd = even;
        for (j, &tap) in taps.iter().enumerate() {
            let c = _mm512_set1_epi32(i32::from(tap));
            // SAFETY: both windows are in start..end, including the unused
            // final odd element. No output is overwritten until all taps ran.
            let (a, b) = unsafe {
                let p = samples.as_ptr().add(start + j);
                (
                    _mm512_loadu_si512(p.cast()),
                    _mm512_loadu_si512(p.add(1).cast()),
                )
            };
            even = _mm512_add_epi64(even, _mm512_mul_epi32(a, c));
            odd = _mm512_add_epi64(odd, _mm512_mul_epi32(b, c));
        }
        let pred =
            _mm512_mask_blend_epi32(0xaaaa, predict(even), _mm512_slli_epi64::<32>(predict(odd)));
        // SAFETY: the last 16 samples of this 32-sample window are writable.
        unsafe {
            let dst = samples.as_mut_ptr().add(end - 16);
            let x = _mm512_loadu_si512(dst.cast());
            _mm512_storeu_si512(dst.cast(), _mm512_sub_epi32(x, pred));
        }
        end -= 16;
    }
    for i in (16..end).rev() {
        samples[i] -= filter.prediction(&samples[i - 16..i]);
    }
    for i in (1..16.min(end)).rev() {
        samples[i] -= samples[i - 1];
    }
}

// A sample is high * 65536 + low, with signed high and unsigned low.
// Bias the low word for signed dot products and undo the bias once per
// output. The L1 guard keeps even 65535 * sum(abs(taps)) in i32.
#[target_feature(enable = "avx512bw,avx512vnni")]
unsafe fn subtract_split(filter: &Filter, samples: &mut [i32], taps: &[i16; 16]) {
    const TILE: usize = 512;
    let coefficients: [__m512i; 8] = std::array::from_fn(|k| {
        let lo = u32::from(taps[2 * k] as u16);
        let hi = u32::from(taps[2 * k + 1] as u16);
        _mm512_set1_epi32((lo | (hi << 16)) as i32)
    });
    let bias = _mm512_set1_epi32(taps.iter().map(|&v| i32::from(v)).sum::<i32>() << 15);
    let shift = _mm_cvtsi32_si128(i32::from(filter.shift));
    let up = _mm_cvtsi32_si128(16 - i32::from(filter.shift));
    let limit = 1 << (13 + filter.shift);
    let predict = |hi, lo| {
        // After shifting, the low contribution is at most 2^27. A high
        // contribution beyond +/-2^29 always saturates at the final clamp.
        let hi = _mm512_max_epi32(
            _mm512_set1_epi32(-limit),
            _mm512_min_epi32(_mm512_set1_epi32(limit), hi),
        );
        let combined = _mm512_add_epi32(
            _mm512_sll_epi32(hi, up),
            _mm512_sra_epi32(_mm512_add_epi32(lo, bias), shift),
        );
        _mm512_max_epi32(
            _mm512_set1_epi32(-(1 << 28)),
            _mm512_min_epi32(_mm512_set1_epi32((1 << 28) - 1), combined),
        )
    };
    let first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let second = _mm512_add_epi32(first, _mm512_set1_epi32(8));
    let mut low = [0i16; TILE + 16];
    let mut high = [0i16; TILE + 16];
    let mut end = samples.len();
    while end >= 48 {
        let count = (end - 16).min(TILE) / 32 * 32;
        let start = end - count;
        // SAFETY: the input is count + 16 samples and is copied before
        // any writes. Each paired load uses at most 32 + 15 entries.
        unsafe {
            for i in (0..count + 16).step_by(16) {
                let x = _mm512_loadu_si512(samples.as_ptr().add(start - 16 + i).cast());
                let l = _mm512_xor_si512(x, _mm512_set1_epi32(32768));
                _mm256_storeu_si256(low.as_mut_ptr().add(i).cast(), _mm512_cvtepi32_epi16(l));
                _mm256_storeu_si256(
                    high.as_mut_ptr().add(i).cast(),
                    _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(x)),
                );
            }
            for at in (0..count).step_by(32) {
                let mut le = _mm512_setzero_si512();
                let (mut lo, mut he, mut ho) = (le, le, le);
                for (j, &c) in coefficients.iter().enumerate() {
                    let pos = at + j * 2;
                    let l = low.as_ptr().add(pos);
                    let h = high.as_ptr().add(pos);
                    le = _mm512_dpwssd_epi32(le, _mm512_loadu_si512(l.cast()), c);
                    lo = _mm512_dpwssd_epi32(lo, _mm512_loadu_si512(l.add(1).cast()), c);
                    he = _mm512_dpwssd_epi32(he, _mm512_loadu_si512(h.cast()), c);
                    ho = _mm512_dpwssd_epi32(ho, _mm512_loadu_si512(h.add(1).cast()), c);
                }
                let even = predict(he, le);
                let odd = predict(ho, lo);
                for (off, order) in [(0, first), (16, second)] {
                    let dst = samples.as_mut_ptr().add(start + at + off);
                    let pred = _mm512_permutex2var_epi32(even, order, odd);
                    let x = _mm512_loadu_si512(dst.cast());
                    _mm512_storeu_si512(dst.cast(), _mm512_sub_epi32(x, pred));
                }
            }
        }
        end = start;
    }
    for i in (16..end).rev() {
        samples[i] -= filter.prediction(&samples[i - 16..i]);
    }
    for i in (1..16.min(end)).rev() {
        samples[i] -= samples[i - 1];
    }
}

#[target_feature(enable = "avx512f")]
pub(super) fn restore(filter: &Filter, out: &mut [i32], bound: i32) -> Result<()> {
    let mut taps = [0i32; 24];
    for (dst, &c) in taps.iter_mut().zip(filter.taps.iter().rev()) {
        *dst = i32::from(c);
    }
    // Each row gives one sample's contribution to the next 16 outputs
    // after a group of four. Zero padding covers the three shifted rows.
    let weights: [[__m512i; 2]; 4] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            // SAFETY: 3-i + 8*j is at most 11. Only eight i32s are loaded.
            let raw = unsafe { _mm256_loadu_si256(taps.as_ptr().add(3 - i + 8 * j).cast()) };
            _mm512_cvtepi32_epi64(raw)
        })
    });
    let mut lo = _mm512_setzero_si512();
    let mut hi = lo;
    let mut peak = 0;
    let mut prev = 0i32;
    let n = out.len() / 4 * 4;
    for (i, group) in out[..n].as_chunks_mut::<4>().0.iter_mut().enumerate() {
        // SAFETY: four i64s fit in the 256-bit low half.
        let mut sums = [0i64; 4];
        unsafe { _mm256_storeu_si256(sums.as_mut_ptr().cast(), _mm512_castsi512_si256(lo)) };
        if i < 4 {
            for x in group.iter_mut() {
                prev = prev.wrapping_add(*x);
                *x = prev;
            }
        } else {
            for j in 0..4 {
                let mut dot = sums[j];
                for k in 0..j {
                    dot += i64::from(group[k]) * i64::from(taps[j - 1 - k]);
                }
                let prediction = (dot >> filter.shift).clamp(-(1 << 28), (1 << 28) - 1);
                group[j] = group[j].wrapping_add(prediction as i32);
            }
        }
        lo = _mm512_alignr_epi64::<4>(hi, lo);
        hi = _mm512_alignr_epi64::<4>(_mm512_setzero_si512(), hi);
        for (&sample, pair) in group.iter().zip(weights.iter()) {
            peak = peak.max(sample.unsigned_abs());
            let x = _mm512_set1_epi32(sample);
            lo = _mm512_add_epi64(lo, _mm512_mul_epi32(x, pair[0]));
            hi = _mm512_add_epi64(hi, _mm512_mul_epi32(x, pair[1]));
        }
    }
    for i in n..out.len() {
        let p = if i < 16 {
            prev
        } else {
            filter.prediction(&out[i - 16..i])
        };
        prev = p.wrapping_add(out[i]);
        out[i] = prev;
        peak = peak.max(prev.unsigned_abs());
    }
    if peak > bound as u32 {
        return Err("LPC output out of range");
    }
    Ok(())
}
