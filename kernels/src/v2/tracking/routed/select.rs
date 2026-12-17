//! Compare the normalized energy of the displaced local correlations against
//! 15 equal-width candidates from the other channel. The selectors are sent in
//! the frame header, so decoding never computes or rounds floating-point costs.
use super::CROSS;

pub(super) fn offset<const LONG: usize>(choice: usize) -> usize {
    LONG - CROSS - (choice - 1) * (LONG - CROSS) / 14
}

pub(super) fn fit<const LONG: usize>(left: &[i32], right: &[i32]) -> u8 {
    const REGIONS: usize = 12;
    let stride = if left.len() > 4096 { 96 } else { 32 };
    if left.len() < 2 * LONG {
        return 0;
    }
    let channels = [left, right];
    let mut scores = [[0.0; 16]; 2];
    for region in 0..REGIONS {
        let from = LONG + (left.len() - LONG) * region / REGIONS;
        let to = LONG + (left.len() - LONG) * (region + 1) / REGIONS;
        let count = (to - from).div_ceil(stride);
        if count < 3 {
            continue;
        }
        let shifts = channels.map(|channel| {
            let absolute = (from..to)
                .step_by(stride)
                .map(|i| u64::from(channel[i].unsigned_abs()))
                .sum::<u64>();
            (absolute / count as u64).max(1).ilog2().saturating_sub(5)
        });
        let mut correlations = [[[0i32; LONG]; 2]; 2];
        let mut energy = [0i64; 2];
        for i in (from..to).step_by(stride) {
            let current = [
                (left[i] >> shifts[0]).clamp(-96, 96),
                (right[i] >> shifts[1]).clamp(-96, 96),
            ];
            for ch in 0..2 {
                energy[ch] += i64::from(current[ch] * current[ch]);
                let history = &channels[ch][i - LONG..i];
                accumulate(history, &mut correlations[ch], current, shifts[ch]);
            }
        }
        for ch in 0..2 {
            for (choice, score) in scores[ch].iter_mut().enumerate() {
                let (source, start) = if choice == 0 {
                    (ch, 0)
                } else {
                    (1 - ch, offset::<LONG>(choice))
                };
                let norm = (energy[ch].max(1) * energy[source].max(1)) as f64;
                let sum = correlations[source][ch][start..start + CROSS]
                    .iter()
                    .map(|&value| i64::from(value) * i64::from(value))
                    .sum::<i64>();
                *score += sum as f64 / norm;
            }
        }
    }
    let mut route = 0;
    for (ch, scores) in scores.iter().enumerate() {
        let best = (1..16)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap();
        if scores[best] > scores[0] * 1.05 {
            route |= (best as u8) << (ch * 4);
        }
    }
    route
}

fn accumulate<const LONG: usize>(
    history: &[i32],
    sums: &mut [[i32; LONG]; 2],
    current: [i32; 2],
    shift: u32,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: the caller supplies exactly LONG (a multiple of 16) history samples.
        return unsafe { vector(history, sums, current, shift) };
    }
    let [left, right] = sums;
    for ((l, r), &v) in left.iter_mut().zip(right).zip(history) {
        let normalized = (v >> shift).clamp(-96, 96);
        *l += current[0] * normalized;
        *r += current[1] * normalized;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn vector<const LONG: usize>(
    history: &[i32],
    sums: &mut [[i32; LONG]; 2],
    current: [i32; 2],
    shift: u32,
) {
    use std::arch::x86_64::*;
    let shift = _mm512_set1_epi32(shift as i32);
    let low = _mm512_set1_epi32(-96);
    let high = _mm512_set1_epi32(96);
    let current = current.map(|v| _mm512_set1_epi32(v));
    for (j, window) in history.as_chunks::<16>().0.iter().enumerate() {
        // SAFETY: each source window and each destination slice spans 16 i32 values.
        unsafe {
            let x = _mm512_loadu_si512(window.as_ptr().cast());
            let x = _mm512_min_epi32(high, _mm512_max_epi32(low, _mm512_srav_epi32(x, shift)));
            for (acc, target) in sums.iter_mut().zip(current) {
                let address = acc.as_mut_ptr().add(j * 16).cast();
                _mm512_storeu_si512(
                    address,
                    _mm512_add_epi32(_mm512_loadu_si512(address), _mm512_mullo_epi32(x, target)),
                );
            }
        }
    }
}
