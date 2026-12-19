//! Each half of a vector follows four consecutive runs of one channel.
//! The same eight histories serve every worker count.
use super::*;
use std::arch::x86_64::*;
const CHANNELS: usize = 8;
type Lanes<'a> = [&'a mut [i32]; CHANNELS];

pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512dq")
        && is_x86_feature_detected!("avx512cd")
}

// The same transpose converts channel-major input into eight time steps
// and puts the reconstructed values back into channel order.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose(m: [__m256i; 8]) -> [__m256i; 8] {
    let mut t = m;
    for i in [0, 2, 4, 6] {
        t[i] = _mm256_unpacklo_epi32(m[i], m[i + 1]);
        t[i + 1] = _mm256_unpackhi_epi32(m[i], m[i + 1]);
    }
    let mut a = t;
    for i in [0, 1, 4, 5] {
        let j = i + i % 2;
        a[j] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
        a[j + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
    }
    for i in 0..4 {
        t[i] = _mm256_permute2x128_si256::<0x20>(a[i], a[i + 4]);
        t[i + 4] = _mm256_permute2x128_si256::<0x31>(a[i], a[i + 4]);
    }
    t
}

#[cfg(tola_file)]
#[target_feature(enable = "avx2,avx512f,avx512dq,avx512cd")]
pub(super) fn tracked<const SHARE: bool>(
    lanes: &mut Lanes<'_>,
    seeds: [[i64; 3]; 8],
) -> Result<()> {
    assert!(
        lanes
            .iter()
            .all(|lane| lane.len() == lanes[0].len() && lane.len().is_multiple_of(16))
    );
    let zero = _mm512_setzero_si512();
    // One lane per channel. Update all three moments only after the
    // 16 innovations sharing a coefficient pair have been reconstructed.
    let mut moments = std::array::from_fn::<_, 3, _>(|k| unsafe {
        std::mem::transmute::<[i64; 8], __m512i>(seeds.map(|r| r[k]))
    });
    let mut pair = ([0i64; 8], [0i64; 8]);
    let mut last = zero;
    let mut prev = zero;
    for start in (0..lanes[0].len()).step_by(16) {
        // SAFETY: coefficients8 uses the same ISA. Each row is exactly
        // eight i64s and the casts keep the channel order.
        if !SHARE || start % 32 == 0 {
            pair = unsafe { predict::ar::coefficients8(std::mem::transmute(moments)) };
        }
        let (a, b) = pair;
        let (a, b) = unsafe {
            (
                std::mem::transmute::<_, __m512i>(a),
                std::mem::transmute::<_, __m512i>(b),
            )
        };
        let mut sums = [zero; 3];
        let mut peak = zero;
        for offset in [start, start + 8] {
            // SAFETY: all lanes contain the same whole number of groups
            // of 16 samples. This load and the store cover one half group.
            let mut m = transpose(std::array::from_fn(|i| unsafe {
                _mm256_loadu_si256(lanes[i].as_ptr().add(offset).cast())
            }));
            for e in &mut m {
                let bias = _mm512_add_epi64(
                    _mm512_slli_epi64::<12>(_mm512_cvtepi32_epi64(*e)),
                    _mm512_set1_epi64(2048),
                );
                let lag = _mm512_add_epi64(bias, _mm512_mul_epi32(b, prev));
                let x = _mm512_srai_epi64::<12>(_mm512_add_epi64(_mm512_mul_epi32(a, last), lag));
                peak = _mm512_max_epu64(peak, _mm512_abs_epi64(x));
                for (s, q) in sums.iter_mut().zip([x, last, prev]) {
                    *s = _mm512_add_epi64(*s, _mm512_mul_epi32(x, q));
                }
                *e = _mm512_cvtepi64_epi32(x);
                prev = last;
                last = x;
            }
            for (dst, row) in lanes.iter_mut().zip(transpose(m)) {
                unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(offset).cast(), row) }
            }
        }
        if _mm512_cmpgt_epu64_mask(peak, _mm512_set1_epi64(predict::MAX_INPUT as i64)) != 0 {
            return Err("tracking autoregression input out of range");
        }
        for (m, s) in moments.iter_mut().zip(sums) {
            *m = _mm512_add_epi64(_mm512_sub_epi64(*m, _mm512_srai_epi64::<4>(*m)), s);
        }
    }
    Ok(())
}
#[cfg(tola_file)]
#[target_feature(enable = "avx2,avx512f,avx512dq,avx512cd")]
pub(super) fn front(
    lanes: &mut Lanes<'_>,
    filters: &[&Filter],
    bounds: &[i32],
    trims: &[u8],
) -> Result<()> {
    assert!(lanes.iter().all(|lane| lane.len() == lanes[0].len()
        && lane.len() >= 16
        && lane.len().is_multiple_of(8)));
    if filters.iter().zip(bounds).all(|(f, &b)| {
        f.taps.len() == 12
            && f.shift >= 3
            && f.taps
                .iter()
                .map(|x| i64::from(x.unsigned_abs()))
                .sum::<i64>()
                * i64::from(b)
                <= i64::from(i32::MAX)
    }) {
        return narrow(lanes, filters, bounds, trims);
    }
    if !filters
        .iter()
        .all(|f| matches!(f.taps.len(), 4 | 8 | 12 | 16))
    {
        for j in (0..8).step_by(2) {
            let [a, b] = lanes[j..].first_chunk_mut::<2>().unwrap();
            restore_fitted_pair(
                [filters[j], filters[j + 1]],
                [a, b],
                [bounds[j], bounds[j + 1]],
                [trims[j], trims[j + 1]],
            )?;
        }
        return Ok(());
    }
    if filters.iter().all(|f| f.taps.len() <= 12) {
        wide::<12>(lanes, filters, bounds, trims)
    } else {
        wide::<16>(lanes, filters, bounds, trims)
    }
}

#[cfg(tola_file)]
#[target_feature(enable = "avx2,avx512f,avx512dq,avx512cd")]
fn wide<const ORDER: usize>(
    lanes: &mut Lanes<'_>,
    filters: &[&Filter],
    bounds: &[i32],
    trims: &[u8],
) -> Result<()> {
    // Every term is an integer times the same power of two in a given
    // lane. Even sixteen i16 * i32 terms need at most 51 significant bits.
    // Binary64 thus gives exactly the fixed-point dot product. Rounding
    // down once is the original arithmetic shift, including negatives.
    let trim = unsafe {
        std::mem::transmute::<[i32; 8], __m256i>(std::array::from_fn(|i| trims[i] as i32))
    };
    let taps: [__m512d; ORDER] = std::array::from_fn(|k| unsafe {
        std::mem::transmute::<[f64; 8], __m512d>(std::array::from_fn(|i| {
            let v = filters[i].taps.iter().rev().nth(k).copied().unwrap_or(0);
            f64::from(v) / f64::from(1u32 << filters[i].shift)
        }))
    });
    let mut state = [_mm512_setzero_pd(); ORDER];
    let mut peak = _mm256_setzero_si256();
    // Run the normal warm-up for each order, then seed all 16 histories
    // with the resulting untrimmed values before predicting sample 16.
    for (i, lane) in lanes.iter_mut().enumerate() {
        filters[i].restore(&mut lane[..16], bounds[i])?;
    }
    for pos in (0..lanes[0].len()).step_by(8) {
        // SAFETY: each lane consists of complete groups of eight. Use
        // the same in-bounds range for the load and the store.
        let mut m = transpose(std::array::from_fn(|i| unsafe {
            _mm256_loadu_si256(lanes[i].as_ptr().add(pos).cast())
        }));
        for v in &mut m {
            let x = if pos >= 16 {
                let bound = _mm512_max_pd(_mm512_set1_pd(-(1i32 << 28) as f64), state[0]);
                let clipped = _mm512_min_pd(_mm512_set1_pd(((1i32 << 28) - 1) as f64), bound);
                let predicted = _mm512_cvt_roundpd_epi32::<
                    { _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC },
                >(clipped);
                _mm256_add_epi32(*v, predicted)
            } else {
                *v
            };
            peak = _mm256_max_epu32(peak, _mm256_abs_epi32(x));
            *v = _mm256_sllv_epi32(x, trim);
            let x = _mm512_cvtepi32_pd(x);
            for k in 0..ORDER - 1 {
                state[k] = _mm512_fmadd_pd(taps[k], x, state[k + 1]);
            }
            state[ORDER - 1] = _mm512_mul_pd(taps[ORDER - 1], x);
        }
        for (dst, row) in lanes.iter_mut().zip(transpose(m)) {
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(pos).cast(), row) }
        }
    }
    // SAFETY: same eight 32-bit lanes, interpreted as unsigned magnitudes.
    let max: [u32; 8] = unsafe { std::mem::transmute(peak) };
    if (0..8).any(|i| max[i] > bounds[i] as u32) {
        return Err("FIR output out of range");
    }
    Ok(())
}

#[cfg(tola_archive)]
#[target_feature(enable = "avx2,avx512f,avx512dq,avx512cd")]
pub(super) fn restore_ar(lanes: &mut Lanes<'_>, mut taps: &[u8]) -> Result<()> {
    use local_stereo::G;
    const GROUPS: usize = fold::RUN / G;
    const {
        assert!(predict::MAX_INPUT <= 1 << 20);
        assert!(fold::RUN % G == 0 && G % 16 == 0 && GROUPS % 2 == 0);
    }
    assert!(lanes.iter().all(|lane| lane.len() == fold::RUN));
    // The bitmap is in channel order. Expand it once so each group can
    // visit the four independent runs in parallel.
    let mask = super::take(&mut taps, 4 * GROUPS / 8)?;
    let mut coeff = [[0; 3]; 4 * GROUPS];
    for (i, c) in coeff.iter_mut().enumerate() {
        if mask[i / 8] & (1 << (i % 8)) != 0 {
            *c = super::take(&mut taps, 3)?
                .first_chunk::<3>()
                .unwrap()
                .map(|x| x as i8);
        }
    }

    // One lane per channel. Update all three moments only after the
    // 16 innovations sharing a coefficient pair have been reconstructed.
    let zero = _mm512_setzero_si512();
    let mut moments = [_mm512_set1_epi64(1024), zero, zero];
    let mut last = zero;
    let mut prev = zero;
    for g in 0..GROUPS {
        for start in (g * G..(g + 1) * G).step_by(16) {
            // SAFETY: coefficients8 uses the same ISA. Each row is exactly
            // eight i64s and the casts keep the channel order.
            let (a, b) = unsafe { predict::ar::coefficients8(std::mem::transmute(moments)) };
            let (a, b) = unsafe {
                (
                    std::mem::transmute::<_, __m512i>(a),
                    std::mem::transmute::<_, __m512i>(b),
                )
            };
            let mut sums = [zero; 3];
            let mut peak = zero;
            for offset in [start, start + 8] {
                // SAFETY: all lanes contain the same whole number of groups
                // of 16 samples. This load and the store cover one half group.
                let mut m = transpose(std::array::from_fn(|i| unsafe {
                    _mm256_loadu_si256(lanes[i].as_ptr().add(offset).cast())
                }));
                for e in &mut m {
                    let bias = _mm512_add_epi64(
                        _mm512_slli_epi64::<12>(_mm512_cvtepi32_epi64(*e)),
                        _mm512_set1_epi64(2048),
                    );
                    let lag = _mm512_add_epi64(bias, _mm512_mul_epi32(b, prev));
                    let x =
                        _mm512_srai_epi64::<12>(_mm512_add_epi64(_mm512_mul_epi32(a, last), lag));
                    peak = _mm512_max_epu64(peak, _mm512_abs_epi64(x));
                    for (s, q) in sums.iter_mut().zip([x, last, prev]) {
                        *s = _mm512_add_epi64(*s, _mm512_mul_epi32(x, q));
                    }
                    *e = _mm512_cvtepi64_epi32(x);
                    prev = last;
                    last = x;
                }
                for (dst, row) in lanes.iter_mut().zip(transpose(m)) {
                    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(offset).cast(), row) }
                }
            }
            if _mm512_cmpgt_epu64_mask(peak, _mm512_set1_epi64(predict::MAX_INPUT as i64)) != 0 {
                return Err("tracking autoregression input out of range");
            }
            for (m, s) in moments.iter_mut().zip(sums) {
                *m = _mm512_add_epi64(_mm512_sub_epi64(*m, _mm512_srai_epi64::<4>(*m)), s);
            }
        }
        // Apply each local correction while its two runs are hot. Autoregression
        // continues from last and prev, never from the corrected side channel.
        let (a, b) = lanes.split_at_mut(4);
        for j in 0..4 {
            let c = coeff[j * GROUPS + g];
            if c == [0; 3] {
                continue;
            }
            let x = &a[j][g * G..(g + 1) * G];
            let y = &mut b[j][g * G..(g + 1) * G];
            // The peak check above guarantees bounded anchor arithmetic.
            local_stereo::process_bounded::<true>(x, y, c);
        }
    }
    Ok(())
}
#[cfg(not(tola_file))]
#[target_feature(enable = "avx2,avx512f,avx512dq,avx512cd")]
pub(super) fn front(
    lanes: &mut Lanes<'_>,
    filters: &[&Filter],
    bounds: &[i32],
    trims: &[u8],
) -> Result<()> {
    assert!(lanes.iter().all(|lane| lane.len() == lanes[0].len()
        && lane.len() >= 16
        && lane.len().is_multiple_of(8)));
    if filters.iter().zip(bounds).all(|(f, &b)| {
        f.taps.len() == 12
            && f.shift >= 3
            && f.taps
                .iter()
                .map(|x| i64::from(x.unsigned_abs()))
                .sum::<i64>()
                * i64::from(b)
                <= i64::from(i32::MAX)
    }) {
        return narrow(lanes, filters, bounds, trims);
    }
    if !filters
        .iter()
        .all(|f| matches!(f.taps.len(), 4 | 8 | 12 | 16))
    {
        for j in (0..8).step_by(2) {
            let [a, b] = lanes[j..].first_chunk_mut::<2>().unwrap();
            restore_fitted_pair(
                [filters[j], filters[j + 1]],
                [a, b],
                [bounds[j], bounds[j + 1]],
                [trims[j], trims[j + 1]],
            )?;
        }
        return Ok(());
    }
    // SAFETY: each array has exactly the shape of its integer vector.
    let shifts = unsafe {
        std::mem::transmute::<[i64; 8], __m512i>(std::array::from_fn(|i| filters[i].shift as i64))
    };
    let trim = unsafe {
        std::mem::transmute::<[i32; 8], __m256i>(std::array::from_fn(|i| trims[i] as i32))
    };
    let taps: [__m512i; 16] = std::array::from_fn(|k| unsafe {
        std::mem::transmute::<[i64; 8], __m512i>(std::array::from_fn(|i| {
            filters[i].taps.iter().rev().nth(k).copied().unwrap_or(0) as i64
        }))
    });
    // state[k] is the known contribution to the sample k steps ahead.
    // A sum of 16 signed i32 by i16 products fits in an i64.
    let mut state = [_mm512_setzero_si512(); 16];
    let mut peak = _mm256_setzero_si256();
    // Run the normal warm-up for each order, then seed all 16 histories
    // with the resulting untrimmed values before predicting sample 16.
    for (i, lane) in lanes.iter_mut().enumerate() {
        filters[i].restore(&mut lane[..16], bounds[i])?;
    }
    for pos in (0..lanes[0].len()).step_by(8) {
        // SAFETY: each lane consists of complete groups of eight. Use
        // the same in-bounds range for the load and the store.
        let mut m = transpose(std::array::from_fn(|i| unsafe {
            _mm256_loadu_si256(lanes[i].as_ptr().add(pos).cast())
        }));
        for v in &mut m {
            let pred = _mm512_srav_epi64(state[0], shifts);
            let pred = _mm512_min_epi64(
                _mm512_set1_epi64((1 << 28) - 1),
                _mm512_max_epi64(pred, _mm512_set1_epi64(-(1 << 28))),
            );
            let x = if pos >= 16 {
                _mm256_add_epi32(*v, _mm512_cvtepi64_epi32(pred))
            } else {
                *v
            };
            peak = _mm256_max_epu32(peak, _mm256_abs_epi32(x));
            *v = _mm256_sllv_epi32(x, trim);
            let x = _mm512_cvtepi32_epi64(x);
            for k in 0..15 {
                state[k] = _mm512_add_epi64(state[k + 1], _mm512_mul_epi32(taps[k], x));
            }
            state[15] = _mm512_mul_epi32(taps[15], x);
        }
        for (dst, row) in lanes.iter_mut().zip(transpose(m)) {
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(pos).cast(), row) }
        }
    }
    // SAFETY: same eight 32-bit lanes, interpreted as unsigned magnitudes.
    let max: [u32; 8] = unsafe { std::mem::transmute(peak) };
    if (0..8).any(|i| max[i] > bounds[i] as u32) {
        return Err("FIR output out of range");
    }
    Ok(())
}
// A compact fit can use eight 32-bit accumulators per tap. The filter
// bound proves every partial sum fits for valid input. SIMD multiplication
// wraps on a malformed lane, whose first invalid sample is kept in peak.
#[target_feature(enable = "avx2")]
fn narrow(lanes: &mut Lanes<'_>, filters: &[&Filter], bounds: &[i32], trims: &[u8]) -> Result<()> {
    let vector = |v: [i32; 8]| unsafe { std::mem::transmute::<[i32; 8], __m256i>(v) };
    let shifts = vector(std::array::from_fn(|i| filters[i].shift as i32));
    let trim = vector(std::array::from_fn(|i| trims[i] as i32));
    let taps: [__m256i; 12] = std::array::from_fn(|k| {
        vector(std::array::from_fn(|i| i32::from(filters[i].taps[11 - k])))
    });
    let zero = _mm256_setzero_si256();
    let mut state = [zero; 12];
    let mut peak = zero;
    for (i, lane) in lanes.iter_mut().enumerate() {
        filters[i].restore(&mut lane[..16], bounds[i])?;
    }
    for pos in (0..lanes[0].len()).step_by(8) {
        // SAFETY: front checked all eight lengths are equal multiples of eight.
        let mut m = transpose(std::array::from_fn(|i| unsafe {
            _mm256_loadu_si256(lanes[i].as_ptr().add(pos).cast())
        }));
        for v in &mut m {
            let x = if pos >= 16 {
                _mm256_add_epi32(*v, _mm256_srav_epi32(state[0], shifts))
            } else {
                *v
            };
            peak = _mm256_max_epu32(peak, _mm256_abs_epi32(x));
            *v = _mm256_sllv_epi32(x, trim);
            for k in 0..11 {
                state[k] = _mm256_add_epi32(state[k + 1], _mm256_mullo_epi32(taps[k], x));
            }
            state[11] = _mm256_mullo_epi32(taps[11], x);
        }
        for (dst, row) in lanes.iter_mut().zip(transpose(m)) {
            // SAFETY: same disjoint, complete eight-sample ranges as the load.
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(pos).cast(), row) }
        }
    }
    let max: [u32; 8] = unsafe { std::mem::transmute(peak) };
    if (0..8).any(|i| max[i] > bounds[i] as u32) {
        return Err("FIR output out of range");
    }
    Ok(())
}
