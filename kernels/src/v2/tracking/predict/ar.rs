//! Sixteen consecutive innovations share each pair of AR coefficients.
//! Encoding can evaluate all sixteen predictions before updating the moments.
//! Decoding tries a narrow stereo recurrence and commits only after both
//! channels have passed the signed-16 range check for the entire group.
use super::{Autoregressive, MAX_INPUT};
use crate::Result;
use std::arch::x86_64::*;
fn narrow_coefficients(moment: [i64; 3]) -> (i32, i32) {
    let (a, b) = super::ar_coefficients(moment);
    (a as i32, b as i32)
}
#[target_feature(enable = "avx512f,avx512dq,avx2")]
unsafe fn moments(x: __m512i, last: __m512i, prev: __m512i) -> [i64; 3] {
    let max = _mm512_max_epu32(
        _mm512_abs_epi32(x),
        _mm512_max_epu32(_mm512_abs_epi32(last), _mm512_abs_epi32(prev)),
    );
    // Sixteen products of magnitude at most 8191 squared sum within i32.
    if _mm512_cmpgt_epu32_mask(max, _mm512_set1_epi32(8191)) == 0 {
        return [x, last, prev]
            .map(|g| i64::from(_mm512_reduce_add_epi32(_mm512_mullo_epi32(x, g))));
    }
    [x, last, prev].map(|g| {
        let a = _mm512_mul_epi32(x, g);
        let b = _mm512_mul_epi32(_mm512_srli_epi64::<32>(x), _mm512_srli_epi64::<32>(g));
        _mm512_reduce_add_epi64(_mm512_add_epi64(a, b))
    })
}
#[target_feature(enable = "avx512f,avx512dq,avx2")]
unsafe fn encode_tail(state: &mut Autoregressive, data: &mut [i32]) -> Result<()> {
    let mut history = _mm512_setzero_si512();
    history = _mm512_mask_set1_epi32(history, 1 << 14, state.previous);
    history = _mm512_mask_set1_epi32(history, 1 << 15, state.last);
    let (groups, tail) = data.as_chunks_mut::<16>();
    for group in groups {
        let (a, b) = narrow_coefficients(state.moment);
        let x = unsafe { _mm512_loadu_si512(group.as_ptr().cast()) };
        if _mm512_cmpgt_epu32_mask(_mm512_abs_epi32(x), _mm512_set1_epi32(MAX_INPUT as i32)) != 0 {
            return Err("tracking autoregression input out of range");
        }
        let last = _mm512_alignr_epi32::<15>(x, history);
        let prev = _mm512_alignr_epi32::<14>(x, history);
        let sums = unsafe { moments(x, last, prev) };
        let ca = _mm512_set1_epi32(a);
        let cb = _mm512_set1_epi32(b);
        let largest = _mm512_max_epu32(_mm512_abs_epi32(last), _mm512_abs_epi32(prev));
        // Levinson bounds the absolute sum of both taps below 12,100.
        // With history at most 131,071 the rounded prediction fits in i32.
        let pred = if _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(131071)) == 0 {
            _mm512_srai_epi32::<12>(_mm512_add_epi32(
                _mm512_set1_epi32(2048),
                _mm512_add_epi32(_mm512_mullo_epi32(last, ca), _mm512_mullo_epi32(prev, cb)),
            ))
        } else {
            let pair = |l, p| {
                _mm512_srai_epi64::<12>(_mm512_add_epi64(
                    _mm512_set1_epi64(2048),
                    _mm512_add_epi64(_mm512_mul_epi32(l, ca), _mm512_mul_epi32(p, cb)),
                ))
            };
            _mm512_mask_blend_epi32(
                0xaaaa,
                pair(last, prev),
                _mm512_slli_epi64::<32>(pair(
                    _mm512_srli_epi64::<32>(last),
                    _mm512_srli_epi64::<32>(prev),
                )),
            )
        };
        state.previous = group[14];
        state.last = group[15];
        history = x;
        for (m, v) in state.moment.iter_mut().zip(sums) {
            *m += v - (*m >> 4);
        }
        unsafe { _mm512_storeu_si512(group.as_mut_ptr().cast(), _mm512_sub_epi32(x, pred)) };
    }
    if tail.is_empty() {
        Ok(())
    } else {
        state.apply::<false>(tail)
    }
}
#[cfg(tola_file)]
#[target_feature(enable = "avx512f,avx512dq,avx2")]
pub(super) unsafe fn decode_pair<const SHARE: bool>(
    ls: &mut Autoregressive,
    rs: &mut Autoregressive,
    left: &mut [i32],
    right: &mut [i32],
) -> Result<()> {
    let (lg, lt) = left.as_chunks_mut::<16>();
    let (rg, rt) = right.as_chunks_mut::<16>();
    let initial = |s: &Autoregressive| {
        _mm512_mask_set1_epi32(
            _mm512_mask_set1_epi32(_mm512_setzero_si512(), 1 << 14, s.previous),
            1 << 15,
            s.last,
        )
    };
    let mut lh = initial(ls);
    let mut rh = initial(rs);
    let mut pair = [(0i64, 0i64); 2];
    for (j, (l, r)) in lg.iter_mut().zip(rg).enumerate() {
        if !SHARE || j % 2 == 0 {
            pair = [
                super::ar_coefficients(ls.moment),
                super::ar_coefficients(rs.moment),
            ];
        }
        let [(a, b), (c, d)] = pair;
        let mut x = ls.last;
        let mut y = rs.last;
        let mut xp = ls.previous;
        let mut yp = rs.previous;
        let mut peak = 0;
        // Advance both independent recurrences. The raw residual and lag-two
        // product can be prepared before the immediately preceding sample.
        for (le, re) in l.iter_mut().zip(r.iter_mut()) {
            let lb = ((i64::from(*le) << 12) + 2048) + b * i64::from(xp);
            let rb = ((i64::from(*re) << 12) + 2048) + d * i64::from(yp);
            let lx = (a * i64::from(x) + lb) >> 12;
            let ry = (c * i64::from(y) + rb) >> 12;
            peak = peak.max(lx.unsigned_abs()).max(ry.unsigned_abs());
            xp = x;
            yp = y;
            x = lx as i32;
            y = ry as i32;
            *le = x;
            *re = y;
        }
        if peak > u64::from(MAX_INPUT) {
            return Err("tracking autoregression input out of range");
        }
        for (state, samples, hist) in [(&mut *ls, &*l, &mut lh), (&mut *rs, &*r, &mut rh)] {
            let x = unsafe { _mm512_loadu_si512(samples.as_ptr().cast()) };
            let p = _mm512_alignr_epi32::<15>(x, *hist);
            let pp = _mm512_alignr_epi32::<14>(x, *hist);
            for (m, v) in state.moment.iter_mut().zip(unsafe { moments(x, p, pp) }) {
                *m += v - (*m >> 4);
            }
            state.last = samples[15];
            state.previous = samples[14];
            *hist = x;
        }
    }
    ls.apply::<true>(lt)?;
    rs.apply::<true>(rt)
}
#[cfg(not(tola_file))]
#[target_feature(enable = "avx512f,avx512dq,avx2")]
pub(super) unsafe fn decode_pair(
    ls: &mut Autoregressive,
    rs: &mut Autoregressive,
    left: &mut [i32],
    right: &mut [i32],
) -> Result<()> {
    let (lg, lt) = left.as_chunks_mut::<16>();
    let (rg, rt) = right.as_chunks_mut::<16>();
    let initial = |s: &Autoregressive| {
        _mm512_mask_set1_epi32(
            _mm512_mask_set1_epi32(_mm512_setzero_si512(), 1 << 14, s.previous),
            1 << 15,
            s.last,
        )
    };
    let mut lh = initial(ls);
    let mut rh = initial(rs);
    for (l, r) in lg.iter_mut().zip(rg) {
        let (a, b) = super::ar_coefficients(ls.moment);
        let (c, d) = super::ar_coefficients(rs.moment);
        let mut x = ls.last;
        let mut y = rs.last;
        let mut xp = ls.previous;
        let mut yp = rs.previous;
        let mut peak = 0;
        // Advance both independent recurrences. The raw residual and lag-two
        // product can be prepared before the immediately preceding sample.
        for (le, re) in l.iter_mut().zip(r.iter_mut()) {
            let lb = ((i64::from(*le) << 12) + 2048) + b * i64::from(xp);
            let rb = ((i64::from(*re) << 12) + 2048) + d * i64::from(yp);
            let lx = (a * i64::from(x) + lb) >> 12;
            let ry = (c * i64::from(y) + rb) >> 12;
            peak = peak.max(lx.unsigned_abs()).max(ry.unsigned_abs());
            xp = x;
            yp = y;
            x = lx as i32;
            y = ry as i32;
            *le = x;
            *re = y;
        }
        if peak > u64::from(MAX_INPUT) {
            return Err("tracking autoregression input out of range");
        }
        for (state, samples, hist) in [(&mut *ls, &*l, &mut lh), (&mut *rs, &*r, &mut rh)] {
            let x = unsafe { _mm512_loadu_si512(samples.as_ptr().cast()) };
            let p = _mm512_alignr_epi32::<15>(x, *hist);
            let pp = _mm512_alignr_epi32::<14>(x, *hist);
            for (m, v) in state.moment.iter_mut().zip(unsafe { moments(x, p, pp) }) {
                *m += v - (*m >> 4);
            }
            state.last = samples[15];
            state.previous = samples[14];
            *hist = x;
        }
    }
    ls.apply::<true>(lt)?;
    rs.apply::<true>(rt)
}

// Each row describes a separate group of 16 known input samples. Both divisions
// truncate toward zero. For reachable moments the scaled autocorrelations fit
// exactly in a binary64 mantissa; clamp the quotient before converting it.
#[target_feature(enable = "avx512f,avx512dq,avx512cd")]
pub(in crate::v2::tracking) unsafe fn coefficients8(rows: [[i64; 8]; 3]) -> ([i64; 8], [i64; 8]) {
    let [r0, r1, r2] = rows.map(|r| unsafe { _mm512_loadu_si512(r.as_ptr().cast()) });
    let down = _mm512_max_epi64(
        _mm512_sub_epi64(_mm512_set1_epi64(29), _mm512_lzcnt_epi64(r0)),
        _mm512_setzero_si512(),
    );
    let [r0, r1, r2] = [r0, r1, r2].map(|r| _mm512_srav_epi64(r, down));
    // Bound both division numerators below 2^53, including subtraction in k2.
    let max_cross = _mm512_max_epu64(_mm512_abs_epi64(r1), _mm512_abs_epi64(r2));
    if _mm512_cmpgt_epu64_mask(max_cross, _mm512_set1_epi64(1i64 << 39)) != 0 {
        let taps: [_; 8] = std::array::from_fn(|i| super::ar_coefficients(rows.map(|r| r[i])));
        return (taps.map(|v| v.0), taps.map(|v| v.1));
    }
    let energy = _mm512_add_epi64(
        _mm512_add_epi64(r0, _mm512_srli_epi64::<12>(r0)),
        _mm512_set1_epi64(1),
    );
    let ratio = |n, d| {
        let q = _mm512_div_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(
            _mm512_cvtepi64_pd(n),
            _mm512_cvtepi64_pd(d),
        );
        _mm512_cvttpd_epi64(_mm512_min_pd(
            _mm512_set1_pd(4032.),
            _mm512_max_pd(_mm512_set1_pd(-4032.), q),
        ))
    };
    let k1 = ratio(_mm512_slli_epi64::<12>(r1), energy);
    let used = _mm512_srai_epi64::<12>(_mm512_mullo_epi64(
        _mm512_srai_epi64::<12>(_mm512_mullo_epi64(energy, k1)),
        k1,
    ));
    let remaining = _mm512_max_epi64(_mm512_set1_epi64(1), _mm512_sub_epi64(energy, used));
    let k2 = ratio(
        _mm512_sub_epi64(_mm512_slli_epi64::<12>(r2), _mm512_mullo_epi64(k1, r1)),
        remaining,
    );
    let a = _mm512_sub_epi64(
        k1,
        _mm512_srai_epi64::<12>(_mm512_add_epi64(
            _mm512_mullo_epi64(k2, k1),
            _mm512_set1_epi64(2048),
        )),
    );
    unsafe {
        (
            std::mem::transmute::<__m512i, [i64; 8]>(a),
            std::mem::transmute::<__m512i, [i64; 8]>(k2),
        )
    }
}

#[cfg(tola_file)]
#[target_feature(enable = "avx512f,avx512dq,avx512cd,avx2")]
pub(super) unsafe fn encode<const GROUPS: usize>(
    state: &mut Autoregressive,
    data: &mut [i32],
) -> Result<()> {
    let count = 128 * GROUPS;
    let (head, tail) = data.split_at_mut(data.len() / count * count);
    let batches = head.chunks_exact_mut(count);
    for batch in batches {
        let mut hist = _mm512_mask_set1_epi32(_mm512_setzero_si512(), 1 << 14, state.previous);
        hist = _mm512_mask_set1_epi32(hist, 1 << 15, state.last);
        let start = hist;
        let mut rows = [[0i64; 8]; 3];
        let mut largest = _mm512_abs_epi32(hist);
        for (j, g) in batch.as_chunks::<16>().0.iter().enumerate() {
            let x = unsafe { _mm512_loadu_si512(g.as_ptr().cast()) };
            let last = _mm512_alignr_epi32::<15>(x, hist);
            let prev = _mm512_alignr_epi32::<14>(x, hist);
            largest = _mm512_max_epu32(largest, _mm512_abs_epi32(x));
            if _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(MAX_INPUT as i32)) != 0 {
                return Err("tracking autoregression input out of range");
            }
            for ((row, m), sum) in rows
                .iter_mut()
                .zip(&mut state.moment)
                .zip(unsafe { moments(x, last, prev) })
            {
                if j % GROUPS == 0 {
                    row[j / GROUPS] = *m;
                }
                *m += sum - (*m >> 4);
            }
            hist = x;
        }
        if _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(MAX_INPUT as i32)) != 0 {
            return Err("tracking autoregression input out of range");
        }
        state.previous = batch[count - 2];
        state.last = batch[count - 1];
        let (a, b) = unsafe { coefficients8(rows) };
        hist = start;
        let narrow = _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(131071)) == 0;
        for (j, g) in batch.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let x = unsafe { _mm512_loadu_si512(g.as_ptr().cast()) };
            let l = _mm512_alignr_epi32::<15>(x, hist);
            let p = _mm512_alignr_epi32::<14>(x, hist);
            let ca = _mm512_set1_epi32(a[j / GROUPS] as i32);
            let cb = _mm512_set1_epi32(b[j / GROUPS] as i32);
            let pred = if narrow {
                _mm512_srai_epi32::<12>(_mm512_add_epi32(
                    _mm512_set1_epi32(2048),
                    _mm512_add_epi32(_mm512_mullo_epi32(l, ca), _mm512_mullo_epi32(p, cb)),
                ))
            } else {
                let pair = |l, p| {
                    _mm512_srai_epi64::<12>(_mm512_add_epi64(
                        _mm512_set1_epi64(2048),
                        _mm512_add_epi64(_mm512_mul_epi32(l, ca), _mm512_mul_epi32(p, cb)),
                    ))
                };
                _mm512_mask_blend_epi32(
                    0xaaaa,
                    pair(l, p),
                    _mm512_slli_epi64::<32>(pair(
                        _mm512_srli_epi64::<32>(l),
                        _mm512_srli_epi64::<32>(p),
                    )),
                )
            };
            unsafe { _mm512_storeu_si512(g.as_mut_ptr().cast(), _mm512_sub_epi32(x, pred)) };
            hist = x;
        }
    }
    unsafe { encode_tail(state, tail) }
}

#[cfg(not(tola_file))]
#[target_feature(enable = "avx512f,avx512dq,avx512cd,avx2")]
pub(super) unsafe fn encode(state: &mut Autoregressive, data: &mut [i32]) -> Result<()> {
    let (batches, tail) = data.as_chunks_mut::<128>();
    for batch in batches {
        let mut hist = _mm512_mask_set1_epi32(_mm512_setzero_si512(), 1 << 14, state.previous);
        hist = _mm512_mask_set1_epi32(hist, 1 << 15, state.last);
        let start = hist;
        let mut rows = [[0i64; 8]; 3];
        let mut largest = _mm512_abs_epi32(hist);
        for (j, g) in batch.as_chunks::<16>().0.iter().enumerate() {
            let x = unsafe { _mm512_loadu_si512(g.as_ptr().cast()) };
            let last = _mm512_alignr_epi32::<15>(x, hist);
            let prev = _mm512_alignr_epi32::<14>(x, hist);
            largest = _mm512_max_epu32(largest, _mm512_abs_epi32(x));
            if _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(MAX_INPUT as i32)) != 0 {
                return Err("tracking autoregression input out of range");
            }
            for ((row, m), sum) in rows
                .iter_mut()
                .zip(&mut state.moment)
                .zip(unsafe { moments(x, last, prev) })
            {
                row[j] = *m;
                *m += sum - (*m >> 4);
            }
            hist = x;
        }
        if _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(MAX_INPUT as i32)) != 0 {
            return Err("tracking autoregression input out of range");
        }
        state.previous = batch[126];
        state.last = batch[127];
        let (a, b) = unsafe { coefficients8(rows) };
        hist = start;
        let narrow = _mm512_cmpgt_epu32_mask(largest, _mm512_set1_epi32(131071)) == 0;
        for (j, g) in batch.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let x = unsafe { _mm512_loadu_si512(g.as_ptr().cast()) };
            let l = _mm512_alignr_epi32::<15>(x, hist);
            let p = _mm512_alignr_epi32::<14>(x, hist);
            let ca = _mm512_set1_epi32(a[j] as i32);
            let cb = _mm512_set1_epi32(b[j] as i32);
            let pred = if narrow {
                _mm512_srai_epi32::<12>(_mm512_add_epi32(
                    _mm512_set1_epi32(2048),
                    _mm512_add_epi32(_mm512_mullo_epi32(l, ca), _mm512_mullo_epi32(p, cb)),
                ))
            } else {
                let pair = |l, p| {
                    _mm512_srai_epi64::<12>(_mm512_add_epi64(
                        _mm512_set1_epi64(2048),
                        _mm512_add_epi64(_mm512_mul_epi32(l, ca), _mm512_mul_epi32(p, cb)),
                    ))
                };
                _mm512_mask_blend_epi32(
                    0xaaaa,
                    pair(l, p),
                    _mm512_slli_epi64::<32>(pair(
                        _mm512_srli_epi64::<32>(l),
                        _mm512_srli_epi64::<32>(p),
                    )),
                )
            };
            unsafe { _mm512_storeu_si512(g.as_mut_ptr().cast(), _mm512_sub_epi32(x, pred)) };
            hist = x;
        }
    }
    unsafe { encode_tail(state, tail) }
}
