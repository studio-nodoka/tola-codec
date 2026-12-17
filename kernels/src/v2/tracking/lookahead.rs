//! Two-sample lookahead for a narrow, transposed FIR with up to sixteen taps.
//! After emitting x, state[j] contains the known contribution to output j+1.
use crate::Result;
use crate::v2::lpc::Filter;
use std::arch::x86_64::*;

pub(in crate::v2::tracking) struct History {
    sums: [i32; 16],
    coefficients: [i32; 16],
    warmup_left: usize,
    previous: i32,
}

impl History {
    pub(in crate::v2::tracking) fn new(filter: &Filter, bound: i32) -> Option<Self> {
        if !matches!(filter.taps.len(), 4 | 8 | 12 | 16)
            || filter.shift < 3
            || !std::arch::is_x86_feature_detected!("avx512f")
            || !std::arch::is_x86_feature_detected!("avx512bw")
            || !std::arch::is_x86_feature_detected!("avx512vnni")
            || filter
                .taps
                .iter()
                .map(|w| i64::from(w.unsigned_abs()))
                .sum::<i64>()
                * i64::from(bound)
                > i64::from(i32::MAX)
        {
            return None;
        }
        let mut coefficients = [0; 16];
        for (dst, &tap) in coefficients.iter_mut().zip(filter.taps.iter().rev()) {
            *dst = i32::from(tap);
        }
        Some(Self {
            sums: [0; 16],
            coefficients,
            warmup_left: filter.taps.len(),
            previous: 0,
        })
    }

    // SAFETY: callers receive this state only through new(), which checks all ISA requirements.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn restore(
        &mut self,
        values: &mut [i32],
        shift: u8,
        trim: u8,
        bound: i32,
    ) -> Result<()> {
        // SAFETY: both arrays have sixteen i32 elements. No alignment is required.
        let coefficients = unsafe { _mm512_loadu_si512(self.coefficients.as_ptr().cast()) };
        let mut sums = unsafe { _mm512_loadu_si512(self.sums.as_ptr().cast()) };
        let zero = _mm512_setzero_si512();
        let taps = PairTaps::new(coefficients, self.coefficients[0]);
        let mut peak = 0;
        let (warmup, rest) = values.split_at_mut(self.warmup_left.min(values.len()));
        self.warmup_left -= warmup.len();
        for value in warmup {
            let x = self.previous.wrapping_add(*value);
            self.previous = x;
            *value = x << trim;
            peak = peak.max(x.unsigned_abs());
            sums = _mm512_add_epi32(
                _mm512_alignr_epi32::<1>(zero, sums),
                _mm512_mullo_epi32(coefficients, _mm512_set1_epi32(x)),
            );
        }

        let (pairs, tail) = rest.as_chunks_mut::<2>();
        for [a, b] in pairs {
            let (x, y, next) = taps.restore(*a, *b, sums, shift);
            *a = x << trim;
            *b = y << trim;
            peak = peak.max(x.unsigned_abs()).max(y.unsigned_abs());
            sums = next;
        }
        if let Some(value) = tail.first_mut() {
            let x = value.wrapping_add(_mm_cvtsi128_si32(_mm512_castsi512_si128(sums)) >> shift);
            *value = x << trim;
            peak = peak.max(x.unsigned_abs());
            sums = _mm512_add_epi32(
                _mm512_alignr_epi32::<1>(zero, sums),
                _mm512_mullo_epi32(coefficients, _mm512_set1_epi32(x)),
            );
        }
        if peak > bound as u32 {
            return Err("FIR output out of range");
        }
        // SAFETY: sums has the same fixed size as the destination.
        unsafe { _mm512_storeu_si512(self.sums.as_mut_ptr().cast(), sums) };
        Ok(())
    }
}

struct PairTaps {
    current: __m512i,
    next: __m512i,
    packed: __m512i,
    lead: i32,
}
impl PairTaps {
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn new(current: __m512i, lead: i32) -> Self {
        let next = _mm512_alignr_epi32::<1>(_mm512_setzero_si512(), current);
        let packed = _mm512_or_si512(
            _mm512_slli_epi32::<16>(current),
            _mm512_and_si512(next, _mm512_set1_epi32(65535)),
        );
        Self {
            current,
            next,
            packed,
            lead,
        }
    }
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    fn restore(&self, first: i32, second: i32, sums: __m512i, shift: u8) -> (i32, i32, __m512i) {
        let head = _mm512_castsi512_si128(sums);
        let x = first.wrapping_add(_mm_cvtsi128_si32(head) >> shift);
        let next_dot = _mm_extract_epi32::<1>(head).wrapping_add(self.lead.wrapping_mul(x));
        let y = second.wrapping_add(next_dot >> shift);
        let older = _mm512_alignr_epi32::<2>(_mm512_setzero_si512(), sums);
        let updated = if i32::from(x as i16) == x && i32::from(y as i16) == y {
            let xy = _mm512_set1_epi32((y << 16) | (x & 65535));
            _mm512_dpwssd_epi32(older, self.packed, xy)
        } else {
            // Stereo difference samples can occupy seventeen bits.
            let from_x = _mm512_mullo_epi32(self.next, _mm512_set1_epi32(x));
            let from_y = _mm512_mullo_epi32(self.current, _mm512_set1_epi32(y));
            _mm512_add_epi32(older, _mm512_add_epi32(from_x, from_y))
        };
        (x, y, updated)
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn restore_four(
    taps: [__m512i; 4],
    packed: [__m512i; 2],
    co: [i32; 3],
    sums: __m512i,
    errors: &mut [i32; 4],
    shift: u8,
    trim: u8,
) -> (__m512i, u32) {
    let head = _mm512_castsi512_si128(sums);
    let [a, b, c] = co;
    let x = errors[0].wrapping_add(_mm_cvtsi128_si32(head) >> shift);
    let y = errors[1]
        .wrapping_add((_mm_extract_epi32::<1>(head).wrapping_add(a.wrapping_mul(x))) >> shift);
    let z = errors[2].wrapping_add(
        (_mm_extract_epi32::<2>(head)
            .wrapping_add(b.wrapping_mul(x))
            .wrapping_add(a.wrapping_mul(y)))
            >> shift,
    );
    let t = errors[3].wrapping_add(
        (_mm_extract_epi32::<3>(head)
            .wrapping_add(c.wrapping_mul(x))
            .wrapping_add(b.wrapping_mul(y))
            .wrapping_add(a.wrapping_mul(z)))
            >> shift,
    );
    *errors = [x << trim, y << trim, z << trim, t << trim];
    let peak = x
        .unsigned_abs()
        .max(y.unsigned_abs())
        .max(z.unsigned_abs())
        .max(t.unsigned_abs());
    let older = _mm512_alignr_epi32::<4>(_mm512_setzero_si512(), sums);
    let sum = if peak < 32768 {
        let xy = _mm512_set1_epi32((y << 16) | (x & 65535));
        let zt = _mm512_set1_epi32((t << 16) | (z & 65535));
        _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(older, packed[0], xy), packed[1], zt)
    } else {
        let mut v = older;
        for (k, n) in taps.into_iter().zip([x, y, z, t]) {
            v = _mm512_add_epi32(v, _mm512_mullo_epi32(k, _mm512_set1_epi32(n)));
        }
        v
    };
    (sum, peak)
}

impl History {
    // The two channels have independent recurrence chains. Issue their dot
    // products consecutively while keeping both sets of transposed sums live.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(in crate::v2::tracking) unsafe fn restore_pair(
        states: [&mut Self; 2],
        samples: [&mut [i32]; 2],
        shift: [u8; 2],
        trim: [u8; 2],
        bound: [i32; 2],
    ) -> Result<()> {
        let [left, right] = states;
        let [left_samples, right_samples] = samples;
        debug_assert_eq!(left_samples.len(), right_samples.len());
        let warm = left
            .warmup_left
            .max(right.warmup_left)
            .min(left_samples.len());
        let (lw, ld) = left_samples.split_at_mut(warm);
        let (rw, rd) = right_samples.split_at_mut(warm);
        if warm != 0 {
            unsafe {
                left.restore(lw, shift[0], trim[0], bound[0])?;
                right.restore(rw, shift[1], trim[1], bound[1])?;
            }
        }
        if ld.is_empty() {
            return Ok(());
        }
        // SAFETY: each history contains sixteen initialized i32 coefficients and sums.
        let mut sums = unsafe {
            [
                _mm512_loadu_si512(left.sums.as_ptr().cast()),
                _mm512_loadu_si512(right.sums.as_ptr().cast()),
            ]
        };
        let taps = [&*left, &*right].map(|state| {
            PairTaps::new(
                unsafe { _mm512_loadu_si512(state.coefficients.as_ptr().cast()) },
                state.coefficients[0],
            )
        });
        let mut peak = [0; 2];
        let shifts = [&*left, &*right].map(|state| {
            let c = unsafe { _mm512_loadu_si512(state.coefficients.as_ptr().cast()) };
            let z = _mm512_setzero_si512();
            let shifted = [
                _mm512_alignr_epi32::<3>(z, c),
                _mm512_alignr_epi32::<2>(z, c),
                _mm512_alignr_epi32::<1>(z, c),
                c,
            ];
            let packed = std::array::from_fn(|j| {
                _mm512_or_si512(
                    _mm512_and_si512(shifted[2 * j], _mm512_set1_epi32(65535)),
                    _mm512_slli_epi32::<16>(shifted[2 * j + 1]),
                )
            });
            (
                shifted,
                packed,
                [
                    state.coefficients[0],
                    state.coefficients[1],
                    state.coefficients[2],
                ],
            )
        });
        let (groups_l, ld) = ld.as_chunks_mut::<4>();
        let (groups_r, rd) = rd.as_chunks_mut::<4>();
        for (a, b) in groups_l.iter_mut().zip(groups_r) {
            for (ch, e) in [a, b].into_iter().enumerate() {
                let (f, p, c) = shifts[ch];
                let (s, high) = unsafe { restore_four(f, p, c, sums[ch], e, shift[ch], trim[ch]) };
                sums[ch] = s;
                peak[ch] = peak[ch].max(high);
            }
        }
        let (lp, lt) = ld.as_chunks_mut::<2>();
        let (rp, rt) = rd.as_chunks_mut::<2>();
        for (a, b) in lp.iter_mut().zip(rp) {
            for (channel, pair) in [a, b].into_iter().enumerate() {
                let (x, y, next) =
                    taps[channel].restore(pair[0], pair[1], sums[channel], shift[channel]);
                *pair = [x << trim[channel], y << trim[channel]];
                peak[channel] = peak[channel].max(x.unsigned_abs()).max(y.unsigned_abs());
                sums[channel] = next;
            }
        }
        if peak[0] > bound[0] as u32 || peak[1] > bound[1] as u32 {
            return Err("FIR output out of range");
        }
        unsafe {
            _mm512_storeu_si512(left.sums.as_mut_ptr().cast(), sums[0]);
            _mm512_storeu_si512(right.sums.as_mut_ptr().cast(), sums[1]);
        }
        if !lt.is_empty() {
            unsafe {
                left.restore(lt, shift[0], trim[0], bound[0])?;
                right.restore(rt, shift[1], trim[1], bound[1])?;
            }
        }
        Ok(())
    }
}
