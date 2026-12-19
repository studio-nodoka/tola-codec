//! The two kernels process 16 or 32 coefficients per vector. The
//! four i32 lanes of the normalization vectors are ordered long left/right,
//! short left/right. Their arithmetic is identical to the portable predictor.
#[cfg(tola_archive)]
use super::{
    CROSS, FAST_GAIN, GAIN, GROUP, Predictor, Pulse, ROWS, SHORT, SHORT_LEVEL, SPAN, TILE,
};
#[cfg(tola_file)]
use super::{CROSS, GROUP, Predictor, SHORT, TILE};
use crate::Result;
use std::arch::x86_64::*;

include!("history.rs");

// The two kernels share the state transitions. Expanding this loop under each target-feature
// attribute keeps the current coefficient vectors in the appropriate hardware registers.
#[cfg(tola_file)]
macro_rules! run_stereo_tiles {
    ($filter:ident,$left:ident,$right:ident,$decode:ident,$wide:literal,$step:expr) => {{
        let mut predict_long = $step;
        // Keep the four quantized corrections together through the next update.
        let mut adjust = _mm_setr_epi32(
            $filter.long_adjust[0] as i32, $filter.long_adjust[1] as i32,
            $filter.short_adjust[0] as i32, $filter.short_adjust[1] as i32,
        );
        let mut short_weights = [_mm256_setzero_si256(); 2];
        for (ch, w) in short_weights.iter_mut().enumerate() {
            *w = unsafe { _mm256_loadu_si256($filter.short_weights[ch].as_ptr().cast()) };
        }
        // Only the AVX-512 kernel supplies $wide. Keep both histories
        // live across tiles and save them once, including on short calls.
        let mut window = if $wide && LONG == 160 {
            // SAFETY: vector() requires AVX2 and AVX-512BW.
            Some(unsafe { ShortWindow::load(&$filter.middle, &$filter.middle_gradient) })
        } else {
            None
        };
        for (left, right) in $left.chunks_mut(TILE).zip($right.chunks_mut(TILE)) {
            let count = left.len();
            // On encode the whole input tile is already known. Pack it
            // before the loop so a wide read never overlaps a fresh word store.
            if !$decode && LONG == 160 {
                for (ch, lane) in [&*left, &*right].into_iter().enumerate() {
                    let dst = &mut $filter.input[ch].0[LONG + 1..][..count];
                    for (d, s) in dst.iter_mut().zip(lane) {
                        *d = (*s).clamp(-32768, 32767) as i16;
                    }
                }
            }
            for (group, (left, right)) in left
                .chunks_mut(GROUP)
                .zip(right.chunks_mut(GROUP))
                .enumerate()
            {
                let group_len = left.len();
                // Every numerator is below 2^22. For a noninteger n/d, the
                // distance to the nearest integer is at least 1/d, while the
                // binary32 division error is at most (n/d)*2^-23. This gives
                // exact integer truncation. For d >= 2^24 the quotient is < 1.
                // SAFETY: levels holds four i32 lanes.
                let levels = unsafe { _mm_loadu_si128($filter.levels.as_ptr().cast()) };
                let positive = _mm_max_epi32(levels, _mm_set1_epi32(1));
                let long_target = (TARGET << 16) as f32;
                let targets = _mm_setr_ps(long_target, long_target, 3932160.0, 3932160.0);
                let scales = _mm_cvttps_epi32(_mm_div_ps(targets, _mm_cvtepi32_ps(positive)));
                let cap = _mm_slli_epi32::<3>(positive);
                // On encode the long filter's gradients depend only on the
                // original inputs and the previous group's levels. Fill all 16
                // slots now, before the overlapping history loads start.
                let ready = !$decode && $wide && LONG == 160 && group_len == GROUP;
                if ready {
                    // SAFETY: this branch runs only in the AVX-512BW kernel.
                    // The complete group fits in the tile's trailing storage.
                    #[allow(unused_unsafe)]
                    unsafe {
                        for (ch, src) in [&*left, &*right].into_iter().enumerate() {
                            let scale = _mm512_set1_epi32(if ch == 0 {
                                _mm_cvtsi128_si32(scales)
                            } else {
                                _mm_extract_epi32::<1>(scales)
                            });
                            let limit = _mm512_set1_epi32(if ch == 0 {
                                _mm_cvtsi128_si32(cap)
                            } else {
                                _mm_extract_epi32::<1>(cap)
                            });
                            let x = _mm512_loadu_si512(src.as_ptr().cast());
                            let clipped = _mm512_min_epi32(limit, _mm512_max_epi32(
                                _mm512_sub_epi32(_mm512_setzero_si512(), limit), x));
                            let g = _mm512_srai_epi32::<16>(_mm512_add_epi32(
                                _mm512_mullo_epi32(clipped, scale), _mm512_set1_epi32(32768)));
                            let g = _mm512_min_epi32(_mm512_set1_epi32(96),
                                _mm512_max_epi32(_mm512_set1_epi32(-96), g));
                            let dst = &mut $filter.gradient[ch].0[LONG + 1 + group * GROUP..];
                            _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm512_cvtepi32_epi16(g));
                        }
                    }
                }
                let mut absolute_sum = _mm_setzero_si128();
                let mut max_output = _mm_setzero_si128();
                let mut max_residual = _mm_setzero_si128();
                for (j, (left, right)) in left.iter_mut().zip(right).enumerate() {
                    let prev = group * GROUP + j;
                    let pos = prev + 1;
                    let scaled = _mm_slli_epi32::<6>(adjust);
                    let long = predict_long($filter, prev, pos, scaled);
                    let short = if LONG == 160 && $wide {
                        // SAFETY: only the wide instantiation sets $wide. Its
                        // target features cover this stereo register operation.
                        // The AVX2 expansion needs the explicit block even though
                        // this branch is unreachable there.
                        #[allow(unused_unsafe)]
                        unsafe {
                            // One stereo register holds both 16-tap corrections.
                            let w = window.as_ref().unwrap();
                            let join =
                                |lo, hi| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                            let split =
                                |x| [_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x)];
                            let step = _mm512_permutexvar_epi16(
                                join(_mm256_set1_epi16(4), _mm256_set1_epi16(6)),
                                _mm512_castsi128_si512(scaled),
                            );
                            let now = join(short_weights[0], short_weights[1]);
                            let next = _mm512_add_epi16(
                                now,
                                _mm512_mulhrs_epi16(w.gradients, step),
                            );
                            short_weights = split(next);
                            split(_mm512_madd_epi16(next, w.samples))
                        }
                    } else {
                        std::array::from_fn::<_, 2, _>(|ch| {
                            let (g, x) = if let Some(w) = &window {
                                // SAFETY: a window exists only in vector().
                                unsafe { w.lane(ch) }
                            } else {
                                // SAFETY: pos <= TILE and both histories hold SHORT + TILE + 1.
                                unsafe {
                                    (
                                        _mm256_loadu_si256(
                                            $filter.middle_gradient[ch].0.as_ptr().add(prev).cast(),
                                        ),
                                        _mm256_loadu_si256(
                                            $filter.middle[ch].0.as_ptr().add(pos).cast(),
                                        ),
                                    )
                                }
                            };
                            let step = if ch == 0 {
                                _mm256_broadcastw_epi16(_mm_srli_si128::<8>(scaled))
                            } else {
                                _mm256_broadcastw_epi16(_mm_srli_si128::<12>(scaled))
                            };
                            let weight = &mut short_weights[ch];
                            *weight = _mm256_add_epi16(*weight, _mm256_mulhrs_epi16(g, step));
                            _mm256_madd_epi16(*weight, x)
                        })
                    };
                    let halves = |v| {
                        _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
                    };
                    let long = _mm_hadd_epi32(halves(long[0]), halves(long[1]));
                    let short = _mm_hadd_epi32(halves(short[0]), halves(short[1]));
                    let sums = _mm_hadd_epi32(long, short);
                    let prediction = _mm_srav_epi32(
                        _mm_add_epi32(sums, _mm_setr_epi32(8192, 8192, 2048, 2048)),
                        _mm_setr_epi32(14, 14, 12, 12),
                    );
                    let long = _mm_unpacklo_epi64(prediction, prediction);
                    let short = _mm_unpackhi_epi64(prediction, prediction);
                    let value = _mm_setr_epi32(*left, *right, *left, *right);
                    let (input, middle, error) = if $decode {
                        max_residual = _mm_max_epu32(max_residual, _mm_abs_epi32(value));
                        let middle = _mm_add_epi32(value, short);
                        (_mm_add_epi32(middle, long), middle, value)
                    } else {
                        let middle = _mm_sub_epi32(value, long);
                        (value, middle, _mm_sub_epi32(middle, short))
                    };
                    let samples = _mm_unpacklo_epi64(input, middle);
                    let errors = _mm_unpacklo_epi64(middle, error);
                    let abs = _mm_abs_epi32(samples);
                    absolute_sum = _mm_add_epi32(absolute_sum, abs);
                    if $decode {
                        max_output = _mm_max_epu32(max_output, abs);
                    }
                    let normalize = |x, limit| {
                        let clipped = _mm_min_epi32(
                            cap,
                            _mm_max_epi32(_mm_sub_epi32(_mm_setzero_si128(), cap), x),
                        );
                        let q = _mm_srai_epi32::<16>(_mm_add_epi32(
                            _mm_mullo_epi32(clipped, scales),
                            _mm_set1_epi32(32768),
                        ));
                        _mm_min_epi32(
                            _mm_set1_epi32(limit),
                            _mm_max_epi32(_mm_set1_epi32(-limit), q),
                        )
                    };
                    let history = _mm_packs_epi32(samples, normalize(samples, 96));
                    if $decode || LONG != 160 {
                        $filter.input[0].0[pos + LONG] = _mm_extract_epi16::<0>(history) as i16;
                        $filter.input[1].0[pos + LONG] = _mm_extract_epi16::<1>(history) as i16;
                    }
                    if !ready {
                        $filter.gradient[0].0[pos + LONG] = _mm_extract_epi16::<4>(history) as i16;
                        $filter.gradient[1].0[pos + LONG] = _mm_extract_epi16::<5>(history) as i16;
                    }
                    if let Some(w) = &mut window {
                        // SAFETY: a window exists only in vector().
                        unsafe { w.push(history) };
                    } else {
                        $filter.middle[0].0[pos + SHORT] = _mm_extract_epi16::<2>(history) as i16;
                        $filter.middle[1].0[pos + SHORT] = _mm_extract_epi16::<3>(history) as i16;
                        $filter.middle_gradient[0].0[pos + SHORT] =
                            _mm_extract_epi16::<6>(history) as i16;
                        $filter.middle_gradient[1].0[pos + SHORT] =
                            _mm_extract_epi16::<7>(history) as i16;
                    }
                    adjust = normalize(errors, 80);
                    let out = if $decode { input } else { error };
                    *left = _mm_extract_epi32::<0>(out);
                    *right = _mm_extract_epi32::<1>(out);
                }
                if $decode {
                    let above = |x, limit| {
                        _mm_movemask_epi8(_mm_cmpeq_epi32(
                            _mm_min_epu32(x, _mm_set1_epi32(limit)),
                            x,
                        )) != 65535
                    };
                    if above(max_output, 1 << 25) || above(max_residual, (1 << 26) - 1) {
                        return Err("stereo prediction sample out of range");
                    }
                }
                if group_len == GROUP {
                    let mean = _mm_srli_epi32::<4>(absolute_sum);
                    let updated = _mm_srli_epi32::<1>(_mm_add_epi32(levels, mean));
                    // SAFETY: four nonnegative i32 level accumulators.
                    unsafe { _mm_storeu_si128($filter.levels.as_mut_ptr().cast(), updated) };
                } else {
                    let mut sums = [0; 4];
                    unsafe { _mm_storeu_si128(sums.as_mut_ptr().cast(), absolute_sum) };
                    $filter.update_levels(sums, group_len);
                }
            }
            $filter.advance(count);
        }
        $filter.long_adjust = [
            _mm_extract_epi32::<0>(adjust) as i16,
            _mm_extract_epi32::<1>(adjust) as i16,
        ];
        $filter.short_adjust = [
            _mm_extract_epi32::<2>(adjust) as i16,
            _mm_extract_epi32::<3>(adjust) as i16,
        ];
        if let Some(w) = window {
            // SAFETY: a window exists only in vector().
            unsafe { w.store(&mut $filter.middle, &mut $filter.middle_gradient) };
        }
        for (ch, w) in short_weights.into_iter().enumerate() {
            unsafe { _mm256_storeu_si256($filter.short_weights[ch].as_mut_ptr().cast(), w) }
        }
    }};
}

#[cfg(tola_file)]
impl<const LONG: usize, const HISTORY: usize, const VECTORS: usize, const TARGET: i32>
    Predictor<LONG, HISTORY, VECTORS, TARGET>
{
    #[target_feature(enable = "avx2,avx512bw,avx512vnni")]
    pub(super) unsafe fn vector<const DECODE: bool>(
        &mut self,
        left: &mut [i32],
        right: &mut [i32],
    ) -> Result<()> {
        let mut storage = [[_mm512_setzero_si512(); 2]; VECTORS];
        let weights = &mut storage[..];
        // SAFETY: each vector covers 32 of the LONG taps.
        for (i, pair) in weights.iter_mut().enumerate() {
            for (ch, w) in pair.iter_mut().enumerate() {
                *w = unsafe {
                    _mm512_loadu_si512(
                        self.long_weights[ch]
                            .as_flattened()
                            .as_ptr()
                            .add(i * 32)
                            .cast(),
                    )
                };
            }
        }
        run_stereo_tiles!(
            self,
            left,
            right,
            DECODE,
            true,
            |filter: &Self, prev: usize, pos: usize, scaled: __m128i| {
                let long_step = [
                    _mm512_broadcastw_epi16(scaled),
                    _mm512_broadcastw_epi16(_mm_srli_si128::<4>(scaled)),
                ];
                let mut long = [_mm512_setzero_si512(); 2];
                for (i, pair) in weights.iter_mut().enumerate() {
                    for (ch, w) in pair.iter_mut().enumerate() {
                        let k = i * 32;
                        let (gradient, input) = {
                            let (source, start) = if k < CROSS {
                                let (src, off) = filter.routes[ch];
                                (src, off + k)
                            } else {
                                (ch, k)
                            };
                            (
                                filter.gradient[source]
                                    .0
                                    .as_ptr()
                                    .wrapping_add(prev + start),
                                filter.input[source].0.as_ptr().wrapping_add(pos + start),
                            )
                        };
                        // SAFETY: the selected span lies inside the corresponding channel history.
                        let (g, x) = unsafe {
                            (
                                _mm512_loadu_si512(gradient.cast()),
                                _mm512_loadu_si512(input.cast()),
                            )
                        };
                        let previous = *w;
                        if LONG != 160 || k >= 64 || (prev & 1) == k / 32 {
                            *w = _mm512_add_epi16(*w, _mm512_mulhrs_epi16(g, long_step[ch]));
                        }
                        long[ch] = _mm512_dpwssd_epi32(long[ch], previous, x);
                    }
                }
                long.map(|v| {
                    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
                })
            }
        );
        for (i, pair) in weights.iter().enumerate() {
            for (ch, &w) in pair.iter().enumerate() {
                unsafe {
                    _mm512_storeu_si512(
                        self.long_weights[ch]
                            .as_flattened_mut()
                            .as_mut_ptr()
                            .add(i * 32)
                            .cast(),
                        w,
                    )
                }
            }
        }
        Ok(())
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2<const DECODE: bool>(
        &mut self,
        left: &mut [i32],
        right: &mut [i32],
    ) -> Result<()> {
        // Two AVX2 vectors cover the same 32 coefficients as one VNNI vector.
        let mut storage = [[[_mm256_setzero_si256(); 2]; 2]; VECTORS];
        let weights = storage.as_flattened_mut();
        // SAFETY: each vector covers 16 of the LONG taps.
        for (i, pair) in weights.iter_mut().enumerate() {
            for (ch, w) in pair.iter_mut().enumerate() {
                *w = unsafe {
                    _mm256_loadu_si256(
                        self.long_weights[ch]
                            .as_flattened()
                            .as_ptr()
                            .add(i * 16)
                            .cast(),
                    )
                };
            }
        }
        run_stereo_tiles!(
            self,
            left,
            right,
            DECODE,
            false,
            |filter: &Self, prev: usize, pos: usize, scaled: __m128i| {
                let long_step = [
                    _mm256_broadcastw_epi16(scaled),
                    _mm256_broadcastw_epi16(_mm_srli_si128::<4>(scaled)),
                ];
                let mut long = [_mm256_setzero_si256(); 2];
                for (i, pair) in weights.iter_mut().enumerate() {
                    for (ch, w) in pair.iter_mut().enumerate() {
                        let k = i * 16;
                        let (gradient, input) = {
                            let (source, start) = if k < CROSS {
                                let (src, off) = filter.routes[ch];
                                (src, off + k)
                            } else {
                                (ch, k)
                            };
                            (
                                filter.gradient[source]
                                    .0
                                    .as_ptr()
                                    .wrapping_add(prev + start),
                                filter.input[source].0.as_ptr().wrapping_add(pos + start),
                            )
                        };
                        // SAFETY: the selected span lies inside the corresponding channel history.
                        let (g, x) = unsafe {
                            (
                                _mm256_loadu_si256(gradient.cast()),
                                _mm256_loadu_si256(input.cast()),
                            )
                        };
                        let previous = *w;
                        if LONG != 160 || k >= 64 || (prev & 1) == k / 32 {
                            *w = _mm256_add_epi16(*w, _mm256_mulhrs_epi16(g, long_step[ch]));
                        }
                        long[ch] = _mm256_add_epi32(long[ch], _mm256_madd_epi16(previous, x));
                    }
                }
                long
            }
        );
        for (i, pair) in weights.iter().enumerate() {
            for (ch, &w) in pair.iter().enumerate() {
                unsafe {
                    _mm256_storeu_si256(
                        self.long_weights[ch]
                            .as_flattened_mut()
                            .as_mut_ptr()
                            .add(i * 16)
                            .cast(),
                        w,
                    )
                }
            }
        }
        Ok(())
    }
}

// The two kernels share the state transitions. Expanding this loop under each target-feature
// attribute keeps the current coefficient vectors in the appropriate hardware registers.
#[cfg(tola_archive)]
macro_rules! run_stereo_tiles {
    ($filter:ident,$left:ident,$right:ident,$decode:ident,$wide:literal,$step:expr) => {{
        let mut predict_long = $step;
        // Keep the two long and two short adjustments together between
        // samples. Only store them back when this call completes.
        let mut feedback = _mm_setr_epi16(
            $filter.long_adjust[0],
            $filter.long_adjust[1],
            $filter.short_adjust[0],
            $filter.short_adjust[1],
            0,
            0,
            0,
            0,
        );
        // Seed the latest sample of each long history. Only the wide
        // Extended Stereo decoder consumes these two lanes.
        let mut last = _mm_setr_epi16(
            $filter.input[0].0[LONG],
            $filter.input[1].0[LONG],
            0,
            0,
            0,
            0,
            0,
            0,
        );
        let mut short_weights = [_mm256_setzero_si256(); 2];
        for (ch, w) in short_weights.iter_mut().enumerate() {
            *w = unsafe { _mm256_loadu_si256($filter.short_weights[ch].as_ptr().cast()) };
        }
        // Only the AVX-512 kernel supplies $wide. Keep both histories
        // live across tiles and save them once, including on short calls.
        let mut window = if $wide && LONG == SPAN {
            // SAFETY: vector() requires AVX2 and AVX-512BW.
            Some(unsafe { ShortWindow::load(&$filter.middle, &$filter.middle_gradient) })
        } else {
            None
        };
        for (left, right) in $left.chunks_mut(TILE).zip($right.chunks_mut(TILE)) {
            let count = left.len();
            for (group, (left, right)) in left
                .chunks_mut(GROUP)
                .zip(right.chunks_mut(GROUP))
                .enumerate()
            {
                let group_len = left.len();
                // Every numerator is below 2^22. For a noninteger n/d, the
                // distance to the nearest integer is at least 1/d, while the
                // binary32 division error is at most (n/d)*2^-23. This gives
                // exact integer truncation. For d >= 2^24 the quotient is < 1.
                // SAFETY: levels holds four i32 lanes.
                let levels = unsafe { _mm_loadu_si128($filter.levels.as_ptr().cast()) };
                let positive = _mm_max_epi32(levels, _mm_set1_epi32(1));
                let long_target = (TARGET << 16) as f32;
                let short_target = if LONG == SPAN {
                    (SHORT_LEVEL << 16) as f32
                } else {
                    3932160.0
                };
                let targets = _mm_setr_ps(long_target, long_target, short_target, short_target);
                let scales = _mm_cvttps_epi32(_mm_div_ps(targets, _mm_cvtepi32_ps(positive)));
                let cap = _mm_slli_epi32::<3>(positive);
                let mut absolute_sum = _mm_setzero_si128();
                let mut max_output = _mm_setzero_si128();
                let mut max_residual = _mm_setzero_si128();
                for (j, (left, right)) in left.iter_mut().zip(right).enumerate() {
                    let prev = group * GROUP + j;
                    let pos = prev + 1;
                    let long = predict_long($filter, feedback, prev, pos, last);
                    let short = if LONG == SPAN && $wide {
                        // SAFETY: only the wide instantiation sets $wide. Its
                        // target features cover this stereo register operation.
                        // The AVX2 expansion needs the explicit block even though
                        // this branch is unreachable there.
                        #[allow(unused_unsafe)]
                        unsafe {
                            // One stereo register holds both 16-tap corrections.
                            let w = window.as_ref().unwrap();
                            let join =
                                |lo, hi| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                            let split =
                                |x| [_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x)];
                            // Lanes 2 and 3 supply the short step for each channel.
                            let step = _mm_slli_epi16::<6>(feedback);
                            let index = _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(_mm256_set1_epi16(2)),
                                _mm256_set1_epi16(3),
                            );
                            let step =
                                _mm512_permutexvar_epi16(index, _mm512_castsi128_si512(step));
                            let now = join(short_weights[0], short_weights[1]);
                            let next =
                                _mm512_add_epi16(now, _mm512_mulhrs_epi16(w.gradients, step));
                            short_weights = split(next);
                            split(_mm512_madd_epi16(next, w.samples))
                        }
                    } else {
                        std::array::from_fn::<_, 2, _>(|ch| {
                            let (g, x) = if let Some(w) = &window {
                                // SAFETY: a window exists only in vector().
                                unsafe { w.lane(ch) }
                            } else {
                                // SAFETY: pos <= TILE and both histories hold SHORT + TILE + 1.
                                unsafe {
                                    (
                                        _mm256_loadu_si256(
                                            $filter.middle_gradient[ch].0.as_ptr().add(prev).cast(),
                                        ),
                                        _mm256_loadu_si256(
                                            $filter.middle[ch].0.as_ptr().add(pos).cast(),
                                        ),
                                    )
                                }
                            };
                            let error = if ch == 0 {
                                _mm_extract_epi16::<2>(feedback)
                            } else {
                                _mm_extract_epi16::<3>(feedback)
                            };
                            let step = _mm256_set1_epi16((error as i16) << 6);
                            let weight = &mut short_weights[ch];
                            *weight = _mm256_add_epi16(*weight, _mm256_mulhrs_epi16(g, step));
                            _mm256_madd_epi16(*weight, x)
                        })
                    };
                    let halves = |v| {
                        _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
                    };
                    // Combine the two halves of each channel before the last horizontal
                    // sum. All additions wrap at 32 bits. Keep the per-tap rounding intact.
                    let sums2 =
                        |a, b| _mm_add_epi32(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b));
                    let long = sums2(halves(long[0]), halves(long[1]));
                    let short = sums2(halves(short[0]), halves(short[1]));
                    let sums = _mm_hadd_epi32(long, short);
                    let primary = sums;
                    let fine = _mm_unpackhi_epi64(sums, sums);
                    let rounded = |v| _mm_srai_epi32::<14>(_mm_add_epi32(v, _mm_set1_epi32(8192)));
                    let long = rounded(primary);
                    // Round both estimates at once. Low lanes use the full correction
                    // and high lanes use half of it for long-filter adaptation.
                    let estimates = _mm_add_epi32(
                        _mm_unpacklo_epi64(primary, primary),
                        _mm_unpacklo_epi64(_mm_slli_epi32::<2>(fine), _mm_slli_epi32::<1>(fine)),
                    );
                    let estimates = rounded(estimates);
                    let short = if LONG == SPAN {
                        _mm_sub_epi32(estimates, long)
                    } else {
                        _mm_srai_epi32::<12>(_mm_add_epi32(fine, _mm_set1_epi32(2048)))
                    };
                    // Only the low pair contributes to the output and feedback.
                    let value = _mm_setr_epi32(*left, *right, 0, 0);
                    let (input, middle, error) = if $decode {
                        max_residual = _mm_max_epu32(max_residual, _mm_abs_epi32(value));
                        if LONG == SPAN {
                            // The low lanes already hold long + short. Use that
                            // rounded estimate directly, then recover the intermediate
                            // for feedback. Both operations wrap at 32 bits.
                            let input = _mm_add_epi32(value, estimates);
                            (input, _mm_sub_epi32(input, long), value)
                        } else {
                            let middle = _mm_add_epi32(value, short);
                            (_mm_add_epi32(middle, long), middle, value)
                        }
                    } else {
                        let middle = _mm_sub_epi32(value, long);
                        (value, middle, _mm_sub_epi32(middle, short))
                    };
                    let samples = _mm_unpacklo_epi64(input, middle);
                    let echo = if LONG == SPAN {
                        _mm_sub_epi32(input, _mm_unpackhi_epi64(estimates, estimates))
                    } else {
                        middle
                    };
                    let errors = _mm_unpacklo_epi64(echo, error);
                    let abs = _mm_abs_epi32(samples);
                    absolute_sum = _mm_add_epi32(absolute_sum, abs);
                    if $decode {
                        max_output = _mm_max_epu32(max_output, abs);
                    }
                    let normalize = |x, limit| {
                        let clipped = _mm_min_epi32(
                            cap,
                            _mm_max_epi32(_mm_sub_epi32(_mm_setzero_si128(), cap), x),
                        );
                        let q = _mm_srai_epi32::<16>(_mm_add_epi32(
                            _mm_mullo_epi32(clipped, scales),
                            _mm_set1_epi32(32768),
                        ));
                        _mm_min_epi32(
                            _mm_set1_epi32(limit),
                            _mm_max_epi32(_mm_set1_epi32(-limit), q),
                        )
                    };
                    // An encoder using feedback must wait for the long estimate too.
                    let state = if LONG == SPAN {
                        _mm_unpacklo_epi64(_mm_sub_epi32(input, _mm_srai_epi32::<3>(long)), middle)
                    } else {
                        samples
                    };
                    // Compute the next adjustment independently of the history.
                    // The short and long predictions only need its four low words.
                    let packed_directions = if LONG == SPAN {
                        // For quiet axes, multiply the sample by 64 and divide the
                        // Q15 factor by 64. Both fit signed words after saturation.
                        let shift = _mm_and_si128(
                            _mm_cmpgt_epi32(scales, _mm_set1_epi32(65535)),
                            _mm_set1_epi32(6),
                        );
                        let factor = _mm_srlv_epi32(_mm_srli_epi32::<1>(scales), shift);
                        let step = _mm_packs_epi32(factor, factor);
                        let quantize = |v, limit: i16| {
                            let aligned = _mm_sllv_epi32(v, shift);
                            let packed = _mm_packs_epi32(aligned, aligned);
                            let q = _mm_mulhrs_epi16(packed, step);
                            _mm_max_epi16(
                                _mm_set1_epi16(-limit),
                                _mm_min_epi16(_mm_set1_epi16(limit), q),
                            )
                        };
                        feedback = quantize(errors, 80);
                        quantize(state, 96)
                    } else {
                        let adjustment = normalize(errors, 80);
                        feedback = _mm_packs_epi32(adjustment, adjustment);
                        _mm_packs_epi32(normalize(state, 96), _mm_setzero_si128())
                    };
                    let history =
                        _mm_unpacklo_epi64(_mm_packs_epi32(state, state), packed_directions);
                    // The next sample can advance before its gradient is ready.
                    last = if $decode && $wide && LONG == SPAN {
                        _mm_packs_epi32(state, state)
                    } else {
                        history
                    };
                    $filter.input[0].0[pos + LONG] = _mm_extract_epi16::<0>(history) as i16;
                    $filter.input[1].0[pos + LONG] = _mm_extract_epi16::<1>(history) as i16;
                    $filter.gradient[0].0[pos + LONG] = _mm_extract_epi16::<4>(history) as i16;
                    $filter.gradient[1].0[pos + LONG] = _mm_extract_epi16::<5>(history) as i16;
                    if let Some(w) = &mut window {
                        // SAFETY: a window exists only in vector().
                        unsafe {
                            w.push(if $decode { last } else { history });
                            // push consumes the previous gradient. Save this one for the next step.
                            w.pending = history;
                        };
                    } else {
                        $filter.middle[0].0[pos + SHORT] = _mm_extract_epi16::<2>(history) as i16;
                        $filter.middle[1].0[pos + SHORT] = _mm_extract_epi16::<3>(history) as i16;
                        $filter.middle_gradient[0].0[pos + SHORT] =
                            _mm_extract_epi16::<6>(history) as i16;
                        $filter.middle_gradient[1].0[pos + SHORT] =
                            _mm_extract_epi16::<7>(history) as i16;
                    }
                    let out = if $decode { input } else { error };
                    *left = _mm_extract_epi32::<0>(out);
                    *right = _mm_extract_epi32::<1>(out);
                }
                if $decode {
                    let above = |x, limit| {
                        _mm_movemask_epi8(_mm_cmpeq_epi32(
                            _mm_min_epu32(x, _mm_set1_epi32(limit)),
                            x,
                        )) != 65535
                    };
                    if above(max_output, 1 << 25) || above(max_residual, (1 << 26) - 1) {
                        return Err("stereo prediction sample out of range");
                    }
                }
                if group_len == GROUP {
                    let mean = _mm_srli_epi32::<4>(absolute_sum);
                    let updated = _mm_srli_epi32::<1>(_mm_add_epi32(levels, mean));
                    // SAFETY: four nonnegative i32 level accumulators.
                    unsafe { _mm_storeu_si128($filter.levels.as_mut_ptr().cast(), updated) };
                } else {
                    let mut sums = [0; 4];
                    unsafe { _mm_storeu_si128(sums.as_mut_ptr().cast(), absolute_sum) };
                    $filter.update_levels(sums, group_len);
                }
            }
            $filter.advance(count);
        }
        $filter.long_adjust = [
            _mm_extract_epi16::<0>(feedback) as i16,
            _mm_extract_epi16::<1>(feedback) as i16,
        ];
        $filter.short_adjust = [
            _mm_extract_epi16::<2>(feedback) as i16,
            _mm_extract_epi16::<3>(feedback) as i16,
        ];
        if let Some(w) = window {
            // SAFETY: a window exists only in vector().
            unsafe { w.store(&mut $filter.middle, &mut $filter.middle_gradient) };
        }
        for (ch, w) in short_weights.into_iter().enumerate() {
            unsafe { _mm256_storeu_si256($filter.short_weights[ch].as_mut_ptr().cast(), w) }
        }
    }};
}

#[cfg(tola_archive)]
impl<const LONG: usize, const HISTORY: usize, const VECTORS: usize, const TARGET: i32>
    Predictor<LONG, HISTORY, VECTORS, TARGET>
{
    #[target_feature(enable = "avx2,avx512bw,avx512vnni")]
    pub(super) unsafe fn vector<const DECODE: bool>(
        &mut self,
        left: &mut [i32],
        right: &mut [i32],
    ) -> Result<()> {
        let mut storage = [[_mm512_setzero_si512(); 2]; VECTORS];
        let weights = &mut storage[..];
        // SAFETY: each vector covers 32 of the LONG taps.
        for (i, pair) in weights.iter_mut().enumerate() {
            for (ch, w) in pair.iter_mut().enumerate() {
                *w = unsafe {
                    _mm512_loadu_si512(
                        self.long_weights[ch]
                            .as_flattened()
                            .as_ptr()
                            .add(i * 32)
                            .cast(),
                    )
                };
            }
        }
        let mut first = _mm_setr_epi16(self.first_error[0], self.first_error[1], 0, 0, 0, 0, 0, 0);
        // SAFETY: both arrays consist of the same 32 contiguous i32 bit patterns.
        let mut anchor =
            unsafe { std::mem::transmute::<[[i32; 16]; 2], [__m512i; 2]>(self.anchor) };
        let mut pending = [_mm512_setzero_si512(); 2];
        // Interior rows compare the preceding odd step against the current
        // even one. The routed row compares both steps of the current pair.
        // Adjustments are clamped to +/-80, so signed absolute values fit.
        let mut even = _mm_setzero_si128();
        // Start one sample behind the first prediction. Sliding in the
        // previous sample keeps the newest row available without reloading
        // 64 bytes across a fresh two-byte store. It survives tile advances.
        let mut recent = self.input.each_ref().map(|x| {
            let row = &x.0[LONG - CROSS..LONG];
            // SAFETY: CROSS is exactly 32 adjacent i16 samples.
            unsafe { _mm512_loadu_si512(row.as_ptr().cast()) }
        });
        let slide = |old, data, end| {
            #[rustfmt::skip]
            let order = _mm512_set_epi16(
                end, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
                16,  15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,
            );
            _mm512_permutex2var_epi16(old, order, _mm512_castsi128_si512(data))
        };
        run_stereo_tiles!(
            self,
            left,
            right,
            DECODE,
            true,
            |filter: &Self, adj: __m128i, prev: usize, pos: usize, last: __m128i| {
                let feedback = [
                    _mm_extract_epi16::<0>(adj) as i16,
                    _mm_extract_epi16::<1>(adj) as i16,
                ];
                if LONG == SPAN {
                    if DECODE {
                        recent[0] = slide(recent[0], last, 32);
                        recent[1] = slide(recent[1], last, 33);
                    }
                    let mut out = [_mm512_setzero_si512(); 2];
                    if prev & 1 == 0 {
                        even = adj;
                        // A tie always uses the most recent error.
                        let older = _mm_cmpgt_epi16(_mm_abs_epi16(first), _mm_abs_epi16(adj));
                        let pick = _mm_blendv_epi8(adj, first, older);
                        let scaled = _mm_mullo_epi16(pick, _mm_set1_epi16(GAIN));
                        let joint = _mm_mullo_epi16(_mm_add_epi16(first, adj), _mm_set1_epi16(24));
                        let mask = _mm_movemask_epi8(older);
                        for ch in 0..2 {
                            // A comparison contributes two adjacent mask bits per i16.
                            let earlier = mask & (1 << (ch * 2)) != 0;
                            let splat = |r| {
                                _mm512_broadcastw_epi16(if ch == 0 {
                                    r
                                } else {
                                    _mm_srli_si128::<2>(r)
                                })
                            };
                            let scale = splat(scaled);
                            let joined = splat(joint);
                            let mut base = _mm512_setzero_si512();
                            let mut now = base;
                            let mut later = base;
                            for (i, pair) in
                                weights.iter_mut().enumerate().take(VECTORS - 2).skip(1)
                            {
                                let w = &mut pair[ch];
                                let shared = i <= ROWS;
                                // SAFETY: interior rows start at 32 or later, even at a tile
                                // boundary. Both input windows end before the most recent 63 words.
                                unsafe {
                                    let g = filter.gradient[ch]
                                        .0
                                        .as_ptr()
                                        .add(prev + i * CROSS - usize::from(shared || earlier));
                                    let x = filter.input[ch].0.as_ptr().add(pos + i * CROSS);
                                    *w = _mm512_add_epi16(
                                        *w,
                                        _mm512_mulhrs_epi16(
                                            _mm512_loadu_si512(g.cast()),
                                            if shared { joined } else { scale },
                                        ),
                                    );
                                    if shared {
                                        base = _mm512_dpwssd_epi32(
                                            base,
                                            *w,
                                            _mm512_loadu_si512(x.cast()),
                                        );
                                    } else {
                                        now = _mm512_dpwssd_epi32(
                                            now,
                                            *w,
                                            _mm512_loadu_si512(x.cast()),
                                        );
                                        later = _mm512_dpwssd_epi32(
                                            later,
                                            *w,
                                            _mm512_loadu_si512(x.add(1).cast()),
                                        );
                                    }
                                }
                            }
                            // Keep all 16 signed partial predictions. Shifting before
                            // horizontal reduction is part of the integer recurrence.
                            anchor[ch] = _mm512_add_epi32(base, _mm512_srai_epi32::<2>(anchor[ch]));
                            out[ch] = _mm512_add_epi32(anchor[ch], now);
                            pending[ch] = _mm512_add_epi32(anchor[ch], later);
                        }
                    } else {
                        first = adj;
                        out = pending;
                    }
                    // The routed row and the two nearest rows may depend on fresh input.
                    for ch in 0..2 {
                        for i in [0, VECTORS - 2, VECTORS - 1] {
                            let (src, start) = if i == 0 {
                                filter.routes[ch]
                            } else {
                                (ch, i * CROSS)
                            };
                            let w = &mut weights[i][ch];
                            // SAFETY: route offsets are at most LONG-CROSS. The selected
                            // step never exceeds prev and pos is at most TILE.
                            unsafe {
                                let x = filter.input[src].0.as_ptr().add(pos + start);
                                // The routed row can request the peer's newest
                                // samples too. A same-channel route starts at 0.
                                let samples = if DECODE && i == VECTORS - 1 {
                                    recent[ch]
                                } else if DECODE && i == 0 && start == LONG - CROSS {
                                    recent[1 - ch]
                                } else {
                                    _mm512_loadu_si512(x.cast())
                                };
                                out[ch] = _mm512_dpwssd_epi32(out[ch], *w, samples);
                                if i != 0 || prev & 1 == 1 {
                                    let (at, adjustment) = if i == 0 {
                                        let win = _mm_cmpgt_epi16(
                                            _mm_abs_epi16(even),
                                            _mm_abs_epi16(adj),
                                        );
                                        let pick = _mm_blendv_epi8(adj, even, win);
                                        let off = (_mm_movemask_epi8(win) >> (2 * ch)) & 1;
                                        let e = if ch == 0 {
                                            _mm_extract_epi16::<0>(pick)
                                        } else {
                                            _mm_extract_epi16::<1>(pick)
                                        };
                                        (prev - off as usize, e as i16 * GAIN)
                                    } else {
                                        (prev, feedback[ch] * FAST_GAIN)
                                    };
                                    let g = filter.gradient[src].0.as_ptr().add(at + start);
                                    *w = _mm512_add_epi16(
                                        *w,
                                        _mm512_mulhrs_epi16(
                                            _mm512_loadu_si512(g.cast()),
                                            _mm512_set1_epi16(adjustment),
                                        ),
                                    );
                                }
                            }
                        }
                    }
                    return out.map(|v| {
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(v),
                            _mm512_extracti64x4_epi64::<1>(v),
                        )
                    });
                }
                let long_step = feedback.map(|v| _mm512_set1_epi16(v << 6));
                let mut long = [_mm512_setzero_si512(); 2];
                for (i, pair) in weights.iter_mut().enumerate() {
                    for (ch, w) in pair.iter_mut().enumerate() {
                        let k = i * 32;
                        let (gradient, input) = {
                            let (source, start) = if k < CROSS {
                                let (src, off) = filter.routes[ch];
                                (src, off + k)
                            } else {
                                (ch, k)
                            };
                            (
                                filter.gradient[source]
                                    .0
                                    .as_ptr()
                                    .wrapping_add(prev + start),
                                filter.input[source].0.as_ptr().wrapping_add(pos + start),
                            )
                        };
                        // SAFETY: the selected span lies inside the corresponding channel history.
                        let (g, x) = unsafe {
                            (
                                _mm512_loadu_si512(gradient.cast()),
                                _mm512_loadu_si512(input.cast()),
                            )
                        };
                        let previous = *w;
                        *w = _mm512_add_epi16(*w, _mm512_mulhrs_epi16(g, long_step[ch]));
                        long[ch] = _mm512_dpwssd_epi32(long[ch], previous, x);
                    }
                }
                long.map(|v| {
                    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
                })
            }
        );
        for (i, pair) in weights.iter().enumerate() {
            for (ch, &w) in pair.iter().enumerate() {
                unsafe {
                    _mm512_storeu_si512(
                        self.long_weights[ch]
                            .as_flattened_mut()
                            .as_mut_ptr()
                            .add(i * 32)
                            .cast(),
                        w,
                    )
                }
            }
        }
        self.first_error = [
            _mm_extract_epi16::<0>(first) as i16,
            _mm_extract_epi16::<1>(first) as i16,
        ];
        // SAFETY: inverse of the bitwise load above. All lanes are initialized.
        self.anchor = unsafe { std::mem::transmute::<[__m512i; 2], [[i32; 16]; 2]>(anchor) };
        Ok(())
    }
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn avx2<const DECODE: bool>(
        &mut self,
        left: &mut [i32],
        right: &mut [i32],
    ) -> Result<()> {
        // Two AVX2 vectors cover the same 32 coefficients as one VNNI vector.
        let mut storage = [[[_mm256_setzero_si256(); 2]; 2]; VECTORS];
        let weights = storage.as_flattened_mut();
        // SAFETY: each vector covers 16 of the LONG taps.
        for (i, pair) in weights.iter_mut().enumerate() {
            for (ch, w) in pair.iter_mut().enumerate() {
                *w = unsafe {
                    _mm256_loadu_si256(
                        self.long_weights[ch]
                            .as_flattened()
                            .as_ptr()
                            .add(i * 16)
                            .cast(),
                    )
                };
            }
        }
        let mut pulse = Pulse::default();
        let mut first = self.first_error;
        // SAFETY: both arrays consist of the same 32 contiguous i32 bit patterns.
        let mut anchor =
            unsafe { std::mem::transmute::<[[i32; 16]; 2], [[__m256i; 2]; 2]>(self.anchor) };
        run_stereo_tiles!(
            self,
            left,
            right,
            DECODE,
            false,
            |filter: &Self, adj: __m128i, prev: usize, pos: usize, _: __m128i| {
                let feedback = [
                    _mm_extract_epi16::<0>(adj) as i16,
                    _mm_extract_epi16::<1>(adj) as i16,
                ];
                if LONG == SPAN {
                    pulse.observe(prev, feedback);
                    if prev & 1 == 1 {
                        first = feedback;
                    } else {
                        for lane in anchor.iter_mut().flatten() {
                            *lane = _mm256_srai_epi32::<2>(*lane);
                        }
                    }
                }
                let steps = [48, 64, if LONG == SPAN { FAST_GAIN } else { 128 }]
                    .map(|gain| feedback.map(|v| _mm256_set1_epi16(v * gain)));
                let mut long = [_mm256_setzero_si256(); 2];
                for (i, pair) in weights.iter_mut().enumerate() {
                    for (ch, w) in pair.iter_mut().enumerate() {
                        let k = i * 16;
                        let (gradient, input) = {
                            let (source, start) = if k < CROSS {
                                let (src, off) = filter.routes[ch];
                                (src, off + k)
                            } else {
                                (ch, k)
                            };
                            (
                                filter.gradient[source]
                                    .0
                                    .as_ptr()
                                    .wrapping_add(prev + start),
                                filter.input[source].0.as_ptr().wrapping_add(pos + start),
                            )
                        };
                        // SAFETY: the selected span lies inside the corresponding channel history.
                        let (g, x) = unsafe {
                            (
                                _mm256_loadu_si256(gradient.cast()),
                                _mm256_loadu_si256(input.cast()),
                            )
                        };
                        if LONG == SPAN && (CROSS..LONG - 64).contains(&k) {
                            let shared = k < (ROWS + 1) * CROSS;
                            if prev & 1 == 0 {
                                let e = feedback[ch];
                                let earlier = first[ch].unsigned_abs() > e.unsigned_abs();
                                let scale = if shared {
                                    24 * (first[ch] + e)
                                } else {
                                    GAIN * if earlier { first[ch] } else { e }
                                };
                                // SAFETY: the interior gradient starts at least 32
                                // words into history and is moved back at most once.
                                let grad = unsafe {
                                    _mm256_loadu_si256(
                                        gradient.sub(usize::from(shared || earlier)).cast(),
                                    )
                                };
                                *w = _mm256_add_epi16(
                                    *w,
                                    _mm256_mulhrs_epi16(grad, _mm256_set1_epi16(scale)),
                                );
                                if shared {
                                    let v = &mut anchor[ch][i & 1];
                                    *v = _mm256_add_epi32(*v, _mm256_madd_epi16(*w, x));
                                }
                            }
                            if !shared {
                                long[ch] = _mm256_add_epi32(long[ch], _mm256_madd_epi16(*w, x));
                            }
                            continue;
                        }
                        let previous = *w;
                        if LONG == SPAN && k < CROSS {
                            if Pulse::commit(prev) {
                                // SAFETY: step is in this group, between 0 and prev.
                                // Move only the time index back, preserving row bounds.
                                let pick = unsafe {
                                    _mm256_loadu_si256(gradient.sub(prev - pulse.step[ch]).cast())
                                };
                                let e = pulse.error[ch];
                                let step = _mm256_set1_epi16(e * GAIN);
                                *w = _mm256_add_epi16(*w, _mm256_mulhrs_epi16(pick, step));
                            }
                        } else {
                            let band = if LONG == SPAN { 2 } else { 1 };
                            *w = _mm256_add_epi16(*w, _mm256_mulhrs_epi16(g, steps[band][ch]));
                        }
                        long[ch] = _mm256_add_epi32(long[ch], _mm256_madd_epi16(previous, x));
                    }
                }
                if LONG == SPAN {
                    for ch in 0..2 {
                        long[ch] = _mm256_add_epi32(
                            long[ch],
                            _mm256_add_epi32(anchor[ch][0], anchor[ch][1]),
                        );
                    }
                }
                long
            }
        );
        for (i, pair) in weights.iter().enumerate() {
            for (ch, &w) in pair.iter().enumerate() {
                unsafe {
                    _mm256_storeu_si256(
                        self.long_weights[ch]
                            .as_flattened_mut()
                            .as_mut_ptr()
                            .add(i * 16)
                            .cast(),
                        w,
                    )
                }
            }
        }
        self.first_error = first;
        // SAFETY: inverse of the bitwise load above. All lanes are initialized.
        self.anchor = unsafe { std::mem::transmute::<[[__m256i; 2]; 2], [[i32; 16]; 2]>(anchor) };
        Ok(())
    }
}
