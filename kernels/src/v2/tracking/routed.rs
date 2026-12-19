//! Two-stage adaptive stereo FIR. Each channel keeps all but its oldest 32 taps.
//! The oldest 32 either follow the same channel or a delayed window of its peer.
use super::predict::Autoregressive;
use crate::Result;
mod select;
#[cfg(target_arch = "x86_64")]
mod vector;

#[cfg(tola_file)]
pub(super) type Standard = Predictor<160, { 160 + TILE + 1 }, 5, 58>;

// Extended Stereo. The oldest three local rows share a decaying prediction across
// a pair of frames. The routed row and nearest two rows still see each input.
#[cfg(tola_archive)]
const SPAN: usize = 416;
#[cfg(tola_archive)]
const ROWS: usize = 3;
#[cfg(tola_archive)]
const PERIOD: usize = 2;
#[cfg(tola_archive)]
const TARGET_LEVEL: i32 = 35;
#[cfg(tola_archive)]
const SHORT_LEVEL: i32 = 52;
#[cfg(tola_archive)]
const GAIN: i16 = 60;
#[cfg(tola_archive)]
const FAST_GAIN: i16 = 160;
#[cfg(tola_archive)]
const _: () = assert!(ROWS + 3 <= SPAN / 32 && SPAN % 32 == 0);
#[cfg(tola_archive)]
pub(super) type Standard = Predictor<SPAN, { SPAN + TILE + 1 }, { SPAN / CROSS }, TARGET_LEVEL>;

const SHORT: usize = 16;
const CROSS: usize = 32;
#[cfg(not(tola_archive))]
const TILE: usize = 128;
// Advance the longer Archive histories less often. The predictor still
// updates on the same two-sample pairs and 16-sample level groups.
#[cfg(tola_archive)]
const TILE: usize = 256;
const GROUP: usize = 16;

// The scalar and vector kernels use identical rounding, signed i16 weight
// wraparound and i32 dot-product wraparound. The current sample enters history
// only after both predictions can be computed from the previous samples.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct History<const LEN: usize>([i16; LEN]);

#[cfg(tola_file)]
pub(super) struct Predictor<
    const LONG: usize,
    const HISTORY: usize,
    const VECTORS: usize,
    const TARGET: i32,
> {
    // Each history holds one extra sample because a gradient updates the
    // weights for the following prediction.
    input: [History<HISTORY>; 2],
    gradient: [History<HISTORY>; 2],
    middle: [History<{ SHORT + TILE + 1 }>; 2],
    middle_gradient: [History<{ SHORT + TILE + 1 }>; 2],
    long_weights: [[[i16; CROSS]; VECTORS]; 2],
    short_weights: [[i16; SHORT]; 2],
    long_adjust: [i16; 2],
    short_adjust: [i16; 2],
    // Mean absolute input/first-stage residual for left and right, respectively.
    levels: [i32; 4],
    routes: [(usize, usize); 2],
}

#[cfg(tola_file)]
impl<const LONG: usize, const HISTORY: usize, const VECTORS: usize, const TARGET: i32>
    Predictor<LONG, HISTORY, VECTORS, TARGET>
{
    fn with_route(route: u8) -> Self {
        const {
            assert!(HISTORY == LONG + TILE + 1 && LONG == VECTORS * CROSS && TARGET <= 60);
        }
        Self {
            input: [History([0; HISTORY]); 2],
            gradient: [History([0; HISTORY]); 2],
            middle: [History([0; SHORT + TILE + 1]); 2],
            middle_gradient: [History([0; SHORT + TILE + 1]); 2],
            long_weights: [[[0; CROSS]; VECTORS]; 2],
            short_weights: [[0; SHORT]; 2],
            long_adjust: [0; 2],
            short_adjust: [0; 2],
            levels: [64; 4],
            routes: std::array::from_fn(|channel| {
                let choice = usize::from(route >> (4 * channel) & 15);
                if choice == 0 {
                    (channel, 0)
                } else {
                    (1 - channel, select::offset::<LONG>(choice))
                }
            }),
        }
    }

    fn analyze(left: &mut [i32], right: &mut [i32]) -> Result<u8> {
        let route = select::fit::<LONG>(left, right);
        if left.len() == super::fold::COUNT {
            for (a, b) in left
                .chunks_exact_mut(super::fold::RUN)
                .zip(right.chunks_exact_mut(super::fold::RUN))
            {
                Self::with_route(route).process::<false>(a, b)?;
            }
        } else {
            Self::with_route(route).process::<false>(left, right)?;
        }
        Ok(route)
    }

    fn advance(&mut self, count: usize) {
        for channel in 0..2 {
            self.input[channel]
                .0
                .copy_within(count..count + LONG + 1, 0);
            self.gradient[channel]
                .0
                .copy_within(count..count + LONG + 1, 0);
            self.middle[channel]
                .0
                .copy_within(count..count + SHORT + 1, 0);
            self.middle_gradient[channel]
                .0
                .copy_within(count..count + SHORT + 1, 0);
        }
    }

    fn scales(&self) -> [i32; 4] {
        std::array::from_fn(|i| {
            let target = if i < 2 { TARGET } else { 60 };
            (target << 16) / self.levels[i].max(1)
        })
    }

    fn update_levels(&mut self, sums: [i32; 4], count: usize) {
        for (level, sum) in self.levels.iter_mut().zip(sums) {
            *level = (*level + sum / (count as i32)) / 2;
        }
    }

    fn process<const DECODE: bool>(&mut self, left: &mut [i32], right: &mut [i32]) -> Result<()> {
        if left.len() != right.len() {
            return Err("stereo predictor channel length mismatch");
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            if std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                // SAFETY: the wide kernel requires all three detected features.
                return unsafe { self.vector::<DECODE>(left, right) };
            }
            // SAFETY: AVX2 was detected; the narrow kernel uses 16 coefficients per vector.
            return unsafe { self.avx2::<DECODE>(left, right) };
        }
        self.scalar::<DECODE>(left, right)
    }

    fn scalar<const DECODE: bool>(&mut self, left: &mut [i32], right: &mut [i32]) -> Result<()> {
        for (left, right) in left.chunks_mut(TILE).zip(right.chunks_mut(TILE)) {
            let count = left.len();
            for (group, (left, right)) in left
                .chunks_mut(GROUP)
                .zip(right.chunks_mut(GROUP))
                .enumerate()
            {
                let group_len = left.len();
                let mut sums = [0; 4];
                let scales = self.scales();
                let cap = self.levels.map(|x| 8 * x.max(1));
                let normalize = |x: i32, axis: usize| {
                    ((x.clamp(-cap[axis], cap[axis]) * scales[axis] + 32768) >> 16) as i16
                };
                for (j, (left, right)) in left.iter_mut().zip(right).enumerate() {
                    let prev = group * GROUP + j;
                    let pos = prev + 1;
                    for (ch, value) in [left, right].into_iter().enumerate() {
                        let (source, offset) = self.routes[ch];
                        let (oldest, local) =
                            self.long_weights[ch].as_flattened_mut().split_at_mut(CROSS);
                        let external = update_dot(
                            oldest,
                            &self.gradient[source].0[prev + offset..],
                            &self.input[source].0[pos + offset..],
                            if LONG == 160 && (prev & 1) != 0 {
                                0
                            } else {
                                self.long_adjust[ch]
                            },
                            true,
                        );
                        let own = if LONG == 160 {
                            let (far, near) = local.split_at_mut(32);
                            let early = update_dot(
                                far,
                                &self.gradient[ch].0[prev + 32..],
                                &self.input[ch].0[pos + 32..],
                                if prev & 1 == 0 {
                                    0
                                } else {
                                    self.long_adjust[ch]
                                },
                                true,
                            );
                            early.wrapping_add(update_dot(
                                near,
                                &self.gradient[ch].0[prev + 64..],
                                &self.input[ch].0[pos + 64..],
                                self.long_adjust[ch],
                                true,
                            ))
                        } else {
                            update_dot(
                                local,
                                &self.gradient[ch].0[prev + CROSS..],
                                &self.input[ch].0[pos + CROSS..],
                                self.long_adjust[ch],
                                true,
                            )
                        };
                        let long = external.wrapping_add(own).wrapping_add(8192) >> 14;
                        let short = update_dot(
                            &mut self.short_weights[ch],
                            &self.middle_gradient[ch].0[prev..],
                            &self.middle[ch].0[pos..],
                            self.short_adjust[ch],
                            false,
                        )
                        .wrapping_add(2048)
                            >> 12;
                        let (input, middle, error) = if DECODE {
                            if value.unsigned_abs() >= 1 << 26 {
                                return Err("stereo prediction residual out of range");
                            }
                            let middle = *value + short;
                            let input = middle + long;
                            if input.unsigned_abs() > 1 << 25 || middle.unsigned_abs() > 1 << 25 {
                                return Err("stereo prediction output out of range");
                            }
                            (input, middle, *value)
                        } else {
                            let middle = *value - long;
                            (*value, middle, middle - short)
                        };
                        self.input[ch].0[pos + LONG] = input.clamp(-32768, 32767) as i16;
                        self.middle[ch].0[pos + SHORT] = middle.clamp(-32768, 32767) as i16;
                        self.gradient[ch].0[pos + LONG] = normalize(input, ch).clamp(-96, 96);
                        self.middle_gradient[ch].0[pos + SHORT] =
                            normalize(middle, ch + 2).clamp(-96, 96);
                        self.long_adjust[ch] = normalize(middle, ch).clamp(-80, 80);
                        self.short_adjust[ch] = normalize(error, ch + 2).clamp(-80, 80);
                        sums[ch] += input.abs();
                        sums[ch + 2] += middle.abs();
                        *value = if DECODE { input } else { error };
                    }
                }
                self.update_levels(sums, group_len);
            }
            self.advance(count);
        }
        Ok(())
    }
}
#[cfg(tola_archive)]
/// One decision per channel per prediction group. The update after the
/// group's last prediction uses the gradient from the winning step. A tie
/// uses the latest step, reducing how far back we have to read.
#[derive(Default)]
struct Pulse {
    error: [i16; 2],
    step: [usize; 2],
}
#[cfg(tola_archive)]
impl Pulse {
    #[inline(always)]
    fn observe(&mut self, step: usize, error: [i16; 2]) {
        for (ch, e) in error.into_iter().enumerate() {
            if step % PERIOD == 0 || e.unsigned_abs() >= self.error[ch].unsigned_abs() {
                self.error[ch] = e;
                self.step[ch] = step;
            }
        }
    }
    #[inline(always)]
    fn commit(step: usize) -> bool {
        step % PERIOD == PERIOD - 1
    }
}

#[cfg(tola_archive)]
pub(super) struct Predictor<
    const LONG: usize,
    const HISTORY: usize,
    const VECTORS: usize,
    const TARGET: i32,
> {
    // Each history holds one extra sample because a gradient updates the
    // weights for the following prediction.
    input: [History<HISTORY>; 2],
    gradient: [History<HISTORY>; 2],
    middle: [History<{ SHORT + TILE + 1 }>; 2],
    middle_gradient: [History<{ SHORT + TILE + 1 }>; 2],
    long_weights: [[[i16; CROSS]; VECTORS]; 2],
    short_weights: [[i16; SHORT]; 2],
    long_adjust: [i16; 2],
    anchor: [[i32; 16]; 2],
    first_error: [i16; 2],
    short_adjust: [i16; 2],
    // Mean absolute input/first-stage residual for left and right, respectively.
    levels: [i32; 4],
    routes: [(usize, usize); 2],
}

#[cfg(tola_archive)]
impl<const LONG: usize, const HISTORY: usize, const VECTORS: usize, const TARGET: i32>
    Predictor<LONG, HISTORY, VECTORS, TARGET>
{
    fn with_route(route: u8) -> Self {
        const {
            assert!(HISTORY == LONG + TILE + 1 && LONG == VECTORS * CROSS && TARGET <= 60);
        }
        Self {
            input: [History([0; HISTORY]); 2],
            gradient: [History([0; HISTORY]); 2],
            middle: [History([0; SHORT + TILE + 1]); 2],
            middle_gradient: [History([0; SHORT + TILE + 1]); 2],
            long_weights: [[[0; CROSS]; VECTORS]; 2],
            short_weights: [[0; SHORT]; 2],
            long_adjust: [0; 2],
            anchor: [[0; 16]; 2],
            first_error: [0; 2],
            short_adjust: [0; 2],
            levels: [64; 4],
            routes: std::array::from_fn(|channel| {
                let choice = usize::from(route >> (4 * channel) & 15);
                if choice == 0 {
                    (channel, 0)
                } else {
                    (1 - channel, select::offset::<LONG>(choice))
                }
            }),
        }
    }

    fn analyze(left: &mut [i32], right: &mut [i32]) -> Result<u8> {
        let route = select::fit::<LONG>(left, right);
        Self::with_route(route).process::<false>(left, right)?;
        Ok(route)
    }

    fn advance(&mut self, count: usize) {
        for channel in 0..2 {
            self.input[channel]
                .0
                .copy_within(count..count + LONG + 1, 0);
            self.gradient[channel]
                .0
                .copy_within(count..count + LONG + 1, 0);
            self.middle[channel]
                .0
                .copy_within(count..count + SHORT + 1, 0);
            self.middle_gradient[channel]
                .0
                .copy_within(count..count + SHORT + 1, 0);
        }
    }

    fn scales(&self) -> [i32; 4] {
        std::array::from_fn(|i| {
            let target = if i < 2 {
                TARGET
            } else if LONG == SPAN {
                SHORT_LEVEL
            } else {
                60
            };
            (target << 16) / self.levels[i].max(1)
        })
    }

    fn update_levels(&mut self, sums: [i32; 4], count: usize) {
        for (level, sum) in self.levels.iter_mut().zip(sums) {
            *level = (*level + sum / (count as i32)) / 2;
        }
    }

    fn process<const DECODE: bool>(&mut self, left: &mut [i32], right: &mut [i32]) -> Result<()> {
        if left.len() != right.len() {
            return Err("stereo predictor channel length mismatch");
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            if std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                // SAFETY: the wide kernel requires all three detected features.
                return unsafe { self.vector::<DECODE>(left, right) };
            }
            // SAFETY: AVX2 was detected; the narrow kernel uses 16 coefficients per vector.
            return unsafe { self.avx2::<DECODE>(left, right) };
        }
        self.scalar::<DECODE>(left, right)
    }

    fn scalar<const DECODE: bool>(&mut self, left: &mut [i32], right: &mut [i32]) -> Result<()> {
        let mut pulse = Pulse::default();
        // Preserve the evolving prediction through tile-aligned calls.
        let mut first = self.first_error;
        let mut anchor = self.anchor;
        for (left, right) in left.chunks_mut(TILE).zip(right.chunks_mut(TILE)) {
            let count = left.len();
            for (group, (left, right)) in left
                .chunks_mut(GROUP)
                .zip(right.chunks_mut(GROUP))
                .enumerate()
            {
                let group_len = left.len();
                let mut sums = [0; 4];
                let scales = self.scales();
                let cap = self.levels.map(|x| 8 * x.max(1));
                let normalize = |x: i32, axis: usize| {
                    if LONG == SPAN {
                        let shift = if scales[axis] > 65535 { 6 } else { 0 };
                        let sample = x.wrapping_shl(shift).clamp(-32768, 32767);
                        let multiplier = scales[axis] >> (shift + 1);
                        return ((sample * multiplier + 16384) >> 15) as i16;
                    }
                    ((x.clamp(-cap[axis], cap[axis]) * scales[axis] + 32768) >> 16) as i16
                };
                for (j, (left, right)) in left.iter_mut().zip(right).enumerate() {
                    let prev = group * GROUP + j;
                    let pos = prev + 1;
                    if LONG == SPAN {
                        pulse.observe(prev, self.long_adjust);
                        if prev & 1 == 1 {
                            first = self.long_adjust;
                        } else {
                            for lane in anchor.iter_mut().flatten() {
                                *lane >>= 2;
                            }
                        }
                    }
                    for (ch, value) in [left, right].into_iter().enumerate() {
                        let (source, offset) = self.routes[ch];
                        if LONG == SPAN {
                            let mut sum = 0i32;
                            for tap in 0..VECTORS * CROSS {
                                let (lane, at) = if tap < CROSS {
                                    (source, offset + tap)
                                } else {
                                    (ch, tap)
                                };
                                let weight = &mut self.long_weights[ch][tap / CROSS][tap % CROSS];
                                if (CROSS..LONG - 64).contains(&tap) {
                                    let shared = tap < (ROWS + 1) * CROSS;
                                    if prev & 1 == 0 {
                                        let e = self.long_adjust[ch];
                                        let earlier = first[ch].unsigned_abs() > e.unsigned_abs();
                                        let scale = if shared {
                                            24 * (first[ch] + e)
                                        } else {
                                            GAIN * if earlier { first[ch] } else { e }
                                        };
                                        let g = self.gradient[ch].0
                                            [prev + tap - usize::from(shared || earlier)];
                                        let delta = (i32::from(g) * i32::from(scale) + 16384) >> 15;
                                        *weight = weight.wrapping_add(delta as i16);
                                        if shared {
                                            let slot = &mut anchor[ch][(tap % CROSS) / 2];
                                            *slot = slot.wrapping_add(
                                                i32::from(*weight)
                                                    * i32::from(self.input[ch].0[pos + tap]),
                                            );
                                        }
                                    }
                                    if !shared {
                                        sum = sum.wrapping_add(
                                            i32::from(*weight)
                                                * i32::from(self.input[ch].0[pos + tap]),
                                        );
                                    }
                                    continue;
                                }
                                sum = sum.wrapping_add(
                                    i32::from(*weight) * i32::from(self.input[lane].0[pos + at]),
                                );
                                // The interior rows have already been updated above.
                                let routed = tap < CROSS;
                                if !routed || Pulse::commit(prev) {
                                    let (at_step, err, gain) = if routed {
                                        (pulse.step[ch], pulse.error[ch], i32::from(GAIN))
                                    } else {
                                        (prev, self.long_adjust[ch], i32::from(FAST_GAIN))
                                    };
                                    let g = i32::from(self.gradient[lane].0[at_step + at]);
                                    let delta = (i32::from(err) * gain * g + 16384) >> 15;
                                    *weight = weight.wrapping_add(delta as i16);
                                }
                            }
                            for lane in anchor[ch] {
                                sum = sum.wrapping_add(lane);
                            }
                            let fine = update_dot(
                                &mut self.short_weights[ch],
                                &self.middle_gradient[ch].0[prev..],
                                &self.middle[ch].0[pos..],
                                self.short_adjust[ch],
                                false,
                            );
                            // Quantize once at each origin. Signed wrap mirrors SIMD.
                            let origin = |n: i32| {
                                sum.wrapping_add(fine.wrapping_mul(n)).wrapping_add(8192) >> 14
                            };
                            let input = if DECODE {
                                if value.unsigned_abs() >= (1 << 26) {
                                    return Err("stereo prediction residual out of range");
                                }
                                *value + origin(4)
                            } else {
                                *value
                            };
                            let middle = input - origin(0);
                            let error = input - origin(4);
                            if DECODE
                                && (input.unsigned_abs() > 1 << 25
                                    || middle.unsigned_abs() > 1 << 25)
                            {
                                return Err("stereo prediction output out of range");
                            }
                            // Carry one eighth of the long estimate into future inputs.
                            // Adapt from the same state used for prediction.
                            let trace = input - (origin(0) >> 3);
                            self.input[ch].0[pos + LONG] = trace.clamp(-32768, 32767) as i16;
                            self.middle[ch].0[pos + SHORT] = middle.clamp(-32768, 32767) as i16;
                            self.gradient[ch].0[pos + LONG] = normalize(trace, ch).clamp(-96, 96);
                            self.middle_gradient[ch].0[pos + SHORT] =
                                normalize(middle, ch + 2).clamp(-96, 96);
                            let echo = input - origin(2);
                            self.long_adjust[ch] = normalize(echo, ch).clamp(-80, 80);
                            self.short_adjust[ch] = normalize(error, ch + 2).clamp(-80, 80);
                            sums[ch] += input.abs();
                            sums[ch + 2] += middle.abs();
                            *value = if DECODE { input } else { error };
                            continue;
                        }
                        let (oldest, local) =
                            self.long_weights[ch].as_flattened_mut().split_at_mut(CROSS);
                        let external = update_dot(
                            oldest,
                            &self.gradient[source].0[prev + offset..],
                            &self.input[source].0[pos + offset..],
                            self.long_adjust[ch],
                            true,
                        );
                        let own = update_dot(
                            local,
                            &self.gradient[ch].0[prev + CROSS..],
                            &self.input[ch].0[pos + CROSS..],
                            self.long_adjust[ch],
                            true,
                        );
                        let long = external.wrapping_add(own).wrapping_add(8192) >> 14;
                        let short = update_dot(
                            &mut self.short_weights[ch],
                            &self.middle_gradient[ch].0[prev..],
                            &self.middle[ch].0[pos..],
                            self.short_adjust[ch],
                            false,
                        )
                        .wrapping_add(2048)
                            >> 12;
                        let (input, middle, error) = if DECODE {
                            if value.unsigned_abs() >= 1 << 26 {
                                return Err("stereo prediction residual out of range");
                            }
                            let middle = *value + short;
                            let input = middle + long;
                            if input.unsigned_abs() > 1 << 25 || middle.unsigned_abs() > 1 << 25 {
                                return Err("stereo prediction output out of range");
                            }
                            (input, middle, *value)
                        } else {
                            let middle = *value - long;
                            (*value, middle, middle - short)
                        };
                        self.input[ch].0[pos + LONG] = input.clamp(-32768, 32767) as i16;
                        self.middle[ch].0[pos + SHORT] = middle.clamp(-32768, 32767) as i16;
                        self.gradient[ch].0[pos + LONG] = normalize(input, ch).clamp(-96, 96);
                        self.middle_gradient[ch].0[pos + SHORT] =
                            normalize(middle, ch + 2).clamp(-96, 96);
                        self.long_adjust[ch] = normalize(middle, ch).clamp(-80, 80);
                        self.short_adjust[ch] = normalize(error, ch + 2).clamp(-80, 80);
                        sums[ch] += input.abs();
                        sums[ch + 2] += middle.abs();
                        *value = if DECODE { input } else { error };
                    }
                }
                self.update_levels(sums, group_len);
            }
            self.advance(count);
        }
        self.first_error = first;
        self.anchor = anchor;
        Ok(())
    }
}

// Long filters predict with the previous weights. The short filter updates first.
fn update_dot(
    weights: &mut [i16],
    gradient: &[i16],
    history: &[i16],
    adjust: i16,
    predict_before_update: bool,
) -> i32 {
    let mut sum = 0i32;
    for ((weight, &x), &g) in weights.iter_mut().zip(history).zip(gradient) {
        let prior = *weight;
        *weight = weight.wrapping_add((adjust * g + 256) >> 9);
        let prediction_weight = if predict_before_update {
            prior
        } else {
            *weight
        };
        sum = sum.wrapping_add(i32::from(prediction_weight) * i32::from(x));
    }
    sum
}

pub(super) fn analyze(left: &mut [i32], right: &mut [i32]) -> Result<u8> {
    Autoregressive::new().encode(left)?;
    Autoregressive::new().encode(right)?;
    analyze_innovations(left, right)
}

pub(super) fn analyze_innovations(left: &mut [i32], right: &mut [i32]) -> Result<u8> {
    Standard::analyze(left, right)
}

pub(super) fn undo_filter(left: &mut [i32], right: &mut [i32], route: u8) -> Result<()> {
    Standard::with_route(route).process::<true>(left, right)
}

pub(super) fn restore(left: &mut [i32], right: &mut [i32], route: u8) -> Result<()> {
    undo_filter(left, right, route)?;
    Autoregressive::restore_pair(
        &mut Autoregressive::new(),
        &mut Autoregressive::new(),
        left,
        right,
    )
}

pub(super) fn shared_route(x: &[i32], y: &[i32]) -> u8 {
    select::fit::<96>(x, y)
}
pub(super) fn apply_route(x: &mut [i32], y: &mut [i32], route: u8) -> Result<()> {
    Predictor::<192, { 192 + TILE + 1 }, 6, 40>::with_route(route).process::<false>(x, y)
}

// One evolving predictor trajectory per packet. Only the lead unit of
// each interval advances the shared weights. It is encoded once, using
// the preceding knot. Other starts interpolate two quantized knots.
#[cfg(tola_file)]
const INTERVAL: usize = 8;
#[cfg(tola_file)]
const NEAR: usize = 32;
#[cfg(tola_file)]
const CLOSE: usize = 12;
#[cfg(tola_file)]
const KNOTS: usize = super::fold::COUNT / super::fold::RUN / INTERVAL;
#[cfg(tola_file)]
const WIDTH: usize = 2 * (NEAR + CLOSE);
#[cfg(tola_file)]
pub(super) const BYTES: usize = KNOTS * WIDTH;
#[cfg(tola_file)]
pub(super) type Seed = [u8; BYTES];

#[cfg(tola_file)]
impl Standard {
    fn store(&self, dst: &mut [u8]) {
        for ch in 0..2 {
            let w = self.long_weights[ch].as_flattened();
            let recent = w[w.len() - NEAR..]
                .iter()
                .chain(&self.short_weights[ch][SHORT - CLOSE..]);
            for (p, &v) in dst[ch * (NEAR + CLOSE)..].iter_mut().zip(recent) {
                *p = ((i32::from(v) + 32) >> 6).clamp(-128, 127) as i8 as u8;
            }
        }
    }

    fn at(route: u8, trajectory: &Seed, page: usize) -> Self {
        let mut model = Self::with_route(route);
        if page == 0 {
            return model;
        }
        let slot = page / INTERVAL;
        let step = page % INTERVAL;
        let (lo, hi, t) = if step == 0 {
            (slot - 1, slot - 1, 0)
        } else {
            (slot, (slot + 1).min(KNOTS - 1), step as i32)
        };
        for ch in 0..2 {
            let w = model.long_weights[ch].as_flattened_mut();
            let start = w.len() - NEAR;
            let recent = w[start..]
                .iter_mut()
                .chain(&mut model.short_weights[ch][SHORT - CLOSE..]);
            for (i, v) in recent.enumerate() {
                let k = ch * (NEAR + CLOSE) + i;
                let get = |s: usize| i32::from(trajectory[s * WIDTH + k] as i8);
                let x = get(lo);
                let y = get(hi);
                *v = (x * 64 + (y - x) * t * (64 / INTERVAL as i32)) as i16;
            }
        }
        model
    }
}

#[cfg(tola_file)]
pub(super) fn train(left: &mut [i32], right: &mut [i32]) -> Result<(u8, Seed)> {
    let route = select::fit::<160>(left, right);
    let run = super::fold::RUN;
    let mut trajectory = [0; BYTES];
    for (i, knot) in (0..left.len() / run).step_by(INTERVAL).enumerate() {
        let from = knot * run;
        let mut model = Standard::at(route, &trajectory, knot);
        model.process::<false>(&mut left[from..from + run], &mut right[from..from + run])?;
        model.store(&mut trajectory[i * WIDTH..][..WIDTH]);
    }
    for (i, (a, b)) in left
        .chunks_exact_mut(run)
        .zip(right.chunks_exact_mut(run))
        .enumerate()
    {
        if i % INTERVAL != 0 {
            Standard::at(route, &trajectory, i).process::<false>(a, b)?;
        }
    }
    Ok((route, trajectory))
}

#[cfg(tola_file)]
pub(super) fn recover(
    left: &mut [i32],
    right: &mut [i32],
    route: u8,
    trajectory: &Seed,
    first: usize,
) -> Result<()> {
    let run = super::fold::RUN;
    if left.len() != right.len()
        || first
            .checked_add(left.len().div_ceil(run))
            .is_none_or(|n| n > KNOTS * INTERVAL)
    {
        return Err("invalid trajectory range");
    }
    for (i, (a, b)) in left.chunks_mut(run).zip(right.chunks_mut(run)).enumerate() {
        Standard::at(route, trajectory, i + first).process::<true>(a, b)?;
    }
    Ok(())
}
