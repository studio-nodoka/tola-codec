// Quantized FIR prediction. Only the encoder uses floating point.
use crate::Result;
mod correlation;
mod precision;
pub(super) use precision::Precision;
#[cfg(target_arch = "x86_64")]
mod fir;
const ORDERS: [usize; 8] = [4, 8, 12, 16, 24, 32, 48, 64];
const MAX: usize = 64;
#[cfg(target_arch = "x86_64")]
mod wide16;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod wide;

#[derive(Clone)]
pub struct Filter {
    pub taps: Vec<i16>, // oldest to newest
    pub shift: u8,
}

impl Filter {
    fn quantize(a: &[f64]) -> Self {
        let peak = a.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
        let shift = ((32000.0 / peak).log2().floor() as i32).clamp(0, 14) as u8;
        let scale = f64::from(1 << shift);
        let taps = a.iter().rev().map(|x| (x * scale).round() as i16).collect();
        Self { taps, shift }
    }

    #[inline]
    fn prediction(&self, history: &[i32]) -> i32 {
        let sum: i64 = history
            .iter()
            .zip(&self.taps)
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum();
        (sum >> self.shift).clamp(-(1 << 28), (1 << 28) - 1) as i32
    }

    pub fn residuals(&self, samples: &[i32]) -> Vec<u32> {
        #[cfg(target_arch = "x86_64")]
        if self.taps.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability was tested; all encoder FIRs have at most MAX taps.
            return unsafe { fir::residuals(self, samples) };
        }
        let n = self.taps.len();
        let mut errors = Vec::with_capacity(samples.len());
        for i in 0..n.min(samples.len()) {
            errors.push(super::fold(
                samples[i] - if i > 0 { samples[i - 1] } else { 0 },
            ));
        }
        for w in samples.windows(n + 1) {
            errors.push(super::fold(w[n] - self.prediction(&w[..n])));
        }
        errors
    }

    pub fn restore(&self, samples: &mut [i32], bound: i32) -> Result<()> {
        // Select the accumulator once per leaf. For narrow PCM the L1 bound
        // proves every intermediate fits a signed 32-bit SIMD lane.
        let safe32 = self
            .taps
            .iter()
            .map(|v| i64::from(v.unsigned_abs()))
            .sum::<i64>()
            * i64::from(bound)
            <= i64::from(i32::MAX);
        #[cfg(target_arch = "x86_64")]
        if safe32
            && matches!(self.taps.len(), 4 | 8 | 12 | 16)
            && self.shift >= 3
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: AVX-512F and the narrow accumulator bound were checked above.
            return unsafe { self.restore_transposed(samples, bound) };
        }
        #[cfg(target_arch = "x86_64")]
        if safe32
            && matches!(self.taps.len(), 8 | 12 | 16 | 24 | 32 | 48 | 64)
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 is available, and the narrow accumulator bound was checked above.
            return unsafe { self.restore_eight(samples, bound) };
        }
        #[cfg(target_arch = "x86_64")]
        if !safe32 && self.taps.len() == 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the exact-width kernel requires AVX-512F and 16 taps.
            return unsafe { wide16::restore(self, samples, bound) };
        }
        macro_rules! restore {
            ($n:literal) => {
                if safe32 {
                    self.restore_order::<$n, true>(samples, bound)
                } else {
                    self.restore_order::<$n, false>(samples, bound)
                }
            };
        }
        match self.taps.len() {
            0 => restore!(0),
            1 => restore!(1),
            2 => restore!(2),
            3 => restore!(3),
            4 => restore!(4),
            8 => restore!(8),
            12 => restore!(12),
            16 => restore!(16),
            24 => restore!(24),
            32 => restore!(32),
            48 => restore!(48),
            64 => restore!(64),
            _ => Err("unsupported FIR order"),
        }
    }

    // Form the older FIR contributions for eight future samples at once.
    // Only the seven newest taps remain on the sample-by-sample feedback path.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn restore_eight(&self, out: &mut [i32], bound: i32) -> Result<()> {
        use std::arch::x86_64::*;
        let n = self.taps.len();
        let mut peak = 0;
        let mut prev = 0i32;
        let warmup = n.min(out.len());
        for dst in &mut out[..warmup] {
            prev = prev.wrapping_add(*dst);
            peak = peak.max(prev.unsigned_abs());
            *dst = prev;
        }
        let mut splats = [_mm256_setzero_si256(); MAX];
        for (s, &c) in splats.iter_mut().zip(&self.taps) {
            *s = _mm256_set1_epi32(i32::from(c));
        }
        let recent: [i32; 7] = std::array::from_fn(|i| i32::from(self.taps[n - 7 + i]));
        let mut start = warmup;
        while start + 8 <= out.len() {
            let mut sum = _mm256_setzero_si256();
            for (w, &coeff) in out[start - n..start].windows(8).zip(&splats) {
                // SAFETY: windows(8) guarantees eight readable i32 values.
                let samples = unsafe { _mm256_loadu_si256(w.as_ptr().cast()) };
                sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(samples, coeff));
            }
            let mut sums = [0i32; 8];
            // SAFETY: sums contains exactly one writable AVX2 vector.
            unsafe { _mm256_storeu_si256(sums.as_mut_ptr().cast(), sum) };
            for (j, mut dot) in sums.into_iter().enumerate() {
                let i = start + j;
                let h: &[i32; 7] = out[i - 7..i].try_into().unwrap();
                for k in 0..7 {
                    dot = dot.wrapping_add(h[k].wrapping_mul(recent[k]));
                }
                let pred = (dot >> self.shift).clamp(-(1 << 28), (1 << 28) - 1);
                out[i] = pred.wrapping_add(out[i]);
                peak = peak.max(out[i].unsigned_abs());
            }
            start += 8;
        }
        for i in start..out.len() {
            let pred = self.prediction(&out[i - n..i]);
            out[i] = pred.wrapping_add(out[i]);
            peak = peak.max(out[i].unsigned_abs());
        }
        if peak > bound as u32 {
            return Err("LPC output out of range");
        }
        Ok(())
    }
    fn restore_order<const N: usize, const NARROW: bool>(
        &self,
        out: &mut [i32],
        bound: i32,
    ) -> Result<()> {
        let taps: [i32; N] = std::array::from_fn(|i| i32::from(self.taps[i]));
        let mut largest = 0;
        for i in 0..out.len() {
            let pred = if i < N {
                if i == 0 { 0 } else { out[i - 1] }
            } else if NARROW {
                let h: &[i32; N] = out[i - N..i].try_into().unwrap();
                ((0..N).fold(0i32, |a, j| a.wrapping_add(h[j].wrapping_mul(taps[j]))) >> self.shift)
                    .clamp(-(1 << 28), (1 << 28) - 1)
            } else {
                let h: &[i32; N] = out[i - N..i].try_into().unwrap();
                (((0..N)
                    .map(|j| i64::from(h[j]) * i64::from(taps[j]))
                    .sum::<i64>()
                    >> self.shift)
                    .clamp(-(1 << 28), (1 << 28) - 1)) as i32
            };
            // A wrap here would have magnitude >= 2^31 - 2^28, above
            // every legal subband bound. Keep validating until the end.
            let value = pred.wrapping_add(out[i]);
            largest = largest.max(value.unsigned_abs());
            out[i] = value;
        }
        if largest > bound as u32 {
            return Err("LPC output out of range");
        }
        Ok(())
    }

    fn score(&self, x: &[i32]) -> f64 {
        let n = self.taps.len();
        let mut score = (10 * n) as f64;
        // Local absolute-error scales discount loud sections and include side information.
        for start in (n..x.len()).step_by(128) {
            let end = (start + 128).min(x.len());
            let mut sum = 0u64;
            let mut count = 0;
            for i in (start..end).step_by(8) {
                sum += u64::from((x[i] - self.prediction(&x[i - n..i])).unsigned_abs());
                count += 1;
            }
            score += (end - start) as f64 * (1.0 + sum as f64 / count as f64).log2();
        }
        for i in 0..n.min(x.len()) {
            score += (1.0 + (x[i] - if i > 0 { x[i - 1] } else { 0 }).unsigned_abs() as f64).log2();
        }
        score
    }
}

// A tapered correlation estimate reduces the artificial discontinuity at both
// frame boundaries. Difference-domain fits are folded into the transmitted FIR.
pub fn choose(x: &[i32], fast: bool) -> Filter {
    let evaluate = scorer(x);
    let mut best = Filter {
        taps: vec![],
        shift: 0,
    };
    let mut score = evaluate(&best);
    let mut consider = |candidate: Filter| {
        let cost = evaluate(&candidate);
        if cost < score {
            score = cost;
            best = candidate;
        }
    };
    for a in [&[1.0][..], &[2.0, -1.0], &[3.0, -3.0, 1.0]] {
        consider(Filter::quantize(a));
    }
    let limit = if fast { 48 } else { MAX };
    let limit = limit.min(x.len() / 12);
    if limit < 4 {
        return best;
    }
    for diff in [true, false] {
        if fast && !diff {
            continue;
        }
        let mut y = Vec::with_capacity(x.len());
        let edge = (x.len() / 16).max(1);
        for (i, &s) in x.iter().enumerate() {
            let value = if diff && i > 0 {
                s - x[i - 1]
            } else if diff {
                0
            } else {
                s
            };
            let w = i.min(x.len() - 1 - i).min(edge);
            y.push(if w == edge {
                i64::from(value)
            } else {
                i64::from(value) * w as i64 / edge as i64
            });
        }
        let peak = y.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        let down = peak.max(1).ilog2().saturating_sub(21);
        let y: Vec<i32> = y.into_iter().map(|v| (v >> down) as i32).collect();
        let mut dots = [0; MAX + 1];
        correlation::Signal::new(&y).lags(0, y.len(), &mut dots[..=limit]);
        let corr = dots.map(|v| v as f64);
        let mut a = [0.0; MAX];
        let mut energy = corr[0] * 1.000000001;
        for i in 0..limit - usize::from(diff) {
            if energy < 1.0 {
                break;
            }
            let r = ((corr[i + 1] - (0..i).map(|j| a[j] * corr[i - j]).sum::<f64>()) / energy)
                .clamp(-0.99999, 0.99999);
            let old = a;
            for j in 0..i {
                a[j] -= r * old[i - 1 - j];
            }
            a[i] = r;
            energy *= 1.0 - r * r;
            let order = i + 1 + usize::from(diff);
            if !ORDERS.contains(&order) {
                continue;
            }
            if diff {
                let mut c = [0.0; MAX];
                c[0] = 1.0 + a[0];
                for j in 1..=i {
                    c[j] = a[j] - a[j - 1];
                }
                c[i + 1] = -a[i];
                consider(Filter::quantize(&c[..order]));
            } else {
                consider(Filter::quantize(&a[..order]));
            }
        }
    }
    best
}

fn scorer(x: &[i32]) -> impl Fn(&Filter) -> f64 + '_ {
    #[cfg(target_arch = "x86_64")]
    let probe = fir::Probe::new(x);
    move |filter| {
        #[cfg(target_arch = "x86_64")]
        if let Some(probe) = &probe {
            // SAFETY: constructing a Probe checks both CPU features.
            return unsafe { probe.score(x, filter) };
        }
        filter.score(x)
    }
}

// Within a short region a local Laplace scale b costs approximately n log2(b)
// bits. Inverse local error power gives quiet and loud regions comparable
// influence in the least-squares surrogate. The Gram matrix uses actual lags:
// shift each diagonal's dot product by adding/removing one boundary product.
pub fn refine(x: &[i32], initial: Filter, fast: bool) -> Filter {
    let order = if fast { 24 } else { MAX };
    if x.len() < 4 * order {
        return initial;
    }
    let errors = initial.residuals(x);
    covariance(x, initial, order, 128, 128, |start, end| {
        errors[start..end]
            .iter()
            .map(|&e| f64::from(super::unfold(e).unsigned_abs()))
            .sum()
    })
}

// Fit directly on 96-sample windows every 512 samples. Second differences
// estimate local uncertainty before any FIR has been fitted to this block.
fn covariance(
    x: &[i32],
    initial: Filter,
    m: usize,
    step: usize,
    width: usize,
    local_magnitude: impl Fn(usize, usize) -> f64,
) -> Filter {
    let mut gram = [[0.0; MAX + 1]; MAX + 1];
    let down = x
        .iter()
        .map(|v| v.unsigned_abs())
        .max()
        .unwrap_or(1)
        .max(1)
        .ilog2()
        .saturating_sub(21);
    let shifted;
    let y = if down == 0 {
        x
    } else {
        shifted = x.iter().map(|s| s >> down).collect::<Vec<_>>();
        &shifted
    };
    let signal = correlation::Signal::new(y);
    for start in (m..x.len()).step_by(step) {
        let end = (start + width).min(x.len());
        let mean = local_magnitude(start, end) / (end - start) as f64;
        let weight = 1.0 / (4.0 + mean * mean);
        let mut dots = [0; MAX + 1];
        signal.lags(start, end, &mut dots[..=m]);
        // Store one diagonal per row so that sliding the dot product one
        // sample backwards also advances the output by one contiguous slot.
        for (d, (&dot, diagonal)) in dots[..=m].iter().zip(&mut gram).enumerate() {
            let mut dot = dot;
            diagonal[0] += dot as f64 * weight;
            for (i, cell) in diagonal[..=m - d].iter_mut().enumerate().skip(1) {
                dot += i64::from(y[start - i]) * i64::from(y[start - i - d])
                    - i64::from(y[end - i]) * i64::from(y[end - i - d]);
                *cell += dot as f64 * weight;
            }
        }
    }
    let ridge = (gram[0][0] * 1e-10).max(1e-12);
    let mut lower = [[0.0; MAX]; MAX];
    let mut rhs = [0.0; MAX];
    let mut best = initial;
    let evaluate = scorer(x);
    let mut best_cost = evaluate(&best);
    for i in 0..m {
        for j in 0..i {
            let sum = (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            lower[i][j] = (gram[i - j][j + 1] - sum) / lower[j][j];
        }
        let diag = gram[0][i + 1] + ridge - lower[i][..i].iter().map(|a| a * a).sum::<f64>();
        if diag <= 0.0 {
            break;
        }
        lower[i][i] = diag.sqrt();
        rhs[i] = (gram[i + 1][0] - (0..i).map(|j| lower[i][j] * rhs[j]).sum::<f64>()) / lower[i][i];
        if !ORDERS.contains(&(i + 1)) {
            continue;
        }
        let mut a = [0.0; MAX];
        for j in (0..=i).rev() {
            a[j] = (rhs[j] - (j + 1..=i).map(|k| lower[k][j] * a[k]).sum::<f64>()) / lower[j][j];
        }
        let model = Filter::quantize(&a[..=i]);
        let cost = evaluate(&model);
        if cost < best_cost {
            best = model;
            best_cost = cost;
        }
    }
    best
}

impl Filter {
    // Carry the discarded coefficient fraction between taps to preserve the response at DC.
    pub(super) fn compact_precision(&mut self, bits: u8, feedback: bool) {
        let drop = self.shift.saturating_sub(bits);
        if drop == 0 {
            return;
        }
        let mut remainder = 0;
        for tap in self.taps.iter_mut().rev() {
            let value = i32::from(*tap) + remainder;
            let rounded = (value + (1 << (drop - 1))) >> drop;
            *tap = rounded as i16;
            if feedback {
                remainder = value - (rounded << drop);
            }
        }
        self.shift -= drop;
    }

    pub fn compact(&mut self, x: &[i32]) {
        if self.taps.is_empty() {
            return;
        }
        let n = self.taps.len();
        let mut signal = 0u64;
        let mut error = 0u64;
        for i in (n..x.len()).step_by(16) {
            signal += u64::from(x[i].unsigned_abs());
            error += u64::from((x[i] - self.prediction(&x[i - n..i])).unsigned_abs());
        }
        let ratio = (signal as f64 + 1.0) / (error as f64 + 1.0);
        let needed = (ratio * (n as f64).sqrt() * 6.0).max(32.0).log2().ceil() as u8;
        let drop = self.shift.saturating_sub(needed);
        if drop > 0 {
            for v in &mut self.taps {
                *v = ((i32::from(*v) + (1 << (drop - 1))) >> drop) as i16;
            }
            self.shift -= drop;
        }
    }
    pub fn tap_bytes(&self) -> Vec<u8> {
        let mut bits = crate::bits::Writer::default();
        for group in self.taps.chunks(8) {
            let union = group.iter().fold(0, |a, &c| a | super::fold(i32::from(c)));
            let n = 32 - union.leading_zeros();
            bits.put(n, 5);
            for &c in group {
                bits.put(super::fold(i32::from(c)), n);
            }
        }
        bits.finish()
    }
}

// The mono fit reuses a sparse covariance solve; an ordinary FIR header carries the result.
pub(super) fn quick_front(x: &[i32]) -> Filter {
    let n = 16;
    let initial = Filter {
        taps: vec![31],
        shift: 5,
    };
    if x.len() < n + 3 {
        return initial;
    }
    covariance(x, initial, n, 512, 32, |start, end| {
        (start..end)
            .map(|i| f64::from((x[i] - 2 * x[i - 1] + x[i - 2]).unsigned_abs()))
            .sum()
    })
}
impl Filter {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn subtract_pairs<const N: usize>(&self, samples: &mut [i32]) {
        use std::arch::x86_64::*;
        const TILE: usize = 256;
        let coefficients: [__m512i; 8] = std::array::from_fn(|k| {
            if 2 * k >= N {
                return _mm512_setzero_si512();
            }
            let lo = u32::from(self.taps[2 * k] as u16);
            let hi = u32::from(self.taps[2 * k + 1] as u16);
            _mm512_set1_epi32((lo | (hi << 16)) as i32)
        });
        let even_odd: [i32; 16] = std::array::from_fn(|i| (i / 2 + (i % 2) * 16) as i32);
        let first = unsafe { _mm512_loadu_si512(even_odd.as_ptr().cast()) };
        let second = _mm512_add_epi32(first, _mm512_set1_epi32(8));
        let shift = _mm_cvtsi32_si128(i32::from(self.shift));
        let mut end = samples.len();
        let mut history = [0i16; TILE + 16];
        while end >= N + 32 {
            let count = ((end - N).min(TILE) / 32) * 32;
            let start = end - count;
            for (dst, &src) in history.iter_mut().zip(&samples[start - N..end]) {
                *dst = src as i16;
            }
            for at in (0..count).step_by(32) {
                let mut even = _mm512_setzero_si512();
                let mut odd = _mm512_setzero_si512();
                for (tap, &coefficient) in coefficients[..N / 2].iter().enumerate() {
                    // The last odd window ends at at + N + 30, inside the initialized tile.
                    let pos = at + 2 * tap;
                    let e = unsafe { _mm512_loadu_si512(history.as_ptr().add(pos).cast()) };
                    let o = unsafe { _mm512_loadu_si512(history.as_ptr().add(pos + 1).cast()) };
                    even = _mm512_dpwssd_epi32(even, e, coefficient);
                    odd = _mm512_dpwssd_epi32(odd, o, coefficient);
                }
                for (offset, indices) in [(0, first), (16, second)] {
                    let dot = _mm512_permutex2var_epi32(even, indices, odd);
                    let pred = _mm512_max_epi32(
                        _mm512_set1_epi32(-(1 << 28)),
                        _mm512_min_epi32(
                            _mm512_set1_epi32((1 << 28) - 1),
                            _mm512_sra_epi32(dot, shift),
                        ),
                    );
                    let dst = unsafe { samples.as_mut_ptr().add(start + at + offset).cast() };
                    unsafe {
                        _mm512_storeu_si512(dst, _mm512_sub_epi32(_mm512_loadu_si512(dst), pred))
                    };
                }
            }
            end = start;
        }
        for i in (N..end).rev() {
            samples[i] -= self.prediction(&samples[i - N..i]);
        }
        for i in (1..N.min(samples.len())).rev() {
            samples[i] -= samples[i - 1];
        }
    }

    pub(super) fn subtract_in_place(&self, samples: &mut [i32], _narrow: bool) {
        #[cfg(target_arch = "x86_64")]
        if _narrow
            && samples.len() >= 32
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && self
                .taps
                .iter()
                .map(|c| u32::from(c.unsigned_abs()))
                .sum::<u32>()
                <= 65535
            && samples
                .iter()
                .fold(0u32, |mask, &v| mask | (v.wrapping_add(32768) as u32))
                <= 65535
        {
            // Only signed 16-bit samples reach this path. The tap L1 bound proves that
            // all dot products fit in i32, including intermediates of the paired multiply.
            unsafe {
                match self.taps.len() {
                    4 => return self.subtract_pairs::<4>(samples),
                    8 => return self.subtract_pairs::<8>(samples),
                    12 => return self.subtract_pairs::<12>(samples),
                    16 => return self.subtract_pairs::<16>(samples),
                    _ => {}
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        if self.taps.len() >= 4
            && _narrow
            && self
                .taps
                .iter()
                .map(|x| u32::from(x.unsigned_abs()))
                .sum::<u32>()
                <= 32767
            && std::arch::is_x86_feature_detected!("avx2")
        {
            // SAFETY: AVX2 and narrow PCM with sum of absolute taps <=32767 ensure every accumulator fits i32.
            unsafe { self.subtract_avx2(samples) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if !_narrow && self.taps.len() == 16 && std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: the exact-width kernel requires AVX-512F and 16 taps.
            return unsafe { wide16::subtract(self, samples) };
        }
        fn apply<const N: usize>(s: &mut [i32], f: &Filter) {
            let end = s.len();
            #[cfg(target_arch = "x86_64")]
            let end = if N >= 4 && end >= N + 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected, and the order matches the filter.
                unsafe { wide::subtract::<N>(f, s) }
            } else {
                end
            };
            #[cfg(target_arch = "aarch64")]
            let end = if N >= 4 && end >= N + 8 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON was detected, and the order matches the filter.
                unsafe { wide::subtract::<N>(f, s) }
            } else {
                end
            };
            for i in (N..end).rev() {
                let mut sum = 0i64;
                for j in 0..N {
                    sum += i64::from(f.taps[j]) * i64::from(s[i - N + j]);
                }
                s[i] -= ((sum >> f.shift).clamp(-(1 << 28), (1 << 28) - 1)) as i32;
            }
            for i in (1..N.min(s.len())).rev() {
                s[i] -= s[i - 1];
            }
        }
        match self.taps.len() {
            1 => apply::<1>(samples, self),
            4 => apply::<4>(samples, self),
            8 => apply::<8>(samples, self),
            12 => apply::<12>(samples, self),
            16 => apply::<16>(samples, self),
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl Filter {
    #[target_feature(enable = "avx2")]
    unsafe fn subtract_avx2(&self, s: &mut [i32]) {
        use std::arch::x86_64::*;
        let n = self.taps.len();
        let mut taps = [_mm256_setzero_si256(); 16];
        for (dst, &c) in taps.iter_mut().zip(&self.taps) {
            *dst = _mm256_set1_epi32(i32::from(c));
        }
        let shift = _mm_cvtsi32_si128(i32::from(self.shift));
        let mut end = s.len();
        while end >= n + 8 {
            let i = end - 8;
            let mut sum = _mm256_setzero_si256();
            for (j, &c) in taps[..n].iter().enumerate() {
                let v = unsafe { _mm256_loadu_si256(s.as_ptr().add(i - n + j).cast()) };
                sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(c, v));
            }
            let pred = _mm256_min_epi32(
                _mm256_set1_epi32((1 << 28) - 1),
                _mm256_max_epi32(_mm256_set1_epi32(-(1 << 28)), _mm256_sra_epi32(sum, shift)),
            );
            unsafe {
                let p = s.as_mut_ptr().add(i).cast();
                let v = _mm256_loadu_si256(p);
                _mm256_storeu_si256(p, _mm256_sub_epi32(v, pred));
            }
            end = i;
        }
        for i in (n..end).rev() {
            s[i] -= self.prediction(&s[i - n..i]);
        }
        for i in (1..n.min(s.len())).rev() {
            s[i] -= s[i - 1];
        }
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn restore_transposed(&self, samples: &mut [i32], bound: i32) -> Result<()> {
        use std::arch::x86_64::*;
        let n = self.taps.len();
        let mut reverse = [0i32; 16];
        for (x, &c) in reverse.iter_mut().zip(self.taps.iter().rev()) {
            *x = i32::from(c);
        }
        let taps = unsafe { _mm512_loadu_si512(reverse.as_ptr().cast()) };
        let zero = _mm512_setzero_si512();
        let mut state = zero;
        let mut peak = 0u32;
        let mut last = 0i32;
        let (warm, rest) = samples.split_at_mut(n.min(samples.len()));
        for value in warm {
            last = last.wrapping_add(*value);
            *value = last;
            peak = peak.max(last.unsigned_abs());
            state = _mm512_add_epi32(
                _mm512_alignr_epi32::<1>(zero, state),
                _mm512_mullo_epi32(taps, _mm512_set1_epi32(last)),
            );
        }
        for value in rest {
            let pred = _mm_cvtsi128_si32(_mm512_castsi512_si128(state)) >> self.shift;
            let x = value.wrapping_add(pred);
            *value = x;
            peak = peak.max(x.unsigned_abs());
            state = _mm512_add_epi32(
                _mm512_alignr_epi32::<1>(zero, state),
                _mm512_mullo_epi32(taps, _mm512_set1_epi32(x)),
            );
        }
        if peak > bound as u32 {
            return Err("FIR output out of range");
        }
        Ok(())
    }
}

// Fit a separate FIR per lane on sparse 32-sample windows. The weights use
// second differences to keep loud transients from dominating the estimate.
pub(super) fn sparse_front(lane: &[i32], precision: Precision) -> Filter {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check enables AVX2 for this arithmetic loop.
        return unsafe { sparse_front_avx2(lane, precision) };
    }
    sparse_front_inner(lane, precision)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sparse_front_avx2(lane: &[i32], precision: Precision) -> Filter {
    sparse_front_inner(lane, precision)
}
#[cfg(tola_file)]
#[inline(always)]
fn sparse_front_inner(lane: &[i32], precision: Precision) -> Filter {
    // Wide lanes use the same full fit and vectorized FIR as Standard.
    let n = if lane.len() == 131072 && precision == Precision::Compact {
        12
    } else {
        16
    };
    let fixed = Filter {
        taps: vec![31],
        shift: 5,
    };
    if lane.len() <= n {
        return fixed;
    }
    let mut gram = [[0f64; 17]; 17];
    let (step, width) = if lane.len() == 131072 {
        (2048, 128)
    } else {
        (2048, 32)
    };
    for st in (n..lane.len()).step_by(step) {
        let en = (st + width).min(lane.len());
        let den = (en - st) as f64;
        let mean = (st..en)
            .map(|t| f64::from((lane[t] - 2 * lane[t - 1] + lane[t - 2]).unsigned_abs()))
            .sum::<f64>()
            / den;
        let w = if lane.len() == 131072 {
            (1. + mean).powf(-1.25)
        } else {
            (1. + mean).powf(-1.25)
        };
        for lag in 0..=n {
            let mut sum = 0i64;
            for i in st..en {
                sum += i64::from(lane[i]) * i64::from(lane[i - lag]);
            }
            gram[0][lag] += w * sum as f64;
            for j in 1..=n - lag {
                sum += i64::from(lane[st - j]) * i64::from(lane[st - j - lag])
                    - i64::from(lane[en - j]) * i64::from(lane[en - j - lag]);
                gram[j][j + lag] += w * sum as f64;
            }
        }
    }
    let ridge = (gram[0][0] * 1e-9).max(1e-9);
    let mut lower = [[0.; 16]; 16];
    let mut rhs = [0.; 16];
    let mut actual = 0;
    for i in 0..n {
        for j in 0..i {
            let dot = (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            lower[i][j] = (gram[j + 1][i + 1] - dot) / lower[j][j];
        }
        let power = gram[i + 1][i + 1] + ridge - lower[i][..i].iter().map(|x| x * x).sum::<f64>();
        if !power.is_finite() || power <= 0. {
            break;
        }
        lower[i][i] = power.sqrt();
        rhs[i] = (gram[0][i + 1] - (0..i).map(|j| lower[i][j] * rhs[j]).sum::<f64>()) / lower[i][i];
        actual = i + 1;
    }
    let k = [16, 12, 8, 4].into_iter().find(|&k| k <= actual);
    let Some(k) = k else {
        return fixed;
    };
    let mut a = [0.; 16];
    for j in (0..k).rev() {
        a[j] = (rhs[j] - (j + 1..k).map(|m| lower[m][j] * a[m]).sum::<f64>()) / lower[j][j];
    }
    precision.fit(&a[..k], fixed)
}
#[cfg(tola_archive)]
#[inline(always)]
fn sparse_front_inner(lane: &[i32], precision: Precision) -> Filter {
    // Wide lanes use the same full fit and vectorized FIR as Standard.
    let n = if lane.len() == 131072 && precision == Precision::Compact {
        12
    } else {
        16
    };
    let fixed = Filter {
        taps: vec![31],
        shift: 5,
    };
    if lane.len() <= n {
        return fixed;
    }
    let mut gram = [[0f64; 17]; 17];
    let (step, width) = if lane.len() == 131072 {
        (2048, 128)
    } else {
        (2048, 32)
    };
    for st in (n..lane.len()).step_by(step) {
        let en = (st + width).min(lane.len());
        let den = (en - st) as f64;
        let mean = (st..en)
            .map(|t| f64::from((lane[t] - 2 * lane[t - 1] + lane[t - 2]).unsigned_abs()))
            .sum::<f64>()
            / den;
        let w = if lane.len() == 131072 {
            (1. + mean).recip()
        } else {
            (1. + mean).powi(-2)
        };
        for lag in 0..=n {
            let mut sum = 0i64;
            for i in st..en {
                sum += i64::from(lane[i]) * i64::from(lane[i - lag]);
            }
            gram[0][lag] += w * sum as f64;
            for j in 1..=n - lag {
                sum += i64::from(lane[st - j]) * i64::from(lane[st - j - lag])
                    - i64::from(lane[en - j]) * i64::from(lane[en - j - lag]);
                gram[j][j + lag] += w * sum as f64;
            }
        }
    }
    let ridge = (gram[0][0] * 1e-9).max(1e-9);
    let mut lower = [[0.; 16]; 16];
    let mut rhs = [0.; 16];
    let mut actual = 0;
    for i in 0..n {
        for j in 0..i {
            let dot = (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            lower[i][j] = (gram[j + 1][i + 1] - dot) / lower[j][j];
        }
        let power = gram[i + 1][i + 1] + ridge - lower[i][..i].iter().map(|x| x * x).sum::<f64>();
        if !power.is_finite() || power <= 0. {
            break;
        }
        lower[i][i] = power.sqrt();
        rhs[i] = (gram[0][i + 1] - (0..i).map(|j| lower[i][j] * rhs[j]).sum::<f64>()) / lower[i][i];
        actual = i + 1;
    }
    let k = [16, 12, 8, 4].into_iter().find(|&k| k <= actual);
    let Some(k) = k else {
        return fixed;
    };
    let mut a = [0.; 16];
    for j in (0..k).rev() {
        a[j] = (rhs[j] - (j + 1..k).map(|m| lower[m][j] * a[m]).sum::<f64>()) / lower[j][j];
    }
    precision.fit(&a[..k], fixed)
}
#[cfg(tola_live)]
#[inline(always)]
fn sparse_front_inner(lane: &[i32], precision: Precision) -> Filter {
    // Wide lanes use the same full fit and vectorized FIR as Standard.
    let n = if precision == Precision::Compact {
        12
    } else {
        16
    };
    let fixed = Filter {
        taps: vec![31],
        shift: 5,
    };
    if lane.len() <= n {
        return fixed;
    }
    let mut gram = [[0f64; 17]; 17];
    let (step, width) = if lane.len() == 131072 {
        (2048, 128)
    } else {
        (768, 256)
    };
    for st in (n..lane.len()).step_by(step) {
        let en = (st + width).min(lane.len());
        let den = (en - st) as f64;
        let mean = (st..en)
            .map(|t| f64::from((lane[t] - 2 * lane[t - 1] + lane[t - 2]).unsigned_abs()))
            .sum::<f64>()
            / den;
        let w = if lane.len() == 131072 {
            (1. + mean).recip()
        } else {
            (1. + mean).recip()
        };
        for lag in 0..=n {
            let mut sum = 0i64;
            for i in st..en {
                sum += i64::from(lane[i]) * i64::from(lane[i - lag]);
            }
            gram[0][lag] += w * sum as f64;
            for j in 1..=n - lag {
                sum += i64::from(lane[st - j]) * i64::from(lane[st - j - lag])
                    - i64::from(lane[en - j]) * i64::from(lane[en - j - lag]);
                gram[j][j + lag] += w * sum as f64;
            }
        }
    }
    let ridge = (gram[0][0] * 1e-9).max(1e-9);
    let mut lower = [[0.; 16]; 16];
    let mut rhs = [0.; 16];
    let mut actual = 0;
    for i in 0..n {
        for j in 0..i {
            let dot = (0..j).map(|k| lower[i][k] * lower[j][k]).sum::<f64>();
            lower[i][j] = (gram[j + 1][i + 1] - dot) / lower[j][j];
        }
        let power = gram[i + 1][i + 1] + ridge - lower[i][..i].iter().map(|x| x * x).sum::<f64>();
        if !power.is_finite() || power <= 0. {
            break;
        }
        lower[i][i] = power.sqrt();
        rhs[i] = (gram[0][i + 1] - (0..i).map(|j| lower[i][j] * rhs[j]).sum::<f64>()) / lower[i][i];
        actual = i + 1;
    }
    let k = [16, 12, 8, 4].into_iter().find(|&k| k <= actual);
    let Some(k) = k else {
        return fixed;
    };
    let mut a = [0.; 16];
    for j in (0..k).rev() {
        a[j] = (rhs[j] - (j + 1..k).map(|m| lower[m][j] * a[m]).sum::<f64>()) / lower[j][j];
    }
    precision.fit(&a[..k], fixed)
}
