use crate::Result;
pub(super) const MAX_INPUT: u32 = 1 << 20;

// Refresh a two-tap autoregression every 16 samples. Scale the accumulated
// autocorrelations together before the two fixed-point Levinson steps.
pub(super) struct Autoregressive {
    last: i32,
    previous: i32,
    moment: [i64; 3],
}
pub(super) fn ar_coefficients(moment: [i64; 3]) -> (i64, i64) {
    let down = moment[0].max(1).ilog2().saturating_sub(34);
    let [r0, r1, r2] = moment.map(|r| r >> down);
    let energy = r0 + (r0 >> 12) + 1;
    let k1 = ((r1 << 12) / energy).clamp(-4032, 4032);
    let remaining = energy - ((((energy * k1) >> 12) * k1) >> 12);
    let k2 = (((r2 << 12) - k1 * r1) / remaining.max(1)).clamp(-4032, 4032);
    let a = k1 - ((k2 * k1 + 2048) >> 12);
    (a, k2)
}
#[cfg(target_arch = "x86_64")]
pub(super) mod ar;
#[cfg(target_arch = "x86_64")]
fn has_vector_ar() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512dq")
        && std::arch::is_x86_feature_detected!("avx2")
}
#[cfg(tola_file)]
impl Autoregressive {
    pub(super) fn encode(&mut self, data: &mut [i32]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if has_vector_ar() && is_x86_feature_detected!("avx512cd") {
            // SAFETY: runtime detection enables the vector kernel. Full groups and the final tail are separated by the callee.
            return unsafe { ar::encode::<1>(self, data) };
        }
        self.apply::<false>(data)
    }
    pub(super) fn restore_pair(
        left: &mut Self,
        right: &mut Self,
        a: &mut [i32],
        b: &mut [i32],
    ) -> Result<()> {
        if a.len() != b.len() {
            return Err("autoregression channel length mismatch");
        }
        #[cfg(target_arch = "x86_64")]
        if has_vector_ar() {
            // SAFETY: the instruction sets are available and both slices have the same length.
            return unsafe { ar::decode_pair::<false>(left, right, a, b) };
        }
        left.apply::<true>(a)?;
        right.apply::<true>(b)
    }
    pub(super) fn new() -> Self {
        Self {
            last: 0,
            previous: 0,
            moment: [1024, 0, 0],
        }
    }
    /// Tile boundaries must align with 16-sample coefficient updates; the final tile may be short.
    pub(super) fn apply<const DECODE: bool>(&mut self, data: &mut [i32]) -> Result<()> {
        self.grouped::<DECODE, false>(data)
    }
    fn grouped<const DECODE: bool, const SHARED: bool>(&mut self, data: &mut [i32]) -> Result<()> {
        let (mut last, mut previous, mut moment) = (self.last, self.previous, self.moment);
        let mut pair = (0, 0);
        for (j, group) in data.chunks_mut(16).enumerate() {
            if !SHARED || j % 2 == 0 {
                pair = ar_coefficients(moment);
            }
            let (a, k2) = pair;
            let mut sums = [0i64; 3];
            for value in group {
                let p = ((a * i64::from(last) + k2 * i64::from(previous) + 2048) >> 12) as i32;
                let x = if DECODE {
                    value
                        .checked_add(p)
                        .ok_or("tracking autoregression overflow")?
                } else {
                    *value
                };
                if x.unsigned_abs() > MAX_INPUT {
                    return Err("tracking autoregression input out of range");
                }
                let sample = i64::from(x);
                sums[0] += sample * sample;
                sums[1] += sample * i64::from(last);
                sums[2] += sample * i64::from(previous);
                previous = last;
                last = x;
                *value = if DECODE { x } else { x - p };
            }
            for j in 0..3 {
                moment[j] += sums[j] - (moment[j] >> 4);
            }
        }
        (self.last, self.previous, self.moment) = (last, previous, moment);
        Ok(())
    }
}
#[cfg(not(tola_file))]
impl Autoregressive {
    pub(super) fn encode(&mut self, data: &mut [i32]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        if has_vector_ar() && is_x86_feature_detected!("avx512cd") {
            // SAFETY: runtime detection enables the vector kernel. Full groups and the final tail are separated by the callee.
            return unsafe { ar::encode(self, data) };
        }
        self.apply::<false>(data)
    }
    pub(super) fn restore_pair(
        left: &mut Self,
        right: &mut Self,
        a: &mut [i32],
        b: &mut [i32],
    ) -> Result<()> {
        if a.len() != b.len() {
            return Err("autoregression channel length mismatch");
        }
        #[cfg(target_arch = "x86_64")]
        if has_vector_ar() {
            // SAFETY: the instruction sets are available and both slices have the same length.
            return unsafe { ar::decode_pair(left, right, a, b) };
        }
        left.apply::<true>(a)?;
        right.apply::<true>(b)
    }
    pub(super) fn new() -> Self {
        Self {
            last: 0,
            previous: 0,
            moment: [1024, 0, 0],
        }
    }
    /// Tile boundaries must align with 16-sample coefficient updates; the final tile may be short.
    pub(super) fn apply<const DECODE: bool>(&mut self, data: &mut [i32]) -> Result<()> {
        let (mut last, mut previous, mut moment) = (self.last, self.previous, self.moment);
        for group in data.chunks_mut(16) {
            let (a, k2) = ar_coefficients(moment);
            let mut sums = [0i64; 3];
            for value in group {
                let p = ((a * i64::from(last) + k2 * i64::from(previous) + 2048) >> 12) as i32;
                let x = if DECODE {
                    value
                        .checked_add(p)
                        .ok_or("tracking autoregression overflow")?
                } else {
                    *value
                };
                if x.unsigned_abs() > MAX_INPUT {
                    return Err("tracking autoregression input out of range");
                }
                let sample = i64::from(x);
                sums[0] += sample * sample;
                sums[1] += sample * i64::from(last);
                sums[2] += sample * i64::from(previous);
                previous = last;
                last = x;
                *value = if DECODE { x } else { x - p };
            }
            for j in 0..3 {
                moment[j] += sums[j] - (moment[j] >> 4);
            }
        }
        (self.last, self.previous, self.moment) = (last, previous, moment);
        Ok(())
    }
}
pub(super) fn autoregressive<const DECODE: bool>(data: &mut [i32]) -> Result<()> {
    Autoregressive::new().apply::<DECODE>(data)
}

// One byte describes the two short-term correlations of a tile.
// Quantize the second correlation after removing the first one's
// contribution. Both filters start with neutral history at every run.
#[cfg(tola_file)]
const TILE: usize = 1024;
#[cfg(tola_file)]
const COUNT: usize = super::fold::COUNT / TILE;
#[cfg(tola_file)]
pub(super) struct History([[u8; COUNT]; 2], bool);
#[cfg(tola_file)]
impl Default for History {
    fn default() -> Self {
        Self([[136; COUNT]; 2], false)
    }
}

#[cfg(tola_file)]
fn taps(code: u8) -> [i32; 2] {
    let x = i32::from(code & 15) - 8;
    let y = i32::from(code >> 4) - 8;
    [x * (8 - y), 8 * y]
}

#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn train(tile: &[i32], last: i32, prev: i32) -> u8 {
    use std::arch::x86_64::*;
    // SAFETY: each observation is four in-bounds vectors. Carries
    // supply both previous samples without loading before the slice.
    unsafe {
        let mut history = _mm512_mask_set1_epi32(_mm512_setzero_si512(), 1 << 14, prev);
        history = _mm512_mask_set1_epi32(history, 1 << 15, last);
        let mut sums = [[0f32; 16]; 3];
        for (i, group) in tile.as_chunks::<64>().0.iter().enumerate() {
            let mut d = [_mm512_setzero_ps(); 3];
            for chunk in group.as_chunks::<16>().0 {
                let x = _mm512_loadu_si512(chunk.as_ptr().cast());
                let y = _mm512_cvtepi32_ps(x);
                for (s, z) in d.iter_mut().zip([
                    x,
                    _mm512_alignr_epi32::<15>(x, history),
                    _mm512_alignr_epi32::<14>(x, history),
                ]) {
                    *s = _mm512_fmadd_ps(y, _mm512_cvtepi32_ps(z), *s);
                }
                history = x;
            }
            let r = d.map(|v| _mm512_reduce_add_ps(v));
            for j in 0..3 {
                sums[j][i] = r[j];
            }
        }
        let sums = sums.map(|v| _mm512_loadu_ps(v.as_ptr()));
        let gain = _mm512_rcp14_ps(_mm512_add_ps(sums[0], _mm512_set1_ps(1024.)));
        let moments = sums.map(|v| _mm512_reduce_add_ps(_mm512_mul_ps(gain, v)));
        quantized(moments)
    }
}
#[cfg(tola_file)]
fn quantized(moments: [f32; 3]) -> u8 {
    let denom = 1. / (moments[0] * 1.008 + 0.001);
    let r = moments[1] * denom;
    let s = (moments[2] * denom - r * r) / (1. - r * r).max(0.01);
    let quantize = |v: f32| ((v * 8.).round_ties_even().clamp(-8., 7.) as i32 + 8) as u8;
    quantize(r) | (quantize(s) << 4)
}
#[cfg(tola_file)]
impl History {
    pub(super) fn moving(&self) -> bool {
        self.1
    }
    pub(super) fn encode(&mut self, ch: usize, lane: &mut [i32], moving: bool) -> Result<()> {
        self.1 = moving;
        if moving {
            for run in lane.chunks_exact_mut(super::fold::RUN) {
                #[cfg(target_arch = "x86_64")]
                if has_vector_ar() && is_x86_feature_detected!("avx512cd") {
                    // SAFETY: full runs with 32-sample predictor groups.
                    unsafe { ar::encode::<2>(&mut Autoregressive::new(), run) }?;
                    continue;
                }
                Autoregressive::new().grouped::<false, true>(run)?;
            }
            return Ok(());
        }
        if lane.len() != super::fold::COUNT {
            return Err("invalid prediction length");
        }
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: verified CPU and a complete lane.
            return unsafe { self.encode_tiles(ch, lane) };
        }
        let (mut last, mut prev) = (0i32, 0i32);
        for (index, tile) in lane.chunks_exact_mut(TILE).enumerate() {
            if index % (super::fold::RUN / TILE) == 0 {
                last = 0;
                prev = 0;
            }
            let mut moments = [0f32; 3];
            let (mut x, mut y) = (last, prev);
            for part in tile.chunks_exact(64) {
                let mut sum = [0f32; 3];
                for &v in part {
                    if v.unsigned_abs() > MAX_INPUT {
                        return Err("invalid prediction input");
                    }
                    for (m, w) in sum.iter_mut().zip([v, x, y]) {
                        *m += v as f32 * w as f32;
                    }
                    (x, y) = (v, x);
                }
                let gain = 1. / (sum[0] + 1024.);
                for (m, v) in moments.iter_mut().zip(sum) {
                    *m += gain * v;
                }
            }
            let code = quantized(moments);
            self.0[ch][index] = code;
            let [a, b] = taps(code);
            for v in tile {
                let input = *v;
                *v -= (a * last + b * prev + 32) >> 6;
                (last, prev) = (input, last);
            }
        }
        Ok(())
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn encode_tiles(&mut self, ch: usize, lane: &mut [i32]) -> Result<()> {
        use std::arch::x86_64::*;
        let (mut last, mut prev) = (0, 0);
        // SAFETY: each chunk contains 16 initialized values.
        // Even extreme weights sum to at most 192 in absolute value.
        // Valid predictions and sums fit i32 with MAX_INPUT = 2^20.
        unsafe {
            let mut peak = _mm512_setzero_si512();
            for (index, tile) in lane.chunks_exact_mut(TILE).enumerate() {
                if index % (super::fold::RUN / TILE) == 0 {
                    last = 0;
                    prev = 0;
                }
                let code = train(tile, last, prev);
                self.0[ch][index] = code;
                let [a, b] = taps(code).map(|v| _mm512_set1_epi32(v));
                let mut history = _mm512_mask_set1_epi32(_mm512_setzero_si512(), 1 << 14, prev);
                history = _mm512_mask_set1_epi32(history, 1 << 15, last);
                last = tile[TILE - 1];
                prev = tile[TILE - 2];
                for group in tile.as_chunks_mut::<16>().0 {
                    let x = _mm512_loadu_si512(group.as_ptr().cast());
                    peak = _mm512_max_epu32(peak, _mm512_abs_epi32(x));
                    let p = _mm512_mullo_epi32(a, _mm512_alignr_epi32::<15>(x, history));
                    let q = _mm512_mullo_epi32(b, _mm512_alignr_epi32::<14>(x, history));
                    let z = _mm512_srai_epi32::<6>(_mm512_add_epi32(
                        _mm512_add_epi32(p, q),
                        _mm512_set1_epi32(32),
                    ));
                    _mm512_storeu_si512(group.as_mut_ptr().cast(), _mm512_sub_epi32(x, z));
                    history = x;
                }
            }
            if _mm512_cmpgt_epu32_mask(peak, _mm512_set1_epi32(MAX_INPUT as i32)) != 0 {
                return Err("invalid prediction input");
            }
        }
        Ok(())
    }
    pub(super) fn restore(&self, page: usize, a: &mut [i32], b: &mut [i32]) -> Result<()> {
        if self.1 {
            if a.len() != b.len() || a.len() % 32 != 0 {
                return Err("invalid history width");
            }
            #[cfg(target_arch = "x86_64")]
            if has_vector_ar() {
                // SAFETY: equal length lanes with complete predictor groups.
                return unsafe {
                    ar::decode_pair::<true>(
                        &mut Autoregressive::new(),
                        &mut Autoregressive::new(),
                        a,
                        b,
                    )
                };
            }
            Autoregressive::new().grouped::<true, true>(a)?;
            return Autoregressive::new().grouped::<true, true>(b);
        }
        let start = page
            .checked_mul(super::fold::RUN / TILE)
            .ok_or("invalid tile index")?;
        if a.len() != b.len()
            || !a.len().is_multiple_of(TILE)
            || start > COUNT
            || a.len() / TILE > COUNT - start
        {
            return Err("invalid prediction range");
        }
        let (mut x, mut y, mut u, mut v) = (0i32, 0i32, 0i32, 0i32);
        for (i, (l, r)) in a
            .chunks_exact_mut(TILE)
            .zip(b.chunks_exact_mut(TILE))
            .enumerate()
        {
            if i % (super::fold::RUN / TILE) == 0 {
                x = 0;
                y = 0;
                u = 0;
                v = 0;
            }
            let [p, q] = taps(self.0[0][start + i]);
            let [s, t] = taps(self.0[1][start + i]);
            for (j, k) in l.iter_mut().zip(r) {
                let left = j.wrapping_add((p * x + q * u + 32) >> 6);
                let right = k.wrapping_add((s * y + t * v + 32) >> 6);
                if left.unsigned_abs().max(right.unsigned_abs()) > MAX_INPUT {
                    return Err("invalid prediction output");
                }
                *j = left;
                *k = right;
                (u, v, x, y) = (x, y, left, right);
            }
        }
        Ok(())
    }
    pub(super) fn full(&self, a: &mut [i32], b: &mut [i32]) -> Result<()> {
        if a.len() != super::fold::COUNT || b.len() != a.len() {
            return Err("invalid prediction length");
        }
        #[cfg(target_arch = "x86_64")]
        if crate::columns::vector() {
            for (ch, x) in [a, b].into_iter().enumerate() {
                // SAFETY: runtime detection and checked lane sizes above.
                unsafe {
                    crate::columns::synthesize(
                        x,
                        &self.0[ch].map(taps),
                        TILE,
                        super::fold::RUN,
                        MAX_INPUT,
                    )?;
                }
            }
            return Ok(());
        }
        self.restore(0, a, b)
    }
    pub(super) fn write(&self, dst: &mut Vec<u8>) {
        if !self.1 {
            dst.extend_from_slice(self.0.as_flattened());
        }
    }
    pub(super) fn parse(p: &mut &[u8], enabled: bool, moving: bool) -> Result<Self> {
        let mut result = Self::default();
        result.1 = moving;
        if enabled && !moving {
            result
                .0
                .as_flattened_mut()
                .copy_from_slice(crate::v2::take(p, 2 * COUNT)?);
        }
        Ok(result)
    }
}
