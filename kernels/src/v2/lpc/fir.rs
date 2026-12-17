use super::Filter;

pub(super) struct Probe {
    columns: Vec<i32>,
    stride: usize,
    warmup: [f64; super::MAX],
}
impl Probe {
    pub(super) fn new(x: &[i32]) -> Option<Self> {
        if x.len() < 256
            || !std::arch::is_x86_feature_detected!("avx2")
            || !std::arch::is_x86_feature_detected!("fma")
        {
            return None;
        }
        // All candidate orders visit every eighth history window. Transpose
        // the eight sample phases once so four probes become a contiguous load.
        let stride = x.len().div_ceil(8) + 16;
        let mut columns = vec![0; 8 * stride];
        for (phase, col) in columns.chunks_exact_mut(stride).enumerate() {
            for (dst, &s) in col.iter_mut().zip(x[phase..].iter().step_by(8)) {
                *dst = s;
            }
        }
        let warmup = std::array::from_fn(|i| {
            (1.0 + f64::from((x[i] - if i == 0 { 0 } else { x[i - 1] }).unsigned_abs())).log2()
        });
        Some(Self {
            columns,
            stride,
            warmup,
        })
    }
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn score(&self, x: &[i32], filter: &Filter) -> f64 {
        use std::arch::x86_64::*;
        let n = filter.taps.len();
        let mut score = (10 * n) as f64;
        let scale = _mm256_set1_pd(2f64.powi(-i32::from(filter.shift)));
        let low = _mm256_set1_pd(-268435456.);
        let high = _mm256_set1_pd(268435455.);
        let mut offsets = [0; super::MAX];
        let mut taps = [0.; super::MAX];
        for (k, &v) in filter.taps.iter().enumerate() {
            offsets[k] = (k % 8) * self.stride + k / 8;
            taps[k] = f64::from(v);
        }
        for start in (n..x.len()).step_by(128) {
            let base = (start - n) / 8;
            let end = (start + 128).min(x.len());
            let count = (end - start).div_ceil(8);
            let mut sums = [_mm256_setzero_pd(); 4];
            for (&offset, &tap) in offsets[..n].iter().zip(&taps) {
                let p = self.columns[offset + base..].as_ptr();
                let c = _mm256_set1_pd(tap);
                for (j, sum) in sums.iter_mut().enumerate() {
                    // SAFETY: every column has 16 zero padding entries past its final probe.
                    let samples = unsafe { _mm_loadu_si128(p.add(4 * j).cast()) };
                    let history = _mm256_cvtepi32_pd(samples);
                    *sum = _mm256_fmadd_pd(c, history, *sum);
                }
            }
            let mut preds = [0i32; 16];
            for (dst, sum) in preds.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
                let v = _mm256_floor_pd(_mm256_mul_pd(sum, scale));
                let p = _mm256_cvttpd_epi32(_mm256_max_pd(low, _mm256_min_pd(high, v)));
                // SAFETY: a destination chunk holds four i32 predictions.
                unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), p) };
            }
            let sum: u64 = x[start..end]
                .iter()
                .step_by(8)
                .zip(preds)
                .map(|(&s, p)| u64::from((s - p).unsigned_abs()))
                .sum();
            score += (end - start) as f64 * (1. + sum as f64 / count as f64).log2();
        }
        for &cost in &self.warmup[..n] {
            score += cost;
        }
        score
    }
}

// Evaluate FIR predictions across independent output samples. Encoder inputs
// are all available, so no intermediate reconstructed samples are needed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn residuals(filter: &Filter, x: &[i32]) -> Vec<u32> {
    use std::arch::x86_64::*;
    let n = filter.taps.len();
    let mut out = Vec::with_capacity(x.len());
    let mut prev = 0;
    for &value in &x[..n.min(x.len())] {
        out.push(super::super::fold(value - prev));
        prev = value;
    }
    if n >= x.len() {
        return out;
    }
    let scale = _mm256_set1_pd(2f64.powi(-i32::from(filter.shift)));
    let low = _mm256_set1_pd(-268435456.0);
    let high = _mm256_set1_pd(268435455.0);
    let taps: [f64; super::MAX] = {
        let mut t = [0.0; super::MAX];
        for (slot, &c) in t.iter_mut().zip(&filter.taps) {
            *slot = f64::from(c);
        }
        t
    };
    let mut i = n;
    while i + 8 <= x.len() {
        let mut first = _mm256_setzero_pd();
        let mut second = _mm256_setzero_pd();
        for (w, &t) in x[i - n..i + 7].windows(8).zip(&taps[..n]) {
            let c = _mm256_set1_pd(t);
            // SAFETY: the window provides two groups of four i32 samples.
            let (a, b) = unsafe {
                (
                    _mm_loadu_si128(w.as_ptr().cast()),
                    _mm_loadu_si128(w.as_ptr().add(4).cast()),
                )
            };
            first = _mm256_add_pd(first, _mm256_mul_pd(_mm256_cvtepi32_pd(a), c));
            second = _mm256_add_pd(second, _mm256_mul_pd(_mm256_cvtepi32_pd(b), c));
        }
        // 64 products of an i32 and i16 use at most 53 signed bits. Both the
        // sum and the power-of-two scaling are exact in binary64; flooring
        // recovers the signed integer right shift, including for negatives.
        let prediction = |v| {
            let v = _mm256_floor_pd(_mm256_mul_pd(v, scale));
            _mm256_cvttpd_epi32(_mm256_max_pd(low, _mm256_min_pd(high, v)))
        };
        let pred = _mm256_set_m128i(prediction(second), prediction(first));
        // SAFETY: the loop has eight remaining input samples.
        let values = unsafe { _mm256_loadu_si256(x.as_ptr().add(i).cast()) };
        let e = _mm256_sub_epi32(values, pred);
        let folded = _mm256_xor_si256(_mm256_slli_epi32::<1>(e), _mm256_srai_epi32::<31>(e));
        let mut words = [0u32; 8];
        // SAFETY: words is a full writable vector.
        unsafe { _mm256_storeu_si256(words.as_mut_ptr().cast(), folded) };
        out.extend_from_slice(&words);
        i += 8;
    }
    for j in i..x.len() {
        out.push(super::super::fold(x[j] - filter.prediction(&x[j - n..j])));
    }
    out
}
