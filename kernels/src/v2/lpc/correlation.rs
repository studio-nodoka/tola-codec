// The same dot products are needed for the full-block fit and for each
// short window of the weighted fit. Keep the inner reductions in integers.
pub(super) struct Signal<'a> {
    wide: &'a [i32],
    #[cfg(target_arch = "x86_64")]
    narrow: Option<Vec<i16>>,
}
impl<'a> Signal<'a> {
    pub(super) fn new(wide: &'a [i32]) -> Self {
        Self {
            wide,
            #[cfg(target_arch = "x86_64")]
            // Exclude -32768: even the sum of two worst-case products must fit i32.
            narrow: (std::arch::is_x86_feature_detected!("avx2")
                && wide.iter().all(|x| x.unsigned_abs() <= 32767))
                .then(|| wide.iter().map(|v| *v as i16).collect()),
        }
    }
    pub(super) fn lags(&self, start: usize, end: usize, dots: &mut [i64]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the feature check covers both specialized loops.
            return unsafe {
                match &self.narrow {
                    Some(y) => packed_lags(y, start, end, dots),
                    None => avx2_lags(self.wide, start, end, dots),
                }
            };
        }
        fill_lags(self.wide, start, end, dots);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_lags(y: &[i32], start: usize, end: usize, dots: &mut [i64]) {
    fill_lags(y, start, end, dots);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_lags(y: &[i16], start: usize, end: usize, dots: &mut [i64]) {
    use std::arch::x86_64::*;
    for (lag, dot) in dots.iter_mut().enumerate() {
        let first = start.max(lag);
        let (left, tail) = y[first..end].as_chunks::<16>();
        let (right, lag_tail) = y[first - lag..end - lag].as_chunks::<16>();
        let mut low = _mm256_setzero_si256();
        let mut high = _mm256_setzero_si256();
        for (a, b) in left.iter().zip(right) {
            // SAFETY: each input array contains exactly 32 readable bytes.
            let products = unsafe {
                _mm256_madd_epi16(
                    _mm256_loadu_si256(a.as_ptr().cast()),
                    _mm256_loadu_si256(b.as_ptr().cast()),
                )
            };
            low = _mm256_add_epi64(low, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(products)));
            high = _mm256_add_epi64(
                high,
                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(products)),
            );
        }
        let mut sums = [0i64; 4];
        // SAFETY: sums is one full 256-bit writable vector.
        unsafe { _mm256_storeu_si256(sums.as_mut_ptr().cast(), _mm256_add_epi64(low, high)) };
        *dot = sums.into_iter().sum::<i64>()
            + tail
                .iter()
                .zip(lag_tail)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum::<i64>();
    }
}

#[inline(always)]
fn fill_lags(y: &[i32], start: usize, end: usize, dots: &mut [i64]) {
    for (lag, dot) in dots.iter_mut().enumerate() {
        let first = start.max(lag);
        *dot = y[first..end]
            .iter()
            .zip(&y[first - lag..end - lag])
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum();
    }
}
