// Included by SGC1's x86-64 routed predictor. The low and high halves each
// hold 16 consecutive samples of one lane. The short weight update uses the
// gradient one sample behind the input, hence the separate pending pair.
type ShortLanes = [super::History<{ SHORT + TILE + 1 }>; 2];

struct ShortWindow {
    samples: __m512i,
    gradients: __m512i,
    pending: __m128i,
}

impl ShortWindow {
    #[inline]
    #[target_feature(enable = "avx2,avx512bw")]
    unsafe fn load(x: &ShortLanes, g: &ShortLanes) -> Self {
        // SAFETY: both histories have at least SHORT+1 slots. The latest
        // sample is in slot 16 and the latest gradient used is in slot 15.
        let load = |z: &ShortLanes, start: usize| unsafe {
            let a = _mm256_loadu_si256(z[0].0.as_ptr().add(start).cast());
            let b = _mm256_loadu_si256(z[1].0.as_ptr().add(start).cast());
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b)
        };
        Self {
            samples: load(x, 1),
            gradients: load(g, 0),
            pending: _mm_setr_epi16(0, 0, 0, 0, 0, 0, g[0].0[SHORT], g[1].0[SHORT]),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,avx512bw")]
    unsafe fn lane(&self, channel: usize) -> (__m256i, __m256i) {
        let half = |v| {
            if channel == 0 {
                _mm512_castsi512_si256(v)
            } else {
                _mm512_extracti64x4_epi64::<1>(v)
            }
        };
        (half(self.gradients), half(self.samples))
    }

    #[inline]
    #[target_feature(enable = "avx2,avx512bw")]
    unsafe fn push(&mut self, next: __m128i) {
        // The packed step contains short samples at 2,3 and gradients at
        // 6,7. Each half slides by one and takes its last word from there.
        let slide = |old, new, end: i16| {
            #[rustfmt::skip]
            let order = _mm512_set_epi16(
                end + 1, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
                end,     15, 14, 13, 12, 11, 10,  9,  8,  7,  6,  5,  4,  3,  2,  1,
            );
            _mm512_permutex2var_epi16(old, order, _mm512_castsi128_si512(new))
        };
        self.samples = slide(self.samples, next, 32 + 2);
        self.gradients = slide(self.gradients, self.pending, 32 + 6);
        self.pending = next;
    }

    #[inline]
    #[target_feature(enable = "avx2,avx512bw")]
    unsafe fn store(&self, x: &mut ShortLanes, g: &mut ShortLanes) {
        for ch in 0..2 {
            // SAFETY: same two 16-word windows as load. The first sample
            // read on the next invocation is x[1], including scalar calls.
            unsafe {
                let (gradient, samples) = self.lane(ch);
                _mm256_storeu_si256(x[ch].0.as_mut_ptr().add(1).cast(), samples);
                _mm256_storeu_si256(g[ch].0.as_mut_ptr().cast(), gradient);
            }
        }
        g[0].0[SHORT] = _mm_extract_epi16::<6>(self.pending) as i16;
        g[1].0[SHORT] = _mm_extract_epi16::<7>(self.pending) as i16;
    }
}
