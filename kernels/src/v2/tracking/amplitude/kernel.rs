use super::Gain;
#[cfg(target_arch = "x86_64")]
use super::ONE;
use crate::Result;

#[cfg(not(tola_archive))]
impl Gain {
    pub(super) fn expand_uncorrected(self, bytes: &mut [u8]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        let consumed = if bytes.len() >= 16 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is available and the kernel loads only complete chunks.
            unsafe { self.clean_avx2(bytes)? }
        } else {
            0
        };
        #[cfg(not(target_arch = "x86_64"))]
        let consumed = 0;
        for sample in bytes[consumed..].as_chunks_mut::<2>().0 {
            let x = self.expand(i32::from(i16::from_le_bytes(*sample)));
            *sample = i16::try_from(x)
                .map_err(|_| "invalid reconstructed amplitude")?
                .to_le_bytes();
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn clean_avx2(self, bytes: &mut [u8]) -> Result<usize> {
        use std::arch::x86_64::*;
        // Split the Q24 fractional multiplier at bit eight. Each partial product
        // fits a signed 32-bit lane even at the signed-16 input limits.
        let fraction = (self.fixed - ONE) as i32;
        let coarse = _mm256_set1_epi32(fraction >> 8);
        let fine = _mm256_set1_epi32(fraction & 255);
        let low_bits = _mm256_set1_epi32(65535);
        let mut bad = _mm256_setzero_si256();
        for part in bytes.as_chunks_mut::<16>().0 {
            let p = part.as_mut_ptr();
            // SAFETY: this complete unaligned chunk contains eight signed 16-bit values.
            let n = unsafe { _mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast())) };
            let high = _mm256_mullo_epi32(n, coarse);
            let low = _mm256_add_epi32(
                _mm256_slli_epi32::<8>(_mm256_and_si256(high, low_bits)),
                _mm256_mullo_epi32(n, fine),
            );
            let exact = _mm256_add_epi32(
                n,
                _mm256_add_epi32(_mm256_srai_epi32::<16>(high), _mm256_srai_epi32::<24>(low)),
            );
            let narrowed = _mm_packs_epi32(
                _mm256_castsi256_si128(exact),
                _mm256_extracti128_si256::<1>(exact),
            );
            bad = _mm256_or_si256(
                bad,
                _mm256_xor_si256(_mm256_cvtepi16_epi32(narrowed), exact),
            );
            unsafe { _mm_storeu_si128(p.cast(), narrowed) };
        }
        if _mm256_testz_si256(bad, bad) == 0 {
            return Err("invalid reconstructed amplitude");
        }
        Ok(bytes.len() / 16 * 16)
    }
}

#[cfg(tola_archive)]
impl Gain {
    pub(super) fn expand_uncorrected(self, bytes: &mut [u8]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        let consumed =
            if !self.nearest() && bytes.len() >= 16 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is available and the kernel loads only complete chunks.
                unsafe { self.clean_avx2(bytes)? }
            } else {
                0
            };
        #[cfg(not(target_arch = "x86_64"))]
        let consumed = 0;
        for sample in bytes[consumed..].as_chunks_mut::<2>().0 {
            let x = self.expand(i32::from(i16::from_le_bytes(*sample)));
            *sample = i16::try_from(x)
                .map_err(|_| "invalid reconstructed amplitude")?
                .to_le_bytes();
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn clean_avx2(self, bytes: &mut [u8]) -> Result<usize> {
        use std::arch::x86_64::*;
        // Split the Q24 fractional multiplier at bit eight. Each partial product
        // fits a signed 32-bit lane even at the signed-16 input limits.
        let fraction = (self.fixed - ONE) as i32;
        let coarse = _mm256_set1_epi32(fraction >> 8);
        let fine = _mm256_set1_epi32(fraction & 255);
        let low_bits = _mm256_set1_epi32(65535);
        let mut bad = _mm256_setzero_si256();
        for part in bytes.as_chunks_mut::<16>().0 {
            let p = part.as_mut_ptr();
            // SAFETY: this complete unaligned chunk contains eight signed 16-bit values.
            let n = unsafe { _mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast())) };
            let high = _mm256_mullo_epi32(n, coarse);
            let low = _mm256_add_epi32(
                _mm256_slli_epi32::<8>(_mm256_and_si256(high, low_bits)),
                _mm256_mullo_epi32(n, fine),
            );
            let exact = _mm256_add_epi32(
                n,
                _mm256_add_epi32(_mm256_srai_epi32::<16>(high), _mm256_srai_epi32::<24>(low)),
            );
            let narrowed = _mm_packs_epi32(
                _mm256_castsi256_si128(exact),
                _mm256_extracti128_si256::<1>(exact),
            );
            bad = _mm256_or_si256(
                bad,
                _mm256_xor_si256(_mm256_cvtepi16_epi32(narrowed), exact),
            );
            unsafe { _mm_storeu_si128(p.cast(), narrowed) };
        }
        if _mm256_testz_si256(bad, bad) == 0 {
            return Err("invalid reconstructed amplitude");
        }
        Ok(bytes.len() / 16 * 16)
    }
}
