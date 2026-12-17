//! Convert and validate eight stereo pairs together. A rejected map restores its converted prefix.
use super::{Gain, ONE, read_varint, varint};
use std::arch::x86_64::*;

struct Header {
    bytes: Vec<u8>,
    next: usize,
    limit: usize,
}
impl Header {
    fn new(gain: Gain, frames: usize) -> Self {
        let mut bytes = Vec::with_capacity(16);
        bytes.extend_from_slice(&(gain.fixed as u32).to_le_bytes());
        bytes.extend_from_slice(&[0, 0]);
        Self {
            bytes,
            next: 0,
            limit: 6 + frames / 64 + 8,
        }
    }
    fn push(&mut self, pos: usize, error: i32) -> bool {
        if error.unsigned_abs() != 1 || self.bytes.len() >= self.limit {
            return false;
        }
        varint(
            &mut self.bytes,
            ((pos - self.next) * 2 + usize::from(error > 0)) as u32,
        );
        self.next = pos + 1;
        true
    }
    fn finish(mut self) -> Vec<u8> {
        let size = (self.bytes.len() - 6) as u16;
        self.bytes[4..6].copy_from_slice(&size.to_le_bytes());
        self.bytes
    }
    fn undo(&self, gain: Gain, left: &mut [i32], right: &mut [i32], len: usize) {
        for x in left.iter_mut().chain(&mut *right) {
            *x = gain.expand(*x);
        }
        let mut input = &self.bytes[6..len];
        let mut next = 0;
        while !input.is_empty() {
            let code = read_varint(&mut input).expect("encoder generated these bounded positions");
            let pos = next + (code >> 1) as usize;
            let delta = if code & 1 == 0 { -1 } else { 1 };
            if pos & 1 == 0 {
                left[pos >> 1] += delta
            } else {
                right[pos >> 1] += delta
            }
            next = pos + 1;
        }
    }
}
struct Kernel {
    reciprocal: __m256i,
    coarse: __m256i,
    fine: __m256i,
}
impl Kernel {
    #[target_feature(enable = "avx2")]
    unsafe fn map(&self, original: __m256i) -> (__m256i, __m256i) {
        let one = _mm256_set1_epi32(1);
        let twice = _mm256_add_epi32(_mm256_slli_epi32::<1>(original), one);
        // A signed delta from 2^32 gives exactly x+1 + floor((2*x+1)*delta/2^33).
        let even = _mm256_mul_epi32(twice, self.reciprocal);
        let odd = _mm256_mul_epi32(_mm256_srli_epi64::<32>(twice), self.reciprocal);
        let upper = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(even), odd);
        let x = _mm256_add_epi32(
            _mm256_add_epi32(original, one),
            _mm256_srai_epi32::<1>(upper),
        );
        let high = _mm256_mullo_epi32(x, self.coarse);
        let low = _mm256_add_epi32(
            _mm256_slli_epi32::<8>(_mm256_and_si256(high, _mm256_set1_epi32(65535))),
            _mm256_mullo_epi32(x, self.fine),
        );
        let restored = _mm256_add_epi32(
            x,
            _mm256_add_epi32(_mm256_srai_epi32::<16>(high), _mm256_srai_epi32::<24>(low)),
        );
        (x, _mm256_sub_epi32(original, restored))
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn apply(gain: Gain, left: &mut [i32], right: &mut [i32]) -> Option<Vec<u8>> {
    let mut header = Header::new(gain, left.len());
    let frac = (gain.fixed - ONE) as i32;
    let kernel = Kernel {
        reciprocal: _mm256_set1_epi32(gain.inverse as i32),
        coarse: _mm256_set1_epi32(frac >> 8),
        fine: _mm256_set1_epi32(frac & 255),
    };
    let count = left.len() & !7;
    for i in (0..count).step_by(8) {
        // The loop visits only complete pairs of eight consecutive i32s.
        let (a, ea, b, eb) = unsafe {
            let (x, ea) = kernel.map(_mm256_loadu_si256(left.as_ptr().add(i).cast()));
            let (y, eb) = kernel.map(_mm256_loadu_si256(right.as_ptr().add(i).cast()));
            (x, ea, y, eb)
        };
        if _mm256_testz_si256(_mm256_or_si256(ea, eb), _mm256_set1_epi32(-1)) == 0 {
            let keep = header.bytes.len();
            let mut errors = [[0i32; 8]; 2];
            unsafe {
                _mm256_storeu_si256(errors[0].as_mut_ptr().cast(), ea);
                _mm256_storeu_si256(errors[1].as_mut_ptr().cast(), eb);
            }
            for lane in 0..8 {
                for (channel, values) in errors.iter().enumerate() {
                    let v = values[lane];
                    if v != 0 && !header.push((i + lane) * 2 + channel, v) {
                        header.undo(gain, &mut left[..i], &mut right[..i], keep);
                        return None;
                    }
                }
            }
        }
        unsafe {
            _mm256_storeu_si256(left.as_mut_ptr().add(i).cast(), a);
            _mm256_storeu_si256(right.as_mut_ptr().add(i).cast(), b);
        }
    }
    for i in count..left.len() {
        let keep = header.bytes.len();
        let a = gain.latent(left[i]);
        let b = gain.latent(right[i]);
        let x = left[i] - gain.expand(a);
        let y = right[i] - gain.expand(b);
        if (x != 0 && !header.push(i * 2, x)) || (y != 0 && !header.push(i * 2 + 1, y)) {
            header.undo(gain, &mut left[..i], &mut right[..i], keep);
            return None;
        }
        left[i] = a;
        right[i] = b;
    }
    Some(header.finish())
}
