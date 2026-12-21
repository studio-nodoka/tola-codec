use super::*;
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn mask(x: __m256i) -> u8 {
    unsafe { _mm256_movemask_ps(_mm256_castsi256_ps(x)) as u8 }
}

// SAFETY: called only from AVX2 functions. Each selected lane contributes
// its low word, in lane order. The unused bytes stay in spare capacity.
#[inline(always)]
unsafe fn spill(x: __m256i, active: __m256i, dst: &mut Vec<u8>) -> __m256i {
    unsafe {
        let m = mask(active);
        if m == 0 {
            return x;
        }
        let s = &SHUFFLE[m as usize];
        let low = _mm256_and_si256(x, _mm256_set1_epi32(65535));
        let words = _mm_packus_epi32(
            _mm256_castsi256_si128(low),
            _mm256_extracti128_si256::<1>(low),
        );
        let packed = _mm_shuffle_epi8(words, _mm_loadu_si128(s.pack.as_ptr().cast()));
        dst.reserve(16);
        _mm_storeu_si128(dst.spare_capacity_mut().as_mut_ptr().cast(), packed);
        dst.set_len(dst.len() + s.bytes);
        _mm256_blendv_epi8(x, _mm256_srli_epi32::<16>(x), active)
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode(
    block: &[u32; 128],
    carry: &mut [i32; 16],
    k: u32,
    id: usize,
    dst: &mut Vec<u8>,
) {
    let table = &PARAMS[id];
    let bits = _mm_cvtsi32_si128(k as i32);
    let limit = _mm_cvtsi32_si128(32 - k as i32);
    let lo = _mm256_set1_epi32((1 << k) - 1);
    let last = _mm256_set1_epi32(31);
    let one = _mm256_set1_epi32(1);
    // SAFETY: every row and carry has two vectors. Both gathers use
    // indices clamped to 0..=31 and address one word in each pair.
    unsafe {
        let ptr = carry.as_mut_ptr().cast::<__m256i>();
        let mut states = [_mm256_loadu_si256(ptr), _mm256_loadu_si256(ptr.add(1))];
        for line in block.as_chunks::<16>().0 {
            let values = [
                _mm256_loadu_si256(line.as_ptr().cast()),
                _mm256_loadu_si256(line.as_ptr().add(8).cast()),
            ];
            let idx = values.map(|v| _mm256_min_epu32(_mm256_srl_epi32(v, bits), last));
            let over = idx.map(|i| mask(_mm256_cmpeq_epi32(i, last)));
            escapes(line, u16::from_le_bytes(over), dst);
            if k != 0 {
                for j in 0..2 {
                    let active = _mm256_cmpgt_epi32(
                        _mm256_srl_epi32(states[j], limit),
                        _mm256_setzero_si256(),
                    );
                    let x = spill(states[j], active, dst);
                    states[j] =
                        _mm256_or_si256(_mm256_sll_epi32(x, bits), _mm256_and_si256(values[j], lo));
                }
            }
            for j in 0..2 {
                let base = table.as_ptr().cast::<i32>();
                let p = _mm256_i32gather_epi32::<8>(base, idx[j]);
                let inv = _mm256_i32gather_epi32::<8>(base.add(1), idx[j]);
                let width = _mm256_srli_epi32::<20>(p);
                let start = _mm256_and_si256(_mm256_srli_epi32::<8>(p), _mm256_set1_epi32(4095));
                let active = _mm256_cmpgt_epi32(
                    _mm256_srli_epi32::<20>(states[j]),
                    _mm256_sub_epi32(width, one),
                );
                let x = spill(states[j], active, dst);
                let a = _mm256_add_epi32(x, _mm256_and_si256(p, one));
                let even = _mm256_mul_epu32(a, inv);
                let odd =
                    _mm256_mul_epu32(_mm256_srli_epi64::<32>(a), _mm256_srli_epi64::<32>(inv));
                let product = _mm256_blend_epi32::<0xaa>(_mm256_srli_epi64::<32>(even), odd);
                let shift = _mm256_and_si256(_mm256_srli_epi32::<1>(p), _mm256_set1_epi32(15));
                let q = _mm256_srlv_epi32(product, shift);
                let delta = _mm256_sub_epi32(_mm256_set1_epi32(4096), width);
                states[j] =
                    _mm256_add_epi32(_mm256_add_epi32(x, start), _mm256_mullo_epi32(q, delta));
            }
        }
        _mm256_storeu_si256(ptr, states[0]);
        _mm256_storeu_si256(ptr.add(1), states[1]);
    }
}

// SAFETY: AVX2 is enabled. digits checks the length and pads short inputs.
#[inline(always)]
unsafe fn refill(x: __m256i, src: &mut &[u8]) -> Checked<__m256i> {
    unsafe {
        let active = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(x), _mm256_setzero_si256());
        let m = mask(active);
        if m == 0 {
            return Ok(x);
        }
        let s = &SHUFFLE[m as usize];
        let bytes = digits(src, s.bytes)?;
        let v = _mm_shuffle_epi8(
            _mm_loadu_si128(bytes.as_ptr().cast()),
            _mm_loadu_si128(s.expand.as_ptr().cast()),
        );
        let x = _mm256_blendv_epi8(x, _mm256_slli_epi32::<16>(x), active);
        Ok(_mm256_or_si256(x, _mm256_cvtepu16_epi32(v)))
    }
}

#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode(
    block: &mut [u32; 128],
    carry: &mut [i32; 16],
    k: u32,
    id: usize,
    src: &mut &[u8],
) -> Checked<()> {
    let table = &REV[id];
    let bits = _mm_cvtsi32_si128(k as i32);
    let lo = _mm256_set1_epi32((1 << k) - 1);
    let last = _mm256_set1_epi32(31);
    let slot = _mm256_set1_epi32(4095);
    // SAFETY: masked indices fit the 4096-entry table. Carry and each
    // destination row hold exactly two vectors. Refills check the cursor.
    unsafe {
        let ptr = carry.as_mut_ptr().cast::<__m256i>();
        let mut states = [_mm256_loadu_si256(ptr), _mm256_loadu_si256(ptr.add(1))];
        for line in block.as_chunks_mut::<16>().0.iter_mut().rev() {
            let mut over = [0u8; 2];
            for j in (0..2).rev() {
                let x = states[j];
                let p = _mm256_i32gather_epi32::<4>(table.as_ptr(), _mm256_and_si256(x, slot));
                let hi = _mm256_and_si256(p, last);
                let rank = _mm256_and_si256(_mm256_srli_epi32::<5>(p), slot);
                let next = _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_srli_epi32::<12>(x), _mm256_srli_epi32::<17>(p)),
                    rank,
                );
                states[j] = refill(next, src)?;
                let v =
                    _mm256_or_si256(_mm256_sll_epi32(hi, bits), _mm256_and_si256(states[j], lo));
                _mm256_storeu_si256(line.as_mut_ptr().add(8 * j).cast(), v);
                over[j] = mask(_mm256_cmpeq_epi32(hi, last));
            }
            if k != 0 {
                for j in (0..2).rev() {
                    states[j] = refill(_mm256_srl_epi32(states[j], bits), src)?;
                }
            }
            restore_escapes(line, u16::from_le_bytes(over), src)?;
        }
        _mm256_storeu_si256(ptr, states[0]);
        _mm256_storeu_si256(ptr.add(1), states[1]);
    }
    Ok(())
}
