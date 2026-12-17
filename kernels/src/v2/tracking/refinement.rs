//! Pack eight consecutive low parts into exactly B bytes. The generic bit
//! reader handles the final partial byte and uncommon widths above eight.
use super::{Reader, Result, Writer};

#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
fn accelerated() -> bool {
    is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx2")
}

#[cfg(tola_file)]
pub(super) fn peak(data: &[i32]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check enables the vectorized reduction.
        return unsafe { peak_avx2(data) };
    }
    data.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0)
}

#[cfg(all(tola_file, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn peak_avx2(data: &[i32]) -> u32 {
    data.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0)
}

#[cfg(tola_file)]
pub(super) fn split(data: &mut [i32], bits: u32, out: &mut Vec<u8>) {
    out.reserve((data.len() * bits as usize).div_ceil(8));
    #[cfg(target_arch = "x86_64")]
    let tail = if !accelerated() {
        data
    } else {
        // SAFETY: accelerated() checked all features needed by the entire loop.
        unsafe {
            match bits {
                1 => pack::<1>(data, out),
                2 => pack::<2>(data, out),
                3 => pack::<3>(data, out),
                4 => pack::<4>(data, out),
                5 => pack::<5>(data, out),
                6 => pack::<6>(data, out),
                7 => pack::<7>(data, out),
                8 => pack::<8>(data, out),
                _ => data,
            }
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let tail = data;
    let mut low = Writer::default();
    for v in tail {
        low.put((*v as u32) & ((1 << bits) - 1), bits);
        *v >>= bits;
    }
    out.extend(low.finish());
}

#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx2,bmi2")]
unsafe fn pack<'a, const B: usize>(data: &'a mut [i32], out: &mut Vec<u8>) -> &'a mut [i32] {
    let (groups, tail) = data.as_chunks_mut::<8>();
    use std::arch::x86_64::*;
    // The low byte of each sample holds all B transmitted bits. Extract
    // only those bits in time order while advancing all eight high parts.
    let mask = 0x0101010101010101u64 * ((1u64 << B) - 1);
    // SAFETY: the caller checks BMI2, AVX2 and AVX-512VL. Each group
    // contains eight i32s, and neither load nor store touches the tail.
    unsafe {
        let shift = _mm_cvtsi32_si128(B as i32);
        for group in groups {
            let words = _mm256_loadu_si256(group.as_ptr().cast());
            let bytes = _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(words)) as u64;
            let low = _pext_u64(bytes, mask);
            _mm256_storeu_si256(group.as_mut_ptr().cast(), _mm256_sra_epi32(words, shift));
            out.extend_from_slice(&low.to_le_bytes()[..B]);
        }
    }
    tail
}

#[cfg(tola_file)]
pub(super) fn restore(data: &mut [i32], bits: u32, mut reader: Reader) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let tail = if !accelerated() {
        data
    } else {
        // SAFETY: accelerated() checked all features needed by the entire loop.
        unsafe {
            match bits {
                1 => unpack::<1>(data, &mut reader)?,
                2 => unpack::<2>(data, &mut reader)?,
                3 => unpack::<3>(data, &mut reader)?,
                4 => unpack::<4>(data, &mut reader)?,
                5 => unpack::<5>(data, &mut reader)?,
                6 => unpack::<6>(data, &mut reader)?,
                7 => unpack::<7>(data, &mut reader)?,
                8 => unpack::<8>(data, &mut reader)?,
                _ => data,
            }
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let tail = data;
    for e in tail {
        *e = i32::try_from((i64::from(*e) << bits) + i64::from(reader.get(bits)?))
            .map_err(|_| "tracking refinement overflow")?;
    }
    reader.finish()
}

#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vl,avx2,bmi2")]
unsafe fn unpack<'a, const B: usize>(data: &'a mut [i32], reader: &mut Reader) -> Result<&'a mut [i32]> {
    let (groups, tail) = data.as_chunks_mut::<8>();
    let n = groups.len() * B;
    let packed = reader.bytes.get(..n).ok_or("truncated refinement")?;
    use std::arch::x86_64::*;
    let mask = 0x0101010101010101u64 * ((1u64 << B) - 1);
    // SAFETY: eight initialized i32s per vector, with a checked B-byte
    // source per group. Check every restored signed high part for overflow.
    unsafe {
        let shift = _mm_cvtsi32_si128(B as i32);
        let zero = _mm256_setzero_si256();
        let mut invalid = zero;
        for (group, low) in groups.iter_mut().zip(packed.chunks_exact(B)) {
            let mut bytes = [0; 8];
            bytes[..B].copy_from_slice(low);
            let bits = _pdep_u64(u64::from_le_bytes(bytes), mask);
            let low = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bits as i64));
            let high = _mm256_loadu_si256(group.as_ptr().cast());
            let value = _mm256_or_si256(_mm256_sll_epi32(high, shift), low);
            invalid = _mm256_or_si256(
                invalid,
                _mm256_xor_si256(_mm256_sra_epi32(value, shift), high),
            );
            _mm256_storeu_si256(group.as_mut_ptr().cast(), value);
        }
        if _mm256_testz_si256(invalid, invalid) == 0 {
            return Err("tracking refinement overflow");
        }
    }
    reader.pos = n * 8;
    Ok(tail)
}

#[cfg(not(tola_file))]
pub(super) fn split(data: &mut [i32], bits: u32, out: &mut Vec<u8>) {
    out.reserve((data.len() * bits as usize).div_ceil(8));
    let tail = match bits {
        1 => pack::<1>(data, out),
        2 => pack::<2>(data, out),
        3 => pack::<3>(data, out),
        4 => pack::<4>(data, out),
        5 => pack::<5>(data, out),
        6 => pack::<6>(data, out),
        7 => pack::<7>(data, out),
        8 => pack::<8>(data, out),
        _ => data,
    };
    let mut low = Writer::default();
    for v in tail {
        low.put((*v as u32) & ((1 << bits) - 1), bits);
        *v >>= bits;
    }
    out.extend(low.finish());
}

#[cfg(not(tola_file))]
fn pack<'a, const B: usize>(data: &'a mut [i32], out: &mut Vec<u8>) -> &'a mut [i32] {
    let (groups, tail) = data.as_chunks_mut::<8>();
    for group in groups {
        let mut low = 0u64;
        for (i, v) in group.iter_mut().enumerate() {
            low |= (u64::from(*v as u32) & ((1 << B) - 1)) << (i * B);
            *v >>= B;
        }
        out.extend_from_slice(&low.to_le_bytes()[..B]);
    }
    tail
}

#[cfg(not(tola_file))]
pub(super) fn restore(data: &mut [i32], bits: u32, mut reader: Reader) -> Result<()> {
    let tail = match bits {
        1 => unpack::<1>(data, &mut reader)?,
        2 => unpack::<2>(data, &mut reader)?,
        3 => unpack::<3>(data, &mut reader)?,
        4 => unpack::<4>(data, &mut reader)?,
        5 => unpack::<5>(data, &mut reader)?,
        6 => unpack::<6>(data, &mut reader)?,
        7 => unpack::<7>(data, &mut reader)?,
        8 => unpack::<8>(data, &mut reader)?,
        _ => data,
    };
    for e in tail {
        *e = i32::try_from((i64::from(*e) << bits) + i64::from(reader.get(bits)?))
            .map_err(|_| "tracking refinement overflow")?;
    }
    reader.finish()
}

#[cfg(not(tola_file))]
fn unpack<'a, const B: usize>(data: &'a mut [i32], reader: &mut Reader) -> Result<&'a mut [i32]> {
    let (groups, tail) = data.as_chunks_mut::<8>();
    let n = groups.len() * B;
    let packed = reader.bytes.get(..n).ok_or("truncated refinement")?;
    let mut overflow = 0;
    for (group, low) in groups.iter_mut().zip(packed.chunks_exact(B)) {
        let mut bytes = [0; 8];
        bytes[..B].copy_from_slice(low);
        let low = u64::from_le_bytes(bytes);
        for (i, v) in group.iter_mut().enumerate() {
            let value = (*v << B) | ((low >> (i * B)) as i32 & ((1 << B) - 1));
            overflow |= (value >> B) ^ *v;
            *v = value;
        }
    }
    if overflow != 0 {
        return Err("tracking refinement overflow");
    }
    reader.pos = n * 8;
    Ok(tail)
}
