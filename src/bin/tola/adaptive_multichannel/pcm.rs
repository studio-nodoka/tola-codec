//! Adaptive Multichannel packet coding. Every packet starts with independent predictors.
//! Only the small arithmetic kernels depend on the instruction set.
use super::Layout;
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
#[path = "entropy.rs"]
mod entropy;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[path = "prediction.rs"]
mod prediction;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

type Checked<T> = Result<T, &'static str>;
const INVALID: &str = "invalid Adaptive Multichannel payload";
#[cfg(target_arch = "x86_64")]
#[inline]
fn accelerated() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vbmi2")
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("popcnt")
}
fn take<'a>(src: &mut &'a [u8], n: usize) -> Checked<&'a [u8]> {
    let (a, b) = src.split_at_checked(n).ok_or(INVALID)?;
    *src = b;
    Ok(a)
}
fn word(s: &[u8]) -> u32 {
    u32::from_le_bytes(s[..4].try_into().unwrap())
}
fn int(src: &mut &[u8]) -> Checked<u32> {
    Ok(word(take(src, 4)?))
}
fn emit(dst: &mut Vec<u8>, x: u32) {
    dst.extend_from_slice(&x.to_le_bytes())
}
fn fold(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}
fn unfold(x: u32) -> i32 {
    ((x >> 1) as i32) ^ -((x & 1) as i32)
}

include!("probs.rs");
// Each lane carries a normalized state in [2^16, 2^32). A 12-bit
// position selects a high symbol. Raw low bits use the same register.
const L: i32 = 1 << 16;
struct Maps {
    start: [i32; 32],
    width: [i32; 32],
    inv: [i32; 32],
    shift: [i32; 32],
}
const fn build() -> [Maps; 32] {
    let mut maps = [const {
        Maps {
            start: [0; 32],
            width: [0; 32],
            inv: [0; 32],
            shift: [0; 32],
        }
    }; 32];
    let mut j = 0;
    while j < 32 {
        let mut c = 0;
        let mut i = 0;
        while i < 32 {
            let w = WEIGHTS[j][i] as i32;
            maps[j].start[i] = c;
            maps[j].width[i] = w;
            // After normalization the dividend is below width * 2^20.
            // Choose the nearer integer reciprocal scaled by 2^(32+s).
            // Round down with x+1 or up with x. For powers of two the
            // exact multiplier 2^32 needs 33 bits, so use 2^32-1 with x+1.
            let width = w as u64;
            let s = width.ilog2();
            let scale = 1u64 << (32 + s);
            let down = scale % width;
            let up = width - down;
            let bias = down < up;
            let inv = if down == 0 {
                u32::MAX as u64
            } else {
                scale / width + (!bias) as u64
            };
            // The error after scaling must be smaller than one remainder
            // unit, including at x+1 = width * 2^20.
            let error = if down == 0 {
                width
            } else if bias {
                down
            } else {
                up
            };
            assert!(width * error < 1 << (12 + s));
            maps[j].inv[i] = inv as i32;
            // Pack the dividend increment into the high bit of the shift.
            maps[j].shift[i] = s as i32 | ((bias as i32) << 31);
            c += w;
            i += 1;
        }
        assert!(c == 4096);
        j += 1;
    }
    maps
}
static MAP: [Maps; 32] = build();
const fn reverse() -> [[i32; 4096]; 32] {
    let mut out = [[0; 4096]; 32];
    let maps = build();
    let mut j = 0;
    while j < 32 {
        let mut i = 0;
        while i < 32 {
            let mut k = 0;
            while k < maps[j].width[i] {
                out[j][(maps[j].start[i] + k) as usize] =
                    (maps[j].width[i] << 17) | (k << 5) | i as i32;
                k += 1;
            }
            i += 1;
        }
        j += 1;
    }
    out
}
static REV: [[i32; 4096]; 32] = reverse();
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn pick(idx: __m512i, a: &[i32; 32]) -> __m512i {
    unsafe {
        _mm512_permutex2var_epi32(
            _mm512_loadu_si512(a.as_ptr().cast()),
            idx,
            _mm512_loadu_si512(a.as_ptr().add(16).cast()),
        )
    }
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store(x: __m512i, mask: u16, buf: &mut [u8], at: &mut usize) -> __m512i {
    unsafe {
        _mm256_mask_compressstoreu_epi16(
            buf.as_mut_ptr().add(*at).cast(),
            mask,
            _mm512_cvtepi32_epi16(x),
        );
        *at += 2 * mask.count_ones() as usize;
        _mm512_mask_srli_epi32::<16>(x, mask, x)
    }
}
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn refill(x: __m512i, buf: &[u8], at: &mut usize) -> Checked<__m512i> {
    unsafe {
        let mask = _mm512_cmplt_epu32_mask(x, _mm512_set1_epi32(L));
        *at = at
            .checked_sub(2 * mask.count_ones() as usize)
            .ok_or(INVALID)?;
        let next = _mm256_maskz_expandloadu_epi16(mask, buf.as_ptr().add(*at).cast());
        Ok(_mm512_or_si512(
            _mm512_mask_slli_epi32::<16>(x, mask, x),
            _mm512_cvtepu16_epi32(next),
        ))
    }
}
fn pack(z: &[u32], dst: &mut Vec<u8>, carry: &mut [i32; 16]) {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: CPU features are checked above. Each channel has at most FRAMES samples.
        return unsafe { pack_vector(z, dst, carry) };
    }
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    if prediction::available() {
        // SAFETY: the predictor and entropy kernels both use AVX2 or NEON.
        return pack_blocks(z, dst, carry, |block, state, k, id, out| unsafe {
            entropy::encode(block, state, k, id, out)
        });
    }
    pack_blocks(z, dst, carry, pack_portable)
}
#[inline(always)]
fn scale_for(x: &[u32]) -> (u8, u32, usize) {
    let total = x.iter().map(|&x| x as u64).sum::<u64>();
    if total == 0 {
        (0, 0, 0)
    } else {
        let k = (63 - total.leading_zeros()).saturating_sub(8).min(16);
        let id = if total < 64 {
            (total >> 3) as usize
        } else {
            ((6 * (total + 64) >> (7 + k)) + 4).min(29) as usize
        };
        let tag = if k == 0 {
            1 + id as u8
        } else {
            32 + 14 * (k as u8 - 1) + (id as u8 - 16)
        };
        (tag, k, id)
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma,popcnt")]
unsafe fn pack_vector(z: &[u32], buf: &mut Vec<u8>, carry: &mut [i32; 16]) {
    // SAFETY: each group emits at most one full u32 escape and two
    // u16 digits per value, plus at most one tag escape (1025 bytes).
    // The unaligned masked stores write only their active lanes.
    assert!(z.len() <= super::FRAMES);
    // Use the packet allocation directly. Reserve room for the worst
    // case of the next group, independent of the number of channels.
    let mut at = buf.len();
    let mut tags = [0u8; 128];
    let mut last = 0u8;
    unsafe {
        let mut state = _mm512_loadu_si512(carry.as_ptr().cast());
        for (i, block) in z.chunks(128).enumerate() {
            if buf.len() - at < 1025 {
                buf.resize((at + 4096).min(buf.capacity()).max(at + 1025), 0);
            }
            let mut temp = [0u32; 128];
            let x: &[u32; 128] = if block.len() == 128 {
                block.try_into().unwrap()
            } else {
                temp[..block.len()].copy_from_slice(block);
                &temp
            };
            let (tag, k, id) = scale_for(x);
            if tag != 0 {
                let m = &MAP[id];
                let scale = _mm512_set1_epi32(k as i32);
                let mask = _mm512_set1_epi32((1 << k) - 1);
                let edge = _mm512_set1_epi32((0x100000000u64 >> k) as i32);
                for j in 0..8 {
                    let values = _mm512_loadu_si512(x.as_ptr().add(16 * j).cast());
                    let hi = _mm512_srlv_epi32(values, scale);
                    let over = _mm512_cmpge_epu32_mask(hi, _mm512_set1_epi32(31));
                    if over != 0 {
                        _mm512_mask_compressstoreu_epi32(
                            buf.as_mut_ptr().add(at).cast(),
                            over,
                            values,
                        );
                        at += 4 * over.count_ones() as usize;
                    }
                    let idx = _mm512_min_epu32(hi, _mm512_set1_epi32(31));
                    let w = pick(idx, &m.width);
                    let base = pick(idx, &m.start);
                    let inv = pick(idx, &m.inv);
                    if k > 0 {
                        state = store(state, _mm512_cmpge_epu32_mask(state, edge), buf, &mut at);
                        state = _mm512_or_si512(
                            _mm512_sllv_epi32(state, scale),
                            _mm512_and_si512(values, mask),
                        );
                    }
                    state = store(
                        state,
                        _mm512_cmpge_epu32_mask(state, _mm512_slli_epi32::<20>(w)),
                        buf,
                        &mut at,
                    );
                    let params = pick(idx, &m.shift);
                    let x = _mm512_add_epi32(state, _mm512_srli_epi32::<31>(params));
                    let even = _mm512_mul_epu32(x, inv);
                    let odd =
                        _mm512_mul_epu32(_mm512_srli_epi64::<32>(x), _mm512_srli_epi64::<32>(inv));
                    let high = _mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64::<32>(even), odd);
                    let q =
                        _mm512_srlv_epi32(high, _mm512_and_si512(params, _mm512_set1_epi32(15)));
                    // q*4096 + (state - q*width) + base.
                    state = _mm512_add_epi32(
                        _mm512_add_epi32(state, base),
                        _mm512_mullo_epi32(q, _mm512_sub_epi32(_mm512_set1_epi32(4096), w)),
                    );
                }
            }
            let diff = tag.wrapping_sub(last).wrapping_add(7);
            let nib = if diff < 15 {
                diff
            } else {
                buf[at] = last;
                at += 1;
                15
            };
            tags[i / 2] |= nib << ((i % 2) * 4);
            last = tag;
        }
        _mm512_storeu_si512(carry.as_mut_ptr().cast(), state);
    }

    buf.truncate(at);
    buf.extend_from_slice(&tags[..z.len().div_ceil(256)]);
    buf.push(last);
}

// Emit escapes before either set of low words. Vector and scalar paths
// share the tag stream, scale selection, and padding of the final block.
fn pack_portable(block: &[u32; 128], carry: &mut [i32; 16], k: u32, id: usize, dst: &mut Vec<u8>) {
    let m = &MAP[id];
    for line in block.chunks_exact(16) {
        for &x in line {
            if x >> k >= 31 {
                emit(dst, x);
            }
        }
        if k != 0 {
            for (s, &x) in carry.iter_mut().zip(line) {
                let mut v = *s as u32;
                if v >= 1u32 << (32 - k) {
                    dst.extend_from_slice(&(v as u16).to_le_bytes());
                    v >>= 16;
                }
                *s = ((v << k) | (x & ((1 << k) - 1))) as i32;
            }
        }
        for (s, &x) in carry.iter_mut().zip(line) {
            let ix = (x >> k).min(31) as usize;
            let w = m.width[ix] as u32;
            let mut v = *s as u32;
            if v >= w << 20 {
                dst.extend_from_slice(&(v as u16).to_le_bytes());
                v >>= 16;
            }
            *s = (((v / w) << 12) + (v % w) + m.start[ix] as u32) as i32;
        }
    }
}

fn pack_blocks(
    z: &[u32],
    dst: &mut Vec<u8>,
    carry: &mut [i32; 16],
    encode: impl Fn(&[u32; 128], &mut [i32; 16], u32, usize, &mut Vec<u8>),
) {
    let mut tags = [0u8; 128];
    let mut last = 0u8;
    for (i, block) in z.chunks(128).enumerate() {
        let (tag, k, id) = scale_for(block);
        if tag != 0 {
            if let Some(full) = block.first_chunk() {
                encode(full, carry, k, id, dst);
            } else {
                let mut tail = [0; 128];
                tail[..block.len()].copy_from_slice(block);
                encode(&tail, carry, k, id, dst);
            }
        }
        let diff = tag.wrapping_sub(last).wrapping_add(7);
        let nib = if diff < 15 {
            diff
        } else {
            dst.push(last);
            15
        };
        tags[i / 2] |= nib << ((i % 2) * 4);
        last = tag;
    }
    dst.extend_from_slice(&tags[..z.len().div_ceil(256)]);
    dst.push(last);
}
fn unpack(src: &mut &[u8], z: &mut [u32], carry: &mut [i32; 16]) -> Checked<()> {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: feature detection guards the entire vector decoder.
        return unsafe { unpack_vector(src, z, carry) };
    }
    #[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little")))]
    if prediction::available() {
        // SAFETY: feature detection covers both complete and padded blocks.
        return unpack_blocks(src, z, carry, |block, state, k, id, input| unsafe {
            entropy::decode(block, state, k, id, input)
        });
    }
    unpack_blocks(src, z, carry, unpack_portable)
}
fn refill_portable(state: &mut [i32; 16], src: &mut &[u8]) -> Checked<()> {
    // Decode the emitted group backwards, including the order of active lanes.
    for s in state.iter_mut().rev() {
        if (*s as u32) < L as u32 {
            let digit = u16::from_le_bytes(pop(src, 2)?.try_into().unwrap());
            *s = (*s << 16) | i32::from(digit);
        }
    }
    Ok(())
}
fn unpack_portable(
    block: &mut [u32; 128],
    state: &mut [i32; 16],
    k: u32,
    id: usize,
    src: &mut &[u8],
) -> Checked<()> {
    let table = &REV[id];
    for line in block.chunks_exact_mut(16).rev() {
        for (x, s) in line.iter_mut().zip(state.iter_mut()) {
            let v = *s as u32;
            let entry = table[(v & 4095) as usize] as u32;
            *x = (entry & 31) << k;
            *s = ((entry >> 17) * (v >> 12) + ((entry >> 5) & 4095)) as i32;
        }
        refill_portable(state, src)?;
        if k > 0 {
            for (x, s) in line.iter_mut().zip(state.iter_mut()) {
                *x |= (*s as u32) & ((1 << k) - 1);
                *s = ((*s as u32) >> k) as i32;
            }
            refill_portable(state, src)?;
        }
        for x in line.iter_mut().rev() {
            if *x >> k == 31 {
                *x = word(pop(src, 4)?);
            }
        }
    }
    Ok(())
}

fn unpack_blocks(
    src: &mut &[u8],
    z: &mut [u32],
    state: &mut [i32; 16],
    decode: impl Fn(&mut [u32; 128], &mut [i32; 16], u32, usize, &mut &[u8]) -> Checked<()>,
) -> Checked<()> {
    let mut tag = pop(src, 1)?[0];
    let tags = pop(src, z.len().div_ceil(256))?;
    for (i, block) in z.chunks_mut(128).enumerate().rev() {
        let nib = (tags[i / 2] >> ((i % 2) * 4)) & 15;
        let current = tag;
        tag = if nib == 15 {
            pop(src, 1)?[0]
        } else {
            tag.wrapping_sub(nib).wrapping_add(7)
        };
        if current == 0 {
            block.fill(0);
            continue;
        }
        let (k, id) = if current < 32 {
            (0, current - 1)
        } else {
            ((current - 32) / 14 + 1, (current - 32) % 14 + 16)
        };
        if let Some(full) = block.first_chunk_mut() {
            decode(full, state, k as u32, id as usize, src)?;
        } else {
            let mut tail = [0; 128];
            decode(&mut tail, state, k as u32, id as usize, src)?;
            block.copy_from_slice(&tail[..block.len()]);
        }
    }
    if !src.is_empty() || tag != 0 {
        return Err(INVALID);
    }
    Ok(())
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma,popcnt")]
unsafe fn unpack_vector(src: &mut &[u8], z: &mut [u32], carry: &mut [i32; 16]) -> Checked<()> {
    // SAFETY: all backwards loads check their byte counts before
    // subtracting. The gather has 12-bit indices into 4096 entries.
    let mut tag = pop(src, 1)?[0];
    let tags = pop(src, z.len().div_ceil(256))?;
    let buf = *src;
    let mut at = buf.len();
    unsafe {
        let mut state = _mm512_loadu_si512(carry.as_ptr().cast());
        for (i, block) in z.chunks_mut(128).enumerate().rev() {
            let nib = tags[i / 2] >> ((i % 2) * 4) & 15;
            let current = tag;
            if nib == 15 {
                at = at.checked_sub(1).ok_or(INVALID)?;
                tag = buf[at];
            } else {
                tag = tag.wrapping_sub(nib).wrapping_add(7);
            }
            let tag = current;
            if tag == 0 {
                block.fill(0);
                continue;
            }
            let (k, id) = if tag < 32 {
                (0, tag - 1)
            } else {
                ((tag - 32) / 14 + 1, (tag - 32) % 14 + 16)
            };
            let table = &REV[id as usize];
            let mask = _mm512_set1_epi32((1 << k) - 1);
            let scale = _mm512_set1_epi32(k as i32);
            // Only the final partial group needs a staging buffer.
            let mut tail = [0u32; 128];
            let dst = if block.len() == 128 {
                block.as_mut_ptr()
            } else {
                tail.as_mut_ptr()
            };
            for j in (0..8).rev() {
                let idx = _mm512_and_si512(state, _mm512_set1_epi32(4095));
                let entry = _mm512_i32gather_epi32::<4>(idx, table.as_ptr());
                let w = _mm512_srli_epi32::<17>(entry);
                let high = _mm512_and_si512(entry, _mm512_set1_epi32(31));
                let low = _mm512_and_si512(_mm512_srli_epi32::<5>(entry), _mm512_set1_epi32(4095));
                state = refill(
                    _mm512_add_epi32(_mm512_mullo_epi32(w, _mm512_srli_epi32::<12>(state)), low),
                    buf,
                    &mut at,
                )?;
                let mut v = _mm512_or_si512(
                    _mm512_sllv_epi32(high, scale),
                    _mm512_and_si512(state, mask),
                );
                if k > 0 {
                    state = refill(_mm512_srlv_epi32(state, scale), buf, &mut at)?;
                }
                let over = _mm512_cmpeq_epi32_mask(high, _mm512_set1_epi32(31));
                if over != 0 {
                    at = at
                        .checked_sub(4 * over.count_ones() as usize)
                        .ok_or(INVALID)?;
                    v = _mm512_mask_expandloadu_epi32(v, over, buf.as_ptr().add(at).cast());
                }
                _mm512_storeu_si512(dst.add(16 * j).cast(), v);
            }
            if block.len() < 128 {
                block.copy_from_slice(&tail[..block.len()]);
            }
        }
        if at != 0 || tag != 0 {
            return Err(INVALID);
        }
        _mm512_storeu_si512(carry.as_mut_ptr().cast(), state);
    }
    Ok(())
}
// Keep both kernels specialized and allow the compiler to unroll each dot product.
mod full {
    use super::*;
    const N: usize = 48;
    include!("model.rs");
}
mod short {
    use super::*;
    const N: usize = 16;
    include!("model.rs");
}
use full::restore;
#[inline(always)]
fn load(p: &[u8], ch: usize) -> i32 {
    let off = ch * 3;
    i32::from_le_bytes([0, p[off], p[off + 1], p[off + 2]]) >> 8
}
// Write channels in increasing order. A four-byte scatter may touch the
// next channel's first byte, which that channel will always replace.
fn merge(out: &mut [u8], stride: usize, ch: usize, lane: &[i32], bits: u8, reference: usize) {
    let n = lane.len();
    assert!(out.len() == n * stride && ch * 3 + 3 <= stride);
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: checked frame dimensions above, with feature detection.
        return unsafe { merge_vector(out, stride, ch, lane, bits, reference) };
    }
    merge_tail(out, stride, ch, lane, bits, reference);
}
fn merge_tail(out: &mut [u8], stride: usize, ch: usize, lane: &[i32], bits: u8, reference: usize) {
    for (frame, &x) in out.chunks_exact_mut(stride).zip(lane) {
        let v = (x << bits).wrapping_add(if reference == ch {
            0
        } else {
            load(frame, reference)
        });
        frame[3 * ch..3 * ch + 3].copy_from_slice(&v.to_le_bytes()[..3]);
    }
}
// Write channels in increasing order. A four-byte scatter may touch the
// next channel's first byte, which that channel will always replace.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma")]
unsafe fn merge_vector(
    out: &mut [u8],
    stride: usize,
    ch: usize,
    lane: &[i32],
    bits: u8,
    reference: usize,
) {
    let n = lane.len();
    let mut i = 0;
    if reference == ch && ch * 3 + 3 < stride {
        unsafe {
            let index = _mm512_mullo_epi32(
                _mm512_set1_epi32(stride as i32),
                _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
            );
            while i + 16 <= n {
                let x = _mm512_loadu_si512(lane.as_ptr().add(i).cast());
                let y = _mm512_sllv_epi32(x, _mm512_set1_epi32(bits as i32));
                _mm512_i32scatter_epi32::<1>(
                    out.as_mut_ptr().add(i * stride + ch * 3).cast(),
                    index,
                    y,
                );
                i += 16;
            }
        }
    }
    merge_tail(
        &mut out[i * stride..],
        stride,
        ch,
        &lane[i..],
        bits,
        reference,
    );
}
// Collect the bit mask while the channel difference is in registers.
// A zero bit below the lowest set bit can be removed from every sample.
fn split(src: &[u8], stride: usize, ch: usize, reference: usize, lane: &mut [i32]) -> i32 {
    let n = lane.len();
    assert!(src.len() == n * stride && ch.max(reference) * 3 + 3 <= stride);
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: checked frame dimensions above, with feature detection.
        return unsafe { split_vector(src, stride, ch, reference, lane) };
    }
    let mut mask = 0;
    for (x, frame) in lane.iter_mut().zip(src.chunks_exact(stride)) {
        *x = load(frame, ch);
        if reference != ch {
            *x -= load(frame, reference);
        }
        mask |= *x;
    }
    mask
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma")]
unsafe fn split_vector(
    src: &[u8],
    stride: usize,
    ch: usize,
    reference: usize,
    lane: &mut [i32],
) -> i32 {
    let n = lane.len();
    let mut i = 0;
    let mut bits = _mm512_setzero_si512();
    // The final frame stays scalar so every four-byte load is in range.
    unsafe {
        let index = _mm512_mullo_epi32(
            _mm512_set1_epi32(stride as i32),
            _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
        );
        while i + 16 < n {
            let get = |k: usize| {
                let p = src.as_ptr().add(i * stride + k * 3);
                let x = _mm512_i32gather_epi32::<1>(index, p.cast());
                _mm512_srai_epi32::<8>(_mm512_slli_epi32::<8>(x))
            };
            let y = if ch == reference {
                get(ch)
            } else {
                _mm512_sub_epi32(get(ch), get(reference))
            };
            bits = _mm512_or_si512(bits, y);
            _mm512_storeu_si512(lane.as_mut_ptr().add(i).cast(), y);
            i += 16;
        }
    }
    let mut mask = _mm512_reduce_or_epi32(bits);
    for j in i..n {
        let frame = &src[j * stride..];
        lane[j] = load(frame, ch);
        if reference != ch {
            lane[j] -= load(frame, reference);
        }
        mask |= lane[j];
    }
    mask
}
fn links(f: Layout, src: &[u8]) -> [u8; 16] {
    let mut link = std::array::from_fn(|i| i as u8);
    let mut energy = [0f64; 16];
    let mut corr = [[0f64; 16]; 16];
    for p in src.chunks_exact(f.stride() * 4).step_by(8) {
        let mut v = [0f64; 16];
        for j in 0..f.ch {
            let x = |i: usize| load(&p[f.stride() * i..], j);
            let d = (x(0) - x(3) + 3 * (x(2) - x(1))) as f64;
            energy[j] += d * d;
            v[j] = d;
            for k in 0..j {
                corr[j][k] += d * v[k];
            }
        }
    }
    for j in 1..f.ch {
        let mut best = 0.77 * energy[j];
        for k in 0..j {
            let q = energy[j] + energy[k] - 2. * corr[j][k];
            if q < best {
                link[j] = k as u8;
                best = q;
            }
        }
    }
    link
}

fn couple(z: &mut [u32], r: &[u32], w: &[u8], add: bool) {
    let n = z.len();
    if n < 256 || w == [0; 5] {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: coupling requires only AVX2.
        return unsafe { couple_vector(z, r, w, add) };
    }
    couple_scalar(z, r, w, add);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn couple_vector(z: &mut [u32], r: &[u32], w: &[u8], add: bool) {
    couple_scalar(z, r, w, add);
}

#[inline(always)]
fn couple_scalar(z: &mut [u32], r: &[u32], w: &[u8], add: bool) {
    let n = z.len();
    let coeff: [i32; 5] = std::array::from_fn(|j| w[j] as i8 as i32);
    let x = &r[126..n];
    for (i, v) in z[128..n - 2].iter_mut().enumerate() {
        let mut p = 32i32;
        for k in 0..5 {
            p = p.wrapping_add(unfold(x[i + k]).wrapping_mul(coeff[k]));
        }
        *v = fold(unfold(*v).wrapping_add(if add { p >> 6 } else { -(p >> 6) }));
    }
}
// Once the individual waveforms have been predicted, their remaining
// errors can still be related across adjacent channels and nearby times.
fn fit(z: &[u32], r: &[u32]) -> [u8; 5] {
    if z.len() < 512 {
        return [0; 5];
    }
    let mut energy = 0.;
    let mut self_energy = 0.;
    let mut cross = [0.; 5];
    for i in (128..z.len() - 2).step_by(5) {
        let x = unfold(r[i]) as f64;
        let y = unfold(z[i]) as f64;
        energy += x * x;
        self_energy += y * y;
        for k in 0..5 {
            cross[k] += y * (unfold(r[i - 2 + k]) as f64);
        }
    }
    if energy < z.len() as f64 * 6.
        || cross.iter().map(|x| x * x).sum::<f64>() < 0.035 * energy * self_energy
    {
        return [0; 5];
    }
    cross.map(|p| (p * 64. / energy).round().clamp(-127., 127.) as i8 as u8)
}
pub fn encode(f: Layout, src: &[u8], dst: &mut Vec<u8>) {
    if !f.live && f.ch >= 8 {
        return spatial_encode(f, src, dst);
    }
    let stride = f.stride();
    let n = src.len() / stride;
    let refs = if f.rate <= 48000 {
        links(f, src)
    } else {
        std::array::from_fn(|i| i as u8)
    };
    // Only the allocations survive between packets. Split and analysis
    // overwrite all samples and errors, and each header starts empty.
    #[derive(Default)]
    struct Scratch {
        lane: Vec<i32>,
        saved: Vec<u32>,
        z: Vec<u32>,
        first: Vec<u8>,
        header: Vec<u8>,
    }
    thread_local! {
        static CHANNELS: std::cell::RefCell<Scratch> = std::cell::RefCell::default();
    }
    CHANNELS.with_borrow_mut(|Scratch { lane, saved, z, first, header }| {
        let mut state = [L; 16];
        lane.resize(n, 0);
        saved.resize(n, 0);
        z.resize(n, 0);
        for a in (0..f.ch).step_by(2).rev() {
            for ch in a..(a + 2).min(f.ch) {
                let reference = refs[ch] as usize;
                let bits = split(src, stride, ch, reference, lane).trailing_zeros().min(23);
                if bits > 0 {
                    for x in lane.iter_mut() {
                        *x >>= bits;
                    }
                }
                let signed = lane
                    .windows(4)
                    .step_by(32)
                    .any(|p| (p[0] - 3 * p[1] + 3 * p[2] - p[3]).unsigned_abs() > 64);
                header.clear();
                header.extend_from_slice(&[bits as u8 + 32 * signed as u8, reference as u8]);
                if f.live {
                    short::analyze(lane, header, signed, true, z);
                } else {
                    full::analyze(lane, header, signed, false, z);
                }
                if ch == a {
                    std::mem::swap(saved, z);
                    std::mem::swap(first, header);
                } else {
                    let coeff = if signed && first[0] >= 32 {
                        fit(z, saved)
                    } else {
                        [0; 5]
                    };
                    couple(z, saved, &coeff, false);
                    let head = dst.len();
                    dst.extend_from_slice(header);
                    dst.extend_from_slice(&coeff);
                    pack(z, dst, &mut state);
                    emit(dst, (dst.len() - head) as u32);
                }
            }
            let head = dst.len();
            dst.extend_from_slice(first);
            pack(saved, dst, &mut state);
            emit(dst, (dst.len() - head) as u32);
        }
        for x in state {
            emit(dst, x as u32);
        }
    });
}

fn pop<'a>(src: &mut &'a [u8], n: usize) -> Checked<&'a [u8]> {
    let (a, b) = src.split_at(src.len().checked_sub(n).ok_or(INVALID)?);
    *src = a;
    Ok(b)
}
fn channel<'a>(src: &mut &'a [u8]) -> Checked<&'a [u8]> {
    let len = word(pop(src, 4)?) as usize;
    pop(src, len)
}
fn startup(src: &mut &[u8]) -> Checked<[i32; 16]> {
    let z = pop(src, 64)?;
    let s = std::array::from_fn(|j| word(&z[4 * j..]) as i32);
    if s.iter().any(|&v| (v as u32) < L as u32) {
        return Err(INVALID);
    }
    Ok(s)
}
fn finish(src: &[u8], state: [i32; 16]) -> Checked<()> {
    if !src.is_empty() || state != [L; 16] {
        return Err(INVALID);
    }
    Ok(())
}
pub fn decode(f: Layout, mut data: &[u8], bytes: usize, out: &mut Vec<u8>) -> Checked<()> {
    let stride = f.stride();
    let n = bytes / stride;
    if !f.live && f.ch >= 8 {
        return spatial_decode(f, data, n, out);
    }
    #[cfg(target_arch = "x86_64")]
    if !f.live && f.ch == 6 && n >= 48 && accelerated() {
        // SAFETY: surround requires six channels, at least 48 frames and the selected ISA.
        return unsafe { surround(data, n, out) };
    }
    out.resize(bytes, 0);
    let mut state = startup(&mut data)?;

    let mut refz = Vec::new();
    for ch in 0..f.ch {
        let mut data = channel(&mut data)?;
        let h = take(&mut data, 1)?[0];
        let reference = take(&mut data, 1)?[0] as usize;
        if reference > ch || h >= 64 {
            return Err(INVALID);
        }
        let bits = h & 31;
        if bits > 23 {
            return Err(INVALID);
        }
        let lane = if f.live { short::restore } else { restore }(
            &mut data,
            n,
            &mut state,
            h >= 32,
            &mut refz,
            ch % 2 == 1,
            f.live,
        )?;
        merge(out, stride, ch, &lane, bits, reference);
    }
    finish(data, state)
}
// For larger layouts estimate the channel mixture from fourth differences.
// A channel may refer only to channels already reconstructed by the decoder.
// Update complete groups of eight columns so the products in each
// group are independent. Only the lower triangle is read by the solver.
#[inline(always)]
fn accumulate<const C: usize>(src: &[u8], f: Layout) -> [[f64; 16]; 16] {
    let mut g = [[0f64; 16]; 16];
    let channels = if C == 0 { f.ch } else { C };
    let stride = f.stride();
    for p in src.chunks_exact(stride * 5).step_by(3) {
        let mut vals = [0.; 16];
        for j in 0..channels {
            let x = |i: usize| load(&p[i * stride..], j);
            vals[j] = (x(0) + x(4) + 6 * x(2) - 4 * (x(1) + x(3))) as f64;
        }
        for j in 0..channels {
            let v = vals[j];
            if C == 0 {
                for k in 0..=j {
                    g[j][k] += v * vals[k];
                }
            } else {
                for k in 0..8 {
                    g[j][k] += v * vals[k];
                }
                if j >= 8 {
                    for k in 8..16 {
                        g[j][k] += v * vals[k];
                    }
                }
            }
        }
    }
    g
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn spatial_products(src: &[u8], f: Layout) -> [[f64; 16]; 16] {
    match f.ch {
        8 => accumulate::<8>(src, f),
        12 => accumulate::<12>(src, f),
        _ => accumulate::<0>(src, f),
    }
}

fn products(src: &[u8], f: Layout) -> [[f64; 16]; 16] {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: the check above covers the only extra target feature.
        return unsafe { spatial_products(src, f) };
    }
    accumulate::<0>(src, f)
}

fn directions(f: Layout, src: &[u8]) -> [[i16; 16]; 16] {
    let mut w = [[0i16; 16]; 16];
    let g = products(src, f);
    let mut l = [[0.; 16]; 16];
    for j in 0..f.ch {
        for k in 0..=j {
            let mut p = g[j][k];
            for i in 0..k {
                p -= l[j][i] * l[k][i];
            }
            l[j][k] = if j == k {
                (p + 0.0001 * g[j][j] + 0.1).sqrt()
            } else {
                p / l[k][k]
            };
        }
        let mut b = [0.; 16];
        for k in (0..j).rev() {
            let mut p = l[j][k];
            for i in k + 1..j {
                p -= b[i] * l[i][k];
            }
            b[k] = p / l[k][k];
            if b[k].abs() > 0.012 {
                w[j][k] = (b[k] * 256.).round().clamp(-1024., 1024.) as i16;
            }
        }
    }
    w
}
fn adjust(a: &mut [i32], past: &[i32], w: &[i16], subtract: bool) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2.
        return unsafe { adjust_vector(a, past, w, subtract) };
    }
    adjust_inner(a, past, w, subtract);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adjust_vector(a: &mut [i32], past: &[i32], w: &[i16], subtract: bool) {
    adjust_inner(a, past, w, subtract);
}

#[inline(always)]
fn adjust_inner(a: &mut [i32], past: &[i32], w: &[i16], subtract: bool) {
    let n = a.len();
    for (k, &c) in w.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let y = &past[n * k..n * (k + 1)];
        for i in 0..n {
            let x = (y[i].wrapping_mul(c as i32).wrapping_add(128)) >> 8;
            a[i] = if subtract {
                a[i].wrapping_sub(x)
            } else {
                a[i].wrapping_add(x)
            };
        }
    }
}
// Exchange four samples from each of four channels. The same
// transpose works in both directions. Masking the 12 packed bytes
// keeps the final load and store inside the frame.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,ssse3")]
unsafe fn exchange<const PACK: bool>(
    lanes: *mut i32,
    bytes: *mut u8,
    n: usize,
    channels: usize,
) {
    // SAFETY: caller checks the channel and frame counts are multiples
    // of four and supplies disjoint buffers covering the entire packet.
    // Only the destination is written in each instantiation.
    unsafe {
        let expand = _mm_setr_epi8(-1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11);
        let pack = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
        for ch in (0..channels).step_by(4) {
            for t in (0..n).step_by(4) {
                let frame = |i| bytes.add(((t + i) * channels + ch) * 3);
                let plane = |i| lanes.add((ch + i) * n + t).cast();
                let [a, b, c, d] = std::array::from_fn(|i| {
                    if PACK {
                        _mm_loadu_si128(plane(i))
                    } else {
                        let v = _mm_maskz_loadu_epi8(0xfff, frame(i).cast());
                        _mm_srai_epi32::<8>(_mm_shuffle_epi8(v, expand))
                    }
                });
                let ab = _mm_unpacklo_epi32(a, b);
                let cd = _mm_unpacklo_epi32(c, d);
                let ef = _mm_unpackhi_epi32(a, b);
                let gh = _mm_unpackhi_epi32(c, d);
                let rows = [
                    _mm_unpacklo_epi64(ab, cd), _mm_unpackhi_epi64(ab, cd),
                    _mm_unpacklo_epi64(ef, gh), _mm_unpackhi_epi64(ef, gh),
                ];
                for (i, row) in rows.into_iter().enumerate() {
                    if PACK {
                        _mm_mask_storeu_epi8(frame(i).cast(), 0xfff, _mm_shuffle_epi8(row, pack));
                    } else {
                        _mm_storeu_si128(plane(i), row);
                    }
                }
            }
        }
    }
}

fn split_planes(f: Layout, src: &[u8], all: &mut [i32], n: usize) {
    #[cfg(target_arch = "x86_64")]
    if f.ch.is_multiple_of(4) && n.is_multiple_of(4)
        && accelerated() && is_x86_feature_detected!("ssse3")
    {
        assert!(all.len() == n * f.ch && src.len() == 3 * all.len());
        // SAFETY: checked both shapes and CPU features. PACK=false reads only src.
        return unsafe { exchange::<false>(all.as_mut_ptr(), src.as_ptr().cast_mut(), n, f.ch) };
    }
    for (ch, plane) in all.chunks_exact_mut(n).enumerate() {
        split(src, f.stride(), ch, ch, plane);
    }
}

fn spatial_encode(f: Layout, src: &[u8], out: &mut Vec<u8>) {
    let n = src.len() / f.stride();
    thread_local! {static PLANES:std::cell::RefCell<Vec<i32>>=const{std::cell::RefCell::new(Vec::new())};}
    PLANES.with_borrow_mut(|all| {
        all.resize(n * f.ch, 0);
        split_planes(f, src, all, n);
        let w = directions(f, src);
        let mut z = vec![0; n];
        let mut state = [L; 16];
        for j in (0..f.ch).rev() {
            let head = out.len();
            // Channels are encoded in reverse order. Only lower-numbered
            // channels can be referenced, so this plane is now ours to modify.
            let (past, later) = all.split_at_mut(j * n);
            let lane = &mut later[..n];
            if let Some(copy) = past.chunks_exact(n).position(|x| x == lane) {
                out.push(copy as u8);
                emit(out, 1);
                continue;
            }
            out.push(255);
            for &c in &w[j][..j] {
                out.extend_from_slice(&c.to_le_bytes());
            }
            adjust(lane, past, &w[j][..j], true);
            short::analyze(lane, out, false, false, &mut z);
            pack(&z, out, &mut state);
            emit(out, (out.len() - head) as u32);
        }
        for x in state {
            emit(out, x as u32);
        }
    });
}
fn spatial_decode(f: Layout, mut src: &[u8], n: usize, out: &mut Vec<u8>) -> Checked<()> {
    thread_local! {static PLANES:std::cell::RefCell<Vec<i32>>=const{std::cell::RefCell::new(Vec::new())};}
    PLANES.with_borrow_mut(|all| {
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && accelerated() {
            // SAFETY: the spatial layout has 8 to 16 channels and a full warm-up.
            return unsafe { spatial_batch(f, src, n, all, out) };
        }
        all.clear();
        all.reserve(n * f.ch);
        let mut state = startup(&mut src)?;
        for j in 0..f.ch {
            let mut src = channel(&mut src)?;
            let id = take(&mut src, 1)?[0] as usize;
            if id < j {
                if !src.is_empty() {
                    return Err(INVALID);
                }
                all.extend_from_within(id * n..(id + 1) * n);
            } else {
                if id != 255 {
                    return Err(INVALID);
                }
                let mut w = [0i16; 16];
                for a in &mut w[..j] {
                    *a = i16::from_le_bytes(take(&mut src, 2)?.try_into().unwrap());
                }
                let mut v = short::restore(
                    &mut src,
                    n,
                    &mut state,
                    false,
                    &mut Vec::new(),
                    false,
                    false,
                )?;
                adjust(&mut v, all, &w[..j], false);
                all.extend_from_slice(&v);
            }
        }
        finish(src, state)?;
        out.resize(n * f.stride(), 0);
        for (j, v) in all.chunks_exact(n).enumerate() {
            merge(out, f.stride(), j, v, 0, j);
        }
        Ok(())
    })
}

// Reconstruct eight predictions at once. A Live lane is one span of a
// packet. For 5.1 files each active lane is one complete channel. Coefficients
// and rounding conventions can differ from lane to lane.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn synthesize<const T: usize, const WIDE: bool>(
    x: &[__m256i; T],
    w: &[__m256i; T],
    c: &[__m256i; 3],
    shift: __m256i,
    sign: __m256i,
    raw: __m256i,
    recent: [__m256i; 3],
) -> __m256i {
    unsafe {
        let one = _mm256_set1_epi32(1);
        let e = _mm256_xor_si256(
            _mm256_srli_epi32::<1>(raw),
            _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_and_si256(raw, one)),
        );
        let mut sums = [_mm256_setzero_si256(); 4];
        for j in 0..T - 3 {
            sums[j % 4] = _mm256_add_epi32(sums[j % 4], _mm256_mullo_epi32(x[j], w[j]));
        }
        let mut even = _mm256_setzero_si256();
        let mut odd = _mm256_setzero_si256();
        for j in 0..3 {
            let r = recent[j];
            sums[j] = _mm256_add_epi32(sums[j], _mm256_mullo_epi32(r, w[T - 3 + j]));
            even = _mm256_add_epi64(even, _mm256_mul_epi32(r, c[j]));
            odd = _mm256_add_epi64(
                odd,
                _mm256_mul_epi32(_mm256_srli_epi64::<32>(r), _mm256_srli_epi64::<32>(c[j])),
            );
        }
        let u = _mm256_blend_epi32::<0xaa>(
            _mm256_srli_epi64::<16>(even),
            _mm256_slli_epi64::<16>(odd),
        );
        let dot = _mm256_add_epi32(
            _mm256_add_epi32(sums[0], sums[1]),
            _mm256_add_epi32(sums[2], sums[3]),
        );
        let twice = _mm256_srav_epi32(_mm256_add_epi32(dot, u), shift);
        let b = _mm256_add_epi32(
            recent[0],
            _mm256_mullo_epi32(_mm256_sub_epi32(recent[2], recent[1]), _mm256_set1_epi32(3)),
        );
        let pred = _mm256_add_epi32(b, _mm256_srai_epi32::<1>(_mm256_add_epi32(twice, one)));
        let parity = _mm256_or_si256(sign, twice);
        let error = if WIDE {
            _mm256_mask_sub_epi32(
                e,
                _mm256_testn_epi32_mask(parity, one),
                _mm256_setzero_si256(),
                e,
            )
        } else {
            let flip = _mm256_sub_epi32(_mm256_and_si256(parity, one), one);
            _mm256_sub_epi32(_mm256_xor_si256(e, flip), flip)
        };
        _mm256_add_epi32(pred, error)
    }
}
// Reconstruct independent temporal predictors in place, before applying
// channel references. Each input lane contains n residuals, including T
// warm-up slots. The same loop handles the 16- and 48-tap predictors.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reconstruct<const T: usize>(
    all: &mut [u32],
    n: usize,
    weights: [[i32; 8]; T],
    fine: [[i32; 8]; 3],
    mut starts: [[i32; 8]; T],
    shifts: [i32; 8],
    signs: [i32; 8],
) {
    let count = all.len() / n;
    debug_assert!((1..=8).contains(&count) && n >= T && n <= 12288);
    for (ch, z) in all.chunks_exact_mut(n).enumerate() {
        for i in 3..T {
            starts[i][ch] = starts[i - 1][ch]
                .wrapping_sub(starts[i - 2][ch])
                .wrapping_mul(3)
                .wrapping_add(starts[i - 3][ch])
                .wrapping_add(unfold(z[i]));
        }
        for i in 0..T {
            z[i] = starts[i][ch] as u32;
        }
    }
    // SAFETY: the doubled ring keeps T samples contiguous across wraparound.
    // Each active index is i + n*ch < all.len(). Padding reads channel zero
    // and is excluded from the scatter. All casts preserve eight i32 lanes.
    unsafe {
        let vector = |row: [i32; 8]| _mm256_loadu_si256(row.as_ptr().cast());
        let w = weights.map(vector);
        let c = fine.map(vector);
        let shift = vector(shifts);
        let sign = vector(signs);
        let mut history = [starts.map(vector); 2];
        let ring = history.as_flattened_mut();
        let idx = vector(std::array::from_fn(|ch| {
            if ch < count { (ch * n) as i32 } else { 0 }
        }));
        let mask = ((1u16 << count) - 1) as u8;
        // Feed the three most recent samples directly into the next
        // prediction. Older history still lives in the circular buffer.
        let mut recent = [ring[T - 3], ring[T - 2], ring[T - 1]];
        let mut pos = 0;
        for i in T..n {
            let x = ring[pos..pos + T].try_into().unwrap();
            let raw = _mm256_i32gather_epi32::<4>(all.as_ptr().add(i).cast(), idx);
            let value = synthesize::<T, true>(x, &w, &c, shift, sign, raw, recent);
            recent = [recent[1], recent[2], value];
            ring[pos] = value;
            ring[pos + T] = value;
            _mm256_mask_i32scatter_epi32::<4>(all.as_mut_ptr().add(i).cast(), mask, idx, value);
            pos = if pos + 1 == T { 0 } else { pos + 1 };
        }
    }
}

// Spatial references only point backwards. Finish a balanced batch of
// temporal predictions first, then resolve copies and mixtures in order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma,popcnt")]
unsafe fn spatial_batch(
    f: Layout,
    mut src: &[u8],
    n: usize,
    all: &mut Vec<i32>,
    out: &mut Vec<u8>,
) -> Checked<()> {
    let mut state = startup(&mut src)?;
    all.resize(f.ch * n, 0);
    let batch = if f.ch <= 8 { f.ch } else { f.ch.div_ceil(2) };
    for first in (0..f.ch).step_by(batch) {
        let count = batch.min(f.ch - first);
        let mut shifts = [0i32; 8];
        let mut weights = [[0i32; 8]; 16];
        let mut fine = [[0i32; 8]; 3];
        let mut starts = [[0i32; 8]; 16];
        let mut copies = [255u8; 8];
        let mut mixes = [[0i16; 16]; 8];
        let lanes = &mut all[first * n..(first + count) * n];
        // SAFETY: u32 and i32 have identical layouts and allow all bit patterns.
        let errors = unsafe {
            std::slice::from_raw_parts_mut(lanes.as_mut_ptr().cast::<u32>(), lanes.len())
        };
        for (ch, z) in errors.chunks_exact_mut(n).enumerate() {
            let mut data = channel(&mut src)?;
            let id = take(&mut data, 1)?[0];
            if id != 255 {
                if id as usize >= first + ch || !data.is_empty() {
                    return Err(INVALID);
                }
                copies[ch] = id;
                // The copy replaces this entire lane after reconstruction.
                z.fill(0);
                continue;
            }
            for a in &mut mixes[ch][..first + ch] {
                *a = i16::from_le_bytes(take(&mut data, 2)?.try_into().unwrap());
            }
            let (q, t, extra) = short::parameters(&mut data)?;
            shifts[ch] = (q - 1) as i32;
            for j in 0..16 {
                weights[j][ch] = t[j];
            }
            for j in 0..3 {
                fine[j][ch] = extra[j];
                starts[j][ch] = int(&mut data)? as i32;
            }
            unpack(&mut data, z, &mut state)?;
        }
        // SAFETY: at most eight complete lanes of n >= 16 samples.
        unsafe { reconstruct(errors, n, weights, fine, starts, shifts, [0; 8]) };
        for ch in 0..count {
            let j = first + ch;
            let (past, later) = all.split_at_mut(j * n);
            let lane = &mut later[..n];
            if copies[ch] == 255 {
                adjust(lane, past, &mixes[ch][..j], false);
            } else {
                let from = copies[ch] as usize * n;
                lane.copy_from_slice(&past[from..from + n]);
            }
        }
    }
    finish(src, state)?;
    out.resize(n * f.stride(), 0);
    if f.ch.is_multiple_of(4) && n.is_multiple_of(4) && is_x86_feature_detected!("ssse3") {
        // SAFETY: both buffers were sized for this packet and spatial_batch
        // requires AVX-512BW and VL. PACK=true writes only the PCM bytes.
        unsafe { exchange::<true>(all.as_mut_ptr(), out.as_mut_ptr(), n, f.ch) };
        return Ok(());
    }
    for (ch, lane) in all.chunks_exact(n).enumerate() {
        merge(out, f.stride(), ch, lane, 0, ch);
    }
    Ok(())
}

// Spatial mixing is downstream of every temporal predictor, so reconstruct
// all six channels first and apply the references only as we interleave them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma")]
unsafe fn surround(mut src: &[u8], n: usize, out: &mut Vec<u8>) -> Checked<()> {
    let mut state = startup(&mut src)?;
    let mut shifts = [0i32; 8];
    let mut weights = [[0i32; 8]; 48];
    let mut fine = [[0i32; 8]; 3];
    let mut signs = [0i32; 8];
    let mut bits = [0u8; 6];
    let mut refs = [0usize; 6];
    let mut starts = [[0i32; 8]; 48];
    thread_local! {static SCRATCH:std::cell::RefCell<Vec<u32>>=const{std::cell::RefCell::new(Vec::new())};}
    SCRATCH.with_borrow_mut(|all| {
        all.resize(n * 6, 0);
        for ch in 0..6 {
            let mut s = channel(&mut src)?;
            let flags = take(&mut s, 1)?[0];
            bits[ch] = flags & 31;
            if bits[ch] > 23 || flags >= 64 {
                return Err(INVALID);
            }
            refs[ch] = take(&mut s, 1)?[0] as usize;
            if refs[ch] > ch {
                return Err(INVALID);
            }
            signs[ch] = if flags >= 32 { -1 } else { 0 };
            let (q, t, extra) = full::parameters(&mut s)?;
            shifts[ch] = (q - 1) as i32;
            for j in 0..48 {
                weights[j][ch] = t[j];
            }
            for j in 0..3 {
                fine[j][ch] = extra[j];
                starts[j][ch] = int(&mut s)? as i32;
            }
            let (prev, buf) = all.split_at_mut(ch * n);
            let z = &mut buf[..n];
            if ch % 2 == 1 {
                let c = take(&mut s, 5)?;
                unpack(&mut s, z, &mut state)?;
                couple(z, &prev[prev.len() - n..], c, true);
            } else {
                unpack(&mut s, z, &mut state)?;
            }
        }
        finish(src, state)?;
        // SAFETY: all six lanes have n >= 48 samples, and the caller
        // selected the required SIMD features.
        unsafe {
            reconstruct(all, n, weights, fine, starts, shifts, signs);
            out.resize(n * 18, 0);
            // u32 and i32 have identical size, alignment and valid bit patterns.
            for (ch, z) in all.chunks(n).enumerate() {
                merge(
                    out,
                    18,
                    ch,
                    std::slice::from_raw_parts(z.as_ptr().cast(), n),
                    bits[ch],
                    refs[ch],
                );
            }
        }
        Ok(())
    })
}
