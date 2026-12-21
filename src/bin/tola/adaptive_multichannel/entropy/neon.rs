use super::*;
use std::arch::aarch64::*;

type Half = [uint32x4_t; 2];

// Combine two groups of four comparison results into one shuffle index.
// SAFETY: these helpers are inlined only into NEON entry points.
#[inline(always)]
unsafe fn mask(active: Half) -> u8 {
    unsafe {
        let flags = vmovn_high_u32(vmovn_u32(active[0]), active[1]);
        let bits = vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        vaddvq_u16(vandq_u16(flags, bits)) as u8
    }
}

#[inline(always)]
unsafe fn spill(x: Half, active: Half, dst: &mut Vec<u8>) -> Half {
    unsafe {
        let m = mask(active);
        if m == 0 {
            return x;
        }
        let s = &SHUFFLE[m as usize];
        let low = vmovn_high_u32(vmovn_u32(x[0]), x[1]);
        let packed = vqtbl1q_u8(vreinterpretq_u8_u16(low), vld1q_u8(s.pack.as_ptr()));
        // Initialize a full vector, committing only the selected low words.
        dst.reserve(16);
        vst1q_u8(dst.spare_capacity_mut().as_mut_ptr().cast(), packed);
        dst.set_len(dst.len() + s.bytes);
        std::array::from_fn(|j| vbslq_u32(active[j], vshrq_n_u32::<16>(x[j]), x[j]))
    }
}

// Pair each symbol's two adjacent words in one lookup. Deinterleave the
// local pairs into parameters and integer reciprocals for four updates.
#[inline(always)]
unsafe fn update(x: Half, idx: Half, table: &[[u32; 2]; 32], dst: &mut Vec<u8>) -> Half {
    unsafe {
        let pairs = idx.map(|v| {
            let mut ids = [0u32; 4];
            vst1q_u32(ids.as_mut_ptr(), v);
            let data = ids.map(|i| table[i as usize]);
            vld2q_u32(data.as_ptr().cast())
        });
        let width = pairs.map(|p| vshrq_n_u32::<20>(p.0));
        let active = std::array::from_fn(|j| vcgeq_u32(vshrq_n_u32::<20>(x[j]), width[j]));
        let x = spill(x, active, dst);
        std::array::from_fn(|j| {
            let p = pairs[j].0;
            let inv = pairs[j].1;
            let start = vandq_u32(vshrq_n_u32::<8>(p), vdupq_n_u32(4095));
            let a = vaddq_u32(x[j], vandq_u32(p, vdupq_n_u32(1)));
            let low = vmull_u32(vget_low_u32(a), vget_low_u32(inv));
            let high = vmull_high_u32(a, inv);
            let product = vshrn_high_n_u64::<32>(vshrn_n_u64::<32>(low), high);
            let shift = vandq_u32(vshrq_n_u32::<1>(p), vdupq_n_u32(15));
            let q = vshlq_u32(product, vnegq_s32(vreinterpretq_s32_u32(shift)));
            vmlaq_u32(
                vaddq_u32(x[j], start),
                q,
                vsubq_u32(vdupq_n_u32(4096), width[j]),
            )
        })
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn encode(
    block: &[u32; 128],
    carry: &mut [i32; 16],
    k: u32,
    id: usize,
    dst: &mut Vec<u8>,
) {
    let table = &PARAMS[id];
    let scale = vdupq_n_s32(k as i32);
    let low = vdupq_n_u32((1 << k) - 1);
    let last = vdupq_n_u32(31);
    let edge = vdupq_n_u32((1u64 << (32 - k)) as u32);
    // SAFETY: all loads and stores operate on two complete eight-lane
    // halves. Each lookup in update loads four pairs of u32s.
    unsafe {
        let mut states: [Half; 2] = std::array::from_fn(|j| {
            std::array::from_fn(|b| vld1q_u32(carry.as_ptr().add(8 * j + 4 * b).cast()))
        });
        for line in block.as_chunks::<16>().0 {
            let values: [Half; 2] = std::array::from_fn(|j| {
                std::array::from_fn(|b| vld1q_u32(line.as_ptr().add(8 * j + 4 * b)))
            });
            let idx = values.map(|h| h.map(|v| vminq_u32(vshlq_u32(v, vnegq_s32(scale)), last)));
            let over = idx.map(|h| mask(h.map(|v| vceqq_u32(v, last))));
            escapes(line, u16::from_le_bytes(over), dst);
            if k != 0 {
                for j in 0..2 {
                    let active = states[j].map(|v| vcgeq_u32(v, edge));
                    let x = spill(states[j], active, dst);
                    states[j] = std::array::from_fn(|b| {
                        vorrq_u32(vshlq_u32(x[b], scale), vandq_u32(values[j][b], low))
                    });
                }
            }
            for j in 0..2 {
                states[j] = update(states[j], idx[j], table, dst);
            }
        }
        for (i, &v) in states.as_flattened().iter().enumerate() {
            vst1q_u32(carry.as_mut_ptr().add(4 * i).cast(), v);
        }
    }
}

#[inline(always)]
unsafe fn refill(x: Half, src: &mut &[u8]) -> Checked<Half> {
    unsafe {
        let active = x.map(|v| vcltq_u32(v, vdupq_n_u32(65536)));
        let m = mask(active);
        if m == 0 {
            return Ok(x);
        }
        let s = &SHUFFLE[m as usize];
        let bytes = digits(src, s.bytes)?;
        let v = vreinterpretq_u16_u8(vqtbl1q_u8(
            vld1q_u8(bytes.as_ptr()),
            vld1q_u8(s.expand.as_ptr()),
        ));
        let words = [vmovl_u16(vget_low_u16(v)), vmovl_high_u16(v)];
        Ok(std::array::from_fn(|j| {
            vorrq_u32(
                vbslq_u32(active[j], vshlq_n_u32::<16>(x[j]), x[j]),
                words[j],
            )
        }))
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn decode(
    block: &mut [u32; 128],
    carry: &mut [i32; 16],
    k: u32,
    id: usize,
    src: &mut &[u8],
) -> Checked<()> {
    let table = &REV[id];
    let scale = vdupq_n_s32(k as i32);
    let low = vdupq_n_u32((1 << k) - 1);
    let last = vdupq_n_u32(31);
    // SAFETY: each row, carry and local lookup covers all accessed
    // vectors. digits checks the cursor before reading any input.
    unsafe {
        let mut states: [Half; 2] = std::array::from_fn(|j| {
            std::array::from_fn(|b| vld1q_u32(carry.as_ptr().add(8 * j + 4 * b).cast()))
        });
        for line in block.as_chunks_mut::<16>().0.iter_mut().rev() {
            let mut over = [0u8; 2];
            for j in (0..2).rev() {
                let entries = states[j].map(|x| {
                    let mut ids = [0u32; 4];
                    vst1q_u32(ids.as_mut_ptr(), x);
                    let p = ids.map(|i| table[(i & 4095) as usize] as u32);
                    vld1q_u32(p.as_ptr())
                });
                let hi = entries.map(|p| vandq_u32(p, last));
                let next = std::array::from_fn(|b| {
                    let rank = vandq_u32(vshrq_n_u32::<5>(entries[b]), vdupq_n_u32(4095));
                    vmlaq_u32(
                        rank,
                        vshrq_n_u32::<12>(states[j][b]),
                        vshrq_n_u32::<17>(entries[b]),
                    )
                });
                states[j] = refill(next, src)?;
                for b in 0..2 {
                    let v = vorrq_u32(vshlq_u32(hi[b], scale), vandq_u32(states[j][b], low));
                    vst1q_u32(line.as_mut_ptr().add(8 * j + 4 * b), v);
                }
                over[j] = mask(hi.map(|v| vceqq_u32(v, last)));
            }
            if k != 0 {
                for j in (0..2).rev() {
                    states[j] = refill(states[j].map(|x| vshlq_u32(x, vnegq_s32(scale))), src)?;
                }
            }
            restore_escapes(line, u16::from_le_bytes(over), src)?;
        }
        for (i, &v) in states.as_flattened().iter().enumerate() {
            vst1q_u32(carry.as_mut_ptr().add(4 * i).cast(), v);
        }
    }
    Ok(())
}
