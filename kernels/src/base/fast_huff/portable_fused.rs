use super::{Result, take};
use crate::{base::fold, portable_lows};

#[derive(Default)]
pub(super) struct Parts {
    pub tags: Vec<u8>,
    pub lows: Vec<u8>,
    #[cfg(tola_file)]
    pub boundaries: [([usize; 4], usize); super::PARTS],
    pub bins: [Vec<u8>; 4],
    pub escapes: Vec<u8>,
    pub wide: Vec<u8>,
    pub quiet: Vec<u8>,
}

#[cfg(tola_archive)]
pub(super) fn prepare(groups: &[[i32; 128]], parts: &mut Parts) {
    prepare_stereo(groups, &[], parts);
}

#[cfg(tola_file)]
pub(super) fn prepare<'a>(groups: &'a mut [[i32; 128]], parts: &mut Parts) -> &'a [u8] {
    prepare_stereo(groups, &[], parts);
    let dst = crate::v2::tracking::ingest::lane_bytes(groups.as_flattened_mut());
    let low = &mut dst[..parts.lows.len()];
    low.copy_from_slice(&parts.lows);
    low
}

pub(super) fn prepare_stereo(groups: &[[i32; 128]], right: &[[i32; 128]], parts: &mut Parts) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check covers the complete packet.
        return unsafe { prepare_avx2(groups, right, parts) };
    }
    prepare_inner(groups, right, parts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prepare_avx2(groups: &[[i32; 128]], right: &[[i32; 128]], parts: &mut Parts) {
    prepare_inner(groups, right, parts)
}

#[inline(always)]
fn prepare_inner(groups: &[[i32; 128]], right: &[[i32; 128]], parts: &mut Parts) {
    parts.tags.clear();
    parts.lows.clear();
    parts.escapes.clear();
    parts.wide.clear();
    for bin in &mut parts.bins {
        bin.clear();
    }
    let mut sparse = crate::bits::Writer::default();
    sparse.bytes = std::mem::take(&mut parts.quiet);
    sparse.bytes.clear();
    let mut last = 0u8;
    #[cfg(tola_archive)]
    let mut movement = 0i8;
    for group in groups.iter().chain(right) {
        #[cfg(tola_file)]
        if groups.len() == super::PACKET / 128
            && !parts.tags.is_empty()
            && parts.tags.len().is_multiple_of(super::CHUNK)
        {
            parts.boundaries[parts.tags.len() / super::CHUNK - 1] =
                (parts.bins.each_ref().map(Vec::len), parts.escapes.len());
        }
        let values = group.map(fold);
        let mean = (values.iter().map(|&z| u64::from(z)).sum::<u64>() / 128) as u32;
        let tag = if mean < 4 {
            if values.iter().all(|&z| z == 0) {
                112
            } else if mean <= 1 {
                113
            } else {
                114
            }
        } else {
            let log = mean.ilog2();
            let ctx = (((u64::from(mean) * 4) >> log) - 4) as u8;
            4 * log.saturating_sub(2).min(27) as u8 + ctx
        };
        #[cfg(tola_archive)]
        let tag = if tag < 112 {
            let chosen = crate::extended_stereo::choose_tag(mean, tag, last, movement);
            movement = chosen as i8 - last as i8;
            chosen
        } else {
            tag
        };
        parts.tags.push(tag.wrapping_sub(last));
        last = tag;
        if tag >= 112 {
            if tag > 112 {
                for z in values {
                    sparse.rice(z, u32::from(tag - 113));
                }
            }
            continue;
        }
        let k = usize::from(tag >> 2);
        portable_lows::pack::<16>(&values, k, &mut parts.lows);
        let context = usize::from(tag & 3);
        write_pairs(
            &values,
            k,
            &mut parts.bins[context],
            &mut parts.escapes,
            &mut parts.wide,
        );
    }
    parts.quiet = sparse.finish();
}

// The high symbol of the earlier sample occupies the upper nibble.
// Mark the top bit of every escape and visit exceptions in wire order.
#[inline(always)]
fn exceptions(bytes: &[u8; 8]) -> u64 {
    let word = u64::from_be_bytes(*bytes);
    let pairs = word & (word << 1);
    pairs & (pairs << 2) & 0x8888_8888_8888_8888
}

#[inline(always)]
fn write_pairs(
    values: &[u32; 128],
    k: usize,
    bin: &mut Vec<u8>,
    escapes: &mut Vec<u8>,
    wide: &mut Vec<u8>,
) {
    let mut pairs = [0u8; 64];
    for (p, x) in pairs.iter_mut().zip(values.as_chunks::<2>().0) {
        let hi = (x[0] >> k).min(15) as u8;
        let lo = (x[1] >> k).min(15) as u8;
        *p = (hi << 4) | lo;
    }
    bin.extend_from_slice(&pairs);
    for (bytes, samples) in pairs
        .as_chunks::<8>()
        .0
        .iter()
        .zip(values.as_chunks::<16>().0)
    {
        let mut mask = exceptions(bytes);
        while mask != 0 {
            let bit = mask.leading_zeros();
            mask ^= (1 << 63) >> bit;
            let q = samples[bit as usize / 4] >> k;
            escapes.push((q - 15).min(255) as u8);
            if q >= 270 {
                wide.extend(q.to_le_bytes());
            }
        }
    }
}

pub(super) fn restore(
    pairs: &[u8],
    low: &[u8],
    k: usize,
    out: &mut [i32; 128],
    escapes: &mut &[u8],
    wide: &mut &[u8],
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check covers the complete group.
        return unsafe { restore_avx2(pairs, low, k, out, escapes, wide) };
    }
    restore_inner(pairs, low, k, out, escapes, wide)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_avx2(
    pairs: &[u8],
    low: &[u8],
    k: usize,
    out: &mut [i32; 128],
    escapes: &mut &[u8],
    wide: &mut &[u8],
) -> Result<()> {
    restore_inner(pairs, low, k, out, escapes, wide)
}

#[inline(always)]
fn restore_inner(
    pairs: &[u8],
    low: &[u8],
    k: usize,
    out: &mut [i32; 128],
    escapes: &mut &[u8],
    wide: &mut &[u8],
) -> Result<()> {
    let mut lows = [0u32; 128];
    portable_lows::unpack::<16>(low, k, &mut lows);
    let mut highs = [0u32; 128];
    let bytes = pairs.first_chunk::<64>().ok_or("short high symbols")?;
    for (&pair, dst) in bytes.iter().zip(highs.as_chunks_mut::<2>().0) {
        *dst = [u32::from(pair >> 4), u32::from(pair & 15)];
    }
    for (group, symbols) in bytes
        .as_chunks::<8>()
        .0
        .iter()
        .zip(highs.as_chunks_mut::<16>().0)
    {
        let mut mask = exceptions(group);
        while mask != 0 {
            let bit = mask.leading_zeros();
            mask ^= (1 << 63) >> bit;
            let extra = take(escapes, 1)?[0];
            let q = if extra == 255 {
                u32::from_le_bytes(take(wide, 4)?.try_into().unwrap())
            } else {
                15 + u32::from(extra)
            };
            if q > (1 << 27) >> k {
                return Err("residual out of range");
            }
            symbols[bit as usize / 4] = q;
        }
    }
    // Four-bit symbols shifted by at most 27 cannot overflow. The wide
    // exceptions were checked before shifting. Validate the complete value.
    let mut peak = 0;
    for i in 0..128 {
        let z = (highs[i] << k) | lows[i];
        peak = peak.max(z);
        out[i] = (z >> 1) as i32 ^ -((z & 1) as i32);
    }
    if peak > 1 << 27 {
        return Err("residual out of range");
    }
    Ok(())
}

#[test]
fn ordinary_and_wide_escapes_keep_sample_order() {
    for k in 0..=27 {
        let values = std::array::from_fn(|i| {
            let high = [0, 1, 14, 15, 16, 269, 270, 487, 15, 270, 270][i % 11];
            ((high << k) + i as u64 % (1 << k)).min(1 << 27) as u32
        });
        let mut pairs = Vec::new();
        let mut extra = Vec::new();
        let mut wide = Vec::new();
        write_pairs(&values, k, &mut pairs, &mut extra, &mut wide);
        let mut lows = Vec::new();
        portable_lows::pack::<16>(&values, k, &mut lows);
        let mut out = [0; 128];
        let mut a = extra.as_slice();
        let mut b = wide.as_slice();
        restore(&pairs, &lows, k, &mut out, &mut a, &mut b).unwrap();
        assert!(a.is_empty() && b.is_empty());
        assert_eq!(out.map(fold), values);
        if !extra.is_empty() {
            assert!(
                restore(
                    &pairs,
                    &lows,
                    k,
                    &mut out,
                    &mut &extra[1..],
                    &mut wide.as_slice()
                )
                .is_err()
            );
        }
        if !wide.is_empty() {
            assert!(
                restore(
                    &pairs,
                    &lows,
                    k,
                    &mut out,
                    &mut extra.as_slice(),
                    &mut &wide[1..]
                )
                .is_err()
            );
        }
    }
    let mut out = [0; 128];
    let mut pairs = [0; 64];
    pairs[0] = 0xf0;
    let overflow = u32::MAX.to_le_bytes();
    assert!(
        restore(
            &pairs,
            &[0; 16],
            1,
            &mut out,
            &mut &[255][..],
            &mut &overflow[..]
        )
        .is_err()
    );
    pairs[0] = 0x10;
    assert!(
        restore(
            &pairs,
            &[255; 432],
            27,
            &mut out,
            &mut &[][..],
            &mut &[][..]
        )
        .is_err()
    );
}
