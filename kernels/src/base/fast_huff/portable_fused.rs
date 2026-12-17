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
        for pair in values.as_chunks::<2>().0 {
            let nibbles = pair.map(|value| {
                let q = value >> k;
                if q >= 15 {
                    parts.escapes.push((q - 15).min(255) as u8);
                    if q >= 270 {
                        parts.wide.extend(q.to_le_bytes());
                    }
                }
                q.min(15) as u8
            });
            parts.bins[usize::from(tag & 3)].push(nibbles[0] << 4 | nibbles[1]);
        }
    }
    parts.quiet = sparse.finish();
}

pub(super) fn restore(
    pairs: &[u8],
    low: &[u8],
    k: usize,
    out: &mut [i32; 128],
    escapes: &mut &[u8],
    wide: &mut &[u8],
) -> Result<()> {
    let mut lows = [0u32; 128];
    portable_lows::unpack::<16>(low, k, &mut lows);
    for (i, dst) in out.iter_mut().enumerate() {
        let pair = pairs[i / 2];
        let mut q = u32::from(if i % 2 == 0 { pair >> 4 } else { pair & 15 });
        if q == 15 {
            let extra = take(escapes, 1)?[0];
            q = if extra == 255 {
                u32::from_le_bytes(take(wide, 4)?.try_into().unwrap())
            } else {
                15 + u32::from(extra)
            };
        }
        if q > (1 << 27) >> k {
            return Err("residual out of range");
        }
        let z = (q << k) | lows[i];
        if z > 1 << 27 {
            return Err("residual out of range");
        }
        *dst = (z >> 1) as i32 ^ -((z & 1) as i32);
    }
    Ok(())
}
