use crate::Result;
use crate::bits::{Reader, Writer};

pub(crate) const GROUP: usize = 128;
pub(crate) const ZERO: u32 = 255;

pub fn write(out: &mut Writer, residuals: &[u32], tail: bool) {
    for group in residuals.chunks(GROUP) {
        let sum = group.iter().map(|&x| u64::from(x)).sum::<u64>();
        if sum == 0 {
            out.put(ZERO, 8);
            continue;
        }
        let center = (sum / group.len() as u64).max(1).ilog2();
        let mut best_bits = u64::MAX;
        let mut mode = 0;
        for k in center.saturating_sub(1)..=(center + 1).min(29) {
            let bits = u64::from(1 + k) * group.len() as u64
                + group.iter().map(|&x| u64::from(x >> k)).sum::<u64>();
            if bits < best_bits {
                best_bits = bits;
                mode = k;
            }
        }
        if tail {
            for k in center.saturating_sub(2)..=center.min(29) {
                let threshold = 1 << k;
                for delta in 1..=2 {
                    let extra = group
                        .iter()
                        .map(|&x| {
                            if x < threshold {
                                0
                            } else {
                                u64::from(1 + delta + ((x - threshold) >> (k + delta)))
                            }
                        })
                        .sum::<u64>();
                    let bits = u64::from(1 + k) * group.len() as u64 + extra;
                    if bits < best_bits {
                        best_bits = bits;
                        mode = (delta << 5) | k;
                    }
                }
            }
        }
        out.put(mode, 8);
        let k = mode & 31;
        let delta = mode >> 5;
        if delta == 0 {
            for &x in group {
                out.rice(x, k);
            }
        } else {
            let threshold = 1 << k;
            for &x in group {
                if x < threshold {
                    out.put((x << 1) | 1, k + 1);
                } else {
                    out.put(0, 1);
                    out.rice(x - threshold, k + delta);
                }
            }
        }
    }
}

pub fn read(input: &mut Reader, residuals: &mut [u32]) -> Result<()> {
    for group in residuals.chunks_mut(GROUP) {
        let mode = input.get(8)?;
        if mode == ZERO {
            group.fill(0);
            continue;
        }
        let k = mode & 31;
        let delta = mode >> 5;
        if k > 29 || delta > 2 {
            return Err("unknown residual code");
        }
        if delta == 0 {
            for x in group {
                *x = input.rice(k)?;
            }
        } else {
            let threshold = 1 << k;
            for x in group {
                *x = if input.get(1)? == 1 {
                    input.get(k)?
                } else {
                    input
                        .rice(k + delta)?
                        .checked_add(threshold)
                        .ok_or("residual overflow")?
                };
            }
        }
    }
    Ok(())
}
