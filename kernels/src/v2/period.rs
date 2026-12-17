// Block-local matching pursuit on LPC innovations. Each selected lag is
// causal, including during restoration; no history crosses a frame boundary.
use super::{fold, unfold};
use crate::Result;

fn offset_score(x: &[i32], lag: usize, stride: usize) -> (f64, f64) {
    let (mut ab, mut aa, mut bb) = (0i64, 0i64, 0i64);
    for i in (lag..x.len()).step_by(stride) {
        let (a, b) = (i64::from(x[i]), i64::from(x[i - lag]));
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    let scale = ab as f64 / (bb as f64 + 1.0);
    (
        scale * ab as f64 / (aa as f64 + 1.0) * (x.len() - lag) as f64 / x.len() as f64,
        scale,
    )
}

pub fn fit(errors: &[u32], scout: bool) -> Option<(u16, i16, Vec<u32>)> {
    if errors.len() < 256 {
        return None;
    }
    let x: Vec<_> = errors.iter().map(|&v| unfold(v)).collect();
    // Limit the leverage of isolated impulses when identifying recurrence.
    let mut proxy = Vec::with_capacity(x.len());
    for part in x.chunks(128) {
        let scale = (part
            .iter()
            .map(|a| u64::from(a.unsigned_abs()))
            .sum::<u64>()
            / part.len() as u64)
            .max(1);
        let reciprocal = (1i64 << 32) / scale as i64;
        proxy.extend(
            part.iter()
                .map(|&v| ((i64::from(v) * reciprocal) >> 25).clamp(-512, 512) as i32),
        );
    }
    let max = (x.len() / 3).min(1024);
    let mut peaks = [(0.0, 0usize); 4];
    let mut corr = vec![0i32; max];
    let mut power = vec![1i32; max];
    let mut energy = 1;
    if scout {
        let step = ((x.len() - max) / 96).max(1);
        for t in (max..x.len()).step_by(step) {
            let a = proxy[t];
            energy += a * a;
            for ((c, p), &b) in corr
                .iter_mut()
                .zip(&mut power)
                .zip(proxy[t - max..t].iter().rev())
            {
                *c += a * b;
                *p += b * b;
            }
        }
    }
    for lag in 1..=max {
        let score = if scout {
            f64::from(corr[lag - 1]).powi(2) / (f64::from(power[lag - 1]) * f64::from(energy))
        } else {
            offset_score(&proxy, lag, 12).0
        };
        if score > peaks[0].0 {
            peaks[0] = (score, lag);
            peaks.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
    }
    let mut best = (0.0, 0, 0.0);
    for (_, lag) in peaks {
        if lag > 0 {
            let (score, gain) = offset_score(&proxy, lag, 1);
            if score > best.0 {
                best = (score, lag, gain);
            }
        }
    }
    let (score, lag, gain) = best;
    if score < 0.009 {
        return None;
    }
    let gain = (gain * 256.0).round().clamp(-384.0, 384.0) as i16;
    let mut coded = errors.to_vec();
    for i in lag..x.len() {
        let pred = (i64::from(gain) * i64::from(x[i - lag])) >> 8;
        coded[i] = fold(i32::try_from(i64::from(x[i]) - pred).ok()?);
    }
    Some((lag as u16, gain, coded))
}

pub fn restore(errors: &mut [u32], lag: usize, gain: i16) -> Result<()> {
    if lag == 0 || lag > 1024 || lag >= errors.len() || gain.unsigned_abs() > 384 {
        return Err("invalid lag filter");
    }
    for i in lag..errors.len() {
        let pred = (i64::from(gain) * i64::from(unfold(errors[i - lag]))) >> 8;
        let value = i32::try_from(i64::from(unfold(errors[i])) + pred)
            .map_err(|_| "lag prediction overflow")?;
        errors[i] = fold(value);
    }
    Ok(())
}
