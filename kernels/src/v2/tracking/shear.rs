use crate::Result;

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Plan {
    scale: i16,
    mix: i16,
    swap: bool,
}

impl Plan {
    pub(super) fn coefficients(self) -> (i32, i32) {
        (i32::from(self.scale), i32::from(self.mix))
    }
    pub(super) fn mode(self) -> u8 {
        5 + u8::from(self.swap)
    }
    pub(super) fn write(self, out: &mut Vec<u8>) {
        out.extend(self.scale.to_le_bytes());
        out.extend(self.mix.to_le_bytes());
    }
    pub(super) fn read(p: &mut &[u8], mode: u8) -> Result<Self> {
        let bytes = super::take(p, 4)?;
        let scale = i16::from_le_bytes([bytes[0], bytes[1]]);
        let mix = i16::from_le_bytes([bytes[2], bytes[3]]);
        if scale.unsigned_abs() > 256 || mix.unsigned_abs() > 128 {
            return Err("invalid stereo lifting coefficient");
        }
        Ok(Self {
            scale,
            mix,
            swap: mode == 6,
        })
    }
    #[inline]
    fn lift(value: i32, coefficient: i16) -> i32 {
        ((i64::from(value) * i64::from(coefficient) + 128) >> 8) as i32
    }
    pub(super) fn forward(self, left: i32, right: i32) -> (i32, i32) {
        let (anchor, other) = if self.swap {
            (left, right)
        } else {
            (right, left)
        };
        let side = other - Self::lift(anchor, self.scale);
        (anchor + Self::lift(side, self.mix), side)
    }
    pub(super) fn inverse(self, mid: i32, side: i32) -> (i32, i32) {
        let anchor = mid - Self::lift(side, self.mix);
        let other = side + Self::lift(anchor, self.scale);
        if self.swap {
            (anchor, other)
        } else {
            (other, anchor)
        }
    }
}

// Fit on second differences, which approximate the innovations that enter the
// codec. Candidate order and the two transmitted coefficients determine ties.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_narrow(block: &[(i32, i32)], plan: Plan) -> [u64; 2] {
    use std::arch::x86_64::*;
    let mut aa = _mm256_setzero_si256();
    let mut bb = aa;
    let c = _mm256_set1_epi32(i32::from(plan.scale));
    let m = _mm256_set1_epi32(i32::from(plan.mix));
    let round = _mm256_set1_epi32(128);
    let (chunks, tail) = block.as_chunks::<8>();
    for chunk in chunks {
        // Rust tuples do not guarantee a field order. Load the two components explicitly.
        let left = _mm256_setr_epi32(
            chunk[0].0, chunk[1].0, chunk[2].0, chunk[3].0, chunk[4].0, chunk[5].0, chunk[6].0,
            chunk[7].0,
        );
        let right = _mm256_setr_epi32(
            chunk[0].1, chunk[1].1, chunk[2].1, chunk[3].1, chunk[4].1, chunk[5].1, chunk[6].1,
            chunk[7].1,
        );
        let (x, y) = if plan.swap {
            (left, right)
        } else {
            (right, left)
        };
        let d = _mm256_sub_epi32(
            y,
            _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_mullo_epi32(x, c), round)),
        );
        let z = _mm256_add_epi32(
            x,
            _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_mullo_epi32(d, m), round)),
        );
        aa = _mm256_add_epi32(aa, _mm256_abs_epi32(z));
        bb = _mm256_add_epi32(bb, _mm256_abs_epi32(d));
    }
    let reduce = |s: __m256i| {
        let mut a = [0i32; 8];
        unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), s) }
        a.into_iter().map(|v| v as u64).sum::<u64>()
    };
    let mut out = [reduce(aa), reduce(bb)];
    for &(l, r) in tail {
        let (z, d) = plan.forward(l, r);
        out[0] += u64::from(z.unsigned_abs());
        out[1] += u64::from(d.unsigned_abs());
    }
    out
}
pub(super) fn fit(left: &[i32], right: &[i32], mode: u8) -> Option<Plan> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check enables AVX2 for this arithmetic loop.
        return unsafe { fit_avx2(left, right, mode) };
    }
    fit_inner(left, right, mode)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fit_avx2(left: &[i32], right: &[i32], mode: u8) -> Option<Plan> {
    fit_inner(left, right, mode)
}
#[inline(always)]
fn fit_inner(left: &[i32], right: &[i32], mode: u8) -> Option<Plan> {
    let mut observations = Vec::with_capacity(left.len().div_ceil(32));
    let (mut left_energy, mut right_energy, mut cross) = (1., 1., 0.);
    let mut peak = 0u32;
    let stride = if left.len() > 4096 { 96 } else { 32 };
    for i in (2..left.len()).step_by(stride) {
        let delta = |lane: &[i32]| lane[i] - 2 * lane[i - 1] + lane[i - 2];
        let (l, r) = (delta(left), delta(right));
        peak = peak.max(l.unsigned_abs()).max(r.unsigned_abs());
        observations.push((l, r));
    }

    for block in observations.chunks(32) {
        let (mut ll, mut rr, mut lr) = (0., 0., 0.);
        for &(l, r) in block {
            let (x, y) = (f64::from(l), f64::from(r));
            ll += x * x;
            rr += y * y;
            lr += x * y;
        }
        let w = 1. / (1. + ll + rr);
        left_energy += w * ll;
        right_energy += w * rr;
        cross += w * lr;
    }
    let _narrow = peak < (1 << 21);
    let cost = |plan: Option<Plan>| {
        let mut total = 0.;
        for block in observations.chunks(32) {
            #[cfg(target_arch = "x86_64")]
            if let Some(plan) = plan
                && _narrow
                && std::arch::is_x86_feature_detected!("avx2")
            {
                let sums = unsafe { sum_narrow(block, plan) };
                let n = block.len() as f64;
                total += n * ((1. + sums[0] as f64 / n).log2() + (1. + sums[1] as f64 / n).log2());
                continue;
            }
            let mut sums = [0u64; 2];
            for &(l, r) in block {
                let (a, b) = if let Some(plan) = plan {
                    plan.forward(l, r)
                } else {
                    match mode {
                        1 => (l, r),
                        2 => (r + ((l - r) >> 1), l - r),
                        3 => (l, l - r),
                        4 => (r, l - r),
                        _ => unreachable!(),
                    }
                };
                sums[0] += u64::from(a.unsigned_abs());
                sums[1] += u64::from(b.unsigned_abs());
            }
            let n = block.len() as f64;
            total += n * ((1. + sums[0] as f64 / n).log2() + (1. + sums[1] as f64 / n).log2());
        }
        total
    };
    // Four coefficient bytes per sixteen sampled frames correspond to two bits
    // in the subsampled score. Retain the original basis on a tie.
    let mut best = cost(None) - 2.;
    let mut winner = None;
    let mut seen = [None; 18];
    let mut n_seen = 0;
    for swap in [false, true] {
        let (a, b) = if swap {
            (left_energy, right_energy)
        } else {
            (right_energy, left_energy)
        };
        let sign = cross.signum();
        for slope in [
            (cross / a).clamp(-1., 1.),
            sign,
            (cross / (a + b - cross.abs()).max(1.)).clamp(-1., 1.),
        ] {
            let scale = (256. * slope).round() as i16;
            let variance = (b + slope * slope * a - 2. * slope * cross).max(1.);
            let decorrelate = ((slope * a - cross) / variance).clamp(-0.5, 0.5);
            for mix in [0., decorrelate, 0.5 * sign] {
                let plan = Plan {
                    scale,
                    mix: (256. * mix).round() as i16,
                    swap,
                };
                if seen[..n_seen].contains(&Some(plan)) {
                    continue;
                }
                seen[n_seen] = Some(plan);
                n_seen += 1;
                let score = cost(Some(plan));
                if score < best {
                    best = score;
                    winner = Some(plan);
                }
            }
        }
    }
    winner
}
