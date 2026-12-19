use crate::Result;
pub(super) const G: usize = 2048;
fn coefficients(a: &[i32], b: &[i32], stride: usize, cut: f64) -> [i8; 3] {
    if a.len() < 32 {
        return [0; 3];
    }
    let mut m = [[0f64; 4]; 3];
    let mut energy = 1.;
    for i in (1..a.len() - 1).step_by(stride) {
        let x = [a[i - 1] as f64, a[i] as f64, a[i + 1] as f64];
        let y = b[i] as f64;
        for j in 0..3 {
            for k in j..3 {
                m[j][k] += x[j] * x[k];
            }
            m[j][3] += x[j] * y;
        }
        energy += y * y;
    }
    solve(m, energy, cut)
}
fn solve(mut m: [[f64; 4]; 3], energy: f64, cut: f64) -> [i8; 3] {
    let ridge = (m[1][1] * 0.002).max(1.);
    for j in 0..3 {
        m[j][j] += ridge;
        for k in 0..j {
            m[j][k] = m[k][j];
        }
    }
    let covariance = m.map(|r| r[3]);
    for j in 0..3 {
        let row = m[j];
        for k in 0..3 {
            if k != j {
                let f = m[k][j] / row[j];
                for col in j..4 {
                    m[k][col] -= f * row[col];
                }
            }
        }
    }
    let c: [i8; 3] =
        std::array::from_fn(|k| (64. * m[k][3] / m[k][k]).round().clamp(-126., 126.) as i8);
    let gain = (0..3).map(|k| f64::from(c[k]) * covariance[k]).sum::<f64>();
    if gain <= energy * cut * 64. {
        [0; 3]
    } else {
        c
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn fitted(a: &[i32], b: &[i32], period: usize, cut: f64) -> [i8; 3] {
    use std::arch::x86_64::*;
    let mut cov = [_mm512_setzero_ps(); 10];
    for st in (1..a.len().saturating_sub(16)).step_by(period) {
        let cur = unsafe {
            [
                a.as_ptr().add(st - 1),
                a.as_ptr().add(st),
                a.as_ptr().add(st + 1),
                b.as_ptr().add(st),
            ]
            .map(|p| _mm512_cvtepi32_ps(_mm512_loadu_si512(p.cast())))
        };
        for (v, (i, j)) in cov.iter_mut().zip([
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 2),
            (2, 3),
            (3, 3),
        ]) {
            *v = _mm512_fmadd_ps(cur[i], cur[j], *v);
        }
    }
    let [aa, ab, ac, ay, bb, bc, by, cc, cy, yy] = cov.map(|v| _mm512_reduce_add_ps(v) as f64);
    solve(
        [[aa, ab, ac, ay], [0., bb, bc, by], [0., 0., cc, cy]],
        yy + 1.,
        cut,
    )
}
fn process<const INV: bool>(a: &[i32], b: &mut [i32], coeff: [i8; 3]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available.
        return unsafe { process_vector::<INV>(a, b, coeff) };
    }
    process_inner::<INV>(a, b, coeff);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn process_vector<const INV: bool>(a: &[i32], b: &mut [i32], coeff: [i8; 3]) {
    process_inner::<INV>(a, b, coeff);
}

#[inline(always)]
fn process_inner<const INV: bool>(a: &[i32], b: &mut [i32], coeff: [i8; 3]) {
    if a.len() < 3 || coeff == [0; 3] {
        return;
    }
    if a.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) <= 1 << 20 {
        process_bounded::<INV>(a, b, coeff);
    } else {
        let [p, q, r] = coeff.map(i32::from);
        for (i, z) in b[1..a.len() - 1].iter_mut().enumerate() {
            let pred = ((i64::from(a[i]) * i64::from(p)
                + i64::from(a[i + 1]) * i64::from(q)
                + i64::from(a[i + 2]) * i64::from(r)
                + 32)
                >> 6) as i32;
            *z = if INV {
                z.wrapping_add(pred)
            } else {
                z.wrapping_sub(pred)
            };
        }
    }
}
// Three signed byte coefficients and the rounding bias fit in i32 when
// the anchor magnitude is at most 2^20.
#[inline(always)]
pub(super) fn process_bounded<const INV: bool>(a: &[i32], b: &mut [i32], coeff: [i8; 3]) {
    let [p, q, r] = coeff.map(i32::from);
    for (i, z) in b[1..a.len() - 1].iter_mut().enumerate() {
        let pred = (a[i] * p + a[i + 1] * q + a[i + 2] * r + 32) >> 6;
        *z = if INV {
            z.wrapping_add(pred)
        } else {
            z.wrapping_sub(pred)
        };
    }
}
pub(super) fn encode(a: &mut [i32], b: &mut [i32], out: &mut Vec<u8>) {
    // Only occupied groups carry triples. The bitmap is at most eight bytes.
    let start = out.len();
    out.resize(start + a.len().div_ceil(G).div_ceil(8), 0);
    for (i, (x, y)) in a.chunks_mut(G).zip(b.chunks_mut(G)).enumerate() {
        let c = if x.len() >= 32 {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
                // The fitter reads three overlapping 16-sample windows entirely within this group.
                unsafe { fitted(x, y, 16, 0.04) }
            } else {
                coefficients(x, y, 8, 0.04)
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                coefficients(x, y, 8, 0.04)
            }
        } else {
            coefficients(x, y, 8, 0.012)
        };
        if c == [0; 3] {
            continue;
        }
        out[start + i / 8] |= 1 << (i % 8);
        out.extend(c.map(|v| v as u8));
        process::<false>(x, y, c);
    }
}
pub(super) fn read<'a>(p: &mut &'a [u8], count: usize) -> Result<&'a [u8]> {
    let start = *p;
    let groups = count.div_ceil(G);
    let mask = super::take(p, groups.div_ceil(8))?;
    if !groups.is_multiple_of(8) && mask[groups / 8] >> (groups % 8) != 0 {
        return Err("invalid local stereo mask");
    }
    let n: usize = mask.iter().map(|m| m.count_ones() as usize).sum();
    super::take(p, n * 3)?;
    Ok(&start[..mask.len() + n * 3])
}

pub(super) fn restore(a: &mut [i32], b: &mut [i32], mut bytes: &[u8]) -> Result<()> {
    let mask = super::take(&mut bytes, a.len().div_ceil(G).div_ceil(8))?;
    for (i, (x, y)) in a.chunks_mut(G).zip(b.chunks_mut(G)).enumerate() {
        if mask[i / 8] & (1 << (i % 8)) != 0 {
            let taps = super::take(&mut bytes, 3)?;
            process::<true>(x, y, taps.first_chunk::<3>().unwrap().map(|v| v as i8));
        }
    }
    Ok(())
}

#[cfg(tola_file)]
pub(super) fn window(
    a: &mut [i32],
    b: &mut [i32],
    mut bytes: &[u8],
    start: usize,
    count: usize,
) -> Result<()> {
    let mask = super::take(&mut bytes, count.div_ceil(G).div_ceil(8))?;
    for i in 0..(start + a.len()).div_ceil(G) {
        if mask[i / 8] & (1 << (i % 8)) != 0 {
            let taps = super::take(&mut bytes, 3)?;
            if i * G >= start {
                let j = i * G - start;
                let end = (j + G).min(a.len());
                process::<true>(
                    &mut a[j..end],
                    &mut b[j..end],
                    taps.first_chunk::<3>().unwrap().map(|v| v as i8),
                );
            }
        }
    }
    Ok(())
}
