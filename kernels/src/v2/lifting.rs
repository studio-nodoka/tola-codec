pub const CROSS: usize = 7;

// Fit against first differences so DC and bass energy do not dominate the
// stereo alignment. The quantized filter itself operates on actual samples.
pub fn fit_cross(anchor: &[i32], target: &[i32]) -> [i16; CROSS] {
    let mut mat = cross_covariance(anchor, target);
    let ridge = (mat[CROSS / 2][CROSS / 2] * 0.0001).max(1.0);
    for j in 0..CROSS {
        let (before, rest) = mat.split_at_mut(j);
        for (row, &value) in before.iter_mut().zip(&rest[0]) {
            row[j] = value;
        }
        rest[0][j] += ridge;
    }
    for j in 0..CROSS {
        let diag = mat[j][j];
        let pivot = mat[j];
        for (k, row) in mat.iter_mut().enumerate() {
            if k == j {
                continue;
            }
            let f = row[j] / diag;
            for i in j..=CROSS {
                row[i] -= f * pivot[i];
            }
        }
    }
    std::array::from_fn(|i| {
        ((mat[i][CROSS] / mat[i][i]) * 1024.0)
            .round()
            .clamp(-8191.0, 8191.0) as i16
    })
}

fn cross_covariance(anchor: &[i32], target: &[i32]) -> [[f64; CROSS + 1]; CROSS] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: both instruction sets are available and the loop limits leave a complete eight-sample window.
        return unsafe { covariance_vector(anchor, target) };
    }
    covariance_scalar(anchor, target)
}

fn covariance_scalar(anchor: &[i32], target: &[i32]) -> [[f64; CROSS + 1]; CROSS] {
    let mut mat = [[0.0; CROSS + 1]; CROSS];
    for i in (CROSS..anchor.len().saturating_sub(CROSS)).step_by(4) {
        let x: [f64; CROSS] = std::array::from_fn(|k| {
            f64::from(anchor[i + k - CROSS / 2]) - f64::from(anchor[i + k - CROSS / 2 - 1])
        });
        let y = f64::from(target[i]) - f64::from(target[i - 1]);
        for j in 0..CROSS {
            for k in 0..=j {
                mat[j][k] += x[j] * x[k];
            }
            mat[j][CROSS] += x[j] * y;
        }
    }
    mat
}

pub fn cross_prediction(anchor: &[i32], coeff: &[i16; CROSS]) -> Vec<i32> {
    let mut padded = vec![0; CROSS / 2];
    padded.extend_from_slice(anchor);
    padded.resize(padded.len() + CROSS / 2, 0);
    padded
        .windows(CROSS)
        .map(|x| {
            let sum: i64 = (0..CROSS)
                .map(|j| i64::from(x[j]) * i64::from(coeff[j]))
                .sum();
            (sum >> 10).clamp(-16_777_216, 16_777_215) as i32
        })
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn covariance_vector(anchor: &[i32], target: &[i32]) -> [[f64; 8]; 7] {
    use std::arch::x86_64::*;
    let mut rows = [_mm512_setzero_pd(); CROSS];
    // Each lane visits the observations in exactly the scalar accumulation order.
    // Seven predictors and the target fit in one register. The solver later
    // fills the upper triangle from the lower triangle.
    for i in (CROSS..anchor.len().saturating_sub(CROSS)).step_by(4) {
        let observations = |current: usize| {
            // SAFETY: i starts at seven and ends seven samples before the end.
            // The previous eight-sample window also stays in bounds.
            let taps =
                unsafe { _mm256_loadu_si256(anchor.as_ptr().add(current - CROSS / 2).cast()) };
            _mm512_cvtepi32_pd(_mm256_insert_epi32::<7>(taps, target[current]))
        };
        let x = _mm512_sub_pd(observations(i), observations(i - 1));
        for (j, row) in rows.iter_mut().enumerate() {
            let tap = _mm512_permutexvar_pd(_mm512_set1_epi64(j as i64), x);
            *row = _mm512_add_pd(*row, _mm512_mul_pd(tap, x));
        }
    }
    let mut out = [[0.; 8]; 7];
    for (dst, row) in out.iter_mut().zip(rows) {
        unsafe { _mm512_storeu_pd(dst.as_mut_ptr(), row) }
    }
    out
}
