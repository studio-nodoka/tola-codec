//! Use the already decoded first lane as a second axis of the origin grid.
//! Its columns can see past and future neighbors without a decoding cycle.
use crate::{Result, grid};
#[cfg(tola_file)]
const N: usize = 2048;
#[cfg(tola_file)]
const C: usize = 64;
#[cfg(tola_archive)]
const N: usize = 8192;
#[cfg(tola_archive)]
const C: usize = 16;
#[cfg(tola_live)]
const N: usize = 1536;
#[cfg(tola_live)]
const C: usize = 4;
const H: usize = 4;
const LIMIT: u32 = 1 << 25;
type Plane = [[i32; C]; 2 * H];

fn coordinates(energy: i32, xy: [i32; 2 * H]) -> [i32; 2 * H] {
    let gain = 128.0 / (energy as f32 + 65536.);
    xy.map(|v| (gain * v as f32).round_ties_even().clamp(-256., 256.) as i32)
}

mod scalar {
    use super::*;
    pub(super) fn fit(x: &[i32; N], y: &[i32; N]) -> [i32; 2 * H] {
        let mut a = [0i32; N + 2 * H];
        let mut b = [0i32; N];
        for j in (0..N).step_by(256) {
            let total = |z: &[i32]| {
                z[j..j + 256]
                    .iter()
                    .map(|v| v.unsigned_abs() as u64)
                    .sum::<u64>()
            };
            let scale = 16384. / ((total(y).max(total(x) >> 2) + 256) as f32);
            let sample = |v: i32| (v as f32 * scale).round_ties_even().clamp(-511., 511.) as i32;
            for i in j..j + 256 {
                a[H + i] = sample(x[i]);
                b[i] = sample(y[i]);
            }
        }
        let xx = a.iter().map(|v| v * v).sum();
        let xy = std::array::from_fn(|d| b.iter().zip(&a[d..]).map(|(a, b)| a * b).sum());
        coordinates(xx, xy)
    }
    pub(super) fn apply<const DEC: bool>(x: &[i32; N], y: &mut [i32; N], w: [i32; 2 * H]) {
        for (j, v) in y.iter_mut().enumerate() {
            let mut acc = 64;
            for (d, f) in w.iter().enumerate() {
                if let Some(s) = x.get((j + d).wrapping_sub(H)) {
                    acc += f * (*s).clamp(-32768, 32767);
                }
            }
            *v = if DEC {
                v.wrapping_add(acc >> 7)
            } else {
                v.wrapping_sub(acc >> 7)
            };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx512bw,avx512vnni")]
    pub(super) unsafe fn fit(x: &[i32; N], y: &[i32; N]) -> [i32; 2 * H] {
        let mut a = [0i16; N + 2 * H];
        let mut b = [0i16; N];
        // SAFETY: 256-sample strips and 16/32-sample loads divide N.
        // The two H-wide guards cover every lag. Values are checked on entry.
        // A complete dot has magnitude at most 8192 * 511^2 < 2^31.
        unsafe {
            for j in (0..N).step_by(256) {
                let sum = |z: &[i32; N]| {
                    let mut v = _mm512_setzero_si512();
                    for i in (j..j + 256).step_by(16) {
                        v = _mm512_add_epi32(
                            v,
                            _mm512_abs_epi32(_mm512_loadu_si512(z.as_ptr().add(i).cast())),
                        );
                    }
                    // Per-lane sums of 16 input magnitudes fit in i32.
                    _mm512_reduce_add_epi64(_mm512_add_epi64(
                        _mm512_srli_epi64::<32>(v),
                        _mm512_and_si512(v, _mm512_set1_epi64(0xffffffff)),
                    ))
                };
                let scale = _mm512_set1_ps(16384. / ((sum(y).max(sum(x) >> 2) + 256) as f32));
                let norm = |p: *const i32| {
                    let z = _mm512_cvtepi32_ps(_mm512_loadu_si512(p.cast()));
                    let r = _mm512_cvtps_epi32(_mm512_mul_ps(z, scale));
                    _mm512_cvtepi32_epi16(_mm512_min_epi32(
                        _mm512_set1_epi32(511),
                        _mm512_max_epi32(_mm512_set1_epi32(-511), r),
                    ))
                };
                for i in (j..j + 256).step_by(16) {
                    _mm256_storeu_si256(a.as_mut_ptr().add(i + H).cast(), norm(x.as_ptr().add(i)));
                    _mm256_storeu_si256(b.as_mut_ptr().add(i).cast(), norm(y.as_ptr().add(i)));
                }
            }
            let mut xy = [_mm512_setzero_si512(); 2 * H];
            let mut xx = _mm512_setzero_si512();
            for j in (0..N).step_by(32) {
                let l = _mm512_loadu_si512(a.as_ptr().add(j + H).cast());
                let r = _mm512_loadu_si512(b.as_ptr().add(j).cast());
                xx = _mm512_dpwssd_epi32(xx, l, l);
                for (d, s) in xy.iter_mut().enumerate() {
                    *s = _mm512_dpwssd_epi32(
                        *s,
                        r,
                        _mm512_loadu_si512(a.as_ptr().add(j + d).cast()),
                    );
                }
            }
            coordinates(
                _mm512_reduce_add_epi32(xx),
                xy.map(|v| _mm512_reduce_add_epi32(v)),
            )
        }
    }
    #[target_feature(enable = "avx512bw,avx512vnni")]
    pub(super) unsafe fn apply<const DEC: bool>(x: &[i32; N], y: &mut [i32; N], w: [i32; 2 * H]) {
        let mut raw = [0i16; N + 2 * H];
        // SAFETY: each 32-value step consumes a 32 + 2*H - 1 range of
        // padded input. All output stores are to distinct groups of 16 values.
        unsafe {
            for i in (0..N).step_by(16) {
                let s = _mm512_loadu_si512(x.as_ptr().add(i).cast());
                _mm256_storeu_si256(
                    raw.as_mut_ptr().add(i + H).cast(),
                    _mm512_cvtsepi32_epi16(s),
                );
            }
            let weights = std::array::from_fn::<_, H, _>(|j| {
                _mm512_set1_epi32((w[2 * j] & 65535) | (w[2 * j + 1] << 16))
            });
            let order = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let high = _mm512_add_epi32(order, _mm512_set1_epi32(8));
            for j in (0..N).step_by(32) {
                let mut even = _mm512_set1_epi32(64);
                let mut odd = even;
                for (i, &f) in weights.iter().enumerate() {
                    let p = raw.as_ptr().add(j + 2 * i);
                    even = _mm512_dpwssd_epi32(even, f, _mm512_loadu_si512(p.cast()));
                    odd = _mm512_dpwssd_epi32(odd, f, _mm512_loadu_si512(p.add(1).cast()));
                }
                for (offset, idx) in [(0, order), (16, high)] {
                    let p = y.as_mut_ptr().add(j + offset);
                    let center = _mm512_srai_epi32::<7>(_mm512_permutex2var_epi32(even, idx, odd));
                    let v = _mm512_loadu_si512(p.cast());
                    _mm512_storeu_si512(
                        p.cast(),
                        if DEC {
                            _mm512_add_epi32(v, center)
                        } else {
                            _mm512_sub_epi32(v, center)
                        },
                    );
                }
            }
        }
    }
}

// Use the same dot products in portable builds on CPUs with AVX-512 VNNI.
#[cfg(target_arch = "x86_64")]
fn accelerated() -> bool {
    is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw")
}

fn fit(x: &[i32; N], y: &[i32; N]) -> [i32; 2 * H] {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: the CPU supports both features required by the fixed-size kernel.
        return unsafe { wide::fit(x, y) };
    }
    scalar::fit(x, y)
}

fn apply<const DEC: bool>(x: &[i32; N], y: &mut [i32; N], w: [i32; 2 * H]) {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: the CPU supports both features required by the fixed-size kernel.
        return unsafe { wide::apply::<DEC>(x, y, w) };
    }
    scalar::apply::<DEC>(x, y, w)
}

pub fn encode(x: &[i32], y: &mut [i32], out: &mut Vec<u8>) -> Option<()> {
    if x.len() != N * C
        || y.len() != N * C
        || [x, &*y]
            .iter()
            .any(|a| a.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0) > LIMIT)
    {
        return None;
    }
    let mut plane: Plane = [[0; C]; 2 * H];
    for (i, (a, b)) in x
        .as_chunks::<N>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<N>().0.iter_mut())
        .enumerate()
    {
        let w = fit(a, b);
        apply::<false>(a, b, w);
        for (row, t) in plane.iter_mut().zip(w) {
            row[i] = t;
        }
    }
    let start = out.len();
    out.extend_from_slice(&[0; 2]);
    grid::encode::<{ grid::GRID }>(plane.as_flattened(), out);
    let n = u16::try_from(out.len() - start - 2).ok()?;
    out[start..start + 2].copy_from_slice(&n.to_le_bytes());
    Some(())
}
pub fn decode(src: &[u8], x: &[i32], y: &mut [i32]) -> Result<()> {
    if x.len() != N * C || y.len() != N * C {
        return Err("invalid stereo grid length");
    }
    let mut plane: Plane = [[0; C]; 2 * H];
    grid::decode(src, plane.as_flattened_mut())?;
    if plane
        .as_flattened()
        .iter()
        .any(|t| !(-256..=256).contains(t))
    {
        return Err("invalid stereo grid coordinate");
    }
    for (i, (a, b)) in x
        .as_chunks::<N>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<N>().0.iter_mut())
        .enumerate()
    {
        apply::<true>(a, b, std::array::from_fn(|j| plane[j][i]));
    }
    Ok(())
}

#[cfg(tola_file)]
pub fn window(src: &[u8], x: &[i32], y: &mut [i32], page: usize) -> Result<()> {
    let mut plane: Plane = [[0; C]; 2 * H];
    grid::decode(src, plane.as_flattened_mut())?;
    if plane
        .as_flattened()
        .iter()
        .any(|t| !(-256..=256).contains(t))
    {
        return Err("invalid stereo grid");
    }
    apply::<true>(
        x.try_into().unwrap(),
        y.try_into().unwrap(),
        std::array::from_fn(|j| plane[j][page]),
    );
    Ok(())
}
