// Far errors are decorrelated in groups. All terms are >=32 samples old,
// so 32 consecutive values are independent in the inverse direction.
use crate::Result;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
const TAPS: usize = 128;
const N: usize = super::fold::RUN;
const PAGES: usize = super::fold::COUNT / N;
const MAX: usize = 192;
const Q: u32 = 5;
type Model = [i32; TAPS];
// Learn a common correction without allowing samples to cross a run boundary.
const SPAN: usize = 2;
const MODELS: usize = PAGES / SPAN;
const FIRST: usize = 32;
// Normalize a 128-frame group into signed bytes. For each lag, dot
// biased history with the signed current signal. The common 128*x
// term is independent of lag, even at the padded left edge.
fn accelerated() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn learn(src: &[i32], sum: &mut [f32; MAX + 1]) {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: detection covers byte conversion and byte dot products.
        return unsafe { learn_vector(src, sum) };
    }
    let mut norm = [0i8; N];
    for (tile, out) in src.chunks_exact(128).zip(norm.chunks_exact_mut(128)) {
        let abs = tile
            .iter()
            .fold(0u32, |a, v| a.wrapping_add(v.unsigned_abs()));
        let scale = 2048. / (128. + abs as f32);
        for (&v, byte) in tile.iter().zip(out) {
            *byte = (scale * v as f32).round_ties_even() as i8;
        }
    }
    for lag in 0..=FIRST + TAPS {
        sum[lag] += norm
            .iter()
            .zip(&norm[lag..])
            .map(|(&a, &b)| i32::from(a) * i32::from(b))
            .sum::<i32>() as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vnni")]
unsafe fn learn_vector(src: &[i32], sum: &mut [f32; MAX + 1]) {
    use std::arch::x86_64::*;
    let mut norm = [128u8; N + MAX];
    // SAFETY: full 128-sample groups. MAX covers every lag including
    // the final eight-way batch. A dot fits 8192 * 255 * 128 in i32.
    unsafe {
        let mut total = _mm512_setzero_si512();
        let bias = _mm512_set1_epi8(-128);
        for (g, tile) in src.chunks_exact(128).enumerate() {
            let x: [_; 8] =
                std::array::from_fn(|j| _mm512_loadu_si512(tile.as_ptr().add(16 * j).cast()));
            let mut abs = _mm512_setzero_si512();
            for v in x {
                abs = _mm512_add_epi32(abs, _mm512_abs_epi32(v));
            }
            let scale = _mm512_set1_ps(2048. / (128. + _mm512_reduce_add_epi32(abs) as u32 as f32));
            for (j, v) in x.into_iter().enumerate() {
                let z = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_cvtepi32_ps(v)));
                let b = _mm512_cvtsepi32_epi8(z);
                let d = _mm_xor_si128(b, _mm_set1_epi8(-128));
                _mm_storeu_si128(norm.as_mut_ptr().add(MAX + 128 * g + 16 * j).cast(), d);
            }
        }
        // Lag zero is the only lag without a shifted input. Fit
        // the other 160 lags in ten passes through the same run.
        let mut energy = _mm512_setzero_si512();
        for j in (MAX..MAX + N).step_by(64) {
            let v = _mm512_loadu_si512(norm.as_ptr().add(j).cast());
            let x = _mm512_xor_si512(v, bias);
            total = _mm512_dpbusd_epi32(total, bias, x);
            energy = _mm512_dpbusd_epi32(energy, v, x);
        }
        sum[0] += _mm512_reduce_add_epi32(_mm512_sub_epi32(energy, total)) as f32;
        for start in (1..=FIRST + TAPS).step_by(16) {
            let mut dots = [_mm512_setzero_si512(); 16];
            for j in (MAX..MAX + N).step_by(64) {
                let p = norm.as_ptr().add(j);
                let x = _mm512_xor_si512(_mm512_loadu_si512(p.cast()), bias);
                // Adjacent 64-byte windows share 63 bytes. Two loads
                // cover every 16-byte sublane and the preceding sublane.
                // MAX covers the oldest byte (start + 16 <= 161).
                let near = _mm512_loadu_si512(p.sub(start).cast());
                let far = _mm512_loadu_si512(p.sub(start + 16).cast());
                dots[0] = _mm512_dpbusd_epi32(dots[0], near, x);
                macro_rules! lag {
                    ($($i:literal),*) => {$(
                        let window = _mm512_alignr_epi8::<{16 - $i}>(near, far);
                        dots[$i] = _mm512_dpbusd_epi32(dots[$i], window, x);
                    )*};
                }
                lag!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            }
            for (i, d) in dots.into_iter().enumerate() {
                sum[start + i] += _mm512_reduce_add_epi32(_mm512_sub_epi32(d, total)) as f32;
            }
        }
    }
}

fn fit_scalar(w: &mut [f32; TAPS], mirror: &[f32; TAPS * 2], mut residual: [f32; TAPS]) {
    for pass in 0..2 {
        for g in 0..TAPS / 4 {
            let k = if pass == 0 { TAPS - 4 - g * 4 } else { g * 4 };
            let f: [f32; 4] = std::array::from_fn(|i| residual[k + i].clamp(-0.75, 0.75));
            for i in 0..4 {
                w[k + i] += f[i];
            }
            for (j, v) in residual.iter_mut().enumerate() {
                let p = TAPS + j - k;
                *v -= f[1].mul_add(mirror[p - 1], f[0] * mirror[p])
                    + f[3].mul_add(mirror[p - 3], f[2] * mirror[p - 2]);
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn fit_vector(w: &mut [f32; TAPS], mirror: &[f32; TAPS * 2], residual: &[f32; TAPS]) {
    // SAFETY: shifts lie in 0..128. The last update reads
    // mirror[240..256] and no load begins before mirror[1].
    unsafe {
        let mut lanes: [__m512; 8] =
            std::array::from_fn(|i| _mm512_loadu_ps(residual.as_ptr().add(i * 16)));
        for pass in 0..2 {
            for g in 0..TAPS / 4 {
                let k = if pass == 0 { TAPS - 4 - g * 4 } else { g * 4 };
                let v = lanes[k / 16];
                let v = _mm512_min_ps(
                    _mm512_set1_ps(0.75),
                    _mm512_max_ps(v, _mm512_set1_ps(-0.75)),
                );
                let f: [_; 4] = std::array::from_fn(|i| {
                    _mm512_permutexvar_ps(_mm512_set1_epi32((k + i) as i32), v)
                });
                for i in 0..4 {
                    w[k + i] += _mm_cvtss_f32(_mm512_castps512_ps128(f[i]));
                }
                for (j, lane) in lanes.iter_mut().enumerate() {
                    let a = mirror.as_ptr().add(TAPS + 16 * j - k);
                    let z = _mm512_mul_ps(f[0], _mm512_loadu_ps(a));
                    let b = _mm512_fmadd_ps(f[1], _mm512_loadu_ps(a.sub(1)), z);
                    let y = _mm512_mul_ps(f[2], _mm512_loadu_ps(a.sub(2)));
                    let c = _mm512_fmadd_ps(f[3], _mm512_loadu_ps(a.sub(3)), y);
                    *lane = _mm512_sub_ps(*lane, _mm512_add_ps(b, c));
                }
            }
        }
    }
}
fn fit(r: [f32; MAX + 1]) -> Model {
    let first = FIRST;
    let scale = 1. / (1. + r[0] * 1.02);
    let mut power = 0.;
    for i in first + 1..=first + TAPS {
        power += r[i] * r[i];
    }
    if r[0] < 4096. || power < r[0] * r[0] * 0.018 {
        return [0; TAPS];
    }
    // Fit adjacent delays together. Each quartet is updated from
    // a single residual snapshot. Nearby terms affect the next
    // pass, so the four products need no serial dependency.
    let mut mirror = [0f32; TAPS * 2];
    mirror[TAPS] = 1.;
    for i in 1..TAPS {
        mirror[TAPS - i] = r[i] * scale;
        mirror[TAPS + i] = r[i] * scale;
    }
    let mut w = [0f32; TAPS];
    let residual: [f32; TAPS] = std::array::from_fn(|i| r[first + 1 + i] * scale);
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: the CPU has AVX-512F and all arrays cover TAPS.
        unsafe { fit_vector(&mut w, &mirror, &residual) };
    } else {
        fit_scalar(&mut w, &mirror, residual);
    }
    #[cfg(not(target_arch = "x86_64"))]
    fit_scalar(&mut w, &mirror, residual);
    let mut power = 0.;
    let mut weights = [0; TAPS];
    for i in 0..TAPS {
        let q = (w[i] * (1 << Q) as f32).round_ties_even().clamp(-16., 16.);
        weights[i] = q as i32;
        power += q * q;
    }
    if power < 12. {
        return [0; TAPS];
    }
    weights
}
fn apply<const DEC: bool>(src: &mut [i32], taps: &Model) {
    apply_batch::<DEC, 1>([src], taps)
}
fn apply_batch<const DEC: bool, const B: usize>(src: [&mut [i32]; B], taps: &Model) {
    let n = src[0].len();
    assert!(n <= N && n % 32 == 0 && src.iter().all(|s| s.len() == n));
    if taps.iter().all(|&x| x == 0) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: callers provide full runs or checked 32-sample prefixes.
        return unsafe { apply_vector::<DEC, B>(src, taps) };
    }
    let mut raw = [0i16; N + MAX];
    for lane in src {
        for (j, value) in lane.iter_mut().enumerate() {
            let end = MAX + j - FIRST;
            let sum = raw[end - TAPS..end]
                .iter()
                .rev()
                .zip(taps)
                .fold(1 << (Q - 1), |acc, (&x, &w)| acc + i32::from(x) * w);
            let orig = *value;
            *value = if DEC {
                orig.wrapping_add(sum >> Q)
            } else {
                orig.wrapping_sub(sum >> Q)
            };
            raw[MAX + j] = (if DEC { *value } else { orig }).clamp(-32768, 32767) as i16;
        }
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw")]
unsafe fn apply_vector<const DEC: bool, const B: usize>(src: [&mut [i32]; B], taps: &Model) {
    let n = src[0].len();
    // Raw history follows the pre-transform innovations in both directions.
    // All sums fit i32 even at the maximum decoded coefficient magnitude.
    let mut raw = [[0i16; N + MAX]; B];
    // SAFETY: validated run or prefix, whole 32-frame tiles. The farthest
    // load starts at MAX-FIRST-TAPS-1 (zero weight at last lag). The nearest ends before the current tile.
    unsafe {
        // Begin each pair at the next useful lag, even if it starts
        // in the other half of a word. Each slot consumes two indices.
        let mut live = [(0usize, 0i32); TAPS / 2];
        let mut mask = 0u128;
        for (k, &v) in taps.iter().enumerate() {
            mask |= u128::from(v != 0) << k;
        }
        let mut used = 0;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            let pair = (taps[i] << 16) | (taps.get(i + 1).copied().unwrap_or(0) & 65535);
            live[used] = (MAX - FIRST - i - 2, pair);
            mask &= !(3u128 << i);
            used += 1;
        }
        // The encoder knows the complete history. Pack once rather than
        // reloading a partially written vector on the following iteration.
        if !DEC {
            for (idx, lane) in src.iter().enumerate() {
                for i in (0..n).step_by(16) {
                    let x = _mm512_loadu_si512(lane.as_ptr().add(i).cast());
                    _mm256_storeu_si256(
                        raw[idx].as_mut_ptr().add(MAX + i).cast(),
                        _mm512_cvtsepi32_epi16(x),
                    );
                }
            }
        }
        let order = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let high = _mm512_add_epi32(order, _mm512_set1_epi32(8));
        for j in (0..n).step_by(32) {
            let mut even = [[_mm512_setzero_si512(); 4]; B];
            let mut odd = even;
            for k in 0..B {
                even[k][0] = _mm512_set1_epi32(1 << (Q - 1));
                odd[k][0] = even[k][0];
            }
            // Pad to four with zero coefficients. An offset of zero
            // also refers to initialized history before the current group.
            for chunk in live[..used.next_multiple_of(4)].as_chunks::<4>().0 {
                for i in 0..4 {
                    let f = _mm512_set1_epi32(chunk[i].1);
                    for k in 0..B {
                        let p = raw[k].as_ptr().add(j + chunk[i].0);
                        even[k][i] =
                            _mm512_dpwssd_epi32(even[k][i], f, _mm512_loadu_si512(p.cast()));
                        odd[k][i] =
                            _mm512_dpwssd_epi32(odd[k][i], f, _mm512_loadu_si512(p.add(1).cast()));
                    }
                }
            }
            let sum = |a: [__m512i; 4]| {
                _mm512_add_epi32(_mm512_add_epi32(a[0], a[2]), _mm512_add_epi32(a[1], a[3]))
            };
            for k in 0..B {
                for (off, idx) in [(0, order), (16, high)] {
                    let p = src[k].as_mut_ptr().add(j + off);
                    let q = _mm512_srai_epi32::<Q>(_mm512_permutex2var_epi32(
                        sum(even[k]),
                        idx,
                        sum(odd[k]),
                    ));
                    let x = _mm512_loadu_si512(p.cast());
                    let y = if DEC {
                        _mm512_add_epi32(x, q)
                    } else {
                        _mm512_sub_epi32(x, q)
                    };
                    if DEC {
                        _mm256_storeu_si256(
                            raw[k].as_mut_ptr().add(MAX + j + off).cast(),
                            _mm512_cvtsepi32_epi16(y),
                        );
                    }
                    _mm512_storeu_si512(p.cast(), y);
                }
            }
        }
    }
}
pub(super) fn encode(data: &mut [i32], out: &mut Vec<u8>) -> Option<()> {
    let offset = out.len();
    out.extend_from_slice(&[0; 2]);
    let mut grid = [[0; TAPS]; MODELS];
    for (region, row) in data.chunks_exact_mut(N * SPAN).zip(&mut grid) {
        let mut sum = [0.; MAX + 1];
        for run in region.chunks_exact(N) {
            learn(run, &mut sum);
        }
        *row = fit(sum);
        let (a, b) = region.split_at_mut(N);
        apply_batch::<false, 2>([a, b], row);
    }
    if grid.as_flattened().iter().any(|&v| v != 0) {
        crate::grid::encode::<{ crate::grid::GRID }>(grid.as_flattened(), out);
    }
    let n = u16::try_from(out.len() - offset - 2).ok()?;
    out[offset..offset + 2].copy_from_slice(&n.to_le_bytes());
    Some(())
}
pub(super) fn restore(data: &mut [i32], src: &[u8], page: usize) -> Result<()> {
    let mut grid = [[0; TAPS]; MODELS];
    if page >= PAGES || data.len() > (PAGES - page) * N || !data.len().is_multiple_of(32) {
        return Err("invalid delayed prediction range");
    }
    if src.is_empty() {
        return Ok(());
    }
    crate::grid::decode(src, grid.as_flattened_mut())?;
    if grid.as_flattened().iter().any(|v| !(-16..=16).contains(v)) {
        return Err("invalid delayed predictor");
    }
    if page == 0 && data.len() == PAGES * N {
        for (region, row) in data.chunks_exact_mut(N * SPAN).zip(&grid) {
            let (a, b) = region.split_at_mut(N);
            apply_batch::<true, 2>([a, b], row);
        }
        return Ok(());
    }
    for (j, x) in data.chunks_mut(N).enumerate() {
        apply::<true>(x, &grid[(page + j) / SPAN]);
    }
    Ok(())
}
