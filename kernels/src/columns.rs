//! Split prediction errors into independent columns so several samples can be reconstructed together.
use crate::{Result, grid};
// Each independent run has its own short filter.
#[cfg(tola_file)]
const UNIT: usize = 8192;
#[cfg(tola_file)]
const N: usize = UNIT;
#[cfg(tola_archive)]
const N: usize = 8192;
#[cfg(tola_live)]
const N: usize = 6144;
#[cfg(tola_live)]
const UNIT: usize = 768;
const CAP: i32 = 511;
const K: usize = 32;
const Q: u32 = 5;
#[cfg(not(tola_live))]
const COLUMNS: usize = 16;
const LIMIT: u32 = 1 << 20;
#[cfg(not(tola_live))]
type Plane = [[i32; COLUMNS]; K];

#[cfg(not(tola_live))]
pub fn eligible(n: usize) -> bool {
    n != 0 && n.is_multiple_of(N * COLUMNS)
}
#[cfg(tola_live)]
type Plane = [i32; K];

#[cfg(tola_live)]
pub fn eligible(n: usize) -> bool {
    n == N
}

// Solve the displacement equations, storing only quantized coordinates.
fn solve(r: [i32; K + 1]) -> [i32; K] {
    let r = r.map(|v| v as f32);
    let mut energy = r[0] * 1.003 + 1.;
    let mut w = [0f32; K];
    for i in 0..K {
        let mut err = r[i + 1];
        for j in 0..i {
            err -= w[j] * r[i - j];
        }
        let next = err / energy;
        let old = w;
        for j in 0..i {
            w[j] -= next * old[i - 1 - j];
        }
        w[i] = next;
        energy *= 1. - next * next;
    }
    w.map(|x| (x * ((1 << Q) as f32)).round_ties_even().clamp(-512., 511.) as i32)
}

#[cfg(tola_file)]
mod scalar {
    use super::*;
    pub(super) fn center(past: &[i32], weights: &[i32; K]) -> i32 {
        let mut sum = 1 << (Q - 1);
        for (&s, &w) in past.iter().rev().zip(weights) {
            sum += s.clamp(-32768, 32767) * w;
        }
        sum >> Q
    }
    pub(super) fn forward(x: &mut [i32; N]) -> [i32; K] {
        let w = {
            let mut z = [0i32; N];
            for (src, dst) in x.chunks_exact(256).zip(z.chunks_exact_mut(256)) {
                let sum: i32 = src.iter().map(|s| s.abs()).sum();
                let gain = (256. * 64.) / ((sum + 256) as f32);
                for (&s, d) in src.iter().zip(dst) {
                    *d = (s as f32 * gain)
                        .round_ties_even()
                        .clamp(-(CAP as f32), CAP as f32) as i32;
                }
            }
            solve(std::array::from_fn(|d| {
                z.iter().zip(&z[d..]).map(|(a, b)| a * b).sum()
            }))
        };
        for i in (0..N).rev() {
            x[i] -= center(&x[i / UNIT * UNIT..i], &w);
        }
        w
    }
    pub(super) fn inverse(x: &mut [i32], plane: &Plane) -> Result<()> {
        for (c, row) in x.chunks_exact_mut(N).enumerate() {
            let w = std::array::from_fn(|i| plane[i][c]);
            for i in 0..N {
                row[i] = row[i].wrapping_add(center(&row[i / UNIT * UNIT..i], &w));
                if row[i].unsigned_abs() > LIMIT {
                    return Err("grid origin out of bounds");
                }
            }
        }
        Ok(())
    }
}
#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx512bw,avx512vnni")]
    pub(super) fn forward(x: &mut [i32; N]) -> [i32; K] {
        // Both histories start with 32 zeroes, so shifted loads stay in
        // bounds even for the first 32 samples. No signed dot product
        // exceeds N*CAP^2 (fit) or 32*512*32768 + 32 (origin).
        let mut norm = [0i16; N + 32];
        let mut raw = [0i16; N + 32];
        let mut sums = [_mm512_setzero_si512(); K + 1];
        // SAFETY: checked AVX-512BW and VNNI. The arrays contain full 256-sample
        // groups and every access below ends at or before their last item.
        unsafe {
            let w = {
                for g in (0..N).step_by(256) {
                    let mut abs = _mm512_setzero_si512();
                    for j in (g..g + 256).step_by(16) {
                        let v = _mm512_loadu_si512(x.as_ptr().add(j).cast());
                        abs = _mm512_add_epi32(abs, _mm512_abs_epi32(v));
                        _mm256_storeu_si256(
                            raw.as_mut_ptr().add(32 + j).cast(),
                            _mm512_cvtsepi32_epi16(v),
                        );
                    }
                    let scale = _mm512_set1_ps(
                        (256. * 64.) / ((_mm512_reduce_add_epi32(abs) + 256) as f32),
                    );
                    for j in (g..g + 256).step_by(16) {
                        let v = _mm512_loadu_si512(x.as_ptr().add(j).cast());
                        let z = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_cvtepi32_ps(v)));
                        let z = _mm512_min_epi32(
                            _mm512_set1_epi32(CAP),
                            _mm512_max_epi32(z, _mm512_set1_epi32(-CAP)),
                        );
                        _mm256_storeu_si256(
                            norm.as_mut_ptr().add(32 + j).cast(),
                            _mm512_cvtepi32_epi16(z),
                        );
                    }
                }
                // Eight successive word delays share the same two
                // 16-byte sublanes. Slide between them in registers.
                for base in (0..K).step_by(8) {
                    let mut part = [_mm512_setzero_si512(); 8];
                    for j in (32..N + 32).step_by(32) {
                        let p = norm.as_ptr().add(j);
                        let x = _mm512_loadu_si512(p.cast());
                        let near = _mm512_loadu_si512(p.sub(base).cast());
                        let far = _mm512_loadu_si512(p.sub(base + 8).cast());
                        part[0] = _mm512_dpwssd_epi32(part[0], x, near);
                        macro_rules! lag {
                            ($($i:literal),*) => {$(
                                let y = _mm512_alignr_epi8::<{16 - 2 * $i}>(near, far);
                                part[$i] = _mm512_dpwssd_epi32(part[$i], x, y);
                            )*};
                        }
                        lag!(1, 2, 3, 4, 5, 6, 7);
                        if base == K - 8 {
                            sums[K] = _mm512_dpwssd_epi32(sums[K], x, far);
                        }
                    }
                    sums[base..base + 8].copy_from_slice(&part);
                }
                solve(sums.map(|v| _mm512_reduce_add_epi32(v)))
            };
            let factors = std::array::from_fn::<_, { K / 2 }, _>(|i| {
                _mm512_set1_epi32((w[2 * i] << 16) | (w[2 * i + 1] & 65535))
            });
            let order = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let high = _mm512_add_epi32(order, _mm512_set1_epi32(8));
            for j in (0..N).step_by(32) {
                // All previous outputs have consumed these words. Reset only
                // the input delay line while retaining the shared coefficients.
                if j % UNIT == 0 {
                    raw[j..j + 32].fill(0);
                }
                // Four independent sums replace a chain of sixteen products.
                // Add the rounding term just once to each output.
                let mut a = [_mm512_setzero_si512(); 4];
                a[0] = _mm512_set1_epi32(1 << (Q - 1));
                let mut b = a;
                for (i, &f) in factors.iter().enumerate() {
                    let p = raw.as_ptr().add(j + 30 - 2 * i);
                    a[i % 4] = _mm512_dpwssd_epi32(a[i % 4], f, _mm512_loadu_si512(p.cast()));
                    b[i % 4] =
                        _mm512_dpwssd_epi32(b[i % 4], f, _mm512_loadu_si512(p.add(1).cast()));
                }
                let merge = |[a, b, c, d]: [__m512i; 4]| {
                    _mm512_add_epi32(_mm512_add_epi32(a, c), _mm512_add_epi32(b, d))
                };
                let (even, odd) = (merge(a), merge(b));
                for (offset, idx) in [(0, order), (16, high)] {
                    let p = x.as_mut_ptr().add(j + offset);
                    let center = _mm512_srai_epi32::<Q>(_mm512_permutex2var_epi32(even, idx, odd));
                    _mm512_storeu_si512(
                        p.cast(),
                        _mm512_sub_epi32(_mm512_loadu_si512(p.cast()), center),
                    );
                }
            }
            w
        }
    }
    // Convert between time-major and column-major inside a single cache tile.
    #[inline]
    #[target_feature(enable = "avx512bw,avx512vnni")]
    pub(super) fn transpose(mut x: [__m512i; 16]) -> [__m512i; 16] {
        for i in (0..16).step_by(2) {
            let (a, b) = (x[i], x[i + 1]);
            x[i] = _mm512_unpacklo_epi32(a, b);
            x[i + 1] = _mm512_unpackhi_epi32(a, b);
        }
        for i in (0..16).step_by(4) {
            let [a, b, c, d] = [x[i], x[i + 1], x[i + 2], x[i + 3]];
            x[i] = _mm512_unpacklo_epi64(a, c);
            x[i + 1] = _mm512_unpackhi_epi64(a, c);
            x[i + 2] = _mm512_unpacklo_epi64(b, d);
            x[i + 3] = _mm512_unpackhi_epi64(b, d);
        }
        for step in [4, 8] {
            for i in (0..16).step_by(2 * step) {
                for j in i..i + step {
                    let (a, b) = (x[j], x[j + step]);
                    x[j] = _mm512_shuffle_i32x4::<0x88>(a, b);
                    x[j + step] = _mm512_shuffle_i32x4::<0xdd>(a, b);
                }
            }
        }
        x
    }
    #[target_feature(enable = "avx512bw,avx512vnni")]
    pub(super) fn inverse(x: &mut [i32], plane: &Plane) -> Result<()> {
        assert_eq!(x.len(), N * COLUMNS);
        // SAFETY: each index is lane*N + t with lane < 16 and t < N
        // within one 16-column chunk. All destinations are distinct.
        unsafe {
            let mut peak = _mm512_setzero_si512();
            for (g, rows) in x.chunks_exact_mut(16 * N).enumerate() {
                let weights = std::array::from_fn::<_, { K / 2 }, _>(|i| {
                    let get = |j: usize| _mm512_loadu_si512(plane[j].as_ptr().add(g * 16).cast());
                    _mm512_or_si512(
                        _mm512_slli_epi32::<16>(get(2 * i)),
                        _mm512_and_si512(get(2 * i + 1), _mm512_set1_epi32(65535)),
                    )
                });
                // Mirror the short history so every window is contiguous across
                // a wrap. Only the newest pair changes on each step.
                let mut history = [_mm512_setzero_si512(); 2 * K];
                let mut head = 0;
                let mut newest = _mm512_setzero_si512();
                for t in (0..N).step_by(16) {
                    if t % UNIT == 0 {
                        history.fill(_mm512_setzero_si512());
                        newest = _mm512_setzero_si512();
                        head = 0;
                    }
                    let p = rows.as_mut_ptr().add(t);
                    let mut block = transpose(std::array::from_fn(|i| {
                        _mm512_loadu_si512(p.add(i * N).cast())
                    }));
                    for value in &mut block {
                        // Independent partial sums. Only the newest pair needs
                        // the immediately previous output, so accumulate it last.
                        let mut partial = [_mm512_setzero_si512(); 4];
                        for i in (1..K / 2).rev() {
                            partial[i % 4] = _mm512_dpwssd_epi32(
                                partial[i % 4],
                                weights[i],
                                history[head + 2 * i],
                            );
                        }
                        let total = _mm512_add_epi32(
                            _mm512_add_epi32(partial[0], partial[1]),
                            _mm512_add_epi32(partial[2], partial[3]),
                        );
                        let bias = _mm512_add_epi32(total, _mm512_set1_epi32(1 << (Q - 1)));
                        let dot = _mm512_dpwssd_epi32(bias, weights[0], newest);
                        let s = _mm512_add_epi32(*value, _mm512_srai_epi32::<Q>(dot));
                        *value = s;
                        peak = _mm512_max_epu32(peak, _mm512_abs_epi32(s));
                        let clipped = _mm512_min_epi32(
                            _mm512_set1_epi32(32767),
                            _mm512_max_epi32(s, _mm512_set1_epi32(-32768)),
                        );
                        let pair = _mm512_or_si512(
                            _mm512_slli_epi32::<16>(clipped),
                            _mm512_srli_epi32::<16>(newest),
                        );
                        head = if head == 0 { K - 1 } else { head - 1 };
                        newest = pair;
                        history[head] = pair;
                        history[head + K] = pair;
                    }
                    for (i, v) in transpose(block).into_iter().enumerate() {
                        _mm512_storeu_si512(p.add(i * N).cast(), v);
                    }
                }
            }
            if _mm512_cmpgt_epu32_mask(peak, _mm512_set1_epi32(LIMIT as i32)) != 0 {
                return Err("grid origin out of bounds");
            }
        }
        Ok(())
    }
}
#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
pub(crate) fn vector() -> bool {
    is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw")
}

#[cfg(tola_file)]
fn forward(x: &mut [i32; N]) -> [i32; K] {
    #[cfg(target_arch = "x86_64")]
    if vector() {
        // SAFETY: the CPU supports the full column kernel.
        return unsafe { wide::forward(x) };
    }
    scalar::forward(x)
}

#[cfg(tola_file)]
fn inverse(x: &mut [i32], plane: &Plane) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if vector() {
        // SAFETY: the CPU supports the full column kernel.
        return unsafe { wide::inverse(x, plane) };
    }
    scalar::inverse(x, plane)
}

#[cfg(tola_file)]
pub fn encode(x: &mut [i32], out: &mut Vec<u8>) -> Option<()> {
    if !eligible(x.len()) || x.iter().map(|v| v.unsigned_abs()).max()? > LIMIT {
        return None;
    }
    for cols in x.chunks_exact_mut(COLUMNS * N) {
        let mut plane = [[0; COLUMNS]; K];
        for (c, row) in cols.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            let weights = forward(row);
            for (r, w) in plane.iter_mut().zip(weights) {
                r[c] = w;
            }
        }
        grid::encode::<{ grid::GRID }>(plane.as_flattened(), out);
    }
    Some(())
}

#[cfg(tola_file)]
pub fn decode(data: &[u8], x: &mut [i32]) -> Result<()> {
    if !eligible(x.len()) {
        return Err("invalid origin grid size");
    }
    let mut planes = vec![[[0; COLUMNS]; K]; x.len() / (COLUMNS * N)];
    let values = planes.as_flattened_mut().as_flattened_mut();
    grid::decode(data, values)?;
    if values.iter().any(|v| !(-512..=511).contains(v)) {
        return Err("invalid origin coordinate");
    }
    for (cols, plane) in x.chunks_exact_mut(COLUMNS * N).zip(planes.iter()) {
        inverse(cols, plane)?;
    }
    Ok(())
}

#[cfg(tola_file)]
fn select(data: &[u8], page: usize) -> Result<[i32; K]> {
    if page >= N * COLUMNS / UNIT {
        return Err("invalid grid page");
    }
    let mut plane: Plane = [[0; COLUMNS]; K];
    grid::decode(data, plane.as_flattened_mut())?;
    if plane
        .as_flattened()
        .iter()
        .any(|t| !(-512..=511).contains(t))
    {
        return Err("invalid grid");
    }
    Ok(std::array::from_fn(|j| plane[j][page / (N / UNIT)]))
}

// Move the delay line from past samples to their contributions to future
// predictions. After recovering x and y, slot j receives w[j+1]*x + w[j]*y.
// The sum before shifting fits i32 (32 * 512 * 32768 plus rounding).
#[cfg(tola_file)]
fn accumulate(lanes: [&mut [i32]; 2], weights: [[i32; K]; 2]) -> Result<()> {
    if lanes[0].len() != lanes[1].len() || lanes[0].len() > UNIT || lanes[0].len() % 2 != 0 {
        return Err("invalid grid pair");
    }
    #[cfg(target_arch = "x86_64")]
    if vector() {
        // SAFETY: both lanes have a complete, checked number of pairs.
        return unsafe { accumulate_vector(lanes, weights) };
    }
    for (x, w) in lanes.into_iter().zip(weights) {
        for i in 0..x.len() {
            x[i] = x[i].wrapping_add(scalar::center(&x[..i], &w));
            if x[i].unsigned_abs() > LIMIT {
                return Err("grid overflow");
            }
        }
    }
    Ok(())
}
#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw")]
fn accumulate_vector(lanes: [&mut [i32]; 2], weights: [[i32; K]; 2]) -> Result<()> {
    use std::arch::x86_64::*;
    let [left, right] = lanes;
    // SAFETY: the caller checks AVX-512 VNNI. Each vector has
    // sixteen i32 words. No pointers into a channel escape its current pair.
    unsafe {
        let zero = _mm512_setzero_si512();
        let taps = weights.map(|w| {
            std::array::from_fn::<_, 2, _>(|part| {
                let pairs: [i32; 16] = std::array::from_fn(|j| {
                    let k = part * 16 + j;
                    (w[k] << 16) | (w.get(k + 1).copied().unwrap_or(0) & 65535)
                });
                _mm512_loadu_si512(pairs.as_ptr().cast())
            })
        });
        let mut sums = [[zero; 2]; 2];
        let mut peak = 0;
        for (a, b) in left.chunks_exact_mut(2).zip(right.chunks_exact_mut(2)) {
            for (ch, pair) in [a, b].into_iter().enumerate() {
                let [lo, hi] = sums[ch];
                let front = _mm512_castsi512_si128(lo);
                let x = pair[0].wrapping_add((_mm_cvtsi128_si32(front) + 16) >> Q);
                let u = x.clamp(-32768, 32767);
                let predict = (_mm_extract_epi32::<1>(front) + weights[ch][0] * u + 16) >> Q;
                let y = pair[1].wrapping_add(predict);
                peak = peak.max(x.unsigned_abs()).max(y.unsigned_abs());
                pair[0] = x;
                pair[1] = y;
                let both = _mm512_set1_epi32((u & 65535) | (y.clamp(-32768, 32767) << 16));
                sums[ch] = [
                    _mm512_dpwssd_epi32(_mm512_alignr_epi32::<2>(hi, lo), taps[ch][0], both),
                    _mm512_dpwssd_epi32(_mm512_alignr_epi32::<2>(zero, hi), taps[ch][1], both),
                ];
            }
        }
        if peak > LIMIT {
            return Err("grid overflow");
        }
    }
    Ok(())
}

#[cfg(tola_file)]
pub fn window(data: [&[u8]; 2], lanes: [&mut [i32]; 2], page: usize) -> Result<()> {
    accumulate(lanes, [select(data[0], page)?, select(data[1], page)?])
}

// Run sixteen independent short recurrences in parallel. Reuse the
// same transpose and layout as the preceding origin projection.
#[cfg(tola_file)]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512vnni,avx512bw")]
pub(crate) fn synthesize(
    x: &mut [i32],
    weights: &[[i32; 2]],
    tile: usize,
    run: usize,
    limit: u32,
) -> Result<()> {
    use std::arch::x86_64::*;
    if x.len() != N * 16
        || tile == 0
        || !tile.is_multiple_of(16)
        || !N.is_multiple_of(run)
        || !run.is_multiple_of(tile)
        || weights.len() != x.len() / tile
    {
        return Err("invalid prediction shape");
    }
    // SAFETY: each vector accesses sixteen initialized words in one
    // distinct N-sample column. Invalid samples are detected before
    // returning. SIMD arithmetic wraps and cannot index memory.
    unsafe {
        let mut peak = _mm512_setzero_si512();
        let mut last = peak;
        let mut prev = peak;
        for start in (0..N).step_by(tile) {
            if start % run == 0 {
                last = _mm512_setzero_si512();
                prev = last;
            }
            let [a, b] = [0, 1].map(|k| {
                let v: [i32; 16] = std::array::from_fn(|i| weights[(i * N + start) / tile][k]);
                _mm512_loadu_si512(v.as_ptr().cast())
            });
            for t in (start..start + tile).step_by(16) {
                let p = x.as_mut_ptr().add(t);
                let mut block = wide::transpose(std::array::from_fn(|i| {
                    _mm512_loadu_si512(p.add(i * N).cast())
                }));
                for e in &mut block {
                    let u = _mm512_add_epi32(_mm512_mullo_epi32(b, prev), _mm512_set1_epi32(32));
                    let v = _mm512_add_epi32(_mm512_mullo_epi32(a, last), u);
                    *e = _mm512_add_epi32(*e, _mm512_srai_epi32::<6>(v));
                    peak = _mm512_max_epu32(peak, _mm512_abs_epi32(*e));
                    prev = last;
                    last = *e;
                }
                for (i, row) in wide::transpose(block).into_iter().enumerate() {
                    _mm512_storeu_si512(p.add(i * N).cast(), row);
                }
            }
        }
        if _mm512_cmpgt_epu32_mask(peak, _mm512_set1_epi32(limit as i32)) != 0 {
            return Err("invalid prediction output");
        }
    }
    Ok(())
}

#[cfg(tola_archive)]
#[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw"
    )))]
mod scalar {
    use super::*;
    fn center(past: &[i32], weights: &[i32; K]) -> i32 {
        let mut sum = 1 << (Q - 1);
        for (&s, &w) in past.iter().rev().zip(weights) {
            sum += s.clamp(-32768, 32767) * w;
        }
        sum >> Q
    }
    pub(super) fn forward(x: &mut [i32; N]) -> [i32; K] {
        let w = {
            let mut z = [0i32; N];
            for (src, dst) in x.chunks_exact(256).zip(z.chunks_exact_mut(256)) {
                let sum: i32 = src.iter().map(|s| s.abs()).sum();
                let gain = (256. * 64.) / ((sum + 256) as f32);
                for (&s, d) in src.iter().zip(dst) {
                    *d = (s as f32 * gain)
                        .round_ties_even()
                        .clamp(-(CAP as f32), CAP as f32) as i32;
                }
            }
            solve(std::array::from_fn(|d| {
                z.iter().zip(&z[d..]).map(|(a, b)| a * b).sum()
            }))
        };
        for i in (0..N).rev() {
            x[i] -= center(&x[..i], &w);
        }
        w
    }
    pub(super) fn inverse(x: &mut [i32], plane: &Plane) -> Result<()> {
        for (c, row) in x.chunks_exact_mut(N).enumerate() {
            let w = std::array::from_fn(|i| plane[i][c]);
            for i in 0..N {
                row[i] = row[i].wrapping_add(center(&row[..i], &w));
                if row[i].unsigned_abs() > LIMIT {
                    return Err("grid origin out of bounds");
                }
            }
        }
        Ok(())
    }
}
#[cfg(tola_archive)]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
mod wide {
    use super::*;
    use std::arch::x86_64::*;

    pub(super) fn forward(x: &mut [i32; N]) -> [i32; K] {
        // Both histories start with 32 zeroes, so shifted loads stay in
        // bounds even for the first 32 samples. No signed dot product
        // exceeds N*CAP^2 (fit) or 32*512*32768 + 32 (origin).
        let mut norm = [0i16; N + 32];
        let mut raw = [0i16; N + 32];
        let mut sums = unsafe { [_mm512_setzero_si512(); K + 1] };
        // SAFETY: native build only. The arrays contain full 256-sample
        // groups and every access below ends at or before their last item.
        unsafe {
            let w = {
                for g in (0..N).step_by(256) {
                    let mut abs = _mm512_setzero_si512();
                    for j in (g..g + 256).step_by(16) {
                        let v = _mm512_loadu_si512(x.as_ptr().add(j).cast());
                        abs = _mm512_add_epi32(abs, _mm512_abs_epi32(v));
                        _mm256_storeu_si256(
                            raw.as_mut_ptr().add(32 + j).cast(),
                            _mm512_cvtsepi32_epi16(v),
                        );
                    }
                    let scale = _mm512_set1_ps(
                        (256. * 64.) / ((_mm512_reduce_add_epi32(abs) + 256) as f32),
                    );
                    for j in (g..g + 256).step_by(16) {
                        let v = _mm512_loadu_si512(x.as_ptr().add(j).cast());
                        let z = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_cvtepi32_ps(v)));
                        let z = _mm512_min_epi32(
                            _mm512_set1_epi32(CAP),
                            _mm512_max_epi32(z, _mm512_set1_epi32(-CAP)),
                        );
                        _mm256_storeu_si256(
                            norm.as_mut_ptr().add(32 + j).cast(),
                            _mm512_cvtepi32_epi16(z),
                        );
                    }
                }
                for j in (32..N + 32).step_by(32) {
                    let v = _mm512_loadu_si512(norm.as_ptr().add(j).cast());
                    for (d, s) in sums.iter_mut().enumerate() {
                        let u = _mm512_loadu_si512(norm.as_ptr().add(j - d).cast());
                        *s = _mm512_dpwssd_epi32(*s, v, u);
                    }
                }
                solve(sums.map(|v| _mm512_reduce_add_epi32(v)))
            };
            let factors = std::array::from_fn::<_, { K / 2 }, _>(|i| {
                _mm512_set1_epi32((w[2 * i] << 16) | (w[2 * i + 1] & 65535))
            });
            let order = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let high = _mm512_add_epi32(order, _mm512_set1_epi32(8));
            for j in (0..N).step_by(32) {
                let mut even = _mm512_set1_epi32(1 << (Q - 1));
                let mut odd = even;
                for (i, &f) in factors.iter().enumerate() {
                    let p = raw.as_ptr().add(j + 30 - 2 * i);
                    even = _mm512_dpwssd_epi32(even, f, _mm512_loadu_si512(p.cast()));
                    odd = _mm512_dpwssd_epi32(odd, f, _mm512_loadu_si512(p.add(1).cast()));
                }
                for (offset, idx) in [(0, order), (16, high)] {
                    let p = x.as_mut_ptr().add(j + offset);
                    let center = _mm512_srai_epi32::<Q>(_mm512_permutex2var_epi32(even, idx, odd));
                    _mm512_storeu_si512(
                        p.cast(),
                        _mm512_sub_epi32(_mm512_loadu_si512(p.cast()), center),
                    );
                }
            }
            w
        }
    }
    // Convert between time-major and column-major inside a single cache tile.
    #[inline(always)]
    fn transpose(mut x: [__m512i; 16]) -> [__m512i; 16] {
        // SAFETY: this module requires native AVX-512.
        unsafe {
            for i in (0..16).step_by(2) {
                let (a, b) = (x[i], x[i + 1]);
                x[i] = _mm512_unpacklo_epi32(a, b);
                x[i + 1] = _mm512_unpackhi_epi32(a, b);
            }
            for i in (0..16).step_by(4) {
                let [a, b, c, d] = [x[i], x[i + 1], x[i + 2], x[i + 3]];
                x[i] = _mm512_unpacklo_epi64(a, c);
                x[i + 1] = _mm512_unpackhi_epi64(a, c);
                x[i + 2] = _mm512_unpacklo_epi64(b, d);
                x[i + 3] = _mm512_unpackhi_epi64(b, d);
            }
            for step in [4, 8] {
                for i in (0..16).step_by(2 * step) {
                    for j in i..i + step {
                        let (a, b) = (x[j], x[j + step]);
                        x[j] = _mm512_shuffle_i32x4::<0x88>(a, b);
                        x[j + step] = _mm512_shuffle_i32x4::<0xdd>(a, b);
                    }
                }
            }
        }
        x
    }
    pub(super) fn inverse(x: &mut [i32], plane: &Plane) -> Result<()> {
        assert_eq!(x.len(), N * COLUMNS);
        // SAFETY: each index is lane*N + t with lane < 16 and t < N
        // within one 16-column chunk. All destinations are distinct.
        unsafe {
            let mut peak = _mm512_setzero_si512();
            for (g, rows) in x.chunks_exact_mut(16 * N).enumerate() {
                let weights = std::array::from_fn::<_, { K / 2 }, _>(|i| {
                    let get = |j: usize| _mm512_loadu_si512(plane[j].as_ptr().add(g * 16).cast());
                    _mm512_or_si512(
                        _mm512_slli_epi32::<16>(get(2 * i)),
                        _mm512_and_si512(get(2 * i + 1), _mm512_set1_epi32(65535)),
                    )
                });
                // Mirror the short history so every window is contiguous across
                // a wrap. Only the newest pair changes on each step.
                let mut history = [_mm512_setzero_si512(); 2 * K];
                let mut head = 0;
                for t in (0..N).step_by(16) {
                    let p = rows.as_mut_ptr().add(t);
                    let mut block = transpose(std::array::from_fn(|i| {
                        _mm512_loadu_si512(p.add(i * N).cast())
                    }));
                    for value in &mut block {
                        let mut dot = _mm512_set1_epi32(1 << (Q - 1));
                        // Accumulate oldest first. Only the last term depends on
                        // the preceding output. The integer dot fits in i32.
                        for (i, &w) in weights.iter().enumerate().rev() {
                            dot = _mm512_dpwssd_epi32(dot, w, history[head + 2 * i]);
                        }
                        let s = _mm512_add_epi32(*value, _mm512_srai_epi32::<Q>(dot));
                        *value = s;
                        peak = _mm512_max_epu32(peak, _mm512_abs_epi32(s));
                        let clipped = _mm512_min_epi32(
                            _mm512_set1_epi32(32767),
                            _mm512_max_epi32(s, _mm512_set1_epi32(-32768)),
                        );
                        let pair = _mm512_or_si512(
                            _mm512_slli_epi32::<16>(clipped),
                            _mm512_srli_epi32::<16>(history[head]),
                        );
                        head = if head == 0 { K - 1 } else { head - 1 };
                        history[head] = pair;
                        history[head + K] = pair;
                    }
                    for (i, v) in transpose(block).into_iter().enumerate() {
                        _mm512_storeu_si512(p.add(i * N).cast(), v);
                    }
                }
            }
            if _mm512_cmpgt_epu32_mask(peak, _mm512_set1_epi32(LIMIT as i32)) != 0 {
                return Err("grid origin out of bounds");
            }
        }
        Ok(())
    }
}

#[cfg(tola_live)]
#[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx512vnni",
        target_feature = "avx512bw"
    )))]
mod scalar {
    use super::*;
    fn center(past: &[i32], weights: &[i32; K]) -> i32 {
        let mut sum = 1 << (Q - 1);
        for (&s, &w) in past.iter().rev().zip(weights) {
            sum += s.clamp(-32768, 32767) * w;
        }
        sum >> Q
    }
    pub(super) fn forward(x: &mut [i32; N]) -> [i32; K] {
        let w = {
            let mut z = [0i32; N];
            for (src, dst) in x.chunks_exact(256).zip(z.chunks_exact_mut(256)) {
                let sum: i32 = src.iter().map(|s| s.abs()).sum();
                let gain = (256. * 64.) / ((sum + 256) as f32);
                for (&s, d) in src.iter().zip(dst) {
                    *d = (s as f32 * gain)
                        .round_ties_even()
                        .clamp(-(CAP as f32), CAP as f32) as i32;
                }
            }
            solve(std::array::from_fn(|d| {
                z.iter().zip(&z[d..]).map(|(a, b)| a * b).sum()
            }))
        };
        for i in (0..N).rev() {
            x[i] -= center(&x[i / UNIT * UNIT..i], &w);
        }
        w
    }
    pub(super) fn inverse(lanes: [&mut [i32]; 2], planes: &[Plane; 2]) -> Result<()> {
        for (lane, plane) in lanes.into_iter().zip(planes) {
            let w = plane;
            for row in lane.chunks_exact_mut(UNIT) {
                for i in 0..UNIT {
                    row[i] = row[i].wrapping_add(center(&row[..i], w));
                    if row[i].unsigned_abs() > LIMIT {
                        return Err("grid origin out of bounds");
                    }
                }
            }
        }
        Ok(())
    }
}
#[cfg(tola_live)]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
mod wide {
    use super::*;
    use std::arch::x86_64::*;

    pub(super) fn forward(x: &mut [i32; N]) -> [i32; K] {
        // Both histories start with 32 zeroes, so shifted loads stay in
        // bounds even for the first 32 samples. No signed dot product
        // exceeds N*CAP^2 (fit) or 32*512*32768 + 32 (origin).
        let mut norm = [0i16; N + 32];
        let mut raw = [0i16; N + 32];
        let mut sums = unsafe { [_mm512_setzero_si512(); K + 1] };
        // SAFETY: native build only. The arrays contain full 256-sample
        // groups and every access below ends at or before their last item.
        unsafe {
            let w = {
                for g in (0..N).step_by(256) {
                    let mut abs = _mm512_setzero_si512();
                    for j in (g..g + 256).step_by(16) {
                        let v = _mm512_loadu_si512(x.as_ptr().add(j).cast());
                        abs = _mm512_add_epi32(abs, _mm512_abs_epi32(v));
                        _mm256_storeu_si256(
                            raw.as_mut_ptr().add(32 + j).cast(),
                            _mm512_cvtsepi32_epi16(v),
                        );
                    }
                    let scale = _mm512_set1_ps(
                        (256. * 64.) / ((_mm512_reduce_add_epi32(abs) + 256) as f32),
                    );
                    for j in (g..g + 256).step_by(16) {
                        let v = _mm512_loadu_si512(x.as_ptr().add(j).cast());
                        let z = _mm512_cvtps_epi32(_mm512_mul_ps(scale, _mm512_cvtepi32_ps(v)));
                        let z = _mm512_min_epi32(
                            _mm512_set1_epi32(CAP),
                            _mm512_max_epi32(z, _mm512_set1_epi32(-CAP)),
                        );
                        _mm256_storeu_si256(
                            norm.as_mut_ptr().add(32 + j).cast(),
                            _mm512_cvtepi32_epi16(z),
                        );
                    }
                }
                for j in (32..N + 32).step_by(32) {
                    let v = _mm512_loadu_si512(norm.as_ptr().add(j).cast());
                    for (d, s) in sums.iter_mut().enumerate() {
                        let u = _mm512_loadu_si512(norm.as_ptr().add(j - d).cast());
                        *s = _mm512_dpwssd_epi32(*s, v, u);
                    }
                }
                solve(sums.map(|v| _mm512_reduce_add_epi32(v)))
            };
            let factors = std::array::from_fn::<_, { K / 2 }, _>(|i| {
                _mm512_set1_epi32((w[2 * i] << 16) | (w[2 * i + 1] & 65535))
            });
            let order = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
            let high = _mm512_add_epi32(order, _mm512_set1_epi32(8));
            for j in (0..N).step_by(32) {
                if j % UNIT == 0 {
                    raw[j..j + 32].fill(0);
                }
                let mut even = _mm512_set1_epi32(1 << (Q - 1));
                let mut odd = even;
                for (i, &f) in factors.iter().enumerate() {
                    let p = raw.as_ptr().add(j + 30 - 2 * i);
                    even = _mm512_dpwssd_epi32(even, f, _mm512_loadu_si512(p.cast()));
                    odd = _mm512_dpwssd_epi32(odd, f, _mm512_loadu_si512(p.add(1).cast()));
                }
                for (offset, idx) in [(0, order), (16, high)] {
                    let p = x.as_mut_ptr().add(j + offset);
                    let center = _mm512_srai_epi32::<Q>(_mm512_permutex2var_epi32(even, idx, odd));
                    _mm512_storeu_si512(
                        p.cast(),
                        _mm512_sub_epi32(_mm512_loadu_si512(p.cast()), center),
                    );
                }
            }
            w
        }
    }
    // Convert between time-major and column-major inside a single cache tile.
    #[inline(always)]
    fn transpose(mut x: [__m512i; 16]) -> [__m512i; 16] {
        // SAFETY: this module requires native AVX-512.
        unsafe {
            for i in (0..16).step_by(2) {
                let (a, b) = (x[i], x[i + 1]);
                x[i] = _mm512_unpacklo_epi32(a, b);
                x[i + 1] = _mm512_unpackhi_epi32(a, b);
            }
            for i in (0..16).step_by(4) {
                let [a, b, c, d] = [x[i], x[i + 1], x[i + 2], x[i + 3]];
                x[i] = _mm512_unpacklo_epi64(a, c);
                x[i + 1] = _mm512_unpackhi_epi64(a, c);
                x[i + 2] = _mm512_unpacklo_epi64(b, d);
                x[i + 3] = _mm512_unpackhi_epi64(b, d);
            }
            for step in [4, 8] {
                for i in (0..16).step_by(2 * step) {
                    for j in i..i + step {
                        let (a, b) = (x[j], x[j + step]);
                        x[j] = _mm512_shuffle_i32x4::<0x88>(a, b);
                        x[j + step] = _mm512_shuffle_i32x4::<0xdd>(a, b);
                    }
                }
            }
        }
        x
    }
    pub(super) fn inverse([left, right]: [&mut [i32]; 2], planes: &[Plane; 2]) -> Result<()> {
        assert_eq!(left.len(), N);
        assert_eq!(right.len(), N);
        // Each channel contains eight complete 768-value runs. Low and
        // high halves follow the same times in the two disjoint buffers.
        unsafe {
            let mut peak = _mm512_setzero_si512();
            {
                let rows = [left.as_mut_ptr(), right.as_mut_ptr()];
                let weights = std::array::from_fn::<_, { K / 2 }, _>(|i| {
                    let get =
                        |ch: usize| (planes[ch][2 * i] << 16) | (planes[ch][2 * i + 1] & 65535);
                    _mm512_mask_set1_epi32(_mm512_set1_epi32(get(0)), 0xff00, get(1))
                });
                // Mirror the short history so every window is contiguous across
                // a wrap. Only the newest pair changes on each step.
                let mut history = [_mm512_setzero_si512(); 2 * K];
                let mut head = 0;
                let mut newest = _mm512_setzero_si512();
                for t in (0..UNIT).step_by(16) {
                    let ptr = |i: usize| rows[i / 8].add(i % 8 * UNIT + t);
                    let mut block =
                        transpose(std::array::from_fn(|i| _mm512_loadu_si512(ptr(i).cast())));
                    for value in &mut block {
                        // Independent partial sums. Only the newest pair needs
                        // the immediately previous output, so accumulate it last.
                        let mut partial = [_mm512_setzero_si512(); 4];
                        for i in (1..K / 2).rev() {
                            partial[i % 4] = _mm512_dpwssd_epi32(
                                partial[i % 4],
                                weights[i],
                                history[head + 2 * i],
                            );
                        }
                        let total = _mm512_add_epi32(
                            _mm512_add_epi32(partial[0], partial[1]),
                            _mm512_add_epi32(partial[2], partial[3]),
                        );
                        let bias = _mm512_add_epi32(total, _mm512_set1_epi32(1 << (Q - 1)));
                        let dot = _mm512_dpwssd_epi32(bias, weights[0], newest);
                        let s = _mm512_add_epi32(*value, _mm512_srai_epi32::<Q>(dot));
                        *value = s;
                        peak = _mm512_max_epu32(peak, _mm512_abs_epi32(s));
                        let clipped = _mm512_min_epi32(
                            _mm512_set1_epi32(32767),
                            _mm512_max_epi32(s, _mm512_set1_epi32(-32768)),
                        );
                        let pair = _mm512_or_si512(
                            _mm512_slli_epi32::<16>(clipped),
                            _mm512_srli_epi32::<16>(newest),
                        );
                        head = if head == 0 { K - 1 } else { head - 1 };
                        newest = pair;
                        history[head] = pair;
                        history[head + K] = pair;
                    }
                    for (i, v) in transpose(block).into_iter().enumerate() {
                        _mm512_storeu_si512(ptr(i).cast(), v);
                    }
                }
            }
            if _mm512_cmpgt_epu32_mask(peak, _mm512_set1_epi32(LIMIT as i32)) != 0 {
                return Err("grid origin out of bounds");
            }
        }
        Ok(())
    }
}
#[cfg(not(tola_file))]
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
)))]
use scalar as kernel;
#[cfg(not(tola_file))]
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512vnni",
    target_feature = "avx512bw"
))]
use wide as kernel;

#[cfg(tola_archive)]
pub fn encode(x: &mut [i32], out: &mut Vec<u8>) -> Option<()> {
    if !eligible(x.len()) || x.iter().map(|v| v.unsigned_abs()).max()? > LIMIT {
        return None;
    }
    for cols in x.chunks_exact_mut(COLUMNS * N) {
        let mut plane = [[0; COLUMNS]; K];
        for (c, row) in cols.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            let weights = kernel::forward(row);
            for (r, w) in plane.iter_mut().zip(weights) {
                r[c] = w;
            }
        }
        grid::encode::<{ grid::GRID }>(plane.as_flattened(), out);
    }
    Some(())
}

#[cfg(tola_archive)]
pub fn decode(data: &[u8], x: &mut [i32]) -> Result<()> {
    if !eligible(x.len()) {
        return Err("invalid origin grid size");
    }
    let mut planes = vec![[[0; COLUMNS]; K]; x.len() / (COLUMNS * N)];
    let values = planes.as_flattened_mut().as_flattened_mut();
    grid::decode(data, values)?;
    if values.iter().any(|v| !(-512..=511).contains(v)) {
        return Err("invalid origin coordinate");
    }
    for (cols, plane) in x.chunks_exact_mut(COLUMNS * N).zip(planes.iter()) {
        kernel::inverse(cols, plane)?;
    }
    Ok(())
}

#[cfg(tola_live)]
pub fn encode(x: &mut [i32], out: &mut Vec<u8>) -> Option<()> {
    if !eligible(x.len()) || x.iter().map(|v| v.unsigned_abs()).max()? > LIMIT {
        return None;
    }
    let plane = kernel::forward(x.try_into().ok()?);
    grid::encode::<{ grid::GRID }>(&plane, out);
    Some(())
}

#[cfg(tola_live)]
pub fn decode(data: [&[u8]; 2], x: &mut [i32], y: &mut [i32]) -> Result<()> {
    if !eligible(x.len()) || y.len() != N {
        return Err("invalid origin grid size");
    }
    let mut planes = [[0; K]; 2];
    for (src, plane) in data.into_iter().zip(&mut planes) {
        let values = plane;
        grid::decode(src, values)?;
        if values.iter().any(|v| !(-512..=511).contains(v)) {
            return Err("invalid origin coordinate");
        }
    }
    kernel::inverse([x, y], &planes)
}
