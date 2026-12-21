// Estimate a channel's current shape. All diagonals share the same interior
// products. Shift the endpoints to get each exact finite-window moment.
#[inline(always)]
fn predict(samples: &[i32]) -> [f64; N] {
    let mut taps = [0f64; N];
    if samples.len() < 96 {
        return taps;
    }
    let mut a = [[0.0; N + 1]; N + 1];
    let mut cross = [0f64; N + 1];
    let windows = if samples.len() < 4096 { 1 } else { 3 };
    let n = (samples.len() / windows).min(if N == 48 { 1152 } else { 768 });
    let mut left = [[0f64; N]; 3];
    let mut right = [[0f64; N]; 3];
    let mut memory = [0f64; 1152];
    for region in 0..windows {
        let start = ((2 * region + 1) * samples.len() / windows - n) / 2;
        let data = &samples[start..start + n];
        let data64 = &mut memory[..n];
        for (v, &x) in data64.iter_mut().zip(data) {
            *v = x as f64;
        }
        left[region].copy_from_slice(&data64[..N]);
        right[region].copy_from_slice(&data64[n - N..]);
        moments(data64, &mut cross);
    }
    for d in 0..=N {
        let mut val = cross[N - d];
        for r in 0..=N - d {
            a[r][r + d] = val;
            if r + d < N {
                for i in 0..windows {
                    val += left[i][N - 1 - r] * left[i][N - 1 - r - d]
                        - right[i][N - 1 - r] * right[i][N - 1 - r - d];
                }
            }
        }
    }
    let ridge = a[0][0] * 1e-15 + (n * windows) as f64 * 0.02;
    for i in 1..=N {
        a[i][i] += ridge;
        let inv = 1.0 / a[i][i];
        let (prior, rows) = a.split_at_mut(i + 1);
        let (rhs, pivot) = prior.split_at_mut(i);
        let pivot = &pivot[0];
        for (j, row) in (i + 1..=N).zip(rows) {
            let w = pivot[j] * inv;
            rhs[0][j] -= rhs[0][i] * w;
            for k in j..=N {
                row[k] -= pivot[k] * w;
            }
        }
    }
    let mut t = [0.0; N + 1];
    for i in (1..=N).rev() {
        let mut x = a[0][i];
        for j in i + 1..=N {
            x -= a[i][j] * t[j];
        }
        t[i] = x / a[i][i];
        if !(t[i].abs() < 2000.) {
            return [0.; N];
        }
        taps[N - i] = t[i];
    }
    taps
}

#[inline(always)]
fn dot(t: &[i32; N], data: &[i32], q: u32, extra: [i32; 3]) -> (i32, bool) {
    let x = &data[..N];
    let mut sum = 0i32;
    for i in 0..N {
        sum = sum.wrapping_add(t[i].wrapping_mul(x[i]));
    }
    let mut add = 0i64;
    for i in 0..3 {
        add = add.wrapping_add((extra[i] as i64) * (x[N - 3 + i] as i64));
    }
    sum = sum.wrapping_add((add >> 16) as i32);
    let base = 3i32
        .wrapping_mul(x[N - 1].wrapping_sub(x[N - 2]))
        .wrapping_add(x[N - 3]);
    let correction = sum >> (q - 1);
    (
        base.wrapping_add((correction + 1) >> 1),
        correction & 1 == 0,
    )
}
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn vector_prediction_matches_dot() {
    if !prediction::available() {
        return;
    }
    let mut seed = 123u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32
    };
    let v: Vec<_> = (0..6144).map(|_| next() >> 7).collect();
    let t = std::array::from_fn::<_, N, _>(|_| next() >> 8);
    let extra = [i32::MAX, -65537, i32::MIN];
    for n in [N, N + 15, N + 16, N + 31, N + 32, N + 33, 6144] {
        for q in 3..=18 {
            for signed in [false, true] {
                let mut z = vec![u32::MAX; n];
                // SAFETY: the feature check above covers the current target.
                let end = unsafe { prediction::analyze(&v[..n], &mut z, &t, q, extra, signed) };
                assert!(end >= N && end <= n && n - end < 32);
                assert!(z[..N].iter().chain(&z[end..]).all(|&v| v == u32::MAX));
                for i in N..n {
                    let (pred, flip) = dot(&t, &v[i - N..i], q, extra);
                    let e = v[i].wrapping_sub(pred);
                    let code = fold(if !signed && flip { e.wrapping_neg() } else { e });
                    if i < end {
                        assert_eq!(z[i], code);
                    } else {
                        z[i] = code;
                    }
                }
                let mut decoded = vec![0; n];
                decoded[..N].copy_from_slice(&v[..N]);
                // SAFETY: the same feature check covers the inverse filter.
                let stop = unsafe { restore_vector(&mut decoded, &z, &t, q, extra, signed) };
                assert_eq!(stop, N + (n - N) / 8 * 8);
                assert_eq!(decoded[..stop], v[..stop]);
            }
        }
    }
}

fn warm(x: &[i32], i: usize) -> i32 {
    if i == 0 {
        return 0;
    }
    if i == 1 {
        return x[0];
    }
    if i == 2 {
        return x[1].wrapping_mul(2).wrapping_sub(x[0]);
    }
    3i32.wrapping_mul(x[i - 1].wrapping_sub(x[i - 2]))
        .wrapping_add(x[i - 3])
}
#[inline(always)]
fn peak_error(v: &[i32]) -> u32 {
    let mut d = 0u32;
    // The predictor is fixed after the three warm-up samples. Keeping
    // the differences independent lets the compiler reduce a vector at once.
    for p in v.windows(4) {
        let mid = p[1].wrapping_sub(p[2]);
        let error = p[3].wrapping_sub(p[0]).wrapping_add(mid.wrapping_mul(3));
        d = d.max(error.unsigned_abs());
    }
    d
}

// Store a correction to the third-difference predictor. Feed rounding
// errors through the next three tap quantizations and keep the last
// three fractional corrections at higher precision.
fn weights(v: &[i32], out: &mut Vec<u8>) -> ([i32; N], u32, [i32; 3]) {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: the shared feature check covers the vector kernel.
        return unsafe { vector_weights(v, out) };
    }
    fit_weights(v, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma,popcnt")]
unsafe fn vector_weights(v: &[i32], out: &mut Vec<u8>) -> ([i32; N], u32, [i32; 3]) {
    fit_weights(v, out)
}

#[inline(always)]
fn fit_weights(v: &[i32], out: &mut Vec<u8>) -> ([i32; N], u32, [i32; 3]) {
    let mut t = predict(v);
    t[N - 1] -= 3.;
    t[N - 2] += 3.;
    t[N - 3] -= 1.;
    let peak = t.iter().fold(0.0f64, |s, x| s.max(x.abs()));
    let d = peak_error(v);
    let mut q = (d.leading_zeros().saturating_sub(1)).clamp(3, 18);
    while peak * (1u32 << q) as f64 > 8388000. && q > 3 {
        q -= 1;
    }
    let mut raw = [0i32; N];
    let mut carry = [0.; 3];
    for i in 0..N {
        let x = t[i] * (1u32 << q) as f64 + 3. * (carry[0] - carry[1]) + carry[2];
        raw[i] = x.round() as i32;
        carry = [x - raw[i] as f64, carry[0], carry[1]];
    }
    out.push(q as u8);
    for line in raw.chunks_exact(8) {
        let w = 32 - line.iter().fold(0u32, |m, &v| m | fold(v)).leading_zeros();
        out.push(w as u8);
        let mut state = 0u64;
        let mut bits = 0;
        for &v in line {
            state |= (fold(v) as u64) << bits;
            bits += w;
            if bits >= 32 {
                emit(out, state as u32);
                state >>= 32;
                bits -= 32;
            }
        }
        out.extend_from_slice(&state.to_le_bytes()[..(bits / 8) as usize]);
    }
    let extra = [
        -carry[2],
        3. * carry[2] - carry[1],
        -3. * carry[2] + 3. * carry[1] - carry[0],
    ]
    .map(|x| (x * (-65536.)).round() as i32);
    for x in extra {
        emit(out, x as u32);
    }
    (raw, q, extra)
}
pub(super) fn analyze(v: &[i32], dst: &mut Vec<u8>, signed: bool, live: bool, z: &mut [u32]) {
    assert_eq!(z.len(), v.len());
    let (t, q, extra) = weights(v, dst);
    z[..3.min(v.len())].fill(0);
    for &x in v.iter().take(3) {
        emit(dst, x as u32);
    }
    for i in 3..N.min(v.len()) {
        z[i] = fold(v[i].wrapping_sub(warm(v, i)));
    }
    #[cfg(target_arch = "x86_64")]
    let offset = if accelerated() {
        // SAFETY: the loop processes only complete groups in equally long buffers.
        unsafe { analyze_vector(v, z, t, q, extra, signed) }
    } else if prediction::available() {
        // SAFETY: AVX2 is available and the channel buffers have equal lengths.
        unsafe { prediction::analyze(v, z, &t, q, extra, signed) }
    } else {
        N
    };
    #[cfg(target_arch = "aarch64")]
    let offset = if prediction::available() {
        // SAFETY: NEON is available and the channel buffers have equal lengths.
        unsafe { prediction::analyze(v, z, &t, q, extra, signed) }
    } else {
        N
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let offset = N;
    for i in offset..v.len() {
        let (pred, flip) = dot(&t, &v[i - N..i], q, extra);
        let e = v[i].wrapping_sub(pred);
        z[i] = fold(if !signed && flip { e.wrapping_neg() } else { e });
    }
    if live && v.len() == 6144 {
        for start in (768..6144).step_by(768) {
            for j in 0..3 {
                emit(dst, v[start + j] as u32);
                z[start + j] = 0;
            }
            for j in 3..N {
                z[start + j] = fold(v[start + j].wrapping_sub(warm(v, start + j)));
            }
        }
        shuffle(z, false);
    }
}
// Put the warm-up errors together so they do not change the scale
// of the surrounding (usually much smaller) residuals.
fn shuffle(z: &mut [u32], reverse: bool) {
    if reverse {
        for j in (1..8).rev() {
            for i in 0..N {
                z.swap(j * N + i, j * 768 + i);
            }
        }
    } else {
        for j in 1..8 {
            for i in 0..N {
                z.swap(j * N + i, j * 768 + i);
            }
        }
    }
}
// The eight independent 768-frame spans fill one SIMD register.
// The wide path can also scatter all eight results in a single instruction.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma")]
unsafe fn vertical(v: &mut [i32], z: &[u32], t: &[i32; N], q: u32, extra: [i32; 3], signed: bool) {
    // SAFETY: the wide path enables AVX2 and the AVX-512 mask and scatter instructions.
    unsafe { vertical_inner::<true>(v, z, t, q, extra, signed) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn restore_spans(v: &mut [i32], z: &[u32], t: &[i32; N], q: u32, extra: [i32; 3], signed: bool) {
    // SAFETY: the narrow implementation requires only AVX2.
    unsafe { vertical_inner::<false>(v, z, t, q, extra, signed) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn vertical_inner<const WIDE: bool>(v: &mut [i32], z: &[u32], t: &[i32; N], q: u32, extra: [i32; 3], signed: bool) {
    assert_eq!(v.len(), 6144);
    assert_eq!(z.len(), 6144);
    for start in (0..6144).step_by(768) {
        for i in start + 3..start + N {
            v[i] = warm(v, i).wrapping_add(unfold(z[i]));
        }
    }
    // SAFETY: both channel buffers have 6144 samples and the largest
    // gather or scatter index is 7 * 768 + 767. Only WIDE uses AVX-512.
    unsafe {
        let mut line = [_mm256_setzero_si256(); 768];
        let idx = _mm256_mullo_epi32(
            _mm256_set1_epi32(768),
            _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0),
        );
        for i in 0..N {
            line[i] = _mm256_i32gather_epi32::<4>(v.as_ptr().add(i), idx);
        }
        let w = t.map(|x| _mm256_set1_epi32(x));
        let c = extra.map(|x| _mm256_set1_epi32(x));
        let shift = _mm256_set1_epi32((q - 1) as i32);
        let sign = _mm256_set1_epi32(-(signed as i32));
        for i in N..768 {
            let r = _mm256_i32gather_epi32::<4>(z.as_ptr().add(i).cast(), idx);
            line[i] = synthesize::<N, WIDE>(
                line[i - N..i].try_into().unwrap(),
                &w,
                &c,
                shift,
                sign,
                r,
                [line[i - 3], line[i - 2], line[i - 1]],
            );
            if WIDE {
                _mm256_i32scatter_epi32::<4>(v.as_mut_ptr().add(i), idx, line[i]);
            } else {
                let mut values = [0i32; 8];
                _mm256_storeu_si256(values.as_mut_ptr().cast(), line[i]);
                for lane in 0..8 {
                    v[lane * 768 + i] = values[lane];
                }
            }
        }
    }
}

// Decode four independent Live spans at a time. Split the accumulation
// across four registers so only the final result waits on the newest tap.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn restore_spans(v: &mut [i32], z: &[u32], t: &[i32; N], q: u32, extra: [i32; 3], signed: bool) {
    use std::arch::aarch64::*;
    assert_eq!(v.len(), 6144);
    assert_eq!(z.len(), 6144);
    let shift = vdupq_n_s32(1 - q as i32);
    let one = vdupq_n_s32(1);
    let mut line = [vdupq_n_s32(0); 768];
    for start in (0..6144).step_by(4 * 768) {
        for lane in 0..4 {
            let at = start + lane * 768;
            for i in at + 3..at + N {
                v[i] = warm(v, i).wrapping_add(unfold(z[i]));
            }
        }
        // SAFETY: all local arrays contain four complete lanes. The last
        // span ends at frame 6143 and estimate uses the same NEON feature.
        unsafe {
            for i in 0..N {
                let init: [i32; 4] = std::array::from_fn(|j| v[start + 768*j + i]);
                line[i] = vld1q_s32(init.as_ptr());
            }
            for i in N..768 {
                let mut sums = [vdupq_n_s32(0); 4];
                for j in 0..N {
                    sums[j % 4] = vmlaq_n_s32(sums[j % 4], line[i - N + j], t[j]);
                }
                let sum = vaddq_s32(vaddq_s32(sums[0], sums[1]), vaddq_s32(sums[2], sums[3]));
                let recent = [line[i - 3], line[i - 2], line[i - 1]];
                let (pred, twice) = prediction::estimate(recent, sum, extra, shift);
                let errors: [i32; 4] = std::array::from_fn(|j| unfold(z[start + 768*j + i]));
                let mut err = vld1q_s32(errors.as_ptr());
                if !signed {
                    let flip = vsubq_s32(vandq_s32(twice, one), one);
                    err = vsubq_s32(veorq_s32(err, flip), flip);
                }
                line[i] = vaddq_s32(pred, err);
                let mut values = [0i32; 4];
                vst1q_s32(values.as_mut_ptr(), line[i]);
                for j in 0..4 {
                    v[start + 768*j + i] = values[j];
                }
            }
        }
    }
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn live_spans_match_independent_histories() {
    if !prediction::available() {
        return;
    }
    let mut seed = 1729u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let z: Vec<u32> = (0..6144).map(|_| draw()).collect();
    let t = std::array::from_fn(|_| (draw() as i32) >> 8);
    let extra = [i32::MAX, i32::MIN, 7199];
    for q in [3, 11, 18] {
        for signed in [false, true] {
            let mut original: Vec<i32> = (0..6144).map(|_| draw() as i32).collect();
            let mut decoded = original.clone();
            for (part, errors) in original.chunks_exact_mut(768).zip(z.chunks_exact(768)) {
                restore_lane(part, errors, &t, q, extra, signed);
            }
            // SAFETY: the current CPU supports the selected instruction set.
            unsafe { restore_spans(&mut decoded, &z, &t, q, extra, signed) };
            assert_eq!(decoded, original);
        }
    }
}

pub(super) fn restore(
    src: &mut &[u8],
    n: usize,
    state: &mut [i32; 16],
    signed: bool,
    refz: &mut Vec<u32>,
    pair: bool,
    live: bool,
) -> Checked<Vec<i32>> {
    let (q, t, extra) = parameters(src)?;
    let mut z = vec![0; n];
    let mut v = vec![0; n];
    for x in v.iter_mut().take(3) {
        *x = int(src)? as i32;
    }
    let divided = live && n == 6144;
    if divided {
        for start in (768..6144).step_by(768) {
            for j in 0..3 {
                v[start + j] = int(src)? as i32;
            }
        }
    }
    if pair {
        let c = take(src, 5)?;
        unpack(src, &mut z, state)?;
        if c != [0; 5] && (!signed || refz.len() != n) {
            return Err(INVALID);
        }
        couple(&mut z, refz, c, true);
        refz.clear();
    } else {
        unpack(src, &mut z, state)?;
    }
    if divided {
        if signed && !pair {
            *refz = z.clone();
        }
        shuffle(&mut z, true);
        #[cfg(target_arch = "x86_64")]
        if accelerated() {
            // SAFETY: both buffers contain eight sections of exactly 768 samples.
            unsafe { vertical(&mut v, &z, &t, q, extra, signed) }
            return Ok(v);
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if prediction::available() {
            // SAFETY: the current CPU has AVX2 or NEON and this is a full Live packet.
            unsafe { restore_spans(&mut v, &z, &t, q, extra, signed) };
            return Ok(v);
        }
        for (part, errors) in v.chunks_exact_mut(768).zip(z.chunks_exact(768)) {
            restore_lane(part, errors, &t, q, extra, signed);
        }
        return Ok(v);
    }
    restore_lane(&mut v, &z, &t, q, extra, signed);
    if signed && !pair {
        *refz = z;
    }
    Ok(v)
}
fn restore_lane(v: &mut [i32], z: &[u32], t: &[i32; N], q: u32, extra: [i32; 3], signed: bool) {
    let n = v.len();
    for i in 3..n.min(N) {
        v[i] = warm(&v, i).wrapping_add(unfold(z[i]));
    }
    // The 48-tap projection costs more than the scalar loop on AVX2.
    #[cfg(target_arch = "x86_64")]
    let vector = if N == 16 { prediction::available() } else { accelerated() };
    #[cfg(target_arch = "aarch64")]
    let vector = prediction::available();
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let i = if vector {
        // SAFETY: both slices have n elements. The loop starts at N and
        // handles only full groups of eight samples.
        unsafe { restore_vector(v, z, t, q, extra, signed) }
    } else {
        N
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let i = N;
    for i in i..n {
        let (pred, flip) = dot(t, &v[i - N..i], q, extra);
        let e = unfold(z[i]);
        v[i] = if !signed && flip {
            pred.wrapping_sub(e)
        } else {
            pred.wrapping_add(e)
        };
    }
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
unsafe fn restore_vector(
    v: &mut [i32],
    z: &[u32],
    t: &[i32; N],
    q: u32,
    extra: [i32; 3],
    signed: bool,
) -> usize {
    let n = v.len();
    let mut i = N;
    // Project the existing history onto the next 8 outputs together.
    // As each is resolved, add its contribution to the remaining outputs.
    let mut path = [0i32; N + 8];
    for k in 0..N {
        path[k] = t[N - 1 - k];
    }
    while i + 8 <= n {
        let mut ahead = [0i32; 8];
        // SAFETY: i >= N. The eight zero-padded taps at the end of path
        // cover the last unaligned vector, and ahead has eight slots.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut lo = [vdupq_n_s32(0); 2];
            let mut hi = lo;
            for k in 0..N {
                let coeff = path.as_ptr().add(k);
                let sample = v[i - k - 1];
                lo[k % 2] = vmlaq_n_s32(lo[k % 2], vld1q_s32(coeff), sample);
                hi[k % 2] = vmlaq_n_s32(hi[k % 2], vld1q_s32(coeff.add(4)), sample);
            }
            vst1q_s32(ahead.as_mut_ptr(), vaddq_s32(lo[0], lo[1]));
            vst1q_s32(ahead.as_mut_ptr().add(4), vaddq_s32(hi[0], hi[1]));
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let mut s = [_mm256_setzero_si256(); 4];
            for k in 0..N {
                let a = _mm256_loadu_si256(path.as_ptr().add(k).cast());
                let b = _mm256_set1_epi32(*v.get_unchecked(i - k - 1));
                s[k % 4] = _mm256_add_epi32(s[k % 4], _mm256_mullo_epi32(a, b));
            }
            let c = _mm256_add_epi32(_mm256_add_epi32(s[0], s[1]), _mm256_add_epi32(s[2], s[3]));
            _mm256_storeu_si256(ahead.as_mut_ptr().cast(), c);
        }
        let mut x = v[i - 1];
        let mut y = v[i - 2];
        let mut a = v[i - 3];
        macro_rules! step {
            ($j:expr) => {{
                let r = unfold(z[i + $j]);
                let b = x.wrapping_sub(y).wrapping_mul(3).wrapping_add(a);
                let u = (x as i64)
                    .wrapping_mul(extra[2] as i64)
                    .wrapping_add((y as i64) * (extra[1] as i64))
                    .wrapping_add((a as i64) * (extra[0] as i64));
                let w = ahead[$j].wrapping_add((u >> 16) as i32) >> (q - 1);
                let next = if signed {
                    b.wrapping_add((w + 1) >> 1).wrapping_add(r)
                } else {
                    b.wrapping_add(w >> 1).wrapping_sub(r ^ -(w & 1))
                };
                for j in $j + 1..8 {
                    ahead[j] = ahead[j].wrapping_add(next.wrapping_mul(path[j - $j - 1]));
                }
                a = y;
                y = x;
                x = next;
                v[i + $j] = next;
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);

        let _ = (a, x, y);
        i += 8;
    }
    i
}
pub(super) fn parameters(src: &mut &[u8]) -> Checked<(u32, [i32; N], [i32; 3])> {
    let q = take(src, 1)?[0] as u32;
    if !(3..=18).contains(&q) {
        return Err(INVALID);
    }
    let mut t = [0i32; N];
    for line in t.chunks_exact_mut(8) {
        let k = take(src, 1)?[0] as usize;
        if k > 24 {
            return Err(INVALID);
        }
        let bits = take(src, k)?;
        for (i, v) in line.iter_mut().enumerate() {
            let pos = i * k / 8;
            let mut x = [0u8; 4];
            let left = (bits.len() - pos).min(4);
            x[..left].copy_from_slice(&bits[pos..pos + left]);
            *v = unfold((word(&x) >> (i * k % 8)) & ((1 << k) - 1));
        }
    }
    let extra = [int(src)? as i32, int(src)? as i32, int(src)? as i32];
    Ok((q, t, extra))
}

fn moments(data64: &[f64], cross: &mut [f64; N + 1]) {
    #[cfg(target_arch = "x86_64")]
    if accelerated() {
        // SAFETY: the window has at least N samples and N is divisible by eight.
        return unsafe { moments_vector(data64, cross) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: only AVX2 is required. Keep each sum in sample order.
        return unsafe { moments_avx2(data64, cross) };
    }
    moments_inner(data64, cross)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn moments_avx2(data64: &[f64], cross: &mut [f64; N + 1]) {
    moments_inner(data64, cross)
}

#[inline(always)]
fn moments_inner(data64: &[f64], cross: &mut [f64; N + 1]) {
    let mut acc = [0f64; N];
    for j in N..data64.len() {
        for i in 0..N {
            acc[i] += data64[j - N + i] * data64[j];
        }
        cross[N] += data64[j] * data64[j];
    }
    for i in 0..N {
        cross[i] += acc[i];
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma")]
unsafe fn moments_vector(data64: &[f64], cross: &mut [f64; N + 1]) {
    let n = data64.len();
    unsafe {
        use std::arch::x86_64::*;
        let mut acc = [_mm512_setzero_pd(); N / 8];
        let mut intensity = _mm512_setzero_pd();
        for j in N..n {
            let now = _mm512_set1_pd(data64[j]);

            for i in 0..N / 8 {
                let past = _mm512_loadu_pd(data64.as_ptr().add(j - N + 8 * i));
                acc[i] = _mm512_fmadd_pd(past, now, acc[i]);
            }
        }
        for i in 0..N / 8 {
            let u = cross.as_mut_ptr().add(i * 8);
            _mm512_storeu_pd(u, _mm512_add_pd(acc[i], _mm512_loadu_pd(u)));
        }
        for block in data64[N..].chunks_exact(8) {
            let x = _mm512_loadu_pd(block.as_ptr());
            intensity = _mm512_fmadd_pd(x, x, intensity);
        }
        cross[N] += _mm512_reduce_add_pd(intensity)
            + data64[N + (n - N) / 8 * 8..]
                .iter()
                .map(|x| x * x)
                .sum::<f64>();
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2,avx2,fma")]
unsafe fn analyze_vector(
    v: &[i32],
    z: &mut [u32],
    t: [i32; N],
    q: u32,
    extra: [i32; 3],
    signed: bool,
) -> usize {
    let mut offset = N;
    // The input is immutable, so four independent sets of 16 predictions
    // can share one coefficient broadcast. A short group finishes the block.
    while offset + 16 <= v.len() {
        unsafe {
            use std::arch::x86_64::*;
            let wide = offset + 64 <= v.len();
            let mut sums = [_mm512_setzero_si512(); 4];
            let base_ptr = v.as_ptr().add(offset - N);
            if wide {
                for (j, &tap) in t.iter().enumerate() {
                    let k = _mm512_set1_epi32(tap);
                    for (i, sum) in sums.iter_mut().enumerate() {
                        let x = _mm512_loadu_si512(base_ptr.add(j + 16 * i).cast());
                        *sum = _mm512_add_epi32(*sum, _mm512_mullo_epi32(x, k));
                    }
                }
            } else {
                for (j, &tap) in t.iter().enumerate() {
                    let x = _mm512_loadu_si512(base_ptr.add(j).cast());
                    sums[0] = _mm512_add_epi32(sums[0], _mm512_mullo_epi32(x, _mm512_set1_epi32(tap)));
                }
            }
            for &sum in &sums[..if wide { 4 } else { 1 }] {
                let ptr = v.as_ptr().add(offset);
                let near = |j| _mm512_loadu_si512(ptr.sub(j).cast());
                // Keep the three fractional products in signed 64-bit lanes until
                // after their sum is shifted. Each lane holds an even or odd sample.
                let mut even = _mm512_setzero_si512();
                let mut odd = even;
                for (j, &tap) in extra.iter().enumerate() {
                    let x = near(3 - j);
                    let w = _mm512_set1_epi32(tap);
                    even = _mm512_add_epi64(even, _mm512_mul_epi32(x, w));
                    odd = _mm512_add_epi64(odd, _mm512_mul_epi32(_mm512_srli_epi64::<32>(x), w));
                }
                let correction = _mm512_mask_blend_epi32(
                    0xaaaa, _mm512_srli_epi64::<16>(even), _mm512_slli_epi64::<16>(odd),
                );
                let base = _mm512_add_epi32(
                    _mm512_mullo_epi32(_mm512_sub_epi32(near(1), near(2)), _mm512_set1_epi32(3)),
                    near(3),
                );
                let twice = _mm512_srav_epi32(
                    _mm512_add_epi32(sum, correction),
                    _mm512_set1_epi32((q - 1) as i32),
                );
                let target = _mm512_sub_epi32(near(0), base);
                // Use the same rounding as synthesis. Preserve the sign when
                // pairing errors, otherwise favor the nearer half-step.
                let one = _mm512_set1_epi32(1);
                let e = _mm512_sub_epi32(target, _mm512_srai_epi32::<1>(_mm512_add_epi32(twice, one)));
                let e = if signed {
                    e
                } else {
                    _mm512_mask_sub_epi32(
                        e,
                        _mm512_testn_epi32_mask(twice, one),
                        _mm512_setzero_si512(),
                        e,
                    )
                };
                let code = _mm512_xor_si512(_mm512_slli_epi32::<1>(e), _mm512_srai_epi32::<31>(e));
                _mm512_storeu_si512(z.as_mut_ptr().add(offset).cast(), code);
                offset += 16;
            }
        }
    }
    offset
}
