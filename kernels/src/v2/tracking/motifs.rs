//! Predict a 1024-sample FIR innovation segment from an earlier segment in the frame.
//! The encoder applies backreferences in reverse order; the decoder undoes them forward.
use super::take;
use crate::Result;
pub(super) struct Plan {
    block: usize,
    rows: Vec<(usize, usize, i16)>,
}
fn hash(x: &[i32], i: usize) -> usize {
    let mut h = 0;
    for (a, b) in [
        (0, 1),
        (3, 4),
        (8, 10),
        (13, 16),
        (22, 26),
        (29, 31),
        (36, 38),
        (39, 43),
        (47, 49),
        (52, 55),
        (57, 60),
        (62, 63),
    ] {
        h = (h << 1) | usize::from(x[i + a] > x[i + b]);
    }
    h
}
fn lift(x: i32, w: i16) -> i32 {
    ((i64::from(x) * i64::from(w) + 128) >> 8) as i32
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn strongest_edge(data: &[i32]) -> usize {
    use std::arch::x86_64::*;
    debug_assert_eq!(data.len(), 65);
    unsafe {
        let diffs: [__m256i; 8] = std::array::from_fn(|j| {
            let p = data.as_ptr().add(j * 8);
            _mm256_abs_epi32(_mm256_sub_epi32(
                _mm256_loadu_si256(p.add(1).cast()),
                _mm256_loadu_si256(p.cast()),
            ))
        });
        let block = diffs
            .into_iter()
            .fold(_mm256_setzero_si256(), |a, b| _mm256_max_epi32(a, b));
        let halves = _mm_max_epi32(
            _mm256_castsi256_si128(block),
            _mm256_extracti128_si256::<1>(block),
        );
        let pairs = _mm_max_epi32(halves, _mm_shuffle_epi32::<78>(halves));
        let biggest = _mm_cvtsi128_si32(_mm_max_epi32(pairs, _mm_shuffle_epi32::<177>(pairs)));
        let v = _mm256_set1_epi32(biggest);
        for (j, d) in diffs.into_iter().enumerate() {
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, d))) as u32;
            if mask != 0 {
                return 8 * j + mask.trailing_zeros() as usize;
            }
        }
        unreachable!()
    }
}
fn edge_offset(x: &[i32], start: usize, end: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if start > 0 && end - start == 64 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the slice contains 65 readable samples, and the processor supports AVX2.
        return unsafe { strongest_edge(&x[start - 1..end]) };
    }
    let (mut maximum, mut offset) = (0, 0);
    for (j, &v) in x[start..end].iter().enumerate() {
        let difference = (v - x[(start + j).saturating_sub(1)]).abs();
        if difference > maximum {
            maximum = difference;
            offset = j;
        }
    }
    offset
}
pub(super) fn delay_pool(x: &[i32]) -> Vec<usize> {
    const STRIDE: usize = 128;
    if x.len() <= 4096 {
        return Vec::new();
    }
    let mut book = [[0u32; 2]; 2048];
    let mut slots = [(0u32, 0u16); 4096];
    for start in (1..x.len().saturating_sub(128)).step_by(STRIDE) {
        let at = start + edge_offset(x, start, start + 64);
        let h = hash(x, at) & 2047;
        for &p in &book[h] {
            if p == 0 {
                continue;
            }
            let lag = at + 1 - p as usize;
            if lag < 1024 {
                continue;
            }
            let idx = (lag ^ (lag >> 7)) & 4095;
            let cell = &mut slots[idx];
            if cell.0 == lag as u32 {
                cell.1 += 1;
            } else if cell.1 < 2 {
                *cell = (lag as u32, 1);
            } else {
                cell.1 -= 1;
            }
        }
        book[h][1] = book[h][0];
        book[h][0] = at as u32 + 1;
    }
    let mut top = [(0u16, 0usize); 4];
    for (lag, votes) in slots {
        if votes < 3 || votes <= top[3].0 {
            continue;
        }
        top[3] = (votes, lag as usize);
        top.sort_unstable_by(|a, b| b.cmp(a));
    }
    top.into_iter()
        .filter_map(|(v, lag)| (v > 0).then_some(lag))
        .collect()
}

pub(super) fn encode(_: &mut [i32], out: &mut Vec<u8>) {
    out.extend_from_slice(&[3, 0, 0]);
}
#[cfg(tola_file)]
pub(super) fn encode_pool(x: &mut [i32], out: &mut Vec<u8>, ranked: &[usize]) {
    const BLOCK: usize = 1024;
    if ranked.is_empty() {
        out.extend_from_slice(&[3, 0, 0]);
        return;
    }
    let mut used = Vec::new();
    let mut last = 0;
    for (g, chunk) in x.chunks(BLOCK).enumerate().skip(1) {
        let l = g * BLOCK;
        let n = chunk.len();
        if n < 128 {
            continue;
        }
        let mut best = (0., 0, 0i16);
        for lag in std::iter::once(last).chain(ranked.iter().copied()) {
            if lag == 0 || lag > l || (x.len() == super::fold::COUNT && lag > l % super::fold::RUN)
            {
                continue;
            }
            let (mut xx, mut xy) = (1i64, 0i64);
            for j in (0..n).step_by(29) {
                let a = i64::from(x[l + j - lag]);
                xx += a * a;
                xy += a * i64::from(chunk[j]);
            }
            let weight = (xy as f64 / xx as f64 * 256.).round().clamp(-384., 384.) as i16;
            if weight.unsigned_abs() < 32 {
                continue;
            }
            let score = (xy as f64) * (xy as f64) / (xx as f64);
            if score > best.0 {
                best = (score, lag, weight);
            }
        }
        let (_, lag, w) = best;
        if lag == 0 {
            continue;
        }
        let (mut mag, mut residual, mut slope, mut err_slope) = (0i64, 0i64, 0i64, 0i64);
        for j in (5..n).step_by(11) {
            let a = chunk[j];
            let d = a - chunk[j - 1];
            let p = lift(x[l + j - lag], w);
            mag += i64::from(a.abs());
            residual += i64::from((a - p).abs());
            slope += i64::from(d.abs());
            err_slope += i64::from((d - p + lift(x[l + j - lag - 1], w)).abs());
        }
        if residual * 100 < mag * 97 && err_slope * 100 < slope * 96 {
            used.push((g, lag, w));
            last = lag;
        }
    }
    let hits = used;
    out.push(3);
    out.extend((hits.len() as u16).to_le_bytes());
    for &(g, lag, w) in &hits {
        out.extend((g as u16).to_le_bytes());
        out.extend((lag as u32).to_le_bytes());
        out.extend(w.to_le_bytes());
    }
    for &(g, lag, w) in hits.iter().rev() {
        let l = g * BLOCK;
        for i in l..(l + BLOCK).min(x.len()) {
            x[i] -= lift(x[i - lag], w);
        }
    }
}
#[cfg(not(tola_file))]
pub(super) fn encode_pool(x: &mut [i32], out: &mut Vec<u8>, ranked: &[usize]) {
    const BLOCK: usize = 1024;
    if ranked.is_empty() {
        out.extend_from_slice(&[3, 0, 0]);
        return;
    }
    let mut used = Vec::new();
    let mut last = 0;
    for (g, chunk) in x.chunks(BLOCK).enumerate().skip(1) {
        let l = g * BLOCK;
        let n = chunk.len();
        if n < 128 {
            continue;
        }
        let mut best = (0., 0, 0i16);
        for lag in std::iter::once(last).chain(ranked.iter().copied()) {
            if lag == 0 || lag > l {
                continue;
            }
            let (mut xx, mut xy) = (1i64, 0i64);
            for j in (0..n).step_by(29) {
                let a = i64::from(x[l + j - lag]);
                xx += a * a;
                xy += a * i64::from(chunk[j]);
            }
            let weight = (xy as f64 / xx as f64 * 256.).round().clamp(-384., 384.) as i16;
            if weight.unsigned_abs() < 32 {
                continue;
            }
            let score = (xy as f64) * (xy as f64) / (xx as f64);
            if score > best.0 {
                best = (score, lag, weight);
            }
        }
        let (_, lag, w) = best;
        if lag == 0 {
            continue;
        }
        let (mut mag, mut residual, mut slope, mut err_slope) = (0i64, 0i64, 0i64, 0i64);
        for j in (5..n).step_by(11) {
            let a = chunk[j];
            let d = a - chunk[j - 1];
            let p = lift(x[l + j - lag], w);
            mag += i64::from(a.abs());
            residual += i64::from((a - p).abs());
            slope += i64::from(d.abs());
            err_slope += i64::from((d - p + lift(x[l + j - lag - 1], w)).abs());
        }
        if residual * 100 < mag * 97 && err_slope * 100 < slope * 96 {
            used.push((g, lag, w));
            last = lag;
        }
    }
    let hits = used;
    out.push(3);
    out.extend((hits.len() as u16).to_le_bytes());
    for &(g, lag, w) in &hits {
        out.extend((g as u16).to_le_bytes());
        out.extend((lag as u32).to_le_bytes());
        out.extend(w.to_le_bytes());
    }
    for &(g, lag, w) in hits.iter().rev() {
        let l = g * BLOCK;
        for i in l..(l + BLOCK).min(x.len()) {
            x[i] -= lift(x[i - lag], w);
        }
    }
}
pub(super) fn row_count(h: &[u8], count: usize) -> Result<usize> {
    if h[0] != 3 {
        return Err("invalid motif block");
    }
    let bs = 128usize << h[0];
    let n = usize::from(u16::from_le_bytes([h[1], h[2]]));
    if n > count.div_ceil(bs).saturating_sub(1) {
        return Err("oversized motif table");
    }
    Ok(n)
}
pub(super) fn read(p: &mut &[u8], count: usize) -> Result<Option<Plan>> {
    let h = take(p, 3)?;
    let n = row_count(h, count)?;
    let bs = 1024;
    let mut rows = Vec::with_capacity(n);
    let mut next = 0;
    for _ in 0..n {
        let h = take(p, 8)?;
        let g = u16::from_le_bytes([h[0], h[1]]) as usize;
        let lag = u32::from_le_bytes(h[2..6].try_into().unwrap()) as usize;
        let w = i16::from_le_bytes([h[6], h[7]]);
        if g < next || g * bs >= count || lag < bs || lag > g * bs || w.unsigned_abs() > 384 {
            return Err("invalid motif reference");
        }
        rows.push((g, lag, w));
        next = g + 1;
    }
    Ok(Some(Plan { block: bs, rows }))
}
impl Plan {
    pub(super) fn undo(&self, x: &mut [i32]) -> Result<()> {
        for &(g, lag, w) in &self.rows {
            let l = g * self.block;
            for i in l..(l + self.block).min(x.len()) {
                let prediction = (i64::from(x[i - lag]) * i64::from(w) + 128) >> 8;
                x[i] = i32::try_from(i64::from(x[i]) + prediction)
                    .map_err(|_| "motif sample overflow")?;
            }
        }
        Ok(())
    }
}

#[cfg(tola_file)]
impl Plan {
    pub(super) fn undo_window(&self, x: &mut [i32], start: usize) -> Result<()> {
        for &(g, lag, w) in &self.rows {
            let pos = g * self.block;
            if pos < start || pos >= start + x.len() {
                continue;
            }
            let lo = pos - start;
            if lag > lo {
                return Err("crossing motif");
            }
            for i in lo..lo + self.block {
                let pred = (i64::from(x[i - lag]) * i64::from(w) + 128) >> 8;
                x[i] = i32::try_from(i64::from(x[i]) + pred).map_err(|_| "motif overflow")?;
            }
        }
        Ok(())
    }
}
