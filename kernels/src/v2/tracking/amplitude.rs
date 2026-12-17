//! A digital gain above unity leaves regularly spaced holes in the occupied PCM levels.
//! Encode the estimated integer input to that gain and sparse signed corrections.
//! Only the fitted Q24 gain and corrections enter the wire. The decoder uses integer arithmetic.
use super::take;
mod kernel;
#[cfg(target_arch = "x86_64")]
mod paired;
use crate::{Result, wave::Format};
const ONE: i64 = 1 << 24;
// The step is strictly between 1 and 2 in Q24. Bit 30 selects
// rounding to the closest level, with exact ties going toward +infinity.
#[cfg(tola_archive)]
const NEAREST: i64 = 1 << 30;

#[derive(Clone, Copy)]
pub(crate) struct Gain {
    fixed: i64,
    inverse: i64,
}
#[cfg(not(tola_archive))]
impl Gain {
    fn new(v: i64) -> Option<Self> {
        (v > ONE && v < 2 * ONE).then(|| Self {
            fixed: v,
            inverse: ((ONE << 32) + v / 2) / v,
        })
    }
    #[inline]
    // Pick the integer nearest the midpoint of the source level’s quantization bin.
    fn latent(self, x: i32) -> i32 {
        (((2 * i64::from(x) + 1) * self.inverse + (1i64 << 32)) >> 33) as i32
    }
    #[inline]
    fn expand(self, x: i32) -> i32 {
        ((self.fixed * i64::from(x)) >> 24) as i32
    }
}
#[cfg(not(tola_archive))]
pub(super) struct Histogram {
    pub(super) total: Vec<u16>,
    samples: usize,
}
#[cfg(not(tola_archive))]
impl Histogram {
    pub(super) fn gain(&self) -> Option<Gain> {
        fit(&self.total, self.samples, false).or_else(|| fit(&self.total, self.samples, true))
    }
}
#[cfg(not(tola_archive))]
/// Sample eight windows through the same seekable reader used for subsequent PCM input.
pub(super) fn histogram<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    frames: usize,
    fmt: Format,
) -> std::io::Result<Option<Histogram>> {
    if fmt.channels != 2 || fmt.width != 2 || frames < 8192 {
        return Ok(None);
    }
    let origin = file.stream_position()?;
    let n = 8192usize.min(frames / 8);
    let mut total = vec![0u16; 65536];
    let mut bytes = vec![0u8; n * 4];
    for j in 0..8 {
        let start = (frames - n) as u64 * j / 7;
        file.seek(std::io::SeekFrom::Start(origin + start * 4))?;
        file.read_exact(&mut bytes)?;
        for &pair in bytes.as_chunks::<2>().0 {
            let bin = (i32::from(i16::from_le_bytes(pair)) + 32768) as usize;
            total[bin] = total[bin].saturating_add(1);
        }
    }
    file.seek(std::io::SeekFrom::Start(origin))?;
    Ok(Some(Histogram {
        total,
        samples: n * 16,
    }))
}
#[cfg(tola_archive)]
impl Gain {
    fn new(v: i64) -> Option<Self> {
        let step = v & !NEAREST;
        (step > ONE && step < 2 * ONE).then(|| Self {
            fixed: v,
            inverse: ((ONE << 32) + step / 2) / step,
        })
    }
    #[inline]
    // Pick the integer nearest the midpoint of the source level’s quantization bin.
    fn latent(self, x: i32) -> i32 {
        (((2 * i64::from(x) + i64::from(!self.nearest())) * self.inverse + (1i64 << 32)) >> 33)
            as i32
    }
    #[inline]
    fn nearest(self) -> bool {
        self.fixed & NEAREST != 0
    }
    #[inline]
    fn expand(self, x: i32) -> i32 {
        ((if self.nearest() {
            (self.fixed & !NEAREST) * i64::from(x) + ONE / 2
        } else {
            self.fixed * i64::from(x)
        }) >> 24) as i32
    }
}
#[cfg(tola_archive)]
pub(super) struct Histogram {
    pub(super) total: Vec<u16>,
    // Reuse the central four windows if edge material spoiled the full fit.
    interior: Vec<u16>,
    samples: usize,
}
#[cfg(tola_archive)]
impl Histogram {
    pub(super) fn gain(&self) -> Option<Gain> {
        fit(&self.total, self.samples, false)
            .or_else(|| fit(&self.total, self.samples, true))
            .or_else(|| fit(&self.interior, self.samples / 2, false))
    }
}
#[cfg(tola_archive)]
/// Sample eight windows through the same seekable reader used for subsequent PCM input.
pub(super) fn histogram<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    frames: usize,
    fmt: Format,
) -> std::io::Result<Option<Histogram>> {
    if fmt.channels != 2 || fmt.width != 2 || frames < 8192 {
        return Ok(None);
    }
    let origin = file.stream_position()?;
    let n = 8192usize.min(frames / 8);
    let mut total = vec![0u16; 65536];
    let mut interior = vec![0u16; 65536];
    let mut bytes = vec![0u8; n * 4];
    for j in 0..8 {
        let start = (frames - n) as u64 * j / 7;
        file.seek(std::io::SeekFrom::Start(origin + start * 4))?;
        file.read_exact(&mut bytes)?;
        for &pair in bytes.as_chunks::<2>().0 {
            let bin = (i32::from(i16::from_le_bytes(pair)) + 32768) as usize;
            total[bin] = total[bin].saturating_add(1);
            if (2..6).contains(&j) {
                interior[bin] = interior[bin].saturating_add(1);
            }
        }
    }
    file.seek(std::io::SeekFrom::Start(origin))?;
    Ok(Some(Histogram {
        total,
        interior,
        samples: n * 16,
    }))
}
pub(crate) fn detect<R: std::io::Read + std::io::Seek>(
    file: &mut R,
    frames: usize,
    fmt: Format,
) -> std::io::Result<Option<Gain>> {
    Ok(histogram(file, frames, fmt)?.and_then(|hist| hist.gain()))
}
#[derive(Default)]
struct Line {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}
impl Line {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1.;
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.xy += x * y;
    }
    fn fit(&self) -> Option<(f64, f64)> {
        let d = self.xx * self.n - self.x * self.x;
        if d <= 0. {
            return None;
        }
        let g = (self.xy * self.n - self.x * self.y) / d;
        Some((g, (self.y - g * self.x) / self.n))
    }
}
// Intersect the current range of Q24 gains with floor(gain * x / ONE) == y.
// Euclidean division keeps the interval exact on either side of zero.
fn constrain_gain(bounds: &mut (i64, i64), x: i64, y: i32) -> bool {
    let a = i64::from(y) * ONE;
    let b = a + ONE;
    if x > 0 {
        bounds.0 = bounds.0.max(-(-a).div_euclid(x));
        bounds.1 = bounds.1.min(-(-b).div_euclid(x) - 1);
    } else if x < 0 {
        bounds.0 = bounds.0.max((-b).div_euclid(-x) + 1);
        bounds.1 = bounds.1.min((-a).div_euclid(-x));
    } else if y != 0 {
        return false;
    }
    bounds.0 <= bounds.1
}

fn exception_count_below(model: Gain, points: &[(i32, u16)], limit: usize) -> Option<usize> {
    let mut count = 0;
    for &(y, n) in points {
        if model.expand(model.latent(y)) != y {
            count += usize::from(n);
            if count >= limit {
                return None;
            }
        }
    }
    (count < limit).then_some(count)
}

// The innermost observed levels must form a contiguous run of latent integers.
// After choosing that range, the outer observations need not be contiguous.
fn exact_weak_gain(points: &[(i32, u16)], mut bounds: (i64, i64), limit: usize) -> Option<Gain> {
    for extent in [2048i32, 4096, 8192, 16384, 32769] {
        let model = Gain::new((bounds.0 + bounds.1) / 2)?;
        let mut refined = bounds;
        if !points
            .iter()
            .filter(|(y, _)| y.abs() < extent)
            .all(|&(y, _)| constrain_gain(&mut refined, i64::from(model.latent(y)), y))
        {
            break;
        }
        bounds = refined;
    }
    let mut best = None;
    let mut limit = limit;
    for q in [(bounds.0 + bounds.1) / 2, bounds.0, bounds.1] {
        let model = Gain::new(q)?;
        if let Some(missed) = exception_count_below(model, points, limit) {
            best = Some(model);
            limit = missed;
            if missed == 0 {
                break;
            }
        }
    }
    best
}

#[cfg(not(tola_archive))]
fn fit(counts: &[u16], sample_count: usize, weak_gain: bool) -> Option<Gain> {
    let mut best = None;
    let mut grid = None;
    // A small gain removes less information per sample, so allow fewer exceptions.
    let mut best_cost = sample_count / if weak_gain { 1000 } else { 100 };
    let maximum_occupancy = if weak_gain { 99 } else { 96 };
    let mut points = Vec::<(i32, u16)>::new();
    let mut guesses = Vec::new();
    // Consecutive occupied levels near zero provide an initial slope. Reject
    // discontinuous fits before considering increasingly distant levels.
    for w in [32usize, 64, 128, 256, 512, 1024, 2048] {
        let center = &counts[32768 - w..=32768 + w];
        let occupied = center.iter().filter(|&&v| v != 0).count();
        if occupied < 24
            || occupied * 100 > maximum_occupancy * center.len()
            || (weak_gain && (center.len() - occupied < 3 || occupied * 100 <= 96 * center.len()))
            || occupied * 100 < 53 * center.len()
        {
            continue;
        }
        let zero = center[..w].iter().filter(|&&v| v != 0).count() as i32;
        let values: Vec<i32> = center
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(i, _)| i as i32 - w as i32)
            .collect();
        let mut regression = Line::default();
        for (i, &y) in values.iter().enumerate() {
            regression.add((i as i32 - zero) as f64, y as f64);
        }
        let Some((mut g, mut c)) = regression.fit() else {
            continue;
        };
        if (weak_gain && !(1.015..1.075).contains(&g))
            || !(1.0001..1.98).contains(&g)
            || values
                .iter()
                .enumerate()
                .any(|(i, &y)| (g * (i as i32 - zero) as f64 + c - y as f64).abs() > 0.57)
        {
            continue;
        }
        if points.is_empty() {
            points = counts
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(y, &n)| (y as i32 - 32768, n))
                .collect();
        }
        if weak_gain {
            // Retain the narrowest range that explains every consecutive level.
            // Missing sampled bins, clipping and nonzero corrections can invalidate a window.
            let mut range = ((ONE * 1015 + 999) / 1000, (ONE * 1075 - 1) / 1000);
            if values
                .iter()
                .enumerate()
                .all(|(i, &y)| constrain_gain(&mut range, i as i64 - i64::from(zero), y))
                && grid.is_none_or(|(lo, hi)| range.1 - range.0 < hi - lo)
            {
                grid = Some(range);
            }
        }
        for extent in [2048i32, 4096, 8192, 16384, 32768] {
            let mut line = Line::default();
            let mut bad = false;
            for &(v, _) in &points {
                if v.abs() >= extent {
                    continue;
                }
                let y = f64::from(v);
                let x = ((y - c) / g).round();
                if (g * x + c - y).abs() > 0.70 {
                    bad = true;
                    break;
                }
                line.add(x, y);
            }
            if bad {
                break;
            }
            let Some((ng, nc)) = line.fit() else { break };
            if (ng - g).abs() > 0.01 {
                break;
            }
            g = ng;
            c = nc;
        }
        // Measure candidate slopes against the integer reconstruction law used on disk.
        let base = (g * ONE as f64).round() as i64;
        for delta in [0, -4, 4, -16, 16, -64, 64] {
            let v = base + delta;
            if guesses.contains(&v) {
                continue;
            }
            guesses.push(v);
            let Some(model) = Gain::new(v) else { continue };
            if let Some(cost) = exception_count_below(model, &points, best_cost) {
                best_cost = cost;
                best = Some(model);
                if cost == 0 {
                    return best;
                }
            }
        }
    }
    best.or_else(|| exact_weak_gain(&points, grid?, best_cost))
}

#[cfg(tola_archive)]
fn fit(counts: &[u16], sample_count: usize, weak_gain: bool) -> Option<Gain> {
    let mut best = None;
    let mut grid = None;
    // A small gain removes less information per sample, so allow fewer exceptions.
    let mut best_cost = sample_count / if weak_gain { 1000 } else { 100 };
    let maximum_occupancy = if weak_gain { 99 } else { 96 };
    let mut points = Vec::<(i32, u16)>::new();
    let mut guesses = Vec::new();
    // Consecutive occupied levels near zero provide an initial slope. Reject
    // discontinuous fits before considering increasingly distant levels.
    for w in [32usize, 64, 128, 256, 512, 1024, 2048] {
        let center = &counts[32768 - w..=32768 + w];
        let occupied = center.iter().filter(|&&v| v != 0).count();
        if occupied < 24
            || occupied * 100 > maximum_occupancy * center.len()
            || (weak_gain && (center.len() - occupied < 3 || occupied * 100 <= 96 * center.len()))
            || occupied * 100 < 53 * center.len()
        {
            continue;
        }
        let zero = center[..w].iter().filter(|&&v| v != 0).count() as i32;
        let values: Vec<i32> = center
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(i, _)| i as i32 - w as i32)
            .collect();
        let mut regression = Line::default();
        for (i, &y) in values.iter().enumerate() {
            regression.add((i as i32 - zero) as f64, y as f64);
        }
        let Some((mut g, mut c)) = regression.fit() else {
            continue;
        };
        if (weak_gain && !(1.015..1.075).contains(&g))
            || !(1.0001..1.98).contains(&g)
            || values
                .iter()
                .enumerate()
                .any(|(i, &y)| (g * (i as i32 - zero) as f64 + c - y as f64).abs() > 0.57)
        {
            continue;
        }
        if points.is_empty() {
            points = counts
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .map(|(y, &n)| (y as i32 - 32768, n))
                .collect();
        }
        if weak_gain {
            // Retain the narrowest range that explains every consecutive level.
            // Missing sampled bins, clipping and nonzero corrections can invalidate a window.
            let mut range = ((ONE * 1015 + 999) / 1000, (ONE * 1075 - 1) / 1000);
            if values
                .iter()
                .enumerate()
                .all(|(i, &y)| constrain_gain(&mut range, i as i64 - i64::from(zero), y))
                && grid.is_none_or(|(lo, hi)| range.1 - range.0 < hi - lo)
            {
                grid = Some(range);
            }
        }
        for extent in [2048i32, 4096, 8192, 16384, 32768] {
            let mut line = Line::default();
            let mut bad = false;
            for &(v, _) in &points {
                if v.abs() >= extent {
                    continue;
                }
                let y = f64::from(v);
                let x = ((y - c) / g).round();
                if (g * x + c - y).abs() > 0.70 {
                    bad = true;
                    break;
                }
                line.add(x, y);
            }
            if bad {
                break;
            }
            let Some((ng, nc)) = line.fit() else { break };
            if (ng - g).abs() > 0.01 {
                break;
            }
            g = ng;
            c = nc;
        }
        // Measure candidate slopes against the integer reconstruction law used on disk.
        let base = (g * ONE as f64).round() as i64;
        for delta in [0, -4, 4, -16, 16, -64, 64] {
            // Centered bins have an intercept near zero. Other bins
            // keep the original floor law. Every packet still verifies the
            // exact inverse and charges any exceptions to the payload.
            let v = (base + delta) | if c.abs() < 0.3 { NEAREST } else { 0 };
            if guesses.contains(&v) {
                continue;
            }
            guesses.push(v);
            let Some(model) = Gain::new(v) else { continue };
            if let Some(cost) = exception_count_below(model, &points, best_cost) {
                best_cost = cost;
                best = Some(model);
                if cost == 0 {
                    return best;
                }
            }
        }
    }
    best.or_else(|| exact_weak_gain(&points, grid?, best_cost))
}
fn varint(bytes: &mut Vec<u8>, mut n: u32) {
    while n >= 128 {
        bytes.push(n as u8 | 128);
        n >>= 7;
    }
    bytes.push(n as u8);
}
fn read_varint(p: &mut &[u8]) -> Result<u32> {
    let mut n = 0;
    for shift in [0, 7, 14] {
        let v = take(p, 1)?[0];
        n |= u32::from(v & 127) << shift;
        if v < 128 {
            return Ok(n);
        }
    }
    Err("invalid amplitude map position")
}
#[cfg(not(tola_archive))]
pub(crate) fn apply(gain: Gain, left: &mut [i32], right: &mut [i32]) -> Option<Vec<u8>> {
    #[cfg(target_arch = "x86_64")]
    if left.len() >= 8 && left.len() == right.len() && is_x86_feature_detected!("avx2") {
        // Both lanes are signed-16 PCM when a digital gain is available.
        return unsafe { paired::apply(gain, left, right) };
    }
    apply_scalar(gain, left, right)
}
#[cfg(tola_archive)]
pub(crate) fn apply(gain: Gain, left: &mut [i32], right: &mut [i32]) -> Option<Vec<u8>> {
    #[cfg(target_arch = "x86_64")]
    if !gain.nearest()
        && left.len() >= 8
        && left.len() == right.len()
        && is_x86_feature_detected!("avx2")
    {
        // Both lanes are signed-16 PCM when a digital gain is available.
        return unsafe { paired::apply(gain, left, right) };
    }
    apply_scalar(gain, left, right)
}
fn apply_scalar(gain: Gain, left: &mut [i32], right: &mut [i32]) -> Option<Vec<u8>> {
    let mut exc = Vec::new();
    let mut next = 0;
    let limit = left.len() / 64 + 8;
    for (i, x) in left
        .iter()
        .zip(right.iter())
        .flat_map(|(&a, &b)| [a, b])
        .enumerate()
    {
        let e = x - gain.expand(gain.latent(x));
        if e != 0 {
            if e.abs() != 1 || exc.len() >= limit {
                return None;
            }
            varint(&mut exc, (((i - next) * 2) + usize::from(e > 0)) as u32);
            next = i + 1;
        }
    }
    for v in left.iter_mut().chain(right) {
        *v = gain.latent(*v);
    }
    let mut header = Vec::with_capacity(6 + exc.len());
    header.extend_from_slice(&(gain.fixed as u32).to_le_bytes());
    header.extend_from_slice(&(exc.len() as u16).to_le_bytes());
    header.extend(exc);
    Some(header)
}
/// The encoder stops before appending a new correction at count/64 + 8 bytes.
/// One final delta can occupy up to three more bytes.
pub(crate) fn exception_limit(frames: usize) -> usize {
    frames / 64 + 11
}

pub(crate) struct Map {
    gain: Gain,
    errors: Vec<(usize, i32)>,
    cursor: usize,
}
impl Map {
    pub(crate) fn read(p: &mut &[u8], count: usize, fmt: Format) -> Result<Self> {
        if fmt.width != 2 || fmt.channels != 2 {
            return Err("invalid amplitude map format");
        }
        let gain = Gain::new(i64::from(u32::from_le_bytes(
            take(p, 4)?.try_into().unwrap(),
        )))
        .ok_or("invalid amplitude gain")?;
        let n = u16::from_le_bytes(take(p, 2)?.try_into().unwrap()) as usize;
        if n > exception_limit(count) {
            return Err("oversized amplitude exception list");
        }
        let mut sec = take(p, n)?;
        let mut next = 0;
        let mut errors = Vec::new();
        while !sec.is_empty() {
            let x = read_varint(&mut sec)?;
            let at = next + (x >> 1) as usize;
            if at >= count * 2 {
                return Err("invalid amplitude exception position");
            }
            errors.push((at, if x & 1 != 0 { 1 } else { -1 }));
            next = at + 1;
        }
        Ok(Self {
            gain,
            errors,
            cursor: 0,
        })
    }
    pub(crate) fn expand(&mut self, bytes: &mut [u8], start: usize) -> Result<()> {
        if !bytes.len().is_multiple_of(2) {
            return Err("unaligned amplitude samples");
        }
        let mut offset = 0;
        while let Some(&(position, delta)) = self.errors.get(self.cursor) {
            let index = position
                .checked_sub(start)
                .ok_or("misordered amplitude exceptions")?
                * 2;
            if index >= bytes.len() {
                break;
            }
            self.gain.expand_uncorrected(&mut bytes[offset..index])?;
            let b = &mut bytes[index..index + 2];
            let exact = self
                .gain
                .expand(i32::from(i16::from_le_bytes([b[0], b[1]])))
                + delta;
            b.copy_from_slice(
                &i16::try_from(exact)
                    .map_err(|_| "invalid reconstructed amplitude")?
                    .to_le_bytes(),
            );
            self.cursor += 1;
            offset = index + 2;
        }
        self.gain.expand_uncorrected(&mut bytes[offset..])
    }
}

#[cfg(tola_file)]
impl Map {
    pub(super) fn window(&mut self, bytes: &mut [u8], start: usize) -> Result<()> {
        self.cursor = self.errors.partition_point(|&(pos, _)| pos < start);
        self.expand(bytes, start)
    }
}
