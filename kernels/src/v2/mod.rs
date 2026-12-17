mod adapt;
mod ans;
mod lifting;
mod lpc;
mod period;
pub(crate) mod tracking;
use crate::{
    Result,
    bits::{Reader, Writer},
    entropy, sample,
    wave::Format,
};
use lpc::Filter;

fn fold(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}
fn unfold(x: u32) -> i32 {
    (x >> 1) as i32 ^ -((x & 1) as i32)
}
fn take<'a>(p: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (a, b) = p.split_at_checked(n).ok_or("truncated TOLA payload")?;
    *p = b;
    Ok(a)
}

fn encode_lane(x: &[i32]) -> Vec<u8> {
    if x.iter().all(|&v| v == x[0]) {
        let mut out = vec![250];
        out.extend_from_slice(&x[0].to_le_bytes());
        return out;
    }
    let zeros = x.iter().fold(0, |a, &b| a | b).trailing_zeros().min(24);
    let scaled: Vec<_>;
    let x = if zeros > 0 {
        scaled = x.iter().map(|v| v >> zeros).collect();
        &scaled[..]
    } else {
        x
    };
    let mut filter = lpc::refine(x, lpc::choose(x, false), false);
    filter.compact(x);
    let residuals = filter.residuals(x);
    let (mut data, mut flags) = pack(&residuals);
    if let Some((lag, gain, e)) = period::fit(&residuals, true) {
        let (candidate, f) = pack(&e);
        if candidate.len() + 4 < data.len() {
            data = lag.to_le_bytes().to_vec();
            data.extend_from_slice(&gain.to_le_bytes());
            data.extend(candidate);
            flags = f | 64;
        }
    }
    {
        let e = adapt::encode(&residuals);
        let (candidate, f) = pack(&e);
        if candidate.len() < data.len() {
            data = candidate;
            flags = f | 32;
        }
    }
    let taps = filter.tap_bytes();
    let compressed = taps.len() + 1 < filter.taps.len() * 2;
    let mut out = vec![
        filter.taps.len() as u8,
        filter.shift | flags,
        zeros as u8 | (u8::from(compressed) << 7),
    ];
    if compressed {
        out.push(taps.len() as u8);
        out.extend(taps);
    } else {
        for c in filter.taps {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out.extend(data);
    out
}

fn pack(residuals: &[u32]) -> (Vec<u8>, u8) {
    let ans = ans::encode(residuals);
    if residuals.len() >= 256 && residuals.iter().take(64).any(|&x| x > 4) {
        return (ans, 144);
    }
    let mut bits = Writer::default();
    entropy::write(&mut bits, residuals, true);
    let data = bits.finish();
    if ans.len() < data.len() {
        (ans, 144)
    } else {
        (data, 0)
    }
}

fn decode_lane(mut p: &[u8], count: usize, bound: i32) -> Result<Vec<i32>> {
    let tag = take(&mut p, 1)?[0];
    if tag == 250 {
        let value = i32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap());
        if !p.is_empty() || value.unsigned_abs() > bound as u32 {
            return Err("invalid constant");
        }
        return Ok(vec![value; count]);
    }
    if tag > 64 {
        return Err("invalid LPC order");
    }
    let flags = take(&mut p, 2)?;
    let shift = flags[0] & 15;
    let zeros = flags[1] & 63;
    if shift > 14 || zeros > 24 {
        return Err("invalid filter scale");
    }
    let taps = if flags[1] & 128 != 0 {
        let n = usize::from(take(&mut p, 1)?[0]);
        let mut r = Reader {
            pos: 0,
            bytes: take(&mut p, n)?,
        };
        let mut taps = vec![0i16; usize::from(tag)];
        for g in taps.chunks_mut(8) {
            let k = r.get(5)?;
            if k > 16 {
                return Err("invalid tap width");
            }
            for c in g {
                *c = unfold(r.get(k)?) as i16;
            }
        }
        r.finish()?;
        taps
    } else {
        take(&mut p, 2 * usize::from(tag))?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect()
    };
    let lag = if flags[0] & 64 != 0 {
        let l = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap());
        let g = i16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap());
        Some((l, g))
    } else {
        None
    };
    let filter = Filter { taps, shift };
    if flags[1] & 64 != 0 || !matches!(flags[0] & 144, 0 | 144) || flags[0] & 96 == 96 {
        return Err("invalid residual flags");
    }
    let mut errors = if flags[0] & 128 != 0 {
        ans::decode(p, count)?
    } else {
        let mut bits = Reader { bytes: p, pos: 0 };
        let mut e = vec![0; count];
        entropy::read(&mut bits, &mut e)?;
        bits.finish()?;
        e
    };
    if flags[0] & 32 != 0 {
        adapt::restore(&mut errors)?;
    }
    if let Some((l, g)) = lag {
        period::restore(&mut errors, usize::from(l), g)?;
    }
    let mut out: Vec<_> = errors.into_iter().map(unfold).collect();
    filter.restore(&mut out, bound >> zeros)?;
    for s in &mut out {
        *s <<= zeros;
    }
    Ok(out)
}

fn stereo_payload(first: &[u8], second: &[u8], coeff: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + 2 * coeff.len() + first.len() + second.len());
    for &c in coeff {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&(first.len() as u16).to_le_bytes());
    out.extend_from_slice(first);
    out.extend_from_slice(second);
    out
}

fn stereo_score(x: &[i32]) -> f64 {
    // The leaf coder divides out common low zero bits. Score the residual
    // in the same units, including on 24-bit containers carrying 16-bit PCM.
    let bits = x.iter().fold(0, |u, &v| u | v).trailing_zeros().min(24);
    let unit = f64::from(1 << bits);
    x.chunks(128)
        .map(|g| {
            let e: u64 = (2..g.len())
                .step_by(8)
                .map(|i| u64::from((g[i] - 2 * g[i - 1] + g[i - 2]).unsigned_abs()))
                .sum();
            g.len() as f64 * (1.0 + e as f64 / (unit * g.len().div_ceil(8) as f64)).log2()
        })
        .sum()
}
// Rank reversible stereo bases on a cheap probe, then pay the full fitting
// cost only for surviving bases. Shared channel representations are coded once.
fn scout_stereo(left: Vec<i32>, right: Vec<i32>, pcm: &[u8]) -> (u8, Vec<u8>) {
    let side: Vec<_> = left.iter().zip(&right).map(|(a, b)| a - b).collect();
    let mid: Vec<_> = right.iter().zip(&side).map(|(r, s)| r + (s >> 1)).collect();
    let mut lanes = vec![left, right, mid, side];
    let mut coeff = Vec::new();
    for (a, b) in [(0, 1), (1, 0)] {
        let c = lifting::fit_cross(&lanes[a], &lanes[b]);
        let z = lanes[b]
            .iter()
            .zip(lifting::cross_prediction(&lanes[a], &c))
            .map(|(y, p)| y - p)
            .collect();
        lanes.push(z);
        coeff.push(c);
    }
    let score: Vec<_> = lanes.iter().map(|x| stereo_score(x)).collect();
    let mut choices = [
        (1, 0, 1),
        (2, 2, 3),
        (3, 0, 3),
        (4, 1, 3),
        (5, 0, 4),
        (6, 1, 5),
    ];
    let estimate =
        |(id, a, b): (u8, usize, usize)| score[a] + score[b] + if id >= 5 { 112.0 } else { 0.0 };
    choices.sort_by(|a, b| estimate(*a).total_cmp(&estimate(*b)));
    let top = estimate(choices[0]);
    let mut cached: [Option<Vec<u8>>; 6] = Default::default();
    let mut best = (0, pcm.to_vec());
    let breadth = 2;
    for &(mode, a, b) in &choices[..breadth] {
        if estimate((mode, a, b)) > top + 0.35 * lanes[0].len() as f64 {
            break;
        }
        for j in [a, b] {
            cached[j].get_or_insert_with(|| encode_lane(&lanes[j]));
        }
        let c: &[i16] = if mode >= 5 {
            &coeff[usize::from(mode - 5)]
        } else {
            &[]
        };
        let a = cached[a].as_ref().unwrap();
        let b = cached[b].as_ref().unwrap();
        if 2 + 2 * c.len() + a.len() + b.len() < best.1.len() {
            best = (mode, stereo_payload(a, b, c));
        }
    }
    best
}

pub fn encode_frame(format: Format, pcm: &[u8]) -> (u8, Vec<u8>) {
    let width = usize::from(format.width);
    let mut left = Vec::with_capacity(pcm.len() / format.stride());
    let mut right = Vec::with_capacity(left.capacity());
    for frame in pcm.chunks_exact(format.stride()) {
        left.push(sample(&frame[..width]));
        if format.channels == 2 {
            right.push(sample(&frame[width..]));
        }
    }
    if format.channels == 2 {
        return scout_stereo(left, right, pcm);
    }
    let lane = encode_lane(&left);
    if lane.len() < pcm.len() {
        (1, lane)
    } else {
        (0, pcm.to_vec())
    }
}

pub fn decode_frame(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mode: u8,
    mut p: &[u8],
) -> Result<()> {
    if mode == 0 {
        if p.len() != count * format.stride() {
            return Err("invalid raw TOLA frame");
        }
        out.extend_from_slice(p);
        return Ok(());
    }
    let limit = 1i32 << (format.width * 8 - 1);
    if format.channels == 1 {
        if mode != 1 {
            return Err("invalid mono mode");
        }
        let lane = decode_lane(p, count, limit)?;
        if lane.iter().any(|&v| v >= limit) {
            return Err("invalid reconstructed mono sample");
        }
        for v in lane {
            out.extend_from_slice(&v.to_le_bytes()[..usize::from(format.width)]);
        }
        return Ok(());
    }
    if !(1..=6).contains(&mode) {
        return Err("invalid stereo mode");
    }
    let mut c = [0i16; lifting::CROSS];
    if mode >= 5 {
        for v in &mut c {
            *v = i16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap());
        }
    }
    let len = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap()) as usize;
    let a = decode_lane(take(&mut p, len)?, count, limit)?;
    // The cross predictor saturates to 25 signed bits, including for 16-bit inputs.
    let bound = if mode >= 5 {
        limit + (1 << 24)
    } else {
        2 * limit
    };
    let mut b = decode_lane(p, count, bound)?;
    if matches!(mode, 5 | 6) {
        for (y, pred) in b.iter_mut().zip(lifting::cross_prediction(&a, &c)) {
            *y += pred;
        }
    }
    write_stereo(out, format, mode, 0, &a, &b)
}

#[inline(always)]
fn inverse_stereo<const MODE: u8>(x: i32, y: i32) -> (i32, i32) {
    match MODE {
        1 => (x, y),
        2 => {
            let r = x - (y >> 1);
            (r + y, r)
        }
        3 => (x, x - y),
        4 => (x + y, x),
        6 => (y, x),
        _ => unreachable!(),
    }
}

fn write_stereo(
    out: &mut Vec<u8>,
    format: Format,
    mode: u8,
    shift: u8,
    a: &[i32],
    b: &[i32],
) -> Result<()> {
    let limit = 1i32 << (format.width * 8 - 1 - shift);
    let start = out.len();
    out.resize(start + a.len() * format.stride(), 0);
    let dst = &mut out[start..];
    macro_rules! interleave {
        ($width:literal,$inverse:expr) => {{
            let mut high = 0u32;
            for ((&x, &y), dst) in a.iter().zip(b).zip(dst.as_chunks_mut::<{ 2 * $width }>().0) {
                let (l, r): (i32, i32) = $inverse(x, y);
                high |= ((l + limit) | (r + limit)) as u32;
                dst[..$width].copy_from_slice(&(l << shift).to_le_bytes()[..$width]);
                dst[$width..].copy_from_slice(&(r << shift).to_le_bytes()[..$width]);
            }
            if high >= 2 * limit as u32 {
                return Err("invalid reconstructed stereo sample");
            }
        }};
    }
    macro_rules! by_width {
        ($inverse:expr) => {
            if format.width == 2 {
                interleave!(2, $inverse)
            } else {
                interleave!(3, $inverse)
            }
        };
    }
    match mode {
        1 | 5 => by_width!(inverse_stereo::<1>),
        2 => by_width!(inverse_stereo::<2>),
        3 => by_width!(inverse_stereo::<3>),
        4 => by_width!(inverse_stereo::<4>),
        6 => by_width!(inverse_stereo::<6>),
        _ => unreachable!(),
    }
    Ok(())
}
