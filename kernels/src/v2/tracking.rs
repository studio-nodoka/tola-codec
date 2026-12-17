#[cfg(target_arch = "x86_64")]
mod lookahead;
// Per-packet stereo prediction, residual coding and PCM reconstruction.
pub(crate) mod amplitude;
pub(crate) mod conditional;
#[cfg(tola_file)]
mod delayed;
pub(crate) mod entry;
mod fold;
pub(crate) mod regional;
use conditional::Prediction;
use lpc::Precision;
#[cfg(any(unix, windows))]
pub(crate) mod ingest;
mod local_stereo;
mod mixed;
mod motifs;
#[cfg(target_arch = "x86_64")]
mod pcm16;
#[cfg(target_arch = "x86_64")]
mod pcm24;
mod predict;
#[cfg(target_arch = "x86_64")]
pub(crate) mod quad;
mod refinement;
#[cfg(not(tola_live))]
mod routed;
mod shear;
use super::{
    lpc::{self, Filter},
    take, unfold,
};
use crate::{
    Result,
    bits::{Reader, Writer},
    sample,
    wave::Format,
};
const SUBFRAMES: usize = 8192;

pub(crate) fn encode_with_policy(
    format: Format,
    pcm: &[u8],
    policy: Prediction,
    gain: Option<amplitude::Gain>,
) -> (u8, Vec<u8>) {
    if let Some((mode, payload)) = track_pcm(format, pcm, policy, gain) {
        return if payload.len() < pcm.len() {
            (mode, payload)
        } else {
            (0, pcm.to_vec())
        };
    }
    encode_untracked(format, pcm)
}

fn encode_untracked(format: Format, pcm: &[u8]) -> (u8, Vec<u8>) {
    let mut out = Vec::new();
    for chunk in pcm.chunks(SUBFRAMES * format.stride()) {
        let (mode, payload) = super::encode_frame(format, chunk);
        out.push(mode);
        out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
        out.extend(payload);
    }
    if out.len() < pcm.len() {
        (1, out)
    } else {
        (0, pcm.to_vec())
    }
}

pub(crate) fn decode_packet(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mode: u8,
    body: &[u8],
) -> Result<()> {
    let (prediction, inner) = match (format.channels, mode) {
        (_, 0 | 1) => return decode_group(out, format, count, mode, body),
        (1, 14 | 15) => return restore_mono(out, format, count, body, mode == 15),
        #[cfg(not(tola_live))]
        (2, 56..=58) => (Prediction::RoutedOnly, mode - 56 + 14),
        (2, 62..=64) => (Prediction::Independent, mode - 62 + 14),
        _ => return Err("invalid packet mode for channel count"),
    };
    #[cfg(tola_file)]
    let padded = if (8192..fold::COUNT).contains(&count) {
        fold::COUNT
    } else {
        count
    };
    #[cfg(not(tola_file))]
    let padded = count;

    let mut body = body;
    #[cfg(tola_file)]
    if padded == fold::COUNT {
        read_checks(&mut body)?;
    }
    let mut gain = if inner == 16 {
        Some(amplitude::Map::read(&mut body, padded, format)?)
    } else {
        None
    };
    let start = out.len();
    restore_selected(out, format, padded, body, inner == 15, prediction)?;
    if let Some(map) = &mut gain {
        map.expand(&mut out[start..], 0)?;
    }
    #[cfg(tola_file)]
    if padded != count {
        let cut = start + count * format.stride();
        if out.get(cut..).is_none_or(|s| s.iter().any(|&v| v != 0)) {
            return Err("invalid final padding");
        }
        out.truncate(cut);
    }
    Ok(())
}

fn decode_group(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mode: u8,
    mut p: &[u8],
) -> Result<()> {
    match mode {
        0 => super::decode_frame(out, format, count, 0, p),
        1 => {
            let mut remaining = count;
            while remaining > 0 {
                let n = remaining.min(SUBFRAMES);
                let header = take(&mut p, 3)?;
                let size = u16::from_le_bytes([header[1], header[2]]) as usize;
                if size > n * format.stride() {
                    return Err("oversized tracking subframe");
                }
                super::decode_frame(out, format, n, header[0], take(&mut p, size)?)?;
                remaining -= n;
            }
            if !p.is_empty() {
                return Err("trailing tracking subframes");
            }
            Ok(())
        }
        _ => Err("invalid residual packet"),
    }
}

fn encode_range(out: &mut Vec<u8>, mut values: Vec<i32>) -> Option<()> {
    mixed::joint::encode(&mut values, out)
}
fn decode_range(data: &[u8], count: usize) -> Result<Vec<i32>> {
    let mut values = vec![0; count];
    mixed::joint::decode_into(data, &mut values)?;
    Ok(values)
}

fn write_model(filter: &Filter, trim: u8) -> Vec<u8> {
    let packed = filter.tap_bytes();
    let mut header = vec![trim, filter.taps.len() as u8, filter.shift];
    if packed.len() + 1 < filter.taps.len() * 2 {
        header[2] |= 128;
        header.push(packed.len() as u8);
        header.extend(packed);
    } else {
        for &c in &filter.taps {
            header.extend_from_slice(&c.to_le_bytes());
        }
    }
    header
}

fn read_model(p: &mut &[u8]) -> Result<(Filter, u8)> {
    let header = take(p, 3)?;
    let (trim, n, shift) = (header[0], usize::from(header[1]), header[2] & 127);
    if trim > 24 || n > 64 || shift > 14 {
        return Err("invalid tracking filter");
    }
    let mut taps = vec![0i16; n];
    if header[2] & 128 != 0 {
        let len = usize::from(take(p, 1)?[0]);
        let mut reader = Reader {
            bytes: take(p, len)?,
            pos: 0,
        };
        for group in taps.chunks_mut(8) {
            let width = reader.get(5)?;
            if width > 16 {
                return Err("invalid tracking tap width");
            }
            for tap in group {
                *tap = unfold(reader.get(width)?) as i16;
            }
        }
        reader.finish()?;
    } else {
        for tap in &mut taps {
            *tap = i16::from_le_bytes(take(p, 2)?.try_into().unwrap());
        }
    }
    Ok((Filter { taps, shift }, trim))
}

#[cfg(tola_file)]
fn prepare_lane(
    mut channel: Vec<i32>,
    wide: bool,
    stereo: bool,
    delays: &[usize],
    folded: bool,
    precision: Precision,
) -> (Vec<u8>, Vec<i32>) {
    let fitted = stereo.then(|| lpc::sparse_front(&channel, precision));
    // One odd sample fixes the common shift at zero for the whole lane.
    let mut grid = 0;
    for chunk in channel.chunks(64) {
        grid |= chunk.iter().fold(0, |bits, &sample| bits | sample);
        if grid & 1 != 0 {
            break;
        }
    }
    let trim = grid.trailing_zeros().min(24);
    if trim != 0 {
        for s in &mut channel {
            *s >>= trim;
        }
    }
    let (filter, mut errors) = {
        let mut filter = fitted.unwrap_or_else(|| lpc::quick_front(&channel));
        if precision != Precision::HighRate {
            filter.compact_precision(9, true);
        }
        let span = if folded {
            fold::RUN
        } else {
            channel.len().max(1)
        };
        for run in channel.chunks_mut(span) {
            filter.subtract_in_place(run, !wide);
            if folded {
                for j in (2..filter.taps.len()).rev() {
                    run[j] -= run[j - 1];
                }
            }
        }
        (filter, channel)
    };
    let mut model = write_model(&filter, trim as u8);
    if folded {
        separate_level(&mut errors, wide, &mut model);
    }
    {
        if stereo {
            motifs::encode_pool(&mut errors, &mut model, delays);
        } else {
            motifs::encode(&mut errors, &mut model);
        }
    }
    if wide {
        // Fit on the original samples. Adapt on the high part of the FIR
        // innovation so full-depth inputs stay in the same numerical range
        // as CD audio. Transmit every omitted bit before the entropy stream.
        let peak = refinement::peak(&errors);
        let keep = if folded {
            18
        } else {
            precision.residual_bits()
        };
        let bits = (32 - peak.leading_zeros()).saturating_sub(keep);
        model.push(bits as u8);
        if bits > 0 {
            refinement::split(&mut errors, bits, &mut model);
        }
    }
    (model, errors)
}

#[cfg(tola_archive)]
fn prepare_lane(
    mut channel: Vec<i32>,
    wide: bool,
    stereo: bool,
    delays: &[usize],
    folded: bool,
    precision: Precision,
) -> (Vec<u8>, Vec<i32>) {
    let fitted = stereo.then(|| lpc::sparse_front(&channel, precision));
    // One odd sample fixes the common shift at zero for the whole lane.
    let mut grid = 0;
    for chunk in channel.chunks(64) {
        grid |= chunk.iter().fold(0, |bits, &sample| bits | sample);
        if grid & 1 != 0 {
            break;
        }
    }
    let trim = grid.trailing_zeros().min(24);
    if trim != 0 {
        for s in &mut channel {
            *s >>= trim;
        }
    }
    let (filter, mut errors) = {
        let mut filter = fitted.unwrap_or_else(|| lpc::quick_front(&channel));
        if precision != Precision::HighRate {
            filter.compact_precision(9, true);
        }
        let span = if folded {
            fold::RUN
        } else {
            channel.len().max(1)
        };
        for run in channel.chunks_mut(span) {
            filter.subtract_in_place(run, !wide);
        }
        (filter, channel)
    };
    let mut model = write_model(&filter, trim as u8);
    {
        if stereo {
            motifs::encode_pool(&mut errors, &mut model, delays);
        } else {
            motifs::encode(&mut errors, &mut model);
        }
    }
    if wide {
        // Fit on the original samples. Adapt on the high part of the FIR
        // innovation so full-depth inputs stay in the same numerical range
        // as CD audio. Transmit every omitted bit before the entropy stream.
        let peak = errors.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        let keep = if folded {
            18
        } else {
            precision.residual_bits()
        };
        let bits = (32 - peak.leading_zeros()).saturating_sub(keep);
        model.push(bits as u8);
        if bits > 0 {
            refinement::split(&mut errors, bits, &mut model);
        }
    }
    (model, errors)
}

#[cfg(tola_live)]
fn prepare_lane(
    mut channel: Vec<i32>,
    wide: bool,
    stereo: bool,
    delays: &[usize],
    folded: bool,
    precision: Precision,
) -> (Vec<u8>, Vec<i32>) {
    let fitted = stereo.then(|| lpc::sparse_front(&channel, precision));
    // One odd sample fixes the common shift at zero for the whole lane.
    let mut grid = 0;
    for chunk in channel.chunks(64) {
        grid |= chunk.iter().fold(0, |bits, &sample| bits | sample);
        if grid & 1 != 0 {
            break;
        }
    }
    let trim = grid.trailing_zeros().min(24);
    if trim != 0 {
        for s in &mut channel {
            *s >>= trim;
        }
    }
    let (filter, mut errors) = {
        let mut filter = fitted.unwrap_or_else(|| lpc::quick_front(&channel));
        if precision != Precision::HighRate {
            filter.compact_precision(9, true);
        }
        let span = if folded {
            fold::RUN
        } else {
            channel.len().max(1)
        };
        for run in channel.chunks_mut(span) {
            filter.subtract_in_place(run, !wide);
            if folded {
                for i in (2..filter.taps.len().min(run.len())).rev() {
                    run[i] = run[i].wrapping_sub(run[i - 1]);
                }
            }
        }
        (filter, channel)
    };
    let mut model = write_model(&filter, trim as u8);
    {
        if stereo {
            motifs::encode_pool(&mut errors, &mut model, delays);
        } else {
            motifs::encode(&mut errors, &mut model);
        }
    }
    if wide {
        // Fit on the original samples. Adapt on the high part of the FIR
        // innovation so full-depth inputs stay in the same numerical range
        // as CD audio. Transmit every omitted bit before the entropy stream.
        let peak = errors.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        let keep = if folded {
            18
        } else {
            precision.residual_bits()
        };
        let bits = (32 - peak.leading_zeros()).saturating_sub(keep);
        model.push(bits as u8);
        if bits > 0 {
            refinement::split(&mut errors, bits, &mut model);
        }
    }
    (model, errors)
}

// Score the four candidate channels without allocating unselected mid/side lanes.
fn stereo_basis(left: &[i32], right: &[i32]) -> u8 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the runtime check enables AVX2 for this arithmetic loop.
        return unsafe { stereo_basis_avx2(left, right) };
    }
    stereo_basis_inner(left, right)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stereo_basis_avx2(left: &[i32], right: &[i32]) -> u8 {
    stereo_basis_inner(left, right)
}
#[inline(always)]
fn stereo_basis_inner(left: &[i32], right: &[i32]) -> u8 {
    let sample_stride = if left.len() > 4096 { 16 } else { 8 };
    let lanes = |l: i32, r: i32| {
        let s = l - r;
        [l, r, r + (s >> 1), s]
    };
    let mut union = [0i32; 4];
    for (&l, &r) in left.iter().zip(right) {
        for (u, v) in union.iter_mut().zip(lanes(l, r)) {
            *u |= v;
        }
        if union.iter().all(|u| u & 1 != 0) {
            break;
        }
    }
    let units = union.map(|u| f64::from(1 << u.trailing_zeros().min(24)));
    let mut scores = [0.; 4];
    let mut products = [1.0f64; 4];
    let mut batch = 0usize;
    for (l, r) in left.chunks(128).zip(right.chunks(128)) {
        let mut errors = [0u64; 4];
        for i in (2..l.len()).step_by(sample_stride) {
            let a = lanes(l[i - 2], r[i - 2]);
            let b = lanes(l[i - 1], r[i - 1]);
            let c = lanes(l[i], r[i]);
            for j in 0..4 {
                errors[j] += u64::from((c[j] - 2 * b[j] + a[j]).unsigned_abs());
            }
        }
        if l.len() == 128 {
            for j in 0..4 {
                products[j] *=
                    1.0 + errors[j] as f64 / (units[j] * 128usize.div_ceil(sample_stride) as f64);
            }
            batch += 1;
            if batch == 16 {
                for j in 0..4 {
                    scores[j] += 128.0 * products[j].log2();
                }
                products = [1.0; 4];
                batch = 0;
            }
        } else {
            for j in 0..4 {
                scores[j] += l.len() as f64
                    * (1.0
                        + errors[j] as f64 / (units[j] * l.len().div_ceil(sample_stride) as f64))
                        .log2();
            }
        }
    }
    if batch > 0 {
        for j in 0..4 {
            scores[j] += 128.0 * products[j].log2();
        }
    }
    [(1, 0, 1), (2, 2, 3), (3, 0, 3), (4, 1, 3)]
        .into_iter()
        .min_by(|&(_, a, b), &(_, c, d)| {
            (scores[a] + scores[b]).total_cmp(&(scores[c] + scores[d]))
        })
        .unwrap()
        .0
}

fn track_pcm(
    format: Format,
    pcm: &[u8],
    policy: Prediction,
    gain: Option<amplitude::Gain>,
) -> Option<(u8, Vec<u8>)> {
    let (shift, wide, left, right) = split_pcm_lanes(format, pcm);
    track_lanes(format, policy, shift, wide, left, right, gain)
}

#[cfg(tola_file)]
fn split_pcm_lanes(format: Format, pcm: &[u8]) -> (u32, bool, Vec<i32>, Vec<i32>) {
    if format.channels == 2 && matches!(format.width, 2 | 3) {
        let count = pcm.len() / format.stride();
        if count == fold::COUNT && format.width == 3 {
            return crate::sgc_pcm::read24(|offset, buf| {
                buf.copy_from_slice(&pcm[offset..offset + buf.len()]);
                Ok(())
            })
            .expect("in-memory PCM copy");
        }
        return crate::sgc_pcm::read(count, usize::from(format.width), |buf| {
            buf.copy_from_slice(&pcm[..buf.len()]);
            Ok(())
        })
        .expect("in-memory PCM copy");
    }
    let width = usize::from(format.width);
    let mut grid = 0i32;
    if width == 3 {
        for s in pcm.chunks_exact(width) {
            grid |= sample(s);
        }
    }
    let shift = if width == 3 {
        grid.trailing_zeros().min(23)
    } else {
        0
    };
    let count = pcm.len() / format.stride();
    let mut left = Vec::with_capacity(count);
    let mut right = Vec::with_capacity(count);
    let mut wide = false;
    for frame in pcm.chunks_exact(format.stride()) {
        let a = sample(&frame[..width]) >> shift;
        wide |= a.unsigned_abs() > 32768;
        left.push(a);
        if format.channels == 2 {
            let b = sample(&frame[width..]) >> shift;
            wide |= b.unsigned_abs() > 32768;
            right.push(b);
        }
    }
    (shift, wide, left, right)
}

#[cfg(not(tola_file))]
fn split_pcm_lanes(format: Format, pcm: &[u8]) -> (u32, bool, Vec<i32>, Vec<i32>) {
    if format.channels == 2 && matches!(format.width, 2 | 3) {
        let count = pcm.len() / format.stride();
        return crate::sgc_pcm::read(count, usize::from(format.width), |buf| {
            buf.copy_from_slice(&pcm[..buf.len()]);
            Ok(())
        })
        .expect("in-memory PCM copy");
    }
    let width = usize::from(format.width);
    let mut grid = 0i32;
    if width == 3 {
        for s in pcm.chunks_exact(width) {
            grid |= sample(s);
        }
    }
    let shift = if width == 3 {
        grid.trailing_zeros().min(23)
    } else {
        0
    };
    let count = pcm.len() / format.stride();
    let mut left = Vec::with_capacity(count);
    let mut right = Vec::with_capacity(count);
    let mut wide = false;
    for frame in pcm.chunks_exact(format.stride()) {
        let a = sample(&frame[..width]) >> shift;
        wide |= a.unsigned_abs() > 32768;
        left.push(a);
        if format.channels == 2 {
            let b = sample(&frame[width..]) >> shift;
            wide |= b.unsigned_abs() > 32768;
            right.push(b);
        }
    }
    (shift, wide, left, right)
}
struct StereoFront {
    amplitude_header: Option<Vec<u8>>,
    mode: u8,
    shear: Option<shear::Plan>,
    a: Vec<u8>,
    ex: Vec<i32>,
    b: Vec<u8>,
    ey: Vec<i32>,
}
#[cfg(tola_file)]
fn stereo_front(
    mut left: Vec<i32>,
    mut right: Vec<i32>,
    wide: bool,
    gain: Option<amplitude::Gain>,
    precision: Precision,
    folded: bool,
) -> StereoFront {
    let amplitude_header = gain.and_then(|g| amplitude::apply(g, &mut left, &mut right));
    let mut mode = stereo_basis(&left, &right);
    let shear = if folded {
        None
    } else {
        shear::fit(&left, &right, mode)
    };
    if let Some(plan) = shear {
        mode = plan.mode();
        for (l, r) in left.iter_mut().zip(&mut right) {
            (*l, *r) = plan.forward(*l, *r);
        }
    } else if mode != 1 {
        for (l, r) in left.iter_mut().zip(&mut right) {
            let side = *l - *r;
            *l = match mode {
                2 => *r + (side >> 1),
                3 => *l,
                4 => *r,
                _ => unreachable!(),
            };
            *r = side;
        }
    }
    let delays = if folded {
        Vec::new()
    } else {
        motifs::delay_pool(&left)
    };
    let (a, mut ex) = prepare_lane(left, wide, true, &delays, folded, precision);
    let (mut b, mut ey) = prepare_lane(right, wide, true, &delays, folded, precision);
    local_stereo::encode(&mut ex, &mut ey, &mut b);
    StereoFront {
        amplitude_header,
        mode,
        shear,
        a,
        ex,
        b,
        ey,
    }
}
#[cfg(not(tola_file))]
fn stereo_front(
    mut left: Vec<i32>,
    mut right: Vec<i32>,
    wide: bool,
    gain: Option<amplitude::Gain>,
    precision: Precision,
    folded: bool,
) -> StereoFront {
    let amplitude_header = gain.and_then(|g| amplitude::apply(g, &mut left, &mut right));
    let mut mode = stereo_basis(&left, &right);
    let shear = if folded && !wide {
        None
    } else {
        shear::fit(&left, &right, mode)
    };
    if let Some(plan) = shear {
        mode = plan.mode();
        for (l, r) in left.iter_mut().zip(&mut right) {
            (*l, *r) = plan.forward(*l, *r);
        }
    } else if mode != 1 {
        for (l, r) in left.iter_mut().zip(&mut right) {
            let side = *l - *r;
            *l = match mode {
                2 => *r + (side >> 1),
                3 => *l,
                4 => *r,
                _ => unreachable!(),
            };
            *r = side;
        }
    }
    let delays = motifs::delay_pool(&left);
    let (a, mut ex) = prepare_lane(left, wide, true, &delays, folded, precision);
    let (mut b, mut ey) = prepare_lane(right, wide, true, &delays, folded, precision);
    local_stereo::encode(&mut ex, &mut ey, &mut b);
    StereoFront {
        amplitude_header,
        mode,
        shear,
        a,
        ex,
        b,
        ey,
    }
}
// Q8 cross-entropy of the Huffman pair alphabet, trained on separate audio.
// Scoring discards the bypass bits and shares each fitted predictor between
// both candidate entropy models.
#[cfg(not(tola_live))]
fn paired_cost(x: &[i32]) -> usize {
    const COST: &[u8; 2048] = include_bytes!("pair-cost.bin");
    let mut total = 0u64;
    let (groups, tail) = x.as_chunks::<128>();
    for group in groups {
        let z = group.map(|v| ((v as u32) << 1) ^ ((v >> 31) as u32));
        let mean = (z.iter().map(|&v| u64::from(v)).sum::<u64>() / 128).max(1);
        let lg = mean.ilog2();
        let k = lg.saturating_sub(2);
        let context = ((mean * 4 >> lg) - 4) as usize;
        total += u64::from(128 * k + 6) * 256;
        let mut far = 0u64;
        for pair in z.as_chunks::<2>().0 {
            let a = pair[0] >> k;
            let b = pair[1] >> k;
            let token = ((a.min(15) << 4) | b.min(15)) as usize;
            let at = 2 * (context * 256 + token);
            total += u64::from(u16::from_le_bytes([COST[at], COST[at + 1]]));
            for v in [a, b] {
                if v >= 15 {
                    far += u64::from(3 + (v - 14).ilog2());
                }
            }
        }
        total += far * 256;
    }
    (total as usize).div_ceil(8 * 256) + 4 * tail.len()
}

#[cfg(not(tola_live))]
fn pilot_sizes(format: Format, pcm: &[u8], gain: Option<amplitude::Gain>) -> Option<[usize; 2]> {
    if format.channels != 2 {
        return None;
    }
    let (_, wide, left, right) = split_pcm_lanes(format, pcm);
    let precision = Precision::Compact;
    let StereoFront {
        amplitude_header,
        shear,
        a,
        mut ex,
        b,
        mut ey,
        ..
    } = stereo_front(left, right, wide, gain, precision, false);
    let header = 6
        + 4 * usize::from(shear.is_some())
        + a.len()
        + b.len()
        + amplitude_header.as_ref().map_or(0, Vec::len);
    predict::Autoregressive::new().encode(&mut ex).ok()?;
    predict::Autoregressive::new().encode(&mut ey).ok()?;
    let independent = paired_cost(&ex) + paired_cost(&ey);
    let route = routed::shared_route(&ex, &ey);
    routed::apply_route(&mut ex, &mut ey, route).ok()?;
    // The pilot penalizes the extra predictor by 15 estimated bytes.
    let routed = paired_cost(&ex) + paired_cost(&ey) + 15;
    Some([independent, routed].map(|size| (size + header).min(pcm.len())))
}
#[cfg(tola_file)]
fn track_lanes(
    format: Format,
    policy: Prediction,
    shift: u32,
    wide: bool,
    left: Vec<i32>,
    right: Vec<i32>,
    gain: Option<amplitude::Gain>,
) -> Option<(u8, Vec<u8>)> {
    // Fast leaves the two delay grids empty.
    let fast = policy == Prediction::Fast;
    let prediction = if fast {
        Prediction::Independent
    } else {
        policy
    };
    let (mut left, mut right) = (left, right);
    if format.channels == 2 && (8192..fold::COUNT).contains(&left.len()) {
        left.resize(fold::COUNT, 0);
        right.resize(fold::COUNT, 0);
    }
    let count = left.len();
    if format.channels == 1 {
        let (model, mut e) = prepare_lane(left, wide, false, &[], false, Precision::Compact);
        predict::autoregressive::<false>(&mut e).ok()?;
        let mut out = vec![shift as u8];
        out.extend(model);
        encode_range(&mut out, e)?;
        return Some((if wide { 15 } else { 14 }, out));
    }
    let folded = count == fold::COUNT;
    let StereoFront {
        amplitude_header,
        mode,
        shear,
        a,
        mut ex,
        b,
        mut ey,
    } = stereo_front(
        left,
        right,
        wide,
        gain,
        Precision::stereo(wide, format.rate),
        folded,
    );
    let mut history = None;
    let mut ar = predict::History::default();
    let route = if folded {
        ar.encode(0, &mut ex, prediction == Prediction::RoutedOnly)
            .ok()?;
        ar.encode(1, &mut ey, prediction == Prediction::RoutedOnly)
            .ok()?;
        if prediction == Prediction::Independent {
            Some(0)
        } else {
            let (r, seed) = routed::train(&mut ex, &mut ey).ok()?;
            history = Some(seed);
            Some(r)
        }
    } else if prediction == Prediction::Independent {
        predict::Autoregressive::new().encode(&mut ex).ok()?;
        predict::Autoregressive::new().encode(&mut ey).ok()?;
        Some(0)
    } else {
        Some(routed::analyze(&mut ex, &mut ey).ok()?)
    };
    let mut origins = Vec::new();
    let grouped = crate::columns::eligible(count);
    if grouped {
        if prediction == Prediction::Independent {
            for lane in [&mut ex, &mut ey] {
                let offset = origins.len();
                origins.extend_from_slice(&[0, 0]);
                crate::columns::encode(lane, &mut origins)?;
                let n = u16::try_from(origins.len() - offset - 2).ok()?;
                origins[offset..offset + 2].copy_from_slice(&n.to_le_bytes());
            }
            if fast {
                origins.extend_from_slice(&[0; 4]);
            } else {
                for ch in [&mut ex, &mut ey] {
                    delayed::encode(ch, &mut origins)?;
                }
            }
        }
        crate::bridge::encode(&ex, &mut ey, &mut origins)?;
    }
    {
        let mut out =
            crate::sgc_pcm::output(20 + a.len() + b.len() + count * if wide { 5 } else { 3 });
        out.push(0);
        if folded {
            let start = out.len();
            for crc in crate::sgc_pcm::CHECKS.get() {
                out.extend_from_slice(&crc.to_le_bytes());
            }
            let guard = crc32fast::hash(&out[start..]);
            out.extend_from_slice(&guard.to_le_bytes());
        }
        let frame_mode = if let Some(header) = amplitude_header {
            out.extend(header);
            16
        } else {
            if wide { 15 } else { 14 }
        };
        if prediction == Prediction::RoutedOnly {
            out.extend(route);
        }
        let size_offset = write_stereo_header(&mut out, shift as u8, mode, shear);
        out.extend_from_slice(&origins);
        if folded {
            ar.write(&mut out);
        }
        if let Some(seed) = history {
            out.extend_from_slice(&seed);
        }
        let header_len = out.len();
        out.extend(a);
        crate::base::fast_huff::paired::encode(&mut ex, &mut out);
        let first_size = (out.len() - header_len) as u32;
        out[size_offset..size_offset + 4].copy_from_slice(&first_size.to_le_bytes());
        out.extend(b);
        crate::base::fast_huff::paired::encode(&mut ey, &mut out);
        crate::sgc_pcm::recycle(ex, ey);
        Some((prediction.tag(frame_mode), out))
    }
}
#[cfg(tola_archive)]
fn track_lanes(
    format: Format,
    prediction: Prediction,
    shift: u32,
    wide: bool,
    left: Vec<i32>,
    right: Vec<i32>,
    gain: Option<amplitude::Gain>,
) -> Option<(u8, Vec<u8>)> {
    let count = left.len();
    if format.channels == 1 {
        let (model, mut e) = prepare_lane(left, wide, false, &[], false, Precision::Compact);
        predict::autoregressive::<false>(&mut e).ok()?;
        let mut out = vec![shift as u8];
        out.extend(model);
        encode_range(&mut out, e)?;
        return Some((if wide { 15 } else { 14 }, out));
    }
    let folded = count == fold::COUNT;
    let StereoFront {
        amplitude_header,
        mode,
        shear,
        a,
        mut ex,
        b,
        mut ey,
    } = stereo_front(
        left,
        right,
        wide,
        gain,
        Precision::stereo(wide, format.rate),
        folded,
    );
    let route = if folded {
        for run in ex
            .chunks_exact_mut(fold::RUN)
            .chain(ey.chunks_exact_mut(fold::RUN))
        {
            predict::Autoregressive::new().encode(run).ok()?;
        }
        if prediction == Prediction::Independent {
            Some(0)
        } else {
            Some(routed::analyze_innovations(&mut ex, &mut ey).ok()?)
        }
    } else if prediction == Prediction::Independent {
        predict::Autoregressive::new().encode(&mut ex).ok()?;
        predict::Autoregressive::new().encode(&mut ey).ok()?;
        Some(0)
    } else {
        Some(routed::analyze(&mut ex, &mut ey).ok()?)
    };
    let mut origins = Vec::new();
    let grouped = crate::columns::eligible(count);
    if grouped {
        if prediction == Prediction::Independent {
            for lane in [&mut ex, &mut ey] {
                let offset = origins.len();
                origins.extend_from_slice(&[0, 0]);
                crate::columns::encode(lane, &mut origins)?;
                let n = u16::try_from(origins.len() - offset - 2).ok()?;
                origins[offset..offset + 2].copy_from_slice(&n.to_le_bytes());
            }
        }
        crate::bridge::encode(&ex, &mut ey, &mut origins)?;
    }
    {
        let mut out =
            crate::sgc_pcm::output(20 + a.len() + b.len() + count * if wide { 5 } else { 3 });
        out.push(0);
        let frame_mode = if let Some(header) = amplitude_header {
            out.extend(header);
            16
        } else {
            if wide { 15 } else { 14 }
        };
        if prediction == Prediction::RoutedOnly {
            out.extend(route);
        }
        let size_offset = write_stereo_header(&mut out, shift as u8, mode, shear);
        out.extend_from_slice(&origins);
        let header_len = out.len();
        out.extend(a);
        crate::base::fast_huff::paired::encode(&mut ex, &mut out);
        let first_size = (out.len() - header_len) as u32;
        out[size_offset..size_offset + 4].copy_from_slice(&first_size.to_le_bytes());
        out.extend(b);
        crate::base::fast_huff::paired::encode(&mut ey, &mut out);
        crate::sgc_pcm::recycle(ex, ey);
        Some((prediction.tag(frame_mode), out))
    }
}
#[cfg(tola_live)]
fn track_lanes(
    format: Format,
    prediction: Prediction,
    shift: u32,
    wide: bool,
    left: Vec<i32>,
    right: Vec<i32>,
    gain: Option<amplitude::Gain>,
) -> Option<(u8, Vec<u8>)> {
    let count = left.len();
    if format.channels == 1 {
        let (model, mut e) = prepare_lane(left, wide, false, &[], false, Precision::Compact);
        predict::autoregressive::<false>(&mut e).ok()?;
        let mut out = vec![shift as u8];
        out.extend(model);
        encode_range(&mut out, e)?;
        return Some((if wide { 15 } else { 14 }, out));
    }
    let folded = count == fold::COUNT;
    let StereoFront {
        amplitude_header,
        mode,
        shear,
        a,
        mut ex,
        b,
        mut ey,
    } = stereo_front(
        left,
        right,
        wide,
        gain,
        Precision::stereo(wide, format.rate),
        folded,
    );
    if !folded {
        predict::Autoregressive::new().encode(&mut ex).ok()?;
        predict::Autoregressive::new().encode(&mut ey).ok()?;
    }
    let mut origins = Vec::new();
    let grouped = crate::columns::eligible(count);
    if grouped {
        for lane in [&mut ex, &mut ey] {
            let offset = origins.len();
            origins.extend_from_slice(&[0, 0]);
            crate::columns::encode(lane, &mut origins)?;
            let n = u16::try_from(origins.len() - offset - 2).ok()?;
            origins[offset..offset + 2].copy_from_slice(&n.to_le_bytes());
        }
        crate::bridge::encode(&ex, &mut ey, &mut origins)?;
    }
    {
        let mut out =
            crate::sgc_pcm::output(20 + a.len() + b.len() + count * if wide { 5 } else { 3 });
        out.push(0);
        let frame_mode = if let Some(header) = amplitude_header {
            out.extend(header);
            16
        } else {
            if wide { 15 } else { 14 }
        };
        let size_offset = write_stereo_header(&mut out, shift as u8, mode, shear);
        out.extend_from_slice(&origins);
        let header_len = out.len();
        out.extend(a);
        // SGC1 Live shares one compact bank across both residual lanes.
        // The first lane length therefore covers its model only.
        let first_size = (out.len() - header_len) as u32;
        out[size_offset..size_offset + 4].copy_from_slice(&first_size.to_le_bytes());
        out.extend(b);
        fold::exchange(&mut ex);
        fold::exchange(&mut ey);
        crate::base::fast_huff::paired::stereo_packet::encode(&ex, &ey, &mut out);
        crate::sgc_pcm::recycle(ex, ey);
        Some((prediction.tag(frame_mode), out))
    }
}

fn write_stereo_header(
    out: &mut Vec<u8>,
    shift: u8,
    mode: u8,
    shear: Option<shear::Plan>,
) -> usize {
    out.push(shift);
    out.push(mode);
    if let Some(plan) = shear {
        plan.write(out);
    }
    let size_offset = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    size_offset
}

fn refinement<'a>(p: &mut &'a [u8], count: usize, wide: bool) -> Result<(u32, Reader<'a>)> {
    let bits = if wide { u32::from(take(p, 1)?[0]) } else { 0 };
    if bits > 16 {
        return Err("invalid tracking refinement width");
    }
    let bytes = take(p, (count * bits as usize).div_ceil(8))?;
    Ok((bits, Reader { bytes, pos: 0 }))
}

fn restore_innovations(
    errors: &mut [i32],
    refinement: (u32, Reader),
    motif: Option<motifs::Plan>,
) -> Result<()> {
    let (bits, reader) = refinement;
    if bits > 0 {
        refinement::restore(errors, bits, reader)?;
    }
    if let Some(motif) = motif {
        motif.undo(errors)?;
    }
    Ok(())
}
// A stereo frame supplies two independent FIR recurrences. Interleaving their
// lookahead lets the CPU evaluate one while the other waits on its last sample.
fn restore_fitted_pair(
    filters: [&Filter; 2],
    lanes: [&mut [i32]; 2],
    bounds: [i32; 2],
    trims: [u8; 2],
) -> Result<()> {
    let [a, b] = lanes;
    #[cfg(target_arch = "x86_64")]
    if let (Some(mut left), Some(mut right)) = (
        lookahead::History::new(filters[0], bounds[0]),
        lookahead::History::new(filters[1], bounds[1]),
    ) {
        // SAFETY: both constructors checked the ISA and each filter's accumulator range.
        return unsafe {
            lookahead::History::restore_pair(
                [&mut left, &mut right],
                [a, b],
                filters.map(|f| f.shift),
                trims,
                bounds,
            )
        };
    }
    for (((filter, samples), bound), trim) in filters.into_iter().zip([a, b]).zip(bounds).zip(trims)
    {
        filter.restore(samples, bound)?;
        for value in samples {
            *value <<= trim;
        }
    }
    Ok(())
}
fn restore_values(
    filter: Filter,
    trim: u8,
    errors: &mut [i32],
    bound: i32,
    refinement: (u32, Reader),
    motif: Option<motifs::Plan>,
) -> Result<()> {
    restore_innovations(errors, refinement, motif)?;
    filter.restore(errors, bound >> trim)?;
    for v in errors {
        *v <<= trim;
    }
    Ok(())
}

// Channel A occupies the first four bytes per frame during synthesis. Writing
// frames in reverse lets both 16- and 24-bit stereo expand in the same buffer.
fn write_anchor(
    dst: &mut [u8],
    b: &[i32],
    width: usize,
    shift: u8,
    mode: u8,
    shear: Option<shear::Plan>,
) -> Result<()> {
    let limit = 1i32 << (width * 8 - 1 - usize::from(shift));
    #[cfg(target_arch = "x86_64")]
    if width == 2
        && shift == 0
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512f")
    {
        return unsafe { pcm16::write(dst, b, mode, shear) };
    }
    #[cfg(target_arch = "x86_64")]
    if width == 3
        && b.len().is_multiple_of(16)
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vbmi")
    {
        // SAFETY: the CPU supports both instruction sets. The kernel
        // validates lengths and shift before reading either lane.
        return unsafe { pcm24::write(dst, b, mode, shear, shift) };
    }
    fn pack<const W: usize>(
        dst: &mut [u8],
        b: &[i32],
        limit: i32,
        shift: u8,
        inverse: impl Fn(i32, i32) -> (i32, i32),
    ) -> Result<()> {
        let mut high = 0u32;
        for (i, &side) in b.iter().enumerate().rev() {
            let a = i32::from_ne_bytes(dst[i * 4..i * 4 + 4].try_into().unwrap());
            let (l, r) = inverse(a, side);
            high |= ((l + limit) | (r + limit)) as u32;
            let frame = &mut dst[i * 2 * W..][..2 * W];
            frame[..W].copy_from_slice(&(l << shift).to_le_bytes()[..W]);
            frame[W..].copy_from_slice(&(r << shift).to_le_bytes()[..W]);
        }
        if high >= 2 * limit as u32 {
            return Err("invalid reconstructed stereo sample");
        }
        Ok(())
    }
    macro_rules! by_width {
        ($inv:expr) => {
            if width == 2 {
                pack::<2>(dst, b, limit, shift, $inv)
            } else {
                pack::<3>(dst, b, limit, shift, $inv)
            }
        };
    }
    match mode {
        1 => by_width!(super::inverse_stereo::<1>),
        2 => by_width!(super::inverse_stereo::<2>),
        3 => by_width!(super::inverse_stereo::<3>),
        4 => by_width!(super::inverse_stereo::<4>),
        5 | 6 => {
            let plan = shear.ok_or("missing stereo lifting coefficients")?;
            by_width!(|a, b| plan.inverse(a, b))
        }
        _ => unreachable!(),
    }
}
#[cfg(tola_file)]
fn restore_stereo_prediction(
    prediction: Prediction,
    a: &mut [i32],
    b: &mut [i32],
    route: Option<u8>,
    history: &routed::Seed,
    ar: &predict::History,
) -> Result<()> {
    if a.len() == fold::COUNT {
        if prediction == Prediction::RoutedOnly {
            routed::recover(a, b, route.ok_or("missing folded route")?, history, 0)?;
        }
        return fold::restore_ar(a, b, ar);
    }
    if prediction == Prediction::Independent {
        return predict::Autoregressive::restore_pair(
            &mut predict::Autoregressive::new(),
            &mut predict::Autoregressive::new(),
            a,
            b,
        );
    }
    if let Some(route) = route {
        routed::restore(a, b, route)
    } else {
        Err("missing stereo route")
    }
}
#[cfg(tola_archive)]
fn restore_stereo_prediction(
    prediction: Prediction,
    a: &mut [i32],
    b: &mut [i32],
    route: Option<u8>,
) -> Result<()> {
    if a.len() == fold::COUNT {
        if prediction == Prediction::RoutedOnly {
            routed::undo_filter(a, b, route.ok_or("missing folded route")?)?;
        }
        return fold::restore_ar(a, b);
    }
    if prediction == Prediction::Independent {
        return predict::Autoregressive::restore_pair(
            &mut predict::Autoregressive::new(),
            &mut predict::Autoregressive::new(),
            a,
            b,
        );
    }
    if let Some(route) = route {
        routed::restore(a, b, route)
    } else {
        Err("missing stereo route")
    }
}
#[cfg(tola_live)]
fn restore_stereo_prediction(
    _prediction: Prediction,
    a: &mut [i32],
    b: &mut [i32],
    _route: Option<u8>,
) -> Result<()> {
    if a.len() == fold::COUNT {
        return Ok(());
    }
    predict::Autoregressive::restore_pair(
        &mut predict::Autoregressive::new(),
        &mut predict::Autoregressive::new(),
        a,
        b,
    )
}

fn restore_mono(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mut p: &[u8],
    wide: bool,
) -> Result<()> {
    let (_, shift, bound) = prefix(&mut p, format, wide, Prediction::Independent)?;
    let width = usize::from(format.width);
    let limit = 1i32 << (8 * width - 1);
    let (f, trim) = read_model(&mut p)?;
    let motif = motifs::read(&mut p, count)?;
    let low = refinement(&mut p, count, wide)?;
    let mut lane = decode_range(p, count)?;
    predict::autoregressive::<true>(&mut lane)?;
    restore_values(f, trim, &mut lane, bound, low, motif)?;
    for v in lane {
        if v >= (limit >> shift) {
            return Err("tracking mono sample out of range");
        }
        out.extend_from_slice(&(v << shift).to_le_bytes()[..width]);
    }
    Ok(())
}

fn prefix(
    p: &mut &[u8],
    format: Format,
    wide: bool,
    prediction: Prediction,
) -> Result<(Option<u8>, u8, i32)> {
    let route = if prediction.routed() {
        Some(take(p, 1)?[0])
    } else {
        None
    };
    let shift = take(p, 1)?[0];
    if shift >= format.width * 8 {
        return Err("invalid tracking PCM grid");
    }
    let width = usize::from(format.width);
    let limit = 1i32 << (8 * width - 1);
    let bound = if wide {
        limit >> shift
    } else {
        (limit >> shift).min(32768)
    };
    Ok((route, shift, bound))
}

// Both decoder schedules use the same packet parser, residual validation
// and grid reconstruction. Each packet retains its own prediction state.
#[cfg(tola_file)]
struct StereoBody<'a> {
    mode: u8,
    shear: Option<shear::Plan>,
    lanes: Residuals<'a>,
    level_a: Levels,
    level_b: Levels,
    history: &'a routed::Seed,
    ar: predict::History,
    fa: Filter,
    fb: Filter,
    ta: u8,
    tb: u8,
    motif_a: Option<motifs::Plan>,
    motif_b: Option<motifs::Plan>,
    low_a: (u32, Reader<'a>),
    low_b: (u32, Reader<'a>),
    taps: &'a [u8],
}
#[cfg(tola_file)]
struct Residuals<'a> {
    first: &'a [u8],
    second: &'a [u8],
    origins: Option<[&'a [u8]; 5]>,
    prediction: Prediction,
}
#[cfg(tola_file)]
impl Residuals<'_> {
    fn decode(&self, x: &mut [i32], y: &mut [i32]) -> Result<()> {
        crate::base::fast_huff::paired::decode(self.first, x)?;
        crate::base::fast_huff::paired::decode(self.second, y)?;
        self.restore_grid(x, y)
    }
    fn restore_grid(&self, x: &mut [i32], y: &mut [i32]) -> Result<()> {
        if let Some(origins) = self.origins {
            crate::bridge::decode(origins[4], x, y)?;
            if self.prediction == Prediction::Independent {
                delayed::restore(x, origins[2], 0)?;
                delayed::restore(y, origins[3], 0)?;
                crate::columns::decode(origins[0], x)?;
                crate::columns::decode(origins[1], y)?;
            }
        }
        Ok(())
    }
}
#[cfg(tola_file)]
fn read_stereo(
    mut p: &[u8],
    count: usize,
    wide: bool,
    prediction: Prediction,
) -> Result<StereoBody<'_>> {
    let mode = take(&mut p, 1)?[0];
    let shear = match mode {
        1..=4 => None,
        5 | 6 => Some(shear::Plan::read(&mut p, mode)?),
        _ => return Err("invalid tracking stereo basis"),
    };
    let length = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap()) as usize;
    let grouped = crate::columns::eligible(count);
    let mut origins = [&[][..]; 5];
    if grouped {
        let start = if prediction == Prediction::Independent {
            0
        } else {
            4
        };
        for data in &mut origins[start..] {
            let n = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap());
            *data = take(&mut p, usize::from(n))?;
        }
    }
    let ar = predict::History::parse(&mut p, grouped, prediction == Prediction::RoutedOnly)?;
    let history = if grouped && prediction == Prediction::RoutedOnly {
        take(&mut p, routed::BYTES)?
            .first_chunk::<{ routed::BYTES }>()
            .unwrap()
    } else {
        &[0; routed::BYTES]
    };
    let mut first = take(&mut p, length)?;
    let (fa, ta) = read_model(&mut first)?;
    let level_a = Levels::parse(&mut first, wide, grouped)?;
    let motif_a = motifs::read(&mut first, count)?;
    let low_a = refinement(&mut first, count, wide)?;
    let (fb, tb) = read_model(&mut p)?;
    let level_b = Levels::parse(&mut p, wide, grouped)?;
    let motif_b = motifs::read(&mut p, count)?;
    let low_b = refinement(&mut p, count, wide)?;
    let taps = local_stereo::read(&mut p, count)?;
    Ok(StereoBody {
        level_a,
        level_b,
        history,
        ar,
        mode,
        shear,
        fa,
        fb,
        ta,
        tb,
        motif_a,
        motif_b,
        low_a,
        low_b,
        taps,
        lanes: Residuals {
            first,
            second: p,
            origins: grouped.then_some(origins),
            prediction,
        },
    })
}

#[cfg(tola_file)]
fn restore_selected(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mut p: &[u8],
    wide: bool,
    prediction: Prediction,
) -> Result<()> {
    let folded = count == fold::COUNT;
    let (route, shift, bound) = prefix(&mut p, format, wide, prediction)?;
    let width = usize::from(format.width);
    let StereoBody {
        level_a,
        level_b,
        history,
        ar,
        mode,
        shear,
        lanes,
        fa,
        fb,
        ta,
        tb,
        motif_a,
        motif_b,
        low_a,
        low_b,
        taps,
    } = read_stereo(p, count, wide, prediction)?;
    {
        let begin = out.len();
        out.resize(begin + count * format.stride(), 0);
        let dst = &mut out[begin..];
        // SAFETY: the bytes are initialized and every i32 bit pattern is valid.
        // align_to_mut checks the actual start address, with a portable fallback.
        let (prefix, anchor, tail) = unsafe { dst[..4 * count].align_to_mut::<i32>() };
        if prefix.is_empty() && tail.is_empty() {
            thread_local! {
                static SECOND_LANE: std::cell::RefCell<Vec<i32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            SECOND_LANE.with_borrow_mut(|scratch| -> Result<()> {
                scratch.resize(count, 0);
                let side = &mut scratch[..count];
                lanes.decode(anchor, side)?;
                restore_stereo_prediction(prediction, anchor, side, route, history, &ar)?;
                local_stereo::restore(anchor, side, taps)?;
                restore_innovations(anchor, low_a, motif_a)?;
                restore_innovations(side, low_b, motif_b)?;
                let bounds = [
                    (if shear.is_some() { 2 * bound } else { bound }) >> ta,
                    (if mode == 1 { bound } else { 2 * bound }) >> tb,
                ];
                if folded {
                    level_a.apply(anchor, 0, wide)?;
                    level_b.apply(side, 0, wide)?;
                    fold::front([&fa, &fb], [anchor, side], bounds, [ta, tb])?;
                } else {
                    restore_fitted_pair([&fa, &fb], [anchor, side], bounds, [ta, tb])?;
                }
                Ok(())
            })?;
            return SECOND_LANE
                .with_borrow(|side| write_anchor(dst, side, width, shift, mode, shear));
        }
        out.truncate(begin);
    }
    let mut ex = vec![0; count];
    let mut ey = vec![0; count];
    lanes.decode(&mut ex, &mut ey)?;
    restore_stereo_prediction(prediction, &mut ex, &mut ey, route, history, &ar)?;
    local_stereo::restore(&mut ex, &mut ey, taps)?;
    let a_bound = if shear.is_some() { 2 * bound } else { bound };
    let b_bound = if mode == 1 { bound } else { 2 * bound };
    if folded {
        restore_innovations(&mut ex, low_a, motif_a)?;
        restore_innovations(&mut ey, low_b, motif_b)?;
        level_a.apply(&mut ex, 0, wide)?;
        level_b.apply(&mut ey, 0, wide)?;
        fold::front(
            [&fa, &fb],
            [&mut ex, &mut ey],
            [a_bound >> ta, b_bound >> tb],
            [ta, tb],
        )?;
    } else {
        restore_values(fa, ta, &mut ex, a_bound, low_a, motif_a)?;
        restore_values(fb, tb, &mut ey, b_bound, low_b, motif_b)?;
    }
    if let Some(plan) = shear {
        for (a, b) in ex.iter_mut().zip(&mut ey) {
            (*a, *b) = plan.inverse(*a, *b);
        }
        return super::write_stereo(out, format, 1, shift, &ex, &ey);
    }
    super::write_stereo(out, format, mode, shift, &ex, &ey)
}

#[cfg(tola_file)]
pub(crate) mod partial;

// The initial value and (for wide sources) slope are stored separately.
// This isolates large absolute levels from the residual scaling and AR
// history. The remaining innovations determine the refinement precision.
#[cfg(tola_file)]
fn separate_level(data: &mut [i32], wide: bool, model: &mut Vec<u8>) {
    let n = if wide { 2 } else { 1 };
    let first = data.chunks_exact_mut(fold::RUN);
    let mut symbols = [0i32; 32];
    let mut union = 0u32;
    for (i, run) in first.enumerate() {
        for j in 0..n {
            let v = std::mem::take(&mut run[j]);
            symbols[i * n + j] = v;
            union |= (v ^ (v >> 31)) as u32;
        }
    }
    let width = ((33 - union.leading_zeros()).div_ceil(8)) as usize;
    model.push(width as u8);
    for v in &symbols[..n * 16] {
        model.extend_from_slice(&v.to_le_bytes()[..width]);
    }
}
#[cfg(tola_file)]
struct Levels([[i32; 2]; 16]);
#[cfg(tola_file)]
impl Default for Levels {
    fn default() -> Self {
        Self([[0; 2]; 16])
    }
}
#[cfg(tola_file)]
impl Levels {
    fn parse(p: &mut &[u8], wide: bool, active: bool) -> Result<Self> {
        let mut out = Self::default();
        if active {
            let width = usize::from(take(p, 1)?[0]);
            if !(1..=4).contains(&width) {
                return Err("invalid level width");
            }
            let n = if wide { 2 } else { 1 };
            for level in &mut out.0 {
                for v in &mut level[..n] {
                    let mut b = [0; 4];
                    b[4 - width..].copy_from_slice(take(p, width)?);
                    *v = i32::from_le_bytes(b) >> (32 - 8 * width);
                    if v.unsigned_abs() > 1 << 26 {
                        return Err("invalid history level");
                    }
                }
            }
        }
        Ok(out)
    }
    fn apply(&self, lane: &mut [i32], first: usize, wide: bool) -> Result<()> {
        let n = if wide { 2 } else { 1 };
        for (level, run) in self.0[first..].iter().zip(lane.chunks_mut(fold::RUN)) {
            if run[..n].iter().any(|&x| x != 0) {
                return Err("invalid level placeholder");
            }
            run[..n].copy_from_slice(&level[..n]);
        }
        Ok(())
    }
}

// A full read checks the packet PCM and this directory. A range read
// additionally checks every reconstructed prefix or run against its slot.
#[cfg(tola_file)]
fn read_checks<'a>(p: &mut &'a [u8]) -> Result<&'a [u8]> {
    let bytes = take(p, 4 * fold::COUNT / 2048)?;
    if crc32fast::hash(bytes).to_le_bytes() != take(p, 4)? {
        return Err("invalid checkpoint directory");
    }
    Ok(bytes)
}

// Both decoder schedules use the same packet parser, residual validation
// and grid reconstruction. Each packet retains its own prediction state.
#[cfg(not(tola_file))]
struct StereoBody<'a> {
    mode: u8,
    shear: Option<shear::Plan>,
    lanes: Residuals<'a>,
    fa: Filter,
    fb: Filter,
    ta: u8,
    tb: u8,
    motif_a: Option<motifs::Plan>,
    motif_b: Option<motifs::Plan>,
    low_a: (u32, Reader<'a>),
    low_b: (u32, Reader<'a>),
    taps: &'a [u8],
}
#[cfg(not(tola_file))]
struct Residuals<'a> {
    first: &'a [u8],
    second: &'a [u8],
    origins: Option<[&'a [u8]; 3]>,
    prediction: Prediction,
}
#[cfg(tola_archive)]
impl Residuals<'_> {
    fn decode(&self, x: &mut [i32], y: &mut [i32]) -> Result<()> {
        crate::base::fast_huff::paired::decode(self.first, x)?;
        crate::base::fast_huff::paired::decode(self.second, y)?;
        self.restore_grid(x, y)
    }
    fn restore_grid(&self, x: &mut [i32], y: &mut [i32]) -> Result<()> {
        if let Some(origins) = self.origins {
            crate::bridge::decode(origins[2], x, y)?;
            if self.prediction == Prediction::Independent {
                crate::columns::decode(origins[0], x)?;
                crate::columns::decode(origins[1], y)?;
            }
        }
        Ok(())
    }
}
#[cfg(tola_live)]
impl Residuals<'_> {
    fn decode(&self, x: &mut [i32], y: &mut [i32]) -> Result<()> {
        if !self.first.is_empty() {
            return Err("extra first channel data");
        }
        crate::base::fast_huff::paired::stereo_packet::decode(self.second, x, y)?;
        fold::exchange(x);
        fold::exchange(y);
        self.restore_grid(x, y)
    }
    fn restore_grid(&self, x: &mut [i32], y: &mut [i32]) -> Result<()> {
        if let Some(origins) = self.origins {
            crate::bridge::decode(origins[2], x, y)?;
            if self.prediction == Prediction::Independent {
                crate::columns::decode([origins[0], origins[1]], x, y)?;
            }
        }
        Ok(())
    }
}
#[cfg(not(tola_file))]
fn read_stereo(
    mut p: &[u8],
    count: usize,
    wide: bool,
    prediction: Prediction,
) -> Result<StereoBody<'_>> {
    let mode = take(&mut p, 1)?[0];
    let shear = match mode {
        1..=4 => None,
        5 | 6 => Some(shear::Plan::read(&mut p, mode)?),
        _ => return Err("invalid tracking stereo basis"),
    };
    let length = u32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap()) as usize;
    let grouped = crate::columns::eligible(count);
    let mut origins = [&[][..]; 3];
    if grouped {
        let start = if prediction == Prediction::Independent {
            0
        } else {
            2
        };
        for data in &mut origins[start..] {
            let n = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap());
            *data = take(&mut p, usize::from(n))?;
        }
    }
    let mut first = take(&mut p, length)?;
    let (fa, ta) = read_model(&mut first)?;
    let motif_a = motifs::read(&mut first, count)?;
    let low_a = refinement(&mut first, count, wide)?;
    let (fb, tb) = read_model(&mut p)?;
    let motif_b = motifs::read(&mut p, count)?;
    let low_b = refinement(&mut p, count, wide)?;
    let taps = local_stereo::read(&mut p, count)?;
    Ok(StereoBody {
        mode,
        shear,
        fa,
        fb,
        ta,
        tb,
        motif_a,
        motif_b,
        low_a,
        low_b,
        taps,
        lanes: Residuals {
            first,
            second: p,
            origins: grouped.then_some(origins),
            prediction,
        },
    })
}

#[cfg(not(tola_file))]
fn restore_selected(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mut p: &[u8],
    wide: bool,
    prediction: Prediction,
) -> Result<()> {
    let folded = count == fold::COUNT;
    let (route, shift, bound) = prefix(&mut p, format, wide, prediction)?;
    let width = usize::from(format.width);
    let StereoBody {
        mode,
        shear,
        lanes,
        fa,
        fb,
        ta,
        tb,
        motif_a,
        motif_b,
        low_a,
        low_b,
        taps,
    } = read_stereo(p, count, wide, prediction)?;
    {
        let begin = out.len();
        out.resize(begin + count * format.stride(), 0);
        let dst = &mut out[begin..];
        // SAFETY: the bytes are initialized and every i32 bit pattern is valid.
        // align_to_mut checks the actual start address, with a portable fallback.
        let (prefix, anchor, tail) = unsafe { dst[..4 * count].align_to_mut::<i32>() };
        if prefix.is_empty() && tail.is_empty() {
            thread_local! {
                static SECOND_LANE: std::cell::RefCell<Vec<i32>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            SECOND_LANE.with_borrow_mut(|scratch| -> Result<()> {
                scratch.resize(count, 0);
                let side = &mut scratch[..count];
                lanes.decode(anchor, side)?;
                restore_stereo_prediction(prediction, anchor, side, route)?;
                local_stereo::restore(anchor, side, taps)?;
                restore_innovations(anchor, low_a, motif_a)?;
                restore_innovations(side, low_b, motif_b)?;
                let bounds = [
                    (if shear.is_some() { 2 * bound } else { bound }) >> ta,
                    (if mode == 1 { bound } else { 2 * bound }) >> tb,
                ];
                if folded {
                    fold::front([&fa, &fb], [anchor, side], bounds, [ta, tb])?;
                } else {
                    restore_fitted_pair([&fa, &fb], [anchor, side], bounds, [ta, tb])?;
                }
                Ok(())
            })?;
            return SECOND_LANE
                .with_borrow(|side| write_anchor(dst, side, width, shift, mode, shear));
        }
        out.truncate(begin);
    }
    let mut ex = vec![0; count];
    let mut ey = vec![0; count];
    lanes.decode(&mut ex, &mut ey)?;
    restore_stereo_prediction(prediction, &mut ex, &mut ey, route)?;
    local_stereo::restore(&mut ex, &mut ey, taps)?;
    let a_bound = if shear.is_some() { 2 * bound } else { bound };
    let b_bound = if mode == 1 { bound } else { 2 * bound };
    if folded {
        restore_innovations(&mut ex, low_a, motif_a)?;
        restore_innovations(&mut ey, low_b, motif_b)?;
        fold::front(
            [&fa, &fb],
            [&mut ex, &mut ey],
            [a_bound >> ta, b_bound >> tb],
            [ta, tb],
        )?;
    } else {
        restore_values(fa, ta, &mut ex, a_bound, low_a, motif_a)?;
        restore_values(fb, tb, &mut ey, b_bound, low_b, motif_b)?;
    }
    if let Some(plan) = shear {
        for (a, b) in ex.iter_mut().zip(&mut ey) {
            (*a, *b) = plan.inverse(*a, *b);
        }
        return super::write_stereo(out, format, 1, shift, &ex, &ey);
    }
    super::write_stereo(out, format, mode, shift, &ex, &ey)
}
