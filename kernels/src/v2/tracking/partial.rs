//! Decode only the requested run. All packet-wide descriptors remain shared.
use super::*;
const RUN: usize = fold::RUN;
const N: usize = fold::COUNT;

fn refine_run<'a>((bits, r): (u32, Reader<'a>), start: usize, n: usize) -> (u32, Reader<'a>) {
    let lo = start * bits as usize / 8;
    let hi = lo + n * bits as usize / 8;
    (
        bits,
        Reader {
            bytes: &r.bytes[lo..hi],
            pos: 0,
        },
    )
}
fn restore_run(
    x: &mut [i32],
    low: (u32, Reader),
    plan: &Option<motifs::Plan>,
    start: usize,
) -> Result<()> {
    let (bits, r) = refine_run(low, start, x.len());
    if bits != 0 {
        refinement::restore(x, bits, r)?;
    }
    if let Some(plan) = plan {
        plan.undo_window(x, start)?;
    }
    Ok(())
}
fn build<const RICE: bool>(
    fmt: Format,
    inner: u8,
    mut p: &[u8],
    lo: usize,
    hi: usize,
    opening: &[u8],
) -> Result<Vec<u8>> {
    let checks = read_checks(&mut p)?;
    let mut gain = if inner == 16 {
        Some(amplitude::Map::read(&mut p, N, fmt)?)
    } else {
        None
    };
    let wide = inner == 15;
    let prediction = if RICE {
        Prediction::Independent
    } else {
        Prediction::RoutedOnly
    };
    let (route, shift, bound) = prefix(&mut p, fmt, wide, prediction)?;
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
        ..
    } = read_stereo(p, N, wide, prediction)?;
    let bounds = [
        (if shear.is_some() { 2 * bound } else { bound }) >> ta,
        (if mode == 1 { bound } else { 2 * bound }) >> tb,
    ];
    let origins = lanes.origins.ok_or("missing restart coordinates")?;
    let stride = fmt.stride();
    let mut pcm = Vec::with_capacity((hi - lo) * stride);
    thread_local! {static WORK:std::cell::RefCell<(Vec<i32>,Vec<i32>)>=const{std::cell::RefCell::new((Vec::new(),Vec::new()))};}
    WORK.with_borrow_mut(|(x, y)| -> Result<()> {
        let first = lo / RUN * RUN;
        // Keep the integrity and stereo units smaller than the prediction run.
        // A request in its first half never has to reconstruct its second half.
        const UNIT: usize = 2048;
        let end = hi.div_ceil(UNIT) * UNIT;
        x.resize(end - first, 0);
        y.resize(end - first, 0);
        crate::base::fast_huff::paired::extract(lanes.first, x, first, end)?;
        crate::base::fast_huff::paired::extract(lanes.second, y, first, end)?;
        for page in lo / RUN..hi.div_ceil(RUN) {
            let start = page * RUN;
            let len = (end - start).min(RUN);
            let a = &mut x[start - first..start - first + len];
            let b = &mut y[start - first..start - first + len];
            for (i, (l, r)) in a.chunks(UNIT).zip(b.chunks_mut(UNIT)).enumerate() {
                crate::bridge::window(origins[4], l, r, start / UNIT + i)?;
            }
            if RICE {
                delayed::restore(a, origins[2], page)?;
                delayed::restore(b, origins[3], page)?;
                crate::columns::window([origins[0], origins[1]], [a, b], page)?;
            } else {
                routed::recover(a, b, route.ok_or("missing route")?, history, page)?;
            }
            ar.restore(page, a, b)?;
            local_stereo::window(a, b, taps, start, N)?;
            restore_run(a, low_a, &motif_a, start)?;
            restore_run(b, low_b, &motif_b, start)?;
            level_a.apply(a, page, wide)?;
            level_b.apply(b, page, wide)?;
            fold::seed(a, fa.taps.len())?;
            fold::seed(b, fb.taps.len())?;
            restore_fitted_pair([&fa, &fb], [a, b], bounds, [ta, tb])?;
            let mut bytes = vec![0; len * stride];
            // SAFETY: each initialized i32 occupies four bytes. The
            // destination has at least four bytes available per frame.
            let raw = unsafe { std::slice::from_raw_parts(a.as_ptr().cast::<u8>(), len * 4) };
            bytes[..raw.len()].copy_from_slice(raw);
            write_anchor(&mut bytes, b, usize::from(fmt.width), shift, mode, shear)?;
            if let Some(map) = &mut gain {
                map.window(&mut bytes, 2 * start)?;
            }
            for (i, unit) in bytes.chunks_exact(UNIT * stride).enumerate() {
                let at = 4 * (start / UNIT + i);
                if crc32fast::hash(unit).to_le_bytes() != checks[at..at + 4] {
                    return Err("invalid restart CRC");
                }
            }
            if start == 0 && !opening.is_empty() {
                if bytes[..opening.len()].iter().any(|&v| v != 0) {
                    return Err("invalid initial history");
                }
                bytes[..opening.len()].copy_from_slice(opening);
            }
            pcm.extend_from_slice(
                &bytes[lo.saturating_sub(start) * stride..(hi - start).min(RUN) * stride],
            );
        }
        Ok(())
    })?;
    Ok(pcm)
}
pub(crate) fn read(
    fmt: Format,
    mode: u8,
    body: &[u8],
    crc: u32,
    frames: usize,
    lo: usize,
    hi: usize,
) -> Result<Vec<u8>> {
    if lo >= hi
        || hi > N
        || fmt.channels != 2
        || !matches!(fmt.width, 2 | 3)
        || !entry::paired(mode)
    {
        return Err("invalid restart range");
    }
    let (head, used) = if body.first() == Some(&0) {
        (Vec::new(), 1)
    } else {
        entry::split(body, mode, fmt, frames, body.len(), crc)?
    };
    if mode >= 62 {
        build::<true>(fmt, mode - 62 + 14, &body[used..], lo, hi, &head)
    } else {
        build::<false>(fmt, mode - 56 + 14, &body[used..], lo, hi, &head)
    }
}
