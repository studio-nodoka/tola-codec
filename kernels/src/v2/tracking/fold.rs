//! Process independent stereo runs in parallel.
use super::*;

#[cfg(tola_file)]
pub(super) const RUN: usize = 8192;
#[cfg(tola_file)]
pub(super) const COUNT: usize = 131072;

#[cfg(tola_archive)]
pub(super) const RUN: usize = 32768;

#[cfg(tola_live)]
pub(super) const RUN: usize = 1536;
#[cfg(not(tola_file))]
pub(super) const COUNT: usize = 4 * RUN;
#[cfg(target_arch = "x86_64")]
fn lanes<'a>(x: &'a mut [i32], y: &'a mut [i32]) -> [&'a mut [i32]; 8] {
    let [a, b, c, d] = x.as_chunks_mut::<RUN>().0.first_chunk_mut().unwrap();
    let [e, f, g, h] = y.as_chunks_mut::<RUN>().0.first_chunk_mut().unwrap();
    [a, b, c, d, e, f, g, h]
}

#[cfg(tola_file)]
pub(super) fn restore_ar(x: &mut [i32], y: &mut [i32], ar: &predict::History) -> Result<()> {
    if !ar.moving() {
        return ar.full(x, y);
    }
    #[cfg(target_arch = "x86_64")]
    if quad::available() {
        for (a, b) in x.chunks_exact_mut(4 * RUN).zip(y.chunks_exact_mut(4 * RUN)) {
            // SAFETY: four complete runs per lane on a supported CPU.
            unsafe { quad::tracked::<true>(&mut lanes(a, b), [[1024, 0, 0]; 8]) }?;
        }
        return Ok(());
    }
    for (a, b) in x.chunks_exact_mut(RUN).zip(y.chunks_exact_mut(RUN)) {
        ar.restore(0, a, b)?;
    }
    Ok(())
}
#[cfg(tola_file)]
pub(super) fn front(
    filters: [&Filter; 2],
    [x, y]: [&mut [i32]; 2],
    bounds: [i32; 2],
    trims: [u8; 2],
) -> Result<()> {
    seed(x, filters[0].taps.len())?;
    seed(y, filters[1].taps.len())?;
    #[cfg(target_arch = "x86_64")]
    if quad::available() {
        // SAFETY: same checks and ordering as restore_ar. Each channel's
        // four runs have a common model and independent warm-up samples.
        for (a, b) in x.chunks_exact_mut(4 * RUN).zip(y.chunks_exact_mut(4 * RUN)) {
            unsafe {
                quad::front(
                    &mut lanes(a, b),
                    &std::array::from_fn::<_, 8, _>(|i| filters[i / 4]),
                    &std::array::from_fn::<_, 8, _>(|i| bounds[i / 4]),
                    &std::array::from_fn::<_, 8, _>(|i| trims[i / 4]),
                )
            }?;
        }
        return Ok(());
    }
    for (a, b) in x.chunks_exact_mut(RUN).zip(y.chunks_exact_mut(RUN)) {
        restore_fitted_pair(filters, [a, b], bounds, trims)?;
    }
    Ok(())
}

#[cfg(tola_file)]
pub(super) fn seed(samples: &mut [i32], taps: usize) -> Result<()> {
    for run in samples.chunks_mut(RUN) {
        for j in 2..taps.min(run.len()) {
            run[j] = run[j]
                .checked_add(run[j - 1])
                .ok_or("restart warmup overflow")?;
        }
    }
    Ok(())
}

#[cfg(tola_archive)]
pub(super) fn restore_ar(x: &mut [i32], y: &mut [i32], taps: &[u8]) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if quad::available() {
        // SAFETY: the packet parser requires two full channels. Each run
        // consists of 2,048 complete groups. available checks the SIMD ISA.
        return unsafe { quad::restore_ar(&mut lanes(x, y), taps) };
    }
    for run in x.chunks_exact_mut(RUN).chain(y.chunks_exact_mut(RUN)) {
        predict::Autoregressive::new().apply::<true>(run)?;
    }
    local_stereo::restore(x, y, taps)
}

#[cfg(tola_archive)]
pub(super) fn front(
    filters: [&Filter; 2],
    [x, y]: [&mut [i32]; 2],
    bounds: [i32; 2],
    trims: [u8; 2],
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if quad::available() {
        // SAFETY: same checks and ordering as restore_ar. Each channel's
        // four runs have a common model and independent warm-up samples.
        return unsafe {
            quad::front(
                &mut lanes(x, y),
                &std::array::from_fn::<_, 8, _>(|i| filters[i / 4]),
                &std::array::from_fn::<_, 8, _>(|i| bounds[i / 4]),
                &std::array::from_fn::<_, 8, _>(|i| trims[i / 4]),
            )
        };
    }
    for (a, b) in x.chunks_exact_mut(RUN).zip(y.chunks_exact_mut(RUN)) {
        restore_fitted_pair(filters, [a, b], bounds, trims)?;
    }
    Ok(())
}

#[cfg(tola_live)]
pub(super) fn front(
    filters: [&Filter; 2],
    [x, y]: [&mut [i32]; 2],
    bounds: [i32; 2],
    trims: [u8; 2],
) -> Result<()> {
    for (lane, filter) in [&mut *x, &mut *y].into_iter().zip(filters) {
        for part in lane.chunks_exact_mut(RUN) {
            for i in 2..filter.taps.len().min(RUN) {
                part[i] = part[i].wrapping_add(part[i - 1]);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if quad::available() {
        // SAFETY: quad::available checks the ISA. Each channel's
        // four runs have a common model and independent warm-up samples.
        return unsafe {
            quad::front(
                &mut lanes(x, y),
                &std::array::from_fn::<_, 8, _>(|i| filters[i / 4]),
                &std::array::from_fn::<_, 8, _>(|i| bounds[i / 4]),
                &std::array::from_fn::<_, 8, _>(|i| trims[i / 4]),
            )
        };
    }
    for (a, b) in x.chunks_exact_mut(RUN).zip(y.chunks_exact_mut(RUN)) {
        restore_fitted_pair(filters, [a, b], bounds, trims)?;
    }
    Ok(())
}

#[cfg(tola_live)]
/// Gather the four warm-up sequences in the first scale group. Swapping is its own inverse.
pub(super) fn exchange(lane: &mut [i32]) {
    if lane.len() == COUNT {
        for i in 1..4 {
            let (head, tail) = lane.split_at_mut(i * RUN);
            head[16 * i..16 * i + 16].swap_with_slice(&mut tail[..16]);
        }
    }
}
