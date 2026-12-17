//! Bounded frame buffers, ordered output and CPU budgets for live packet codecs.
use super::*;
use std::ops::ControlFlow;
use std::sync::{Arc, mpsc};
use std::thread;

pub(super) fn worker_count(
    requested: Option<usize>,
    packet_frames: usize,
    tuned_limit: usize,
) -> usize {
    if requested == Some(1) {
        return 1;
    }
    let available = thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(windows)]
    let available = process_mask().map_or(available, |mask| available.min(mask.count_ones() as usize));
    if let Some(requested) = requested {
        return requested.min(available);
    }
    if packet_frames == 6144 && available > 6 && measured_7950x() {
        if tuned_limit == 8 && available <= 8 {
            return available;
        }
        return 6;
    }
    if available > tuned_limit && packet_frames == 10_240 && measured_7950x() {
        return tuned_limit;
    }
    available
}

#[cfg(windows)]
use crate::affinity::process_mask;

// Core-count tuning is qualified only on this CPU and packet size.
#[cfg(all(windows, target_arch = "x86_64"))]
fn measured_7950x() -> bool {
    use std::arch::x86_64::__cpuid;
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return false;
    }
    let mut name = [0u8; 48];
    for (leaf, chunk) in (0x8000_0002..=0x8000_0004).zip(name.chunks_exact_mut(16)) {
        let r = __cpuid(leaf);
        for (out, word) in chunk.chunks_exact_mut(4).zip([r.eax, r.ebx, r.ecx, r.edx]) {
            out.copy_from_slice(&word.to_le_bytes());
        }
    }
    std::str::from_utf8(&name)
        .is_ok_and(|s| s.trim_matches([' ', '\0']) == "AMD Ryzen 9 7950X 16-Core Processor")
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn measured_7950x() -> bool {
    false
}

/// Affinity masks for the ordered writer and packet workers, respectively.
#[derive(Clone, Copy)]
pub(super) struct Placement {
    writer: usize,
    workers: usize,
}

#[cfg(all(windows, target_arch = "x86_64"))]
use crate::affinity::smt as affinity;

pub(super) fn live_placement(budget: usize, packet_frames: usize, requested: Option<usize>) -> Option<Placement> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    if packet_frames == 6144 && (budget == 16 || requested.is_none()) && measured_7950x() {
        let cores = affinity::physical_cores()?;
        if cores.count_ones() == 16 {
            let mut workers = cores;
            for _ in 0..8 {
                workers &= workers - 1;
            }
            return Some(Placement { writer: cores ^ workers, workers });
        }
    }
    let _ = (budget, packet_frames, requested);
    None
}

pub(super) fn run<const GROUP_READY: bool, T: Send + 'static>(
    first: Frame,
    workers: usize,
    placement: Option<Placement>,
    mut next: impl FnMut(&mut Frame) -> IoResult<ControlFlow<T>> + Send + 'static,
    process: impl Fn(&mut Frame) -> crate::Result<()> + Send + Sync + 'static,
    mut write: impl FnMut(&Frame, bool) -> IoResult<()>,
) -> IoResult<T> {
    let (recycle, buffers) = mpsc::channel();
    recycle.send(first)?;
    for _ in 1..workers * 2 {
        recycle.send(Frame::default())?;
    }
    let process = Arc::new(process);
    let mut jobs = Vec::with_capacity(workers);
    let mut results = Vec::with_capacity(workers);
    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let (submit, work) = mpsc::sync_channel::<Frame>(1);
        let (done, receive) = mpsc::sync_channel(1);
        let process = Arc::clone(&process);
        handles.push(thread::Builder::new().spawn(move || {
            #[cfg(all(windows, target_arch = "x86_64"))]
            let _affinity = placement.map(|p| affinity::Guard::enter(p.workers));
            for mut frame in work {
                let result = process(&mut frame).map(|()| frame);
                if done.send(result).is_err() {
                    break;
                }
            }
        })?);
        jobs.push(submit);
        results.push(receive);
    }
    // A paused input can block the reader indefinitely. The writer can still
    // deliver verified packets, or return an error, without waiting for input.
    let reader = thread::Builder::new().spawn(move || -> std::result::Result<T, String> {
        for job in jobs.iter().cycle() {
            let mut frame = buffers.recv().map_err(|e| e.to_string())?;
            if let ControlFlow::Break(end) = next(&mut frame).map_err(|e| e.to_string())? {
                return Ok(end);
            }
            job.send(frame)
                .map_err(|_| "packet worker stopped".to_owned())?;
        }
        unreachable!("nonempty worker pool")
    })?;
    #[cfg(all(windows, target_arch = "x86_64"))]
    let _affinity = placement.map(|p| affinity::Guard::enter(p.writer));
    let mut slots = results.iter().cycle();
    let mut slot = slots.next().expect("nonempty worker pool");
    let mut ready = None;
    loop {
        let Some(result) = ready.take().or_else(|| slot.recv().ok()) else {
            break;
        };
        let frame = result?;
        slot = slots.next().expect("nonempty worker pool");
        if GROUP_READY {
            ready = slot.try_recv().ok();
        }
        // Flush before blocking for input or reporting a later packet error.
        write(&frame, !matches!(ready, Some(Ok(_))))?;
        let _ = recycle.send(frame);
    }
    drop(recycle);
    drop(results);
    let end = reader.join().map_err(|_| "packet reader panicked")??;
    for worker in handles {
        worker.join().map_err(|_| "packet worker panicked")?;
    }
    Ok(end)
}
