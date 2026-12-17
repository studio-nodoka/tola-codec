use super::*;
use crate::indexed;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(tola_file)]
#[derive(Default)]
struct Worker {
    #[cfg(windows)]
    source: Option<File>,
    ready: bool,
}

#[cfg(tola_file)]
pub(super) fn encode(
    source: &File,
    start: u64,
    dst: &mut impl Write,
    format: Format,
    frames: u32,
    workers: usize,
    gain: Option<super::super::amplitude::Gain>,
    preset: crate::FilePreset,
) -> IoResult<()> {
    use super::super::regional;
    write_encode_header(dst, format, frames)?;
    let block = Frame::BLOCK_FRAMES;
    let frames = frames as usize;
    let count = frames.div_ceil(block);
    let regions: Vec<_> = (0..frames.div_ceil(regional::REGION))
        .map(|_| OnceLock::new())
        .collect();
    let next_pilot = AtomicUsize::new(0);
    let pick = |i: usize, file: &File, pcm: &mut Vec<u8>| {
        *regions[i].get_or_init(|| {
            let first = i * regional::REGION;
            let len = (frames - first).min(regional::REGION);
            regional::file_choice(
                file,
                start + (first * format.stride()) as u64,
                format,
                len,
                gain,
                pcm,
                preset,
            )
        })
    };
    // Bound completed payloads waiting on an earlier packet. Keep
    // at most one extra payload per four workers.
    indexed::with_backlog(
        count,
        workers,
        indexed::Backlog::Encode,
        Worker::default,
        |state: &mut Worker, i, buffer| {
            #[cfg(windows)]
            let file = {
                if !state.ready {
                    state.source = positioned::independent(source, 0x80000000);
                }
                state.source.as_ref().unwrap_or(source)
            };
            #[cfg(not(windows))]
            let file = source;
            // A worker scans pilots only once. Drop its scratch buffer
            // before allocating the first pair of full predictor lanes.
            if !state.ready && format.channels == 2 {
                let mut pilot = Vec::new();
                loop {
                    let n = next_pilot.fetch_add(1, Ordering::Relaxed);
                    if n >= regions.len() {
                        break;
                    }
                    pick(n, file, &mut pilot)?;
                }
            }
            state.ready = true;
            let first = i * block;
            let samples = (frames - first).min(block);
            let selected = if format.channels == 2 {
                // A different worker may have claimed this pilot and not
                // yet entered get_or_init. Allocate only on that cold path.
                pick(first / regional::REGION, file, &mut Vec::new())?
            } else {
                Prediction::Independent
            };
            if buffer.capacity() != 0 {
                crate::sgc_pcm::swap_output(buffer);
            }
            let (mode, payload, crc) = encode_frame(
                file,
                start + (first * format.stride()) as u64,
                samples,
                format,
                selected,
                gain,
                i == 0,
            )?;
            Ok(Frame {
                mode,
                payload,
                crc,
                samples,
                ..Frame::default()
            })
        },
        |frame| {
            frame.write_encoded(dst)?;
            Ok(frame.payload)
        },
    )?;
    dst.flush()?;
    Ok(())
}

#[cfg(not(tola_file))]
#[derive(Default)]
struct Worker {
    #[cfg(windows)]
    source: Option<File>,
    pilot: Vec<u8>,
    ready: bool,
}

#[cfg(not(tola_file))]
pub(super) fn encode(
    source: &File,
    start: u64,
    dst: &mut impl Write,
    format: Format,
    frames: u32,
    workers: usize,
    gain: Option<super::super::amplitude::Gain>,
    preset: crate::FilePreset,
) -> IoResult<()> {
    use super::super::regional;
    write_encode_header(dst, format, frames)?;
    let block = Frame::BLOCK_FRAMES;
    let frames = frames as usize;
    let count = frames.div_ceil(block);
    let regions: Vec<_> = (0..frames.div_ceil(regional::REGION))
        .map(|_| OnceLock::new())
        .collect();
    let next_pilot = AtomicUsize::new(0);
    let pick = |i: usize, file: &File, pcm: &mut Vec<u8>| {
        *regions[i].get_or_init(|| {
            let first = i * regional::REGION;
            let len = (frames - first).min(regional::REGION);
            regional::file_choice(
                file,
                start + (first * format.stride()) as u64,
                format,
                len,
                gain,
                pcm,
                preset,
            )
        })
    };
    // A writer releases its output allocation only after consuming the
    // entire frame. Let the next available worker reuse it across packets.
    let buffers = std::sync::Mutex::new(Vec::new());
    indexed::ordered(
        count,
        workers,
        |state: &mut Worker, i| {
            #[cfg(windows)]
            let file = {
                if !state.ready {
                    state.source = positioned::independent(source, 0x80000000);
                }
                state.source.as_ref().unwrap_or(source)
            };
            #[cfg(not(windows))]
            let file = source;
            if !state.ready && format.channels == 2 {
                loop {
                    let n = next_pilot.fetch_add(1, Ordering::Relaxed);
                    if n >= regions.len() {
                        break;
                    }
                    pick(n, file, &mut state.pilot)?;
                }
            }
            state.ready = true;
            let first = i * block;
            let samples = (frames - first).min(block);
            let selected = if format.channels == 2 {
                pick(first / regional::REGION, file, &mut state.pilot)?
            } else {
                Prediction::Independent
            };
            if let Some(buffer) = buffers.lock().unwrap().pop() {
                crate::sgc_pcm::swap_output(buffer);
            }
            let (mode, payload, crc) = encode_frame(
                file,
                start + (first * format.stride()) as u64,
                samples,
                format,
                selected,
                gain,
                i == 0,
            )?;
            Ok(Frame {
                mode,
                payload,
                crc,
                samples,
                ..Frame::default()
            })
        },
        |frame| {
            frame.write_encoded(dst)?;
            buffers.lock().unwrap().push(frame.payload);
            Ok(())
        },
    )?;
    dst.flush()?;
    Ok(())
}
