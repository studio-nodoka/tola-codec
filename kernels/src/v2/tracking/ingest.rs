//! Read each seekable input frame into its predictor lanes without retaining a third PCM copy.
use super::{Format, Prediction, encode_untracked, track_lanes};
use crate::{Frame, IoResult, Result, parallel, positioned, sample, wave, write_encode_header};
use std::fs::File;
use std::io::Write;

mod indexed_file;
#[derive(Default)]
struct Work {
    output: Frame,
    selected: Option<Prediction>,
    offset: u64,
    #[cfg(windows)]
    input: Option<File>,
}
#[cfg(tola_file)]
pub(crate) fn encode(
    source: &File,
    mut position: u64,
    mut dst: impl Write,
    format: Format,
    frames: u32,
    workers: usize,
    gain: Option<super::amplitude::Gain>,
    preset: crate::FilePreset,
) -> IoResult<()> {
    format.validate()?;
    wave::writelen(format, frames)?;
    if workers >= 2 {
        return indexed_file::encode(
            source, position, &mut dst, format, frames, workers, gain, preset,
        );
    }
    let start = position;
    let selections = if format.channels == 2 {
        super::regional::from_file(
            source,
            start,
            format,
            frames as usize,
            gain,
            workers,
            preset,
        )?
    } else {
        Vec::new()
    };
    write_encode_header(&mut dst, format, frames)?;
    parallel::blocks(
        frames as usize,
        Frame::BLOCK_FRAMES,
        workers,
        |work: &mut Work, count| {
            work.selected = selections
                .get(
                    ((position - start) / format.stride() as u64 / super::regional::REGION as u64)
                        as usize,
                )
                .copied();
            work.offset = position;
            work.output.samples = count;
            position += (count * format.stride()) as u64;
            Ok(())
        },
        |work| {
            #[cfg(windows)]
            let source = {
                if work.input.is_none() {
                    work.input = positioned::independent(source, 0x80000000);
                }
                work.input.as_ref().unwrap_or(source)
            };
            let frame = &mut work.output;
            // Reuse the previous output after the writer has consumed it.
            crate::sgc_pcm::swap_output(std::mem::take(&mut frame.payload));
            (frame.mode, frame.payload, frame.crc) = encode_frame(
                source,
                work.offset,
                frame.samples,
                format,
                work.selected.unwrap_or(Prediction::Independent),
                gain,
                work.offset == start,
            )?;
            Ok(())
        },
        |work| work.output.write_encoded(&mut dst),
    )?;
    dst.flush()?;
    Ok(())
}

#[cfg(tola_file)]
/// Borrow the complete object representation of initialized sample slots exclusively.
pub(crate) fn lane_bytes(lane: &mut [i32]) -> &mut [u8] {
    // SAFETY: every bit pattern is valid for i32. This slice has the same lifetime
    // and extent as the exclusive sample slice and is never used alongside it.
    unsafe { std::slice::from_raw_parts_mut(lane.as_mut_ptr().cast(), std::mem::size_of_val(lane)) }
}
#[cfg(not(tola_file))]
pub(crate) fn encode(
    source: &File,
    mut position: u64,
    mut dst: impl Write,
    format: Format,
    frames: u32,
    workers: usize,
    gain: Option<super::amplitude::Gain>,
    preset: crate::FilePreset,
) -> IoResult<()> {
    format.validate()?;
    wave::writelen(format, frames)?;
    if workers >= 4 {
        return indexed_file::encode(
            source, position, &mut dst, format, frames, workers, gain, preset,
        );
    }
    let start = position;
    let selections = if format.channels == 2 {
        super::regional::from_file(
            source,
            start,
            format,
            frames as usize,
            gain,
            workers,
            preset,
        )?
    } else {
        Vec::new()
    };
    write_encode_header(&mut dst, format, frames)?;
    parallel::blocks(
        frames as usize,
        Frame::BLOCK_FRAMES,
        workers,
        |work: &mut Work, count| {
            work.selected = selections
                .get(
                    ((position - start) / format.stride() as u64 / super::regional::REGION as u64)
                        as usize,
                )
                .copied();
            work.offset = position;
            work.output.samples = count;
            position += (count * format.stride()) as u64;
            Ok(())
        },
        |work| {
            #[cfg(windows)]
            let source = {
                if work.input.is_none() {
                    work.input = positioned::independent(source, 0x80000000);
                }
                work.input.as_ref().unwrap_or(source)
            };
            let frame = &mut work.output;
            // Reuse the previous output after the writer has consumed it.
            crate::sgc_pcm::swap_output(std::mem::take(&mut frame.payload));
            (frame.mode, frame.payload, frame.crc) = encode_frame(
                source,
                work.offset,
                frame.samples,
                format,
                work.selected.unwrap_or(Prediction::Independent),
                gain,
                work.offset == start,
            )?;
            Ok(())
        },
        |work| work.output.write_encoded(&mut dst),
    )?;
    dst.flush()?;
    Ok(())
}

#[cfg(not(tola_file))]
/// Borrow the complete object representation of initialized sample slots exclusively.
pub(super) fn lane_bytes(lane: &mut [i32]) -> &mut [u8] {
    // SAFETY: every bit pattern is valid for i32. This slice has the same lifetime
    // and extent as the exclusive sample slice and is never used alongside it.
    unsafe { std::slice::from_raw_parts_mut(lane.as_mut_ptr().cast(), std::mem::size_of_val(lane)) }
}

fn read_pcm_lanes(
    source: &File,
    start: u64,
    width: usize,
    left: &mut [i32],
    right: Option<&mut Vec<i32>>,
    hash: &mut crc32fast::Hasher,
) -> Result<i32> {
    let mut read = |offset, bytes: &mut [u8]| -> Result<()> {
        positioned::read_at(source, offset, bytes).map_err(|_| "could not read PCM block")?;
        hash.update(bytes);
        Ok(())
    };
    let frames = left.len();
    let mut grid = 0;
    let Some(right) = right else {
        let lane = lane_bytes(left);
        read(start, &mut lane[..frames * width])?;
        // Expansion proceeds backward so stored i32 values never cover unread source bytes.
        for frame in (0..frames).rev() {
            let value = sample(&lane[frame * width..(frame + 1) * width]);
            grid |= value;
            lane[frame * 4..frame * 4 + 4].copy_from_slice(&value.to_ne_bytes());
        }
        return Ok(grid);
    };
    if width == 2 {
        right.clear();
        read(start, lane_bytes(left))?;
        right.extend(left.iter_mut().map(|sample| {
            let pair = i32::from_le(*sample);
            *sample = i32::from(pair as i16);
            pair >> 16
        }));
        return Ok(0);
    }

    right.resize(frames, 0);
    // Six bytes per stereo24 input frame fit into the four-byte slots for two
    // thirds of the remaining frames. Forward unpacking cannot overtake its input.
    let mut frame = 0;
    while frames - frame > 256 {
        let batch = 2 * (frames - frame) / 3;
        let lane = lane_bytes(&mut left[frame..]);
        read(start + (frame * 6) as u64, &mut lane[..batch * 6])?;
        for (i, right) in right[frame..frame + batch].iter_mut().enumerate() {
            let a = sample(&lane[i * 6..i * 6 + 3]);
            let b = sample(&lane[i * 6 + 3..i * 6 + 6]);
            grid |= a | b;
            lane[i * 4..i * 4 + 4].copy_from_slice(&a.to_ne_bytes());
            *right = b;
        }
        frame += batch;
    }
    if frame < frames {
        // Finish the short tail in one positioned read.
        let mut tail = [0; 256 * 6];
        let bytes = &mut tail[..(frames - frame) * 6];
        read(start + (frame * 6) as u64, bytes)?;
        for ((left, right), pair) in left[frame..]
            .iter_mut()
            .zip(&mut right[frame..])
            .zip(bytes.chunks_exact(6))
        {
            *left = sample(&pair[..3]);
            *right = sample(&pair[3..]);
            grid |= *left | *right;
        }
    }
    Ok(grid)
}

#[cfg(tola_file)]
pub(crate) fn encode_frame(
    source: &File,
    start: u64,
    count: usize,
    format: Format,
    policy: Prediction,
    gain: Option<super::amplitude::Gain>,
    first: bool,
) -> Result<(u8, Vec<u8>, u32)> {
    let stride = format.stride();
    // Preserve only the independent opening. The packet CRC covers the
    // original PCM, while the page checks and filter see zero history.
    let head = super::entry::opening_frames(format.rate);
    let opening = first && format.channels == 2 && count > head;
    let mut prefix = Vec::new();
    let width = usize::from(format.width);
    let mut hash = crc32fast::Hasher::new();
    let len = count * stride;
    let combined = !opening && format.channels == 2 && count == super::fold::COUNT;
    // A folded tail uses the same zero padding as track_lanes. Read it
    // through the normal half-block buffer so packed 24-bit PCM never
    // forces the left predictor lane to grow beyond one block.
    let padded = if count >= 8192 { super::fold::COUNT } else { count };
    let mut read = |offset: usize, buf: &mut [u8]| {
        let n = len.saturating_sub(offset).min(buf.len());
        let (bytes, padding) = buf.split_at_mut(n);
        padding.fill(0);
        if bytes.is_empty() {
            return Ok(());
        }
        positioned::read_at(source, start + offset as u64, bytes)
            .map_err(|_| "could not read PCM block")?;
        if !combined {
            hash.update(bytes);
        }
        if opening && offset == 0 {
            // Even the first half of a full 24-bit packet covers the opening.
            let part = &mut bytes[..head * stride];
            prefix.extend_from_slice(part);
            part.fill(0);
        }
        Ok(())
    };
    let (shift, wide, left, right) =
        if format.channels == 2 && padded == super::fold::COUNT && width == 3 {
            crate::sgc_pcm::read24(read)?
        } else if format.channels == 2 && matches!(width, 2 | 3) {
            crate::sgc_pcm::read(padded, width, |bytes| read(0, bytes))?
        } else {
            let mut left = vec![0; count];
            let mut right = Vec::new();
            let grid = read_pcm_lanes(
                source,
                start,
                width,
                &mut left,
                (format.channels == 2).then_some(&mut right),
                &mut hash,
            )?;
            let shift = if width == 3 {
                grid.trailing_zeros().min(23)
            } else {
                0
            };
            let mut wide = false;
            if width == 3 {
                for v in left.iter_mut().chain(&mut right) {
                    *v >>= shift;
                    wide |= v.unsigned_abs() > 32768;
                }
            }
            (shift, wide, left, right)
        };
    let crc = if combined {
        crate::sgc_pcm::packet_crc(width)
    } else {
        hash.finalize()
    };
    let tracked = track_lanes(format, policy, shift, wide, left, right, gain);
    let use_raw = if opening {
        if let Some((mode, payload)) = tracked.and_then(|packet| {
            super::entry::attach(format, count, &prefix, crc, packet)
        }) {
            return Ok((mode, payload, crc));
        }
        false
    } else if let Some((mode, payload)) = tracked {
        if payload.len() < len {
            return Ok((mode, payload, crc));
        }
        true
    } else {
        false
    };
    // The predictor reused both input allocations. Re-read only the uncommon
    // fallback block, and detect source changes between the two reads.
    let mut raw = vec![0; len];
    positioned::read_at(source, start, &mut raw).map_err(|_| "could not reread PCM block")?;
    if crc32fast::hash(&raw) != crc {
        return Err("source PCM changed during encoding");
    }
    let (mode, payload) = if opening {
        super::encode_with_policy(format, &raw, policy, gain)
    } else if use_raw {
        (0, raw)
    } else {
        encode_untracked(format, &raw)
    };
    Ok((mode, payload, crc))
}

#[cfg(not(tola_file))]
pub(crate) fn encode_frame(
    source: &File,
    start: u64,
    count: usize,
    format: Format,
    policy: Prediction,
    gain: Option<super::amplitude::Gain>,
    first: bool,
) -> Result<(u8, Vec<u8>, u32)> {
    let stride = format.stride();
    if first && format.channels == 2 && count > super::entry::opening_frames(format.rate) {
        let mut raw = vec![0; count * stride];
        positioned::read_at(source, start, &mut raw).map_err(|_| "short first block")?;
        let crc = crc32fast::hash(&raw);
        let (mode, payload) = super::entry::encode(format, &mut raw, policy, gain, crc);
        return Ok((mode, payload, crc));
    }
    let width = usize::from(format.width);
    let mut hash = crc32fast::Hasher::new();
    let (shift, wide, left, right) = if format.channels == 2 && matches!(width, 2 | 3) {
        crate::sgc_pcm::read(count, width, |bytes| {
            positioned::read_at(source, start, bytes).map_err(|_| "could not read PCM block")?;
            hash.update(bytes);
            Ok(())
        })?
    } else {
        let mut left = vec![0; count];
        let mut right = Vec::new();
        let grid = read_pcm_lanes(
            source,
            start,
            width,
            &mut left,
            (format.channels == 2).then_some(&mut right),
            &mut hash,
        )?;
        let shift = if width == 3 {
            grid.trailing_zeros().min(23)
        } else {
            0
        };
        let mut wide = false;
        if width == 3 {
            for v in left.iter_mut().chain(&mut right) {
                *v >>= shift;
                wide |= v.unsigned_abs() > 32768;
            }
        }
        (shift, wide, left, right)
    };
    let crc = hash.finalize();
    let len = count * stride;
    let tracked = track_lanes(format, policy, shift, wide, left, right, gain);
    let use_raw = if let Some((mode, payload)) = tracked {
        if payload.len() < len {
            return Ok((mode, payload, crc));
        }
        true
    } else {
        false
    };
    // The predictor reused both input allocations. Re-read only the uncommon
    // fallback block, and detect source changes between the two reads.
    let mut raw = vec![0; len];
    positioned::read_at(source, start, &mut raw).map_err(|_| "could not reread PCM block")?;
    if crc32fast::hash(&raw) != crc {
        return Err("source PCM changed during encoding");
    }
    let (mode, payload) = if use_raw {
        (0, raw)
    } else {
        encode_untracked(format, &raw)
    };
    Ok((mode, payload, crc))
}
