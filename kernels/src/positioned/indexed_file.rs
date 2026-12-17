use super::*;
use crate::{Frame, indexed};

#[derive(Default)]
struct Worker {
    frame: Frame,
    #[cfg(windows)]
    input: Option<File>,
}

pub(crate) fn restore_at(
    input: &File,
    output: &File,
    workers: usize,
    start: u64,
    outer_wav: Option<&[u8]>,
) -> IoResult<()> {
    let mut header = [0u8; 18];
    read_at(input, start, &mut header)?;
    let (format, frames, bytes) = crate::parse_header(&header)?;
    let native = wave::header(format, bytes);
    let wav = outer_wav.unwrap_or(&native);
    let mut scanner = Scanner {
        offset: start + 18,
        remaining: frames,
    };
    let mut jobs = Vec::with_capacity((frames as usize).div_ceil(Frame::BLOCK_FRAMES));
    let input_len = input.metadata()?.len();
    while let Some(job) = scanner.next(input, input_len, format)? {
        jobs.push(job);
    }

    restore_jobs(input, output, wav, workers, format, bytes, jobs)
}
#[cfg(tola_file)]
fn restore_jobs(
    input: &File,
    output: &File,
    wav: &[u8],
    workers: usize,
    format: Format,
    bytes: u32,
    jobs: Vec<Job>,
) -> IoResult<()> {
    let mut writer = AtOffset {
        file: output,
        offset: 0,
    };
    writer.write_all(&wav)?;
    // The scan already established the largest valid compressed packet.
    // Reserve it once per active worker so a slightly larger packet never
    // doubles the backing allocation halfway through a recording.
    let max_payload = jobs.iter().map(|job| job.length).max().unwrap_or(0);
    indexed::ordered(
        jobs.len(),
        workers,
        |state: &mut Worker, i, mut pcm| {
            #[cfg(windows)]
            let input = {
                if state.input.is_none() {
                    state.input = independent(input, 0x80000000);
                }
                state.input.as_ref().unwrap_or(input)
            };
            let job = &jobs[i];
            let frame = &mut state.frame;
            if frame.payload.capacity() < max_payload {
                frame
                    .payload
                    .reserve_exact(max_payload - frame.payload.len());
            }
            // Only grow the initialized prefix. read_at overwrites every
            // requested byte, and the decoder never sees the unused suffix.
            if frame.payload.len() < job.length {
                frame.payload.resize(job.length, 0);
            }
            let payload = &mut frame.payload[..job.length];
            read_at(input, job.offset, payload).map_err(|_| "compressed frame read failed")?;
            let n = job.samples * format.stride();
            pcm.clear();
            pcm.reserve(n);
            Frame::restore_frame(&mut pcm, format, job.samples, job.mode, payload)?;
            if pcm.len() != n || crate::sgc_pcm::checksum(&pcm) != job.crc {
                return Err("PCM checksum mismatch");
            }
            Ok(pcm)
        },
        |pcm| {
            writer.write_all(&pcm)?;
            Ok(pcm)
        },
    )?;
    if bytes & 1 != 0 {
        writer.write_all(&[0])?;
    }
    Ok(())
}
// Compiled within the kernel's positioned decoder, sharing its worker buffers.
#[cfg(tola_file)]
pub(crate) fn restore_packed(
    input: &File,
    output: &File,
    header: &[u8; 18],
    start: u64,
    end: u64,
    wav: &[u8],
    workers: usize,
    points: &[u64],
    spacing: usize,
    expected_crc: Option<u32>,
    mut hash_pcm: Option<&mut dyn FnMut(&[u8])>,
    unmark: fn(usize, u32, &mut [u8; 8]) -> bool,
) -> IoResult<()> {
    let (format, frames, bytes) = crate::parse_header(header)?;
    let block = Frame::BLOCK_FRAMES;
    let dense = spacing == 1 && frames > 0 && hash_pcm.is_none();
    let count = (frames as usize).div_ceil(block);
    let stride = format.stride();
    let mut largest = 0;
    if dense {
        if points.len() != count - 1 {
            return Err("invalid dense seek table".into());
        }
        let mut previous = start;
        // Validate every extent before using it for allocation or positioned I/O.
        for (i, stop) in points
            .iter()
            .map(|&v| v.checked_add(start))
            .chain([Some(end)])
            .enumerate()
        {
            let next = stop.ok_or("packed offset overflow")?;
            let n = next
                .checked_sub(previous)
                .ok_or("unordered packet offsets")?;
            let samples = (frames as usize - i * block).min(block);
            if !(8..=8 + (stride * samples) as u64).contains(&n) {
                return Err("invalid packet span".into());
            }
            largest = largest.max(n as usize);
            previous = next;
        }
    }
    if dense && workers > 1 {
        let output_length = wav.len() as u64 + u64::from(bytes) + u64::from(bytes & 1);
        output.set_len(output_length)?;
        let mut writer = AtOffset {
            file: output,
            offset: 0,
        };
        writer.write_all(wav)?;
        let mut checksum = crc32fast::Hasher::new();
        // Keep the ordered writer fed without starting a full pool for
        // short recordings. Each worker owns both a packet and a side lane.
        // The 24-bit wide predictor benefits from more parallel work.
        let workers = match (format.channels, format.width) {
            (2, 2) => workers.min(8 + count / 48),
            (2, 3) => workers.min(12 + count / 80),
            _ => workers,
        };
        // The dense table gives the exact range of each packet. Read its
        // header and payload together, then emit PCM in recording order.
        // Packet sizes vary between recordings. A single allocation avoids
        // leaving differently sized holes in a long-running player's heap.
        // Give each worker its own slice for the lifetime of this transfer.
        struct Reader<'a> {
            #[cfg(windows)]
            input: Option<File>,
            packet: &'a mut [u8],
        }
        let workers = indexed::width(workers, count).max(1);
        let capacity = largest.checked_mul(workers).ok_or("packet buffer overflow")?;
        let mut storage = vec![0u8; capacity];
        let mut packets = storage.chunks_exact_mut(largest);
        indexed::with_backlog(
            count,
            workers,
            indexed::Backlog::DenseDecode,
            || Reader {
                #[cfg(windows)]
                input: None,
                packet: packets.next().unwrap(),
            },
            |state, i, mut pcm| {
                #[cfg(windows)]
                let input = {
                    if state.input.is_none() {
                        state.input = independent(input, 0x80000000);
                    }
                    state.input.as_ref().unwrap_or(input)
                };
                let buf = &mut state.packet;
                let samples = (frames as usize - i * block).min(block);
                let size = samples * stride;
                let offset = if i == 0 { start } else { start + points[i - 1] };
                let stop = if i + 1 == count {
                    end
                } else {
                    start + points[i]
                };
                let packet = &mut buf[..(stop - offset) as usize];
                read_at(input, offset, packet).map_err(|_| "packed packet read failed")?;
                let mut header = *packet.first_chunk::<8>().unwrap();
                if !unmark(i, samples as u32, &mut header) {
                    return Err("invalid packed position");
                }
                let mut h = [0; 9];
                h[..4].copy_from_slice(&header[..4]);
                h[5..].copy_from_slice(&header[4..]);
                let (mode, n, crc) = Frame::parse_block_header(&h, size)?;
                if n + 8 != packet.len() {
                    return Err("seek table disagrees with audio");
                }

                pcm.clear();
                pcm.reserve_exact(size);
                Frame::restore_frame(&mut pcm, format, samples, mode, &packet[8..])?;
                if pcm.len() != size || crate::sgc_pcm::checksum(&pcm) != crc {
                    return Err("PCM checksum mismatch");
                }
                Ok((pcm, crc))
            },
            |(pcm, crc)| {
                if expected_crc.is_some() {
                    checksum.combine(&crc32fast::Hasher::new_with_initial_len(
                        crc,
                        pcm.len() as u64,
                    ));
                }
                writer.write_all(&pcm)?;
                Ok(pcm)
            },
        )?;
        if expected_crc.is_some_and(|v| checksum.finalize() != v) {
            return Err("whole-recording checksum mismatch".into());
        }
        if bytes & 1 != 0 {
            writer.write_all(&[0])?;
        }
        return Ok(());
    }
    let mut sink = (workers == 1).then(|| BufWriter::with_capacity(64 * 1024, output));
    if let Some(sink) = &mut sink {
        sink.write_all(wav)?;
    } else if hash_pcm.is_some() {
        return Err("ordered PCM hash requires the serial packed reader".into());
    }
    let mut pcm = Vec::new();
    // The serial reader consumes the eight-byte header separately. Reserve
    // the largest validated body once, without touching the unused suffix.
    let mut payload = Vec::with_capacity(largest.saturating_sub(8));
    let mut jobs = Vec::with_capacity(if workers == 1 {
        0
    } else {
        (frames as usize).div_ceil(block)
    });
    let mut i = 0usize;
    let mut pos = start;
    let mut crc = crc32fast::Hasher::new();
    let mut left = frames as usize;
    while left != 0 {
        if i != 0
            && i.is_multiple_of(spacing)
            && points.get(i / spacing - 1) != Some(&(pos - start))
        {
            return Err("seek table disagrees with audio".into());
        }
        let samples = left.min(block);
        let size = samples * format.stride();
        let mut packed = [0; 8];
        read_at(input, pos, &mut packed)?;
        if !unmark(i, samples as u32, &mut packed) {
            return Err("invalid packed position".into());
        }
        let mut h = [0; 9];
        h[..4].copy_from_slice(&packed[..4]);
        h[5..].copy_from_slice(&packed[4..]);
        let (mode, length, check) = Frame::parse_block_header(&h, size)?;
        let payload_offset = pos.checked_add(8).ok_or("block offset overflow")?;
        pos = payload_offset
            .checked_add(length as u64)
            .filter(|p| *p <= end)
            .ok_or("truncated packed audio")?;
        if expected_crc.is_some() {
            crc.combine(&crc32fast::Hasher::new_with_initial_len(check, size as u64));
        }
        if let Some(sink) = &mut sink {
            if payload.len() < length {
                payload.resize(length, 0);
            }
            let body = &mut payload[..length];
            read_at(input, payload_offset, body)?;
            pcm.clear();
            pcm.reserve(size);
            Frame::restore_frame(&mut pcm, format, samples, mode, body)?;
            if pcm.len() != size || crate::sgc_pcm::checksum(&pcm) != check {
                return Err("PCM checksum mismatch".into());
            }
            if let Some(hash) = &mut hash_pcm {
                hash(&pcm);
            }
            sink.write_all(&pcm)?;
        } else {
            jobs.push(Job {
                mode,
                crc: check,
                offset: payload_offset,
                length,
                samples,
            });
        }
        i += 1;
        left -= samples;
    }
    if pos != end || expected_crc.is_some_and(|expected| crc.finalize() != expected) {
        return Err("whole-recording checksum or length mismatch".into());
    }
    if let Some(mut sink) = sink {
        if bytes & 1 != 0 {
            sink.write_all(&[0])?;
        }
        sink.flush()?;
        return Ok(());
    }
    // All lengths and the seek table are known before parallel writes begin.
    let length = (wav.len() as u64)
        .checked_add(u64::from(bytes) + u64::from(bytes & 1))
        .ok_or("PCM output length overflow")?;
    output.set_len(length)?;
    restore_jobs(input, output, wav, workers, format, bytes, jobs)
}
#[cfg(not(tola_file))]
fn restore_jobs(
    input: &File,
    output: &File,
    wav: &[u8],
    workers: usize,
    format: Format,
    bytes: u32,
    jobs: Vec<Job>,
) -> IoResult<()> {
    let mut writer = AtOffset {
        file: output,
        offset: 0,
    };
    writer.write_all(&wav)?;
    // The scan already established the largest valid compressed packet.
    // Reserve it once per active worker so a slightly larger packet never
    // doubles the backing allocation halfway through a recording.
    let max_payload = jobs.iter().map(|job| job.length).max().unwrap_or(0);
    let buffers = Mutex::new(Vec::new());
    indexed::ordered(
        jobs.len(),
        workers,
        |state: &mut Worker, i| {
            #[cfg(windows)]
            let input = {
                if state.input.is_none() {
                    state.input = independent(input, 0x80000000);
                }
                state.input.as_ref().unwrap_or(input)
            };
            let job = &jobs[i];
            let frame = &mut state.frame;
            if frame.payload.capacity() < max_payload {
                frame.payload.reserve_exact(max_payload - frame.payload.len());
            }
            // Only grow the initialized prefix. read_at overwrites every
            // requested byte, and the decoder never sees the unused suffix.
            if frame.payload.len() < job.length {
                frame.payload.resize(job.length, 0);
            }
            let payload = &mut frame.payload[..job.length];
            read_at(input, job.offset, payload)
                .map_err(|_| "compressed frame read failed")?;
            let n = job.samples * format.stride();
            let mut pcm = buffers.lock().unwrap().pop().unwrap_or_else(Vec::new);
            pcm.clear();
            pcm.reserve(n);
            Frame::restore_frame(&mut pcm, format, job.samples, job.mode, payload)?;
            if pcm.len() != n || crc32fast::hash(&pcm) != job.crc {
                return Err("PCM checksum mismatch");
            }
            Ok(pcm)
        },
        |pcm| {
            writer.write_all(&pcm)?;
            buffers.lock().unwrap().push(pcm);
            Ok(())
        },
    )?;
    if bytes & 1 != 0 {
        writer.write_all(&[0])?;
    }
    Ok(())
}
// Compiled within the kernel's positioned decoder, sharing its worker buffers.
#[cfg(not(tola_file))]
pub(crate) fn restore_packed(
    input: &File,
    output: &File,
    header: &[u8; 18],
    start: u64,
    end: u64,
    wav: &[u8],
    workers: usize,
    points: &[u64],
    spacing: usize,
    expected_crc: Option<u32>,
    mut hash_pcm: Option<&mut dyn FnMut(&[u8])>,
    unmark: fn(usize, u32, &mut [u8; 8]) -> bool,
) -> IoResult<()> {
    let (format, frames, bytes) = crate::parse_header(header)?;
    let block = Frame::BLOCK_FRAMES;
    let mut sink = (workers == 1).then(|| BufWriter::with_capacity(64 * 1024, output));
    if let Some(sink) = &mut sink {
        sink.write_all(wav)?;
    } else if hash_pcm.is_some() {
        return Err("ordered PCM hash requires the serial packed reader".into());
    }
    let mut pcm = Vec::new();
    let mut payload = Vec::new();
    let mut jobs = Vec::with_capacity(if workers == 1 {
        0
    } else {
        (frames as usize).div_ceil(block)
    });
    let mut i = 0usize;
    let mut pos = start;
    let mut crc = crc32fast::Hasher::new();
    let mut left = frames as usize;
    while left != 0 {
        if i != 0
            && i.is_multiple_of(spacing)
            && points.get(i / spacing - 1) != Some(&(pos - start))
        {
            return Err("seek table disagrees with audio".into());
        }
        let samples = left.min(block);
        let size = samples * format.stride();
        let mut packed = [0; 8];
        read_at(input, pos, &mut packed)?;
        if !unmark(i, samples as u32, &mut packed) {
            return Err("invalid packed position".into());
        }
        let mut h = [0; 9];
        h[..4].copy_from_slice(&packed[..4]);
        h[5..].copy_from_slice(&packed[4..]);
        let (mode, length, check) = Frame::parse_block_header(&h, size)?;
        let payload_offset = pos.checked_add(8).ok_or("block offset overflow")?;
        pos = payload_offset
            .checked_add(length as u64)
            .filter(|p| *p <= end)
            .ok_or("truncated packed audio")?;
        if expected_crc.is_some() {
            crc.combine(&crc32fast::Hasher::new_with_initial_len(check, size as u64));
        }
        if let Some(sink) = &mut sink {
            payload.resize(length, 0);
            read_at(input, payload_offset, &mut payload)?;
            pcm.clear();
            pcm.reserve(size);
            Frame::restore_frame(&mut pcm, format, samples, mode, &payload)?;
            if pcm.len() != size || crc32fast::hash(&pcm) != check {
                return Err("PCM checksum mismatch".into());
            }
            if let Some(hash) = &mut hash_pcm {
                hash(&pcm);
            }
            sink.write_all(&pcm)?;
        } else {
            jobs.push(Job {
                mode,
                crc: check,
                offset: payload_offset,
                length,
                samples,
            });
        }
        i += 1;
        left -= samples;
    }
    if pos != end || expected_crc.is_some_and(|expected| crc.finalize() != expected) {
        return Err("whole-recording checksum or length mismatch".into());
    }
    if let Some(mut sink) = sink {
        if bytes & 1 != 0 {
            sink.write_all(&[0])?;
        }
        sink.flush()?;
        return Ok(());
    }
    // All lengths and the seek table are known before parallel writes begin.
    let length = (wav.len() as u64)
        .checked_add(u64::from(bytes) + u64::from(bytes & 1))
        .ok_or("PCM output length overflow")?;
    output.set_len(length)?;
    restore_jobs(input, output, wav, workers, format, bytes, jobs)
}
