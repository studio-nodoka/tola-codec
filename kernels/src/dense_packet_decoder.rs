//! Decode the ordinary Live blocks in stream order across packet boundaries.
use super::*;
use std::ops::ControlFlow;

struct Packets<R> {
    input: R,
    summary: Summary,
    short: bool,
    stride: usize,
    file: bool,
}

impl<R: Read> Packets<R> {
    fn next(&mut self, frame: &mut Frame) -> IoResult<ControlFlow<u64>> {
        {
            let count = word(&mut self.input)?;
            if count == 0 {
                let mut total = [0; 8];
                self.input.read_exact(&mut total)?;
                let crc = std::mem::take(&mut self.summary.checksum).finalize();
                if u64::from_le_bytes(total) != self.summary.samples
                    || word(&mut self.input)? != crc
                {
                    return Err("invalid T6D1 end record".into());
                }
                if self.file && self.input.read(&mut [0])? != 0 {
                    return Err("trailing data after T6D1 end record".into());
                }
                return Ok(ControlFlow::Break(self.summary.samples));
            }
            if count as usize > PACKET_FRAMES {
                return Err("oversized T6D1 region".into());
            }
            self.summary.region(count)?;
            if self.short {
                return Err("extra data after final Live packet".into());
            }
            frame.samples = count as usize;
            self.short = frame.samples < PACKET_FRAMES;
        }
        frame.read_encoded(&mut self.input, frame.samples * self.stride)?;
        self.summary.block(frame);
        Ok(ControlFlow::Continue(()))
    }
}

pub(super) fn restore(frame: &mut Frame, format: Format) -> crate::Result<()> {
    restore_payload(
        &mut frame.pcm,
        format,
        frame.samples,
        frame.mode,
        &frame.payload,
        frame.crc,
    )
}

pub(super) fn restore_payload(
    pcm: &mut Vec<u8>,
    format: Format,
    samples: usize,
    mode: u8,
    payload: &[u8],
    crc: u32,
) -> crate::Result<()> {
    unpack_payload(pcm, format, samples, mode, payload)?;
    if crc32fast::hash(pcm) != crc {
        return Err("T6D1 PCM checksum mismatch");
    }
    Ok(())
}

pub(super) fn unpack_payload(
    pcm: &mut Vec<u8>,
    format: Format,
    samples: usize,
    mode: u8,
    payload: &[u8],
) -> crate::Result<()> {
    pcm.clear();
    Frame::restore_frame(pcm, format, samples, mode, payload)?;
    if pcm.len() != samples * format.stride() {
        return Err("invalid decoded packet length");
    }
    Ok(())
}

pub(super) fn decode(
    input: impl Read + Send + 'static,
    mut dst: impl Write,
    format: Format,
    requested: Option<usize>,
    file: bool,
) -> IoResult<u64> {
    let mut packets = Packets {
        input,
        summary: Summary::default(),
        short: false,
        stride: format.stride(),
        file,
    };
    let mut frame = Frame::default();
    let mut write = |frame: &Frame| -> IoResult<()> {
        dst.write_all(&frame.pcm)?;
        dst.flush()?;
        Ok(())
    };
    if let ControlFlow::Break(end) = packets.next(&mut frame)? {
        return Ok(end);
    }
    restore(&mut frame, format)?;
    write(&frame)?;
    let workers = packet_pool::worker_count(requested, frame.samples, 6);
    if workers == 1 {
        loop {
            if let ControlFlow::Break(end) = packets.next(&mut frame)? {
                return Ok(end);
            }
            restore(&mut frame, format)?;
            write(&frame)?;
        }
    }
    let placement = packet_pool::live_placement(workers, frame.samples, requested);
    let (workers, capacity) = if placement.is_some() {
        (8, 32)
    } else {
        (workers, 4)
    };
    let mut batch = BufWriter::with_capacity(capacity * frame.pcm.len(), dst);
    packet_pool::run::<true, _>(
        frame,
        workers,
        placement,
        move |frame| packets.next(frame),
        move |frame| restore(frame, format),
        |frame, flush| {
            if flush && batch.buffer().is_empty() {
                batch.get_mut().write_all(&frame.pcm)?;
                batch.get_mut().flush()?;
            } else {
                batch.write_all(&frame.pcm)?;
                if flush {
                    batch.flush()?;
                }
            }
            Ok(())
        },
    )
}
