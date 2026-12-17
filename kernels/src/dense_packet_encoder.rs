//! Bounded packet pipeline for the SGC1 Live.
use super::*;
use std::ops::ControlFlow;

struct Encoder {
    format: Format,
    gain: Option<amplitude::Gain>,
}

impl Encoder {
    fn packet(&self, frame: &mut Frame) {
        frame.crc = crc32fast::hash(&frame.pcm);
        crate::sgc_pcm::swap_output(std::mem::take(&mut frame.payload));
        (frame.mode, frame.payload) = regional::live_packet(self.format, frame, self.gain);
    }
}

fn read_packet(
    input: &mut impl Read,
    frame: &mut Frame,
    bytes: usize,
    stride: usize,
) -> io::Result<()> {
    frame.pcm.resize(bytes, 0);
    let size = fill(input, &mut frame.pcm)?;
    if size % stride != 0 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "partial PCM sample frame",
        ));
    }
    frame.pcm.truncate(size);
    frame.samples = size / stride;
    Ok(())
}

fn write_packet(dst: &mut impl Write, summary: &mut Summary, frame: &Frame) -> IoResult<()> {
    append_packet(dst, summary, frame)?;
    dst.flush()?;
    Ok(())
}

fn append_packet(dst: &mut impl Write, summary: &mut Summary, frame: &Frame) -> IoResult<()> {
    let count = u32::try_from(frame.samples)?;
    summary.region(count)?;
    summary.block(frame);
    dst.write_all(&count.to_le_bytes())?;
    frame.write_encoded(dst)?;
    Ok(())
}

fn finish(dst: &mut impl Write, summary: Summary) -> IoResult<()> {
    dst.write_all(&0u32.to_le_bytes())?;
    dst.write_all(&summary.samples.to_le_bytes())?;
    dst.write_all(&summary.checksum.finalize().to_le_bytes())?;
    dst.flush()?;
    Ok(())
}

pub(super) fn encode(
    mut input: impl Read + Send + 'static,
    mut dst: impl Write,
    format: Format,
    workers: usize,
    packet_frames: usize,
) -> IoResult<()> {
    format.validate()?;
    dst.write_all(&header(format))?;
    dst.flush()?;

    let stride = format.stride();
    let bytes = packet_frames * stride;
    let mut summary = Summary::default();
    let mut first = Frame::default();
    read_packet(&mut input, &mut first, bytes, stride)?;
    if first.samples == 0 {
        return finish(&mut dst, summary);
    }
    let gain = amplitude::detect(&mut Cursor::new(&first.pcm), first.samples, format)?;
    let mut encoder = Encoder { format, gain };
    first.first = true;
    encoder.packet(&mut first);
    first.first = false;
    write_packet(&mut dst, &mut summary, &first)?;
    if first.samples < packet_frames {
        return finish(&mut dst, summary);
    }
    if format.channels == 2 && format.width == 2 && packet_frames < 8192 {
        let mut prefix = Vec::with_capacity(10240 * stride);
        prefix.extend_from_slice(&first.pcm);
        while prefix.len() < 10240 * stride {
            read_packet(&mut input, &mut first, bytes, stride)?;
            if first.samples == 0 {
                return finish(&mut dst, summary);
            }
            let take = (10240 * stride - prefix.len()).min(first.pcm.len());
            prefix.extend_from_slice(&first.pcm[..take]);
            if prefix.len() == 10240 * stride {
                encoder.gain = amplitude::detect(&mut Cursor::new(&prefix), 10240, format)?;
            }
            encoder.packet(&mut first);
            write_packet(&mut dst, &mut summary, &first)?;
            if first.samples < packet_frames {
                return finish(&mut dst, summary);
            }
        }
    }
    // Keep the count, block header and payload in one pipe write per packet.
    // Flushing each packet preserves delivery when capture pauses.
    let mut dst = BufWriter::with_capacity(bytes + 13, dst);

    let mut input = BufReader::with_capacity(bytes * 4, input);
    if workers == 1 {
        loop {
            read_packet(&mut input, &mut first, bytes, stride)?;
            if first.samples == 0 {
                break;
            }
            encoder.packet(&mut first);
            write_packet(&mut dst, &mut summary, &first)?;
            if first.samples < packet_frames {
                break;
            }
        }
        return finish(&mut dst, summary);
    }
    let mut ended = false;
    packet_pool::run::<true, _>(
        first,
        workers,
        None,
        move |frame| {
            if ended {
                return Ok(ControlFlow::Break(()));
            }
            read_packet(&mut input, frame, bytes, stride)?;
            ended = frame.samples < packet_frames;
            Ok(if frame.samples == 0 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        },
        move |frame| {
            encoder.packet(frame);
            Ok(())
        },
        |frame, flush| {
            append_packet(&mut dst, &mut summary, frame)?;
            if flush {
                dst.flush()?;
            }
            Ok(())
        },
    )?;
    finish(&mut dst, summary)
}
