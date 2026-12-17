// A reader without positioned file access retains one region to sample its middle.
// The regular file path above reads only the pilot and keeps encoding blocks independent.
pub(crate) fn encode_reader(
    mut src: impl Read,
    mut dst: impl Write,
    format: Format,
    mut frames: usize,
    gain: Option<Gain>,
    workers: usize,
    preset: crate::FilePreset,
) -> IoResult<()> {
    let mut first = true;
    let mut encode_blocks = |src: &mut dyn Read, dst: &mut _, count, prediction| -> IoResult<()> {
        parallel::blocks(
            count,
            Frame::BLOCK_FRAMES,
            workers,
            |frame: &mut Frame, n| {
                frame.pcm.resize(n * format.stride(), 0);
                src.read_exact(&mut frame.pcm)?;
                frame.first = std::mem::take(&mut first);
                Ok(())
            },
            |frame| {
                frame.crc = crc32fast::hash(&frame.pcm);
                frame.payload = Vec::new();
                (frame.mode, frame.payload) = if frame.first {
                    super::entry::encode(format, &mut frame.pcm, prediction, gain, frame.crc)
                } else {
                    encode_with_policy(format, &frame.pcm, prediction, gain)
                };
                Ok(())
            },
            |frame| frame.write_encoded(dst),
        )
    };
    let mut region = Vec::new();
    while frames > 0 {
        let count = frames.min(REGION);
        region.resize(count * format.stride(), 0);
        src.read_exact(&mut region)?;
        let pilot = middle(count);
        let prediction = if format.channels == 2 {
            choose(
                format,
                &region[pilot.start * format.stride()..pilot.end * format.stride()],
                gain,
                preset,
            )
        } else {
            Prediction::Independent
        };
        encode_blocks(&mut region.as_slice(), &mut dst, count, prediction)?;
        frames -= count;
    }
    dst.flush()?;
    Ok(())
}
