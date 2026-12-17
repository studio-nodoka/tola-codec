//! Compare reconstructed audio directly to the source's PCM extent.
//! Verification never allocates a second recording or writes a temporary WAV.
use super::*;

struct Compare<R>(R);
impl<R: Read> Write for Compare<R> {
    fn write(&mut self, pcm: &[u8]) -> io::Result<usize> {
        let mut buf = [0u8; 16384];
        for chunk in pcm.chunks(buf.len()) {
            self.0.read_exact(&mut buf[..chunk.len()])?;
            if &buf[..chunk.len()] != chunk {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "encoder verification failed: PCM mismatch",
                ));
            }
        }
        Ok(pcm.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn check(
    expected: &Header,
    mut encoded: File,
    source: &mut File,
    offset: u64,
    bytes: u32,
    workers: usize,
) -> AnyResult<()> {
    encoded.rewind()?;
    let h = Header::read(&mut encoded)?;
    if h.profile != expected.profile
        || h.audio != expected.audio
        || h.sample != expected.sample
        || h.mask != expected.mask
        || h.frames != expected.frames
        || h.strong != expected.strong
        || h.native != expected.native
        || h.adaptive_multichannel != expected.adaptive_multichannel
    {
        return Err("encoder verification failed: audio header mismatch".into());
    }
    source.seek(SeekFrom::Start(offset))?;
    let mut sink = Compare(source.take(u64::from(bytes)));
    let mut input = BufReader::with_capacity(65536, encoded);
    let n = if h.native {
        native::decode(&h, input, &mut sink, Some(workers), true)?.0
    } else {
        let n = groups::decode(&h, &mut input, &mut sink, workers)?;
        h.finish_reader(&mut input)?;
        n
    };
    if sink.0.limit() != 0 || Some(n) != expected.frames {
        return Err("encoder verification failed: short recording".into());
    }
    Ok(())
}
