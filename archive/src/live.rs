//! Incremental playback on an open transport. A bounded queue supplies the pinned decoder.
use super::*;
use std::{
    io::Cursor,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread::{self, JoinHandle},
};

#[derive(Clone, Copy)]
pub struct LiveFormat {
    pub audio: Format,
    pub sample: Sample,
    pub mask: u32,
}

/// Pull decoder for callers that already own a blocking socket or reader.
pub fn decode_live(
    input: impl Read + Send + 'static,
    out: impl Write,
    format: impl FnOnce(LiveFormat) -> io::Result<()>,
) -> AnyResult<u64> {
    let mut input = BufReader::new(input);
    let h = Header::read(&mut input)?;
    if h.profile != Profile::Live {
        return Err("expected an open-length TOLA program".into());
    }
    format(LiveFormat {
        audio: h.audio,
        sample: h.sample,
        mask: h.mask,
    })?;
    if h.native {
        Ok(native::decode(&h, input, out, Some(available(None)), true)?.0)
    } else {
        let n = groups::decode(&h, &mut input, out, available(None))?;
        h.finish_reader(&mut input)?;
        Ok(n)
    }
}
struct Feed {
    recv: Receiver<Vec<u8>>,
    current: Cursor<Vec<u8>>,
}
impl Read for Feed {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.current.position() == self.current.get_ref().len() as u64 {
            let Ok(b) = self.recv.recv() else {
                return Ok(0);
            };
            self.current = Cursor::new(b);
        }
        self.current.read(out)
    }
}
/// Push arbitrary fragments, then finish to verify the recording digest and join the decoder.
pub struct LiveDecoder {
    tx: Option<SyncSender<Vec<u8>>>,
    worker: Option<JoinHandle<ResultFrames>>,
}
type ResultFrames = std::result::Result<u64, String>;
impl LiveDecoder {
    pub fn open(
        out: impl Write + Send + 'static,
        format: impl FnOnce(LiveFormat) -> io::Result<()> + Send + 'static,
    ) -> AnyResult<Self> {
        Self::worker(move |input| decode_live(input, out, format))
    }
    fn worker(run: impl FnOnce(Feed) -> AnyResult<u64> + Send + 'static) -> AnyResult<Self> {
        let (tx, recv) = sync_channel(1);
        let worker = thread::Builder::new()
            .name("tola-live".into())
            .spawn(move || {
                run(Feed {
                    recv,
                    current: Cursor::new(Vec::new()),
                })
                .map_err(|e| e.to_string())
            })?;
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
        })
    }
    pub fn push(&mut self, bytes: &[u8]) -> AnyResult<()> {
        for chunk in bytes.chunks(32768) {
            if self
                .tx
                .as_ref()
                .ok_or("decoder closed")?
                .send(chunk.to_vec())
                .is_err()
            {
                return Err("live decoder stopped; finish to retrieve the decoder result".into());
            }
        }
        Ok(())
    }
    pub fn finish(mut self) -> AnyResult<u64> {
        self.tx.take();
        self.worker
            .take()
            .unwrap()
            .join()
            .map_err(|_| "live decoder panicked")?
            .map_err(Into::into)
    }
}
impl Drop for LiveDecoder {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Encode an open PCM transport with the same native/striped framing as the CLI.
pub fn encode_live(
    format: LiveFormat,
    input: impl Read + Send + 'static,
    mut out: impl Write,
    threads: Option<usize>,
) -> AnyResult<()> {
    let f = format.audio;
    let mut h = Header {
        profile: Profile::Live,
        audio: f,
        sample: format.sample,
        adaptive_multichannel: Header::supports_adaptive_multichannel(f, format.sample),
        mask: format.mask,
        frames: None,
        strong: false,
        aligned: false,
        native: f.channels <= 2
            && format.sample.is_native_pcm(f.width)
            && f.rate.checked_mul(f.stride() as u32).is_some(),
        tags: Metadata::default(),
    };
    if f.stride() == 0 {
        return Err("zero live frame width".into());
    }
    h.aligned = !h.native && index::first_limit(&h) < groups::stripe_limit(&h);
    h.write(&mut out)?;
    out.flush()?;
    let workers = available(threads);
    if h.native {
        native::encode_live(&h, input, out, Some(workers))
    } else {
        groups::encode(&h, input, out, workers, false)
    }
}
/// Fragmented input variant for applications that receive PCM incrementally.
pub struct LiveEncoder(LiveDecoder);
impl LiveEncoder {
    pub fn open(
        format: LiveFormat,
        out: impl Write + Send + 'static,
        threads: Option<usize>,
    ) -> AnyResult<Self> {
        Ok(Self(LiveDecoder::worker(move |input| {
            encode_live(format, input, out, threads)?;
            Ok(0)
        })?))
    }
    pub fn push(&mut self, pcm: &[u8]) -> AnyResult<()> {
        self.0.push(pcm)
    }
    pub fn finish(self) -> AnyResult<()> {
        self.0.finish().map(|_| ())
    }
}
