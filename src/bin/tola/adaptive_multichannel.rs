//! One indexed TOLA stripe carries one independently decodable Adaptive Multichannel packet.
//! Keep all channels together, including for raw fallback and short tails.
use crate::{AnyResult, Header, Profile, index, position, read_u32};
use std::io::{self, Read, Write};
use std::sync::mpsc::sync_channel;
#[path = "adaptive_multichannel/pcm.rs"]
mod pcm;

const FRAMES: usize = 12_288;
const PREFIX: usize = 9;
const TAG: u8 = b'W';

#[derive(Clone, Copy)]
struct Layout {
    ch: usize,
    rate: u32,
    live: bool,
}
impl Layout {
    fn new(h: &Header) -> Self {
        Self {
            ch: h.audio.channels as usize,
            rate: h.audio.rate,
            live: h.profile == Profile::Live,
        }
    }
    fn stride(self) -> usize {
        self.ch * 3
    }
    fn frames(self) -> usize {
        if self.live {
            6144
        } else if self.ch < 8 {
            FRAMES
        } else {
            64_512 / self.ch / 128 * 128
        }
    }
}
pub(super) fn frames(h: &Header) -> usize {
    Layout::new(h).frames()
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

// The packed checksum also lets recovery identify a surviving Live packet
// without reconstructing the signal or guessing a predictor state.
pub(super) fn position_key(body: &[u8]) -> io::Result<u32> {
    if body.len() <= PREFIX || body[0] != TAG {
        return Err(invalid("invalid Adaptive Multichannel packet"));
    }
    Ok(u32::from_le_bytes(body[1..5].try_into().unwrap()) ^ crc32fast::hash(&body[PREFIX..]))
}
fn unpack(f: Layout, body: &[u8], bytes: usize, key: u32, pcm: &mut Vec<u8>) -> io::Result<()> {
    if position_key(body)? != key {
        return Err(invalid("Adaptive Multichannel packet checksum or position mismatch"));
    }
    let check = u32::from_le_bytes(body[5..9].try_into().unwrap());
    let data = &body[PREFIX..];
    if data.len() == bytes {
        pcm.clear();
        pcm.extend_from_slice(data);
    } else {
        pcm::decode(f, data, bytes, pcm).map_err(invalid)?;
    }
    if crc32fast::hash(pcm) != check {
        return Err(invalid("Adaptive Multichannel audio checksum mismatch"));
    }
    Ok(())
}
pub(super) fn valid_length(len: usize, bytes: usize) -> bool {
    len > PREFIX && len <= bytes + PREFIX
}

fn read_body(src: &mut impl Read, body: &mut Vec<u8>, bytes: usize) -> io::Result<()> {
    let len = read_u32(src)? as usize;
    if !valid_length(len, bytes) {
        return Err(invalid("invalid Adaptive Multichannel packet length"));
    }
    // Variable packets grow in small steps instead of doubling a
    // nearly full allocation for every worker on the first louder stripe.
    if len > body.capacity() {
        let capacity = len.next_multiple_of(16 * 1024).min(bytes + PREFIX);
        body.reserve_exact(capacity - body.len());
    }
    body.resize(len, 0);
    src.read_exact(body)
}
pub(super) fn read_packet(
    h: &Header,
    src: &mut impl Read,
    n: u32,
    offset: &mut u64,
    key: u32,
) -> AnyResult<Vec<u8>> {
    let f = Layout::new(h);
    if n == 0 || n as usize > f.frames() {
        return Err("invalid Adaptive Multichannel frame count".into());
    }
    let bytes = n as usize * f.stride();
    let mut body = Vec::new();
    read_body(src, &mut body, bytes)?;
    *offset = offset
        .checked_add(4 + body.len() as u64)
        .ok_or("Adaptive Multichannel offset overflow")?;
    let mut audio = Vec::new();
    unpack(f, &body, bytes, key, &mut audio)?;
    Ok(audio)
}

#[derive(Default)]
struct Job {
    input: Vec<u8>,
    output: Vec<u8>,
    frames: u32,
    ordinal: u64,
}
impl Job {
    fn process(&mut self, f: Layout, decode: bool) -> io::Result<()> {
        let key = position::key(self.ordinal, self.frames);
        let dst = &mut self.output;
        if decode {
            return unpack(f, &self.input, self.frames as usize * f.stride(), key, dst);
        }
        dst.clear();
        dst.reserve(self.input.len() + 8 + PREFIX + 1025);
        // Assemble the complete stripe in the worker. A large packet can
        // then go straight to the file in one write, including both lengths.
        const HEADER: usize = 8 + PREFIX;
        dst.resize(HEADER, 0);
        pcm::encode(f, &self.input, dst);
        if dst.len() >= self.input.len() + HEADER {
            dst.truncate(HEADER);
            dst.extend_from_slice(&self.input);
        }
        let count = self.frames | position::stripe_tag(self.ordinal);
        let len = (dst.len() - 8) as u32;
        dst[..4].copy_from_slice(&count.to_le_bytes());
        dst[4..8].copy_from_slice(&len.to_le_bytes());
        dst[8] = TAG;
        let crc = crc32fast::hash(&dst[HEADER..]) ^ key;
        dst[9..13].copy_from_slice(&crc.to_le_bytes());
        dst[13..HEADER].copy_from_slice(&crc32fast::hash(&self.input).to_le_bytes());
        Ok(())
    }
    fn read(
        &mut self,
        f: Layout,
        src: &mut impl Read,
        decode: bool,
        ordinal: u64,
    ) -> io::Result<bool> {
        self.ordinal = ordinal;
        if decode {
            let word = read_u32(src)?;
            if word == 0 {
                return Ok(false);
            }
            let n = word & 0x3ffff;
            if n == 0 || n as usize > f.frames() || word ^ n != position::stripe_tag(ordinal) {
                return Err(invalid("invalid Adaptive Multichannel packet position or frame count"));
            }
            self.frames = n;
            read_body(src, &mut self.input, n as usize * f.stride())?;
        } else {
            self.input.resize(f.frames() * f.stride(), 0);
            let bytes = super::groups::fill(src, &mut self.input)?;
            if bytes == 0 {
                return Ok(false);
            }
            if !bytes.is_multiple_of(f.stride()) {
                return Err(invalid("partial Adaptive Multichannel PCM frame"));
            }
            self.frames = (bytes / f.stride()) as u32;
            self.input.truncate(bytes);
        }
        Ok(true)
    }
}

// The output loop owns the file index and writes packets in input order.
// A bounded buffer pool prevents a slow sink from accumulating audio. The
// reader may wait on a live microphone while workers deliver earlier packets.
pub(super) fn stream(
    h: &Header,
    mut src: impl Read + Send,
    mut dst: impl Write,
    workers: usize,
    decode: bool,
) -> AnyResult<u64> {
    let f = Layout::new(h);
    let mut points = index::Points::default();
    let mut hash = blake3::Hasher::new();
    let mut total = 0u64;
    let mut offset = 0u64;
    let mut short = false;
    let mut emit = |job: &Job, digest: Option<&mut blake3::Hasher>| -> AnyResult<()> {
        if short {
            return Err("unexpected data after short Adaptive Multichannel packet".into());
        }
        short = (job.frames as usize) < f.frames();
        total = total
            .checked_add(u64::from(job.frames))
            .ok_or("Adaptive Multichannel frame count overflow")?;
        if h.frames.is_some_and(|n| total > n) {
            return Err("unexpected extra Adaptive Multichannel audio".into());
        }
        points.push(offset);
        let len = if decode {
            job.input.len() + 8
        } else {
            job.output.len()
        };
        offset = offset
            .checked_add(len as u64)
            .ok_or("Adaptive Multichannel offset overflow")?;
        if let Some(digest) = digest {
            digest.update(if decode { &job.output } else { &job.input });
        }
        dst.write_all(&job.output)?;
        if f.live {
            dst.flush()?
        }
        Ok(())
    };
    let mut workers = workers.clamp(1, 16);
    if let Some(frames) = h.frames {
        workers = workers.min(frames.div_ceil(f.frames() as u64).min(16) as usize);
    }
    if workers <= 1 {
        let mut job = Job::default();
        let mut ordinal = 0;
        while job.read(f, &mut src, decode, ordinal)? {
            job.process(f, decode)?;
            emit(&job, Some(&mut hash))?;
            ordinal += 1;
        }
    } else {
        pipeline(f, &mut src, workers, decode, &mut hash, emit)?;
    }
    if h.frames.is_some_and(|n| n != total) {
        return Err("incorrect Adaptive Multichannel recording length".into());
    }
    if decode {
        points.verify(&mut src, total, index::digest(&hash))?;
    } else {
        dst.write_all(&0u32.to_le_bytes())?;
        points.write(&mut dst, total, index::digest(&hash))?;
        dst.flush()?;
    }
    Ok(total)
}
fn pipeline(
    f: Layout,
    src: &mut (impl Read + Send),
    workers: usize,
    decode: bool,
    hash: &mut blake3::Hasher,
    mut emit: impl FnMut(&Job, Option<&mut blake3::Hasher>) -> AnyResult<()>,
) -> AnyResult<()> {
    std::thread::scope(|scope| -> AnyResult<()> {
        #[cfg(all(windows, target_arch = "x86_64"))]
        let placement = if f.live {
            None
        } else {
            adaptive_stereo_predictor::FileCores::new(workers)
        };
        #[cfg(all(windows, target_arch = "x86_64"))]
        let _cores = placement.map(|p| p.enter());
        // Checking the entire PCM stream and writing it compete for
        // the same output thread. Reserve one existing worker
        // for the ordered digest, keeping the file's thread budget.
        #[cfg(all(windows, target_arch = "x86_64"))]
        let overlap = workers >= 8 && placement.is_some();
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        let overlap = false;
        let lanes = workers - usize::from(overlap);
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for _ in 0..lanes {
            let (tx, rx) = sync_channel::<Job>(2);
            let (done, result) = sync_channel(2);
            std::thread::Builder::new().spawn_scoped(scope, move || {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _cores = placement.map(|p| p.enter());
                for mut job in rx {
                    let result = job.process(f, decode).map(|()| job);
                    if done.send(result).is_err() {
                        break;
                    }
                }
            })?;
            inputs.push(tx);
            outputs.push(result);
        }
        // A file job owns both buffers. With distinct physical cores one
        // spare job is enough for the reader and writer to overlap.
        let spare = if !f.live && workers >= 4 { 2 } else { 3 };
        #[cfg(all(windows, target_arch = "x86_64"))]
        let spare = if placement.is_some() { 1 } else { spare };
        let limit = workers + spare;
        let (recycle, pool) = sync_channel(limit);
        let reader =
            std::thread::Builder::new().spawn_scoped(scope, move || -> io::Result<u64> {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _cores = placement.map(|p| p.enter());
                let mut i = 0u64;
                loop {
                    let mut job = if i < limit as u64 {
                        Job::default()
                    } else {
                        pool.recv().map_err(|_| invalid("Adaptive Multichannel output stopped"))?
                    };
                    if !job.read(f, src, decode, i)? {
                        break;
                    }
                    inputs[(i % lanes as u64) as usize]
                        .send(job)
                        .map_err(|_| invalid("Adaptive Multichannel worker stopped"))?;
                    i += 1;
                }
                Ok(i)
            })?;
        let mut digest = Some(hash);
        if overlap {
            let hasher = digest.take().unwrap();
            let packets = std::mem::take(&mut outputs);
            let (send, checked) = sync_channel(2);
            std::thread::Builder::new().spawn_scoped(scope, move || {
                #[cfg(all(windows, target_arch = "x86_64"))]
                let _cores = placement.map(|p| p.enter());
                for receiver in packets.iter().cycle() {
                    let Ok(result) = receiver.recv() else { break };
                    if let Ok(job) = &result {
                        hasher.update(if decode { &job.output } else { &job.input });
                    }
                    if send.send(result).is_err() {
                        break;
                    }
                }
            })?;
            outputs.push(checked);
        }
        let mut count = 0u64;
        for receiver in outputs.iter().cycle() {
            let Ok(job) = receiver.recv() else { break };
            let job = job?;
            emit(&job, digest.as_deref_mut())?;
            count += 1;
            let _ = recycle.send(job);
        }
        if count != reader.join().map_err(|_| "Adaptive Multichannel reader failed")?? {
            return Err("incomplete Adaptive Multichannel processing".into());
        }
        Ok(())
    })
}
