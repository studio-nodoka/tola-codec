//! Direct framing for the single native plane. The pinned encoders keep their
//! recording-wide predictor selection and ordered worker pools.
use super::{
    AnyResult, Header, Profile,
    index::{self, Digest},
    read_u32,
};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, Cursor, Read, Seek, SeekFrom, Write},
    sync::{Arc, Mutex, OnceLock},
};

const PACKET: u64 = 6144;
const BLOCK: u64 = 131072;
const MAX_POINTS: u64 = 4096;
fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b.try_into().unwrap())
}

#[derive(Clone, Copy)]
struct Format {
    profile: Profile,
    strong: bool,
    channels: u8,
    width: u8,
    rate: u32,
    frames: Option<u64>,
}
impl Format {
    fn new(h: &Header) -> Self {
        Self {
            profile: h.profile,
            strong: h.strong,
            channels: h.audio.channels as u8,
            width: h.audio.width,
            rate: h.audio.rate,
            frames: h.frames,
        }
    }
    fn block(self) -> u64 {
        if self.profile == Profile::Live {
            PACKET
        } else {
            BLOCK
        }
    }
    fn header(self, frames: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(18);
        if self.profile == Profile::Live {
            out.extend(b"T6D1");
            out.extend(live_kernel::FILE_MAGIC);
        } else {
            out.extend(if self.profile == Profile::File {
                adaptive_stereo_predictor::FILE_MAGIC
            } else {
                archive_predictor::FILE_MAGIC
            });
        }
        out.extend([self.channels, self.width]);
        out.extend(self.rate.to_le_bytes());
        if self.profile != Profile::Live {
            out.extend(frames.to_le_bytes());
        }
        out.extend(crc32fast::hash(&out).to_le_bytes());
        out
    }
    fn max(self, n: u32) -> usize {
        n as usize * usize::from(self.channels) * usize::from(self.width)
    }
}
fn extend_crc(sum: &mut crc32fast::Hasher, header: &[u8; 9], bytes: usize) {
    let crc = u32le(&header[5..]);
    sum.combine(&crc32fast::Hasher::new_with_initial_len(crc, bytes as u64));
}
fn crc_digest(sum: &crc32fast::Hasher) -> Digest {
    let mut digest = [0; 16];
    digest[..4].copy_from_slice(&sum.clone().finalize().to_be_bytes());
    digest
}
pub(super) fn spacing(blocks: u64, profile: Profile) -> u64 {
    if profile != Profile::File {
        return 32 * blocks.div_ceil(32 * MAX_POINTS).max(1).next_power_of_two();
    }
    blocks.div_ceil(MAX_POINTS).max(1).next_power_of_two()
}
pub(super) fn footer_size(h: &Header, frames: u64) -> u64 {
    let live = h.profile == Profile::Live;
    let blocks = frames.div_ceil(Format::new(h).block());
    let n = blocks.saturating_sub(1) / spacing(blocks, h.profile);
    8 * n
        + if frames != 0 {
            if h.strong { 16 } else { 4 }
        } else {
            0
        }
        + if live || n != 0 { 4 } else { 0 }
        + if live { 10 } else { 0 }
}
#[derive(Default)]
struct Table {
    blocks: u64,
    offsets: Vec<u64>,
}
impl Table {
    fn record(&mut self, pos: u64, profile: Profile) {
        let i = self.blocks;
        self.blocks += 1;
        let step = spacing(self.blocks, profile);
        if step != spacing(i, profile) {
            for j in 0..self.offsets.len() / 2 {
                self.offsets[j] = self.offsets[2 * j + 1];
            }
            self.offsets.truncate(self.offsets.len() / 2);
        }
        if i != 0 && i.is_multiple_of(step) {
            self.offsets.push(pos);
        }
    }
}

struct Tail {
    frames: u64,
    digest: Digest,
    offsets: Vec<u64>,
}
impl Tail {
    fn bytes(&self, fmt: Format) -> Vec<u8> {
        let live = fmt.profile == Profile::Live;
        let mut buf = Vec::new();
        for &p in &self.offsets {
            buf.extend(p.to_le_bytes());
        }
        if self.frames != 0 {
            buf.extend(&self.digest[..if fmt.strong { 16 } else { 4 }]);
        }
        if live || !self.offsets.is_empty() {
            let mut crc = crc32fast::Hasher::new();
            crc.update(&buf);
            crc.update(&self.frames.to_le_bytes());
            buf.extend(crc.finalize().to_le_bytes());
        }
        if live {
            buf.extend(self.frames.to_le_bytes());
        }
        buf
    }
    fn read(r: &mut impl Read, fmt: Format, frames: u64, end: u64) -> io::Result<Self> {
        let blocks = frames.div_ceil(fmt.block());
        let points = blocks.saturating_sub(1) / spacing(blocks, fmt.profile);
        let mut offsets = Vec::with_capacity(points as usize);
        let mut crc = crc32fast::Hasher::new();
        // Validate offsets in order, but read and checksum a batch at a
        // time. Opening a recording pays this cost even for the first sample.
        let mut batch = [0; 64 * 8];
        for start in (0..points).step_by(64) {
            let bytes = &mut batch[..(points - start).min(64) as usize * 8];
            r.read_exact(bytes)?;
            crc.update(bytes);
            for &entry in bytes.as_chunks::<8>().0 {
                let pos = u64::from_le_bytes(entry);
                if pos <= offsets.last().copied().unwrap_or(0) || pos >= end {
                    return Err(invalid("invalid native seek point"));
                }
                offsets.push(pos);
            }
        }
        let mut digest = if fmt.strong {
            index::digest(&blake3::Hasher::new())
        } else {
            [0; 16]
        };
        if frames != 0 {
            let field = &mut digest[..if fmt.strong { 16 } else { 4 }];
            r.read_exact(field)?;
            crc.update(field);
        }
        if fmt.profile == Profile::Live || points != 0 {
            crc.update(&frames.to_le_bytes());
            if read_u32(r)? != crc.finalize() {
                return Err(invalid("native footer CRC mismatch"));
            }
        }
        if fmt.profile == Profile::Live {
            let mut b = [0; 8];
            r.read_exact(&mut b)?;
            if u64::from_le_bytes(b) != frames {
                return Err(invalid("native footer length mismatch"));
            }
        }
        Ok(Self {
            frames,
            digest,
            offsets,
        })
    }
    fn file(f: &mut (impl Read + Seek), fmt: Format, start: u64, h: &Header) -> AnyResult<(Self, u64)> {
        let physical = f.seek(SeekFrom::End(0))?;
        let eof = h.audio_end(start, physical)?;
        let live = fmt.profile == Profile::Live;
        let frames = if let Some(n) = fmt.frames {
            n
        } else {
            f.seek(SeekFrom::Start(eof.checked_sub(8).ok_or("truncated native footer")?))?;
            let mut b = [0; 8];
            f.read_exact(&mut b)?;
            u64::from_le_bytes(b)
        };
        let size = footer_size(h, frames);
        let end = eof
            .checked_sub(size)
            .filter(|v| *v >= start)
            .ok_or("truncated native index")?;
        f.seek(SeekFrom::Start(end))?;
        if live {
            let mut b = [0; 2];
            f.read_exact(&mut b)?;
            if b != [0; 2] {
                return Err("invalid native live terminator".into());
            }
        }
        Ok((Self::read(f, fmt, frames, end - start)?, end))
    }
}

struct Pack<W> {
    dst: W,
    fmt: Format,
    pending: Vec<u8>,
    need: usize,
    payload: usize,
    first: bool,
    total: u64,
    offset: u64,
    table: Table,
    ended: bool,
    pcm_crc: crc32fast::Hasher,
}
impl<W: Write> Pack<W> {
    fn new(dst: W, fmt: Format) -> Self {
        Self {
            dst,
            fmt,
            pending: Vec::with_capacity(18),
            need: 18,
            payload: 0,
            first: true,
            total: 0,
            offset: 0,
            table: Table::default(),
            ended: false,
            pcm_crc: crc32fast::Hasher::new(),
        }
    }
    fn header(&mut self) -> io::Result<()> {
        let live = self.fmt.profile == Profile::Live;
        if self.first {
            if self.pending != self.fmt.header(self.fmt.frames.unwrap_or(0) as u32) {
                return Err(invalid("unexpected native codec header"));
            }
            self.first = false;
            self.need = if live { 4 } else { 9 };
            self.pending.clear();
            return Ok(());
        }
        if live && self.need == 4 {
            self.need = if u32le(&self.pending) == 0 { 16 } else { 13 };
            return Ok(());
        }
        if live && self.need == 16 {
            if u64::from_le_bytes(self.pending[4..12].try_into().unwrap()) != self.total {
                return Err(invalid("native capture length mismatch"));
            }
            self.ended = true;
            self.pending.clear();
            return Ok(());
        }
        let (frames, header) = if live {
            (u32le(&self.pending[..4]), &self.pending[4..])
        } else {
            let remain = self
                .fmt
                .frames
                .unwrap()
                .checked_sub(self.total)
                .ok_or_else(|| invalid("extra native frames"))?;
            (remain.min(BLOCK) as u32, &self.pending[..])
        };
        if frames == 0
            || u64::from(frames) > self.fmt.block()
            || !self.total.is_multiple_of(self.fmt.block())
        {
            return Err(invalid("invalid native packet cadence"));
        }
        let n = u32le(&header[1..5]) as usize;
        if n > self.fmt.max(frames) {
            return Err(invalid("oversized native block"));
        }
        self.table.record(self.offset, self.fmt.profile);
        if !self.fmt.strong {
            extend_crc(
                &mut self.pcm_crc,
                header.try_into().unwrap(),
                self.fmt.max(frames),
            );
        }
        if live {
            self.dst
                .write_all(&((frames as u16) | 0xa000).to_le_bytes())?;
        }
        let mut packed = [0; 8];
        packed[..4].copy_from_slice(&header[..4]);
        packed[4..].copy_from_slice(&header[5..]);
        {
            super::position::native_header(
                self.total / self.fmt.block(),
                frames,
                live,
                &mut packed,
                true,
            );
        }
        self.dst.write_all(&packed)?;
        self.offset = self
            .offset
            .checked_add(8 + if live { 2 } else { 0 } + n as u64)
            .ok_or_else(|| invalid("native stream offset overflow"))?;
        self.total = self
            .total
            .checked_add(u64::from(frames))
            .ok_or_else(|| invalid("native sample count overflow"))?;
        self.payload = n;
        self.pending.clear();
        self.need = if live { 4 } else { 9 };
        Ok(())
    }
    fn finish(mut self, digest: Digest) -> AnyResult<()> {
        if self.first
            || self.payload != 0
            || !self.pending.is_empty()
            || self.fmt.frames.is_some_and(|n| n != self.total)
            || self.fmt.profile == Profile::Live && !self.ended
        {
            return Err("incomplete native encoder output".into());
        }
        if self.ended {
            self.dst.write_all(&[0; 2])?;
        }
        self.dst.write_all(
            &Tail {
                frames: self.total,
                digest: if self.fmt.strong {
                    digest
                } else {
                    crc_digest(&self.pcm_crc)
                },
                offsets: self.table.offsets,
            }
            .bytes(self.fmt),
        )?;
        self.dst.flush()?;
        Ok(())
    }
}
impl<W: Write> Write for Pack<W> {
    fn write(&mut self, mut data: &[u8]) -> io::Result<usize> {
        let count = data.len();
        while !data.is_empty() {
            if self.ended {
                return Err(invalid("trailing native data"));
            }
            if self.payload != 0 {
                let n = data.len().min(self.payload);
                self.dst.write_all(&data[..n])?;
                data = &data[n..];
                self.payload -= n;
                continue;
            }
            let n = (self.need - self.pending.len()).min(data.len());
            self.pending.extend(&data[..n]);
            data = &data[n..];
            if self.pending.len() == self.need {
                self.header()?;
            }
        }
        Ok(count)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.dst.flush()
    }
}

pub fn encode_file(
    h: &Header,
    mut input: &File,
    pos: u64,
    dst: impl Write,
    workers: usize,
    fast: bool,
) -> AnyResult<()> {
    let fmt = Format::new(h);
    let n = fmt.frames.unwrap() as u32;
    let digest = if fmt.strong {
        input.seek(SeekFrom::Start(pos))?;
        let mut hash = blake3::Hasher::new();
        let mut pcm = (&mut input).take(u64::from(n) * h.audio.stride() as u64);
        hash.update_reader(&mut pcm)?;
        if pcm.limit() != 0 {
            return Err("truncated source PCM".into());
        }
        index::digest(&hash)
    } else {
        [0; 16]
    };
    let mut pack = Pack::new(dst, fmt);
    if h.profile == Profile::File {
        let encode = if fast {
            adaptive_stereo_predictor::encode_fast_file
        } else {
            adaptive_stereo_predictor::encode_file
        };
        encode(
            input,
            pos,
            &mut pack,
            fmt.channels,
            fmt.width,
            fmt.rate,
            n,
            workers,
        )?;
    } else {
        archive_predictor::encode_file(
            input,
            pos,
            &mut pack,
            fmt.channels,
            fmt.width,
            fmt.rate,
            n,
            workers,
        )?;
    }
    pack.finish(digest)
}
struct HashRead<R> {
    src: R,
    hash: Arc<Mutex<blake3::Hasher>>,
}
impl<R: Read> Read for HashRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.src.read(buf)?;
        self.hash.lock().unwrap().update(&buf[..n]);
        Ok(n)
    }
}
pub fn encode_live(
    h: &Header,
    input: impl Read + Send + 'static,
    dst: impl Write,
    threads: Option<usize>,
) -> AnyResult<()> {
    let fmt = Format::new(h);
    let mut pack = Pack::new(dst, fmt);
    let digest = if !fmt.strong {
        live_kernel::encode_stream(input, &mut pack, fmt.channels, fmt.width, fmt.rate, threads)?;
        [0; 16]
    } else {
        let hash = Arc::new(Mutex::new(blake3::Hasher::new()));
        live_kernel::encode_stream(
            HashRead {
                src: input,
                hash: hash.clone(),
            },
            &mut pack,
            fmt.channels,
            fmt.width,
            fmt.rate,
            threads,
        )?;
        index::digest(&hash.lock().unwrap())
    };
    h.tags.check_cue_length(pack.total)?;
    pack.finish(digest)
}

fn live_count(b: [u8; 2]) -> io::Result<u32> {
    let n = u16::from_le_bytes(b);
    if n == 0 {
        return Ok(u32::from(n));
    }
    if n & 0xe000 != 0xa000 || n & 0x1fff == 0 {
        return Err(invalid("invalid live sync prefix"));
    }
    Ok(u32::from(n & 0x1fff))
}
fn block(r: &mut impl Read, fmt: Format, n: u32, at: u64) -> io::Result<([u8; 9], usize)> {
    let mut short = [0; 8];
    r.read_exact(&mut short)?;
    if !super::position::native_header(
        at / fmt.block(),
        n,
        fmt.profile == Profile::Live,
        &mut short,
        false,
    ) {
        return Err(invalid("invalid packet position"));
    }
    let mut hdr = [0; 9];
    hdr[..4].copy_from_slice(&short[..4]);
    hdr[5..].copy_from_slice(&short[4..]);
    let len = u32le(&hdr[1..5]) as usize;
    if len > fmt.max(n) {
        return Err(invalid("oversized packed audio block"));
    }
    Ok((hdr, len))
}
struct Unpack<R> {
    src: R,
    fmt: Format,
    buf: Cursor<Vec<u8>>,
    remaining: usize,
    total: u64,
    offset: u64,
    pcm_crc: crc32fast::Hasher,
    summary: crc32fast::Hasher,
    table: Table,
    expected: Arc<OnceLock<Digest>>,
    done: bool,
    strict: bool,
    trailing_metadata: u64,
}
impl<R: Read> Unpack<R> {
    fn packet(&mut self) -> io::Result<Option<(u32, [u8; 9])>> {
        let live = self.fmt.profile == Profile::Live;
        let n = if live {
            let mut b = [0; 2];
            self.src.read_exact(&mut b)?;
            live_count(b)?
        } else {
            (self.fmt.frames.unwrap() - self.total).min(BLOCK) as u32
        };
        if n == 0 {
            let tail = Tail::read(&mut self.src, self.fmt, self.total, self.offset)?;
            if !self.fmt.strong && tail.digest != crc_digest(&self.pcm_crc) {
                return Err(invalid("whole-recording PCM checksum mismatch"));
            }
            if tail.offsets != self.table.offsets {
                return Err(invalid("native seek table disagrees with audio"));
            }
            if self.trailing_metadata != 0 && io::copy(
                &mut self.src.by_ref().take(self.trailing_metadata), &mut io::sink()
            )? != self.trailing_metadata {
                return Err(invalid("truncated external metadata"));
            }
            if self.strict && self.src.read(&mut [0])? != 0 {
                return Err(invalid("trailing packed audio"));
            }
            self.expected
                .set(tail.digest)
                .map_err(|_| invalid("duplicate footer"))?;
            self.done = true;
            return Ok(None);
        }
        if u64::from(n) > self.fmt.block() || !self.total.is_multiple_of(self.fmt.block()) {
            return Err(invalid("invalid packed frame count"));
        }
        self.table.record(self.offset, self.fmt.profile);
        let (header, len) = block(&mut self.src, self.fmt, n, self.total)?;
        if !self.fmt.strong {
            extend_crc(&mut self.pcm_crc, &header, self.fmt.max(n));
        }
        self.remaining = len;
        self.total = self
            .total
            .checked_add(u64::from(n))
            .ok_or_else(|| invalid("sample count overflow"))?;
        self.offset = self
            .offset
            .checked_add(8 + if live { 2 } else { 0 } + len as u64)
            .ok_or_else(|| invalid("offset overflow"))?;
        Ok(Some((n, header)))
    }

    // The multi-worker and fixed kernels consume their original stream headers.
    fn next(&mut self) -> io::Result<()> {
        let packet = self.packet()?;
        self.buf.set_position(0);
        let out = self.buf.get_mut();
        out.clear();
        let live = self.fmt.profile == Profile::Live;
        if let Some((n, header)) = packet {
            if live {
                out.extend(n.to_le_bytes());
                self.summary.update(&n.to_le_bytes());
                self.summary.update(&header);
            }
            out.extend(header);
        } else if live {
            out.extend(0u32.to_le_bytes());
            out.extend(self.total.to_le_bytes());
            out.extend(self.summary.clone().finalize().to_le_bytes());
        }
        Ok(())
    }
}
impl<R: Read> Read for Unpack<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            let n = self.buf.read(out)?;
            if n != 0 {
                return Ok(n);
            }
            if self.remaining != 0 {
                let max = self.remaining.min(out.len());
                let n = self.src.read(&mut out[..max])?;
                if n == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                self.remaining -= n;
                return Ok(n);
            }
            if self.done {
                return Ok(0);
            }
            self.next()?;
        }
    }
}
struct HashWrite<W> {
    dst: W,
    hash: blake3::Hasher,
}
impl<W: Write> Write for HashWrite<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.dst.write(b)?;
        self.hash.update(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.dst.flush()
    }
}
pub fn decode(
    h: &Header,
    src: impl BufRead + Send + 'static,
    dst: impl Write,
    threads: Option<usize>,
    strict: bool,
) -> AnyResult<(u64, Digest)> {
    decode_sequential(h, src, dst, threads, strict, h.collection().map_or(0, |(_, n)| n))
}

/// The native footer ends before the optional bulk metadata. On seekable
/// input a bounded file reader can verify EOF there without reading artwork.
pub fn decode_collection_file(
    h: &Header,
    file: File,
    offset: u64,
    out: impl Write,
    threads: Option<usize>,
) -> AnyResult<u64> {
    let end = h.audio_end(offset, file.metadata()?.len())?;
    let mut input = BufReader::with_capacity(65536, file.take(end - offset));
    if h.native {
        Ok(decode_sequential(h, input, out, threads, true, 0)?.0)
    } else {
        let frames = super::groups::decode(h, &mut input, out, threads.unwrap_or(1))?;
        if input.read(&mut [0])? != 0 {
            return Err("trailing data before collection".into());
        }
        Ok(frames)
    }
}

fn decode_sequential(
    h: &Header,
    src: impl BufRead + Send + 'static,
    dst: impl Write,
    threads: Option<usize>,
    strict: bool,
    trailing_metadata: u64,
) -> AnyResult<(u64, Digest)> {
    let fmt = Format::new(h);
    let expected = Arc::new(OnceLock::new());
    let reader = Unpack {
        src,
        fmt,
        buf: Cursor::new(fmt.header(fmt.frames.unwrap_or(0) as u32)),
        remaining: 0,
        total: 0,
        offset: 0,
        pcm_crc: crc32fast::Hasher::new(),
        summary: crc32fast::Hasher::new(),
        table: Table::default(),
        expected: expected.clone(),
        done: false,
        strict,
        trailing_metadata,
    };
    let (frames, pcm) = if fmt.strong {
        let mut writer = HashWrite {
            dst,
            hash: blake3::Hasher::new(),
        };
        let frames = decode_body(fmt, reader, &mut writer, threads)?;
        (frames, index::digest(&writer.hash))
    } else {
        let frames = decode_body(fmt, reader, dst, threads)?;
        (frames, *expected.get().ok_or("missing PCM checksum")?)
    };
    if expected.get() != Some(&pcm) {
        return Err("whole-recording PCM checksum mismatch".into());
    }
    h.tags.check_cue_length(frames)?;
    Ok((frames, pcm))
}

pub(super) fn restore(h: &Header, n: u32, data: &[u8]) -> AnyResult<Vec<u8>> {
    let fmt = Format::new(h);
    let pcm = match h.profile {
        Profile::File => adaptive_stereo_predictor::decode_plane(data, fmt.channels, fmt.width, fmt.rate, n)?,
        Profile::Archive => archive_predictor::decode_plane(data, fmt.channels, fmt.width, fmt.rate, n)?,
        Profile::Live => live_kernel::decode_plane(data, fmt.channels, fmt.width, fmt.rate, n)?,
    };
    if pcm.len() != fmt.max(n) {
        return Err("short native PCM block".into());
    }
    Ok(pcm)
}

/// Validate the independent opening on open. Retain the checked seek table
/// and at most one decoded packet across range requests.
#[derive(Default)]
pub struct Playback {
    at: u64,
    pcm: Vec<u8>,
    entry: Vec<u8>,
    opening_served: bool,
    tail: Option<(Tail, u64)>,
}

impl Playback {
    // Expose packet boundaries to callers that can take a shorter first read.
    #[allow(dead_code)]
    pub fn chunk_frames(&self, h: &Header, first: u64) -> u64 {
        let head = (self.pcm.len() / h.audio.stride()) as u64;
        if !self.entry.is_empty() && first < head {
            return head - first;
        }
        let block = Format::new(h).block();
        block - first % block
    }

    #[allow(dead_code)]
    pub fn open(
        file: &mut (impl Read + Seek),
    ) -> AnyResult<(Header, u64, u64, Option<index::Footer>, Self)> {
        let mut buf = BufReader::with_capacity(4096, &mut *file);
        // All new readers start at zero. Counting the consumed bytes avoids
        // querying the underlying file position just to subtract read-ahead.
        let mut counted = (&mut buf).take(u64::MAX);
        let h = Header::read(&mut counted)?;
        let start = u64::MAX - counted.limit();
        let mut state = Self::default();
        let (frames, footer) = if h.native {
            let fmt = Format::new(&h);
            let mut packet_bytes = 0;
            let head = adaptive_stereo_predictor::opening_frames(fmt.rate);
            if fmt.channels == 2 && fmt.profile != Profile::Live
                && let Some(frames) = h.frames.filter(|&n| n > head as u64)
            {
                let n = frames.min(fmt.block()) as u32;
                // A short read or a large tag may have split the entry. Fill
                // only the bounded opening before visiting the footer.
                let limit = 8 + 5 + head * h.audio.stride();
                let mut extra = Vec::new();
                let mut bytes = if buf.buffer().len() >= limit {
                    buf.buffer()
                } else {
                    (&mut buf).take(limit as u64).read_to_end(&mut extra)?;
                    &extra[..]
                };
                if let Ok((header, len)) = block(&mut bytes, fmt, n, 0) {
                    let opening = if h.profile == Profile::Archive {
                        archive_predictor::opening
                    } else {
                        adaptive_stereo_predictor::opening
                    };
                    if let Ok(Some((pcm, used))) = opening(&header, bytes, fmt.width, fmt.rate, n) {
                        state.entry.reserve_exact(header.len() + used);
                        state.entry.extend_from_slice(&header);
                        state.entry.extend_from_slice(&bytes[..used]);
                        state.pcm = pcm;
                        packet_bytes = 8 + len as u64;
                    }
                }
            }
            // Fixed recordings without trailing attachments can locate the
            // known-size index directly. Always validate it before returning.
            let (tail, end) = if fmt.profile != Profile::Live && h.collection().is_none()
                && let Some(frames) = h.frames
            {
                let end = buf.seek(SeekFrom::End(-(footer_size(&h, frames) as i64)))?;
                let len = end.checked_sub(start).ok_or("truncated native index")?;
                (Tail::read(&mut buf, fmt, frames, len)?, end)
            } else {
                Tail::file(&mut buf, fmt, start, &h)?
            };
            if packet_bytes > end - start {
                return Err("block extends into seek table".into());
            }
            let frames = tail.frames;
            state.tail = Some((tail, end));
            (frames, None)
        } else {
            let footer = index::Footer::read(&h, &mut buf, start)?;
            (footer.frames, Some(footer))
        };
        Ok((h, start, frames, footer, state))
    }

    #[allow(dead_code)]
    pub fn read(
        &mut self,
        h: &Header,
        file: &mut (impl Read + Seek),
        audio: u64,
        first: u64,
        count: u64,
        mut dst: impl Write,
    ) -> AnyResult<()> {
        if count == 0 {
            return Ok(());
        }
        let stride = h.audio.stride();
        let stop = first.checked_add(count).ok_or("range overflow")?;
        if first >= self.at && stop - self.at <= (self.pcm.len() / stride) as u64 {
            dst.write_all(
                &self.pcm[(first - self.at) as usize * stride..(stop - self.at) as usize * stride],
            )?;
            self.opening_served = !self.entry.is_empty();
            return Ok(());
        }
        // Even a larger request can start delivering verified audio before
        // reconstruction of the rest. Preserve cancellation at the first write.
        let available = (self.pcm.len() / stride) as u64;
        let first = if !self.entry.is_empty() && first < available {
            dst.write_all(&self.pcm[first as usize * stride..])?;
            self.opening_served |= first == 0;
            available
        } else {
            first
        };
        range_inner(h, file, audio, first, stop - first, dst, true, Some(self))
    }
}

pub fn range(
    h: &Header,
    file: &mut (impl Read + Seek),
    audio: u64,
    first: u64,
    count: u64,
    dst: impl Write,
    use_index: bool,
) -> AnyResult<()> {
    range_inner(h, file, audio, first, count, dst, use_index, None)
}

fn range_inner(
    h: &Header,
    file: &mut (impl Read + Seek),
    audio: u64,
    first: u64,
    count: u64,
    mut dst: impl Write,
    use_index: bool,
    mut cache: Option<&mut Playback>,
) -> AnyResult<()> {
    let fmt = Format::new(h);
    let cached = cache.as_deref().and_then(|state| state.tail.as_ref());
    let fresh = if use_index && cached.is_none() {
        Tail::file(file, fmt, audio, h).ok()
    } else {
        None
    };
    let tail = cached.or(fresh.as_ref());
    let total = h.frames.or_else(|| tail.as_ref().map(|(t, _)| t.frames));
    let stop = first
        .checked_add(count)
        .filter(|&v| total.is_none_or(|n| v <= n))
        .ok_or("requested range exceeds recording")?;
    if count == 0 && total.is_some() {
        return Ok(());
    }
    let (mut at, mut offset, end) = if let Some((t, end)) = tail {
        let step = spacing(t.frames.div_ceil(fmt.block()), fmt.profile);
        let i = first / fmt.block() / step;
        (
            i * step * fmt.block(),
            if i == 0 { 0 } else { t.offsets[i as usize - 1] },
            *end,
        )
    } else {
        (0, 0, file.seek(SeekFrom::End(0))?)
    };
    if use_index && let Some((frame,pos))=h.seek_anchor(first) && frame>at && frame%fmt.block()==0 && pos<end.saturating_sub(audio) {at=frame;offset=pos;}
    file.seek(SeekFrom::Start(audio + offset))?;
    let mut src = BufReader::with_capacity(if cache.is_some() { 8 } else { 8192 }, file);
    while at < stop {
        let n = if h.profile == Profile::Live {
            let mut b = [0; 2];
            src.read_exact(&mut b)?;
            let n = live_count(b)?;
            if n == 0
                || u64::from(n) > fmt.block()
                || total.is_some_and(|t| u64::from(n) != (t - at).min(fmt.block()))
                || (u64::from(n) < fmt.block() && stop - at > u64::from(n))
            {
                return Err("range exceeds live packet cadence".into());
            }
            n
        } else {
            (total.unwrap() - at).min(fmt.block()) as u32
        };
        let (header, len) = block(&mut src, fmt, n, at)?;
        if src.stream_position()?.checked_add(len as u64).is_none_or(|pos| pos > end) {
            return Err("block extends into seek table".into());
        }
        if at + u64::from(n) > first {
            // Recycle capacity, never file contents. Reading every byte avoids
            // carrying audio, predictor state or an index between recordings.
            thread_local! {
                static RAW: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
            }
            let mut scratch = RAW.take();
            if scratch.len() < 9 + len {
                scratch.resize((9 + len).max(1024 * 1024), 0);
            }
            let data = &mut scratch[..9 + len];
            data[..9].copy_from_slice(&header);
            src.read_exact(&mut data[9..])?;
            let local_lo = first.saturating_sub(at) as usize;
            let local_hi = (stop - at).min(n as u64) as usize;
            // An exact continuation has already paid for the verified
            // opening. Resume once and retain the decoded packet for playback.
            // Independent seeks can still reconstruct just their own run.
            let continuing = at == 0 && cache.as_deref().is_some_and(|state| {
                state.opening_served && !state.entry.is_empty()
                    && local_lo == state.pcm.len() / h.audio.stride()
            });
            if cache.is_some()
                && !continuing
                && (8192..=131072).contains(&n)
                && fmt.channels == 2
                && local_hi - local_lo <= 8192
                && h.profile == Profile::File
            {
                if let Some(pcm) = adaptive_stereo_predictor::window(
                    &header,
                    &data[9..],
                    fmt.width,
                    fmt.rate,
                    n,
                    local_lo,
                    local_hi,
                )? {
                    if pcm.len() != (local_hi - local_lo) * h.audio.stride() {
                        return Err("short restart PCM".into());
                    }
                    RAW.set(scratch);
                    dst.write_all(&pcm)?;
                    at += u64::from(n);
                    continue;
                }
            }
            let pcm = if let Some(state) = cache.as_deref()
                && at == 0 && !state.entry.is_empty() && data.starts_with(&state.entry)
            {
                let resume = if h.profile == Profile::Archive {
                    archive_predictor::resume
                } else {
                    adaptive_stereo_predictor::resume
                };
                resume(&header, &data[state.entry.len()..], &state.pcm, fmt.width, fmt.rate, n)?
            } else {
                restore(h, n, &data)?
            };
            RAW.set(scratch);
            let lo = first.saturating_sub(at) as usize * h.audio.stride();
            let hi = (stop - at).min(u64::from(n)) as usize * h.audio.stride();
            dst.write_all(&pcm[lo..hi])?;
            if let Some(state) = cache.as_deref_mut() {
                state.entry = Vec::new();
                state.at = at;
                state.pcm = pcm;
            }
        } else {
            src.seek_relative(len as i64)?;
        }
        at += u64::from(n);
    }
    Ok(())
}

#[cfg(any(windows, unix))]
pub fn decode_indexed(
    h: &Header,
    file: &mut File,
    out: &File,
    start: u64,
    wav: &[u8],
    workers: usize,
) -> AnyResult<()> {
    let fmt = Format::new(h);
    let (tail, end) = Tail::file(file, fmt, start, h)?;
    let n = u32::try_from(tail.frames)?;
    let header = fmt.header(n).try_into().unwrap();
    let step = spacing(tail.frames.div_ceil(BLOCK), fmt.profile) as usize;
    let crc = (!h.strong).then(|| u32::from_be_bytes(tail.digest[..4].try_into().unwrap()));
    let mut hash = blake3::Hasher::new();
    let mut update = |pcm: &[u8]| {
        hash.update(pcm);
    };
    let restore = if h.profile == Profile::File {
        adaptive_stereo_predictor::decode_packed
    } else {
        archive_predictor::decode_packed
    };
    restore(
        file,
        out,
        &header,
        start,
        end,
        wav,
        workers,
        &tail.offsets,
        step,
        crc,
        h.strong.then_some(&mut update),
        super::position::fixed_header,
    )?;
    if h.strong && index::digest(&hash) != tail.digest {
        return Err("whole-recording PCM checksum mismatch".into());
    }
    Ok(())
}

fn decode_body(
    fmt: Format,
    mut reader: Unpack<impl BufRead + Send + 'static>,
    mut writer: impl Write,
    threads: Option<usize>,
) -> AnyResult<u64> {
    if fmt.profile == Profile::Live
        && let Some(mut decoder) = live_kernel::PacketDecoder::single_worker(fmt.channels, fmt.width, fmt.rate, threads)?
    {
        while let Some((frames, header)) = reader.packet()? {
            let pcm = decoder.read(&mut reader.src, frames, &header)?;
            writer.write_all(pcm)?;
            writer.flush()?;
        }
        return Ok(reader.total);
    }
    let count = fmt.frames.unwrap_or(0) as u32;
    Ok(match fmt.profile {
        Profile::Live => live_kernel::decode_stream(
            reader,
            &mut writer,
            Some((fmt.channels, fmt.width, fmt.rate)),
            threads,
            false,
        )?,
        Profile::File => {
            adaptive_stereo_predictor::decode_pcm(
                reader,
                &mut writer,
                fmt.channels,
                fmt.width,
                fmt.rate,
                count,
                super::available(threads),
            )?;
            u64::from(count)
        }
        Profile::Archive => {
            archive_predictor::decode_pcm(
                reader,
                &mut writer,
                fmt.channels,
                fmt.width,
                fmt.rate,
                count,
                super::available(threads),
            )?;
            u64::from(count)
        }
    })
}

pub fn stored_info(h: &Header, file: &mut (impl Read + Seek), start: u64) -> AnyResult<(u64, Digest)> {
    let (tail, _) = Tail::file(file, Format::new(h), start, h)?;
    Ok((tail.frames, tail.digest))
}
