//! Adaptive DSD. Fixed stereo DSF carriage in TOLA v1, sample descriptor 6.
use crate::{
    AnyResult, ArchiveOptions, Format, Recording, Sample, available, foreign, fresh,
    header::{Header, Profile},
    index,
    metadata::Metadata,
    position, unique,
};
use std::{
    fs::File,
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::{Mutex, mpsc::sync_channel},
};
mod digest;
#[cfg(windows)]
mod disk;
mod predictor;
const BLOCK: usize = 131072;
const CHAINS: usize = 10;
const RESTART: usize = 72;
pub const NAME: &str = "Adaptive DSD";
fn word(buf: &[u8]) -> u32 {
    u32::from_le_bytes(buf[..4].try_into().unwrap())
}
fn wide(buf: &[u8]) -> u64 {
    u64::from_le_bytes(buf[..8].try_into().unwrap())
}
fn invalid() -> io::Error {
    io::Error::from(io::ErrorKind::InvalidData)
}
#[derive(Clone, Copy)]
struct Layout {
    frames: u64,
    full: usize,
    tail: usize,
}
impl Layout {
    fn new(frames: u64) -> Self {
        let groups = frames.div_ceil(4096) as usize;
        Self {
            frames,
            full: groups / 16,
            tail: groups % 16 * 8192,
        }
    }
    fn jobs(self) -> usize {
        self.full + usize::from(self.tail > 0)
    }
    fn bytes(self, j: usize) -> usize {
        if j == self.full { self.tail } else { BLOCK }
    }
    fn count(self, j: usize) -> u32 {
        (self.frames - j as u64 * 65536).min(65536) as u32
    }
    fn seed(self, j: usize) -> bool {
        j >= self.full || (j / CHAINS) % RESTART == 0
    }
    fn chain(self, c: usize) -> (usize, usize) {
        let n = self.full / CHAINS;
        (
            n * c + c.min(self.full % CHAINS),
            n + usize::from(c < self.full % CHAINS),
        )
    }
    // A full packet contributes one stereo group to each of sixteen
    // chronological strips. The final partial packet is stored in order.
    fn group(self, j: usize, k: usize) -> usize {
        if j == self.full {
            return j * 16 + k;
        }
        let (base, rounds) = self.chain(j % CHAINS);
        base * 16 + rounds * k + j / CHAINS
    }
    fn locate(self, g: usize) -> (usize, usize) {
        if g >= self.full * 16 {
            return (self.full, g % 16);
        }
        for c in 0..CHAINS {
            let (start, n) = self.chain(c);
            if g < (start + n) * 16 {
                let x = g - start * 16;
                return ((x % n) * CHAINS + c, x / n);
            }
        }
        unreachable!()
    }
}
fn eligible(input: &mut File, s: &foreign::Source) -> AnyResult<bool> {
    if s.sample != Sample::Dsd
        || s.format.channels != 2
        || s.offset != 92
        || !matches!(s.format.rate, 352800 | 705600 | 1411200)
    {
        return Ok(false);
    }
    input.seek(SeekFrom::Start(60))?;
    Ok(crate::read_u32(input)? == 1
        && input
            .metadata()?
            .len()
            .checked_sub(92)
            .and_then(|n| n.checked_sub(s.bytes))
            .is_some_and(|n| n <= 16 << 20))
}
struct Info<'a> {
    header: &'a [u8; 92],
    record: &'a [u8],
    tail: &'a [u8],
    layout: Layout,
}
fn info(h: &Header) -> AnyResult<Info<'_>> {
    let data = unique(&h.tags, b"ADSD")?.ok_or("missing Adaptive DSD metadata")?;
    let p: &[u8; 92] = data.get(..92).ok_or("short DSF description")?.try_into()?;
    let bits = h.dsd_samples().ok_or("missing DSD length")?;
    let layout = Layout::new(bits.div_ceil(8));
    let bytes = bits.div_ceil(32768) * 8192;
    let tail = wide(&p[12..])
        .checked_sub(bytes + 92)
        .ok_or("invalid DSF length")?;
    let tag = wide(&p[20..]);
    if !h.adaptive_dsd()
        || h.mask != 0
        || tail > 16 << 20
        || &p[..4] != b"DSD "
        || wide(&p[4..]) != 28
        || &p[28..32] != b"fmt "
        || wide(&p[32..]) != 52
        || word(&p[40..]) != 1
        || word(&p[44..]) != 0
        || word(&p[52..]) != 2
        || word(&p[56..]) != h.audio.rate * 8
        || word(&p[60..]) != 1
        || wide(&p[64..]) != bits
        || word(&p[72..]) != 4096
        || &p[80..84] != b"data"
        || wide(&p[84..]) != bytes + 12
        || (tag != 0 && !(92 + bytes..92 + bytes + tail).contains(&tag))
    {
        return Err("inconsistent Adaptive DSD source description".into());
    }
    let end = data
        .len()
        .checked_sub(tail as usize)
        .filter(|&n| n >= 92)
        .ok_or("invalid source trailer")?;
    let record = &data[92..end];
    if !record.is_empty()
        && (record.len() != predictor::LEN
            || record[4608..]
                .chunks_exact(2)
                .any(|p| !(1..4096).contains(&u16::from_le_bytes([p[0], p[1]])))
            || record[512..512 + 96 * 4].iter().any(|&v| v != 0))
    {
        return Err("invalid Adaptive DSD model".into());
    }
    Ok(Info {
        header: p,
        record,
        tail: &data[end..],
        layout,
    })
}
pub(crate) fn validate(h: &Header) -> AnyResult<()> {
    info(h).map(|_| ())
}
fn encode(
    input: &mut File,
    out: &mut File,
    opts: &ArchiveOptions,
    fields: &[String],
    cover: Option<Vec<u8>>,
) -> AnyResult<()> {
    encode_inner(input, out, opts.threads, opts.seal, fields, cover)?;
    if opts.verify {
        input.rewind()?;
        out.rewind()?;
        let mut rec = Recording::from_file(out.try_clone()?)?;
        if opts.seal {
            rec.quick_verify()?;
        }
        let mut tmp = tempfile::NamedTempFile::new()?;
        restore(&mut rec, Some(tmp.as_file_mut()), opts.threads)?;
        tmp.rewind()?;
        let mut a = vec![0; 65536];
        let mut b = vec![0; 65536];
        loop {
            let n = input.read(&mut a)?;
            tmp.read_exact(&mut b[..n])?;
            if a[..n] != b[..n] {
                return Err("DSF verification failed".into());
            }
            if n == 0 {
                break;
            }
        }
        if tmp.read(&mut b)? != 0 {
            return Err("unexpected DSF trailer".into());
        }
    }
    Ok(())
}
fn encode_inner(
    input: &mut File,
    out: &mut File,
    threads: Option<usize>,
    seal: bool,
    fields: &[String],
    cover: Option<Vec<u8>>,
) -> AnyResult<()> {
    input.rewind()?;
    let mut p = [0; 92];
    input.read_exact(&mut p)?;
    let rate = word(&p[56..]);
    let samples = wide(&p[64..]);
    let bytes = samples.div_ceil(32768) * 8192;
    let mut tags = Metadata::default();
    for tag in fields {
        tags.add_tag(tag)?;
    }
    if let Some(cover) = cover {
        tags.replace(*b"COVR", cover)?;
    }
    tags.replace(*b"DSDI", samples.to_le_bytes().to_vec())?;
    let model = predictor::select(rate, input, bytes as usize)?;
    let mut wrapper = Vec::with_capacity(92 + model.len() + (wide(&p[12..]) - 92 - bytes) as usize);
    wrapper.extend_from_slice(&p);
    wrapper.extend_from_slice(&model);
    input.seek(SeekFrom::Start(92 + bytes))?;
    input.take((16 << 20) + 1).read_to_end(&mut wrapper)?;
    tags.replace(*b"ADSD", wrapper)?;
    if seal {
        tags.replace(*b"EHSH", vec![0; 32])?;
    }
    let mut h = Header {
        profile: Profile::File,
        aligned: false,
        native: false,
        adaptive_multichannel: false,
        strong: false,
        audio: Format {
            channels: 2,
            width: 1,
            rate: rate / 8,
        },
        sample: Sample::Dsd,
        mask: 0,
        frames: Some(samples.div_ceil(8)),
        tags,
    };
    h.write(&mut *out)?;
    let start = out.stream_position()?;
    let meta = info(&h)?;
    process(
        &meta,
        input,
        Some(out),
        None,
        available(threads).min(CHAINS),
    )?;
    if seal {
        out.seek(SeekFrom::Start(start))?;
        let sum = blake3::Hasher::new().update_reader(&mut *out)?.finalize();
        h.tags.replace(*b"EHSH", sum.as_bytes().to_vec())?;
        out.rewind()?;
        h.write(&mut *out)?;
    }
    Ok(())
}
/// Explicitly encode a stereo, LSB-first DSD64/128/256 DSF. The file presets
/// keep their existing behavior. Verification compares every byte of the DSF.
pub fn archive(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    opts: &ArchiveOptions,
) -> AnyResult<()> {
    if opts.preset != crate::Preset::Standard {
        return Err("Adaptive DSD cannot be combined with Fast or Archive".into());
    }
    if opts.threads == Some(0) {
        return Err("worker count must be positive".into());
    }
    let mut input = crate::paths::open_input(src)?;
    input.lock_shared()?;
    let desc = foreign::scan(&mut input)?.ok_or("Adaptive DSD requires a stereo DSF source")?;
    if !eligible(&mut input, &desc)? {
        return Err(
            "Adaptive DSD needs LSB-first stereo DSD64/128/256 in a standard DSF file".into(),
        );
    }
    fresh(dst.as_ref(), |out| encode(&mut input, out, opts, &[], None))
}

/// Encode a supported DSF directly using the TOLA archive header and index.
pub fn encode_dsf(src: &Path, dst: &Path, workers: usize) -> AnyResult<()> {
    archive(
        src,
        dst,
        &ArchiveOptions {
            threads: Some(workers),
            ..Default::default()
        },
    )
}

/// Restore a DSF or verify all packets and the recording digest if no output is supplied.
pub fn decode_dsf(src: &Path, dst: Option<&Path>, workers: usize) -> AnyResult<()> {
    if workers == 0 {
        return Err("worker count must be positive".into());
    }
    let mut rec = Recording::open(src)?;
    if !rec.is_adaptive_dsd() {
        return Err("expected Adaptive DSD".into());
    }
    if let Some(path) = dst {
        fresh(path, |out| restore(&mut rec, Some(out), Some(workers)))
    } else {
        restore(&mut rec, None, Some(workers))
    }
}
pub(crate) fn restore(
    rec: &mut Recording,
    out: Option<&mut File>,
    threads: Option<usize>,
) -> AnyResult<()> {
    let meta = info(&rec.header)?;
    rec.file.seek(SeekFrom::Start(rec.start))?;
    process(
        &meta,
        &mut rec.file,
        out,
        Some((
            &rec.header,
            rec.start,
            rec.footer.as_ref().ok_or("no index")?,
        )),
        available(threads).min(CHAINS),
    )
}
impl Recording {
    /// Verify every packet, the exact seek offsets and the whole DSD digest.
    pub fn verify_adaptive_dsd(&mut self) -> AnyResult<()> {
        if !self.is_adaptive_dsd() {
            return Err("expected Adaptive DSD".into());
        }
        restore(self, None, None)
    }
}

// Full compressed packets have 16 planar lanes per channel with an optional
// prefix. Short final packets have contiguous channel planes. Literal data is DSF.
fn pair(b: &[u8], planar: bool, k: usize, size: usize) -> (&[u8], &[u8]) {
    if !planar {
        return b[k * 8192..k * 8192 + 8192].split_at(4096);
    }
    let (l, r) = b.split_at(b.len() / 2);
    let start = if size == BLOCK {
        (k + 1) * (b.len() / 32) - 4096
    } else {
        k * 4096
    };
    (&l[start..start + 4096], &r[start..start + 4096])
}
struct Job {
    j: usize,
    data: Vec<u8>,
    history: Vec<u8>,
    coded: bool,
    check: u32,
    leaves: digest::Leaves,
}
impl Job {
    fn run(
        &mut self,
        m: &predictor::Model,
        layout: Layout,
        read: bool,
        pool: &Mutex<Vec<Vec<u8>>>,
    ) -> io::Result<()> {
        let j = self.j;
        let size = layout.bytes(j);
        let key = position::key(j as u64, layout.count(j));
        if read {
            if self.check != crc32fast::hash(&self.data) ^ key {
                return Err(invalid());
            }
            if self.coded {
                let buf = pool
                    .lock()
                    .unwrap()
                    .pop()
                    .unwrap_or_else(|| Vec::with_capacity(BLOCK + 4096));
                self.data = predictor::decode(m, &mut self.data, size, &self.history, buf)?;
            }
        }

        self.leaves = digest::leaves(layout, j, &self.data, self.coded);
        let compressed = if read {
            None
        } else {
            predictor::encode(m, &self.data, &self.history)
        };
        if j + CHAINS < layout.full && !layout.seed(j + CHAINS) {
            self.history.resize(4096, 0);
            for k in 0..16 {
                let (l, r) = pair(&self.data, self.coded, k, size);
                self.history[128 * k..128 * k + 128].copy_from_slice(&l[3968..]);
                self.history[2048 + 128 * k..2048 + 128 * k + 128].copy_from_slice(&r[3968..]);
            }
        }
        if !read {
            if let Some(buf) = compressed {
                self.data = buf;
                self.coded = true;
            }
            self.check = crc32fast::hash(&self.data) ^ key;
        }
        Ok(())
    }
}
fn prefix(src: &mut impl Read, layout: Layout, j: usize) -> io::Result<(usize, u32)> {
    let mut p = [0; 12];
    src.read_exact(&mut p)?;
    let len = word(&p[4..]) as usize;
    if word(&p) != position::stripe_tag(j as u64) | layout.count(j)
        || len == 0
        || len > layout.bytes(j)
    {
        return Err(invalid());
    }
    Ok((len, word(&p[8..])))
}
fn packet(src: &mut impl Read, layout: Layout, j: usize) -> io::Result<(Vec<u8>, u32)> {
    let (len, check) = prefix(src, layout, j)?;
    let mut data = Vec::with_capacity(len + 64);
    data.resize(len, 0);
    src.read_exact(&mut data)?;
    Ok((data, check))
}
fn source(src: &mut File, layout: Layout, j: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; layout.bytes(j)];
    for (k, group) in buf.chunks_exact_mut(8192).enumerate() {
        let offset = 92 + layout.group(j, k) as u64 * 8192;
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut done = 0;
            while done < group.len() {
                let n = src.seek_read(&mut group[done..], offset + done as u64)?;
                if n == 0 {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                done += n;
            }
        }
        #[cfg(not(windows))]
        {
            src.seek(SeekFrom::Start(offset))?;
            src.read_exact(group)?;
        }
    }
    Ok(buf)
}
pub(crate) type Reader<'a> = (&'a Header, u64, &'a index::Footer);
fn process(
    meta: &Info,
    src: &mut File,
    mut output: Option<&mut File>,
    reader: Option<Reader>,
    workers: usize,
) -> AnyResult<()> {
    let read = reader.is_some();
    let layout = meta.layout;
    let jobs = layout.jobs();
    if let Some((_, start, footer)) = reader {
        if footer.end.saturating_sub(start) < jobs as u64 * (12 + 128) {
            return Err(invalid().into());
        }
    }
    let mut out = output
        .take()
        .map(|x| BufWriter::with_capacity(if read { 8192 } else { 16384 }, x));
    let mut points = index::Points::default();
    let mut offset = 0u64;
    let mut hash = digest::Tree::new(layout);
    let model = predictor::Model::new(word(&meta.header[56..]), meta.record);
    #[cfg(windows)]
    let mut aligned = if read && layout.full > 0 {
        out.as_ref()
            .map(|d| disk::Strips::new(d.get_ref(), layout.full, meta.header))
            .transpose()?
    } else {
        None
    };
    if read
        && (layout.full == 0 || !cfg!(windows))
        && let Some(f) = &mut out
    {
        f.write_all(meta.header)?;
    }
    // Each chain can have at most one outstanding packet. Consume
    // replies in file order before recycling that chain's history.
    let ahead = (workers + 1).min(workers * 2).min(CHAINS);
    let (tx, rx) = sync_channel::<(Job, std::sync::mpsc::SyncSender<io::Result<Job>>)>(ahead);
    let queue = Mutex::new(rx);
    let pool = Mutex::new(Vec::new());
    std::thread::scope(|scope| -> io::Result<()> {
        // Keep the sender inside the scope callback so an I/O error
        // wakes the workers before the scope waits for their completion.
        let tx = tx;
        let model = &model;
        let pool = &pool;
        let queue = &queue;
        let slots: Vec<_> = (0..ahead)
            .map(|_| sync_channel::<io::Result<Job>>(1))
            .collect();
        let mut saved = vec![Vec::new(); CHAINS];
        for _ in 0..workers {
            scope.spawn(move || {
                loop {
                    let item = queue.lock().unwrap().recv();
                    let Ok((mut job, deliver)) = item else { break };
                    let result = job.run(model, layout, read, pool).map(|()| job);
                    if deliver.send(result).is_err() {
                        break;
                    }
                }
            });
        }
        for i in 0..jobs + ahead {
            if i >= ahead {
                let job = slots[i % ahead].1.recv().map_err(|_| invalid())??;
                let j = job.j;
                saved[j % CHAINS] = job.history;
                hash.add(j, &job.leaves);
                if read {
                    if let Some(dst) = &mut out {
                        for k in 0..layout.bytes(j) / 8192 {
                            let pos = 92 + 8192 * layout.group(j, k) as u64;
                            let (l, r) = pair(&job.data, job.coded, k, layout.bytes(j));
                            #[cfg(windows)]
                            if j < layout.full {
                                aligned.as_mut().unwrap().send(j, k, pos, l, r)?;
                                continue;
                            }
                            dst.seek(SeekFrom::Start(pos))?;
                            dst.write_all(l)?;
                            dst.write_all(r)?;
                        }
                    }
                    if job.coded {
                        pool.lock().unwrap().push(job.data);
                    }
                } else {
                    let dst = out.as_mut().unwrap();
                    points.push(offset);
                    dst.write_all(
                        &(position::stripe_tag(j as u64) | layout.count(j)).to_le_bytes(),
                    )?;
                    dst.write_all(&(job.data.len() as u32).to_le_bytes())?;
                    dst.write_all(&job.check.to_le_bytes())?;
                    dst.write_all(&job.data)?;
                    offset += 12 + job.data.len() as u64;
                }
            }
            if i < jobs {
                let mut history = std::mem::take(&mut saved[i % CHAINS]);
                if layout.seed(i) {
                    history.clear()
                }
                let (data, check) = if let Some((h, _, footer)) = reader {
                    // Check the sparse index against the actual packet boundaries in one pass.
                    let (ordinal, indexed) = footer.anchor(h, i as u64 * 65536);
                    if ordinal == i as u64 && indexed != offset {
                        return Err(invalid().into());
                    }
                    let (buf, check) = packet(src, layout, i)?;
                    offset += 12 + buf.len() as u64;
                    (buf, check)
                } else {
                    (source(src, layout, i)?, 0)
                };

                let coded = read && data.len() < layout.bytes(i);
                tx.send((
                    Job {
                        j: i,
                        data,
                        history,
                        coded,
                        check,
                        leaves: [[0; 32]; 16],
                    },
                    slots[i % ahead].0.clone(),
                ))
                .map_err(|_| invalid())?;
            }
        }
        Ok(())
    })?;
    let digest = hash.finish();
    if let Some((h, start, footer)) = reader {
        if start + offset != footer.end || crate::read_u32(src)? != 0 {
            return Err(invalid().into());
        }
        if footer.pcm != digest {
            return Err("Adaptive DSD digest mismatch".into());
        }
        src.seek(SeekFrom::Start(
            footer.end + index::footer_size(jobs as u64, layout.frames),
        ))?;
        h.finish_reader(src)?;
        if let Some(mut dst) = out {
            #[cfg(windows)]
            if let Some(w) = aligned {
                w.flush(&mut dst)?;
            }
            dst.seek(SeekFrom::Start(92 + layout.frames.div_ceil(4096) * 8192))?;
            dst.write_all(meta.tail)?;
            dst.flush()?;
        }
    } else {
        let mut dst = out.unwrap();
        dst.write_all(&0u32.to_le_bytes())?;
        points.write(&mut dst, layout.frames, digest)?;
        dst.flush()?;
    }
    Ok(())
}

// Locate by physical ordinal after mapping the requested time to its strip.
fn seek_packet(
    file: &mut (impl Read + Seek),
    reader: Reader,
    layout: Layout,
    j: usize,
) -> io::Result<(Vec<u8>, u32)> {
    let (h, start, footer) = reader;
    let (first, off) = footer.anchor(h, j as u64 * 65536);
    file.seek(SeekFrom::Start(start + off))?;
    let mut at = start + off;
    for q in first as usize..j {
        let (len, _) = prefix(file, layout, q)?;
        at += 12 + len as u64;
        if at >= footer.end {
            return Err(invalid());
        }
        file.seek(SeekFrom::Start(at))?;
    }
    let (data, crc) = packet(file, layout, j)?;
    if at + 12 + data.len() as u64 > footer.end
        || crc != crc32fast::hash(&data) ^ position::key(j as u64, layout.count(j))
    {
        return Err(invalid());
    }
    Ok((data, crc))
}
pub(crate) fn range(rec: &mut Recording, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
    read_range(
        &mut rec.file,
        (
            &rec.header,
            rec.start,
            rec.footer.as_ref().ok_or("missing DSD index")?,
        ),
        first,
        count,
        out,
    )
}
pub fn read_dsd(src: &Path, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
    let mut file = crate::paths::open_input(src)?;
    let h = Header::read(&mut file)?;
    if !h.adaptive_dsd() {
        return Err("expected Adaptive DSD".into());
    }
    let start = file.stream_position()?;
    let footer = index::Footer::read(&h, &mut file, start)?;
    read_range(&mut file, (&h, start, &footer), first, count, out)
}
pub(crate) fn read_range(
    file: &mut (impl Read + Seek),
    reader: Reader,
    first: u64,
    count: u64,
    mut out: impl Write,
) -> AnyResult<()> {
    let meta = info(reader.0)?;
    let end = first
        .checked_add(count)
        .filter(|&v| v <= meta.layout.frames)
        .ok_or("range exceeds DSD recording")?;
    if count == 0 {
        return Ok(());
    }
    let layout = meta.layout;
    let m = predictor::Model::new(reader.0.audio.rate * 8, meta.record);
    let mut temp = vec![0; 8192];
    let mut plane = Vec::new();
    let mut history = Vec::with_capacity(256);
    let mut next = None;
    let mut whole = blake3::Hasher::new();
    for g in first / 4096..end.div_ceil(4096) {
        let (j, k) = layout.locate(g as usize);
        let start = if next == Some(j) {
            j
        } else {
            history.clear();
            if j == layout.full {
                j
            } else {
                j - (j / CHAINS % RESTART) * CHAINS
            }
        };
        for q in (start..=j).step_by(CHAINS) {
            if layout.seed(q) {
                history.clear()
            }
            let (mut data, _) = seek_packet(file, reader, layout, q)?;
            let size = layout.bytes(q);
            let coded = data.len() < size;
            let (l, r) = if q == layout.full {
                plane = if coded {
                    predictor::decode(&m, &mut data, size, &[], plane)?
                } else {
                    data
                };
                pair(&plane, coded, k, size)
            } else if coded {
                predictor::seek_pair(&m, &data, k, &history, &mut plane)?;
                (&plane[128..4224], &plane[4352..8448])
            } else {
                pair(&data, false, k, size)
            };
            if q < layout.full {
                history.resize(256, 0);
                history[..128].copy_from_slice(&l[3968..]);
                history[128..].copy_from_slice(&r[3968..]);
            }
            if q == j {
                digest::interleave(l, r, &mut temp);
                let lo = first.saturating_sub(g * 4096) as usize;
                let hi = (end - g * 4096).min(4096) as usize;
                let bytes = &temp[lo * 2..hi * 2];
                if first == 0 && end == layout.frames {
                    whole.update(bytes);
                }
                out.write_all(bytes)?;
            }
        }
        next = Some(j + CHAINS);
    }
    if first == 0 && end == layout.frames && index::digest(&whole) != reader.2.pcm {
        return Err("DSD digest mismatch".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seek_inverts_packet_layout_including_sparse_index_and_partial_tails() {
        for packets in [0, 1, 9, 10, 11, 719, 720, 721, 4095, 4096, 4097, 8193] {
            for tail in [0, 1, 15] {
                let groups = packets * 16 + tail;
                let frames = if groups == 0 {
                    0
                } else {
                    groups as u64 * 4096 - 37
                };
                let layout = Layout::new(frames);
                assert_eq!(layout.jobs() as u64, frames.div_ceil(65536));
                for g in 0..groups {
                    let (j, k) = layout.locate(g);
                    assert!(j < layout.jobs());
                    assert!(k < layout.bytes(j) / 8192);
                    assert_eq!(layout.group(j, k), g);
                    if j < layout.full {
                        let first = j - (j / CHAINS % RESTART) * CHAINS;
                        assert!(layout.seed(first));
                        assert!(j - first < RESTART * CHAINS);
                    } else {
                        assert!(layout.seed(j));
                    }
                }
            }
        }
    }

    #[test]
    fn digest_matches_linear_audio_with_unaligned_final_group() {
        for frames in [0, 1, 4096, 4097, 65535, 65536, 65537, 11 * 65536 + 13] {
            let layout = Layout::new(frames);
            let mut tree = digest::Tree::new(layout);
            let mut serial = vec![0; frames as usize * 2];
            for j in 0..layout.jobs() {
                let mut packet = vec![0; layout.bytes(j)];
                for (k, group) in packet.chunks_exact_mut(8192).enumerate() {
                    let g = layout.group(j, k);
                    for t in 0..4096 {
                        let pos = (g * 4096 + t) * 2;
                        group[t] = (g + t) as u8;
                        group[t + 4096] = (17 * g + t / 3) as u8;
                        if pos < serial.len() {
                            serial[pos] = group[t].reverse_bits();
                            serial[pos + 1] = group[t + 4096].reverse_bits();
                        }
                    }
                }
                tree.add(j, &digest::leaves(layout, j, &packet, false));
            }
            assert_eq!(tree.finish(), &blake3::hash(&serial).as_bytes()[..16]);
        }
    }
}
