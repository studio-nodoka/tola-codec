use super::*;
use std::borrow::Cow;
type Parts<'a> = (Cow<'a, [u8]>, Cow<'a, [u8]>);

/// Stereo uses Adaptive Stereo for Standard and Fast, or Extended Stereo for Archive.
/// All file presets default to Adaptive Multichannel for packed 24-bit integer PCM with 3–16 channels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Preset {
    #[default]
    Standard,
    Fast,
    /// Prioritize compression with Extended Stereo. The encoded-data seal is a separate option.
    Archive,
}

/// Encoding policy for packed 24-bit PCM with 3–16 channels.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SurroundMode {
    #[default]
    Auto,
    /// Use the channel groups understood by SDK 0.4.0.
    Legacy,
}

/// The default archival encoder preserves source wrapper bytes. Optional passes
/// trade time or extra bytes only on recordings that request them.
#[derive(Default)]
pub struct ArchiveOptions {
    pub preset: Preset,
    pub seal: bool,
    pub verify: bool,
    /// Maximum worker count. Use Some(1) for one worker or None for automatic selection.
    pub threads: Option<usize>,
}
struct HashWriter<W> {
    out: W,
    hash: blake3::Hasher,
}
impl<W: Write> Write for HashWriter<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.out.write(b)?;
        self.hash.update(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}
fn encode(
    h: &Header,
    src: &mut File,
    w: &riff::Source,
    out: impl Write,
    workers: usize,
    fast: bool,
) -> AnyResult<()> {
    src.seek(SeekFrom::Start(w.offset))?;
    if h.native {
        native::encode_file(h, src, w.offset, out, workers, fast)
    } else {
        groups::encode(h, src.take(w.bytes), out, workers, fast)
    }
}
pub fn archive(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    opts: &ArchiveOptions,
) -> AnyResult<()> {
    archive_tagged(src, dst, opts, &[], None)
}

/// Write native TOLA comments and an optional front cover in the initial
/// header so adding metadata does not require a second copy of the audio.
pub fn archive_tagged(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    opts: &ArchiveOptions,
    fields: &[String],
    cover: Option<Vec<u8>>,
) -> AnyResult<()> {
    archive_tagged_with_surround(src, dst, opts, fields, cover, SurroundMode::Auto)
}

/// As `archive_tagged`, with explicit surround compatibility for older readers.
pub fn archive_tagged_with_surround(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    opts: &ArchiveOptions,
    fields: &[String],
    cover: Option<Vec<u8>>,
    surround: SurroundMode,
) -> AnyResult<()> {
    let mut input = crate::paths::open_input(src)?;
    input.lock_shared()?;
    let work = output_directory(dst.as_ref());
    let mut normalized = None;
    let mut foreign_wrapper = None;
    let mut dsd_count = None;
    let w = if let Some(source) = foreign::scan(&mut input)? {
        let (raw, wrapper) = source.prepare(&mut input, work)?;
        normalized = Some(raw);
        foreign_wrapper = Some(wrapper);
        dsd_count = source.dsd_samples;
        let size = source
            .frames
            .checked_mul(source.format.stride() as u64)
            .ok_or("audio length overflow")?;
        riff::Source {
            format: source.format,
            sample: source.sample,
            mask: source.mask,
            offset: 0,
            bytes: size,
            length: size,
            id3: None,
        }
    } else {
        riff::scan(&mut input)?
    };
    let profile = if opts.preset == Preset::Archive {
        Profile::Archive
    } else {
        Profile::File
    };
    let frames = w.bytes / w.format.stride() as u64;
    // The pinned native kernel has a 32-bit WAV byte count. Larger sources use
    // ordinary indexed stripes of the same fixed-length codec.
    let native = w.format.channels <= 2
        && w.sample.is_native_pcm(w.format.width)
        && u32::try_from(frames).is_ok_and(|n| wave::writelen(w.format, n).is_ok());
    let mut h = Header {
        profile,
        aligned: false,
        native,
        adaptive_multichannel: surround == SurroundMode::Auto
            && Header::supports_adaptive_multichannel(w.format, w.sample),
        strong: false,
        audio: w.format,
        sample: w.sample,
        mask: w.mask,
        frames: Some(frames),
        tags: Metadata::default(),
    };
    for field in fields {
        h.tags.add_tag(field)?;
    }
    if let Some(cover) = cover {
        h.tags.replace(*b"COVR", cover)?;
    }
    if let Some((at, n)) = w.id3 {
        let body = riff::read_part(&mut input, at, n)?;
        // The original chunk is always preserved in WRAP, including opaque
        // versions. Only attach ID3 separately when the metadata reader accepts it.
        if metadata::validate_id3(&body).is_ok() {
            h.tags.replace(*b"ID3 ", body)?;
        }
    }
    if let Some(record) = foreign_wrapper {
        h.tags.replace(*b"FSRC", record)?;
        if let Some(count) = dsd_count {
            h.tags.replace(*b"DSDI", count.to_le_bytes().to_vec())?;
        }
    } else if let Some(bytes) = w.wrapper(&mut input, &h)? {
        h.tags.replace(*b"WRAP", bytes)?;
    }
    if opts.seal {
        h.tags.replace(*b"EHSH", vec![0; 32])?;
    }
    fresh(dst.as_ref(), |output| {
        let workers = available(opts.threads);
        let fast = opts.preset == Preset::Fast;
        let src = normalized.as_mut().unwrap_or(&mut input);
        let presize = h.presize_output();
        if presize {
            output.set_len(w.bytes)?;
        }
        let mut out = BufWriter::with_capacity(h.encode_buffer_size(workers), &mut *output);
        h.write(&mut out)?;
        let seal = if opts.seal {
            let mut writer = HashWriter {
                out: &mut out,
                hash: blake3::Hasher::new(),
            };
            encode(&h, src, &w, &mut writer, workers, fast)?;
            Some(writer.hash.finalize())
        } else {
            encode(&h, src, &w, &mut out, workers, fast)?;
            None
        };
        out.flush()?;
        drop(out);
        // Trim the reservation at the payload end, before rewriting the seal.
        if presize {
            let end = output.stream_position()?;
            output.set_len(end)?;
        }
        if let Some(seal) = seal {
            h.tags.replace(*b"EHSH", seal.as_bytes().to_vec())?;
            output.rewind()?;
            h.write(&mut *output)?;
        }
        // Release the normalized copy before verification needs scratch space.
        drop(normalized);
        if opts.verify {
            input.rewind()?;
            output.rewind()?;
            let mut recording = Recording::from_file(output.try_clone()?)?;
            if opts.seal {
                recording.quick_verify()?;
            }
            let mut compare = Compare {
                source: BufReader::new(&mut input),
                buf: vec![0; 65536],
            };
            recording.write_source_in(&mut compare, opts.threads, work)?;
            if compare.source.read(&mut [0])? != 0 {
                return Err("source has trailing bytes after verification".into());
            }
        }
        Ok(())
    })
}
fn output_directory(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}
struct Compare<R> {
    source: R,
    buf: Vec<u8>,
}
impl<R: Read> Write for Compare<R> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        for part in b.chunks(self.buf.len()) {
            let tmp = &mut self.buf[..part.len()];
            self.source.read_exact(tmp)?;
            if part != tmp {
                return Err(io::Error::other("archive differs from source"));
            }
        }
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Recording {
    fn parts(&self) -> AnyResult<Parts<'_>> {
        if let Some(body) = unique(&self.header.tags, b"WRAP")? {
            let (len, data) = body.split_at_checked(8).ok_or("truncated wrapper")?;
            let n = usize::try_from(u64::from_le_bytes(len.try_into()?))?;
            let (head, tail) = data.split_at_checked(n).ok_or("invalid wrapper length")?;
            if head.len() < 20 || &head[head.len() - 8..head.len() - 4] != b"data" {
                return Err("invalid preserved data header".into());
            }
            Ok((Cow::Borrowed(head), Cow::Borrowed(tail)))
        } else {
            let pad = ((self.frames & 1) * (self.format().stride() as u64 & 1)) as usize;
            Ok((
                Cow::Owned(riff::canonical(&self.header, self.frames)?),
                Cow::Borrowed(&[0u8][..pad]),
            ))
        }
    }
    pub(crate) fn write_source(
        &mut self,
        out: impl Write,
        threads: Option<usize>,
    ) -> AnyResult<()> {
        self.write_source_in(out, threads, &std::env::temp_dir())
    }
    fn write_source_in(
        &mut self,
        mut out: impl Write,
        threads: Option<usize>,
        work: &Path,
    ) -> AnyResult<()> {
        if self.is_adaptive_dsd() {
            let mut tmp = tempfile::NamedTempFile::new_in(work)?;
            adaptive_dsd::restore(self, Some(tmp.as_file_mut()), threads)?;
            tmp.rewind()?;
            io::copy(&mut tmp, &mut out)?;
            return Ok(out.flush()?);
        }
        if unique(&self.header.tags, b"FSRC")?.is_some() {
            // Some mounted filesystems cannot truncate an unlinked file.
            // Keep the name until the wrapper and its exact length are restored.
            let mut source = tempfile::NamedTempFile::new_in(work)?;
            foreign::restore(self, source.as_file_mut(), threads, work)?;
            source.rewind()?;
            io::copy(&mut source, &mut out)?;
            return Ok(out.flush()?);
        }
        out.write_all(&self.parts()?.0)?;
        self.decode_with_threads(&mut out, threads)?;
        out.write_all(&self.parts()?.1)?;
        Ok(out.flush()?)
    }
}
pub fn restore(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> AnyResult<()> {
    restore_with_threads(src, dst, None)
}
/// Restore the original file using at most the specified number of workers.
pub fn restore_with_threads(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    threads: Option<usize>,
) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    let workers = available(threads);
    fresh(dst.as_ref(), |out| {
        if rec.is_adaptive_dsd() {
            return adaptive_dsd::restore(&mut rec, Some(out), threads);
        }
        if unique(&rec.header.tags, b"FSRC")?.is_some() {
            return foreign::restore(&mut rec, out, threads, output_directory(dst.as_ref()));
        }
        let capacity = rec.header.decode_buffer_size();
        if workers >= 4 && rec.header.adaptive_multichannel && rec.header.frames.is_some() {
            // A preserved WAVE wrapper may have arbitrary chunks on either side of the PCM.
            // Limit the reservation to RIFF sizes, even for RF64 or untrusted headers.
            let (prefix, suffix) = rec.parts()?;
            if let Some(size) = rec.frames.checked_mul(rec.format().stride() as u64)
                .and_then(|n| n.checked_add(prefix.len() as u64))
                .and_then(|n| n.checked_add(suffix.len() as u64))
                .filter(|&n| n <= u64::from(u32::MAX))
            {
                out.set_len(size)?;
            }
        }
        #[cfg(any(unix, windows))]
        if rec.header.native
            && rec.header.profile != Profile::Live
            && (workers == 1 || !rec.header.strong && (rec.header.profile == Profile::File || workers >= 4))
        {
            let (prefix, suffix) = rec.parts()?;
            // Pinned positioned decoding writes the supplied header followed by PCM.
            // Replace its canonical pad with the exact source tail after validation below.
            let prefix = prefix.into_owned();
            let suffix = suffix.into_owned();
            let end = (prefix.len() as u64)
                .checked_add(
                    rec.frames
                        .checked_mul(rec.format().stride() as u64)
                        .ok_or("PCM size overflow")?,
                )
                .ok_or("output size overflow")?;
            native::decode_indexed(&rec.header, &mut rec.file, out, rec.start, &prefix, workers)?;
            out.seek(SeekFrom::Start(end))?;
            out.write_all(&suffix)?;
            let size = out.stream_position()?;
            out.set_len(size)?;
        } else {
            rec.write_source(BufWriter::with_capacity(capacity, &mut *out), threads)?;
        }
        #[cfg(not(any(unix, windows)))]
        rec.write_source(BufWriter::with_capacity(capacity, &mut *out), threads)?;
        let w = riff::scan(&mut *out)?;
        if w.format != rec.format()
            || w.mask != rec.channel_mask()
            || w.sample != rec.sample()
            || w.bytes / w.format.stride() as u64 != rec.frames()
            || w.offset != rec.parts()?.0.len() as u64
        {
            return Err("source wrapper disagrees with verified PCM".into());
        }
        Ok(())
    })
}
/// Add a fast-verification seal after verifying the complete source recording.
pub fn seal(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    rec.file.lock_shared()?;
    if unique(&rec.header.tags, b"EHSH")?.is_some() {
        rec.quick_verify()?;
    }
    rec.decode_with_threads(io::sink(), None)?;
    rec.file.seek(SeekFrom::Start(rec.start))?;
    let hash = blake3::Hasher::new()
        .update_reader(&mut rec.file)?
        .finalize();
    rec.header
        .tags
        .replace(*b"EHSH", hash.as_bytes().to_vec())?;
    copy_with_header(&mut rec, dst.as_ref())
}
pub(super) fn copy_with_header(rec: &mut Recording, dst: &Path) -> AnyResult<()> {
    rec.file.seek(SeekFrom::Start(rec.start))?;
    fresh(dst, |out| {
        rec.header.write(&mut *out)?;
        io::copy(&mut rec.file, out)?;
        Ok(())
    })
}
/// Picture indices refer to the original order before any removals.
#[derive(Default)]
pub struct Edits {
    pub remove_tags: Vec<String>,
    pub remove_pictures: Vec<usize>,
    pub track_gain: bool,
}
pub fn edit(src: impl AsRef<Path>, dst: impl AsRef<Path>, opts: &Edits) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    rec.file.lock_shared()?;
    let gain = if opts.track_gain {
        Some(rec.track_gain()?)
    } else {
        None
    };
    let tags = &mut rec.header.tags;
    let reserve = tags
        .extras
        .iter()
        .any(|(id, _)| id == b"PADD")
        .then(|| tags.bytes())
        .transpose()?
        .map(|b| b.len());
    let count = tags.extras.iter().filter(|(id, _)| id == b"PICT").count();
    if opts.remove_pictures.iter().any(|&i| i >= count) {
        return Err("picture index exceeds picture count".into());
    }
    for name in &opts.remove_tags {
        if name.is_empty() || name.bytes().any(|b| !(32..=126).contains(&b) || b == b'=') {
            return Err("invalid tag name".into());
        }
        tags.fields
            .retain(|s| !s.split_once('=').unwrap().0.eq_ignore_ascii_case(name));
    }
    let mut i = 0;
    tags.extras.retain(|(id, _)| {
        if id != b"PICT" {
            return true;
        }
        let keep = !opts.remove_pictures.contains(&i);
        i += 1;
        keep
    });
    if let Some(g) = gain {
        for (key, value) in [
            ("REPLAYGAIN_TRACK_GAIN", format!("{:+.2} dB", g.gain_db)),
            ("REPLAYGAIN_TRACK_PEAK", format!("{:.8}", g.peak)),
        ] {
            tags.fields
                .retain(|s| !s.split_once('=').unwrap().0.eq_ignore_ascii_case(key));
            tags.add_tag(&format!("{key}={value}"))?;
        }
    }
    if let Some(n) = reserve {
        tags.fit_padding(n)?;
    }
    copy_with_header(&mut rec, dst.as_ref())
}

/// Store the four-byte registered FLAC application ID followed by its opaque data.
pub fn import_application(
    src: impl AsRef<Path>,
    block: impl AsRef<Path>,
    dst: impl AsRef<Path>,
) -> AnyResult<()> {
    let mut r = Recording::open(src)?;
    r.file.lock_shared()?;
    let body = library::read_attachment(block.as_ref().as_os_str())?;
    if !(4..=0xff_ffff).contains(&body.len()) {
        return Err("FLAC APPLICATION body requires an ID and a 24-bit length".into());
    }
    r.header.tags.extras.push((*b"FAPP", body));
    copy_with_header(&mut r, dst.as_ref())
}
pub fn export_application(
    src: impl AsRef<Path>,
    index: usize,
    dst: impl AsRef<Path>,
) -> AnyResult<()> {
    let r = Recording::open(src)?;
    let (_, body) = r
        .records()
        .iter()
        .filter(|(k, _)| k == b"FAPP")
        .nth(index)
        .ok_or("application index exceeds record count")?;
    if !(4..=0xff_ffff).contains(&body.len()) {
        return Err("invalid FLAC APPLICATION body".into());
    }
    fresh(dst.as_ref(), |out| Ok(out.write_all(body)?))
}
