//! Library operations on a seekable TOLA file.
use super::{AnyResult, Header, Invocation, OsStr, exclusive, groups, index, library, native, options};
use super::{Profile, utf, wave};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};

fn stored_info(h: &Header, file: &mut File, start: u64) -> AnyResult<(u64, index::Digest)> {
    if h.native {
        native::stored_info(h, file, start)
    } else {
        let footer = index::Footer::read(h, file, start)?;
        Ok((footer.frames, footer.pcm))
    }
}

fn hex_digest(h: &Header, digest: &index::Digest) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    for byte in &digest[..if h.native && !h.strong { 4 } else { 16 }] {
        write!(s, "{byte:02x}").unwrap();
    }
    s
}

fn recording_frames(h: &Header, file: &mut File, start: u64) -> AnyResult<u64> {
    if let Some(n) = h.frames {
        return Ok(n);
    }
    Ok(stored_info(h, file, start)?.0)
}

fn edited_header(file: &mut File, call: &Invocation) -> AnyResult<(Header, u64)> {
    let mut h = Header::read(&mut *file)?;
    let start = file.stream_position()?;
    options(&mut h, call, true)?;
    if h.frames.is_none() && h.tags.extras.iter().any(|(id, _)| id == b"CUES") {
        h.tags.check_cue_length(recording_frames(&h, file, start)?)?;
        file.seek(SeekFrom::Start(start))?;
    }
    Ok((h, start))
}

fn tag_in_place(path: &OsStr, call: &Invocation) -> AnyResult<()> {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| super::paths::path_error(path.as_ref(), "edit input", e))?;
    file.lock()?;
    let (h, start) = edited_header(&mut file, call)?;
    let mut new = Vec::new();
    h.write(&mut new)?;
    if new.len() as u64 != start {
        return Err("edit does not fit the existing header exactly; use tag INPUT OUTPUT to resize".into());
    }
    file.rewind()?;
    let mut old = vec![0; new.len()];
    file.read_exact(&mut old)?;
    if let Some(first) = old.iter().zip(&new).position(|(a, b)| a != b) {
        let last = old.iter().zip(&new).rposition(|(a, b)| a != b).unwrap();
        let mut replace = |data: &[u8]| -> io::Result<()> {
            file.seek(SeekFrom::Start(first as u64))?;
            file.write_all(&data[first..=last])?;
            file.sync_data()
        };
        if let Err(e) = replace(&new) {
            if let Err(recovery) = replace(&old) {
                return Err(format!(
                    "in-place edit failed ({e}); restoring original header failed ({recovery})"
                )
                .into());
            }
            return Err(e.into());
        }
    }
    Ok(())
}

fn extract(
    h: &Header,
    file: &mut File,
    first: u64,
    count: u64,
    dst: &OsStr,
    use_index: bool,
) -> AnyResult<()> {
    let offset = file.stream_position()?;
    exclusive(dst, |f| {
        let mut out = BufWriter::new(f);
        out.write_all(&h.wav(count)?)?;
        if h.native {
            native::range(h, file, offset, first, count, &mut out, use_index)?;
        } else {
            let footer = if use_index {
                index::Footer::read(h, file, offset).ok()
            } else {
                None
            };
            groups::range(h, file, offset, footer.as_ref(), first, count, &mut out)?;
        }
        if count & 1 != 0 && h.audio.stride() & 1 != 0 {
            out.write_all(&[0])?;
        }
        Ok(out.flush()?)
    })
}

type CuePoint = (u8, u8);

fn cue_point(s: &str) -> AnyResult<Option<CuePoint>> {
    if s.is_empty() {
        return Ok(None);
    }
    let (track, index) = s.split_once('.').ok_or("expected TRACK.INDEX")?;
    if ![track, index]
        .iter()
        .all(|part| !part.is_empty() && part.bytes().all(|c| c.is_ascii_digit()))
    {
        return Err("invalid cue point".into());
    }
    Ok(Some((track.parse()?, index.parse()?)))
}

fn extract_cue(src: &OsStr, selector: &str, dst: &OsStr) -> AnyResult<()> {
    let (a, b) = selector.split_once('-').unwrap_or((selector, ""));
    let (start, stop) = (cue_point(a)?, cue_point(b)?);
    if start.zip(stop).is_some_and(|(a, b)| a > b) {
        return Err("cue range is reversed".into());
    }
    let mut file = super::paths::open_input(src)?;
    let h = Header::read(&mut file)?;
    let offset = file.stream_position()?;
    let body = h
        .tags
        .extras
        .iter()
        .find(|(id, _)| id == b"CUES")
        .ok_or("cue sheet is absent")?;
    let frames = recording_frames(&h, &mut file, offset)?;
    let mut before: Option<(CuePoint, u64)> = None;
    let mut after: Option<(CuePoint, u64)> = None;
    let cue = library::Cue::visit(&body.1, |track, index, frame| {
        let key = (track, index);
        if start.is_some_and(|s| key <= s) && before.is_none_or(|(k, _)| key > k) {
            before = Some((key, frame));
        }
        if stop.is_some_and(|s| key >= s) && after.is_none_or(|(k, _)| key < k) {
            after = Some((key, frame));
        }
    })?;
    if cue.leadout > frames {
        return Err("cue sheet exceeds recording length".into());
    }
    let first = before.map_or(0, |p| p.1);
    let end = after.map_or(frames, |p| p.1);
    file.seek(SeekFrom::Start(offset))?;
    extract(
        &h,
        &mut file,
        first,
        end.checked_sub(first).ok_or("cue range is reversed")?,
        dst,
        true,
    )
}

// Keep library operations separate from the encoder and live playback dispatcher.
#[cold]
#[inline(never)]
pub fn run(call: &Invocation) -> AnyResult<()> {
    match (call.command.name(), call.operands.as_slice()) {
        ("seek", [src, first, count, dst]) => {
            let use_index = !call.has("--no-index");
            let mut input = super::paths::open_input(src)?;
            let h = Header::read(&mut input)?;
            extract(
                &h,
                &mut input,
                super::cli::number(first, "START_FRAME")?,
                super::cli::number(count, "FRAME_COUNT")?,
                dst,
                use_index,
            )?;
        }
        ("recover", [src, at, dst]) => {
            let timeline = call.has("--timeline");
            let frames = call.value("--frames").map(|v| super::cli::number(v, "--frames COUNT")).transpose()?;
            if frames.is_some() && !timeline { return Err("--frames requires --timeline".into()); }
            if super::recovery::recover(src, super::cli::number(at, "START_BYTE")?, dst, timeline, frames)? {
                std::process::exit(2);
            }
        }
        ("join-live", [src]) => super::recovery::live(src)?,
        ("extract-cue", [src, spec, dst]) => {
            extract_cue(src, utf(spec)?, dst)?;
        }
        ("checksum", [src]) if call.has("--stored") => {
            let mut file = super::paths::open_input(src)?;
            let h = Header::read(&mut file)?;
            let start = file.stream_position()?;
            let (_, digest) = stored_info(&h, &mut file, start)?;
            println!("{}", hex_digest(&h, &digest));
        }
        ("checksum", [src]) => {
            let mut file = super::paths::open_input(src)?;
            let h = Header::read(&mut file)?;
            let offset = file.stream_position()?;
            let digest = if h.adaptive_dsd() {
                let footer = index::Footer::read(&h, &mut file, offset)?;
                tola_sdk::adaptive_dsd::decode_dsf(src.as_ref(), None, super::available(call.threads))?;
                footer.pcm
            } else if h.native {
                native::decode(&h, BufReader::new(file), io::sink(), call.threads, true)?.1
            } else {
                let footer = index::Footer::read(&h, &mut file, offset)?;
                file.seek(SeekFrom::Start(offset))?;
                let mut input = BufReader::new(file);
                groups::decode(&h, &mut input, io::sink(), super::available(call.threads))?;
                h.finish_reader(&mut input)?;
                footer.pcm
            };
            println!("{}", hex_digest(&h, &digest));
        }
        ("info", [src]) => {
            let mut file = super::paths::open_input(src)?;
            let h = Header::read(&mut file)?;
            let start = file.stream_position()?;
            let mut frames = h.frames;
            let mut checksum = None;
            match stored_info(&h, &mut file, start) {
                Ok((n, digest)) => {
                    frames = Some(n);
                    checksum = Some(digest);
                }
                Err(e) if h.profile == Profile::Live => {
                    eprintln!("Final capture footer unavailable: {e}")
                }
                Err(e) => return Err(e),
            }
            if let Some(bits) = h.dsd_samples() {
                println!(
                    "Native DSD | {} Hz | {} one-bit samples per channel",
                    u64::from(h.audio.rate) * 8,
                    bits
                );
            }
            println!(
                "TOLA v{} {:?} | {} Hz | {} channels | {}-bit {} ({} storage bits) | mask {:#x} | {} frames",
                Header::VERSION,
                h.profile,
                h.audio.rate,
                h.audio.channels,
                h.sample.valid_bits(h.audio.width),
                if h.sample == wave::Sample::Float {
                    "float"
                } else if h.sample == wave::Sample::Dsd {
                    "packed DSD"
                } else {
                    "integer"
                },
                u16::from(h.audio.width) * 8,
                h.mask,
                frames.map_or("unknown".into(), |n| n.to_string())
            );
            if let Some(name) = h.compression().display_name() {
                println!("Compression | {name}");
            }
            if let Some(n) = frames {
                let (n, rate) = match h.dsd_samples() {
                    Some(bits) => (bits, u64::from(h.audio.rate) * 8),
                    None => (n, u64::from(h.audio.rate)),
                };
                println!(
                    "Duration {}.{:09} s",
                    n / rate,
                    u128::from(n % rate) * 1_000_000_000 / u128::from(rate)
                );
            }
            if let Some(digest) = checksum {
                let alg = if h.native && !h.strong {
                    "CRC-32"
                } else {
                    "BLAKE3-128"
                };
                println!("Stored PCM checksum ({alg}) {}", hex_digest(&h, &digest));
            }
            for (id, b) in &h.tags.extras {
                match id {
                    b"STAT" if b.len() == 24 => println!(
                        "Packet extrema: {}..{} frames, {}..{} encoded bytes",
                        u32::from_le_bytes(b[..4].try_into()?),
                        u32::from_le_bytes(b[4..8].try_into()?),
                        u64::from_le_bytes(b[8..16].try_into()?),
                        u64::from_le_bytes(b[16..].try_into()?)
                    ),
                    b"PMD5" => println!(
                        "Stored FLAC PCM MD5: {}",
                        b.iter().map(|v| format!("{v:02x}")).collect::<String>()
                    ),
                    b"XMET" => println!("External metadata collection: {} bytes", h.collection().unwrap().1),
                    b"SEEK" => println!("User seek table: {} slots", b.len() / 24),
                    _ => {}
                }
            }
            for f in h.tags.fields {
                println!("{}", f.escape_debug());
            }
            let mut picture = 0;
            for (id, data) in h.tags.extras {
                if id == *b"PICT" {
                    let p = library::Picture::read(&data)?;
                    println!(
                        "Picture {picture} | type {} | {} | {} | {} bytes",
                        p.role,
                        p.mime.escape_debug(),
                        p.description.escape_debug(),
                        p.data.len()
                    );
                    picture += 1;
                    continue;
                }
                if id == *b"CUES" {
                    let cue = library::Cue::visit(&data, |track, index, frame| {
                        println!("Cue {track}.{index:02} | frame {frame}");
                    })?;
                    for (track, frame) in cue.tracks {
                        println!("Cue track {track} | frame {frame}");
                    }
                    println!("Cue lead-out | frame {}", cue.leadout);
                    continue;
                }
                println!(
                    "{}: {} bytes",
                    String::from_utf8_lossy(&id).escape_debug(),
                    data.len()
                );
            }
        }
        ("tag", [src]) if call.has("--in-place") => tag_in_place(src, call)?,
        ("tag", [src, dst]) if !call.has("--in-place") => {
            let mut source = super::paths::open_input(src)?;
            let (h, _) = edited_header(&mut source, call)?;
            exclusive(dst, |file| {
                h.write(&mut *file)?;
                io::copy(&mut source, file)?;
                Ok(())
            })?;
        }
        (op @ ("extract-picture" | "extract-picture-block"), [src, num, dst]) => {
            let h = Header::read(super::paths::open_input(src)?)?;
            let (_, body) = h
                .tags
                .extras
                .iter()
                .filter(|(id, _)| id == b"PICT")
                .nth(super::cli::number(num, "INDEX")?)
                .ok_or("picture index out of range")?;
            let bytes = if op == "extract-picture" {
                library::Picture::read(body)?.data
            } else {
                body
            };
            exclusive(dst, |f| Ok(f.write_all(bytes)?))?;
        }
        ("extract-cuesheet", [src, dst]) => {
            let h = Header::read(super::paths::open_input(src)?)?;
            let (_, body) = h
                .tags
                .extras
                .iter()
                .find(|(id, _)| id == b"CUES")
                .ok_or("cue sheet is absent")?;
            exclusive(dst, |f| Ok(f.write_all(body)?))?;
        }
        (op @ ("extract-cover" | "extract-id3"), [src, dst]) => {
            let id = if op == "extract-cover" {
                b"COVR"
            } else {
                b"ID3 "
            };
            let h = Header::read(super::paths::open_input(src)?)?;
            let (_, data) = h
                .tags
                .extras
                .iter()
                .find(|(k, _)| k == id)
                .ok_or("attachment is absent")?;
            exclusive(dst, |f| Ok(f.write_all(data)?))?;
        }
        ("tag", [_, _]) if call.has("--in-place") => return Err("--in-place takes one input path. Omit the output path or remove --in-place to write a new file.".into()),
        ("tag", [_]) => return Err("missing OUTPUT.tola. Supply a new output path or use --in-place for an edit that fits the existing header.".into()),
        _ => return Err(call.arguments_error("tola").into()),
    }
    Ok(())
}
