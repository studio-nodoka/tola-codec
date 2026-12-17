//! Single-image audio cue sheets. Keep the original text and an interoperable CUES body.
use super::*;
struct Track {
    id: u8,
    indices: Vec<(u8, u64)>,
    isrc: [u8; 12],
    pre: bool,
}
fn offset(s: &str, rate: u32) -> AnyResult<u64> {
    if !s.contains(':') {
        return Ok(s.parse()?);
    }
    let mut parts = s.split(':');
    let mut part = || -> AnyResult<u64> { Ok(parts.next().ok_or("expected MM:SS:FF")?.parse()?) };
    let (m, s, f) = (part()?, part()?, part()?);
    if parts.next().is_some() || s >= 60 || f >= 75 {
        return Err("invalid cue time".into());
    }
    let ticks = m
        .checked_mul(4500)
        .and_then(|v| v.checked_add(s * 75 + f))
        .ok_or("cue time overflow")?;
    let n = u128::from(ticks) * u128::from(rate);
    if n % 75 != 0 {
        return Err("cue time falls between sample frames".into());
    }
    Ok((n / 75).try_into()?)
}
fn track_body(body: &mut Vec<u8>, offset: u64, id: u8, isrc: &[u8; 12], pre: bool, count: u8) {
    body.extend(offset.to_be_bytes());
    body.push(id);
    body.extend(isrc);
    body.push(if pre { 64 } else { 0 });
    body.extend([0; 13]);
    body.push(count)
}
fn filename(line: &str) -> AnyResult<&str> {
    let (_, rest) = line
        .trim()
        .split_once(char::is_whitespace)
        .ok_or("missing cue filename")?;
    let (name, kind) = rest
        .trim()
        .rsplit_once(char::is_whitespace)
        .ok_or("missing cue file type")?;
    if !["WAVE", "AIFF", "BINARY", "MP3", "FLAC"]
        .iter()
        .any(|s| kind.eq_ignore_ascii_case(s))
    {
        return Err("unknown cue file type".into());
    }
    let name = name.trim();
    let name = if let Some(s) = name.strip_prefix('"') {
        s.strip_suffix('"').ok_or("unterminated cue filename")?
    } else if name.bytes().any(|x| x.is_ascii_whitespace()) {
        return Err("quote cue filenames containing spaces".into());
    } else {
        name
    };
    if name.is_empty() || name.contains(['"', '\0']) {
        return Err("invalid cue filename".into());
    }
    Ok(name)
}
fn make(text: &str, rec: &Recording) -> AnyResult<Vec<u8>> {
    let mut tracks = Vec::<Track>::new();
    let mut catalog = None;
    let mut file = false;
    for original in text.trim_start_matches('\u{feff}').lines() {
        let line = original.trim();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_ascii_whitespace();
        let key = words.next().unwrap().to_ascii_uppercase();
        let fields = words.collect::<Vec<_>>();
        match (key.as_str(), fields.as_slice()) {
            ("REM" | "TITLE" | "PERFORMER" | "SONGWRITER" | "CDTEXTFILE", _) => {}
            ("FILE", rest) if !file && tracks.is_empty() && rest.len() >= 2 => {
                filename(line)?;
                file = true;
            }
            ("CATALOG", [s])
                if catalog.is_none() && s.len() == 13 && s.bytes().all(|b| b.is_ascii_digit()) =>
            {
                catalog = Some(*s)
            }
            ("TRACK", [num, kind]) if file && kind.eq_ignore_ascii_case("AUDIO") => {
                let id = num.parse::<u8>()?;
                if !(1..=99).contains(&id) || tracks.last().is_some_and(|t| t.id >= id) {
                    return Err("invalid cue track order".into());
                }
                tracks.push(Track {
                    id,
                    indices: Vec::new(),
                    isrc: [0; 12],
                    pre: false,
                })
            }
            ("INDEX", [idx, time]) => {
                let t = tracks.last_mut().ok_or("cue index precedes track")?;
                if t.indices.len() >= 100 {
                    return Err("too many cue indices".into());
                }
                t.indices
                    .push((idx.parse()?, offset(time, rec.format().rate)?));
            }
            ("ISRC", [s]) if s.len() == 12 && s.bytes().all(|b| b.is_ascii_alphanumeric()) => {
                let t = tracks.last_mut().ok_or("ISRC precedes track")?;
                t.isrc.copy_from_slice(s.as_bytes())
            }
            ("FLAGS", flags)
                if !flags.is_empty()
                    && flags.iter().all(|s| {
                        matches!(
                            s.to_ascii_uppercase().as_str(),
                            "PRE" | "DCP" | "4CH" | "SCMS"
                        )
                    }) =>
            {
                let t = tracks.last_mut().ok_or("flags precede track")?;
                t.pre = flags.iter().any(|s| s.eq_ignore_ascii_case("PRE"));
            }
            _ => {
                return Err(format!(
                    "unsupported or malformed single-image audio cue directive: {line}"
                )
                .into());
            }
        }
    }
    if tracks.is_empty() {
        return Err("empty cue sheet".into());
    }
    let cd = rec.format().rate == 44100
        && rec.format().channels == 2
        && rec.sample() == Sample::Integer(16)
        && rec.frames % 588 == 0
        && tracks
            .iter()
            .all(|t| t.indices.iter().all(|i| i.1 % 588 == 0));
    let mut body = vec![0; 396];
    if let Some(s) = catalog {
        body[..s.len()].copy_from_slice(s.as_bytes());
    }
    if cd {
        body[128..136].copy_from_slice(&88200u64.to_be_bytes());
        body[136] = 128;
    }
    body[395] = (tracks.len() + 1).try_into()?;
    for t in tracks {
        if !t.indices.iter().any(|i| i.0 == 1) {
            return Err("audio track lacks INDEX 01".into());
        }
        let base = t.indices[0].1;
        track_body(
            &mut body,
            base,
            t.id,
            &t.isrc,
            t.pre,
            t.indices.len().try_into()?,
        );
        for (id, frame) in t.indices {
            body.extend(
                frame
                    .checked_sub(base)
                    .ok_or("reversed cue index")?
                    .to_be_bytes(),
            );
            body.push(id);
            body.extend([0; 3]);
        }
    }
    track_body(
        &mut body,
        rec.frames,
        if cd { 170 } else { 255 },
        &[0; 12],
        false,
        0,
    );
    library::Cue::read(&body)?;
    Ok(body)
}
pub fn import_cue(
    src: impl AsRef<Path>,
    sheet: impl AsRef<Path>,
    dst: impl AsRef<Path>,
) -> AnyResult<()> {
    let mut r = Recording::open(src)?;
    r.file.lock_shared()?;
    let text = library::read_attachment(sheet.as_ref().as_os_str())?;
    let cue = make(std::str::from_utf8(&text)?, &r)?;
    let mut source = blake3::hash(&cue).as_bytes().to_vec();
    source.extend(text);
    r.header.tags.replace(*b"CUES", cue)?;
    r.header.tags.replace(*b"CTXT", source)?;
    operations::copy_with_header(&mut r, dst.as_ref())
}
impl Recording {
    /// INDEX 01 to the next INDEX 01, or to the lead-out for the final track.
    pub fn track_range(&self, track: u8) -> AnyResult<(u64, u64)> {
        let cue = unique(&self.header.tags, b"CUES")?.ok_or("no cue sheet")?;
        range_for(cue, self.frames, track)
    }
}
fn range_for(cue: &[u8], frames: u64, track: u8) -> AnyResult<(u64, u64)> {
    let mut first = None;
    let mut stop = None;
    let parsed = library::Cue::visit(cue, |id, index, frame| {
        if index == 1 {
            if id == track {
                first = Some(frame)
            } else if first.is_some() && stop.is_none() {
                stop = Some(frame)
            }
        }
    })?;
    let first = first.ok_or("cue track or INDEX 01 absent")?;
    if parsed.leadout > frames {
        return Err("cue exceeds recording".into());
    }
    Ok((first, stop.unwrap_or(parsed.leadout) - first))
}
pub fn export_cue(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> AnyResult<()> {
    let r = Recording::open(&src)?;
    let cue = unique(&r.header.tags, b"CUES")?.ok_or("no cue sheet")?;
    library::Cue::read(cue)?;
    fresh(dst.as_ref(), |out| {
        if let Some(source) = unique(&r.header.tags, b"CTXT")?
            && source.starts_with(blake3::hash(cue).as_bytes())
        {
            return Ok(out.write_all(&source[32..])?);
        }
        let name = src
            .as_ref()
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("expected a UTF-8 image filename")?;
        if name.contains(['\r', '\n', '"']) {
            return Err("image filename cannot be quoted in CUE text".into());
        }
        let catalog = std::str::from_utf8(&cue[..128])?.trim_end_matches('\0');
        if !catalog.is_empty() {
            writeln!(out, "CATALOG {catalog}")?;
        }
        writeln!(out, "FILE \"{name}\" WAVE")?;
        let mut data = &cue[396..];
        for _ in 1..cue[395] {
            let (t, rest) = data.split_at(36);
            data = rest;
            if t[21] & 128 != 0 {
                return Err("text export requires audio tracks".into());
            }
            writeln!(out, "  TRACK {:02} AUDIO", t[8])?;
            if t[21] & 64 != 0 {
                writeln!(out, "    FLAGS PRE")?;
            }
            let isrc = std::str::from_utf8(&t[9..21])?.trim_end_matches('\0');
            if !isrc.is_empty() {
                writeln!(out, "    ISRC {isrc}")?;
            }
            let base = u64::from_be_bytes(t[..8].try_into()?);
            for _ in 0..t[35] {
                let (i, rest) = data.split_at(12);
                data = rest;
                let frame = base + u64::from_be_bytes(i[..8].try_into()?);
                let scaled = u128::from(frame) * 75;
                let rate = u128::from(r.format().rate);
                if scaled % rate == 0 {
                    let n = scaled / rate;
                    writeln!(
                        out,
                        "    INDEX {:02} {:02}:{:02}:{:02}",
                        i[8],
                        n / 4500,
                        (n / 75) % 60,
                        n % 75
                    )?;
                } else {
                    writeln!(out, "    INDEX {:02} {frame}", i[8])?;
                }
            }
        }
        Ok(())
    })
}

/// Play one track from a local single- or multi-image UTF-8 CUE. Synthetic
/// gaps belong to the selected track and are emitted around its recorded audio.
pub fn read_cue_track(sheet: impl AsRef<Path>, track: u8, mut out: impl Write) -> AnyResult<()> {
    let bytes = library::read_attachment(sheet.as_ref().as_os_str())?;
    let text = std::str::from_utf8(&bytes)?.trim_start_matches('\u{feff}');
    let mut files = Vec::<(&str, String)>::new();
    let mut current = None;
    let mut selected = None;
    let mut previous = 0;
    let mut pre = None;
    let mut post = None;
    for line in text.lines() {
        let mut fields = line.split_ascii_whitespace();
        let Some(key) = fields.next() else { continue };
        if key.eq_ignore_ascii_case("FILE") {
            files.push((filename(line)?, String::new()));
            current = None;
        }
        if key.eq_ignore_ascii_case("TRACK") {
            let n = fields.next().ok_or("missing track number")?.parse::<u8>()?;
            if files.is_empty() || n <= previous || n > 99 {
                return Err("invalid cue track order".into());
            }
            previous = n;
            current = Some(n);
            if n == track {
                selected = Some(files.len() - 1);
            }
        }
        if key.eq_ignore_ascii_case("PREGAP") || key.eq_ignore_ascii_case("POSTGAP") {
            let value = fields.next().ok_or("missing cue gap length")?;
            if fields.next().is_some() || current.is_none() {
                return Err("invalid CUE gap".into());
            }
            if current == Some(track) {
                let slot = if key.eq_ignore_ascii_case("PREGAP") {
                    &mut pre
                } else {
                    &mut post
                };
                if slot.replace(value).is_some() {
                    return Err("duplicate cue gap".into());
                }
            }
        } else if let Some((_, body)) = files.last_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    let (name, text) = files
        .get(selected.ok_or("cue track absent")?)
        .ok_or("missing CUE file")?;
    let path = sheet.as_ref().parent().unwrap_or(Path::new(".")).join(name);
    let mut rec = Recording::open(path)?;
    if rec.sample() == Sample::Dsd {
        return Err("CUE PCM playback requires a PCM image".into());
    }
    let cue = make(text, &rec)?;
    let (start, count) = range_for(&cue, rec.frames, track)?;
    let fmt = rec.format();
    let silence = |s: Option<&str>, out: &mut dyn Write| -> AnyResult<()> {
        if let Some(time) = s {
            let mut bytes = offset(time, fmt.rate)?
                .checked_mul(fmt.stride() as u64)
                .ok_or("cue gap length overflow")?;
            let buf = [if fmt.width == 1 { 128 } else { 0 }; 8192];
            while bytes > 0 {
                let n = bytes.min(buf.len() as u64) as usize;
                out.write_all(&buf[..n])?;
                bytes -= n as u64;
            }
        }
        Ok(())
    };
    silence(pre, &mut out)?;
    rec.read_range(start, count, &mut out)?;
    silence(post, &mut out)
}
