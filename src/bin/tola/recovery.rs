//! A receiver needs the stream's format header once. Packet positions and PCM
//! checksums then suffice to join a fragment without a seek table or footer.
use super::{
    AnyResult, Header, Profile, exclusive, index,
    packet::{Layout, Window, live_footer_layout, valid_live_end},
    position,
};
use std::{
    ffi::OsStr,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
};

fn silence(out: &mut impl Write, h: &Header, first: u64, end: u64) -> AnyResult<()> {
    if first == end {
        return Ok(());
    }
    let mut bytes = (end - first)
        .checked_mul(h.audio.stride() as u64)
        .ok_or("gap length overflow")?;
    let fill = if h.audio.width == 1 { 128 } else { 0 };
    let buffer = [fill; 16384];
    while bytes > 0 {
        let n = bytes.min(buffer.len() as u64) as usize;
        out.write_all(&buffer[..n])?;
        bytes -= n as u64;
    }
    eprintln!("Concealed frames [{first}, {end})");
    Ok(())
}
fn stream(
    h: &Header,
    input: impl Read,
    offset: u64,
    from_start: bool,
    mut out: impl Write,
    max_frames: u64,
    timeline: Option<u64>,
    tail: Option<(u64, u64)>,
) -> AnyResult<(u64, bool)> {
    if timeline.is_some_and(|v| v > max_frames) {
        return Err("timeline exceeds WAV size limit".into());
    }
    let mut concealed = false;
    let layout = Layout::new(h);
    let mut w = Window::new(input, offset);
    let mut next = from_start.then_some(0u64);
    let mut after_gap = None;
    let mut last_end = None;
    let mut total = 0u64;
    while w.view(0, 1)?.is_some() {
        if let Some(i) = next {
            if h.frames
                .is_some_and(|n| layout.first(i).is_none_or(|v| v >= n))
            {
                break;
            }
            let term = if h.native { 2 } else { 4 };
            if h.profile == Profile::Live
                && w.view(0, term)?.is_some_and(|b| b.iter().all(|&v| v == 0))
            {
                // The audio terminator has no position checksum. A damaged packet
                // can mimic it, so let a later verified anchor restart recovery.
                // Live callers must also be able to finish on an open transport.
                if valid_live_end(h, &mut w, i, last_end.unwrap_or(0))? {
                    break;
                }
            }
        }
        let lock = next.is_some();
        // Following a known prefix, one lost packet gives an ordinal to try even
        // if the next packet is in the middle of a fragmented position word.
        // Only a position-bound PCM checksum can confirm the hypothesis.
        let candidate = |w: &mut Window<_>, i| -> AnyResult<_> {
            if let Some(p) = layout.packet(w, 0, false)?
                && p.symbol == position::symbol(i, layout.bits)
                && let Some((first, n)) = layout.frames(i, &p)
                && timeline.is_none_or(|limit| first + u64::from(n) <= limit)
                && last_end.is_none_or(|end| first >= end)
                && let Some(wire) = w.view(0, p.size)?
                && let Ok(pcm) = layout.pcm(wire, i, n)
            {
                return Ok(Some((i, p, first, n, pcm)));
            }
            Ok(None)
        };
        let mut verified = match next.or(after_gap) {
            Some(i) => candidate(&mut w, i)?,
            None => None,
        };
        if verified.is_none()
            && h.profile == Profile::Live
            && let (Some(expected), Some(tail)) = (next, tail)
            && tail
                .1
                .checked_sub(1)
                .and_then(|last| layout.first(last))
                .is_some_and(|first| first < max_frames)
            && let Some(i) = layout.isolated_live(&mut w, expected, tail)?
        {
            verified = candidate(&mut w, i)?;
        }
        if verified.is_none()
            && !lock
            && let Some(i) = layout.anchor(&mut w, after_gap.is_some(), tail)?
            && Some(i) != after_gap
        {
            verified = candidate(&mut w, i)?;
        }
        if let Some((i, p, first, n, pcm)) = verified {
            after_gap = None;
            if !lock || last_end != Some(first) {
                eprintln!("Recovered at byte {} frame {}", w.offset, first);
            }
            total = total
                .checked_add(u64::from(n))
                .filter(|&n| n <= max_frames)
                .ok_or("recovered WAV exceeds RIFF size limit")?;
            if timeline.is_some() && first > last_end.unwrap_or(0) {
                silence(&mut out, h, last_end.unwrap_or(0), first)?;
                concealed = true;
            }
            out.write_all(&pcm)?;
            if h.profile == Profile::Live {
                out.flush()?;
            }
            last_end = Some(first + u64::from(n));
            next = i.checked_add(1);
            w.consume(p.size);
        } else {
            if let Some(i) = next {
                after_gap = i.checked_add(1);
                eprintln!("Lost synchronization at byte {}", w.offset);
            }
            next = None;
            if !lock {
                w.consume(1);
            }
        }
    }
    if total == 0 && timeline != Some(0) {
        return Err("no verified position-bearing audio found".into());
    }
    if let Some(end) = timeline
        && end > last_end.unwrap_or(0)
    {
        silence(&mut out, h, last_end.unwrap_or(0), end)?;
        concealed = true;
    }
    out.flush()?;
    Ok((timeline.unwrap_or(total), concealed))
}

// Deleted audio bytes invalidate seek offsets but leave the footer and its CRC
// intact. Recovery needs only its verified duration and never seeks by those offsets.
fn live_duration(h: &Header, f: &mut std::fs::File, audio: u64) -> AnyResult<u64> {
    let extra = h.collection().map_or(0, |(_, extra)| extra);
    let end = f
        .metadata()?
        .len()
        .checked_sub(extra)
        .ok_or("truncated recording")?;
    f.seek(SeekFrom::Start(
        end.checked_sub(8).ok_or("missing live duration")?,
    ))?;
    let mut word = [0; 8];
    f.read_exact(&mut word)?;
    let frames = u64::from_le_bytes(word);
    let packets = if h.native {
        frames.div_ceil(6144)
    } else {
        frames
            .checked_sub(1)
            .map_or(0, |last| index::stripe_number(h, last) + 1)
    };
    let (_, crc_at) = live_footer_layout(h, packets, frames);
    let at = end
        .checked_sub(crc_at as u64 + 12)
        .filter(|&v| v >= audio)
        .ok_or("truncated live footer")?;
    f.seek(SeekFrom::Start(at))?;
    if !valid_live_end(h, &mut Window::new(f, at), packets, frames)? {
        return Err("invalid live footer".into());
    }
    Ok(frames)
}

pub fn recover(
    src: &OsStr,
    start: u64,
    dst: &OsStr,
    timeline: bool,
    explicit: Option<u64>,
) -> AnyResult<bool> {
    let mut f = super::paths::open_input(src)?;
    let h = Header::read(&mut f)?;
    let audio = f.stream_position()?;
    let declared = h.frames.or_else(|| live_duration(&h, &mut f, audio).ok());
    let eof = f
        .metadata()?
        .len()
        .checked_sub(h.collection().map_or(0, |(_, extra)| extra));
    let empty = h.wav(0)?;
    let max = (u64::from(u32::MAX) - empty.len() as u64) / h.audio.stride() as u64;
    let mut surviving = None;
    if declared.is_none()
        && h.profile == Profile::Live
        && let Some(end) = eof
    {
        let layout = Layout::new(&h);
        surviving = layout.footerless_end(&mut f, audio, end, max)?;
    }
    if declared.zip(explicit).is_some_and(|(a, b)| a != b)
        || surviving
            .zip(explicit)
            .is_some_and(|((n, _), limit)| n > limit)
    {
        return Err("duration disagrees with recording".into());
    }
    let frames = if timeline {
        Some(
            declared
                .or(explicit)
                .or(surviving.map(|(n, _)| n))
                .ok_or("live footer and final packet unavailable; supply --frames COUNT")?,
        )
    } else {
        None
    };
    if let Some((n, (end, _))) = surviving {
        eprintln!("Live footer unavailable; last verified packet ends at frame {n}");
        if eof.is_some_and(|eof| eof - end > if h.native { 2 } else { 4 }) {
            eprintln!("Discarded incomplete Live packet at byte {end}");
        }
    }
    let tail = declared
        .and_then(|n| {
            let packets = if h.native {
                n.div_ceil(if h.profile == Profile::Live {
                    6144
                } else {
                    131072
                })
            } else {
                n.checked_sub(1)
                    .map_or(0, |last| index::stripe_number(&h, last) + 1)
            };
            let footer = if h.native {
                super::native::footer_size(&h, n)
            } else {
                index::footer_size(packets, n)
            };
            Some((eof?.checked_sub(footer)?, packets))
        })
        .or(surviving.map(|(_, tail)| tail));
    let mut damaged = false;
    let start = start.max(audio);
    f.seek(SeekFrom::Start(start))?;
    exclusive(dst, |out| {
        let mut writer = BufWriter::new(&mut *out);
        writer.write_all(&empty)?;
        let bytes = surviving.map_or(u64::MAX, |(_, (end, _))| end.saturating_sub(start));
        let (n, filled) = stream(
            &h,
            f.take(bytes),
            start,
            start == audio,
            &mut writer,
            max,
            frames,
            tail,
        )?;
        damaged = filled;
        if n & 1 != 0 && h.audio.stride() & 1 != 0 {
            writer.write_all(&[0])?;
        }
        writer.flush()?;
        drop(writer);
        out.rewind()?;
        out.write_all(&h.wav(n)?)?;
        Ok(())
    })?;
    Ok(damaged)
}

pub fn live(format: &OsStr) -> AnyResult<()> {
    let h = Header::read(super::paths::open_input(format)?)?;
    if h.profile != Profile::Live {
        return Err("join-live requires a live format header".into());
    }
    let (input, output) = super::pipes()?;
    stream(&h, input, 0, false, output, u64::MAX, None, None)?;
    Ok(())
}
