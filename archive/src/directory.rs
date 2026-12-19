//! Optional application-selected seek points, packet statistics and PCM identity.
use super::*;
use packet::{Layout, Window};
/// None reserves a seek placeholder. Requested frame numbers stay associated
/// with the packet that actually contains the frame.
pub fn index_file(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    requested: &[Option<u64>],
    md5: bool,
) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    if rec.is_adaptive_dsd() {
        return Err("Adaptive DSD has its own interleaved seek index. Use read-dsd.".into());
    }
    rec.file.lock_shared()?;
    if requested.len() > 65536 {
        return Err("too many requested seek points".into());
    }
    let mut points: Vec<_> = requested.iter().flatten().copied().collect();
    if points.iter().any(|&n| n >= rec.frames) {
        return Err("requested seek point outside recording".into());
    }
    points.sort_unstable();
    points.dedup();
    rec.decode_with_threads(io::sink(), None)?;
    if md5 {
        let digest = rec.pcm_md5()?;
        rec.header.tags.replace(*b"PMD5", digest.to_vec())?;
    }
    rec.file.seek(SeekFrom::Start(rec.start))?;
    let mut reader = Window::new(BufReader::new(&mut rec.file), 0);
    let layout = Layout::new(&rec.header);
    let mut seek = Vec::new();
    let (mut at, mut ordinal, mut i) = (0u64, 0u64, 0usize);
    let (mut smallest, mut largest, mut shortest, mut longest) = (u32::MAX, 0u32, u64::MAX, 0u64);
    while at < rec.frames {
        let packet = layout
            .packet(&mut reader, 0, false)?
            .ok_or("invalid indexed packet")?;
        let (first, n) = layout
            .frames(ordinal, &packet)
            .ok_or("invalid packet length")?;
        if first != at || packet.symbol != position::symbol(ordinal, layout.bits) {
            return Err("invalid indexed position".into());
        }
        let size = packet.size as u64;
        smallest = smallest.min(n);
        largest = largest.max(n);
        shortest = shortest.min(size);
        longest = longest.max(size);
        while i < points.len() && points[i] < at + u64::from(n) {
            seek.extend(points[i].to_le_bytes());
            seek.extend(at.to_le_bytes());
            seek.extend(reader.offset.to_le_bytes());
            i += 1;
        }
        reader.view(0, packet.size)?.ok_or("truncated packet")?;
        reader.consume(packet.size);
        ordinal += 1;
        at += u64::from(n);
    }
    if ordinal == 0 {
        smallest = 0;
        shortest = 0;
    }
    for _ in requested.iter().filter(|n| n.is_none()) {
        seek.extend([255; 24]);
    }
    let mut stats = smallest.to_le_bytes().to_vec();
    stats.extend(largest.to_le_bytes());
    stats.extend(shortest.to_le_bytes());
    stats.extend(longest.to_le_bytes());
    rec.header.tags.replace(*b"STAT", stats)?;
    rec.header.tags.replace(*b"SEEK", seek)?;
    operations::copy_with_header(&mut rec, dst.as_ref())
}

/// Emit the format, each verified packet boundary, and the distinction between
/// the native index/footer and external metadata for container muxers.
pub fn packet_layout(src: &Path, mut out: impl Write) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    if rec.is_adaptive_dsd() {
        return Err("Adaptive DSD has its own interleaved seek index. Use read-dsd.".into());
    }
    rec.file.lock_shared()?;
    rec.decode_with_threads(io::sink(), None)?;
    rec.verify_attachments()?;
    let h = &rec.header;
    let end = h.audio_end(rec.start, rec.file.metadata()?.len())?;
    writeln!(
        out,
        "TOLA1 {} {} {} {} {} {}",
        rec.start,
        rec.frames,
        h.audio.rate,
        h.audio.channels,
        h.sample.valid_bits(h.audio.width),
        end
    )?;
    rec.file.seek(SeekFrom::Start(rec.start))?;
    let mut w = Window::new(BufReader::new(&mut rec.file), rec.start);
    let layout = Layout::new(h);
    let (mut count, mut ordinal) = (0, 0);
    while count < rec.frames {
        let p = layout
            .packet(&mut w, 0, false)?
            .ok_or("invalid media packet")?;
        let (first, n) = layout
            .frames(ordinal, &p)
            .ok_or("invalid packet frame count")?;
        if count != first || p.symbol != position::symbol(ordinal, layout.bits) {
            return Err("invalid packet position".into());
        }
        w.view(0, p.size)?.ok_or("truncated media packet")?;
        writeln!(out, "{} {} {} {}", first, n, w.offset, p.size)?;
        w.consume(p.size);
        count += u64::from(n);
        ordinal += 1;
    }
    writeln!(out, "END {}", w.offset)?;
    Ok(())
}
