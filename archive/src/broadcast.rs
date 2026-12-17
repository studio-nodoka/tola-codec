//! Self-describing live transport. Each envelope carries exactly one native TOLA packet.
use super::*;
use packet::{Layout, Window};
const SYNC: &[u8; 8] = b"TOLAcst1";
const MAX_PACKET: usize = 2 * 1024 * 1024;
fn send(
    out: &mut impl Write,
    header: &[u8],
    ordinal: u64,
    frames: u32,
    data: &[u8],
) -> AnyResult<()> {
    let mut prefix = Vec::with_capacity(17);
    prefix.push(header.len().try_into()?);
    prefix.extend((data.len() as u32).to_le_bytes());
    prefix.extend(ordinal.to_le_bytes());
    prefix.extend(frames.to_le_bytes());
    let mut crc = crc32fast::Hasher::new();
    crc.update(&prefix);
    crc.update(header);
    crc.update(data);
    out.write_all(SYNC)?;
    out.write_all(&prefix)?;
    out.write_all(header)?;
    out.write_all(data)?;
    out.write_all(&crc.finalize().to_le_bytes())?;
    out.flush()?;
    Ok(())
}
fn check_device(h: &Header) -> AnyResult<()> {
    if !h.native
        || h.profile != Profile::Live
        || h.audio.channels > 2
        || h.audio.width != 2
        || !(8000..=96000).contains(&h.audio.rate)
    {
        return Err("device transport requires mono/stereo 16-bit PCM at 8–96 kHz".into());
    }
    Ok(())
}
pub fn broadcast(mut input: impl Read, mut out: impl Write, device: bool) -> AnyResult<()> {
    let mut h = Header::read(&mut input)?;
    if h.profile != Profile::Live {
        return Err("broadcast requires a live TOLA stream".into());
    }
    if device {
        check_device(&h)?;
    }
    h.tags = Metadata::default();
    let mut head = Vec::new();
    h.write(&mut head)?;
    let mut w = Window::new(input, 0);
    let layout = Layout::new(&h);
    let (mut ordinal, mut first) = (0u64, 0u64);
    let term = if h.native { 2 } else { 4 };
    loop {
        if w.view(0, term)?.is_some_and(|b| b.iter().all(|v| *v == 0)) {
            if !packet::valid_live_end(&h, &mut w, ordinal, first)? {
                return Err("invalid input footer".into());
            }
            return send(&mut out, &head, ordinal, 0, &[]);
        }
        let p = layout
            .packet(&mut w, 0, false)?
            .ok_or("invalid broadcast source packet")?;
        let (at, n) = layout.frames(ordinal, &p).ok_or("invalid packet cadence")?;
        if at != first || p.symbol != position::symbol(ordinal, layout.bits) || p.size > MAX_PACKET
        {
            return Err("broadcast packet exceeds cadence or transport bound".into());
        }
        let bytes = w.view(0, p.size)?.ok_or("truncated source packet")?;
        send(&mut out, &head, ordinal, n, bytes)?;
        w.consume(p.size);
        ordinal = ordinal.checked_add(1).ok_or("ordinal overflow")?;
        first += u64::from(n);
    }
}
/// Find the first whole envelope after an arbitrary byte cut. Once joined,
/// any gap, sender format change or corruption is returned to the caller.
pub fn join_broadcast(
    input: impl Read,
    mut out: impl Write,
    mut on_format: impl FnMut(LiveFormat) -> io::Result<()>,
    device: bool,
) -> AnyResult<()> {
    let mut w = Window::new(input, 0);
    let mut previous = None;
    let mut known: Option<Vec<u8>> = None;
    loop {
        let Some(prefix) = w.view(0, 25)? else {
            return Err("broadcast ended without a verified end marker".into());
        };
        if &prefix[..8] != SYNC {
            if previous.is_some() {
                return Err("broadcast lost synchronization".into());
            }
            w.consume(1);
            continue;
        }
        let hs = usize::from(prefix[8]);
        let size = u32::from_le_bytes(prefix[9..13].try_into()?) as usize;
        let ordinal = u64::from_le_bytes(prefix[13..21].try_into()?);
        let n = u32::from_le_bytes(prefix[21..25].try_into()?);
        if !matches!(hs, 32 | 36)
            || device && (hs != 32 || size > 6144 * 4 + 10)
            || size > MAX_PACKET
            || (size == 0) != (n == 0)
        {
            if previous.is_some() {
                return Err("invalid broadcast envelope".into());
            }
            w.consume(1);
            continue;
        }
        let total = 25 + hs + size + 4;
        let valid = (|| -> AnyResult<_> {
            let b = w.view(0, total)?.ok_or("truncated broadcast packet")?;
            if crc32fast::hash(&b[8..total - 4]) != u32::from_le_bytes(b[total - 4..].try_into()?) {
                return Err("broadcast CRC mismatch".into());
            }
            let header = &b[25..25 + hs];
            let mut hdr = header;
            let h = Header::read(&mut hdr)?;
            if h.profile != Profile::Live
                || !hdr.is_empty()
                || known.as_ref().is_some_and(|old| old != header)
            {
                return Err("invalid or changed broadcast format".into());
            }
            if previous.is_some_and(|i: u64| i.checked_add(1) != Some(ordinal)) {
                return Err("broadcast packet discontinuity".into());
            }
            if device {
                check_device(&h)?;
            }
            let pcm = if n != 0 {
                let wire = &b[25 + hs..total - 4];
                let layout = Layout::new(&h);
                let mut packet = Window::new(wire, 0);
                let p = layout
                    .packet(&mut packet, 0, false)?
                    .ok_or("invalid encapsulated packet")?;
                if p.size != size
                    || p.symbol != position::symbol(ordinal, layout.bits)
                    || layout
                        .frames(ordinal, &p)
                        .is_none_or(|(_, frames)| frames != n)
                {
                    return Err("broadcast packet position mismatch".into());
                }
                layout.pcm(wire, ordinal, n)?
            } else {
                Vec::new()
            };
            Ok((
                header.to_vec(),
                LiveFormat {
                    audio: h.audio,
                    sample: h.sample,
                    mask: h.mask,
                },
                pcm,
            ))
        })();
        let (header, format, pcm) = match valid {
            Ok(v) => v,
            Err(_) if previous.is_none() => {
                w.consume(1);
                continue;
            }
            Err(e) => return Err(e),
        };
        if known.is_none() {
            on_format(format)?;
            known = Some(header);
        }
        if n == 0 {
            return Ok(());
        }
        out.write_all(&pcm)?;
        out.flush()?;
        w.consume(total);
        previous = Some(ordinal);
    }
}
