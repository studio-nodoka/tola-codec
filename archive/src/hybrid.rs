//! A conventional playable PCM base and a separately coded lossless correction.
use super::*;
fn header(f: Format, frames: u64, profile: Profile, mask: u32) -> Header {
    let sample = Sample::Integer(u16::from(f.width) * 8);
    Header {
        audio: f,
        frames: Some(frames),
        profile,
        mask,
        sample,
        adaptive_multichannel: Header::supports_adaptive_multichannel(f, sample),
        aligned: false,
        strong: false,
        native: f.channels <= 2
            && matches!(f.width, 2 | 3)
            && u32::try_from(frames).is_ok_and(|n| wave::writelen(f, n).is_ok()),
        tags: Metadata::default(),
    }
}
fn encode(h: &Header, src: &mut File, mut out: impl Write) -> AnyResult<()> {
    src.rewind()?;
    h.write(&mut out)?;
    if h.native {
        native::encode_file(h, src, 0, &mut out, available(None), false)?;
    } else {
        groups::encode(h, src, &mut out, available(None), false)?;
    }
    Ok(out.flush()?)
}
pub enum HybridQuality {
    Bits(u8),
    Kbps(u32),
}
fn residual_width(bits: u8, shaped: bool) -> u8 {
    (bits + if shaped { 2 } else { 0 }).div_ceil(8)
}
fn signed(word: &[u8]) -> i64 {
    let mut raw = [if word[word.len() - 1] & 0x80 != 0 {
        255
    } else {
        0
    }; 8];
    raw[..word.len()].copy_from_slice(word);
    i64::from_le_bytes(raw)
}
struct Planes {
    base: File,
    residual: File,
    base_hash: blake3::Hash,
    master_hash: blake3::Hash,
}
fn planes(master: &mut File, f: Format, frames: u64, bits: u8, shaped: bool) -> AnyResult<Planes> {
    master.rewind()?;
    let mut original = blake3::Hasher::new();
    let mut base_hash = blake3::Hasher::new();
    let mut base_pcm = tempfile::tempfile()?;
    let mut delta = tempfile::tempfile()?;
    let width = usize::from(residual_width(bits, shaped));
    let mut error = vec![0i64; usize::from(f.channels)];
    let mut channel = 0;
    let step = 1i64 << bits;
    let limit = 1i64 << (8 * f.width - 1);
    let mask = (1u32 << bits) - 1;
    let mut left = frames
        .checked_mul(u64::from(f.channels))
        .ok_or("sample count overflow")?;
    let mut samples = vec![0; 16384 * usize::from(f.width)];
    let mut low = Vec::new();
    while left > 0 {
        let n = left.min(16384) as usize;
        let part = &mut samples[..n * usize::from(f.width)];
        master.read_exact(part)?;
        original.update(part);
        low.clear();
        for word in part.chunks_exact_mut(usize::from(f.width)) {
            let v = signed(word);
            let (base, residual) = if shaped {
                let input = v - error[channel];
                let q = ((input + step / 2).div_euclid(step) * step).clamp(-limit, limit - step);
                error[channel] = (q - input).clamp(1 - step, step - 1);
                channel = (channel + 1) % error.len();
                (q, v - q)
            } else {
                (v & !i64::from(mask), v & i64::from(mask))
            };
            low.extend_from_slice(&residual.to_le_bytes()[..width]);
            word.copy_from_slice(&base.to_le_bytes()[..word.len()]);
        }
        base_hash.update(part);
        base_pcm.write_all(part)?;
        delta.write_all(&low)?;
        left -= n as u64;
    }
    Ok(Planes {
        base: base_pcm,
        residual: delta,
        base_hash: base_hash.finalize(),
        master_hash: original.finalize(),
    })
}
/// Split a verified master, optionally shaping the quantization error independently per channel.
pub fn split(
    src: impl AsRef<Path>,
    base: impl AsRef<Path>,
    correction: impl AsRef<Path>,
    quality: HybridQuality,
    shaped: bool,
) -> AnyResult<u8> {
    let mut rec = Recording::open(src)?;
    let f = rec.format();
    if rec.profile() == Profile::Live
        || rec.sample() != Sample::Integer(u16::from(f.width) * 8)
        || !(2..=4).contains(&f.width)
    {
        return Err("hybrid requires a fixed full-width 16/24/32-bit integer source".into());
    }
    let max_bits = 16.min(8 * f.width - 1);
    let (choices, budget) = match quality {
        HybridQuality::Bits(bits) if bits>0 && bits<=max_bits => (bits..=bits,None),
        HybridQuality::Kbps(kbps) if kbps>0 && rec.frames>0 => {
            let bytes = u128::from(kbps)*1000*u128::from(rec.frames)/(8*u128::from(f.rate));
            (1..=max_bits, Some(bytes))
        }
        _ => return Err("select 1–16 discarded bits below source precision, or a positive bitrate for a nonempty recording".into())
    };
    let mut base_header = header(f, rec.frames, rec.profile(), rec.channel_mask());
    for field in rec.comments() {
        base_header.tags.add_tag(field)?;
    }
    let mut master = tempfile::tempfile()?;
    rec.decode_to(&mut master)?;
    rec.header
        .tags
        .extras
        .retain(|(id, _)| !matches!(id, b"EHSH" | b"SEEK" | b"STAT" | b"XMET"));
    for bits in choices {
        let mut planes = planes(&mut master, f, rec.frames, bits, shaped)?;
        let trial = if let Some(limit) = budget {
            let mut encoded = tempfile::tempfile()?;
            encode(&base_header, &mut planes.base, BufWriter::new(&mut encoded))?;
            if u128::from(encoded.metadata()?.len()) > limit {
                continue;
            }
            encoded.rewind()?;
            Some(encoded)
        } else {
            None
        };
        let mut corr_header = header(
            Format {
                width: residual_width(bits, shaped),
                ..f
            },
            rec.frames,
            Profile::File,
            rec.channel_mask(),
        );
        let mut binding = vec![bits | if shaped { 0x80 } else { 0 }];
        binding.extend(planes.base_hash.as_bytes());
        binding.extend(planes.master_hash.as_bytes());
        rec.header.write(&mut binding)?;
        corr_header.tags.replace(*b"HRES", binding)?;
        fresh(base.as_ref(), |b| {
            if let Some(mut accepted) = trial {
                io::copy(&mut accepted, b)?;
            } else {
                encode(&base_header, &mut planes.base, BufWriter::new(&mut *b))?;
            }
            b.flush()?;
            fresh(correction.as_ref(), |c| {
                encode(&corr_header, &mut planes.residual, BufWriter::new(c))
            })
        })?;
        return Ok(bits);
    }
    Err("base cannot meet the requested bitrate within the supported precision range".into())
}
pub fn join(
    base: impl AsRef<Path>,
    correction: impl AsRef<Path>,
    dst: impl AsRef<Path>,
) -> AnyResult<()> {
    let mut base = Recording::open(base)?;
    let mut corr = Recording::open(correction)?;
    let b = unique(&corr.header.tags, b"HRES")?.ok_or("missing hybrid correction binding")?;
    if b.len() < 65 {
        return Err("truncated hybrid binding".into());
    }
    let shaped = b[0] & 0x80 != 0;
    let bits = b[0] & 0x7f;
    let base_id: [u8; 32] = b[1..33].try_into()?;
    let master_id: [u8; 32] = b[33..65].try_into()?;
    let mut hdata = &b[65..];
    let h = Header::read(&mut hdata)?;
    let f = h.audio;
    if !hdata.is_empty()
        || h.profile == Profile::Live
        || h.sample != Sample::Integer(u16::from(f.width) * 8)
        || !(2..=4).contains(&f.width)
        || bits == 0
        || bits > 16
        || bits >= 8 * f.width
        || h.frames != Some(base.frames)
        || base.frames != corr.frames
        || f != base.format()
        || base.sample() != h.sample
        || base.channel_mask() != h.mask
        || corr.format()
            != (Format {
                width: residual_width(bits, shaped),
                ..f
            })
        || corr.sample() != Sample::Integer(u16::from(residual_width(bits, shaped)) * 8)
    {
        return Err("hybrid pair formats disagree".into());
    }
    let mut pcm = tempfile::tempfile()?;
    let mut delta = tempfile::tempfile()?;
    base.decode_to(&mut pcm)?;
    corr.decode_to(&mut delta)?;
    pcm.rewind()?;
    delta.rewind()?;
    let mut master = tempfile::tempfile()?;
    let mut hash = blake3::Hasher::new();
    let mut before = blake3::Hasher::new();
    let mut left = base
        .frames
        .checked_mul(u64::from(f.channels))
        .ok_or("sample count overflow")?;
    let w = usize::from(f.width);
    let rw = usize::from(residual_width(bits, shaped));
    let mut samples = vec![0; 16384 * w];
    let mut low = vec![0; 16384 * rw];
    while left > 0 {
        let n = left.min(16384) as usize;
        let part = &mut samples[..n * w];
        pcm.read_exact(part)?;
        before.update(part);
        delta.read_exact(&mut low[..n * rw])?;
        for (word, residue) in part.chunks_exact_mut(w).zip(low.chunks_exact(rw)) {
            if shaped {
                let restored = signed(word) + signed(residue);
                word.copy_from_slice(&restored.to_le_bytes()[..w]);
            } else {
                for (i, v) in residue.iter().enumerate() {
                    word[i] |= v;
                }
            }
        }
        hash.update(part);
        master.write_all(part)?;
        left -= n as u64;
    }
    if *before.finalize().as_bytes() != base_id || *hash.finalize().as_bytes() != master_id {
        return Err("hybrid pair checksum mismatch".into());
    }
    let mut coded = tempfile::tempfile()?;
    encode(&h, &mut master, BufWriter::new(&mut coded))?;
    coded.rewind()?;
    let mut rec = Recording::from_file(coded)?;
    fresh(dst.as_ref(), |out| rec.write_source(out, None))
}
