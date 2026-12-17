//! Seekable production formats. Audio is normalized separately from its original wrapper.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Packing {
    Direct,
    Swap,
    SignedByte,
    Dsf { low_bit_first: bool },
}
pub(crate) struct Source {
    pub format: Format,
    pub sample: Sample,
    pub mask: u32,
    pub frames: u64,
    pub dsd_samples: Option<u64>,
    pub offset: u64,
    pub bytes: u64,
    packing: Packing,
}
fn at<const N: usize>(f: &mut File, pos: u64) -> AnyResult<[u8; N]> {
    f.seek(SeekFrom::Start(pos))?;
    let mut b = [0; N];
    f.read_exact(&mut b)?;
    Ok(b)
}
fn end(at: u64, size: u64, limit: u64) -> AnyResult<u64> {
    at.checked_add(size)
        .filter(|n| *n <= limit)
        .ok_or_else(|| "chunk exceeds source bounds".into())
}
fn once<T>(slot: &mut Option<T>, value: T) -> AnyResult<()> {
    if slot.replace(value).is_some() {
        return Err("duplicate audio description or data chunk".into());
    }
    Ok(())
}
fn u16be(b: &[u8]) -> u16 {
    u16::from_be_bytes(b[..2].try_into().unwrap())
}
fn u32be(b: &[u8]) -> u32 {
    u32::from_be_bytes(b[..4].try_into().unwrap())
}
fn u64be(b: &[u8]) -> u64 {
    u64::from_be_bytes(b[..8].try_into().unwrap())
}
fn u32le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn u64le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn audio(ch: u16, width: u16, rate: u32) -> AnyResult<Format> {
    if !(1..=256).contains(&ch) || rate == 0 || width == 0 {
        return Err("invalid source audio format".into());
    }
    Ok(Format {
        channels: ch,
        width: width.try_into()?,
        rate,
    })
}
fn pcm(f: Format, s: Sample, mask: u32, be: bool, offset: u64, bytes: u64) -> AnyResult<Source> {
    s.validate(f.width)?;
    if bytes % f.stride() as u64 != 0 {
        return Err("partial source sample frame".into());
    }
    let packing = if f.width == 1 {
        Packing::SignedByte
    } else if be {
        Packing::Swap
    } else {
        Packing::Direct
    };
    Ok(Source {
        format: f,
        sample: s,
        mask,
        frames: bytes / f.stride() as u64,
        offset,
        bytes,
        packing,
        dsd_samples: None,
    })
}
pub fn scan(f: &mut File) -> AnyResult<Option<Source>> {
    let length = f.metadata()?.len();
    let magic = at::<4>(f, 0)?;
    let src = match &magic {
        b"FORM" => aiff(f, length)?,
        b"caff" => caf(f, length)?,
        b".snd" => sun_audio(f, length)?,
        b"riff" => wave64(f, length)?,
        b"DSD " => dsf(f, length)?,
        b"FRM8" => dff(f, length)?,
        _ => return Ok(None),
    };
    Ok(Some(src))
}
fn sun_audio(f: &mut File, len: u64) -> AnyResult<Source> {
    let h = at::<24>(f, 0)?;
    let offset = u64::from(u32be(&h[4..]));
    if offset < 24 || offset > len {
        return Err("invalid AU audio offset".into());
    }
    let declared = u32be(&h[8..]);
    let bytes = if declared == u32::MAX {
        len - offset
    } else {
        u64::from(declared)
    };
    end(offset, bytes, len)?;
    let kind = u32be(&h[12..]);
    let (width, sample) = match kind {
        2..=5 => ((kind - 1) as u16, Sample::Integer(((kind - 1) * 8) as u16)),
        6 => (4, Sample::Float),
        7 => (8, Sample::Float),
        _ => return Err("AU requires linear integer or floating-point audio".into()),
    };
    let fmt = audio(u32be(&h[20..]).try_into()?, width, u32be(&h[16..]))?;
    pcm(fmt, sample, 0, true, offset, bytes)
}
fn aiff(f: &mut File, len: u64) -> AnyResult<Source> {
    let h = at::<12>(f, 0)?;
    let aifc = &h[8..] == b"AIFC";
    if !aifc && &h[8..] != b"AIFF" || u64::from(u32be(&h[4..])) + 8 != len {
        return Err("invalid AIFF form".into());
    }
    let (mut format, mut data) = (None, None);
    let mut pos = 12;
    while pos < len {
        let h = at::<8>(f, pos)?;
        let n = u64::from(u32be(&h[4..]));
        let start = end(pos, 8, len)?;
        pos = end(start, n + (n & 1), len)?;
        match &h[..4] {
            b"COMM" => {
                let needed = if aifc { 22 } else { 18 };
                if n < needed {
                    return Err("short AIFF COMM".into());
                }
                let b = riff::read_part(f, start, needed)?;
                let bits = u16be(&b[6..]);
                let exp = u16be(&b[8..]);
                let mant = u64be(&b[10..]);
                if !(16383..=16414).contains(&exp) || mant >> 63 != 1 {
                    return Err("unsupported AIFF sample rate".into());
                }
                let shift = 63 - (exp - 16383);
                if mant.trailing_zeros() < u32::from(shift) {
                    return Err("fractional sample rate".into());
                }
                let fmt = audio(u16be(&b), bits.div_ceil(8), (mant >> shift).try_into()?)?;
                let kind = if aifc { &b[18..22] } else { b"NONE" };
                let (sample, be) = match kind {
                    b"NONE" | b"twos" => (Sample::Integer(bits), true),
                    b"sowt" => (Sample::Integer(bits), false),
                    b"fl32" | b"FL32" if bits == 32 => (Sample::Float, true),
                    b"fl64" | b"FL64" if bits == 64 => (Sample::Float, true),
                    _ => return Err("unsupported AIFF-C sample encoding".into()),
                };
                once(&mut format, (fmt, sample, be, u32be(&b[2..])))?;
            }
            b"SSND" => {
                if n < 8 {
                    return Err("short AIFF sound chunk".into());
                }
                let off = 8 + u64::from(u32be(&at::<4>(f, start)?));
                if off > n {
                    return Err("invalid AIFF sound offset".into());
                }
                once(&mut data, (start + off, n - off))?;
            }
            _ => {}
        }
    }
    let (fmt, s, be, frames) = format.ok_or("missing AIFF format")?;
    let (off, size) = data.ok_or("missing AIFF sound")?;
    let bytes = u64::from(frames) * fmt.stride() as u64;
    if bytes > size {
        return Err("truncated AIFF samples".into());
    }
    pcm(fmt, s, 0, be, off, bytes)
}
fn caf(f: &mut File, len: u64) -> AnyResult<Source> {
    if &at::<8>(f, 0)?[4..] != [0, 1, 0, 0] {
        return Err("unsupported CAF version".into());
    }
    let (mut format, mut data, mut mask) = (None, None, 0);
    let mut pos = 8;
    while pos < len {
        let h = at::<12>(f, pos)?;
        let start = end(pos, 12, len)?;
        let size = u64be(&h[4..]);
        let n = if size == u64::MAX && &h[..4] == b"data" {
            len - start
        } else {
            size
        };
        pos = end(start, n, len)?;
        match &h[..4] {
            b"desc" => {
                if n != 32 {
                    return Err("invalid CAF description".into());
                }
                let b = at::<32>(f, start)?;
                let rate = f64::from_bits(u64be(&b));
                let flags = u32be(&b[12..]);
                let stride = u32be(&b[16..]);
                let ch = u32be(&b[24..]);
                let bits = u32be(&b[28..]).try_into()?;
                if &b[8..12] != b"lpcm"
                    || flags & !3 != 0
                    || u32be(&b[20..]) != 1
                    || ch == 0
                    || stride % ch != 0
                    || !(1.0..=f64::from(u32::MAX)).contains(&rate)
                    || rate.fract() != 0.0
                {
                    return Err("unsupported CAF sample description".into());
                }
                let fmt = audio(ch.try_into()?, (stride / ch).try_into()?, rate as u32)?;
                let s = if flags & 1 != 0 {
                    if bits != u16::from(fmt.width) * 8 {
                        return Err("invalid CAF float width".into());
                    }
                    Sample::Float
                } else {
                    Sample::Integer(bits)
                };
                once(&mut format, (fmt, s, flags & 2 == 0))?;
            }
            b"chan" if n >= 12 => {
                let b = at::<12>(f, start)?;
                if u32be(&b) == 0x10000 {
                    mask = u32be(&b[4..]);
                }
            }
            b"data" => {
                if n < 4 {
                    return Err("short CAF data chunk".into());
                }
                once(&mut data, (start + 4, n - 4))?;
            }
            _ => {}
        }
    }
    let (fmt, s, be) = format.ok_or("missing CAF description")?;
    let (off, n) = data.ok_or("missing CAF data")?;
    pcm(fmt, s, mask, be, off, n)
}
fn wave64(f: &mut File, len: u64) -> AnyResult<Source> {
    const TAIL: [u8; 12] = [
        0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a,
    ];
    let h = at::<40>(f, 0)?;
    if h[4..16]
        != [
            0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 4, 0xc1, 0, 0,
        ]
        || u64le(&h[16..]) != len
        || &h[24..28] != b"wave"
        || h[28..] != TAIL
    {
        return Err("invalid Wave64 form".into());
    }
    let (mut format, mut data) = (None, None);
    let mut pos = 40;
    while pos < len {
        let h = at::<24>(f, pos)?;
        let size = u64le(&h[16..]);
        let n = size.checked_sub(24).ok_or("invalid Wave64 chunk")?;
        let start = end(pos, 24, len)?;
        let stop = end(start, n, len)?;
        pos = if stop == len {
            len
        } else {
            end(stop, (8 - size % 8) % 8, len)?
        };
        if h[4..16] != TAIL {
            continue;
        }
        match &h[..4] {
            b"fmt " => once(
                &mut format,
                wave::describe(&riff::read_part(f, start, n.min(40))?)?,
            )?,
            b"data" => once(&mut data, (start, n))?,
            _ => {}
        }
    }
    let (fmt, mask, s) = format.ok_or("missing Wave64 format")?;
    let (off, n) = data.ok_or("missing Wave64 data")?;
    let mut source = pcm(fmt, s, mask, false, off, n)?;
    source.packing = Packing::Direct;
    Ok(source)
}
fn dsf(f: &mut File, len: u64) -> AnyResult<Source> {
    let h = at::<92>(f, 0)?;
    let field = |n| u32le(&h[n..]);
    let samples = u64le(&h[64..]);
    let ch = field(52);
    let rate = field(56);
    let bytes = u64le(&h[84..]).checked_sub(12).ok_or("invalid DSF data")?;
    let tag = u64le(&h[20..]);
    let stop = end(92, bytes, len)?;
    if u64le(&h[4..]) != 28
        || u64le(&h[12..]) != len
        || (tag != 0 && (tag < stop || tag >= len))
        || &h[28..32] != b"fmt "
        || u64le(&h[32..]) != 52
        || field(40) != 1
        || field(44) != 0
        || field(72) != 4096
        || &h[80..84] != b"data"
        || !matches!(field(60), 1 | 8)
        || rate % 8 != 0
    {
        return Err("unsupported DSF description".into());
    }
    let frames = samples.div_ceil(8);
    let format = audio(ch.try_into()?, 1, rate / 8)?;
    if frames.div_ceil(4096).checked_mul(4096 * u64::from(ch)) != Some(bytes) {
        return Err("DSF sample count disagrees with payload".into());
    }
    Ok(Source {
        format,
        sample: Sample::Dsd,
        mask: 0,
        frames,
        dsd_samples: Some(samples),
        offset: 92,
        bytes,
        packing: Packing::Dsf {
            low_bit_first: field(60) == 1,
        },
    })
}
fn dff(f: &mut File, len: u64) -> AnyResult<Source> {
    let h = at::<16>(f, 0)?;
    if u64be(&h[4..]).checked_add(12) != Some(len) || &h[12..] != b"DSD " {
        return Err("invalid DSDIFF form".into());
    }
    let (mut rate, mut channels, mut data, mut codec) = (None, None, None, None);
    let mut pos = 16;
    while pos < len {
        let h = at::<12>(f, pos)?;
        let n = u64be(&h[4..]);
        let start = end(pos, 12, len)?;
        let stop = end(start, n, len)?;
        pos = end(stop, n & 1, len)?;
        match &h[..4] {
            b"PROP" if n >= 4 && at::<4>(f, start)? == *b"SND " => {
                let mut atp = start + 4;
                while atp < stop {
                    let q = at::<12>(f, atp)?;
                    let size = u64be(&q[4..]);
                    let b = end(atp, 12, stop)?;
                    let e = end(b, size, stop)?;
                    atp = end(e, size & 1, stop)?;
                    match &q[..4] {
                        b"FS  " if size == 4 => once(&mut rate, u32be(&at::<4>(f, b)?))?,
                        b"CHNL" if size >= 2 => {
                            let ch = u16be(&at::<2>(f, b)?);
                            if size != 2 + 4 * u64::from(ch) {
                                return Err("invalid DSDIFF channel list".into());
                            }
                            once(&mut channels, ch)?;
                        }
                        b"CMPR" if size >= 5 => once(&mut codec, at::<4>(f, b)?)?,
                        _ => {}
                    }
                }
            }
            b"DSD " => once(&mut data, (start, n))?,
            b"DST " => return Err("DST compressed DSDIFF is unsupported".into()),
            _ => {}
        }
    }
    let rate = rate.ok_or("missing DSDIFF rate")?;
    if codec != Some(*b"DSD ") || rate % 8 != 0 {
        return Err("unsupported DSDIFF encoding".into());
    }
    let f = audio(channels.ok_or("missing DSDIFF channels")?, 1, rate / 8)?;
    let (offset, bytes) = data.ok_or("missing DSDIFF audio")?;
    let mut s = pcm(f, Sample::Dsd, 0, false, offset, bytes)?;
    s.packing = Packing::Direct;
    s.dsd_samples = Some(s.frames.checked_mul(8).ok_or("DSD sample overflow")?);
    Ok(s)
}

impl Source {
    // DSF stores 4096 bytes per channel before advancing to the next channel.
    // Retain unused bytes in the last physical block in the source wrapper.
    fn transfer(
        &self,
        mut src: impl Read,
        mut dst: impl Write,
        restore: bool,
        padding: &mut Vec<u8>,
    ) -> AnyResult<()> {
        let ch = usize::from(self.format.channels);
        if let Packing::Dsf { low_bit_first } = self.packing {
            let mut planar = vec![0; 4096 * ch];
            let mut packed = vec![0; 4096 * ch];
            let mut left = self.frames;
            while left > 0 {
                let n = left.min(4096) as usize;
                let valid = &mut packed[..n * ch];
                if restore {
                    src.read_exact(valid)?;
                } else {
                    src.read_exact(&mut planar)?;
                }
                for (lane, plane) in planar.chunks_exact_mut(4096).enumerate() {
                    for i in 0..n {
                        let (from, to) = if restore {
                            (&valid[i * ch + lane], &mut plane[i])
                        } else {
                            (&plane[i], &mut valid[i * ch + lane])
                        };
                        *to = if low_bit_first {
                            from.reverse_bits()
                        } else {
                            *from
                        };
                    }
                    if n < 4096 {
                        let pad = 4096 - n;
                        if restore {
                            plane[n..].copy_from_slice(
                                padding
                                    .get(lane * pad..(lane + 1) * pad)
                                    .ok_or("missing DSF padding")?,
                            );
                        } else {
                            padding.extend_from_slice(&plane[n..]);
                        }
                    }
                }
                dst.write_all(if restore { &planar } else { valid })?;
                left -= n as u64;
            }
        } else {
            let w = usize::from(self.format.width);
            let mut tmp = vec![0; (65536 / w) * w];
            let mut left = self.bytes;
            while left > 0 {
                let n = left.min(tmp.len() as u64) as usize;
                let buf = &mut tmp[..n];
                src.read_exact(buf)?;
                match self.packing {
                    Packing::Swap => buf.chunks_exact_mut(w).for_each(|b| b.reverse()),
                    Packing::SignedByte => buf.iter_mut().for_each(|b| *b ^= 128),
                    _ => {}
                }
                dst.write_all(buf)?;
                left -= n as u64;
            }
        }
        dst.flush()?;
        Ok(())
    }
    pub fn prepare(&self, input: &mut File, work: &Path) -> AnyResult<(File, Vec<u8>)> {
        let total = input.metadata()?.len();
        let suffix = total - self.offset - self.bytes;
        let surplus = self.bytes - self.frames * self.format.stride() as u64;
        if self.offset + suffix + surplus + 20 > metadata::LIMIT as u64 {
            return Err("source wrapper exceeds TOLA capacity".into());
        }
        let head = riff::read_part(input, 0, self.offset)?;
        let tail = riff::read_part(input, self.offset + self.bytes, suffix)?;
        input.seek(SeekFrom::Start(self.offset))?;
        let mut raw = tempfile::tempfile_in(work)?;
        let mut pad = Vec::new();
        self.transfer(input, BufWriter::new(&mut raw), false, &mut pad)?;
        raw.rewind()?;
        let mut wrap = self.offset.to_le_bytes().to_vec();
        wrap.extend(self.bytes.to_le_bytes());
        wrap.extend((pad.len() as u32).to_le_bytes());
        wrap.extend(head);
        wrap.extend(tail);
        wrap.extend(pad);
        Ok((raw, wrap))
    }
}
pub fn restore(rec: &mut Recording, output: &mut File, threads: Option<usize>, work: &Path) -> AnyResult<()> {
    let mut raw = tempfile::tempfile_in(work)?;
    {
        let mut writer = BufWriter::new(&mut raw);
        rec.decode_with_threads(&mut writer, threads)?;
        writer.flush()?;
    }
    raw.rewind()?;
    let body = unique(&rec.header.tags, b"FSRC")?.ok_or("missing foreign wrapper")?;
    if body.len() < 20 {
        return Err("short source wrapper".into());
    }
    let offset = u64le(body);
    let physical = u64le(&body[8..]);
    let pad = u32le(&body[16..]) as usize;
    let (head, rest) = body[20..]
        .split_at_checked(offset.try_into()?)
        .ok_or("invalid wrapper prefix")?;
    let (tail, padding) = rest.split_at(
        rest.len()
            .checked_sub(pad)
            .ok_or("invalid wrapper padding")?,
    );
    let logical = rec
        .frames
        .checked_mul(rec.format().stride() as u64)
        .ok_or("source length overflow")?;
    if logical.checked_add(pad as u64) != Some(physical) {
        return Err("inconsistent wrapper data length".into());
    }
    let mut padding = padding.to_vec();
    output.write_all(head)?;
    output.seek(SeekFrom::Start(
        offset
            .checked_add(physical)
            .ok_or("source offset overflow")?,
    ))?;
    output.write_all(tail)?;
    let length = output.stream_position()?;
    output.set_len(length)?;
    let spec = scan(output)?.ok_or("unrecognized foreign wrapper")?;
    if (
        spec.format,
        spec.sample,
        spec.mask,
        spec.offset,
        spec.bytes,
        spec.frames,
        spec.dsd_samples,
    ) != (
        rec.format(),
        rec.sample(),
        rec.channel_mask(),
        offset,
        physical,
        rec.frames,
        rec.header.dsd_samples(),
    ) {
        return Err("foreign wrapper disagrees with audio data".into());
    }

    output.seek(SeekFrom::Start(offset))?;
    spec.transfer(
        BufReader::new(raw),
        BufWriter::new(output),
        true,
        &mut padding,
    )
}
