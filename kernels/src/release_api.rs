use super::*;
use std::io::{Cursor, Seek};

pub use v2::tracking::entry::opening_frames;

/// Validate an independent stereo opening with the same header checks as a full decode.
pub fn opening(
    header: &[u8; 9],
    data: &[u8],
    width: u8,
    rate: u32,
    frames: u32,
) -> Result<Option<(Vec<u8>, usize)>> {
    if frames as usize > Frame::BLOCK_FRAMES || !matches!(width, 2 | 3) {
        return Err("invalid opening layout");
    }
    let (mode, size, crc) =
        Frame::parse_block_header(header, frames as usize * 2 * usize::from(width))?;
    if !v2::tracking::entry::paired(mode) || data.first() == Some(&0) {
        return Ok(None);
    }
    Ok(Some(v2::tracking::entry::split(
        data,
        mode,
        Format {
            channels: 2,
            width,
            rate,
        },
        frames as usize,
        size,
        crc,
    )?))
}

/// Continue after a previously validated opening. The caller has already
/// compared the original header and entry bytes. Recheck the full PCM CRC.
pub fn resume(
    header: &[u8; 9],
    suffix: &[u8],
    prefix: &[u8],
    width: u8,
    rate: u32,
    frames: u32,
) -> Result<Vec<u8>> {
    let format = Format {
        channels: 2,
        width,
        rate,
    };
    let count = frames as usize;
    if !matches!(width, 2 | 3)
        || count > Frame::BLOCK_FRAMES
        || count <= opening_frames(rate)
        || prefix.len() != opening_frames(rate) * format.stride()
    {
        return Err("invalid continuation layout");
    }
    let bytes = count * format.stride();
    let (mode, len, crc) = Frame::parse_block_header(header, bytes)?;
    if !v2::tracking::entry::paired(mode) || suffix.len() >= len {
        return Err("invalid continuation mode");
    }
    let mut pcm = Vec::with_capacity(bytes);
    v2::tracking::decode_packet(&mut pcm, format, count, mode, suffix)?;
    if pcm.len() != bytes || pcm[..prefix.len()].iter().any(|&v| v != 0) {
        return Err("invalid continuation history");
    }
    pcm[..prefix.len()].copy_from_slice(prefix);
    if crc32fast::hash(&pcm) != crc {
        return Err("continuation checksum mismatch");
    }
    Ok(pcm)
}

/// Standard and Fast use the same SGC1 packet syntax. The setting affects
/// only the regional choice between independent and routed prediction.
#[derive(Clone, Copy)]
pub(crate) enum FilePreset {
    Standard,
    Fast,
}

pub fn encode_file(
    input: &fs::File,
    offset: u64,
    dst: &mut impl Write,
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
    workers: usize,
) -> IoResult<()> {
    encode_file_with_preset(
        input,
        offset,
        dst,
        channels,
        width,
        rate,
        frames,
        workers,
        FilePreset::Standard,
    )
}

pub fn encode_fast_file(
    input: &fs::File,
    offset: u64,
    dst: &mut impl Write,
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
    workers: usize,
) -> IoResult<()> {
    encode_file_with_preset(
        input,
        offset,
        dst,
        channels,
        width,
        rate,
        frames,
        workers,
        FilePreset::Fast,
    )
}

fn encode_file_with_preset(
    mut input: &fs::File,
    offset: u64,
    dst: &mut impl Write,
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
    workers: usize,
    preset: FilePreset,
) -> IoResult<()> {
    let format = Format {
        channels,
        width,
        rate,
    };
    format.validate()?;
    input.seek(std::io::SeekFrom::Start(offset))?;
    let gain = v2::tracking::amplitude::detect(&mut input, frames as usize, format)?;
    #[cfg(any(unix, windows))]
    return v2::tracking::ingest::encode(input, offset, dst, format, frames, workers, gain, preset);
    #[cfg(not(any(unix, windows)))]
    encode_with_workers(input, dst, format, frames, gain, workers, preset)
}

pub fn encode_group(
    pcm: &[u8],
    channels: u8,
    width: u8,
    rate: u32,
    workers: usize,
) -> IoResult<Vec<u8>> {
    encode_group_with_preset(pcm, channels, width, rate, workers, FilePreset::Standard)
}

pub fn encode_fast_group(
    pcm: &[u8],
    channels: u8,
    width: u8,
    rate: u32,
    workers: usize,
) -> IoResult<Vec<u8>> {
    encode_group_with_preset(pcm, channels, width, rate, workers, FilePreset::Fast)
}

fn encode_group_with_preset(
    pcm: &[u8],
    channels: u8,
    width: u8,
    rate: u32,
    workers: usize,
    preset: FilePreset,
) -> IoResult<Vec<u8>> {
    let format = Format {
        channels,
        width,
        rate,
    };
    format.validate()?;
    if !pcm.len().is_multiple_of(format.stride()) {
        return Err("incomplete PCM frame".into());
    }
    let frames = pcm.len() / format.stride();
    let gain = v2::tracking::amplitude::detect(&mut Cursor::new(pcm), frames, format)?;
    let mut out = Vec::new();
    encode_with_workers(
        pcm,
        &mut out,
        format,
        frames.try_into()?,
        gain,
        workers,
        preset,
    )?;
    Ok(out)
}

pub fn decode_pcm(
    mut input: impl Read,
    mut dst: impl Write,
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
    workers: usize,
) -> IoResult<()> {
    let mut header = [0; 18];
    input.read_exact(&mut header)?;
    let (format, inner_frames, _) = parse_header(&header)?;
    if format
        != (Format {
            channels,
            width,
            rate,
        })
        || inner_frames != frames
    {
        return Err("fixed payload disagrees with TOLA header".into());
    }
    restore_pcm(&mut input, &mut dst, workers, format, frames)
}

/// A TOLA plane contains exactly one native block. Restore it directly from the
/// caller's encoded slice and return the verified PCM allocation.
pub fn decode_plane(
    data: &[u8],
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
) -> IoResult<Vec<u8>> {
    let format = Format {
        channels,
        width,
        rate,
    };
    format.validate()?;
    let size = wave::writelen(format, frames)?;
    if frames as usize > Frame::BLOCK_FRAMES {
        return Err("oversized native plane".into());
    }
    let (block, payload) = data.split_at_checked(9).ok_or("truncated native plane")?;
    let (mode, len, crc) = Frame::parse_block_header(block.try_into()?, size as usize)?;
    if payload.len() != len {
        return Err("invalid native plane length".into());
    }
    let mut pcm = Vec::with_capacity(size as usize);
    Frame::restore_frame(&mut pcm, format, frames as usize, mode, payload)?;
    if pcm.len() != size as usize || crc32fast::hash(&pcm) != crc {
        return Err("native plane PCM checksum mismatch".into());
    }
    Ok(pcm)
}

#[cfg(any(windows, unix))]
pub fn decode_indexed(
    input: &fs::File,
    output: &fs::File,
    offset: u64,
    wav: &[u8],
    channels: u8,
    width: u8,
    rate: u32,
    frames: u32,
    workers: usize,
) -> IoResult<()> {
    let mut header = [0; 18];
    positioned::read_at(input, offset, &mut header)?;
    let (format, count, _) = parse_header(&header)?;
    if format
        != (Format {
            channels,
            width,
            rate,
        })
        || count != frames
    {
        return Err("fixed payload disagrees with TOLA header".into());
    }
    positioned::indexed_file::restore_at(input, output, workers, offset, Some(wav))
}

#[cfg(any(windows, unix))]
pub fn decode_packed(
    input: &fs::File,
    output: &fs::File,
    header: &[u8; 18],
    start: u64,
    end: u64,
    wav: &[u8],
    workers: usize,
    points: &[u64],
    spacing: usize,
    crc: Option<u32>,
    hash_pcm: Option<&mut dyn FnMut(&[u8])>,
    unmark: fn(usize, u32, &mut [u8; 8]) -> bool,
) -> IoResult<()> {
    positioned::indexed_file::restore_packed(
        input, output, header, start, end, wav, workers, points, spacing, crc, hash_pcm, unmark,
    )
}

/// Reject impossible mode bytes before a recovery scan reads a candidate payload.
pub fn valid_packet_mode(mode: u8, channels: u8) -> bool {
    Frame::packet_mode(mode).is_ok_and(|id| match id {
        0 | 1 => matches!(channels, 1 | 2),
        14 | 15 => channels == 1,
        _ => channels == 2,
    })
}

#[cfg(tola_file)]
pub fn window(
    header: &[u8; 9],
    body: &[u8],
    width: u8,
    rate: u32,
    frames: u32,
    lo: usize,
    hi: usize,
) -> Result<Option<Vec<u8>>> {
    if !(8192..=131072).contains(&frames) || hi > frames as usize || !matches!(width, 2 | 3) {
        return Err("invalid window format");
    }
    let fmt = Format {
        channels: 2,
        width,
        rate,
    };
    let (mode, size, crc) = Frame::parse_block_header(header, fmt.stride() * frames as usize)?;
    if size != body.len() {
        return Err("bad restart payload size");
    }
    if !v2::tracking::entry::paired(mode) {
        return Ok(None);
    }
    v2::tracking::partial::read(fmt, mode, body, crc, frames as usize, lo, hi).map(Some)
}
