#[cfg(not(tola_native))]
mod portable_lows;
mod base;
mod bits;
mod bridge;
mod columns;
mod entropy;
mod grid;
#[cfg(all(windows, any(tola_live, all(tola_file, target_arch = "x86_64"))))]
mod affinity;

#[cfg(all(windows, target_arch = "x86_64", tola_file))]
#[doc(hidden)]
pub use affinity::smt::FileCores;

mod indexed;
mod parallel;
mod positioned;
mod sgc_pcm;
mod v2;
mod wave;

use std::{
    error::Error,
    fs,
    io::{Read, Write},
};
use v2::tracking::amplitude::Gain;
use wave::Format;

type Result<T> = std::result::Result<T, &'static str>;

fn sample(bytes: &[u8]) -> i32 {
    if bytes.len() == 2 {
        i32::from(i16::from_le_bytes([bytes[0], bytes[1]]))
    } else {
        i32::from_le_bytes([0, bytes[0], bytes[1], bytes[2]]) >> 8
    }
}

type IoResult<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Default)]
struct Frame {
    pcm: Vec<u8>,
    payload: Vec<u8>,
    samples: usize,
    first: bool,
    mode: u8,
    crc: u32,
}

impl Frame {
    const BLOCK_FRAMES: usize = 131_072;

    fn packet_mode(wire: u8) -> Result<u8> {
        match wire {
            0 | 1 => Ok(wire), // Raw PCM or a group of independently coded subframes.
            30 | 31 | 78..=80 => Ok(wire - 16), // Mono or independent stereo.
            #[cfg(tola_file)]
            72..=74 => Ok(wire - 16),
            #[cfg(tola_archive)]
            extended_stereo::FIRST..=extended_stereo::LAST => {
                Ok(wire - (extended_stereo::FIRST - 56))
            }
            _ => Err("invalid TOLA packet mode"),
        }
    }

    fn restore_frame(
        out: &mut Vec<u8>,
        format: Format,
        count: usize,
        mode: u8,
        body: &[u8],
    ) -> Result<()> {
        let body = if v2::tracking::entry::paired(mode) {
            match body.split_first() {
                Some((0, payload)) => payload,
                Some(_) => return v2::tracking::entry::restore(out, format, count, mode, body),
                None => return Err("missing entry flag"),
            }
        } else {
            body
        };
        v2::tracking::decode_packet(out, format, count, mode, body)
    }

    fn parse_block_header(header: &[u8; 9], pcm_size: usize) -> Result<(u8, usize, u32)> {
        let mode = Self::packet_mode(header[0])?;
        let size = u32::from_le_bytes(header[1..5].try_into().unwrap()) as usize;
        if size > pcm_size {
            return Err("oversized block");
        }
        let crc = u32::from_le_bytes(header[5..9].try_into().unwrap());
        Ok((mode, size, crc))
    }

    fn wire_mode(&self) -> u8 {
        match self.mode {
            0 | 1 => self.mode,
            #[cfg(tola_archive)]
            56..=58 => self.mode + (extended_stereo::FIRST - 56),
            _ => self.mode + 16,
        }
    }

    fn write_encoded(&self, dst: &mut impl Write) -> IoResult<()> {
        let mut header = [0; 9];
        header[0] = self.wire_mode();
        header[1..5].copy_from_slice(&u32::try_from(self.payload.len())?.to_le_bytes());
        header[5..].copy_from_slice(&self.crc.to_le_bytes());
        dst.write_all(&header)?;
        dst.write_all(&self.payload)?;
        Ok(())
    }

    fn read_encoded(&mut self, src: &mut impl Read, pcm_size: usize) -> IoResult<()> {
        let mut header = [0; 9];
        src.read_exact(&mut header)?;
        let (mode, size, crc) = Frame::parse_block_header(&header, pcm_size)?;
        self.mode = mode;
        self.crc = crc;
        self.payload.resize(size, 0);
        src.read_exact(&mut self.payload)?;
        Ok(())
    }
}

fn write_encode_header(dst: &mut impl Write, format: Format, frames: u32) -> IoResult<()> {
    let mut header = pinned::MAGIC.to_vec();
    header.extend_from_slice(&[format.channels, format.width]);
    header.extend_from_slice(&format.rate.to_le_bytes());
    header.extend_from_slice(&frames.to_le_bytes());
    header.extend_from_slice(&crc32fast::hash(&header).to_le_bytes());
    dst.write_all(&header)?;
    Ok(())
}

fn encode_with_workers(
    src: impl Read,
    mut dst: impl Write,
    format: Format,
    frames: u32,
    gain: Option<Gain>,
    workers: usize,
    preset: FilePreset,
) -> IoResult<()> {
    format.validate()?;
    wave::writelen(format, frames)?;
    write_encode_header(&mut dst, format, frames)?;
    v2::tracking::regional::encode_reader(src, dst, format, frames as usize, gain, workers, preset)
}

fn parse_header(h: &[u8; 18]) -> IoResult<(Format, u32, u32)> {
    if h[..4] != pinned::MAGIC {
        return Err("incorrect fixed-profile signature".into());
    }
    let u32le = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    if crc32fast::hash(&h[..14]) != u32le(&h[14..]) {
        return Err("invalid header CRC".into());
    }
    let f = Format {
        channels: h[4],
        width: h[5],
        rate: u32le(&h[6..10]),
    };
    f.validate()?;
    let frames = u32le(&h[10..14]);
    Ok((f, frames, wave::writelen(f, frames)?))
}

mod pinned;
#[cfg(tola_archive)]
mod extended_stereo;
pub const FILE_MAGIC: [u8; 4] = pinned::MAGIC;

mod release_api;
pub use release_api::*;

fn restore_pcm(
    mut input: impl Read,
    mut dst: impl Write,
    workers: usize,
    f: Format,
    frames: u32,
) -> IoResult<()> {
    parallel::blocks(
        frames as usize,
        Frame::BLOCK_FRAMES,
        workers,
        |frame: &mut Frame, samples| {
            frame.samples = samples;
            frame.read_encoded(&mut input, samples * f.stride())
        },
        |frame| {
            frame.pcm.clear();
            frame.pcm.reserve(frame.samples * f.stride());
            Frame::restore_frame(&mut frame.pcm, f, frame.samples, frame.mode, &frame.payload)?;
            if crc32fast::hash(&frame.pcm) != frame.crc {
                return Err("PCM checksum mismatch");
            }
            Ok(())
        },
        |frame| Ok(dst.write_all(&frame.pcm)?),
    )?;
    if input.read(&mut [0])? != 0 {
        return Err("trailing blocks".into());
    }
    Ok(())
}

#[cfg(tola_live)]
mod live;
#[cfg(tola_live)]
pub use live::{PACKET_FRAMES, PacketDecoder, decode_stream, encode_stream, live_position_key};
