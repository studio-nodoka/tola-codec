//! Unknown-length SGC1 capture with packet-level integrity checks.
use crate::{Format, Frame, IoResult, pinned, v2};
use std::io::{self, BufReader, BufWriter, Cursor, ErrorKind, Read, Write};
use v2::tracking::{amplitude, regional};

pub const PACKET_FRAMES: usize = 6144;
const TAG: &[u8; 4] = b"T6D1";

fn word(input: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn header(format: Format) -> Vec<u8> {
    let mut bytes = TAG.to_vec();
    bytes.extend(pinned::MAGIC);
    bytes.extend([format.channels, format.width]);
    bytes.extend(format.rate.to_le_bytes());
    bytes.extend(crc32fast::hash(&bytes).to_le_bytes());
    bytes
}

fn read_header(input: &mut impl Read) -> IoResult<Format> {
    let mut bytes = [0; 14];
    input.read_exact(&mut bytes)?;
    if &bytes[..4] != TAG || word(input)? != crc32fast::hash(&bytes) {
        return Err("invalid T6D1 header".into());
    }
    if bytes[4..8] != pinned::MAGIC {
        return Err("invalid Live predictor signature".into());
    }
    let format = Format {
        channels: bytes[8],
        width: bytes[9],
        rate: u32::from_le_bytes(bytes[10..14].try_into()?),
    };
    format.validate()?;
    Ok(format)
}

#[derive(Default)]
struct Summary {
    samples: u64,
    checksum: crc32fast::Hasher,
}

impl Summary {
    fn region(&mut self, samples: u32) -> IoResult<()> {
        self.samples = self
            .samples
            .checked_add(u64::from(samples))
            .ok_or("sample total overflow")?;
        self.checksum.update(&samples.to_le_bytes());
        Ok(())
    }

    fn block(&mut self, frame: &Frame) {
        self.checksum.update(&[frame.wire_mode()]);
        self.checksum
            .update(&(frame.payload.len() as u32).to_le_bytes());
        self.checksum.update(&frame.crc.to_le_bytes());
    }
}

fn fill(input: &mut impl Read, buffer: &mut [u8]) -> io::Result<usize> {
    let mut used = 0;
    while used < buffer.len() {
        match input.read(&mut buffer[used..]) {
            Ok(0) => break,
            Ok(n) => used += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(used)
}

#[path = "dense_packet_pool.rs"]
mod packet_pool;

#[path = "dense_packet_encoder.rs"]
mod packet_encoder;

#[path = "dense_packet_decoder.rs"]
mod packet_decoder;

pub(crate) fn put_len(mut value: usize, out: &mut Vec<u8>) {
    while value >= 128 {
        out.push(value as u8 | 128);
        value >>= 7;
    }
    out.push(value as u8);
}

pub(crate) fn get_len(input: &mut &[u8]) -> crate::Result<usize> {
    let mut value = 0;
    for shift in [0, 7, 14, 21] {
        let (&byte, rest) = input.split_first().ok_or("short packet length")?;
        *input = rest;
        value |= usize::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    Err("oversized packet length")
}

include!("stream.rs");
