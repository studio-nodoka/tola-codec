//! The first stereo frames are independently verifiable. In the predictor
//! domain these frames are fixed zero history. The remainder retains the full
//! column grid, tile alignment, packet CRC and seek cadence.
use super::{Format, Prediction, Result, amplitude::Gain, encode_with_policy};
const SHORT: usize = 256;
const LONG: usize = 640;

/// Keep the opening within 4 KiB even for uncompressed stereo at 24 bits.
pub const fn opening_frames(rate: u32) -> usize {
    if rate > 48_000 { LONG } else { SHORT }
}

const ZERO: u8 = 1;
const PCM: u8 = 2;

pub(crate) fn paired(mode: u8) -> bool {
    matches!(mode, 56..=58 | 62..=64)
}

// Bind the opening to its complete packet, even on a read that ends inside it.
fn check(mode: u8, width: u8, count: usize, size: usize, tag: u8, prefix: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(&[mode, width, tag]);
    h.update(&(count as u32).to_le_bytes());
    h.update(&(size as u32).to_le_bytes());
    h.update(prefix);
    h.finalize()
}

// The independent opening has 16-frame groups per coordinate.
// In each group keep the cheaper of the values and their first differences.
// The two shortest of L, R and L-R recover both channels without prediction
// history from the rest of the packet.
fn pack<const HEAD: usize>(prefix: &[u8], width: usize) -> (u8, Vec<u8>) {
    if prefix.iter().all(|&b| b == 0) {
        return (ZERO, Vec::new());
    }
    let mut lanes = [[0i32; HEAD]; 3];
    for (i, pair) in prefix.chunks_exact(2 * width).enumerate() {
        let x = crate::sample(&pair[..width]);
        let y = crate::sample(&pair[width..]);
        lanes[0][i] = x;
        lanes[1][i] = y;
        lanes[2][i] = x - y;
    }
    let mut streams = lanes.map(|lane| {
        let mut bits = crate::bits::Writer::default();
        let mut last = 0;
        for tile in lane.chunks_exact(16) {
            let mut mask = [0u32; 2];
            let mut values = [[0u32; 16]; 2];
            for (i, &x) in tile.iter().enumerate() {
                for (j, v) in [x, x - last].into_iter().enumerate() {
                    let folded = ((v as u32) << 1) ^ (v >> 31) as u32;
                    mask[j] |= folded;
                    values[j][i] = folded;
                }
                last = x;
            }
            let d = usize::from(mask[1].leading_zeros() > mask[0].leading_zeros());
            let k = 32 - mask[d].leading_zeros();
            bits.put(k | (d as u32) << 5, 6);
            for v in values[d] {
                bits.put(v, k);
            }
        }
        bits.finish()
    });
    let skip = (0..3).max_by_key(|&i| streams[i].len()).unwrap();
    let mut body = vec![0u8; 2];
    for (i, stream) in streams.iter_mut().enumerate() {
        if i != skip {
            body.append(stream);
        }
    }
    if body.len() >= prefix.len() {
        return (PCM, prefix.to_vec());
    }
    let n = body.len() as u16;
    body[..2].copy_from_slice(&n.to_le_bytes());
    (3 + skip as u8, body)
}

fn unpack_group<const HEAD: usize>(data: &[u8], width: usize) -> Result<(Vec<u8>, usize)> {
    let len = HEAD * 2 * width;
    let (&tag, data) = data.split_first().ok_or("missing entry flag")?;
    let data = data.get(4..).ok_or("missing entry checksum")?;
    match tag {
        ZERO => return Ok((vec![0; len], 5)),
        PCM => return Ok((data.get(..len).ok_or("short entry")?.to_vec(), 5 + len)),
        3..=5 => {}
        _ => return Err("invalid entry flag"),
    }
    let size = u16::from_le_bytes(*data.first_chunk().ok_or("truncated entry size")?) as usize;
    if size < 2 || size >= len || size > data.len() {
        return Err("invalid entry size");
    }
    let mut bits = crate::bits::Reader {
        bytes: &data[2..size],
        pos: 0,
    };
    let skip = usize::from(tag - 3);
    let mut lanes = [[0i32; HEAD]; 3];
    for (i, lane) in lanes.iter_mut().enumerate() {
        if i == skip {
            continue;
        }
        let mut prev = 0i32;
        for group in lane.chunks_exact_mut(16) {
            let field = bits.get(6)?;
            let k = field & 31;
            if k > 26 {
                return Err("invalid entry width");
            }
            for x in group {
                let z = bits.get(k)?;
                let v = (z >> 1) as i32 ^ -((z & 1) as i32);
                *x = v + if field & 32 != 0 { prev } else { 0 };
                if !(-(1 << 24)..1 << 24).contains(x) {
                    return Err("entry coordinate overflow");
                }
                prev = *x;
            }
        }
    }
    bits.finish()?;
    let mut pcm = Vec::with_capacity(len);
    let max = 1i32 << (8 * width - 1);
    for i in 0..HEAD {
        let [l, r, d] = [lanes[0][i], lanes[1][i], lanes[2][i]];
        for x in [
            if skip == 0 { r + d } else { l },
            if skip == 1 { l - d } else { r },
        ] {
            if !(-max..max).contains(&x) {
                return Err("entry sample overflow");
            }
            pcm.extend_from_slice(&x.to_le_bytes()[..width]);
        }
    }
    Ok((pcm, 5 + size))
}

fn unpack(data: &[u8], format: Format) -> Result<(Vec<u8>, usize)> {
    match opening_frames(format.rate) {
        SHORT => unpack_group::<SHORT>(data, format.width as usize),
        _ => unpack_group::<LONG>(data, format.width as usize),
    }
}

pub(super) fn encode(
    format: Format,
    raw: &mut [u8],
    policy: Prediction,
    gain: Option<Gain>,
    crc: u32,
) -> (u8, Vec<u8>) {
    let count = raw.len() / format.stride();
    if count <= opening_frames(format.rate) || format.channels != 2 {
        return encode_with_policy(format, raw, policy, gain);
    }
    let end = opening_frames(format.rate) * format.stride();
    let prefix = raw[..end].to_vec();
    raw[..end].fill(0);
    let packet = encode_with_policy(format, raw, policy, gain);
    raw[..end].copy_from_slice(&prefix);
    attach(format, count, &prefix, crc, packet)
        .unwrap_or_else(|| encode_with_policy(format, raw, policy, gain))
}

// The seekable encoder can supply just the opening, with the rest of
// the packet read directly into the predictor's normal input buffers.
pub(super) fn attach(
    format: Format,
    count: usize,
    prefix: &[u8],
    crc: u32,
    (mode, mut body): (u8, Vec<u8>),
) -> Option<(u8, Vec<u8>)> {
    let (tag, packed) = match opening_frames(format.rate) {
        SHORT => pack::<SHORT>(prefix, format.width as usize),
        _ => pack::<LONG>(prefix, format.width as usize),
    };
    let extra = 4 + packed.len();
    if !paired(mode) || body.len() + extra >= count * format.stride() {
        return None;
    }
    debug_assert_eq!(body[0], 0);
    let size = body.len() + extra;
    body.resize(size, 0);
    body.copy_within(1..size - extra, 1 + extra);
    body[0] = tag;
    let guard = check(mode, format.width, count, size, tag, prefix) ^ crc;
    body[1..5].copy_from_slice(&guard.to_le_bytes());
    body[5..5 + packed.len()].copy_from_slice(&packed);
    Some((mode, body))
}

pub(crate) fn split(
    data: &[u8],
    mode: u8,
    format: Format,
    count: usize,
    size: usize,
    crc: u32,
) -> Result<(Vec<u8>, usize)> {
    let width = format.width;
    let tag = *data.first().ok_or("missing entry flag")?;
    if !paired(mode) || count <= opening_frames(format.rate) || !matches!(width, 2 | 3) {
        return Err("invalid entry description");
    }
    let (prefix, pos) = unpack(data, format)?;
    if pos >= size {
        return Err("truncated entry");
    }
    let guard = u32::from_le_bytes(data[1..5].try_into().unwrap());
    if guard ^ crc != check(mode, width, count, size, tag, &prefix) {
        return Err("entry checksum mismatch");
    }
    Ok((prefix, pos))
}

// Only the first packet in a recording uses this path. Its prefix is not part
// of the prediction recurrence and the suffix is decoded exactly once.
#[inline(never)]
pub(crate) fn restore(
    out: &mut Vec<u8>,
    format: Format,
    count: usize,
    mode: u8,
    data: &[u8],
) -> Result<()> {
    if format.channels != 2 || count <= opening_frames(format.rate) {
        return Err("invalid entry format");
    }
    let start = out.len();
    let len = opening_frames(format.rate) * format.stride();
    let (prefix, pos) = unpack(data, format)?;
    let rest = data.get(pos..).ok_or("truncated entry")?;
    super::decode_packet(out, format, count, mode, rest)?;
    let samples = &mut out[start..];
    if samples.len() != count * format.stride() || samples[..len].iter().any(|&b| b != 0) {
        return Err("invalid entry history");
    }
    samples[..len].copy_from_slice(&prefix);
    let guard = u32::from_le_bytes(data[1..5].try_into().unwrap());
    if guard ^ crc32fast::hash(samples)
        != check(
            mode,
            format.width,
            count,
            data.len(),
            data[0],
            &samples[..len],
        )
    {
        return Err("entry checksum mismatch");
    }
    Ok(())
}
