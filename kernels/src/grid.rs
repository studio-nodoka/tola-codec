//! SGC1 representation of signed grid coordinates.
//! The caller supplies the lane length. Full tiles have 32 values, tails are literal.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vbmi"))]
#[path = "grid/vector.rs"]
mod vector;

pub const POINT: u8 = 1;
pub const GRID: u8 = 2;

type Result<T> = std::result::Result<T, &'static str>;

fn take<'a>(src: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, rest) = src.split_at_checked(n).ok_or("short grid tile")?;
    *src = rest;
    Ok(head)
}

// Four rows, eight columns. A column and its opposite share their row address,
// read in opposite bit order. A set presence bit switches the address on.
#[inline]
fn expand(present: u8, address: u8) -> u32 {
    let columns = u32::from(present) * 0x01010101;
    let x = u32::from(address) * 0x01010101;
    let y = u32::from(address.rotate_left(4)) * 0x01010101;
    columns & (x ^ 0x00ff00ff) & (y ^ 0x0000ffff)
}

#[inline]
fn project(mask: u32) -> [u8; 2] {
    let [a, b, c, d] = mask.to_le_bytes();
    [a | b | c | d, (b | d) | (c | d).rotate_left(4)]
}

#[inline]
fn header<const STYLE: u8>(w: u32, mask: u32, dst: &mut [u8]) -> usize {
    if mask == 0 {
        dst[0] = 0;
        return 1;
    }
    if STYLE >= POINT && mask.is_power_of_two() {
        dst[0] = 32 | w as u8;
        dst[1] = mask.trailing_zeros() as u8;
        return 2;
    }
    if STYLE == GRID {
        let [p, a] = project(mask);
        if expand(p, a) == mask {
            dst[0] = 64 | w as u8;
            dst[1] = p;
            dst[2] = a;
            return 3;
        }
    }
    dst[0] = 96 | w as u8;
    dst[1..5].copy_from_slice(&mask.to_le_bytes());
    5
}

#[inline]
fn read_header(src: &mut &[u8]) -> Result<(u32, u32)> {
    let tag = take(src, 1)?[0];
    let mask = match tag {
        0 => 0,
        32..=63 => 1u32
            .checked_shl(take(src, 1)?[0].into())
            .ok_or("invalid point")?,
        64..=95 => {
            let pair = take(src, 2)?;
            expand(pair[0], pair[1])
        }
        96..=127 => u32::from_le_bytes(take(src, 4)?.try_into().unwrap()),
        _ => return Err("invalid tile kind"),
    };
    Ok((u32::from(tag & 31), mask))
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512vbmi")))]
mod scalar {
    use super::*;

    // Split the low bits into strips of at most 16. Each strip stores
    // x[0],x[16],x[1],x[17],... in little-endian bit order.
    // A 15-bit strip splits into 8+7 to match the native packing layout.
    pub(super) fn pack<const STYLE: u8>(tile: &[i32; 32], dst: &mut [u8]) -> usize {
        let t = tile.map(|x| (x ^ (x << 1)) as u32);
        let w = 31 - t.iter().copied().max().unwrap().leading_zeros().min(31);
        let mut mask = 0;
        for (i, v) in t.into_iter().enumerate() {
            mask |= (v >> w) << i;
        }
        let mut pos = header::<STYLE>(w, mask, dst);
        let mut offset = 0;
        while offset < w {
            let skip = offset;
            let bits = match w - skip {
                15 => 8,
                n => n.min(16),
            };
            offset += bits;
            let keep = (1 << bits) - 1;
            let (mut buf, mut len) = (0u64, 0);
            for i in 0..16 {
                for x in [tile[i], tile[i + 16]] {
                    buf |= u64::from((x as u32 >> skip) & keep) << len;
                    len += bits;
                    while len >= 8 {
                        dst[pos] = buf as u8;
                        pos += 1;
                        buf >>= 8;
                        len -= 8;
                    }
                }
            }
        }
        pos
    }

    pub(super) fn unpack(src: &mut &[u8], tile: &mut [i32; 32]) -> Result<()> {
        let (w, mask) = read_header(src)?;
        tile.fill(0);
        let mut offset = 0;
        while offset < w {
            let skip = offset;
            let bits = match w - skip {
                15 => 8,
                n => n.min(16),
            };
            offset += bits;
            let keep = (1 << bits) - 1;
            let (mut buf, mut len) = (0u64, 0);
            for i in 0..16 {
                for j in [i, i + 16] {
                    while len < bits {
                        buf |= u64::from(take(src, 1)?[0]) << len;
                        len += 8;
                    }
                    tile[j] |= ((buf as i32) & keep) << skip;
                    buf >>= bits;
                    len -= bits;
                }
            }
        }
        for (i, x) in tile.iter_mut().enumerate() {
            let sign = if w == 0 { 0 } else { *x >> (w - 1) };
            let fill = sign ^ ((mask >> i) & 1) as i32;
            *x |= -fill << w;
        }
        Ok(())
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512vbmi")))]
use scalar as implementation;
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vbmi"))]
use vector as implementation;

pub fn encode<const STYLE: u8>(lane: &[i32], out: &mut Vec<u8>) {
    let (tiles, tail) = lane.as_chunks::<32>();
    let start = out.len();
    // At most 5 bytes of header and 124 bytes of strips per full tile.
    out.resize(start + 129 * tiles.len() + 4 * tail.len(), 0);
    let mut pos = start;
    for tile in tiles {
        pos += implementation::pack::<STYLE>(tile, &mut out[pos..]);
    }
    out.truncate(pos);
    for x in tail {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn decode(mut src: &[u8], lane: &mut [i32]) -> Result<()> {
    let (tiles, tail) = lane.as_chunks_mut::<32>();
    for tile in tiles {
        implementation::unpack(&mut src, tile)?;
    }
    for x in tail {
        *x = i32::from_le_bytes(take(&mut src, 4)?.try_into().unwrap());
    }
    if !src.is_empty() {
        return Err("trailing grid bytes");
    }
    Ok(())
}
