//! Four interleaved normalized ANS states. The modeled alphabet combines a
//! learned quotient with a uniform digit of radix 1, 3, 5 or 7. Binary low
//! bits and the tails of large quotients are transmitted separately.
pub(super) mod joint;
use super::super::{ans, fold, take, unfold};
use crate::{
    Result,
    bits::{Reader, Writer},
};
const GROUP: usize = 256;
const MAX_CODE: u32 = 1 << 27;
// Divisible by every possible total, 1024 * (1, 3, 5, 7). Each state is
// normalized to [LOWER, LOWER * 65536), which fits into 33 bits.

fn group_base(code: u8) -> u64 {
    ((5 + 2 * u64::from(code >> 7)) << (code & 31)) >> 2
}
fn escape(w: &mut Writer, q: u32) {
    let t = q - 14;
    let n = t.ilog2();
    w.rice(n, 0);
    w.put(t - (1 << n), n);
}
fn unescape(r: &mut Reader<'_>) -> Result<u32> {
    let n = r.rice(0)?;
    if n > 27 {
        return Err("invalid mixed-radix escape");
    }
    Ok(14 + (1 << n) + r.get(n)?)
}
fn write_varint(out: &mut Vec<u8>, mut x: u32) {
    while x >= 128 {
        out.push((x as u8) | 128);
        x >>= 7;
    }
    out.push(x as u8);
}
fn read_varint(p: &mut &[u8]) -> Result<u32> {
    let mut v = 0;
    for sh in (0..=28).step_by(7) {
        let b = take(p, 1)?[0];
        if sh == 28 && b > 15 {
            return Err("varint overflow");
        }
        v |= u32::from(b & 127) << sh;
        if b < 128 {
            return Ok(v);
        }
    }
    Err("varint overflow")
}
fn write_section(out: &mut Vec<u8>, p: &[u8]) {
    write_varint(out, p.len() as u32);
    out.extend_from_slice(p);
}
fn read_section<'a>(p: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = read_varint(p)? as usize;
    take(p, n)
}
fn scale_index(code: u8) -> i32 {
    i32::from((code & 31) * 2 + (code >> 7))
}
fn write_scales(out: &mut Vec<u8>, scales: &[u8]) {
    if scales.is_empty() {
        return;
    }
    let mut sizes = [0u32; 5];
    for p in scales.windows(2) {
        let d = fold(scale_index(p[1]) - scale_index(p[0]));
        for (k, s) in sizes.iter_mut().enumerate() {
            *s += (d >> k) + 1 + k as u32;
        }
    }
    let (k, &bits) = sizes.iter().enumerate().min_by_key(|x| *x.1).unwrap();
    if 1 + bits.div_ceil(8) as usize >= scales.len() {
        out.push(5);
        out.extend_from_slice(scales);
        return;
    }
    out.push(k as u8);
    out.push(scales[0]);
    let mut w = Writer::default();
    for p in scales.windows(2) {
        w.rice(fold(scale_index(p[1]) - scale_index(p[0])), k as u32);
    }
    out.extend(w.finish());
}
fn read_scales(p: &mut &[u8], n: usize) -> Result<Vec<u8>> {
    if n == 0 {
        return Ok(vec![]);
    }
    let k = take(p, 1)?[0] & 15;
    if k == 5 {
        return Ok(take(p, n)?.to_vec());
    }
    if k > 4 {
        return Err("invalid mixed-radix scale coding");
    }
    let first = take(p, 1)?[0];
    let mut prev = scale_index(first);
    let mut out = Vec::with_capacity(n);
    out.push(first);
    let mut r = Reader { bytes: p, pos: 0 };
    for _ in 1..n {
        prev = prev
            .checked_add(unfold(r.rice(u32::from(k))?))
            .ok_or("invalid mixed-radix scale")?;
        if !(0..56).contains(&prev) {
            return Err("invalid mixed-radix scale");
        }
        out.push(((prev >> 1) | ((prev & 1) << 7)) as u8);
    }
    let consumed = r.pos.div_ceil(8);
    let pad = (8 - r.pos % 8) % 8;
    if pad != 0 && r.get(pad as u32)? != 0 {
        return Err("invalid mixed-radix scale padding");
    }
    take(p, consumed)?;
    Ok(out)
}
fn read_frequencies(p: &mut &[u8]) -> Result<([u32; 16], [u32; 16])> {
    let mut freq = [0; 16];
    let mut start = [0; 16];
    let mut pos = 0;
    for q in 0..16 {
        let f = if q == 15 { 1024 - pos } else { read_varint(p)? };
        if f > 1024 - pos {
            return Err("invalid mixed-radix frequency");
        }
        freq[q] = f;
        start[q] = pos;
        pos += f;
    }
    Ok((freq, start))
}
#[inline(always)]
pub(super) fn read_four(r: &mut Reader<'_>, w: [u32; 4], n: usize) -> Result<[u32; 4]> {
    let mut a = [0; 4];
    if n == 4 {
        let t = w.iter().sum::<u32>();
        if t <= 56
            && let Some(word) = r.bytes[r.pos / 8..].first_chunk::<8>()
        {
            let v = u64::from_le_bytes(*word) >> (r.pos & 7);
            let s = [0, w[0], w[0] + w[1], w[0] + w[1] + w[2]];
            for i in 0..4 {
                a[i] = ((v >> s[i]) as u32) & ((1 << w[i]) - 1);
            }
            r.pos += t as usize;
            return Ok(a);
        }
    }
    for i in 0..n {
        a[i] = r.get(w[i])?;
    }
    Ok(a)
}
