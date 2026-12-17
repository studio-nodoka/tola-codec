use super::{Result, take};

// The group count fixes the nibble-plane length. Escaped differences follow in order.
pub(super) fn write_tags(tags: &[u8], out: &mut Vec<u8>) {
    let first = out.len();
    out.resize(first + tags.len().div_ceil(2), 0);
    for (i, &delta) in tags.iter().enumerate() {
        let d = delta as i8;
        let code = if (-7..=7).contains(&d) {
            (d + 7) as u8
        } else {
            out.push(delta);
            15
        };
        out[first + i / 2] |= code << (4 * (i % 2));
    }
}
pub(super) fn read_tags(p: &mut &[u8], count: usize) -> Result<Vec<u8>> {
    let plane = take(p, count.div_ceil(2))?;
    let mut tags = Vec::with_capacity(count);
    for i in 0..count {
        let code = (plane[i / 2] >> (4 * (i % 2))) & 15;
        tags.push(if code == 15 {
            take(p, 1)?[0]
        } else {
            code.wrapping_sub(7)
        });
    }
    Ok(tags)
}
