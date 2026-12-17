use crate::Result;
fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = input.split_at_checked(n).ok_or("short base frame")?;
    *input = tail;
    Ok(head)
}

#[inline]
fn fold(x: i32) -> u32 {
    ((x << 1) ^ (x >> 31)) as u32
}

pub(crate) mod fast_huff;
