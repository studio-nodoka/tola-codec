//! The stream has 16 rANS states. Each row writes escapes, then the low
//! digits, then the high digits. Eight-lane shuffles preserve that order
//! without a branch for every state. The decoder consumes halves backwards.
use super::{Checked, INVALID, MAP, REV, emit, pop, word};

#[cfg(test)]
#[path = "entropy/tests.rs"]
mod tests;

#[cfg(target_arch = "x86_64")]
#[path = "entropy/avx2.rs"]
mod arch;
#[cfg(target_arch = "aarch64")]
#[path = "entropy/neon.rs"]
mod arch;
pub(super) use arch::{decode, encode};

// Two adjacent words per symbol. Width and start are 12 bits each, the
// reciprocal shift occupies four bits and the low bit is its input bias.
static PARAMS: [[[u32; 2]; 32]; 32] = {
    let mut table = [[[0; 2]; 32]; 32];
    let mut id = 0;
    while id < 32 {
        let m = &MAP[id];
        let mut j = 0;
        while j < 32 {
            let s = m.shift[j] as u32;
            table[id][j] = [
                (m.width[j] as u32) << 20 | (m.start[j] as u32) << 8 | (s << 1) | (s >> 31),
                m.inv[j] as u32,
            ];
            j += 1;
        }
        id += 1;
    }
    table
};

struct Shuffle {
    pack: [u8; 16],
    expand: [u8; 16],
    bytes: usize,
}

static SHUFFLE: [Shuffle; 256] = {
    let mut table = [const {
        Shuffle {
            pack: [255; 16],
            expand: [255; 16],
            bytes: 0,
        }
    }; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let s = &mut table[mask];
        s.bytes = mask.count_ones() as usize * 2;
        let mut next = 0;
        let mut j = 0;
        while j < 16 {
            if mask & (1 << (j / 2)) != 0 {
                s.pack[next] = j as u8;
                // The packed words end at the current read cursor.
                s.expand[j] = (16 - s.bytes + next) as u8;
                next += 1;
            }
            j += 1;
        }
        mask += 1;
    }
    table
};

#[inline(always)]
fn digits(src: &mut &[u8], count: usize) -> Checked<[u8; 16]> {
    let end = src.len();
    let start = end.checked_sub(count).ok_or(INVALID)?;
    let v = if let Some(bytes) = src.last_chunk::<16>() {
        *bytes
    } else {
        let mut tail = [0; 16];
        tail[16 - end..].copy_from_slice(src);
        tail
    };
    *src = &src[..start];
    Ok(v)
}

#[inline(always)]
fn escapes(line: &[u32; 16], mut mask: u16, dst: &mut Vec<u8>) {
    while mask != 0 {
        let j = mask.trailing_zeros() as usize;
        emit(dst, line[j]);
        mask &= mask - 1;
    }
}

#[inline(always)]
fn restore_escapes(line: &mut [u32; 16], mut mask: u16, src: &mut &[u8]) -> Checked<()> {
    while mask != 0 {
        let j = 15 - mask.leading_zeros() as usize;
        line[j] = word(pop(src, 4)?);
        mask ^= 1 << j;
    }
    Ok(())
}
