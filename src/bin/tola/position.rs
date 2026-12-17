//! Position symbols occupy the otherwise zero high bits of a packet header.
/// The smallest power-of-two group that holds the ordinal in base 2^bits.
/// Thresholds are powers of two and always fall on a new group boundary.
pub fn span(ordinal: u64, bits: u32) -> u32 {
    (64 - ordinal.leading_zeros())
        .max(1)
        .div_ceil(bits)
        .next_power_of_two()
}

pub fn symbol(ordinal: u64, bits: u32) -> u8 {
    let span = u64::from(span(ordinal, bits));
    let phase = ordinal & (span - 1);
    let group = ordinal - phase;
    let digit = group.checked_shr(phase as u32 * bits).unwrap_or(0) as u8 & ((1 << bits) - 1);
    digit | (u8::from(phase == 0) << (bits + 1)) | (u8::from(phase + 1 == span) << bits)
}

/// Bind the packet's decoded-PCM CRC to its position and duration. A scanner
/// that infers an incorrect ordinal must still pass the original PCM check.
pub fn key(ordinal: u64, frames: u32) -> u32 {
    let mut b = [0; 12];
    b[..8].copy_from_slice(&ordinal.to_le_bytes());
    b[8..].copy_from_slice(&frames.to_le_bytes());
    crc32fast::hash(&b)
}

pub fn whiten(field: &mut [u8], key: u32) {
    for (a, b) in field.iter_mut().zip(key.to_le_bytes()) {
        *a ^= b;
    }
}

pub fn native_header(
    ordinal: u64,
    frames: u32,
    live: bool,
    packed: &mut [u8; 8],
    encode: bool,
) -> bool {
    let (mask, tag) = if live {
        (255, symbol(ordinal, 6))
    } else {
        (240, symbol(ordinal, 2) << 4)
    };
    if !encode && packed[3] & mask != tag {
        return false;
    }
    packed[3] ^= tag;
    whiten(&mut packed[4..8], key(ordinal, frames));
    true
}

pub fn fixed_header(ordinal: usize, frames: u32, header: &mut [u8; 8]) -> bool {
    native_header(ordinal as u64, frames, false, header, false)
}

pub fn stripe_tag(ordinal: u64) -> u32 {
    (u32::from(symbol(ordinal, 6)) << 24) | 0x00b4_0000
}
