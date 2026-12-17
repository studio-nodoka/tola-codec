//! Low Rice bits are striped over 8 or 16 columns. The last partial word
//! stores a plane of 16-bit values followed by a byte plane when both occur.
pub(crate) fn pack<const C: usize>(values: &[u32; 128], k: usize, out: &mut Vec<u8>) {
    let mask = (1u32 << k) - 1;
    let mut words = [[0u32; C]; 9];
    for (row, samples) in values.chunks_exact(C).enumerate() {
        let offset = row * k;
        for (column, &v) in samples.iter().enumerate() {
            let low = v & mask;
            words[offset / 32][column] |= low << (offset % 32);
            if offset % 32 + k > 32 {
                words[offset / 32 + 1][column] |= low >> (32 - offset % 32);
            }
        }
    }
    let bits = 128 / C * k;
    for word in &words[..bits / 32] {
        for column in word {
            out.extend(column.to_le_bytes());
        }
    }
    let tail = &words[bits / 32];
    if bits & 16 != 0 {
        for &column in tail {
            out.extend((column as u16).to_le_bytes());
        }
    }
    if bits & 8 != 0 {
        for &column in tail {
            out.push((column >> (bits & 16)) as u8);
        }
    }
}

pub(crate) fn unpack<const C: usize>(mut src: &[u8], k: usize, out: &mut [u32; 128]) {
    debug_assert_eq!(src.len(), k * 16);
    let bits = 128 / C * k;
    let mut words = [[0u32; C]; 9];
    for word in &mut words[..bits / 32] {
        for column in word {
            *column = u32::from_le_bytes(*src.split_off(..4).unwrap().first_chunk().unwrap());
        }
    }
    let tail = &mut words[bits / 32];
    if bits & 16 != 0 {
        for column in &mut *tail {
            *column =
                u16::from_le_bytes(*src.split_off(..2).unwrap().first_chunk().unwrap()) as u32;
        }
    }
    if bits & 8 != 0 {
        for (column, &byte) in tail.iter_mut().zip(src) {
            *column |= u32::from(byte) << (bits & 16);
        }
    }
    let mask = (1u32 << k) - 1;
    for (row, samples) in out.chunks_exact_mut(C).enumerate() {
        let offset = row * k;
        for (column, sample) in samples.iter_mut().enumerate() {
            let mut value = words[offset / 32][column] >> (offset % 32);
            if offset % 32 + k > 32 {
                value |= words[offset / 32 + 1][column] << (32 - offset % 32);
            }
            *sample = value & mask;
        }
    }
}
