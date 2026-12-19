//! Architecture-independent prediction and reconstruction. The dot products
//! wrap at the same widths as the vector implementation, and interpolation
//! uses one rounded fused multiply-add for each of the eight coefficients.
use super::*;
pub(super) fn scores(m: &Model, buf: &[u8], state: &mut State, at: usize) -> [i16; BITS] {
    let mut s = [0i16; BITS];
    for lag in 1..=32 {
        let row = &m.trails[buf[HISTORY - lag] as usize][56 + lag * 8..];
        for (v, &w) in s.iter_mut().zip(row) {
            *v = v.wrapping_add(w)
        }
    }
    let mut knots = [0f32; 16];
    if at == HISTORY {
        for (k, v) in knots[..8].iter_mut().enumerate() {
            let mut sum = 0i32;
            for (i, &b) in buf[..124].iter().enumerate() {
                sum = sum.wrapping_add(m.far[b as usize][124 - i + k]);
            }
            *v = sum as f32;
        }
    } else {
        knots[..8].copy_from_slice(&state.prev);
    }
    for k in 0..8 {
        let mut sum = 0i32;
        for (i, &b) in buf.iter().enumerate().skip(4 + k) {
            sum = sum.wrapping_add(m.far[b as usize][132 - i + k]);
        }
        knots[8 + k] = sum as f32;
    }
    state.prev.copy_from_slice(&knots[8..]);
    for (i, v) in s.iter_mut().enumerate() {
        let mut a = 0f32;
        for k in 0..8 {
            a = m.kernel[k][i % 8].mul_add(knots[1 + i / 8 + k], a);
        }
        *v = v.wrapping_add(a.round_ties_even() as i32 as i16);
    }
    s
}
pub(super) fn restore<const PREFIX: bool>(
    m: &Model,
    src: &[u8],
    size: usize,
    carry: &[u8],
    mut plane: Vec<u8>,
) -> std::io::Result<Vec<u8>> {
    let n = size / WIDTH + if carry.is_empty() { 0 } else { HISTORY };
    plane.resize(n * WIDTH, 0);
    let mut off = 64;
    for (lane, buf) in plane.chunks_exact_mut(n).enumerate() {
        let len = u16::from_le_bytes([src[lane * 2], src[lane * 2 + 1]]) as usize;
        let part = &src[off..off + len];
        off += len;
        let data = if carry.is_empty() {
            buf[..HISTORY].copy_from_slice(&part[..HISTORY]);
            &part[HISTORY..]
        } else {
            buf[..HISTORY].copy_from_slice(&carry[lane * HISTORY..][..HISTORY]);
            part
        };
        super::decode_lane::<PREFIX>(m, data, buf)?;
    }
    Ok(plane)
}
