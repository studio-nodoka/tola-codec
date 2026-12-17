//! Interleaved range-ANS states for adjacent paired symbols.
use super::{Result, take};

const SCALE: u32 = 4096;
#[cfg(tola_live)]
const LANES: usize = 16;
#[cfg(tola_file)]
const LANES: usize = 32;
#[cfg(tola_archive)]
const LANES: usize = 64;
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Table {
    params: [u32; 256],
    inv: [f32; 256],
    decode: [i32; 4096],
}
struct Bank {
    tables: [Table; 16],
    costs: [[[u8; 4]; 256]; 4],
}
const fn build_tables() -> Bank {
    let mut tables = [Table {
        params: [0; 256],
        inv: [0.; 256],
        decode: [0; 4096],
    }; 16];
    let mut costs = [[[0u8; 4]; 256]; 4];
    let bytes = include_bytes!("frequencies.bin");
    let scores = include_bytes!("model-costs.bin");
    let mut m = 0;
    while m < 16 {
        let mut base = 0;
        let mut sym = 0;
        while sym < 256 {
            let k = (m * 256 + sym) * 2;
            let f = u16::from_le_bytes([bytes[k], bytes[k + 1]]) as u32;
            assert!(f > 0 && f <= 255);
            let mut inv = 1.0f32 / f as f32;
            if (inv as f64) * (f as f64) < 1.0 {
                inv = inv.next_up();
            }
            assert!(65536.0 * (f as f64) * ((inv as f64) * (f as f64) - 1.0) < 1.0);
            tables[m].params[sym] = (f << 16) | base;
            tables[m].inv[sym] = inv;
            let mut rank = 0;
            while rank < f {
                tables[m].decode[(base + rank) as usize] =
                    (sym as u32 | f << 8 | rank << 16) as i32;
                rank += 1;
            }
            costs[m / 4][sym][m % 4] = scores[(m / 4 * 256 + sym) * 4 + m % 4];
            base += f;
            sym += 1;
        }
        assert!(base == 4096);
        m += 1;
    }
    Bank { tables, costs }
}
static BANK: Bank = build_tables();
fn bank() -> &'static Bank {
    &BANK
}
// Each renormalized state writes one 16-bit word. Compute all offsets before
// touching the output cursor so the independent counts can execute together.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn word_bytes<const N: usize>(masks: [u16; N], popcnt: bool) -> [usize; N] {
    if popcnt {
        masks.map(|mask| {
            let count: u32;
            // SAFETY: callers have checked POPCNT once for the whole stream.
            unsafe {
                std::arch::asm!("popcnt {count:e}, {mask:e}",
                    count = out(reg) count, mask = in(reg) u32::from(mask),
                    options(pure, nomem, nostack));
            }
            2 * count as usize
        })
    } else {
        masks.map(|mask| 2 * mask.count_ones() as usize)
    }
}

// The build prepends the pinned frequency, cumulative rank and model cost tables.
// Every 16 lanes share a run of normalization words, stored in reverse group order.
fn model(input: &[u8], context: usize) -> usize {
    if input.len() < 32 {
        return 0;
    }
    let mut scores = [0u32; 4];
    let samples = if cfg!(tola_file) { 24 } else { 8 };
    for j in 0..samples {
        let start = j * (input.len() - 32) / (samples - 1);
        for &sym in &input[start..start + 32] {
            for (score, cost) in scores
                .iter_mut()
                .zip(bank().costs[context][usize::from(sym)])
            {
                *score += u32::from(cost);
            }
        }
    }
    (0..4).min_by_key(|&i| scores[i]).unwrap()
}

fn seed(bins: &[&[u8]; 4]) -> (usize, usize) {
    let context = (0..4).max_by_key(|&c| bins[c].len()).unwrap();
    (context, (bins[context].len() / LANES).min(2))
}

pub(super) fn write_all(bins: &[Vec<u8>; 4], out: &mut Vec<u8>) {
    write_with(&bins.each_ref().map(Vec::as_slice), choose(bins), out)
}
pub(super) fn choose(bins: &[Vec<u8>; 4]) -> [usize; 4] {
    std::array::from_fn(|c| model(&bins[c], c))
}
#[cfg(tola_file)]
pub(super) fn skip(p: &mut &[u8], counts: [usize; 4]) -> Result<()> {
    if counts != [0; 4] {
        let header = take(p, 5)?;
        let length = u32::from_le_bytes(header[1..].try_into().unwrap());
        if length >> 31 == 0 {
            return Err("invalid section header");
        }
        take(p, (length & 0x7fff_ffff) as usize)?;
    }
    Ok(())
}
pub(super) fn write_with(bins: &[&[u8]; 4], models: [usize; 4], out: &mut Vec<u8>) {
    if bins.iter().all(|b| b.is_empty()) {
        return;
    }
    out.push((models[0] | models[1] << 2 | models[2] << 4 | models[3] << 6) as u8);
    // Live uses the enclosing packet length. File profiles store the bank length.
    #[cfg(not(tola_live))]
    let header = {
        let pos = out.len();
        out.extend([0; 4]);
        pos..out.len()
    };
    let (selected, planes) = seed(bins);
    let mut states = [SCALE; LANES];
    let seed_at = bins[selected].len() - planes * LANES;
    for (p, bytes) in bins[selected][seed_at..].chunks_exact(LANES).enumerate() {
        for (state, &byte) in states.iter_mut().zip(bytes) {
            *state += u32::from(byte) << (8 * p);
        }
    }
    for c in (0..4).rev() {
        let end = if c == selected {
            seed_at
        } else {
            bins[c].len()
        };
        let table = &bank().tables[4 * c + models[c]];
        for symbols in bins[c][..end].rchunks_exact(LANES) {
            for (ss, ids) in states
                .chunks_exact_mut(16)
                .zip(symbols.chunks_exact(16))
                .rev()
            {
                for (state, &id) in ss.iter_mut().zip(ids) {
                    let param = table.params[usize::from(id)];
                    let freq = param >> 16;
                    if *state >= freq << 16 {
                        out.extend((*state as u16).to_le_bytes());
                        *state >>= 16;
                    }
                    *state = (*state / freq) * SCALE + (*state % freq) + (param & 65535);
                }
            }
        }
    }
    {
        for state in states {
            out.extend((state as u16).to_le_bytes());
        }
        let mut masks = [0u64; 2];
        for (p, mask) in masks.iter_mut().enumerate() {
            for (lane, state) in states.iter().enumerate() {
                let high = state >> (16 + 8 * p);
                if high != 0 {
                    *mask |= 1 << lane;
                    out.push(high as u8);
                }
            }
        }
        for mask in masks {
            out.extend_from_slice(&mask.to_le_bytes()[..LANES / 8]);
        }
    }
    #[cfg(not(tola_live))]
    {
        let size = (out.len() - header.end) as u32 | (1 << 31);
        out[header].copy_from_slice(&size.to_le_bytes());
    }
}

fn initial(src: &[u8]) -> Result<(usize, [u32; LANES])> {
    let mut states = [0; LANES];
    let pos;
    {
        let (data, masks) = src
            .split_at_checked(src.len().checked_sub(LANES / 4).ok_or("short state masks")?)
            .ok_or("short state masks")?;
        let masks: [u64; 2] = std::array::from_fn(|p| {
            let mut bytes = [0u8; 8];
            bytes[..LANES / 8].copy_from_slice(&masks[p * LANES / 8..(p + 1) * LANES / 8]);
            u64::from_le_bytes(bytes)
        });
        if masks[1] & !masks[0] != 0 {
            return Err("invalid terminal state mask");
        }
        pos = data
            .len()
            .checked_sub(2 * LANES + (masks[0].count_ones() + masks[1].count_ones()) as usize)
            .ok_or("short terminal state planes")?;
        let mut bytes = &data[pos..];
        for x in &mut states {
            *x = u16::from_le_bytes(take(&mut bytes, 2)?.try_into().unwrap()).into();
        }
        for (p, mask) in masks.into_iter().enumerate() {
            for (lane, x) in states.iter_mut().enumerate() {
                if (mask >> lane) & 1 != 0 {
                    *x |= u32::from(take(&mut bytes, 1)?[0]) << (16 + 8 * p);
                }
            }
        }
    }
    if states.iter().any(|x| !(SCALE..SCALE << 16).contains(x)) {
        return Err("bad initial states");
    }
    Ok((pos, states))
}

pub(super) fn read_all(p: &mut &[u8], counts: [usize; 4], out: &mut [Vec<u8>; 4]) -> Result<()> {
    if counts.iter().all(|&n| n == 0) {
        return Ok(());
    }
    if counts.iter().any(|n| !n.is_multiple_of(LANES)) {
        return Err("invalid bank counts");
    }
    let tag = take(p, 1)?[0];
    #[cfg(tola_live)]
    let src = std::mem::take(p);
    #[cfg(not(tola_live))]
    let src = {
        let len = u32::from_le_bytes(take(p, 4)?.try_into().unwrap());
        if len >> 31 == 0 {
            return Err("invalid vector header");
        }
        take(p, (len & 0x7fff_ffff) as usize)?
    };
    let (mut pos, mut states) = initial(src)?;
    for (v, n) in out.iter_mut().zip(counts) {
        v.resize(n, 0);
    }
    let (selected, planes) = seed(&out.each_ref().map(Vec::as_slice));
    let seed_at = counts[selected] - planes * LANES;
    for (c, bin) in out.iter_mut().enumerate() {
        let table = &bank().tables[c * 4 + usize::from((tag >> (2 * c)) & 3)].decode;
        let end = if c == selected { seed_at } else { bin.len() };
        for block in bin[..end].chunks_exact_mut(LANES) {
            for (ss, ids) in states.chunks_exact_mut(16).zip(block.chunks_exact_mut(16)) {
                let mut words = 0;
                for (state, sym) in ss.iter_mut().zip(ids) {
                    let entry = table[(*state & 4095) as usize] as u32;
                    *sym = entry as u8;
                    *state = (*state >> 12) * ((entry >> 8) & 255) + (entry >> 16);
                    words += usize::from(*state < SCALE);
                }
                let start = pos
                    .checked_sub(words * 2)
                    .ok_or("truncated normalization words")?;
                let mut data = src[start..pos].chunks_exact(2);
                for state in ss {
                    if *state < SCALE {
                        let w = data.next().unwrap();
                        *state = *state << 16 | u32::from(u16::from_le_bytes([w[0], w[1]]));
                    }
                }
                pos = start;
            }
        }
    }
    if pos != 0 {
        return Err("extra normalization words");
    }
    for (lane, state) in states.into_iter().enumerate() {
        let data = state.checked_sub(SCALE).ok_or("bad terminal state")?;
        if data >= 1 << (8 * planes) {
            return Err("invalid terminal payload");
        }
        for p in 0..planes {
            out[selected][seed_at + p * LANES + lane] = (data >> (8 * p)) as u8;
        }
    }
    Ok(())
}
