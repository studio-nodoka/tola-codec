//! Estimate a long response from the input when the built-in bank fits poorly.
use super::{HISTORY, Model, State, add, compress, scores};
use std::io::{self, Read, Seek, SeekFrom};
const TAPS: usize = 896;
const GROUP: usize = 4096;
pub const LEN: usize = 4608 + 4096 * 2;

// Bits in DSF are in time order from least significant to most significant.
// The low part comes from the earlier word and the high part comes from
// the next word. The extra zero word also makes lag zero well defined.
#[inline(always)]
fn window(words: &[u64], i: usize, lag: usize) -> u64 {
    let first = i - lag.div_ceil(64);
    let offset = (64 - lag % 64) % 64;
    let both = words[first] as u128 | ((words[first + 1] as u128) << 64);
    (both >> offset) as u64
}

#[test]
fn every_lag_matches_bit_order() {
    let mut x = 0x22153af98d8e8a41u64;
    let mut words = [0u64; 32];
    for v in &mut words[..31] {
        x = x.wrapping_mul(0xd1342543de82ef95).wrapping_add(1);
        *v = x;
    }
    for lag in 0..=TAPS {
        for i in TAPS / 64..31 {
            let mut expected = 0u64;
            for j in 0..64 {
                let bit = i * 64 + j - lag;
                expected |= ((words[bit / 64] >> (bit % 64)) & 1) << j;
            }
            assert_eq!(window(&words, i, lag), expected, "lag {lag} at {i}");
        }
    }
}

// Pack the boundary samples of every probe into the bits of a single
// word per delay. The selector samples at most 17 stereo groups.
fn correlations(probe: &[u8]) -> Vec<Vec<f64>> {
    assert!(probe.len() % GROUP == 0 && probe.len() / GROUP <= 64);
    let mut g: Vec<Vec<f64>> = (0..=TAPS).map(|n| vec![0.; n + 1]).collect();
    let mut enter = [0u64; TAPS + 1];
    let mut leave = [0u64; TAPS + 1];
    for (n, block) in probe.chunks_exact(GROUP).enumerate() {
        let sample = |at: usize| (((block[at / 8] >> (at % 8)) & 1) as u64) << n;
        for delay in 1..=TAPS {
            enter[delay] |= sample(TAPS - delay);
            leave[delay] |= sample(GROUP * 8 - delay);
        }
        let mut words = [0u64; GROUP / 8 + 1];
        for (w, b) in words.iter_mut().zip(block.chunks_exact(8)) {
            *w = u64::from_le_bytes(b.try_into().unwrap());
        }
        // The first column compares each shifted bit sequence with
        // the current one, using blocks of 64 samples at a time.
        for lag in 0..=TAPS {
            let mut diff = 0u32;
            for i in TAPS / 64..GROUP / 8 {
                diff += (words[i] ^ window(&words, i, lag)).count_ones();
            }
            g[lag][0] += (GROUP * 8 - TAPS) as f64 - 2. * diff as f64;
        }
    }
    // A signed dot product of N bits equals N - 2*popcount(a XOR b).
    // Sliding both columns by one time step adds the entering products
    // and subtracts the leaving ones. Their two N terms cancel. Every
    // value through this stage is an exactly representable integer.
    for i in 1..=TAPS {
        let (old, rest) = g.split_at_mut(i);
        let previous = &old[i - 1];
        let row = &mut rest[0];
        for j in 1..=i {
            let first = (enter[i] ^ enter[j]).count_ones() as i32;
            let last = (leave[i] ^ leave[j]).count_ones() as i32;
            row[j] = previous[j - 1] + (2 * (last - first)) as f64;
        }
    }
    g
}
fn estimate(probe: &[u8]) -> [f64; TAPS] {
    let mut g = correlations(probe);
    // Factor in place. Accumulate 8 independent products so the compiler
    // can vectorize while retaining an identical sum in all builds.
    for i in 1..=TAPS {
        g[i][i] += 0.0001;
        for j in 1..=i {
            let mut acc = [0.; 8];
            let mut k = 1;
            let lhs = &g[i][..j];
            let rhs = &g[j][..j];
            while k + 8 <= j {
                for a in 0..8 {
                    acc[a] += lhs[k + a] * rhs[k + a];
                }
                k += 8;
            }
            let mut x = g[i][j] - acc.iter().sum::<f64>();
            for a in k..j {
                x -= lhs[a] * rhs[a];
            }
            g[i][j] = if i == j { x.sqrt() } else { x / g[j][j] };
        }
        let mut x = g[i][0];
        for j in 1..i {
            x -= g[i][j] * g[j][0];
        }
        g[i][0] = x / g[i][i];
    }
    for i in (1..=TAPS).rev() {
        let mut x = g[i][0];
        for j in i + 1..=TAPS {
            x -= g[j][i] * g[j][0];
        }
        g[i][0] = x / g[i][i];
    }
    std::array::from_fn(|j| g[j + 1][0] * 6.)
}

fn train(rate: u32, probe: &[u8]) -> Vec<u8> {
    let mut record = vec![0u8; LEN];
    let w = estimate(probe);
    let mut tail = w;
    // Keep the smooth part in the byte grid. Move sharp edges and the
    // first few bytes to the near filter, leaving room for lookahead.
    for _ in 0..64 {
        let v = tail;
        for i in 2..TAPS - 2 {
            tail[i] -= (v[i - 2] - 4. * (v[i - 1] + v[i + 1]) + 6. * v[i] + v[i + 2]) / 16.;
        }
    }
    for i in 0..TAPS {
        let t = ((i as f64 - 96.) / 144.).clamp(0., 1.);
        let ramp = t * t * t * (10. + t * (6. * t - 15.));
        let g = tail[i] * ramp;
        if i < 256 {
            let x = ((w[i] - g) * 256.).round() as i32 as i16;
            record[2 * i..2 * i + 2].copy_from_slice(&x.to_le_bytes());
        }
        let x = (g * 16384.).round() as i32;
        record[512 + 4 * i..516 + 4 * i].copy_from_slice(&x.to_le_bytes());
    }
    record[4608..]
        .chunks_exact_mut(2)
        .for_each(|b| b.copy_from_slice(&2048u16.to_le_bytes()));
    let m = Model::new(rate, &record);
    let mut bins = [[0u32; 2]; 4096];
    let mut total = [[0u32; 2]; 128];
    for src in probe.chunks_exact(GROUP) {
        let mut state = State::default();
        let mut delay = [0i16; 3];
        for at in (HISTORY..src.len()).step_by(8) {
            let mut s = scores(&m, &src[at - HISTORY..at], &mut state, at);
            for b in 0..8 {
                add(&m, &mut s, b, src[at + b]);
            }
            for (i, h) in s.into_iter().enumerate() {
                let bit = ((src[at + i / 8] >> (i % 8)) & 1) as usize;
                let a = ((h >> 5) + 64).clamp(0, 127) as usize;
                let b = ((delay[0] >> 8) + 16).clamp(0, 31) as usize;
                delay = [delay[1], delay[2], h];
                let k = b * 128 + a;
                bins[k][bit] += 1;
                bins[4095 - k][1 - bit] += 1;
                total[a][bit] += 1;
                total[127 - a][1 - bit] += 1;
            }
        }
    }
    for (k, dst) in record[4608..].chunks_exact_mut(2).enumerate() {
        let [x, y] = total[k % 128];
        let prior = (x as f64 + 1.) / ((x + y) as f64 + 2.);
        let [a, b] = bins[k];
        let p = (4096. * (a as f64 + 96. * prior) / ((a + b) as f64 + 96.))
            .round()
            .clamp(1., 4095.) as u16;
        dst.copy_from_slice(&p.to_le_bytes());
    }
    record
}
pub fn select(rate: u32, src: &mut std::fs::File, bytes: usize) -> io::Result<Vec<u8>> {
    let groups = bytes / 8192;
    let count = groups.min(17);
    if count == 0 {
        return Ok(vec![]);
    }
    let mut probe = vec![0; 8192 * count];
    for (j, p) in probe.chunks_exact_mut(8192).enumerate() {
        let idx = (2 * j + 1) * groups / (2 * count);
        src.seek(SeekFrom::Start((92 + idx * 8192) as u64))?;
        src.read_exact(p)?;
    }
    src.seek(SeekFrom::Start(92))?;
    let cost = |record: &[u8]| {
        let model = Model::new(rate, record);
        let mut scratch = Vec::new();
        probe
            .chunks_exact(GROUP)
            .map(|slice| {
                scratch.clear();
                compress(&model, slice, &mut scratch, true);
                scratch.len()
            })
            .sum::<usize>()
    };
    let fixed = cost(&[]);
    if fixed * 100 > probe.len() * 45 {
        let record = train(rate, &probe);
        if cost(&record).min(probe.len()) as u128 * bytes as u128
            + ((record.len() * probe.len()) as u128)
            < fixed.min(probe.len()) as u128 * bytes as u128
        {
            return Ok(record);
        }
    }
    Ok(vec![])
}

#[test]
fn packed_boundaries_match_direct_sample_products() {
    let mut v = 0x97bf33c164bf2e97u64;
    let mut data = vec![0u8; GROUP * 34];
    for x in &mut data {
        v ^= v << 13;
        v ^= v >> 7;
        v ^= v << 17;
        *x = v as u8;
    }
    for count in [1, 2, 17, 34] {
        let probe = &data[..count * GROUP];
        let g = correlations(probe);
        for (i, j) in [
            (0, 0),
            (1, 0),
            (1, 1),
            (63, 17),
            (64, 9),
            (65, 64),
            (183, 7),
            (445, 377),
            (895, 14),
            (896, 0),
            (896, 1),
            (896, 895),
            (896, 896),
        ] {
            let mut expected = 0i64;
            for b in probe.chunks_exact(GROUP) {
                let sign = |n: usize| {
                    if b[n / 8] & (1 << (n % 8)) == 0 {
                        -1i64
                    } else {
                        1
                    }
                };
                for n in TAPS..GROUP * 8 {
                    expected += sign(n - i) * sign(n - j);
                }
            }
            assert_eq!(g[i][j], expected as f64);
        }
    }
}
