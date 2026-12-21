//! Low Rice bits are striped over 8 or 16 columns. The last partial word
//! stores a plane of 16-bit values followed by a byte plane when both occur.
#[inline(always)]
pub(crate) fn pack<const C: usize>(values: &[u32; 128], k: usize, out: &mut Vec<u8>) {
    if k == 0 {
        return;
    }
    let mask = (1u32 << k) - 1;
    let mut words = [0u32; C];
    let mut used = 0;
    out.reserve(k * 16);
    for row in values.as_chunks::<C>().0 {
        let lows = row.map(|x| x & mask);
        for i in 0..C {
            words[i] |= lows[i] << used;
        }
        used += k;
        if used >= 32 {
            out.extend_from_slice(words.map(u32::to_le_bytes).as_flattened());
            used -= 32;
            words = lows.map(|x| x >> (k - used));
        }
    }
    if used & 16 != 0 {
        out.extend_from_slice(words.map(|x| (x as u16).to_le_bytes()).as_flattened());
    }
    if used & 8 != 0 {
        out.extend_from_slice(&words.map(|x| (x >> (used & 16)) as u8));
    }
}

#[inline(always)]
pub(crate) fn unpack<const C: usize>(mut src: &[u8], k: usize, out: &mut [u32; 128]) {
    debug_assert_eq!(src.len(), k * 16);
    if k == 0 {
        out.fill(0);
        return;
    }
    let mask = (1u32 << k) - 1;
    let mut words = [0u32; C];
    let mut left = 0;
    for row in out.as_chunks_mut::<C>().0 {
        if left >= k {
            *row = words.map(|x| x & mask);
            words = words.map(|x| x >> k);
            left -= k;
        } else {
            // Each refill reads exactly one word per column or the final
            // pair of short planes. No padding is assumed at the tail.
            let mut next = [0u32; C];
            let bits = (src.len() / C * 8).min(32);
            if bits == 32 {
                let bytes = src.split_off(..4 * C).unwrap();
                for (x, &v) in next.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *x = u32::from_le_bytes(v);
                }
            } else {
                if bits & 16 != 0 {
                    let bytes = src.split_off(..2 * C).unwrap();
                    for (x, &v) in next.iter_mut().zip(bytes.as_chunks::<2>().0) {
                        *x = u32::from(u16::from_le_bytes(v));
                    }
                }
                if bits & 8 != 0 {
                    for (x, &v) in next.iter_mut().zip(src.split_off(..C).unwrap()) {
                        *x |= u32::from(v) << (bits & 16);
                    }
                }
            }
            for i in 0..C {
                row[i] = (words[i] | (next[i] << left)) & mask;
                words[i] = next[i] >> (k - left);
            }
            left += bits;
            left -= k;
        }
    }
}

#[test]
fn all_column_widths_match_bit_layout() {
    fn check<const C: usize>() {
        let mut seed = 137u32;
        for k in 0..=27 {
            let values = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed
            });
            // Independent bit-by-bit reference, including the 16+8 bit tail.
            let mut expected = vec![0u8; 16 * k];
            let bits = 128 / C * k;
            for (i, &v) in values.iter().enumerate() {
                for j in 0..k {
                    let offset = i / C * k + j;
                    let base = offset / 32 * 32;
                    let within = offset - base;
                    let plane = if bits - base >= 32 {
                        32
                    } else if bits - base >= 16 && within < 16 {
                        16
                    } else {
                        8
                    };
                    let bit = (base + within / plane * plane) * C + i % C * plane + within % plane;
                    expected[bit / 8] |= (((v >> j) & 1) as u8) << (bit % 8);
                }
            }
            let mut packed = vec![17];
            pack::<C>(&values, k, &mut packed);
            assert_eq!(&packed[1..], expected);
            let mut raw = [u32::MAX; 128];
            unpack::<C>(&expected, k, &mut raw);
            assert_eq!(raw, values.map(|x| x & ((1 << k) - 1)));
        }
    }
    check::<8>();
    check::<16>();
}
