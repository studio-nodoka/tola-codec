use super::super::{L, pack_blocks, pack_portable, prediction, unpack_blocks, unpack_portable};
use super::*;

#[test]
fn matches_scalar_blocks_and_state() {
    if !prediction::available() {
        return;
    }
    let mut seed = 47u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for k in 0..=16 {
        for id in 0..32 {
            let initial = std::array::from_fn(|i| match i {
                0 => L,
                1 => -1,
                _ => (draw() | L as u32) as i32,
            });
            let values = std::array::from_fn(|i| match i / 32 {
                0 => ((i as u32) << k) | (draw() & ((1 << k) - 1)),
                1 => draw(),
                2 => 0,
                _ => draw() % (7 << k),
            });
            let (mut a, mut b) = (initial, initial);
            let (mut expected, mut actual) = (Vec::new(), Vec::new());
            pack_portable(&values, &mut a, k, id, &mut expected);
            // SAFETY: checked the architecture at entry.
            unsafe { encode(&values, &mut b, k, id, &mut actual) };
            assert_eq!(a, b);
            assert_eq!(expected, actual);
            let mut raw = [0u32; 128];
            let mut input = actual.as_slice();
            // SAFETY: same feature check as the encoder.
            unsafe { decode(&mut raw, &mut b, k, id, &mut input) }.unwrap();
            assert!(input.is_empty());
            assert_eq!(initial, b);
            assert_eq!(values, raw);
        }
    }
}

#[test]
fn matches_scalar_framing_and_rejects_truncation() {
    if !prediction::available() {
        return;
    }
    for n in [0, 1, 7, 8, 15, 16, 17, 127, 128, 129, 255, 257, 6144, 12288] {
        let values: Vec<_> = (0..n)
            .map(|i| match (i / 128) % 4 {
                0 => {
                    if i % 7 == 0 {
                        u32::MAX
                    } else {
                        i as u32
                    }
                }
                1 => 0,
                2 => (i % 3) as u32,
                _ => (i as u32).wrapping_mul(746713),
            })
            .collect();
        let (mut a, mut b) = ([L; 16], [L; 16]);
        let (mut expected, mut actual) = (Vec::new(), Vec::new());
        pack_blocks(&values, &mut expected, &mut a, pack_portable);
        // SAFETY: both vector callbacks are guarded at entry.
        pack_blocks(&values, &mut actual, &mut b, |x, s, k, id, out| unsafe {
            encode(x, s, k, id, out)
        });
        assert_eq!(a, b);
        assert_eq!(expected, actual);
        let mut dst = vec![0u32; n];
        unpack_blocks(&mut actual.as_slice(), &mut dst, &mut a, unpack_portable).unwrap();
        assert_eq!(values, dst);
        dst.fill(0);
        let vector = |v: &mut [u32; 128], state: &mut [i32; 16], k, id, src: &mut &[u8]| unsafe {
            decode(v, state, k, id, src)
        };
        let mut saved = b;
        unpack_blocks(&mut expected.as_slice(), &mut dst, &mut b, vector).unwrap();
        assert_eq!(a, b);
        assert_eq!(values, dst);
        assert!(unpack_blocks(&mut &expected[1..], &mut dst, &mut saved, vector).is_err());
    }
}

#[test]
fn all_shuffle_patterns() {
    for (mask, s) in SHUFFLE.iter().enumerate() {
        let mut packed = Vec::new();
        for lane in 0..8 {
            if mask & (1 << lane) != 0 {
                packed.extend([2 * lane, 2 * lane + 1]);
            }
        }
        assert_eq!(packed, &s.pack[..s.bytes]);
        let digits = digits(&mut packed.as_slice(), s.bytes).unwrap();
        for (i, &offset) in s.expand.iter().enumerate() {
            if mask & (1 << (i / 2)) == 0 {
                assert_eq!(offset, 255);
            } else {
                assert_eq!(digits[offset as usize], i as u8);
            }
        }
    }
}
