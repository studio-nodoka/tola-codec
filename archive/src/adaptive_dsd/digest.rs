//! Hash logical channel-interleaved audio in time order. Independent 8 KiB
//! subtrees have known input offsets. Retain only the unpaired siblings for
//! each strip, then merge those short lists in chronological order.
use super::Layout;
use blake3::hazmat::{HasherExt, Mode, merge_subtrees_non_root, merge_subtrees_root};
type Value = [u8; 32];
#[derive(Clone, Copy)]
struct Node {
    cv: Value,
    start: u64,
    width: u64,
}
pub(super) type Leaves = [Value; 16];
pub(super) fn interleave(l: &[u8], r: &[u8], out: &mut [u8]) {
    if l.len() == 4096 && r.len() == 4096 && out.len() == 8192 {
        for i in 0..4096 {
            out[i * 2] = l[i].reverse_bits();
            out[i * 2 + 1] = r[i].reverse_bits();
        }
        return;
    }
    for ((a, b), v) in l.iter().zip(r).zip(out.chunks_exact_mut(2)) {
        v[0] = a.reverse_bits();
        v[1] = b.reverse_bits();
    }
}
pub(super) fn leaves(layout: Layout, j: usize, audio: &[u8], planar: bool) -> Leaves {
    let mut cv = [[0u8; 32]; 16];
    let mut scratch = [0u8; 8192];
    for (k, item) in cv.iter_mut().enumerate().take(layout.bytes(j) / 8192) {
        let offset = layout.group(j, k) as u64 * 8192;
        let valid = (layout.frames * 2 - offset).min(8192) as usize;
        let (l, r) = super::pair(audio, planar, k, layout.bytes(j));
        interleave(l, r, &mut scratch[..valid]);
        *item = if layout.frames <= 4096 {
            *blake3::hash(&scratch[..valid]).as_bytes()
        } else {
            blake3::Hasher::new()
                .set_input_offset(offset)
                .update(&scratch[..valid])
                .finalize_non_root()
        };
    }
    cv
}
fn push(s: &mut Vec<Node>, mut node: Node, total: u64) {
    // Leave the rightmost group for the final root operation, including
    // the power-of-two case where the last group completes a subtree.
    while node.start + node.width < total
        && node.start % (2 * node.width) != 0
        && s.last()
            .is_some_and(|prev| prev.width == node.width && prev.start + prev.width == node.start)
    {
        let l = s.pop().unwrap();
        node = Node {
            cv: merge_subtrees_non_root(&l.cv, &node.cv, Mode::Hash),
            start: l.start,
            width: node.width * 2,
        };
    }
    s.push(node)
}
pub(super) struct Tree {
    strips: Vec<Vec<Node>>,
    layout: Layout,
}
impl Tree {
    pub fn new(layout: Layout) -> Self {
        Self {
            strips: vec![Vec::new(); super::CHAINS * 16 + 1],
            layout,
        }
    }
    pub fn add(&mut self, j: usize, leaves: &Leaves) {
        for (k, &cv) in leaves.iter().enumerate().take(self.layout.bytes(j) / 8192) {
            let start = self.layout.group(j, k) as u64;
            let strip = if j == self.layout.full {
                super::CHAINS * 16
            } else {
                (j % super::CHAINS) * 16 + k
            };
            push(
                &mut self.strips[strip],
                Node {
                    cv,
                    start,
                    width: 1,
                },
                self.layout.frames.div_ceil(4096),
            );
        }
    }
    pub fn finish(self) -> [u8; 16] {
        let total = self.layout.frames.div_ceil(4096);
        let mut stack = Vec::new();
        for node in self.strips.into_iter().flatten() {
            push(&mut stack, node, total);
        }
        let mut sum = stack
            .pop()
            .map_or_else(|| *blake3::hash(&[]).as_bytes(), |n| n.cv);
        while let Some(n) = stack.pop() {
            sum = if stack.is_empty() {
                *merge_subtrees_root(&n.cv, &sum, Mode::Hash).as_bytes()
            } else {
                merge_subtrees_non_root(&n.cv, &sum, Mode::Hash)
            };
        }
        sum[..16].try_into().unwrap()
    }
}
