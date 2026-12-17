// Normalized least-mean-squares correction on the innovations of a block FIR.
// Both ends learn from reconstructed innovations, so no tap updates are sent.
use super::{fold, unfold};
use crate::Result;
const N: usize = 8;
struct State {
    history: [i32; N],
    taps: [i32; N],
    scale: i64,
}

impl State {
    fn new() -> Self {
        Self {
            history: [0; N],
            taps: [0; N],
            scale: 64,
        }
    }
    fn predict(&self) -> i32 {
        let p = (0..N)
            .map(|j| i64::from(self.history[j]) * i64::from(self.taps[j]))
            .sum::<i64>();
        (p >> 12).clamp(-(1 << 28), 1 << 28) as i32
    }
    fn update(&mut self, sample: i32, error: i32) {
        // Power-of-two normalization is identical on every integer decoder.
        let level = self.scale.max(1).ilog2().saturating_sub(6);
        let e = (error >> level).clamp(-512, 512);
        for i in 0..N {
            let h = (self.history[i] >> level).clamp(-256, 256);
            self.taps[i] = (self.taps[i] + ((e * h) >> 11)).clamp(-6144, 6144);
        }
        self.scale += (i64::from(sample.unsigned_abs()) - self.scale) >> 4;
        self.history.copy_within(1.., 0);
        self.history[N - 1] = sample;
    }
}
pub fn encode(x: &[u32]) -> Vec<u32> {
    let mut state = State::new();
    x.iter()
        .map(|&v| {
            let s = unfold(v);
            let e = s - state.predict();
            state.update(s, e);
            fold(e)
        })
        .collect()
}
pub fn restore(x: &mut [u32]) -> Result<()> {
    let mut state = State::new();
    for v in x {
        let e = unfold(*v);
        let s = e
            .checked_add(state.predict())
            .ok_or("adaptive correction overflow")?;
        state.update(s, e);
        *v = fold(s);
    }
    Ok(())
}
