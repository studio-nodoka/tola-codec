use super::Filter;

/// Both stereo encoders use the wide fit for full-depth samples.
/// Mono and the original Standard routing pilot keep the compact fit.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::v2) enum Precision {
    Compact,
    Wide,
    HighRate,
}

impl Precision {
    pub(in crate::v2) fn stereo(wide: bool, rate: u32) -> Self {
        if !wide {
            Self::Compact
        } else if rate > 48_000 {
            Self::HighRate
        } else {
            Self::Wide
        }
    }

    pub(super) fn fit(self, a: &[f64], fallback: Filter) -> Filter {
        // Even a steep response must fit in the existing signed taps with
        // at least nine fractional bits. Leave headroom for rounding.
        let limit = if self == Self::Compact {
            12.
        } else {
            32000. / 512.
        };
        if a.iter().any(|x| !x.is_finite() || x.abs() > limit) {
            return fallback;
        }
        if self != Self::HighRate {
            return Filter::quantize(a);
        }

        // At high sample rates adjacent samples are often nearly equal.
        // Carry the rounding error so the sum of the taps (DC gain) stays
        // within half a unit of the floating-point fit at its native scale.
        let peak = a.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
        let shift = ((32000. / peak).log2().floor() as u8).min(14);
        let scale = f64::from(1 << shift);
        let mut error = 0.;
        let taps = a
            .iter()
            .rev()
            .map(|&coef| {
                let exact = coef * scale + error;
                let tap = exact.round();
                error = exact - tap;
                tap as i16
            })
            .collect();
        Filter { taps, shift }
    }

    pub(in crate::v2) fn residual_bits(self) -> u32 {
        // Keep one more significant bit for prediction. The largest possible
        // local stereo correction is 3 * 126 / 64 times the input magnitude.
        // Including the original error, 17 bits stay within the AR limit 2^20.
        if self == Self::HighRate { 17 } else { 16 }
    }
}
