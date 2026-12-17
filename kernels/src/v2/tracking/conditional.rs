//! Current stereo encoders use paired residuals, with or without a route.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Prediction {
    Independent,
    #[cfg(not(tola_live))]
    RoutedOnly,
    #[cfg(tola_file)]
    Fast,
}

impl Prediction {
    pub(super) fn routed(self) -> bool {
        match self {
            #[cfg(not(tola_live))]
            Self::RoutedOnly => true,
            _ => false,
        }
    }

    pub(super) fn tag(self, mode: u8) -> u8 {
        let base = if self.routed() { 56 } else { 62 };
        base + (mode - 14)
    }
}
