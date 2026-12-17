//! Extended Stereo wire modes and residual scale selection for the Archive profile.
pub(crate) const FIRST: u8 = 154;
pub(crate) const LAST: u8 = FIRST + 2;

/// Reuse a neighbouring scale at a boundary. A continued move needs less
/// evidence than a reversal. Quiet tags (112–114) bypass this rule. Both
/// encoders write the chosen tag explicitly, so decoding has no extra state.
#[inline]
pub(crate) fn choose_tag(mean: u32, tag: u8, prior: u8, movement: i8) -> u8 {
    debug_assert!(mean >= 4 && tag < 112);
    let fraction = ((u64::from(mean) * 256) >> mean.ilog2()) & 63;
    let margin = |continuing| if continuing { 10 } else { 22 };
    if prior < 112
        && ((prior + 1 == tag && fraction < margin(movement > 0))
            || (prior == tag + 1 && fraction + margin(movement < 0) >= 64))
    {
        prior
    } else {
        tag
    }
}
