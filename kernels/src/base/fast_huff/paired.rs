//! Select the paired residual implementation once per lane or Live packet.
use super::{Result, compress, decompress, fetch, section, take};
#[path = "paired_native.rs"]
mod native;
#[allow(dead_code, unused_unsafe)]
#[path = "paired_portable.rs"]
mod portable;

fn accelerated() -> bool {
    is_x86_feature_detected!("popcnt")
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512vbmi2")
}

#[cfg(tola_archive)]
pub(crate) fn encode(values: &[i32], out: &mut Vec<u8>) {
    if accelerated() {
        native::encode(values, out)
    } else {
        portable::encode(values, out)
    }
}

#[cfg(tola_file)]
pub(crate) fn encode(values: &mut [i32], out: &mut Vec<u8>) {
    if accelerated() {
        native::encode(values, out)
    } else {
        portable::encode(values, out)
    }
}

#[cfg(tola_file)]
pub(crate) fn extract(data: &[u8], values: &mut [i32], first: usize, end: usize) -> Result<()> {
    if accelerated() {
        native::extract(data, values, first, end)
    } else {
        portable::extract(data, values, first, end)
    }
}

#[cfg(not(tola_live))]
pub(crate) fn decode(data: &[u8], values: &mut [i32]) -> Result<()> {
    if accelerated() {
        native::decode(data, values)
    } else {
        portable::decode(data, values)
    }
}

#[cfg(tola_live)]
pub(crate) mod stereo_packet {
    use super::{Result, accelerated, native, portable};

    pub(crate) fn encode(left: &[i32], right: &[i32], out: &mut Vec<u8>) {
        if accelerated() {
            native::stereo_packet::encode(left, right, out)
        } else {
            portable::stereo_packet::encode(left, right, out)
        }
    }

    pub(crate) fn decode(data: &[u8], left: &mut [i32], right: &mut [i32]) -> Result<()> {
        if accelerated() {
            native::stereo_packet::decode(data, left, right)
        } else {
            portable::stereo_packet::decode(data, left, right)
        }
    }
}
