//! Choose a stereo predictor using the middle 4,096 sample frames of each region.
use super::{Format, Prediction, amplitude::Gain, encode_with_policy};
use crate::{Frame, IoResult, parallel};
use std::io::{Read, Write};

pub(super) const REGION: usize = 524288;
const PILOT: usize = 4096;

fn middle(frames: usize) -> std::ops::Range<usize> {
    let n = frames.min(PILOT);
    let start = (frames - n) / 2;
    start..start + n
}

#[cfg(tola_file)]
fn choose(format: Format, pcm: &[u8], gain: Option<Gain>, preset: crate::FilePreset) -> Prediction {
    let independent_mode = match preset {
        crate::FilePreset::Fast => Prediction::Fast,
        _ => Prediction::Independent,
    };
    let Some([independent, routed]) = super::pilot_sizes(format, pcm, gain) else {
        return independent_mode;
    };
    let frames = (pcm.len() / format.stride()) as i64;
    if frames == 0 {
        return independent_mode;
    }
    // Use one residual layout at both densities. Charge the additional
    // predictor only if its measured byte saving warrants it.
    let threshold = match (preset, format.width) {
        (crate::FilePreset::Fast, 2) => 156,
        (crate::FilePreset::Fast, _) => 124,
        (_, 2) => 92,
        _ => 72,
    };
    if (1024 * (independent as i64 - routed as i64)).div_euclid(frames) > threshold {
        Prediction::RoutedOnly
    } else {
        independent_mode
    }
}

#[cfg(tola_archive)]
fn choose(format: Format, pcm: &[u8], gain: Option<Gain>, preset: crate::FilePreset) -> Prediction {
    let Some([independent, routed]) = super::pilot_sizes(format, pcm, gain) else {
        return Prediction::Independent;
    };
    let frames = (pcm.len() / format.stride()) as i64;
    if frames == 0 {
        return Prediction::Independent;
    }
    // Use one residual layout at both densities. Charge the additional
    // predictor only if its measured byte saving warrants it.
    let threshold = match (preset, format.width) {
        (crate::FilePreset::Fast, 2) => 154,
        (crate::FilePreset::Fast, _) => 135,
        (_, 2) => 12,
        _ => 8,
    };
    if (1024 * (independent as i64 - routed as i64)).div_euclid(frames) > threshold {
        Prediction::RoutedOnly
    } else {
        Prediction::Independent
    }
}

#[cfg(tola_live)]
fn choose(_: Format, _: &[u8], _: Option<Gain>, _: crate::FilePreset) -> Prediction {
    Prediction::Independent
}

pub(super) fn file_choice(
    file: &std::fs::File,
    offset: u64,
    format: Format,
    count: usize,
    gain: Option<Gain>,
    pcm: &mut Vec<u8>,
    preset: crate::FilePreset,
) -> crate::Result<Prediction> {
    let range = middle(count);
    pcm.resize(range.len() * format.stride(), 0);
    crate::positioned::read_at(file, offset + (range.start * format.stride()) as u64, pcm)
        .map_err(|_| "regional pilot read failed")?;
    Ok(choose(format, pcm, gain, preset))
}
#[cfg(any(windows, unix))]
pub(super) fn from_file(
    file: &std::fs::File,
    mut offset: u64,
    format: Format,
    frames: usize,
    gain: Option<Gain>,
    workers: usize,
    preset: crate::FilePreset,
) -> IoResult<Vec<Prediction>> {
    #[derive(Default)]
    struct Pilot {
        pcm: Vec<u8>,
        prediction: Option<Prediction>,
    }
    let mut choices = Vec::with_capacity(frames.div_ceil(REGION));
    parallel::blocks(
        frames,
        REGION,
        workers,
        |pilot: &mut Pilot, count| {
            let sample = middle(count);
            pilot.pcm.resize(sample.len() * format.stride(), 0);
            crate::positioned::read_at(
                file,
                offset + (sample.start * format.stride()) as u64,
                &mut pilot.pcm,
            )?;
            offset += (count * format.stride()) as u64;
            Ok(())
        },
        |pilot| {
            pilot.prediction = Some(choose(format, &pilot.pcm, gain, preset));
            Ok(())
        },
        |pilot| {
            choices.push(pilot.prediction.expect("worker assigned region prediction"));
            Ok(())
        },
    )?;
    Ok(choices)
}

include!("regional_reader.rs");

#[cfg(tola_live)]
/// Encode a bounded block as SGC1. The transport owns EOF and sample counts.
pub(crate) fn live_packet(fmt: Format, frame: &mut Frame, gain: Option<Gain>) -> (u8, Vec<u8>) {
    let policy = Prediction::Independent;
    if frame.first {
        super::entry::encode(fmt, &mut frame.pcm, policy, gain, frame.crc)
    } else {
        encode_with_policy(fmt, &frame.pcm, policy, gain)
    }
}
