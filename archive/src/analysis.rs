use super::*;
use ebur128::{Channel, EbuR128, Mode};

/// ReplayGain 2 track gain relative to −18 LUFS and normalized sample peak.
#[derive(Debug)]
pub struct TrackGain {
    pub gain_db: f64,
    pub peak: f64,
}
fn centered(word: &[u8]) -> i32 {
    if word.len() == 1 {
        return (i32::from(word[0]) - 128) << 24;
    }
    let mut b = [0; 4];
    b[4 - word.len()..].copy_from_slice(word);
    i32::from_le_bytes(b)
}
/// Bound the conversion buffer and handle sample frames split across writes.
struct Frames<F> {
    consume: F,
    stride: usize,
    partial: Vec<u8>,
}
impl<F: FnMut(&[u8]) -> io::Result<()>> Write for Frames<F> {
    fn write(&mut self, mut b: &[u8]) -> io::Result<usize> {
        let input = b.len();
        if !self.partial.is_empty() {
            let n = (self.stride - self.partial.len()).min(b.len());
            self.partial.extend(&b[..n]);
            b = &b[n..];
            if self.partial.len() == self.stride {
                (self.consume)(&self.partial)?;
                self.partial.clear();
            }
        }
        let n = b.len() / self.stride * self.stride;
        for part in b[..n].chunks((65536 / self.stride).max(1) * self.stride) {
            (self.consume)(part)?;
        }
        self.partial.extend(&b[n..]);
        Ok(input)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Recording {
    fn each_pcm(&mut self, cb: impl FnMut(&[u8]) -> io::Result<()>) -> AnyResult<()> {
        let mut sink = Frames {
            consume: cb,
            stride: self.format().stride(),
            partial: Vec::new(),
        };
        self.decode_to(&mut sink)?;
        if !sink.partial.is_empty() {
            return Err("incomplete PCM frame".into());
        }
        Ok(())
    }
    /// RFC 9639 MD5 of signed, right-justified little-endian integer samples.
    pub fn pcm_md5(&mut self) -> AnyResult<[u8; 16]> {
        let f = self.format();
        let Sample::Integer(bits @ 4..=32) = self.sample() else {
            return Err("FLAC PCM MD5 requires 4–32 valid integer bits".into());
        };
        let mut hash = md5::Context::new();
        if bits == u16::from(f.width) * 8 && f.width > 1 {
            self.decode_to(&mut hash)?;
        } else {
            let width = usize::from(f.width);
            let bytes = usize::from(bits.div_ceil(8));
            let mut converted = Vec::new();
            self.each_pcm(|part| {
                converted.clear();
                for word in part.chunks_exact(width) {
                    // Valid bits are left aligned even when WAV storage is wider than 32 bits.
                    let msb = &word[width.saturating_sub(4)..];
                    let sample = centered(msb) >> (32 - bits);
                    converted.extend(&sample.to_le_bytes()[..bytes]);
                }
                hash.consume(&converted);
                Ok(())
            })?;
        }
        Ok(hash.finalize().0)
    }
    pub fn track_gain(&mut self) -> AnyResult<TrackGain> {
        let (meter, peak) = self.loudness_meter()?;
        from_loudness(meter.loudness_global()?, peak)
    }
    fn loudness_meter(&mut self) -> AnyResult<(EbuR128, f64)> {
        use Channel::*;
        let f = self.format();
        let sample = self.sample();
        let width = usize::from(f.width);
        if sample == Sample::Dsd {
            return Err("loudness analysis requires PCM".into());
        }
        if matches!(sample, Sample::Integer(_)) && width > 4 {
            return Err("gain analysis supports integer storage up to 32 bits".into());
        }
        if !(8000..=384000).contains(&f.rate) {
            return Err("gain analysis supports 8 to 384 kHz".into());
        }
        let mask = self.channel_mask();
        if mask != 0 && mask.count_ones() != u32::from(f.channels) {
            return Err("loudness requires complete speaker assignments".into());
        }
        let channels = if mask != 0 {
            let order = [
                Left,
                Right,
                Center,
                Unused,
                LeftSurround,
                RightSurround,
                MpSC,
                MmSC,
                Mp180,
                Mp090,
                Mm090,
                Tp000,
                Up030,
                Up000,
                Um030,
                Up135,
                Up180,
                Um135,
            ];
            if mask >> order.len() != 0 {
                return Err("unsupported gain speaker assignment".into());
            }
            order
                .into_iter()
                .enumerate()
                .filter_map(|(i, c)| (mask & (1 << i) != 0).then_some(c))
                .collect::<Vec<_>>()
        } else {
            match f.channels {
                1 => vec![Center],
                2 => vec![Left, Right],
                _ => return Err("multichannel gain needs a speaker mask".into()),
            }
        };
        let mut meter = EbuR128::new(u32::from(f.channels), f.rate, Mode::I | Mode::HISTOGRAM)?;
        meter.set_channel_map(&channels)?;
        let mut peak = 0f64;
        let mut values = Vec::new();
        self.each_pcm(|part| {
            values.clear();
            for word in part.chunks_exact(width) {
                let v = match sample {
                    Sample::Integer(bits) => {
                        f64::from(centered(word) >> (32 - bits)) / 2f64.powi(i32::from(bits) - 1)
                    }
                    Sample::Dsd => unreachable!(),
                    Sample::Float if width == 4 => {
                        f64::from(f32::from_le_bytes(word.try_into().unwrap()))
                    }
                    Sample::Float => f64::from_le_bytes(word.try_into().unwrap()),
                };
                if !v.is_finite() {
                    return Err(io::Error::other("gain is undefined for nonfinite PCM"));
                }
                peak = peak.max(v.abs());
                values.push(v);
            }
            meter.add_frames_f64(&values).map_err(io::Error::other)
        })?;
        Ok((meter, peak))
    }
}
fn from_loudness(loudness: f64, peak: f64) -> AnyResult<TrackGain> {
    if !loudness.is_finite() {
        return Err("no audio above the integrated loudness gate".into());
    }
    Ok(TrackGain {
        gain_db: -18.0 - loudness,
        peak,
    })
}
/// Apply the integrated loudness gate across the combined track histograms.
pub fn album_gain(paths: &[impl AsRef<Path>]) -> AnyResult<TrackGain> {
    if paths.is_empty() {
        return Err("album requires at least one recording".into());
    }
    let mut meters = Vec::new();
    let mut peak = 0f64;
    for path in paths {
        let (meter, p) = Recording::open(path)?.loudness_meter()?;
        meters.push(meter);
        peak = peak.max(p);
    }
    from_loudness(EbuR128::loudness_global_multiple(meters.iter())?, peak)
}
