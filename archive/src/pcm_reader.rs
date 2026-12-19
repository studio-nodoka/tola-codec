//! Indexed PCM access over caller-owned seekable input.
use super::{AnyResult, Compression, Format, Header, Profile, Sample, groups, index, native};
use std::io::{Read, Seek, SeekFrom, Write};

/// A completed TOLA recording backed by any seekable byte source.
///
/// The source must expose the recording at byte zero and support seeking to its
/// end. Construction validates the header and footer and may cache a verified
/// stereo opening. Native reads reuse at most one decoded packet. A range
/// verifies the opening or the packet it reads. Full decoding is required to
/// verify the whole-recording digest. The source must remain unchanged.
pub struct PcmReader<R: Read + Seek> {
    reader: R,
    header: Header,
    start: u64,
    frames: u64,
    footer: Option<index::Footer>,
    playback: native::Playback,
}

impl<R: Read + Seek> PcmReader<R> {
    pub fn from_reader(mut reader: R) -> AnyResult<Self> {
        reader.seek(SeekFrom::Start(0))?;
        let (header, start, frames, footer, playback) = native::Playback::open(&mut reader)?;
        if header.adaptive_dsd() {
            super::adaptive_dsd::validate(&header)?;
        }
        Ok(Self { reader, header, start, frames, footer, playback })
    }

    pub fn format(&self) -> Format { self.header.audio }
    pub fn sample(&self) -> Sample { self.header.sample }
    pub fn channel_mask(&self) -> u32 { self.header.mask }
    pub fn frames(&self) -> u64 { self.frames }
    pub fn compression(&self) -> Compression { self.header.compression() }
    pub fn profile(&self) -> Profile { self.header.profile }
    pub fn comments(&self) -> &[String] { &self.header.tags.fields }
    /// Leading metadata records; external attachment payloads are not included.
    pub fn records(&self) -> &[([u8; 4], Vec<u8>)] { &self.header.tags.extras }
    pub fn dsd_samples(&self) -> Option<u64> { self.header.dsd_samples() }

    /// Frames up to the next native or Adaptive Multichannel packet boundary, including a cached
    /// independent opening. Returns zero at EOF and None for other grouped input.
    /// Callers may request less to bound the size of a playback callback.
    pub fn native_chunk_frames(&self, first: u64) -> Option<u64> {
        if self.compression() == Compression::AdaptiveMultichannel {
            let size = groups::stripe_limit(&self.header) as u64;
            return Some((size - first % size).min(self.frames.saturating_sub(first)));
        }
        self.header.native.then(|| {
            self.playback.chunk_frames(&self.header, first).min(self.frames.saturating_sub(first))
        })
    }

    /// Emit exactly `count` interleaved sample frames, starting at `first`.
    ///
    /// PCM retains its source representation (little-endian, unsigned for
    /// one-byte integers). No resampling, gain or sample conversion is applied.
    /// A range past EOF is an error, not a short read. Check the final result even
    /// if the sink has already received bytes. Native DSD requires `read_dsd`.
    pub fn read_range(&mut self, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
        if self.sample() == Sample::Dsd {
            return Err("use read_dsd for native one-bit audio".into());
        }
        self.read_units(first, count, out)
    }

    /// Read MSB-first, channel-interleaved DSD octets (eight samples per unit).
    pub fn read_dsd(&mut self, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
        if self.sample() != Sample::Dsd {
            return Err("expected a DSD recording".into());
        }
        if self.header.adaptive_dsd() {
            let footer = self.footer.as_ref().ok_or("missing DSD seek index")?;
            return super::adaptive_dsd::read_range(
                &mut self.reader, (&self.header, self.start, footer), first, count, out,
            );
        }
        self.read_units(first, count, out)
    }

    fn read_units(&mut self, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
        if first.checked_add(count).is_none_or(|end| end > self.frames) {
            return Err("range exceeds recording".into());
        }
        if self.header.native {
            self.playback.read(&self.header, &mut self.reader, self.start, first, count, out)
        } else {
            groups::range(&self.header, &mut self.reader, self.start, self.footer.as_ref(), first, count, out)
        }
    }

    /// Return the original source at its current (unspecified) byte position.
    pub fn into_inner(self) -> R { self.reader }
}
