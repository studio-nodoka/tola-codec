use super::{
    AnyResult,
    metadata::{LIMIT, Metadata},
    read_u32,
    wave::{Format, Sample},
};
use std::io::{Read, Write};

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(u8)]
pub enum Profile {
    File = 1,
    Archive = 2,
    Live = 3,
}

/// Compression technology reported by the SDK. These values are not wire tags.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Compression {
    Other = 0,
    AdaptiveStereo = 1,
    ExtendedStereo = 2,
    AdaptiveMultichannel = 3,
    AdaptiveDsd = 4,
}

impl Compression {
    /// No additional label for formats outside the named technologies.
    pub fn display_name(self) -> Option<&'static str> {
        match self {
            Self::Other => None,
            Self::AdaptiveStereo => Some("Adaptive Stereo"),
            Self::ExtendedStereo => Some("Extended Stereo"),
            Self::AdaptiveMultichannel => Some("Adaptive Multichannel"),
            Self::AdaptiveDsd => Some("Adaptive DSD"),
        }
    }
}

/// The leading TOLA v1 header, including metadata. Live streams have no
/// declared frame count. The final count is stored in the footer.
pub struct Header {
    pub profile: Profile,
    pub aligned: bool,
    pub native: bool,
    /// Descriptor 5 selects a single joint packet. Descriptor 1 can carry
    /// the very same PCM format in separate channel groups.
    pub adaptive_multichannel: bool,
    pub strong: bool,
    pub audio: Format,
    pub sample: Sample,
    pub mask: u32,
    pub frames: Option<u64>,
    pub tags: Metadata,
}

impl Header {
    pub const VERSION: u8 = 1;

    pub fn supports_adaptive_multichannel(audio: Format, sample: Sample) -> bool {
        audio.width == 3 && sample == Sample::Integer(24) && (3..=16).contains(&audio.channels)
    }

    pub(crate) fn presize_output(&self) -> bool {
        self.profile == Profile::File
            && ((self.native && self.audio.channels == 2)
                || (cfg!(windows) && self.adaptive_multichannel))
    }

    // Complete surround stripes can bypass the buffer on a pre-sized file.
    pub(crate) fn encode_buffer_size(&self, workers: usize) -> usize {
        if self.native && self.profile == Profile::File {
            32 * 1024
        } else if self.adaptive_multichannel && self.presize_output() {
            8 * 1024
        } else if self.adaptive_multichannel {
            if workers >= 4 && self.audio.channels >= 8 { 384 * 1024 } else { 192 * 1024 }
        } else {
            512 * 1024
        }
    }

    pub(crate) fn decode_buffer_size(&self) -> usize {
        // Large surround packets bypass the buffers. Keep space for short reads and writes.
        if self.adaptive_multichannel { 4 * 1024 } else { 64 * 1024 }
    }

    /// Descriptor 6 is reserved for indexed DSF with the ADSD wrapper.
    pub fn adaptive_dsd(&self) -> bool {
        self.sample == Sample::Dsd && self.tags.extras.iter().any(|(id, _)| id == b"ADSD")
    }

    pub fn compression(&self) -> Compression {
        if self.adaptive_dsd() {
            return Compression::AdaptiveDsd;
        }
        if self.adaptive_multichannel {
            return Compression::AdaptiveMultichannel;
        }
        if self.audio.channels != 2 || !self.sample.is_native_pcm(self.audio.width) {
            return Compression::Other;
        }
        match self.profile {
            Profile::File => Compression::AdaptiveStereo,
            Profile::Archive => Compression::ExtendedStereo,
            Profile::Live => Compression::Other,
        }
    }

    pub fn check(&self) -> AnyResult<()> {
        let f = self.audio;
        if self.sample == Sample::Dsd {
            let count = self.dsd_samples().ok_or("missing or invalid DSD sample count")?;
            if self.profile == Profile::Live || self.frames != Some(count.div_ceil(8)) || f.rate.checked_mul(8).is_none() {
                return Err("invalid packed DSD sample description".into());
            }
        }
        if self.adaptive_dsd() && (self.native || self.profile != Profile::File
            || f.channels != 2 || f.width != 1 || !matches!(f.rate, 352800 | 705600 | 1411200)
            || self.tags.extras.iter().filter(|(id, _)| id == b"ADSD").count() != 1) {
            return Err("invalid Adaptive DSD descriptor".into());
        }
        if self.strong && !self.native {
            return Err("invalid native digest flag".into());
        }
        self.sample.validate(f.width)?;
        if self.adaptive_multichannel && !Self::supports_adaptive_multichannel(f, self.sample) {
            return Err("inconsistent Adaptive Multichannel sample descriptor".into());
        }
        if self.native
            && (f.channels > 2
                || !self.sample.is_native_pcm(f.width)
                || f.rate.checked_mul(f.stride() as u32).is_none()
                || self.frames.is_some_and(|n| n > u64::from(u32::MAX)))
        {
            return Err("invalid native TOLA sample format".into());
        }
        if !(1..=256).contains(&f.channels)
            || f.rate == 0
            || self.mask.count_ones() > u32::from(f.channels)
        {
            return Err("invalid TOLA channel layout, bit depth or sample rate".into());
        }
        if self.aligned
            != (!self.native
                && self.profile == Profile::Live
                && super::index::first_limit(self) < super::groups::stripe_limit(self))
        {
            return Err("invalid live stripe alignment flag".into());
        }
        if (self.profile == Profile::Live) != self.frames.is_none() || self.frames == Some(u64::MAX) {
            return Err("invalid frame count for TOLA profile".into());
        }
        if let Some(frames) = self.frames {
            self.tags.check_cue_length(frames)?;
        }
        Ok(())
    }

    /// Write the header, metadata and header CRC only. When editing tags,
    /// copy the remaining bytes unchanged to a new destination.
    pub fn write(&self, mut dst: impl Write) -> AnyResult<()> {
        self.check()?;
        let meta = self.tags.bytes()?;
        let mut h = b"TOLA".to_vec();
        h.extend([
            Self::VERSION,
            self.profile as u8
                | 8
                | if self.native {
                    if self.strong { 0xe0 } else { 0xc0 }
                } else if self.aligned {
                    0x90
                } else {
                    0x80
                },
            self.audio.channels as u8,
            self.audio.width,
        ]);
        h.extend(self.audio.rate.to_le_bytes());
        h.extend(self.mask.to_le_bytes());
        h.extend(self.frames.unwrap_or(u64::MAX).to_le_bytes());
        h.extend((meta.len() as u32).to_le_bytes());
        if !self.native {
            let tag: u16 = match self.sample {
                Sample::Integer(_) if self.adaptive_multichannel => 5,
                Sample::Integer(_) => 1,
                Sample::Float => 3,
                Sample::Dsd if self.adaptive_dsd() => 6,
                Sample::Dsd => 4,
            };
            h.extend(tag.to_le_bytes());
            h.extend(self.sample.valid_bits(self.audio.width).to_le_bytes());
        }
        let mut crc = crc32fast::Hasher::new();
        crc.update(&h);
        crc.update(&meta);
        dst.write_all(&h)?;
        dst.write_all(&meta)?;
        dst.write_all(&crc.finalize().to_le_bytes())?;
        Ok(())
    }

    /// Read and validate the header and its CRC. On success the next byte
    /// starts the audio section. This does not verify the audio or footer.
    pub fn read(mut src: impl Read) -> AnyResult<Self> {
        let mut h = [0; 28];
        src.read_exact(&mut h).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                std::io::Error::new(e.kind(), "incomplete TOLA header. Supply a recording containing at least the 28-byte header prefix.")
            } else {
                e
            }
        })?;
        if &h[..4] != b"TOLA" || h[4] != Self::VERSION || h[5] & 0x88 != 0x88 {
            if &h[..4] == b"RIFF" && &h[8..12] == b"WAVE" {
                return Err("expected a .tola recording, received WAV. To compress it, use tola encode INPUT.wav OUTPUT.tola.".into());
            }
            if &h[..4] != b"TOLA" {
                return Err("missing TOLA signature. Select a .tola recording produced by the encoder.".into());
            }
            return Err(format!(
                "unsupported TOLA version or packet framing (version {}, flags 0x{:02x})",
                h[4], h[5]
            )
            .into());
        }
        let len = u32::from_le_bytes(h[24..28].try_into()?) as usize;
        if len > LIMIT {
            return Err("metadata exceeds 64 MiB".into());
        }
        let mut crc = crc32fast::Hasher::new();
        crc.update(&h);
        let full_bits = u16::from(h[7]) * 8;
        let native = h[5] & 0x40 != 0;
        let mut adaptive_multichannel = false;
        let mut adaptive_dsd = false;
        let sample = if !native {
            let mut descriptor = [0; 4];
            src.read_exact(&mut descriptor)?;
            crc.update(&descriptor);
            let bits = u16::from_le_bytes([descriptor[2], descriptor[3]]);
            match u16::from_le_bytes([descriptor[0], descriptor[1]]) {
                5 => {
                    adaptive_multichannel = true;
                    Sample::Integer(bits)
                }
                1 => Sample::Integer(bits),
                3 if bits == full_bits => Sample::Float,
                4 if bits == 1 => Sample::Dsd,
                6 if bits == 1 => {
                    adaptive_dsd = true;
                    Sample::Dsd
                }
                _ => return Err("unsupported TOLA sample descriptor".into()),
            }
        } else {
            Sample::Integer(full_bits)
        };
        let mut meta = vec![0; len];
        src.read_exact(&mut meta)?;
        crc.update(&meta);
        if crc.finalize() != read_u32(&mut src)? {
            return Err("TOLA header checksum mismatch".into());
        }
        let frames = u64::from_le_bytes(h[16..24].try_into()?);
        let header = Self {
            sample,
            native,
            adaptive_multichannel,
            strong: h[5] & 0x20 != 0,
            aligned: h[5] & 0x10 != 0,
            profile: match h[5] & 7 {
                1 => Profile::File,
                2 => Profile::Archive,
                3 => Profile::Live,
                _ => return Err("unknown TOLA profile".into()),
            },
            audio: Format {
                channels: if h[6] == 0 { 256 } else { u16::from(h[6]) },
                width: h[7],
                rate: u32::from_le_bytes(h[8..12].try_into()?),
            },
            mask: u32::from_le_bytes(h[12..16].try_into()?),
            frames: (frames != u64::MAX).then_some(frames),
            tags: Metadata::read(&meta)?,
        };
        if adaptive_dsd != header.adaptive_dsd() {
            return Err("Adaptive DSD marker and sample descriptor disagree".into());
        }
        header.check()?;
        Ok(header)
    }

    /// External records follow the existing PCM footer. The two lengths count
    /// encoded audio (including its footer) and the metadata collection.
    pub fn collection(&self) -> Option<(u64, u64)> {
        let (_, body) = self.tags.extras.iter().find(|(id, _)| id == b"XMET")?;
        let audio = u64::from_le_bytes(body.get(..8)?.try_into().ok()?);
        let extra = u64::from_le_bytes(body.get(8..)?.try_into().ok()?);
        Some((audio, extra))
    }

    pub fn audio_end(&self, start: u64, physical_end: u64) -> AnyResult<u64> {
        if let Some((audio, extra)) = self.collection() {
            let end = start.checked_add(audio).ok_or("collection offset overflow")?;
            if end.checked_add(extra) != Some(physical_end) {
                return Err("metadata collection length mismatch".into());
            }
            Ok(end)
        } else {
            Ok(physical_end)
        }
    }

    pub fn consume_collection(&self, input: &mut impl Read) -> std::io::Result<()> {
        if let Some((_, length)) = self.collection()
            && std::io::copy(&mut input.take(length), &mut std::io::sink())? != length
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "short metadata collection",
            ));
        }
        Ok(())
    }

    pub fn finish_reader(&self, input: &mut impl Read) -> std::io::Result<()> {
        self.consume_collection(input)?;
        if input.read(&mut [0])? != 0 {
            return Err(std::io::Error::other("trailing TOLA data"));
        }
        Ok(())
    }
    pub fn seek_anchor(&self, frame:u64) -> Option<(u64,u64)> {
        let (_,data)=self.tags.extras.iter().find(|(id,_)|id==b"SEEK")?;
        // Records are sorted by requested sample, with placeholders at the end.
        let point=|i:usize|u64::from_le_bytes(data[i..i+8].try_into().unwrap());
        let (mut lo,mut hi)=(0,data.len()/24);
        while lo<hi {let mid=(lo+hi)/2; if point(mid*24)<=frame {lo=mid+1}else{hi=mid}}
        let i=lo.checked_sub(1)?*24;
        let start=point(i+8);
        (start<=point(i)).then(||(start,point(i+16)))
    }
    pub fn dsd_samples(&self) -> Option<u64> {
        if self.sample != Sample::Dsd { return None; }
        let mut records = self.tags.extras.iter().filter(|(id, _)| id == b"DSDI");
        let bytes = records.next()?.1.as_slice().try_into().ok()?;
        records.next().is_none().then(|| u64::from_le_bytes(bytes))
    }
    pub fn wav(&self, frames: u64) -> AnyResult<Vec<u8>> {
        let f = self.audio;
        if self.sample == Sample::Dsd { return Err("packed DSD requires tola-archive decode or read-dsd".into()); }
        let bits = u16::from(f.width) * 8;
        let valid = self.sample.valid_bits(f.width);
        let float = self.sample == Sample::Float;
        let tag = if float { 3u16 } else { 1 };
        let ext = f.channels > 2 || self.mask != 0 || valid != bits;
        let fmt_len = if ext {
            40u32
        } else if float {
            18
        } else {
            16
        };
        let n = frames
            .checked_mul(f.stride() as u64)
            .ok_or("PCM byte count overflow")?;
        let riff = n
            .checked_add((n & 1) + 20 + u64::from(fmt_len) + if float { 12 } else { 0 })
            .and_then(|x| u32::try_from(x).ok())
            .ok_or("audio exceeds WAV/RIFF size limit")?;
        let mut w = b"RIFF".to_vec();
        w.extend(riff.to_le_bytes());
        w.extend(b"WAVEfmt ");
        w.extend(fmt_len.to_le_bytes());
        w.extend((if ext { 0xfffeu16 } else { tag }).to_le_bytes());
        w.extend(u16::from(f.channels).to_le_bytes());
        w.extend(f.rate.to_le_bytes());
        let byte_rate = f
            .rate
            .checked_mul(f.stride() as u32)
            .ok_or("PCM byte rate exceeds the WAV field; use decode-live for raw capture output")?;
        w.extend(byte_rate.to_le_bytes());
        w.extend((f.stride() as u16).to_le_bytes());
        w.extend(bits.to_le_bytes());
        if ext {
            w.extend(22u16.to_le_bytes());
            w.extend(valid.to_le_bytes());
            w.extend(self.mask.to_le_bytes());
            w.extend(u32::from(tag).to_le_bytes());
            w.extend([0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
        } else if float {
            w.extend(0u16.to_le_bytes());
        }
        if float {
            w.extend(b"fact");
            w.extend(4u32.to_le_bytes());
            w.extend(u32::try_from(frames)?.to_le_bytes());
        }
        w.extend(b"data");
        w.extend((n as u32).to_le_bytes());
        Ok(w)
    }
}
