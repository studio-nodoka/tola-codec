//! In-process reader and archival tools for the current TOLA format.
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Low-level .tola header access for tag editors and container readers.
/// Use [`crate::Recording`] or [`crate::PcmReader`] to read the audio itself.
pub mod container {
    pub use crate::header::Header;
    pub use crate::metadata::Metadata;
}

// These modules are the wire reader and codec adapters used by tola.
#[path = "../../src/bin/tola/adaptive_multichannel.rs"]
mod adaptive_multichannel;
#[allow(dead_code)]
#[path = "../../src/bin/tola/groups.rs"]
mod groups;
#[allow(dead_code)]
#[path = "../../src/bin/tola/header.rs"]
mod header;
#[allow(dead_code)]
#[path = "../../src/bin/tola/index.rs"]
mod index;
#[allow(dead_code)]
#[path = "../../src/bin/tola/library.rs"]
mod library;
#[allow(dead_code)]
#[path = "../../src/bin/tola/metadata.rs"]
mod metadata;
#[allow(dead_code)]
#[path = "../../src/bin/tola/native.rs"]
mod native;
#[cfg(windows)]
mod jump;
#[path = "../../src/bin/tola/position.rs"]
mod position;
#[allow(dead_code)]
mod wave {
    include!("../../src/wave.rs");
    pub(super) fn describe(body: &[u8]) -> crate::AnyResult<(Format, u32, Sample)> {
        Ok(parse_format(body)?)
    }
}
#[path = "../../src/bin/tola/paths.rs"]
mod paths;
pub mod adaptive_dsd;
mod foreign;
mod operations;
mod riff;
pub use operations::{
    ArchiveOptions, Edits, Preset, SurroundMode, archive, archive_tagged,
    archive_tagged_with_surround, edit, restore, restore_with_threads, seal,
};
mod analysis;
pub use analysis::{TrackGain, album_gain};
use header::Header;
pub use header::{Compression, Profile};
use metadata::Metadata;
pub use wave::{Format, Sample};
pub type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Result<T> = std::result::Result<T, &'static str>;
fn read_u32(src: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    src.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn available(threads: Option<usize>) -> usize {
    let n = std::thread::available_parallelism().map_or(1, usize::from);
    // Windows can report the whole processor group even when the process runs
    // under a narrower affinity mask. Avoid allocating unneeded worker buffers.
    #[cfg(windows)]
    let n = {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn GetProcessAffinityMask(
                process: *mut std::ffi::c_void,
                mask: *mut usize,
                system: *mut usize,
            ) -> i32;
        }
        let (mut mask, mut system) = (0, 0);
        let ok = unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut mask, &mut system) };
        if ok != 0 && mask != 0 {
            n.min(mask.count_ones() as usize)
        } else {
            n
        }
    };
    threads.unwrap_or(n).clamp(1, n)
}
fn fresh(path: &Path, operation: impl FnOnce(&mut File) -> AnyResult<()>) -> AnyResult<()> {
    let mut file = File::options()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path).map_err(|e| paths::path_error(path, "create output", e))?;
    let result = operation(&mut file).and_then(|()| Ok(file.flush()?));
    drop(file);
    if result.is_err() {
        fs::remove_file(path)?;
    }
    result
}

mod pcm_reader;
pub use pcm_reader::PcmReader;

/// A seekable recording. Native reads verify the opening or the full packet.
/// Full decoding also verifies the recording digest. Operations use the same open file.
pub struct Recording {
    file: File,
    header: Header,
    start: u64,
    frames: u64,
    footer: Option<index::Footer>,
    playback: native::Playback,
}
impl Recording {
    pub fn open(path: impl AsRef<Path>) -> AnyResult<Self> {
        Self::from_file(paths::open_input(path)?)
    }
    fn from_file(mut file: File) -> AnyResult<Self> {
        let (header, start, frames, footer, playback) = native::Playback::open(&mut file)?;
        if header.adaptive_dsd() {
            adaptive_dsd::validate(&header)?;
        }
        Ok(Self { file, header, start, frames, footer, playback })
    }
    /// The compression technology selected for the recording.
    pub fn compression(&self) -> Compression {
        self.header.compression()
    }
    pub fn is_adaptive_dsd(&self) -> bool {
        self.header.adaptive_dsd()
    }
    pub fn format(&self) -> Format {
        self.header.audio
    }
    pub fn sample(&self) -> Sample {
        self.header.sample
    }
    pub fn channel_mask(&self) -> u32 {
        self.header.mask
    }
    pub fn frames(&self) -> u64 {
        self.frames
    }
    pub fn profile(&self) -> Profile {
        self.header.profile
    }
    pub fn comments(&self) -> &[String] {
        &self.header.tags.fields
    }
    pub fn records(&self) -> &[([u8; 4], Vec<u8>)] {
        &self.header.tags.extras
    }
    /// Emit exactly count interleaved sample frames starting at first (zero-based).
    pub fn read_range(&mut self, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
        if self.sample() == Sample::Dsd {
            return Err("use read_dsd for native one-bit audio".into());
        }
        self.read_units(first, count, out)
    }
    /// Read MSB-first channel-interleaved packed octets. Each unit spans eight one-bit samples per channel.
    pub fn read_dsd(&mut self, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
        if self.sample() != Sample::Dsd {
            return Err("expected a DSD recording".into());
        }
        if self.is_adaptive_dsd() {
            return adaptive_dsd::range(self, first, count, out);
        }
        self.read_units(first, count, out)
    }
    pub fn dsd_samples(&self) -> Option<u64> {
        self.header.dsd_samples()
    }
    fn read_units(&mut self, first: u64, count: u64, out: impl Write) -> AnyResult<()> {
        if first.checked_add(count).is_none_or(|end| end > self.frames) {
            return Err("range exceeds recording".into());
        }
        if self.header.native {
            #[cfg(windows)]
            let input = &mut jump::Jump::new(&self.file);
            #[cfg(not(windows))]
            let input = &mut self.file;
            self.playback.read(&self.header, input, self.start, first, count, out)
        } else {
            self.file.seek(SeekFrom::Start(self.start))?;
            groups::range(
                &self.header,
                &mut self.file,
                self.start,
                self.footer.as_ref(),
                first,
                count,
                out,
            )
        }
    }
    pub fn decode_to(&mut self, out: impl Write) -> AnyResult<()> {
        if self.sample() == Sample::Dsd {
            return Err("use read_dsd for native one-bit audio".into());
        }
        self.decode_with_threads(out, None)
    }
    fn decode_with_threads(&mut self, out: impl Write, threads: Option<usize>) -> AnyResult<()> {
        self.file.seek(SeekFrom::Start(self.start))?;
        if self.is_adaptive_dsd() {
            return self.read_dsd(0, self.frames, out);
        }
        let file = self.file.try_clone()?;
        let frames = if self.header.collection().is_some() {
            native::decode_collection_file(&self.header, file, self.start, out, Some(available(threads)))?
        } else {
            let mut src = BufReader::with_capacity(self.header.decode_buffer_size(), file);
            if self.header.native {
                native::decode(&self.header, src, out, Some(available(threads)), true)?.0
            } else {
                let n = groups::decode(&self.header, &mut src, out, available(threads))?;
                self.header.finish_reader(&mut src)?;
                n
            }
        };
        if frames != self.frames {
            return Err("decoded length disagrees with footer".into());
        }
        Ok(())
    }
    pub fn quick_verify(&mut self) -> AnyResult<()> {
        let expected =
            unique(&self.header.tags, b"EHSH")?.ok_or("archive has no encoded-data seal. Use tola checksum to verify its PCM, or run tola-archive seal INPUT.tola OUTPUT.tola to create a sealed copy.")?;
        if expected.len() != 32 {
            return Err("invalid encoded-data seal".into());
        }
        self.file.seek(SeekFrom::Start(self.start))?;
        let actual = blake3::Hasher::new()
            .update_reader(&mut self.file)?
            .finalize();
        if actual.as_bytes() != expected {
            return Err("encoded-data seal mismatch".into());
        }
        Ok(())
    }
}
fn unique<'a>(tags: &'a Metadata, id: &[u8; 4]) -> AnyResult<Option<&'a [u8]>> {
    let mut matches = tags.extras.iter().filter(|(k, _)| k == id);
    let body = matches.next().map(|(_, b)| b.as_slice());
    if matches.next().is_some() {
        return Err("duplicate archive metadata record".into());
    }
    Ok(body)
}

mod cue;
pub use cue::{export_cue, import_cue, read_cue_track};
pub use operations::{export_application, import_application};

mod broadcast;
mod ffi;
#[allow(dead_code)]
#[path = "../../src/bin/tola/packet.rs"]
mod packet;
pub use broadcast::{broadcast, join_broadcast};
mod hybrid;
pub use hybrid::{HybridQuality, join as join_hybrid, split as split_hybrid};
mod directory;
pub use directory::{index_file,packet_layout};
mod ape;
pub use ape::{export_ape, import_ape, write_ape};
mod live;
pub use live::{LiveDecoder, LiveEncoder, LiveFormat, decode_live, encode_live};

mod attachments;
pub use attachments::{Attachment, edit_attachments, extract_attachment};
mod ogg;
