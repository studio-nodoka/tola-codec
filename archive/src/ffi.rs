//! Player and archive C ABI. The ownership and callback contracts are in include/tola.h.
use super::{AnyResult, Recording, Sample};
use std::{
    cell::RefCell,
    ffi::{CStr, CString, c_char, c_void},
    io::{self, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
};

thread_local! {static LAST:RefCell<CString>=RefCell::new(CString::default());}
fn checked<T>(failure: T, op: impl FnOnce() -> AnyResult<T>) -> T {
    let message = match catch_unwind(AssertUnwindSafe(op)) {
        Ok(Ok(result)) => return result,
        Ok(Err(e)) => e.to_string(),
        Err(_) => "TOLA operation panicked".to_owned(),
    };
    LAST.with(|s| *s.borrow_mut() = CString::new(message.replace('\0', " ")).unwrap());
    failure
}
#[unsafe(no_mangle)]
pub extern "C" fn tola_abi_version() -> u32 {
    3
}
#[unsafe(no_mangle)]
pub extern "C" fn tola_last_error() -> *const c_char {
    LAST.with(|s| s.borrow().as_ptr())
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_open_utf8(path: *const c_char) -> *mut Recording {
    checked(ptr::null_mut(), || {
        if path.is_null() {
            return Err("null path".into());
        }
        // Caller supplies a terminated UTF-8 pathname.
        let path = unsafe { CStr::from_ptr(path) }.to_str()?;
        Ok(Box::into_raw(Box::new(Recording::open(path)?)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_close(handle: *mut Recording) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) })
    }
}
#[repr(C)]
pub struct Info {
    frames: u64,
    rate: u32,
    mask: u32,
    comments: u32,
    records: u32,
    valid_bits: u16,
    channels: u16,
    width: u8,
    float_pcm: u8,
    profile: u8,
    packed_dsd: u8,
    compression: u8,
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_get_info(handle: *const Recording, out: *mut Info) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_ref() }.ok_or("null handle")?;
        if out.is_null() {
            return Err("null info".into());
        }
        let f = r.format();
        unsafe {
            out.write(Info {
                frames: r.frames(),
                rate: f.rate,
                mask: r.channel_mask(),
                comments: r.comments().len().try_into()?,
                records: r.records().len().try_into()?,
                valid_bits: r.sample().valid_bits(f.width),
                channels: f.channels,
                width: f.width,
                float_pcm: u8::from(r.sample() == Sample::Float),
                profile: r.profile() as u8,
                packed_dsd: u8::from(r.sample() == Sample::Dsd),
                compression: r.compression() as u8,
            })
        };
        Ok(0)
    })
}
#[repr(C)]
pub struct View {
    data: *const u8,
    size: usize,
}
fn view(bytes: &[u8]) -> View {
    View {
        data: bytes.as_ptr(),
        size: bytes.len(),
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_get_comment(
    handle: *const Recording,
    index: u32,
    out: *mut View,
) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let text = r
            .comments()
            .get(index as usize)
            .ok_or("comment index out of range")?;
        if out.is_null() {
            return Err("null view".into());
        }
        unsafe { out.write(view(text.as_bytes())) };
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_get_record(
    handle: *const Recording,
    index: u32,
    id: *mut u8,
    out: *mut View,
) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let (key, data) = r
            .records()
            .get(index as usize)
            .ok_or("metadata index out of range")?;
        if out.is_null() || id.is_null() {
            return Err("null metadata output".into());
        }
        unsafe {
            ptr::copy_nonoverlapping(key.as_ptr(), id, 4);
            out.write(view(data));
        }
        Ok(0)
    })
}
type Pcm = extern "C" fn(*mut c_void, *const u8, usize) -> i32;
struct Callback {
    pcm: Pcm,
    context: *mut c_void,
}
impl Write for Callback {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        if (self.pcm)(self.context, b.as_ptr(), b.len()) != 0 {
            return Err(io::Error::other("playback callback stopped"));
        }
        Ok(b.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_read_range(
    handle: *mut Recording,
    first: u64,
    count: u64,
    pcm: Option<Pcm>,
    context: *mut c_void,
) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_mut() }.ok_or("null handle")?;
        r.read_range(
            first,
            count,
            Callback {
                pcm: pcm.ok_or("null PCM callback")?,
                context,
            },
        )?;
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_decode(
    handle: *mut Recording,
    pcm: Option<Pcm>,
    context: *mut c_void,
) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_mut() }.ok_or("null handle")?;
        r.decode_to(Callback {
            pcm: pcm.ok_or("null PCM callback")?,
            context,
        })?;
        Ok(0)
    })
}

/// Callback context is an opaque address supplied by the host. It must remain
/// valid and safe for use by the decoder thread until finish or close returns.
struct LiveSink {
    pcm: Pcm,
    context: usize,
}
impl Write for LiveSink {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        Callback {
            pcm: self.pcm,
            context: self.context as *mut c_void,
        }
        .write(b)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
type FormatCallback = extern "C" fn(*mut c_void, u32, u16, u8, u16, u8, u32) -> i32;
#[unsafe(no_mangle)]
pub extern "C" fn tola_live_open(
    pcm: Option<Pcm>,
    format: Option<FormatCallback>,
    context: *mut c_void,
) -> *mut super::LiveDecoder {
    checked(ptr::null_mut(), || {
        let context = context as usize;
        let sink = LiveSink {
            pcm: pcm.ok_or("missing PCM callback")?,
            context,
        };
        let decoder = super::LiveDecoder::open(sink, move |f| {
            if let Some(cb) = format
                && cb(
                    context as *mut c_void,
                    f.audio.rate,
                    f.audio.channels,
                    f.audio.width,
                    f.sample.valid_bits(f.audio.width),
                    u8::from(f.sample == Sample::Float),
                    f.mask,
                ) != 0
            {
                return Err(io::Error::other("format callback stopped"));
            }
            Ok(())
        })?;
        Ok(Box::into_raw(Box::new(decoder)))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_live_push(
    h: *mut super::LiveDecoder,
    bytes: *const u8,
    n: usize,
) -> i32 {
    checked(-1, || {
        let h = unsafe { h.as_mut() }.ok_or("null live handle")?;
        if n != 0 {
            if bytes.is_null() || n > isize::MAX as usize {
                return Err("invalid live fragment".into());
            }
            h.push(unsafe { std::slice::from_raw_parts(bytes, n) })?;
        }
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_live_finish(h: *mut super::LiveDecoder, frames: *mut u64) -> i32 {
    checked(-1, || {
        if h.is_null() {
            return Err("null live handle".into());
        }
        let count = unsafe { Box::from_raw(h) }.finish()?;
        if !frames.is_null() {
            unsafe { frames.write(count) }
        }
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_live_close(h: *mut super::LiveDecoder) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) })
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_read_dsd(
    handle: *mut Recording,
    first: u64,
    count: u64,
    pcm: Option<Pcm>,
    context: *mut c_void,
) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_mut() }.ok_or("null handle")?;
        r.read_dsd(
            first,
            count,
            Callback {
                pcm: pcm.ok_or("missing DSD callback")?,
                context,
            },
        )?;
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_get_dsd_samples(handle: *const Recording, out: *mut u64) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_ref() }.ok_or("null handle")?;
        let n = r.dsd_samples().ok_or("expected native DSD")?;
        if out.is_null() {
            return Err("null sample count".into());
        }
        unsafe { out.write(n) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_verify_adaptive_dsd(handle: *mut Recording) -> i32 {
    checked(-1, || {
        let rec = unsafe { handle.as_mut() }.ok_or("null handle")?;
        rec.verify_adaptive_dsd()?;
        Ok(0)
    })
}

unsafe fn owned_path(s: *const c_char) -> AnyResult<std::path::PathBuf> {
    if s.is_null() {
        return Err("missing file path".into());
    }
    Ok(std::path::PathBuf::from(
        unsafe { CStr::from_ptr(s) }.to_str()?,
    ))
}
fn workers(n: u32) -> Option<usize> {
    (n != 0).then_some(n as usize)
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_encode_file(
    src: *const c_char,
    dst: *const c_char,
    flags: u32,
    threads: u32,
) -> i32 {
    checked(-1, || {
        if flags & !31 != 0 {
            return Err("unknown archive option".into());
        }
        let options = super::ArchiveOptions {
            preset: match flags & 9 {
                0 => super::Preset::Standard,
                1 => super::Preset::Archive,
                8 => super::Preset::Fast,
                _ => return Err("Fast and Archive are mutually exclusive".into()),
            },
            seal: flags & 2 != 0,
            verify: flags & 4 != 0,
            threads: workers(threads),
        };
        let src = unsafe { owned_path(src)? };
        let dst = unsafe { owned_path(dst)? };
        if flags & 16 != 0 {
            super::adaptive_dsd::archive(src, dst, &options)?;
        } else {
            super::archive(src, dst, &options)?;
        }
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_restore_file(
    src: *const c_char,
    dst: *const c_char,
    threads: u32,
) -> i32 {
    checked(-1, || {
        super::restore_with_threads(
            unsafe { owned_path(src)? },
            unsafe { owned_path(dst)? },
            workers(threads),
        )?;
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn tola_encoder_open(
    rate: u32,
    channels: u16,
    width: u8,
    valid_bits: u16,
    float_pcm: u8,
    mask: u32,
    threads: u32,
    output: Option<Pcm>,
    context: *mut c_void,
) -> *mut super::LiveEncoder {
    checked(ptr::null_mut(), || {
        let sample = match float_pcm {
            0 => Sample::Integer(valid_bits),
            1 if valid_bits == u16::from(width) * 8 => Sample::Float,
            _ => return Err("invalid PCM sample description".into()),
        };
        sample.validate(width)?;
        if rate == 0 || !(1..=256).contains(&channels) || mask.count_ones() > u32::from(channels) {
            return Err("invalid live input layout".into());
        }
        let format = super::LiveFormat {
            audio: super::Format {
                channels,
                width,
                rate,
            },
            sample,
            mask,
        };
        let sink = LiveSink {
            pcm: output.ok_or("missing encoded output callback")?,
            context: context as usize,
        };
        Ok(Box::into_raw(Box::new(
            super::LiveEncoder::open(format, sink, workers(threads))?,
        )))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_encoder_push(
    h: *mut super::LiveEncoder,
    bytes: *const u8,
    n: usize,
) -> i32 {
    checked(-1, || {
        let h = unsafe { h.as_mut() }.ok_or("null encoder")?;
        if n != 0 {
            if bytes.is_null() || n > isize::MAX as usize {
                return Err("invalid PCM fragment".into());
            }
            h.push(unsafe { std::slice::from_raw_parts(bytes, n) })?;
        }
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_encoder_finish(h: *mut super::LiveEncoder) -> i32 {
    checked(-1, || {
        if h.is_null() {
            return Err("null encoder".into());
        }
        unsafe { Box::from_raw(h) }.finish()?;
        Ok(0)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_encoder_close(h: *mut super::LiveEncoder) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

type StreamRead = extern "C" fn(*mut c_void, *mut u8, usize) -> isize;
type StreamSeek = extern "C" fn(*mut c_void, u64) -> i32;
struct StreamInput {
    read: StreamRead,
    seek: Option<StreamSeek>,
    context: *mut c_void,
}
impl io::Read for StreamInput {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = (self.read)(self.context, buf.as_mut_ptr(), buf.len());
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= buf.len())
            .ok_or_else(|| io::Error::other("Ogg input read failed"))
    }
}
impl io::Seek for StreamInput {
    fn seek(&mut self, pos: io::SeekFrom) -> io::Result<u64> {
        if let io::SeekFrom::Start(at) = pos
            && self.seek.is_some_and(|f| f(self.context, at) == 0)
        {
            return Ok(at);
        }
        Err(io::Error::other("Ogg input seek failed"))
    }
}
pub struct OggRecording(super::ogg::Playback<StreamInput>);
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_ogg_open(
    read: Option<StreamRead>,
    seek: Option<StreamSeek>,
    context: *mut c_void,
    out: *mut Info,
) -> *mut OggRecording {
    checked(ptr::null_mut(), || {
        let out = unsafe { out.as_mut() }.ok_or("null format output")?;
        let r = super::ogg::Playback::open(StreamInput {
            read: read.ok_or("missing read callback")?,
            seek,
            context,
        })?;
        let h = &r.header;
        *out = Info {
            frames: r.frames,
            rate: h.audio.rate,
            mask: h.mask,
            comments: 0,
            records: 0,
            valid_bits: h.sample.valid_bits(h.audio.width),
            channels: h.audio.channels,
            width: h.audio.width,
            float_pcm: (h.sample == Sample::Float) as u8,
            profile: h.profile as u8,
            packed_dsd: 0,
            compression: h.compression() as u8,
        };
        Ok(Box::into_raw(Box::new(OggRecording(r))))
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_ogg_read_at(
    handle: *mut OggRecording,
    first: u64,
    pcm: Option<Pcm>,
    context: *mut c_void,
) -> i32 {
    checked(-1, || {
        let r = unsafe { handle.as_mut() }.ok_or("null Ogg recording")?;
        let mut sink = Callback {
            pcm: pcm.ok_or("missing PCM callback")?,
            context,
        };
        Ok(r.0
            .read_at(first, |bytes| Ok(sink.write_all(bytes)?))?
            .try_into()?)
    })
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tola_ogg_close(handle: *mut OggRecording) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}
