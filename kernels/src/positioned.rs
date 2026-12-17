use std::fs::File;
use std::io::BufWriter;
use std::io::{self, ErrorKind};
pub(crate) mod indexed_file;
use crate::{Format, Frame, IoResult, wave};
use std::io::Write;
#[cfg(not(tola_file))]
use std::sync::Mutex;
fn invalid(message: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, message)
}

#[cfg(unix)]
pub(crate) fn read_at(file: &File, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(bytes, offset)
}
#[cfg(windows)]
pub(crate) fn read_at(file: &File, mut offset: u64, mut bytes: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        match file.seek_read(bytes, offset) {
            Ok(0) => return Err(io::Error::from(ErrorKind::UnexpectedEof)),
            Ok(n) => {
                offset += n as u64;
                bytes = &mut bytes[n..];
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
// Targets without positioned file reads use decode_to for every stream.
#[cfg(not(any(unix, windows)))]
pub(crate) fn read_at(_: &File, _: u64, _: &mut [u8]) -> io::Result<()> {
    Err(io::Error::from(ErrorKind::Unsupported))
}

struct AtOffset<'a> {
    file: &'a File,
    offset: u64,
}
impl Write for AtOffset<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        #[cfg(unix)]
        let result = {
            use std::os::unix::fs::FileExt;
            self.file.write_at(bytes, self.offset)
        };
        #[cfg(windows)]
        let result = {
            use std::os::windows::fs::FileExt;
            self.file.seek_write(bytes, self.offset)
        };
        #[cfg(not(any(unix, windows)))]
        let result: io::Result<usize> = {
            let _ = (self.file, bytes);
            Err(io::Error::from(ErrorKind::Unsupported))
        };
        let n = result?;
        self.offset += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Job {
    mode: u8,
    crc: u32,
    offset: u64,
    length: usize,
    samples: usize,
}
struct Scanner {
    offset: u64,
    remaining: u32,
}
impl Scanner {
    fn next(&mut self, input: &File, input_len: u64, format: Format) -> io::Result<Option<Job>> {
        if self.remaining == 0 {
            if self.offset != input_len {
                return Err(invalid("trailing blocks"));
            }
            return Ok(None);
        }
        let mut h = [0u8; 9];
        read_at(input, self.offset, &mut h)?;
        let samples = (self.remaining as usize).min(Frame::BLOCK_FRAMES);
        let raw_len = samples * format.stride();
        let (mode, length, crc) = Frame::parse_block_header(&h, raw_len).map_err(invalid)?;
        let offset = self
            .offset
            .checked_add(9)
            .ok_or_else(|| invalid("invalid file offset"))?;
        self.offset = offset
            .checked_add(length as u64)
            .filter(|&v| v <= input_len)
            .ok_or_else(|| invalid("truncated compressed stream"))?;
        let job = Job {
            mode,
            crc,
            offset,
            length,
            samples,
        };
        self.remaining -= samples as u32;
        Ok(Some(job))
    }
}

#[cfg(windows)]
pub(crate) fn independent(file: &File, access: u32) -> Option<File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, RawHandle};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn ReOpenFile(h: RawHandle, access: u32, share: u32, flags: u32) -> RawHandle;
    }
    // SAFETY: the borrowed file outlives ReOpenFile. A successful call returns a new owned handle.
    const FILE_SHARE_READ_WRITE_DELETE: u32 = 1 | 2 | 4;
    let handle = unsafe {
        ReOpenFile(
            file.as_raw_handle(),
            access,
            FILE_SHARE_READ_WRITE_DELETE,
            0,
        )
    };
    if handle as isize == -1 {
        None
    } else {
        Some(unsafe { File::from_raw_handle(handle) })
    }
}
