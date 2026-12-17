use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
// An indexed SDK range starts with an absolute seek. Avoid moving the
// OS cursor for skipped packet bodies or for stream_position() queries.
pub(crate) struct Jump<'a> {
    file: &'a File,
    at: u64,
}
impl<'a> Jump<'a> {
    pub(crate) fn new(file: &'a File) -> Self {
        Self { file, at: 0 }
    }
}
impl Read for Jump<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use std::os::windows::fs::FileExt;
        let n = self.file.seek_read(buf, self.at)?;
        self.at = self
            .at
            .checked_add(n as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "file position overflow"))?;
        Ok(n)
    }
}
impl Seek for Jump<'_> {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        self.at = match to {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::Current(d) => self.at.checked_add_signed(d),
            SeekFrom::End(d) => self.file.metadata()?.len().checked_add_signed(d),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "range position overflow"))?;
        Ok(self.at)
    }
}
