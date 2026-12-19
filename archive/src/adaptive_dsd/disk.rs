//! Ordered, bounded Windows DSF output. Each 8192-byte strip begins
//! 92 bytes into a page because of the DSF header. Issue whole pages by
//! retaining the last 92 bytes for the next strip in that same time range.
//! Only the first range starts with the header. Finish the other boundaries
//! after all asynchronous writes have completed.
use std::cell::UnsafeCell;
use std::{
    ffi::c_void,
    fs::File,
    io,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
};
type H = *mut c_void;
const GENERIC_WRITE: u32 = 0x40000000;
const FILE_FLAG_OVERLAPPED: u32 = 0x40000000;
const SHARE_READ_WRITE_DELETE: u32 = 7;
const ERROR_IO_PENDING: i32 = 997;
// Win32 OVERLAPPED on little-endian x86-64. The two offset DWORDs
// have the same position and representation as this u64.

#[repr(C)]
struct Op {
    status: usize,
    count: usize,
    pos: u64,
    event: H,
}
unsafe extern "system" {
    fn ReOpenFile(f: H, access: u32, share: u32, flags: u32) -> H;
    fn CreateEventW(sa: H, manual: i32, initial: i32, name: *const u16) -> H;
    fn GetOverlappedResult(f: H, op: *mut Op, bytes: *mut u32, wait: i32) -> i32;
    fn WriteFile(f: H, data: *const u8, n: u32, sent: *mut u32, op: *mut Op) -> i32;
}
#[repr(align(4096))]
struct Buffer([u8; 8192]);
// Once submitted, Windows reads the data and writes the operation
// status. The boxed slots and buffers are stable until finish returns.
// A slot is drained before reuse and all slots are drained on drop.
struct Slot {
    buf: Box<Buffer>,
    op: UnsafeCell<Op>,
    _event: OwnedHandle,
    busy: bool,
}
struct Ring {
    file: OwnedHandle,
    lanes: Box<[Slot]>,
    cur: usize,
}
impl Slot {
    fn finish(&mut self, file: H) -> io::Result<()> {
        if self.busy {
            let mut done = 0;
            let ok = unsafe { GetOverlappedResult(file, self.op.get(), &mut done, 1) };
            self.busy = false;
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            if done != 8192 {
                return Err(io::ErrorKind::WriteZero.into());
            }
        }
        Ok(())
    }
}
impl Drop for Ring {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}
impl Ring {
    fn open(f: &File, n: usize) -> io::Result<Self> {
        let h = unsafe {
            ReOpenFile(
                f.as_raw_handle(),
                GENERIC_WRITE,
                SHARE_READ_WRITE_DELETE,
                FILE_FLAG_OVERLAPPED,
            )
        };
        if h as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        let file = unsafe { OwnedHandle::from_raw_handle(h) };
        let mut lanes = Vec::with_capacity(n);
        for _ in 0..n {
            let event = unsafe { CreateEventW(std::ptr::null_mut(), 1, 0, std::ptr::null()) };
            if event.is_null() {
                return Err(io::Error::last_os_error());
            }
            let op = Op {
                status: 0,
                count: 0,
                pos: 0,
                event,
            };
            lanes.push(Slot {
                buf: Box::new(Buffer([0; 8192])),
                op: UnsafeCell::new(op),
                _event: unsafe { OwnedHandle::from_raw_handle(event) },
                busy: false,
            });
        }
        Ok(Self {
            file,
            lanes: lanes.into_boxed_slice(),
            cur: 0,
        })
    }
    fn finish(&mut self) -> io::Result<()> {
        let mut result = Ok(());
        // Always wait for every outstanding operation, even after a
        // failed write. Keep the first error for the caller.
        for s in &mut self.lanes {
            result = result.and(s.finish(self.file.as_raw_handle()));
        }
        result
    }
    fn push(&mut self, offset: u64, prev: &mut [u8; 92], l: &[u8], r: &[u8]) -> io::Result<()> {
        let f = self.file.as_raw_handle();
        let i = self.cur;
        self.cur = (i + 1) % self.lanes.len();
        let s = &mut self.lanes[i];
        s.finish(f)?;
        let data = &mut s.buf.0;
        data[..92].copy_from_slice(prev);
        data[92..4188].copy_from_slice(l);
        data[4188..].copy_from_slice(&r[..4004]);
        prev.copy_from_slice(&r[4004..]);
        s.op.get_mut().pos = offset;
        let ok = unsafe { WriteFile(f, data.as_ptr(), 8192, std::ptr::null_mut(), s.op.get()) };
        if ok == 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(ERROR_IO_PENDING) {
                return Err(err);
            }
        }
        s.busy = true;
        Ok(())
    }
}
pub struct Strips {
    ring: Ring,
    carry: Vec<[u8; 92]>,
    end: Vec<u64>,
}
impl Strips {
    pub fn new(f: &File, full: usize, h: &[u8; 92]) -> io::Result<Self> {
        f.set_len((full * super::BLOCK) as u64)?;
        let mut carry = vec![[0; 92]; full.min(super::CHAINS) * 16];
        carry[0] = *h;
        Ok(Self {
            ring: Ring::open(f, 4)?,
            end: vec![0; carry.len()],
            carry,
        })
    }
    pub fn send(&mut self, j: usize, k: usize, pos: u64, l: &[u8], r: &[u8]) -> io::Result<()> {
        let id = j % super::CHAINS * 16 + k;
        self.end[id] = pos + 8192 - 92;
        self.ring.push(pos - 92, &mut self.carry[id], l, r)
    }
    pub fn flush(mut self, dst: &mut (impl io::Write + io::Seek)) -> io::Result<()> {
        self.ring.finish()?;
        drop(self.ring);
        for (&pos, buf) in self.end.iter().zip(&self.carry) {
            dst.seek(io::SeekFrom::Start(pos))?;
            dst.write_all(buf)?;
        }
        dst.flush()
    }
}
