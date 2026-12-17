use super::*;
#[cfg_attr(tola_native, path = "fast_huff/paired_native.rs")]
#[cfg_attr(not(target_arch = "x86_64"), path = "fast_huff/paired_portable.rs")]
pub(crate) mod paired;

fn bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    { is_x86_feature_detected!("bmi2") }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

use std::ffi::c_void;
use zstd_sys as zs;
unsafe extern "C" {
    fn HUF_compress4X_repeat(
        dst: *mut c_void,
        cap: usize,
        src: *const c_void,
        n: usize,
        max: u32,
        log: u32,
        wk: *mut c_void,
        wks: usize,
        tab: *mut usize,
        repeat: *mut i32,
        flags: i32,
    ) -> usize;
    fn HUF_decompress4X_hufOnly_wksp(
        tab: *mut u32,
        dst: *mut c_void,
        n: usize,
        src: *const c_void,
        len: usize,
        wk: *mut c_void,
        wks: usize,
        flags: i32,
    ) -> usize;
}
// Nearly all scale and escape streams need at most two length bytes.
fn put_len(n: usize, out: &mut Vec<u8>) {
    if n < 65535 {
        out.extend_from_slice(&(n as u16).to_le_bytes());
    } else {
        out.extend_from_slice(&u16::MAX.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
    }
}
fn get_len(p: &mut &[u8]) -> Result<usize> {
    let n = u16::from_le_bytes(take(p, 2)?.try_into().unwrap());
    if n < u16::MAX { return Ok(usize::from(n)); }
    let n = u32::from_le_bytes(take(p, 4)?.try_into().unwrap()) as usize;
    if n < 65535 { return Err("noncanonical section size"); }
    Ok(n)
}
fn section(x: &[u8], out: &mut Vec<u8>) {
    put_len(x.len(), out);
    out.extend(x);
}
fn fetch<'a>(p: &mut &'a [u8]) -> Result<&'a [u8]> {
    let n = get_len(p)?;
    take(p, n)
}
thread_local! {
 static ENC:std::cell::RefCell<(Vec<u64>,Vec<usize>,Vec<u8>)>=std::cell::RefCell::new((vec![0;2048],vec![0;257],Vec::new()));
 static DEC:std::cell::RefCell<(Vec<u64>,Vec<u32>)>=std::cell::RefCell::new((vec![0;2048],vec![0;4097]));
}
fn compress(src: &[u8], out: &mut Vec<u8>) {
    ENC.with_borrow_mut(|(w, ct, dst)| {
        let mut repeat = 0;
        dst.resize(src.len() + 400, 0);
        let n = if src.len() < 32 {
            0
        } else {
            unsafe {
                HUF_compress4X_repeat(
                    dst.as_mut_ptr().cast(),
                    dst.len(),
                    src.as_ptr().cast(),
                    src.len(),
                    255,
                    11,
                    w.as_mut_ptr().cast(),
                    w.len() * 8,
                    ct.as_mut_ptr(),
                    &mut repeat,
                    i32::from(bmi2()),
                )
            }
        };
        if n > 0 && n < src.len() && unsafe { zs::ZSTD_isError(n) } == 0 {
            if n == 1 {
                dst[0] = src[0];
            }
            section(&dst[..n], out);
        } else {
            section(src, out);
        }
    });
}
fn decompress(p: &mut &[u8], size: usize) -> Result<Vec<u8>> {
    let src = fetch(p)?;
    if src.len() == size {
        return Ok(src.to_vec());
    }
    if src.len() == 1 && size > 1 {
        return Ok(vec![src[0]; size]);
    }
    if src.is_empty() || src.len() >= size {
        return Err("bad prefix section");
    }
    DEC.with_borrow_mut(|(w, dt)| {
        let mut buf = vec![0; size];
        dt[0] = 12 * 0x01000001;
        let n = unsafe {
            HUF_decompress4X_hufOnly_wksp(
                dt.as_mut_ptr(),
                buf.as_mut_ptr().cast(),
                buf.len(),
                src.as_ptr().cast(),
                src.len(),
                w.as_mut_ptr().cast(),
                w.len() * 8,
                i32::from(bmi2()),
            )
        };
        if n != size {
            return Err("prefix decode failed");
        }
        Ok(buf)
    })
}
