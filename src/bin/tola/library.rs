//! FLAC-compatible metadata bodies inside TOLA length-delimited records.
use super::{AnyResult, metadata::LIMIT};
use std::io::Read;

fn take<'a>(data: &mut &'a [u8], n: usize) -> AnyResult<&'a [u8]> {
    data.split_off(..n)
        .ok_or_else(|| "truncated metadata record".into())
}

fn number(data: &mut &[u8]) -> AnyResult<u32> {
    Ok(u32::from_be_bytes(take(data, 4)?.try_into()?))
}

fn field<'a>(data: &mut &'a [u8]) -> AnyResult<&'a [u8]> {
    let n = number(data)? as usize;
    take(data, n)
}

pub struct Picture<'a> {
    pub role: u32,
    pub mime: &'a str,
    pub description: &'a str,
    pub data: &'a [u8],
}

impl<'a> Picture<'a> {
    pub fn read(mut body: &'a [u8]) -> AnyResult<Self> {
        let role = number(&mut body)?;
        let mime = std::str::from_utf8(field(&mut body)?)?;
        if !mime.bytes().all(|b| (32..=126).contains(&b)) {
            return Err("invalid picture media type".into());
        }
        let description = std::str::from_utf8(field(&mut body)?)?;
        let dimensions = take(&mut body, 16)?;
        let data = field(&mut body)?;
        if role == 1 {
            let declared = &dimensions[..8];
            let size = [0,0,0,32,0,0,0,32];
            let png = data.starts_with(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR") && data.get(16..24)==Some(&size);
            if !(mime=="-->" && declared==size || mime.eq_ignore_ascii_case("image/png") && png && (declared==size || declared==[0;8])) {
                return Err("file icon must be a 32 by 32 PNG".into());
            }
        }
        if !body.is_empty() {
            return Err("trailing picture data".into());
        }
        Ok(Self {
            role,
            mime,
            description,
            data,
        })
    }

    pub fn make(role: u32, mime: &str, description: &str, data: Vec<u8>) -> AnyResult<Vec<u8>> {
        let size = 32usize
            .checked_add(mime.len())
            .and_then(|s| s.checked_add(description.len()))
            .and_then(|s| s.checked_add(data.len()))
            .filter(|n| *n <= LIMIT)
            .ok_or("picture exceeds metadata limit")?;
        let mut out = Vec::with_capacity(size);
        out.extend(role.to_be_bytes());
        for s in [mime, description] {
            out.extend((s.len() as u32).to_be_bytes());
            out.extend(s.as_bytes());
        }
        if role==1 { out.extend(32u32.to_be_bytes());out.extend(32u32.to_be_bytes());out.extend([0;8]); }
        else {out.extend([0;16]);}
        out.extend((data.len() as u32).to_be_bytes());
        out.extend(data);
        Picture::read(&out)?;
        Ok(out)
    }
}

pub struct Cue {
    pub tracks: Vec<(u8, u64)>,
    pub leadout: u64,
}

impl Cue {
    pub fn read(body: &[u8]) -> AnyResult<Self> {
        Self::visit(body, |_, _, _| {})
    }

    pub fn visit(mut body: &[u8], mut index: impl FnMut(u8, u8, u64)) -> AnyResult<Self> {
        let header = take(&mut body, 396)?;
        let catalog = &header[..128];
        let end = catalog
            .iter()
            .position(|&v| v == 0)
            .unwrap_or(catalog.len());
        if !catalog[..end].iter().all(|c| (32..=126).contains(c))
            || catalog[end..].iter().any(|&c| c != 0)
            || header[136] & 0x7f != 0
            || header[137..395].iter().any(|&c| c != 0)
        {
            return Err("invalid cue sheet header".into());
        }
        let cd = header[136] == 0x80;
        let leadin = u64::from_be_bytes(header[128..136].try_into()?);
        let count = header[395];
        if count == 0 || cd && (count > 100 || leadin < 88200 || leadin % 588 != 0) {
            return Err("invalid cue sheet track count or CD lead-in".into());
        }
        let mut tracks = Vec::new();
        let mut seen = [false; 256];
        let mut last_position = 0;
        for i in 0..count {
            let track = take(&mut body, 36)?;
            let offset = u64::from_be_bytes(track[..8].try_into()?);
            let id = track[8];
            let indices = track[35];
            let last = i == count - 1;
            if seen[id as usize]
                || id == 0
                || track[21] & 63 != 0
                || track[22..35].iter().any(|&b| b != 0)
                || offset < last_position
                || cd && (offset % 588 != 0 || !last && (id > 99 || indices > 100))
                || last && (id != if cd { 170 } else { 255 } || indices != 0)
                || !last && (id == if cd { 170 } else { 255 } || indices == 0)
            {
                return Err("invalid cue track".into());
            }
            seen[id as usize] = true;
            last_position = offset;
            if last {
                if !body.is_empty() {
                    return Err("trailing cue sheet data".into());
                }
                return Ok(Self {
                    tracks,
                    leadout: offset,
                });
            }
            tracks.push((id, offset));
            let mut first = 0;
            for j in 0..indices {
                let idx = take(&mut body, 12)?;
                let relative = u64::from_be_bytes(idx[..8].try_into()?);
                let position = offset
                    .checked_add(relative)
                    .ok_or("cue position overflow")?;
                if j == 0 {
                    first = idx[8];
                }
                if first > 1
                    || first.checked_add(j) != Some(idx[8])
                    || idx[9..].iter().any(|&b| b != 0)
                    || position < last_position
                    || cd && relative % 588 != 0
                {
                    return Err("invalid cue index point".into());
                }
                index(id, idx[8], position);
                last_position = position;
            }
        }
        Err("cue sheet has no lead-out".into())
    }
}

pub fn read_attachment(path: &std::ffi::OsStr) -> AnyResult<Vec<u8>> {
    let mut f = super::paths::open_input(path)?;
    let n = usize::try_from(f.metadata()?.len())?;
    if n > LIMIT {
        return Err("attachment exceeds metadata limit".into());
    }
    let mut body = vec![0; n];
    f.read_exact(&mut body)?;
    Ok(body)
}
