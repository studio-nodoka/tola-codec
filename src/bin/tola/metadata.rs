use super::{
    AnyResult,
    library::{Cue, Picture},
    read_u32,
};
use std::io::{Read, Write};

pub const LIMIT: usize = 64 * 1024 * 1024;
const MAX_FIELDS: usize = 65_536;

/// Leading .tola records. Use `add_tag` for comments and retain unknown
/// records when copying a header to a new file.
#[derive(Default)]
pub struct Metadata {
    pub fields: Vec<String>,
    pub extras: Vec<([u8; 4], Vec<u8>)>,
    vendor: Option<String>,
}

fn field(s: &str) -> AnyResult<()> {
    let (key, _) = s.split_once('=').ok_or("expected a KEY=VALUE tag")?;
    if key.is_empty() || !key.bytes().all(|b| (0x20..=0x7e).contains(&b)) {
        return Err("invalid comment field name".into());
    }
    Ok(())
}

fn sized<'a>(src: &mut &'a [u8]) -> AnyResult<&'a [u8]> {
    let len = read_u32(src)? as usize;
    Ok(src.split_off(..len).ok_or("truncated metadata field")?)
}

fn write_sized(dst: &mut Vec<u8>, data: &[u8]) -> AnyResult<()> {
    if dst.len() + data.len() + 4 > LIMIT {
        return Err("metadata exceeds 64 MiB".into());
    }
    dst.extend((data.len() as u32).to_le_bytes());
    dst.extend(data);
    Ok(())
}

pub fn validate_id3(data: &[u8]) -> AnyResult<()> {
    if data.len() < 10
        || &data[..3] != b"ID3"
        || !(3..=4).contains(&data[3])
        || data[4] == 255
        || data[6..10].iter().any(|&b| b >= 128)
    {
        return Err("expected one complete ID3v2.3 or ID3v2.4 tag".into());
    }
    let size = data[6..10]
        .iter()
        .fold(0usize, |len, &b| (len << 7) | usize::from(b));
    let footer = data[3] == 4 && data[5] & 16 != 0;
    if size + 10 + if footer { 10 } else { 0 } != data.len()
        || (footer
            && (&data[data.len() - 10..data.len() - 7] != b"3DI"
                || data[data.len() - 7..] != data[3..10]))
    {
        return Err("ID3 size or footer mismatch".into());
    }
    Ok(())
}

impl Metadata {
    pub fn add_tag(&mut self, value: &str) -> AnyResult<()> {
        field(value)?;
        if self.fields.len() >= MAX_FIELDS {
            return Err("too many comments".into());
        }
        self.fields.push(value.to_owned());
        Ok(())
    }

    pub fn replace(&mut self, id: [u8; 4], data: Vec<u8>) -> AnyResult<()> {
        Self::validate(id, &data)?;
        self.extras.retain(|(key, _)| key != &id);
        self.extras.push((id, data));
        Ok(())
    }

    pub fn add_picture(&mut self, data: Vec<u8>) -> AnyResult<()> {
        let role = Picture::read(&data)?.role;
        if self.extras.len() >= MAX_FIELDS
            || matches!(role, 1 | 2)
                && self
                    .extras
                    .iter()
                    .any(|(id, b)| id == b"PICT" && b.starts_with(&role.to_be_bytes()))
        {
            return Err("duplicate icon or too many metadata records".into());
        }
        self.extras.push((*b"PICT", data));
        Ok(())
    }

    pub fn padding(&mut self, n: usize) -> AnyResult<()> {
        if n > LIMIT - 8 {
            return Err("padding exceeds metadata limit".into());
        }
        self.extras.retain(|(id, _)| id != b"PADD");
        if n != 0 {
            self.extras.push((*b"PADD", vec![0; n]));
        }
        Ok(())
    }

    pub fn fit_padding(&mut self, original: usize) -> AnyResult<()> {
        self.extras.retain(|(id, _)| id != b"PADD");
        let used = self.bytes()?.len();
        if let Some(n) = original.checked_sub(used + 8) {
            self.extras.push((*b"PADD", vec![0; n]));
        }
        Ok(())
    }

    pub fn check_cue_length(&self, frames: u64) -> AnyResult<()> {
        if let Some((_, body)) = self.extras.iter().find(|(id, _)| id == b"CUES") {
            if Cue::read(body)?.leadout > frames {
                return Err("cue sheet exceeds recording length".into());
            }
        }
        Ok(())
    }

    fn validate(id: [u8; 4], data: &[u8]) -> AnyResult<()> {
        if &id==b"XMET" && (data.len()!=16 || u64::from_le_bytes(data[8..].try_into()?)<44) {
            return Err("invalid external metadata descriptor".into());
        }
        if &id==b"PMD5" && data.len()!=16 || &id==b"STAT" && data.len()!=24 {return Err("invalid stored recording statistics".into());}
        if &id==b"SEEK" {
            if data.len()%24!=0 || data.len()/24>65536{return Err("invalid user seek table length".into())}
            let mut prev=None;
            for r in data.chunks_exact(24) {
                let key=u64::from_le_bytes(r[..8].try_into()?);
                let start=u64::from_le_bytes(r[8..16].try_into()?);
                if prev.is_some_and(|p|key<p || key==p && key!=u64::MAX) || start>key || key==u64::MAX && r!=[255;24] {return Err("invalid user seek point".into());}
                prev=Some(key);
            }
        }
        if id == *b"ID3 " {
            validate_id3(data)?;
        }
        if id == *b"COVR"
            && !data.starts_with(b"\x89PNG\r\n\x1a\n")
            && !data.starts_with(&[255, 216, 255])
        {
            return Err("expected JPEG or PNG cover art".into());
        }
        Ok(())
    }

    pub fn read(mut src: &[u8]) -> AnyResult<Self> {
        let mut m = Self::default();
        while !src.is_empty() {
            let mut id = [0; 4];
            src.read_exact(&mut id)?;
            let mut data = sized(&mut src)?;
            if id == *b"VCMT" {
                if m.vendor.is_some() {
                    return Err("duplicate comment block".into());
                }
                m.vendor = Some(std::str::from_utf8(sized(&mut data)?)?.to_owned());
                let count = read_u32(&mut data)? as usize;
                if count > MAX_FIELDS {
                    return Err("too many comments".into());
                }
                for _ in 0..count {
                    m.add_tag(std::str::from_utf8(sized(&mut data)?)?)?;
                }
                if !data.is_empty() {
                    return Err("trailing comment bytes".into());
                }
            } else {
                Self::validate(id, data)?;
                match &id {
                    b"PICT" => {
                        m.add_picture(data.to_vec())?;
                        continue;
                    }
                    b"CUES" => {
                        Cue::read(data)?;
                    }
                    b"PADD" if data.iter().any(|&b| b != 0) => {
                        return Err("invalid tag padding".into());
                    }
                    _ => {}
                }
                if m.extras.len() >= MAX_FIELDS {
                    return Err("too many metadata blocks".into());
                }
                if matches!(&id, b"COVR" | b"ID3 " | b"CUES" | b"PADD" | b"XMET")
                    && m.extras.iter().any(|x| x.0 == id)
                {
                    return Err("duplicate attachment".into());
                }
                m.extras.push((id, data.to_vec()));
            }
        }
        Ok(m)
    }

    pub fn bytes(&self) -> AnyResult<Vec<u8>> {
        if self.extras.len() > MAX_FIELDS {
            return Err("too many metadata records".into());
        }
        let mut out = Vec::new();
        if self.vendor.is_some() || !self.fields.is_empty() {
            let mut body = Vec::new();
            write_sized(
                &mut body,
                self.vendor.as_deref().unwrap_or("TOLA 1.0").as_bytes(),
            )?;
            body.write_all(&(self.fields.len() as u32).to_le_bytes())?;
            for f in &self.fields {
                write_sized(&mut body, f.as_bytes())?;
            }
            out.extend(b"VCMT");
            write_sized(&mut out, &body)?;
        }
        for (id, data) in &self.extras {
            out.extend(id);
            write_sized(&mut out, data)?;
        }
        Ok(out)
    }
}
