//! Seekable post-audio metadata. Listing costs one fixed-size read per record.
use super::*;
use std::path::PathBuf;

pub struct Attachment {
    pub kind: [u8; 4],
    pub size: u64,
    pub digest: blake3::Hash,
    offset: u64,
}

fn copy_exact(src: &mut impl Read, dst: &mut impl Write, n: u64) -> AnyResult<()> {
    if io::copy(&mut src.take(n), dst)? != n {
        return Err("short attachment input".into());
    }
    Ok(())
}
impl Recording {
    fn collection_bounds(&self) -> AnyResult<(u64, u64)> {
        let end = self.file.metadata()?.len();
        Ok((self.header.audio_end(self.start, end)?, end))
    }
    fn walk_attachments(
        &mut self,
        mut visit: impl FnMut(&mut File, usize, &Attachment) -> AnyResult<()>,
    ) -> AnyResult<()> {
        let (mut pos, end) = self.collection_bounds()?;
        let mut index = 0;
        while pos < end {
            let mut head = [0; 44];
            self.file.seek(SeekFrom::Start(pos))?;
            self.file.read_exact(&mut head)?;
            let size = u64::from_le_bytes(head[4..12].try_into()?);
            let offset = pos.checked_add(44).ok_or("attachment offset overflow")?;
            pos = offset
                .checked_add(size)
                .filter(|n| *n <= end)
                .ok_or("attachment exceeds collection")?;
            visit(
                &mut self.file,
                index,
                &Attachment {
                    kind: head[..4].try_into()?,
                    size,
                    offset,
                    digest: blake3::Hash::from_bytes(head[12..].try_into()?),
                },
            )?;
            index += 1;
        }
        Ok(())
    }
    pub fn list_attachments(
        &mut self,
        mut visit: impl FnMut(usize, &Attachment) -> AnyResult<()>,
    ) -> AnyResult<()> {
        self.walk_attachments(|_, i, a| visit(i, a))
    }
    pub fn read_attachment(&mut self, index: usize, mut sink: impl Write) -> AnyResult<()> {
        let mut found = false;
        self.walk_attachments(|file, i, a| {
            if i == index {
                a.copy_verified(file, &mut sink)?;
                found = true;
            }
            Ok(())
        })?;
        if !found {
            return Err("attachment index out of range".into());
        }
        Ok(())
    }
    pub fn verify_attachments(&mut self) -> AnyResult<()> {
        self.walk_attachments(|f, _, a| a.copy_verified(f, &mut io::sink()))
    }
}
impl Attachment {
    fn copy_verified(&self, file: &mut File, out: &mut impl Write) -> AnyResult<()> {
        file.seek(SeekFrom::Start(self.offset))?;
        let mut hash = blake3::Hasher::new();
        copy_hash(file, out, self.size, &mut hash)?;
        if hash.finalize() != self.digest {
            return Err("external attachment digest mismatch".into());
        }
        Ok(())
    }
}
fn copy_hash(
    src: &mut File,
    dst: &mut impl Write,
    mut n: u64,
    hash: &mut blake3::Hasher,
) -> AnyResult<()> {
    let mut buf = [0; 32768];
    while n != 0 {
        let chunk = n.min(buf.len() as u64) as usize;
        src.read_exact(&mut buf[..chunk])?;
        dst.write_all(&buf[..chunk])?;
        hash.update(&buf[..chunk]);
        n -= chunk as u64;
    }
    Ok(())
}
/// Append typed records or remove one external record. The output owns all of
/// its attachments. Directory entries are read without loading artwork.
pub fn edit_attachments(
    src: &Path,
    dst: &Path,
    add: &[([u8; 4], PathBuf)],
    remove: Option<usize>,
) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    rec.file.lock_shared()?;
    let (end, physical) = rec.collection_bounds()?;
    let audio = end - rec.start;
    let mut extra = physical - end;
    if let Some(index) = remove {
        let mut found = false;
        rec.list_attachments(|i, a| {
            if i == index {
                extra -= 44 + a.size;
                found = true;
            }
            Ok(())
        })?;
        if !found {
            return Err("attachment index out of range".into());
        }
    }
    let mut files = Vec::new();
    for (id, path) in add {
        if !id.iter().all(|b| matches!(b, 32..=126)) {
            return Err("attachment type requires four printable ASCII bytes".into());
        }
        let mut file = crate::paths::open_input(path)?;
        file.lock_shared()?;
        let size = file.metadata()?.len();
        // A PICT exchange record is a FLAC picture body, validated before use.
        if id == b"PICT" {
            if size > 0xffffff {
                return Err("external PICT exceeds FLAC block size".into());
            }
            let body = riff::read_part(&mut file, 0, size)?;
            library::Picture::read(&body)?;
            file.rewind()?;
        }
        extra = extra
            .checked_add(44)
            .and_then(|n| n.checked_add(size))
            .ok_or("collection length overflow")?;
        files.push((*id, file, size));
    }
    let sealed = unique(&rec.header.tags, b"EHSH")?.is_some();
    if sealed {
        rec.quick_verify()?;
    }
    // Remember the original extent before replacing the header descriptor.
    let mut old = Recording::from_file({
        let mut f = rec.file.try_clone()?;
        f.rewind()?;
        f
    })?;
    rec.header.tags.extras.retain(|(id, _)| id != b"XMET");
    if extra != 0 {
        let mut extent = audio.to_le_bytes().to_vec();
        extent.extend(extra.to_le_bytes());
        rec.header.tags.replace(*b"XMET", extent)?;
    }
    fresh(dst, |out| {
        rec.header.write(&mut *out)?;
        let start = out.stream_position()?;
        rec.file.seek(SeekFrom::Start(rec.start))?;
        copy_exact(&mut rec.file, out, audio)?;
        old.walk_attachments(|file, i, a| {
            if remove != Some(i) {
                out.write_all(&a.kind)?;
                out.write_all(&a.size.to_le_bytes())?;
                out.write_all(a.digest.as_bytes())?;
                a.copy_verified(file, out)?;
            }
            Ok(())
        })?;
        for (kind, mut file, size) in files {
            out.write_all(&kind)?;
            out.write_all(&size.to_le_bytes())?;
            let at = out.stream_position()?;
            out.write_all(&[0; 32])?;
            let mut hash = blake3::Hasher::new();
            copy_hash(&mut file, out, size, &mut hash)?;
            let back = out.stream_position()?;
            out.seek(SeekFrom::Start(at))?;
            out.write_all(hash.finalize().as_bytes())?;
            out.seek(SeekFrom::Start(back))?;
        }
        if sealed {
            out.seek(SeekFrom::Start(start))?;
            let digest = blake3::Hasher::new().update_reader(&mut *out)?.finalize();
            rec.header
                .tags
                .replace(*b"EHSH", digest.as_bytes().to_vec())?;
            out.rewind()?;
            rec.header.write(out)?;
        }
        Ok(())
    })
}
pub fn extract_attachment(src: &Path, index: usize, dst: &Path) -> AnyResult<()> {
    let mut rec = Recording::open(src)?;
    fresh(dst, |out| rec.read_attachment(index, out))
}
