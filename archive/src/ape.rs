//! Footer-based APEv2 interchange from a standalone tag or tagged media file.
use super::*;
use std::collections::HashSet;
fn word(data: &[u8]) -> u32 {
    u32::from_le_bytes(data[..4].try_into().unwrap())
}
fn tag(f: &mut File) -> AnyResult<Vec<u8>> {
    let mut end = f.seek(SeekFrom::End(0))?;
    if end >= 128 {
        f.seek(SeekFrom::Start(end - 128))?;
        let mut sig = [0; 3];
        f.read_exact(&mut sig)?;
        if sig == *b"TAG" {
            end -= 128;
        }
    }
    let at = end.checked_sub(32).ok_or("missing APEv2 footer")?;
    let foot = riff::read_part(f, at, 32)?;
    let flags = word(&foot[20..]);
    if &foot[..8] != b"APETAGEX"
        || word(&foot[8..]) != 2000
        || flags & !0x80000001 != 0
        || foot[24..] != [0; 8]
    {
        return Err("expected an APEv2 footer".into());
    }
    let size = u64::from(word(&foot[12..]));
    if size < 32 {
        return Err("invalid APEv2 size".into());
    }
    let head = if flags & 0x80000000 != 0 { 32 } else { 0 };
    let body = riff::read_part(
        f,
        end.checked_sub(size + head).ok_or("truncated APEv2 tag")?,
        size + head,
    )?;
    if head != 0
        && (body[..20] != foot[..20]
            || word(&body[20..]) != (flags | 0x20000000)
            || body[24..32] != [0; 8])
    {
        return Err("inconsistent APEv2 header".into());
    }
    Ok(body)
}
pub fn import_ape(
    src: impl AsRef<Path>,
    donor: impl AsRef<Path>,
    dst: impl AsRef<Path>,
) -> AnyResult<()> {
    let mut r = Recording::open(src)?;
    r.file.lock_shared()?;
    let data = tag(&mut crate::paths::open_input(donor)?)?;
    visit_items(&data, |key, flags, value| {
        if flags & 6 == 0 && !key.contains('=') {
            r.header
                .tags
                .fields
                .retain(|s| !s.split_once('=').unwrap().0.eq_ignore_ascii_case(key));
            for v in std::str::from_utf8(value)?.split('\0') {
                r.header.tags.add_tag(&format!("{key}={v}"))?;
            }
        }
        Ok(())
    })?;
    r.header.tags.replace(*b"APE2", data)?;
    operations::copy_with_header(&mut r, dst.as_ref())
}
fn visit_items(
    data: &[u8],
    mut visit: impl FnMut(&str, u32, &[u8]) -> AnyResult<()>,
) -> AnyResult<()> {
    if data.len() < 32 {
        return Err("short APEv2 tag".into());
    }
    let foot = &data[data.len() - 32..];
    let start = if word(&foot[20..]) & 0x80000000 != 0 {
        32
    } else {
        0
    };
    let mut items = data
        .get(start..data.len() - 32)
        .ok_or("short APEv2 items")?;
    let mut keys = HashSet::new();
    for _ in 0..word(&foot[16..]) {
        let (head, rest) = items.split_at_checked(8).ok_or("truncated APEv2 item")?;
        let flags = word(&head[4..]);
        if flags & !7 != 0 || flags & 6 == 6 {
            return Err("invalid APEv2 item flags".into());
        }
        let end = rest
            .iter()
            .position(|b| *b == 0)
            .ok_or("unterminated APEv2 key")?;
        let key = std::str::from_utf8(&rest[..end])?;
        let folded = key.to_ascii_uppercase();
        if !(2..=255).contains(&end)
            || !key.bytes().all(|b| (32..=126).contains(&b))
            || matches!(folded.as_str(), "ID3" | "TAG" | "OGGS" | "MP+")
            || !keys.insert(folded)
        {
            return Err("invalid or duplicate APEv2 key".into());
        }
        let (value, next) = rest[end + 1..]
            .split_at_checked(word(head) as usize)
            .ok_or("truncated APEv2 value")?;
        items = next;
        if flags & 6 == 0 {
            std::str::from_utf8(value)?;
        }
        visit(key, flags, value)?;
    }
    if !items.is_empty() {
        return Err("trailing APEv2 items".into());
    }
    Ok(())
}
pub fn export_ape(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> AnyResult<()> {
    let r = Recording::open(src)?;
    let data = unique(&r.header.tags, b"APE2")?.ok_or("no imported APEv2 tag")?;
    fresh(dst.as_ref(), |out| Ok(out.write_all(data)?))
}

/// Write a standalone APEv2 tag from the current comments. Keep imported binary,
/// external and unrepresentable entries. An ambiguous name is rejected.
pub fn write_ape(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> AnyResult<()> {
    use std::collections::BTreeMap;
    let r = Recording::open(src)?;
    let mut entries = BTreeMap::<String, (String, u32, Vec<u8>)>::new();
    if let Some(saved) = unique(&r.header.tags, b"APE2")? {
        visit_items(saved, |key, flags, bytes| {
            if flags & 6 != 0 || key.contains('=') || flags & 1 != 0 {
                entries.insert(
                    key.to_ascii_uppercase(),
                    (key.to_owned(), flags, bytes.to_vec()),
                );
            }
            Ok(())
        })?;
    }
    let mut text = BTreeMap::<String, (&str, Vec<&str>)>::new();
    for field in r.comments() {
        let (key, value) = field.split_once('=').ok_or("invalid TOLA comment")?;
        let folded = key.to_ascii_uppercase();
        if !(2..=255).contains(&key.len())
            || matches!(folded.as_str(), "ID3" | "TAG" | "OGGS" | "MP+")
        {
            return Err(format!("comment cannot be represented by an APEv2 key: {key}").into());
        }
        text.entry(folded)
            .or_insert_with(|| (key, Vec::new()))
            .1
            .push(value);
    }
    for (folded, (key, fields)) in text {
        let value = fields.join("\0").into_bytes();
        if let Some((_, flags, protected)) = entries.get(&folded) {
            if flags & 6 != 0 || *protected != value {
                return Err(format!("comment conflicts with a preserved APEv2 item: {key}").into());
            }
        } else {
            entries.insert(folded, (key.to_owned(), 0, value));
        }
    }
    let count = u32::try_from(entries.len())?;
    let mut body = Vec::new();
    for (_, (key, flags, value)) in entries {
        if body.len() + 9 + key.len() + value.len() + 64 > metadata::LIMIT {
            return Err("APEv2 export exceeds the attachment limit".into());
        }
        body.extend(u32::try_from(value.len())?.to_le_bytes());
        body.extend(flags.to_le_bytes());
        body.extend(key.as_bytes());
        body.push(0);
        body.extend(value);
    }
    let mut footer = b"APETAGEX".to_vec();
    footer.extend(2000u32.to_le_bytes());
    footer.extend(u32::try_from(body.len() + 32)?.to_le_bytes());
    footer.extend(count.to_le_bytes());
    footer.extend(0x80000000u32.to_le_bytes());
    footer.extend([0; 8]);
    let mut header = footer.clone();
    header[23] |= 0x20;
    fresh(dst.as_ref(), |out| {
        out.write_all(&header)?;
        out.write_all(&body)?;
        out.write_all(&footer)?;
        Ok(())
    })
}
