use super::{Result, bank, compress, decompress, fetch, fused, section, take};
const GROUP: usize = 128;

pub(crate) fn encode(data: &[i32], right: &[i32], out: &mut Vec<u8>) {
    let (groups, tail) = data.as_chunks::<GROUP>();
    let (right_groups, right_tail) = right.as_chunks::<GROUP>();
    thread_local! { static WORK:std::cell::RefCell<fused::Parts> = std::cell::RefCell::new(fused::Parts::default()); }
    WORK.with_borrow_mut(|parts| {
        unsafe {
            fused::prepare_stereo(groups, right_groups, parts);
        }
        let fused::Parts {
            tags: scales,
            lows,
            bins,
            escapes,
            wide,
            quiet,
        } = parts;

        sides::write_tags(scales, out);
        if !quiet.is_empty() {
            section(&quiet, out);
        }
        out.extend_from_slice(lows);
        crate::live::put_len(escapes.len(), out);
        compress(&escapes, out);
        section(&wide, out);
        bank::write_all(bins, out);
    });
    for x in tail.iter().chain(right_tail) {
        out.extend_from_slice(&x.to_le_bytes());
    }
}
pub(crate) fn decode(mut p: &[u8], data: &mut [i32], right: &mut [i32]) -> Result<()> {
    let (groups, tail) = data.as_chunks_mut::<GROUP>();
    let (right_groups, right_tail) = right.as_chunks_mut::<GROUP>();
    let total = groups.len() + right_groups.len();

    let mut tags = sides::read_tags(&mut p, total)?;
    let mut last = 0u8;
    let mut has_quiet = false;
    let mut counts = [0; 4];
    let mut low_len = 0;
    for t in &mut tags {
        last = last.wrapping_add(*t);
        *t = last;
        if (112..=114).contains(&last) {
            has_quiet |= last > 112;
            continue;
        }
        if last >> 2 > 27 {
            return Err("invalid pair scale");
        }
        low_len += usize::from(last >> 2) * 16;
        counts[usize::from(last & 3)] += 64;
    }
    let mut quiet = crate::bits::Reader {
        bytes: if has_quiet { fetch(&mut p)? } else { &[] },
        pos: 0,
    };
    let mut low = take(&mut p, low_len)?;
    let n = crate::live::get_len(&mut p)?;
    if n > total * GROUP {
        return Err("invalid escape count");
    }
    let extra = decompress(&mut p, n)?;
    let mut esc = extra.as_slice();
    let mut wide = fetch(&mut p)?;
    thread_local! {static STREAMS:std::cell::RefCell<[Vec<u8>;4]>=std::cell::RefCell::new(std::array::from_fn(|_|Vec::new()));}
    STREAMS.with_borrow_mut(|streams| {
        let size = p
            .len()
            .checked_sub(4 * (tail.len() + right_tail.len()))
            .ok_or("short stereo packet tail")?;
        let mut body = take(&mut p, size)?;
        bank::read_all(&mut body, counts, streams)?;
        if !body.is_empty() {
            return Err("extra bank bytes");
        }
        let mut cursor = [0; 4];
        for (group, tag) in groups.iter_mut().chain(right_groups).zip(tags) {
            if tag == 112 {
                group.fill(0);
                continue;
            }
            if tag > 112 {
                for v in group {
                    let z = quiet.rice(u32::from(tag - 113))?;
                    if z > 1 << 27 {
                        return Err("quiet residual out of range");
                    }
                    *v = (z >> 1) as i32 ^ -((z & 1) as i32);
                }
                continue;
            }
            let k = usize::from(tag >> 2);
            let c = usize::from(tag & 3);
            let lo = take(&mut low, k * 16)?;
            let start = cursor[c];
            cursor[c] += 64;
            unsafe {
                fused::restore(
                    &streams[c][start..start + 64],
                    lo,
                    k,
                    group,
                    &mut esc,
                    &mut wide,
                )?;
            }
        }
        quiet.finish()?;
        for v in tail.iter_mut().chain(right_tail) {
            *v = i32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap());
        }
        if !p.is_empty() || !low.is_empty() || !esc.is_empty() || !wide.is_empty() {
            return Err("extra pair data");
        }
        Ok(())
    })
}

#[path = "packet_sides.rs"]
mod sides;
