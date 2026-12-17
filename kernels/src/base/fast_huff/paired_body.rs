use super::{Result, compress, decompress, fetch, section, take};
#[cfg(not(tola_live))]
const GROUP: usize = 128;

#[cfg(tola_file)]
fn encode_body(data: &mut [i32], out: &mut Vec<u8>) {
    let (groups, tail) = data.as_chunks_mut::<GROUP>();
    thread_local! { static WORK:std::cell::RefCell<fused::Parts> = std::cell::RefCell::new(fused::Parts::default()); }
    WORK.with_borrow_mut(|parts| {
        let lows = unsafe { fused::prepare(groups, parts) };
        let fused::Parts {
            tags: scales,
            bins,
            escapes,
            wide,
            quiet,
            ..
        } = parts;
        compress(&scales, out);
        if !quiet.is_empty() {
            section(&quiet, out);
        }
        out.extend_from_slice(lows);
        crate::base::fast_huff::put_len(escapes.len(), out);
        compress(&escapes, out);
        section(&wide, out);
        bank::write_all(&bins, out);
    });
    for x in tail {
        out.extend_from_slice(&x.to_le_bytes());
    }
}
#[cfg(tola_file)]
const PACKET: usize = 131072;
#[cfg(tola_file)]
const STRIPE: usize = 32768;
#[cfg(tola_file)]
const PARTS: usize = PACKET / STRIPE;
#[cfg(tola_file)]
const CHUNK: usize = STRIPE / GROUP;

// One set of scales, exceptions, quiet values and wide values per lane.
// The terminal states cover short sections of the paired symbols only.
#[cfg(tola_file)]
pub(crate) fn encode(data: &mut [i32], out: &mut Vec<u8>) {
    if data.len() != PACKET {
        return encode_body(data, out);
    }
    thread_local! {static POOL:std::cell::RefCell<fused::Parts>=std::cell::RefCell::new(fused::Parts::default());}
    POOL.with_borrow_mut(|parts| {
        // SAFETY: the build or runtime dispatcher checks the vector ISA.
        let lows = unsafe { fused::prepare(data.as_chunks_mut::<GROUP>().0, parts) };
        compress(&parts.tags, out);
        if !parts.quiet.is_empty() {
            section(&parts.quiet, out);
        }
        out.extend_from_slice(lows);
        crate::base::fast_huff::put_len(parts.escapes.len(), out);
        compress(&parts.escapes, out);
        section(&parts.wide, out);
        let models = bank::choose(&parts.bins);
        let mut start = [0; 4];
        let mut last = 0;
        for i in 0..PARTS {
            let end = if i + 1 == PARTS {
                parts.bins.each_ref().map(Vec::len)
            } else {
                parts.boundaries[i].0
            };
            let next = if i + 1 == PARTS {
                parts.escapes.len()
            } else {
                parts.boundaries[i].1
            };
            out.extend_from_slice(&((next - last) as u16).to_le_bytes());
            let slices = std::array::from_fn(|c| &parts.bins[c][start[c]..end[c]]);
            bank::write_with(&slices, models, out);
            start = end;
            last = next;
        }
    });
}

#[cfg(tola_file)]
pub(crate) fn decode(p: &[u8], data: &mut [i32]) -> Result<()> {
    let n = data.len();
    if n != PACKET {
        return unpack(p, data, n);
    }
    stripes::<false>(p, data, 0, PACKET)
}

#[cfg(tola_file)]
pub(crate) fn extract(p: &[u8], data: &mut [i32], first: usize, end: usize) -> Result<()> {
    if first >= end
        || end > PACKET
        || data.len() != end - first
        || first % GROUP != 0
        || end % GROUP != 0
    {
        return Err("invalid residual selection");
    }
    stripes::<true>(p, data, first, end)
}

#[cfg(tola_file)]
fn count_escapes(bytes: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512bw") && bytes.len() == 64 {
        // SAFETY: one complete 64-byte symbol group on a supported CPU.
        unsafe {
            use std::arch::x86_64::*;
            let v = _mm512_loadu_si512(bytes.as_ptr().cast());
            return [_mm512_set1_epi8(15), _mm512_set1_epi8(-16)]
                .into_iter()
                .map(|m| _mm512_cmpeq_epi8_mask(_mm512_and_si512(v, m), m).count_ones() as usize)
                .sum();
        }
    }
    bytes
        .iter()
        .map(|&b| usize::from(b & 15 == 15) + usize::from(b >> 4 == 15))
        .sum()
}

#[cfg(tola_file)]
fn stripes<const PARTIAL: bool>(
    mut p: &[u8],
    data: &mut [i32],
    first: usize,
    end: usize,
) -> Result<()> {
    let mut tags = decompress(&mut p, PACKET / GROUP)?;
    let mut counts = [[0usize; 4]; PARTS];
    let mut low_bytes = 0;
    let mut last = 0u8;
    let mut has_quiet = false;
    for (part, chunk) in tags.chunks_exact_mut(CHUNK).enumerate() {
        for t in chunk {
            last = last.wrapping_add(*t);
            *t = last;
            if last >= 112 {
                if last > 114 {
                    return Err("invalid pair scale");
                }
                has_quiet |= last != 112;
            } else {
                counts[part][usize::from(last & 3)] += 64;
                low_bytes += usize::from(last >> 2) * 16;
            }
        }
    }
    let mut quiet = crate::bits::Reader {
        bytes: if has_quiet { fetch(&mut p)? } else { &[] },
        pos: 0,
    };
    let mut low = take(&mut p, low_bytes)?;
    let n = crate::base::fast_huff::get_len(&mut p)?;
    if n > PACKET {
        return Err("invalid exception count");
    }
    let extra = decompress(&mut p, n)?;
    let mut esc = extra.as_slice();
    let mut wide = fetch(&mut p)?;
    thread_local! {static BANK:std::cell::RefCell<[Vec<u8>;4]>=std::cell::RefCell::new(std::array::from_fn(|_|Vec::new()));}
    BANK.with_borrow_mut(|streams| {
        for (i, &sizes) in counts.iter().enumerate() {
            let n = u16::from_le_bytes(take(&mut p, 2)?.try_into().unwrap()) as usize;
            if n > STRIPE {
                return Err("invalid stripe exceptions");
            }
            let mut local = take(&mut esc, n)?;
            let base = i * STRIPE;
            let chunk = &tags[i * CHUNK..(i + 1) * CHUNK];
            if PARTIAL && base >= end {
                return Ok(());
            }
            if PARTIAL && base + STRIPE <= first {
                bank::skip(&mut p, sizes)?;
                take(&mut wide, 4 * local.iter().filter(|&&q| q == 255).count())?;
                skip_planes(chunk, &mut low, &mut quiet)?;
                continue;
            }
            bank::read_all(&mut p, sizes, streams)?;
            let lo = first.max(base) - base;
            let hi = end.min(base + STRIPE) - base;
            let mut cursor = [0; 4];
            if PARTIAL && lo > 0 {
                let prefix = &chunk[..lo / GROUP];
                skip_planes(prefix, &mut low, &mut quiet)?;
                let mut count = 0;
                for &tag in prefix {
                    if tag >= 112 {
                        continue;
                    }
                    let c = usize::from(tag & 3);
                    let bytes = &streams[c][cursor[c]..cursor[c] + 64];
                    count += count_escapes(bytes);
                    cursor[c] += 64;
                }
                let skipped = take(&mut local, count)?;
                take(&mut wide, 4 * skipped.iter().filter(|&&q| q == 255).count())?;
            }
            let groups = data[base + lo - first..base + hi - first]
                .as_chunks_mut::<GROUP>()
                .0;
            for (group, &tag) in groups.iter_mut().zip(&chunk[lo / GROUP..hi / GROUP]) {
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
                let bytes = take(&mut low, k * 16)?;
                let at = cursor[c];
                cursor[c] += 64;
                // SAFETY: validated scale and a full selected group.
                unsafe {
                    fused::restore(
                        &streams[c][at..at + 64],
                        bytes,
                        k,
                        group,
                        &mut local,
                        &mut wide,
                    )?;
                }
            }
            if hi == STRIPE && !local.is_empty() {
                return Err("extra stripe exceptions");
            }
        }
        if !PARTIAL {
            quiet.finish()?;
            if !p.is_empty() || !low.is_empty() || !esc.is_empty() || !wide.is_empty() {
                return Err("extra packet data");
            }
        }
        Ok(())
    })
}

#[cfg(tola_file)]
fn skip_planes(tags: &[u8], low: &mut &[u8], quiet: &mut crate::bits::Reader<'_>) -> Result<()> {
    let mut offset = 0;
    for &tag in tags {
        if tag < 112 {
            offset += usize::from(tag >> 2) * 16;
        } else if tag > 112 {
            quiet.skip_quiet(u32::from(tag - 113), GROUP)?;
        }
    }
    take(low, offset)?;
    Ok(())
}

#[cfg(tola_file)]
fn unpack(mut p: &[u8], data: &mut [i32], total: usize) -> Result<()> {
    let (groups, tail) = data.as_chunks_mut::<GROUP>();
    let mut tags = decompress(&mut p, total / GROUP)?;
    let mut last = 0u8;
    let mut has_quiet = false;
    let mut low_bytes = 0;
    let mut counts = [0; 4];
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
        counts[usize::from(last & 3)] += 64;
        low_bytes += usize::from(last >> 2) * 16;
    }
    let mut quiet = crate::bits::Reader {
        bytes: if has_quiet { fetch(&mut p)? } else { &[] },
        pos: 0,
    };
    let mut low = take(&mut p, low_bytes)?;
    let n = crate::base::fast_huff::get_len(&mut p)?;
    if n > total / GROUP * GROUP {
        return Err("invalid escape count");
    }
    let extra = decompress(&mut p, n)?;
    let mut esc = extra.as_slice();
    let mut wide = fetch(&mut p)?;
    thread_local! {static STREAMS:std::cell::RefCell<[Vec<u8>;4]>=std::cell::RefCell::new(std::array::from_fn(|_|Vec::new()));}
    STREAMS.with_borrow_mut(|streams| {
        bank::read_all(&mut p, counts, streams)?;
        let mut cursor = [0; 4];
        for (group, &tag) in groups.iter_mut().zip(&tags) {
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
        for v in tail {
            *v = i32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap());
        }
        if !p.is_empty() || !low.is_empty() || !esc.is_empty() || !wide.is_empty() {
            return Err("extra pair data");
        }
        Ok(())
    })
}

#[cfg(tola_archive)]
pub(crate) fn encode(data: &[i32], out: &mut Vec<u8>) {
    let (groups, tail) = data.as_chunks::<GROUP>();
    thread_local! { static WORK:std::cell::RefCell<fused::Parts> = std::cell::RefCell::new(fused::Parts::default()); }
    WORK.with_borrow_mut(|parts| {
        unsafe {
            fused::prepare(groups, parts);
        }
        let fused::Parts {
            tags: scales,
            lows,
            bins,
            escapes,
            wide,
            quiet,
        } = parts;
        compress(&scales, out);
        if !quiet.is_empty() {
            section(&quiet, out);
        }
        out.extend_from_slice(lows);
        crate::base::fast_huff::put_len(escapes.len(), out);
        compress(&escapes, out);
        section(&wide, out);
        bank::write_all(&bins, out);
    });
    for x in tail {
        out.extend_from_slice(&x.to_le_bytes());
    }
}
#[cfg(tola_archive)]
pub(crate) fn decode(mut p: &[u8], data: &mut [i32]) -> Result<()> {
    let (groups, tail) = data.as_chunks_mut::<GROUP>();
    let mut tags = decompress(&mut p, groups.len())?;
    let mut last = 0u8;
    let mut has_quiet = false;
    let mut low_bytes = 0;
    let mut counts = [0; 4];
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
        counts[usize::from(last & 3)] += 64;
        low_bytes += usize::from(last >> 2) * 16;
    }
    let mut quiet = crate::bits::Reader {
        bytes: if has_quiet { fetch(&mut p)? } else { &[] },
        pos: 0,
    };
    let mut low = take(&mut p, low_bytes)?;
    let n = crate::base::fast_huff::get_len(&mut p)?;
    if n > groups.len() * GROUP {
        return Err("invalid escape count");
    }
    let extra = decompress(&mut p, n)?;
    let mut esc = extra.as_slice();
    let mut wide = fetch(&mut p)?;
    thread_local! {static STREAMS:std::cell::RefCell<[Vec<u8>;4]>=std::cell::RefCell::new(std::array::from_fn(|_|Vec::new()));}
    STREAMS.with_borrow_mut(|streams| {
        bank::read_all(&mut p, counts, streams)?;
        let mut cursor = [0; 4];
        for (group, tag) in groups.iter_mut().zip(tags) {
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
        for v in tail {
            *v = i32::from_le_bytes(take(&mut p, 4)?.try_into().unwrap());
        }
        if !p.is_empty() || !low.is_empty() || !esc.is_empty() || !wide.is_empty() {
            return Err("extra pair data");
        }
        Ok(())
    })
}
