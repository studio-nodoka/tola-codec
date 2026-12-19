#[path = "../../src/bin/tola/cli.rs"]
mod cli;
mod commands;

use cli::{Invocation, number};
use std::{
    io::{self, Write},
    path::PathBuf,
};
use tola::{AnyResult, ArchiveOptions, Edits, Recording};

fn execute(call: &Invocation) -> AnyResult<()> {
    let args = call.operands.as_slice();
    let device = call.has("--device");
    let index_md5 = call.has("--pcm-md5");
    let target_kbps = call
        .value("--target-kbps")
        .map(|v| number::<u32>(v, "--target-kbps"))
        .transpose()?;
    let shaped = call.has("--shape");
    let opts = ArchiveOptions {
        preset: if call.has("--archive") {
            tola::Preset::Archive
        } else if call.has("--fast") {
            tola::Preset::Fast
        } else {
            tola::Preset::Standard
        },
        seal: call.has("--seal"),
        verify: call.has("--verify"),
        threads: call.threads,
    };
    match (call.command.name(), args) {
        ("packet-layout", [src]) => {
            tola::packet_layout(src.as_ref(), io::BufWriter::new(io::stdout().lock()))?
        }
        ("add-attachments", [src, dst, items @ ..]) if !items.is_empty() && items.len() % 2 == 0 => {
            let entries = items
                .chunks_exact(2)
                .map(|p| -> AnyResult<_> {
                    Ok((
                        p[0].to_str()
                            .ok_or("TYPE must be a four-byte attachment name")?
                            .as_bytes()
                            .try_into()
                            .map_err(|_| "TYPE must be a four-byte attachment name")?,
                        PathBuf::from(&p[1]),
                    ))
                })
                .collect::<AnyResult<Vec<_>>>()?;
            tola::edit_attachments(src.as_ref(), dst.as_ref(), &entries, None)?;
        }
        ("remove-attachment", [src, dst, i]) => {
            tola::edit_attachments(src.as_ref(), dst.as_ref(), &[], Some(number(i, "INDEX")?))?
        }
        ("extract-attachment", [src, i, dst]) => {
            tola::extract_attachment(src.as_ref(), number(i, "INDEX")?, dst.as_ref())?
        }
        ("list-attachments", [src]) => Recording::open(src)?.list_attachments(|i, a| {
            println!(
                "{} {} {} {}",
                i,
                String::from_utf8_lossy(&a.kind),
                a.size,
                a.digest
            );
            Ok(())
        })?,
        ("verify-attachments", [src]) => Recording::open(src)?.verify_attachments()?,
        ("encode", [src, dst]) if call.has("--adaptive-dsd") => {
            if call.has("--legacy-surround") {
                return Err("surround options do not apply to Adaptive DSD".into());
            }
            tola::adaptive_dsd::archive(src, dst, &opts)?;
        }
        ("encode", [src, dst]) => {
            let surround = if call.has("--legacy-surround") {
                tola::SurroundMode::Legacy
            } else {
                tola::SurroundMode::Auto
            };
            tola::archive_tagged_with_surround(src, dst, &opts, &[], None, surround)?
        }
        ("decode", [src, dst]) => tola::restore_with_threads(src, dst, opts.threads)?,
        ("seal", [src, dst]) => tola::seal(src, dst)?,
        ("edit", [src, dst]) => {
            let mut edits = Edits::default();
            for (key, values) in &call.flags {
                match *key {
                    "--track-gain" => edits.track_gain = true,
                    "--remove-tag" => edits.remove_tags.push(
                        values[0]
                            .to_str()
                            .ok_or("--remove-tag requires a UTF-8 tag name")?
                            .into(),
                    ),
                    "--remove-picture" => edits
                        .remove_pictures
                        .push(number(&values[0], "--remove-picture")?),
                    _ => unreachable!(),
                }
            }
            tola::edit(src, dst, &edits)?;
        }
        ("read-cue", [sheet, track]) => {
            let mut out = io::BufWriter::new(io::stdout().lock());
            tola::read_cue_track(sheet, number(track, "TRACK")?, &mut out)?;
            out.flush()?;
        }
        ("import-cue", [src, sheet, dst]) => tola::import_cue(src, sheet, dst)?,
        ("export-cue", [src, dst]) => tola::export_cue(src, dst)?,
        ("split-hybrid", [src, base, correction]) if target_kbps.is_some() => {
            let bits = tola::split_hybrid(
                src,
                base,
                correction,
                tola::HybridQuality::Kbps(target_kbps.unwrap()),
                shaped,
            )?;
            println!("Base meets the target with {bits} discarded bits.");
        }
        ("split-hybrid", [src, base, correction, bits]) if target_kbps.is_none() => {
            tola::split_hybrid(
                src,
                base,
                correction,
                tola::HybridQuality::Bits(number(bits, "DISCARD_BITS")?),
                shaped,
            )?;
        }
        ("join-hybrid", [base, correction, dst]) => tola::join_hybrid(base, correction, dst)?,
        ("index", [src, dst, points @ ..]) => {
            let points = points
                .iter()
                .map(|s| -> AnyResult<Option<u64>> {
                    let s = s.to_str().ok_or("invalid seek point")?;
                    Ok(if s.eq_ignore_ascii_case("X") {
                        None
                    } else {
                        Some(s.parse()?)
                    })
                })
                .collect::<AnyResult<Vec<_>>>()?;
            tola::index_file(src, dst, &points, index_md5)?;
        }
        ("broadcast", []) => tola::broadcast(io::stdin().lock(), io::stdout().lock(), device)?,
        ("join-broadcast", []) => {
            tola::join_broadcast(io::stdin().lock(), io::stdout().lock(), |_| Ok(()), device)?
        }
        ("import-apetag", [src, donor, dst]) => tola::import_ape(src, donor, dst)?,
        ("write-apetag", [src, dst]) => tola::write_ape(src, dst)?,
        ("export-apetag", [src, dst]) => tola::export_ape(src, dst)?,
        ("import-application", [src, block, dst]) => tola::import_application(src, block, dst)?,
        ("export-application", [src, i, dst]) => tola::export_application(src, number(i, "INDEX")?, dst)?,
        ("read-track", [src, track]) => {
            let mut rec = Recording::open(src)?;
            let (first, count) = rec.track_range(number(track, "TRACK")?)?;
            let mut out = io::BufWriter::new(io::stdout().lock());
            rec.read_range(first, count, &mut out)?;
            out.flush()?;
        }
        ("verify-dsd", [src]) => {
            Recording::open(src)?.verify_adaptive_dsd()?;
            println!("Adaptive DSD audio and seek index verified.");
        }
        ("quick-verify", [src]) => {
            Recording::open(src)?.quick_verify()?;
            println!("Encoded audio and footer verified.");
        }
        ("pcm-md5", [src]) => {
            for b in Recording::open(src)?.pcm_md5()? {
                print!("{b:02x}")
            }
            println!();
        }
        ("album-gain", files) if !files.is_empty() => {
            let g = tola::album_gain(files)?;
            println!(
                "REPLAYGAIN_ALBUM_GAIN={:+.2} dB\nREPLAYGAIN_ALBUM_PEAK={:.8}",
                g.gain_db, g.peak
            );
        }
        ("gain", [src]) => {
            let g = Recording::open(src)?.track_gain()?;
            println!(
                "REPLAYGAIN_TRACK_GAIN={:+.2} dB\nREPLAYGAIN_TRACK_PEAK={:.8}",
                g.gain_db, g.peak
            );
        }
        ("read-dsd", [src, first, count]) => {
            let mut out = io::BufWriter::new(io::stdout().lock());
            Recording::open(src)?.read_dsd(
                number(first, "FIRST_OCTET")?,
                number(count, "OCTETS")?,
                &mut out,
            )?;
            out.flush()?;
        }
        ("read", [src, first, count]) => {
            let mut out = io::BufWriter::new(io::stdout().lock());
            Recording::open(src)?.read_range(
                number(first, "FIRST_FRAME")?,
                number(count, "FRAME_COUNT")?,
                &mut out,
            )?;
            out.flush()?;
        }
        ("split-hybrid", [_, _, _]) => {
            return Err("supply DISCARD_BITS (for example 8), or use --target-kbps RATE".into());
        }
        ("split-hybrid", [_, _, _, _]) => {
            return Err("choose one of DISCARD_BITS and --target-kbps RATE".into());
        }
        ("add-attachments", [_, _, ..]) => {
            return Err("supply one TYPE FILE pair for each attachment, for example DATA notes.txt".into());
        }
        _ => return Err(call.arguments_error("tola-archive").into()),
    }
    Ok(())
}
fn main() {
    if let Err(e) = cli::run(
        "tola-archive",
        "TOLA source-file restoration and library operations. For WAV, live PCM and tagging, see tola.",
        commands::COMMANDS,
        execute,
    ) {
        eprintln!("tola-archive: {e}");
        std::process::exit(1)
    }
}
