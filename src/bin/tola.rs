#[path = "tola/cli.rs"]
mod cli;
#[path = "tola/verify.rs"]
mod verify;
#[path = "tola/commands.rs"]
mod commands;
#[path = "tola/adaptive_multichannel.rs"]
mod adaptive_multichannel;
#[path = "tola/groups.rs"]
mod groups;
#[path = "tola/header.rs"]
mod header;
#[path = "tola/index.rs"]
mod index;
#[path = "tola/library.rs"]
mod library;
#[path = "tola/library_commands.rs"]
mod library_commands;
#[path = "tola/lossywav.rs"]
mod lossywav;
#[path = "tola/metadata.rs"]
mod metadata;
#[path = "tola/native.rs"]
mod native;
#[path = "tola/packet.rs"]
mod packet;
#[path = "tola/paths.rs"]
mod paths;
#[path = "tola/position.rs"]
mod position;
#[path = "tola/recovery.rs"]
mod recovery;
#[allow(dead_code)]
#[path = "../wave.rs"]
mod wave;

use cli::Invocation;
use header::{Header, Profile};
use metadata::Metadata;
use std::{
    ffi::OsStr,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write},
};

type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Result<T> = std::result::Result<T, &'static str>;

fn read_u32(src: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    src.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn exclusive(path: &OsStr, operation: impl FnOnce(&mut File) -> AnyResult<()>) -> AnyResult<()> {
    let mut file =
        File::create_new(path).map_err(|e| paths::path_error(path.as_ref(), "create output", e))?;
    let result = operation(&mut file).and_then(|()| Ok(file.flush()?));
    drop(file);
    if result.is_err() {
        fs::remove_file(path)?;
    }
    result
}

fn utf(s: &OsStr) -> AnyResult<&str> {
    s.to_str().ok_or_else(|| "expected UTF-8 option text".into())
}

fn blob(mut file: impl Read, len: u64) -> AnyResult<Vec<u8>> {
    if len > metadata::LIMIT as u64 {
        return Err("attachment exceeds 64 MiB".into());
    }
    let mut data = vec![0; len as usize];
    file.read_exact(&mut data)?;
    Ok(data)
}

fn options(h: &mut Header, call: &Invocation, edit: bool) -> AnyResult<()> {
    let mut replaced = std::collections::HashSet::new();
    let original = if edit && h.tags.extras.iter().any(|(id, _)| id == b"PADD") {
        Some(h.tags.bytes()?.len())
    } else {
        None
    };
    let mut explicit_padding = false;
    for (key, values) in &call.flags {
        match (*key, values.as_slice()) {
            ("--archive" | "--fast" | "--legacy-surround" | "--in-place" | "--verify" | "--batch", []) => {}
            ("--lossywav", []) | ("--lossywav-quality", [_]) => {}
            ("--blake3", []) => h.strong = true,
            ("--clear-tags", []) => h.tags.fields.clear(),
            ("--cuesheet", [value]) => {
                let bytes = library::read_attachment(value)?;
                library::Cue::read(&bytes)?;
                h.tags.replace(*b"CUES", bytes)?;
            }
            ("--padding", [value]) => {
                h.tags.padding(cli::number(value, "--padding BYTES")?)?;
                explicit_padding = true;
            }
            ("--picture-block", [value]) => {
                h.tags.add_picture(library::read_attachment(value)?)?;
            }
            ("--picture", [value, mime, desc, path]) => {
                h.tags.add_picture(library::Picture::make(
                    cli::number(value, "--picture TYPE")?,
                    utf(mime)?,
                    utf(desc)?,
                    library::read_attachment(path)?,
                )?)?;
            }
            ("--tag", [value]) => {
                let value = utf(value)?;
                if edit {
                    let k = value
                        .split_once('=')
                        .ok_or("--tag requires KEY=VALUE, for example TITLE=Concert")?
                        .0
                        .to_ascii_uppercase();
                    if replaced.insert(k.clone()) {
                        h.tags
                            .fields
                            .retain(|v| !v.split_once('=').unwrap().0.eq_ignore_ascii_case(&k));
                    }
                }
                h.tags.add_tag(value).map_err(|e| {
                    format!("invalid --tag {value:?}: {e}. Use KEY=VALUE, for example TITLE=Concert.")
                })?;
            }
            ("--id3" | "--cover", [value]) => {
                let file = paths::open_input(value)?;
                let n = file.metadata()?.len();
                h.tags
                    .replace(if *key == "--id3" { *b"ID3 " } else { *b"COVR" }, blob(file, n)?)?;
            }
            ("--channel-mask", [value]) => {
                let s = utf(value)?;
                h.mask = if let Some(hex) = s.strip_prefix("0x") {
                    u32::from_str_radix(hex, 16)
                } else {
                    s.parse()
                }
                .map_err(|_| {
                    format!(
                        "invalid --channel-mask {s:?}. Use a decimal or hexadecimal 32-bit mask such as 0x3f."
                    )
                })?;
            }
            ("--valid-bits", [value]) if h.sample != wave::Sample::Float => {
                let valid = cli::number(value, "--valid-bits")?;
                let max = u16::from(h.audio.width) * 8;
                if valid == 0 || valid > max {
                    return Err(
                        format!("--valid-bits must be between 1 and {max} for this storage width").into(),
                    );
                }
                h.sample = wave::Sample::Integer(valid);
            }
            ("--valid-bits", _) => {
                return Err(
                    "--valid-bits applies to integer PCM. For floating point, specify f32 or f64 alone."
                        .into(),
                );
            }
            _ => unreachable!("option shape checked by CLI parser"),
        }
    }
    if let Some(n) = original {
        if !explicit_padding {
            h.tags.fit_padding(n)?;
        }
    }
    if h.audio.stride() == 0 {
        return Err("invalid TOLA channel count or sample width".into());
    }
    if !edit {
        // Select a layout after --valid-bits and before calculating Live cadence.
        // Tag edits must keep the packet layout read from the original header.
        h.adaptive_multichannel = !call.has("--legacy-surround")
            && Header::supports_adaptive_multichannel(h.audio, h.sample);
        h.native = h.audio.channels <= 2
            && h.sample.is_native_pcm(h.audio.width)
            && h.audio.rate.checked_mul(h.audio.stride() as u32).is_some()
            && h.frames.is_none_or(|n| n <= u64::from(u32::MAX));
        h.aligned =
            !h.native && h.profile == Profile::Live && index::first_limit(h) < groups::stripe_limit(h);
    }
    if !edit && !h.native {
        h.strong = false;
    }
    h.check()
}

fn available(threads: Option<usize>) -> usize {
    let budget = std::thread::available_parallelism().map_or(1, usize::from);
    threads.unwrap_or(budget).min(budget)
}

fn fixed_encode(
    profile: Profile,
    src: &OsStr,
    dst: &OsStr,
    call: &Invocation,
    workers: usize,
    preprocessing: Option<String>,
) -> AnyResult<()> {
    let mut file = paths::open_input(src)?;
    let wav = wave::locate_with_layout(&mut file).map_err(|e| format!("cannot read {src:?} as PCM WAV: {e}. For other supported source containers, use 'tola-archive encode'."))?;
    let pos = file.stream_position()?;
    let f = wav.format;
    let frames = wav.bytes / f.stride() as u32;
    let mut h = Header {
        aligned: false,
        native: false,
        adaptive_multichannel: false,
        strong: false,
        profile,
        audio: f,
        sample: wav.sample,
        mask: wav.mask,
        frames: Some(u64::from(frames)),
        tags: Metadata::default(),
    };
    if let Some(tag) = preprocessing {
        h.tags.add_tag(&tag)?;
    }
    if let Some((at, n)) = wav.id3 {
        file.seek(SeekFrom::Start(at))?;
        h.tags.replace(*b"ID3 ", blob(&mut file, u64::from(n))?)?;
        file.seek(SeekFrom::Start(pos))?;
    }
    options(&mut h, call, false)?;
    let fast = call.has("--fast");
    let presize = h.presize_output();
    exclusive(dst, |out| {
        if presize {
            out.set_len(u64::from(wav.bytes))?;
        }
        let mut writer = BufWriter::with_capacity(h.encode_buffer_size(workers), out);
        h.write(&mut writer)?;
        if h.native {
            native::encode_file(&h, &file, pos, &mut writer, workers, fast)?;
        } else {
            groups::encode(&h, (&mut file).take(u64::from(wav.bytes)), &mut writer, workers, fast)?;
        }
        writer.flush()?;
        if presize {
            let end = writer.stream_position()?;
            writer.get_ref().set_len(end)?;
        }
        if call.has("--verify") {
            let encoded = writer.get_ref().try_clone()?;
            drop(writer);
            verify::check(&h, encoded, &mut file, pos, wav.bytes, workers)?;
        }
        Ok(())
    })
}

fn decode_file(src: &OsStr, dst: &OsStr, threads: Option<usize>) -> AnyResult<()> {
    let mut file = paths::open_input(src)?;
    let workers = available(threads);
    let h = Header::read(&mut file)?;
    if h.adaptive_dsd() {
        drop(file);
        return tola_sdk::adaptive_dsd::decode_dsf(src.as_ref(), Some(dst.as_ref()), workers);
    }
    let f = h.audio;
    let offset = file.stream_position()?;
    exclusive(dst, |out| {
        let wav = h.wav(h.frames.unwrap_or(0))?;
        #[cfg(any(windows, unix))]
        if h.native && h.profile != Profile::Live
            && (workers == 1 || !h.strong && (h.profile == Profile::File || workers >= 4))
        {
            return native::decode_indexed(&h, &mut file, out, offset, &wav, workers);
        }
        // For a known-length recording, the validated WAV header fixes
        // the output length. Avoid extending it after each parallel write.
        if workers >= 4 && h.adaptive_multichannel && let Some(frames) = h.frames {
            let size = frames * f.stride() as u64;
            out.set_len(wav.len() as u64 + size + (size & 1))?;
        }
        let capacity = h.decode_buffer_size();
        let mut output = BufWriter::with_capacity(capacity, &mut *out);
        output.write_all(&wav)?;
        let frames = if h.collection().is_some() {
            native::decode_collection_file(&h, file, offset, &mut output, threads)?
        } else {
            let mut input = BufReader::with_capacity(capacity, file);
            if h.native {
                native::decode(&h, input, &mut output, threads, true)?.0
            } else {
                let n = groups::decode(&h, &mut input, &mut output, workers)?;
                h.finish_reader(&mut input)?;
                n
            }
        };
        if (frames & 1) * (f.stride() as u64 & 1) != 0 {
            output.write_all(&[0])?;
        }
        output.flush()?;
        drop(output);
        if h.frames.is_none() {
            out.rewind()?;
            out.write_all(&h.wav(frames)?)?;
        }
        Ok(())
    })
}

#[cfg(windows)]
fn pipes() -> io::Result<(File, File)> {
    use std::os::windows::io::AsHandle;
    Ok((
        File::from(io::stdin().as_handle().try_clone_to_owned()?),
        File::from(io::stdout().as_handle().try_clone_to_owned()?),
    ))
}
#[cfg(not(windows))]
fn pipes() -> io::Result<(io::Stdin, io::Stdout)> {
    Ok((io::stdin(), io::stdout()))
}

fn live_encode(format: wave::Format, sample: wave::Sample, call: &Invocation) -> AnyResult<()> {
    let mut h = Header {
        aligned: false,
        native: false,
        adaptive_multichannel: false,
        strong: false,
        profile: Profile::Live,
        audio: format,
        sample,
        mask: 0,
        frames: None,
        tags: Metadata::default(),
    };
    let threads = call.threads;
    let raw = call.has("--raw");
    if raw {
        if call.flags.len() != 1 {
            return Err("--raw only accepts the thread option. Remove --raw to use metadata or layout options.".into());
        }
        if format.channels > 2 || !sample.is_native_pcm(format.width) {
            return Err("--raw requires mono or stereo full 16- or 24-bit integer PCM. Remove --raw to encode this input as TOLA.".into());
        }
        format.validate()?;
    } else {
        options(&mut h, call, false)?;
    }
    let (src, dst) = pipes()?;
    let mut dst = BufWriter::with_capacity(
        if h.native {
            (6144 * h.audio.stride() + 16) * 8
        } else {
            8192
        },
        dst,
    );
    if !raw {
        h.write(&mut dst)?;
        dst.flush()?;
    }
    if h.native {
        native::encode_live(&h, src, dst, threads)
    } else if !raw {
        groups::encode(&h, src, dst, available(threads), false)
    } else {
        live_kernel::encode_stream(
            src,
            dst,
            format.channels.try_into()?,
            format.width,
            format.rate,
            threads,
        )
    }
}

fn live_decode(threads: Option<usize>) -> AnyResult<()> {
    let (src, dst) = pipes()?;
    // Pipe reads return available data immediately. A larger read can also
    // accept multiple packets when the producer is already ahead.
    let mut src = BufReader::with_capacity(64 * 1024, src);
    let mut magic = [0; 4];
    src.read_exact(&mut magic).map_err(|e| format!("cannot read the live stream signature from stdin: {e}. Pipe or redirect a complete TOLA or T6D1 stream."))?;
    let mut input = Cursor::new(magic).chain(src);
    if &magic == b"TOLA" {
        let h = Header::read(&mut input)?;
        if h.profile != Profile::Live {
            return Err("decode-live expects a Live stream. For a finished File or Archive recording, use tola decode INPUT.tola OUTPUT.wav.".into());
        }
        if h.native {
            native::decode(&h, input, dst, threads, false)?;
        } else {
            groups::decode(&h, &mut input, dst, available(threads))?;
            h.consume_collection(&mut input)?;
        }
    } else if &magic == b"T6D1" {
        live_kernel::decode_stream(input, dst, None, threads, false)?;
    } else {
        return Err(
            "unrecognized live stream. Pipe a TOLA or T6D1 capture from encode-live into decode-live.".into(),
        );
    }
    Ok(())
}

fn encode_live_command(call: &Invocation) -> AnyResult<()> {
    let [rate, ch, bits] = call.operands.as_slice() else {
        return Err(call.arguments_error("tola").into());
    };
    let rate = cli::number(rate, "RATE in Hz")?;
    if rate == 0 {
        return Err("RATE must be greater than zero, for example 48000 Hz".into());
    }
    let channels = cli::number(ch, "CHANNELS")?;
    if !(1..=256).contains(&channels) {
        return Err("CHANNELS must be between 1 and 256".into());
    }
    let (width, sample) = match utf(bits)? {
        "f32" => (4, wave::Sample::Float),
        "f64" => (8, wave::Sample::Float),
        bits => {
            let valid = bits
                .parse::<u16>()
                .ok()
                .filter(|n| (1..=2040).contains(n))
                .ok_or_else(|| {
                    format!("invalid BITS {bits:?}. Use an integer from 1 to 2040, f32 or f64.")
                })?;
            (
                u8::try_from(valid.div_ceil(8)).map_err(|_| "integer depth exceeds 2040 bits")?,
                wave::Sample::Integer(valid),
            )
        }
    };
    live_encode(
        wave::Format {
            channels,
            width,
            rate,
        },
        sample,
        call,
    )
}

fn encode_dsd(src: &OsStr, dst: &OsStr, call: &Invocation) -> AnyResult<()> {
    for (flag, _) in &call.flags {
        if !matches!(*flag, "--adaptive-dsd" | "--verify" | "--batch") {
            return Err(format!("{flag} cannot be used with --adaptive-dsd").into());
        }
    }
    let options = tola_sdk::ArchiveOptions {
        verify: call.has("--verify"),
        threads: call.threads,
        ..Default::default()
    };
    tola_sdk::adaptive_dsd::archive(src, dst, &options)
}

fn execute(call: &Invocation) -> AnyResult<()> {
    match (call.command.name(), call.operands.as_slice()) {
        ("verify-dsd", [src]) => {
            tola_sdk::Recording::open(src)?.verify_adaptive_dsd()?;
            println!("Adaptive DSD audio and seek index verified.");
        }
        ("read-dsd", [src, first, count]) => {
            let mut out = io::BufWriter::new(io::stdout().lock());
            tola_sdk::Recording::open(src)?.read_dsd(
                cli::number(first, "FIRST_OCTET")?,
                cli::number(count, "OCTETS")?,
                &mut out,
            )?;
            out.flush()?;
        }
        (action @ ("encode" | "decode"), paths) => {
            let batch = call.has("--batch");
            if paths.len() != 2 && !batch {
                return Err(call.arguments_error("tola").into());
            }
            if paths.is_empty() || !paths.len().is_multiple_of(2) {
                return Err("--batch requires one or more INPUT OUTPUT pairs".into());
            }
            let profile = if call.has("--archive") {
                Profile::Archive
            } else {
                Profile::File
            };
            let quality = lossywav::quality(call)?;
            // Finish each file (including verification) before opening the next.
            // The same worker budget and exclusive output rules apply to every pair.
            for [src, dst] in paths.as_chunks::<2>().0 {
                let result = if call.has("--adaptive-dsd") {
                    encode_dsd(src, dst, call)
                } else if let Some(quality) = quality {
                    lossywav::process(src, dst, quality, |wav, tag| {
                        fixed_encode(profile, wav, dst, call, available(call.threads), Some(tag))
                    })
                } else if action == "encode" {
                    fixed_encode(profile, src, dst, call, available(call.threads), None)
                } else {
                    decode_file(src, dst, call.threads)
                };
                if batch {
                    result.map_err(|e| format!("{src:?} to {dst:?}: {e}"))?;
                } else {
                    result?;
                }
            }
        }
        ("encode-live", _) => encode_live_command(call)?,
        ("decode-live", []) => live_decode(call.threads)?,
        _ => return library_commands::run(call),
    }
    Ok(())
}

fn main() {
    if let Err(e) = cli::run(
        "tola",
        "TOLA — lossless audio in the TOLA container. For source-file restoration and library tools, see tola-archive.",
        commands::COMMANDS,
        execute,
    ) {
        eprintln!("tola: {e}");
        std::process::exit(1);
    }
}
