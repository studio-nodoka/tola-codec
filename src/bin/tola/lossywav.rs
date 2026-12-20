//! Optional external WAV preprocessing for tola encode and tolaenc.
use crate::{
    AnyResult,
    cli::{Invocation, Opt},
    wave,
};
use std::{
    env,
    ffi::OsStr,
    fs::File,
    io::Seek,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub const OPTIONS: &[Opt] = &[
    Opt(
        "--lossywav",
        "Run external lossyWAV on integer WAV input. This irreversibly changes the audio. Keep the original.",
    ),
    Opt(
        "--lossywav-quality NAME",
        "Requires --lossywav. Choose extraportable, portable, economic, standard (default), high, extreme or insane.",
    ),
];

const QUALITIES: [&str; 7] = [
    "extraportable",
    "portable",
    "economic",
    "standard",
    "high",
    "extreme",
    "insane",
];

fn executable() -> AnyResult<PathBuf> {
    if let Some(value) = env::var_os("TOLA_LOSSYWAV") {
        let path = PathBuf::from(value);
        if !path.is_absolute() || !path.is_file() {
            return Err("set TOLA_LOSSYWAV to the absolute path of the lossyWAV executable".into());
        }
        return Ok(path);
    }
    // Resolve PATH before changing directory. Do not search the source folder.
    for dir in env::split_paths(&env::var_os("PATH").unwrap_or_default()) {
        if dir.is_absolute() {
            for name in ["lossywav", "lossyWAV"] {
                let path = dir.join(format!("{name}{}", env::consts::EXE_SUFFIX));
                if path.is_file() {
                    return Ok(path);
                }
            }
        }
    }
    Err("install lossyWAV on PATH or set TOLA_LOSSYWAV to its executable path".into())
}

pub fn quality(call: &Invocation) -> AnyResult<Option<&'static str>> {
    let requested = call.value("--lossywav-quality");
    if !call.has("--lossywav") {
        if requested.is_some() {
            return Err("--lossywav-quality requires --lossywav".into());
        }
        return Ok(None);
    }
    if call.has("--adaptive-dsd") {
        return Err("--lossywav cannot be used with --adaptive-dsd".into());
    }
    if call.flags.iter().any(|(key, values)| {
        *key == "--tag"
            && values[0]
                .to_str()
                .and_then(|s| s.split_once('='))
                .is_some_and(|(name, _)| name.eq_ignore_ascii_case("LOSSYWAV"))
    }) {
        return Err("--lossywav sets the LOSSYWAV tag automatically. Remove the extra tag.".into());
    }
    let requested = requested.map_or(OsStr::new("standard"), |q| q.as_os_str());
    let quality = QUALITIES
        .iter()
        .copied()
        .find(|q| requested.eq_ignore_ascii_case(OsStr::new(q)))
        .ok_or_else(|| {
            format!(
                "invalid --lossywav-quality. Choose one of {}",
                QUALITIES.join(", ")
            )
        })?;
    Ok(Some(quality))
}

pub fn process(
    src: &OsStr,
    dst: &OsStr,
    quality: &str,
    encode: impl FnOnce(&OsStr, String) -> AnyResult<()>,
) -> AnyResult<()> {
    if Path::new(dst).try_exists()? {
        return Err("destination exists. Choose a new output path.".into());
    }
    let mut source = File::open(src).map_err(|e| format!("cannot open input {src:?}: {e}"))?;
    let input = wave::locate_with_layout(&mut source)
        .map_err(|e| format!("--lossywav requires a RIFF PCM WAV file: {e}"))?;
    let f = input.format;
    if !matches!(f.width, 2..=4)
        || input.sample != wave::Sample::Integer(u16::from(f.width) * 8)
        || f.channels > 8
        || f.rate < 32000
        || input.bytes == 0
    {
        return Err("--lossywav requires nonempty 16-, 24- or 32-bit integer WAV, 1-8 channels, at least 32 kHz".into());
    }
    source.rewind()?;
    let program = executable()?;
    let work = tempfile::Builder::new()
        .prefix("tola-lossywav-")
        .tempdir()?;
    // File output preserves the lossyWAV fact chunk and a valid RIFF length.
    // The child sees a fixed ASCII name even for a Unicode path or leading dash.
    let status = Command::new(&program)
        .args([
            "-",
            "--stdinname",
            "source.wav",
            "--quality",
            quality,
            "--silent",
        ])
        .current_dir(work.path())
        .stdin(source)
        .stdout(Stdio::null())
        .status()
        .map_err(|e| format!("could not run lossyWAV at {program:?}: {e}"))?;
    if !status.success() {
        return Err(format!("lossyWAV preprocessing failed ({status})").into());
    }
    let path = work.path().join("source.lossy.wav");
    let processed = File::open(&path)
        .and_then(|mut file| wave::locate_with_layout(&mut file))
        .map_err(|e| format!("lossyWAV did not produce a valid WAV: {e}"))?;
    if input.format != processed.format
        || input.sample != processed.sample
        || input.mask != processed.mask
        || input.bytes != processed.bytes
    {
        return Err("lossyWAV changed the audio format, channel layout or frame count".into());
    }
    encode(path.as_os_str(), format!("LOSSYWAV={quality}"))
}
