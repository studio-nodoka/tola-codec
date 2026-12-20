//! Single-file encoder. Preserve the source wrapper through the production SDK.
#[allow(dead_code)]
#[path = "tola/cli.rs"]
mod cli;
#[path = "tola/lossywav.rs"]
mod lossywav;
#[allow(dead_code)]
#[path = "../wave.rs"]
mod wave;

#[path = "tola/standalone.rs"]
mod standalone;

use cli::{Command, Invocation, Opt, WORKERS};
use std::{ffi::OsStr, process::ExitCode};
use tola_sdk::{AnyResult, ArchiveOptions, Preset};
type Result<T> = std::result::Result<T, &'static str>;

const ENCODER: Command = Command(
    "tolaenc INPUT OUTPUT.tola",
    "Encode WAV, AIFF, CAF, AU, DSF or DFF. Standard is lossless by default. Choose a new output path.",
    &[
        WORKERS,
        &[
            Opt("--fast", "Prefer faster stereo encoding."),
            Opt("--archive", "Prefer smaller stereo files."),
            Opt(
                "--adaptive-dsd",
                "Encode a stereo LSB-first DSD64/128/256 DSF file.",
            ),
            Opt(
                "--verify",
                "Compare with the input file or, with --lossywav, the processed WAV.",
            ),
        ],
        lossywav::OPTIONS,
    ],
);

fn encode(call: &Invocation, src: &OsStr, dst: &OsStr) -> AnyResult<()> {
    let options = ArchiveOptions {
        threads: call.threads,
        verify: call.has("--verify"),
        preset: if call.has("--fast") {
            Preset::Fast
        } else if call.has("--archive") {
            Preset::Archive
        } else {
            Preset::Standard
        },
        ..Default::default()
    };
    if let Some(quality) = lossywav::quality(call)? {
        lossywav::process(src, dst, quality, |wav, tag| {
            tola_sdk::archive_tagged(wav, dst, &options, &[tag], None)
        })
    } else if call.has("--adaptive-dsd") {
        tola_sdk::adaptive_dsd::archive(src, dst, &options)
    } else {
        tola_sdk::archive(src, dst, &options)
    }
}

fn main() -> ExitCode {
    standalone::run(&ENCODER, encode)
}
