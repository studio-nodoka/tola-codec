//! Restore a single recording through the production SDK.
#[allow(dead_code)]
#[path = "tola/cli.rs"]
mod cli;
#[path = "tola/standalone.rs"]
mod standalone;

use tola_sdk::AnyResult;

const DECODER: cli::Command = cli::Command(
    "toladec INPUT.tola OUTPUT",
    "Restore the original file format or write WAV for PCM without a saved header. Choose a new output path.",
    &[cli::WORKERS],
);

fn main() -> std::process::ExitCode {
    standalone::run(&DECODER, |call, src, dst| {
        tola_sdk::restore_with_threads(src, dst, call.threads)
    })
}
