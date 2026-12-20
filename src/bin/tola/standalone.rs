use crate::{
    AnyResult,
    cli::{self, Command, Invocation},
};
use std::{env, ffi::OsStr, process::ExitCode};

pub(super) fn run(
    command: &'static Command,
    convert: fn(&Invocation, &OsStr, &OsStr) -> AnyResult<()>,
) -> ExitCode {
    let tool = command.name();
    let invoke = || -> AnyResult<()> {
        let mut args = env::args_os().skip(1).peekable();
        if args.peek().is_none() {
            command.help(tool);
            return Ok(());
        }
        if args.peek().is_some_and(|a| a == "-V" || a == "--version") {
            if args.len() != 1 {
                return Err(format!("Usage: {tool} --version").into());
            }
            println!("{tool} {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        let Some(call) = cli::parse_command(tool, command, args, None, &[])? else {
            return Ok(());
        };
        let [src, dst] = call.operands.as_slice() else {
            return Err(call.arguments_error(tool).into());
        };
        convert(&call, src, dst)
    };
    match invoke() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{tool}: {e}\nSee '{tool} --help'.");
            ExitCode::FAILURE
        }
    }
}
