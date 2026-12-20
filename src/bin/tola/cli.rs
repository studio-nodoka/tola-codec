//! Argument parsing and help shared by the command-line tools.
use crate::AnyResult;
use std::{env, ffi::OsString, num::NonZeroUsize};

pub struct Opt(pub &'static str, pub &'static str);
pub struct Command(pub &'static str, pub &'static str, pub &'static [&'static [Opt]]);

pub const WORKERS: &[Opt] = &[Opt(
    "--threads N",
    "Worker budget, 1 or greater. Defaults to the available CPUs.",
)];
pub const LEGACY_SURROUND: Opt = Opt(
    "--legacy-surround",
    "Encode packed 24-bit surround in channel pairs for older decoders. Other inputs are unchanged.",
);
pub const FILE_OPTIONS: &[Opt] = &[
    LEGACY_SURROUND,
    Opt("--fast", "Use Fast for higher stereo throughput. Standard and Fast use Adaptive Stereo. Cannot be combined with --archive."),
    Opt("--archive", "Use Extended Stereo for smaller stereo files. Adaptive Multichannel uses the same audio coding with all file presets. Cannot be combined with --fast."),
];

impl Command {
    pub fn name(&self) -> &'static str {
        self.0.split_ascii_whitespace().next().unwrap()
    }
    fn options(&self) -> impl Iterator<Item = &Opt> {
        self.2.iter().flat_map(|group| group.iter())
    }
    pub fn usage(&self, tool: &str) -> String {
        let options = if self.2.is_empty() { "" } else { " [OPTIONS]" };
        if self.name() == tool {
            return format!("Usage: {tool}{options}{}", &self.0[tool.len()..]);
        }
        format!(
            "Usage: {tool} {}{options}{}",
            self.name(),
            &self.0[self.name().len()..]
        )
    }
    pub(super) fn help(&self, tool: &str) {
        println!("{}\n\n{}\n", self.1, self.usage(tool));
        for Opt(syntax, about) in self.options() {
            println!("  {syntax:<34} {about}");
        }
        println!("  {:<34} Show help for this command.", "-h, --help");
        if self.name() == tool {
            println!("  {:<34} Show the version.", "-V, --version");
            println!("\nUse -- before paths starting with '-'.");
        }
    }
}

pub struct Invocation {
    pub command: &'static Command,
    pub operands: Vec<OsString>,
    pub flags: Vec<(&'static str, Vec<OsString>)>,
    pub threads: Option<usize>,
}

impl Invocation {
    pub fn arguments_error(&self, tool: &str) -> String {
        let next = self
            .command
            .0
            .split_ascii_whitespace()
            .nth(self.operands.len() + 1);
        let problem = match next {
            Some(required) if !required.starts_with('[') => format!("missing {required}"),
            _ => format!(
                "unexpected arguments (received {} positional arguments)",
                self.operands.len()
            ),
        };
        format!("{problem}.\n{}", self.command.usage(tool))
    }
    pub fn has(&self, name: &str) -> bool {
        self.flags.iter().any(|(key, _)| *key == name)
    }
    pub fn value(&self, name: &str) -> Option<&OsString> {
        self.flags.iter().rev().find(|(key, _)| *key == name)?.1.first()
    }
}

pub fn number<T: std::str::FromStr>(value: &OsString, label: &str) -> AnyResult<T> {
    value
        .to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid {label} {value:?}. Use a nonnegative whole number in range.").into())
}

fn count_threads(value: &OsString) -> AnyResult<usize> {
    Ok(value
        .to_str()
        .and_then(|s| s.parse::<NonZeroUsize>().ok())
        .ok_or_else(|| {
            format!("invalid --threads {value:?}. Use a positive integer, for example --threads 4.")
        })?
        .get())
}

// Only run the spelling check after a parse error. Prefer an unambiguous nearby name.
fn suggestion<'a>(word: &str, names: impl Iterator<Item = &'a str>) -> String {
    let mut ranked = Vec::new();
    for name in names.filter(|n| n.len().abs_diff(word.len()) <= 2) {
        let mut row: Vec<_> = (0..=name.len()).collect();
        for (i, left) in word.bytes().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            for (j, right) in name.bytes().enumerate() {
                let above = row[j + 1];
                row[j + 1] = (diagonal + usize::from(left != right)).min(above.min(row[j]) + 1);
                diagonal = above;
            }
        }
        let distance = row[name.len()];
        if distance <= 2 {
            ranked.push((distance, name));
        }
    }
    ranked.sort_unstable();
    match ranked.as_slice() {
        [(best, name), rest @ ..] if rest.first().is_none_or(|(n, _)| n > best) => {
            format!(" Did you mean '{name}'?")
        }
        _ => String::new(),
    }
}

pub fn run(
    tool: &str,
    about: &str,
    commands: &'static [Command],
    execute: fn(&Invocation) -> AnyResult<()>,
) -> AnyResult<()> {
    let mut args = env::args_os().skip(1).peekable();
    let mut threads = None;
    // Keep the original global thread-budget syntax as well as command-local options.
    if let Some(first) = args.peek().and_then(|v| v.to_str())
        && (first == "--threads" || first.starts_with("--threads="))
    {
        let first = args.next().unwrap();
        let value = match first.to_str().unwrap().split_once('=') {
            Some((_, n)) => OsString::from(n),
            None => args.next().ok_or("--threads requires a positive integer")?,
        };
        threads = Some(count_threads(&value)?);
    }
    let lookup = |s: &OsString| {
        commands.iter().find(|c| s == c.name()).ok_or_else(|| {
            format!(
                "unknown command {s:?}.{} Try '{tool} --help'.",
                suggestion(&s.to_string_lossy(), commands.iter().map(Command::name))
            )
        })
    };
    let first = args.next();
    match first.as_ref().map(|v| v.to_str().unwrap_or("")) {
        Some("--version" | "-V") => {
            if args.next().is_some() {
                return Err(format!("Usage: {tool} --version").into());
            }
            println!("{tool} {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("help" | "--help" | "-h") | None => {
            if let Some(topic) = args.next() {
                if args.next().is_some() {
                    return Err(format!("Usage: {tool} help [COMMAND|all]").into());
                }
                if topic == "all" {
                    for command in commands {
                        command.help(tool);
                        println!();
                    }
                } else {
                    lookup(&topic)?.help(tool);
                }
            } else {
                println!("{about}\n\nUsage: {tool} COMMAND [OPTIONS] [ARGUMENTS]\n");
                for c in commands {
                    println!(
                        "  {:<20} {}",
                        c.name(),
                        c.1.split_once(". ")
                            .map_or(c.1, |(first, _)| first)
                            .trim_end_matches('.')
                    );
                }
                println!(
                    "\nUse '{tool} help COMMAND' for options and '{tool} help all' for the complete reference."
                );
                println!(
                    "Use --threads N to set the encode/decode worker budget."
                );
                println!(
                    "Use -h or --help for help, -V or --version for the version, and -- before paths starting with '-'."
                );
            }
            return Ok(());
        }
        _ => {}
    }
    let op = first.unwrap();
    if op.to_str().is_some_and(|s| s.starts_with('-')) {
        return Err(format!("expected a command before {op:?}. Put command options after the command, for example '{tool} encode --archive INPUT.wav OUTPUT.tola'. See '{tool} --help'.").into());
    }
    let command = lookup(&op)?;
    let result = parse_command(tool, command, args, threads, commands).and_then(|call| match call {
        Some(call) => execute(&call),
        None => Ok(()),
    });
    result.map_err(|error| {
        format!(
            "{}: {error}\nSee '{tool} {} --help'.",
            command.name(),
            command.name()
        )
        .into()
    })
}

pub(super) fn parse_command(
    tool: &str,
    command: &'static Command,
    mut args: impl Iterator<Item = OsString>,
    threads: Option<usize>,
    commands: &[Command],
) -> AnyResult<Option<Invocation>> {
    let mut call = Invocation {
        command,
        operands: Vec::new(),
        flags: Vec::new(),
        threads,
    };
    while let Some(arg) = args.next() {
        if arg == "--" {
            call.operands.extend(args);
            break;
        }
        if arg == "-h" || arg == "--help" {
            command.help(tool);
            return Ok(None);
        }
        let Some(token) = arg.to_str().filter(|s| s.starts_with('-') && *s != "-") else {
            call.operands.push(arg);
            continue;
        };
        // The cue grammar allows a range that starts at the beginning, e.g. -2.01.
        if command.name() == "extract-cue"
            && token[1..].split_once('.').is_some_and(|(t, i)| {
                !t.is_empty() && !i.is_empty() && t.bytes().chain(i.bytes()).all(|b| b.is_ascii_digit())
            })
        {
            call.operands.push(arg);
            continue;
        }
        let (key, inline) = token.split_once('=').map_or((token, None), |(k, v)| (k, Some(v)));
        let Some(opt) = command
            .options()
            .chain(WORKERS)
            .find(|o| o.0.split_ascii_whitespace().next() == Some(key))
        else {
            let accepts: Vec<_> = commands
                .iter()
                .filter(|c| {
                    c.options()
                        .any(|o| o.0.split_ascii_whitespace().next() == Some(key))
                })
                .map(Command::name)
                .collect();
            let hint = if accepts.is_empty() {
                suggestion(
                    key,
                    command
                        .options()
                        .map(|o| o.0.split_ascii_whitespace().next().unwrap()),
                )
            } else {
                format!(" Use {key} with {}.", accepts.join(" or "))
            };
            let fix = if hint.is_empty() {
                " For a path beginning with '-', put -- before the path."
            } else {
                &hint
            };
            let kind = if command.name() == tool { "unknown" } else { "unrecognized" };
            return Err(format!("{kind} option {token:?}.{fix}").into());
        };
        let mut words = opt.0.split_ascii_whitespace();
        let name = words.next().unwrap();
        let arity = words.count();
        let mut values = Vec::with_capacity(arity);
        if let Some(v) = inline {
            if arity == 0 {
                return Err(format!("{name} takes no value. Use {name} by itself.").into());
            }
            if arity != 1 {
                return Err(format!("supply the arguments separately as {}", opt.0).into());
            }
            values.push(OsString::from(v));
        }
        while values.len() < arity {
            values.push(
                args.next()
                    .ok_or_else(|| format!("missing value for {name}. Use {}.", opt.0))?,
            );
        }
        match name {
            "--threads" => {
                if call.threads.is_some() {
                    return Err("worker budget supplied twice. Give --threads only once.".into());
                }
                call.threads = Some(count_threads(&values[0])?);
            }
            "--archive" | "--fast" | "--lossywav" | "--lossywav-quality" if call.has(name) => {
                return Err(format!("duplicate {name} option").into());
            }
            "--archive" | "--fast" if call.has("--fast") || call.has("--archive") => {
                return Err("--fast and --archive are mutually exclusive. Choose only one preset.".into());
            }
            _ => call.flags.push((name, values)),
        }
    }
    Ok(Some(call))
}
