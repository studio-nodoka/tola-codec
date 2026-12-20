use super::cli::{FILE_OPTIONS, Command, Opt, WORKERS};

const BATCH: &[Opt] = &[Opt(
    "--batch",
    "Process INPUT OUTPUT pairs in order with the same options. Stop at the first error.",
)];

const METADATA: &[Opt] = &[
    Opt(
        "--tag KEY=VALUE",
        "Set a UTF-8 comment. Repeat for multiple tags or values.",
    ),
    Opt("--cover FILE", "Embed cover art (JPEG or PNG)."),
    Opt("--id3 FILE", "Embed an ID3 tag."),
    Opt("--cuesheet BODY", "Embed a FLAC-format binary cue sheet body."),
    Opt(
        "--picture TYPE MIME DESCRIPTION FILE",
        "Add a typed picture. Repeat for multiple pictures.",
    ),
    Opt(
        "--picture-block BODY",
        "Add a FLAC-format binary picture body. Repeatable.",
    ),
    Opt(
        "--padding BYTES",
        "Reserve header space for in-place edits. Zero removes padding.",
    ),
];
const DIGEST: &[Opt] = &[Opt(
    "--blake3",
    "Use BLAKE3-128 for the native recording checksum.",
)];

pub const COMMANDS: &[Command] = &[
    Command(
        "encode INPUT OUTPUT.tola",
        "Compress a WAV using Standard (default), Fast or Archive. Adaptive Multichannel is automatic for packed 24-bit integer PCM with 3-16 channels.",
        &[
            WORKERS, BATCH, FILE_OPTIONS, DIGEST, METADATA, super::lossywav::OPTIONS,
            &[Opt("--adaptive-dsd", "Encode stereo LSB-first DSF at DSD64, DSD128 or DSD256. Use without --fast or --archive."),
              Opt("--verify", "Check decoded PCM against the input (the processed WAV with --lossywav) or verify the complete Adaptive DSD source.")],
        ],
    ),
    Command(
        "decode INPUT.tola OUTPUT",
        "Decode to WAV or restore the original DSF for Adaptive DSD.",
        &[WORKERS, BATCH],
    ),
    Command(
        "read-dsd INPUT.tola FIRST_OCTET OCTETS",
        "Write a range of packed, MSB-first DSD to stdout. Units are bytes per channel.",
        &[],
    ),
    Command(
        "verify-dsd INPUT.tola",
        "Check all Adaptive DSD packets, seek offsets and the recording digest.",
        &[],
    ),
    Command(
        "encode-live RATE CHANNELS BITS",
        "Encode interleaved PCM from stdin to stdout. RATE is in Hz, CHANNELS is 1–256, and BITS is 1–2040, f32 or f64. Integer PCM uses whole little-endian bytes with valid bits left-aligned.",
        &[
            WORKERS,
            &[
                super::cli::LEGACY_SURROUND,
                Opt(
                    "--channel-mask MASK",
                    "Speaker mask in decimal or 0x-prefixed hex.",
                ),
                Opt(
                    "--valid-bits N",
                    "Integer precision when padded, e.g. BITS of 32 and 24 valid bits.",
                ),
                Opt(
                    "--raw",
                    "Write standalone T6D1 for full 16/24-bit mono/stereo. Accepts only the thread option.",
                ),
            ],
            DIGEST,
            METADATA,
        ],
    ),
    Command(
        "decode-live",
        "Decode a live TOLA or T6D1 stream from stdin to interleaved PCM on stdout.",
        &[WORKERS],
    ),
    Command(
        "info INPUT.tola",
        "Show the audio format, tags and available recording information.",
        &[],
    ),
    Command(
        "checksum INPUT.tola",
        "Verify the whole recording and print its PCM checksum.",
        &[
            WORKERS,
            &[Opt(
                "--stored",
                "Print the stored checksum without decoding audio.",
            )],
        ],
    ),
    Command(
        "seek INPUT.tola START_FRAME FRAME_COUNT OUTPUT.wav",
        "Extract an exact frame range. The first frame is zero.",
        &[&[Opt("--no-index", "Find the range without using the seek table.")]],
    ),
    Command(
        "tag INPUT.tola [OUTPUT.tola]",
        "Write edited metadata to a new file, or use --in-place with one path.",
        &[
            &[
                Opt(
                    "--in-place",
                    "Edit the existing header. The edit must fit its reserved space.",
                ),
                Opt(
                    "--clear-tags",
                    "Remove existing text tags before applying subsequent edits.",
                ),
            ],
            METADATA,
        ],
    ),
    Command(
        "extract-cover INPUT.tola OUTPUT",
        "Save the embedded cover image.",
        &[],
    ),
    Command(
        "extract-picture INPUT.tola INDEX OUTPUT",
        "Save the image at a zero-based picture index.",
        &[],
    ),
    Command(
        "extract-picture-block INPUT.tola INDEX OUTPUT",
        "Save the complete binary picture body at a zero-based index.",
        &[],
    ),
    Command("extract-id3 INPUT.tola OUTPUT", "Save the embedded ID3 tag.", &[]),
    Command(
        "extract-cuesheet INPUT.tola OUTPUT",
        "Save the embedded binary cue sheet body.",
        &[],
    ),
    Command(
        "extract-cue INPUT.tola RANGE OUTPUT.wav",
        "Extract a cue range such as 2.01-3.01. Either endpoint may be omitted.",
        &[],
    ),
    Command(
        "recover INPUT.tola START_BYTE OUTPUT.wav",
        "Recover verified audio starting at a byte offset.",
        &[&[
            Opt(
                "--timeline",
                "Fill gaps with silence. Exit status 2 means gaps were filled.",
            ),
            Opt(
                "--frames COUNT",
                "Set the timeline length for a live recording with a missing footer. Requires --timeline.",
            ),
        ]],
    ),
    Command(
        "join-live FORMAT.tola",
        "Read a live fragment on stdin and write PCM on stdout using a matching format header.",
        &[],
    ),
];
