use super::cli::{FILE_OPTIONS, Command, Opt, WORKERS};

const DEVICE: &[Opt] = &[Opt(
    "--device",
    "Use the bounded mono/stereo 16-bit device transport.",
)];
pub const COMMANDS: &[Command] = &[
    Command(
        "encode SOURCE_AUDIO OUTPUT.tola",
        "Archive an audio file with its source wrapper for exact restoration. Inputs include WAV, RF64/BW64, Wave64, AIFF/AIFC, CAF, AU/SND, DSF and DSDIFF.",
        &[
            WORKERS,
            FILE_OPTIONS,
            &[
                Opt("--adaptive-dsd", "Encode stereo LSB-first DSF at DSD64, DSD128 or DSD256. Use without --fast or --archive."),
                Opt("--seal", "Store a hash of the encoded audio, index and footer."),
                Opt(
                    "--verify",
                    "Restore the result and compare every byte against the source.",
                ),
            ],
        ],
    ),
    Command(
        "decode INPUT.tola ORIGINAL_AUDIO",
        "Restore the original archived file, including its wrapper.",
        &[WORKERS],
    ),
    Command(
        "seal INPUT.tola OUTPUT.tola",
        "Verify a recording and write a sealed copy.",
        &[],
    ),
    Command(
        "verify-dsd INPUT.tola",
        "Check all Adaptive DSD packets, seek offsets and the recording digest.",
        &[],
    ),
    Command(
        "quick-verify INPUT.tola",
        "Verify the encoded data of a sealed recording.",
        &[],
    ),
    Command(
        "pcm-md5 INPUT.tola",
        "Calculate a FLAC-compatible PCM MD5 for 4–32 valid integer bits.",
        &[],
    ),
    Command(
        "read INPUT.tola FIRST_FRAME FRAME_COUNT",
        "Write a zero-based PCM frame range to stdout.",
        &[],
    ),
    Command(
        "read-dsd INPUT.tola FIRST_OCTET OCTETS",
        "Write a range of packed native DSD to stdout, in per-channel octets.",
        &[],
    ),
    Command(
        "index INPUT.tola OUTPUT.tola [FRAME|X ...]",
        "Write a seek table with frame offsets and optional empty slots (X).",
        &[&[Opt("--pcm-md5", "Also store the FLAC-compatible PCM MD5.")]],
    ),
    Command(
        "packet-layout INPUT.tola",
        "List the recording's packet layout.",
        &[],
    ),
    Command(
        "edit INPUT.tola OUTPUT.tola",
        "Write a copy with selected metadata changes.",
        &[&[
            Opt(
                "--remove-tag KEY",
                "Remove all values of the named tag. Repeatable.",
            ),
            Opt(
                "--remove-picture INDEX",
                "Remove a picture by zero-based index. Repeatable.",
            ),
            Opt("--track-gain", "Write measured ReplayGain track gain and peak."),
        ]],
    ),
    Command("gain INPUT.tola", "Print ReplayGain track gain and peak.", &[]),
    Command(
        "album-gain INPUT.tola [INPUT.tola ...]",
        "Print ReplayGain album gain and peak for a set of recordings.",
        &[],
    ),
    Command(
        "import-cue INPUT.tola SHEET.cue OUTPUT.tola",
        "Import a text cue sheet into a copy of a recording.",
        &[],
    ),
    Command(
        "export-cue INPUT.tola OUTPUT.cue",
        "Export a text cue sheet.",
        &[],
    ),
    Command(
        "read-track INPUT.tola TRACK",
        "Write a track from an embedded cue sheet to PCM on stdout.",
        &[],
    ),
    Command(
        "read-cue SHEET.cue TRACK",
        "Write a track from a linked cue sheet to PCM on stdout.",
        &[],
    ),
    Command(
        "import-apetag INPUT.tola TAG_OR_MEDIA OUTPUT.tola",
        "Import an APEv2 tag into a copy of a recording.",
        &[],
    ),
    Command(
        "export-apetag INPUT.tola OUTPUT.tag",
        "Recover the original imported APEv2 tag.",
        &[],
    ),
    Command(
        "write-apetag INPUT.tola OUTPUT.tag",
        "Create an APEv2 tag from the current metadata.",
        &[],
    ),
    Command(
        "import-application INPUT.tola BLOCK.bin OUTPUT.tola",
        "Import a FLAC APPLICATION block body.",
        &[],
    ),
    Command(
        "export-application INPUT.tola INDEX OUTPUT.bin",
        "Export a FLAC APPLICATION block body by zero-based index.",
        &[],
    ),
    Command(
        "add-attachments INPUT OUTPUT TYPE FILE [TYPE FILE ...]",
        "Add post-audio attachments. Each type is four bytes.",
        &[],
    ),
    Command(
        "remove-attachment INPUT OUTPUT INDEX",
        "Remove a post-audio attachment by zero-based index.",
        &[],
    ),
    Command(
        "list-attachments INPUT",
        "List attachment indices, types, sizes and hashes.",
        &[],
    ),
    Command(
        "extract-attachment INPUT INDEX OUTPUT",
        "Save an attachment by zero-based index.",
        &[],
    ),
    Command(
        "verify-attachments INPUT",
        "Verify hashes for the post-audio attachments.",
        &[],
    ),
    Command(
        "split-hybrid INPUT.tola BASE.tola CORRECTION.tola [DISCARD_BITS]",
        "Create a reduced-precision base and a lossless correction. Supply DISCARD_BITS or --target-kbps.",
        &[&[
            Opt(
                "--shape",
                "Use first-order error feedback when reducing precision.",
            ),
            Opt(
                "--target-kbps RATE",
                "Search for a base file that meets this average decimal kbit/s target.",
            ),
        ]],
    ),
    Command(
        "join-hybrid BASE.tola CORRECTION.tola ORIGINAL_AUDIO",
        "Restore the original audio from a matching base and correction.",
        &[],
    ),
    Command(
        "broadcast",
        "Wrap live TOLA from stdin in a joinable transport on stdout.",
        &[DEVICE],
    ),
    Command(
        "join-broadcast",
        "Read a transport fragment from stdin and write PCM to stdout.",
        &[DEVICE],
    ),
];
