# Add TOLA to an application

[Home](../README.md) · [Commands](commands.md) · [C SDK](../archive/sdk/README.md) · [C++, Python, Swift and Kotlin](../archive/sdk/BINDINGS.md)

For simple file conversion you can run the [command-line tools](commands.md) and check the exit status.
Use the SDK when your app needs to play, seek, encode or stream audio directly.
[SDK 0.8.1](https://github.com/studio-nodoka/tola-codec/releases/tag/sdk-v0.8.1) and [CLI 1.2.2](https://github.com/studio-nodoka/tola-codec/releases/tag/cli-v1.2.2) use the TOLA 1.2.0 codec and write TOLA v1 recordings.
Archive decoding uses the faster path automatically on supported processors. Existing files need no conversion.
To inspect or edit a header without decoding the audio, use [`tola::container::Header`](TOLA-v1.md#read-or-write-a-header).

## Rust

Keep the codec checkout together. If your app and `tola-codec` are sibling folders, add this dependency to your app’s `Cargo.toml`.
The package name `tola-archive` covers all presets.

~~~toml
[dependencies]
tola = { package = "tola-archive", path = "../tola-codec/archive" }
~~~

The library supports all presets. This example encodes a WAV, reads up to one second of interleaved audio and restores the complete file. Choose new output paths.

~~~rust
use tola::{AnyResult, ArchiveOptions, Recording, archive, restore_with_threads};

fn main() -> AnyResult<()> {
    let options = ArchiveOptions {
        threads: Some(1),
        verify: true,
        ..Default::default()
    };
    archive("song.wav", "song.tola", &options)?;

    let mut song = Recording::open("song.tola")?;
    let frames = song.frames().min(u64::from(song.format().rate));
    let mut pcm = Vec::new();
    song.read_range(0, frames, &mut pcm)?;
    assert_eq!(pcm.len(), frames as usize * song.format().stride());

    restore_with_threads("song.tola", "restored.wav", options.threads)
}
~~~

Run the example with `cargo run --release` from the folder containing `song.wav`.
`verify: true` checks that the original file can be restored.
To change from Standard, set `preset` in `ArchiveOptions` to `tola::Preset::Fast` or `tola::Preset::Archive`.
Set `seal: true` for quick integrity checks. Use `archive_tagged` to add `KEY=value` tags and an optional JPEG or PNG cover.

## Choosing a worker limit

A worker handles part of a conversion. For a single large file, start with the automatic setting.
If you convert several tracks at once, try one worker per track.

- In Rust use `threads: None` for automatic selection or `Some(1)` for one worker. Pass that setting to `restore_with_threads` too.
- In C use `0` or `1` as the final argument. The [language bindings](../archive/sdk/BINDINGS.md) let you omit the worker limit.
- For the CLI, omit `--threads` or specify `--threads 1`.

The limit applies to one operation. The operating system chooses where each worker runs.
Playback and seeking need no worker setting. On Windows x64 the SDK may reuse up to 7.5 MiB of audio buffers between conversions.

## Playback and seeking

1. Open a `Recording` once. Check `format()`, `sample()`, `channel_mask()` and `frames()`. Use `PcmReader::from_reader` if the app already has a source that can seek.
2. Decode on a worker thread into a buffer. The audio callback can play from that buffer without waiting for file reads.
3. A frame contains one sample per channel. To seek, clear queued audio and call `read_range(first, count, sink)` on the same reader. Frames start at zero. Limit the count to the remaining frames. One call can write several chunks.
4. Check the result before playing the returned audio. To verify the entire recording, call `decode_to` with a sink. A range read checks only the requested audio.

When `native_chunk_frames(first)` returns a count, reading that many frames takes you to a packet boundary and can avoid decoding the same audio twice.

For packed DSD, `dsd_samples()` gives the exact number of one-bit samples per channel. Use `read_dsd` with a starting offset and length in bytes per channel.

## Multichannel PCM

Preserve the sample rate, sample type, speaker mask and channel order. Samples are interleaved, so a frame contains each channel’s sample in order.
A zero speaker mask means the source leaves speaker positions unspecified.

TOLA defaults to Adaptive Multichannel for 3–16 channels of 24-bit integer PCM stored in three bytes per sample.
All three file presets use the same encoding for these recordings. Live uses shorter packets.

The reader follows the file's sample descriptor. Earlier recordings with descriptor 1 use channel groups and report `Compression::Other`. Descriptor 5 selects Adaptive Multichannel. Both can contain the same PCM format. For output compatible with SDK 0.4.0, Rust callers can use `archive_tagged_with_surround(src, dst, &opts, &[], None, SurroundMode::Legacy)`. Existing encoding functions keep their defaults.

## Encode and read Adaptive DSD

For stereo, least-significant-bit-first DSF at DSD64, DSD128 or DSD256, request Adaptive DSD explicitly. Existing calls to `archive` keep their current behavior. Both `Recording` and `PcmReader` identify these files as `Compression::AdaptiveDsd`.

~~~rust
use tola::{ArchiveOptions, Recording, adaptive_dsd, restore};

fn convert() -> tola::AnyResult<()> {
    let options = ArchiveOptions { verify: true, ..Default::default() };
    adaptive_dsd::archive("track.dsf", "track.tola", &options)?;
    let mut file = Recording::open("track.tola")?;
    let mut bytes = Vec::new();
    file.read_dsd(0, file.frames().min(4096), &mut bytes)?;
    file.verify_adaptive_dsd()?;
    restore("track.tola", "restored.dsf")
}
~~~

A range read checks the packets it needs. Full verification checks all packets, the seek table and the recording digest. `restore` recreates the DSF including file padding and tags. On supported x64 processors the library selects vector instructions at runtime. Build the SDK with `--features portable-dsd` to force the portable implementation.

## Identify the compression technology

After opening the file, call `Recording::compression()` or `PcmReader::compression()`.
Use `.display_name()` for a label and omit the extra label when there is no name.
Standard and Fast can both report Adaptive Stereo. Always let the library choose the decoder.

## Live capture and playback

1. Start recording with `LiveEncoder::open` and the input format. Start playback with `LiveDecoder::open`. The decoder reports the format before sending samples.
2. Call `push` for each chunk. Run this on a worker thread because a slow receiver can make writes wait.
3. End on a full audio frame. Call `finish` and check its result even if playback has started.

The [C SDK](../archive/sdk/README.md#live-audio) exposes the same three steps.

## Player plug-ins

For ready-to-install versions of the AIMP, foobar2000, MusicBrainz Picard and VLC plugins, see the [plugin guide](../plugins/README.md). On Apple Silicon, [TOLA for VLC](../plugins/README.md#vlc-on-mac) loads the decoder for one session without modifying VLC.app. The packaged Windows VLC plugin includes a third DLL for tag editing. The instructions below build the Windows playback plugin from source.

### VLC 3 on Windows x64

Build the shared library from the repository root with `cargo build --locked --release --manifest-path archive/Cargo.toml`. Install Zig and get headers matching the VLC installation. Replace the two VLC paths below.

~~~powershell
python archive/vlc/build.py --vlc "C:/Program Files/VideoLAN/VLC" --headers path/to/vlc/include --sdk archive/target/release/tola.dll target/vlc-tola
~~~

Copy both DLLs from `target/vlc-tola/plugins/demux` into VLC’s `plugins/demux` directory and restart VLC. The plug-in accepts PCM recordings of up to eight channels, including 5.1 and 7.1 recordings with Adaptive Multichannel. Keep the [two DLLs](../archive/vlc/README.md) together.

### GStreamer on Linux

Build the native library as above. With the GStreamer development headers and `pkg-config` installed, run the following from the repository root. The source reads completed local PCM recordings, including Adaptive Multichannel. Keep the matching shared library available at runtime.

~~~sh
mkdir -p target/gstreamer
cc -std=c11 -O2 -shared -fPIC -Iarchive/include archive/gstreamer/gsttola.c \
  -Larchive/target/release -ltola $(pkg-config --cflags --libs gstreamer-base-1.0) \
  -o target/gstreamer/libgsttola.so
export GST_PLUGIN_PATH="$PWD/target/gstreamer:$GST_PLUGIN_PATH"
export LD_LIBRARY_PATH="$PWD/archive/target/release:$LD_LIBRARY_PATH"
gst-launch-1.0 uridecodebin uri=tola:///absolute/path/recording.tola ! audioconvert ! autoaudiosink
~~~
