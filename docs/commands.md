# TOLA commands

[Build the CLI](../README.md#convert-a-recording) · [Choose a preset](../README.md#tola-presets) · [Desktop converter](../converter/README.md)

[Download TOLA CLI 1.2.1](https://github.com/studio-nodoka/tola-codec/releases/tag/cli-v1.2.1) for Windows x64 or macOS on Apple Silicon. The package includes `tola`, `tolaenc`, `toladec` and `tola-archive`. [Backup downloads](../README.md#downloads) are also available.

Use `tola` to convert WAV audio, encode [Adaptive DSD](#adaptive-dsd), extract clips or capture a live stream.
Use [`tola-archive`](#preserve-the-original-file) if you need to restore the exact source file or store native DSD.
Choose new names for output files.

## Convert WAV audio

~~~sh
tola encode --verify song.wav song.tola
tola decode song.tola restored.wav
~~~

Standard is the default. Select one preset per file.
These examples show a faster stereo conversion and an Archive conversion with a title and cover image.

~~~sh
tola encode --fast --threads 4 song.wav fast.tola
tola encode --archive --tag "TITLE=Opening Night" --cover cover.jpg song.wav album.tola
~~~

- `--verify` decodes the result and checks the audio against the input before keeping it.
- `--threads 1` limits encoding or decoding to one worker. Use a positive number or omit this option to let TOLA choose.
- Repeat `--tag "KEY=value"` for more tags. Use a JPEG or PNG file with `--cover`.
- Native mono and stereo packets use CRC-32 by default. Use `--blake3` to select BLAKE3 for the recording checksum. [Striped layouts](TOLA-v1.md#stripes) already use BLAKE3.

### Convert several recordings

Use `--batch` to start the program once for a whole album. Give an input and output path for each track.

~~~sh
tola encode --batch --threads 8 --verify one.wav one.tola two.wav two.tola
tola decode --batch one.tola one-restored.wav two.tola two-restored.wav
~~~

TOLA checks the number of paths first. It processes the pairs in order with the same options, including tags, for each file.
It never overwrites a destination. If a pair fails, earlier results stay in place and the batch stops.

### Audio formats

PCM stores a sequence of samples. TOLA accepts 1–256 interleaved channels, including integer audio and 32-bit or 64-bit floating point.
Keep the original sample rate and precision. The compressed bitrate depends on the sound.

### Multichannel audio

Start with Standard and preserve the speaker layout.
TOLA defaults to Adaptive Multichannel for 3–16 channels of 24-bit integer PCM stored in three bytes per sample.
Other formats, including 24 valid bits in a 32-bit word, use a different PCM encoding automatically.
On Windows allow temporary space for the uncompressed audio when converting surround files. The encoder trims the output to the compressed size when it finishes.

Older channel-pair recordings decode automatically. To write files readable by SDK 0.4.0, use `--legacy-surround` with `tola encode`, `tola-archive encode` or `tola encode-live`. This can increase file size. It has no effect on mono or stereo.

~~~sh
tola-archive encode --legacy-surround --verify surround.wav compatible.tola
~~~

## Inspect, verify and extract

~~~sh
tola info song.tola
tola checksum song.tola
tola seek song.tola 48000 96000 clip.wav
~~~

- `info` shows the sample rate, channels, speaker mask and compression name when available.
- `checksum` decodes and checks the entire recording.
- `seek` takes a starting frame and a frame count. A frame holds one sample per channel. The first frame is zero. At 48 kHz this example skips one second and saves the next two.

## Preserve the original file

Build the second tool from the repository root, then add `archive/target/release` to your `PATH`.

~~~sh
cargo build --locked --release --manifest-path archive/Cargo.toml
~~~

~~~sh
tola-archive encode --verify --seal master.aiff master.tola
tola-archive quick-verify master.tola
tola-archive decode master.tola restored.aiff
~~~

This example uses Standard. You can also pass `--fast` or `--archive`.
Here `--verify` compares the restored file with the original byte for byte.
The `--seal` option adds a checksum of the encoded recording so `quick-verify` can check it without decoding the audio.

Supported sources include the following formats.

- WAV, BWF, RF64, BW64 and Wave64 with integer or floating-point PCM in one continuous audio section
- AIFF and supported uncompressed AIFF-C variants
- CAF with interleaved linear PCM at whole-Hz rates, and AU/SND with linear PCM or IEEE float
- DSF and uncompressed DSDIFF (DFF) with native DSD

For FLAC, Apple Lossless and raw PCM, see [converter inputs](../converter/README.md#input-formats).

## Adaptive DSD

Choose `--adaptive-dsd` for a stereo DSF recorded at DSD64, DSD128 or DSD256. It keeps the original one-bit audio, file header, padding and tags. Standard, Fast, Archive and Live keep their existing behavior. Leave off this option for DFF, multichannel DSF or other DSF layouts supported by `tola-archive`.

~~~sh
tola encode --adaptive-dsd --verify input.dsf music.tola
tola info music.tola
tola verify-dsd music.tola
tola decode music.tola restored.dsf
~~~

You can also use `tola-archive encode --adaptive-dsd --seal --verify` to include an encoded-data checksum for `quick-verify`. Both tools accept `read-dsd music.tola 0 4096` to write the first 4,096 packed bytes from each channel to standard output. Output alternates left and right bytes, with the earliest bit first in the most significant position.

Adaptive DSD requires a 92-byte header, least-significant-bit-first packing, 4,096 bytes per channel block and at most 16 MiB after the audio. An unsupported input or a conflicting preset returns an error. Use TOLA 1.2.0 or SDK 0.8.0 to read these files.

## Capture Live audio

Live works before you know how long the recording will be.
Use Bash or Windows Command Prompt so the shell passes binary data unchanged.
This example reads raw 48 kHz stereo, 16-bit signed little-endian PCM without a WAV header.

~~~sh
tola encode-live 48000 2 16 < input.pcm > capture.tola
tola decode-live < capture.tola > restored.pcm
~~~

The arguments give the sample rate in Hz, channel count and bits per sample.

- Use `f32` or `f64` for floating point. Integer samples are unsigned at one byte and signed little-endian at larger widths.
- For 24 valid bits left-aligned in 32-bit words, use `tola encode-live --valid-bits 24 48000 2 32`.
- For packed 24-bit 5.1 audio with back speakers in WAVE order, use `tola encode-live --channel-mask 0x3f 48000 6 24`. Use the source mask when known. Zero means unspecified.

For native mono, native stereo and Adaptive Multichannel, each full Live packet holds 6,144 frames.
At 48 kHz that is 128 ms of audio before processing and transport time. End on a complete frame and let the encoder finish so players can seek in the saved file.

## Find more commands

Run `tola help encode` for one command or `tola help all` for the WAV and Live options.
Run `tola-archive help all` for ReplayGain, cue sheets, attachments and metadata editing.
