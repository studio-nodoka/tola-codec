# TOLA commands

[Download CLI 1.2.2](https://github.com/studio-nodoka/tola-codec/releases/tag/cli-v1.2.2) · [Run the CLI](../README.md#convert-a-recording) · [Choose a preset](../README.md#tola-presets) · [Desktop converter](../converter/README.md)

Choose a new name for each output file. Use quotes around paths that contain spaces.

## Convert WAV audio

Use `tola encode` to compress a WAV and `tola decode` to restore it. Standard is the default preset.

~~~sh
tola encode --verify song.wav song.tola
tola decode song.tola restored.wav
~~~

For a single file, you can also use `tolaenc`. It accepts WAV, AIFF, CAF, AU and supported DSF and DFF files.

~~~sh
tolaenc --verify "My Song.wav" "My Song.tola"
toladec "My Song.tola" "My Song restored.wav"
~~~

- Add `--fast` for faster stereo encoding or `--archive` for smaller stereo files.
- Use `--verify` to check the decoded audio against the encoder’s input.
- Use `--threads 4` to limit the tool to four workers. Omit it for automatic selection.

With `tola encode`, repeat `--tag` to add more tags. Use a JPEG or PNG file with `--cover`. Add `--blake3` to select a BLAKE3 checksum for mono or stereo PCM.

~~~sh
tola encode --archive --tag "TITLE=Opening Night" --cover cover.jpg song.wav album.tola
~~~

### Optional lossyWAV preprocessing

**Keep the original WAV.** `--lossywav` permanently discards some audio detail. Omit it for lossless encoding.

Use TOLA CLI 1.2.2 or later. Install [lossyWAV](https://wiki.hydrogenaudio.org/index.php?title=Lossywav) separately and add it to your `PATH`, or set `TOLA_LOSSYWAV` to the full path of its executable.

Use a 16-, 24- or 32-bit integer WAV with 1–8 channels at 32 kHz or above. Use packed 24-bit samples for 24-bit audio. Allow temporary space for one uncompressed WAV.

~~~sh
tolaenc --lossywav --verify song.wav song.lossy.tola
~~~

To choose a quality, add `--lossywav-quality` followed by `extraportable`, `portable`, `economic`, `standard` (default), `high`, `extreme` or `insane`.

~~~sh
tola encode --lossywav --lossywav-quality high --verify song.wav song.high.tola
~~~

With `--lossywav`, `--verify` compares the decoded audio with the processed WAV. You can decode the file with `tola decode` without installing lossyWAV.

### Convert several recordings

Use `--batch` to start the program once for a whole album. Give an input and output path for each track.

~~~sh
tola encode --batch --threads 8 --verify one.wav one.tola two.wav two.tola
tola decode --batch one.tola one-restored.wav two.tola two-restored.wav
~~~

TOLA checks the number of paths first. It processes the pairs in order with the same options, including tags, for each file.
It never overwrites a destination. If a pair fails, earlier results stay in place and the batch stops.

### Audio formats

For lossless encoding, use WAV files with 1–256 interleaved channels. TOLA accepts integer samples and 32-bit or 64-bit floating-point samples.

### Multichannel audio

Use Standard for surround WAVs. TOLA selects Adaptive Multichannel automatically for 3–16 channels of packed 24-bit PCM. On Windows, allow enough free space for an uncompressed copy.

For players that require the older channel-pair format, add `--legacy-surround` to `tola encode`, `tola-archive encode` or `tola encode-live`.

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

Use `tola-archive` to restore the original file, including its header and metadata.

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

Choose `--adaptive-dsd` for a stereo DSF recorded at DSD64, DSD128 or DSD256. It keeps the original one-bit audio, file header, padding and tags. Leave off this option for DFF, multichannel DSF or other DSF layouts supported by `tola-archive`.

~~~sh
tola encode --adaptive-dsd --verify input.dsf music.tola
tola info music.tola
tola verify-dsd music.tola
tola decode music.tola restored.dsf
~~~

You can also use `tola-archive encode --adaptive-dsd --seal --verify` to include an encoded-data checksum for `quick-verify`. Both tools accept `read-dsd music.tola 0 4096` to write the first 4,096 packed bytes from each channel to standard output. Output alternates left and right bytes, with the earliest bit first in the most significant position.

Adaptive DSD requires a 92-byte header, least-significant-bit-first packing, 4,096 bytes per channel block and at most 16 MiB after the audio.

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

Stop the input on a complete frame and let the encoder finish so you can seek in the saved file.

## Find more commands

Run `tolaenc --help` for the standalone encoder, `tola encode --help` for WAV encoding or `tola help all` for all commands.
Run `tola-archive help all` for ReplayGain, cue sheets, attachments and metadata editing.
