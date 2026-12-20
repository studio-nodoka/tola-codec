<img src="docs/assets/tola.svg" alt="TOLA" width="320">

**TOLA is a lossless audio codec that delivers compression beyond FLAC-8 at throughput speeds higher than FLAC-0**

## Downloads

<!-- converter-downloads -->

**[TOLA Converter 0.9.5](https://github.com/studio-nodoka/tola-codec/releases/tag/converter-v0.9.5)** · Windows x64 ([installer][windows-installer] · [portable app][windows-portable]) · macOS (Apple Silicon) ([installer][macos-installer] · [portable app][macos-portable])

[windows-installer]: https://github.com/studio-nodoka/tola-codec/releases/download/converter-v0.9.5/TOLA-Converter-0.9.5-windows-x64-setup.exe
[windows-portable]: https://github.com/studio-nodoka/tola-codec/releases/download/converter-v0.9.5/TOLA-Converter-0.9.5-windows-x64-portable.exe
[macos-installer]: https://github.com/studio-nodoka/tola-codec/releases/download/converter-v0.9.5/TOLA-Converter-0.9.5-macos-arm64-setup.app.zip
[macos-portable]: https://github.com/studio-nodoka/tola-codec/releases/download/converter-v0.9.5/TOLA-Converter-0.9.5-macos-arm64-portable.zip

<!-- /converter-downloads -->

**[TOLA CLI 1.2.2](https://github.com/studio-nodoka/tola-codec/releases/tag/cli-v1.2.2)** · [Windows x64 (ZIP)](https://github.com/studio-nodoka/tola-codec/releases/download/cli-v1.2.2/TOLA-CLI-1.2.2-windows-x64.zip) · [macOS (Apple Silicon, DMG)](https://github.com/studio-nodoka/tola-codec/releases/download/cli-v1.2.2/TOLA-CLI-1.2.2-macos-arm64.dmg)

**[TOLA SDK 0.8.1](https://github.com/studio-nodoka/tola-codec/releases/tag/sdk-v0.8.1)** · [Windows x64 (ZIP)](https://github.com/studio-nodoka/tola-codec/releases/download/sdk-v0.8.1/tola-c-sdk-0.8.1-x86_64-pc-windows-msvc.zip) · [macOS (Apple Silicon, ZIP)](https://github.com/studio-nodoka/tola-codec/releases/download/sdk-v0.8.1/tola-c-sdk-0.8.1-aarch64-apple-darwin.zip)

**[TOLA Integration for Mac 0.1.0](plugins/macos/README.md)** · [Apple Silicon disk image](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/macos/TOLA-Integration-0.1.0-macos-arm64.dmg) · Play recordings in Finder and compatible apps, preview covers and search music tags. Requires macOS 15 or later.

**[TOLA Windows Integration 0.1.0](plugins/windows/README.md)** · [Windows x64 installer](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/windows/TOLA-Windows-Integration-0.1.0-windows-x64.msi) · Add Media Foundation playback, show tags and covers in File Explorer, or enable both.

**[TOLA integration 0.2.0 for FFmpeg 9.0.2](plugins/ffmpeg/README.md)** · [Apple Silicon tools](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64.dmg) · [Mac source](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64-source.zip) · [Windows x64 tools](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-windows-x64.zip) · [Windows source](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-windows-x64-source.zip) · Uses [FFmpeg](https://ffmpeg.org/) under the [GNU LGPL 2.1 or later](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html).

**[Plugins for Windows x64](plugins/README.md)** · [AIMP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/aimp/aimp_tola-0.1.0-windows-x64.aimppack) · [foobar2000](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/foobar2000/foo_input_tola.fb2k-component) · [MusicBrainz Picard](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/picard/tola-picard-0.1.0.zip) · [VLC](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/vlc/TOLA-VLC-0.1.0-windows-x64.zip)

**[Plugins for macOS (Apple Silicon)](plugins/README.md#macos-apple-silicon)** · [foobar2000](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/foobar2000/macos-arm64/foo_input_tola.fb2k-component) · [MusicBrainz Picard](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/picard/tola-picard-0.1.0.zip) · [VLC](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/vlc/TOLA-VLC-0.1.0-macos-arm64.dmg)

## Guides

[Converter guide](converter/README.md) · [Plugin guide](plugins/README.md) · [Performance report](https://studio-nodoka.github.io/tola-codec/) · [TOLA container format](docs/TOLA-v1.md) · [Command line](docs/commands.md) · [Rust](docs/integration.md) · [C](archive/sdk/README.md) · [C++, Python, Swift and Kotlin](archive/sdk/BINDINGS.md)

## Features

- **Performance:** On average, compared to FLAC-8, TOLA Standard compresses 3% smaller for stereo recordings and 12% smaller for multichannel recordings.
  - **[Single core](#one-core):** Compared with FLAC-0, Standard encodes stereo 8% faster and decodes 80% faster. On multichannel, TOLA encodes 34% faster and decodes 39% faster.
  - **[Multicore](#up-to-eight-workers):** On multicore setups, the advantage is even more prominent. Standard encodes up to 263% faster and decodes up to 779% faster than FLAC-0.
- **Container format:** A [`.tola` file](docs/TOLA-v1.md) keeps audio, tags, artwork and seek information together.
- **Files and CDs:** Convert files and folders or rip audio CDs.
- **PCM audio:** Store 1–256 channels, including 32-bit and 64-bit floating-point recordings.
- **Native DSD:** Preserve DSD audio from [supported DSF and DFF files](docs/commands.md#preserve-the-original-file).
- **Sample-accurate seeking:** Jump to an exact sample or extract a clip without decoding the whole track.
- **Live capture:** [Start playback during recording](docs/commands.md#capture-live-audio) and seek through the finished file.
- **Metadata:** Add tags, cover art and cue sheets.
- **ReplayGain:** Save volume information so players can match loudness across tracks without changing the recorded samples.
- **Verification:** Use [`--verify`](docs/commands.md#convert-wav-audio) to check the decoded audio against the encoder’s input.
- **Optional lossyWAV preprocessing:** In CLI 1.2.2 or later, use [`--lossywav`](docs/commands.md#optional-lossywav-preprocessing) to make a smaller, lossy copy. Keep the original WAV.
- **Batch conversion:** [Convert an album in one command](docs/commands.md#convert-several-recordings).
- **Parallel processing:** Use multiple CPU cores to process separate blocks at once or limit the number of worker threads.

## Convert a recording

If you already have [TOLA Converter](converter/README.md), drop in a file, leave **Standard** selected and click **Convert**.

[Download the CLI](#downloads) and add the folder containing the TOLA tools to your `PATH`. Open a terminal in the folder containing `song.wav` and choose new names for the output files.

~~~sh
tola encode --verify song.wav song.tola
tola info song.tola
tola decode song.tola restored.wav
~~~

Use [`tolaenc`](docs/commands.md#convert-wav-audio) to encode a single file or [`tola-archive`](docs/commands.md#preserve-the-original-file) to preserve the entire source file, including its header and metadata.

## TOLA presets

| Preset | When to use it | Command-line choice |
| --- | --- | --- |
| **Standard** | Start here for music libraries and surround audio | Default |
| **Fast** | Spend less time encoding stereo when a larger file is acceptable | `--fast` |
| **Archive** | Spend more time encoding stereo to save space | `--archive` |
| **Live** | Start recording or streaming before you know the length | `encode-live` |

## How TOLA works

- **Adaptive Stereo** uses earlier samples from one channel to predict the other when the space savings justify the extra work. Fast requires greater savings than Standard.
- **Extended Stereo** lets Archive look further back for patterns while reusing calculations across consecutive predictions.
- **Adaptive Multichannel** can predict a surround channel from a mix of several others, even across speaker pairs.
- **Adaptive DSD** chooses a built-in predictor or fits one to a stereo DSF recording. Enable it with [`--adaptive-dsd`](docs/commands.md#adaptive-dsd).
- **Progressive decoding** lets stereo playback begin before the first block is fully decoded. An index lets players skip straight to the right block when seeking.

## Performance

**[Open the interactive performance report](https://studio-nodoka.github.io/tola-codec/)**

Size is the total compressed size in decimal MB. Speed shows how many MiB of uncompressed audio the tool processes per second.
Peak is the most memory the process used during one conversion. Smaller sizes and peaks are better. Higher speeds are better.

### One core

Standard used **2.97% less space for stereo** and **12.28% less for surround** than FLAC -8.
It used less memory to encode both collections. FLAC used less to decode.
The FLAC figures come from earlier runs on the same CPU and audio collections.

| Audio | Codec | Size (MB) | Encode (MiB/s) | Decode (MiB/s) | Encode peak (MiB) | Decode peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stereo | TOLA Standard | **3,627.54** | **281.68** | **351.83** | **7.67** | 7.40 |
| Stereo | FLAC -0 | 4,126.91 | 261.39 | 195.87 | 15.40 | **5.36** |
| Stereo | FLAC -8 | 3,738.58 | 73.39 | 198.51 | 15.71 | **5.36** |
| 5.1 and 7.1 | TOLA Standard | **271.21** | **403.13** | **334.75** | **5.49** | 5.82 |
| 5.1 and 7.1 | FLAC -0 | 401.01 | 300.80 | 240.07 | 15.66 | **5.38** |
| 5.1 and 7.1 | FLAC -8 | 309.17 | 103.69 | 237.88 | 16.37 | 5.66 |
| 7.1.4 | TOLA Standard | 66.99 | 509.87 | 500.85 | 5.49 | 5.55 |

**Bold** marks the best value for each comparison. The 7.1.4 recordings have 12 channels. FLAC supports up to eight.

### Up to eight workers

Standard encoded at 1,405–1,746 MiB/s and decoded at 1,514–1,734 MiB/s across the three collections. It produced the same compressed files as on one core.
Both encoders and TOLA’s decoder could use up to eight workers per file. FLAC 1.5.0 decodes each file on one thread.

In the [multicore comparisons](#features), the lower end of each range is for 5.1 and 7.1 surround and the higher end is for stereo.

| Audio | Codec | Size (MB) | Encode (MiB/s) | Decode (MiB/s) | Encode peak (MiB) | Decode peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stereo | TOLA Standard | **3,627.54** | **1,404.88** | **1,649.08** | 25.13 | 23.27 |
| Stereo | FLAC -0 | 4,126.91 | 387.27 | 187.66 | **17.36** | **4.84** |
| Stereo | FLAC -8 | 3,738.58 | 344.14 | 193.68 | 21.89 | **4.84** |
| 5.1 and 7.1 | TOLA Standard | **271.21** | **1,513.13** | **1,513.90** | **9.87** | 11.02 |
| 5.1 and 7.1 | FLAC -0 | 401.01 | 499.35 | 229.80 | 20.11 | **4.85** |
| 5.1 and 7.1 | FLAC -8 | 309.17 | 427.10 | 233.11 | 31.91 | 5.11 |
| 7.1.4 | TOLA Standard | 66.99 | 1,745.97 | 1,733.82 | 9.76 | 9.36 |

When decoding eight files at once with one worker per file, Standard was 54–107% faster than FLAC -0 and 94–99% faster than FLAC -8.

Results vary with the recording, CPU and storage.

## Add TOLA to an application

TOLA 1.2.0 includes Adaptive DSD and faster Archive decoding on supported x86-64 processors.
The CLI is version 1.2.2 and the SDK is version 0.8.1.
The library chooses optimized routines automatically on supported processors.

- Read the [.tola container specification](docs/TOLA-v1.md) for the file layout, metadata, seeking and a complete sample file.
- Follow the [Rust example](docs/integration.md#rust) or [C example](archive/sdk/README.md#encode-and-restore) to add file conversion and playback.
- Start with a [C++, Python, Swift or Kotlin example](archive/sdk/BINDINGS.md) to read a second of audio and restore the original file.
- Set up [VLC or GStreamer](docs/integration.md#player-plug-ins).

## License

TOLA is available under the [MIT License](LICENSE). You can use it in open source and commercial projects. Keep the copyright and license notices with copies or substantial portions of the software.

The Converter’s DINish and Space Grotesk fonts retain their own licenses.
