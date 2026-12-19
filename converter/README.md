# TOLA Converter

[TOLA overview](../README.md) · [Command line](../docs/commands.md) · [TOLA container format](../docs/TOLA-v1.md)

[Download Converter 0.9.5](https://github.com/studio-nodoka/tola-codec/releases/tag/converter-v0.9.5) for Windows x64 or macOS on Apple Silicon. Choose the installer or the portable app. [Backup downloads](../README.md#downloads) are also available.

Converter includes TOLA 1.2.0 and [SDK 0.8.1](https://github.com/studio-nodoka/tola-codec/releases/tag/sdk-v0.8.1). Open the app to convert files, folders and audio CDs.
Everything you need for WAV, FLAC and Apple Lossless is built in.

## Convert files

1. Drop files or a folder onto the window, or choose **Add files** or **Add folder** above the queue. Folders include subfolders.
2. Select the tracks. For raw audio, fill in **Input settings** first.
3. Leave **Standard** selected for everyday use. **Fast** spends less time encoding stereo. **Archive** prioritizes smaller stereo files and adds a checksum for quick checks.
4. Leave **Copy tags and art** and **Verify audio** on to copy supported metadata and check the result.
5. Keep **Same folder as source** to save beside each file, or open that menu and choose **Select a folder**. Click **Convert**. The app adds a number if a name is taken.

Use the arrow on a completed row to find the output. Select a failed row for details, correct the issue and try that track again. The app leaves the original in place.

The converter remembers your settings on this computer, including separate output folders for Files and Audio CD. Click **Apply** to save changes in **CD settings**.

## Choosing the number of encoder threads

Use **Encoder threads** to control how many tasks work on a file at once.
Choose **1** to leave more CPU time for other apps. For large files, try the highest setting available, up to eight.
This changes how much work happens in parallel. It keeps the same compression settings.

The [speed measurements](../README.md#performance) cover command-line conversion. The app can also spend time reading a disc, decoding the source, copying tags and verifying the result.

## Input formats

- **WAV and related formats, AIFF, CAF, AU, DSF and DFF** support [exact source restoration](../docs/commands.md#preserve-the-original-file) for eligible files. Native DSD stays packed.
- **FLAC and Apple Lossless in M4A or MP4** are decoded to PCM before conversion. Keep the source if you need its original file structure. Verification checks the decoded audio.
- **Raw `.pcm` or `.raw`** needs the sample type, byte order, rate and channel count. Group files with the same settings together.
- **TOLA** files are restored and encoded again with the selected preset.
- **WavPack, Monkey’s Audio and TAK** can use optional FFmpeg support. Place `ffmpeg` and `ffprobe` beside the app or on its `PATH`. Available formats depend on the FFmpeg build.
- **32-bit FLAC, WMA Lossless, TrueHD and PCM in OMA** also require FFmpeg and ffprobe. For ATRAC Advanced Lossless, export a WAV with a decoder that reads the lossless layer first. FFmpeg decodes only the lossy core of these streams.

### Compression shown after conversion

The completed row shows the method used for eligible recordings. Standard and Fast use **Adaptive Stereo** for 16-bit and packed 24-bit stereo integer audio. Archive uses **Extended Stereo** to look further back for patterns.

### Surround sound

Start with **Standard**. All three file presets default to **Adaptive Multichannel** for 3–16 channels of integer PCM with 24 bits stored in three bytes per sample. This includes 5.1, 7.1 and 7.1.4. Other integer formats and 32-bit or 64-bit floating-point files also work. The app selects their encoding automatically.

This build opens older surround files directly. To share with Converter 0.6.0 or SDK 0.4.0, enable **Legacy surround** before converting. This writes channel pairs for the formats above and can increase file size. It preserves every sample, channel order and speaker mask. Other formats are unchanged. To convert an existing Adaptive Multichannel file for an older reader, add the `.tola` file and convert with the switch on.

The converter remembers **Legacy surround** between sessions. It starts off by default. Leave it off for the original 0.9.2 release without this switch. That reader accepts only Adaptive Multichannel for these formats.

For raw input, choose 1–256 channels. Select the matching layout if the samples follow WAVE speaker order.
Leave the layout unspecified if the order is unknown. This setting labels the channels without moving samples.
Files with headers supply their own layout. On Windows, leave enough disk space for the uncompressed surround audio during conversion.

Live recording is available through the [command-line tool](../docs/commands.md#capture-live-audio) and [SDK](../docs/integration.md#live-capture-and-playback).

## Extract a CD

1. Insert a disc and select **Audio CD**. Above the queue, leave the drive on **Auto-detect** or choose a connected optical drive, then select **Read disc**.
2. Enter the album, artist and track names. Choose tracks and a preset. CDs save to your system Music folder by default. Click the folder to change it.
3. Choose **Fast**, **Secure** or **Archival** under **Read mode**. Start with **Secure**. Open **CD settings** for drive calibration, cache and recovery options.
4. Choose **Rip to TOLA** for separate tracks. For one continuous recording, choose **Image + CUE** and **Rip image**.

Review the rip log for disc read errors. **Verify audio** checks the encoding against what the drive extracted. It cannot tell whether the drive read the disc correctly.
