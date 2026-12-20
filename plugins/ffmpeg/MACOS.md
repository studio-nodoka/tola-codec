# FFmpeg with TOLA for Apple Silicon

[Mac tools 0.2.0](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64.dmg) · [Matching Mac source](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64-source.zip) · [SHA-256 checksums](SHA256SUMS) · [Windows guide](README.md#windows-setup)

These tools require macOS 12 or later on Apple Silicon. Nodoka, LLC signed the disk image, executables and tag library. Apple notarized the package.

1. Open the disk image, copy the entire **TOLA FFmpeg** folder to a writable location and eject the image.
2. Put your recordings in the copied folder. In Finder, Control-click that folder and choose **Services → New Terminal at Folder**. You can also open Terminal, type `cd` followed by a space, drag the folder into the window and press Return.
3. Substitute your filenames in the commands below. The `./` prefix selects the tools in this folder. The `-n` option protects existing output files.

This audio build handles WAV, FLAC, AIFF, CAF, Apple Lossless and raw PCM. Keep a full FFmpeg installation for video, network streams and other formats.

## Convert to TOLA

```sh
./ffmpeg -n -i song.wav -map 0:a:0 -c:a tola song.tola
./ffmpeg -n -i album.flac -map 0:a:0 -c:a tola -preset archive album.tola
```

The first command uses the Standard preset. Choose `-preset fast`, `-preset archive` or `-preset live` to change it. These commands import the first audio stream and supported text tags. All presets finish writing the recording at the end of input. Allow temporary space for the encoded audio and, except with Live, an uncompressed copy.

## Inspect or extract a recording

```sh
./ffprobe -v error -show_format -show_streams song.tola
./ffmpeg -n -tola_unpack 1 -i song.tola -map 0:a:0 -c:a copy restored.wav
./ffmpeg -n -i song.tola -map 0:a:0 -c:a alac listening.m4a
```

Use a complete, seekable TOLA file. The WAV command preserves the original PCM sample depth. The Apple Lossless command makes a listening copy. For Adaptive DSD, create a float PCM listening copy with the following command.

```sh
./ffmpeg -n -i dsd.tola -map 0:a:0 -c:a pcm_f32le listening.wav
```

Use the [TOLA CLI](https://github.com/studio-nodoka/tola-codec#downloads) for native DSD encoding and DSF restoration.

## Edit text tags without re-encoding

```sh
./ffmpeg -n -i song.tola -map 0:a:0 -c:a copy -metadata title="Daybreak" edited.tola
./ffmpeg -n -tola_unpack 0 -i dsd.tola -map 0:a:0 -c:a copy -metadata artist="Ada" edited-dsd.tola
```

These commands copy the complete recording, preserving the encoded audio, index, artwork and attachments. Put `-tola_unpack 0` before `-i` for DSD. Keep the original until the command succeeds and you have checked the new file. Trimming or filtering requires re-encoding.

The optional `tags.py` helper uses Python 3.11 or newer and the included `libtola_tags.dylib`. To write two separate artist values, run these commands.

```sh
python3 tags.py export song.tola song.ffmeta --ffmpeg "$PWD/ffmpeg"
python3 tags.py apply song.tola song.ffmeta tagged.tola --ffprobe "$PWD/ffprobe" --library "$PWD/libtola_tags.dylib" --set ARTIST=One --set ARTIST=Two
```

## Source and licenses

Studio Nodoka builds these tools from [FFmpeg](https://ffmpeg.org/) 9.0.2 under the [GNU LGPL version 2.1 or later](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html) with MIT-licensed TOLA integration 0.2.0. See `licenses` in the copied folder for license texts and dependency notices. In the [matching Mac source ZIP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64-source.zip), open `ffmpeg/BUILD-MACOS.md` for offline build and relinking instructions and `changes.diff` for the changes to FFmpeg.
