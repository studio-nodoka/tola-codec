# FFmpeg with TOLA for Windows x64

[Windows x64 tools 0.2.0](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-windows-x64.zip) · [Matching Windows source](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-windows-x64-source.zip) · [Integration source only](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-source.zip)

Extract the entire ZIP to a writable local folder on your Windows drive. Put a WAV or FLAC file in that folder, then open PowerShell there. Use the commands below with your own filenames. Keep your usual FFmpeg installation for video, network streams and formats outside this audio build.

If Windows reports a missing Visual C++ library, install the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).

The executables and tag library are signed by Nodoka, LLC. Encoding needs write access to your Windows temporary folder and the output folder.

## Convert to TOLA

```powershell
.\ffmpeg.exe -n -i song.wav -map 0:a:0 -c:a tola song.tola
.\ffmpeg.exe -n -i album.flac -map 0:a:0 -c:a tola -preset archive album.tola
```

Standard is the default. Choose `-preset fast`, `-preset archive` or `-preset live` to change it. The encoder writes a finished file when the input ends, including when you select Live. Leave enough temporary space for the encoded audio and, except in Live, an uncompressed copy. The `-n` option protects existing output files. Only the selected audio stream and supported text tags are imported.

## Inspect or extract a recording

```powershell
.\ffprobe.exe -v error -show_format -show_streams song.tola
.\ffmpeg.exe -n -tola_unpack 1 -i song.tola -map 0:a:0 -c:a copy restored.wav
```

The second command keeps the original PCM sample depth. To create a PCM listening copy of Adaptive DSD, use `-i dsd.tola -map 0:a:0 -c:a pcm_f32le listening.wav`. Use the [TOLA CLI](https://github.com/studio-nodoka/tola-codec#downloads) for native DSD encoding and DSF restoration.

## Edit text tags without re-encoding

```powershell
.\ffmpeg.exe -n -i song.tola -map 0:a:0 -c:a copy -metadata title="Daybreak" edited.tola
.\ffmpeg.exe -n -tola_unpack 0 -i dsd.tola -map 0:a:0 -c:a copy -metadata artist="Ada" edited-dsd.tola
```

These commands copy the complete recording and retain embedded artwork and attachments. Use `-tola_unpack 0` before `-i` for DSD. Keep the original until the command succeeds and you have checked the new file. Cutting a section or applying a filter requires re-encoding.

The optional `tags.py` helper uses Python 3.11 or newer and the included `tola_tags.dll`. To store two separate artist names, run

```powershell
python .\tags.py export song.tola song.ffmeta --ffmpeg .\ffmpeg.exe
python .\tags.py apply song.tola song.ffmeta tagged.tola --ffprobe .\ffprobe.exe --library .\tola_tags.dll --set ARTIST=One --set ARTIST=Two
```

## Source and licenses

Studio Nodoka builds these tools from FFmpeg 9.0.2 with TOLA integration 0.2.0. This build uses [FFmpeg](https://ffmpeg.org/) code under the [GNU LGPL version 2.1 or later](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html). The matching Windows source includes FFmpeg, the TOLA codec, dependencies and build instructions. The smaller integration archive contains the adapter and its tests. See `licenses` for the license texts and dependency notices. The TOLA integration is MIT licensed.
