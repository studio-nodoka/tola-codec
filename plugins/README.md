# TOLA plugins and integrations

Play and tag `.tola` recordings in AIMP, foobar2000 or VLC. Use MusicBrainz Picard to match albums and replace cover art. On Mac and Windows, you can also play recordings in compatible apps, see music details in Finder or File Explorer and convert recordings with FFmpeg.

## Downloads

Choose your platform and application. You can use each integration on its own.

### macOS (Apple Silicon)

| Application | Plugin download | Setup |
| --- | --- | --- |
| FFmpeg 9.0.2 with TOLA | [0.2.0 · DMG](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64.dmg) · [Matching Mac source](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-macos-arm64-source.zip) | [Use FFmpeg on Mac](ffmpeg/MACOS.md) |
| foobar2000 2.x | [0.2.0 · Component](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/foobar2000/macos-arm64/foo_input_tola.fb2k-component) | [Install in foobar2000](#foobar2000-on-mac) |
| MusicBrainz Picard 3 | [0.1.0 · ZIP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/picard/tola-picard-0.1.0.zip) | [Install in Picard](#musicbrainz-picard) |
| TOLA Integration | [0.1.0 · DMG](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/macos/TOLA-Integration-0.1.0-macos-arm64.dmg) | [Set up Finder and playback](macos/README.md) |
| VLC 3 | [0.1.0 · DMG](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/vlc/TOLA-VLC-0.1.0-macos-arm64.dmg) | [Install TOLA for VLC](#vlc-on-mac) |

TOLA Integration requires macOS 15 or later. The foobar2000 component, VLC launcher and FFmpeg tools require macOS 12 or later. All four are signed by Nodoka, LLC and notarized by Apple. [Check the Mac downloads](SHA256SUMS-macos-arm64). Picard uses the same Python plugin on both platforms. We tested with foobar2000 2.26.4, VLC 3.0.24 and Picard 3.0.6.

### Windows x64

| Application | Download | Setup |
| --- | --- | --- |
| AIMP 5.40 (64-bit) | [0.1.0 · AIMPPACK](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/aimp/aimp_tola-0.1.0-windows-x64.aimppack) | [Install in AIMP](#aimp) |
| FFmpeg 9.0.2 with TOLA | [0.2.0 · Tools](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-windows-x64.zip) · [Matching source](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-windows-x64-source.zip) | [Use FFmpeg](#ffmpeg-with-tola) |
| foobar2000 2.x (64-bit) | [0.2.0 · Component](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/foobar2000/foo_input_tola.fb2k-component) | [Install in foobar2000](#foobar2000-on-windows) |
| MusicBrainz Picard 3 | [0.1.0 · ZIP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/picard/tola-picard-0.1.0.zip) | [Install in Picard](#musicbrainz-picard) |
| VLC 3 (64-bit) | [0.1.0 · ZIP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/vlc/TOLA-VLC-0.1.0-windows-x64.zip) | [Install in VLC](#vlc-on-windows) |
| Windows Integration | [0.1.0 · MSI](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/windows/TOLA-Windows-Integration-0.1.0-windows-x64.msi) | [Set up playback and File Explorer](#windows-integration) |

## Mac integration

Drag **TOLA Integration** to **Applications** and open it once. Choose **Open Recording…** in the app or press **Space** on a recording in Finder to play, pause and seek. Finder can show embedded front covers and Spotlight can index music tags. To use the reader in other apps, enable **TOLA Audio Reader** under **Media Extensions** in System Settings. See the [Mac guide](macos/README.md) for compatibility and setup.

## Windows Integration

Run the signed installer as an administrator. Choose **Media Foundation playback**, **File Explorer** or both. Reopen your player and Explorer windows. Your default player stays the same.

- **Media Foundation playback** lets compatible 64-bit Windows apps open and seek through local `.tola` recordings. Players with their own decoders may need a dedicated plugin.
- **File Explorer** shows read-only music tags in **Details** view and embedded covers in **Large icons** view. Use Picard or a player plugin to edit tags.

See the [Windows guide](windows/README.md) for supported formats, troubleshooting and removal.

## FFmpeg with TOLA

On Mac, copy the **TOLA FFmpeg** folder from the disk image and use the [Terminal examples](ffmpeg/MACOS.md).

On Windows, extract the ZIP to a writable folder on your Windows drive. Open PowerShell in that folder and put a WAV file named `song.wav` there. These commands create a TOLA file and show its audio format and tags.

~~~powershell
.\ffmpeg.exe -n -i song.wav -c:a tola song.tola
.\ffprobe.exe -v error -show_format -show_streams song.tola
~~~

These custom audio builds use [FFmpeg](https://ffmpeg.org/) under the [GNU LGPL 2.1 or later](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html). See [conversion and tagging examples](ffmpeg/README.md) or download the [integration source only](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/ffmpeg/TOLA-FFmpeg-0.2.0-source.zip).

## AIMP

1. Open the `.aimppack` file with AIMP and follow the installation prompts.
2. Restart AIMP and check that **TOLA Decoder** is enabled under **Plugins**.
3. Add a `.tola` recording to a playlist. To edit tags, right-click one track and choose **Edit TOLA tags...** from the playlist functions menu.

## foobar2000

### foobar2000 on Mac

1. Open **foobar2000 → Preferences** with **⌘,** and select **Components**.
2. Click **+** and open the Mac `foo_input_tola.fb2k-component` without extracting it. Click **OK** to restart.
3. Open a local `.tola` file. Use **Properties** to edit tags, including custom fields, multiple values and ReplayGain. Embedded covers are view-only.

To encode a WAV on Mac, install the [TOLA CLI](../docs/commands.md) and run `tolaenc --verify song.wav song.tola`. The encoder is a separate download.

### foobar2000 on Windows

1. Open **File → Preferences → Components** and click **Install…**.
2. Select `foo_input_tola.fb2k-component` without extracting it. Click **Apply** and restart foobar2000.
3. Open a `.tola` file. To edit tags, right-click one or more tracks, choose **Properties → Metadata** and click **Apply** after editing.

## MusicBrainz Picard

1. Extract the ZIP somewhere permanent. Picard loads the plugin from the extracted `tola` folder.
2. Open Picard’s settings on Mac or **Options** on Windows. Choose **Plugins → Install Plugin… → Local**. Select the folder containing `MANIFEST.toml`, click **Install** and enable **TOLA**.
3. Add your recordings, edit the tags or use **Lookup** to find a release. Review the tags and cover art, then click **Save**.

## VLC

### VLC on Mac

1. Install [VLC 3 for Apple Silicon](https://www.videolan.org/vlc/download-macosx.html) in Applications and quit VLC.
2. Open the DMG, drag **TOLA for VLC** to Applications and eject the image.
3. Start **TOLA for VLC** each time you want to play TOLA recordings. It opens VLC with the extra decoder for that session and leaves VLC.app unchanged.
4. Drag a local recording into VLC. Press **⌘I**, edit the **General** tab and click **Save Metadata**. Reopen the file to confirm the save.

To change track and disc numbers or totals, quit VLC and hold **Option** while opening **TOLA for VLC**. Choose the recording, edit the numbers and click **Save**. Clear a field to remove it.

To uninstall, quit VLC and move **TOLA for VLC** to the Trash.

### VLC on Windows

1. Close VLC and extract the ZIP.
2. Copy all three files from `plugins\demux` into VLC’s own `plugins\demux` folder, usually `C:\Program Files\VideoLAN\VLC\plugins\demux`. Keep `libtola_plugin.dll`, `tola.dll` and `tola_tags.dll` together.
3. Restart VLC and drag a `.tola` file into the player. To edit tags, press **Ctrl+I**, edit the **General** tab and click **Save Metadata**. Reopen the file to confirm the changes.

## Playback

The foobar2000 and VLC plugins on Mac support seeking in Standard, Fast, Archive and finished Live recordings, embedded front covers and ReplayGain. DSD64, DSD128 and DSD256 play as 176.4 kHz PCM. For native DSD restoration, use the [TOLA CLI](../docs/commands.md).

- foobar2000 supports local native TOLA files with up to 32 channels.
- VLC supports mono, stereo and surround audio including 5.1 and 7.1, up to 384 kHz. It also plays single-stream Ogg/TOLA locally and over HTTP. Seeking requires a seekable source. Network and Ogg streams are read-only.

## Saving changes

Use a writable local file and leave enough free space for a temporary copy. If the file is locked, stop playback and close it in other applications before saving. The players preserve existing artwork. Picard can also change it.
