# TOLA plugins

Play and seek through `.tola` recordings in AIMP, foobar2000 or VLC. All four plugins can edit tags without re-encoding the audio. Use MusicBrainz Picard to match albums and replace cover art.

## Downloads

These downloads have been tested on Windows x64. Choose the plugin for your application. You can install each one independently.

| Application | Plugin download | Setup |
| --- | --- | --- |
| AIMP 5.40 (64-bit) | [0.1.0 · AIMPPACK](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/aimp/aimp_tola-0.1.0-windows-x64.aimppack) | [Install in AIMP](#aimp) |
| foobar2000 2.x (64-bit) | [0.2.0 · Component](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/foobar2000/foo_input_tola.fb2k-component) | [Install in foobar2000](#foobar2000) |
| MusicBrainz Picard 3 | [0.1.0 · ZIP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/picard/tola-picard-0.1.0.zip) | [Install in Picard](#musicbrainz-picard) |
| VLC 3 (64-bit) | [0.1.0 · ZIP](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/vlc/TOLA-VLC-0.1.0-windows-x64.zip) | [Install in VLC](#vlc) |

## AIMP

1. Open the `.aimppack` file with AIMP and follow the installation prompts.
2. Restart AIMP and check that **TOLA Decoder** is enabled under **Plugins**.
3. Add a `.tola` recording to a playlist. To edit tags, right-click one track and choose **Edit TOLA tags...** from the playlist functions menu.

## foobar2000

1. Open **File → Preferences → Components** and click **Install…**.
2. Select `foo_input_tola.fb2k-component` without extracting it. Click **Apply** and restart foobar2000.
3. Open a `.tola` file. To edit tags, right-click one or more tracks, choose **Properties → Metadata** and click **Apply** after editing.

## MusicBrainz Picard

1. Extract the ZIP somewhere permanent. Picard loads the plugin from the extracted `tola` folder.
2. Open **Options → Plugins → Install Plugin… → Local**. Select the folder containing `MANIFEST.toml`, click **Install** and enable **TOLA**.
3. Add your recordings, edit the tags or use **Lookup** to find a release. Review the tags and cover art, then click **Save**.

## VLC

1. Close VLC and extract the ZIP.
2. Copy all three files from `plugins\demux` into VLC’s own `plugins\demux` folder, usually `C:\Program Files\VideoLAN\VLC\plugins\demux`. Keep `libtola_plugin.dll`, `tola.dll` and `tola_tags.dll` together.
3. Restart VLC and drag a `.tola` file into the player. To edit tags, press **Ctrl+I**, edit the **General** tab and click **Save Metadata**. Reopen the file to confirm the changes.

## Saving changes

Use a writable local file and leave enough free space for a temporary copy. If the file is locked, stop playback and close it in other applications before saving. The players preserve existing artwork. Picard can also change it.

## Verify a download

Compare the SHA-256 hash of the original download with its entry in [SHA256SUMS](SHA256SUMS). For example, run this in PowerShell from the folder containing the foobar2000 component.

```powershell
Get-FileHash -Algorithm SHA256 .\foo_input_tola.fb2k-component
```

Nodoka, LLC signs the Windows DLLs and a [catalog](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/SHA256SUMS.cat) that covers all four packages, including Picard’s Python ZIP. To verify the full set, save the four unopened packages, [SHA256SUMS](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/SHA256SUMS) and the catalog together in an otherwise empty folder. Run these commands there.

```powershell
Get-AuthenticodeSignature .\SHA256SUMS.cat | Format-List Status, SignerCertificate
Test-FileCatalog -Path . -CatalogFilePath .\SHA256SUMS.cat
```

Both checks should return `Valid`, and the signer should be **Nodoka, LLC**.
