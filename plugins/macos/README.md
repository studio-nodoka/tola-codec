# TOLA Integration for Mac

[Download 0.1.0 for Apple Silicon](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/macos/TOLA-Integration-0.1.0-macos-arm64.dmg) · [SHA-256 checksums](../SHA256SUMS-macos-arm64) · [All plugins](../README.md)

Requires an Apple Silicon Mac running macOS 15 or later. Nodoka, LLC signed the app, its four extensions and the disk image. Apple notarized the app and disk image.

## Get started

1. Open the disk image and drag **TOLA Integration** into **Applications**. Eject the image and launch the app once. Keep the app in Applications.
2. Choose **Open Recording…** or press **⌘O** to play a local `.tola` file. Use the slider to seek. Installing the app leaves your default music player in place.
3. In Finder, select a recording and press **Space**. Quick Look displays the title, artists, album, format, duration and front cover when available. You can play, pause and seek in the preview.

## Finder and Spotlight

In Finder, open **View → Show View Options** and turn on **Show icon preview** to display embedded JPEG and PNG front covers. Back covers and links to external images are ignored. Quick Look and thumbnails can be managed under **System Settings → General → Login Items & Extensions → Quick Look**.

On indexed volumes, the Spotlight extension supplies music tags such as title, artists, album, genre, composer and track number, plus duration, sample rate, channel count and average audio bit rate. The bit rate excludes the metadata header and trailing attachments. DSD duration uses the exact one-bit sample count and bit clock. The fields Finder displays depend on the view and macOS version.

These extensions only read files. To edit tags or replace artwork, use [MusicBrainz Picard](../README.md#musicbrainz-picard).

## Playback in other apps

Go to **System Settings → General → Login Items & Extensions**. Under **Media Extensions**, enable **TOLA Audio Reader** and reopen your player. The built-in player and Quick Look work independently of this setting.

The reader works with apps that opt in to [Apple’s Media Extension format readers](https://developer.apple.com/documentation/mediaextension/supporting-custom-media-formats-and-decoders). Developers can call `MTRegisterProfessionalVideoWorkflowFormatReaders()` before opening an `AVURLAsset`. Players that supply their own decoders can use the [VLC](../README.md#vlc-on-mac) or [foobar2000](../README.md#foobar2000-on-mac) plugin.

- Play and seek in Standard, Fast, Archive and completed Live recordings. The reader supplies title, album, artists and duration to the host app.
- The reader preserves the sample rate, channel layout and native 8-, 16-, 24- or 32-bit integer PCM or 32- or 64-bit floating-point PCM for up to 32 channels. Playback depends on the app and output device.
- DSD64, DSD128 and DSD256 play as filtered 176.4 kHz floating-point PCM. To restore native DSD, use the [TOLA CLI](../../docs/commands.md).

## Troubleshooting and removal

If a preview or cover is missing, check the extension settings, then try a new Finder window. Existing icons can remain cached. If playback fails in another app, open the file in TOLA Integration to check the recording. Spotlight search requires indexing for the file’s location.

To remove all four extensions, quit the app and move **TOLA Integration** to the Trash. Reopen any apps that were using the reader.
