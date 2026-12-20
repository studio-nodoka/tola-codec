# TOLA Windows Integration

[Download 0.1.0 for Windows x64](https://raw.githubusercontent.com/studio-nodoka/tola-codec/main/plugins/windows/TOLA-Windows-Integration-0.1.0-windows-x64.msi)

The installer and both components are signed by Nodoka, LLC. Close open music players and run the installer with administrator permission. Choose either component or install both. Setup keeps your current default player.

## Media Foundation playback

Open a local `.tola` recording in a 64-bit app that uses Windows Media Foundation. Choose **All files** if the app filters the file list. Standard, Fast, Archive and finished Live recordings support seeking. DSD64, DSD128 and DSD256 play as 176.4 kHz floating-point PCM.

Some players use their own decoders. For AIMP, foobar2000 and VLC, use the [dedicated plugins](../README.md#windows-x64).

## File Explorer

- In **Details** view, right-click the column headings to add fields such as title, contributing artists, album, length and bit rate.
- In **Large icons** view, Explorer shows embedded JPEG and PNG front covers when thumbnails are enabled.
- The properties are read-only. Use [MusicBrainz Picard](../README.md#musicbrainz-picard) or a player plugin to edit tags.

## After setup

Reopen your player and File Explorer windows. If Windows still shows old thumbnails or keeps an older component loaded, sign out and back in.

To remove the components, open **Settings → Apps → Installed apps** and uninstall **TOLA Windows Integration**.
