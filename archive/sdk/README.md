# TOLA SDK for C

Use SDK 0.8.1 to convert a file, play part of a track or record a live stream.
For C++, Python, Swift or Kotlin, start with the [language examples](BINDINGS.md).

## Get the library

[Download SDK 0.8.1](https://github.com/studio-nodoka/tola-codec/releases/tag/sdk-v0.8.1) and extract the ZIP for Windows x64 or macOS on Apple Silicon. The package includes the native library, headers, bindings and a C example.
For [backup downloads](../../README.md#downloads), use the SDK row for your platform.

To build it yourself, run
`python archive/sdk/package.py dist` from the repository root with Python 3 and Rust installed.

Keep the headers, bindings and native library from the same ZIP together. The C interface uses ABI 3.
An ABI is the agreement between your program and the library about how to call each function.
Check that it matches before using the library, as shown below.

With CMake, set `CMAKE_PREFIX_PATH` to the extracted folder and link your app to TOLA.

~~~cmake
find_package(TOLA CONFIG REQUIRED)
target_link_libraries(your_app PRIVATE TOLA::tola)
~~~

For other build systems, add `include` to the header search path.

- **Windows** — Link `lib/tola.lib` and place `bin/tola.dll` next to your program.
- **Linux and macOS** — Link with `-L/path/to/sdk/lib -ltola`. Make sure the system can find the shared library when your program runs.

## Encode and restore

Put `song.wav` in the working directory and use new names for both output files.
The example checks the source after encoding and restores the complete WAV file.
The final argument sets the worker limit. Use `1` for one worker or `0` for automatic selection.

~~~c
#include <stdio.h>
#include <tola.h>

int main(void) {
    if (tola_abi_version() != TOLA_ABI_VERSION) {
        fputs("TOLA SDK version mismatch\n", stderr);
        return 1;
    }
    if (tola_encode_file("song.wav", "song.tola", TOLA_STANDARD | TOLA_VERIFY, 1) ||
        tola_restore_file("song.tola", "restored.wav", 1)) {
        fprintf(stderr, "%s\n", tola_last_error());
        return 1;
    }
    return 0;
}
~~~

Choose one of `TOLA_STANDARD`, `TOLA_FAST` or `TOLA_ARCHIVE`. Add `TOLA_VERIFY` to check the restored source, or `TOLA_SEAL` to include a digest of the encoded recording. You can combine both options.

## Playback and seeking

1. Open a UTF-8 path with `tola_open_utf8`. Check for a null handle. Read the format with `tola_get_info`.
2. A frame holds one sample from each channel. Request PCM with `tola_read_range`, starting at frame zero. To seek, change the starting frame. For packed DSD, use `tola_read_dsd` and count bytes per channel.
3. Each read may call your function several times. Copy the bytes before returning. Return zero to continue or a nonzero value to stop. Check the read result and call `tola_last_error()` on the same thread if it fails.
4. Call `tola_close` when done. Use a handle for one call at a time. Keep its file unchanged while open and avoid using the same handle inside its callback.

A range read checks the part it returns. To check the entire recording, use `tola_decode`.
See `include/tola.h` for all functions and for how long pointers remain valid.

### Read the format

- `TolaInfo.width` gives bytes per sample. Keep the original order of all `channels`. The `mask` field identifies speaker positions. Zero means the file leaves them unspecified.
- `TolaInfo.compression` identifies the coding used for playback. Display Adaptive Stereo for `TOLA_ADAPTIVE_STEREO`, Extended Stereo for `TOLA_EXTENDED_STEREO`, Adaptive Multichannel for `TOLA_ADAPTIVE_MULTICHANNEL` and Adaptive DSD for `TOLA_ADAPTIVE_DSD`. Omit the extra label for `TOLA_COMPRESSION_OTHER`.
- Standard and Fast share the Adaptive Stereo label. All file presets automatically use Adaptive Multichannel for 3–16 channels of 24-bit integer PCM stored in three bytes per sample.
- For an Ogg stream, use the information returned by `tola_ogg_open`.

## Live audio

For recording, call `tola_encoder_open`, send each chunk with `tola_encoder_push` and end with `tola_encoder_finish`.
For playback, use `tola_live_open`, `tola_live_push` and `tola_live_finish`.
Keep the callbacks and their data alive until the last call returns. Finishing releases the handle even on error.
Use the matching close function only to cancel an unfinished stream.

## Build the included example

From the extracted SDK directory, replace the placeholder with its absolute path.

~~~sh
cmake -S example -B build -DCMAKE_PREFIX_PATH="/absolute/path/to/sdk"
cmake --build build --config Release
~~~

Run `tola_example source.wav output.tola restored.wav` to round-trip a file. With `tola_example input.tola excerpt.pcm` the example reads up to one second from the midpoint. Visual Studio places the executable under `build/Release`. Single-configuration generators normally use `build`.

## Adaptive DSD

Pass `TOLA_ENCODE_ADAPTIVE_DSD` to `tola_encode_file` for a stereo LSB-first DSF at DSD64, DSD128 or DSD256. You can add `TOLA_VERIFY` to compare the restored file and `TOLA_SEAL` for a quick integrity check. Do not combine this option with Fast or Archive. The four presets retain their existing encoding behavior.

An open recording reports `TOLA_ADAPTIVE_DSD` in `TolaInfo.compression`. Use `tola_get_dsd_samples` for the exact bit count per channel. `tola_read_dsd` takes a starting offset and count in bytes per channel and delivers interleaved, MSB-first data. Check the return status after the final callback. Call `tola_verify_adaptive_dsd` to validate the complete recording or `tola_restore_file` to restore the source DSF.
