# TOLA language bindings

Extract [TOLA SDK 0.8.1](https://github.com/studio-nodoka/tola-codec/releases/tag/sdk-v0.8.1) for your system. Follow the [library setup instructions](README.md#get-the-library) before running the examples.
Each example converts `song.wav` with Standard, reads up to one second of audio from the start,
then restores the whole source file. Use a fresh folder for each example.

A frame contains one sample per channel. The first frame is zero.
The examples use one worker. Omit the worker argument or pass zero to let TOLA decide.
For live streams or metadata, use the [C API](README.md).

## C++11

Include `tola.hpp` and link the CMake target `TOLA::tola`. Pass UTF-8 paths. The move-only recording closes its handle on destruction. Serialize access to each recording. Codec errors throw `std::runtime_error`. The info structure follows the C header.

~~~cpp
#include <algorithm>
#include <tola.hpp>

int main() {
    tola::encode("song.wav", "song.tola", tola::Preset::Standard, 1);
    tola::Recording recording("song.tola");
    auto format = recording.info();
    auto pcm = recording.read_frames(0, std::min<uint64_t>(format.frames, format.rate));
    tola::restore("song.tola", "restored.wav", 1);
}
~~~

To change the preset, pass `tola::Preset::Fast` or `tola::Preset::Archive`. Read `recording.compression()` for the coding used and `format.mask` for speaker positions.

## Python 3.9+

From the extracted SDK directory, run `python -m pip install ./python`. Set `TOLA_LIBRARY` to the absolute path of the matching DLL or shared library, or pass that path to `Codec`. The package uses the standard library at runtime.

~~~python
from tola import Codec, Preset

codec = Codec()
codec.encode("song.wav", "song.tola", preset=Preset.STANDARD, workers=1)
info = codec.info("song.tola")
pcm = codec.read_frames("song.tola", 0, min(info.frames, info.rate))
codec.restore("song.tola", "restored.wav", workers=1)
~~~

Use `Preset.FAST` or `Preset.ARCHIVE` to change the preset. Read `info.compression` and `info.channel_mask` for the coding and speaker positions.

## Swift Package Manager

Add `.package(name: "Tola", path: "/path/to/sdk/swift")` to your package dependencies and `.product(name: "Tola", package: "Tola")` to your target. On Linux, export `PKG_CONFIG_PATH=/path/to/sdk/lib/pkgconfig` before building and make `/path/to/sdk/lib` available to the runtime loader. The package imports the SDK header through a Clang module. Deployments require a native library built for the target platform and architecture.

~~~swift
import Tola

try Tola.encode("song.wav", to: "song.tola", preset: .standard, workers: 1)
let format = try Tola.info("song.tola")
let pcm = try Tola.readFrames("song.tola", first: 0, count: min(format.frames, UInt64(format.rate)))
try Tola.restore("song.tola", to: "restored.wav", workers: 1)
~~~

Use `.fast` or `.archive` to change the preset. Read `format.compression` and `format.channelMask` for the coding and speaker positions.

## Kotlin/JVM

Use a 64-bit JVM. Include the SDK's `kotlin` directory as a Gradle subproject, then add `implementation(project(":tola-kotlin"))` to your application. Configure the path in `settings.gradle.kts`.

~~~kotlin
include(":tola-kotlin")
project(":tola-kotlin").projectDir = file("/path/to/sdk/kotlin")
~~~

The binding uses JNA. Set `TOLA_LIBRARY` to the absolute native library path or pass it to the constructor. For standalone packaging use `gradle -p kotlin jar` and include the Kotlin standard library and JNA dependencies at runtime.

~~~kotlin
import studio.nodoka.tola.Preset
import studio.nodoka.tola.Tola

fun main() {
    val codec = Tola()
    codec.encode("song.wav", "song.tola", preset = Preset.STANDARD, workers = 1)
    val info = codec.info("song.tola")
    val pcm = codec.readFrames("song.tola", 0, minOf(info.frames, info.rate))
    println("Read ${pcm.size} bytes")
    codec.restore("song.tola", "restored.wav", workers = 1)
}
~~~

Use `Preset.FAST` or `Preset.ARCHIVE` to change the preset. Read `info.compression` and `info.channelMask` for the coding and speaker positions.

## Playing multichannel audio

Keep the sample order in each frame. A speaker mask of zero means the file leaves speaker positions unspecified.
TOLA chooses Adaptive Multichannel automatically for 3–16 channels of 24-bit integer PCM stored in three bytes per sample.
The decoder chooses the correct mode whenever you open a file.

## Adaptive DSD

Choose this method explicitly for a stereo LSB-first DSF at DSD64, DSD128 or DSD256. The ordinary restore call recognizes it automatically. All readers return interleaved MSB-first bytes. Both range arguments are in bytes per channel. Use the exact bit count to handle the final byte.

- **C++** calls `tola::encode_adaptive_dsd(source, output)`. Use `recording.read_dsd(first, count)`, `recording.dsd_samples()` and `recording.verify_adaptive_dsd()`.
- **Python** calls `codec.encode_adaptive_dsd(source, output, verify=True)`. Use `codec.read_dsd(output, first, count)`, `codec.dsd_samples(output)` and `codec.verify_adaptive_dsd(output)`.
- **Swift** calls `try Tola.encodeAdaptiveDSD(source, to: output)`. Use `try Tola.readDSD(output, first: first, count: count)`, `try Tola.dsdSamples(output)` and `try Tola.verifyAdaptiveDSD(output)`.
- **Kotlin** calls `codec.encodeAdaptiveDsd(source, output)`. Use `codec.readDsd(output, first, count)`, `codec.dsdSamples(output)` and `codec.verifyAdaptiveDsd(output)`.
