# How we measured TOLA

[File conversion results](../README.md#performance) · [Presets](../README.md#tola-presets) · [Live commands](commands.md#capture-live-audio)

## File conversion

The [two file tables](../README.md#performance) show how much space a collection takes and how quickly a command-line tool can convert it.
They include starting the program, reading one file, writing the result and exiting. We checked the restored audio separately.

- **Stereo** included 66 recordings at 16 bits and 34 at 24 bits.
- **Surround** included 13 [PhantomStage](https://phantomstage.com/samples.html) 5.1 adaptations and three sections of one [Orbit Spatial](https://orbitspatial.io/test-files/) performance in both 7.1 and 7.1.4. Each excerpt is 30 seconds of 24-bit audio. These samples also helped us develop Adaptive Multichannel.
- **Tools** ran on Windows x64 with AVX-512. We used TOLA Standard 1.1.0 and FLAC 1.5.0. For stereo we disabled FLAC padding and seek tables. For surround we kept the defaults.

## Reading the results

For the single-core tests we restricted each tool to one logical CPU. The FLAC measurements came from earlier runs on the same machine.
We timed each stereo recording three times and each surround excerpt five times.

For the multicore tests we ran the tools in rotation on each recording. We set TOLA to `--threads=8` for encoding and decoding and FLAC to `-j8` for encoding.
FLAC decodes a single file on one thread. Windows chose which cores to use.
We changed the file order between two passes, for a total of six runs per stereo recording and 30 per surround excerpt.
All 3,330 timed round trips restored the original samples. TOLA matched the single-core compressed files on all 119 inputs.

For each recording, we took the median time to encode and the median time to decode. For each direction, we divided the total uncompressed audio size by the sum of those times.
A 100% throughput gain means TOLA processed twice as much audio per second as the FLAC setting in that comparison.
The percentages compare the same 100 stereo recordings or the same 16 surround excerpts in 5.1 and 7.1. FLAC supports up to eight channels, so we measured 7.1.4 separately.

File sizes use decimal MB (1,000,000 bytes). Throughput and memory use MiB (1,048,576 bytes).
Peak memory is the largest amount of physical memory Windows reported for a process during a conversion.

Apps can spend additional time reading other formats, copying tags or verifying output.
On Windows x64 the SDK can keep up to 7.5 MiB of reusable audio buffers between file operations.
Batch commands also share startup costs across files. Measure your app with its usual workload.

## Decoding eight files at once

FLAC can use multiple cores when a converter decodes several files at once. We tested that workflow separately.
We gave both tools the same queue, with up to eight files running at once and one decoder thread per file. We started the largest recordings first.
We rotated the order of the tools over three runs and used the median time to finish each collection. All 1,044 decoded files matched the source audio.

- **Stereo** averaged 2,792.71 MiB/s with Standard, 1,347.08 MiB/s with FLAC -0 and 1,439.24 MiB/s with FLAC -8.
- **Surround (5.1 and 7.1)** averaged 2,391.12 MiB/s with Standard, 1,556.03 MiB/s with FLAC -0 and 1,201.09 MiB/s with FLAC -8.

## Live capture on 5.1 and 7.1

This separate, earlier streaming test used the same 16 surround excerpts, up to eight workers and blocks of 6,144 audio frames.
At 48 kHz each full block contains 128 ms of audio. The speeds measure sustained processing after capture starts.

| Codec | Size (MB) | Encode (MiB/s) | Decode (MiB/s) | Encode peak (MiB) | Decode peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TOLA Live | **289.73** | 882.28 | 943.68 | **9.64** | 9.47 |
| FLAC `-5` | 326.43 | 524.49 | 371.34 | 38.35 | **5.70** |
| HALAC `-2` | 333.30 | **1,078.26** | **1,181.20** | 10.50 | 9.22 |

TOLA Live saved the most space. HALAC was fastest. FLAC used the least memory to decode.
All restored samples matched. We used TOLA 1.1.0-dev (SDK 0.6.0), FLAC 1.5.0 with `--lax -b6144` and HALAC 1.10.0 AVX2 with `--segment=6144`.

In earlier file tests, Fast saved 2.64% and Archive saved 4.02% over FLAC -8 on stereo.
Adaptive Multichannel used 0.49% less space than HALAC -8 across the 16 surround excerpts. Each made the smaller file eight times.
