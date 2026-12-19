# TOLA v1 container format

A `.tola` file holds one audio program. Standard, Fast, Archive and Live share this container. A completed Live capture can be saved and opened as a file.

For playback or conversion, use the [Rust SDK](integration.md#rust), [C SDK](../archive/sdk/README.md) or [command line](commands.md). This reference covers the bytes around the compressed audio. The [audio kernels](../kernels/) and [Adaptive Multichannel decoder](../src/bin/tola/adaptive_multichannel/pcm.rs) handle the compressed samples inside each packet.

## Read or write a header

[Add the Rust SDK](integration.md#rust) to your project. It exposes the same [header](../src/bin/tola/header.rs) and [metadata](../src/bin/tola/metadata.rs) code as the CLI. This example adds a comment to a copy of a recording without re-encoding the audio. Use a new output path.

~~~rust
use std::{fs::File, io};
use tola::{AnyResult, container::Header};

fn main() -> AnyResult<()> {
    let mut input = File::open("song.tola")?;
    let mut header = Header::read(&mut input)?;
    header.tags.add_tag("ARTIST=Studio Nodoka")?;

    let mut output = File::create_new("tagged.tola")?;
    header.write(&mut output)?;
    io::copy(&mut input, &mut output)?;
    Ok(())
}
~~~

`Header::read` checks the header and leaves the reader at the first audio byte. `Header::write` writes only the header. Keep the audio format, layout flags and frame count unchanged when copying packets. Use `tola checksum` to verify the audio. In Rust, use `Recording::decode_to` for PCM and `Recording::read_dsd` for packed DSD. DSD offsets and lengths count bytes per channel.

## File layout

~~~text
header | audio packets | seek index and footer | optional attachments
~~~

Offsets start at zero. Integers are unsigned and little-endian unless specified otherwise. CRC means IEEE CRC-32. A frame holds one sample per channel in channel order. For packed DSD, a frame holds one byte per channel.

### Header

| Offset | Size in bytes | Meaning |
| ---: | ---: | --- |
| 0 | 4 | ASCII `TOLA` |
| 4 | 1 | Version `01` |
| 5 | 1 | Layout flags OR profile |
| 6 | 1 | Channels, with zero representing 256 |
| 7 | 1 | Bytes per sample per channel, 1–255 |
| 8 | 4 | Positive sample rate in Hz, or bytes per second per channel for DSD |
| 12 | 4 | WAVE speaker mask. Zero leaves positions unspecified |
| 16 | 8 | Frame count. Only Live uses all ones for unknown length |
| 24 | 4 | Metadata length in bytes, at most 64 MiB |
| 28 | 4 | Striped layouts only. Two u16 values give the sample type and valid bits |

The low three bits of byte 5 select File (`1`, Standard or Fast), Archive (`2`) or Live (`3`). Mask byte 5 with `0xF8` to select the layout.

- `0xC8` uses native packets and a recording CRC. `0xE8` uses native packets and a 16-byte BLAKE3 digest.
- `0x88` uses stripes. `0x98` marks Live stripes with a split first block.

Metadata starts at byte 28 for native packets and byte 32 for stripes. A u32 CRC over every preceding byte, including metadata, ends the header. The next byte is the origin for all seek offsets. Reject unsupported versions, invalid flag combinations, oversized lengths and checksum failures.

### Sample types

Native packets carry full-width 16- or 24-bit mono or stereo integer PCM. The PCM byte rate and any fixed frame count must each fit in a u32. Stripes use one of these descriptors.

- `1` stores integer PCM in channel groups. Valid bits range from 1 to the storage width in bits.
- `3` stores IEEE float, either 32 or 64 bits at full width.
- `4` stores DSD in fixed recordings. Width and valid bits are both 1. `DSDI` holds the exact bit count per channel as a u64. Round that count up to whole bytes for the frame count. Pack the earliest bit first in the most significant bit.
- `5` stores Adaptive Multichannel PCM, 3–16 channels of 24-bit integers in three bytes each. Use the descriptor to distinguish it from type 1 with the same sample format.
- `6` stores Adaptive DSD for fixed stereo DSF. Width and valid bits are 1. `DSDI` stores the exact bit count per channel as for type 4. The packed channel rate is 352,800, 705,600 or 1,411,200 bytes per second.

One-byte integers are unsigned. Wider integers use little-endian two’s complement. Preserve all bits, including low padding below left-aligned valid bits and the exact bit patterns of floats. Assign speaker positions in increasing mask-bit order, then keep any remaining channels in source order. The mask cannot specify more positions than channels.

### Metadata and attachments

Each metadata record is a four-byte ID, a u32 body length and that many bytes. There is no alignment padding between records. Stop at the declared metadata length. Preserve unknown records when editing tags.

- `VCMT` holds a UTF-8 vendor string, a u32 comment count and UTF-8 `KEY=value` strings in order. Each string starts with its byte length as a u32. Repeated names are allowed. Use one comment block with at most 65,536 comments.
- `COVR` holds a JPEG or PNG cover. `PICT` and `CUES` carry FLAC picture and cue sheet bodies with their original big-endian fields. `PADD` contains zero bytes.
- `XMET` contains two u64 lengths. The first covers everything from the audio origin through the footer. The second covers the [attachment collection](../archive/src/attachments.rs) that follows. Together these lengths must reach the exact end of the file.

Each attachment has a four-byte type, u64 payload length, 32-byte BLAKE3 digest of the payload and the payload itself. Without `XMET` the file ends at the footer. Keep any [original source wrapper records](../archive/src/operations.rs) intact for byte-exact restoration.

## Audio packets

Only the last packet may be short. Count packets from zero and use the actual frame count for the final packet. Each packet includes a [position symbol and checksum key](../src/bin/tola/position.rs).

For packet number `q` and frame count `n`, compute `key = CRC(u64le(q) || u32le(n))`, where `||` joins bytes. Use `b = 2` for fixed native packets and `b = 6` otherwise. Calculate the position symbol as follows.

~~~text
L = smallest power of two with L * b >= max(1, bit_length(q))
phase = q mod L
symbol = ((q - phase) >> (phase * b)) & ((1 << b) - 1)
if phase == 0:     symbol |= 1 << (b + 1)
if phase == L - 1: symbol |= 1 << b
~~~

Treat shifts of 64 bits or more as zero. Check the symbol before decoding the packet.

### Native packets

[Native framing](../src/bin/tola/native.rs) uses 131,072 frames per fixed packet and 6,144 per Live packet. Each Live packet starts with `u16(0xA000 | n)`. A bare u16 zero ends Live audio. Fixed audio ends at the header frame count.

Read a mode byte, a three-byte packed length, a u32 equal to `CRC(decoded audio) XOR key` and the payload. The length occupies the low 20 bits for fixed packets or low 16 bits for Live. The remaining high bits hold the symbol. The payload cannot exceed the decoded byte count. Mode zero stores the original sample bytes.

### Stripes

Each stripe starts with `u32((symbol << 24) | 0x00B40000 | n)`. The low 18 bits hold the frame count. A bare u32 zero ends the stripes, including for fixed files.

**Grouped samples, types 1, 3 and 4.** The [grouped layout](../src/bin/tola/groups.rs) uses a limit of `min(B, floor(B * 96 / bytes_per_frame))`, with `B` equal to 131,072 for fixed audio or 6,144 for Live. If the Live limit exceeds 4,096, use `0x98` and split the first block into 4,096 frames and the remainder. Subsequent blocks use the full limit.

Process adjacent channel pairs in order, ending with a mono group if needed. Within each group, split sample words into planes from low to high bytes. Take three bytes when the remaining width is divisible by three, otherwise take two. Extend a single byte with a zero high byte. Interleave each plane in frame order. For the plane codec, cap the sample rate at `floor((2^32 - 1) / coded_bytes_per_frame)`. Keep the original rate for playback.

Each plane starts with a u32 length. A positive length counts a mode byte, u32 payload size, u32 decoded plane CRC XORed with the key, and payload. Limit the length to the plane’s decoded size plus 1,024 bytes. A zero length instead introduces one coded plane frame and `u32(CRC(that frame) XOR key)`. Repeat that frame for the entire stripe.

**Adaptive Multichannel, type 5.** One [joint packet](../src/bin/tola/adaptive_multichannel.rs) covers all channels. The limit is 6,144 frames for Live, 12,288 for fixed audio with 3–7 channels, or `128 * floor(64512 / (128 * channels))` for fixed audio with 8–16 channels. Live uses `0x88`.

The stripe count is followed by a u32 body length. The body contains ASCII `W`, `u32(CRC(payload) XOR key)`, the unmodified u32 decoded PCM CRC and the payload. Subtract nine from the body length to get the payload size. It must be positive and no larger than the decoded PCM size. Equal sizes indicate raw PCM.

**Adaptive DSD, type 6.** The `ADSD` record contains the original 92-byte DSF header, an optional 12,800-byte model and the exact DSF trailer. The header gives the original file length and bit count. The payload occupies 8,192 bytes per 32,768 input bits per channel, rounded up to complete blocks. The remaining trailer length determines whether the model is present.

After the stripe count, store a u32 payload length, a u32 CRC of the payload XORed with the position key, then the payload. A full stripe carries 65,536 packed frames. Literal stripes preserve the original stereo blocks. A shorter payload starts with 32 little-endian u16 lane lengths followed by the coded lanes. See the [Adaptive DSD implementation](../archive/src/adaptive_dsd/mod.rs) for the lane layout and decoding rules.

The seek table indexes physical stripes. Translate the requested time to a stripe and channel pair before seeking. Ten independent prediction chains restart every 72 stripes per chain. A final partial stripe starts independently. The digest covers the chronological, MSB-first interleaved packed audio through the last valid byte. DSF block padding, header and trailer are excluded.

## Seek index and footer

Let `N` be the number of packets or stripes. Start with `S = 32` for native Archive and native Live, or `S = 1` for everything else. Double `S` until `N <= 4096 * S`. Store the strictly increasing u64 offsets for packet numbers `S, 2S, …` below `N`. Packet zero has an implicit offset of zero. Count from the audio origin to the first byte of the packet, including any count prefix. Reject offsets outside the audio data.

After the offsets, write the following fields in order.

1. For nonempty audio, write the recording digest over the original interleaved sample bytes. Native `0xC8` stores four CRC bytes **most significant byte first**. Every other layout stores the first 16 bytes of BLAKE3.
2. For stripes, Live or any explicit offsets, write a u32 CRC over the serialized offsets, stored digest bytes and final frame count as a little-endian u64.
3. For stripes and Live, write the final frame count as a u64. For fixed stripes this must match the header.

See the [striped index](../src/bin/tola/index.rs) and [native footer](../src/bin/tola/native.rs) for the reader and writer.

## Minimal file

This complete 48-byte Standard recording contains one silent stereo frame at 48 kHz, 16 bits per sample. The first 32 bytes are the header. The next eight bytes describe a raw packet with a four-byte payload. The last four bytes are the recording CRC.

~~~text
54 4f 4c 41 01 c9 02 02 80 bb 00 00 00 00 00 00
01 00 00 00 00 00 00 00 00 00 00 00 fb d4 e3 cc
00 04 00 c0 16 7e 2d e2 00 00 00 00 21 44 df 1c
~~~
