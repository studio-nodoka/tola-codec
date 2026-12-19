#ifndef STUDIO_NODOKA_TOLA_H
#define STUDIO_NODOKA_TOLA_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define TOLA_SDK_VERSION "0.8.1"

/* ABI generation for this SDK. */
#define TOLA_ABI_VERSION 3u
uint32_t tola_abi_version(void);

/* Unless otherwise specified, functions returning int32_t return 0 on success and -1
   on error. last_error returns thread-local UTF-8 valid until the next error. */
typedef struct TolaRecording TolaRecording;
/* Read TolaInfo.compression after opening a recording. These IDs describe
   the audio coding. Use the preset flags below when encoding. */
enum {
    TOLA_COMPRESSION_OTHER = 0,
    TOLA_ADAPTIVE_STEREO = 1,
    TOLA_EXTENDED_STEREO = 2,
    TOLA_ADAPTIVE_MULTICHANNEL = 3,
    TOLA_ADAPTIVE_DSD = 4
};
typedef struct {
    uint64_t frames;
    uint32_t rate, mask, comments, records;
    uint16_t valid_bits, channels;
    uint8_t width, float_pcm, profile, packed_dsd, compression;
} TolaInfo;
typedef struct { const uint8_t *data; size_t size; } TolaView;
typedef int32_t (*TolaPcm)(void *context, const uint8_t *pcm, size_t bytes);

/* Draft Ogg mapping, single logical PCM stream. open consumes the two header
   packets. Keep the input callbacks/context alive until close. read returns
   bytes read, zero at EOF, or -1 on error. seek is optional and absolute.
   read_at emits a bounded PCM block starting at first; request the next
   frame for sequential playback. It returns frames delivered, 0 at verified
   EOS, or -1 on error. Serialize calls on each handle. */
typedef struct OggRecording TolaOgg;
typedef ptrdiff_t (*TolaRead)(void *, uint8_t *, size_t);
typedef int32_t (*TolaSeek)(void *, uint64_t);
TolaOgg *tola_ogg_open(TolaRead, TolaSeek, void *context, TolaInfo *out);
int32_t tola_ogg_read_at(TolaOgg *, uint64_t first, TolaPcm, void *context);
void tola_ogg_close(TolaOgg *);

/* Channels is 1 through 256. A zero mask means unspecified speakers. For packed DSD the units of
   frames and rate are per-channel octets and octets/sec. The bit rate is 8*rate. */
const char *tola_last_error(void);
/* Pass a NUL-terminated UTF-8 path. NULL indicates failure. */
TolaRecording *tola_open_utf8(const char *path);
void tola_close(TolaRecording *recording);
int32_t tola_get_info(const TolaRecording *, TolaInfo *out);
/* Views are borrowed until close. Comment strings are length-delimited UTF-8.
   record_id points to a four-byte caller-owned output buffer. */
int32_t tola_get_comment(const TolaRecording *, uint32_t index, TolaView *out);
int32_t tola_get_record(const TolaRecording *, uint32_t index, uint8_t record_id[4], TolaView *out);
/* Calls on each handle must be serialized, including close and info queries.
   PCM arrives synchronously in the source interleaved sample representation.
   The pointer is valid for this callback only. Return nonzero to stop.
   A callback must not re-enter or close the same handle. Check the return code
   after the last callback for the result of final verification. */
/* A range can arrive in multiple callbacks. Eligible stereo starts with
   256 frames through 48 kHz or 640 above it, limited by the request. That
   prefix has its own checksum. Check the final status for every range. */
int32_t tola_read_range(TolaRecording *, uint64_t first, uint64_t count, TolaPcm, void *context);
int32_t tola_decode(TolaRecording *, TolaPcm, void *context);
int32_t tola_get_dsd_samples(const TolaRecording *, uint64_t *bit_samples_per_channel);
/* Verify the complete Adaptive DSD recording, including its seek index. */
int32_t tola_verify_adaptive_dsd(TolaRecording *);
/* Read packed octets per channel, interleaved and MSB first. */
int32_t tola_read_dsd(TolaRecording *, uint64_t first_octet, uint64_t octets, TolaPcm, void *context);

typedef struct TolaLive TolaLive;
typedef int32_t (*TolaFormat)(void *context, uint32_t rate, uint16_t channels, uint8_t width,
    uint16_t valid_bits, uint8_t float_pcm, uint32_t channel_mask);
/* Push arbitrarily split input. Both callbacks run on the decoder thread.
   Serialize operations on a handle. Callbacks must not re-enter it. The host
   must keep callbacks and context alive until finish or close returns.
   Finish consumes the handle even on failure and verifies the final digest.
   Close consumes an unfinished handle and joins its worker. */
TolaLive *tola_live_open(TolaPcm, TolaFormat, void *context);
int32_t tola_live_push(TolaLive *, const uint8_t *data, size_t size);
int32_t tola_live_finish(TolaLive *, uint64_t *frames);
void tola_live_close(TolaLive *);

/* Choose one preset. Stereo uses Adaptive Stereo (Standard/Fast) or Extended Stereo (Archive).
   All presets automatically use Adaptive Multichannel for packed 24-bit PCM with 3-16 channels.
   TOLA_SEAL and TOLA_VERIFY work with every preset. Decoding is automatic. */
enum { TOLA_STANDARD = 0, TOLA_ARCHIVE = 1, TOLA_SEAL = 2, TOLA_VERIFY = 4, TOLA_FAST = 8,
       TOLA_ENCODE_ADAPTIVE_DSD = 16 };
/* Explicit LSB-first stereo DSF encoding at DSD64/128/256. Combine
   TOLA_ENCODE_ADAPTIVE_DSD only with TOLA_SEAL and/or TOLA_VERIFY. */
/* Both file paths are NUL-terminated UTF-8. Outputs must be new files.
   Workers is an upper limit. Use 0 for automatic selection or 1 for a single worker.
   Worker counts do not change the recording format. */
int32_t tola_encode_file(const char *source, const char *output, uint32_t options, uint32_t workers);
int32_t tola_restore_file(const char *recording, const char *output, uint32_t workers);

typedef struct TolaLiveEncoder TolaLiveEncoder;
/* Push arbitrarily fragmented interleaved PCM and receive encoded TOLA bytes.
   The output callback runs on the encoder thread. Keep it and context alive
   until finish or close returns. Serialize calls and do not reenter from the
   callback. Finish consumes the handle and reports any incomplete PCM frame.
   Use close only to cancel an unfinished stream. Never call close after finish. */
TolaLiveEncoder *tola_encoder_open(uint32_t rate, uint16_t channels, uint8_t width,
    uint16_t valid_bits, uint8_t float_pcm, uint32_t channel_mask, uint32_t workers,
    TolaPcm encoded_bytes, void *context);
int32_t tola_encoder_push(TolaLiveEncoder *, const uint8_t *pcm, size_t bytes);
int32_t tola_encoder_finish(TolaLiveEncoder *);
void tola_encoder_close(TolaLiveEncoder *);
#ifdef __cplusplus
}
#endif
#endif
