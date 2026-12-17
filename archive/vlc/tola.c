/* VLC 3 local-file demuxer. The public TOLA reader checks every decoded range.
 */
#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
static inline int poll(struct pollfd *fds, unsigned long count, int timeout) {
  return WSAPoll(fds, count, timeout);
}
#endif
#include "tola.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <vlc_common.h>
#include <vlc_demux.h>
#include <vlc_meta.h>
#include <vlc_plugin.h>

static int Open(vlc_object_t *);
static void Close(vlc_object_t *);
// clang-format off
vlc_module_begin()
    set_shortname("TOLA")
    set_description("TOLA lossless audio")
    set_capability("demux", 220)
    set_category(CAT_INPUT)
    set_subcategory(SUBCAT_INPUT_DEMUX)
    set_callbacks(Open, Close)
    add_shortcut("tola", "ogg")
vlc_module_end()
// clang-format on

struct demux_sys_t {
#ifdef _WIN32
  HMODULE sdk;
  uint32_t (*abi_version)(void);
  TolaOgg *(*ogg_open)(TolaRead, TolaSeek, void *, TolaInfo *);
  int32_t (*ogg_read_at)(TolaOgg *, uint64_t, TolaPcm, void *);
  void (*ogg_close)(TolaOgg *);
  TolaRecording *(*open_file)(const char *);
  void (*close_file)(TolaRecording *);
  int32_t (*get_info)(const TolaRecording *, TolaInfo *);
  int32_t (*read_range)(TolaRecording *, uint64_t, uint64_t, TolaPcm, void *);
  int32_t (*get_comment)(const TolaRecording *, uint32_t, TolaView *);
#endif
  TolaOgg *ogg;
  bool seekable;
  bool headers_ready;
  TolaRecording *file;
  TolaInfo info;
  uint64_t frame;
  es_out_id_t *es;
};

#ifdef _WIN32
// VLC restricts implicit DLL searches when loading third-party modules.
static bool load_sdk(demux_sys_t *s) {
  HMODULE module;
  wchar_t path[32768];
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          (LPCWSTR)(uintptr_t)&load_sdk, &module))
    return false;
  DWORD n = GetModuleFileNameW(module, path, 32768);
  if (!n || n >= 32768)
    return false;
  wchar_t *name = wcsrchr(path, L'\\');
  if (!name || (size_t)(name - path) + 10 > 32768)
    return false;
  wcscpy(name + 1, L"tola.dll");
  s->sdk = LoadLibraryExW(path, NULL,
                          LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                              LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!s->sdk)
    return false;
#define RESOLVE(member, name)                                                  \
  do {                                                                         \
    s->member = (__typeof__(s->member))GetProcAddress(s->sdk, name);           \
    if (!s->member)                                                            \
      return false;                                                            \
  } while (0)
  RESOLVE(abi_version, "tola_abi_version");
  RESOLVE(ogg_open, "tola_ogg_open");
  RESOLVE(ogg_read_at, "tola_ogg_read_at");
  RESOLVE(ogg_close, "tola_ogg_close");
  RESOLVE(open_file, "tola_open_utf8");
  RESOLVE(close_file, "tola_close");
  RESOLVE(get_info, "tola_get_info");
  RESOLVE(read_range, "tola_read_range");
  RESOLVE(get_comment, "tola_get_comment");
#undef RESOLVE
  return true;
}
#define SDK(s, fn) ((s)->fn)
#else
#define abi_version tola_abi_version
#define ogg_open tola_ogg_open
#define ogg_read_at tola_ogg_read_at
#define ogg_close tola_ogg_close
#define open_file tola_open_utf8
#define close_file tola_close
#define get_info tola_get_info
#define read_range tola_read_range
#define get_comment tola_get_comment
#define SDK(s, fn) fn
#endif

static void release_reader(demux_sys_t *s) {
  if (s->ogg)
    SDK(s, ogg_close)(s->ogg);
  if (s->file)
    SDK(s, close_file)(s->file);
#ifdef _WIN32
  if (s->sdk)
    FreeLibrary(s->sdk);
#endif
  free(s);
}

static mtime_t time_at(const demux_sys_t *s, uint64_t n) {
  return (mtime_t)(n / s->info.rate) * CLOCK_FREQ +
         (n % s->info.rate) * CLOCK_FREQ / s->info.rate;
}
typedef struct {
  uint8_t *at;
  size_t left;
} Buffer;
static int32_t Copy(void *context, const uint8_t *data, size_t n) {
  Buffer *b = context;
  if (n > b->left)
    return -1;
  memcpy(b->at, data, n);
  b->at += n;
  b->left -= n;
  return 0;
}
static ptrdiff_t StreamRead(void *ctx, uint8_t *buf, size_t n) {
  return vlc_stream_Read(ctx, buf, n);
}
static int32_t StreamSeek(void *ctx, uint64_t at) {
  return vlc_stream_Seek(ctx, at);
}
static int32_t PcmBlock(void *ctx, const uint8_t *buf, size_t len) {
  block_t **out = ctx;
  *out = block_Alloc(len);
  if (!*out) return -1;
  memcpy((*out)->p_buffer, buf, len);
  return 0;
}
static int Demux(demux_t *d) {
  demux_sys_t *s = d->p_sys;
  // Hand control back once after header discovery so VLC can apply its
  // queued initial seek before PCM reaches even an unpaced output module.
  if (s->ogg && !s->headers_ready) {
    s->headers_ready = true;
    return VLC_DEMUXER_SUCCESS;
  }
  size_t n;
  block_t *block = NULL;
  if (s->ogg) {
    int32_t got = SDK(s, ogg_read_at)(s->ogg, s->frame, PcmBlock, &block);
    if (got <= 0) {
      if (block) block_Release(block);
      return got == 0 ? VLC_DEMUXER_EOF : VLC_DEMUXER_EGENERIC;
    }
    n = (size_t)got;
  } else {
    if (s->frame == s->info.frames) return VLC_DEMUXER_EOF;
    n = (size_t)__MIN(s->info.frames - s->frame, 32768);
    size_t bytes = n * s->info.width * s->info.channels;
    block = block_Alloc(bytes);
    if (!block) return VLC_DEMUXER_EGENERIC;
    Buffer buf = {block->p_buffer, bytes};
    if (SDK(s, read_range)(s->file, s->frame, n, Copy, &buf) || buf.left) {
      block_Release(block);
      return VLC_DEMUXER_EGENERIC;
    }
  }
  block->i_nb_samples = n;
  block->i_dts = block->i_pts = VLC_TS_0 + time_at(s, s->frame);
  block->i_length = time_at(s, s->frame + n) - time_at(s, s->frame);
  s->frame += n;
  es_out_SetPCR(d->out, block->i_pts);
  es_out_Send(d->out, s->es, block);
  return VLC_DEMUXER_SUCCESS;
}
static int Control(demux_t *d, int query, va_list ap) {
  demux_sys_t *s = d->p_sys;
  switch (query) {
  case DEMUX_CAN_SEEK:
    *va_arg(ap, bool *) = s->seekable;
    return VLC_SUCCESS;
  case DEMUX_GET_TIME:
    *va_arg(ap, int64_t *) = time_at(s, s->frame);
    return VLC_SUCCESS;
  case DEMUX_GET_LENGTH:
    *va_arg(ap, int64_t *) = time_at(s, s->info.frames);
    return VLC_SUCCESS;
  case DEMUX_GET_POSITION:
    *va_arg(ap, double *) =
        s->info.frames ? (double)s->frame / s->info.frames : 0;
    return VLC_SUCCESS;
  case DEMUX_SET_TIME: {
    int64_t t = va_arg(ap, int64_t);
    if (!s->seekable || t < 0 || t > time_at(s, s->info.frames))
      return VLC_EGENERIC;
    s->frame =
        __MIN(s->info.frames,
              (uint64_t)(t / CLOCK_FREQ) * s->info.rate +
                  ((uint64_t)(t % CLOCK_FREQ) * s->info.rate + CLOCK_FREQ / 2) /
                      CLOCK_FREQ);
    return VLC_SUCCESS;
  }
  case DEMUX_SET_POSITION: {
    double pos = va_arg(ap, double);
    if (!s->seekable || !(pos >= 0.0 && pos <= 1.0))
      return VLC_EGENERIC;
    s->frame = pos == 1.0 ? s->info.frames : (uint64_t)(pos * s->info.frames);
    return VLC_SUCCESS;
  }
  case DEMUX_GET_META: {
    vlc_meta_t *meta = va_arg(ap, vlc_meta_t *);
    static const struct {
      const char *key;
      vlc_meta_type_t type;
    } keys[] = {{"TITLE", vlc_meta_Title},
                {"ARTIST", vlc_meta_Artist},
                {"ALBUM", vlc_meta_Album},
                {"GENRE", vlc_meta_Genre},
                {"TRACKNUMBER", vlc_meta_TrackNumber}};
    for (unsigned i = 0; i < s->info.comments; i++) {
      TolaView v;
      if (SDK(s, get_comment)(s->file, i, &v))
        continue;
      for (size_t k = 0; k < sizeof(keys) / sizeof(keys[0]); k++) {
        size_t len = strlen(keys[k].key);
        if (v.size <= len || v.data[len] != '=' ||
            strncasecmp((const char *)v.data, keys[k].key, len))
          continue;
        size_t size = v.size - len - 1;
        char *str = malloc(size + 1);
        if (!str)
          return VLC_ENOMEM;
        memcpy(str, v.data + len + 1, size);
        str[size] = 0;
        vlc_meta_Set(meta, keys[k].type, str);
        free(str);
      }
    }
    return VLC_SUCCESS;
  }
  default:
    return demux_vaControlHelper(d->s, 0, -1, 0, 1, query, ap);
  }
}
static int Open(vlc_object_t *obj) {
  demux_t *d = (demux_t *)obj;
  const uint8_t *head;
  if (!d->s || vlc_stream_Peek(d->s, &head, 4) != 4) return VLC_EGENERIC;
  bool ogg = !memcmp(head, "OggS", 4);
  if (ogg) {
    // Only claim the TOLA identification packet, leaving other Ogg codecs to VLC.
    if (vlc_stream_Peek(d->s, &head, 28) != 28 || head[4] || head[5] != 2 ||
        !head[26] || head[27] != 6) return VLC_EGENERIC;
    size_t pos = 27u + head[26];
    if (vlc_stream_Peek(d->s, &head, pos + 6) != (ssize_t)(pos + 6) ||
        memcmp(head + pos, "\x7f" "TOLA\x01", 6)) return VLC_EGENERIC;
  } else if (!d->psz_file || memcmp(head, "TOLA", 4)) return VLC_EGENERIC;
  demux_sys_t *s = calloc(1, sizeof(*s));
  if (!s)
    return VLC_ENOMEM;
  d->p_sys = s;
#ifdef _WIN32
  if (!load_sdk(s))
    goto fail;
#endif
  if (SDK(s, abi_version)() != TOLA_ABI_VERSION)
    goto fail;
  if (ogg) {
    vlc_stream_Control(d->s, STREAM_CAN_SEEK, &s->seekable);
    s->ogg = SDK(s, ogg_open)(StreamRead, s->seekable ? StreamSeek : NULL, d->s, &s->info);
    if (!s->ogg) goto fail;
  } else {
    s->file = SDK(s, open_file)(d->psz_file);
    if (!s->file || SDK(s, get_info)(s->file, &s->info)) goto fail;
    s->seekable = true;
  }
  if (s->info.packed_dsd ||
      !s->info.rate || !s->info.channels || s->info.channels > 8 ||
      s->info.frames / s->info.rate >= INT64_MAX / CLOCK_FREQ)
    goto fail;
  vlc_fourcc_t fmt = 0;
  if (s->info.float_pcm)
    fmt = s->info.width == 4 ? VLC_CODEC_F32L : VLC_CODEC_F64L;
  else
    switch (s->info.width) {
    case 1:
      fmt = VLC_CODEC_U8;
      break;
    case 2:
      fmt = VLC_CODEC_S16L;
      break;
    case 3:
      fmt = VLC_CODEC_S24L;
      break;
    case 4:
      fmt = VLC_CODEC_S32L;
      break;
    }
  if (!fmt)
    goto fail;
  es_format_t es;
  es_format_Init(&es, AUDIO_ES, fmt);
  es.audio.i_rate = s->info.rate;
  es.audio.i_channels = s->info.channels;
  es.audio.i_bitspersample = 8 * s->info.width;
  es.audio.i_blockalign = s->info.width * s->info.channels;
  s->es = es_out_Add(d->out, &es);
  es_format_Clean(&es);
  if (!s->es)
    goto fail;
  d->pf_demux = Demux;
  d->pf_control = Control;
  return VLC_SUCCESS;
fail:
  release_reader(s);
  return VLC_EGENERIC;
}
static void Close(vlc_object_t *obj) {
  demux_sys_t *s = ((demux_t *)obj)->p_sys;
  release_reader(s);
}
