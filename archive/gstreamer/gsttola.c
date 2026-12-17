/* GStreamer playback of a seekable local TOLA program through the public SDK. */
#include <gst/base/gstpushsrc.h>
#include <gst/gst.h>
#include <string.h>
#include "tola.h"

typedef struct {
    GstPushSrc parent;
    gchar *path;
    TolaRecording *recording;
    TolaInfo info;
    guint64 position, limit;
    guint stride;
    GstCaps *caps;
} GstTolaSrc;
typedef GstPushSrcClass GstTolaSrcClass;
static void uri_init(gpointer iface, gpointer data);
G_DEFINE_TYPE_WITH_CODE(GstTolaSrc, gst_tola_src, GST_TYPE_PUSH_SRC,
                        G_IMPLEMENT_INTERFACE(GST_TYPE_URI_HANDLER, uri_init))

static GstStaticPadTemplate pad = GST_STATIC_PAD_TEMPLATE("src", GST_PAD_SRC, GST_PAD_ALWAYS,
    GST_STATIC_CAPS("audio/x-raw, layout=(string)interleaved, format=(string){U8,S16LE,S24LE,S32LE,F32LE,F64LE}, "
                    "rate=(int)[1,2147483647], channels=(int)[1,256]"));

static void send_tags(GstTolaSrc *s) {
    static const struct { const char *field, *tag; } keys[] = {
        {"TITLE", GST_TAG_TITLE}, {"ARTIST", GST_TAG_ARTIST}, {"ALBUM", GST_TAG_ALBUM},
        {"ALBUMARTIST", GST_TAG_ALBUM_ARTIST}, {"GENRE", GST_TAG_GENRE},
        {"COMPOSER", GST_TAG_COMPOSER}, {"COMMENT", GST_TAG_COMMENT}
    };
    GstTagList *tags = gst_tag_list_new_empty();
    for (guint i = 0; i < s->info.comments; ++i) {
        TolaView v;
        if (tola_get_comment(s->recording, i, &v) != 0 || memchr(v.data, 0, v.size)) continue;
        const guint8 *eq = memchr(v.data, '=', v.size);
        if (!eq) continue;
        gsize len = eq - v.data;
        for (guint j = 0; j < G_N_ELEMENTS(keys); ++j) {
            if (strlen(keys[j].field) != len || g_ascii_strncasecmp((const char *)v.data, keys[j].field, len)) continue;
            gchar *value = g_strndup((const char *)(eq + 1), v.size - len - 1);
            gst_tag_list_add(tags, GST_TAG_MERGE_APPEND, keys[j].tag, value, NULL);
            g_free(value);
            break;
        }
    }
    if (gst_tag_list_is_empty(tags)) gst_tag_list_unref(tags);
    else gst_element_send_event(GST_ELEMENT(s), gst_event_new_tag(tags));
}
static gboolean start(GstBaseSrc *base) {
    GstTolaSrc *s = (GstTolaSrc *)base;
    const gchar *format = NULL;
    if (!s->path || !(s->recording = tola_open_utf8(s->path)) ||
        tola_get_info(s->recording, &s->info) != 0) goto failed;
    const TolaInfo *i = &s->info;
    if (!i->packed_dsd && i->rate <= G_MAXINT) {
        if (i->float_pcm) format = i->width == 4 ? "F32LE" : "F64LE";
        else switch (i->width) {
            case 1: format = "U8"; break;
            case 2: format = "S16LE"; break;
            case 3: format = "S24LE"; break;
            case 4: format = "S32LE"; break;
        }
    }
    if (!format) {
        GST_ELEMENT_ERROR(s, STREAM, FORMAT, ("TOLA sample type has no supported raw PCM caps"), (NULL));
        goto cleanup;
    }
    gint channels = i->channels;
    s->stride = channels * i->width;
    s->position = 0;
    s->limit = i->frames;
    s->caps = gst_caps_new_simple("audio/x-raw", "format", G_TYPE_STRING, format,
        "layout", G_TYPE_STRING, "interleaved", "rate", G_TYPE_INT, (gint)i->rate,
        "channels", G_TYPE_INT, channels, NULL);
    /* Absent/incomplete speaker assignments and unsupported masks are explicitly
       unpositioned. Standard WAVE positions through side-right share this order. */
    if (channels > 2 || i->mask != 0) {
        guint64 mask = i->mask;
        guint assigned = 0;
        for (guint32 bits = i->mask; bits; bits &= bits - 1) ++assigned;
        if ((mask >> 11) || assigned != (guint)channels) mask = 0;
        else mask = (mask & 0x1ff) | ((mask & 0x600) << 1);
        gst_caps_set_simple(s->caps, "channel-mask", GST_TYPE_BITMASK, mask, NULL);
    }
    send_tags(s);
    return TRUE;
failed:
    GST_ELEMENT_ERROR(s, RESOURCE, OPEN_READ, ("Could not open TOLA recording"), ("%s", tola_last_error()));
cleanup:
    tola_close(s->recording);
    s->recording = NULL;
    return FALSE;
}
static gboolean stop(GstBaseSrc *base) {
    GstTolaSrc *s = (GstTolaSrc *)base;
    tola_close(s->recording);
    s->recording = NULL;
    gst_clear_caps(&s->caps);
    return TRUE;
}
static GstCaps *get_caps(GstBaseSrc *base, GstCaps *filter) {
    GstTolaSrc *s = (GstTolaSrc *)base;
    GstCaps *caps = s->caps ? gst_caps_ref(s->caps) : gst_static_pad_template_get_caps(&pad);
    if (filter) {
        GstCaps *intersection = gst_caps_intersect_full(filter, caps, GST_CAPS_INTERSECT_FIRST);
        gst_caps_unref(caps);
        caps = intersection;
    }
    return caps;
}
static gboolean is_seekable(GstBaseSrc *base) { (void)base; return TRUE; }
static gboolean get_size(GstBaseSrc *base, guint64 *size) {
    GstTolaSrc *s = (GstTolaSrc *)base;
    if (!s->recording) return FALSE;
    *size = gst_util_uint64_scale(s->info.frames, GST_SECOND, s->info.rate);
    return TRUE;
}
static gboolean do_seek(GstBaseSrc *base, GstSegment *segment) {
    GstTolaSrc *s = (GstTolaSrc *)base;
    if (!s->recording || segment->format != GST_FORMAT_TIME || segment->rate <= 0) return FALSE;
    s->position = MIN(s->info.frames, gst_util_uint64_scale_round(segment->start, s->info.rate, GST_SECOND));
    s->limit = segment->stop == GST_CLOCK_TIME_NONE ? s->info.frames :
        MIN(s->info.frames, gst_util_uint64_scale_round(segment->stop, s->info.rate, GST_SECOND));
    return TRUE;
}
typedef struct { guint8 *p; gsize left; } Output;
static int32_t copy_pcm(void *ctx, const uint8_t *data, size_t n) {
    Output *out = ctx;
    if (n > out->left) return -1;
    memcpy(out->p, data, n); out->p += n; out->left -= n;
    return 0;
}
static GstFlowReturn create(GstPushSrc *src, GstBuffer **result) {
    GstTolaSrc *s = (GstTolaSrc *)src;
    if (s->position >= s->limit) return GST_FLOW_EOS;
    guint64 n = MIN((guint64)16384, s->limit - s->position);
    GstBuffer *buf = gst_buffer_new_allocate(NULL, n * s->stride, NULL);
    GstMapInfo map;
    if (!buf || !gst_buffer_map(buf, &map, GST_MAP_WRITE)) {
        if (buf) gst_buffer_unref(buf);
        return GST_FLOW_ERROR;
    }
    Output out = {map.data, map.size};
    int code = tola_read_range(s->recording, s->position, n, copy_pcm, &out);
    gst_buffer_unmap(buf, &map);
    if (code != 0 || out.left) {
        gst_buffer_unref(buf);
        GST_ELEMENT_ERROR(s, STREAM, DECODE, ("TOLA range decode failed"), ("%s", tola_last_error()));
        return GST_FLOW_ERROR;
    }
    GST_BUFFER_OFFSET(buf) = s->position;
    GST_BUFFER_PTS(buf) = gst_util_uint64_scale(s->position, GST_SECOND, s->info.rate);
    s->position += n;
    GST_BUFFER_OFFSET_END(buf) = s->position;
    GST_BUFFER_DURATION(buf) = gst_util_uint64_scale(s->position, GST_SECOND, s->info.rate) - GST_BUFFER_PTS(buf);
    *result = buf;
    return GST_FLOW_OK;
}
static GstURIType uri_type(GType type) { (void)type; return GST_URI_SRC; }
static const gchar * const *protocols(GType type) { (void)type; static const gchar *p[]={"tola",NULL}; return p; }
static gchar *get_uri(GstURIHandler *handler) {
    GstTolaSrc *s = (GstTolaSrc *)handler;
    if (!s->path) return NULL;
    gchar *file = g_filename_to_uri(s->path, NULL, NULL);
    gchar *uri = file ? g_strconcat("tola", file+4, NULL) : NULL;
    g_free(file); return uri;
}
static gboolean set_uri(GstURIHandler *handler, const gchar *uri, GError **error) {
    GstTolaSrc *s = (GstTolaSrc *)handler;
    if (!uri || !g_str_has_prefix(uri, "tola:///") || GST_STATE(s) >= GST_STATE_PAUSED) {
        g_set_error_literal(error, GST_URI_ERROR, GST_URI_ERROR_BAD_URI, "Expected a local tola:/// URI on an idle source");
        return FALSE;
    }
    gchar *file = g_strconcat("file", uri+4, NULL);
    gchar *path = g_filename_from_uri(file, NULL, error);
    g_free(file);
    if (!path) return FALSE;
    g_free(s->path); s->path = path; return TRUE;
}
static void uri_init(gpointer iface, gpointer data) {
    (void)data; GstURIHandlerInterface *u = iface;
    u->get_type = uri_type; u->get_protocols = protocols; u->get_uri = get_uri; u->set_uri = set_uri;
}
static void finalize(GObject *obj) {
    GstTolaSrc *s = (GstTolaSrc *)obj;
    g_free(s->path);
    G_OBJECT_CLASS(gst_tola_src_parent_class)->finalize(obj);
}
static void gst_tola_src_class_init(GstTolaSrcClass *klass) {
    G_OBJECT_CLASS(klass)->finalize = finalize;
    GstElementClass *element = GST_ELEMENT_CLASS(klass);
    gst_element_class_add_static_pad_template(element, &pad);
    gst_element_class_set_static_metadata(element, "TOLA recording", "Source/Audio", "Seekable TOLA PCM playback", "Studio Nodoka");
    GstBaseSrcClass *base = GST_BASE_SRC_CLASS(klass);
    base->start = start; base->stop = stop; base->get_caps = get_caps;
    base->is_seekable = is_seekable; base->get_size = get_size; base->do_seek = do_seek;
    GST_PUSH_SRC_CLASS(klass)->create = create;
}
static void gst_tola_src_init(GstTolaSrc *s) { gst_base_src_set_format(GST_BASE_SRC(s), GST_FORMAT_TIME); }
static gboolean plugin_init(GstPlugin *plugin) {
    if (tola_abi_version() != TOLA_ABI_VERSION) return FALSE;
    return gst_element_register(plugin, "tolasrc", GST_RANK_PRIMARY, gst_tola_src_get_type());
}
#define PACKAGE "tola"
GST_PLUGIN_DEFINE(GST_VERSION_MAJOR, GST_VERSION_MINOR, tola, "TOLA playback", plugin_init,
    "1.0", "MIT", "Studio Nodoka", "https://github.com/studio-nodoka/tola-codec")
