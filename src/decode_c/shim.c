/* The libjpeg-turbo and libwebp calls Pillow 13.0.0 makes (src/libImaging/JpegDecode.c, src/_webp.c) and the one
   cv2.imencode(".jpg") makes (OpenCV 4.10 grfmt_jpeg.cpp), against the very .so/.dylib files bundled in the Pillow
   wheel, loaded with dlopen (the macOS wheel's install names point at /DLC/..., so they can't be linked). */
#include <dlfcn.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "jpeglib.h"
#include "webp/demux.h"

#define JPEG_FNS(X) X(jpeg_std_error) X(jpeg_CreateDecompress) X(jpeg_destroy_decompress) X(jpeg_read_header) \
    X(jpeg_start_decompress) X(jpeg_read_scanlines) X(jpeg_finish_decompress) X(jpeg_resync_to_restart)         \
    X(jpeg_CreateCompress) X(jpeg_destroy_compress) X(jpeg_set_defaults) X(jpeg_set_quality) X(jpeg_mem_dest)   \
    X(jpeg_start_compress) X(jpeg_write_scanlines) X(jpeg_finish_compress)
#define WEBP_FNS(X) X(WebPAnimDecoderNewInternal) X(WebPAnimDecoderGetInfo) X(WebPAnimDecoderGetNext) \
    X(WebPAnimDecoderGetDemuxer) X(WebPAnimDecoderDelete) X(WebPDemuxGetChunk) X(WebPDemuxReleaseChunkIterator) \
    X(WebPDemuxGetFrame) X(WebPDemuxReleaseIterator) X(WebPInitDecoderConfigInternal) X(WebPDecode)
#define DECL(f) static __typeof__(&f) p_##f;
JPEG_FNS(DECL)
WEBP_FNS(DECL)
#define LOAD(f) if (!(p_##f = (__typeof__(&f))dlsym(h, #f))) return #f;

/* NULL on success, else what failed (a dlerror() string or the missing symbol). */
const char *shim_load(const char *jpeg_path, const char *webpdemux_path) {
    void *h = dlopen(jpeg_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) return dlerror();
    JPEG_FNS(LOAD)
    h = dlopen(webpdemux_path, RTLD_NOW | RTLD_LOCAL); /* pulls libwebp + libsharpyuv in from its own directory */
    if (!h) return dlerror();
    WEBP_FNS(LOAD)
    return NULL;
}

void shim_free(void *p) { free(p); }

/* ---------------------------------------------------------------- JPEG decode, as ImagingJpegDecode */
struct err { struct jpeg_error_mgr pub; jmp_buf jb; };
struct src { struct jpeg_source_mgr pub; long skip; };
static void on_error(j_common_ptr c) { longjmp(((struct err *)c->err)->jb, 1); }
static void on_output(j_common_ptr c) { (void)c; } /* Pillow ignores warnings (corrupt data, extraneous bytes) */
static void src_stub(j_decompress_ptr c) { (void)c; }
static boolean src_fill(j_decompress_ptr c) { (void)c; return FALSE; } /* suspend: Pillow would read more */
static void src_skip(j_decompress_ptr c, long n) {
    struct src *s = (struct src *)c->src;
    if (n > (long)s->pub.bytes_in_buffer) {
        s->skip = n - (long)s->pub.bytes_in_buffer;
        s->pub.next_input_byte += s->pub.bytes_in_buffer;
        s->pub.bytes_in_buffer = 0;
    } else {
        s->pub.bytes_in_buffer -= n;
        s->pub.next_input_byte += n;
        s->skip = 0;
    }
}

/* libjpeg reads any number of scans, each a pass over the whole picture for a few bytes of input: 200,000 of them fit
   in 4 MB and hold the decoder for a minute and a half. A real progressive JPEG has about ten. Pillow sets no limit;
   past this one the picture is refused as broken. */
#define MAX_SCANS 100
static void on_progress(j_common_ptr c) {
    if (((j_decompress_ptr)c)->input_scan_number > MAX_SCANS) longjmp(((struct err *)c->err)->jb, 1);
}

/* The whole body is handed over at once, so a suspension means Pillow would hit the end of the file: "image file
   is truncated". out gets h rows of w * px bytes; out_space is JCS_GRAYSCALE (px 1), JCS_EXT_RGBX or JCS_CMYK (px 4).
   0 = decoded, 1 = broken or truncated. */
int shim_jpeg_decode(const unsigned char *buf, size_t len, int out_space, int w, int h, int px, unsigned char *out) {
    struct jpeg_decompress_struct ci;
    struct err e;
    struct src s;
    struct jpeg_progress_mgr pm;
    int ok;
    ci.err = p_jpeg_std_error(&e.pub);
    e.pub.error_exit = on_error;
    e.pub.output_message = on_output;
    if (setjmp(e.jb)) {
        p_jpeg_destroy_decompress(&ci);
        return 1;
    }
    p_jpeg_CreateDecompress(&ci, JPEG_LIB_VERSION, sizeof ci);
    memset(&pm, 0, sizeof pm);
    pm.progress_monitor = on_progress;
    ci.progress = &pm;
    memset(&s, 0, sizeof s);
    s.pub.init_source = src_stub;
    s.pub.fill_input_buffer = src_fill;
    s.pub.skip_input_data = src_skip;
    s.pub.resync_to_restart = p_jpeg_resync_to_restart;
    s.pub.term_source = src_stub;
    s.pub.next_input_byte = buf;
    s.pub.bytes_in_buffer = len;
    ci.src = &s.pub;
    do ok = p_jpeg_read_header(&ci, FALSE);
    while (ok == JPEG_HEADER_TABLES_ONLY);
    if (ok == JPEG_SUSPENDED) goto fail;
    ci.out_color_space = (J_COLOR_SPACE)out_space; /* jpeg_color_space stays libjpeg's guess (Pillow's jpegmode "") */
    if (!p_jpeg_start_decompress(&ci)) goto fail;
    if (ci.output_width > (JDIMENSION)w || (size_t)ci.output_components * ci.output_width > (size_t)w * px) goto fail;
    for (int y = 0; y < h; y++) {
        JSAMPROW row = out + (size_t)y * w * px;
        if (p_jpeg_read_scanlines(&ci, &row, 1) != 1) goto fail;
    }
    p_jpeg_finish_decompress(&ci); /* suspending before EOI is fine once every row is in */
    p_jpeg_destroy_decompress(&ci);
    return 0;
fail:
    p_jpeg_destroy_decompress(&ci);
    return 1;
}

/* ---------------------------------------------------------------- JPEG encode, as cv2.imencode(".jpg", bgr, q) */
int shim_jpeg_encode_bgr(const unsigned char *bgr, int w, int h, int quality, unsigned char **out, unsigned long *outlen) {
    struct jpeg_compress_struct ci;
    struct err e;
    *out = NULL;
    *outlen = 0;
    ci.err = p_jpeg_std_error(&e.pub);
    e.pub.error_exit = on_error;
    if (setjmp(e.jb)) {
        p_jpeg_destroy_compress(&ci);
        return 1;
    }
    p_jpeg_CreateCompress(&ci, JPEG_LIB_VERSION, sizeof ci);
    p_jpeg_mem_dest(&ci, out, outlen);
    ci.image_width = (JDIMENSION)w;
    ci.image_height = (JDIMENSION)h;
    ci.input_components = 3;
    ci.in_color_space = JCS_EXT_BGR;
    p_jpeg_set_defaults(&ci);
    ci.restart_interval = 0;
    p_jpeg_set_quality(&ci, quality, TRUE);
    p_jpeg_start_compress(&ci, TRUE);
    for (int y = 0; y < h; y++) {
        JSAMPROW row = (JSAMPROW)(bgr + (size_t)y * w * 3);
        p_jpeg_write_scanlines(&ci, &row, 1);
    }
    p_jpeg_finish_compress(&ci);
    p_jpeg_destroy_compress(&ci);
    return 0;
}

/* ---------------------------------------------------------------- WebP, as Pillow's WebPAnimDecoder */
/* The decoder borrows buf (Pillow copies it; ours outlives the decoder). NULL = "could not create decoder object". */
void *shim_webp_open(const unsigned char *buf, size_t len, unsigned *w, unsigned *h) {
    WebPData d = {buf, len};
    WebPAnimInfo info;
    WebPAnimDecoder *dec = p_WebPAnimDecoderNewInternal(&d, NULL, WEBP_DEMUX_ABI_VERSION);
    if (!dec) return NULL;
    if (!p_WebPAnimDecoderGetInfo(dec, &info)) {
        p_WebPAnimDecoderDelete(dec);
        return NULL;
    }
    *w = info.canvas_width;
    *h = info.canvas_height;
    return dec;
}

/* The first chunk named fourcc ("EXIF", "XMP "), pointing into buf; NULL if absent. */
const unsigned char *shim_webp_chunk(void *dec, const char *fourcc, size_t *len) {
    WebPChunkIterator it;
    const unsigned char *p = NULL;
    *len = 0;
    if (p_WebPDemuxGetChunk(p_WebPAnimDecoderGetDemuxer(dec), fourcc, 1, &it)) {
        p = it.chunk.bytes;
        *len = it.chunk.size;
        p_WebPDemuxReleaseChunkIterator(&it);
    }
    return p;
}

/* First frame on the canvas, RGBA (non-premultiplied), canvas w * h * 4 bytes. 0 = ok. */
int shim_webp_frame(void *dec, unsigned char *out, size_t out_len) {
    uint8_t *buf;
    int ts;
    if (!p_WebPAnimDecoderGetNext(dec, &buf, &ts)) return 1;
    memcpy(out, buf, out_len);
    return 0;
}

/* A still image (one frame covering the w x h canvas) as RGB into out (w * h * 3 bytes), straight from WebPDecode:
   the call WebPAnimDecoderGetNext makes for a first frame, onto a zeroed canvas with no blending, so the same pixels
   without its two RGBA canvases. 0 = ok, 1 = broken, 2 = not a still image (use shim_webp_frame). */
int shim_webp_still_rgb(void *dec, unsigned char *out, int w, int h) {
    const WebPDemuxer *dmx = p_WebPAnimDecoderGetDemuxer(dec);
    WebPIterator it;
    WebPDecoderConfig cfg;
    int r = 2;
    if (!p_WebPDemuxGetFrame(dmx, 1, &it)) return 1;
    if (it.num_frames == 1 && it.x_offset == 0 && it.y_offset == 0 &&
        it.width == w && it.height == h && p_WebPInitDecoderConfigInternal(&cfg, WEBP_DECODER_ABI_VERSION)) {
        cfg.output.colorspace = MODE_RGB;
        cfg.output.is_external_memory = 1;
        cfg.output.u.RGBA.rgba = out;
        cfg.output.u.RGBA.stride = w * 3;
        cfg.output.u.RGBA.size = (size_t)w * h * 3;
        r = p_WebPDecode(it.fragment.bytes, it.fragment.size, &cfg) == VP8_STATUS_OK ? 0 : 1;
    }
    p_WebPDemuxReleaseIterator(&it);
    return r;
}

void shim_webp_close(void *dec) { p_WebPAnimDecoderDelete(dec); }
