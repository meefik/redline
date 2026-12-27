// Image files and their resize (image.h). The decoders are libjpeg(-turbo) and libpng, the reference's own, so the pixels are the ones it sees.
#define _DEFAULT_SOURCE   // M_PI
#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <png.h>

#include "image.h"

#define FAIL(...) return snprintf(err, errn, __VA_ARGS__), -1
#define JPEG_MAX_SCANS 100   // a progressive file of thousands of empty scans costs the whole image each

// ---------------------------------------------------------------------------------------------------- EXIF
// the orientation (1..8) of a TIFF-structured EXIF block, 1 when there is none
static int tiff_orientation(const uint8_t *p, size_t n) {
  if (n < 8 || (memcmp(p, "II*\0", 4) && memcmp(p, "MM\0*", 4))) return 1;
  const int le = p[0] == 'I';
#define U16(at) ((unsigned)(le ? p[at] | p[(at) + 1] << 8 : p[at] << 8 | p[(at) + 1]))
#define U32(at) (le ? U16(at) | U16((at) + 2) << 16 : U16(at) << 16 | U16((at) + 2))
  const size_t ifd = U32(4);
  if (ifd > n - 2) return 1;
  const unsigned count = U16(ifd);
  for (unsigned i = 0; i < count; i++) {
    const size_t e = ifd + 2 + 12 * (size_t)i;
    if (e + 12 > n) break;
    if (U16(e) == 0x0112) {
      const unsigned v = U16(e + 8);
      return v >= 1 && v <= 8 ? (int)v : 1;
    }
  }
  return 1;
#undef U16
#undef U32
}

// PIL's ImageOps.exif_transpose: 2 mirror, 3 180, 4 flip, 5 transpose, 6 rotate 270 ccw, 7 transverse, 8 rotate 90 ccw
static int orient(image *im, int o) {
  if (o == 1) return 0;
  const int w = im->w, h = im->h, W = o >= 5 ? h : w, H = o >= 5 ? w : h;
  uint8_t *out = malloc((size_t)W * H * 3);
  if (!out) return -1;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      int sx, sy;
      switch (o) {
        case 2: sx = w - 1 - x, sy = y; break;
        case 3: sx = w - 1 - x, sy = h - 1 - y; break;
        case 4: sx = x, sy = h - 1 - y; break;
        case 5: sx = y, sy = x; break;
        case 6: sx = y, sy = h - 1 - x; break;
        case 7: sx = w - 1 - y, sy = h - 1 - x; break;
        default: sx = w - 1 - y, sy = x; break;
      }
      memcpy(out + ((size_t)y * W + x) * 3, im->rgb + ((size_t)sy * w + sx) * 3, 3);
    }
  free(im->rgb);
  *im = (image){out, W, H};
  return 0;
}

static int size_ok(unsigned long w, unsigned long h) { return w && h && w <= (unsigned long)IMAGE_MAX_SOURCE / h; }

// ---------------------------------------------------------------------------------------------------- JPEG
typedef struct { struct jpeg_error_mgr m; jmp_buf jb; char msg[JMSG_LENGTH_MAX]; } jerr;
static void jpeg_fail(j_common_ptr c) {
  jerr *e = (jerr *)c->err;
  c->err->format_message(c, e->msg);
  longjmp(e->jb, 1);
}
static void jpeg_quiet(j_common_ptr c, int level) { (void)c, (void)level; }
static void jpeg_scans(j_common_ptr c) {
  if (((j_decompress_ptr)c)->input_scan_number > JPEG_MAX_SCANS) {
    snprintf(((jerr *)c->err)->msg, JMSG_LENGTH_MAX, "too many scans");
    longjmp(((jerr *)c->err)->jb, 1);
  }
}

static int decode_jpeg(const uint8_t *data, size_t n, image *out, char *err, size_t errn) {
  struct jpeg_decompress_struct c;
  struct jpeg_progress_mgr prog = {.progress_monitor = jpeg_scans};
  jerr e;
  uint8_t *volatile rgb = NULL;
  c.err = jpeg_std_error(&e.m);
  e.m.error_exit = jpeg_fail;
  e.m.emit_message = jpeg_quiet;
  if (setjmp(e.jb)) {
    jpeg_destroy_decompress(&c);
    free(rgb);
    FAIL("cannot decode the JPEG: %s", e.msg);
  }
  jpeg_create_decompress(&c);
  c.progress = &prog;
  jpeg_mem_src(&c, data, n);
  jpeg_save_markers(&c, JPEG_APP0 + 1, 0xffff);
  jpeg_read_header(&c, TRUE);
  if (!size_ok(c.image_width, c.image_height)) {
    jpeg_destroy_decompress(&c);
    FAIL("an image of %u x %u pixels is too large", c.image_width, c.image_height);
  }
  int o = 1;
  for (jpeg_saved_marker_ptr m = c.marker_list; m; m = m->next)
    if (m->marker == JPEG_APP0 + 1 && m->data_length > 6 && !memcmp(m->data, "Exif\0\0", 6)) o = tiff_orientation(m->data + 6, m->data_length - 6);
  c.out_color_space = JCS_RGB;   // grey is converted; CMYK has no conversion and fails
  jpeg_start_decompress(&c);
  const int w = (int)c.output_width, h = (int)c.output_height;
  rgb = malloc((size_t)w * h * 3);
  if (!rgb) {
    snprintf(e.msg, sizeof e.msg, "out of memory");
    longjmp(e.jb, 1);
  }
  while (c.output_scanline < c.output_height) {
    JSAMPROW row = rgb + (size_t)c.output_scanline * w * 3;
    jpeg_read_scanlines(&c, &row, 1);
  }
  jpeg_finish_decompress(&c);
  jpeg_destroy_decompress(&c);
  *out = (image){rgb, w, h};
  if (orient(out, o)) { free(out->rgb); FAIL("out of memory"); }
  return 0;
}

// ---------------------------------------------------------------------------------------------------- PNG
typedef struct { const uint8_t *p; size_t n, at; char msg[128]; } pngsrc;
static void png_fail(png_structp p, png_const_charp msg) {
  pngsrc *s = png_get_error_ptr(p);
  snprintf(s->msg, sizeof s->msg, "%s", msg);
  png_longjmp(p, 1);
}
static void png_quiet(png_structp p, png_const_charp msg) { (void)p, (void)msg; }
static void png_from_memory(png_structp p, png_bytep to, png_size_t n) {
  pngsrc *s = png_get_io_ptr(p);
  if (n > s->n - s->at) png_error(p, "the file is cut short");
  memcpy(to, s->p + s->at, n);
  s->at += n;
}

static int decode_png(const uint8_t *data, size_t n, image *out, char *err, size_t errn) {
  pngsrc s = {data, n, 0, "out of memory"};
  png_structp p = png_create_read_struct(PNG_LIBPNG_VER_STRING, &s, png_fail, png_quiet);
  png_infop volatile info = NULL;
  uint8_t *volatile rgb = NULL;
  png_bytep *volatile rows = NULL;
  if (!p) FAIL("out of memory");
  if (setjmp(png_jmpbuf(p))) {
    png_infop i = info;
    png_destroy_read_struct(&p, &i, NULL);
    free(rgb);
    free(rows);
    FAIL("cannot decode the PNG: %s", s.msg);
  }
  info = png_create_info_struct(p);
  if (!info) png_error(p, "out of memory");
  png_set_read_fn(p, &s, png_from_memory);
  png_read_info(p, info);
  const unsigned long w = png_get_image_width(p, info), h = png_get_image_height(p, info);
  if (!size_ok(w, h)) {
    png_infop i = info;
    png_destroy_read_struct(&p, &i, NULL);
    FAIL("an image of %lu x %lu pixels is too large", w, h);
  }
  // to 8-bit RGB or RGBA (a transparent colour becomes alpha), no gamma handling, as PIL reads it
  png_set_expand(p);
  png_set_strip_16(p);
  png_set_gray_to_rgb(p);
  png_set_interlace_handling(p);
  png_read_update_info(p, info);
  const unsigned ch = png_get_channels(p, info);
  if ((ch != 3 && ch != 4) || png_get_rowbytes(p, info) != w * ch) png_error(p, "unsupported pixel format");
  rgb = malloc(w * h * ch);
  rows = malloc(h * sizeof *rows);
  if (!rgb || !rows) png_error(p, "out of memory");
  for (unsigned long y = 0; y < h; y++) rows[y] = rgb + y * w * ch;
  png_read_image(p, rows);
  png_read_end(p, info);
  int o = 1;
#ifdef PNG_eXIf_SUPPORTED
  png_bytep exif;
  png_uint_32 ne;
  if (png_get_eXIf_1(p, info, &ne, &exif)) o = tiff_orientation(exif, ne);
#endif
  png_infop i = info;
  png_destroy_read_struct(&p, &i, NULL);
  free(rows);
  if (ch == 4)   // transparency onto white, as the processors' convert_to_rgb (PIL's alpha_composite); in place, the output is never ahead of the input
    for (size_t k = 0; k < w * h; k++) {
      const unsigned a = rgb[4 * k + 3];
      for (int j = 0; j < 3; j++) {
        const unsigned t = rgb[4 * k + j] * a + 255 * (255 - a) + 128;
        rgb[3 * k + j] = (uint8_t)((t + (t >> 8)) >> 8);
      }
    }
  *out = (image){rgb, (int)w, (int)h};
  if (orient(out, o)) { free(out->rgb); FAIL("out of memory"); }
  return 0;
}

int image_decode(const uint8_t *data, size_t n, image *out, char *err, size_t errn) {
  if (n >= 8 && !png_sig_cmp(data, 0, 8)) return decode_png(data, n, out, err, errn);
  if (n >= 3 && data[0] == 0xff && data[1] == 0xd8 && data[2] == 0xff) return decode_jpeg(data, n, out, err, errn);
  FAIL("an image must be a PNG or a JPEG");
}

static int b64(int c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  return c == '+' ? 62 : c == '/' ? 63 : -1;
}

int image_decode_url(const char *url, size_t n, image *out, char *err, size_t errn) {
  const char *comma = n >= 5 && !memcmp(url, "data:", 5) ? memchr(url, ',', n) : NULL;
  if (!comma || comma - url < 7 || memcmp(comma - 7, ";base64", 7)) FAIL("image_url must be a data: URL with base64 data");
  uint8_t *d = malloc(n / 4 * 3 + 3);
  if (!d) FAIL("out of memory");
  size_t len = 0;
  unsigned acc = 0;
  int bits = 0, pad = 0;
  for (const char *p = comma + 1; p < url + n; p++) {
    if (*p == '\n' || *p == '\r' || *p == ' ') continue;
    if (*p == '=') { pad++; continue; }
    const int v = b64((unsigned char)*p);
    if (v < 0 || pad) { free(d); FAIL("image_url: bad base64"); }
    acc = acc << 6 | (unsigned)v;
    if ((bits += 6) >= 8) d[len++] = (uint8_t)(acc >> (bits -= 8));
  }
  const int rc = image_decode(d, len, out, err, errn);
  free(d);
  return rc;
}

// ---------------------------------------------------------------------------------------------------- resize
// CPython's hash of the tuple (a, b) of small non-negative ints (xxHash, Objects/tupleobject.c)
static uint64_t tuple_hash(long a, long b) {
  const uint64_t p1 = 11400714785074694791ull, p2 = 14029467366897019727ull, p5 = 2870177450012600261ull, lane[2] = {(uint64_t)a, (uint64_t)b};
  uint64_t acc = p5;
  for (int i = 0; i < 2; i++) {
    acc += lane[i] * p2;
    acc = acc << 31 | acc >> 33;
    acc *= p1;
  }
  acc += 2 ^ (p5 ^ 3527539ull);
  return acc == (uint64_t)-1 ? 1546275796 : acc;
}

// Muse-Glimmer's smart_resize (image_processing_muse_glimmer.py): the grid of cells with floor or ceil sides whose aspect is closest to the image's. Two can
// tie (a square image between sizes), and the reference takes the first as CPython iterates a set of the pairs: eight slots, filled by the tuple's hash.
static void fit_cells(int w, int h, int factor, long max_cells, long *cw, long *ch) {
  double ih = (double)h / factor, iw = (double)w / factor;
  const double ratio = iw / ih;
  if (ih * iw > (double)max_cells) {
    ih = sqrt(max_cells / ratio);
    iw = ih * ratio;
  }
  struct { long h, w; int used; } set[8] = {0};
  for (int i = 0; i < 4; i++) {
    const long a = (long)(i < 2 ? floor(ih) : ceil(ih)), b = (long)(i % 2 ? ceil(iw) : floor(iw));
    uint64_t perturb = tuple_hash(a, b), at = perturb & 7;
    while (set[at].used && (set[at].h != a || set[at].w != b)) {
      perturb >>= 5;
      at = (at * 5 + 1 + perturb) & 7;
    }
    set[at].h = a, set[at].w = b, set[at].used = 1;
  }
  double best = 0;
  *ch = 0;
  for (int i = 0; i < 8; i++) {
    const long a = set[i].h, b = set[i].w;
    if (!set[i].used || a < 1 || b < 1 || a * b > max_cells) continue;
    const double d = fabs((double)a / b - (double)h / w);
    if (!*ch || d < best) *ch = a, *cw = b, best = d;
  }
  if (!*ch) {
    *ch = (long)nearbyint(ih), *cw = (long)nearbyint(iw);
    if (*ch < 1) *ch = 1;
    if (*cw < 1) *cw = 1;
    if (*cw > max_cells) *cw = max_cells;
    if (*ch > max_cells) *ch = max_cells;
  }
}

int image_fit(int proc, int w, int h, int factor, long min_pixels, long max_pixels, int *rw, int *rh) {
  if (w < 1 || h < 1 || (w > h ? w / (double)h : h / (double)w) > 200) return -1;
  if (proc == IMAGE_GLIMMER) {
    long cw, ch;
    fit_cells(w, h, factor, max_pixels / ((long)factor * factor), &cw, &ch);
    *rw = (int)(cw * factor), *rh = (int)(ch * factor);
    return 0;
  }
  long W = (long)nearbyint(w / (double)factor) * factor, H = (long)nearbyint(h / (double)factor) * factor;   // half to even, as Python's round
  if (W < factor) W = factor;
  if (H < factor) H = factor;
  if (W * H > max_pixels) {
    const double beta = sqrt((double)h * w / max_pixels);
    W = (long)floor(w / beta / factor) * factor, H = (long)floor(h / beta / factor) * factor;
    if (W < factor) W = factor;
    if (H < factor) H = factor;
  } else if (W * H < min_pixels) {
    const double beta = sqrt(min_pixels / ((double)h * w));
    W = (long)ceil(w * beta / factor) * factor, H = (long)ceil(h * beta / factor) * factor;
  }
  *rw = (int)W, *rh = (int)H;
  return 0;
}

static double cubic(double x) {   // Keys, a = -0.5 (the antialiased bicubic)
  x = fabs(x);
  if (x < 1) return ((1.5 * x - 2.5) * x) * x + 1;
  if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
  return 0;
}

static double lanczos(double x) {   // a = 3
  x = fabs(x);
  if (x >= 3) return 0;
  if (x == 0) return 1;
  const double a = x * M_PI, b = a / 3;
  return sin(a) / a * (sin(b) / b);
}

// One axis: n lines of `in` samples each to `out`, sample i of line l at src + l * line + i * step (3 channels), in int16 fixed point
static int resample(int proc, const uint8_t *src, int in, size_t step, size_t line, uint8_t *dst, int out, size_t dstep, size_t dline, int n) {
  const double scale = (double)in / out, fs = scale > 1 ? scale : 1, support = (proc == IMAGE_GLIMMER ? 3 : 2) * fs;
  const int ks = (int)ceil(support) * 2 + 1;
  double *w = calloc((size_t)out * ks, sizeof *w);
  int *at = malloc((size_t)out * 2 * sizeof *at), *k = malloc((size_t)ks * sizeof *k);
  if (!w || !at || !k) { free(w); free(at); free(k); return -1; }
  double wmax = 0;
  for (int i = 0; i < out; i++) {
    const double center = (i + 0.5) * scale;
    int lo = (int)(center - support + 0.5), hi = (int)(center + support + 0.5);
    lo = lo < 0 ? 0 : lo;
    hi = hi > in ? in : hi;
    double *wi = w + (size_t)i * ks, sum = 0;
    for (int j = 0; j < hi - lo; j++) sum += wi[j] = (proc == IMAGE_GLIMMER ? lanczos : cubic)((j + lo - center + 0.5) / fs);
    for (int j = 0; j < hi - lo; j++) {
      wi[j] /= sum;
      if (wi[j] > wmax) wmax = wi[j];
    }
    at[2 * i] = lo, at[2 * i + 1] = hi - lo;
  }
  int bits = 0;
  while (bits < 22 && (int)(0.5 + wmax * (1 << (bits + 1))) < (1 << 15)) bits++;
  for (int i = 0; i < out; i++) {
    const int lo = at[2 * i], m = at[2 * i + 1];
    for (int j = 0; j < m; j++) {
      const double x = w[(size_t)i * ks + j] * (1 << bits);
      k[j] = (int)(x < 0 ? x - 0.5 : x + 0.5);
    }
    for (int l = 0; l < n; l++)
      for (int c = 0; c < 3; c++) {
        const uint8_t *s = src + (size_t)l * line + (size_t)lo * step + c;
        int v = 1 << (bits - 1);
        for (int j = 0; j < m; j++) v += s[(size_t)j * step] * k[j];
        v >>= bits;
        dst[(size_t)l * dline + (size_t)i * dstep + c] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
      }
  }
  free(w);
  free(at);
  free(k);
  return 0;
}

uint8_t *image_resize(int proc, const image *in, int w, int h) {
  uint8_t *mid = malloc((size_t)w * in->h * 3), *out = malloc((size_t)w * h * 3);
  const size_t a = (size_t)in->w * 3, b = (size_t)w * 3;
  int bad = !mid || !out;
  // an axis that keeps its size is copied, not filtered
  if (!bad && w == in->w) memcpy(mid, in->rgb, a * in->h);
  else if (!bad) bad = resample(proc, in->rgb, in->w, 3, a, mid, w, 3, b, in->h);
  if (!bad && h == in->h) memcpy(out, mid, b * h);
  else if (!bad) bad = resample(proc, mid, in->h, b, 3, out, h, b, 3, w);
  free(mid);
  if (bad) { free(out); return NULL; }
  return out;
}

int image_open(const char *url, size_t n, int proc, int factor, long min_pixels, long max_pixels, run_image *out, char *err, size_t errn) {
  image im;
  if (image_decode_url(url, n, &im, err, errn)) return -1;
  int w, h;
  if (image_fit(proc, im.w, im.h, factor, min_pixels, max_pixels, &w, &h)) {
    free(im.rgb);
    FAIL("an image of %d x %d pixels: an aspect ratio above 200 is not taken", im.w, im.h);
  }
  uint8_t *rgb = image_resize(proc, &im, w, h);
  free(im.rgb);
  if (!rgb) FAIL("out of memory");
  uint64_t hash = 0xcbf29ce484222325ull;   // FNV-1a
  for (size_t i = 0; i < (size_t)w * h * 3; i++) hash = (hash ^ rgb[i]) * 0x100000001b3ull;
  *out = (run_image){.gh = h / factor, .gw = w / factor, .hash = hash, .rgb = rgb};
  return 0;
}
