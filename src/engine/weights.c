#define _POSIX_C_SOURCE 200809L   // pread
#include "weights.h"

#include <pthread.h>
#include <stdarg.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "dev.h"

#define CHUNK ((size_t)64 << 20)
#define READ_THREADS 16

static int make_signs(weights *w, int K, char *err, size_t errn);

typedef struct { int fd; char *dst; size_t n, off; int rc; } slice;

static void *read_slice(void *a) {
  slice *s = a;
  for (size_t d = 0; d < s->n;) {
    const ssize_t got = pread(s->fd, s->dst + d, s->n - d, (off_t)(s->off + d));
    if (got <= 0) { s->rc = -1; break; }
    d += (size_t)got;
  }
  return NULL;
}

// Reads [off, off + n) of the file into dst on parallel slices: one reader tops out at 3 GB/s warm and 1.7 cold (a page-faulting memcpy
// from the mapping at 1.1), while 16 get 14 and 5.2 (the disk's queue depth), and the PCIe link takes more than any of them.
static int read_par(int fd, size_t off, char *dst, size_t n) {
  pthread_t t[READ_THREADS];
  slice s[READ_THREADS];
  int started[READ_THREADS] = {0};
  const size_t per = ((n + READ_THREADS - 1) / READ_THREADS + 4095) & ~(size_t)4095;   // READ_THREADS slices cover n
  for (int k = 0; k < READ_THREADS; k++) {
    const size_t o = (size_t)k * per < n ? (size_t)k * per : n;
    s[k] = (slice){fd, dst + o, n - o < per ? n - o : per, off + o, 0};
    if (k > 0 && !(started[k] = !pthread_create(&t[k], NULL, read_slice, &s[k]))) read_slice(&s[k]);
  }
  read_slice(&s[0]);
  int rc = 0;
  for (int k = 0; k < READ_THREADS; k++) {
    if (started[k]) pthread_join(t[k], NULL);
    rc |= s[k].rc;
  }
  return rc;
}

int weights_load(weights *w, const red *r, char *err, size_t errn) {
  memset(w, 0, sizeof *w);
  w->r = r;
  size_t span[RED_MAXPART] = {0};
  for (int k = 0; k < r->np; k++) {
    size_t lo = (size_t)-1, hi = 0;
    for (uint32_t i = 0; i < r->part[k].n; i++) {
      const red_ent *e = &r->part[k].ent[i];
      if (!strncmp(e->name, "tok.", 4) || (e->flags & RED_HOST)) continue;
      if (e->off < lo) lo = e->off;
      if (e->off + e->nbytes > hi) hi = e->off + e->nbytes;
    }
    // the host-only and the tokenizer tensors are the last in a part, so [lo, hi) is contiguous apart from alignment gaps
    w->first[k] = lo < hi ? lo : 0;
    span[k] = lo < hi ? hi - lo : 0;
    w->at[k] = w->bytes;
    w->bytes += (span[k] + 4095) & ~(size_t)4095;   // the next part's tensors stay 4 KiB aligned
  }
  if (!w->bytes) {
    snprintf(err, errn, "no tensors in the weights file");
    return -1;
  }
  w->base = dev_alloc(w->bytes);
  if (!w->base) {
    snprintf(err, errn, "%s (weights: %zu bytes)", dev_error(), w->bytes);
    return -1;
  }
  // hipMemcpy straight from the mapping reads a cold file at ~0.5 GB/s: read into two pinned buffers instead, the upload of one
  // overlapping the read of the next.
  char *stage = dev_host_alloc(2 * CHUNK);
  if (!stage) {
    snprintf(err, errn, "cannot pin %zu bytes of host memory for the weights upload", 2 * CHUNK);
    return -1;
  }
  int rc = 0, unread = 0;   // unread: the file, not the device, failed
  size_t i = 0;
  for (int k = 0; k < r->np; k++)
    for (size_t o = 0; !rc && o < span[k]; o += CHUNK, i++) {
      const size_t n = span[k] - o < CHUNK ? span[k] - o : CHUNK;
      char *b = stage + (i & 1) * CHUNK;   // its last upload (chunk i - 2) finished at the previous dev_sync
      rc = (unread = read_par(r->part[k].fd, w->first[k] + o, b, n)) || dev_sync() || dev_upload_async((char *)w->base + w->at[k] + o, b, n);
    }
  if (!rc) rc = dev_sync();
  dev_host_free(stage);
  if (rc) {
    snprintf(err, errn, "%s", unread ? "cannot read the weights file (a disk error, or the file was cut short)" : dev_error());
    return -1;
  }
  for (int k = 0; k < r->np; k++)   // the signs of the signed matrices' widths
    for (uint32_t j = 0; j < r->part[k].n; j++) {
      const red_ent *e = &r->part[k].ent[j];
      if ((e->flags & RED_SIGNED) && make_signs(w, (int)e->shape[1], err, errn)) return -1;
    }
  return 0;
}

void weights_free(weights *w) {
  for (int i = 0; i < 4; i++) dev_free(w->signs[i]);
  dev_free(w->base);
  memset(w, 0, sizeof *w);
}

const void *weights_ptr(const weights *w, const red_ent *e) {
  const int k = red_part_of(w->r, e);
  return (const char *)w->base + w->at[k] + (e->off - w->first[k]);
}

const void *weights_named(const weights *w, const char *name, const red_ent **ent) {
  const red_ent *e = red_find(w->r, name);
  if (ent) *ent = e;
  return e ? weights_ptr(w, e) : NULL;
}

const void *weights_get(const weights *w, char *err, size_t errn, int dtype, long n0, long numel, const char *fmt, ...) {
  char name[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(name, sizeof name, fmt, ap);
  va_end(ap);
  const red_ent *e;
  const void *p = weights_named(w, name, &e);
  if (!p || (dtype >= 0 && (int)e->dtype != dtype) || (n0 && (long)e->shape[0] != n0) || (numel >= 0 && (long)red_numel(e) != numel)) {
    snprintf(err, errn, "weights: tensor %s is %s", name, p ? "not of the expected type or shape" : "missing");
    return NULL;
  }
  return p;
}

static void mt_signs(float *d, int K, uint32_t seed) {
  uint32_t mt[624];
  mt[0] = seed;
  for (int i = 1; i < 624; i++) mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
  int idx = 624;
  for (int i = 0; i < K; i++) {
    if (idx >= 624) {
      for (int j = 0; j < 624; j++) {
        uint32_t y = (mt[j] & 0x80000000u) | (mt[(j + 1) % 624] & 0x7fffffffu);
        mt[j] = mt[(j + 397) % 624] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
      }
      idx = 0;
    }
    uint32_t y = mt[idx++];
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    d[i] = (y & 1u) ? 1.f : -1.f;
  }
}

static int make_signs(weights *w, int K, char *err, size_t errn) {
  int i = 0;
  while (i < 4 && w->signs[i] && w->signs_k[i] != K) i++;
  if (i < 4 && w->signs[i]) return 0;
  if (i == 4) { snprintf(err, errn, "weights: signed matrices of more than 4 widths"); return -1; }
  float *h = malloc((size_t)K * sizeof *h);
  if (!h) { snprintf(err, errn, "weights: out of memory"); return -1; }
  mt_signs(h, K, (uint32_t)w->r->seed * 1000003u + (uint32_t)K);
  w->signs[i] = dev_alloc((size_t)K * sizeof *h);
  const int bad = !w->signs[i] || dev_upload(w->signs[i], h, (size_t)K * sizeof *h);
  free(h);
  if (bad) { snprintf(err, errn, "weights: signs: %s", dev_error()); dev_free(w->signs[i]); w->signs[i] = NULL; return -1; }
  w->signs_k[i] = K;
  return 0;
}

const float *weights_signs(const weights *w, int K) {
  for (int i = 0; i < 4; i++)
    if (w->signs[i] && w->signs_k[i] == K) return w->signs[i];
  return NULL;
}

int weights_tq(const weights *w, char *err, size_t errn, tqw *t, long N, long K, const char *fmt, ...) {
  char stem[128], name[160];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(stem, sizeof stem, fmt, ap);
  va_end(ap);
  snprintf(name, sizeof name, "%s.tq_words", stem);
  const red_ent *e;
  const int32_t *words = weights_named(w, name, &e);
  if (!words || e->dtype != RED_I32 || (long)e->shape[0] * 256 != N || (long)e->shape[1] != K || e->shape[2] % 8 || e->shape[2] / 8 < 3 || e->shape[2] / 8 > 6) {
    snprintf(err, errn, "weights: %s is %s, not a %ld x %ld trellis of 3-6 bits", name, words ? "different" : "missing", N, K);
    return -1;
  }
  snprintf(name, sizeof name, "%s.tq_scale", stem);
  const float *scale = weights_get(w, err, errn, RED_F32, N, N, "%s", name);
  if (!scale) return -1;
  const float *dsg = NULL;
  if ((e->flags & RED_SIGNED) && !(dsg = weights_signs(w, (int)K))) return -1;
  *t = (tqw){words, scale, (int)N, (int)K, (int)(e->shape[2] / 8), dsg};
  return 0;
}

int weights_q8(const weights *w, char *err, size_t errn, wt *t, long N, long K, const char *fmt, ...) {
  char stem[128];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(stem, sizeof stem, fmt, ap);
  va_end(ap);
  t->w = weights_get(w, err, errn, RED_U8, N, N * K, "%s.q8", stem);
  t->s = t->w ? weights_get(w, err, errn, RED_F32, N, N * (K / 128), "%s.q8s", stem) : NULL;
  if (!t->s) t->w = NULL;
  return t->w ? 0 : -1;
}
