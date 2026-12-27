// What every C test of the engine shares (header-only; tests/run.sh runs them). A test is one program, src/<area>/test/<name>.c, that
// prints a line per check and exits TEST_OK, TEST_FAIL or TEST_SKIP (no GPU, or no folder of its model under $MODELS_DIR). Expected values
// live in the test, in a double-precision reference computed by the test, or in tests/golden/ (TEST_GOLDEN): made once by the reference
// implementation, never by the engine.
#ifndef TEST_H
#define TEST_H
#define _GNU_SOURCE
#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_OK 0
#define TEST_FAIL 1
#define TEST_SKIP 77

static int test_bad;   // a failed CHECK; main returns test_end()

// A check that keeps going (the remaining checks still report): prints the failing line, or "ok: <what>" when TEST_VERBOSE is set.
#define CHECK(c, ...) test_check_((c), __LINE__, #c, __VA_ARGS__)
static inline __attribute__((format(printf, 4, 5))) int test_check_(int ok, int line, const char *expr, const char *fmt, ...) {
  if (!ok || getenv("TEST_VERBOSE")) {
    char what[512];
    __builtin_va_list ap;
    __builtin_va_start(ap, fmt);
    vsnprintf(what, sizeof what, fmt, ap);
    __builtin_va_end(ap);
    if (ok) printf("  ok: %s\n", what);
    else printf("  FAILED line %d: %s (%s)\n", line, what, expr);
  }
  test_bad |= !ok;
  return ok;
}
// A check that stops the test: what follows cannot run without it.
#define REQUIRE(c, ...) do { if (!CHECK(c, __VA_ARGS__)) return test_end(); } while (0)
static inline int test_end(void) { return test_bad ? TEST_FAIL : TEST_OK; }
// The max of a largest-error accumulation: a NaN stays (fmax() drops it, and the check after would pass).
static inline double test_max(double a, double b) { return isnan(a) || a > b ? a : b; }
#define TEST_NO_MODEL "no model folder for this engine under $MODELS_DIR"   // the skip reason of every test that needs a model
static inline int test_skip(const char *why) { printf("  skipped: %s\n", why); return TEST_SKIP; }

// xorshift64: reproducible random data, one stream per test
static uint64_t test_rs = 88172645463325252ull;
static inline void test_seed(uint64_t s) { test_rs = s ? s : 1; }
static inline uint64_t test_u64(void) { test_rs ^= test_rs << 13; test_rs ^= test_rs >> 7; test_rs ^= test_rs << 17; return test_rs; }
static inline double test_uniform(void) { return (double)(test_u64() >> 11) / 9007199254740992.0; }   // [0, 1)
static inline float test_normal(void) { return (float)(sqrt(-2 * log(test_uniform() + 1e-300)) * cos(6.283185307179586 * test_uniform())); }

// bf16 / fp16 conversions, round to nearest even (the device's)
static inline uint16_t test_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
static inline float test_f32_of_bf16(uint16_t h) { uint32_t u = (uint32_t)h << 16; float x; memcpy(&x, &u, 4); return x; }
static inline uint16_t test_fp16(float x) { _Float16 v = (_Float16)x; uint16_t h; memcpy(&h, &v, 2); return h; }
static inline float test_f32_of_fp16(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float)v; }
// the bf16 value a correctly rounded result has: the reference of a kernel that must round exactly
static inline float test_round_bf16(double x) { return test_f32_of_bf16(test_bf16((float)x)); }

// |got - want| <= atol + rtol * |want| over n values; on failure prints the worst index
static inline int test_close(const char *what, const float *got, const double *want, size_t n, double atol, double rtol) {
  size_t worst = 0;
  double excess = -1;
  for (size_t i = 0; i < n; i++) {
    const double e = fabs((double)got[i] - want[i]) - (atol + rtol * fabs(want[i]));
    if (e > excess || isnan(got[i]) != isnan(want[i])) { excess = isnan(got[i]) != isnan(want[i]) ? INFINITY : e; worst = i; }
  }
  return CHECK(excess <= 0, "%s: %zu values within %g + %g|x| (worst [%zu]: %g, want %g)", what, n, atol, rtol, worst, n ? got[worst] : 0, n ? want[worst] : 0);
}
static inline int test_same(const char *what, const void *a, const void *b, size_t bytes) {
  size_t i = 0;
  while (i < bytes && ((const uint8_t *)a)[i] == ((const uint8_t *)b)[i]) i++;
  return CHECK(i == bytes, "%s: %zu bytes equal (first difference at byte %zu)", what, bytes, i);
}
#include "contract.h"

// The folder of this engine's model under $MODELS_DIR (the first whose parts this engine opens), or NULL. Needs red.h included first.
#ifdef RED_H
static inline const char *test_model_dir(red *r) {
  static char path[4096];
  const char *root = getenv("MODELS_DIR");
  DIR *d = root && *root ? opendir(root) : NULL;
  if (!d) return NULL;
  for (struct dirent *e; (e = readdir(d));) {
    if (e->d_name[0] == '.') continue;
    char err[256];
    snprintf(path, sizeof path, "%s/%s", root, e->d_name);
    if (!red_open(r, path, err, sizeof err)) { closedir(d); return path; }
  }
  closedir(d);
  return NULL;
}
#endif

// A file of tests/golden/ (TEST_GOLDEN is set by the Makefile), read whole and NUL-terminated; NULL when missing.
static inline char *test_golden(const char *name, size_t *n) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", TEST_GOLDEN, name);
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  fseek(f, 0, SEEK_END);
  const long sz = ftell(f);
  rewind(f);
  char *b = malloc((size_t)sz + 1);
  if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(b); return NULL; }
  fclose(f);
  b[sz] = 0;
  if (n) *n = (size_t)sz;
  return b;
}

// A .gold file of tests/golden/ (a container written by a script outside this repository): named arrays, each with its element
// size and shape. test_gold_get returns the data (8-byte aligned, valid until test_gold_close) or NULL when the key is missing; *count is the
// number of elements, shape[0..4) the dims (1 past ndim). A string array is bytes with a last axis of the longest string, NUL padded.
typedef struct { char *buf; size_t size; } test_gold;
static inline int test_gold_open(test_gold *g, const char *name) {
  g->buf = test_golden(name, &g->size);
  return g->buf && g->size >= 8 && !memcmp(g->buf, "GOLD1\0\0\0", 8);
}
static inline void test_gold_close(test_gold *g) { free(g->buf); g->buf = NULL; }
static inline const void *test_gold_get(const test_gold *g, const char *key, size_t *count, size_t shape[4], int *ndim, int *elem_size) {
  const size_t kl = strlen(key);
  for (size_t o = 8; o + 16 <= g->size;) {
    uint32_t h[4];
    memcpy(h, g->buf + o, 16);
    const size_t nl = h[0], es = h[1], nd = h[2], name_at = o + 16, dims_at = name_at + ((nl + 7) & ~(size_t)7);
    size_t n = 1;
    uint64_t d[8] = {0};
    for (size_t i = 0; i < nd && i < 8; i++) { memcpy(&d[i], g->buf + dims_at + 8 * i, 8); n *= d[i]; }
    const size_t data_at = dims_at + 8 * nd, bytes = n * es;
    if (nl == kl && !memcmp(g->buf + name_at, key, kl)) {
      if (count) *count = n;
      if (ndim) *ndim = (int)nd;
      if (elem_size) *elem_size = (int)es;
      for (size_t i = 0; shape && i < 4; i++) shape[i] = i < nd ? d[i] : 1;
      return g->buf + data_at;
    }
    o = data_at + ((bytes + 7) & ~(size_t)7);
  }
  return NULL;
}
#endif
