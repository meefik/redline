// What the C tests of Muse-Glimmer-1.5-30B share (header-only, on top of dev_test.h): the real model opened from $MODELS_DIR with its tokenizer, a run on it,
// token streams made with the model's own tokenizer, and the float64 helpers of the kernel references. Include red.h before this file.
#ifndef GLIMMER_TEST_H
#define GLIMMER_TEST_H
#include "model_open_test.h"
#include "model.h"

// The tokenizer's ids of `text` (ordinary text: control tokens in it stay text).
static inline ids gl_encode(const test_model *m, const char *text) {
  ids out = {0};
  if (tok_encode_text(m->tk, text, strlen(text), &out)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
  return out;
}

static inline int gl_argmax(const float *l) {   // the lowest id of the largest logit
  int b = 0;
  for (int i = 1; i < MODEL_VOCAB; i++)
    if (l[i] > l[b]) b = i;
  return b;
}

// ---- the kernel tests' references: float64, rounding to bf16 where the model's tensors do
#define BF_REL (0x1p-8 * 1.02)   // half a bf16 ulp is at most 2^-8 of the value (a correctly rounded bf16 result is that close to the exact one)
#define F32_REL 0x1p-20
static inline double rb(double x) { return test_round_bf16(x); }
static inline double *dbl(const uint16_t *h, size_t n) {
  double *d = malloc(n * 8);
  for (size_t i = 0; i < n; i++) d[i] = bfd(h[i]);
  return d;
}
static inline float *rand_f32(size_t n, float scale) {
  float *v = malloc(n * 4);
  for (size_t i = 0; i < n; i++) v[i] = scale * test_normal();
  return v;
}
// the n results on the device (bf16, or f32) against `want`: |got - want| <= atol + rtol |want|
static inline void check_dev(const char *what, const void *dev, int f32, size_t n, const double *want, double atol, double rtol) {
  float *got = malloc(n * 4);
  if (f32) dget(got, dev, n * 4);
  else {
    uint16_t *h = dget(malloc(n * 2), dev, n * 2);
    for (size_t i = 0; i < n; i++) got[i] = (float)bfd(h[i]);
    free(h);
  }
  test_close(what, got, want, n, atol, rtol);
  free(got);
}
#endif
