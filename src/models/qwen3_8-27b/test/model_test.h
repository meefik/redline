// What the C tests of Qwen3.8-27B that run the real model share (header-only): opening the model folder under $MODELS_DIR, a run on it, token streams
// made with the model's own tokenizer from text embedded here, and the small helpers of the decode checks. Include red.h before this file.
#ifndef QWE38_TEST_H
#define QWE38_TEST_H
#include "model_open_test.h"
#include "model.h"
#include "run_test.h"

static inline int q38_argmax(const float *l) {   // the lowest id of the largest logit among the real tokens
  int b = 0;
  for (int i = 1; i < MODEL_TOK_COUNT; i++)
    if (l[i] > l[b]) b = i;
  return b;
}
static inline uint64_t q38_fnv(uint64_t h, const void *p, size_t n) {
  const unsigned char *b = p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
#define Q38_FNV0 14695981039346656037ull

// KL(softmax p || softmax q) over the real vocabulary, in nats
static inline double q38_kl(const float *p, const float *q) {
  double mp = -1e30, mq = -1e30, sp = 0, sq = 0, k = 0;
  for (int i = 0; i < MODEL_TOK_COUNT; i++) { if (p[i] > mp) mp = p[i]; if (q[i] > mq) mq = q[i]; }
  for (int i = 0; i < MODEL_TOK_COUNT; i++) { sp += exp(p[i] - mp); sq += exp(q[i] - mq); }
  for (int i = 0; i < MODEL_TOK_COUNT; i++) {
    const double lp = p[i] - mp - log(sp), lq = q[i] - mq - log(sq);
    k += exp(lp) * (lp - lq);
  }
  return k;
}

// Relative L2 distance of two residual streams of `n` values.
static inline double q38_rel(const float *a, const float *b, int n) {
  double d = 0, s = 0;
  for (int i = 0; i < n; i++) { d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); s += (double)a[i] * a[i]; }
  return sqrt(d / s);
}

// The KV pool of a test that runs one session on at most 6,000 tokens: eight pages, not the model's whole context (13 GB of VRAM).
#define Q38_TEST_KV 8192

// GDN state sizes as the run_state_read / run_ckpt_read hooks give them (fp16 recurrent state and conv window of the 48 recurrent layers)
#define Q38_SSM (48 * 786432)
#define Q38_CONV (48 * 30720)
#endif
