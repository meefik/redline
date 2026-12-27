// What the Qwen4 tests that load the model share (header-only; the tests link the engine of the qwen4-35b-a3b build): the model folder, its weights and tokenizer, prompts
// made from text embedded here (so that no test needs a corpus file), and a few helpers on the run's logits.
#ifndef QWE4_TEST_H
#define QWE4_TEST_H
#define _GNU_SOURCE   // before any system header (test.h defines it too, after red.h)
#include "model_open_test.h"
#include "model.h"
#include "sample.h"

#include "stream_test.h"

// The ids of a text (plain text: no control tokens), malloc'ed; *n their count.
static inline int32_t *text_ids(const tok *t, const char *text, int *n) {
  ids a = {0};
  tok_encode_text(t, text, strlen(text), &a);
  *n = (int)a.n;
  int32_t *v = malloc(a.n * 4 + 16);
  memcpy(v, a.v, a.n * 4);
  ids_free(&a);
  return v;
}

static inline float max_diff(const float *a, const float *b) {
  float m = 0;
  for (int i = 0; i < MODEL_VOCAB; i++) m = (float)test_max(m, fabsf(a[i] - b[i]));
  return m;
}
#endif

// ---- the kernel tests (the ops of ops.h on random data): needs dev_init() first
#include "dev_test.h"
#include "ops.h"

// An op that must succeed: its return code when it does not (the launch is not the property under test).
#define MUST0(call) do { const int rc_ = (call); if (rc_) { printf("  FAILED line %d: %s returned %d\n", __LINE__, #call, rc_); exit(TEST_FAIL); } } while (0)

// n bytes of device memory in a new host buffer
static inline void *to_host(const void *d, size_t bytes) { return dget(malloc(bytes), d, bytes); }

static inline double sigmoid_d(double x) { return 1 / (1 + exp(-x)); }
static inline double silu_d(double x) { return x * sigmoid_d(x); }

// y [M][N] bf16 on the device = x [M][K] W [N][K]^T through op_lin (the dense projections the layers' ops take their inputs from)
static inline uint16_t *qlin(const uint16_t *x, const uint16_t *w, int M, int N, int K) {
  uint16_t *y = dput(NULL, (size_t)M * N * 2);
  const LinArgs a = {x, w, y, K, K, N, M, N, K, 1, NULL};
  MUST0(op_lin(&a));
  return y;
}

// ---- Qwen4's hyper-connection in double (hc_check, head_check): the module's math with every intermediate rounded to bf16 where the module's tensor is
static inline double rbd(double x) { return test_round_bf16(x); }
static inline double dot_fd(const float *a, const float *b, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
  return s;
}

// Random weights of one hyper-connection site: host floats for hc_ref_row (the dequantised bf16(q * s) the module would hold), the norm weight, and the device
// copies as op_hc_pre takes them (int8 codes with fp32 scales per 128 of a row). inj is NULL for the final mixer.
typedef struct {
  float *down, *up, *inj;           // [R][HH], [HH][R], [4][HH]
  uint16_t *nw;                     // host bf16 [HH]: the norm scales by 1 + nw
  void *d_down, *d_up, *d_inj;
  uint16_t *d_nw;
  float *s_down, *s_up, *s_inj;     // device scales
} hc_site;

static inline void hc_matrix(size_t rows, size_t cols, float *host, void **dev, float **dev_s) {
  const size_t n = rows * cols;
  int8_t *q = malloc(n);
  float *s = malloc(n / 128 * 4);
  for (size_t i = 0; i < n / 128; i++) s[i] = 0.02f / 30 * (0.75f + 0.5f * (float)test_uniform());
  for (size_t i = 0; i < n; i++) {
    q[i] = (int8_t)fmin(fmax(rint(30 * test_normal()), -127), 127);
    host[i] = (float)rbd((double)q[i] * s[i / 128]);
  }
  *dev = dput(q, n);
  *dev_s = dput(s, n / 128 * 4);
  free(q); free(s);
}
static inline hc_site hc_random(int combine, float nw_scale) {
  hc_site h = {0};
  h.down = malloc((size_t)MODEL_HC_RANK * MODEL_STREAM * 4);
  h.up = malloc((size_t)MODEL_STREAM * MODEL_HC_RANK * 4);
  hc_matrix(MODEL_HC_RANK, MODEL_STREAM, h.down, &h.d_down, &h.s_down);
  hc_matrix(MODEL_STREAM, MODEL_HC_RANK, h.up, &h.d_up, &h.s_up);
  if (combine) {
    h.inj = malloc((size_t)MODEL_HC * MODEL_STREAM * 4);
    hc_matrix(MODEL_HC, MODEL_STREAM, h.inj, &h.d_inj, &h.s_inj);
  }
  h.nw = rand_bf16(MODEL_STREAM, nw_scale);
  h.d_nw = dput(h.nw, MODEL_STREAM * 2);
  return h;
}

// One row x [4][2048] bf16 through the module: n = RMSNorm per stream (weight 1 + nw), s = silu(down n / 4), mixed = mean over the streams of sigmoid(up s) n,
// inj = 2 sigmoid(inject n / 4) (NULL: not wanted). q8_in: the inputs of down and inject rounded as the 8-bit dense path rounds them (past 16 rows): codes rint(n 127 / amax)
// of each 128, times amax / 127.
static inline void hc_ref_row(const uint16_t *x, const hc_site *w, int q8_in, double *mixed, double *inj) {
  enum { H = MODEL_HIDDEN, HH = MODEL_STREAM, R = MODEL_HC_RANK };
  float n[HH], nin[HH], s[R];
  for (int g = 0; g < MODEL_HC; g++) {
    double ss = 0;
    for (int i = 0; i < H; i++) ss += bfd(x[g * H + i]) * bfd(x[g * H + i]);
    const double inv = 1 / sqrt(ss / H + MODEL_EPS);
    for (int i = 0; i < H; i++) n[g * H + i] = (float)rbd(bfd(x[g * H + i]) * inv * (1 + bfd(w->nw[g * H + i])));
  }
  for (int c = 0; c < HH / 128; c++) {
    float am = 0;
    for (int j = 0; j < 128; j++) am = fmaxf(am, fabsf(n[128 * c + j]));
    const float inv = am > 0 ? 127.0f / am : 0;
    for (int j = 0; j < 128; j++)
      nin[128 * c + j] = q8_in ? (float)rbd(fminf(fmaxf(rintf(n[128 * c + j] * inv), -127.0f), 127.0f) * (am / 127.0f)) : n[128 * c + j];
  }
  for (int r = 0; r < R; r++) s[r] = (float)rbd(silu_d(rbd(rbd(dot_fd(nin, w->down + (size_t)r * HH, HH)) / MODEL_HC)));
  for (int f = 0; f < H; f++) {
    double sum = 0;
    for (int g = 0; g < MODEL_HC; g++) sum += rbd(rbd(sigmoid_d(rbd(dot_fd(s, w->up + ((size_t)g * H + f) * R, R)))) * n[g * H + f]);
    mixed[f] = rbd(sum / MODEL_HC);
  }
  for (int g = 0; inj && g < MODEL_HC; g++) inj[g] = rbd(2 * rbd(sigmoid_d(rbd(rbd(dot_fd(nin, w->inj + (size_t)g * HH, HH)) / MODEL_HC))));
}

// out [M][N] (double) = x [M][K] W [N][K]^T of bf16 arrays: the reference of a projection, summed in double
static inline double *ref_gemm(const uint16_t *x, const uint16_t *w, int M, int N, int K) {
  float *xf = malloc((size_t)M * K * 4), *wf = malloc((size_t)N * K * 4);
  for (size_t i = 0; i < (size_t)M * K; i++) xf[i] = test_f32_of_bf16(x[i]);
  for (size_t i = 0; i < (size_t)N * K; i++) wf[i] = test_f32_of_bf16(w[i]);
  double *y = malloc((size_t)M * N * 8);
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) {
      double s = 0;
      for (int k = 0; k < K; k++) s += (double)xf[(size_t)m * K + k] * (double)wf[(size_t)n * K + k];
      y[(size_t)m * N + n] = s;
    }
  free(xf); free(wf);
  return y;
}

// ---- Qwen4's attention in double (attn_check, idx_check)
// One query row (fp8 q [16 heads][256]) over the keys at positions pos[0 .. n) of k and v [2 KV heads][X][256] (floats of the fp8 cache), 8 query heads to a KV head: o [16][256]
// = softmax(q k / 16) v per head.
static inline void attn_ref_row(const uint8_t *q8, const float *k, const float *v, int X, const int *pos, int n, double *o) {
  double *s = malloc((size_t)(n ? n : 1) * 8);
  for (int h = 0; h < MODEL_Q_HEADS; h++) {
    const int j = h / (MODEL_Q_HEADS / MODEL_KV_HEADS);
    double q[MODEL_HEAD_DIM], mx = -INFINITY, sum = 0;
    for (int d = 0; d < MODEL_HEAD_DIM; d++) q[d] = fp8_dec(q8[h * MODEL_HEAD_DIM + d]);
    for (int t = 0; t < n; t++) {
      const float *kr = k + ((size_t)j * (size_t)X + (size_t)pos[t]) * MODEL_HEAD_DIM;
      double a = 0;
      for (int d = 0; d < MODEL_HEAD_DIM; d++) a += q[d] * kr[d];
      s[t] = a / 16;   // head size ** -0.5
      mx = fmax(mx, s[t]);
    }
    for (int t = 0; t < n; t++) { s[t] = exp(s[t] - mx); sum += s[t]; }
    for (int d = 0; d < MODEL_HEAD_DIM; d++) o[h * MODEL_HEAD_DIM + d] = 0;
    for (int t = 0; t < n; t++) {
      const float *vr = v + ((size_t)j * (size_t)X + (size_t)pos[t]) * MODEL_HEAD_DIM;
      for (int d = 0; d < MODEL_HEAD_DIM; d++) o[h * MODEL_HEAD_DIM + d] += s[t] * vr[d] / sum;
    }
  }
  free(s);
}
