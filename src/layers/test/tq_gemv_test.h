// What the trellis GEMV / GEMM tests share (header-only, on top of tq_test.h): random trellis linears with sampled exact references in double, bf16 matrices that
// may be row-strided views, the SiluAndMul input's definition, the engine's prefill path of the same op, and thin wrappers of op_tq_gemm16 / op_tq_gemv that apply
// the engine's split rules (a model's fused variants: its own test header on top of this one). Everything is static inline: a test includes what it uses.
#ifndef TQ_GEMV_TEST_H
#define TQ_GEMV_TEST_H
#include "tq_test.h"

#define EPS 1e-6f
#ifndef TOL
#define TOL 0.03   // relative 2-norm error allowed between a kernel (int8 activations) and the exact product
#endif
// ---- bf16 matrices: h the host values, d the device copy, ld the row stride; off elements precede row 0 (a view into a wider matrix)
typedef struct { uint16_t *h, *d; int ld, off; } mat;
static inline mat mat_zero(int M, int ld, int off) {
  const size_t n = (size_t)M * ld + off + 64;
  return (mat){calloc(n, 2) + off, (uint16_t *)dput(NULL, n * 2) + off, ld, off};
}
static inline mat mat_new(int M, int ld, int off, float scale) {
  const size_t n = (size_t)M * ld + off + 64;
  uint16_t *h = malloc(n * 2);
  for (size_t i = 0; i < n; i++) h[i] = test_bf16(scale * test_normal());
  return (mat){h + off, (uint16_t *)dput(h, n * 2) + off, ld, off};
}
static inline mat mat_cols(mat m, int c) { m.h += c; m.d += c; m.off += c; return m; }
static inline void mat_get(mat *m, int M) { dget(m->h - m->off, m->d - m->off, ((size_t)M * m->ld + m->off + 64) * 2); }
static inline double mat_at(const mat *m, int r, long c) { return bfd(m->h[(size_t)r * m->ld + c]); }
// a bf16 vector: h host, d device
typedef struct { uint16_t *h; void *d; } vec;
static inline vec vec_new(int n, float scale, float mean) {
  uint16_t *h = malloc((size_t)n * 2 + 16);
  for (int i = 0; i < n; i++) h[i] = test_bf16(mean + scale * test_normal());
  return (vec){h, dput(h, (size_t)n * 2)};
}
static inline double rbf(double x) { return test_round_bf16(x); }
static inline double silu(double g) { return g / (1 + exp(-g)); }
// relative 2-norm error of two bf16 arrays
static inline double rel_u16(const uint16_t *a, const uint16_t *b, size_t n) {
  double e = 0, w = 0;
  for (size_t i = 0; i < n; i++) { const double d = bfd(a[i]) - bfd(b[i]); e += d * d; w += bfd(b[i]) * bfd(b[i]); }
  return sqrt(e / (w + 1e-300));
}
// relative error of the result y [M, N] (rows y->ld apart) against another [M, N] matrix
static inline double rel_mat(const mat *a, const mat *b, int M, int N) {
  double e = 0, w = 0;
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) { const double d = mat_at(a, m, n) - mat_at(b, m, n); e += d * d; w += mat_at(b, m, n) * mat_at(b, m, n); }
  return sqrt(e / (w + 1e-300));
}
#define CHECK_REL(what, rel, tol) CHECK((rel) < (tol), "%s: relative error %.4g (limit %g)", what, (double)(rel), (double)(tol))

// ---- the SiluAndMul input's formed rows [M][K] (bf16-valued doubles) from [gate | up]
static inline void form_silu(const mat *x, int M, int K, double *out) {
  for (int m = 0; m < M; m++)
    for (int c = 0; c < K; c++) out[(size_t)m * K + c] = rbf(silu(mat_at(x, m, c)) * mat_at(x, m, K + c));
}
// bit equality of the first N columns of two [M, ...] matrices; the formed rows of a plain input
static inline int mat_same(const mat *a, const mat *b, int M, int N) {
  for (int m = 0; m < M; m++)
    for (int n = 0; n < N; n++) if (a->h[(size_t)m * a->ld + n] != b->h[(size_t)m * b->ld + n]) return 0;
  return 1;
}
static inline double *plain_rows(const mat *x, int M, int K) {
  double *v = malloc((size_t)M * K * 8);
  for (int m = 0; m < M; m++)
    for (int c = 0; c < K; c++) v[(size_t)m * K + c] = mat_at(x, m, c);
  return v;
}
// ---- one trellis linear: random words, per-row scales, optional signs; sampled exact references on demand
typedef struct {
  int N, K, k, nb, L;
  unsigned ca, cb;
  int32_t *words;   // host
  float *scale, *d;   // d NULL: no signs
  void *dwords, *dscale, *dd, *wf;   // device (wf: the int8 weights in fragment order, made on first use)
  int ncols, *cols;   // the sampled output columns and their exact code values [ncols][K]
  double *vals;
} lin;
static inline lin lin_new(int N, int K, int k, int signs) {
  lin l = {.N = N, .K = K, .k = k, .nb = N / 256, .L = 16, .ca = TQ_CA, .cb = TQ_CB};
  l.words = tq_rand_words((size_t)l.nb * K * 8 * k);
  l.scale = malloc((size_t)N * 4);
  for (int n = 0; n < N; n++) l.scale[n] = (float)(0.005 + 0.01 * test_uniform());
  if (signs) {
    l.d = malloc((size_t)K * 4);
    for (int c = 0; c < K; c++) l.d[c] = test_u64() & 1 ? 1.f : -1.f;
    l.dd = dput(l.d, (size_t)K * 4);
  }
  l.dwords = dput(l.words, (size_t)l.nb * K * 8 * k * 4);
  l.dscale = dput(l.scale, (size_t)N * 4);
  return l;
}
static inline void lin_free(lin *l) {
  void *dev[] = {l->dwords, l->dscale, l->dd, l->wf};
  for (int i = 0; i < 4; i++) if (dev[i]) dev_free(dev[i]);
  free(l->words); free(l->scale); free(l->d); free(l->cols); free(l->vals);
  *l = (lin){0};
}
static inline void lin_sample(lin *l) {   // four columns of every row block: both ends and two random
  if (l->vals) return;
  l->ncols = 4 * l->nb;
  free(l->cols);
  l->cols = malloc((size_t)l->ncols * sizeof(int));
  l->vals = malloc((size_t)l->ncols * l->K * 8);
  for (int j = 0; j < l->ncols; j++) {
    const int rb = j / 4, t = j % 4 == 0 ? 0 : j % 4 == 1 ? 255 : (int)(test_u64() % 256);
    l->cols[j] = rb * 256 + t;
    for (int c = 0; c < l->K; c++) l->vals[(size_t)j * l->K + c] = tq_value(tq_state(l->words, l->K, l->k, l->L, rb, t, c), l->ca, l->cb);
  }
}
// the product of rotated rows rot [M][K] with the sampled columns' exact code values and scales, in double; ref [M][ncols]
static inline void lin_ref_rot(lin *l, const double *rot, int M, double *ref) {
  lin_sample(l);
  const int K = l->K;
  double *w = malloc((size_t)K * 8);
  for (int j = 0; j < l->ncols; j++) {
    for (int c = 0; c < K; c++) w[c] = l->vals[(size_t)j * K + c];
    const double sc = l->scale[l->cols[j]];
    for (int m = 0; m < M; m++) {
      double s = 0;
      for (int c = 0; c < K; c++) s += rot[(size_t)m * K + c] * w[c];
      ref[(size_t)m * l->ncols + j] = s * sc;
    }
  }
  free(w);
}
// the same for formed rows inp [M][K], which the kernel rotates (with the linear's signs) first
static inline void lin_ref(lin *l, const double *inp, int M, double *ref) {
  double *rot = malloc((size_t)M * l->K * 8);
  for (int m = 0; m < M; m++) tq_rotate(inp + (size_t)m * l->K, l->d, l->K, rot + (size_t)m * l->K);
  lin_ref_rot(l, rot, M, ref);
  free(rot);
}
// checks y [M, N] (bf16 rows ld apart, host copy) against ref on the sampled columns
static inline double lin_rel(const lin *l, const mat *y, int M, const double *ref) {
  double e = 0, w = 0;
  for (int m = 0; m < M; m++)
    for (int j = 0; j < l->ncols; j++) { const double d = mat_at(y, m, l->cols[j]) - ref[m * l->ncols + j]; e += d * d; w += ref[m * l->ncols + j] * ref[m * l->ncols + j]; }
  return sqrt(e / w);
}
static inline void lin_check_tol(const char *what, lin *l, mat *y, int M, const double *inp, double tol) {
  double *ref = malloc((size_t)M * 4 * l->nb * 8);
  lin_ref(l, inp, M, ref);
  mat_get(y, M);
  CHECK_REL(what, lin_rel(l, y, M, ref), tol);
  free(ref);
}
static inline void lin_check(const char *what, lin *l, mat *y, int M, const double *inp) { lin_check_tol(what, l, y, M, inp, TOL); }
// y against the product of an input that is already rotated (the int8 handoff dequantised): no quantisation noise but the output's bf16 rounding
static inline void lin_check_rot(const char *what, lin *l, mat *y, int M, const double *rot, double tol) {
  double *ref = malloc((size_t)M * 4 * l->nb * 8);
  lin_ref_rot(l, rot, M, ref);
  mat_get(y, M);
  CHECK_REL(what, lin_rel(l, y, M, ref), tol);
  // the first row block alone (a consumer may treat it apart): its 4 sampled columns, twice the tolerance for the few values
  double e = 0, w = 0;
  for (int m = 0; m < M; m++)
    for (int j = 0; j < 4; j++) { const double d = mat_at(y, m, l->cols[j]) - ref[m * l->ncols + j]; e += d * d; w += ref[m * l->ncols + j] * ref[m * l->ncols + j]; }
  CHECK_REL(what, sqrt(e / w), 2 * tol);
  free(ref);
}
static inline void *lin_wf(lin *l) {
  if (!l->wf) {
    l->wf = dput(NULL, (size_t)l->N * l->K);
    if (op_tq_dequant(l->dwords, l->wf, l->K, l->ca, l->cb, l->nb, l->k, l->L)) { printf("  FAILED: op_tq_dequant\n"); exit(TEST_FAIL); }
  }
  return l->wf;
}

// ---- the engine's prefill path of the same op: rotation + per-row int8 quantisation (op_rotq with the prologue gm: 1 attention gate, 2 SiluAndMul, 3 residual add
// + GemmaRMSNorm, 4 gated RMSNorm), the dequantised weights in fragment order, the int8 GEMM. x, z device pointers (z NULL: plain); returns y [M, N] as a mat
static inline mat prefill(lin *l, int M, const mat *x, int gm, const mat *z, int zgrp, int zgst, const vec *nw, void *rout) {
  int8_t *q = dput(NULL, (size_t)M * l->K);
  float *sc = dput(NULL, (size_t)M * 4);
  const int rc = op_rotq(x->d, x->ld, l->dd, (float)(1 / sqrt(128.0)), q, sc, M, l->K, z ? z->d : NULL, z ? z->ld : 0, zgrp, zgst, gm, nw ? nw->d : NULL, EPS, rout, NULL);
  mat y = mat_zero(M, l->N, 0);
  if (!CHECK(rc == 0, "prefill path: op_rotq returned %d", rc) || !CHECK(op_mm_i8(q, lin_wf(l), sc, l->dscale, y.d, M, l->N, l->K, l->N) == 0, "prefill path: op_mm_i8")) exit(TEST_FAIL);
  mat_get(&y, M);
  dev_free(q); dev_free(sc);
  return y;
}

// ---- op_tq_gemm16 (M = 2..16; the kernel takes M = 1 too) and op_tq_gemv (M = 1) with the engine's split rules
#define WS_N (65536 * 32)   // split-K workspace floats; one ticket per row block (zero on entry, left zero)
static inline void *tq_ws(int tickets) {
  static void *part, *cnt;
  if (!part) { part = dput(NULL, (size_t)WS_N * 4); cnt = dput(NULL, (size_t)WS_N / 256 * 4); }
  return tickets ? cnt : part;
}
static inline float *tq_ws_part(void) { return tq_ws(0); }
static inline uint32_t *tq_ws_cnt(void) { return tq_ws(1); }
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
// ne: the row blocks of the grid (with a fused kernel's extra ones)
static inline int g16_splits(const lin *l, int splits, int ne, int *mx) {
  *mx = MIN(32, WS_N / (16 * 256 * ne));
  if (!splits)   // one round of workgroups (<= 240) when that leaves >= 2 K-slices, else ~384; <= 8 slices
    splits = 240 / ne >= 2 ? MIN(MIN(8, 240 / ne), l->K / 256) : MAX(1, MIN(MIN(8, (383 + ne) / ne), l->K / 256));
  return MAX(1, MIN(splits, *mx));
}
static inline int rx_splits(const lin *l, int splits) {
  return splits ? splits : l->nb <= 32 ? (l->k >= 4 ? 4 : 6) : l->K > 8192 ? 12 : l->k >= 4 && l->nb <= 64 ? 6 : 8;
}
typedef struct {
  const void *x; int ldx;
  void *y; int ldy;
  int splits, silu;
  const void *dsg;   // overrides the linear's signs
} g16_args;
static inline int g16(const lin *l, int M, g16_args a) {
  int mx;
  const int splits = g16_splits(l, a.splits, l->nb, &mx);
  return op_tq_gemm16(a.x, a.ldx, a.dsg ? a.dsg : l->dd, M, l->dwords, l->dscale, tq_ws(0), tq_ws(1), a.y, a.ldy, l->N, l->K, l->k, splits, mx,
                      l->ca, l->cb, a.silu);
}
typedef struct {
  const void *x; void *y;
  int splits, silu;
  const void *dsg;
} rx_args;
static inline int rx(const lin *l, rx_args a) {
  return op_tq_gemv(a.x, a.dsg ? a.dsg : l->dd, l->dwords, l->dscale, tq_ws(0), tq_ws(1), a.y, l->N, l->K, l->k, rx_splits(l, a.splits), l->ca,
                    l->cb, a.silu);
}
#endif
