// What Qwen3.8's fused trellis GEMV / GEMM tests share (header-only, on top of layers/test/tq_gemv_test.h): the fused inputs' definitions (gated RMSNorm,
// attention gate, residual add + GemmaRMSNorm), the partial sums of squares, the rotated-int8 handoff, and thin wrappers of op_g16f / op_rxf with the engine's
// split rules.
#ifndef TQF_TEST_H
#define TQF_TEST_H
#include "ops.h"
#include "tq_gemv_test.h"

#define PAD_SS 2752   // bf16 columns after a padded row (N = 5120): [N / 256 fp32 partial sums | ...] in the first 64, then the next
#define QX_OFF 64     // the next addnorm's rotated input (N + N / 32 bytes) starts at this column of the padded row's tail

// ---- the fused inputs' formed rows [M][K] (bf16-valued doubles): gated RMSNorm per 128 columns, attention gate, residual add + GemmaRMSNorm
static inline void form_gnorm(const mat *x, const mat *z, const vec *nw, int M, int K, double *out) {
  for (int m = 0; m < M; m++)
    for (int b = 0; b < K; b += 128) {
      double ss = 0;
      for (int j = 0; j < 128; j++) ss += mat_at(x, m, b + j) * mat_at(x, m, b + j);
      const double r = 1 / sqrt(ss / 128 + EPS);
      for (int j = 0; j < 128; j++) out[(size_t)m * K + b + j] = rbf(rbf(bfd(nw->h[j]) * rbf(mat_at(x, m, b + j) * r)) * silu(mat_at(z, m, b + j)));   // layers/kernels/gated.h's rule
    }
}
// the gate of column c is at z[:, (c / zgrp) * zgst + c % zgrp]
static inline void form_sgate(const mat *x, const mat *z, int zgrp, int zgst, int M, int K, double *out) {
  for (int m = 0; m < M; m++)
    for (int c = 0; c < K; c++) out[(size_t)m * K + c] = rbf(mat_at(x, m, c) * rbf(1 / (1 + exp(-mat_at(z, m, (c / zgrp) * zgst + c % zgrp)))));
}
// nrm: the normed rows, rout: the new residual bf16(x + res)
static inline void form_addnorm(const mat *x, const mat *res, const vec *nw, int M, int K, double *nrm, uint16_t *rout) {
  for (int m = 0; m < M; m++) {
    double ss = 0;
    for (int c = 0; c < K; c++) {
      const float t = (float)mat_at(x, m, c) + (float)mat_at(res, m, c);
      rout[(size_t)m * K + c] = test_bf16(t);
      ss += (double)t * t;
    }
    const double r = 1 / sqrt(ss / K + EPS);
    for (int c = 0; c < K; c++) nrm[(size_t)m * K + c] = rbf((double)((float)mat_at(x, m, c) + (float)mat_at(res, m, c)) * r * (bfd(nw->h[c]) + 1));
  }
}
// sums over each 256 columns of (y + res)^2 [M][N / 256]
static inline void sumsq(const mat *y, const mat *res, int M, int N, double *out) {
  for (int m = 0; m < M; m++)
    for (int b = 0; b < N / 256; b++) {
      double s = 0;
      for (int j = 0; j < 256; j++) { const float t = (float)mat_at(y, m, b * 256 + j) + (float)mat_at(res, m, b * 256 + j); s += (double)t * t; }
      out[m * (N / 256) + b] = s;
    }
}
static inline void sumsq_dev(const char *what, const float *pss, int ldpss, const double *want, int M, int nb) {
  double e = 0, w = 0;
  for (int m = 0; m < M; m++)
    for (int b = 0; b < nb; b++) { const double d = pss[m * ldpss + b] - want[m * nb + b]; e += d * d; w += want[m * nb + b] * want[m * nb + b]; }
  CHECK_REL(what, sqrt(e / w), 1e-6);
}

// a device array of n floats
static inline float *fdev(const double *v, int n) {
  float *h = malloc((size_t)n * 4);
  for (int i = 0; i < n; i++) h[i] = (float)v[i];
  return dput(h, (size_t)n * 4);
}
static inline void pss_check(const char *what, const float *dev, int ldpss, const mat *y, const mat *res, int M, int N) {
  double *want = malloc((size_t)M * (N / 256) * 8);
  sumsq(y, res, M, N, want);
  const size_t n = ((size_t)(M > 1 ? M - 1 : 0) * ldpss + N / 256) * 4;   // up to the last partial sum: the buffer may end there
  float *got = dget(malloc(n), dev, n);
  sumsq_dev(what, got, ldpss, want, M, N / 256);
  free(want); free(got);
}
// ---- the rotated, int8-quantised handoff: rows of [n int8 | n / 128 fp32 scales]. qx_ref: the consumer's input from v [M][n] (bf16-valued): signs, 128-point
// FWHT, int8 per 128 columns with the scale max / 127, dequantised as the normalised rotation
static inline void qx_ref(const double *v, const float *d, int M, int n, double *out) {
  for (int m = 0; m < M; m++) {
    tq_rotate(v + (size_t)m * n, d, n, out + (size_t)m * n);
    for (int b = 0; b < n; b += 128) {
      double mx = 1e-20 / sqrt(128.0);
      for (int j = 0; j < 128; j++) mx = fmax(mx, fabs(out[(size_t)m * n + b + j]));
      for (int j = 0; j < 128; j++) out[(size_t)m * n + b + j] = nearbyint(out[(size_t)m * n + b + j] * (127 / mx)) * (mx / 127);
    }
  }
}
// An 8-bit matrix [rows][K] for the extra row blocks (int8 codes, a scale per 128 of a row), on the device; m's host values are what the kernels read, bf16(code * scale)
typedef struct { mat m; void *q; float *s; } q8mat;
static inline q8mat q8m_new(int rows, int K, float scale) {
  q8mat r = {mat_new(rows, K, 0, scale), NULL, NULL};
  int8_t *q = malloc((size_t)rows * K);
  float *s = malloc((size_t)rows * (K / 128) * 4);
  for (int i = 0; i < rows; i++)
    for (int g = 0; g < K / 128; g++) {
      double amax = 0;
      for (int j = 0; j < 128; j++) amax = fmax(amax, fabs(mat_at(&r.m, i, g * 128 + j)));
      const float sc = (float)(amax / 127);
      s[(size_t)i * (K / 128) + g] = sc;
      for (int j = 0; j < 128; j++) {
        const long c = (long)g * 128 + j;
        const int v = sc > 0 ? (int)lround(mat_at(&r.m, i, c) / sc) : 0;
        q[(size_t)i * K + c] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
        r.m.h[(size_t)i * K + c] = test_bf16((float)(q[(size_t)i * K + c] * sc));
      }
    }
  r.q = dput(q, (size_t)rows * K);
  r.s = dput(s, (size_t)rows * (K / 128) * 4);
  free(q); free(s);
  return r;
}
static inline void qx_deq(const uint8_t *q, int ldq, int M, int n, double *out) {
  for (int m = 0; m < M; m++)
    for (int c = 0; c < n; c++) {
      float s;
      memcpy(&s, q + (size_t)m * ldq + n + 4 * (c / 128), 4);
      out[(size_t)m * n + c] = (int8_t)q[(size_t)m * ldq + c] * (double)s;
    }
}
static inline void qx_check(const char *what, const uint8_t *q, int ldq, const double *want, int M, int n, double tol) {
  double *got = malloc((size_t)M * n * 8), e = 0, w = 0;
  qx_deq(q, ldq, M, n, got);
  for (size_t i = 0; i < (size_t)M * n; i++) { e += (got[i] - want[i]) * (got[i] - want[i]); w += want[i] * want[i]; }
  CHECK_REL(what, sqrt(e / w), tol);
  free(got);
}

// ---- op_g16f (M = 2..16) and op_rxf (M = 1); gated: 0 plain, 1 SiluAndMul, 2 gated RMSNorm, 3 attention gate, 4 residual add + RMSNorm
typedef struct {
  const void *x; int ldx;
  void *y; int ldy;
  int splits, gated;
  const void *z; int ldz;
  const void *nw; int zgrp, zgst;
  void *rout; const void *bw; const float *bs; int nba; void *bay;
  const void *pres; int ldres;
  void *pss; int ldpss;
  const void *pssin; int ldpssin, npss;
  void *qo; int ldqo; const void *nwo, *dsgo, *qi; int ldqi; int qpair;
  const void *dsg;   // overrides the linear's signs
} g16f_args;
static inline int g16f(const lin *l, int M, g16f_args a) {
  int mx;
  const int splits = g16_splits(l, a.splits, l->nb + (a.gated == 4 && a.bw ? (a.nba + 31) / 32 : 0), &mx);
  return op_g16f(a.x, a.ldx, a.dsg ? a.dsg : l->dd, M, l->dwords, l->dscale, tq_ws(0), tq_ws(1), a.y, a.ldy, l->N, l->K, l->k, splits, mx, l->ca, l->cb,
                 a.gated, a.z, a.ldz, a.nw, EPS, a.zgrp, a.zgst, a.rout, a.bw, a.bs, a.nba, a.bay, a.pres, a.ldres, a.pss, a.ldpss, a.pssin, a.ldpssin, a.npss, a.qo, a.ldqo, a.nwo,
                 a.dsgo, a.qi, a.ldqi, a.qpair);
}
typedef struct {
  const void *x; void *y;
  int splits, gated;
  const void *z, *nw; int zgrp, zgst;
  void *rout; const void *bw; const float *bs; int nba; void *bay;
  const void *pres; void *pss; const void *pssin; int npss;
  const rx_conv *cv;
  const void *dsg;
} rxf_args;
static inline int rxf(const lin *l, rxf_args a) {
  return op_rxf(a.x, a.dsg ? a.dsg : l->dd, l->dwords, l->dscale, tq_ws(0), tq_ws(1), a.y, l->N, l->K, l->k, rx_splits(l, a.splits), l->ca, l->cb, a.gated,
                a.z, a.nw, EPS, a.zgrp, a.zgst, a.rout, a.bw, a.bs, a.nba, a.bay, a.pres, a.pss, a.pssin, a.npss, a.cv);
}
#endif
