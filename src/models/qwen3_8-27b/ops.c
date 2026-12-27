#include "ops.h"

#include "dev.h"

int op_argmax_advance(const uint16_t *y, const int *ids, int V, int nvocab, int *s, const SampParams *sp) {
  DEV_KERNEL(f, "misc", "argmax_advance", -3);
  struct { const uint16_t *y; const int *ids; int V, nvocab; int *s; const SampParams *sp; } a = {y, ids, V, nvocab, s, sp};
  return dev_launch(f, 64, 1, 1, 1024, 1, 1, 0, &a, sizeof a) ? -3 : 0;   // AM_BLOCKS (misc.hip)
}

// ---- the fused trellis GEMV / GEMM (kernels/tqf.hip): the argument structs mirror the kernels' (RxF, G16F), field for field
typedef struct {
  tq_rx t;
  const void *zg, *nw;
  float eps;
  int zgrp, zgst;
  void *rout;
  const void *bq;
  const float *bs;
  int nbx, nba;
  void *bay;
  const void *pres;
  void *pss;
  const void *pssin;
  int npss;
  uint16_t *cst;
  const uint16_t *cw;
  uint16_t *cout;
  int cnb;
} RXFArgs;

typedef struct {
  tq_g16 t;
  const void *z; int ldz; const void *nw; float eps; int zgrp, zgst;
  void *rout; const void *bq; const float *bs; int nbx, nba; void *bay;
  const void *pres; int ldres; void *pss; int ldpss; const void *pssin; int ldpssin, npss;
  void *qo; int ldqo; const void *nwo; const void *dsgo; int qpair; const void *qi; int ldqi;
} G16FArgs;

#define AL(p, m) ((uintptr_t)(p) % (m) == 0)

int op_rxf(const void *x, const void *dsg, const void *words, const void *scale, void *acc, void *cnt, void *y, int N, int K, int kb,
           int splits, unsigned ca, unsigned cb, int gated, const void *z, const void *nw, float eps, int zgrp, int zgst,
           void *rout, const void *bq, const float *bs, int nba, void *bay, const void *pres, void *pss, const void *pssin, int npss, const rx_conv *cv) {
  if (gated <= 1 && !pss && !cv) return op_tq_gemv(x, dsg, words, scale, acc, cnt, y, N, K, kb, splits, ca, cb, gated);
  const int cpb = tq_rx_split(K, kb, &splits);
  if (cpb < 0) return cpb;
  const int nbx = (gated == 4 && bq != NULL) ? (nba + 31) / 32 : 0;
  if (!AL(x, 8) || !AL(dsg, 16)) return -3;
  if (gated == 2 && (!AL(z, 8) || !AL(nw, 8))) return -3;
  if (gated == 3 && (!AL(z, 8) || zgrp % 4 || zgst % 4 || zgrp <= 0)) return -3;
  if (gated == 4 && (!AL(z, 8) || !AL(nw, 8) || !AL(rout, 8) || rout == NULL || K > 6144 || (nbx && (!AL(bq, 8) || !bs || bay == NULL)))) return -3;
  if (cv && (gated != 4 || pss || cv->rows <= 0 || cv->rows % 256 || cv->rows > N || !cv->state || !cv->w || !cv->out)) return -3;
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tqf", "rxf", kb, gated + 1, cache);
  if (!f) return -3;
  RXFArgs a = {{x, dsg, words, acc, cnt, scale, y, K, cpb, ca, cb}, z, nw, eps, zgrp, zgst, rout, bq, bs, nbx, nba, bay, pres, pss,
               pssin, npss, cv ? cv->state : NULL, cv ? cv->w : NULL, cv ? cv->out : NULL, cv ? cv->rows / 256 : 0};
  return dev_launch(f, (unsigned)(N / 256 + nbx), (unsigned)splits, 1, 256, 1, 1, (unsigned)cpb * 4, &a, sizeof a) ? -3 : 0;
}

int op_g16f(const void *x, int ldx, const void *dsg, int M, const void *words, const void *scale, void *part, void *cnt, void *y, int ldy,
            int N, int K, int kb, int splits, int max_splits, unsigned ca, unsigned cb, int gated, const void *z, int ldz,
            const void *nw, float eps, int zgrp, int zgst, void *rout, const void *bq, const float *bs, int nba, void *bay, const void *pres, int ldres,
            void *pss, int ldpss, const void *pssin, int ldpssin, int npss, void *qo, int ldqo, const void *nwo, const void *dsgo,
            const void *qi, int ldqi, int qpair) {
  if (gated <= 1 && !pss && !qo && !qi)
    return op_tq_gemm16(x, ldx, dsg, M, words, scale, part, cnt, y, ldy, N, K, kb, splits, max_splits, ca, cb, gated);
  const int cpb = tq_g16_split(M, N, K, kb, &splits, max_splits);
  if (cpb < 0) return cpb;
  const int nbx = (gated == 4 && bq != NULL) ? (nba + 31) / 32 : 0;
  if (!AL(x, 8) || ldx % 4 || !AL(dsg, 16)) return -3;
  if ((gated == 2 || gated == 4) && (!AL(z, 8) || ldz % 4 || !AL(nw, 8))) return -3;
  if (gated == 3 && (!AL(z, 8) || ldz % 4 || zgrp % 4 || zgst % 4 || zgrp <= 0)) return -3;
  if (gated == 4 && (rout == NULL || !AL(rout, 8) || (nbx && (!AL(bq, 8) || !bs || bay == NULL)))) return -3;
  // qo: rows of [N int8 | N / 128 fp32 scales] (needs pres / pss: the consumer's t = y + res); qi: the same for K
  // (qpair: y = [gate | up], qo the SiluAndMul consumer's input over N / 2 columns; ldy even for the paired reads)
  if (qo && !qpair && (pss == NULL || gated == 4 || !AL(qo, 16) || ldqo % 16 || ldqo < N + N / 32 || !AL(nwo, 2) || !AL(dsgo, 16)))
    return -3;
  if (qo && qpair && (N != 512 * qpair || !AL(qo, 16) || ldqo % 16 || ldqo < N / 2 + N / 64 || !AL(dsgo, 16) || ldy % 2 || !AL(y, 4)))
    return -3;
  if (qi && ((gated == 4 && pssin == NULL) || !AL(qi, 16) || ldqi % 16 || ldqi < K + K / 32)) return -3;
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tqf", "g16f", kb, gated + 1, cache);
  if (!f) return -3;
  G16FArgs a = {{x, ldx, dsg, M, words, part, cnt, scale, y, ldy, K, cpb, ca, cb}, z, ldz, nw, eps, zgrp, zgst, rout, bq, bs, nbx, nba,
                bay, pres, ldres, pss, ldpss, pssin, ldpssin, npss, qo, ldqo, nwo, dsgo, qpair, qi, ldqi};
  return dev_launch(f, (unsigned)(N / 256 + nbx), (unsigned)splits, 1, 256, 1, 1, 0, &a, sizeof a) ? -100 : splits;
}
