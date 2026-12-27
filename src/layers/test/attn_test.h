// What the paged fp8 attention tests share (on top of dev_test.h): a double-precision reference of one (query row, head) over a paged fp8 K / V cache, and
// the choice of the rows the reference is computed for (a whole 4k x 16k attention is minutes of double arithmetic, so a big case checks an evenly spread
// sample of its (row, head) pairs; every row's output is still checked to have been written).
#ifndef ATTN_TEST_H
#define ATTN_TEST_H
#include <math.h>

#include "dev_test.h"

// The cache as the kernels address it: K at kv + blk * skb + pos * skn + kvh * skh, V D bytes after K (the served cache keeps both in one 2D row);
// bt[seq * sbt + page] is a physical block. qs, ks, vs are the per-tensor dequantisation scales.
typedef struct {
  const uint8_t *kv;
  long skb, skn, skh;
  const int *bt;
  long sbt;
  int D, PG, hq, hk;
  float qs, ks, vs;
} attn_geom;

// out[D] of the query row q (fp8, D bytes) of sequence seq at key position qpos (it sees keys 0..qpos, the last `win` of them when win > 0), head h; S is scratch for qpos + 1 scores.
// sink (not NaN): one more logit in the softmax's denominator, whose value is zero. rel (not NULL): a bf16 bias added to the score of the key at distance d < nrel.
static void attn_ref(const attn_geom *g, const uint8_t *q, int seq, int qpos, int h, double *out, double *S, int win, double sink, const uint16_t *rel, int nrel) {
  static float dec[256];
  if (!dec[1]) for (int i = 0; i < 256; i++) dec[i] = (float)fp8_dec((uint8_t)i);
  const int D = g->D, kvh = h / (g->hq / g->hk), n = qpos + 1, lo = win > 0 && n > win ? n - win : 0;
  double qd[256], mx = isnan(sink) ? -INFINITY : sink, sum = 0;
  for (int d = 0; d < D; d++) qd[d] = dec[q[d]] * g->qs;
  for (int k = lo; k < n; k++) {
    const uint8_t *kp = g->kv + (long)g->bt[seq * g->sbt + k / g->PG] * g->skb + (long)(k % g->PG) * g->skn + (long)kvh * g->skh;
    double dot = 0;
    for (int d = 0; d < D; d++) dot += qd[d] * dec[kp[d]];
    S[k] = dot * g->ks / sqrt(D) + (rel && qpos - k < nrel ? test_f32_of_bf16(rel[qpos - k]) : 0.0);
    mx = fmax(mx, S[k]);
  }
  for (int d = 0; d < D; d++) out[d] = 0;
  if (!isnan(sink)) sum = exp(sink - mx);   // after the max over the keys
  for (int k = lo; k < n; k++) {
    const uint8_t *vp = g->kv + (long)g->bt[seq * g->sbt + k / g->PG] * g->skb + (long)(k % g->PG) * g->skn + (long)kvh * g->skh + D;
    const double p = exp(S[k] - mx);
    sum += p;
    for (int d = 0; d < D; d++) out[d] += p * dec[vp[d]];
  }
  for (int d = 0; d < D; d++) out[d] *= g->vs / sum;
}

// Every step-th (row, head) pair is checked, with step the smallest number that keeps the reference's work (multiply-adds) within the budget and is
// coprime with the head count, so that the sample cycles through every head and every row of a sequence.
static long attn_step(double work, double budget, int hq) {
  long step = (long)ceil(work / budget);
  if (step < 1) step = 1;
  for (;;) {
    long a = step, b = hq;
    while (b) { const long t = a % b; a = b; b = t; }
    if (a == 1) return step;
    step++;
  }
}

static int bf16_nan(uint16_t h) { return (h & 0x7fff) > 0x7f80; }

// Block table for n sequences of npg[i] pages out of nblk blocks, rows of sbt entries, in random order (the cache is not laid out in sequence order)
static int *attn_block_table(int nseq, const int *npg, int nblk, int sbt) {
  int *perm = malloc((size_t)nblk * 4), *bt = calloc((size_t)nseq * sbt + 1, 4), o = 0;
  for (int i = 0; i < nblk; i++) perm[i] = i;
  for (int i = nblk - 1; i > 0; i--) { const int j = (int)(test_u64() % (uint64_t)(i + 1)); const int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
  for (int s = 0; s < nseq; s++)
    for (int p = 0; p < npg[s]; p++) bt[s * sbt + p] = perm[o++];
  free(perm);
  return bt;
}
#endif
