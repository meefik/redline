// What the device sampler's tests share (layers/kernels/sample_row.h): a C implementation of the rule on the same bf16 logits (the top_k best by (value
// descending, token id ascending) among the real tokens, softmax(logits / temp) inside them, the nucleus top_p, one draw u * kept mass with u from
// splitmix64(seed, position of the produced token)), the greedy token, and logits rows of several shapes.
#ifndef ROWPICK_TEST_H
#define ROWPICK_TEST_H
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "dev_test.h"
#include "rowpick.h"

static double draw(uint64_t seed, uint64_t tokpos) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (tokpos + 1);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (double)(z >> 11) / 9007199254740992.0;
}

typedef struct { float v; int t; } cand;
static int better(cand a, cand b) { return a.v > b.v || (a.v == b.v && a.t < b.t); }

static int ref_pick(const float *row, const int *ids, int V, int nvocab, float temp, float top_p, int k, uint64_t seed, uint64_t tokpos) {
  cand top[64];
  int n = 0;
  for (int i = 0; i < V; i++) {
    if (ids[i] >= nvocab) continue;
    const cand c = {row[i], ids[i]};
    if (n == k && !better(c, top[k - 1])) continue;
    int p = n < k ? n++ : k - 1;
    for (; p > 0 && better(c, top[p - 1]); p--) top[p] = top[p - 1];
    top[p] = c;
  }
  float e[64];
  double tot = 0;
  for (int i = 0; i < n; i++) { e[i] = expf((top[i].v - top[0].v) / temp); tot += e[i]; }
  int keep = n;
  if (top_p < 1) {
    double c = 0;
    for (keep = 0; keep < n && c < (double)top_p * tot;) c += e[keep++];
  }
  double kept = 0;
  for (int i = 0; i < keep; i++) kept += e[i];
  const double u = draw(seed, tokpos) * kept;
  double acc = 0;
  for (int i = 0; i < keep; i++) {
    acc += e[i];
    if (u < acc) return top[i].t;
  }
  return top[keep - 1].t;
}

static int greedy_ref(const float *row, const int *ids, int V, int nvocab) {
  int best = -1;
  float m = -INFINITY;
  for (int i = 0; i < V; i++) {
    if (ids[i] >= nvocab) continue;
    if (row[i] > m || (row[i] == m && ids[i] < best)) { m = row[i]; best = ids[i]; }
  }
  return best;
}

static SampParams *dparams(float temp, float top_p, int k, uint64_t seed) {
  const SampParams p = {temp, top_p > 0 && top_p < 1 ? top_p : 1.f, k, 0, seed};
  return dput(&p, sizeof p);
}

enum { RANDOM, TIES, TAIL };
typedef struct { int M, V, nvocab; float *row; int *ids; uint16_t *y; } rows;   // host logits (as bf16 values in float), the id map, the device rows
static rows make(int M, int V, int nvocab, int kind) {
  rows r = {M, V, nvocab, malloc((size_t)M * V * 4), malloc((size_t)V * 4), malloc((size_t)M * V * 2)};
  for (int i = 0; i < nvocab; i++) r.ids[i] = i;
  for (int i = nvocab - 1; i > 0; i--) { const int j = (int)(test_u64() % (uint64_t)(i + 1)), t = r.ids[i]; r.ids[i] = r.ids[j]; r.ids[j] = t; }
  for (int i = nvocab; i < V; i++) r.ids[i] = nvocab + (int)(test_u64() % 64);
  for (int m = 0; m < M; m++) {
    float *x = r.row + (size_t)m * V;
    for (int i = 0; i < V; i++)
      x[i] = kind == RANDOM ? 3 * test_normal() : kind == TIES ? (float)(test_u64() % 4) - 1 : 0.5f * test_normal() + (i < (V / 500 > 3 ? V / 500 : 3) ? 6.f : 0.f);
    if (kind == TIES) {   // a unique maximum held by two columns: 1024 apart (one thread of the greedy scans sees both) on even rows, adjacent (two threads) on odd rows
      const int c = (int)(test_u64() % (uint64_t)(V - 1025));
      x[c] = x[c + (m & 1 ? 1 : 1024)] = 6.f;
    }
    for (int i = 0; i < V; i++) {
      if (r.ids[i] >= nvocab) x[i] = 50;   // padding columns carry the largest logits
      r.y[(size_t)m * V + i] = test_bf16(x[i]);
      x[i] = test_f32_of_bf16(r.y[(size_t)m * V + i]);
    }
  }
  return r;
}
static void rows_free(rows *r) { free(r->row); free(r->ids); free(r->y); }
#endif
