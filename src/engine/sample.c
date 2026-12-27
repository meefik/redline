#include "sample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void sampler_init(sampler *s, float temp, float top_p, int top_k, uint64_t seed) {
  s->state = seed ? seed : 0x9E3779B97F4A7C15ull;
  s->temp = temp;
  s->top_p = top_p > 0 && top_p < 1 ? top_p : 1.f;
  s->top_k = top_k > 0 ? top_k : 0;
}

static double next01(sampler *s) {
  uint64_t x = s->state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  s->state = x;
  return (double)((x * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct {
  float v;
  int id;
} cand;
// Value descending, id ascending on ties: a stable LSD radix sort on the value bits (non-negative floats order as their bits), which keeps the
// id order the candidates are gathered in. qsort took ~20 ms for the 200k candidates of a near-flat vocabulary, this ~1 ms.
static void sort_desc(cand *a, cand *tmp, int m) {
  for (int sh = 0; sh < 32; sh += 8) {
    int at[257] = {0};
    for (int i = 0; i < m; i++) {
      uint32_t b;
      memcpy(&b, &a[i].v, 4);
      at[(~b >> sh & 255) + 1]++;
    }
    for (int j = 0; j < 256; j++) at[j + 1] += at[j];
    for (int i = 0; i < m; i++) {
      uint32_t b;
      memcpy(&b, &a[i].v, 4);
      tmp[at[~b >> sh & 255]++] = a[i];
    }
    cand *t = a;
    a = tmp;
    tmp = t;
  }   // an even number of passes: the result is back in the caller's array
}

int32_t sampler_pick(sampler *s, float *logits, int n) {
  if (s->temp <= 0) return sampler_pick_u(s, logits, n, 0);
  return sampler_pick_u(s, logits, n, next01(s));
}

// Top-p within the top m candidates, sorted, and the draw r among what it keeps.
static int32_t draw_sorted(const sampler *s, const cand *cs, int m, double r) {
  double tot = 0;
  for (int i = 0; i < m; i++) tot += cs[i].v;
  int keep = m;
  if (s->top_p < 1.f) {
    double c = 0;
    keep = 0;
    while (keep < m && c < (double)s->top_p * tot) c += cs[keep++].v;
  }
  double t = 0;
  for (int i = 0; i < keep; i++) t += cs[i].v;
  const double u = r * t;
  double acc = 0;
  for (int i = 0; i < keep; i++) {
    acc += cs[i].v;
    if (u < acc) return cs[i].id;
  }
  return cs[keep - 1].id;
}

// With top_k <= 64 only the k largest weights can be drawn, so expf runs on a band of the raw logits instead of the whole vocabulary (the
// full pass costs ~0.8 ms a row of 248k, several a drafted step). The band holds every logit within b of the k-th largest l_k, b far above
// the rounding of (l - mx) / temp, so a logit below it has a weight strictly under l_k's (expf moves by ~b / temp >> an ulp there) and cannot
// tie into the top k: the candidates, their weights and the pick are the full path's. -1 when that argument does not hold (l_k's weight
// near expf's underflow, a huge temperature, a non-finite logit): the caller takes the whole row.
static int32_t pick_band(const sampler *s, const float *l, int n, double r) {
  const int k = s->top_k;
  float top[64];
  for (int j = 0; j < k; j++) top[j] = -INFINITY;
  for (int i = 0; i < n; i++) {
    const float x = l[i];
    if (!(x > top[k - 1])) continue;
    int j = k - 1;
    for (; j > 0 && x > top[j - 1]; j--) top[j] = top[j - 1];
    top[j] = x;
  }
  const float mx = top[0], lk = top[k - 1];
  if (!isfinite(mx) || !isfinite(lk) || !(s->temp <= 100.f) || !(expf((lk - mx) / s->temp) >= 1e-30f)) return -1;
  const float lo = lk - 1e-3f * (fabsf(lk - mx) + 1.f);
  int m = 0;
  for (int i = 0; i < n; i++) m += l[i] >= lo;
  cand *cs = malloc((size_t)m * 2 * sizeof *cs);
  if (!cs) return -1;
  m = 0;
  for (int i = 0; i < n; i++)
    if (l[i] >= lo) cs[m++] = (cand){expf((l[i] - mx) / s->temp), i};   // gathered in id order, which the stable sort keeps among equal weights
  sort_desc(cs, cs + m, m);
  const int32_t pick = draw_sorted(s, cs, m < k ? m : k, r);
  free(cs);
  return pick;
}

int32_t sampler_pick_u(const sampler *s, float *logits, int n, double r) {
  if (s->top_k > 0 && s->top_k <= 64 && s->top_k < n && s->temp > 0) {
    const int32_t pick = pick_band(s, logits, n, r);
    if (pick >= 0) return pick;
  }
  if (s->temp <= 0) {
    int best = 0;
    for (int i = 1; i < n; i++)
      if (logits[i] > logits[best]) best = i;
    return best;
  }
  float mx = logits[0];
  for (int i = 1; i < n; i++) mx = logits[i] > mx ? logits[i] : mx;
  double sum = 0;
  for (int i = 0; i < n; i++) {
    logits[i] = expf((logits[i] - mx) / s->temp);
    sum += logits[i];
  }
  const int k = s->top_k > 0 && s->top_k < n ? s->top_k : 0;
  if (!k && s->top_p >= 1.f) {   // inverse CDF over the whole vocabulary
    double c = 0;
    for (int i = 0; i < n; i++) {
      c += logits[i] / sum;
      if (r < c) return i;
    }
    return n - 1;
  }
  // Top-k, then top-p within the renormalised top-k (the usual order). Sorting 248k logits per token is too slow, so the candidates are
  // gathered by a threshold that widens until they provably hold the whole top-k (count >= k) or the whole nucleus (mass >= top_p of the
  // total); a threshold keeps ties together, so the cut is exact.
  cand *cs = malloc((size_t)n * 2 * sizeof *cs);   // the second half is the sort's scratch
  int m;
  for (float thr = 1.1e-7f;; thr = thr * 1e-6f < 1e-30f ? 0.f : thr * 1e-6f) {
    double mass = 0;
    m = 0;
    for (int i = 0; i < n; i++)
      if (logits[i] >= thr) {
        cs[m++] = (cand){logits[i], i};
        mass += logits[i];
      }
    if (thr == 0.f || (k ? m >= k : mass >= (double)s->top_p * sum)) break;
  }
  sort_desc(cs, cs + n, m);
  const int32_t pick = draw_sorted(s, cs, k && m > k ? k : m, r);
  free(cs);
  return pick;
}
