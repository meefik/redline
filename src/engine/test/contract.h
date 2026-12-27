// The numerics contract of the engine, the same for every model (AGENTS.md, Reference, "Numerics"): the same token at the same position gives logits that agree across paths (one prefill,
// chunked prefill, prefill and decode steps, a resumed conversation, verify chunks, drafted, plain, alone, batched with other sessions) to a relative L2 of CONTRACT_L2, with the
// same arg max except at a near-tie; the text of two paths is equal up to the first divergence, and a divergence is accepted only at a near-tie. A near-tie is a top-2 gap
// within what the contract lets the paths disagree by (twice CONTRACT_L2 of the logits' rms). Seeded sampling is reproducible per path, not across paths.
// Where a test can read the logits at a divergence it asserts the near-tie; where it sees only text (the server) it holds the two to a common prefix.
#ifndef CONTRACT_H
#define CONTRACT_H
#include <math.h>
#include <string.h>

#define CONTRACT_L2 0.04

static inline double contract_rms(const float *l, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) s += (double)l[i] * l[i];
  return sqrt(s / n);
}
// tokens ta and tb are a near-tie in the logits l
static inline int contract_near_tie(const float *l, int n, int ta, int tb) { return fabs((double)l[ta] - l[tb]) <= 2 * CONTRACT_L2 * contract_rms(l, n); }

// logits a and b of the same token at the same position, by two paths
static inline int contract_logits(const char *what, const float *a, const float *b, int n) {
  double e2 = 0, w2 = 0;
  int ia = 0, ib = 0;
  for (int i = 0; i < n; i++) {
    const double d = (double)a[i] - b[i];
    e2 += d * d;
    w2 += (double)a[i] * a[i];
    ia = a[i] > a[ia] ? i : ia;
    ib = b[i] > b[ib] ? i : ib;
  }
  const double l2 = sqrt(e2 / w2);
  if (getenv("TEST_VERBOSE")) printf("  %s: relative L2 %.3e, arg max %d / %d\n", what, l2, ia, ib);
  return CHECK(l2 < CONTRACT_L2 && (ia == ib || contract_near_tie(a, n, ia, ib)), "%s: logits within a relative L2 of %g, the same arg max or a near-tie: %.3e, %d / %d", what, CONTRACT_L2,
               l2, ia, ib);
}

// two answers to the same request by two paths (text only): equal, or the same for the first third of the shorter one (at least 12 bytes)
static inline int contract_text(const char *a, const char *b) {
  size_t i = 0;
  while (a[i] && a[i] == b[i]) i++;
  const size_t la = strlen(a), lb = strlen(b), shorter = la < lb ? la : lb;
  return (i == la && i == lb) || (i >= 12 && 3 * i >= shorter);
}
#endif
