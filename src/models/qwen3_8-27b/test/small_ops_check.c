// The shared op_stats on logits in a stacked order (a permutation of the token ids, as the sampling kernels take), as the scorer runs it (argmax, log-softmax at 512 given tokens, the mass outside them, the negative log-likelihood of the next
// token, the log-sum-exp), against the definitions in double. The other small kernels live in layers/test/.
#include "dev_test.h"
#include "ops.h"
#include "stats.h"

#define NV 248320
#define R 70
#define TOP 512

static void shuffle(int *a, int n) {
  for (int i = n - 1; i > 0; i--) { const int j = (int)(test_u64() % (uint64_t)(i + 1)), t = a[i]; a[i] = a[j]; a[j] = t; }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(21);
  int *ids = malloc(NV * 4), *inv = malloc(NV * 4);
  for (int i = 0; i < NV; i++) ids[i] = i;
  shuffle(ids, NV);

  for (int i = 0; i < NV; i++) inv[ids[i]] = i;
  int *dids = dput(ids, NV * 4), *dinv = dput(inv, NV * 4);

  // logits in token order, bf16; row 5 has a unique maximum, rows 6 and 7 a tie for it between two stacked columns (the lowest token id is the argmax): 7 * 256
  // columns apart, which one thread of the kernel sees twice, and next to each other, which two threads see
  uint16_t *tok = rand_bf16((size_t)R * NV, 3), *y = malloc((size_t)R * NV * 2);
  tok[5 * (size_t)NV + 1234] = test_bf16(40.f);
  for (int r = 6; r < 8; r++) {
    uint16_t *l = tok + (size_t)r * NV, mx = l[0];
    for (int t = 1; t < NV; t++) if (bfd(l[t]) > bfd(mx)) mx = l[t];
    const int c1 = 1000 * (r - 5), c2 = c1 + (r == 6 ? 7 * 256 : 1);
    l[ids[c1]] = l[ids[c2]] = mx;
  }
  for (int r = 0; r < R; r++)
    for (int i = 0; i < NV; i++) y[(size_t)r * NV + i] = tok[(size_t)r * NV + ids[i]];
  int *hid = malloc((size_t)R * TOP * 4), next[R];
  unsigned char *seen = malloc(NV);
  for (int r = 0; r < R; r++) {
    memset(seen, 0, NV);
    for (int j = 0; j < TOP;) {
      const int t = (int)(test_u64() % NV);
      if (!seen[t]) { seen[t] = 1; hid[r * TOP + j++] = t; }
    }
    next[r] = (int)(test_u64() % NV);
  }
  StatArgs a = {dput(y, (size_t)R * NV * 2), dids, dinv, dput(hid, (size_t)R * TOP * 4), dput(next, sizeof next), dput(NULL, (size_t)R * TOP * 4), dput(NULL, (size_t)R * 16), R, NV, 1};
  if (!CHECK(op_stats(&a) == 0, "stats returns 0")) return test_end();
  float *xlp = malloc((size_t)R * TOP * 4), xrows[R * 4];
  dget(xlp, a.xlp, (size_t)R * TOP * 4);
  dget(xrows, a.xrows, sizeof xrows);

  double *lp = malloc((size_t)R * TOP * 8), want[4][R];   // want: q_tail, nll, argmax, lse
  for (int r = 0; r < R; r++) {
    const uint16_t *l = tok + (size_t)r * NV;
    int am = 0;
    for (int t = 1; t < NV; t++) if (bfd(l[t]) > bfd(l[am])) am = t;
    const double m = bfd(l[am]);
    double s = 0;
    for (int t = 0; t < NV; t++) s += exp(bfd(l[t]) - m);
    const double lse = m + log(s);
    memset(seen, 0, NV);
    for (int j = 0; j < TOP; j++) { seen[hid[r * TOP + j]] = 1; lp[r * TOP + j] = bfd(l[hid[r * TOP + j]]) - lse; }
    double tail = 0;
    for (int t = 0; t < NV; t++) if (!seen[t]) tail += exp(bfd(l[t]) - m);
    want[0][r] = tail / s;   // exp(log(tail) + m - lse)
    want[1][r] = lse - bfd(l[next[r]]);
    want[2][r] = am;
    want[3][r] = lse;
  }
  // the kernel's sums are fp32, so the log-sum-exp carries about a part in 1e7 of its value
  float col[4][R];
  for (int r = 0; r < R; r++) for (int k = 0; k < 4; k++) col[k][r] = xrows[r * 4 + k];
  test_close("stats argmax", col[2], want[2], R, 0, 0);
  test_close("stats log-softmax of the given tokens", xlp, lp, (size_t)R * TOP, 6e-6, 0);
  test_close("stats log-sum-exp", col[3], want[3], R, 1e-5, 1e-6);
  test_close("stats mass outside the given tokens", col[0], want[0], R, 1e-9, 2e-5);
  test_close("stats next-token negative log-likelihood", col[1], want[1], R, 1e-5, 1e-6);

  StatArgs b = a;
  b.V = NV + 1;
  CHECK(op_stats(&b) == -1, "stats rejects NV > 248320");
  return test_end();
}
