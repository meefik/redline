// argmax_advance (kernels/misc.hip): the plain chain's state [token, 0, pos, seqused, cu0, cu1] after a step, sampled for position pos + 1; the pick is the shared
// sampler's (layers/test/rowpick_check.c): production size, ties spread over many blocks (lowest id wins), a dominant tail, padding columns holding the largest
// logits, and each case twice in a row (the ticket must be left reset)
#include "ops.h"
#include "rowpick_test.h"

static void advance(void) {
  static const struct { int V, nvocab, kind; float temp; } cases[] = {{5000, 4900, RANDOM, 0}, {5000, 4900, RANDOM, 1}, {3000, 2950, TAIL, 0}, {248320, 248077, RANDOM, 0}, {248320, 248077, TIES, 0}};
  for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
    rows r = make(1, cases[c].V, cases[c].nvocab, cases[c].kind);
    uint16_t *dy = dput(r.y, (size_t)r.V * 2);
    int *dids = dput(r.ids, (size_t)r.V * 4);
    const int want = cases[c].temp > 0 ? ref_pick(r.row, r.ids, r.V, r.nvocab, cases[c].temp, .95f, 20, 99, 1235) : greedy_ref(r.row, r.ids, r.V, r.nvocab);
    for (int rep = 0; rep < 2; rep++) {
      const int st0[6] = {7, 0, 1234, 1235, 0, 1}, wantst[6] = {want, 0, 1235, 1236, 0, 1};
      int st[6];
      int *dst = dput(st0, sizeof st0);
      SampParams *sp = dparams(cases[c].temp, .95f, 20, 99);
      const int rc = op_argmax_advance(dy, dids, r.V, r.nvocab, dst, sp);
      dget(st, dst, sizeof st);
      CHECK(rc == 0 && !memcmp(st, wantst, sizeof st), "advance V=%d kind=%d temp=%g run %d: state [%d %d %d %d %d %d], want token %d", cases[c].V, cases[c].kind, cases[c].temp, rep, st[0], st[1], st[2], st[3], st[4], st[5], want);
      dev_free(dst); dev_free(sp);
    }
    dev_free(dy); dev_free(dids);
    rows_free(&r);
  }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(7);
  advance();
  return test_end();
}
