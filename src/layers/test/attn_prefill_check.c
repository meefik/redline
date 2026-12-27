// The paged fp8-KV prefill attention (kernels/attn_prefill.hip, op_attn_prefill) against a double-precision attention over the dequantised fp8 query,
// K and V (causal, the query block at the end of the context), on random data: varlen batches (prefixes with qlen < ctx, decode rows, lengths off the
// 16-row grid, empty sequences, random page order), head sizes 256 and 128, pages of 32-key stages (960) and of an odd number of 16-key tiles (48), and
// the page and stage boundaries. Every output row is written; the same call twice gives the same bits; the op's rejections (head size, waves, stage) are
// return codes. Every case runs with two sets of scales: nearly flat softmax (scores of 0.02 sigma: the relative error is under 2 % and not above 1.05
// times the error the Triton kernel this one replaces had on each case shape, the golden attn_prefill.gold, made on other random data of the same
// distribution) and a peaked one (0.56 sigma, under 3 %: a wrong score scale is invisible on the flat one). Big cases check a spread sample of the
// (row, head) pairs.
#include "attn.h"
#include "attn_test.h"

#define HQ 24
#define HK 4
#define NW 8
#define LIMIT_FLAT 0.02
#define LIMIT_PEAKY 0.03

typedef struct {
  const char *name;
  int nseq, ql[5], ctx[5], D, PG, full;   // full: not causal (no golden error to compare with)
} acase;

static const acase CASES[] = {
    {"2048/2048", 1, {2048}, {2048}, 256, 960, 0},
    {"1000/5000", 1, {1000}, {5000}, 256, 960, 0},
    {"varlen", 5, {1, 300, 0, 17, 129}, {77, 1300, 50, 17, 2000}, 256, 960, 0},
    {"pages", 4, {3, 1, 1, 64}, {961, 1920, 5, 1025}, 256, 960, 0},
    {"page 48", 2, {200, 333}, {200, 900}, 256, 48, 0},
    {"d128", 2, {700, 5}, {1500, 64}, 128, 960, 0},
    {"4059/16347", 1, {4059}, {16347}, 256, 960, 0},
    {"ctx 959/960/961", 3, {5, 5, 5}, {959, 960, 961}, 256, 960, 0},
    {"ctx 1919/1920/1921 decode", 3, {1, 1, 1}, {1919, 1920, 1921}, 256, 960, 0},
    {"block straddles a page", 1, {40}, {980}, 256, 960, 0},
    {"odd lengths", 5, {17, 31, 15, 33, 1}, {17, 31, 47, 100, 1}, 256, 960, 0},
    {"page 48 boundaries", 3, {8, 16, 17}, {47, 48, 49}, 256, 48, 0},
    {"page 48 d128", 2, {100, 3}, {480, 144}, 128, 48, 0},
    {"d128 page 960 boundaries", 2, {2, 2}, {959, 961}, 128, 960, 0},
    {"full", 1, {700}, {700}, 128, 704, 1},
    {"full, query slices", 3, {300, 16, 5}, {1000, 100, 37}, 128, 1024, 1},
};

static int launch(const APArgs *a, int nseq, int nw, int kt, int d) {
  const int rc = op_attn_prefill(a, HQ, nseq, nw, kt, d);
  dev_sync();
  return rc;
}

static double golden_err(const test_gold *g, const char *name) {
  size_t n, shape[4];
  const char *names = test_gold_get(g, "names", &n, shape, NULL, NULL);
  const double *err = test_gold_get(g, "triton_err", NULL, NULL, NULL, NULL);
  for (size_t i = 0; names && err && i < shape[0]; i++)
    if (!strncmp(names + i * shape[1], name, shape[1])) return err[i];   // a name as long as the row has no NUL
  return -1;
}

static void run_case(const acase *c, const test_gold *gold, int peaky) {
  const int D = c->D, PG = c->PG, nseq = c->nseq;
  int npg[5], nblk = 3, T = 0, maxq = 0, maxnpg = 0, cu[6] = {0};
  for (int s = 0; s < nseq; s++) {
    npg[s] = (c->ctx[s] + PG - 1) / PG;
    nblk += npg[s];
    maxnpg = npg[s] > maxnpg ? npg[s] : maxnpg;
    T += c->ql[s];
    cu[s + 1] = T;
    maxq = c->ql[s] > maxq ? c->ql[s] : maxq;
  }
  test_seed(0x9e3779b9u * (uint64_t)(T + 7 * D + PG));
  const size_t rows = (size_t)nblk * PG * HK;
  uint8_t *k = rand_fp8(rows * D, 1.5), *v = rand_fp8(rows * D, 0.6), *kv = malloc(rows * 2 * D), *q = rand_fp8((size_t)T * HQ * D, 1.5);
  for (size_t r = 0; r < rows; r++) {
    memcpy(kv + r * 2 * D, k + r * D, D);
    memcpy(kv + r * 2 * D + D, v + r * D, D);
  }
  free(k);
  free(v);
  const int sbt = maxnpg + 1;
  int *bt = attn_block_table(nseq, npg, nblk, sbt);
  const float sc[3] = {peaky ? 0.5f : 0.11f, peaky ? 0.5f : 0.07f, 0.9f};
  uint8_t *dq = dput(q, (size_t)T * HQ * D), *dkv = dput(kv, rows * 2 * D);
  uint16_t *nan = malloc((size_t)T * HQ * D * 2 + 2), *out = malloc((size_t)T * HQ * D * 2 + 2), *out2 = malloc((size_t)T * HQ * D * 2 + 2);
  for (size_t i = 0; i < (size_t)T * HQ * D; i++) nan[i] = 0x7fc0;
  uint16_t *dout = dput(nan, (size_t)T * HQ * D * 2);
  const long kb = (long)PG * HK * 2 * D, kn = (long)HK * 2 * D;
  const APArgs a = {.q = dq, .sqt = HQ * D, .sqh = D, .k = dkv, .v = dkv + D, .skb = kb, .skn = kn, .skh = D, .svb = kb, .svn = kn, .svh = D, .o = dout,
                    .sot = HQ * D, .soh = D, .cu = dput(cu, 4 * (size_t)(nseq + 1)), .su = dput(c->ctx, 4 * (size_t)nseq), .bt = dput(bt, 4 * ((size_t)nseq * sbt + 1)), .sbt = sbt,
                    .qs = dput(sc, 4), .ks = dput(sc + 1, 4), .vs = dput(sc + 2, 4), .sm_scale = (float)(1 / sqrt(D)), .gqa = HQ / HK, .page = PG, .full = c->full,
                    .ntm = (maxq > 1 ? maxq : 1) / (16 * NW) + ((maxq > 1 ? maxq : 1) % (16 * NW) != 0)};
  const int kt = PG % 32 == 0 ? 2 : 1;
  const int rc = launch(&a, nseq, NW, kt, D);
  CHECK(rc == 0, "%s: op returned %d", c->name, rc);
  if (rc) return;
  dget(out, dout, (size_t)T * HQ * D * 2);
  size_t unwritten = 0;
  for (size_t i = 0; i < (size_t)T * HQ * D; i++) unwritten += bf16_nan(out[i]);
  CHECK(unwritten == 0, "%s: %zu output values not written", c->name, unwritten);

  const attn_geom g = {.kv = kv, .skb = kb, .skn = kn, .skh = D, .bt = bt, .sbt = sbt, .D = D, .PG = PG, .hq = HQ, .hk = HK, .qs = sc[0], .ks = sc[1], .vs = sc[2]};
  double work = 0;
  for (int s = 0; s < nseq; s++)
    for (int i = 0; i < c->ql[s]; i++) work += (double)HQ * (c->ctx[s] - c->ql[s] + i + 1) * 2 * D;
  const long step = attn_step(work, 5e8, HQ);
  double *S = malloc(sizeof(double) * 16400), want[256], e2 = 0, w2 = 0;
  size_t pairs = 0;
  long pi = 0;
  for (int s = 0; s < nseq; s++)
    for (int i = 0; i < c->ql[s]; i++)
      for (int h = 0; h < HQ; h++, pi++) {
        if (pi % step) continue;
        const size_t at = ((size_t)(cu[s] + i) * HQ + h) * D;
        attn_ref(&g, q + at, s, c->full ? c->ctx[s] - 1 : c->ctx[s] - c->ql[s] + i, h, want, S, 0, NAN, NULL, 0);
        for (int d = 0; d < D; d++) { const double df = bfd(out[at + d]) - want[d]; e2 += df * df; w2 += want[d] * want[d]; }
        pairs++;
      }
  const double err = sqrt(e2 / (w2 + 1e-300)), triton = c->full ? HUGE_VAL : golden_err(gold, c->name);
  CHECK(triton > 0, "%s: no golden error", c->name);
  if (peaky) CHECK(err < LIMIT_PEAKY, "%s, peaked softmax: error %.3e over %zu (row, head) pairs; limit %g", c->name, err, pairs, LIMIT_PEAKY);
  else CHECK(err < LIMIT_FLAT && err <= 1.05 * triton, "%s: error %.3e over %zu (row, head) pairs; limit %g and 1.05 x the Triton kernel's %.3e", c->name, err, pairs, LIMIT_FLAT, triton);
  if (getenv("TEST_VERBOSE")) printf("  %s%s: error %.3e, Triton %.3e (%zu pairs, step %ld)\n", c->name, peaky ? " peaked" : "", err, triton, pairs, step);
  CHECK(launch(&a, nseq, NW, kt, D) == 0 && (dget(out2, dout, (size_t)T * HQ * D * 2), !memcmp(out, out2, (size_t)T * HQ * D * 2)), "%s: a second call gives other bits", c->name);
  free(kv); free(q); free(bt); free(nan); free(out); free(out2); free(S);
  dev_free(dq); dev_free(dkv); dev_free(dout);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_gold gold;
  if (!test_gold_open(&gold, "attn_prefill.gold")) { CHECK(0, "attn_prefill.gold missing or unreadable"); return test_end(); }
  for (int peaky = 0; peaky < 2; peaky++)
    for (size_t i = 0; i < sizeof CASES / sizeof *CASES; i++) run_case(&CASES[i], &gold, peaky);
  test_gold_close(&gold);
  // rejections: head size, waves, stage; return codes, nothing launched
  const APArgs none = {0};
  const struct { const char *what; int nw, kt, d, want; } rej[] = {{"head size 64", NW, 2, 64, -2}, {"7 waves", 7, 2, 256, -1}, {"3 tiles", NW, 3, 256, -1}};
  for (int i = 0; i < 3; i++) {
    const int rc = op_attn_prefill(&none, HQ, 1, rej[i].nw, rej[i].kt, rej[i].d);
    CHECK(rc == rej[i].want, "%s: returned %d, want %d", rej[i].what, rc, rej[i].want);
  }
  return test_end();
}
