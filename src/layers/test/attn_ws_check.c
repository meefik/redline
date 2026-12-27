// Inkling's attention in the shared paged fp8 kernels (op_attn_prefill and op_attn_verify with a sink, head size 128: the WS instances) against a double-precision attention over the
// dequantised fp8 query, K and V: a query sees its last `window` keys (all with window 0), one more logit, its (token, head) sink, joins the softmax's denominator with a value of
// zero, and a bf16 bias per (token, head) and distance (< 1024, 0 past it) is added to every score. Prefill (chunks, decode rows, a context past the window, page and window edges,
// an odd page) and verify (1..8 tokens, several sequences, the split over segments restricted to the window). Per case the relative error is under 3 %, every output row is
// written, the same call twice gives the same bits. A window without a sink or a sink without a bias is rejected.
#include "attn.h"
#include "attn_test.h"

#define HQ 24
#define HK 8
#define HD 128
#define MAXS 4
#define LIMIT 0.03
#define SINK_RANGE 6.0
#define BIAS_RANGE 4.0
#define NREL 1024

typedef struct {
  const char *name;
  int nseq, ql[MAXS], ctx[MAXS], window, PG;
} wcase;

static const wcase PRE[] = {
    {"chunk in the window", 1, {300}, {300}, 1024, 960},
    {"chunk past the window", 1, {2048}, {3000}, 1024, 960},
    {"decode rows", 3, {1, 1, 1}, {1023, 1024, 5000}, 1024, 960},
    {"window 0 (sink only)", 2, {64, 200}, {64, 2300}, 0, 960},
    {"odd page", 2, {100, 333}, {900, 1500}, 1024, 48},
    {"window edges", 3, {3, 3, 3}, {1022, 1024, 1026}, 1024, 960},
    {"small window", 1, {200}, {1000}, 100, 960},
};
static const wcase VER[] = {
    {"verify 1 token", 1, {1}, {9000}, 1024, 896},
    {"verify 8 tokens", 1, {8}, {5000}, 1024, 896},
    {"verify in the window", 2, {5, 3}, {300, 1024}, 1024, 896},
    {"verify window 0", 2, {4, 8}, {700, 9000}, 0, 896},
    {"verify 4 sequences", 4, {1, 2, 7, 8}, {2000, 1025, 3000, 16000}, 1024, 896},
    {"verify window edges", 3, {2, 2, 2}, {1023, 1025, 1090}, 1024, 896},
};

typedef struct {
  uint8_t *q, *kv;
  int *bt, cu[MAXS + 1], sbt, T, nblk;
  uint16_t *sink, *rel;
  float sc[3];
} data;

static void make(data *d, const wcase *c, int peaky) {
  int npg[MAXS], maxnpg = 0;
  d->nblk = 3;
  d->T = 0;
  for (int s = 0; s < c->nseq; s++) {
    npg[s] = (c->ctx[s] + c->PG - 1) / c->PG;
    d->nblk += npg[s];
    maxnpg = npg[s] > maxnpg ? npg[s] : maxnpg;
    d->T += c->ql[s];
    d->cu[s + 1] = d->T;
  }
  d->cu[0] = 0;
  test_seed(0x2545f491ull * (uint64_t)(d->T + 31 * c->window + c->PG));
  const size_t rows = (size_t)d->nblk * c->PG * HK;
  uint8_t *k = rand_fp8(rows * HD, 1.5), *v = rand_fp8(rows * HD, 0.6);
  d->kv = malloc(rows * 2 * HD);
  for (size_t r = 0; r < rows; r++) {
    memcpy(d->kv + r * 2 * HD, k + r * HD, HD);
    memcpy(d->kv + r * 2 * HD + HD, v + r * HD, HD);
  }
  free(k);
  free(v);
  d->q = rand_fp8((size_t)d->T * HQ * HD, 1.5);
  d->sbt = maxnpg + 1;
  d->bt = attn_block_table(c->nseq, npg, d->nblk, d->sbt);
  d->sink = malloc((size_t)d->T * HQ * 2);
  for (size_t i = 0; i < (size_t)d->T * HQ; i++) {   // logits of the size of the scores' spread: some above the keys' best, some far below
    const double x = ((double)(test_u64() % 2001) / 1000.0 - 1.0) * SINK_RANGE;
    const float xf = (float)x;
    uint32_t u;
    memcpy(&u, &xf, 4);
    d->sink[i] = (uint16_t)(u >> 16);
  }
  d->rel = malloc((size_t)d->T * HQ * NREL * 2);
  for (size_t i = 0; i < (size_t)d->T * HQ * NREL; i++) {   // biases of the size of the sink logits, decaying with the distance
    const float xf = (float)(((double)(test_u64() % 2001) / 1000.0 - 1.0) * BIAS_RANGE * (1.0 - (double)(i % NREL) / (2.0 * NREL)));
    uint32_t u;
    memcpy(&u, &xf, 4);
    d->rel[i] = (uint16_t)(u >> 16);
  }
  d->sc[0] = peaky ? 0.5f : 0.11f;
  d->sc[1] = peaky ? 0.5f : 0.07f;
  d->sc[2] = 0.9f;
}

static void free_data(data *d) { free(d->q); free(d->kv); free(d->bt); free(d->sink); free(d->rel); }

static double error(const data *d, const wcase *c, const uint16_t *out) {
  const attn_geom g = {.kv = d->kv, .skb = (long)c->PG * HK * 2 * HD, .skn = HK * 2 * HD, .skh = HD, .bt = d->bt, .sbt = d->sbt, .D = HD, .PG = c->PG, .hq = HQ, .hk = HK,
                       .qs = d->sc[0], .ks = d->sc[1], .vs = d->sc[2]};
  double work = 0, S[20000], want[HD], e2 = 0, w2 = 0;
  for (int s = 0; s < c->nseq; s++)
    for (int i = 0; i < c->ql[s]; i++) work += (double)HQ * (c->window ? c->window : c->ctx[s]) * 2 * HD;
  const long step = attn_step(work, 3e8, HQ);
  long pi = 0;
  for (int s = 0; s < c->nseq; s++)
    for (int i = 0; i < c->ql[s]; i++)
      for (int h = 0; h < HQ; h++, pi++) {
        if (pi % step) continue;
        const size_t row = (size_t)(d->cu[s] + i) * HQ + h, at = row * HD;
        attn_ref(&g, d->q + at, s, c->ctx[s] - c->ql[s] + i, h, want, S, c->window, bfd(d->sink[row]), d->rel + row * NREL, NREL);
        for (int k = 0; k < HD; k++) { const double df = bfd(out[at + k]) - want[k]; e2 += df * df; w2 += want[k] * want[k]; }
      }
  return sqrt(e2 / (w2 + 1e-300));
}

static void run(const wcase *c, int peaky, int verify) {
  data d;
  make(&d, c, peaky);
  const size_t qn = (size_t)d.T * HQ * HD;
  uint16_t *nan = malloc(qn * 2 + 2), *out = malloc(qn * 2 + 2), *out2 = malloc(qn * 2 + 2);
  for (size_t i = 0; i < qn; i++) nan[i] = 0x7fc0;
  uint16_t *dout = dput(nan, qn * 2);
  const long kb = (long)c->PG * HK * 2 * HD, kn = HK * 2 * HD;
  int maxq = 1;
  for (int s = 0; s < c->nseq; s++) maxq = c->ql[s] > maxq ? c->ql[s] : maxq;
  uint8_t *dq = dput(d.q, (size_t)d.T * HQ * HD), *dkv = dput(d.kv, (size_t)d.nblk * c->PG * HK * 2 * HD);
  int *dcu = dput(d.cu, 4 * (size_t)(c->nseq + 1)), *dsu = dput(c->ctx, 4 * (size_t)c->nseq), *dbt = dput(d.bt, 4 * ((size_t)c->nseq * d.sbt + 1));
  float *dsc[3] = {dput(d.sc, 4), dput(d.sc + 1, 4), dput(d.sc + 2, 4)};
  uint16_t *dsink = dput(d.sink, (size_t)d.T * HQ * 2), *drel = dput(d.rel, (size_t)d.T * HQ * NREL * 2);
  const size_t np = (size_t)MAXS * HK * AV_NSEG(16000, 256) * 128;   // slots (the segments of the longest case's keys, 16,000, for each KV head) x maxr
  float *po = dput(NULL, np * HD * 4), *pm = dput(NULL, np * 4), *pl = dput(NULL, np * 4);
  AVArgs v = {.q = dq, .sqt = HQ * HD, .sqh = HD, .k = dkv, .v = dkv + HD, .skb = kb, .skn = kn, .skh = HD, .svb = kb, .svn = kn, .svh = HD, .o = dout, .sot = HQ * HD, .soh = HD,
              .cu = dcu, .su = dsu, .bt = dbt, .sbt = d.sbt, .qs = dsc[0], .ks = dsc[1], .vs = dsc[2], .sm_scale = (float)(1 / sqrt(HD)), .po = po, .pm = pm, .pl = pl,
              .nseg = 8, .gqa = HQ / HK, .page = c->PG, .maxr = 16 * 8, .maxseg = AV_NSEG(16000, 256), .seg = 256, .sink = dsink, .ssk = HQ, .window = c->window, .rel = drel, .srm = HQ * NREL, .srh = NREL, .nrel = NREL};
  APArgs a = {.q = dq, .sqt = HQ * HD, .sqh = HD, .k = dkv, .v = dkv + HD, .skb = kb, .skn = kn, .skh = HD, .svb = kb, .svn = kn, .svh = HD, .o = dout, .sot = HQ * HD, .soh = HD,
              .cu = dcu, .su = dsu, .bt = dbt, .sbt = d.sbt, .qs = dsc[0], .ks = dsc[1], .vs = dsc[2], .sm_scale = (float)(1 / sqrt(HD)), .gqa = HQ / HK, .page = c->PG,
              .ntm = (maxq + 127) / 128, .sink = dsink, .ssk = HQ, .window = c->window, .rel = drel, .srm = HQ * NREL, .srh = NREL, .nrel = NREL};
  const int kt = c->PG % 32 == 0 ? 2 : 1, nw = (maxq * v.gqa + 15) / 16;
  int rc = verify ? op_attn_verify(&v, HK, c->nseq, nw, HD) : op_attn_prefill(&a, HQ, c->nseq, 8, kt, HD);
  dev_sync();
  CHECK(rc == 0, "%s: op returned %d", c->name, rc);
  if (!rc) {
    dget(out, dout, qn * 2);
    size_t unwritten = 0;
    for (size_t i = 0; i < qn; i++) unwritten += bf16_nan(out[i]);
    CHECK(unwritten == 0, "%s: %zu output values not written", c->name, unwritten);
    const double err = error(&d, c, out);
    CHECK(err < LIMIT, "%s%s: error %.3e; limit %g", c->name, peaky ? " peaked" : "", err, LIMIT);
    if (getenv("TEST_VERBOSE")) printf("  %s%s: error %.3e\n", c->name, peaky ? " peaked" : "", err);
    rc = verify ? op_attn_verify(&v, HK, c->nseq, nw, HD) : op_attn_prefill(&a, HQ, c->nseq, 8, kt, HD);
    dev_sync();
    dget(out2, dout, qn * 2);
    CHECK(rc == 0 && !memcmp(out, out2, qn * 2), "%s: a second call gives other bits", c->name);
  }
  free_data(&d);
  free(nan); free(out); free(out2);
  dev_free(dout); dev_free(dq); dev_free(dkv); dev_free(dcu); dev_free(dsu); dev_free(dbt); dev_free(dsink); dev_free(drel);
  for (int i = 0; i < 3; i++) dev_free(dsc[i]);
  dev_free(po); dev_free(pm); dev_free(pl);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  for (int peaky = 0; peaky < 2; peaky++) {
    for (size_t i = 0; i < sizeof PRE / sizeof *PRE; i++) run(&PRE[i], peaky, 0);
    for (size_t i = 0; i < sizeof VER / sizeof *VER; i++) run(&VER[i], peaky, 1);
  }
  const APArgs wno = {.window = 1024};
  const AVArgs vno = {.nseg = 1, .window = 1024};
  const uint16_t z = 0;
  const APArgs norel = {.sink = &z};   // a sink without a bias is rejected
  CHECK(op_attn_prefill(&norel, HQ, 1, 8, 2, 128) == -1, "a sink without a bias is rejected");
  CHECK(op_attn_prefill(&wno, HQ, 1, 8, 2, 128) == -1, "a window without a sink is rejected (prefill)");
  CHECK(op_attn_verify(&vno, HK, 1, 1, 128) == -1, "a window without a sink is rejected (verify)");
  const APArgs w256 = {.sink = &z, .rel = &z, .nrel = 1};
  CHECK(op_attn_prefill(&w256, HQ, 1, 8, 2, 256) == -1, "a sink at head size 256 is rejected");
  return test_end();
}
