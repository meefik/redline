// The draft-verification attention (kernels/attn_verify.hip, op_attn_verify: 2 to 16 query tokens per sequence, split-KV, the segments merged by a second
// launch) on paged fp8 KV, against a double-precision attention over the dequantised fp8 query, K and V (the query block at the end of each context),
// on random data. Cases: uneven query lengths (1 to 16 tokens), short and long contexts, contexts shorter than a segment, every query length 2 to 16,
// 32 sequences (one segment each), padded batches (empty trailing sequences, as a replayed varlen graph holds them), 24 q / 4 kv heads at head size 256
// and 32 / 4 at 128, and the page boundaries (895 / 896 / 897 / 1792, page 896, the served (blocks, kv heads, page, 2 hd) layout). Per case: the relative
// error is under 3 % and within 1.3 times the error an independent reference attention had on that case shape plus 2e-3 (the golden attn_verify.gold, made
// on other random data of the same distribution), the same call twice gives the same bits. Also: a padded batch gives
// the bits of the unpadded one; rejections are return codes; a recorded launch replayed with other lengths (the segment ranges come from the device).
// Big cases check a spread sample of the (row, head) pairs.
#include "attn.h"
#include "attn_test.h"

#define PAGE 896
#define MAX_SEQS 32
#define MAX_ROWS 128
#define SEG 512
#define MAXSEG AV_NSEG(31000, SEG)   // partial slots a (sequence, KV head): the longest case's keys
static const float QS = 0.7f, KS = 0.9f, VS = 1.1f;

typedef struct {
  int n, ql[MAX_SEQS], ctx[MAX_SEQS], hq, hk, d;
} vcase;
static vcase cs[40];
static int ncs;
static void add(int n, int k, const int *ql, const int *ctx, int hq, int d) {
  vcase *c = &cs[ncs++];
  c->n = n; c->hq = hq; c->hk = 4; c->d = d;
  memcpy(c->ql, ql, (size_t)k * 4);
  memcpy(c->ctx, ctx, (size_t)k * 4);
}

typedef struct {
  const vcase *c;
  int T, nblk, sbt, mq, cu[MAX_SEQS + 1];
  uint8_t *q, *kv;
  int *bt;
  void *dq, *dkv, *dbt, *dcu, *dsu, *dout;
  float *po, *pm, *pl;
  AVArgs a;
} vrun;

// Uploads the case's random data and builds the launch arguments with `nseq` sequences (nseq > c->n: trailing sequences are empty)
static void setup(vrun *r, const vcase *c, int nseq) {
  const int d = c->d, hk = c->hk, hq = c->hq;
  int nb[MAX_SEQS] = {0}, maxnb = 0;
  r->c = c;
  r->nblk = 2;
  r->T = 0;
  r->mq = 0;
  for (int s = 0; s < c->n; s++) {
    nb[s] = (c->ctx[s] + PAGE - 1) / PAGE;
    r->nblk += nb[s];
    maxnb = nb[s] > maxnb ? nb[s] : maxnb;
    r->T += c->ql[s];
    r->mq = c->ql[s] > r->mq ? c->ql[s] : r->mq;
  }
  for (int s = 0; s <= nseq; s++) r->cu[s] = s <= c->n ? (s ? r->cu[s - 1] + c->ql[s - 1] : 0) : r->T;
  r->sbt = maxnb + 1;
  r->kv = rand_fp8((size_t)r->nblk * hk * PAGE * 2 * d, 0.6);
  r->q = rand_fp8((size_t)r->T * hq * d, 2);
  int *bt = attn_block_table(c->n, nb, r->nblk, r->sbt);
  r->bt = calloc((size_t)nseq * r->sbt + 1, 4);   // padding sequences: block 0, never read
  memcpy(r->bt, bt, (size_t)c->n * r->sbt * 4);
  free(bt);
  int su[MAX_SEQS] = {0};
  memcpy(su, c->ctx, (size_t)c->n * 4);
  const size_t qn = (size_t)r->T * hq * d, n = (size_t)MAX_SEQS * hk;
  uint16_t *nan = malloc(qn * 2 + 2);
  for (size_t i = 0; i < qn; i++) nan[i] = 0x7fc0;
  r->dq = dput(r->q, qn);
  r->dkv = dput(r->kv, (size_t)r->nblk * hk * PAGE * 2 * d);
  r->dbt = dput(r->bt, ((size_t)nseq * r->sbt + 1) * 4);
  r->dcu = dput(r->cu, (size_t)(nseq + 1) * 4);
  r->dsu = dput(su, (size_t)nseq * 4);
  r->dout = dput(nan, qn * 2);
  free(nan);
  r->po = dput(NULL, n * MAXSEG * MAX_ROWS * d * 2);
  r->pm = dput(NULL, n * MAXSEG * MAX_ROWS * 4);
  r->pl = dput(NULL, n * MAXSEG * MAX_ROWS * 4);
  const float sc[3] = {QS, KS, VS};
  const long kb = (long)hk * PAGE * 2 * d, kn = 2L * d, kh = (long)PAGE * 2 * d;
  r->a = (AVArgs){.q = r->dq, .sqt = hq * d, .sqh = d, .k = r->dkv, .v = (uint8_t *)r->dkv + d, .skb = kb, .skn = kn, .skh = kh, .svb = kb, .svn = kn, .svh = kh,
                  .o = r->dout, .sot = hq * d, .soh = d, .cu = r->dcu, .su = r->dsu, .bt = r->dbt, .sbt = r->sbt, .qs = dput(sc, 4), .ks = dput(sc + 1, 4),
                  .vs = dput(sc + 2, 4), .sm_scale = (float)(1 / sqrt(d)), .po = r->po, .pm = r->pm, .pl = r->pl, .nseg = 8,
                  .gqa = hq / hk, .page = PAGE, .maxr = MAX_ROWS, .maxseg = MAXSEG, .seg = SEG};
}

static int launch(const vrun *r, int nseq) {
  const int rc = op_attn_verify(&r->a, r->c->hk, nseq, (r->mq * r->a.gqa + 15) / 16, r->c->d);
  dev_sync();
  return rc;
}


// The relative L2 error of the output over a spread sample of the (row, head) pairs, with the contexts `ctx` (the recorded launch changes them)
static double error(const vrun *r, const uint16_t *out, const int *ctx, size_t *pairs) {
  const vcase *c = r->c;
  const int d = c->d;
  const attn_geom g = {.kv = r->kv, .skb = (long)c->hk * PAGE * 2 * d, .skn = 2L * d, .skh = (long)PAGE * 2 * d, .bt = r->bt, .sbt = r->sbt, .D = d, .PG = PAGE,
                       .hq = c->hq, .hk = c->hk, .qs = QS, .ks = KS, .vs = VS};
  double work = 0;
  for (int s = 0; s < c->n; s++)
    for (int i = 0; i < c->ql[s]; i++) work += (double)c->hq * (ctx[s] - c->ql[s] + i + 1) * 2 * d;
  const long step = attn_step(work, 8e8, c->hq);
  double *S = malloc(sizeof(double) * 32100), want[256], e2 = 0, w2 = 0;
  long pi = 0;
  *pairs = 0;
  for (int s = 0; s < c->n; s++)
    for (int i = 0; i < c->ql[s]; i++)
      for (int h = 0; h < c->hq; h++, pi++) {
        if (pi % step) continue;
        const size_t at = ((size_t)(r->cu[s] + i) * c->hq + h) * d;
        attn_ref(&g, r->q + at, s, ctx[s] - c->ql[s] + i, h, want, S, 0, NAN, NULL, 0);
        for (int k = 0; k < d; k++) { const double df = bfd(out[at + k]) - want[k]; e2 += df * df; w2 += want[k] * want[k]; }
        ++*pairs;
      }
  free(S);
  return sqrt(e2 / (w2 + 1e-300));
}

static void free_run(vrun *r) {
  free(r->q); free(r->kv); free(r->bt);
  dev_free(r->dq); dev_free(r->dkv); dev_free(r->dbt); dev_free(r->dcu); dev_free(r->dsu); dev_free(r->dout);
  dev_free(r->po); dev_free(r->pm); dev_free(r->pl);
  dev_free((void *)r->a.qs); dev_free((void *)r->a.ks); dev_free((void *)r->a.vs);
}

static void run_case(int idx, const test_gold *gold) {
  const vcase *c = &cs[idx];
  vrun r;
  char name[48];
  snprintf(name, sizeof name, "case %d (hq %d d %d, %d seqs)", idx, c->hq, c->d, c->n);
  test_seed(0x51ed270bull * (uint64_t)(idx + 1));
  setup(&r, c, c->n);
  const size_t qn = (size_t)r.T * c->hq * c->d;
  uint16_t *out = malloc(qn * 2 + 2), *out2 = malloc(qn * 2 + 2);
  const int rc = launch(&r, c->n);
  CHECK(rc == 0, "%s: op returned %d", name, rc);
  if (rc) return;
  dget(out, r.dout, qn * 2);
  size_t nan = 0, pairs;
  for (size_t i = 0; i < qn; i++) nan += bf16_nan(out[i]);
  CHECK(nan == 0, "%s: %zu output values not finite or not written", name, nan);
  const double *ref_err = test_gold_get(gold, "ref_err", NULL, NULL, NULL, NULL);
  const double err = error(&r, out, c->ctx, &pairs), ev = ref_err ? ref_err[idx] : -1;
  CHECK(ev > 0, "%s: no golden error", name);
  CHECK(err < 0.03 && err < 1.3 * ev + 2e-3, "%s: error %.3e over %zu (row, head) pairs; limit 3 %% and 1.3 x %.3e + 2e-3", name, err, pairs, ev);
  if (getenv("TEST_VERBOSE")) printf("  %s: error %.3e, golden reference %.3e (%zu pairs)\n", name, err, ev, pairs);
  CHECK(launch(&r, c->n) == 0 && (dget(out2, r.dout, qn * 2), !memcmp(out, out2, qn * 2)), "%s: a second call gives other bits", name);
  free(out); free(out2);
  free_run(&r);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_gold gold;
  if (!test_gold_open(&gold, "attn_verify.gold")) { CHECK(0, "attn_verify.gold missing or unreadable"); return test_end(); }
  // the order of the golden's cases
  add(1, 1, (int[]){8}, (int[]){16344}, 24, 256);
  add(1, 1, (int[]){8}, (int[]){9}, 24, 256);
  add(1, 1, (int[]){2}, (int[]){1024}, 24, 256);
  add(1, 1, (int[]){16}, (int[]){4100}, 24, 256);
  add(1, 1, (int[]){12}, (int[]){700}, 24, 256);
  add(4, 4, (int[]){8, 3, 1, 8}, (int[]){16000, 40, 2000, 900}, 24, 256);
  {
    int ql[32], ctx[32];
    for (int i = 0; i < 32; i++) { ql[i] = 5; ctx[i] = 300 + 97 * i; }
    add(32, 32, ql, ctx, 24, 256);
  }
  add(2, 2, (int[]){8, 8}, (int[]){17, 31000}, 24, 256);
  add(2, 2, (int[]){8, 2}, (int[]){9000, 3000}, 32, 128);
  add(16, 1, (int[]){16}, (int[]){16344}, 24, 256);
  add(8, 1, (int[]){8}, (int[]){12000}, 24, 256);
  add(8, 2, (int[]){5, 3}, (int[]){9000, 4000}, 24, 256);
  add(8, 1, (int[]){8}, (int[]){3000}, 32, 128);
  add(4, 4, (int[]){4, 4, 4, 4}, (int[]){895, 896, 897, 1792}, 24, 256);
  add(4, 4, (int[]){2, 3, 5, 7}, (int[]){2, 3, 5, 7}, 24, 256);
  add(2, 2, (int[]){16, 16}, (int[]){895, 897}, 32, 128);
  for (int q = 2; q <= 16; q++) add(1, 1, (int[]){q}, (int[]){3000 + 7 * q}, 24, 256);
  {
    size_t n, shape[4];
    const char *names = test_gold_get(&gold, "names", &n, shape, NULL, NULL);
    CHECK(names && shape[0] == (size_t)ncs, "the golden has %zu cases, the test %d", names ? shape[0] : 0, ncs);
    if (!names || shape[0] != (size_t)ncs) return test_end();
  }
  for (int i = 0; i < ncs; i++) run_case(i, &gold);
  test_gold_close(&gold);

  // padding must not change the split: one real sequence and seven empty ones give the bits of the sequence alone
  {
    const vcase one = {.n = 1, .ql = {8}, .ctx = {14000}, .hq = 24, .hk = 4, .d = 256};
    vrun r1, r2;
    test_seed(77);
    setup(&r1, &one, 1);
    test_seed(77);
    setup(&r2, &one, 8);
    const size_t qn = (size_t)r1.T * 24 * 256;
    uint16_t *o1 = malloc(qn * 2), *o2 = malloc(qn * 2);
    CHECK(launch(&r1, 1) == 0 && launch(&r2, 8) == 0, "padded batch: op failed");
    dget(o1, r1.dout, qn * 2);
    dget(o2, r2.dout, qn * 2);
    test_same("padded batch (1 real + 7 empty sequences) equals the unpadded one", o1, o2, qn * 2);
  }

  // a row's bits depend on its position and the cache alone: the 8 rows as one sequence, each as a sequence of its own, with 1, 3 and 8 workgroups a KV head, are the same bits
  {
    const vcase one = {.n = 1, .ql = {8}, .ctx = {14000}, .hq = 24, .hk = 4, .d = 256};
    vrun r;
    test_seed(78);
    setup(&r, &one, 1);
    const size_t qn = (size_t)r.T * 24 * 256;
    uint16_t *ref = malloc(qn * 2), *got = malloc(qn * 2);
    CHECK(launch(&r, 1) == 0, "launch-independence: op failed");
    dget(ref, r.dout, qn * 2);
    for (int nseg = 1; nseg <= 32; nseg += nseg == 1 ? 2 : nseg == 8 ? 8 : nseg == 3 ? 5 : 16) {   // 1, 3, 8, 16, 32 (AV_MAXSEG)
      AVArgs a = r.a;
      a.nseg = nseg;
      CHECK(op_attn_verify(&a, 4, 1, (8 * a.gqa + 15) / 16, 256) == 0, "launch-independence: op failed");
      dev_sync();
      dget(got, r.dout, qn * 2);
      char what[96];
      snprintf(what, sizeof what, "8 rows as a sequence with %d workgroups a KV head equal those with 8", nseg);
      test_same(what, ref, got, qn * 2);
    }
    int cu[9], su[8];
    for (int i = 0; i <= 8; i++) cu[i] = i;
    for (int i = 0; i < 8; i++) su[i] = 14000 - 8 + i + 1;
    AVArgs a = r.a;
    a.cu = dput(cu, sizeof cu);
    a.su = dput(su, sizeof su);
    a.sbt = 0;   // one block table for all
    a.nseg = 64;
    CHECK(op_attn_verify(&a, 4, 8, 1, 256) == 0, "launch-independence: op failed");
    dev_sync();
    dget(got, r.dout, qn * 2);
    test_same("8 rows as 8 sequences of their own equal them as one sequence", ref, got, qn * 2);
    free(ref); free(got);
  }

  // rejections: return codes, nothing launched
  {
    const struct { const char *what; int nseg, nw, d, want; } rej[] = {{"0 segments", 0, 1, 256, -1}, {"33 segments", 33, 1, 256, -1}, {"0 waves", 8, 0, 256, -1},
                                                                       {"9 waves", 8, 9, 256, -1}, {"head size 64", 8, 1, 64, -2}};
    for (int i = 0; i < 5; i++) {
      AVArgs a = {.nseg = rej[i].nseg, .maxseg = 1, .seg = 512};
      const int rc = op_attn_verify(&a, 4, 1, rej[i].nw, rej[i].d);
      CHECK(rc == rej[i].want, "%s: returned %d, want %d", rej[i].what, rc, rej[i].want);
    }
  }

  // a recorded launch replayed with other lengths: the segment ranges are derived on the device
  {
    vcase two = {.n = 2, .ql = {8, 8}, .ctx = {5000, 12000}, .hq = 24, .hk = 4, .d = 256};
    vrun r;
    test_seed(99);
    setup(&r, &two, 2);
    CHECK(launch(&r, 2) == 0, "graph: first launch failed");
    CHECK(dev_record_begin() == 0, "graph: record: %s", dev_error());
    CHECK(op_attn_verify(&r.a, 4, 2, (r.mq * r.a.gqa + 15) / 16, 256) == 0, "graph: recorded launch failed");
    dev_graph *g = dev_record_end();
    REQUIRE(g != NULL, "graph: dev_record_end: %s", dev_error());
    const int lens[3][2] = {{5000, 12000}, {4100, 9}, {8, 13000}};
    const size_t qn = (size_t)r.T * 24 * 256;
    uint16_t *out = malloc(qn * 2);
    for (int i = 0; i < 3; i++) {
      dev_upload(r.dsu, lens[i], 8);
      CHECK(dev_replay(g) == 0, "graph: replay failed");
      dev_sync();
      dget(out, r.dout, qn * 2);
      two.ctx[0] = lens[i][0]; two.ctx[1] = lens[i][1];
      size_t pairs;
      const double err = error(&r, out, two.ctx, &pairs);
      CHECK(err < 0.03, "graph replay with contexts %d / %d: error %.3e (limit 3 %%)", lens[i][0], lens[i][1], err);
    }
  }
  return test_end();
}
