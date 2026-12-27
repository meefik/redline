// The GDN prefill front end (gdn_conv: causal conv1d width 4 + SiLU, q / k / v split, q / k l2norm, the gates g and beta; tiles of 32 / 64 / 128 tokens) and its
// conv-state update (conv_state).
// - gdn_conv against a float64 reference of the mathematics (q, k within one bf16 step of the l2-normalised conv output, v likewise, g and beta to float rounding) and, on
//   small shapes, against goldens of the Triton path (gdn_conv_*.gold) for what depends on its rounding: v, beta and the conv states bit-identical (SHA-256).
//   Varlen batches with 1-token sequences, with and without a conv state, a null (0) and a pad (-1) cache index, one long sequence; every tile size; with and without a
//   bias; g or e^g; mixed_qkv a column slice of a wider row, a / b strided views; Qwen3.8's (16 q / k, 48 v) and Qwen4's (16, 32) head counts
//   next to the golden shapes (4 q / k, 14 v: two blocks of heads, the second half idle).
// - conv_state against an exact reference: the new state is the sum x + old state of each slot in fp32, rounded once to bf16, bit for bit; dim 1 .. 10240 (odd, past a
//   512 block), empty and 1-token sequences, null / pad slots, strided index tensors, a transposed state view.
// - inputs the kernels cannot take are rejected (a tile size not 32 / 64 / 128; conv_state dim 0).
#include "gdn.h"
#include "layer_test.h"

#define HD 128

typedef struct {
  const char *name;
  int H, HV, nl, lens[8], hinit[8], cidx[8];
  int g_exp, bias, bt, seed;   // bt 0: every tile size
} Case;
// golden cases (a small head count: two blocks of 16 heads, the second half idle), then Qwen3.8's and Qwen4's head counts; mixed_qkv a slice of a wider row, as the qkvz projection's
static const Case cases[] = {
  {"c0", 4, 14, 5, {300, 100, 64, 1, 70}, {1, 0, 1, 1, 1}, {1, 2, 0, 3, 4}, 0, 0, 0, 1},
  {"c1", 4, 14, 6, {1, 2, 3, 63, 65, 129}, {1, 1, 1, 0, 1, 1}, {1, 2, 3, 4, 5, 6}, 1, 1, 0, 2},
  {"c2", 4, 14, 6, {1, 2, 3, 63, 65, 129}, {1, 1, 1, 0, 1, 1}, {1, 2, 3, 4, -1, 6}, 0, 0, 0, 3},
  {"c3", 4, 14, 1, {512}, {0}, {1}, 0, 0, 0, 4},
  {"q0", 16, 48, 7, {1, 2, 3, 63, 65, 129, 700}, {1, 1, 1, 0, 1, 1, 1}, {1, 2, 3, 4, 5, 6, 7}, 0, 0, 32, 11},
  {"q1", 16, 48, 6, {1, 2, 3, 63, 65, 129}, {1, 1, 1, 0, 1, 1}, {1, 2, 3, 4, -1, 6}, 1, 1, 64, 12},
  {"q2", 16, 48, 1, {1500}, {0}, {1}, 0, 0, 128, 13},
  {"w0", 16, 32, 7, {1, 2, 3, 63, 65, 129, 700}, {1, 1, 1, 0, 1, 1, 1}, {1, 2, 3, 4, 5, 6, 7}, 0, 0, 32, 14},
  {"w1", 16, 32, 6, {1, 2, 3, 63, 65, 129}, {1, 1, 1, 0, 1, 1}, {1, 2, 3, 4, -1, 6}, 1, 1, 64, 15},
  {"w2", 16, 32, 1, {1500}, {0}, {1}, 0, 0, 128, 16},
};

typedef struct {
  const Case *c;
  int L, n, dim, wide;
  int cu[9];
  uint16_t *qkvz, *ba, *w, *bias, *cs0, *alog, *dtb;   // (L, wide), (L, 2 HV): b then a, (dim, 4), (dim) or NULL, (8, dim, 3), (HV), (HV)

} ConvIn;

static ConvIn conv_inputs(const Case *c) {
  ConvIn d = {c, 0, c->nl, 2 * c->H * HD + c->HV * HD, 0, {0}, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < d.n; i++) d.cu[i + 1] = d.cu[i] + c->lens[i];
  d.L = d.cu[d.n];
  d.wide = d.dim + c->HV * HD;
  const size_t s = (size_t)c->seed * 100, L = (size_t)d.L, dim = (size_t)d.dim, HV = (size_t)c->HV;
  float *f = det_n(s, L * (size_t)d.wide);
  d.qkvz = bf16_of(f, L * (size_t)d.wide, 1);
  free(f);
  f = det_n(s + 1, L * 2 * HV);
  d.ba = bf16_of(f, L * 2 * HV, 1);
  free(f);
  f = det_n(s + 2, dim * 4);
  d.w = bf16_of(f, dim * 4, 0.5f);
  free(f);
  if (c->bias) {
    f = det_n(s + 3, dim);
    d.bias = bf16_of(f, dim, 1);
    free(f);
  }
  f = det_n(s + 4, 8 * dim * 3);
  d.cs0 = bf16_of(f, 8 * dim * 3, 1);
  free(f);
  f = det_n(s + 5, HV);
  d.alog = bf16_of(f, HV, 1);
  free(f);
  f = det_n(s + 6, HV);
  d.dtb = bf16_of(f, HV, 1);
  free(f);
  return d;
}

// exact new conv states: the last three conv inputs (the older ones from the old state), the slots of null / pad indices untouched, the sum x + old state rounded once
// to bf16. out starts as a copy of cs0 (lines, dim, 3).
static void state_ref(uint16_t *out, const uint16_t *cs0, const uint16_t *x, long sx, int nseq, const int *cu, const int *ci, const uint8_t *hi, long dim) {
  for (int n = 0; n < nseq; n++) {
    if (ci[n] == 0 || ci[n] == -1) continue;
    const long s = cu[n], ln = cu[n + 1] - cu[n];
    for (int p = 0; p < 3; p++)
      for (long c = 0; c < dim; c++) {
        const long idx = ln - 3 + p, at = ((long)ci[n] * dim + c) * 3;
        const float xv = idx >= 0 ? test_f32_of_bf16(x[(s + idx) * sx + c]) : 0.0f;
        const float sv = idx < 0 && hi[n] ? test_f32_of_bf16(cs0[at + p + ln]) : 0.0f;
        out[at + p] = test_bf16(xv + sv);
      }
  }
}

// float64 reference of the front end: q, k (L, H, HD), v (L, HV, HD), g, beta (L, HV)
static void conv_ref(const ConvIn *d, double *q, double *k, double *v, double *g, double *beta) {
  const Case *c = d->c;
  const size_t L = (size_t)d->L, dim = (size_t)d->dim, H = (size_t)c->H, HV = (size_t)c->HV;
  double *ys = malloc(L * dim * 8);
  for (int n = 0; n < d->n; n++) {
    const int ci = c->cidx[n], s = d->cu[n], e = d->cu[n + 1];
    const int st = c->hinit[n] && ci != 0 && ci != -1;
    for (int t = s; t < e; t++)
      for (size_t ch = 0; ch < dim; ch++) {
        double acc = d->bias ? bfd(d->bias[ch]) : 0;
        for (int j = 0; j < 4; j++) {
          const int row = t - s + j - 3;   // the conv input j taps back from this token
          const double xv = row >= 0 ? bfd(d->qkvz[(size_t)(s + row) * (size_t)d->wide + ch]) : st ? bfd(d->cs0[((size_t)ci * dim + ch) * 3 + (size_t)(row + 3)]) : 0;
          acc += xv * bfd(d->w[ch * 4 + (size_t)j]);
        }
        ys[(size_t)t * dim + ch] = acc / (1 + exp(-acc));
      }
  }
  for (size_t t = 0; t < L; t++) {
    for (int part = 0; part < 2; part++)   // q then k: l2norm per head
      for (size_t h = 0; h < H; h++) {
        const double *y = ys + t * dim + ((size_t)part * H + h) * HD;
        double ss = 1e-6;
        for (int i = 0; i < HD; i++) ss += y[i] * y[i];
        for (int i = 0; i < HD; i++) (part ? k : q)[(t * H + h) * HD + (size_t)i] = y[i] / sqrt(ss);
      }
    memcpy(v + t * HV * HD, ys + t * dim + 2 * H * HD, HV * HD * 8);
    for (size_t h = 0; h < HV; h++) {
      const double av = (double)(test_f32_of_bf16(d->ba[t * 2 * HV + HV + h]) + test_f32_of_bf16(d->dtb[h])), sp = av > 20 ? av : log1p(exp(fmin(av, 20)));
      const double gg = -exp((double)test_f32_of_bf16(d->alog[h])) * sp;
      g[t * HV + h] = c->g_exp ? exp(gg) : gg;
      beta[t * HV + h] = 1 / (1 + exp(-bfd(d->ba[t * 2 * HV + h])));
    }
  }
  free(ys);
}

// one bf16 step at most from the reference, and at most 2e-4 of the elements more than half a step away
static void within_step(const char *what, const uint16_t *got, const double *ref, size_t n) {
  size_t off = 0, worst = 0;
  double excess = -1;
  for (size_t i = 0; i < n; i++) {
    const double err = fabs(bfd(got[i]) - ref[i]), e = err - (0x1p-7 * fabs(ref[i]) + 1e-5);
    if (e > excess || isnan(err)) { excess = isnan(err) ? INFINITY : e; worst = i; }
    off += err > 0x1p-8 * fabs(ref[i]) * 1.05 + 1e-5;
  }
  CHECK(excess <= 0, "%s: %zu values within one bf16 step (worst [%zu]: %g, want %g)", what, n, worst, bfd(got[worst]), ref[worst]);
  CHECK((double)off <= 2e-4 * (double)n, "%s: %zu of %zu values more than half a step off", what, off, n);
}

static void run_conv(const ConvIn *d, int bt, uint16_t *q, uint16_t *k, uint16_t *v, float *g, float *beta, uint16_t *cs) {
  const Case *c = d->c;
  const size_t L = (size_t)d->L, dim = (size_t)d->dim, H = (size_t)c->H, HV = (size_t)c->HV;
  uint8_t hi[8];
  int ci[8];
  for (int i = 0; i < d->n; i++) { hi[i] = (uint8_t)c->hinit[i]; ci[i] = c->cidx[i]; }
  uint16_t *dx = dput(d->qkvz, L * (size_t)d->wide * 2), *dba = dput(d->ba, L * 2 * HV * 2), *dw = dput(d->w, dim * 8), *dbias = d->bias ? dput(d->bias, dim * 2) : NULL;
  uint16_t *dcs = dput(d->cs0, 8 * dim * 6), *dtb = dput(d->dtb, HV * 2), *dq = dput(NULL, L * H * HD * 2), *dk = dput(NULL, L * H * HD * 2), *dv = dput(NULL, L * HV * HD * 2);
  uint16_t *dalog = dput(d->alog, HV * 2);
  void *dci = dput(ci, 4 * (size_t)d->n), *dhi = dput(hi, (size_t)d->n), *dcu = dput(d->cu, 4 * (size_t)d->n + 4);
  float *dg = dput(NULL, L * HV * 4), *dbeta = dput(NULL, L * HV * 4);
  const GCArgs a = {dx, d->wide, dw, dbias, dcs, (long)dim * 3, 3, 1, dci, dhi, dcu, dba + HV, (long)(2 * HV), dba, (long)(2 * HV), dalog, dtb, dq, dk, dv, dg, dbeta,
                    d->L, d->n, c->H, c->HV, 0, -1, c->g_exp};
  MUST0(op_gdn_conv(&a, bt));
  const CSArgs s = {dx, d->wide, dcs, (long)dim * 3, 3, 1, dci, dhi, dcu, (long)dim, 1, 1, 1, d->n, 0, -1};
  MUST0(op_conv_state(&s));
  dget(q, dq, L * H * HD * 2);
  dget(k, dk, L * H * HD * 2);
  dget(v, dv, L * HV * HD * 2);
  dget(g, dg, L * HV * 4);
  dget(beta, dbeta, L * HV * 4);
  dget(cs, dcs, 8 * dim * 6);
  FREE_ALL(dev_free, dx, dba, dw, dbias, dcs, dtb, dq, dk, dv, dalog, dci, dhi, dcu, dg, dbeta);
}

static void conv_case(const Case *c) {
  ConvIn d = conv_inputs(c);
  const size_t L = (size_t)d.L, dim = (size_t)d.dim, H = (size_t)c->H, HV = (size_t)c->HV;
  double *rq = malloc(L * H * HD * 8), *rk = malloc(L * H * HD * 8), *rv = malloc(L * HV * HD * 8), *rg = malloc(L * HV * 8), *rb = malloc(L * HV * 8);
  conv_ref(&d, rq, rk, rv, rg, rb);
  uint8_t hi[8];
  int ci[8];
  for (int i = 0; i < d.n; i++) { hi[i] = (uint8_t)c->hinit[i]; ci[i] = c->cidx[i]; }
  uint16_t *cs_want = malloc(8 * dim * 6);
  memcpy(cs_want, d.cs0, 8 * dim * 6);
  state_ref(cs_want, d.cs0, d.qkvz, d.wide, d.n, d.cu, ci, hi, (long)dim);
  test_gold gold;
  char file[32];
  snprintf(file, sizeof file, "gdn_conv_%s.gold", c->name);
  const int have_gold = test_gold_open(&gold, file);
  CHECK(have_gold || c->bt, "%s: golden file", c->name);
  uint16_t *q = malloc(L * H * HD * 2), *k = malloc(L * H * HD * 2), *v = malloc(L * HV * HD * 2), *cs = malloc(8 * dim * 6);
  float *g = malloc(L * HV * 4), *beta = malloc(L * HV * 4);
  for (int bt = 32; bt <= 128; bt *= 2) {
    if (c->bt && c->bt != bt) continue;
    char what[64];
    snprintf(what, sizeof what, "%s tile %d", c->name, bt);
    run_conv(&d, bt, q, k, v, g, beta, cs);
    char w2[96];
    snprintf(w2, sizeof w2, "%s q", what);
    within_step(w2, q, rq, L * H * HD);
    snprintf(w2, sizeof w2, "%s k", what);
    within_step(w2, k, rk, L * H * HD);
    snprintf(w2, sizeof w2, "%s v", what);
    within_step(w2, v, rv, L * HV * HD);
    double grel = 0, brel = 0;
    for (size_t i = 0; i < L * HV; i++) {
      grel = test_max(grel, fabs(g[i] - rg[i]) / fmax(fabs(rg[i]), 1e-30));
      brel = test_max(brel, fabs(beta[i] - rb[i]) / fmax(fabs(rb[i]), 1e-30));
    }
    CHECK(grel < 2e-5 && brel < 2e-5, "%s: gates against the reference: g relative error %.1e, beta %.1e", what, grel, brel);
    test_same(what, cs, cs_want, 8 * dim * 6);
    if (!have_gold) continue;
    same_sha(what, v, L * HV * HD * 2, test_gold_get(&gold, "v", NULL, NULL, NULL, NULL));
    same_sha(what, beta, L * HV * 4, test_gold_get(&gold, "beta", NULL, NULL, NULL, NULL));
    same_sha(what, cs, 8 * dim * 6, test_gold_get(&gold, "cs", NULL, NULL, NULL, NULL));
  }
  if (have_gold) test_gold_close(&gold);
  FREE_ALL(free, d.qkvz, d.ba, d.w, d.bias, d.cs0, d.alog, d.dtb, rq, rk, rv, rg, rb, cs_want, q, k, v, cs, g, beta);
}

// ---- conv_state
static const int cs_lens[5][6] = {{1}, {2, 3}, {1500, 100, 1, 64}, {0, 5, 0, 1}, {3, 3, 3, 2, 1, 7}};
static const int cs_nseq[5] = {1, 2, 4, 4, 6};

static float rnd2(void) { return (float)((int)(test_u64() >> 40) - 8388608) / 4194304.0f; }   // [-2, 2), cheap

static void conv_state_sweep(void) {
  static const int dims[5] = {6144, 10240, 8200, 100, 1};
  test_seed(1000);
  for (int di = 0; di < 5; di++)
    for (int li = 0; li < 5; li++) {
      const int n = cs_nseq[li], dim = dims[di];
      int cu[8] = {0}, ci[6] = {1, 2, 3, 4, 5, 6};
      for (int i = 0; i < n; i++) cu[i + 1] = cu[i] + cs_lens[li][i];
      const int L = cu[n], rows = L > 0 ? L : 1, sx = dim + 16;
      if (n > 2) ci[1] = 0;    // the null slot
      if (n > 3) ci[3] = -1;   // the pad id
      const size_t xe = (size_t)rows * (size_t)sx, se = (size_t)(n + 3) * (size_t)dim * 3;
      uint16_t *x = malloc(xe * 2), *cs0 = malloc(se * 2), *want = malloc(se * 2);
      for (size_t i = 0; i < xe; i++) x[i] = test_bf16(rnd2());
      for (size_t i = 0; i < se; i++) cs0[i] = test_bf16(i % 3 == 0 && test_uniform() < 0.01 ? -0.0f : rnd2() / 2);   // -0 states: the sum with the zero partner makes +0
      uint8_t hi[6];
      for (int i = 0; i < n; i++) hi[i] = test_uniform() < 0.6;
      memcpy(want, cs0, se * 2);
      state_ref(want, cs0, x, sx, n, cu, ci, hi, dim);
      uint16_t *dx = dput(x, xe * 2), *dcs = dput(cs0, se * 2);
      void *dci = dput(ci, 4 * (size_t)n), *dhi = dput(hi, (size_t)n), *dcu = dput(cu, 4 * (size_t)n + 4);
      const CSArgs a = {dx, sx, dcs, 3L * dim, 3, 1, dci, dhi, dcu, dim, 1, 1, 1, n, 0, -1};
      MUST0(op_conv_state(&a));
      char what[96];
      snprintf(what, sizeof what, "conv_state dim %d lengths of %d sequences from %d", dim, n, cs_lens[li][0]);
      void *got = dget(malloc(se * 2), dcs, se * 2);
      test_same(what, got, want, se * 2);
      FREE_ALL(free, x, cs0, want, got);
      FREE_ALL(dev_free, dx, dcs, dci, dhi, dcu);
    }
}

// a transposed state view, strided index tensors
static void conv_state_variants(void) {
  enum { n = 6, dim = 300, L = 62, sx = dim + 8, lines = 10 };
  static const int lens[n] = {3, 40, 1, 7, 2, 9}, ci[n] = {5, 3, 1, 8, 2, 6};
  static const uint8_t hi[n] = {1, 0, 1, 1, 0, 1};
  test_seed(2000);
  for (int variant = 0; variant < 2; variant++) {
    int cu[n + 1] = {0};
    for (int i = 0; i < n; i++) cu[i + 1] = cu[i] + lens[i];
    uint16_t *x = malloc((size_t)L * sx * 2), *cs0 = malloc((size_t)lines * dim * 6), *want = malloc((size_t)lines * dim * 6);
    for (size_t i = 0; i < (size_t)L * sx; i++) x[i] = test_bf16(test_normal());
    for (size_t i = 0; i < (size_t)lines * dim * 3; i++) cs0[i] = test_bf16(test_normal());
    memcpy(want, cs0, (size_t)lines * dim * 6);
    state_ref(want, cs0, x, sx, n, cu, ci, hi, dim);
    // variant 0: the buffer is (lines, 3, dim), viewed as (lines, dim, 3)
    uint16_t *buf = malloc((size_t)lines * dim * 6);
    for (int l = 0; l < lines; l++)
      for (int c = 0; c < dim; c++)
        for (int p = 0; p < 3; p++) buf[((size_t)l * 3 + (size_t)p) * dim + (size_t)c] = cs0[((size_t)l * dim + (size_t)c) * 3 + (size_t)p];
    void *dci = dput(ci, sizeof ci), *dhi = dput(hi, sizeof hi), *dcu = dput(cu, sizeof cu);
    void *dxp = dput(x, (size_t)L * sx * 2), *dcsp = dput(variant == 0 ? buf : cs0, (size_t)lines * dim * 6);
    CSArgs a = {dxp, sx, dcsp, 3L * dim, 3, 1, NULL, NULL, NULL, dim, 1, 1, 1, n, 0, -1};
    if (variant == 0) { a.cs_dim = 1; a.cs_tok = dim; }
    if (variant == 1) {   // strided index columns, as a block table column: 5 ints / 3 bytes per row
      int tab[n * 5] = {0};
      uint8_t h2[n * 3] = {0};
      for (int i = 0; i < n; i++) { tab[i * 5] = ci[i]; h2[i * 3] = hi[i]; }
      dci = dput(tab, sizeof tab);
      dhi = dput(h2, sizeof h2);
      a.ci_st = 5;
      a.hi_st = 3;
    }
    a.ci = dci; a.hi = dhi; a.cu = dcu;
    MUST0(op_conv_state(&a));
    uint16_t *got = dget(malloc((size_t)lines * dim * 6), dcsp, (size_t)lines * dim * 6);
    if (variant == 0) {
      uint16_t *t = malloc((size_t)lines * dim * 6);
      for (int l = 0; l < lines; l++)
        for (int c = 0; c < dim; c++)
          for (int p = 0; p < 3; p++) t[((size_t)l * dim + (size_t)c) * 3 + (size_t)p] = got[((size_t)l * 3 + (size_t)p) * dim + (size_t)c];
      free(got);
      got = t;
    }
    char what[48];
    snprintf(what, sizeof what, "conv_state variant %d", variant);
    test_same(what, got, want, (size_t)lines * dim * 6);
    FREE_ALL(free, x, cs0, want, buf, got);
    FREE_ALL(dev_free, dxp, dcsp, dci, dhi, dcu);
  }
}

// inputs the kernels cannot take
static void rejections(void) {
  enum { H = 4, HV = 14, L = 64, dim = 2 * H * HD + HV * HD };
  const int ci = 1, cu[2] = {0, L};
  const uint8_t hi = 0;
  uint16_t *dx = dput(NULL, (size_t)L * dim * 2), *dw = dput(NULL, (size_t)dim * 8), *dcs = dput(NULL, 2 * (size_t)dim * 6), *dba = dput(NULL, (size_t)L * 2 * HV * 2);
  uint16_t *dalog = dput(NULL, HV * 2), *dq = dput(NULL, (size_t)L * H * HD * 2), *dk = dput(NULL, (size_t)L * H * HD * 2), *dv = dput(NULL, (size_t)L * HV * HD * 2);
  float *dg = dput(NULL, L * HV * 4), *db = dput(NULL, L * HV * 4);
  void *dci = dput(&ci, 4), *dhi = dput(&hi, 1), *dcu = dput(cu, 8);
  const GCArgs a = {dx, dim, dw, NULL, dcs, 3L * dim, 3, 1, dci, dhi, dcu, dba + HV, 2 * HV, dba, 2 * HV, dalog, dalog, dq, dk, dv, dg, db, L, 1, H, HV, 0, -1, 0};
  CHECK(op_gdn_conv(&a, 64) == 0, "gdn_conv accepts a valid call");
  static const int bad_bt[] = {0, 16, 48, 256};
  for (int i = 0; i < 4; i++) CHECK(op_gdn_conv(&a, bad_bt[i]) != 0, "gdn_conv rejects tile %d", bad_bt[i]);
  const CSArgs s = {dx, dim, dcs, 3L * dim, 3, 1, dci, dhi, dcu, dim, 1, 1, 1, 1, 0, -1};
  CHECK(op_conv_state(&s) == 0, "conv_state accepts a valid call");
  CSArgs b = s;
  b.dim = 0;
  CHECK(op_conv_state(&b) != 0, "conv_state rejects dim 0");
  dev_sync();
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) conv_case(&cases[i]);
  conv_state_sweep();
  conv_state_variants();
  rejections();
  return test_end();
}
