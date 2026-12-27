// Inkling's small per-token kernels (kernels/misc.hip) against float64 references of the mathematics on random data, rounding to bf16 exactly where the model's
// module does (a bf16 result is within half a bf16 ulp of the exact one, plus the one rounding the kernel's f32 arithmetic may flip; an f32 result within f32 rounding):
//   op_norm: RMSNorm weighted / unweighted, bf16 / f32 in and out, row strides, per-head value norm, the normed embedding lookup;
//   op_clip: scaled, log-scaled (positions across the floor) and plain L2 clips; op_conv: the static and the dynamic short convolution in chunks of 1 to 30 tokens carrying
//   their state; op_res: the block attention residual with 1, 3 and 4 queries, over bf16 states and an f32 partial state, on the decode (<= 16 rows) and the prefill kernel,
//   and its fused RMSNorm; op_ew: the residual add, the output gate's sigmoid, the logit softcap; op_gate: the message gate; op_stats: the scorer statistics.
#include "model_test.h"
#include "ops.h"

// ---------------------------------------------------------------------------------------------------------------- norms
// y = x / sqrt(mean(x^2) + eps) * w for rows of n values of x (stride ldx), `ids` selecting rows of a table
static double *ref_norm(const double *x, size_t ldx, const double *w, int M, int H, const int *ids, double eps) {
  double *y = malloc((size_t)M * H * 8);
  for (int m = 0; m < M; m++) {
    const double *r = x + (size_t)(ids ? ids[m] : m) * ldx;
    double ss = 0;
    for (int i = 0; i < H; i++) ss += r[i] * r[i];
    const double inv = 1 / sqrt(ss / H + eps);
    for (int i = 0; i < H; i++) y[(size_t)m * H + i] = r[i] * inv * (w ? w[i] : 1);
  }
  return y;
}

static void norms(void) {
  const int H = MODEL_HIDDEN, M = 37, ld = H + 8;
  const int fmts[][2] = {{0, 0}, {1, 0}, {1, 1}};
  for (int f = 0; f < 3; f++) {
    const int xf = fmts[f][0], yf = fmts[f][1];
    float *xv = rand_f32((size_t)M * ld, 3);
    uint16_t *xb = malloc((size_t)M * ld * 2), *w = rand_bf16(H, 1);
    double *xd = malloc((size_t)M * ld * 8);
    for (size_t i = 0; i < (size_t)M * ld; i++) {
      xb[i] = test_bf16(xv[i]);
      xd[i] = xf ? xv[i] : bfd(xb[i]);
    }
    void *dx = xf ? dput(xv, (size_t)M * ld * 4) : dput(xb, (size_t)M * ld * 2), *dy = dput(NULL, (size_t)M * H * 4);
    double *wd = dbl(w, H);
    for (int weighted = 0; weighted < 2; weighted++) {
      NormArgs a = {dx, weighted ? dput(w, H * 2) : NULL, dy, NULL, ld, H, M, H, xf, yf, MODEL_EPS, NULL};
      char what[96];
      snprintf(what, sizeof what, "%sweighted norm, %s -> %s", weighted ? "" : "un", xf ? "f32" : "bf16", yf ? "f32" : "bf16");
      if (!CHECK(op_norm(&a) == 0, "%s: op_norm", what)) continue;
      double *want = ref_norm(xd, ld, weighted ? wd : NULL, M, H, NULL, MODEL_EPS);
      check_dev(what, dy, yf, (size_t)M * H, want, 1e-30, yf ? F32_REL : BF_REL);
      free(want);
    }
  }
  {   // the per-head value norm: rows of 128, unweighted
    const int rows = 40 * 8;
    uint16_t *v = rand_bf16((size_t)rows * 128, 1);
    NormArgs a = {dput(v, (size_t)rows * 256), NULL, dput(NULL, (size_t)rows * 256), NULL, 128, 128, rows, 128, 0, 0, MODEL_EPS, NULL};
    double *vd = dbl(v, (size_t)rows * 128), *want = ref_norm(vd, 128, NULL, rows, 128, NULL, MODEL_EPS);
    CHECK(op_norm(&a) == 0, "value norm: op_norm");
    check_dev("value norm", a.y, 0, (size_t)rows * 128, want, 1e-30, BF_REL);
  }
  {   // the normed embedding lookup: the rows ids[m] of the table, weighted
    uint16_t *table = rand_bf16((size_t)1000 * H, 1), *w = rand_bf16(H, 1);
    const int ids[4] = {5, 0, 999, 5};
    double *td = dbl(table, (size_t)1000 * H), *wd = dbl(w, H), *want = ref_norm(td, H, wd, 4, H, ids, MODEL_EPS);
    NormArgs a = {dput(table, (size_t)1000 * H * 2), dput(w, H * 2), dput(NULL, 4 * (size_t)H * 2), dput(ids, sizeof ids), H, H, 4, H, 0, 0, MODEL_EPS, NULL};
    CHECK(op_norm(&a) == 0, "normed embedding: op_norm");
    check_dev("normed embedding", a.y, 0, 4 * (size_t)H, want, 1e-30, BF_REL);
  }
  {
    NormArgs wide = {NULL, NULL, NULL, NULL, 1, 1, 1, 4097, 0, 0, 0, NULL}, narrow = {NULL, NULL, NULL, NULL, 8, 8, 1, 16, 0, 0, 0, NULL};
    CHECK(op_norm(&wide) == -1, "a row wider than 4096 is rejected");
    CHECK(op_norm(&narrow) == -1, "a stride below the row width is rejected");
  }
}

// ---------------------------------------------------------------------------------------------------------------- clips
// (Log)ScaledL2Clip / L2Clip: x * scale, scaled down to norm thr when longer, rounded to bf16; with logscale, times tau = 1 + alpha log(max((pos + 1) / nfloor, 1)) and rounded again
static void clips(void) {
  const struct { int heads, D; float thr; } shapes[] = {{24, 128, MODEL_QK_CLIP}, {24, 16, MODEL_REL_CLIP}};
  for (int s = 0; s < 2; s++) {
    const int heads = shapes[s].heads, D = shapes[s].D, M = 30, pos0 = 8180, rows = M * heads;   // the positions cross the log scaling floor (8192)
    uint16_t *x = malloc((size_t)rows * D * 2), *scale = malloc((size_t)heads * D * 2);
    for (int r = 0; r < rows; r++)   // alternate rows beyond the threshold and well below it
      for (int d = 0; d < D; d++) x[(size_t)r * D + d] = test_bf16((r % 2 ? 0.3f : 3.0f) * test_normal());
    for (int i = 0; i < heads * D; i++) scale[i] = test_bf16(1 + 0.3f * test_normal());
    void *dx = dput(x, (size_t)rows * D * 2), *dscale = dput(scale, (size_t)heads * D * 2), *dy = dput(NULL, (size_t)rows * D * 2);
    for (int mode = 0; mode < 3; mode++) {   // scaled, log-scaled, plain (no scale)
      ClipArgs a = {dx, mode == 2 ? NULL : dscale, dy, rows, heads, D, mode == 2 ? 0 : pos0, mode == 1, shapes[s].thr, mode == 1 ? MODEL_LOG_ALPHA : 0, mode == 1 ? MODEL_LOG_FLOOR : 1, NULL};
      char what[64];
      snprintf(what, sizeof what, "%s clip, D = %d", mode == 0 ? "scaled" : mode == 1 ? "log-scaled" : "plain", D);
      if (!CHECK(op_clip(&a) == 0, "%s: op_clip", what)) continue;
      double *want = malloc((size_t)rows * D * 8);
      for (int r = 0; r < rows; r++) {
        double v[128], ss = 0;
        for (int d = 0; d < D; d++) {
          v[d] = bfd(x[(size_t)r * D + d]) * (mode == 2 ? 1 : bfd(scale[(r % heads) * D + d]));
          ss += v[d] * v[d];
        }
        const double f = fmin(shapes[s].thr / (sqrt(ss) + 1e-6), 1), tau = 1 + MODEL_LOG_ALPHA * log(fmax((pos0 + r / heads + 1) / (double)MODEL_LOG_FLOOR, 1));
        for (int d = 0; d < D; d++) want[(size_t)r * D + d] = mode == 1 ? rb(v[d] * f) * tau : v[d] * f;
      }
      // the reference keeps the module's rounding between the clip and the log scaling; the kernel's f32 arithmetic may flip it (one more ulp)
      check_dev(what, dy, 0, (size_t)rows * D, want, 1e-30, mode == 1 ? 2 * BF_REL : BF_REL);
      free(want);
    }
  }
  ClipArgs bad = {NULL, NULL, NULL, 7, 24, 128, 0, 0, 1, 0, 1, NULL}, wide = {NULL, NULL, NULL, 24, 24, 129, 0, 0, 1, 0, 1, NULL};
  CHECK(op_clip(&bad) == -1, "rows that are not a multiple of the heads are rejected");
  CHECK(op_clip(&wide) == -1, "a head wider than 128 is rejected");
}

// ---------------------------------------------------------------------------------------------------------------- convolutions
// y[t] = (sum over the four taps + x[t]) / sqrt(5) (static: w [C][4], oldest first) or / 3 (dynamic: w [4][C] by backward distance plus the token's taps dyn [T][C / hd][4]),
// over the current and three previous inputs, which before the chunk come from the state
static void convs(void) {
  const int T = 50, C = 1024, hd = 128, ld = C + 16, ch[][2] = {{0, 1}, {1, 3}, {3, 4}, {4, 20}, {20, 50}};   // chunks of 1, 2, 1, 16 and 30 tokens
  for (int dynamic = 0; dynamic < 2; dynamic++) {
    uint16_t *x = rand_bf16((size_t)(T + 3) * ld, 1), *w = rand_bf16((size_t)4 * C, 0.5f), *dyn = rand_bf16((size_t)T * (C / hd) * 4, 0.3f);
    float *state = malloc(3 * (size_t)C * 4);
    for (int i = 0; i < 3 * C; i++) state[i] = (float)rb(test_normal());   // the history before the first token: three previous inputs, oldest first
    double *want = malloc((size_t)T * C * 8);
    for (int t = 0; t < T; t++)
      for (int c = 0; c < C; c++) {
        double in[4], o = 0;   // in[lag]: the input lag tokens back
        for (int lag = 0; lag < 4; lag++) in[lag] = t - lag >= 0 ? bfd(x[(size_t)(t - lag) * ld + c]) : state[(3 + t - lag) * C + c];
        if (dynamic) {
          for (int lag = 0; lag < 4; lag++) o += in[lag] * (bfd(w[lag * C + c]) + bfd(dyn[((size_t)t * (C / hd) + c / hd) * 4 + lag]));
          want[(size_t)t * C + c] = (o + in[0]) / 3;
        } else {
          for (int lag = 0; lag < 4; lag++) o += in[lag] * bfd(w[(size_t)c * 4 + 3 - lag]);
          want[(size_t)t * C + c] = (o + in[0]) / sqrt(5.0);
        }
      }
    const uint16_t *dx = dput(x, (size_t)T * ld * 2), *dw = dput(w, (size_t)4 * C * 2), *ddyn = dput(dyn, (size_t)T * (C / hd) * 8);
    float *dstate = dput(state, 3 * (size_t)C * 4);
    uint16_t *dy = dput(NULL, (size_t)T * C * 2);
    for (int i = 0; i < 5; i++) {   // each chunk from the previous one's state
      const int a = ch[i][0], b = ch[i][1];
      ConvArgs c = {dx + (size_t)a * ld, dw, dynamic ? ddyn + (size_t)a * (C / hd) * 4 : NULL, dstate, dy + (size_t)a * C, ld, b - a, C, dynamic ? hd : 0, NULL};
      CHECK(op_conv(&c) == 0, "op_conv chunk %d..%d", a, b);
    }
    // an output is a sum of five terms that may cancel: the f32 sum's error (about 3e-7 of the terms, which are about 1) is allowed besides the bf16 rounding
    check_dev(dynamic ? "dynamic convolution" : "static convolution", dy, 0, (size_t)T * C, want, 1e-6, BF_REL);
    float *st = dget(malloc(3 * (size_t)C * 4), dstate, 3 * (size_t)C * 4);
    double wst[3 * 1024];
    for (int j = 0; j < 3; j++)
      for (int c = 0; c < C; c++) wst[j * C + c] = bfd(x[(size_t)(T - 3 + j) * ld + c]);
    test_close(dynamic ? "dynamic convolution state" : "static convolution state", st, wst, 3 * (size_t)C, 0, 0);
  }
  ConvArgs no_taps = {NULL, NULL, NULL, NULL, NULL, 16, 4, 16, 8, NULL}, narrow = {NULL, NULL, NULL, NULL, NULL, 10, 4, 16, 0, NULL};
  CHECK(op_conv(&no_taps) == -1, "a dynamic convolution without taps is rejected");
  CHECK(op_conv(&narrow) == -1, "a row stride below C is rejected");
}

// ---------------------------------------------------------------------------------------------------------------- attention residual
// every state RMS-normalised (no weight), each query's softmax over q . s / sqrt(H), the weighted sum of the normalised states; f32
static void residuals(void) {
  const int H = MODEL_HIDDEN, NS = 4;
  for (int M = 9; M <= 20; M += 11)   // 9 rows: the decode kernel (states in LDS); 20: the prefill kernel
    for (int nq = 1; nq <= 4; nq += nq == 1 ? 2 : 1) {
      uint16_t *blocks[3];
      float *part = rand_f32((size_t)M * H, 3), *q = rand_f32((size_t)nq * H, 0.05f);
      double *xs[NS];
      for (int s = 0; s < NS; s++) {
        xs[s] = malloc((size_t)M * H * 8);
        if (s < 3) blocks[s] = rand_bf16((size_t)M * H, 2);
        for (size_t i = 0; i < (size_t)M * H; i++) xs[s][i] = s < 3 ? bfd(blocks[s][i]) : part[i];
      }
      double *want = malloc((size_t)nq * M * H * 8);
      for (int m = 0; m < M; m++) {
        double xn[NS][2560], p[4][NS];
        for (int s = 0; s < NS; s++) {
          double ss = 0;
          for (int i = 0; i < H; i++) ss += xs[s][(size_t)m * H + i] * xs[s][(size_t)m * H + i];
          for (int i = 0; i < H; i++) xn[s][i] = xs[s][(size_t)m * H + i] / sqrt(ss / H + 1e-6);
        }
        for (int j = 0; j < nq; j++) {
          double mx = -INFINITY, sum = 0;
          for (int s = 0; s < NS; s++) {
            double d = 0;
            for (int i = 0; i < H; i++) d += q[(size_t)j * H + i] * xn[s][i];
            mx = fmax(mx, p[j][s] = d / sqrt((double)H));
          }
          for (int s = 0; s < NS; s++) sum += p[j][s] = exp(p[j][s] - mx);
          for (int i = 0; i < H; i++) {
            double o = 0;
            for (int s = 0; s < NS; s++) o += p[j][s] / sum * xn[s][i];
            want[((size_t)j * M + m) * H + i] = o;
          }
        }
      }
      void *dp = dput(part, (size_t)M * H * 4), *db[3];
      for (int s = 0; s < 3; s++) db[s] = dput(blocks[s], (size_t)M * H * 2);
      float *dy = dput(NULL, (size_t)nq * M * H * 4);
      ResArgs a = {{db[0], db[1], db[2], dp}, dput(q, (size_t)nq * H * 4), dy, {NULL}, NULL, NS, 1 << 3, nq, M, H, MODEL_EPS};
      char what[96];
      snprintf(what, sizeof what, "attention residual, %d rows, %d queries", M, nq);
      if (!CHECK(op_res(&a) == 0, "%s: op_res", what)) continue;
      check_dev(what, dy, 1, (size_t)nq * M * H, want, 2e-6, F32_REL);
      // the fused RMSNorm gives the bits of the result through op_norm with the query's weight
      ResArgs f = a;
      f.y = NULL;
      f.yb = dput(NULL, (size_t)nq * M * H * 2);
      for (int j = 0; j < nq; j++) f.nw[j] = dput(rand_bf16(H, 1), H * 2);
      CHECK(op_res(&f) == 0, "%s: fused op_res", what);
      uint16_t *got = dget(malloc((size_t)nq * M * H * 2), f.yb, (size_t)nq * M * H * 2);
      for (int j = 0; j < nq; j++) {
        NormArgs n = {dy + (size_t)j * M * H, f.nw[j], dput(NULL, (size_t)M * H * 2), NULL, H, H, M, H, 1, 0, MODEL_EPS, NULL};
        CHECK(op_norm(&n) == 0, "%s: op_norm", what);
        char w2[192];
        snprintf(w2, sizeof w2, "%s, query %d: fused RMSNorm equals op_norm", what, j);
        test_same(w2, dget(malloc((size_t)M * H * 2), n.y, (size_t)M * H * 2), got + (size_t)j * M * H, (size_t)M * H * 2);
      }
    }
  ResArgs bad = {{NULL}, NULL, NULL, {NULL}, NULL, 4, 0, 1, 1, 2561, 0};
  CHECK(op_res(&bad) == -1, "a state wider than 2560 is rejected");
}

// ---------------------------------------------------------------------------------------------------------------- elementwise
static void elementwise(void) {
  const int n = 5000;
  float *a32 = rand_f32(n, 1), *lg = rand_f32(n, 40);
  uint16_t *b16 = rand_bf16(n, 1), *g16 = malloc(n * 2);
  double *want = malloc(n * 8);
  for (int i = 0; i < n; i++) g16[i] = test_bf16(a32[i]);
  void *da = dput(a32, n * 4), *db = dput(b16, n * 2), *dg = dput(g16, n * 2), *dy = dput(NULL, n * 4);
  for (int i = 0; i < n; i++) want[i] = a32[i] + bfd(b16[i]);
  EwArgs add = {da, db, dy, n, EW_ADD, 1, 0, 0, 0, 0, 0};
  CHECK(op_ew(&add) == 0, "op_ew add");
  check_dev("residual add (f32 + bf16 -> bf16)", dy, 0, n, want, 1e-30, BF_REL);
  for (int i = 0; i < n; i++) want[i] = bfd(b16[i]) / (1 + exp(-bfd(g16[i])));
  EwArgs gate = {db, dg, dy, n, EW_SIGMOID_GATE, 0, 0, 0, 0, 0, 0};
  CHECK(op_ew(&gate) == 0, "op_ew sigmoid gate");
  check_dev("sigmoid gate (bf16 -> bf16)", dy, 0, n, want, 1e-30, BF_REL);
  for (int i = 0; i < n; i++) want[i] = tanh(rb(lg[i]) / 30) * 30;
  EwArgs cap = {dput(lg, n * 4), NULL, dy, n, EW_SOFTCAP30, 1, 0, 1, 0, 0, 0};
  CHECK(op_ew(&cap) == 0, "op_ew softcap");
  check_dev("logit softcap (f32)", dy, 1, n, want, 1e-6, F32_REL);
  // rows: the head's padded bf16 logits [5][1000] to the vocabulary's width [5][900], softcapped
  uint16_t *pad = rand_bf16(5000, 40);
  for (int i = 0; i < 4500; i++) want[i] = tanh(bfd(pad[i / 900 * 1000 + i % 900]) / 30) * 30;
  EwArgs rows = {dput(pad, 5000 * 2), NULL, dy, 4500, EW_SOFTCAP30, 0, 0, 1, 900, 1000, 900};
  CHECK(op_ew(&rows) == 0, "op_ew softcap of rows");
  check_dev("logit softcap of padded rows (bf16 -> f32)", dy, 1, 4500, want, 1e-6, F32_REL);
  EwArgs bad = {NULL, NULL, NULL, 1, 3, 0, 0, 0, 0, 0, 0};
  CHECK(op_ew(&bad) == -1, "an unknown op is rejected");

  // the message gate: (1 - tanh f) h + tanh g msg, in f32
  const int N = 11 * MODEL_HIDDEN;
  float *f = rand_f32(N, 1), *g = rand_f32(N, 1), *h = rand_f32(N, 2), *msg = rand_f32(N, 2);
  double *wg = malloc((size_t)N * 8);
  for (int i = 0; i < N; i++) wg[i] = (1 - tanh(f[i])) * h[i] + tanh(g[i]) * msg[i];
  GateArgs ga = {dput(f, (size_t)N * 4), dput(g, (size_t)N * 4), dput(h, (size_t)N * 4), dput(msg, (size_t)N * 4), dput(NULL, (size_t)N * 4), N};
  CHECK(op_gate(&ga) == 0, "op_gate");
  check_dev("message gate (f32)", ga.y, 1, (size_t)N, wg, 4e-6, F32_REL);
}

// ---------------------------------------------------------------------------------------------------------------- scorer statistics
// the candidate side of the KL scorer: log p at the reference's 512 head ids, the tail mass outside them, the nll of the next token, the argmax (lowest id on ties), the logsumexp
static void stats(int R, int V, int bf16, const char *what) {
  float *y = rand_f32((size_t)R * V, 4);
  uint16_t *yb = malloc((size_t)R * V * 2);
  if (bf16)
    for (size_t i = 0; i < (size_t)R * V; i++) { yb[i] = test_bf16(y[i]); y[i] = (float)bfd(yb[i]); }
  else {   // a tie for the maximum: the lowest id wins
    float mx = y[0];
    for (int i = 0; i < V; i++) mx = fmaxf(mx, y[i]);
    y[7] = y[9] = mx + 1;
  }
  int *hid = malloc((size_t)R * 512 * 4), *next = malloc((size_t)R * 4);
  int *perm = malloc((size_t)V * 4);
  for (int r = 0; r < R; r++) {
    for (int i = 0; i < V; i++) perm[i] = i;
    for (int i = 0; i < 512; i++) {   // 512 distinct ids: a partial shuffle
      const int j = i + (int)(test_u64() % (uint64_t)(V - i)), t = perm[i];
      perm[i] = perm[j], perm[j] = t;
      hid[r * 512 + i] = perm[i];
    }
    next[r] = (int)(test_u64() % (uint64_t)V);
  }
  StatArgs a = {bf16 ? dput(yb, (size_t)R * V * 2) : dput(y, (size_t)R * V * 4), NULL, NULL, dput(hid, (size_t)R * 512 * 4), dput(next, (size_t)R * 4), dput(NULL, (size_t)R * 512 * 4),
                dput(NULL, (size_t)R * 16), R, V, bf16};
  if (!CHECK(op_stats(&a) == 0, "%s: op_stats", what)) return;
  float *xlp = dget(malloc((size_t)R * 512 * 4), a.xlp, (size_t)R * 512 * 4), *xr = dget(malloc((size_t)R * 16), a.xrows, (size_t)R * 16);
  double *wlp = malloc((size_t)R * 512 * 8), wr[6][4];
  for (int r = 0; r < R; r++) {
    double mx = -INFINITY, z = 0, tail = 0;
    int am = 0;
    for (int i = 0; i < V; i++)
      if (y[(size_t)r * V + i] > mx) mx = y[(size_t)r * V + i], am = i;
    for (int i = 0; i < V; i++) z += exp(y[(size_t)r * V + i] - mx);
    const double lse = mx + log(z);
    unsigned char *head = calloc((size_t)V, 1);
    for (int i = 0; i < 512; i++) head[hid[r * 512 + i]] = 1, wlp[r * 512 + i] = y[(size_t)r * V + hid[r * 512 + i]] - lse;
    for (int i = 0; i < V; i++) tail += head[i] ? 0 : exp(y[(size_t)r * V + i] - lse);
    free(head);
    wr[r][0] = tail, wr[r][1] = lse - y[(size_t)r * V + next[r]], wr[r][2] = am, wr[r][3] = lse;
  }
  char w[96];
  snprintf(w, sizeof w, "%s: log p at the head ids", what);
  test_close(w, xlp, wlp, (size_t)R * 512, 2e-5, 0);
  for (int c = 0; c < 4; c++) {
    double col[6];
    float got[6];
    for (int r = 0; r < R; r++) col[r] = wr[r][c], got[r] = xr[r * 4 + c];
    snprintf(w, sizeof w, "%s: %s", what, c == 0 ? "tail mass" : c == 1 ? "nll of the next token" : c == 2 ? "argmax" : "logsumexp");
    test_close(w, got, col, (size_t)R, c == 0 ? 1e-9 : c == 2 ? 0 : 2e-5, c == 0 ? 1e-4 : 0);
  }
  if (!bf16) CHECK(xr[2] == 7, "a tie for the maximum goes to the lowest id (%g)", xr[2]);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(5);
  norms();
  clips();
  convs();
  residuals();
  elementwise();
  stats(6, 200058, 0, "f32 logits over 200,058 ids");
  stats(4, 248320, 1, "bf16 logits over 248,320 ids");   // the largest vocabulary the kernel takes
  return test_end();
}
