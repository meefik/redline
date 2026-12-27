// The decode step of the GDN layers (conv_update, gdn_decode) and the drafted-decode verify kernels (conv_spec, gdn_spec, conv_flush; the arithmetic of both is
// gdn_row.h's), at Qwen3.8's width: 16 q / k heads, 48 v heads, K = V = 128, a conv width of 10240, the recurrent state fp16.
// - conv_update against a reference (each bf16 x bf16 product rounded toward zero, summed in fp32 in tap order, SiLU; at most 2e-3 of the outputs one bf16 step off because
//   of the exp), the new state exactly [tap 1, tap 2, x], and against a golden of the Triton causal_conv1d_update (gdn_decode.gold): outputs and states bit-identical
//   (SHA-256), 20 trials.
// - gdn_decode against a float64 gated delta rule on the fp16 state (the state after the step within one fp16 step, o within one bf16 step), and a golden of the packed
//   Triton decode (o and the state rows of v heads 0 and 47, 3 trials): max |d o| < 2e-2, max |d state| < 2e-3 (the Triton reduction order is compiler-defined).
// - the verify step's claim, for M = 2, 8, 16 verify tokens and n = 0, 1, 2, 3, 4, M accepted (and several layers at once): conv_spec + gdn_spec (forward, state
//   untouched) give the outputs of M sequential conv_update + gdn_decode steps bit for bit; conv_flush + gdn_spec (store) after n tokens give the conv window and the
//   recurrent state of n sequential steps bit for bit, for per-layer strides and per-layer a_log / dt_bias pointer tables (the flush of all layers in one launch), the
//   count from a device scalar or a constant, forward rows past a constant count untouched. Gate classes: both softplus branches (a + dt_bias past 20), large and tiny
//   e^g, x of two scales; several drafted steps in a row, each flushing a different n into the live state, as the serving loop does.
// - inputs the kernels cannot take are rejected.
#include "gdn.h"
#include "layer_test.h"

#define DIM 10240
#define LDX 16384
#define SSM (48 * 128 * 128)
#define OW 6144   // 48 heads x 128

typedef struct { uint16_t *x, *conv, *state, *w, *ba, *alog, *dtb, *ssm; } Dec;   // (M, LDX), (M, DIM), (DIM, 3), (DIM, 4), (M, 96), (48), (48), (48, 128, 128) fp16

static uint16_t *bf_n(uint64_t seed, size_t n, float scale) {
  float *f = det_n(seed, n);
  uint16_t *h = bf16_of(f, n, scale);
  free(f);
  return h;
}
static Dec decode_inputs(int seed, int M, float ba_scale) {
  const uint64_t s = (uint64_t)seed * 100;
  float *f = det_n(s + 7, SSM);
  Dec d = {bf_n(s, (size_t)M * LDX, 1.0f + 2.0f * (float)(seed % 2)), bf_n(s + 1, (size_t)M * DIM, 2), bf_n(s + 2, DIM * 3, 1), bf_n(s + 3, DIM * 4, 0.4f),
           bf_n(s + 4, (size_t)M * 96, ba_scale), bf_n(s + 5, 48, 0.5f), bf_n(s + 6, 48, 0.5f), fp16_of(f, SSM, 0.3f)};
  free(f);
  return d;
}
static void free_dec(Dec *d) { FREE_ALL(free, d->x, d->conv, d->state, d->w, d->ba, d->alog, d->dtb, d->ssm); }

// n bytes of device memory equal the host's
static void same_dev(const char *what, const void *dev, const void *want, size_t n) {
  void *got = dget(malloc(n), dev, n);
  test_same(what, got, want, n);
  free(got);
}

static float trunc_bf16(float x) { uint32_t u; memcpy(&u, &x, 4); u &= 0xffff0000u; memcpy(&x, &u, 4); return x; }

static void conv_update_trials(void) {
  test_gold gold;
  if (!CHECK(test_gold_open(&gold, "gdn_decode.gold"), "golden file")) return;
  const uint8_t *gout = test_gold_get(&gold, "conv_out", NULL, NULL, NULL, NULL), *gst = test_gold_get(&gold, "conv_state", NULL, NULL, NULL, NULL);
  for (int trial = 0; trial < 20; trial++) {
    Dec d = decode_inputs(trial + 1, 1, 1.5f);
    uint16_t *x = d.x, *dx = dput(x, DIM * 2), *dw = dput(d.w, DIM * 8), *dst = dput(d.state, DIM * 6), *dout = dput(NULL, DIM * 2), out[DIM], st[DIM * 3], ref[DIM], want_st[DIM * 3];
    MUST0(op_conv_update(dx, dw, dst, dout, DIM));
    dget(out, dout, DIM * 2);
    dget(st, dst, DIM * 6);
    size_t off = 0;
    double mx = 0, rmx = 0;
    for (int c = 0; c < DIM; c++) {
      const uint16_t *s = d.state + c * 3, *w = d.w + c * 4;
      float acc = trunc_bf16(test_f32_of_bf16(s[0]) * test_f32_of_bf16(w[0])) + trunc_bf16(test_f32_of_bf16(s[1]) * test_f32_of_bf16(w[1]));
      acc = acc + trunc_bf16(test_f32_of_bf16(s[2]) * test_f32_of_bf16(w[2]));
      acc = acc + trunc_bf16(test_f32_of_bf16(x[c]) * test_f32_of_bf16(w[3]));
      ref[c] = test_bf16((float)((double)acc / (1 + exp(-(double)acc))));
      off += out[c] != ref[c];
      mx = test_max(mx, fabs(bfd(out[c]) - bfd(ref[c])));
      rmx = fmax(rmx, fabs(bfd(ref[c])));
      want_st[c * 3] = s[1]; want_st[c * 3 + 1] = s[2]; want_st[c * 3 + 2] = x[c];
    }
    CHECK((double)off < 2e-3 * DIM && mx <= 0x1p-7 * rmx, "conv_update trial %d: %zu outputs off the reference, largest difference %g", trial, off, mx);
    test_same("conv_update state", st, want_st, sizeof st);
    same_sha("conv_update output", out, DIM * 2, gout + 32 * trial);
    same_sha("conv_update state", st, DIM * 6, gst + 32 * trial);
    FREE_ALL(dev_free, dx, dw, dst, dout);
    free_dec(&d);
  }
  test_gold_close(&gold);
}

// float64 gated delta rule for one token of Dec d (token t): o (48, 128) and the new state
static void gdn_ref(const Dec *d, int t, double *o, double *S) {
  double q[16][128], k[16][128];
  for (int h = 0; h < 16; h++) {
    double sq = 1e-6, sk = 1e-6;
    for (int i = 0; i < 128; i++) { q[h][i] = bfd(d->conv[(size_t)t * DIM + (size_t)h * 128 + (size_t)i]); k[h][i] = bfd(d->conv[(size_t)t * DIM + 2048 + (size_t)h * 128 + (size_t)i]); sq += q[h][i] * q[h][i]; sk += k[h][i] * k[h][i]; }
    for (int i = 0; i < 128; i++) { q[h][i] = q[h][i] / sqrt(sq) / sqrt(128.0); k[h][i] /= sqrt(sk); }
  }
  for (int h = 0; h < 48; h++) {
    const double x = (double)(test_f32_of_bf16(d->ba[(size_t)t * 96 + 48 + (size_t)h]) + test_f32_of_bf16(d->dtb[h])), sp = x <= 20 ? log1p(exp(fmin(x, 20))) : x;
    const double e = exp(-exp(bfd(d->alog[h])) * sp), beta = 1 / (1 + exp(-bfd(d->ba[(size_t)t * 96 + (size_t)h])));
    for (int vi = 0; vi < 128; vi++) {
      double *row = S + ((size_t)h * 128 + (size_t)vi) * 128, dot = 0, od = 0;
      for (int i = 0; i < 128; i++) { row[i] = test_f32_of_fp16(d->ssm[((size_t)h * 128 + (size_t)vi) * 128 + (size_t)i]) * e; dot += row[i] * k[h / 3][i]; }
      const double u = (bfd(d->conv[(size_t)t * DIM + 4096 + (size_t)h * 128 + (size_t)vi]) - dot) * beta;
      for (int i = 0; i < 128; i++) { row[i] += u * k[h / 3][i]; od += row[i] * q[h / 3][i]; }
      o[h * 128 + vi] = od;
    }
  }
}

static void gdn_decode_trials(void) {
  test_gold gold;
  if (!CHECK(test_gold_open(&gold, "gdn_decode.gold"), "golden file")) return;
  const uint16_t *gold_o = test_gold_get(&gold, "o", NULL, NULL, NULL, NULL), *gold_s = test_gold_get(&gold, "state", NULL, NULL, NULL, NULL);
  double *ro = malloc(OW * 8), *rS = malloc((size_t)SSM * 8);
  uint16_t *o = malloc(OW * 2), *st = malloc((size_t)SSM * 2);
  for (int trial = 0; trial < 10; trial++) {
    Dec d = decode_inputs(trial + 31, 1, 1.5f);
    void *dconv = dput(d.conv, DIM * 2), *dba = dput(d.ba, 192), *dal = dput(d.alog, 96), *ddt = dput(d.dtb, 96), *dss = dput(d.ssm, (size_t)SSM * 2), *dout = dput(NULL, OW * 2);
    MUST0(op_gdn_decode(dconv, dba, dal, ddt, dss, dout));
    dget(o, dout, OW * 2);
    dget(st, dss, (size_t)SSM * 2);
    gdn_ref(&d, 0, ro, rS);
    double e_o = 0, e_s = 0;
    for (int i = 0; i < OW; i++) e_o = test_max(e_o, fabs(bfd(o[i]) - ro[i]) - 0x1p-7 * fabs(ro[i]));
    for (size_t i = 0; i < SSM; i++) e_s = test_max(e_s, fabs((double)test_f32_of_fp16(st[i]) - rS[i]) - 0x1p-10 * fabs(rS[i]));
    CHECK(e_o <= 1e-3, "gdn_decode trial %d: o beyond one bf16 step + 1e-3 of the reference by %g", trial, e_o);
    CHECK(e_s <= 1e-5, "gdn_decode trial %d: state beyond one fp16 step + 1e-5 of the reference by %g", trial, e_s);
    if (trial < 3) {   // the golden of the packed Triton decode: o, and the state rows of v heads 0 and 47
      double d_o = 0, d_s = 0;
      for (int i = 0; i < OW; i++) d_o = test_max(d_o, fabs(bfd(o[i]) - bfd(gold_o[trial * OW + i])));
      for (int h = 0; h < 2; h++)
        for (size_t i = 0; i < 128 * 128; i++)
          d_s = test_max(d_s, fabs((double)test_f32_of_fp16(st[(size_t)(h ? 47 : 0) * 128 * 128 + i]) - (double)test_f32_of_fp16(gold_s[((size_t)trial * 2 + (size_t)h) * 128 * 128 + i])));
      CHECK(d_o < 2e-2 && d_s < 2e-3, "gdn_decode trial %d against the Triton golden: max |d o| %g, max |d state| %g", trial, d_o, d_s);
    }
    FREE_ALL(dev_free, dconv, dba, dal, ddt, dss, dout);
    free_dec(&d);
  }
  FREE_ALL(free, ro, rS, o, st);
  test_gold_close(&gold);
}

// ---- the verify step: M tokens in one pass == M sequential decode steps
static void step_seq(const void *x, const void *w, void *cs, void *cv, const void *ba, const void *alog, const void *dtb, void *ss, void *o) {
  MUST0(op_conv_update(x, w, cs, cv, DIM));
  MUST0(op_gdn_decode(cv, ba, alog, dtb, ss, o));
}

static void world(int M, int Lyr, int seed, const int *ns, int nn, float ba_scale, int tbl, int cnst) {
  char what[96];
  Dec ds[3];
  void *dx[3], *dw[3];
  uint16_t *seq_o[3], *seq_cv[3], *snap_s[3][8], *snap_c[3][8];
  const size_t CB = (size_t)M * DIM;
  for (int l = 0; l < Lyr; l++) {
    ds[l] = decode_inputs(seed + 7 * l, M, ba_scale);
    dx[l] = dput(ds[l].x, (size_t)M * LDX * 2);
    dw[l] = dput(ds[l].w, DIM * 8);
  }
  // sequential: M steps per layer, snapshots of the state and the conv window after n steps
  for (int l = 0; l < Lyr; l++) {
    void *cs = dput(ds[l].state, DIM * 6), *ss = dput(ds[l].ssm, (size_t)SSM * 2), *ba = dput(ds[l].ba, (size_t)M * 192), *al = dput(ds[l].alog, 96), *dt = dput(ds[l].dtb, 96);
    uint16_t *o = dput(NULL, (size_t)M * OW * 2), *cv = dput(NULL, CB * 2);
    for (int i = 0; i < nn; i++)
      if (ns[i] == 0) {
        snap_s[l][i] = memcpy(malloc((size_t)SSM * 2), ds[l].ssm, (size_t)SSM * 2);
        snap_c[l][i] = memcpy(malloc(DIM * 6), ds[l].state, DIM * 6);
      }
    for (int s = 0; s < M; s++) {
      step_seq((uint16_t *)dx[l] + (size_t)s * LDX, dw[l], cs, cv + (size_t)s * DIM, (uint16_t *)ba + s * 96, al, dt, ss, o + (size_t)s * OW);
      for (int i = 0; i < nn; i++)
        if (ns[i] == s + 1) {
          snap_s[l][i] = dget(malloc((size_t)SSM * 2), ss, (size_t)SSM * 2);
          snap_c[l][i] = dget(malloc(DIM * 6), cs, DIM * 6);
        }
    }
    seq_o[l] = dget(malloc((size_t)M * OW * 2), o, (size_t)M * OW * 2);
    seq_cv[l] = dget(malloc(CB * 2), cv, CB * 2);
    FREE_ALL(dev_free, cs, ss, ba, al, dt, o, cv);
  }
  // the spec path per layer: conv_spec (the state untouched), then gdn_spec without a store
  uint16_t *conv_buf = dput(NULL, Lyr * CB * 2), *xin_buf = dput(NULL, Lyr * CB * 2), *ba_buf = dput(NULL, (size_t)Lyr * M * 192), *alog_buf = dput(NULL, (size_t)Lyr * 96);
  uint16_t *dtb_buf = dput(NULL, (size_t)Lyr * 96), *cs0 = dput(NULL, (size_t)Lyr * DIM * 6), *state_buf = dput(NULL, (size_t)Lyr * SSM * 2);
  const uint16_t *tp_a[3], *tp_d[3];
  for (int l = 0; l < Lyr; l++) {
    dev_upload(ba_buf + (size_t)l * M * 96, ds[l].ba, (size_t)M * 192);
    dev_upload(alog_buf + l * 48, ds[l].alog, 96);
    dev_upload(dtb_buf + l * 48, ds[l].dtb, 96);
    dev_upload(state_buf + (size_t)l * SSM, ds[l].ssm, (size_t)SSM * 2);
    dev_upload(cs0 + (size_t)l * DIM * 3, ds[l].state, DIM * 6);
    tp_a[l] = alog_buf + l * 48;
    tp_d[l] = dtb_buf + l * 48;
  }
  void *tbl_a = dput(tp_a, sizeof tp_a), *tbl_d = dput(tp_d, sizeof tp_d);
  int nfix = 0;
  for (int i = 0; i < nn; i++) nfix = ns[i] > nfix ? ns[i] : nfix;
  const int rows = cnst ? nfix : M;
  uint16_t *o_init = malloc((size_t)Lyr * M * OW * 2);
  for (size_t i = 0; i < (size_t)Lyr * M * OW; i++) o_init[i] = 0x4040;   // 3.0
  uint16_t *o_buf = dput(o_init, (size_t)Lyr * M * OW * 2);
  for (int l = 0; l < Lyr; l++) {
    MUST0(op_conv_spec(dx[l], LDX, dw[l], cs0 + (size_t)l * DIM * 3, conv_buf + (size_t)l * CB, xin_buf + (size_t)l * CB, DIM, M));
    const GSpArgs fw = {conv_buf + (size_t)l * CB, ba_buf + (size_t)l * M * 96, alog_buf + l * 48, dtb_buf + l * 48, state_buf + (size_t)l * SSM, o_buf + (size_t)l * M * OW, NULL, rows, 0, DIM, 96, OW, 0, 0, 0, 0, NULL, NULL};
    MUST0(op_gdn_spec(&fw, 1));
  }
  for (int l = 0; l < Lyr; l++) {
    snprintf(what, sizeof what, "M %d, layer %d: forward", M, l);
    same_dev(what, state_buf + (size_t)l * SSM, ds[l].ssm, (size_t)SSM * 2);   // the forward leaves the recurrent state alone
    same_dev(what, conv_buf + (size_t)l * CB, seq_cv[l], CB * 2);              // conv outputs equal the sequential ones
    same_dev(what, o_buf + (size_t)l * M * OW, seq_o[l], (size_t)rows * OW * 2);
    if (rows < M) {
      uint16_t *tail = dget(malloc((size_t)(M - rows) * OW * 2), o_buf + (size_t)l * M * OW + (size_t)rows * OW, (size_t)(M - rows) * OW * 2);
      int untouched = 1;
      for (size_t i = 0; i < (size_t)(M - rows) * OW; i++) untouched &= tail[i] == 0x4040;
      CHECK(untouched, "%s: rows past the constant count %d were written", what, rows);
      free(tail);
    }
    uint16_t *want = malloc(CB * 2);
    for (int m = 0; m < M; m++) memcpy(want + (size_t)m * DIM, ds[l].x + (size_t)m * LDX, DIM * 2);
    same_dev(what, xin_buf + (size_t)l * CB, want, CB * 2);   // the pre-conv stash
    free(want);
  }
  // the flush of n tokens, all layers in one launch each
  for (int i = 0; i < nn; i++) {
    const int n = ns[i];
    uint16_t *cs_buf = dput(NULL, (size_t)Lyr * DIM * 6);
    void *n_dev = dput(&n, 4);
    for (int l = 0; l < Lyr; l++) {
      dev_upload(state_buf + (size_t)l * SSM, ds[l].ssm, (size_t)SSM * 2);
      dev_upload(cs_buf + (size_t)l * DIM * 3, ds[l].state, DIM * 6);
    }
    const GSpArgs a = {conv_buf, ba_buf, alog_buf, dtb_buf, state_buf, NULL, cnst ? NULL : n_dev, n, 1, DIM, 96, OW, (long)CB, (long)M * 96, SSM, 48, tbl ? tbl_a : NULL, tbl ? tbl_d : NULL};
    MUST0(op_gdn_spec(&a, Lyr));
    MUST0(op_conv_flush(xin_buf, cs_buf, n_dev, DIM, (long)CB, DIM * 3, Lyr));
    for (int l = 0; l < Lyr; l++) {
      snprintf(what, sizeof what, "M %d, n %d, layer %d%s%s: flushed recurrent state", M, n, l, tbl ? ", pointer tables" : "", cnst ? ", constant count" : "");
      same_dev(what, state_buf + (size_t)l * SSM, snap_s[l][i], (size_t)SSM * 2);
      snprintf(what, sizeof what, "M %d, n %d, layer %d%s%s: flushed conv window", M, n, l, tbl ? ", pointer tables" : "", cnst ? ", constant count" : "");
      same_dev(what, cs_buf + (size_t)l * DIM * 3, snap_c[l][i], DIM * 6);
    }
    FREE_ALL(dev_free, cs_buf, n_dev);
  }
  for (int l = 0; l < Lyr; l++) {
    FREE_ALL(free, seq_o[l], seq_cv[l]);
    for (int i = 0; i < nn; i++) FREE_ALL(free, snap_s[l][i], snap_c[l][i]);
    FREE_ALL(dev_free, dx[l], dw[l]);
    free_dec(&ds[l]);
  }
  FREE_ALL(dev_free, conv_buf, xin_buf, ba_buf, alog_buf, dtb_buf, cs0, state_buf, tbl_a, tbl_d, o_buf);
  free(o_init);
}

// Several drafted steps in a row, each flushing a different n into the live state as the serving loop does: the spec world must stay equal to the sequential one
static void drafted_steps(void) {
  enum { Lyr = 2, M = 8 };
  static const int ns_step[6] = {3, 1, 8, 2, 5, 4};
  Dec d0[Lyr];
  void *live_seq[Lyr], *live_cs_seq[Lyr];
  const size_t CB = (size_t)M * DIM;
  uint16_t *live_spec = dput(NULL, (size_t)Lyr * SSM * 2), *live_cs = dput(NULL, (size_t)Lyr * DIM * 6);
  for (int l = 0; l < Lyr; l++) {
    d0[l] = decode_inputs(900 + l, 1, 1.5f);
    dev_upload(live_spec + (size_t)l * SSM, d0[l].ssm, (size_t)SSM * 2);
    dev_upload(live_cs + (size_t)l * DIM * 3, d0[l].state, DIM * 6);
    live_seq[l] = dput(d0[l].ssm, (size_t)SSM * 2);
    live_cs_seq[l] = dput(d0[l].state, DIM * 6);
  }
  for (int step = 0; step < 6; step++) {
    const int n = ns_step[step];
    Dec ds[Lyr];
    void *dxs[Lyr], *dws[Lyr], *dba[Lyr], *dal[Lyr], *ddt[Lyr];
    uint16_t *conv_buf = dput(NULL, Lyr * CB * 2), *xin_buf = dput(NULL, Lyr * CB * 2), *ba_buf = dput(NULL, (size_t)Lyr * M * 192), *alog_buf = dput(NULL, (size_t)Lyr * 96), *dtb_buf = dput(NULL, (size_t)Lyr * 96);
    for (int l = 0; l < Lyr; l++) {
      ds[l] = decode_inputs(1000 + 10 * step + l, M, 1.5f);
      dxs[l] = dput(ds[l].x, (size_t)M * LDX * 2);
      dws[l] = dput(ds[l].w, DIM * 8);
      dba[l] = ba_buf + (size_t)l * M * 96;
      dal[l] = alog_buf + l * 48;
      ddt[l] = dtb_buf + l * 48;
      dev_upload(dba[l], ds[l].ba, (size_t)M * 192);
      dev_upload(dal[l], ds[l].alog, 96);
      dev_upload(ddt[l], ds[l].dtb, 96);
    }
    for (int l = 0; l < Lyr; l++) {
      uint16_t *o = dput(NULL, (size_t)M * OW * 2), *cv = dput(NULL, DIM * 2), *ob = dput(NULL, OW * 2);
      MUST0(op_conv_spec(dxs[l], LDX, dws[l], live_cs + (size_t)l * DIM * 3, conv_buf + (size_t)l * CB, xin_buf + (size_t)l * CB, DIM, M));
      const GSpArgs fw = {conv_buf + (size_t)l * CB, dba[l], dal[l], ddt[l], live_spec + (size_t)l * SSM, o, NULL, M, 0, DIM, 96, OW, 0, 0, 0, 0, NULL, NULL};
      MUST0(op_gdn_spec(&fw, 1));
      // the sequential world: the n accepted tokens one by one (the other rows are what a rejected draft would have computed: not applied)
      for (int s = 0; s < n; s++) {
        step_seq((uint16_t *)dxs[l] + (size_t)s * LDX, dws[l], live_cs_seq[l], cv, (uint16_t *)dba[l] + s * 96, dal[l], ddt[l], live_seq[l], ob);
        char what[96];
        snprintf(what, sizeof what, "step %d, layer %d: forward row %d against the sequential step", step, l, s);
        void *want = dget(malloc(OW * 2), ob, OW * 2);
        same_dev(what, o + (size_t)s * OW, want, OW * 2);
        free(want);
      }
      FREE_ALL(dev_free, o, cv, ob);
    }
    void *n_dev = dput(&n, 4);
    const GSpArgs a = {conv_buf, ba_buf, alog_buf, dtb_buf, live_spec, NULL, n_dev, n, 1, DIM, 96, OW, (long)CB, (long)M * 96, SSM, 48, NULL, NULL};
    MUST0(op_gdn_spec(&a, Lyr));
    MUST0(op_conv_flush(xin_buf, live_cs, n_dev, DIM, (long)CB, DIM * 3, Lyr));
    for (int l = 0; l < Lyr; l++) {
      char what[96];
      snprintf(what, sizeof what, "step %d (n %d), layer %d: live state after the flush", step, n, l);
      void *want = dget(malloc((size_t)SSM * 2), live_seq[l], (size_t)SSM * 2);
      same_dev(what, live_spec + (size_t)l * SSM, want, (size_t)SSM * 2);
      free(want);
      snprintf(what, sizeof what, "step %d (n %d), layer %d: live conv window after the flush", step, n, l);
      want = dget(malloc(DIM * 6), live_cs_seq[l], DIM * 6);
      same_dev(what, live_cs + (size_t)l * DIM * 3, want, DIM * 6);
      free(want);
    }
    for (int l = 0; l < Lyr; l++) { FREE_ALL(dev_free, dxs[l], dws[l]); free_dec(&ds[l]); }
    FREE_ALL(dev_free, conv_buf, xin_buf, ba_buf, alog_buf, dtb_buf, n_dev);
  }
  for (int l = 0; l < Lyr; l++) free_dec(&d0[l]);
}

static void rejections(void) {
  uint16_t *x = dput(NULL, 2 * LDX * 2), *w = dput(NULL, DIM * 8), *buf = dput(NULL, 2 * DIM * 2), *cs = dput(NULL, DIM * 6);
  CHECK(op_conv_spec(x, LDX, w, cs, buf, buf, DIM, 2) == 0, "conv_spec accepts a valid call");
  CHECK(op_conv_spec(x, LDX, w, cs, buf, buf, 0, 2) != 0, "conv_spec rejects dim 0");
  CHECK(op_conv_spec(x, LDX, w, cs, buf, buf, DIM, 0) != 0, "conv_spec rejects 0 tokens");
  CHECK(op_conv_update(x, w, cs, buf, 0) != 0, "conv_update rejects dim 0");
  dev_sync();
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  conv_update_trials();
  gdn_decode_trials();
  for (int M = 2; M <= 16; M *= (M == 2 ? 4 : 2)) {
    const int ns[6] = {0, 1, 2, 3, 4, M};
    const int nn = M == 2 ? 3 : 6;
    world(M, 1, 100 + M, ns, nn, 1.5f, 0, 0);
    world(M, 3, 200 + M, ns, nn, 1.5f, 1, 0);
    world(M, 3, 300 + M, ns, nn, 1.5f, 0, 0);
  }
  // gate classes: a + dt_bias past 20 (the plain softplus branch), large and tiny e^g
  static const float scales[4] = {0.01f, 6.0f, 12.0f, 40.0f};
  for (int i = 0; i < 4; i++) world(8, 2, 400 + (int)scales[i], (int[]){0, 1, 3, 8}, 4, scales[i], 1, 0);
  // a constant count (no device scalar): the flush of n = 5 and a forward of 5 rows
  for (int M = 8; M <= 16; M *= 2) world(M, 2, 500 + M, (int[]){5}, 1, 1.5f, 0, 1);
  drafted_steps();
  rejections();
  return test_end();
}
