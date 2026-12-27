// The DFlash2 drafter kernels (drafter.hip) against float64 references of the drafter's math, at the shape of the model it is built for (model.h MODEL_DRAFT_*: Qwen3.8's 5120, 32 query / 8 KV heads, the
// block non-causal; Qwen4's 2048, 16 / 2, causal: two head groups per KV head in the attention; Inkling's 2304, 32 / 8, non-causal; Muse-Glimmer's 6656, 32 / 8, non-causal): RMSNorm with a plain weight (fused residual add), the grouped
// 2-tap conv, q / k norm + 128-wide neox RoPE + fp8 K/V ring writes, the block attention over the ring (window, lowest valid position, positions that wrap the ring,
// causal or not), top-16 with the stacked-order id map and padding ids, the selector walk, the aux concatenation, and the MLP activation. Exact where the arithmetic is
// (norm, conv up to the fp32 fused multiply-add, top-16, put); to bf16 / fp8 rounding where it is not (RoPE's cos / sin, attention's exp).
#include "drafter.h"
#include "layer_test.h"
#include "model.h"

#define HD 128
#define WIN 2048   // keys a query sees at most

static double rbf(double x) { return test_round_bf16(x); }
static uint16_t *bf_normal(size_t n, double scale) { return rand_bf16(n, (float)scale); }
static uint16_t *bf_pos(size_t n) {   // uniform in [0.5, 1.5)
  uint16_t *h = malloc(n * 2 + 16);
  for (size_t i = 0; i < n; i++) h[i] = test_bf16((float)(test_uniform() + 0.5));
  return h;
}

// ---- rms: out = bf16(bf16(z rsqrt(mean(z^2) + eps)) w), z = bf16(x + res) or x; res_out = z
static void rms_case(int dh, int rows, int with_res) {
  char what[64];
  snprintf(what, sizeof what, "drf_rms width %d, %d rows%s", dh, rows, with_res ? ", residual" : "");
  const size_t n = (size_t)rows * (size_t)dh;
  uint16_t *x = bf_normal(n, 3), *res = with_res ? bf_normal(n, 3) : NULL, *w = bf_pos((size_t)dh), *out = malloc(n * 2), *res_out = malloc(n * 2), *z = malloc(n * 2);
  void *dx = dput(x, n * 2), *dres = with_res ? dput(res, n * 2) : NULL, *dw = dput(w, (size_t)dh * 2), *dout = dput(NULL, n * 2), *dro = dput(NULL, n * 2);
  const DRmsArgs a = {dx, dres, dw, dout, dro, dh, dh, 1e-6f};
  MUST0(op_drf_rms(&a, rows));
  dget(out, dout, n * 2);
  dget(res_out, dro, n * 2);
  double mx = 0, err = 0;
  size_t differ = 0;
  for (int r = 0; r < rows; r++) {
    double ss = 0;
    for (int i = 0; i < dh; i++) {
      const size_t at = (size_t)r * (size_t)dh + (size_t)i;
      z[at] = with_res ? test_bf16((float)(bfd(x[at]) + bfd(res[at]))) : x[at];
      ss += bfd(z[at]) * bfd(z[at]);
    }
    const double rs = 1 / sqrt(ss / dh + 1e-6);
    for (int i = 0; i < dh; i++) {
      const size_t at = (size_t)r * (size_t)dh + (size_t)i;
      const double ref = rbf(rbf(bfd(z[at]) * rs) * bfd(w[i]));
      mx = fmax(mx, fabs(ref));
      err = test_max(err, fabs(bfd(out[at]) - ref));
      differ += out[at] != test_bf16((float)ref);
    }
  }
  CHECK(err <= 0.01 * mx, "%s: largest error %g against the largest value %g", what, err, mx);
  CHECK((double)differ < 1e-3 * (double)n, "%s: %zu of %zu values differ from the correctly rounded result", what, differ, n);   // the sum of squares may differ in the last fp32 bit
  test_same(what, res_out, z, n * 2);
  FREE_ALL(free, x, res, w, out, res_out, z);
  FREE_ALL(dev_free, dx, dres, dw, dout, dro);
}

// ---- conv: out[j][c] = bf16((base0[c] + d[j][doff + c/16]) x[j][c] + (base1[c] + d[j][doff + G + c/16]) x[j-1][c]), the second term from the second row on
static void conv_case(int dh, int side) {
  char what[64];
  snprintf(what, sizeof what, "drf_conv width %d, side %d", dh, side);
  const int G = dh / 16, R = 8;
  uint16_t *x = bf_normal((size_t)R * (size_t)dh, 1), *d = bf_normal((size_t)R * 4 * (size_t)G, 0.5), *base = bf_normal(4 * (size_t)dh, 0.5), *out = malloc((size_t)R * (size_t)dh * 2);
  const uint16_t *bs = base + (size_t)side * 2 * (size_t)dh;   // [side][tap][channel]
  void *dx = dput(x, (size_t)R * (size_t)dh * 2), *dd = dput(d, (size_t)R * 4 * (size_t)G * 2), *db = dput(bs, 2 * (size_t)dh * 2), *dout = dput(NULL, (size_t)R * (size_t)dh * 2);
  const DConvArgs a = {dx, dd, db, dout, dh, 4 * G, dh, side * 2 * G, 1};
  MUST0(op_drf_conv(&a));
  dget(out, dout, (size_t)R * (size_t)dh * 2);
  double mx = 0, err = 0;
  size_t differ = 0;
  for (int j = 0; j < R; j++)
    for (int c = 0; c < dh; c++) {
      const size_t g = (size_t)(c / 16);
      double acc = (bfd(bs[c]) + bfd(d[(size_t)j * 4 * (size_t)G + (size_t)side * 2 * (size_t)G + g])) * bfd(x[(size_t)j * (size_t)dh + (size_t)c]);
      if (j) acc += (bfd(bs[(size_t)dh + (size_t)c]) + bfd(d[(size_t)j * 4 * (size_t)G + (size_t)side * 2 * (size_t)G + (size_t)G + g])) * bfd(x[(size_t)(j - 1) * (size_t)dh + (size_t)c]);
      const double ref = rbf(acc);
      mx = fmax(mx, fabs(ref));
      err = test_max(err, fabs(bfd(out[(size_t)j * (size_t)dh + (size_t)c]) - ref));
      differ += bfd(out[(size_t)j * (size_t)dh + (size_t)c]) != ref;
    }
  CHECK((double)differ < 2e-3 * (double)(R * dh), "%s: %zu of %d values differ from the correctly rounded result", what, differ, R * dh);   // the kernel's products fuse in fp32
  CHECK(err <= 0.02 * mx, "%s: largest error %g against the largest value %g", what, err, mx);
  FREE_ALL(free, x, d, base, out);
  FREE_ALL(dev_free, dx, dd, db, dout);
}

// ---- prep: q / k norm with a plain weight, neox RoPE with the model's base (MODEL_DRAFT_ROPE_THETA) on 128 wide heads, K and V written to the fp8 ring at pos % ring
static void norm_ref(const uint16_t *v, const uint16_t *w, double *out) {
  double ss = 0;
  for (int i = 0; i < HD; i++) ss += bfd(v[i]) * bfd(v[i]);
  const double rs = 1 / sqrt(ss / HD + 1e-6);
  for (int i = 0; i < HD; i++) out[i] = rbf(rbf(bfd(v[i]) * rs) * bfd(w[i]));
}
// out = bf16 of the rotated vector; cos and sin are rounded to bf16 first, as the kernel's table is
static void rope_ref(const double *v, int pos, double *out) {
  for (int i = 0; i < 64; i++) {
    const double f = (double)pos * pow((double)MODEL_DRAFT_ROPE_THETA, -(2.0 * i) / 128.0), c = rbf(cos(f)), s = rbf(sin(f));
    out[i] = rbf(v[i] * c - v[i + 64] * s);
    out[i + 64] = rbf(v[i + 64] * c + v[i] * s);
  }
}

static void prep_case(int dh, int NQ, int NKV) {
  char what[64];
  snprintf(what, sizeof what, "drf_prep width %d", dh);
  const int rows = 12, pos0 = 4090, nvalid = 9;   // positions wrap the 4096-position ring; the last 3 rows write nothing
  const int KO = NQ * HD, VO = NQ * HD + NKV * HD, ld = VO + NKV * HD;
  uint16_t *qkv = bf_normal((size_t)rows * (size_t)ld, 2), *qn = bf_pos(HD), *kn = bf_pos(HD), *q = malloc((size_t)rows * (size_t)NQ * HD * 2);
  const size_t rb = (size_t)NKV * DRF_RING * 256;
  uint8_t *ring = malloc(rb);
  memset(ring, 0x55, rb);
  void *dqkv = dput(qkv, (size_t)rows * (size_t)ld * 2), *dqn = dput(qn, HD * 2), *dkn = dput(kn, HD * 2), *dq = dput(NULL, (size_t)rows * (size_t)NQ * HD * 2), *dring = dput(ring, rb);
  void *dpos = dput(&pos0, 4), *dnr = dput(&nvalid, 4);
  const DPrepArgs a = {dqkv, ld, 0, KO, VO, dqn, dkn, dq, dring, dpos, dnr, 1e-6f, NULL, NULL, 0};
  MUST0(op_drf_prep(&a, rows));
  dget(q, dq, (size_t)rows * (size_t)NQ * HD * 2);
  uint8_t *got = dget(malloc(rb), dring, rb);
  size_t bad = 0;
  double nrm[HD], rot[HD];
  for (int r = 0; r < rows; r++) {
    const int pos = pos0 + r;
    for (int h = 0; h < NQ && r < nvalid; h++) {
      norm_ref(qkv + (size_t)r * (size_t)ld + (size_t)h * HD, qn, nrm);
      rope_ref(nrm, pos, rot);
      double mx = 0, err = 0;
      for (int i = 0; i < HD; i++) { mx = fmax(mx, fabs(rot[i])); err = test_max(err, fabs(bfd(q[((size_t)r * (size_t)NQ + (size_t)h) * HD + (size_t)i]) - rot[i])); }
      CHECK(err <= 0.02 * mx + 1e-3, "%s: q row %d head %d: largest error %g against %g", what, r, h, err, mx);
    }
    for (int h = 0; h < NKV; h++) {
      const uint8_t *slot = got + ((size_t)h * DRF_RING + (size_t)(pos % DRF_RING)) * 256;
      if (r >= nvalid) {   // rows past nrows write nothing
        int untouched = 1;
        for (int i = 0; i < 256; i++) untouched &= slot[i] == 0x55;
        CHECK(untouched, "%s: row %d (past nrows) wrote head %d's slot", what, r, h);
        continue;
      }
      norm_ref(qkv + (size_t)r * (size_t)ld + (size_t)KO + (size_t)h * HD, kn, nrm);
      rope_ref(nrm, pos, rot);   // RoPE's output is bf16, then the cache write converts to fp8
      double mx = 0, err = 0;
      for (int i = 0; i < HD; i++) {
        const double kref = fp8_dec(fp8_enc(rot[i])), kgot = fp8_dec(slot[i]);
        mx = fmax(mx, fabs(kref));
        err = test_max(err, fabs(kgot - kref));
        bad += kgot != kref;
      }
      CHECK(err <= 0.13 * mx, "%s: k row %d head %d: largest error %g against %g (one fp8 step is 2^-3 relative)", what, r, h, err, mx);
      int vsame = 1;
      for (int i = 0; i < HD; i++) vsame &= slot[HD + i] == fp8_enc(bfd(qkv[(size_t)r * (size_t)ld + (size_t)VO + (size_t)h * HD + (size_t)i]));
      CHECK(vsame, "%s: v row %d head %d is the fp8 of the input", what, r, h);
    }
  }
  CHECK((double)bad <= 0.003 * nvalid * NKV * HD, "%s: %zu k bytes off by one fp8 step", what, bad);
  FREE_ALL(free, qkv, qn, kn, q, ring, got);
  FREE_ALL(dev_free, dqkv, dqn, dkn, dq, dring, dpos, dnr);
}

// ---- attention over the ring: window of 2048 keys, lowest valid position, positions that wrap the ring
static void attn_cases(int dh, int NQ, int NKV, int causal) {
  const size_t rb = (size_t)NKV * DRF_RING * 256;
  uint8_t *ring = rand_fp8(rb, 1.5);
  float tab[256];
  for (int i = 0; i < 256; i++) tab[i] = (float)fp8_dec((uint8_t)i);
  uint16_t *qa = bf_normal(8 * (size_t)NQ * HD, 1), *out = malloc(8 * (size_t)NQ * HD * 2);
  const float scale = (float)(1 / sqrt((double)HD));
  void *dq = dput(qa, 8 * (size_t)NQ * HD * 2), *dring = dput(ring, rb), *dout = dput(NULL, 8 * (size_t)NQ * HD * 2);
  void *dpart = dput(NULL, (size_t)(NQ / 4) * DRF_TILES * 32 * 130 * 4);
  static const int cases[7][2] = {{5000, 0}, {5000, 4000}, {2300, 0}, {2300, 2290}, {12000, 9990}, {7, 0}, {3000, 2995}};
  double *p = malloc((WIN + 16) * sizeof(double));
  for (int ci = 0; ci < 7; ci++) {
    const int pa = cases[ci][0], lo = cases[ci][1];
    void *dpa = dput(&pa, 4), *dlo = dput(&lo, 4);
    const DAttnArgs a = {dq, dring, dpart, dout, dpa, dlo, scale, NULL, 0};
    MUST0(op_drf_attn(&a));
    dget(out, dout, 8 * (size_t)NQ * HD * 2);
    double worst = 0;
    for (int j = 0; j < 8; j++) {
      const int qp = pa + j, kmin = lo > qp - (WIN - 1) ? lo : qp - (WIN - 1), kend = causal ? qp : pa + 7;
      for (int h = 0; h < NQ; h++) {
        const int kvh = h / (NQ / NKV);
        double mx = -INFINITY, o[HD] = {0}, sum = 0;
        for (int kp = kmin; kp <= kend; kp++) {
          const uint8_t *kv = ring + ((size_t)kvh * DRF_RING + (size_t)(kp % DRF_RING)) * 256;
          double s = 0;
          for (int i = 0; i < HD; i++) s += (double)tab[kv[i]] * bfd(qa[((size_t)j * (size_t)NQ + (size_t)h) * HD + (size_t)i]);
          p[kp - kmin] = s * scale;
          mx = fmax(mx, p[kp - kmin]);
        }
        for (int kp = kmin; kp <= kend; kp++) {
          const uint8_t *kv = ring + ((size_t)kvh * DRF_RING + (size_t)(kp % DRF_RING)) * 256;
          const double e = exp(p[kp - kmin] - mx);
          sum += e;
          for (int i = 0; i < HD; i++) o[i] += e * (double)tab[kv[HD + i]];
        }
        double rmx = 0, err = 0;
        for (int i = 0; i < HD; i++) { o[i] /= sum; rmx = fmax(rmx, fabs(o[i])); err = test_max(err, fabs(bfd(out[((size_t)j * (size_t)NQ + (size_t)h) * HD + (size_t)i]) - o[i])); }
        worst = test_max(worst, err / (rmx + 1e-3));
      }
    }
    CHECK(worst < 0.02, "drf_attn width %d (%s), positions from %d, lowest valid %d: worst relative error %g", dh, causal ? "causal" : "non-causal", pa, lo, worst);
    FREE_ALL(dev_free, dpa, dlo);
  }
  FREE_ALL(free, ring, qa, out, p);
  FREE_ALL(dev_free, dq, dring, dout, dpart);
}

// ---- top-16 with the id map: the largest values, ties to the lowest token id, padding ids (>= nvocab) skipped
static void topk_cases(void) {
  enum { V = 248320, NV = 248077 };
  int *ids = malloc(V * sizeof *ids);
  for (int i = 0; i < V; i++) ids[i] = i;
  for (int i = V - 1; i > 0; i--) { const int j = (int)(test_u64() % (uint64_t)(i + 1)), t = ids[i]; ids[i] = ids[j]; ids[j] = t; }
  void *dids = dput(ids, V * sizeof *ids);
  for (int rows = 1; rows <= 7; rows += 6) {
    uint16_t *y = bf_normal((size_t)rows * V, 3);
    for (int r = 0; r < rows; r++) {   // plant ties among the best values: the lower token id must win
      uint16_t *yr = y + (size_t)r * V;
      int top = 0;
      for (int i = 1; i < V; i++) top = bfd(yr[i]) > bfd(yr[top]) ? i : top;
      static const int ks[3] = {5, 77, 300};
      for (int k = 0; k < 3; k++) yr[(top + ks[k]) % V] = yr[top];
    }
    void *dy = dput(y, (size_t)rows * V * 2), *dpv = dput(NULL, (size_t)rows * 64 * 16 * 4), *dpi = dput(NULL, (size_t)rows * 64 * 16 * 4), *dov = dput(NULL, (size_t)rows * 16 * 4), *doi = dput(NULL, (size_t)rows * 16 * 4);
    const DTkArgs a = {dy, V, dids, V, NV, dpv, dpi, dov, doi};
    MUST0(op_drf_topk(&a, rows));
    float ov[7 * 16];
    int oi[7 * 16];
    dget(ov, dov, (size_t)rows * 64);
    dget(oi, doi, (size_t)rows * 64);
    for (int r = 0; r < rows; r++) {
      const uint16_t *yr = y + (size_t)r * V;
      int taken[16];
      for (int k = 0; k < 16; k++) {
        int best = -1;
        for (int i = 0; i < V; i++) {
          if (ids[i] >= NV) continue;
          int used = 0;
          for (int t = 0; t < k; t++) used |= taken[t] == i;
          if (used) continue;
          if (best < 0 || bfd(yr[i]) > bfd(yr[best]) || (bfd(yr[i]) == bfd(yr[best]) && ids[i] < ids[best])) best = i;
        }
        taken[k] = best;
        CHECK(oi[r * 16 + k] == ids[best] && ov[r * 16 + k] == (float)bfd(yr[best]), "drf_topk %d rows, row %d rank %d: id %d value %g, want id %d value %g", rows, r, k, oi[r * 16 + k], ov[r * 16 + k], ids[best], bfd(yr[best]));
      }
    }
    FREE_ALL(free, y);
    FREE_ALL(dev_free, dy, dpv, dpi, dov, doi);
  }
  FREE_ALL(free, ids);
  dev_free(dids);
}

// ---- selector walk: step s picks the candidate maximising u + the bf16-rounded (pred[prev] * h[s]) . succ[candidate]
// the 8-bit codebook of the bf16 one `t` [vocab][256]: codes and a scale a 128 (the linears' q8), and the values they stand for
static void q8_codebook(const uint16_t *t, size_t vocab, int8_t *code, float *sc, float *val) {
  for (size_t g = 0; g < vocab * 2; g++) {
    float m = 0;
    for (int i = 0; i < 128; i++) m = fmaxf(m, (float)fabs(bfd(t[g * 128 + (size_t)i])));
    sc[g] = m / 127.f;
    for (int i = 0; i < 128; i++) {
      const float x = (float)bfd(t[g * 128 + (size_t)i]);
      code[g * 128 + (size_t)i] = sc[g] > 0 ? (int8_t)lrintf(x / sc[g]) : 0;
      val[g * 128 + (size_t)i] = (float)code[g * 128 + (size_t)i] * sc[g];
    }
  }
}

static void select_case(void) {
  enum { vocab = 4096, steps = 7, D = 256 };
  uint16_t *h = bf_normal(steps * D, 1), *pred = bf_normal((size_t)vocab * D, 1), *succ = bf_normal((size_t)vocab * D, 1);
  float u[steps * 16];
  int cand[steps * 16], pool[vocab], out[steps];
  const long long anchor = 1234;
  for (int i = 0; i < steps * 16; i++) u[i] = test_normal() * 5;
  for (int s = 0; s < steps; s++) {   // 16 distinct candidates per step
    for (int i = 0; i < vocab; i++) pool[i] = i;
    for (int k = 0; k < 16; k++) {
      const int j = k + (int)(test_u64() % (uint64_t)(vocab - k)), t = pool[k];
      pool[k] = pool[j]; pool[j] = t;
      cand[s * 16 + k] = pool[k];
    }
  }
  static float pv[vocab * D], sv[vocab * D], ps[vocab * 2], ss[vocab * 2];   // the values the selector should read
  static int8_t pq[vocab * D], sq[vocab * D];
  q8_codebook(pred, vocab, pq, ps, pv);
  q8_codebook(succ, vocab, sq, ss, sv);
  void *dh = dput(h, steps * D * 2), *dp = dput(pq, sizeof pq), *ds = dput(sq, sizeof sq), *dps = dput(ps, sizeof ps), *dss = dput(ss, sizeof ss), *du = dput(u, sizeof u),
       *dc = dput(cand, sizeof cand), *da = dput(&anchor, 8), *dout = dput(NULL, sizeof out);
  const DSelArgs a = {dh, dp, ds, dps, dss, du, dc, da, vocab, dout, 1, 0, 0};
  MUST0(op_drf_select(&a));
  dget(out, dout, sizeof out);
  int prev = 0;
  for (int s = 0; s < steps; s++) {
    const int pid = s == 0 ? (int)anchor : cand[(s - 1) * 16 + prev];
    int best = 0;
    double bv = -INFINITY;
    for (int c = 0; c < 16; c++) {
      double edge = 0;
      for (int d = 0; d < D; d++) edge += rbf(pv[(size_t)pid * D + (size_t)d] * bfd(h[s * D + d])) * sv[(size_t)cand[s * 16 + c] * D + (size_t)d];
      if (u[s * 16 + c] + edge > bv) { bv = u[s * 16 + c] + edge; best = c; }
    }
    prev = best;
    CHECK(out[s] == cand[s * 16 + best], "drf_select step %d: picked %d, want %d", s, out[s], cand[s * 16 + best]);
  }
  FREE_ALL(free, h, pred, succ);
  FREE_ALL(dev_free, dh, dp, ds, dps, dss, du, dc, da, dout);
}

// ---- aux concatenation: the rows land in column block `slot` of the wider rows, the rest stays zero
static void put_case(int dh) {
  enum { rows = 5 };
  uint16_t *src = bf_normal((size_t)rows * (size_t)dh, 1), *got = malloc((size_t)rows * 5 * (size_t)dh * 2);
  for (int slot = 0; slot < 4; slot += 3) {
    void *ds = dput(src, (size_t)rows * (size_t)dh * 2), *dd = dput(NULL, (size_t)rows * 5 * (size_t)dh * 2);
    const DPutArgs a = {ds, dd, 5L * dh, slot, rows};
    MUST0(op_drf_put(&a));
    dget(got, dd, (size_t)rows * 5 * (size_t)dh * 2);
    int ok = 1;
    for (int r = 0; r < rows; r++)
      for (int c = 0; c < 5 * dh; c++) {
        const int inside = c >= slot * dh && c < (slot + 1) * dh;
        ok &= got[(size_t)r * 5 * (size_t)dh + (size_t)c] == (inside ? src[(size_t)r * (size_t)dh + (size_t)(c - slot * dh)] : 0);
      }
    CHECK(ok, "drf_put width %d slot %d", dh, slot);
    FREE_ALL(dev_free, ds, dd);
  }
  FREE_ALL(free, src, got);
}

// ---- the MLP activation (Qwen4's drafter: the bf16 down projection takes it precomputed); the input row is wider than gate | up: ldx is honoured
static void act_case(void) {
  enum { rows = 8, n = 6144, ldx = 2 * n + 64 };
  uint16_t *x = bf_normal((size_t)rows * ldx, 3), *out = malloc((size_t)rows * n * 2);
  void *dx = dput(x, (size_t)rows * ldx * 2), *dout = dput(NULL, (size_t)rows * n * 2);
  const DActArgs a = {dx, dout, ldx, n, n};
  MUST0(op_drf_act(&a, rows));
  dget(out, dout, (size_t)rows * n * 2);
  double mx = 0, err = 0;
  for (int r = 0; r < rows; r++)
    for (int i = 0; i < n; i++) {
      const double g = bfd(x[(size_t)r * ldx + (size_t)i]), ref = rbf(g / (1 + exp(-g)) * bfd(x[(size_t)r * ldx + n + (size_t)i]));
      mx = fmax(mx, fabs(ref));
      err = test_max(err, fabs(bfd(out[(size_t)r * n + (size_t)i]) - ref));
    }
  CHECK(err <= 0x1p-7 * mx, "drf_act: largest error %g against the largest value %g (__expf against exp: one bf16 ulp at most)", err, mx);
  FREE_ALL(free, x, out);
  FREE_ALL(dev_free, dx, dout);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(7);
  const int dh = MODEL_DRAFT_DIM;
  rms_case(dh, 1, 0);
  rms_case(dh, 8, 1);
  rms_case(dh, 16, 1);
  conv_case(dh, 0);
  conv_case(dh, 1);
  prep_case(dh, MODEL_DRAFT_Q_HEADS, MODEL_DRAFT_KV_HEADS);
  attn_cases(dh, MODEL_DRAFT_Q_HEADS, MODEL_DRAFT_KV_HEADS, MODEL_DRAFT_CAUSAL);
  topk_cases();
  select_case();
  put_case(dh);
  act_case();
  return test_end();
}
