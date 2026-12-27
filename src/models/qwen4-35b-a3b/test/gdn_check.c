// C test of a Qwen4 GDN layer built from the engine's ops (16 q / k heads and 32 value heads of 128, conv width 4, 8192 conv channels, hidden 2048) against a double
// reference of the gated delta rule, on random weights:
//   the layer   dense projections (op_lin), the shared chunked prefill path (op_gdn_conv, op_conv_state, op_gdn_cumsum, op_gdn_kkt, op_gdn_scan) for T = 1 .. 200 tokens from an
//               empty state, and a decode step (op_gdn_decode_norm) that takes the prefill's conv window and recurrent state (fp32 -> fp16) and decodes token T + 1: the cores'
//               outputs (before the output norm) against the double recurrence over the same inputs, by relative L2 error
//   op_gdn_decode_norm  bit for bit op_conv_update, op_gdn_decode and op_gnorm over 6 consecutive steps from a random state (outputs, state, conv windows), the tickets left zero
//   op_gnorm    the output norm y = w * bf16(x * rsqrt(mean(x^2) + eps)) * sigmoid(z) within two bf16 ulp of the double chain, rows 1 .. 256
//   inputs the ops cannot take are rejected
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

#define QKH 16
#define VH MODEL_GDN_V_HEADS
#define D MODEL_GDN_DIM
#define HID MODEL_HIDDEN
#define DIM MODEL_GDN_CONV
#define SSM ((size_t)VH * D * D)

typedef struct {
  uint16_t *wqkv, *wz, *wb, *wa, *conv, *alog, *dtb, *norm;   // host
  uint16_t *dqkv, *dz, *db, *da, *dconv, *dalog, *ddtb, *dnorm;   // device
} layer;

static layer make_layer(void) {
  layer l;
  l.wqkv = rand_bf16((size_t)DIM * HID, 0.03f);
  l.wz = rand_bf16((size_t)VH * D * HID, 0.03f);
  l.wb = rand_bf16((size_t)VH * HID, 0.05f);
  l.wa = rand_bf16((size_t)VH * HID, 0.05f);
  l.conv = rand_bf16((size_t)DIM * 4, 0.4f);
  l.alog = malloc(VH * 2);
  l.dtb = rand_bf16(VH, 0.5f);
  l.norm = rand_bf16(D, 0.1f);
  for (int i = 0; i < VH; i++) l.alog[i] = test_bf16((float)log(test_uniform() * 6 + 0.5));
  for (int i = 0; i < D; i++) l.norm[i] = test_bf16(1 + test_f32_of_bf16(l.norm[i]));
  l.dqkv = dput(l.wqkv, (size_t)DIM * HID * 2);
  l.dz = dput(l.wz, (size_t)VH * D * HID * 2);
  l.db = dput(l.wb, (size_t)VH * HID * 2);
  l.da = dput(l.wa, (size_t)VH * HID * 2);
  l.dconv = dput(l.conv, (size_t)DIM * 8);
  l.dalog = dput(l.alog, VH * 2);
  l.ddtb = dput(l.dtb, VH * 2);
  l.dnorm = dput(l.norm, D * 2);
  return l;
}

// the double recurrence on the conv's inputs: qkv [T][DIM], b and a [T][VH] (bf16); returns o [T][VH * D] before the output norm. The conv's tap k reads token t - 3 + k.
static double *core_ref(const layer *l, int T, const uint16_t *qkv, const uint16_t *b, const uint16_t *a) {
  float *cv = malloc((size_t)T * DIM * 4);   // the conv + SiLU output, rounded to bf16
  for (int t = 0; t < T; t++)
    for (int c = 0; c < DIM; c++) {
      double acc = 0;
      for (int k = 0; k < 4; k++)
        if (t - 3 + k >= 0) acc += bfd(l->conv[c * 4 + k]) * bfd(qkv[(size_t)(t - 3 + k) * DIM + c]);
      cv[(size_t)t * DIM + c] = (float)test_round_bf16(silu_d(acc));
    }
  double *o = malloc((size_t)T * VH * D * 8), *S = calloc(D * D, 8);
  for (int hv = 0; hv < VH; hv++) {
    const int qh = hv / 2;
    memset(S, 0, D * D * 8);
    for (int t = 0; t < T; t++) {
      const float *row = cv + (size_t)t * DIM;
      double q[D], k[D], sq = 0, sk = 0;
      for (int j = 0; j < D; j++) {
        q[j] = row[qh * D + j];
        k[j] = row[QKH * D + qh * D + j];
        sq += q[j] * q[j];
        sk += k[j] * k[j];
      }
      const double rq = 1 / sqrt(sq + 1e-6) / sqrt((double)D), rk = 1 / sqrt(sk + 1e-6);
      for (int j = 0; j < D; j++) { q[j] *= rq; k[j] *= rk; }
      const double x = bfd(a[(size_t)t * VH + hv]) + bfd(l->dtb[hv]), sp = x <= 20 ? log(1 + exp(x)) : x;
      const double eg = exp(-exp(bfd(l->alog[hv])) * sp), beta = sigmoid_d(bfd(b[(size_t)t * VH + hv]));
      for (int i = 0; i < D; i++) {
        double *s = S + (size_t)i * D, kv = 0, out = 0;
        for (int j = 0; j < D; j++) { s[j] *= eg; kv += s[j] * k[j]; }
        const double d = (row[2 * QKH * D + hv * D + i] - kv) * beta;
        for (int j = 0; j < D; j++) { s[j] += d * k[j]; out += s[j] * q[j]; }
        o[(size_t)t * VH * D + (size_t)hv * D + i] = out;
      }
    }
  }
  free(cv); free(S);
  return o;
}

// the gnorm of one row, as the double chain of the module: norm in f32, bf16 rounding of the normalised row, times w and rounded, then the sigmoid gate
static void gnorm_ref(const uint16_t *x, const uint16_t *z, const uint16_t *w, double *y) {
  double ss = 0;
  for (int i = 0; i < D; i++) ss += bfd(x[i]) * bfd(x[i]);
  const double r = 1 / sqrt(ss / D + 1e-6);
  for (int i = 0; i < D; i++) y[i] = test_round_bf16(bfd(w[i]) * test_round_bf16(bfd(x[i]) * r)) * sigmoid_d(bfd(z[i]));
}

typedef struct { uint16_t *o, *ht, *cs; } prefill_out;   // ht: the final state, fp16

// the chunked prefill of T tokens from an empty state: the conv + gating front end, the conv window, the cumulative gate, A = (I + K K^T)^-1 and the scan
static prefill_out prefill(const layer *l, const uint16_t *dqkv, const uint16_t *da, const uint16_t *db, int T) {
  prefill_out r;
  uint16_t *q = dput(NULL, (size_t)T * QKH * D * 2), *k = dput(NULL, (size_t)T * QKH * D * 2), *v = dput(NULL, (size_t)T * VH * D * 2);
  float *g = dput(NULL, (size_t)T * VH * 4), *beta = dput(NULL, (size_t)T * VH * 4);
  r.cs = dput(NULL, (size_t)2 * DIM * 3 * 2);   // slot 0 is the null slot: the sequence lives in slot 1
  const int ci_h = 1, cu_h[2] = {0, T};
  const uint8_t hi_h = 0;
  int *ci = dput(&ci_h, 4), *cu = dput(cu_h, 8);
  uint8_t *hi = dput(&hi_h, 1);
  const GCArgs gc = {.x = dqkv, .sx = DIM, .w = l->dconv, .cs = r.cs, .cs_seq = DIM * 3, .cs_dim = 3, .cs_tok = 1, .ci = ci, .hi = hi, .cu = cu, .a = da, .sa = VH, .b = db,
                     .sb = VH, .alog = l->dalog, .dtb = l->ddtb, .q = q, .k = k, .v = v, .g = g, .beta = beta, .L = T, .nseq = 1, .H = QKH, .HV = VH, .null_id = 0,
                     .pad_id = -1, .g_exp = 0};
  MUST0(op_gdn_conv(&gc, 64));
  const CSArgs cs = {.x = dqkv, .sx = DIM, .cs = r.cs, .cs_seq = DIM * 3, .cs_dim = 3, .cs_tok = 1, .ci = ci, .hi = hi, .cu = cu, .dim = DIM, .ci_st = 1, .hi_st = 1,
                     .cu_st = 1, .nseq = 1, .null_id = 0, .pad_id = -1};
  MUST0(op_conv_state(&cs));
  MUST0(op_gdn_cumsum(g, T, VH));
  uint16_t *A = dput(NULL, (size_t)T * VH * 64 * 2);
  const GKArgs gk = {.k = k, .beta = beta, .g = g, .ai = A, .T = T, .H = VH, .Hg = QKH};
  MUST0(op_gdn_kkt(&gk, (T + 63) / 64));
  r.o = dput(NULL, (size_t)T * VH * D * 2);
  r.ht = dput(NULL, SSM * 2);
  const GSArgs gs = {.q = q, .k = k, .v = v, .g = g, .beta = beta, .A = A, .o = r.o, .ht = r.ht, .scale = 0.08838834764831845f, .T = T, .H = VH, .Hg = QKH, .store_ht = 1};
  MUST0(op_gdn_scan(&gs, 1));
  return r;
}

static void check_layer(const layer *l, int T) {
  uint16_t *x = rand_bf16((size_t)(T + 1) * HID, 1.5f), *dx = dput(x, (size_t)(T + 1) * HID * 2);
  uint16_t *dqkv = qlin(dx, l->dqkv, T, DIM, HID), *db = qlin(dx, l->db, T, VH, HID), *da = qlin(dx, l->da, T, VH, HID);
  prefill_out p = prefill(l, dqkv, da, db, T);
  // the decode step takes the last token's projections from a one-row launch
  uint16_t *dx1 = dput(x + (size_t)T * HID, HID * 2);
  uint16_t *dqkv1 = qlin(dx1, l->dqkv, 1, DIM, HID), *dz1 = qlin(dx1, l->dz, 1, VH * D, HID), *db1 = qlin(dx1, l->db, 1, VH, HID), *da1 = qlin(dx1, l->da, 1, VH, HID);
  uint16_t *state = dput(NULL, SSM * 2), *conv = dput(NULL, (size_t)DIM * 3 * 2), *dba = dput(NULL, 2 * VH * 2), *dob = dput(NULL, (size_t)VH * D * 2);
  MUST0(dev_copy(state, p.ht, (size_t)SSM * 2));
  MUST0(dev_copy(conv, p.cs + (size_t)DIM * 3, (size_t)DIM * 3 * 2));
  MUST0(dev_copy(dba, db1, VH * 2));
  MUST0(dev_copy(dba + VH, da1, VH * 2));
  uint16_t *dy = dput(NULL, (size_t)VH * D * 2);
  unsigned *cnt = dput(NULL, (VH + QKH) * 4);
  const GdnDecArgs dec = {dqkv1, l->dconv, conv, dba, l->dalog, l->ddtb, state, dob, dz1, l->dnorm, dy, cnt, 1e-6f};
  MUST0(op_gdn_decode_norm(&dec));

  // the double recurrence over the kernels' own projections of all T + 1 tokens
  uint16_t *qkv = malloc((size_t)(T + 1) * DIM * 2), *b = malloc((size_t)(T + 1) * VH * 2), *a = malloc((size_t)(T + 1) * VH * 2);
  uint16_t *h = to_host(dqkv, (size_t)T * DIM * 2);
  memcpy(qkv, h, (size_t)T * DIM * 2);
  free(h);
  h = to_host(dqkv1, (size_t)DIM * 2);
  memcpy(qkv + (size_t)T * DIM, h, (size_t)DIM * 2);
  free(h);
  h = to_host(db, (size_t)T * VH * 2);
  memcpy(b, h, (size_t)T * VH * 2);
  free(h);
  h = to_host(db1, VH * 2);
  memcpy(b + (size_t)T * VH, h, VH * 2);
  free(h);
  h = to_host(da, (size_t)T * VH * 2);
  memcpy(a, h, (size_t)T * VH * 2);
  free(h);
  h = to_host(da1, VH * 2);
  memcpy(a + (size_t)T * VH, h, VH * 2);
  free(h);
  double *want = core_ref(l, T + 1, qkv, b, a);
  uint16_t *o = to_host(p.o, (size_t)T * VH * D * 2), *od = to_host(dob, (size_t)VH * D * 2);
  const double ep = rel_l2(o, want, (size_t)T * VH * D), ed = rel_l2(od, want + (size_t)T * VH * D, (size_t)VH * D);
  CHECK(ep < 1e-2, "T %d: the prefill's relative error against the double recurrence is %.4f", T, ep);
  CHECK(ed < 1e-2, "T %d: the decode step (state handed over) relative error is %.4f", T, ed);
  uint16_t *z1 = to_host(dz1, (size_t)VH * D * 2), *yd = to_host(dy, (size_t)VH * D * 2);
  double *wy = malloc((size_t)VH * D * 8);
  for (int hv = 0; hv < VH; hv++) gnorm_ref(od + hv * D, z1 + hv * D, l->norm, wy + hv * D);
  close_bf16("the decode step's output norm", yd, wy, (size_t)VH * D, 0);
  free(z1); free(yd); free(wy);
  unsigned *c = to_host(cnt, (VH + QKH) * 4);
  int nz = 0;
  for (int i = 0; i < VH + QKH; i++) nz += c[i] != 0;
  CHECK(!nz, "T %d: %d tickets left nonzero", T, nz);

  // the projections themselves: b and a on every row, qkv on the first and the last
  double *wb = ref_gemm(x, l->wb, T, VH, HID);
  close_bf16("gate b projection", b, wb, (size_t)T * VH, 1e-4);
  double *wa = ref_gemm(x, l->wa, T, VH, HID);
  close_bf16("gate a projection", a, wa, (size_t)T * VH, 1e-4);
  uint16_t *rows2 = malloc(2 * HID * 2), *got2 = malloc(2 * DIM * 2);
  memcpy(rows2, x, HID * 2);
  memcpy(rows2 + HID, x + (size_t)(T - 1) * HID, HID * 2);
  memcpy(got2, qkv, DIM * 2);
  memcpy(got2 + DIM, qkv + (size_t)(T - 1) * DIM, DIM * 2);
  double *wq = ref_gemm(rows2, l->wqkv, 2, DIM, HID);
  close_bf16("qkv projection (first and last row)", got2, wq, 2 * DIM, 1e-4);
  free(x); free(qkv); free(b); free(a); free(want); free(o); free(od); free(c); free(wb); free(wa); free(rows2); free(got2); free(wq);
}

static void check_gnorm(const layer *l) {
  static const int rows[] = {1, 7, 8, 9, 256};
  for (int i = 0; i < 5; i++) {
    const int n = rows[i];
    uint16_t *x = rand_bf16((size_t)n * D, 2.0f), *z = rand_bf16((size_t)n * D, 3.0f), *dy = dput(NULL, (size_t)n * D * 2);
    const GnormArgs a = {dput(x, (size_t)n * D * 2), dput(z, (size_t)n * D * 2), l->dnorm, dy, D, D, D, n, 1e-6f};
    MUST0(op_gnorm(&a));
    uint16_t *y = to_host(dy, (size_t)n * D * 2);
    double *want = malloc((size_t)n * D * 8);
    for (int r = 0; r < n; r++) gnorm_ref(x + (size_t)r * D, z + (size_t)r * D, l->norm, want + (size_t)r * D);
    char what[48];
    snprintf(what, sizeof what, "gnorm, %d rows", n);
    close_bf16(what, y, want, (size_t)n * D, 0);
    free(x); free(z); free(y); free(want);
  }
}

// op_gdn_decode_norm against the three ops it fuses, over consecutive steps
static void check_fused(const layer *l) {
  uint16_t *s0 = malloc(SSM * 2);
  for (size_t i = 0; i < SSM; i++) s0[i] = test_fp16(0.05f * test_normal());
  uint16_t *c0 = rand_bf16((size_t)DIM * 3, 1.0f);
  uint16_t *s_ref = dput(s0, SSM * 2), *s_got = dput(s0, SSM * 2), *c_ref = dput(c0, (size_t)DIM * 6), *c_got = dput(c0, (size_t)DIM * 6);
  unsigned *cnt = dput(NULL, (VH + QKH) * 4);
  uint16_t *cv = dput(NULL, DIM * 2), *o_ref = dput(NULL, (size_t)VH * D * 2), *o_got = dput(NULL, (size_t)VH * D * 2), *y_ref = dput(NULL, (size_t)VH * D * 2),
           *y_got = dput(NULL, (size_t)VH * D * 2);
  int bad_o = 0, bad_y = 0, bad_s = 0, bad_c = 0, bad_t = 0;
  for (int step = 0; step < 6; step++) {
    uint16_t *x = rand_bf16(DIM, 1.0f), *ba = rand_bf16(2 * VH, 1.0f), *z = rand_bf16((size_t)VH * D, 2.0f);
    uint16_t *dx = dput(x, DIM * 2), *dba = dput(ba, 2 * VH * 2), *dz = dput(z, (size_t)VH * D * 2);
    MUST0(op_conv_update(dx, l->dconv, c_ref, cv, DIM));
    MUST0(op_gdn_decode(cv, dba, l->dalog, l->ddtb, s_ref, o_ref));
    const GnormArgs gn = {o_ref, dz, l->dnorm, y_ref, D, D, D, VH, 1e-6f};
    MUST0(op_gnorm(&gn));
    const GdnDecArgs a = {dx, l->dconv, c_got, dba, l->dalog, l->ddtb, s_got, o_got, dz, l->dnorm, y_got, cnt, 1e-6f};
    MUST0(op_gdn_decode_norm(&a));
    uint16_t *h1 = to_host(o_ref, (size_t)VH * D * 2), *h2 = to_host(o_got, (size_t)VH * D * 2);
    bad_o += !!memcmp(h1, h2, (size_t)VH * D * 2);
    free(h1); free(h2);
    h1 = to_host(y_ref, (size_t)VH * D * 2), h2 = to_host(y_got, (size_t)VH * D * 2);
    bad_y += !!memcmp(h1, h2, (size_t)VH * D * 2);
    free(h1); free(h2);
    h1 = to_host(s_ref, SSM * 2), h2 = to_host(s_got, SSM * 2);
    bad_s += !!memcmp(h1, h2, SSM * 2);
    free(h1); free(h2);
    h1 = to_host(c_ref, (size_t)DIM * 6), h2 = to_host(c_got, (size_t)DIM * 6);
    bad_c += !!memcmp(h1, h2, (size_t)DIM * 6);
    free(h1); free(h2);
    unsigned *t = to_host(cnt, (VH + QKH) * 4);
    for (int i = 0; i < VH + QKH; i++) bad_t += t[i] != 0;
    free(t); free(x); free(ba); free(z);
  }
  CHECK(!bad_o, "op_gdn_decode_norm: the core output differs from op_gdn_decode in %d of 6 steps", bad_o);
  CHECK(!bad_y, "op_gdn_decode_norm: the normed output differs from op_gnorm in %d of 6 steps", bad_y);
  CHECK(!bad_s, "op_gdn_decode_norm: the recurrent state differs from op_gdn_decode's in %d of 6 steps", bad_s);
  CHECK(!bad_c, "op_gdn_decode_norm: the conv windows differ from op_conv_update's in %d of 6 steps", bad_c);
  CHECK(!bad_t, "op_gdn_decode_norm: %d tickets left nonzero", bad_t);
  free(s0); free(c0);
}

static void check_rejections(void) {
  void *buf = dput(NULL, 1 << 20);
  for (int i = 0; i < 12; i++) {   // each of its twelve pointers is needed
    const void *ptrs[12];
    for (int j = 0; j < 12; j++) ptrs[j] = buf;
    ptrs[i] = NULL;
    GdnDecArgs a = {0};
    memcpy(&a, ptrs, sizeof ptrs);
    a.eps = 1e-6f;
    CHECK(op_gdn_decode_norm(&a) == -1, "op_gdn_decode_norm without pointer %d is rejected", i);
  }
  GdnDecArgs all = {0};
  const void *ptrs[12];
  for (int j = 0; j < 12; j++) ptrs[j] = buf;
  memcpy(&all, ptrs, sizeof ptrs);
  all.eps = -1.0f;
  CHECK(op_gdn_decode_norm(&all) == -1, "op_gdn_decode_norm with a negative eps is rejected");

  uint16_t *xb = dput(NULL, 4 * D * 2);
  const GnormArgs good = {xb, xb, xb, xb, D, D, D, 4, 1e-6f};
  GnormArgs bad[6];
  for (int i = 0; i < 6; i++) bad[i] = good;
  bad[0].ldx = 127;
  bad[1].ldz = 64;
  bad[2].ldy = 100;
  bad[3].rows = -1;
  bad[4].eps = -1.0f;
  bad[5].w = NULL;
  CHECK(op_gnorm(&good) == 0, "op_gnorm of 4 rows");
  GnormArgs none = good;
  none.rows = 0;
  CHECK(op_gnorm(&none) == 0, "op_gnorm of no rows");
  for (int i = 0; i < 6; i++) CHECK(op_gnorm(&bad[i]) == -1, "op_gnorm rejection %d", i);
  dev_sync();
}

int main(void) {
  if (dev_init()) return test_skip("no GPU");
  test_seed(3);
  layer l = make_layer();
  static const int ts[] = {1, 5, 64, 70, 200};
  for (int i = 0; i < 5; i++) check_layer(&l, ts[i]);
  check_fused(&l);
  check_gnorm(&l);
  check_rejections();
  return test_end();
}
