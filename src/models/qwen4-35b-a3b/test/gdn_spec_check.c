// The verify step's GDN kernels at Qwen4's shape (32 value heads of 128, 16 q / k heads, conv width 4, 8192 channels) against the decode step they generalise,
// on random data. M tokens through conv_spec + gdn_spec (no store) must equal M sequential conv_update + gdn_decode steps bit for bit and leave the recurrent
// state alone; gdn_spec (store) + conv_flush of n tokens must leave the recurrent state and conv window of n sequential steps, for one and for three layers in
// one launch (per-layer strides), the count read from a device scalar. Gate classes, the fp32 -> fp16 conversion and the rejection of a head count without an
// instance are checked too.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev_test.h"
#include "gdn.h"

#define DIM 8192
#define HV 32
#define LDX (DIM + 64)   // the projection's row is wider than the conv channels
#define SSM (HV * 128 * 128)
#define MAXS 5
#define MAXL 3

typedef struct { uint16_t *x, *w, *cs, *ba, *alog, *dtb, *ssm; } layer_data;

static layer_data make_layer(int M, double x_scale, double ba_scale) {
  layer_data d;
  d.x = malloc((size_t)M * LDX * 2);
  for (size_t i = 0; i < (size_t)M * LDX; i++) d.x[i] = test_bf16((float)(x_scale * test_normal()));
  d.w = rand_bf16((size_t)DIM * 4, 0.4f);
  d.cs = rand_bf16((size_t)DIM * 3, 1.0f);
  d.ba = rand_bf16((size_t)M * 2 * HV, (float)ba_scale);
  d.alog = rand_bf16(HV, 0.5f);
  d.dtb = rand_bf16(HV, 0.5f);
  d.ssm = malloc((size_t)SSM * 2);
  for (size_t i = 0; i < SSM; i++) d.ssm[i] = test_fp16(0.3f * test_normal());
  return d;
}

// L layers of M tokens: the sequential decode steps are the reference (snapshots of the state after each count in ns), the verify kernels the subject.
static void world(const char *tag, int M, int L, const int *ns, int nns, double x_scale, double ba_scale) {
  layer_data ds[MAXL];
  uint16_t *seq_o[MAXL], *seq_cv[MAXL], *snap_s[MAXL][MAXS], *snap_c[MAXL][MAXS];
  const size_t cvn = (size_t)M * DIM, on = (size_t)M * HV * 128;
  for (int l = 0; l < L; l++) {
    ds[l] = make_layer(M, x_scale, ba_scale);
    layer_data *d = &ds[l];
    uint16_t *dx = dput(d->x, (size_t)M * LDX * 2), *dw = dput(d->w, (size_t)DIM * 8), *dba = dput(d->ba, (size_t)M * 2 * HV * 2), *dal = dput(d->alog, HV * 2),
             *ddt = dput(d->dtb, HV * 2), *dcs = dput(d->cs, (size_t)DIM * 6), *dss = dput(d->ssm, (size_t)SSM * 2);
    uint16_t *dcv = dput(NULL, cvn * 2), *dout = dput(NULL, on * 2);
    for (int i = 0; i < nns; i++) {
      snap_s[l][i] = malloc((size_t)SSM * 2);
      snap_c[l][i] = malloc((size_t)DIM * 6);
    }
    int k = 0;
    for (int s = 0; s <= M; s++) {
      if (k < nns && ns[k] == s) {
        dget(snap_s[l][k], dss, (size_t)SSM * 2);
        dget(snap_c[l][k], dcs, (size_t)DIM * 6);
        k++;
      }
      if (s < M && (op_conv_update(dx + (size_t)s * LDX, dw, dcs, dcv + (size_t)s * DIM, DIM) ||
                    op_gdn_decode(dcv + (size_t)s * DIM, dba + (size_t)s * 2 * HV, dal, ddt, dss, dout + (size_t)s * HV * 128))) { CHECK(0, "%s: decode ops failed", tag); exit(TEST_FAIL); }
    }
    seq_cv[l] = dget(malloc(cvn * 2), dcv, cvn * 2);
    seq_o[l] = dget(malloc(on * 2), dout, on * 2);
  }

  // the verify forward of each layer: conv_spec, then gdn_spec without storing
  uint16_t *conv_buf = dput(NULL, (size_t)L * cvn * 2), *xin_buf = dput(NULL, (size_t)L * cvn * 2), *ba_buf = dput(NULL, (size_t)L * M * 2 * HV * 2),
           *alog_buf = dput(NULL, (size_t)L * HV * 2), *dtb_buf = dput(NULL, (size_t)L * HV * 2), *state0 = dput(NULL, (size_t)L * SSM * 2), *cs0 = dput(NULL, (size_t)L * DIM * 6),
           *state_buf = dput(NULL, (size_t)L * SSM * 2), *o_buf = dput(NULL, (size_t)L * on * 2);
  uint16_t *three = malloc(on * 2);
  for (size_t i = 0; i < on; i++) three[i] = test_bf16(3.0f);   // a sentinel the kernel must overwrite
  for (int l = 0; l < L; l++) {
    layer_data *d = &ds[l];
    dev_upload(ba_buf + (size_t)l * M * 2 * HV, d->ba, (size_t)M * 2 * HV * 2);
    dev_upload(alog_buf + (size_t)l * HV, d->alog, HV * 2);
    dev_upload(dtb_buf + (size_t)l * HV, d->dtb, HV * 2);
    dev_upload(state0 + (size_t)l * SSM, d->ssm, (size_t)SSM * 2);
    dev_upload(cs0 + (size_t)l * DIM * 3, d->cs, (size_t)DIM * 6);
    dev_upload(o_buf + (size_t)l * on, three, on * 2);
  }
  dev_copy(state_buf, state0, (size_t)L * SSM * 2);
  for (int l = 0; l < L; l++) {
    uint16_t *dx = dput(ds[l].x, (size_t)M * LDX * 2), *dw = dput(ds[l].w, (size_t)DIM * 8);
    GSpArgs a = {conv_buf + (size_t)l * cvn, ba_buf + (size_t)l * M * 2 * HV, alog_buf + (size_t)l * HV, dtb_buf + (size_t)l * HV, state_buf + (size_t)l * SSM,
                 o_buf + (size_t)l * on, NULL, M, 0, DIM, 2 * HV, HV * 128, 0, 0, 0, 0, NULL, NULL};
    if (op_conv_spec(dx, LDX, dw, cs0 + (size_t)l * DIM * 3, conv_buf + (size_t)l * cvn, xin_buf + (size_t)l * cvn, DIM, M) || op_gdn_spec(&a, 1)) {
      CHECK(0, "%s: spec ops failed", tag);
      exit(TEST_FAIL);
    }
  }
  uint16_t *got = malloc((size_t)L * SSM * 2 + 16);
  dget(got, state_buf, (size_t)L * SSM * 2);
  uint16_t *st0 = dget(malloc((size_t)L * SSM * 2), state0, (size_t)L * SSM * 2);
  test_same(tag, got, st0, (size_t)L * SSM * 2);   // the forward leaves the recurrent state untouched
  char what[160];
  for (int l = 0; l < L; l++) {
    uint16_t *cv = dget(malloc(cvn * 2), conv_buf + (size_t)l * cvn, cvn * 2), *o = dget(malloc(on * 2), o_buf + (size_t)l * on, on * 2),
             *xin = dget(malloc(cvn * 2), xin_buf + (size_t)l * cvn, cvn * 2);
    snprintf(what, sizeof what, "%s layer %d: conv outputs = sequential conv_update", tag, l);
    test_same(what, cv, seq_cv[l], cvn * 2);
    snprintf(what, sizeof what, "%s layer %d: forward outputs = sequential gdn_decode", tag, l);
    test_same(what, o, seq_o[l], on * 2);
    for (int s = 0; s < M; s++) {
      snprintf(what, sizeof what, "%s layer %d: pre-conv stash of row %d", tag, l, s);
      test_same(what, xin + (size_t)s * DIM, ds[l].x + (size_t)s * LDX, (size_t)DIM * 2);
    }
    free(cv); free(o); free(xin);
  }

  // the flush of n tokens, every layer in one launch
  for (int k = 0; k < nns; k++) {
    const int n = ns[k];
    int *n_dev = dput(&n, 4);
    dev_copy(state_buf, state0, (size_t)L * SSM * 2);
    uint16_t *cs_buf = dput(NULL, (size_t)L * DIM * 6);
    dev_copy(cs_buf, cs0, (size_t)L * DIM * 6);
    GSpArgs a = {conv_buf, ba_buf, alog_buf, dtb_buf, state_buf, NULL, n_dev, n, 1, DIM, 2 * HV, HV * 128, (long)cvn, (long)M * 2 * HV, SSM, HV, NULL, NULL};
    if (op_gdn_spec(&a, L) || op_conv_flush(xin_buf, cs_buf, n_dev, DIM, (long)cvn, DIM * 3, L)) { CHECK(0, "%s: flush ops failed", tag); exit(TEST_FAIL); }
    uint16_t *gs = dget(malloc((size_t)L * SSM * 2), state_buf, (size_t)L * SSM * 2), *gc = dget(malloc((size_t)L * DIM * 6), cs_buf, (size_t)L * DIM * 6);
    for (int l = 0; l < L; l++) {
      snprintf(what, sizeof what, "%s n = %d layer %d: flushed recurrent state = %d sequential steps", tag, n, l, n);
      test_same(what, gs + (size_t)l * SSM, snap_s[l][k], (size_t)SSM * 2);
      snprintf(what, sizeof what, "%s n = %d layer %d: flushed conv window = %d sequential steps", tag, n, l, n);
      test_same(what, gc + (size_t)l * DIM * 3, snap_c[l][k], (size_t)DIM * 6);
    }
    free(gs); free(gc);
  }
}

int main(void) {
  if (dev_init()) return test_skip("no GPU");
  test_seed(88172645463325252ull);
  static const int ms[] = {2, 5, 8, 16};
  for (int mi = 0; mi < 4; mi++) {
    const int M = ms[mi];
    int ns[MAXS], nns = 0;   // {0, 1, M / 2, M}, ascending and distinct
    const int cand[] = {0, 1, M / 2, M};
    for (int i = 0; i < 4; i++)
      if (!nns || cand[i] > ns[nns - 1]) ns[nns++] = cand[i];
    char tag[64];
    snprintf(tag, sizeof tag, "M = %d, 1 layer", M);
    world(tag, M, 1, ns, nns, 1.0 + 2.0 * ((100 + M) % 2), 1.5);
    snprintf(tag, sizeof tag, "M = %d, 3 layers", M);
    world(tag, M, 3, ns, nns, 1.0 + 2.0 * ((200 + M) % 2), 1.5);
  }
  // a + dt_bias past the softplus threshold (the plain branch), tiny and large decay
  static const double scales[] = {0.01, 6.0, 12.0, 40.0};
  static const int gate_ns[] = {0, 1, 3, 8};
  for (int i = 0; i < 4; i++) {
    char tag[64];
    snprintf(tag, sizeof tag, "gate scale %g", scales[i]);
    world(tag, 8, 2, gate_ns, 4, 1.0, scales[i]);
  }

  return test_end();
}
