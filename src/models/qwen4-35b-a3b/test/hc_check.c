// C test of Qwen4's hyper-connection kernels (kernels/hc.hip) on random weights, against the module's math in double with each intermediate rounded to bf16 as the
// module's tensor is (model_test.h: hc_ref_row):
//   op_hc_pre   the mixed block input and the injection weights, with the block's weights (injection) and the final mixer's (none), 8-bit, M = 1 .. 300; nothing
//               written past HC_WORK; hc != 4 and a matrix without its scales refused
//   one-row bits  2 to 16 rows (a verify step) give every row the bits of the one-row call, as the verify needs
//   op_hc_post  the stream update bit for bit bf16(x + bf16(y * inj)), in place too; with a norm (2 to 16 rows: hc_post_rms, more: hc_post_norm) the same stream,
//               a norm that op_hc_pre takes (normed = 1) to the bits of the one it makes itself; refused for one row and for unaligned rows
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

#define H MODEL_HIDDEN
#define HC MODEL_HC
#define HH MODEL_STREAM
#define R MODEL_HC_RANK

static uint16_t SEVEN;   // bf16 7.0: the guard past a work buffer

static int hc_pre(const hc_site *s, int combine, const void *x, void *mixed, void *inj, void *work, int M, int normed) {
  const HcPreArgs a = {x, s->d_nw, s->d_down, s->d_up, combine ? s->d_inj : NULL, mixed, combine ? inj : NULL, work, M, H, HC, R, MODEL_EPS, normed,
                       s->s_down, s->s_up, combine ? s->s_inj : NULL};
  return op_hc_pre(&a);
}

// the stream x [M][HH] (bf16 on the device) through post, norm and the next pre: everything the fused kernels promise
static void check_post(const hc_site *s, const char *what, const uint16_t *x, void *dx, const uint16_t *inj, void *dinj, int M) {
  uint16_t *y = rand_bf16((size_t)M * H, 1), *out = malloc((size_t)M * HH * 2), *got = malloc((size_t)M * HH * 2);
  void *dy = dput(y, (size_t)M * H * 2), *dout = dput(NULL, (size_t)M * HH * 2);
  for (int m = 0; m < M; m++)
    for (int k = 0; k < HH; k++)
      out[(size_t)m * HH + (size_t)k] = test_bf16((float)bfd(x[(size_t)m * HH + (size_t)k]) + test_round_bf16((float)bfd(y[(size_t)m * H + (size_t)k % H]) * (float)bfd(inj[m * HC + k / H])));
  const HcPostArgs pa = {dx, dy, dinj, dout, M, H, HC, NULL, NULL, MODEL_EPS, NULL, NULL, NULL};
  MUST0(op_hc_post(&pa));
  dget(got, dout, (size_t)M * HH * 2);
  char msg[160];
  snprintf(msg, sizeof msg, "%s: post is x + y * inj", what);
  test_same(msg, got, out, (size_t)M * HH * 2);
  void *din = dput(x, (size_t)M * HH * 2);   // in place
  const HcPostArgs ip = {din, dy, dinj, din, M, H, HC, NULL, NULL, MODEL_EPS, NULL, NULL, NULL};
  MUST0(op_hc_post(&ip));
  dget(got, din, (size_t)M * HH * 2);
  snprintf(msg, sizeof msg, "%s: post in place", what);
  test_same(msg, got, out, (size_t)M * HH * 2);

  // with the next norm: one row refuses (its pre forms the norm itself); rows not 16-byte aligned are refused
  void *work = dput(NULL, (size_t)HC_WORK(M, H, HC, R) * 2), *st = dput(x, (size_t)M * HH * 2);
  const HcPostArgs fa = {st, dy, dinj, st, M, H, HC, s->d_nw, work, MODEL_EPS, NULL, NULL, NULL};
  const int rc = op_hc_post(&fa);
  if (M == 1) {
    CHECK(rc == -1, "%s: post with a norm rejects one row", what);
    return;
  }
  MUST0(rc);
  dget(got, st, (size_t)M * HH * 2);
  snprintf(msg, sizeof msg, "%s: fused post's stream", what);
  test_same(msg, got, out, (size_t)M * HH * 2);
  const HcPostArgs ua = {st, (const uint16_t *)((const char *)dy + 2), dinj, st, M, H, HC, s->d_nw, work, MODEL_EPS, NULL, NULL, NULL};
  CHECK(op_hc_post(&ua) == -1, "%s: an unaligned y rejected", what);
  void *mixed_a = dput(NULL, (size_t)M * H * 2), *mixed_b = dput(NULL, (size_t)M * H * 2), *inj_a = dput(NULL, (size_t)M * HC * 2), *inj_b = dput(NULL, (size_t)M * HC * 2);
  void *work_a = dput(NULL, (size_t)HC_WORK(M, H, HC, R) * 2);
  MUST0(hc_pre(s, 1, st, mixed_a, inj_a, work_a, M, 0));
  uint16_t *na = malloc((size_t)M * HH * 2), *nb = malloc((size_t)M * HH * 2);
  dget(na, work_a, (size_t)M * HH * 2);
  dget(nb, work, (size_t)M * HH * 2);
  snprintf(msg, sizeof msg, "%s: the fused post's norm is op_hc_pre's own", what);
  test_same(msg, nb, na, (size_t)M * HH * 2);
  MUST0(hc_pre(s, 1, st, mixed_b, inj_b, work, M, 1));
  uint16_t *ma = malloc((size_t)M * H * 2), *mb = malloc((size_t)M * H * 2), *ia = malloc((size_t)M * HC * 2), *ib = malloc((size_t)M * HC * 2);
  dget(ma, mixed_a, (size_t)M * H * 2);
  dget(mb, mixed_b, (size_t)M * H * 2);
  dget(ia, inj_a, (size_t)M * HC * 2);
  dget(ib, inj_b, (size_t)M * HC * 2);
  snprintf(msg, sizeof msg, "%s: normed op_hc_pre, mixed", what);
  test_same(msg, mb, ma, (size_t)M * H * 2);
  snprintf(msg, sizeof msg, "%s: normed op_hc_pre, inj", what);
  test_same(msg, ib, ia, (size_t)M * HC * 2);
  if (M > 16) {   // with the 8-bit codes: no n, the inverse RMS instead, and hc_upmix forms n itself (normed = 2): the bits of the pre that norms for itself
    int8_t *xq;
    float *xs;
    MUST0(op_lin_xq(&xq, &xs));
    void *st2 = dput(x, (size_t)M * HH * 2), *work2 = dput(NULL, (size_t)HC_WORK(M, H, HC, R) * 2), *mixed_c = dput(NULL, (size_t)M * H * 2), *inj_c = dput(NULL, (size_t)M * HC * 2);
    const HcPostArgs xa = {st2, dy, dinj, st2, M, H, HC, s->d_nw, work2, MODEL_EPS, xq, xs, work2};
    MUST0(op_hc_post(&xa));
    MUST0(hc_pre(s, 1, st2, mixed_c, inj_c, work2, M, 2));
    uint16_t *mc = malloc((size_t)M * H * 2), *ic = malloc((size_t)M * HC * 2);
    dget(mc, mixed_c, (size_t)M * H * 2);
    dget(ic, inj_c, (size_t)M * HC * 2);
    snprintf(msg, sizeof msg, "%s: op_hc_pre on the codes and inverse RMS, mixed", what);
    test_same(msg, mc, ma, (size_t)M * H * 2);
    snprintf(msg, sizeof msg, "%s: op_hc_pre on the codes and inverse RMS, inj", what);
    test_same(msg, ic, ia, (size_t)M * HC * 2);
    free(mc); free(ic);
  }
  free(y); free(out); free(got); free(na); free(nb); free(ma); free(mb); free(ia); free(ib);
}

static void check(const hc_site *s, int M, int combine) {
  char what[64];
  snprintf(what, sizeof what, "%s M = %d", combine ? "block" : "mixer", M);
  uint16_t *x = rand_bf16((size_t)M * HH, 2);
  void *dx = dput(x, (size_t)M * HH * 2), *mixed = dput(NULL, (size_t)M * H * 2), *inj = dput(NULL, (size_t)M * HC * 2);
  const size_t nwork = (size_t)HC_WORK(M, H, HC, R);   // 64 elements past it that op_hc_pre must not write
  uint16_t *guard = malloc((nwork + 64) * 2), *back = malloc((nwork + 64) * 2);
  for (size_t i = 0; i < nwork + 64; i++) guard[i] = SEVEN;
  void *work = dput(guard, (nwork + 64) * 2);
  MUST0(hc_pre(s, combine, dx, mixed, inj, work, M, 0));
  dget(back, work, (nwork + 64) * 2);
  CHECK(!memcmp(back + nwork, guard + nwork, 128), "%s: op_hc_pre leaves what is past HC_WORK", what);
  uint16_t *got_m = malloc((size_t)M * H * 2), *got_i = malloc((size_t)M * HC * 2);
  dget(got_m, mixed, (size_t)M * H * 2);
  if (combine) dget(got_i, inj, (size_t)M * HC * 2);

  const HcPreArgs bad = {dx, s->d_nw, s->d_down, s->d_up, combine ? s->d_inj : NULL, mixed, combine ? inj : NULL, work, M, H, 3, R, MODEL_EPS, 0,
                         s->s_down, s->s_up, combine ? s->s_inj : NULL};
  CHECK(op_hc_pre(&bad) == -1, "%s: hc = 3 rejected", what);
  HcPreArgs noscale = bad;
  noscale.hc = HC;
  noscale.up_s = NULL;
  CHECK(op_hc_pre(&noscale) == -1, "%s: up without its scales rejected", what);

  if (M > 1 && M <= 16) {   // every row has the one-row call's bits
    void *m1 = dput(NULL, H * 2), *i1 = dput(NULL, HC * 2), *w1 = dput(NULL, (size_t)HC_WORK(1, H, HC, R) * 2);
    uint16_t rm[H], ri[HC];
    for (int i = 0; i < M; i++) {
      MUST0(hc_pre(s, combine, (const uint16_t *)dx + (size_t)i * HH, m1, i1, w1, 1, 0));
      dget(rm, m1, H * 2);
      CHECK(!memcmp(rm, got_m + (size_t)i * H, H * 2), "%s: row %d has the one-row bits (mixed)", what, i);
      if (combine) {
        dget(ri, i1, HC * 2);
        CHECK(!memcmp(ri, got_i + i * HC, HC * 2), "%s: row %d has the one-row bits (inj)", what, i);
      }
    }
  }

  // the module's values on every row of a small M, on the rows of a tile edge of a large one
  int rows[64], nr = 0;
  if (M <= 40) for (int i = 0; i < M; i++) rows[nr++] = i;
  else for (int i = 0; i < 8; i++) rows[nr++] = (int[]){0, 1, 15, 16, 17, M / 2, M - 2, M - 1}[i];
  uint16_t *gm = malloc((size_t)nr * H * 2), *gi = malloc((size_t)nr * HC * 2);
  double *wm = malloc((size_t)nr * H * 8), *wi = malloc((size_t)nr * HC * 8);
  for (int i = 0; i < nr; i++) {
    hc_ref_row(x + (size_t)rows[i] * HH, s, M > 16, wm + (size_t)i * H, combine ? wi + i * HC : NULL);
    memcpy(gm + (size_t)i * H, got_m + (size_t)rows[i] * H, H * 2);
    if (combine) memcpy(gi + i * HC, got_i + rows[i] * HC, HC * 2);
  }
  // 8 bits: the module holds bf16(q * s) while the kernels scale f32 sums of the codes, so a projection can sit an ulp off, and the mean over the streams, whose terms
  // nearly cancel at some features, shows that as up to ~1.5 ulp of the largest value
  const double slack = 0x1p-7;
  char msg[160];
  snprintf(msg, sizeof msg, "%s mixed", what);
  close_bf16(msg, gm, wm, (size_t)nr * H, slack);
  if (combine) {
    snprintf(msg, sizeof msg, "%s inj", what);
    close_bf16(msg, gi, wi, (size_t)nr * HC, slack);
  }
  free(gm); free(gi); free(wm); free(wi);
  if (combine) check_post(s, what, x, dx, got_i, inj, M);
  free(x); free(guard); free(back); free(got_m); free(got_i);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(5);
  SEVEN = test_bf16(7);
  const int Ms[] = {1, 2, 3, 8, 15, 16, 37, 130, 300};
  for (int combine = 1; combine >= 0; combine--) {
    const hc_site s = hc_random(combine, 1.0f);   // the norm weight is 1 + N(0, 1)
    for (size_t i = 0; i < sizeof Ms / sizeof *Ms; i++) check(&s, Ms[i], combine);
  }
  return test_end();
}
