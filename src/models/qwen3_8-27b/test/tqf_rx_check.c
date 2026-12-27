// op_rxf (kernels/tqf.hip, rxf_*): Qwen3.8's fused trellis GEMV of one row (decode), every bits instance and row-block count, each fused input (gated RMSNorm,
// attention gate, residual add + RMSNorm) and output (the partial sums of squares (pss), the addnorm's extra row blocks (ba), rout (exact)), against the product
// in double of the rotated, formed input with the exact code values on sampled output columns (3 % relative error, 6 % with one row block); and the qkvz GEMV whose first rows become the causal conv + SiLU of the GDN layer (the unfused GEMV followed by op_conv_update, bit for bit; bad row
// counts and inputs rejected).
#pragma GCC optimize("O3")
#include "gdn.h"   // op_conv_update, the unfused reference of the conv rows
#include "tqf_test.h"

static const int INST[4] = {3, 4, 5, 6};   // the bits instances

// one call of mode (0 plain, 1 SiluAndMul, 2 gated RMSNorm, 3 attention gate, 4 residual add + RMSNorm) on lin l, with the extra: 0 none, 1 pss, 2 bw (mode 4)
static void rx_case(lin *l, int mode, int extra) {
  const int K = l->K, N = l->N;
  mat x = mat_new(1, mode == 1 ? 2 * K : K, 0, 2), z = mat_new(1, K, 0, 2), y = mat_zero(1, N, 0), rout = mat_zero(1, K, 0), res = mat_new(1, K, 0, 2), pres = mat_new(1, N, 0, 2), bay = mat_zero(1, 40, 0);
  q8mat bq = q8m_new(40, K, 2);
  const mat bw = bq.m;
  vec nw = vec_new(mode == 4 ? K : 128, mode == 4 ? 0.1f : 0.2f, mode == 4 ? 0 : 1);
  float *pss = dput(NULL, (size_t)l->nb * 4);
  rxf_args a = {.x = x.d, .y = y.d, .gated = mode};
  double *inp = calloc((size_t)K, 8), *nrm = calloc((size_t)K, 8);
  uint16_t rout_ref[6144];
  if (mode == 0) { double *p = plain_rows(&x, 1, K); memcpy(inp, p, (size_t)K * 8); free(p); }
  if (mode == 1) form_silu(&x, 1, K, inp);
  if (mode == 2) { a.z = z.d; a.nw = nw.d; form_gnorm(&x, &z, &nw, 1, K, inp); }
  if (mode == 3) { a.z = z.d; a.zgrp = K; a.zgst = K; form_sgate(&x, &z, K, K, 1, K, inp); }
  if (mode == 4) {
    a.z = res.d; a.nw = nw.d; a.rout = rout.d;
    form_addnorm(&x, &res, &nw, 1, K, nrm, rout_ref);
    memcpy(inp, nrm, (size_t)K * 8);
    if (extra == 2) { a.bw = bq.q; a.bs = bq.s; a.nba = 40; a.bay = bay.d; }
  }
  if (extra == 1) { a.pres = pres.d; a.pss = pss; }
  const int rc = rxf(l, a);
  char what[96];
  snprintf(what, sizeof what, "rx k%d nb %d K %d mode %d extra %d", l->k, l->nb, K, mode, extra);
  if (!CHECK(rc == 0, "%s: op returned %d", what, rc)) goto done;
  // one row block samples only 4 columns: the int8 activation noise of a small K spreads the error to 2-4 % there (a layout or mode bug gives ~1)
  lin_check_tol(what, l, &y, 1, inp, l->nb == 1 ? 2 * TOL : TOL);
  if (mode == 4) {
    mat_get(&rout, 1);
    CHECK(!memcmp(rout.h, rout_ref, (size_t)K * 2), "%s: rout is the exact bf16(x + res)", what);
    if (extra == 2) {
      mat_get(&bay, 1);
      double e = 0, w = 0;
      for (int j = 0; j < 40; j++) {
        double s = 0;
        for (int c = 0; c < K; c++) s += nrm[c] * mat_at(&bw, j, c);
        e += (mat_at(&bay, 0, j) - s) * (mat_at(&bay, 0, j) - s);
        w += s * s;
      }
      CHECK_REL("rx ba", sqrt(e / w), 0.004);
    }
  }
  if (extra == 1) pss_check("rx pss", pss, l->nb, &y, &pres, 1, N);
done:
  free(inp); free(nrm);
}

static void run_cases(void) {
  const int SH[6][2] = {{1, 128}, {2, 640}, {8, 5120}, {20, 5120}, {68, 5120}, {4, 6144}};   // row blocks, K
  for (int i = 0; i < 4; i++)
    for (int s = 0; s < 6; s++) {
      const int nb = SH[s][0];
      lin L = lin_new(nb * 256, SH[s][1], INST[i], 1);
      for (int mode = 0; mode < 5; mode++) {   // plain and SiluAndMul: with pss only (op_tq_gemv's test covers them without)
        if (mode >= 2) rx_case(&L, mode, 0);
        rx_case(&L, mode, 1);
        if (mode == 4) rx_case(&L, mode, 2);
      }
      lin_free(&L);
    }
}

// the first CR outputs become the causal conv + SiLU update of the GDN layer's channels instead of being stored
static void run_conv(void) {
  const int N = 2048, CR = 512;
  for (int i = 0; i < 4; i++) {
    const int cfgs[3][2] = {{5120, 0}, {5120, 8}, {4096, 1}};   // K, splits; the last has a single K-slice: no split-K finish
    for (int c = 0; c < 3; c++) {
      const int K = cfgs[c][0], sp = cfgs[c][1];
      lin L = lin_new(N, K, INST[i], 1);
      mat x = mat_new(1, K, 0, 2), res = mat_new(1, K, 0, 2), w = mat_new(CR, 4, 0, 1), st0 = mat_new(CR, 3, 0, 1);
      vec nw = vec_new(K, 0.1f, 0);
      mat y = mat_zero(1, N, 0), yf = mat_zero(1, N, 0), out_ref = mat_zero(1, CR, 0), out = mat_zero(1, CR, 0), st_ref = mat_zero(CR, 3, 0), st = mat_zero(CR, 3, 0);
      mat ro = mat_zero(1, K, 0);
      const rxf_args base = {.x = x.d, .splits = sp, .gated = 4, .z = res.d, .nw = nw.d, .rout = ro.d};
      rxf_args a = base;
      a.y = y.d;
      CHECK(rxf(&L, a) == 0, "unfused GEMV");
      dev_upload(st_ref.d, st0.h, (size_t)CR * 3 * 2);
      CHECK(op_conv_update(y.d, w.d, st_ref.d, out_ref.d, CR) == 0, "op_conv_update");
      dev_upload(st.d, st0.h, (size_t)CR * 3 * 2);
      rx_conv cv = {st.d, w.d, out.d, CR};
      a.y = yf.d;
      a.cv = &cv;
      char what[96];
      snprintf(what, sizeof what, "k%d K %d splits %d", L.k, K, sp);
      if (CHECK(rxf(&L, a) == 0, "%s: fused GEMV", what)) {
        mat_get(&y, 1); mat_get(&yf, 1); mat_get(&out, 1); mat_get(&out_ref, 1); mat_get(&st, CR); mat_get(&st_ref, CR);
        CHECK(!memcmp(out.h, out_ref.h, (size_t)CR * 2), "%s: conv output equals conv_update of the unfused y bit for bit", what);
        CHECK(!memcmp(st.h, st_ref.h, (size_t)CR * 3 * 2), "%s: conv state equals the unfused one bit for bit", what);
        int zero = 1;
        for (int n = 0; n < CR; n++) zero &= yf.h[n] == 0;
        CHECK(zero && !memcmp(yf.h + CR, y.h + CR, (size_t)(N - CR) * 2), "%s: the other rows are the unfused y and the conv rows are not stored", what);
      }
      cv.rows = 100;
      CHECK(rxf(&L, a) < 0, "conv rows not a multiple of 256 rejected");
      cv.rows = CR;
      a.gated = 0;
      CHECK(rxf(&L, a) < 0, "conv with a gated mode other than 4 rejected");
      lin_free(&L);
    }
  }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(33);
  run_cases();
  run_conv();
  return test_end();
}
