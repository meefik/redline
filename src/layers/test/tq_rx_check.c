// op_tq_gemv (kernels/tq_gemv.hip, rx_*): the trellis GEMV of one row (decode), every bits instance, row-block count and input (plain, SiluAndMul), against
// the product in double of the rotated, formed input with the exact code values on sampled output columns (3 % relative error, 6 % with one row block: the
// activations are quantised to int8 inside the kernel; a layout or input bug gives ~1). Then: a row that is not 8-byte aligned
// (the LDS Hadamard kernel), no signs, split-K from 1 to 32 slices (40 rejected), and agreement with the M >= 2 kernel on the same row.
#pragma GCC optimize("O3")
#include "tq_gemv_test.h"

static const int INST[4] = {3, 4, 5, 6};   // the bits instances

// one call on lin l: silu 0 plain, 1 SiluAndMul ([gate | up] of 2K)
static void rx_case(lin *l, int silu) {
  const int K = l->K, N = l->N;
  mat x = mat_new(1, silu ? 2 * K : K, 0, 2), y = mat_zero(1, N, 0);
  double *inp = calloc((size_t)K, 8);
  if (silu) form_silu(&x, 1, K, inp);
  else { double *p = plain_rows(&x, 1, K); memcpy(inp, p, (size_t)K * 8); free(p); }
  const int rc = rx(l, (rx_args){.x = x.d, .y = y.d, .silu = silu});
  char what[96];
  snprintf(what, sizeof what, "rx k%d nb %d K %d silu %d", l->k, l->nb, K, silu);
  // one row block samples only 4 columns: the int8 activation noise of a small K spreads the error to 2-4 % there (a layout or input bug gives ~1)
  if (CHECK(rc == 0, "%s: op returned %d", what, rc)) lin_check_tol(what, l, &y, 1, inp, l->nb == 1 ? 2 * TOL : TOL);
  free(inp);
}

static void run_cases(void) {
  const int SH[6][2] = {{1, 128}, {2, 640}, {8, 5120}, {20, 5120}, {68, 5120}, {4, 6144}};   // row blocks, K
  for (int i = 0; i < 4; i++)
    for (int s = 0; s < 6; s++) {
      const int nb = SH[s][0];
      lin L = lin_new(nb * 256, SH[s][1], INST[i], 1);
      for (int silu = 0; silu < 2; silu++) rx_case(&L, silu);
      lin_free(&L);
    }
}

// a row of K plus 8 values: the kernel on xf + 1 (2-byte aligned only) and on xf
static void run_flavours(void) {
  for (int i = 0; i < 4; i++) {
    lin L = lin_new(2048, 5120, INST[i], 1);
    mat xf = mat_new(1, 5128, 0, 2), xu = mat_cols(xf, 1), y = mat_zero(1, 2048, 0);
    double *inp = plain_rows(&xf, 1, 5120), *inpu = plain_rows(&xu, 1, 5120);
    CHECK(rx(&L, (rx_args){.x = xu.d, .y = y.d}) == 0, "rx on an unaligned row (LDS FWHT kernel)");
    lin_check("rx unaligned x (LDS FWHT) vs fp64", &L, &y, 1, inpu);
    CHECK(rx(&L, (rx_args){.x = xu.d, .y = y.d, .silu = 1}) < 0, "SiluAndMul on a misaligned row is rejected");
    mat y2 = mat_zero(1, 2048, 0);
    CHECK(rx(&L, (rx_args){.x = xf.d, .y = y2.d}) == 0, "rx on an aligned row");
    lin_check("rx plain (with signs) vs fp64", &L, &y2, 1, inp);
    float *sd = L.d;
    void *sdd = L.dd;
    L.d = NULL;
    L.dd = NULL;   // no signs: the reference rotation without d
    mat y3 = mat_zero(1, 2048, 0);
    CHECK(rx(&L, (rx_args){.x = xf.d, .y = y3.d}) == 0, "rx without signs");
    lin_check("rx plain (no signs) vs fp64", &L, &y3, 1, inp);
    L.d = sd;
    L.dd = sdd;
    const int sps[] = {1, 2, 5, 12, 32};
    for (int j = 0; j < 5; j++) {
      mat ys = mat_zero(1, 2048, 0);
      CHECK(rx(&L, (rx_args){.x = xf.d, .y = ys.d, .splits = sps[j]}) == 0, "rx with %d splits", sps[j]);
      lin_check("rx splits vs fp64", &L, &ys, 1, inp);
    }
    CHECK(rx(&L, (rx_args){.x = xf.d, .y = y.d, .splits = 40}) < 0, "more than 32 K-slices rejected");
    // against the M >= 2 kernel on the same row twice: the two rows identical, and both within the int8 quantisation noise of this kernel's product
    mat x2 = mat_zero(2, 5120, 0), g = mat_zero(2, 2048, 0);
    memcpy(x2.h, xf.h, 5120 * 2);
    memcpy(x2.h + 5120, xf.h, 5120 * 2);
    dev_upload(x2.d, x2.h, 2 * 5120 * 2);
    CHECK(g16(&L, 2, (g16_args){.x = x2.d, .ldx = 5120, .y = g.d, .ldy = 2048}) > 0, "g16 on two equal rows");
    mat_get(&g, 2);
    CHECK(!memcmp(g.h, g.h + 2048, 2048 * 2), "g16 rows differ for equal inputs");
    mat_get(&y2, 1);
    CHECK_REL("rx vs tq_gemm16 on the same row", rel_mat(&y2, &g, 1, 2048), TOL);
    free(inp); free(inpu);
    lin_free(&L);
  }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(33);
  run_cases();
  run_flavours();
  return test_end();
}
