// op_tq_gemm16 (kernels/tq_gemv.hip, g16_*): the trellis GEMM of M = 2..16 rows, every bits instance it serves and each input (plain, SiluAndMul). Each result
// is held to two references: the product in double of the rotated, formed input with the dequantised weights on sampled output columns (the activations are
// quantised to int8 inside the kernel: 3 % relative error; a layout or input bug gives ~1), and the engine's own prefill path of the same op (op_rotq +
// op_tq_dequant + op_mm_i8). Rejections: M above 16, unsupported bits, misaligned x / signs.
#pragma GCC optimize("O3")
#define TOL 0.02   // the worst error seen is 0.013
#include "tq_gemv_test.h"

static const int MSET[] = {2, 8, 16};

#define OK(rc) CHECK((rc) > 0, "%s:%d: op_tq_gemm16 returned %d", __func__, __LINE__, (rc))

static void run_plain(void) {
  // widths, signs, a row-strided input view
  const int cfg[3][2] = {{3, 0}, {4, 1}, {5, 1}};   // bits, signs
  for (int i = 0; i < 3; i++) {
    lin L = lin_new(2048, 5120, cfg[i][0], cfg[i][1]);
    mat xb = mat_new(24, 5184, 32, 1);
    for (int mi = 0; mi < 3; mi++) {
      const int m = MSET[mi];
      mat y = mat_zero(m, 2048, 0);
      OK(g16(&L, m, (g16_args){.x = xb.d, .ldx = xb.ld, .y = y.d, .ldy = y.ld}));
      double *inp = plain_rows(&xb, m, 5120);
      lin_check("plain vs fp64", &L, &y, m, inp);
      mat yp = prefill(&L, m, &xb, 0, NULL, 1, 1, NULL, NULL);
      CHECK_REL("plain vs prefill path", rel_mat(&y, &yp, m, 2048), TOL);
      free(inp);
    }
    lin_free(&L);
  }
  // any K-slice count gives the same product
  lin L = lin_new(2048, 5120, 3, 1);
  mat xb = mat_new(8, 5120, 0, 1);
  double *inp = plain_rows(&xb, 8, 5120);
  const int sps[] = {1, 2, 3, 5, 8, 40};
  for (int i = 0; i < 6; i++) {
    mat y = mat_zero(8, 2048, 0);
    OK(g16(&L, 8, (g16_args){.x = xb.d, .ldx = xb.ld, .y = y.d, .ldy = y.ld, .splits = sps[i]}));
    char what[64];
    snprintf(what, sizeof what, "plain, %d splits", sps[i]);
    lin_check(what, &L, &y, 8, inp);
  }
  // errors: M above 16, unsupported bits, a misaligned x or signs; M = 1 is served too
  mat x17 = mat_new(17, 5120, 0, 1), y17 = mat_zero(17, 2048, 0), y = mat_zero(8, 2048, 0), y1 = mat_zero(1, 2048, 0);
  CHECK(g16(&L, 17, (g16_args){.x = x17.d, .ldx = 5120, .y = y17.d, .ldy = 2048}) < 0, "M = 17 rejected");
  OK(g16(&L, 1, (g16_args){.x = xb.d, .ldx = 5120, .y = y1.d, .ldy = 2048}));
  lin_check("plain M = 1 vs fp64", &L, &y1, 1, inp);
  mat xm = mat_new(8, 5128, 1, 1);
  CHECK(g16(&L, 8, (g16_args){.x = xm.d, .ldx = xm.ld, .y = y.d, .ldy = 2048}) < 0, "x not 8-byte aligned rejected");
  CHECK(g16(&L, 8, (g16_args){.x = xb.d, .ldx = 5120, .y = y.d, .ldy = 2048, .dsg = (float *)L.dd + 1}) < 0, "signs not 16-byte aligned rejected");
  lin L2 = L;
  L2.k = 7;   // instances: 3-6 bits
  CHECK(g16(&L2, 8, (g16_args){.x = xb.d, .ldx = 5120, .y = y.d, .ldy = 2048}) < 0, "unsupported bits rejected");
  lin_free(&L);
}

static void run_variants(void) {
  static const int bc[] = {3, 4, 5, 6};
  const int m = 8, N = 1024, K = 6144;
  for (int i = 0; i < 4; i++) {
    lin L = lin_new(N, K, bc[i], 1);
    char what[64];
    double *inp = malloc((size_t)m * K * 8);
    mat gu = mat_new(m, 2 * K, 0, 1), zc = mat_cols(gu, K), y = mat_zero(m, N, 0);
    OK(g16(&L, m, (g16_args){.x = gu.d, .ldx = gu.ld, .y = y.d, .ldy = y.ld, .silu = 1}));
    form_silu(&gu, m, K, inp);
    snprintf(what, sizeof what, "silu k%d vs fp64", bc[i]);
    lin_check(what, &L, &y, m, inp);
    mat yp = prefill(&L, m, &gu, 2, &zc, K, K, NULL, NULL);
    snprintf(what, sizeof what, "silu k%d vs prefill path", bc[i]);
    CHECK_REL(what, rel_mat(&y, &yp, m, N), TOL);
    free(inp);
    lin_free(&L);
  }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(21);
  run_plain();
  run_variants();
  return test_end();
}
