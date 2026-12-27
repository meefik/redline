// op_tq_lin (layers/tq.c): the one trellis linear for any row count, M = 1 (gemv), 2-16 (gemm16) and above (the prefill path), every bits instance, with and
// without input signs, held to the product in double of the rotated input with the dequantised weights; a row of 1-16 rows is the same bits whatever the row count (a verify row is its decode step).
#pragma GCC optimize("O3")
#include "tq_gemv_test.h"

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(23);
  const tq_work ws = {tq_ws_part(), tq_ws_cnt(), WS_N, dput(NULL, 64 * 5120), dput(NULL, 2048 * 5120), dput(NULL, 64 * 4), 64L * 5120, 64};
  static const int MSET[] = {1, 2, 3, 4, 5, 16, 17, 40};
  for (int kb = 3; kb <= 6; kb++) {
    const int signs = kb & 1;
    lin L = lin_new(1024, 5120, kb, signs);
    for (int mi = 0; mi < 8; mi++) {
      const int m = MSET[mi];
      mat xb = mat_new(m, 5120, 0, 1), y = mat_zero(m, 1024, 0);
      const int rc = op_tq_lin(&ws, xb.d, xb.ld, L.dd, L.dwords, L.dscale, y.d, y.ld, m, 1024, 5120, kb, L.ca, L.cb);
      CHECK(rc == 0, "op_tq_lin k%d M%d returned %d", kb, m, rc);
      double *inp = plain_rows(&xb, m, 5120);
      char what[64];
      snprintf(what, sizeof what, "k%d M%d vs fp64", kb, m);
      lin_check(what, &L, &y, m, inp);
      free(inp);
    }
    mat xb = mat_new(16, 5120, 0, 1), y16 = mat_zero(16, 1024, 0), y1 = mat_zero(1, 1024, 0), y2 = mat_zero(2, 1024, 0);
    CHECK(op_tq_lin(&ws, xb.d, xb.ld, L.dd, L.dwords, L.dscale, y16.d, y16.ld, 16, 1024, 5120, kb, L.ca, L.cb) == 0, "k%d: M16", kb);
    CHECK(op_tq_lin(&ws, xb.d, xb.ld, L.dd, L.dwords, L.dscale, y2.d, y2.ld, 2, 1024, 5120, kb, L.ca, L.cb) == 0, "k%d: M2", kb);
    CHECK(op_tq_lin(&ws, xb.d, xb.ld, L.dd, L.dwords, L.dscale, y1.d, y1.ld, 1, 1024, 5120, kb, L.ca, L.cb) == 0, "k%d: M1", kb);
    mat_get(&y16, 16); mat_get(&y2, 2); mat_get(&y1, 1);
    CHECK(!memcmp(y1.h, y16.h, 1024 * 2) && !memcmp(y2.h, y16.h, 2 * 1024 * 2), "k%d: rows of 1, 2 and 16 are not the same bits", kb);
    for (int m = 3; m <= 5; m++) {   // the 2-row GEMV is y2 above; 3 to 5: the WMMA kernel
      mat ym = mat_zero(m, 1024, 0);
      CHECK(op_tq_lin(&ws, xb.d, xb.ld, L.dd, L.dwords, L.dscale, ym.d, ym.ld, m, 1024, 5120, kb, L.ca, L.cb) == 0, "k%d: M%d", kb, m);
      mat_get(&ym, m);
      CHECK(!memcmp(ym.h, y16.h, (size_t)m * 1024 * 2), "k%d: %d rows are not the bits of 16 rows", kb, m);
    }
    lin_free(&L);
  }
  return test_end();
}
