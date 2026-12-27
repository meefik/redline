// C test of the drafter's 4-bit copy of lm_head (kernels/dhead.hip):
//   op_dhq    codes and scales equal a host quantiser's for every run of 32 weights (scale amax / 7, code rint(w / scale) in [-8, 7], two to a byte, the even k in the low
//             nibble), from a bf16 head (lm_head's rows decoded from the trellis), including an all-zero group, ties between codes and a group whose largest weight is negative
//   op_dhead  M = 1, 7, 16 rows (N not a multiple of 16): bit for bit op_lin on the dequantised head bf16(code * scale), and within bf16 rounding of the double product;
//             M = 63, 128 (tiles of 16 in a block): every row bit for bit the row run alone
//   inputs the kernels cannot take are rejected
#include <stdlib.h>
#include <string.h>

#include "dev_test.h"
#include "ops.h"

#define K 2048
#define N 4100   // not a multiple of 16: a partial last column tile
#define NW ((size_t)N * K)

// codes [N][K / 2] and scales [N][K / 32] of the float weights, and the dequantised bf16(code * scale), as the device makes them (float arithmetic, IEEE division)
static void quantise(const float *w, uint8_t *code, float *scale, uint16_t *deq) {
  for (size_t g = 0; g < NW / 32; g++) {
    const float *v = w + g * 32;
    float am = 0;
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    const float sc = am / 7.0f;
    scale[g] = sc;
    for (int i = 0; i < 32; i += 2) {
      int q[2];
      for (int j = 0; j < 2; j++) {
        const float c = sc > 0 ? fminf(fmaxf(rintf(v[i + j] / sc), -8.0f), 7.0f) : 0.0f;
        q[j] = (int)c;
        deq[g * 32 + (size_t)(i + j)] = test_bf16(c * sc);
      }
      code[g * 16 + (size_t)i / 2] = (uint8_t)((q[0] & 15) | (q[1] & 15) << 4);
    }
  }
}

// op_dhq of the bf16 head `w` into buffers that start as 0xAA / -1 (what a kernel leaves unwritten stays visible); both outputs are compared
static void check_dhq(const char *what, const void *w, const float *wf, uint8_t *code, float *scale, void *d_code, void *d_scale) {
  uint8_t *rcode = malloc(NW / 2);
  float *rscale = malloc(NW / 32 * 4);
  uint16_t *deq = malloc(NW * 2);
  quantise(wf, rcode, rscale, deq);
  memset(code, 0xAA, NW / 2);
  for (size_t i = 0; i < NW / 32; i++) scale[i] = -1;
  dev_upload(d_code, code, NW / 2);
  dev_upload(d_scale, scale, NW / 32 * 4);
  const DhqArgs a = {w, d_code, d_scale, (long)(NW / 32)};
  if (!CHECK(op_dhq(&a) == 0, "%s: op_dhq returns 0", what)) return;
  dget(code, d_code, NW / 2);
  dget(scale, d_scale, NW / 32 * 4);
  char msg[64];
  snprintf(msg, sizeof msg, "%s scales", what);
  test_same(msg, scale, rscale, NW / 32 * 4);
  snprintf(msg, sizeof msg, "%s codes", what);
  test_same(msg, code, rcode, NW / 2);
  free(rcode); free(rscale); free(deq);
}

static int dhead(const void *x, long ldx, const void *code, const void *scale, void *y, long ldy, int M, int n, int k) {
  const DheadArgs a = {x, ldx, code, scale, y, ldy, M, n, k};
  return op_dhead(&a);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(3);

  uint16_t *w = rand_bf16(NW, 0.03f);
  for (int i = 0; i < 32; i++) w[i] = 0;   // an all-zero group
  const float ext[] = {7, -7}, tie[] = {0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -2.5f};   // after the two extremes, exact ties between codes (round half to even)
  for (int i = 0; i < 32; i++) w[K + i] = test_bf16(i < 2 ? ext[i] : tie[(i - 2) % 6]);
  for (int i = 0; i < 32; i++) w[2 * K + 32 + i] = test_bf16(-(float)i / 31.0f);   // the largest weight is negative: its code is -7
  float *wf = malloc(NW * 4);
  for (size_t i = 0; i < NW; i++) wf[i] = (float)bfd(w[i]);
  uint8_t *code = malloc(NW / 2);
  float *scale = malloc(NW / 32 * 4);
  void *d_code = dput(NULL, NW / 2), *d_scale = dput(NULL, NW / 32 * 4);
  check_dhq("bf16 head", dput(w, NW * 2), wf, code, scale, d_code, d_scale);
  // the dequantised head the kernels below are held to, from the host's codes (they equal the device's, checked above)
  uint16_t *deq = malloc(NW * 2);
  quantise(wf, code, scale, deq);
  void *d_deq = dput(deq, NW * 2);
  dev_upload(d_code, code, NW / 2);
  dev_upload(d_scale, scale, NW / 32 * 4);

  for (int mi = 0; mi < 3; mi++) {
    const int M = (int[]){1, 7, 16}[mi];
    uint16_t *x = rand_bf16((size_t)M * K, 1), *seven = malloc((size_t)M * N * 2), *y = malloc((size_t)M * N * 2), *want = malloc((size_t)M * N * 2);
    for (size_t i = 0; i < (size_t)M * N; i++) seven[i] = test_bf16(7);
    void *dx = dput(x, (size_t)M * K * 2), *dy = dput(seven, (size_t)M * N * 2), *dw = dput(NULL, (size_t)M * N * 2);
    char msg[96];
    REQUIRE(dhead(dx, K, d_code, d_scale, dy, N, M, N, K) == 0, "M = %d: op_dhead returns 0", M);
    const LinArgs la = {dx, d_deq, dw, K, K, N, M, N, K, 1, NULL};
    REQUIRE(op_lin(&la) == 0, "op_lin on the dequantised head");
    dget(y, dy, (size_t)M * N * 2);
    dget(want, dw, (size_t)M * N * 2);
    snprintf(msg, sizeof msg, "M = %d: op_dhead is op_lin on the dequantised head", M);
    test_same(msg, y, want, (size_t)M * N * 2);
    // within bf16 rounding of the double product (a result near zero is held to 1e-3 of the largest)
    double *ref = malloc((size_t)M * N * 8), mx = 0;
    for (int m = 0; m < M; m++)
      for (int n = 0; n < N; n++) {
        double s = 0;
        for (int k = 0; k < K; k++) s += bfd(x[(size_t)m * K + (size_t)k]) * bfd(deq[(size_t)n * K + (size_t)k]);
        ref[(size_t)m * N + (size_t)n] = s;
        mx = fmax(mx, fabs(s));
      }
    double worst = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) worst = test_max(worst, fabs(bfd(y[i]) - ref[i]) / (fabs(ref[i]) + 1e-3 * mx));
    CHECK(worst < 0x1p-7, "M = %d: result within %.4f of the double product (limit 2^-7)", M, worst);
    free(x); free(seven); free(y); free(want); free(ref);
  }

  for (int mi = 0; mi < 2; mi++) {
    const int M = (int[]){63, 128}[mi];
    uint16_t *x = rand_bf16((size_t)M * K, 1), *y = malloc((size_t)M * N * 2), *y1 = malloc((size_t)N * 2);
    void *dx = dput(x, (size_t)M * K * 2), *dy = dput(NULL, (size_t)M * N * 2), *dy1 = dput(NULL, (size_t)N * 2);
    REQUIRE(dhead(dx, K, d_code, d_scale, dy, N, M, N, K) == 0, "M = %d: op_dhead returns 0", M);
    dget(y, dy, (size_t)M * N * 2);
    const int rows[] = {0, 15, 16, 40, M - 1};
    for (int ri = 0; ri < 5; ri++) {
      const int i = rows[ri];
      REQUIRE(dhead((const uint16_t *)dx + (size_t)i * K, K, d_code, d_scale, dy1, N, 1, N, K) == 0, "row %d alone: op_dhead returns 0", i);
      dget(y1, dy1, (size_t)N * 2);
      char msg[96];
      snprintf(msg, sizeof msg, "M = %d: row %d of a tiled launch equals the row alone", M, i);
      test_same(msg, y + (size_t)i * N, y1, (size_t)N * 2);
    }
    free(x); free(y); free(y1);
  }

  // rejections: more than 128 rows, K not a multiple of 128, short strides, misaligned pointers
  const int M2 = 2;
  void *dx = dput(NULL, (size_t)M2 * (K + 64) * 2), *dy = dput(NULL, (size_t)M2 * N * 2);
  const long ld = K + 64;
  CHECK(dhead(dx, ld, d_code, d_scale, dy, N, M2, N, K) == 0, "the base call of the rejection cases is accepted");
  CHECK(dhead(dx, ld, d_code, d_scale, dy, N, 129, N, K) == -1, "129 rows rejected");
  CHECK(dhead(dx, ld, d_code, d_scale, dy, N, M2, N, K - 64) == -1, "K not a multiple of 128 rejected");
  CHECK(dhead(dx, K - 8, d_code, d_scale, dy, N, M2, N, K) == -1, "ldx < K rejected");
  CHECK(dhead(dx, ld, d_code, d_scale, dy, N - 1, M2, N, K) == -1, "ldy < N rejected");
  CHECK(dhead((const char *)dx + 2, ld, d_code, d_scale, dy, N, M2, N, K) == -1, "a misaligned x rejected");
  const DhqArgs bad = {dput(w, 64 * 32 * 2), (uint8_t *)d_code + 8, d_scale, 32};
  CHECK(op_dhq(&bad) == -1, "a misaligned code pointer rejected by op_dhq");
  return test_end();
}
