// op_mm_i8 (kernels/mm_i8.hip): out[m, n] = (int32 sum_k a[m, k] b[n, k]) as fp32 * sa[m] * r[n] (in that order, fp32), rounded once (RNE) to bf16, the
// weights in the fragment order of the int8 GEMM. The sum is exact, so the result is bit for bit the host's: the model's N x K shapes, M around the 128-row tiles,
// a row-strided output whose padding stays untouched, bad N / K / ldo rejected. The host reference covers a spread of rows of each call: both sides of every
// tile edge it meets, the ends and the middle.
#pragma GCC optimize("O3")
#include "tq_test.h"

static int sum_i8(const int8_t *a, const int8_t *b, int K) {
  int s = 0;
  for (int k = 0; k < K; k++) s += a[k] * b[k];
  return s;
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(3);
  const int shapes[][2] = {{256, 128}, {2048, 5120}, {1024, 6144}, {5120, 17408}};
  for (int si = 0; si < 4; si++) {
    const int N = shapes[si][0], K = shapes[si][1];
    int8_t *w = malloc((size_t)N * K), *wf = malloc((size_t)N * K);
    for (size_t i = 0; i < (size_t)N * K; i++) w[i] = (int8_t)(test_u64() % 255 - 127);
    for (int n = 0; n < N; n++)
      for (int c = 0; c < K; c++) wf[tq_frag_index(K, n, c)] = w[(size_t)n * K + c];
    float *r = malloc((size_t)N * 4);
    for (int n = 0; n < N; n++) r[n] = (float)(test_uniform() * 1e-3);
    int8_t *dwf = dput(wf, (size_t)N * K);
    float *dr = dput(r, (size_t)N * 4);
    const int Ms[] = {1, 17, 128, 777, 2051};
    for (int mi = 0; mi < 5; mi++) {
      const int M = Ms[mi];
      if (K == 17408 && (M == 128 || M == 2051)) continue;   // the widest weights: fewer rows, to bound the host reference
      int8_t *xq = malloc((size_t)M * K);
      for (size_t i = 0; i < (size_t)M * K; i++) xq[i] = (int8_t)(test_u64() % 255 - 127);
      float *sa = malloc((size_t)M * 4);
      for (int m = 0; m < M; m++) sa[m] = (float)(test_uniform() * 1e-3);
      int8_t *dxq = dput(xq, (size_t)M * K);
      float *dsa = dput(sa, (size_t)M * 4);
      int rows[40], nr = 0;
      for (int m = 0; m < M && nr < 40; m++)
        if (m < 2 || m >= M - 2 || m == M / 2 || m % 128 == 0 || m % 128 == 127) rows[nr++] = m;
      {
        // rows of N + 64 elements; the kernel writes columns 32 .. N + 31 (ldo = N + 64): the padding must stay 7.0
        const int ld = N + 64;
        uint16_t *host = malloc((size_t)M * ld * 2);
        for (size_t i = 0; i < (size_t)M * ld; i++) host[i] = 0x40E0;
        uint16_t *dout = dput(host, (size_t)M * ld * 2);
        const int rc = op_mm_i8(dxq, dwf, dsa, dr, dout + 32, M, N, K, ld);
        dget(host, dout, (size_t)M * ld * 2);
        CHECK(rc == 0, "N %d K %d M %d: op returned %d", N, K, M, rc);
        size_t pad_bad = 0, wrong = 0, first = 0;
        for (int m = 0; m < M; m++)
          for (int c = 0; c < ld; c++)
            if ((c < 32 || c >= N + 32) && host[(size_t)m * ld + c] != (0x40E0)) pad_bad++;
        for (int i = 0; i < nr; i++)
          for (int n = 0; n < N; n++) {
            const float y = (float)sum_i8(xq + (size_t)rows[i] * K, w + (size_t)n * K, K) * sa[rows[i]] * r[n];
            if (host[(size_t)rows[i] * ld + 32 + n] != test_bf16(y)) { if (!wrong++) first = (size_t)rows[i] * N + n; }
          }
        CHECK(pad_bad == 0, "N %d K %d M %d: %zu padding elements written", N, K, M, pad_bad);
        CHECK(wrong == 0, "N %d K %d M %d: %zu of %d checked rows' elements differ (first at row %zu, col %zu)", N, K, M, wrong, nr, first / N, first % N);
        free(host);
      }
      free(xq); free(sa);
    }
    free(w); free(wf); free(r);
  }
  {   // mm_i8_silu: the same bits as the GEMM followed by rotq's SiluAndMul prologue (the rotation and quantisation of both are compared)
    const int N = 1024, K = 640, H = N / 2, Ms[] = {5, 128, 333};
    int8_t *w = malloc((size_t)N * K), *wf = malloc((size_t)N * K);
    for (size_t i = 0; i < (size_t)N * K; i++) w[i] = (int8_t)(test_u64() % 255 - 127);
    for (int n = 0; n < N; n++)
      for (int c = 0; c < K; c++) wf[tq_frag_index(K, n, c)] = w[(size_t)n * K + c];
    float *r = malloc((size_t)N * 4);
    for (int n = 0; n < N; n++) r[n] = (float)(test_uniform() * 1e-4);
    int8_t *dwf = dput(wf, (size_t)N * K);
    float *dr = dput(r, (size_t)N * 4);
    for (int mi = 0; mi < 3; mi++) {
      const int M = Ms[mi];
      int8_t *xq = malloc((size_t)M * K);
      for (size_t i = 0; i < (size_t)M * K; i++) xq[i] = (int8_t)(test_u64() % 255 - 127);
      float *sa = malloc((size_t)M * 4);
      for (int m = 0; m < M; m++) sa[m] = (float)(test_uniform() * 1e-2);
      int8_t *dxq = dput(xq, (size_t)M * K);
      float *dsa = dput(sa, (size_t)M * 4);
      uint16_t *gu = dput(NULL, (size_t)M * N * 2), *act = dput(NULL, (size_t)M * (H + 64) * 2);   // act rows of H + 64: padding past the columns stays untouched
      int8_t *q1 = dput(NULL, (size_t)M * H), *q2 = dput(NULL, (size_t)M * H);
      float *s1 = dput(NULL, (size_t)M * 4), *s2 = dput(NULL, (size_t)M * 4);
      int rc = op_mm_i8(dxq, dwf, dsa, dr, gu, M, N, K, N);
      rc |= op_rotq(gu, N, NULL, 0.08838834764831845f, q1, s1, M, H, gu + H, N, H, H, 2, NULL, 1e-6f, NULL, NULL);
      rc |= op_mm_i8_silu(dxq, dwf, dsa, dr, act, M, N, K, H + 64);
      rc |= op_rotq(act, H + 64, NULL, 0.08838834764831845f, q2, s2, M, H, NULL, 0, H, H, 0, NULL, 1e-6f, NULL, NULL);
      CHECK(rc == 0, "silu M %d: ops returned %d", M, rc);
      int8_t *h1 = malloc((size_t)M * H), *h2 = malloc((size_t)M * H);
      float *f1 = malloc((size_t)M * 4), *f2 = malloc((size_t)M * 4);
      dget(h1, q1, (size_t)M * H); dget(h2, q2, (size_t)M * H); dget(f1, s1, (size_t)M * 4); dget(f2, s2, (size_t)M * 4);
      CHECK(memcmp(h1, h2, (size_t)M * H) == 0 && memcmp(f1, f2, (size_t)M * 4) == 0, "silu M %d: differs from the GEMM + SiluAndMul rotq", M);
      free(h1); free(h2); free(f1); free(f2); free(xq); free(sa);
    }
    free(w); free(wf); free(r);
  }
  int8_t *a = dput(NULL, 4 * 256), *b = dput(NULL, 256 * 256);
  float *z = dput(NULL, 512 * 4);
  uint16_t *o = dput(NULL, 4 * 512 * 2);
  CHECK(op_mm_i8(a, b, z, z, o, 4, 255, 128, 256) < 0, "N not a multiple of 256 rejected");
  CHECK(op_mm_i8(a, b, z, z, o, 4, 256, 130, 256) < 0, "K not a multiple of 128 rejected");
  CHECK(op_mm_i8(a, b, z, z, o, 4, 256, 128, 252) < 0, "ldo not a multiple of 8 rejected");
  CHECK(op_mm_i8_silu(a, b, z, z, o, 4, 384, 128, 256) < 0, "silu: N not a multiple of 256 rejected");
  return test_end();
}
