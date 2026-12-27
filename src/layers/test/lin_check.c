// The dense bf16 linear (kernels/lin.hip, op_lin / op_lin_multi) against a double-precision product on random data: bf16 inputs, f32 and bf16 outputs,
// row strides wider than K, M = 1 (decode) up to a prefill chunk, and every (N, K) the models use, the 200058-row vocabulary head included. f32 output:
// within the f32 accumulation error of the exact product (2^-21 of the sum of |x w|); bf16 output: that product rounded once, so at most one ulp off where the
// f32 sum lands next to a rounding boundary. Row invariance: a row's output has the same bits whatever M, the other rows and the row's place in its tile are.
// A K that is not a multiple of 64 is rejected; op_lin_multi (several projections of one input in one launch) gives each output the bits of its own call.
// The data is a counter-based generator (a value is a function of its index), so that the 200058 x 2304 weights are never held on the host and the
// reference reads any element; the reference covers every row of x and an evenly spread sample of the columns, always including the last ones.
#include <math.h>

#include "dev_test.h"
#include "lin.h"

// N(0, 1) as a sum of four bytes of a hash of i / 2, rounded to bf16
static uint16_t val(uint64_t salt, uint64_t i) {
  uint64_t z = salt + (i >> 1) * 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  z ^= z >> 31;
  const uint32_t u = (uint32_t)(z >> (32 * (i & 1)));
  return test_bf16((float)(((u & 255) + ((u >> 8) & 255) + ((u >> 16) & 255) + (u >> 24) - 510) / 148.0));
}
static uint16_t *vals(size_t n, uint64_t salt) {
  uint16_t *h = malloc(n * 2 + 2);
  for (size_t i = 0; i < n; i++) h[i] = val(salt, i);
  return h;
}
static uint16_t *dev_vals(size_t n, uint64_t salt) {
  uint16_t *d = dput(NULL, n * 2), *h = malloc((size_t)4 << 20);
  for (size_t o = 0; o < n; o += (size_t)2 << 20) {
    const size_t m = n - o < ((size_t)2 << 20) ? n - o : (size_t)2 << 20;
    for (size_t i = 0; i < m; i++) h[i] = val(salt, o + i);
    dev_upload(d + o, h, m * 2);
  }
  free(h);
  return d;
}

static int lin(const uint16_t *x, const uint16_t *w, void *y, int M, int N, int K, int ldx, int ldw, int ldy, int ybf16) {
  const LinArgs a = {.x = x, .w = w, .y = y, .ldx = ldx, .ldw = ldw, .ldy = ldy, .M = M, .N = N, .K = K, .ybf16 = ybf16};
  const int rc = op_lin(&a);
  dev_sync();
  return rc;
}

// every row against a sample of at most budget / (M K) columns of x w^T, both output types
static void accuracy(int M, int N, int K, int pad, const uint16_t *dw) {
  const uint64_t xs = 11, ws = 12;
  const int ldx = K + pad, ldw = K + pad, ldyb = N + 8;
  uint16_t *hx = vals((size_t)M * ldx, xs), *dx = dput(hx, (size_t)M * ldx * 2);
  float *y32 = malloc((size_t)M * N * 4);
  uint16_t *ybf = calloc((size_t)M * ldyb, 2);
  void *d32 = dput(NULL, (size_t)M * N * 4), *dbf = dput(NULL, (size_t)M * ldyb * 2);
  const int rc = lin(dx, dw, d32, M, N, K, ldx, ldw, N, 0), rb = lin(dx, dw, dbf, M, N, K, ldx, ldw, ldyb, 1);
  CHECK(rc == 0 && rb == 0, "M %d N %d K %d: op returned %d / %d", M, N, K, rc, rb);
  if (rc || rb) return;
  dget(y32, d32, (size_t)M * N * 4);
  dget(ybf, dbf, (size_t)M * ldyb * 2);
  double *xd = malloc((size_t)M * K * 8), *wrow = malloc((size_t)K * 8);
  for (int r = 0; r < M; r++) for (int k = 0; k < K; k++) xd[(size_t)r * K + k] = bfd(hx[(size_t)r * ldx + k]);
  long ncols = (long)(1.5e8 / ((double)M * K));
  ncols = ncols > N ? N : ncols < 16 ? 16 : ncols;
  const long step = (N + ncols - 1) / ncols;
  size_t bad32 = 0, badbf = 0, checked = 0, badpad = 0;
  for (int j = 0; j < N; j++) {
    if (j % step && j < N - 16) continue;
    for (int k = 0; k < K; k++) wrow[k] = bfd(val(ws, (size_t)j * ldw + k));
    for (int r = 0; r < M; r++) {
      double dot = 0, mag = 0;
      for (int k = 0; k < K; k++) { const double p = xd[(size_t)r * K + k] * wrow[k]; dot += p; mag += fabs(p); }
      const double bound = mag * 0x1p-21, got = y32[(size_t)r * N + j];
      bad32 += !(fabs(got - dot) <= bound + 1e-30);

      badbf += !(fabs(bfd(ybf[(size_t)r * ldyb + j]) - dot) <= 2 * fabs(test_round_bf16(dot) - dot) + bound + 2e-30);
      checked++;
    }
  }
  for (int r = 0; r < M; r++) for (int j = N; j < ldyb; j++) badpad += ybf[(size_t)r * ldyb + j] != 0;
  CHECK(bad32 == 0, "M %d N %d K %d pad %d: %zu of %zu f32 outputs beyond the f32 accumulation error of the exact product", M, N, K, pad, bad32, checked);
  CHECK(badbf == 0, "M %d N %d K %d pad %d: %zu of %zu bf16 outputs more than one rounding off the exact product", M, N, K, pad, badbf, checked);
  CHECK(badpad == 0, "M %d N %d K %d: %zu values written past a bf16 row's N", M, N, K, badpad);
  free(hx); free(y32); free(ybf); free(xd); free(wrow);
  dev_free(dx); dev_free(d32); dev_free(dbf);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  const int shapes[][2] = {{3072, 2304}, {1024, 2304}, {384, 2304}, {24, 2304}, {128, 2304}, {2304, 3072}, {64, 4608}, {2304, 64}, {32, 2304}, {1000, 2304}, {200058, 2304}};
  for (int s = 0; s < 11; s++) {
    const int N = shapes[s][0], K = shapes[s][1];
    for (int pad = 0; pad < 2; pad++) {   // M = 5 has row strides wider than K, the others not
      uint16_t *dw = dev_vals((size_t)N * (K + pad * 64), 12);
      const int ms[2][4] = {{1, 16, 17, 300}, {5}};
      for (int i = 0; i < (pad ? 1 : 4); i++)
        if (!(N > 100000 && ms[pad][i] > 17)) accuracy(ms[pad][i], N, K, pad * 64, dw);
      dev_free(dw);
    }
  }

  // row invariance: row r of a 300-row call, of the 16-row tile that holds it and of a one-row call are the same bits
  const int inv[][2] = {{3072, 2304}, {2304, 3072}, {64, 4608}, {2304, 64}, {24, 2304}};
  for (int s = 0; s < 5; s++) {
    const int N = inv[s][0], K = inv[s][1];
    uint16_t *hx = vals((size_t)300 * K, 21), *dx = dput(hx, (size_t)300 * K * 2), *dw = dev_vals((size_t)N * K, 22);
    float *full = malloc((size_t)300 * N * 4), *part = malloc((size_t)16 * N * 4);
    void *dfull = dput(NULL, (size_t)300 * N * 4), *dpart = dput(NULL, (size_t)16 * N * 4);
    CHECK(lin(dx, dw, dfull, 300, N, K, K, K, N, 0) == 0, "row invariance N %d K %d: M 300 failed", N, K);
    dget(full, dfull, (size_t)300 * N * 4);
    for (int ri = 0; ri < 5; ri++) {
      const int r = (int[]){0, 7, 16, 133, 299}[ri];
      for (int m0 = 1; m0 <= 16; m0 += 15) {
        const int base = m0 == 1 ? r : r - r % 16, rows = m0 == 1 ? 1 : (300 - base < 16 ? 300 - base : 16);
        uint16_t *dxp = dput(hx + (size_t)base * K, (size_t)rows * K * 2);
        CHECK(lin(dxp, dw, dpart, rows, N, K, K, K, N, 0) == 0, "row invariance N %d K %d: M %d failed", N, K, rows);
        dget(part, dpart, (size_t)rows * N * 4);
        test_same("a row at another M", part + (size_t)(r - base) * N, full + (size_t)r * N, (size_t)N * 4);
        if (test_bad) { printf("  (N %d K %d row %d at M %d)\n", N, K, r, rows); return test_end(); }
        dev_free(dxp);
      }
    }
    dev_free(dx); dev_free(dw); dev_free(dfull); dev_free(dpart);
    free(hx); free(full); free(part);
  }

  // K % 64 != 0 is rejected
  {
    uint16_t z[100] = {0};
    const int rc = lin(z, z, z, 1, 1, 100, 100, 100, 1, 0);
    CHECK(rc == -1, "K 100: returned %d, want -1", rc);
  }

  // six projections in one launch (narrow ones beside wide ones, f32 and bf16 outputs alternating) equal six launches bit for bit
  const int Ms[5] = {1, 3, 16, 17, 300}, Ks[2] = {2304, 64};
  for (int mi = 0; mi < 5; mi++)
    for (int ki = 0; ki < 2; ki++) {
      const int M = Ms[mi], K = Ks[ki];
      const int Ns[6] = {3072, 1024, M > 16 ? 1 : 384, 24, M > 16 ? 4 : 32, 3072};
      uint16_t *hx = vals((size_t)M * K, 31), *dx = dput(hx, (size_t)M * K * 2), *dw[6];
      void *dy[6];
      LinMultiArgs a = {.x = dx, .ldx = K, .M = M, .K = K, .n = 6};
      for (int i = 0; i < 6; i++) {
        dw[i] = dev_vals((size_t)Ns[i] * K, 40 + (uint64_t)i);
        dy[i] = dput(NULL, (size_t)M * Ns[i] * (i % 2 ? 2 : 4));
        a.g[i] = (LinGroup){.w = dw[i], .y = dy[i], .ldw = K, .ldy = Ns[i], .N = Ns[i], .ybf16 = i % 2};
      }
      CHECK(op_lin_multi(&a) == 0, "lin_multi M %d K %d failed", M, K);
      dev_sync();
      for (int i = 0; i < 6; i++) {
        const size_t bytes = (size_t)M * Ns[i] * (i % 2 ? 2 : 4);
        void *own = dput(NULL, bytes), *h1 = malloc(bytes), *h2 = malloc(bytes);
        CHECK(lin(dx, dw[i], own, M, Ns[i], K, K, K, Ns[i], i % 2) == 0, "lin M %d N %d K %d failed", M, Ns[i], K);
        dget(h1, dy[i], bytes);
        dget(h2, own, bytes);
        CHECK(!memcmp(h1, h2, bytes), "lin_multi M %d K %d group %d (N %d) differs from its own launch", M, K, i, Ns[i]);
        free(h1); free(h2); dev_free(own); dev_free(dy[i]); dev_free(dw[i]);
      }
      dev_free(dx); free(hx);
    }
  for (int n = 0; n <= 7; n += 7) {
    const LinMultiArgs a = {.ldx = 64, .M = 17, .K = 64, .n = n};
    const int rc = op_lin_multi(&a);
    CHECK(rc == -1, "lin_multi with %d groups: returned %d, want -1", n, rc);
  }
  return test_end();
}
