// C test of the dense linear's 8-bit path (layers/kernels/lin.hip: lin_small_q8, lin_xq + lin8_q8): W = q * s with int8 codes q [N][K] and a scale per 128 of a row's
// weights s [N][K / 128], and x in 8 bits as well: each row's 128 inputs of a chunk are the codes rint(x * (127 / amax)) with the scale amax / 127. The output is bit for
// bit what a host forms from those codes: each chunk's exact integer sum, then acc += (sum * s_w) * s_x in chunk order in f32, f32 and bf16 outputs, M = 1 (decode) to
// a prefill chunk, Qwen4's shapes and its drafter's. The reference is evaluated on a sample of rows and columns (the first, the last, the tile and block edges, random ones).
// Row invariance: a row's bits are the same at M = 1, 16 and 300. op_lin_multi with 8-bit groups equals single launches bit for bit. Rejected: K % 128 != 0 and a
// launch mixing 8-bit and bf16 groups.
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

// random int8 codes (every value in [-127, 127]) and positive scales
static void make_weights(int8_t *q, float *s, int N, int K) {
  for (size_t i = 0; i < (size_t)N * K; i++) q[i] = (int8_t)((int)(test_u64() % 255) - 127);
  for (size_t i = 0; i < (size_t)N * (K / 128); i++) s[i] = 0.002f + 0.02f * (float)test_uniform();
}

// bf16 x with outlier columns (every 97th scaled by 16)
static uint16_t *make_x(int M, int K) {
  uint16_t *x = rand_bf16((size_t)M * K, 1.0f);
  for (int r = 0; r < M; r++)
    for (int k = 0; k < K; k += 97) x[(size_t)r * K + k] = test_bf16(16 * test_f32_of_bf16(x[(size_t)r * K + k]));
  return x;
}

// the indices a reference is evaluated at: all of 0..n-1 when n <= all, else the edges, a stride and some random ones
static int sample(int n, int all, int *idx) {
  int k = 0;
  if (n <= all) {
    for (int i = 0; i < n; i++) idx[k++] = i;
    return k;
  }
  for (int i = 0; i < 4; i++) { idx[k++] = i; idx[k++] = n - 1 - i; }
  const int edge[] = {15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256};
  for (size_t i = 0; i < sizeof edge / sizeof *edge; i++)
    if (edge[i] < n) idx[k++] = edge[i];
  for (int i = 0; i < 6; i++) idx[k++] = (int)(test_u64() % (uint64_t)n);
  const int step = n / (all - k) + 1;
  for (int i = 0; i < n && k < all; i += step) idx[k++] = i;
  return k;
}

// the kernel's value of output (r, c) in f32, from the 8-bit codes of the row
static float ref_elem(const int8_t *q, const float *s, const float *qx, const float *sx, int K) {
  float acc = 0;
  for (int c = 0; c < K / 128; c++) {
    int64_t sum = 0;
    for (int j = 0; j < 128; j++) sum += (int64_t)q[c * 128 + j] * (int64_t)qx[c * 128 + j];
    acc = acc + (float)sum * s[c] * sx[c];
  }
  return acc;
}

static void quantise_row(const uint16_t *x, int K, float *qx, float *sx) {
  for (int c = 0; c < K / 128; c++) {
    float am = 0;
    for (int j = 0; j < 128; j++) am = fmaxf(am, fabsf(test_f32_of_bf16(x[c * 128 + j])));
    const float inv = am > 0 ? 127.0f / am : 0.0f;
    for (int j = 0; j < 128; j++) qx[c * 128 + j] = fminf(fmaxf(rintf(test_f32_of_bf16(x[c * 128 + j]) * inv), -127.0f), 127.0f);
    sx[c] = am / 127.0f;
  }
}

static int lin_q8(const uint16_t *dx, const int8_t *dq, const float *ds, void *dy, long ldy, int M, int N, int K, int bf16_out) {
  const LinArgs a = {dx, dq, dy, K, K, ldy, M, N, K, bf16_out, ds};
  return op_lin(&a);
}

// the output of the 8-bit linear, downloaded (f32 [M][N], or bf16 [M][N + 8])
static void *run_lin(const uint16_t *dx, const int8_t *dq, const float *ds, int M, int N, int K, int bf16_out) {
  const long ldy = bf16_out ? N + 8 : N;
  const size_t bytes = (size_t)M * ldy * (bf16_out ? 2 : 4);
  void *dy = dput(NULL, bytes), *y = malloc(bytes);
  MUST0(lin_q8(dx, dq, ds, dy, ldy, M, N, K, bf16_out));
  dget(y, dy, bytes);
  dev_free(dy);
  return y;
}

static void check_shape(int N, int K, const int *Ms, int nM) {
  int8_t *q = malloc((size_t)N * K);
  float *s = malloc((size_t)N * (K / 128) * 4);
  make_weights(q, s, N, K);
  int8_t *dq = dput(q, (size_t)N * K);
  float *ds = dput(s, (size_t)N * (K / 128) * 4);
  for (int mi = 0; mi < nM; mi++) {
    const int M = Ms[mi];
    uint16_t *x = make_x(M, K);
    uint16_t *dx = dput(x, (size_t)M * K * 2);
    float *y32 = run_lin(dx, dq, ds, M, N, K, 0);
    uint16_t *y16 = run_lin(dx, dq, ds, M, N, K, 1);
    int rows[64], cols[400];
    const int nr = sample(M, 24, rows), nc = sample(N, 340, cols);
    float *qx = malloc((size_t)K * 4), *sx = malloc((size_t)K / 32 + 16);
    size_t bad32 = 0, bad16 = 0, first = 0;
    for (int ri = 0; ri < nr; ri++) {
      quantise_row(x + (size_t)rows[ri] * K, K, qx, sx);
      for (int ci = 0; ci < nc; ci++) {
        const float want = ref_elem(q + (size_t)cols[ci] * K, s + (size_t)cols[ci] * (K / 128), qx, sx, K);
        const size_t i32 = (size_t)rows[ri] * N + (size_t)cols[ci], i16 = (size_t)rows[ri] * (N + 8) + (size_t)cols[ci];
        if (memcmp(&y32[i32], &want, 4) && !bad32++) first = i32;
        if (y16[i16] != test_bf16(want)) bad16++;
      }
    }
    CHECK(!bad32, "M %d N %d K %d f32: %zu of %d sampled values differ from the int8 reference (first at %zu)", M, N, K, bad32, nr * nc, first);
    CHECK(!bad16, "M %d N %d K %d bf16: %zu of %d sampled values differ from the rounded reference", M, N, K, bad16, nr * nc);
    size_t bad = 0;   // the two outputs are one computation: the bf16 one is the f32 one rounded, everywhere
    for (int r = 0; r < M; r++)
      for (int c = 0; c < N; c++) bad += y16[(size_t)r * (N + 8) + (size_t)c] != test_bf16(y32[(size_t)r * N + (size_t)c]);
    CHECK(!bad, "M %d N %d K %d: %zu bf16 outputs are not the f32 ones rounded", M, N, K, bad);
    free(x); free(y32); free(y16); free(qx); free(sx);
    dev_free(dx);
  }
  free(q); free(s);
  dev_free(dq); dev_free(ds);
}

// row r of the full launch's output equals that row run in m1 rows (alone, or the 16-row slab it sits in)
static int rows_equal(const uint16_t *x, const int8_t *dq, const float *ds, int N, int K, const float *full, int r, int m1) {
  const int r0 = m1 == 1 ? r : r - r % 16;
  uint16_t *dsub = dput(x + (size_t)r0 * K, (size_t)m1 * K * 2);
  float *y = run_lin(dsub, dq, ds, m1, N, K, 0);
  const int ok = !memcmp(y + (size_t)(r - r0) * N, full + (size_t)r * N, (size_t)N * 4);
  free(y);
  dev_free(dsub);
  return ok;
}

int main(void) {
  if (dev_init()) return test_skip("no GPU");
  test_seed(7);
  static const int shapes[][2] = {{8192, 2048}, {512, 2048}, {2048, 4096}, {640, 2048}, {4096, 2048}, {32, 2048}, {2048, 512}, {1, 2048}, {256, 2048},
                                  {248320, 2048}, {2048, 2048}, {6144, 2048}, {2048, 6144}, {2048, 10240}};
  for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
    const int N = shapes[i][0], K = shapes[i][1];
    if (K == 10240) {   // the drafter's fc runs at 17 rows or more
      static const int Ms[] = {17, 300};
      check_shape(N, K, Ms, 2);
    } else if (N > 100000) {   // the head: decode and verify rows only
      static const int Ms[] = {1, 5, 7, 8, 16, 17};
      check_shape(N, K, Ms, 6);
    } else {
      static const int Ms[] = {1, 5, 7, 8, 16, 17, 300, 2048};
      if (N == 8192 || N == 2048) check_shape(N, K, Ms, 8);
      else check_shape(N, K, Ms, 7);
    }
  }

  {   // an all-zero input: scale 0, codes 0, so zeros out
    const int N = 512, K = 2048;
    int8_t *q = malloc((size_t)N * K);
    float *s = malloc((size_t)N * (K / 128) * 4);
    make_weights(q, s, N, K);
    int8_t *dq = dput(q, (size_t)N * K);
    float *ds = dput(s, (size_t)N * (K / 128) * 4);
    for (int mi = 0; mi < 7; mi++) {
      static const int Ms[] = {1, 5, 7, 8, 16, 17, 300};
      const int M = Ms[mi];
      uint16_t *dx = dput(NULL, (size_t)M * K * 2);
      float *y = run_lin(dx, dq, ds, M, N, K, 0);
      size_t nz = 0;
      for (size_t i = 0; i < (size_t)M * N; i++) nz += y[i] != 0;
      CHECK(!nz, "zero rows, M %d: %zu nonzero outputs", M, nz);
      free(y);
    }
  }

  {   // a row's output does not depend on the rows around it
    static const int shapes2[][2] = {{8192, 2048}, {2048, 4096}, {32, 2048}, {2048, 512}};
    for (size_t i = 0; i < 4; i++) {
      const int N = shapes2[i][0], K = shapes2[i][1], M = 300;
      int8_t *q = malloc((size_t)N * K);
      float *s = malloc((size_t)N * (K / 128) * 4);
      make_weights(q, s, N, K);
      int8_t *dq = dput(q, (size_t)N * K);
      float *ds = dput(s, (size_t)N * (K / 128) * 4);
      uint16_t *x = rand_bf16((size_t)M * K, 1.0f), *dx = dput(x, (size_t)M * K * 2);
      float *full = run_lin(dx, dq, ds, M, N, K, 0);
      int ok1 = 1, ok16 = 1;
      static const int probe[] = {0, 1, 7, 15, 16, 17, 31, 32, 133, 255, 299};
      for (size_t p = 0; p < sizeof probe / sizeof *probe; p++) {
        ok1 &= rows_equal(x, dq, ds, N, K, full, probe[p], 1);
        ok16 &= rows_equal(x, dq, ds, N, K, full, probe[p], 16);
      }
      CHECK(ok1, "N %d K %d: a row alone (M = 1) differs from its row of the 300-row launch", N, K);
      CHECK(ok16, "N %d K %d: a row in 16 rows differs from its row of the 300-row launch", N, K);
      free(q); free(s); free(x); free(full);
      dev_free(dq); dev_free(ds); dev_free(dx);
    }
  }

  {   // groups of one launch equal single launches
    const int K = 2048, Ns[4] = {256, 512, 512, 1}, Ms[4] = {1, 16, 17, 300};
    int8_t *dq[4];
    float *ds[4];
    for (int g = 0; g < 4; g++) {
      int8_t *q = malloc((size_t)Ns[g] * K);
      float *s = malloc((size_t)Ns[g] * (K / 128) * 4);
      make_weights(q, s, Ns[g], K);
      dq[g] = dput(q, (size_t)Ns[g] * K);
      ds[g] = dput(s, (size_t)Ns[g] * (K / 128) * 4);
      free(q); free(s);
    }
    for (int mi = 0; mi < 4; mi++) {
      const int M = Ms[mi];
      uint16_t *x = rand_bf16((size_t)M * K, 1.0f), *dx = dput(x, (size_t)M * K * 2);
      LinMultiArgs a = {dx, K, M, K, 4, {{0}}, 0};
      uint16_t *dy[4];
      for (int g = 0; g < 4; g++) {
        dy[g] = dput(NULL, (size_t)M * Ns[g] * 2);
        a.g[g] = (LinGroup){dq[g], dy[g], K, Ns[g], Ns[g], 0, 1, ds[g]};
      }
      MUST0(op_lin_multi(&a));
      for (int g = 0; g < 4; g++) {
        uint16_t *got = dget(malloc((size_t)M * Ns[g] * 2), dy[g], (size_t)M * Ns[g] * 2), *want = run_lin(dx, dq[g], ds[g], M, Ns[g], K, 1);
        uint16_t *packed = malloc((size_t)M * Ns[g] * 2);   // run_lin's rows are N + 8 apart
        for (int r = 0; r < M; r++) memcpy(packed + (size_t)r * Ns[g], want + (size_t)r * (Ns[g] + 8), (size_t)Ns[g] * 2);
        test_same("lin_multi group against op_lin", got, packed, (size_t)M * Ns[g] * 2);
        free(got); free(want); free(packed);
      }
      uint16_t *zw = dput(NULL, (size_t)512 * K * 2);
      a.g[1] = (LinGroup){zw, dy[1], K, 512, 512, 0, 1, NULL};
      CHECK(op_lin_multi(&a) == -1, "M %d: a launch mixing 8-bit and bf16 groups is rejected", M);
      free(x);
    }
  }

  {   // K = 192 is not a multiple of 128
    uint16_t *dx = dput(NULL, 192 * 2);
    int8_t *dq = dput(NULL, 16 * 256);
    float *ds = dput(NULL, 16 * 2 * 4);
    CHECK(lin_q8(dx, dq, ds, dx, 16, 1, 16, 192, 0) == -1, "8-bit K %% 128 != 0 is rejected");
  }
  return test_end();
}
