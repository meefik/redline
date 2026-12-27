// op_gdn_cumsum (layers/kernels/gdn_cumsum.hip): the chunk-local (64 tokens) inclusive cumsum of the GDN gate, per head, in fp32. The order of the
// additions is that of the Triton kernel it replaces (a 32-lane Kogge-Stone scan of each half, then the carry), which a plain running sum does not
// reproduce bit for bit, so the claim is made three ways: against a golden made by that Triton kernel (T <= 700, tail chunks included), against a C
// emulation of the documented scan on longer inputs (bit for bit), and against a double-precision cumsum (to 5e-7 of the chunk's magnitude).
#include "layer_test.h"
#include "gdn.h"

#define H 48

// the scan of the kernel: per chunk and head, v[i] += v[i - d] for d = 1, 2, 4, 8, 16 from the previous values within each half, then the second half
// gets the first half's last element
static void kogge_stone(const float *g, int T, float *out) {
  for (int t0 = 0; t0 < T; t0 += 64)
    for (int h = 0; h < H; h++) {
      float x[2][32];
      for (int i = 0; i < 64; i++) x[i / 32][i % 32] = t0 + i < T ? g[(size_t)(t0 + i) * H + h] : 0.f;
      for (int d = 1; d < 32; d <<= 1)
        for (int half = 0; half < 2; half++) {
          float y[32];
          for (int i = 0; i < 32; i++) y[i] = i >= d ? x[half][i] + x[half][i - d] : x[half][i];
          memcpy(x[half], y, sizeof y);
        }
      for (int i = 0; i < 32; i++) x[1][i] += x[0][31];
      for (int i = 0; i < 64 && t0 + i < T; i++) out[(size_t)(t0 + i) * H + h] = x[i / 32][i % 32];
    }
}

static float *device_cumsum(const float *g, int T) {
  float *d = dput(g, (size_t)T * H * 4), *out = malloc((size_t)T * H * 4);
  MUST0(op_gdn_cumsum(d, T, H));
  dget(out, d, (size_t)T * H * 4);
  dev_free(d);
  return out;
}

// every value within 5e-7 of the magnitude of its chunk and head (a fp32 scan of that many terms)
static void against_double(const char *what, const float *got, const float *g, int T) {
  double worst = 0;
  for (int t0 = 0; t0 < T; t0 += 64)
    for (int h = 0; h < H; h++) {
      double mag = 0, run = 0;
      for (int i = 0; i < 64 && t0 + i < T; i++) mag += fabs(g[(size_t)(t0 + i) * H + h]);
      for (int i = 0; i < 64 && t0 + i < T; i++) {
        run += g[(size_t)(t0 + i) * H + h];
        worst = test_max(worst, fabs(got[(size_t)(t0 + i) * H + h] - run) / (5e-7 * mag + 1e-300));   // an all-zero chunk: 0, not 0 / 0
      }
    }
  CHECK(worst <= 1, "%s: within %.2f of 5e-7 of the chunk's magnitude of a double cumsum", what, worst);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_gold gold;
  if (!test_gold_open(&gold, "small_cumsum.gold")) return test_skip("tests/golden/small_cumsum.gold missing");
  static const int golden_T[] = {1, 17, 63, 64, 65, 127, 128, 700}, long_T[] = {1000, 4096, 16344, 20480};
  for (size_t i = 0; i < sizeof golden_T / sizeof *golden_T; i++) {
    const int T = golden_T[i];
    char key[16];
    size_t n = 0;
    snprintf(key, sizeof key, "in%d", T);
    const float *g = test_gold_get(&gold, key, &n, NULL, NULL, NULL);
    snprintf(key, sizeof key, "T%d", T);
    const float *want = test_gold_get(&gold, key, &n, NULL, NULL, NULL);
    REQUIRE(g && want && n == (size_t)T * H, "golden T=%d present", T);
    float *got = device_cumsum(g, T), *ks = malloc(n * 4);
    char what[48];
    snprintf(what, sizeof what, "T=%d vs the golden", T);
    test_same(what, got, want, n * 4);
    kogge_stone(g, T, ks);
    snprintf(what, sizeof what, "T=%d vs the emulation", T);
    test_same(what, got, ks, n * 4);
    snprintf(what, sizeof what, "T=%d", T);
    against_double(what, got, g, T);
    free(got); free(ks);
  }
  test_gold_close(&gold);
  test_seed(5);
  for (size_t i = 0; i < sizeof long_T / sizeof *long_T; i++) {
    const int T = long_T[i];
    float *g = malloc((size_t)T * H * 4), *ks = malloc((size_t)T * H * 4);
    for (size_t j = 0; j < (size_t)T * H; j++) g[j] = (float)(-3 * test_uniform());
    float *got = device_cumsum(g, T);
    kogge_stone(g, T, ks);
    char what[32];
    snprintf(what, sizeof what, "T=%d emulation", T);
    test_same(what, got, ks, (size_t)T * H * 4);
    snprintf(what, sizeof what, "T=%d", T);
    against_double(what, got, g, T);
    free(g); free(ks); free(got);
  }
  return test_end();
}
