// The vision tower of Qwen4 and Qwen3.8 (vit_qwen.c, vit.c, kernels/vit.hip). Its own row kernels against a double-precision reference on random data (the linears, the fp8 cache and the
// non-causal attention have theirs in layers/test), then the whole tower from vision.red against transformers' bf16 tower (vis_<model>.gold): the
// relative L2 of the output, whole and at the median token. The bounds were fixed before this check was written, from the error of the same formats emulated in
// torch (int8 weights and inputs, fp8 q, k, v and P): Qwen4's tiny 0.135 / 0.104, shapes 0.094 / 0.069. TEST_VERBOSE also prints time and scratch by image size.
#define _GNU_SOURCE   // M_PI, clock_gettime
#include "red.h"
#include "dev_test.h"
#include "model.h"
#include "vit_qwen.h"

#include <time.h>

#define M 37

static double rbf(double v) { return bfd(test_bf16((float)v)); }
static double rel(const uint16_t *got, const double *want, size_t n) {
  double e = 0, w = 0;
  for (size_t i = 0; i < n; i++) { const double d = bfd(got[i]) - want[i]; e += d * d; w += want[i] * want[i]; }
  return sqrt(e / (w + 1e-300));
}

static void kernels(void) {
  const int H = VIS_H, K = VIS_QKV;
  uint16_t *x = rand_bf16((size_t)M * K, 1.3), *w = rand_bf16(K, 1), *b = rand_bf16(K, 0.3), *r = rand_bf16((size_t)M * H, 1), *y = malloc((size_t)M * K * 2);
  double *want = malloc((size_t)M * K * 8);
  uint16_t *dx = dput(x, (size_t)M * K * 2), *dw = dput(w, K * 2), *db = dput(b, K * 2), *dr = dput(r, (size_t)M * H * 2), *dy = dput(x, (size_t)M * K * 2);
  // LayerNorm over rows of 1152
  CHECK(op_vis_norm(dx, dw, db, dy, M, H, 1e-6f) == 0, "norm: op failed");
  dget(y, dy, (size_t)M * H * 2);
  for (int m = 0; m < M; m++) {
    double mean = 0, var = 0;
    for (int i = 0; i < H; i++) mean += bfd(x[m * H + i]) / H;
    for (int i = 0; i < H; i++) var += pow(bfd(x[m * H + i]) - mean, 2) / H;
    for (int i = 0; i < H; i++) want[m * H + i] = (bfd(x[m * H + i]) - mean) / sqrt(var + 1e-6) * bfd(w[i]) + bfd(b[i]);
  }
  CHECK(rel(y, want, (size_t)M * H) < 4e-3, "norm: error %.2e", rel(y, want, (size_t)M * H));
  // what the 8-bit input codes lose, a scale per 128
  CHECK(op_vis_rest(dy, M, H) == 0, "rest: op failed");   // dy holds the norm's output
  uint16_t *in = malloc((size_t)M * H * 2);
  memcpy(in, y, (size_t)M * H * 2);
  dget(y, dy, (size_t)M * H * 2);
  for (int i = 0; i < M * H; i += 128) {
    double am = 0;
    for (int j = 0; j < 128; j++) am = fmax(am, fabs(bfd(in[i + j])));
    const float s = (float)am / 127.f;
    // lin's code is rint(x * inv) with inv = 127 / amax, both in fp32 (lin_small.h): at a tie, rounding x / s or an exact x * 127 / amax differs
    const float inv = am > 0 ? 127.f / (float)am : 0.f;
    for (int j = 0; j < 128; j++) {
      const float p = (float)bfd(in[i + j]) * inv;
      want[i + j] = bfd(in[i + j]) - (double)s * (double)nearbyintf(p);
    }
  }
  CHECK(rel(y, want, (size_t)M * H) < 1e-2, "rest: error %.2e", rel(y, want, (size_t)M * H));
  free(in);
  // the rotation: signs, then the orthonormal Hadamard of each 128
  {
    float sign[128];
    for (int j = 0; j < 128; j++) sign[j] = test_normal() < 0 ? -1.f : 1.f;
    float *ds = dput(sign, sizeof sign);
    CHECK(dev_upload(dy, x, (size_t)M * H * 2) == 0 && op_vis_rot(dy, ds, NULL, M, H) == 0, "rot: op failed");
    dget(y, dy, (size_t)M * H * 2);
    for (int i = 0; i < M * H; i += 128)
      for (int c = 0; c < 128; c++) {
        double s = 0;
        for (int j = 0; j < 128; j++) s += bfd(x[i + j]) * sign[j] * (__builtin_parity((unsigned)(c & j)) ? -1 : 1);
        want[i + c] = s / sqrt(128.0);
      }
    CHECK(rel(y, want, (size_t)M * H) < 3e-3, "rot: error %.2e", rel(y, want, (size_t)M * H));
    dev_free(ds);
  }
  // add: a wider input, a bias, a second term
  CHECK(op_vis_add(dx, db, dr, dy, M, H, VIS_PROJ_ROWS) == 0, "add: op failed");
  dget(y, dy, (size_t)M * H * 2);
  for (int m = 0; m < M; m++)
    for (int i = 0; i < H; i++) want[m * H + i] = rbf(rbf(bfd(x[m * VIS_PROJ_ROWS + i]) + bfd(b[i])) + bfd(r[m * H + i]));
  CHECK(rel(y, want, (size_t)M * H) == 0, "add: error %.2e", rel(y, want, (size_t)M * H));
  // the two GELUs
  for (int exact = 0; exact < 2; exact++) {
    CHECK(dev_upload(dy, x, (size_t)M * K * 2) == 0 && op_vis_gelu(dy, db, M, K, exact) == 0, "gelu: op failed");
    dget(y, dy, (size_t)M * K * 2);
    for (size_t i = 0; i < (size_t)M * K; i++) {
      const double v = rbf(bfd(x[i]) + bfd(b[i % K]));
      want[i] = 0.5 * v * (1 + (exact ? erf(v / sqrt(2.0)) : tanh(sqrt(2 / M_PI) * (v + 0.044715 * v * v * v))));
    }
    CHECK(rel(y, want, (size_t)M * K) < 3e-3, "gelu %s: error %.2e", exact ? "erf" : "tanh", rel(y, want, (size_t)M * K));
  }
  // bias, then 2D RoPE over columns [i, i + 36] of each head of 128, and the largest magnitude
  float *cs = malloc((size_t)M * 72 * sizeof *cs);
  for (int i = 0; i < M * 36; i++) {
    const double a = test_normal() * 3;
    cs[2 * i] = (float)cos(a);
    cs[2 * i + 1] = (float)sin(a);
  }
  float *dcs = dput(cs, (size_t)M * 72 * sizeof *cs);
  for (int rope = 0; rope < 2; rope++) {
    const unsigned zero = 0;
    unsigned *damax = dput(&zero, 4), am = 0;
    CHECK(dev_upload(dy, x, (size_t)M * K * 2) == 0 && op_vis_rope(dy, db, rope ? dcs : NULL, damax, M, 36) == 0, "rope: op failed");
    dget(y, dy, (size_t)M * K * 2);
    dget(&am, damax, 4);
    for (size_t i = 0; i < (size_t)M * K; i++) want[i] = rbf(bfd(x[i]) + bfd(b[i % K]));
    if (rope)
      for (int m = 0; m < M; m++)
        for (int h = 0; h < VIS_HEADS; h++)
          for (int i = 0; i < 36; i++) {
            double *p = want + (size_t)m * K + h * VIS_HEAD + i, *q = p + 36;
            const double c = cs[(m * 36 + i) * 2], s = cs[(m * 36 + i) * 2 + 1], u = *p, v = *q;
            *p = u * c - v * s;
            *q = v * c + u * s;
          }
    double mx = 0;
    for (size_t i = 0; i < (size_t)M * K; i++) mx = fmax(mx, fabs(want[i]));
    float got;
    memcpy(&got, &am, 4);
    CHECK(rel(y, want, (size_t)M * K) < 3e-3, "rope %d: error %.2e", rope, rel(y, want, (size_t)M * K));
    CHECK(fabs(got - mx) < 1e-2 * mx, "rope %d: largest magnitude %g, want %g", rope, got, mx);
    dev_free(damax);
  }
  free(x); free(w); free(b); free(r); free(y); free(want); free(cs);
  dev_free(dx); dev_free(dw); dev_free(db); dev_free(dr); dev_free(dy); dev_free(dcs);
}

static int cmp(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

static void image(const vision *v, const test_gold *g, const char *name, double limit, double median_limit) {
  size_t n, shape[4];
  const char *names = test_gold_get(g, "name", &n, shape, NULL, NULL);
  const int32_t *grid = test_gold_get(g, "grid", NULL, NULL, NULL, NULL);
  int at = -1;
  for (size_t i = 0; names && i < shape[0]; i++)
    if (!strncmp(names + i * shape[1], name, shape[1])) at = (int)i;
  char key[64];
  snprintf(key, sizeof key, "rgb_%s", name);
  const uint8_t *rgb = test_gold_get(g, key, NULL, NULL, NULL, NULL);
  snprintf(key, sizeof key, "tower_%s", name);
  size_t len = 0;
  const uint16_t *want = test_gold_get(g, key, &len, NULL, NULL, NULL);
  if (at < 0 || !grid || !rgb || !want) { CHECK(0, "%s: not in the golden", name); return; }
  const int t = grid[3 * at], h = grid[3 * at + 1], w = grid[3 * at + 2], tokens = t * h * w / 4;
  CHECK(t == 1 && len == (size_t)tokens * MODEL_HIDDEN, "%s: golden shapes", name);
  float *px = vis_patches(rgb, h, w);
  uint16_t *out = dev_alloc(len * 2), *y = malloc(len * 2), *y2 = malloc(len * 2);
  const int rc = vision_forward(v, px, t, h, w, out, NULL);
  CHECK(rc == 0, "%s: vision_forward returned %d", name, rc);
  if (!rc) {
    dget(y, out, len * 2);
    double e = 0, s = 0, *row = malloc((size_t)tokens * 8);
    for (int i = 0; i < tokens; i++) {
      double re = 0, rs = 0;
      for (int c = 0; c < MODEL_HIDDEN; c++) {
        const double d = bfd(y[(size_t)i * MODEL_HIDDEN + c]) - bfd(want[(size_t)i * MODEL_HIDDEN + c]);
        re += d * d;
        rs += pow(bfd(want[(size_t)i * MODEL_HIDDEN + c]), 2);
      }
      e += re; s += rs; row[i] = sqrt(re / rs);
    }
    qsort(row, (size_t)tokens, 8, cmp);
    const double whole = sqrt(e / s), median = row[tokens / 2];
    CHECK(whole < limit && median < median_limit, "%s: relative L2 %.4f (limit %g), median token %.4f (limit %g)", name, whole, limit, median, median_limit);
    if (getenv("TEST_VERBOSE")) printf("  %s: relative L2 %.4f, median token %.4f, worst token %.4f\n", name, whole, median, row[tokens - 1]);
    CHECK(vision_forward(v, px, t, h, w, out, NULL) == 0 && (dget(y2, out, len * 2), !memcmp(y, y2, len * 2)), "%s: a second call gives other bits", name);
    free(row);
  }
  free(px); free(y); free(y2); dev_free(out);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  kernels();
  red rd;
  if (!test_model_dir(&rd) || !red_find(&rd, "vision.pos_embed.weight")) return test_bad ? test_end() : test_skip("no model folder with vision.red");
  weights wt_;
  vision v;
  char err[512];
  if (weights_load(&wt_, &rd, err, sizeof err) || vision_bind(&v, &rd, &wt_, MODEL_HIDDEN, err, sizeof err)) { printf("  FAILED: %s\n", err); return TEST_FAIL; }
  test_gold g;
  if (!test_gold_open(&g, "vis_" MODEL_ID ".gold")) { CHECK(0, "the golden is missing"); return test_end(); }
  image(&v, &g, "tiny.png", 0.14, 0.11);
  image(&v, &g, "shapes.png", 0.10, 0.075);
  CHECK(vision_forward(&v, NULL, 1, 3, 2, NULL, NULL) == -1, "an odd grid is rejected");
  test_gold_close(&g);
  for (int side = 512; getenv("TEST_VERBOSE") && side <= 2048; side *= 2) {
    const int h = side / 16;
    float *px = calloc((size_t)h * h * VIS_PATCH, sizeof *px);
    uint16_t *out = dev_alloc((size_t)h * h / 4 * MODEL_HIDDEN * 2);
    size_t scratch = 0;
    struct timespec a, b;
    int rc = vision_forward(&v, px, 1, h, h, out, &scratch);
    clock_gettime(CLOCK_MONOTONIC, &a);
    if (!rc) rc = vision_forward(&v, px, 1, h, h, out, &scratch);
    clock_gettime(CLOCK_MONOTONIC, &b);
    CHECK(rc == 0, "%d px: vision_forward returned %d", side, rc);
    printf("  %d x %d: %d tokens, %.3f s, scratch %.0f MB\n", side, side, h * h / 4, (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec), (double)scratch / 1e6);
    free(px); dev_free(out);
  }
  return test_end();
}
