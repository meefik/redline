// The vision tower (vision.c on layers/vit.c; the shared row kernels are checked in layers/test/vit_qwen_check.c): the server's pixels against the reference
// processor's on every corpus image, then the whole tower from vision.red against transformers' bf16 tower, adapter and projection
// (vis_muse-glimmer-1_5-30b.gold): the relative L2 of the output, whole and at the median token. digits.png is wider than a window. The bounds come from the
// reference's disagreement with itself: the tower amplifies small differences on a few outlier patches, so the bf16 reference differs from its own fp32 run, and from itself
// with the pixels moved by 1e-3, by up to .15 (shapes) and .19 (digits) whole, median token .04 and .065. Each picture's whole bound is 1.3 x its own figure; the median
// bounds are about twice shapes' and 1.7 x digits'. Without the q, k rotation (vit_shape.rot_qk) both fail: .25 and .33. TEST_VERBOSE also prints time and scratch by image size.
#define _GNU_SOURCE   // clock_gettime
#include "red.h"
#include "dev_test.h"
#include "image.h"
#include "model.h"
#include "vision.h"

#include <time.h>

static uint64_t fnv(const uint8_t *p, size_t n) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
  return h;
}

// every image of the golden: the server's decode and resize give the reference processor's pixels, bit for bit
static void pixels(const test_gold *g) {
  size_t shape[4];
  const char *names = test_gold_get(g, "name", NULL, shape, NULL, NULL);
  const uint64_t *out = test_gold_get(g, "rgb_hash", NULL, NULL, NULL, NULL);
  const int32_t *grid = test_gold_get(g, "grid", NULL, NULL, NULL, NULL);
  if (!names || !out || !grid) { CHECK(0, "pixels: not in the golden"); return; }
  for (size_t i = 0; i < shape[0]; i++) {
    char name[64], path[1024], err[256] = "";
    snprintf(name, sizeof name, "%.*s", (int)shape[1], names + i * shape[1]);
    snprintf(path, sizeof path, "%s/../corpus/vision-v1/%s", TEST_GOLDEN, name);
    FILE *fp = fopen(path, "rb");
    static uint8_t file[1 << 22];
    const size_t n = fp ? fread(file, 1, sizeof file, fp) : 0;
    if (fp) fclose(fp);
    image im = {0};
    int w = 0, h = 0;
    const int ok = n && !image_decode(file, n, &im, err, sizeof err) &&
                   !image_fit(MODEL_IMAGE_PROC, im.w, im.h, MODEL_IMAGE_FACTOR, MODEL_IMAGE_MIN_PIXELS, MODEL_IMAGE_MAX_PIXELS, &w, &h);
    uint8_t *rgb = ok ? image_resize(MODEL_IMAGE_PROC, &im, w, h) : NULL;
    CHECK(rgb && h == grid[3 * i + 1] * 14 && w == grid[3 * i + 2] * 14 && fnv(rgb, (size_t)w * h * 3) == out[i],
          "%s: decoded and resized to %d x %d as the reference does (%d x %d) %s", name, w, h, grid[3 * i + 2] * 14, grid[3 * i + 1] * 14, err);
    free(rgb);
    free(im.rgb);
  }
}

static int cmp(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }

static void image_case(const vision *v, const test_gold *g, const char *name, double limit, double median_limit) {
  size_t n, shape[4];
  const char *names = test_gold_get(g, "name", &n, shape, NULL, NULL);
  const int32_t *grid = test_gold_get(g, "grid", NULL, NULL, NULL, NULL);
  int at = -1;
  for (size_t i = 0; names && i < shape[0]; i++)
    if (!strncmp(names + i * shape[1], name, shape[1])) at = (int)i;
  char key[64], path[1024], err[256];
  snprintf(key, sizeof key, "tower_%s", name);
  size_t len = 0;
  const uint16_t *want = test_gold_get(g, key, &len, NULL, NULL, NULL);
  snprintf(path, sizeof path, "%s/../corpus/vision-v1/%s", TEST_GOLDEN, name);
  FILE *fp = fopen(path, "rb");
  static uint8_t file[1 << 22];
  const size_t fn = fp ? fread(file, 1, sizeof file, fp) : 0;
  if (fp) fclose(fp);
  image im = {0};
  if (at < 0 || !grid || !want || !fn || image_decode(file, fn, &im, err, sizeof err)) { CHECK(0, "%s: not in the golden or the corpus", name); return; }
  const int h = grid[3 * at + 1], w = grid[3 * at + 2], tokens = h * w / 4;
  uint8_t *rgb = image_resize(MODEL_IMAGE_PROC, &im, w * 14, h * 14);
  free(im.rgb);
  CHECK(len == (size_t)tokens * VIS_OUT, "%s: golden shapes", name);
  float *px = vis_patches(rgb, h, w);
  uint16_t *out = dev_alloc(len * 2), *y = malloc(len * 2), *y2 = malloc(len * 2);
  const int rc = vision_forward(v, px, h, w, out, NULL);
  CHECK(rc == 0, "%s: vision_forward returned %d: %s", name, rc, dev_error());
  if (!rc) {
    dget(y, out, len * 2);
    double e = 0, s = 0, *row = malloc((size_t)tokens * 8);
    for (int i = 0; i < tokens; i++) {
      double re = 0, rs = 0;
      for (int c = 0; c < VIS_OUT; c++) {
        const double d = bfd(y[(size_t)i * VIS_OUT + c]) - bfd(want[(size_t)i * VIS_OUT + c]);
        re += d * d;
        rs += pow(bfd(want[(size_t)i * VIS_OUT + c]), 2);
      }
      e += re; s += rs; row[i] = sqrt(re / rs);
    }
    qsort(row, (size_t)tokens, 8, cmp);
    const double whole = sqrt(e / s), median = row[tokens / 2];
    CHECK(whole < limit && median < median_limit, "%s: relative L2 %.4f (limit %g), median token %.4f (limit %g)", name, whole, limit, median, median_limit);
    if (getenv("TEST_VERBOSE")) printf("  %s: relative L2 %.4f, median token %.4f, worst token %.4f\n", name, whole, median, row[tokens - 1]);
    CHECK(vision_forward(v, px, h, w, out, NULL) == 0 && (dget(y2, out, len * 2), !memcmp(y, y2, len * 2)), "%s: a second call gives other bits", name);
    free(row);
  }
  free(rgb); free(px); free(y); free(y2); dev_free(out);
}

int main(void) {
  test_gold g;
  if (!test_gold_open(&g, "vis_muse-glimmer-1_5-30b.gold")) { CHECK(0, "the golden is missing"); return test_end(); }
  pixels(&g);
  if (dev_init()) return test_bad ? test_end() : test_skip(dev_error());
  red rd;
  if (!test_model_dir(&rd) || !red_find(&rd, "vision.pos_embed.weight")) return test_bad ? test_end() : test_skip("no model folder with vision.red");
  weights wt_;
  vision v;
  char err[512];
  if (weights_load(&wt_, &rd, err, sizeof err) || vision_bind(&v, &rd, &wt_, err, sizeof err)) { printf("  FAILED: %s\n", err); return TEST_FAIL; }
  image_case(&v, &g, "tiny.png", 0.14, 0.11);
  image_case(&v, &g, "shapes.png", 0.20, 0.08);
  image_case(&v, &g, "digits.png", 0.25, 0.11);
  CHECK(vision_forward(&v, NULL, 3, 2, NULL, NULL) == -1, "an odd grid is rejected");
  test_gold_close(&g);
  for (int side = 448; getenv("TEST_VERBOSE") && side <= 1792; side *= 2) {
    const int h = side / 14;
    float *px = calloc((size_t)h * h * VIS_PATCH, sizeof *px);
    uint16_t *out = dev_alloc((size_t)h * h / 4 * VIS_OUT * 2);
    size_t scratch = 0;
    struct timespec a, b;
    int rc = vision_forward(&v, px, h, h, out, &scratch);
    clock_gettime(CLOCK_MONOTONIC, &a);
    if (!rc) rc = vision_forward(&v, px, h, h, out, &scratch);
    clock_gettime(CLOCK_MONOTONIC, &b);
    CHECK(rc == 0, "%d px: vision_forward returned %d", side, rc);
    printf("  %d x %d: %d tokens, %.3f s, scratch %.0f MB\n", side, side, h * h / 4, (double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec), (double)scratch / 1e6);
    free(px); dev_free(out);
  }
  return test_end();
}
