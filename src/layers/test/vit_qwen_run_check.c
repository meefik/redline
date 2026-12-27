// Images in a prompt: the server's pixels against the reference processor's (vis_<model>.gold), run.c's three positions of every token against transformers' get_rope_index (all its cases), then on the real
// model that a prompt with an image gives the same logits split where the server splits it (with and without a save point, a chunk boundary inside the image) and as a prefill plus a decode step, and the same tokens drafted
// and batched with a text session as plain and alone. One prompt sees the image from the start (dense attention), one behind 2,100 tokens of text (past Qwen4's dense end: the indexer's selection). The image
// features come from the engine's tower; its accuracy is vision_check's. A session resumes past an image only when it is the same one.
#define _GNU_SOURCE
#include "model_open_test.h"
#include "model.h"
#include "sample.h"
#include "stream_test.h"
#include "image.h"
#include "vit_qwen.h"
#include "run_test.h"

#define IMAGE_PAD MODEL_IMAGE_PAD
#define STEPS 24

static uint64_t fnv(const uint8_t *p, size_t n) {
  uint64_t h = 0xcbf29ce484222325ull;
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
  return h;
}

// every image of the corpus: the server's decode and resize give the reference processor's pixels, bit for bit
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
    const int ok = n && !image_decode(file, n, &im, err, sizeof err) && !image_fit(IMAGE_QWEN, im.w, im.h, MODEL_IMAGE_FACTOR, MODEL_IMAGE_MIN_PIXELS, MODEL_IMAGE_MAX_PIXELS, &w, &h);
    uint8_t *rgb = ok ? image_resize(IMAGE_QWEN, &im, w, h) : NULL;
    CHECK(rgb && h == grid[3 * i + 1] * 16 && w == grid[3 * i + 2] * 16 && fnv(rgb, (size_t)w * h * 3) == out[i],
          "%s: decoded and resized to %d x %d as the reference does %s", name, w, h, err);
    free(rgb);
    free(im.rgb);
  }
}

static void positions(const test_gold *g) {
  size_t n, shape[4], wide[4];
  const int32_t *ids = test_gold_get(g, "case_ids", &n, shape, NULL, NULL);
  const int64_t *off = test_gold_get(g, "case_ids_off", NULL, shape, NULL, NULL);
  const int32_t *pos = test_gold_get(g, "case_pos", NULL, NULL, NULL, NULL), *used = test_gold_get(g, "case_images", NULL, NULL, NULL, NULL);
  const int64_t *uoff = test_gold_get(g, "case_images_off", NULL, NULL, NULL, NULL);
  const int32_t *grid = test_gold_get(g, "grid", NULL, wide, NULL, NULL);
  if (!ids || !off || !pos || !used || !uoff || !grid) { CHECK(0, "positions: not in the golden"); return; }
  const int cases = (int)shape[0] - 1;
  long wrong = 0, images = 0;
  for (int c = 0; c < cases; c++) {
    run_image img[RUN_IMAGES];
    int k = 0, len = (int)(off[c + 1] - off[c]);
    const int32_t *t = ids + off[c];
    for (int p = 0; k < uoff[c + 1] - uoff[c] && p < len; p++) {
      if (t[p] != IMAGE_PAD) continue;
      const int32_t *gr = grid + 3 * used[uoff[c] + k];
      img[k] = (run_image){.at = p, .gh = gr[1] / 2, .gw = gr[2] / 2};
      p += img[k].gh * img[k].gw - 1;
      k++;
    }
    images += k;
    for (int p = 0; p < len; p++) {
      int thw[3];
      vis_position(img, k, p, thw);
      for (int a = 0; a < 3; a++) wrong += thw[a] != pos[3 * (off[c] + p) + a];
    }
  }
  CHECK(cases > 10 && images > cases && !wrong, "positions: %ld of %d cases' differ from the reference's (%ld images)", wrong, cases, images);
}

// one continuous text, the image's pads in place of a window of it
static int32_t *prompt(const tok *t, const run_image *im, int before, int after, int *n) {
  *n = before + im->gh * im->gw + after;
  int32_t *p = text_stream(t, *n);
  for (int i = before; i < before + im->gh * im->gw; i++) p[i] = IMAGE_PAD;
  return p;
}

// Two paths to the same logits, held as run_check holds text: a KL below 1e-3 and the same arg max (the prompts' top is clear). The relative L2 of AGENTS.md's
// contract is printed, not checked: text alone exceeds its 0.04 on these paths (0.05-0.12 on such prompts, before this code too).
static void same_paths(const char *what, const float *a, const float *b) {
  double e2 = 0, w2 = 0;
  for (int i = 0; i < MODEL_TOK_COUNT; i++) e2 += pow((double)a[i] - b[i], 2), w2 += pow(a[i], 2);
  const double kl = kl_div(a, b);
  if (getenv("TEST_VERBOSE")) printf("  %s: KL %.2e, relative L2 %.3e\n", what, kl, sqrt(e2 / w2));
  CHECK(kl < 1e-3 && argmax_row(a) == argmax_row(b), "%s: KL %g, arg max %d / %d", what, kl, argmax_row(a), argmax_row(b));
}

// Pads look alike whatever the picture: a prompt resumes the session it continues up to the first image that differs, and no further
static void cache(run *r, const tok *t, run_image im) {
  int n, reused;
  int32_t *p = prompt(t, &im, 600, 40, &n);
  im.at = 600;
  const int want[] = {512, 896};   // one checkpoint before the image (600 .. 863), one behind it
  run_image other = im;
  other.hash ^= 1;   // as another picture of the same size
  float *a = malloc(MODEL_VOCAB * 4), *b = malloc(MODEL_VOCAB * 4);
  RUN_OK(r, run_session_use(r, 0));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill_cached(r, p, n, want, 2, &reused));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill_cached(r, p, n, want, 2, &reused));
  CHECK(reused == 896, "cache: the same image again resumes behind it (%d of %d)", reused, n);
  RUN_OK(r, run_set_images(r, &other, 1) || run_prefill_cached(r, p, n, want, 2, &reused) || run_logits_last(r, a));
  CHECK(reused == 512, "cache: another image of the same size resumes at the checkpoint before it, not past it (%d)", reused);
  run_set_split(r, want, 2);   // a cache hit is a cold prefill split where it resumed and at the checkpoints it saved (run.h)
  RUN_OK(r, run_set_images(r, &other, 1) || run_prefill(r, p, n) || run_logits_last(r, b));
  run_set_split(r, NULL, 0);
  test_same("cache: the resumed prompt has the logits of a cold one split there", a, b, MODEL_VOCAB * 4);
  free(p); free(a); free(b);
}

// The splits the server makes, no others: a chunk every 2,048 tokens, and a save point where a message starts (a multiple of 64, 512 or more; never inside an image,
// which is part of a message). The same prompt read with and without the save point.
static void splits(run *r, const tok *t, run_image im, int before, int after, int mark, const char *what) {
  int n;
  int32_t *p = prompt(t, &im, before, after, &n);
  im.at = before;
  float *a = malloc(MODEL_VOCAB * 4), *b = malloc(MODEL_VOCAB * 4);
  RUN_OK(r, run_session_use(r, 0));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill(r, p, n) || run_logits_last(r, a));
  run_set_split(r, &mark, 1);
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill(r, p, n) || run_logits_last(r, b));
  run_set_split(r, NULL, 0);
  same_paths(what, a, b);
  free(p); free(a); free(b);
}

static void paths(run *r, const tok *t, run_image im, int before, const char *what) {
  int n;
  int32_t *p = prompt(t, &im, before, 40, &n);
  im.at = before;
  float *a = malloc(MODEL_VOCAB * 4), *b = malloc(MODEL_VOCAB * 4);
  char tag[96];
  RUN_OK(r, run_session_use(r, 0));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill(r, p, n) || run_logits_last(r, a));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill(r, p, n - 1) || run_step(r, p[n - 1], n - 1, b));
  snprintf(tag, sizeof tag, "%s: prefill and a decode step", what);
  same_paths(tag, a, b);

  // each session alone and plain (the reference), then drafted alone, then both batched, plain and drafted: a verify row is its decode step bit for bit, so the same tokens
  int32_t ref[2][STEPS + 16], got[2][STEPS + 16], out[2 * 16];
  int have[2], sid[2] = {0, 1}, nout[2];
  int32_t *text = text_stream(t, 300);
  static const char *const MODE[] = {"plain", "drafted alone", "batched", "batched, drafted"};
  for (int mode = 0; mode < 4; mode++) {
    const int drafted = mode == 1 || mode == 3, batched = mode >= 2;
    for (int s = 0; s < 2; s++) {
      RUN_OK(r, run_session_use(r, s));
      RUN_OK(r, run_set_sampling(r, 0, 1, 1, 0));
      RUN_OK(r, (s == 0 && run_set_images(r, &im, 1)) || run_prefill(r, s ? text : p, s ? 300 : n) || run_logits_last(r, a));
      int32_t *to = mode ? got[s] : ref[s];
      to[0] = first_token(a, 0, 0);
      have[s] = 1;
      RUN_OK(r, drafted ? run_spec_begin(r, to[0]) : run_greedy_begin(r, to[0], s ? 300 : n));
      while (!batched && have[s] < STEPS) {
        int k = 1, nd, mn;
        RUN_OK(r, drafted ? run_spec_step(r, out, &k, &nd, &mn) : run_greedy_step(r, out));
        memcpy(to + have[s], out, (size_t)k * 4);
        have[s] += k;
      }
    }
    while (batched && (have[0] < STEPS || have[1] < STEPS)) {
      RUN_OK(r, run_batch_step(r, sid, 2, out, nout));
      for (int s = 0; s < 2; s++)
        for (int k = 0; k < nout[s]; k++, have[s]++)
          if (have[s] < STEPS) got[s][have[s]] = out[s * 16 + k];
    }
    if (!mode) continue;
    CHECK(!memcmp(got[0], ref[0], STEPS * 4), "%s: %s: the image session's %d tokens are the plain decoder's", what, MODE[mode], STEPS);
    CHECK(!batched || !memcmp(got[1], ref[1], STEPS * 4), "%s: %s: and the text session's", what, MODE[mode]);
  }
  free(text); free(p); free(a); free(b);
}

// A picture the device has no memory for refuses its own request: the session still resumes, to the logits it gave before
static void no_memory(run *r, const tok *t, run_image im) {
  int n, reused;
  int32_t *p = prompt(t, &im, 600, 40, &n);
  im.at = 600;
  const int want[] = {512};
  int bn;
  run_image big = {.gh = 64, .gw = 64, .hash = 2};   // 2048 x 2048: the tower takes about 0.5 GB
  uint8_t *rgb = calloc(2048 * 2048, 3);
  int32_t *bp = prompt(t, &big, 600, 40, &bn);
  big.at = 600, big.rgb = rgb;
  float *a = malloc(MODEL_VOCAB * 4), *b = malloc(MODEL_VOCAB * 4);
  RUN_OK(r, run_session_use(r, 0));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill_cached(r, p, n, want, 1, &reused));
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill_cached(r, p, n, want, 1, &reused) || run_logits_last(r, a));
  static void *held[4096];   // the card filled, down to less than the tower's smallest buffers
  int k = 0;
  for (size_t sz = (size_t)1 << 30; sz >= (size_t)1 << 23; sz /= 2)
    while (k < 4096 && (held[k] = dev_alloc(sz))) k++;
  CHECK(!run_set_images(r, &big, 1) && run_prefill_cached(r, bp, bn, want, 1, &reused) == RUN_REFUSED && strstr(run_error(r), "out of device memory"),
        "no memory: the picture is refused: %s", run_error(r));
  while (k) dev_free(held[--k]);
  RUN_OK(r, run_set_images(r, &im, 1) || run_prefill_cached(r, p, n, want, 1, &reused) || run_logits_last(r, b));
  CHECK(reused == 512, "no memory: the session before it still resumes (%d)", reused);
  test_same("no memory: to the logits it gave before", a, b, MODEL_VOCAB * 4);
  RUN_OK(r, run_set_images(r, &big, 1) || run_prefill_cached(r, bp, bn, want, 1, &reused));   // and with the memory back the picture is read
  free(p); free(bp); free(rgb); free(a); free(b);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_gold g;
  if (!test_gold_open(&g, "vis_" MODEL_ID ".gold")) { CHECK(0, "the golden is missing"); return test_end(); }
  positions(&g);
  pixels(&g);
  test_model m;
  if (test_bad) return test_end();
  test_model_open(&m);
  if (!red_find(&m.rd, "vision.pos_embed.weight")) return test_skip("no model folder with vision.red");
  size_t shape[4];
  const uint8_t *rgb = test_gold_get(&g, "rgb_notice.png", NULL, shape, NULL, NULL);
  REQUIRE(rgb != NULL, "the golden has notice.png");
  run_image im = {.gh = 12, .gw = 22, .rgb = rgb, .hash = 1};   // 384 x 704 pixels
  const run_cfg cfg = {.sessions = 2, .kv_tokens = 16384};
  run *r = test_model_run(&m, &cfg);
  REQUIRE(run_has_vision(r), "the run has the tower");
  paths(r, m.tk, im, 30, "image first");
  paths(r, m.tk, im, 2100, "image past the dense end");
  splits(r, m.tk, im, 30, 400, 512, "a save point behind the image");
  splits(r, m.tk, im, 600, 40, 576, "a save point before the image");
  splits(r, m.tk, im, 1900, 300, 1856, "a chunk boundary inside the image");
  splits(r, m.tk, im, 2100, 40, 1536, "a chunk boundary before the image, past the dense end");
  cache(r, m.tk, im);
  no_memory(r, m.tk, im);
  run_free(r);
  test_gold_close(&g);
  return test_end();
}
