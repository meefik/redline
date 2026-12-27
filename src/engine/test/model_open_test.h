// What every model's tests that load the real model share (header-only, include red.h first: test.h defines test_model_dir only after it): the model folder of
// $MODELS_DIR opened with its tokenizer and weights, a run on it, a run call that must succeed, and token streams of word salad from the model's own tokenizer.
#ifndef MODEL_OPEN_TEST_H
#define MODEL_OPEN_TEST_H
#include "red.h"
#include "dev_test.h"
#include "run.h"
#include "tok.h"
#include "weights.h"

typedef struct { red rd; weights w; tok *tk; } test_model;

// Opens the model and the GPU; skips the test (exit 77) without either, and exits 1 when they fail to load.
static inline void test_model_open(test_model *m) {
  char err[512];
  if (!test_model_dir(&m->rd)) exit(test_skip(TEST_NO_MODEL));
  if (dev_init()) exit(test_skip(dev_error()));
  m->tk = tok_load(&m->rd, err, sizeof err);
  if (!m->tk || weights_load(&m->w, &m->rd, err, sizeof err)) { printf("  FAILED: loading the model: %s\n", err); exit(TEST_FAIL); }
}
static inline run *test_model_run(const test_model *m, const run_cfg *cfg) {
  char err[512];
  run *r = run_new_cfg(&m->rd, &m->w, 0, cfg, err, sizeof err);
  if (!r) { printf("  FAILED: run_new_cfg: %s\n", err); exit(TEST_FAIL); }
  return r;
}
// A run call that must succeed (0): the run's own message when it does not (a failure of the engine is not a failed check of one property).
#define RUN_OK(r, call) do { if (call) { printf("  FAILED line %d: %s: %s\n", __LINE__, #call, run_error(r)); exit(TEST_FAIL); } } while (0)

// n tokens of word-salad prose: the tokenizer's ids of random words (a different stream per salt), so that two salts share nothing.
static inline int32_t *test_prose(const test_model *m, int n, unsigned salt) {
  static const char *const words[] = {"the", "engine", "reads", "weights", "from", "a", "folder", "and", "runs", "every", "layer", "of", "model", "on", "device", "cache", "state",
    "token", "prompt", "decode", "kernel", "buffer", "stream", "page", "block", "table", "session", "memory", "result", "test", "value", "order", "when", "then", "with", "without",
    "small", "large", "first", "last", "after", "before", "between", "every", "some", "quick", "brown", "river", "mountain", "garden", "window", "silver", "winter", "morning",
    "journey", "letter", "bridge", "candle", "forest", "harbor", "market", "orchard", "paper", "violin", "thunder", "lantern", "meadow", "compass", "anchor", "ribbon"};
  uint64_t s = 0x9E3779B97F4A7C15ull * (salt + 1);
  ids out = {0};
  while ((int)out.n < n) {
    char text[1024];
    int len = 0;
    for (int w = 0; w < 12 && len < 900; w++) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      len += snprintf(text + len, sizeof text - (size_t)len, "%s%s", w ? " " : "", words[(s >> 20) % (sizeof words / sizeof *words)]);
    }
    len += snprintf(text + len, sizeof text - (size_t)len, ".\n");
    if (tok_encode_text(m->tk, text, (size_t)len, &out)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
  }
  int32_t *v = malloc((size_t)n * 4);
  memcpy(v, out.v, (size_t)n * 4);
  ids_free(&out);
  return v;
}
#endif
