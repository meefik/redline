// What the tokenizer and chat tests share (include red.h, tok.h and test.h first): variable-length arrays of a .gold file, and the tokenizer of the model folder.
#ifndef TEXT_TEST_H
#define TEXT_TEST_H

// Item i of the ragged array `key`: the .gold stores the concatenation as `key` and the int64 offsets (n + 1, in elements) as `key`_off. NULL when missing.
static inline const void *test_gold_item(const test_gold *g, const char *key, size_t i, size_t *n) {
  char k[64];
  snprintf(k, sizeof k, "%s_off", key);
  size_t cnt = 0, total = 0;
  int es = 0;
  const int64_t *off = test_gold_get(g, k, &cnt, NULL, NULL, NULL);
  const uint8_t *d = test_gold_get(g, key, &total, NULL, NULL, &es);
  if (!off || !d || i + 1 >= cnt) return NULL;
  *n = (size_t)(off[i + 1] - off[i]);
  return d + (size_t)off[i] * (size_t)es;
}
// The number of items of the ragged array `key`.
static inline size_t test_gold_items(const test_gold *g, const char *key) {
  char k[64];
  size_t cnt = 0;
  snprintf(k, sizeof k, "%s_off", key);
  test_gold_get(g, k, &cnt, NULL, NULL, NULL);
  return cnt ? cnt - 1 : 0;
}

// The tokenizer of this engine's model folder under $MODELS_DIR; NULL when there is none (the caller skips). `r` stays open for the life of the test.
static inline tok *test_model_tok(red *r) {
  char err[256];
  if (!test_model_dir(r)) return NULL;
  tok *t = tok_load(r, err, sizeof err);
  if (!t) printf("  tok_load: %s\n", err);
  return t;
}

#endif
