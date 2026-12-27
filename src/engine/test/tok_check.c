// C test of the tokenizer (engine/tok.c with the model's tok_model.h) on the model's own tokenizer data (its folder under $MODELS_DIR), against ids made by the
// reference tokenizer of the checkpoint (tests/golden/tok_<MODEL_ID>.gold): edge cases of text (unicode classes, normalisation, whitespace, special-token strings,
// long runs) and excerpts of real text, the bytes the pieces join to, invalid UTF-8 refused, and every code point in context.
#include "model.h"
#include "red.h"
#include "tok.h"
#include "test.h"
#include "text_test.h"

#define GOLD "tok_" MODEL_ID ".gold"

static size_t utf8(uint32_t c, char *p) {
  if (c < 0x80) { p[0] = (char)c; return 1; }
  if (c < 0x800) { p[0] = (char)(0xc0 | c >> 6); p[1] = (char)(0x80 | (c & 63)); return 2; }
  if (c < 0x10000) { p[0] = (char)(0xe0 | c >> 12); p[1] = (char)(0x80 | (c >> 6 & 63)); p[2] = (char)(0x80 | (c & 63)); return 3; }
  p[0] = (char)(0xf0 | c >> 18); p[1] = (char)(0x80 | (c >> 12 & 63)); p[2] = (char)(0x80 | (c >> 6 & 63)); p[3] = (char)(0x80 | (c & 63));
  return 4;
}

// the golden's FNV-1a 64 over the ids of one string (a separator closes it)
static uint64_t fnv(uint64_t h, const ids *a) {
  for (size_t i = 0; i < a->n; i++) h = (h ^ (uint32_t)a->v[i]) * 0x100000001b3ull;
  return (h ^ 0xffffffffu) * 0x100000001b3ull;
}

// the string of code point c in context k: the pattern's letter classes depend on case, so context 1 puts it after, inside and before upper and lower letters
static size_t context(int k, uint32_t c, char *s) {
  size_t n = 0;
  const char *head = k ? "A" : "a", *mid = k ? "Bc " : "b ", *tail = k ? "D" : "", *end = k ? "e'S" : "";
  for (const char *p = head; *p; p++) s[n++] = *p;
  n += utf8(c, s + n);
  for (const char *p = mid; *p; p++) s[n++] = *p;
  n += utf8(c, s + n);
  for (const char *p = tail; *p; p++) s[n++] = *p;
  n += utf8(c, s + n);
  for (const char *p = end; *p; p++) s[n++] = *p;
  return n;
}

static int same_ids(const ids *a, const int32_t *want, size_t n) { return a->n == n && !memcmp(a->v, want, n * 4); }

static void join_pieces(const tok *t, const ids *a, char **out, size_t *n) {
  size_t cap = 0;
  *n = 0;
  *out = NULL;
  for (size_t i = 0; i < a->n; i++) {
    const uint8_t *p;
    const size_t l = tok_piece(t, a->v[i], &p);
    if (*n + l + 1 > cap) { cap = (*n + l + 1) * 2; *out = realloc(*out, cap); }
    memcpy(*out + *n, p, l);
    *n += l;
  }
}

int main(void) {
  test_gold g;
  REQUIRE(test_gold_open(&g, GOLD), "%s is in tests/golden", GOLD);
  red r;
  tok *t = test_model_tok(&r);
  if (!t) return test_skip(TEST_NO_MODEL);
  ids a = {0};

  const size_t ncase = test_gold_items(&g, "text");
  REQUIRE(ncase > 20, "the golden holds the cases");
  const uint8_t *dec_ok = test_gold_get(&g, "dec_ok", NULL, NULL, NULL, NULL);
  for (size_t i = 0; i < ncase; i++) {
    size_t n, nids, ndec;
    const char *text = test_gold_item(&g, "text", i, &n);
    const int32_t *want = test_gold_item(&g, "ids", i, &nids);
    const char *dec = test_gold_item(&g, "dec", i, &ndec);
    a.n = 0;
    CHECK(tok_encode(t, text, n, &a) == 0 && same_ids(&a, want, nids), "case %zu (%.40s): %zu ids, want %zu", i, text, a.n, nids);
    if (dec_ok[i]) {
      char *got;
      size_t gn;
      join_pieces(t, &a, &got, &gn);
      CHECK(gn == ndec && !memcmp(got, dec, gn), "case %zu: the pieces join to the text", i);
      free(got);
    }
  }

  // text that is not UTF-8 is refused, never guessed: overlong forms, a surrogate, past U+10FFFF
  const char *bad[] = {"ok \xff", "\xc0\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe2\x82", "\x80"};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
    a.n = 0;
    CHECK(tok_encode(t, bad[i], strlen(bad[i]), &a) == -1, "invalid UTF-8 case %zu is refused", i);
  }
  a.n = 0;
  CHECK(tok_encode(t, "ok", 2, &a) == 0 && a.n > 0, "valid text after the refusals");

  // every code point but the surrogates in each context: one hash per block of 256 strings
  for (int k = 0;; k++) {
    char key[32];
    size_t nb;
    snprintf(key, sizeof key, "cp_hash%d", k);
    const uint64_t *want = test_gold_get(&g, key, &nb, NULL, NULL, NULL);
    if (!want) { CHECK(k > 0, "the golden holds a code point context"); break; }
    long bad_block = -1;
    uint64_t h = 0xcbf29ce484222325ull;
    size_t in_block = 0, block = 0;
    for (uint32_t c = 0; c < 0x110000; c++) {
      if (c >= 0xd800 && c < 0xe000) continue;
      char s[32];
      a.n = 0;
      const size_t n = context(k, c, s);
      if (tok_encode(t, s, n, &a)) a.n = 0;
      h = fnv(h, &a);
      if (++in_block == 256 || c == 0x10ffff) {
        if (bad_block < 0 && (block >= nb || h != want[block])) bad_block = (long)block;
        h = 0xcbf29ce484222325ull;
        in_block = 0;
        block++;
      }
    }
    CHECK(bad_block < 0 && block == nb, "every code point, context %d: block %ld of %zu differs (256 code points each, surrogates left out)", k, bad_block, nb);
  }
  ids_free(&a);
  tok_free(t);
  red_close(&r);
  test_gold_close(&g);
  return test_end();
}
