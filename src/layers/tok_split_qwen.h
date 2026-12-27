// The pre-tokenizer split of the Qwen3.5 BPE vocabulary, hand-coded (included by a model's tok_model.h inside engine/tok.c, so that split_at inlines into the
// encoder). Qwen3.8 and Qwen4 share it: their tokenizers have the same vocabulary, merges and pattern.
#ifndef TOK_SPLIT_QWEN_H
#define TOK_SPLIT_QWEN_H

// The checkpoint's split pattern, alternative by alternative in its order (leftmost-first, as the regex engine reads it):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   | \s*[\r\n]+ | \s+(?!\S) | \s+
static uint32_t fold(uint32_t c) {
  if (c >= 'A' && c <= 'Z') return c + 32;
  return c == 0x17F ? 's' : c;   // U+017F LATIN SMALL LETTER LONG S folds to s
}
static int is_p(const tok *t, uint32_t c) { return !is_ws(c) && !(cls_of(t, c) & (C_L | C_M | C_N)); }

static size_t split_at(const tok *t, const uint32_t *c, size_t n, size_t i) {
  const uint32_t c0 = c[i];
  size_t j;
  if (c0 == '\'' && i + 1 < n) {
    uint32_t c1 = fold(c[i + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return i + 2;
    if (i + 2 < n) {
      uint32_t c2 = fold(c[i + 2]);
      if ((c1 == 'r' || c1 == 'v') && c2 == 'e') return i + 3;
      if (c1 == 'l' && c2 == 'l') return i + 3;
    }
  }
  const int k0 = cls_of(t, c0);
  if (!(c0 == '\r' || c0 == '\n' || (k0 & (C_L | C_N))) && i + 1 < n && (cls_of(t, c[i + 1]) & (C_L | C_M))) {
    for (j = i + 2; j < n && (cls_of(t, c[j]) & (C_L | C_M)); j++) {}
    return j;
  }
  if (k0 & (C_L | C_M)) {
    for (j = i + 1; j < n && (cls_of(t, c[j]) & (C_L | C_M)); j++) {}
    return j;
  }
  if (k0 & C_N) return i + 1;
  size_t st = (size_t)-1;
  if (c0 == ' ' && i + 1 < n && is_p(t, c[i + 1])) st = i + 1;
  else if (is_p(t, c0)) st = i;
  if (st != (size_t)-1) {
    for (j = st; j < n && is_p(t, c[j]); j++) {}
    while (j < n && (c[j] == '\r' || c[j] == '\n')) j++;
    return j;
  }
  if (is_ws(c0)) {
    size_t w, last = (size_t)-1;
    for (w = i; w < n && is_ws(c[w]); w++)
      if (c[w] == '\r' || c[w] == '\n') last = w;
    if (last != (size_t)-1) return last + 1;
    if (w == n) return n;
    if (w - i >= 2) return w - 1;
    return w;
  }
  return i + 1;
}

#endif
