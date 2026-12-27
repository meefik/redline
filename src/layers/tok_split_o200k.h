// The o200k-style pre-tokenizer split, shared by the models whose tokenizer.json has it (Inkling-2-Mini, Muse-Glimmer): included by a model's tok_model.h, which sets
// TOK_NFC 0 and TOK_IGNORE_MERGES 1 (no normalizer, a whole vocabulary entry wins over the merges). The packer writes the case bits of tok.cls for these models.
#ifndef TOK_SPLIT_O200K_H
#define TOK_SPLIT_O200K_H

// tok.cls bits beyond L / M / N (the packer writes them for this model only): the pattern tells cased letters apart.
enum { C_UP = 8, C_LO = 16 };   // Lu or Lt; Ll

// The split pattern (the packer's split pattern for this model), alternative by alternative in its order; the regex engine takes the first
// alternative that matches, each quantifier greedy with backtracking:
//   A  [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   B  [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   C  \p{N}{1,3}     D  ' '? [^\s\p{L}\p{N}]+ [\r\n/]*     E  \s*[\r\n]+     F  \s+(?!\S)     G  \s+
// Every code point is a letter (A or B), a number (C), white space (E-G) or anything else (D), so some alternative matches.
static uint32_t fold(uint32_t c) {
  if (c >= 'A' && c <= 'Z') return c + 32;
  return c == 0x17F ? 's' : c;   // U+017F LATIN SMALL LETTER LONG S folds to s
}
static int is_up(const tok *t, uint32_t c) {   // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
  const int k = cls_of(t, c);
  return ((k & C_L) && !(k & C_LO)) || (k & C_M);
}
static int is_lo(const tok *t, uint32_t c) {   // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
  const int k = cls_of(t, c);
  return ((k & C_L) && !(k & C_UP)) || (k & C_M);
}
static int is_pre(const tok *t, uint32_t c) { return c != '\r' && c != '\n' && !(cls_of(t, c) & (C_L | C_N)); }
static int is_p(const tok *t, uint32_t c) { return !is_ws(c) && !(cls_of(t, c) & (C_L | C_N)); }

static size_t contraction(const uint32_t *c, size_t n, size_t j) {   // end of (?i:'s|'t|'re|'ve|'m|'ll|'d)? at j
  if (j + 1 >= n || c[j] != '\'') return j;
  const uint32_t c1 = fold(c[j + 1]);
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return j + 2;
  if (j + 2 < n) {
    const uint32_t c2 = fold(c[j + 2]);
    if (((c1 == 'r' || c1 == 'v') && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return j + 3;
  }
  return j;
}

// A from s (the prefix already taken): the up run is greedy, then gives back code points until a lower one follows. The
// classes share Lm, Lo and M, so "the last code point of the up run that is also lower" is where the lower run can start.
static size_t alt_a(const tok *t, const uint32_t *c, size_t n, size_t s) {
  size_t u = s, k;
  while (u < n && is_up(t, c[u])) u++;
  if (u < n && is_lo(t, c[u])) k = u;
  else {
    for (k = u; k > s && !is_lo(t, c[k - 1]); k--) {}
    if (k == s) return 0;
    k--;
  }
  size_t j = k + 1;
  while (j < n && is_lo(t, c[j])) j++;
  return contraction(c, n, j);
}
static size_t alt_b(const tok *t, const uint32_t *c, size_t n, size_t s) {
  if (s >= n || !is_up(t, c[s])) return 0;
  size_t j = s + 1;
  while (j < n && is_up(t, c[j])) j++;
  while (j < n && is_lo(t, c[j])) j++;
  return contraction(c, n, j);
}

static size_t split_at(const tok *t, const uint32_t *c, size_t n, size_t i) {
  const uint32_t c0 = c[i];
  const int pre = is_pre(t, c0) && i + 1 < n;
  size_t j;
  if ((pre && (j = alt_a(t, c, n, i + 1))) || (j = alt_a(t, c, n, i))) return j;
  if ((pre && (j = alt_b(t, c, n, i + 1))) || (j = alt_b(t, c, n, i))) return j;
  if (cls_of(t, c0) & C_N) {
    for (j = i + 1; j < n && j < i + 3 && (cls_of(t, c[j]) & C_N); j++) {}
    return j;
  }
  size_t st = (size_t)-1;
  if (c0 == ' ' && i + 1 < n && is_p(t, c[i + 1])) st = i + 1;
  else if (is_p(t, c0)) st = i;
  if (st != (size_t)-1) {
    for (j = st; j < n && is_p(t, c[j]); j++) {}
    while (j < n && (c[j] == '\r' || c[j] == '\n' || c[j] == '/')) j++;
    return j;
  }
  size_t w, last = (size_t)-1;   // c0 is white space
  for (w = i; w < n && is_ws(c[w]); w++)
    if (c[w] == '\r' || c[w] == '\n') last = w;
  if (last != (size_t)-1) return last + 1;
  if (w == n) return n;
  if (w - i >= 2) return w - 1;
  return w;
}

#endif
