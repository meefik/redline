#include "tok.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { C_L = 1, C_M = 2, C_N = 4 };

typedef struct {
  const int32_t *a;
  size_t n;   // triples
} tri;

struct tok {
  tri cls, ccc, dec_idx, comp;
  const int32_t *dec_data;
  int nvocab, nbase;
  uint8_t *pool;
  uint32_t *poff;      // nvocab + 1 offsets into pool
  uint32_t *vh;        // bytes -> id + 1, open addressing, base ids only
  size_t vhmask;
  int32_t byte_id[256];
  uint64_t *mkey;      // (left << 32 | right) + 1; 0 = empty
  uint32_t *mrank, *mid;
  size_t mmask;
  int32_t *added;
  int nadded;
  uint8_t *special;    // per id: 1 = special
};

// ---------------------------------------------------------------------------------------------------- small helpers
static uint64_t fnv(const uint8_t *p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

static void ids_push(ids *a, int32_t x) {
  if (a->n == a->cap) {
    a->cap = a->cap ? a->cap * 2 : 256;
    a->v = realloc(a->v, a->cap * sizeof *a->v);
    if (!a->v) abort();
  }
  a->v[a->n++] = x;
}
void ids_free(ids *a) {
  free(a->v);
  memset(a, 0, sizeof *a);
}

static int64_t tri_find(tri t, int32_t cp) {   // index of the triple whose [lo, hi] holds cp, or -1
  size_t lo = 0, hi = t.n;
  while (lo < hi) {
    size_t m = (lo + hi) / 2;
    if (cp < t.a[3 * m]) hi = m;
    else if (cp > t.a[3 * m + 1]) lo = m + 1;
    else return (int64_t)m;
  }
  return -1;
}
static int cls_of(const tok *t, uint32_t cp) {
  int64_t i = tri_find(t->cls, (int32_t)cp);
  return i < 0 ? 0 : t->cls.a[3 * i + 2];
}
static int ccc_of(const tok *t, uint32_t cp) {
  if (cp < 0x300) return 0;
  int64_t i = tri_find(t->ccc, (int32_t)cp);
  return i < 0 ? 0 : t->ccc.a[3 * i + 2];
}
// Unicode White_Space
static int is_ws(uint32_t c) {
  return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A)
         || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// The model's tokenizer (models/<model>/tok_model.h): TOK_NFC (NFC-normalize the text), TOK_IGNORE_MERGES (a whole-word vocabulary
// entry wins over the merges), and the split pattern (split_at).
#include "tok_model.h"

// ---------------------------------------------------------------------------------------------------- UTF-8
// Decodes strictly (no overlongs, surrogates or > U+10FFFF). Returns the code point count or -1.
static int64_t utf8_decode(const uint8_t *s, size_t n, uint32_t *cp, uint32_t *off) {
  size_t i = 0, k = 0;
  while (i < n) {
    uint32_t c = s[i], len, min;
    if (c < 0x80) { len = 1; min = 0; }
    else if (c >= 0xC2 && c < 0xE0) { len = 2; c &= 0x1F; min = 0x80; }
    else if (c >= 0xE0 && c < 0xF0) { len = 3; c &= 0x0F; min = 0x800; }
    else if (c >= 0xF0 && c < 0xF5) { len = 4; c &= 0x07; min = 0x10000; }
    else return -1;
    if (i + len > n) return -1;
    for (uint32_t j = 1; j < len; j++) {
      if ((s[i + j] & 0xC0) != 0x80) return -1;
      c = (c << 6) | (s[i + j] & 0x3F);
    }
    if (c < min || c > 0x10FFFF || (c >= 0xD800 && c < 0xE000)) return -1;
    if (cp) cp[k] = c;
    if (off) off[k] = (uint32_t)i;
    k++;
    i += len;
  }
  if (off) off[k] = (uint32_t)n;
  return (int64_t)k;
}
static size_t utf8_put(uint8_t *o, uint32_t c) {
  if (c < 0x80) { o[0] = (uint8_t)c; return 1; }
  if (c < 0x800) { o[0] = 0xC0 | (c >> 6); o[1] = 0x80 | (c & 63); return 2; }
  if (c < 0x10000) { o[0] = 0xE0 | (c >> 12); o[1] = 0x80 | ((c >> 6) & 63); o[2] = 0x80 | (c & 63); return 3; }
  o[0] = 0xF0 | (c >> 18); o[1] = 0x80 | ((c >> 12) & 63); o[2] = 0x80 | ((c >> 6) & 63); o[3] = 0x80 | (c & 63);
  return 4;
}

// ---------------------------------------------------------------------------------------------------- NFC
enum { SB = 0xAC00, LB = 0x1100, VB = 0x1161, TB = 0x11A7, LC = 19, VC = 21, TC = 28, NC = VC * TC, SC = LC * NC };

typedef struct {
  uint32_t *v;
  size_t n, cap;
} u32v;
static void u32_push(u32v *a, uint32_t x) {
  if (a->n == a->cap) {
    a->cap = a->cap ? a->cap * 2 : 256;
    a->v = realloc(a->v, a->cap * sizeof *a->v);
    if (!a->v) abort();
  }
  a->v[a->n++] = x;
}

static void decompose(const tok *t, uint32_t c, u32v *out) {
  if (c < 0xC0) { u32_push(out, c); return; }
  if (c >= SB && c < SB + SC) {
    uint32_t s = c - SB;
    u32_push(out, LB + s / NC);
    u32_push(out, VB + (s % NC) / TC);
    if (s % TC) u32_push(out, TB + s % TC);
    return;
  }
  size_t lo = 0, hi = t->dec_idx.n;
  while (lo < hi) {
    size_t m = (lo + hi) / 2;
    int32_t k = t->dec_idx.a[3 * m];
    if ((int32_t)c < k) hi = m;
    else if ((int32_t)c > k) lo = m + 1;
    else {
      for (int32_t j = 0; j < t->dec_idx.a[3 * m + 2]; j++) u32_push(out, (uint32_t)t->dec_data[t->dec_idx.a[3 * m + 1] + j]);
      return;
    }
  }
  u32_push(out, c);
}

static uint32_t compose2(const tok *t, uint32_t a, uint32_t b) {
  if (a >= LB && a < LB + LC && b >= VB && b < VB + VC) return SB + ((a - LB) * VC + (b - VB)) * TC;
  if (a >= SB && a < SB + SC && (a - SB) % TC == 0 && b > TB && b < TB + TC) return a + (b - TB);
  size_t lo = 0, hi = t->comp.n;
  while (lo < hi) {
    size_t m = (lo + hi) / 2;
    int32_t x = t->comp.a[3 * m], y = t->comp.a[3 * m + 1];
    if ((int32_t)a < x || ((int32_t)a == x && (int32_t)b < y)) hi = m;
    else if ((int32_t)a > x || (int32_t)b > y) lo = m + 1;
    else return (uint32_t)t->comp.a[3 * m + 2];
  }
  return 0;
}

static int by_u64(const void *a, const void *b) {
  const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
  return (x > y) - (x < y);
}

// Code points in, NFC code points out (appended to `out`, which the caller clears).
static void nfc(const tok *t, const uint32_t *in, size_t n, u32v *tmp, u32v *out) {
  tmp->n = 0;
  for (size_t i = 0; i < n; i++) decompose(t, in[i], tmp);
  // canonical ordering: a stable sort of each run of non-starters by ccc. A request chooses the run's length: n log n.
  for (size_t i = 0, j; i < tmp->n; i = j) {
    for (j = i; j < tmp->n && ccc_of(t, tmp->v[j]); j++) {
    }
    if (j - i > 1) {
      uint64_t *key = malloc((j - i) * sizeof *key);   // ccc, place, code point (21 bits)
      if (!key) abort();
      for (size_t k = i; k < j; k++) key[k - i] = (uint64_t)ccc_of(t, tmp->v[k]) << 53 | (uint64_t)(k - i) << 21 | tmp->v[k];
      qsort(key, j - i, sizeof *key, by_u64);
      for (size_t k = i; k < j; k++) tmp->v[k] = (uint32_t)(key[k - i] & 0x1FFFFF);
      free(key);
    }
    if (j == i) j++;
  }
  int64_t starter = -1;
  int lastcc = 0;
  for (size_t i = 0; i < tmp->n; i++) {
    uint32_t c = tmp->v[i];
    int cc = ccc_of(t, c);
    if (starter >= 0) {
      int blocked = ((int64_t)out->n - 1 != starter) && lastcc >= cc;
      if (!blocked) {
        uint32_t m = compose2(t, out->v[starter], c);
        if (m) {
          out->v[starter] = m;
          continue;
        }
      }
    }
    if (!cc) starter = (int64_t)out->n;
    u32_push(out, c);
    lastcc = cc;
  }
}

// ---------------------------------------------------------------------------------------------------- BPE
typedef struct {
  uint32_t rank;
  int32_t pos, l, r;
} hent;

static int heap_less(hent a, hent b) { return a.rank != b.rank ? a.rank < b.rank : a.pos < b.pos; }
static void heap_push(hent *h, size_t *n, hent e) {
  size_t i = (*n)++;
  while (i) {
    size_t p = (i - 1) / 2;
    if (!heap_less(e, h[p])) break;
    h[i] = h[p];
    i = p;
  }
  h[i] = e;
}
static hent heap_pop(hent *h, size_t *n) {
  hent top = h[0], e = h[--*n];
  size_t i = 0;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= *n) break;
    if (c + 1 < *n && heap_less(h[c + 1], h[c])) c++;
    if (!heap_less(h[c], e)) break;
    h[i] = h[c];
    i = c;
  }
  if (*n) h[i] = e;
  return top;
}

static int merge_find(const tok *t, int32_t l, int32_t r, uint32_t *rank, uint32_t *id) {
  uint64_t key = (((uint64_t)(uint32_t)l << 32) | (uint32_t)r) + 1;
  size_t i = (size_t)(key * 0x9E3779B97F4A7C15ull >> 20) & t->mmask;
  while (t->mkey[i]) {
    if (t->mkey[i] == key) {
      *rank = t->mrank[i];
      *id = t->mid[i];
      return 1;
    }
    i = (i + 1) & t->mmask;
  }
  return 0;
}

typedef struct {
  int32_t *sym, *prev, *next;
  hent *heap;
  size_t cap;
} bpe_scratch;

static int vh_find(const tok *t, const uint8_t *p, size_t n);

static void bpe_word(const tok *t, const uint8_t *w, size_t n, bpe_scratch *s, ids *out) {
  if (n == 1) {
    ids_push(out, t->byte_id[w[0]]);
    return;
  }
  int whole;
  if (TOK_IGNORE_MERGES && (whole = vh_find(t, w, n)) >= 0) {
    ids_push(out, whole);
    return;
  }
  if (n > s->cap) {
    s->cap = n * 2;
    s->sym = realloc(s->sym, s->cap * sizeof(int32_t));
    s->prev = realloc(s->prev, s->cap * sizeof(int32_t));
    s->next = realloc(s->next, s->cap * sizeof(int32_t));
    s->heap = realloc(s->heap, 2 * s->cap * sizeof(hent));
    if (!s->sym || !s->prev || !s->next || !s->heap) abort();
  }
  size_t hn = 0;
  for (size_t i = 0; i < n; i++) {
    s->sym[i] = t->byte_id[w[i]];
    s->prev[i] = (int32_t)i - 1;
    s->next[i] = i + 1 < n ? (int32_t)i + 1 : -1;
  }
  uint32_t rank, id;
  for (size_t i = 0; i + 1 < n; i++)
    if (merge_find(t, s->sym[i], s->sym[i + 1], &rank, &id)) heap_push(s->heap, &hn, (hent){rank, (int32_t)i, s->sym[i], s->sym[i + 1]});
  while (hn) {
    hent e = heap_pop(s->heap, &hn);
    int32_t p = e.pos, q = s->next[p];
    if (s->sym[p] < 0 || s->sym[p] != e.l || q < 0 || s->sym[q] != e.r) continue;   // stale entry
    merge_find(t, e.l, e.r, &rank, &id);
    s->sym[p] = (int32_t)id;
    s->sym[q] = -1;
    s->next[p] = s->next[q];
    if (s->next[q] >= 0) s->prev[s->next[q]] = p;
    if (s->prev[p] >= 0 && merge_find(t, s->sym[s->prev[p]], s->sym[p], &rank, &id))
      heap_push(s->heap, &hn, (hent){rank, s->prev[p], s->sym[s->prev[p]], s->sym[p]});
    if (s->next[p] >= 0 && merge_find(t, s->sym[p], s->sym[s->next[p]], &rank, &id))
      heap_push(s->heap, &hn, (hent){rank, p, s->sym[p], s->sym[s->next[p]]});
  }
  for (int32_t i = 0; i >= 0; i = s->next[i]) ids_push(out, s->sym[i]);
}

// ---------------------------------------------------------------------------------------------------- encode
static int encode_plain(const tok *t, const uint8_t *s, size_t n, ids *out) {
  if (!n) return 0;
  int ascii = 1;
  for (size_t i = 0; i < n; i++)
    if (s[i] >= 0x80) { ascii = 0; break; }
  uint32_t *cp = malloc((n + 1) * sizeof *cp), *off = malloc((n + 1) * sizeof *off);
  uint8_t *buf = NULL;
  u32v tmp = {0}, norm = {0};
  int rc = 0;
  int64_t k = utf8_decode(s, n, cp, off);
  if (k < 0) { rc = -1; goto done; }
  const uint8_t *text = s;
  if (TOK_NFC && !ascii) {   // ASCII is NFC already
    nfc(t, cp, (size_t)k, &tmp, &norm);
    buf = malloc(norm.n * 4 + 1);
    size_t m = 0;
    for (size_t i = 0; i < norm.n; i++) m += utf8_put(buf + m, norm.v[i]);
    n = m;
    text = buf;
    cp = realloc(cp, (norm.n + 1) * sizeof *cp);
    off = realloc(off, (norm.n + 1) * sizeof *off);
    k = utf8_decode(text, n, cp, off);
  }
  bpe_scratch sc = {0};
  for (size_t i = 0; i < (size_t)k;) {
    size_t j = split_at(t, cp, (size_t)k, i);
    bpe_word(t, text + off[i], off[j] - off[i], &sc, out);
    i = j;
  }
  free(sc.sym); free(sc.prev); free(sc.next); free(sc.heap);
done:
  free(cp); free(off); free(buf); free(tmp.v); free(norm.v);
  return rc;
}

int tok_encode(const tok *t, const char *text, size_t n, ids *out) {
  const uint8_t *s = (const uint8_t *)text;
  size_t start = 0;
  for (size_t i = 0; i < n;) {
    int best = -1;
    size_t bl = 0;
    for (int a = 0; a < t->nadded; a++) {   // leftmost, then longest
      int32_t id = t->added[a];
      size_t len = t->poff[id + 1] - t->poff[id];
      if (len > bl && len <= n - i && s[i] == t->pool[t->poff[id]] && !memcmp(s + i, t->pool + t->poff[id], len)) {
        best = id;
        bl = len;
      }
    }
    if (best < 0) { i++; continue; }
    if (encode_plain(t, s + start, i - start, out)) return -1;
    ids_push(out, best);
    i += bl;
    start = i;
  }
  return encode_plain(t, s + start, n - start, out);
}

int tok_encode_text(const tok *t, const char *text, size_t n, ids *out) { return encode_plain(t, (const uint8_t *)text, n, out); }

// Python's str.isspace (what the template's `|trim` strips): White_Space plus U+001C..U+001F
static int py_space(uint32_t c) { return is_ws(c) || (c >= 0x1C && c <= 0x1F); }

void tok_trim(const char *s, size_t n, const char **out, size_t *outn) {
  // Jinja |trim = Python str.strip() on code points; invalid UTF-8 is left for tok_encode to reject
  uint32_t cp;
  size_t a = 0, b = n;
  while (a < b) {
    uint8_t c0 = (uint8_t)s[a];
    size_t len = c0 < 0x80 ? 1 : c0 < 0xE0 ? 2 : c0 < 0xF0 ? 3 : 4;
    if (a + len > b || utf8_decode((const uint8_t *)s + a, len, &cp, NULL) != 1 || !py_space(cp)) break;
    a += len;
  }
  while (b > a) {
    size_t st = b - 1;
    while (st > a && ((uint8_t)s[st] & 0xC0) == 0x80) st--;
    if (utf8_decode((const uint8_t *)s + st, b - st, &cp, NULL) != 1 || !py_space(cp)) break;
    b = st;
  }
  *out = s + a;
  *outn = b - a;
}

size_t tok_piece(const tok *t, int32_t id, const uint8_t **p) {
  if (id < 0 || id >= t->nvocab) { *p = NULL; return 0; }
  *p = t->pool + t->poff[id];
  return t->poff[id + 1] - t->poff[id];
}
int tok_count(const tok *t) { return t->nvocab; }
int tok_is_special(const tok *t, int32_t id) { return id >= 0 && id < t->nvocab && t->special[id]; }

// ---------------------------------------------------------------------------------------------------- load
static int bad(char *err, size_t n, const char *what) {
  snprintf(err, n, "tokenizer: %s", what);
  return -1;
}

static int load_tri(const red *r, const char *name, tri *t, char *err, size_t errn) {
  const red_ent *e = red_find(r, name);
  if (!e || e->dtype != RED_I32 || e->nbytes % 12) return bad(err, errn, name);
  t->a = red_data(r, e);
  t->n = e->nbytes / 12;
  return 0;
}

// GPT-2 byte-level alphabet: code point -> byte (or -1)
static int unbyte(uint32_t cp) {
  if ((cp >= 33 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) return (int)cp;
  if (cp < 256 || cp > 256 + 67) return -1;
  int n = (int)cp - 256;
  for (int b = 0; b < 256; b++) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) continue;
    if (n-- == 0) return b;
  }
  return -1;
}

#define PIECE_MAX 1024   // longest byte-level token string (UTF-8 bytes) the loader accepts; the vocabulary's longest is 256
static int piece_bytes(const uint8_t *s, size_t n, uint8_t *out, size_t *m) {   // byte-level string -> raw bytes
  uint32_t cp[PIECE_MAX];
  if (n > PIECE_MAX) return -1;
  int64_t k = utf8_decode(s, n, cp, NULL);
  if (k < 0) return -1;
  for (int64_t i = 0; i < k; i++) {
    int b = unbyte(cp[i]);
    if (b < 0) return -1;
    out[i] = (uint8_t)b;
  }
  *m = (size_t)k;
  return 0;
}

static int vh_find(const tok *t, const uint8_t *p, size_t n) {   // id or -1
  size_t i = fnv(p, n) & t->vhmask;
  while (t->vh[i]) {
    int id = (int)t->vh[i] - 1;
    if (t->poff[id + 1] - t->poff[id] == n && !memcmp(t->pool + t->poff[id], p, n)) return id;
    i = (i + 1) & t->vhmask;
  }
  return -1;
}

tok *tok_load(const red *r, char *err, size_t errn) {
  tok *t = calloc(1, sizeof *t);
  err[0] = 0;
  const red_ent *ev = red_find(r, "tok.vocab"), *em = red_find(r, "tok.merges"), *es = red_find(r, "tok.special"),
                *ea = red_find(r, "tok.added"), *ed = red_find(r, "tok.dec_data");
  if (!ev || !em || !es || !ea || es->dtype != RED_I32 || ea->dtype != RED_I32
      || load_tri(r, "tok.cls", &t->cls, err, errn)
      || (TOK_NFC && (!ed || ed->dtype != RED_I32 || load_tri(r, "tok.ccc", &t->ccc, err, errn)
                      || load_tri(r, "tok.dec_idx", &t->dec_idx, err, errn) || load_tri(r, "tok.comp", &t->comp, err, errn)))) {
    if (!err[0]) bad(err, errn, "tensor missing from the weights file");
    free(t);
    return NULL;
  }
  if (TOK_NFC) {
    t->dec_data = red_data(r, ed);
    for (size_t i = 0; i < t->dec_idx.n; i++) {   // decompose() reads where the index points
      const int32_t at = t->dec_idx.a[3 * i + 1], n = t->dec_idx.a[3 * i + 2];
      if (at < 0 || n < 0 || (uint64_t)at + (uint64_t)n > ed->nbytes / 4) {
        bad(err, errn, "a decomposition is outside tok.dec_data");
        free(t);
        return NULL;
      }
    }
  }
  const uint8_t *vb = red_data(r, ev);
  const size_t vn = ev->nbytes;
  for (size_t i = 0; i < vn; i++) t->nvocab += vb[i] == '\n';
  t->nvocab++;
  t->nadded = (int)(ea->nbytes / 4);
  t->added = malloc(ea->nbytes + 4);
  memcpy(t->added, red_data(r, ea), ea->nbytes);
  for (int a = 0; a < t->nadded; a++)   // an id indexes poff; the first also bounds the base vocabulary
    if (t->added[a] < 0 || t->added[a] >= t->nvocab) {
      bad(err, errn, "an added token's id is outside the vocabulary");
      free(t->added);
      free(t);
      return NULL;
    }
  t->nbase = t->nadded ? t->added[0] : t->nvocab;
  t->special = calloc((size_t)t->nvocab, 1);
  const int32_t *sp = red_data(r, es);
  for (size_t i = 0; i < es->nbytes / 4; i++)
    if (sp[i] >= 0 && sp[i] < t->nvocab) t->special[sp[i]] = 1;
  // pieces: base tokens are stored as raw bytes, added tokens verbatim
  t->pool = malloc(vn + 1);
  t->poff = malloc(((size_t)t->nvocab + 1) * sizeof(uint32_t));
  size_t pos = 0, line = 0, ls = 0;
  for (size_t i = 0; i <= vn; i++) {
    if (i < vn && vb[i] != '\n') continue;
    t->poff[line] = (uint32_t)pos;
    int is_added = (int)line >= t->nbase && t->nadded;
    if (is_added) {
      memcpy(t->pool + pos, vb + ls, i - ls);
      pos += i - ls;
    } else {
      size_t m = 0;
      if (i > ls && piece_bytes(vb + ls, i - ls, t->pool + pos, &m)) {
        snprintf(err, errn, "tokenizer: vocabulary line %zu is not in the byte-level alphabet", line);
        tok_free(t);
        return NULL;
      }
      pos += m;
    }
    line++;
    ls = i + 1;
  }
  t->poff[line] = (uint32_t)pos;
  size_t cap = 1;
  while (cap < 2 * (size_t)t->nbase) cap <<= 1;
  t->vhmask = cap - 1;
  t->vh = calloc(cap, sizeof(uint32_t));
  for (int id = 0; id < t->nbase; id++) {
    size_t n = t->poff[id + 1] - t->poff[id];
    if (!n) continue;
    size_t i = fnv(t->pool + t->poff[id], n) & t->vhmask;
    while (t->vh[i]) i = (i + 1) & t->vhmask;
    t->vh[i] = (uint32_t)id + 1;
  }
  for (int b = 0; b < 256; b++) {
    uint8_t x = (uint8_t)b;
    t->byte_id[b] = vh_find(t, &x, 1);
    if (t->byte_id[b] < 0) {
      bad(err, errn, "a single byte has no token");
      tok_free(t);
      return NULL;
    }
  }
  // merges
  const uint8_t *mb = red_data(r, em);
  size_t nm = 0;
  for (size_t i = 0; i < em->nbytes; i++) nm += mb[i] == '\n';
  nm += em->nbytes ? 1 : 0;
  size_t mc = 1;
  while (mc < 2 * nm + 2) mc <<= 1;
  t->mmask = mc - 1;
  t->mkey = calloc(mc, sizeof(uint64_t));
  t->mrank = malloc(mc * sizeof(uint32_t));
  t->mid = malloc(mc * sizeof(uint32_t));
  size_t rank = 0;
  for (size_t i = 0, s = 0; i <= em->nbytes && rank < nm; i++) {
    if (i < em->nbytes && mb[i] != '\n') continue;
    const uint8_t *sp1 = memchr(mb + s, ' ', i - s);
    uint8_t a[PIECE_MAX], b[PIECE_MAX], ab[2 * PIECE_MAX];
    size_t la, lb;
    if (!sp1 || piece_bytes(mb + s, (size_t)(sp1 - (mb + s)), a, &la) || piece_bytes(sp1 + 1, (size_t)(mb + i - sp1 - 1), b, &lb)) {
      snprintf(err, errn, "tokenizer: bad merge line %zu", rank);
      tok_free(t);
      return NULL;
    }
    memcpy(ab, a, la);
    memcpy(ab + la, b, lb);
    int ia = vh_find(t, a, la), ib = vh_find(t, b, lb), iab = vh_find(t, ab, la + lb);
    if (ia < 0 || ib < 0 || iab < 0) {
      snprintf(err, errn, "tokenizer: merge %zu names a token that is not in the vocabulary", rank);
      tok_free(t);
      return NULL;
    }
    uint64_t key = (((uint64_t)(uint32_t)ia << 32) | (uint32_t)ib) + 1;
    size_t h = (size_t)(key * 0x9E3779B97F4A7C15ull >> 20) & t->mmask;
    int dup = 0;
    while (t->mkey[h]) {
      if (t->mkey[h] == key) { dup = 1; break; }   // the first (lowest-rank) merge of a pair wins
      h = (h + 1) & t->mmask;
    }
    if (!dup) {
      t->mkey[h] = key;
      t->mrank[h] = (uint32_t)rank;
      t->mid[h] = (uint32_t)iab;
    }
    rank++;
    s = i + 1;
  }
  return t;
}

void tok_free(tok *t) {
  if (!t) return;
  free(t->pool); free(t->poff); free(t->vh); free(t->mkey); free(t->mrank); free(t->mid); free(t->added); free(t->special);
  free(t);
}
