#define _GNU_SOURCE
#include "json.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_DEPTH 64

typedef struct {
  const char *s;
  size_t n, i;
  char *err;
  size_t errn;
} P;

static void *fail(P *p, const char *what) {
  if (p->err) snprintf(p->err, p->errn, "invalid JSON at byte %zu: %s", p->i, what);
  return NULL;
}

static void ws(P *p) {
  while (p->i < p->n && (p->s[p->i] == ' ' || p->s[p->i] == '\t' || p->s[p->i] == '\n' || p->s[p->i] == '\r')) p->i++;
}

static jv *mk(jtype t) {
  jv *v = calloc(1, sizeof *v);
  if (v) v->t = t;
  return v;
}

void json_free(jv *v) {
  if (!v) return;
  if (v->t == J_STR || v->t == J_NUM) free(v->s);
  if (v->t == J_ARR || v->t == J_OBJ) {
    for (size_t i = 0; i < v->n; i++) {
      json_free(v->v[i]);
      if (v->t == J_OBJ) free(v->k[i]);
    }
    free(v->v);
    free(v->k);
  }
  free(v);
}

const jv *jo_get(const jv *o, const char *key) {
  if (!o || o->t != J_OBJ) return NULL;
  for (size_t i = o->n; i-- > 0;)
    if (!strcmp(o->k[i], key)) return o->v[i];
  return NULL;
}

static int by_key(const void *a, const void *b) {
  const jo_item *x = a, *y = b;
  const int c = strcmp(x->k, y->k);
  return c ? c : (x->at > y->at) - (x->at < y->at);
}
static int by_place(const void *a, const void *b) {
  const jo_item *x = a, *y = b;
  return (x->at > y->at) - (x->at < y->at);
}

void jo_sort(jo_item *a, size_t n) {
  if (n) qsort(a, n, sizeof *a, by_key);
}

size_t jo_find(const jo_item *a, size_t n, const char *k) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (strcmp(a[mid].k, k) < 0) lo = mid + 1;
    else hi = mid;
  }
  return lo < n && !strcmp(a[lo].k, k) ? lo : n;
}

size_t jo_items(const jv *o, jo_item *out, int sorted) {
  for (size_t i = 0; i < o->n; i++) out[i] = (jo_item){o->k[i], o->v[i], i};
  qsort(out, o->n, sizeof *out, by_key);
  size_t n = 0;
  for (size_t i = 0; i < o->n; i++)   // a run of one key: the first one's place, the last one's value
    if (n && !strcmp(out[n - 1].k, out[i].k)) out[n - 1].v = out[i].v;
    else out[n++] = out[i];
  if (!sorted) qsort(out, n, sizeof *out, by_place);
  return n;
}

// strict UTF-8 (no overlongs, no surrogates, <= U+10FFFF); returns the sequence length or 0
static int utf8_len(const unsigned char *s, size_t n) {
  if (s[0] < 0x80) return 1;
  if (s[0] >= 0xC2 && s[0] <= 0xDF) return n >= 2 && (s[1] & 0xC0) == 0x80 ? 2 : 0;
  if (s[0] >= 0xE0 && s[0] <= 0xEF) {
    if (n < 3 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
    if (s[0] == 0xE0 && s[1] < 0xA0) return 0;
    if (s[0] == 0xED && s[1] >= 0xA0) return 0;
    return 3;
  }
  if (s[0] >= 0xF0 && s[0] <= 0xF4) {
    if (n < 4 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return 0;
    if (s[0] == 0xF0 && s[1] < 0x90) return 0;
    if (s[0] == 0xF4 && s[1] >= 0x90) return 0;
    return 4;
  }
  return 0;
}

static int hex4(const char *s, unsigned *out) {
  unsigned v = 0;
  for (int i = 0; i < 4; i++) {
    char c = s[i];
    v <<= 4;
    if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
    else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
    else return 0;
  }
  *out = v;
  return 1;
}

static int put_utf8(char *w, unsigned cp) {
  if (cp < 0x80) { w[0] = (char)cp; return 1; }
  if (cp < 0x800) { w[0] = (char)(0xC0 | cp >> 6); w[1] = (char)(0x80 | (cp & 63)); return 2; }
  if (cp < 0x10000) { w[0] = (char)(0xE0 | cp >> 12); w[1] = (char)(0x80 | (cp >> 6 & 63)); w[2] = (char)(0x80 | (cp & 63)); return 3; }
  w[0] = (char)(0xF0 | cp >> 18); w[1] = (char)(0x80 | (cp >> 12 & 63)); w[2] = (char)(0x80 | (cp >> 6 & 63)); w[3] = (char)(0x80 | (cp & 63));
  return 4;
}

// parses a string literal at p->i (on the opening quote); returns malloc'ed decoded bytes
static char *pstr(P *p, size_t *len) {
  p->i++;
  size_t start = p->i;
  char *out = malloc(p->n - start + 1), *w = out;   // decoded text is never longer than the source
  if (!out) return fail(p, "out of memory");
  for (;;) {
    if (p->i >= p->n) { free(out); return fail(p, "unterminated string"); }
    unsigned char c = (unsigned char)p->s[p->i];
    if (c == '"') { p->i++; break; }
    if (c < 0x20) { free(out); return fail(p, "control character in string"); }
    if (c == '\\') {
      if (p->i + 1 >= p->n) { free(out); return fail(p, "unterminated escape"); }
      char e = p->s[p->i + 1];
      p->i += 2;
      switch (e) {
        case '"': *w++ = '"'; break;
        case '\\': *w++ = '\\'; break;
        case '/': *w++ = '/'; break;
        case 'b': *w++ = '\b'; break;
        case 'f': *w++ = '\f'; break;
        case 'n': *w++ = '\n'; break;
        case 'r': *w++ = '\r'; break;
        case 't': *w++ = '\t'; break;
        case 'u': {
          unsigned cp;
          if (p->i + 4 > p->n || !hex4(p->s + p->i, &cp)) { free(out); return fail(p, "bad \\u escape"); }
          p->i += 4;
          if (cp >= 0xD800 && cp < 0xDC00) {
            unsigned lo;
            if (p->i + 6 > p->n || p->s[p->i] != '\\' || p->s[p->i + 1] != 'u' || !hex4(p->s + p->i + 2, &lo) || lo < 0xDC00 || lo > 0xDFFF) {
              free(out);
              return fail(p, "unpaired surrogate");
            }
            p->i += 6;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            free(out);
            return fail(p, "unpaired surrogate");
          }
          w += put_utf8(w, cp);
          break;
        }
        default: free(out); return fail(p, "bad escape");
      }
      continue;
    }
    int k = utf8_len((const unsigned char *)p->s + p->i, p->n - p->i);
    if (!k) { free(out); return fail(p, "invalid UTF-8"); }
    memcpy(w, p->s + p->i, (size_t)k);
    w += k;
    p->i += (size_t)k;
  }
  *w = 0;
  *len = (size_t)(w - out);
  // give back the rest: kept, every string of a large request would hold the whole remainder of its body until the request ends
  char *fit = realloc(out, *len + 1);
  return fit ? fit : out;
}

static jv *pval(P *p, int depth);

static jv *pnum(P *p) {
  size_t a = p->i;
  int is_int = 1;
  if (p->i < p->n && p->s[p->i] == '-') p->i++;
  if (p->i >= p->n) return fail(p, "bad number");
  if (p->s[p->i] == '0') p->i++;
  else if (p->s[p->i] >= '1' && p->s[p->i] <= '9') while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
  else return fail(p, "bad number");
  if (p->i < p->n && p->s[p->i] == '.') {
    is_int = 0;
    p->i++;
    size_t d = p->i;
    while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
    if (p->i == d) return fail(p, "bad number");
  }
  if (p->i < p->n && (p->s[p->i] == 'e' || p->s[p->i] == 'E')) {
    is_int = 0;
    p->i++;
    if (p->i < p->n && (p->s[p->i] == '+' || p->s[p->i] == '-')) p->i++;
    size_t d = p->i;
    while (p->i < p->n && p->s[p->i] >= '0' && p->s[p->i] <= '9') p->i++;
    if (p->i == d) return fail(p, "bad number");
  }
  jv *v = mk(J_NUM);
  if (!v) return fail(p, "out of memory");
  v->s = strndup(p->s + a, p->i - a);
  v->is_int = is_int;
  v->num = strtod(v->s, NULL);
  if (!isfinite(v->num)) { json_free(v); return fail(p, "number out of range"); }
  return v;
}

static jv *pval(P *p, int depth) {
  if (depth > MAX_DEPTH) return fail(p, "nesting too deep");
  ws(p);
  if (p->i >= p->n) return fail(p, "unexpected end");
  char c = p->s[p->i];
  if (c == '{' || c == '[') {
    const int obj = c == '{';
    jv *v = mk(obj ? J_OBJ : J_ARR);
    if (!v) return fail(p, "out of memory");
    size_t cap = 0;
    p->i++;
    ws(p);
    if (p->i < p->n && p->s[p->i] == (obj ? '}' : ']')) { p->i++; return v; }
    for (;;) {
      ws(p);
      char *key = NULL;
      if (obj) {
        if (p->i >= p->n || p->s[p->i] != '"') { json_free(v); return fail(p, "object key expected"); }
        size_t kl;
        key = pstr(p, &kl);
        if (!key) { json_free(v); return NULL; }
        ws(p);
        if (p->i >= p->n || p->s[p->i] != ':') { free(key); json_free(v); return fail(p, "':' expected"); }
        p->i++;
      }
      jv *e = pval(p, depth + 1);
      if (!e) { free(key); json_free(v); return NULL; }
      if (v->n == cap) {
        cap = cap ? cap * 2 : 8;
        v->v = realloc(v->v, cap * sizeof *v->v);
        if (obj) v->k = realloc(v->k, cap * sizeof *v->k);
      }
      v->v[v->n] = e;
      if (obj) v->k[v->n] = key;
      v->n++;
      ws(p);
      if (p->i < p->n && p->s[p->i] == ',') { p->i++; continue; }
      if (p->i < p->n && p->s[p->i] == (obj ? '}' : ']')) { p->i++; return v; }
      json_free(v);
      return fail(p, obj ? "',' or '}' expected" : "',' or ']' expected");
    }
  }
  if (c == '"') {
    jv *v = mk(J_STR);
    if (!v) return fail(p, "out of memory");
    v->s = pstr(p, &v->n);
    if (!v->s) { free(v); return NULL; }
    return v;
  }
  if (c == '-' || (c >= '0' && c <= '9')) return pnum(p);
  if (p->n - p->i >= 4 && !memcmp(p->s + p->i, "true", 4)) { p->i += 4; jv *v = mk(J_BOOL); if (v) v->b = 1; return v; }
  if (p->n - p->i >= 5 && !memcmp(p->s + p->i, "false", 5)) { p->i += 5; return mk(J_BOOL); }
  if (p->n - p->i >= 4 && !memcmp(p->s + p->i, "null", 4)) { p->i += 4; return mk(J_NULL); }
  return fail(p, "unexpected character");
}

jv *json_parse(const char *s, size_t n, char *err, size_t errn) {
  P p = {s, n, 0, err, errn};
  jv *v = pval(&p, 0);
  if (!v) return NULL;
  ws(&p);
  if (p.i != n) { json_free(v); return fail(&p, "trailing data"); }
  return v;
}

// ---------------------------------------------------------------------------------------------------- writer
static void jb_reserve(jbuf *b, size_t add) {
  if (b->n + add + 1 <= b->cap) return;
  size_t cap = b->cap ? b->cap : 256;
  while (cap < b->n + add + 1) cap *= 2;
  b->p = realloc(b->p, cap);
  if (!b->p) {   // no caller can go on without the bytes: say why, rather than fault on a null pointer
    fprintf(stderr, "redline: out of memory (%zu bytes)\n", cap);
    abort();
  }
  b->cap = cap;
}
void jb_put(jbuf *b, const char *s, size_t n) {
  jb_reserve(b, n);
  memcpy(b->p + b->n, s, n);
  b->n += n;
  b->p[b->n] = 0;
}
void jb_puts(jbuf *b, const char *s) { jb_put(b, s, strlen(s)); }
void jb_putc(jbuf *b, char c) { jb_put(b, &c, 1); }
void jb_printf(jbuf *b, const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  char tmp[512];
  int k = vsnprintf(tmp, sizeof tmp, fmt, ap);
  va_end(ap);
  if (k < (int)sizeof tmp) { jb_put(b, tmp, (size_t)k); return; }
  char *big = malloc((size_t)k + 1);
  va_start(ap, fmt);
  vsnprintf(big, (size_t)k + 1, fmt, ap);
  va_end(ap);
  jb_put(b, big, (size_t)k);
  free(big);
}
void jb_free(jbuf *b) {
  free(b->p);
  memset(b, 0, sizeof *b);
}

void jb_str(jbuf *b, const char *s, size_t n) {
  jb_putc(b, '"');
  size_t run = 0;
  for (size_t i = 0; i <= n; i++) {
    unsigned char c = i < n ? (unsigned char)s[i] : 0;
    int esc = i < n && (c < 0x20 || c == '"' || c == '\\');
    if (i < n && !esc) continue;
    jb_put(b, s + run, i - run);
    run = i + 1;
    if (i == n) break;
    switch (c) {
      case '"': jb_puts(b, "\\\""); break;
      case '\\': jb_puts(b, "\\\\"); break;
      case '\n': jb_puts(b, "\\n"); break;
      case '\r': jb_puts(b, "\\r"); break;
      case '\t': jb_puts(b, "\\t"); break;
      case '\b': jb_puts(b, "\\b"); break;
      case '\f': jb_puts(b, "\\f"); break;
      default: jb_printf(b, "\\u%04x", c);
    }
  }
  jb_putc(b, '"');
}

// Python's float repr: the shortest digits that round-trip, positional for -4 <= exp10 < 16, else d.ddde+XX
static void put_double(jbuf *b, double x) {
  if (x == 0) { jb_puts(b, signbit(x) ? "-0.0" : "0.0"); return; }
  char e[40];
  int p = 1;
  for (; p <= 17; p++) {
    snprintf(e, sizeof e, "%.*e", p - 1, x);
    if (strtod(e, NULL) == x) break;
  }
  char digits[24];
  int nd = 0, neg = e[0] == '-';
  const char *q = e + neg;
  for (; *q && *q != 'e'; q++)
    if (*q != '.') digits[nd++] = *q;
  while (nd > 1 && digits[nd - 1] == '0') nd--;
  const int ex = atoi(q + 1);
  if (neg) jb_putc(b, '-');
  if (ex >= -4 && ex < 16) {
    if (ex < 0) {
      jb_puts(b, "0.");
      for (int i = 0; i < -ex - 1; i++) jb_putc(b, '0');
      jb_put(b, digits, (size_t)nd);
    } else if (nd <= ex + 1) {
      jb_put(b, digits, (size_t)nd);
      for (int i = nd; i < ex + 1; i++) jb_putc(b, '0');
      jb_puts(b, ".0");
    } else {
      jb_put(b, digits, (size_t)ex + 1);
      jb_putc(b, '.');
      jb_put(b, digits + ex + 1, (size_t)(nd - ex - 1));
    }
  } else {
    jb_putc(b, digits[0]);
    if (nd > 1) {
      jb_putc(b, '.');
      jb_put(b, digits + 1, (size_t)nd - 1);
    }
    jb_printf(b, "e%c%02d", ex < 0 ? '-' : '+', abs(ex));
  }
}

void jb_dumps(jbuf *b, const jv *v) { jb_dumps_with(b, v, 0, 0); }

void jb_dumps_with(jbuf *b, const jv *v, int compact, int sort_keys) {
  const char *item = compact ? "," : ", ", *colon = compact ? ":" : ": ";
  switch (v->t) {
    case J_NULL: jb_puts(b, "null"); break;
    case J_BOOL: jb_puts(b, v->b ? "true" : "false"); break;
    case J_NUM:
      if (v->is_int) jb_puts(b, !strcmp(v->s, "-0") ? "0" : v->s);
      else put_double(b, v->num);
      break;
    case J_STR: jb_str(b, v->s, v->n); break;
    case J_ARR:
      jb_putc(b, '[');
      for (size_t i = 0; i < v->n; i++) {
        if (i) jb_puts(b, item);
        jb_dumps_with(b, v->v[i], compact, sort_keys);
      }
      jb_putc(b, ']');
      break;
    case J_OBJ: {
      jo_item *it = malloc((v->n ? v->n : 1) * sizeof *it);
      const size_t m = jo_items(v, it, sort_keys);
      jb_putc(b, '{');
      for (size_t i = 0; i < m; i++) {
        if (i) jb_puts(b, item);
        jb_str(b, it[i].k, strlen(it[i].k));
        jb_puts(b, colon);
        jb_dumps_with(b, it[i].v, compact, sort_keys);
      }
      jb_putc(b, '}');
      free(it);
      break;
    }
  }
}
