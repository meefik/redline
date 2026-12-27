#define _GNU_SOURCE
#include "config.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <dirent.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "engines.h"

const char *const cfg_flag[O_N] = {"kv-gpu-tokens", "kv-ram-tokens", "draft", "temperature", "top-p", "top-k", "max-tokens", "enable-thinking", "reasoning-effort", "preserve-thinking", "image-max-pixels"};

// ---------------------------------------------------------------------------------------------------- the YAML subset
// Block mappings and block lists of scalars, flow lists and mappings of scalars ([a, b], {k: v}), plain, "double" and 'single' quoted scalars, comments,
// ${VAR} in values. Anything else (anchors, tags, multi-line scalars, nested flow, documents) is an error rather than a guess: the file is small and
// hand-written, and a key that silently means something else is worse than a refusal.
typedef enum { Y_STR, Y_MAP, Y_SEQ } ykind;
typedef struct ynode {
  ykind k;
  int line;
  char *s;               // Y_STR: the value, ${VAR} expanded; "" for an empty value
  int n;                 // Y_MAP / Y_SEQ: entries
  char **key;            // Y_MAP
  int *kline;            // Y_MAP: the line of each key
  struct ynode **v;
} ynode;

typedef struct {
  int ind, no;   // indentation, line number
  char *t;       // the text after the indentation, comment and trailing blanks removed
} yline;

typedef struct {
  const char *path;
  yline *l;
  int n, i;
  char *err;
  size_t errn;
  int failed;
} yp;

static void *yerr(yp *p, int line, const char *fmt, ...) {
  if (p->failed) return NULL;
  p->failed = 1;
  char msg[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  snprintf(p->err, p->errn, "%s:%d: %s", p->path, line, msg);
  return NULL;
}

static ynode *ynew(ykind k, int line) {
  ynode *y = calloc(1, sizeof *y);
  y->k = k;
  y->line = line;
  return y;
}

static void yadd(ynode *y, char *key, int kline, ynode *v) {
  y->key = realloc(y->key, (size_t)(y->n + 1) * sizeof *y->key);
  y->kline = realloc(y->kline, (size_t)(y->n + 1) * sizeof *y->kline);
  y->v = realloc(y->v, (size_t)(y->n + 1) * sizeof *y->v);
  y->key[y->n] = key;
  y->kline[y->n] = kline;
  y->v[y->n++] = v;
}

static void yfree(ynode *y) {
  if (!y) return;
  for (int i = 0; i < y->n; i++) {
    if (y->key) free(y->key[i]);
    yfree(y->v[i]);
  }
  free(y->s); free(y->key); free(y->kline); free(y->v);
  free(y);
}

// ${VAR} and $$ in a value; an unset variable is an error, not "": an api_key that expands to nothing must not open the server
static char *expand(yp *p, int line, const char *s) {
  size_t cap = strlen(s) + 1, n = 0;
  char *o = malloc(cap);
  for (; *s; s++) {
    const char *add = s;
    size_t an = 1;
    if (s[0] == '$' && s[1] == '$') s++;
    else if (s[0] == '$' && s[1] == '{') {
      const char *e = strchr(s, '}');
      char var[128];
      if (!e || e - s - 2 < 1 || e - s - 2 >= (long)sizeof var) { free(o); return yerr(p, line, "a '${' without its '}' (write $$ for a literal $)"); }
      memcpy(var, s + 2, (size_t)(e - s - 2));
      var[e - s - 2] = 0;
      add = getenv(var);
      if (!add) { free(o); return yerr(p, line, "${%s} is not set in the environment", var); }
      an = strlen(add);
      s = e;
    }
    if (n + an + 1 > cap) o = realloc(o, cap = (n + an + 1) * 2);
    memcpy(o + n, add, an);
    n += an;
  }
  o[n] = 0;
  return o;
}

// One scalar: the whole of `t` (already trimmed), quoted or plain. Returns the decoded text (not yet expanded), or NULL after the error.
static char *scalar(yp *p, int line, const char *t, size_t len) {
  char *o = malloc(len + 1);
  size_t n = 0;
  if (len && (t[0] == '"' || t[0] == '\'')) {
    const char q = t[0];
    size_t i = 1;
    for (; i < len; i++) {
      char c = t[i];
      if (c == q) {
        if (q == '\'' && i + 1 < len && t[i + 1] == '\'') { o[n++] = '\''; i++; continue; }   // '' is a quote inside '...'
        break;
      }
      if (q == '"' && c == '\\' && i + 1 < len) {
        const char e = t[++i];
        if (!strchr("nt\\\"/", e)) { free(o); return yerr(p, line, "unknown escape \\%c", e); }
        c = e == 'n' ? '\n' : e == 't' ? '\t' : e;
      }
      o[n++] = c;
    }
    if (i >= len || i + 1 != len) { free(o); return yerr(p, line, i >= len ? "an unterminated quoted string" : "text after a quoted string"); }
  } else {
    if (len && strchr("&*!|>%@`[]{},", t[0])) { free(o); return yerr(p, line, "'%c' at the start of a value is YAML this file does not support (quote the value)", t[0]); }
    if (memmem(t, len, ": ", 2) || (len && t[len - 1] == ':')) { free(o); return yerr(p, line, "a ': ' inside a value (quote the value)"); }
    memcpy(o, t, len);
    n = len;
  }
  o[n] = 0;
  return o;
}

static ynode *ystr(yp *p, int line, const char *t, size_t len) {
  char *raw = scalar(p, line, t, len);
  if (!raw) return NULL;
  char *s = expand(p, line, raw);
  free(raw);
  if (!s) return NULL;
  ynode *y = ynew(Y_STR, line);
  y->s = s;
  return y;
}

static void trim(const char **s, size_t *n) {
  while (*n && isspace((unsigned char)**s)) (*s)++, (*n)--;
  while (*n && isspace((unsigned char)(*s)[*n - 1])) (*n)--;
}

// A quote opens a quoted scalar only where a value can start; anywhere else it is text (it's)
static int quote_opens(const char *t, const char *c) {
  if (*c != '"' && *c != '\'') return 0;
  while (c > t && c[-1] == ' ') c--;
  return c == t || strchr(":-[{,", c[-1]);
}

// The end of the next flow item in t[0..n): the first ',' (or ':' + blank when `colon`) outside quotes, or n
static size_t flow_cut(const char *t, size_t n, int colon) {
  char q = 0;
  for (size_t i = 0; i < n; i++) {
    if (q) { if (t[i] == q) q = 0; continue; }
    if (quote_opens(t, t + i)) q = t[i];
    else if (!colon && t[i] == ',') return i;
    else if (colon && t[i] == ':' && (i + 1 == n || t[i + 1] == ' ')) return i;
  }
  return n;
}

// a value on the line of its key or list dash: a flow list, a flow mapping or a scalar
static ynode *inline_value(yp *p, int line, const char *t) {
  size_t len = strlen(t);
  if (t[0] != '[' && t[0] != '{') return ystr(p, line, t, len);
  const char close = t[0] == '[' ? ']' : '}';
  if (t[len - 1] != close) return yerr(p, line, "a '%c' without its '%c' on the same line", t[0], close);
  ynode *y = ynew(t[0] == '[' ? Y_SEQ : Y_MAP, line);
  const char *s = t + 1;
  size_t n = len - 2;
  trim(&s, &n);
  while (n && !p->failed) {
    size_t cut = flow_cut(s, n, 0);
    const char *it = s;
    size_t in = cut;
    trim(&it, &in);
    if (!in) { yerr(p, line, "an empty item in '%c...%c'", t[0], close); break; }
    if (it[0] == '[' || it[0] == '{') { yerr(p, line, "nested '%c' in a flow value is not supported", it[0]); break; }
    if (y->k == Y_SEQ) {
      ynode *v = ystr(p, line, it, in);
      if (v) yadd(y, NULL, line, v);
    } else {
      const size_t c = flow_cut(it, in, 1);
      if (c == in) { yerr(p, line, "'%.*s' is not 'key: value'", (int)in, it); break; }
      const char *ks = it, *vs = it + c + 1;
      size_t kn = c, vn = in - c - 1;
      trim(&ks, &kn);
      trim(&vs, &vn);
      char *key = scalar(p, line, ks, kn);
      for (int i = 0; key && i < y->n; i++)
        if (!strcmp(y->key[i], key)) { yerr(p, line, "'%s' is set twice", key); break; }
      ynode *v = key && !p->failed ? ystr(p, line, vs, vn) : NULL;
      if (v) yadd(y, key, line, v);
      else free(key);
    }
    if (cut == n) break;
    s += cut + 1;
    n -= cut + 1;
    trim(&s, &n);
    if (!n) yerr(p, line, "a ',' with nothing after it");
  }
  if (p->failed) { yfree(y); return NULL; }
  return y;
}

static int is_dash(const char *t) { return t[0] == '-' && (t[1] == ' ' || !t[1]); }

static ynode *block(yp *p, int ind);

// after an entry: a deeper line belongs to nothing, a line between two levels to neither
static int next_ok(yp *p, int ind) {
  if (p->i < p->n && p->l[p->i].ind > ind) return !!yerr(p, p->l[p->i].no, "unexpected indentation");
  return 1;
}

static ynode *block(yp *p, int ind) {
  const yline *first = &p->l[p->i];
  ynode *y = ynew(is_dash(first->t) ? Y_SEQ : Y_MAP, first->no);
  while (p->i < p->n && p->l[p->i].ind == ind && !p->failed) {
    const yline *L = &p->l[p->i];
    if (y->k == Y_SEQ) {
      if (!is_dash(L->t)) { yerr(p, L->no, "a key where a list item ('- ') was expected"); break; }
      const char *rest = L->t + 1;
      while (*rest == ' ') rest++;
      if (!*rest) { yerr(p, L->no, "a list item must be a value on its own line ('- value')"); break; }
      ynode *v = inline_value(p, L->no, rest);
      if (!v) break;
      yadd(y, NULL, L->no, v);
      p->i++;
    } else {
      if (is_dash(L->t)) { yerr(p, L->no, "a list item where a key was expected"); break; }
      const size_t len = strlen(L->t), c = flow_cut(L->t, len, 1);
      if (c == len) { yerr(p, L->no, "expected 'key: value' or 'key:'"); break; }
      const char *ks = L->t;
      size_t kn = c;
      trim(&ks, &kn);
      char *key = kn ? scalar(p, L->no, ks, kn) : yerr(p, L->no, "an empty key");
      if (!key) break;
      for (int i = 0; i < y->n; i++)
        if (!strcmp(y->key[i], key)) { yerr(p, L->no, "'%s' is set twice (first on line %d)", key, y->kline[i]); break; }
      if (p->failed) { free(key); break; }
      const char *rest = L->t + c + 1;
      while (*rest == ' ') rest++;
      const int kline = L->no;
      ynode *v;
      p->i++;
      if (*rest) v = inline_value(p, kline, rest);
      else if (p->i < p->n && p->l[p->i].ind > ind) v = block(p, p->l[p->i].ind);
      else (v = ynew(Y_STR, kline))->s = strdup("");
      if (!v) { free(key); break; }
      yadd(y, key, kline, v);
    }
    if (!next_ok(p, ind)) break;
  }
  if (p->failed) { yfree(y); return NULL; }
  return y;
}

// The file into lines: comments, blank lines and trailing blanks removed; tabs in the indentation refused
static int split_lines(yp *p, char *text) {
  int no = 0;
  for (char *s = text, *e; s; s = e) {
    e = strchr(s, '\n');
    if (e) *e++ = 0;
    no++;
    int ind = 0;
    while (s[ind] == ' ') ind++;
    if (s[ind] == '\t') return !!yerr(p, no, "a tab in the indentation (indent with spaces)");
    char *t = s + ind, q = 0;
    for (char *c = t; *c; c++) {
      if (q) { if (*c == q) q = 0; continue; }
      if (quote_opens(t, c)) q = *c;
      else if (*c == '#' && (c == t || c[-1] == ' ' || c[-1] == '\t')) { *c = 0; break; }
    }
    size_t n = strlen(t);
    while (n && isspace((unsigned char)t[n - 1])) t[--n] = 0;
    if (!n) continue;
    if (!strcmp(t, "---") || !strcmp(t, "...")) return !!yerr(p, no, "YAML document markers are not supported");
    p->l = realloc(p->l, (size_t)(p->n + 1) * sizeof *p->l);
    p->l[p->n++] = (yline){ind, no, t};
  }
  return 1;
}

// ---------------------------------------------------------------------------------------------------- the schema
static int bad(char *err, size_t errn, const char *path, int line, const char *fmt, ...) {
  char msg[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  if (line > 0) snprintf(err, errn, "%s:%d: %s", path, line, msg);
  else snprintf(err, errn, "%s: %s", path, msg);
  return -1;
}
#define BAD(line, ...) bad(err, errn, path, line, __VA_ARGS__)

// A whole number with an optional k (x1,024) or M (x1,048,576), in [lo, hi]
static int get_int(const ynode *v, long lo, long hi, long *out) {
  if (v->k != Y_STR || !*v->s) return -1;
  char *end;
  long x = strtol(v->s, &end, 10);
  if (end == v->s) return -1;
  if (*end == 'k' || *end == 'M') x *= *end++ == 'k' ? 1024 : 1048576;
  if (*end || x < lo || x > hi) return -1;
  *out = x;
  return 0;
}

// a duration: 30s, 10m, 1h, a bare number of seconds, or -1 (forever)
static int get_duration(const ynode *v, long *ms) {
  if (v->k != Y_STR || !*v->s) return -1;
  if (!strcmp(v->s, "-1")) { *ms = -1; return 0; }
  char *end;
  const long x = strtol(v->s, &end, 10);
  if (end == v->s || x < 0 || x > 10000000) return -1;
  const long unit = !*end ? 1 : !strcmp(end, "s") ? 1 : !strcmp(end, "m") ? 60 : !strcmp(end, "h") ? 3600 : 0;
  if (!unit) return -1;
  *ms = x * unit * 1000;
  return 0;
}

static int get_num(const ynode *v, double lo, double hi) {
  if (v->k != Y_STR || !*v->s) return -1;
  char *end;
  const double x = strtod(v->s, &end);
  return *end || !(x >= lo && x <= hi) ? -1 : 0;
}

static int get_bool(const ynode *v) { return v->k != Y_STR ? -1 : !strcmp(v->s, "true") ? 1 : !strcmp(v->s, "false") ? 0 : -1; }

static int add_name(const cfg *c, const char *path, int line, const char *name, char *err, size_t errn) {
  if (!*name || strlen(name) > 127) return BAD(line, "a model name or alias must be 1-127 bytes");
  for (const unsigned char *s = (const unsigned char *)name; *s; s++)
    if (*s < 0x20 || *s == 0x7f) return BAD(line, "a model name or alias must not hold control characters");
  if (cfg_find(c, name) >= 0) return BAD(line, "the model name or alias '%s' is used twice", name);
  return 0;
}

// The `kv`, `images` and `request_defaults` mappings of a model: each key an option of its worker
static int model_opts(cfg_model *m, const ynode *map, const char *what, const char *path, char *err, size_t errn) {
  static const struct { const char *sect, *key; int opt; char kind; double lo, hi; } K[] = {
      {"kv", "gpu_tokens", O_KV_GPU, 'i', 1024, 100000000},                {"kv", "ram_tokens", O_KV_RAM, 'i', 0, 100000000},
      {"request_defaults", "temperature", O_TEMP, 'n', 0, 2},              {"request_defaults", "top_p", O_TOP_P, 'n', 1e-6, 1},
      {"request_defaults", "top_k", O_TOP_K, 'i', -1, 1000000000},         {"request_defaults", "max_tokens", O_MAX_TOKENS, 'i', 1, 1000000000},
      {"request_defaults", "enable_thinking", O_THINK, 'b', 0, 1},         {"request_defaults", "preserve_thinking", O_PRESERVE, 'b', 0, 1},
      {"request_defaults", "reasoning_effort", O_EFFORT, 's', 0, 0},
      {"images", "max_pixels", O_IMAGE_PIXELS, 'i', 65536, 16777216},
  };
  if (map->k != Y_MAP) return BAD(map->line, "'%s' must be a mapping", what);
  for (int i = 0; i < map->n; i++) {
    const ynode *v = map->v[i];
    size_t k = 0;
    while (k < sizeof K / sizeof *K && !(!strcmp(K[k].sect, what) && !strcmp(K[k].key, map->key[i]))) k++;
    if (k == sizeof K / sizeof *K) {
      char keys[256] = "";
      for (size_t j = 0; j < sizeof K / sizeof *K; j++)
        if (!strcmp(K[j].sect, what)) snprintf(keys + strlen(keys), sizeof keys - strlen(keys), "%s%s", *keys ? ", " : "", K[j].key);
      return BAD(map->kline[i], "unknown key '%s' in '%s' (it takes %s)", map->key[i], what, keys);
    }
    long x = 0;
    int ok;
    char buf[32];
    const char *val = v->k == Y_STR ? v->s : "";
    switch (K[k].kind) {
      case 'i': ok = !get_int(v, (long)K[k].lo, (long)K[k].hi, &x); snprintf(buf, sizeof buf, "%ld", x); val = buf; break;
      case 'n': ok = !get_num(v, K[k].lo, K[k].hi); break;
      case 'b': ok = get_bool(v) >= 0; val = get_bool(v) == 1 ? "1" : "0"; break;
      default: ok = v->k == Y_STR && *v->s && strlen(v->s) < 16; break;
    }
    if (!ok) {
      const char *want = K[k].kind == 'b' ? "true or false" : K[k].kind == 's' ? "a level name of the model's chat template" : NULL;
      if (want) return BAD(v->line, "%s.%s must be %s", what, K[k].key, want);
      return BAD(v->line, "%s.%s must be a %s in [%g, %g]", what, K[k].key, K[k].kind == 'i' ? "whole number (k and M suffixes allowed)" : "number", K[k].lo, K[k].hi);
    }
    free(m->opt[K[k].opt]);
    m->opt[K[k].opt] = strdup(val);
  }
  return 0;
}

// keep_alive and max_concurrent, of the server or of a model; `where` names the section in a message
static int get_keep_alive(const ynode *v, long *ms, const char *where, const char *path, char *err, size_t errn) {
  if (get_duration(v, ms)) return BAD(v->line, "%skeep_alive must be a duration (30s, 10m, 1h; 0 unloads at once) or -1 (never)", where);
  return 0;
}
static int get_sessions(const ynode *v, int *n, const char *where, const char *path, char *err, size_t errn) {
  long x;
  if (get_int(v, 1, 16, &x)) return BAD(v->line, "%smax_concurrent must be 1-16", where);
  *n = (int)x;
  return 0;
}

// a non-empty string value
static const char *get_str(const ynode *v) { return v->k == Y_STR && *v->s ? v->s : NULL; }

// `a/b` with b relative to a, or b when it is absolute
static char *join(const char *a, const char *b) {
  char *o = NULL;
  if (b[0] == '/') return strdup(b);
  return asprintf(&o, "%s/%s", a, b) < 0 ? NULL : o;
}

void cfg_init(cfg *c) {
  memset(c, 0, sizeof *c);
  snprintf(c->host, sizeof c->host, "127.0.0.1");
  c->port = 8000;
  c->keep_alive_ms = 10 * 60 * 1000;
  c->max_sessions = 1;
}

static int set_listen(cfg *c, const char *s) {
  const char *colon = strrchr(s, ':');
  long port;
  struct in_addr probe;
  ynode pv = {.k = Y_STR, .s = colon ? (char *)colon + 1 : ""};
  if (!colon || colon - s >= (long)sizeof c->host || get_int(&pv, 1, 65535, &port)) return -1;
  char host[64];
  memcpy(host, s, (size_t)(colon - s));
  host[colon - s] = 0;
  if (inet_pton(AF_INET, host, &probe) != 1) return -1;
  strcpy(c->host, host);
  c->port = (int)port;
  return 0;
}

// The `server` mapping
static int server(cfg *c, const ynode *y, const char *path, char *err, size_t errn) {
  if (y->k != Y_MAP) return BAD(y->line, "'server' must be a mapping");
  for (int i = 0; i < y->n; i++) {
    const char *k = y->key[i];
    const ynode *v = y->v[i];
    if (!strcmp(k, "listen")) {
      if (!get_str(v) || set_listen(c, v->s)) return BAD(v->line, "server.listen must be IPV4-ADDRESS:PORT (127.0.0.1:8000; 0.0.0.0 is every interface)");
    } else if (!strcmp(k, "api_key")) {
      if (!get_str(v) || strlen(v->s) > 256) return BAD(v->line, "server.api_key must be 1-256 bytes (leave it out to run without authentication)");
      free(c->api_key);
      c->api_key = strdup(v->s);
    } else if (!strcmp(k, "models_dir")) {
      if (!get_str(v)) return BAD(v->line, "server.models_dir must be a folder");
      char *dir = realpath(path, NULL), *slash = dir ? strrchr(dir, '/') : NULL;   // relative to the file's folder
      if (slash) *slash = 0;
      free(c->models_dir);
      c->models_dir = slash ? join(dir, v->s) : strdup(v->s);
      free(dir);
    } else if (!strcmp(k, "keep_alive")) {
      if (get_keep_alive(v, &c->keep_alive_ms, "server.", path, err, errn)) return -1;
    } else if (!strcmp(k, "max_concurrent")) {
      if (get_sessions(v, &c->max_sessions, "server.", path, err, errn)) return -1;
    } else {
      return BAD(y->kline[i], "unknown key '%s' in 'server' (it takes listen, api_key, models_dir, keep_alive, max_concurrent)", k);
    }
  }
  return 0;
}

// Reads `path` as the YAML subset into *root (NULL for a file with no content)
static int yaml_file(const char *path, ynode **root, char *err, size_t errn) {
  FILE *f = fopen(path, "rb");
  if (!f) return snprintf(err, errn, "%s: cannot open the file", path), -1;
  size_t len = 0;
  char *text = NULL;
  FILE *mem = open_memstream(&text, &len);
  char buf[4096];
  for (size_t k; (k = fread(buf, 1, sizeof buf, f)) > 0;) fwrite(buf, 1, k, mem);
  fclose(f);
  fclose(mem);
  yp p = {.path = path, .err = err, .errn = errn};
  int rc = -1;
  *root = NULL;
  if (memchr(text, 0, len)) bad(err, errn, path, 1, "a NUL byte in the file");
  else if (split_lines(&p, text)) {
    if (!p.n) rc = 0;
    else if (p.l[0].ind) bad(err, errn, path, p.l[0].no, "unexpected indentation");
    else rc = (*root = block(&p, 0)) ? 0 : -1;
  }
  free(p.l);
  free(text);   // the nodes hold copies
  return rc;
}

int cfg_read(cfg *c, const char *path, char *err, size_t errn) {
  ynode *root;
  if (yaml_file(path, &root, err, errn)) return -1;
  free(c->file);
  c->file = strdup(path);
  int rc = -1, version = 0;
  if (!root || root->k != Y_MAP) { BAD(root ? root->line : 0, "the file must be a mapping (version, server, models)"); goto out; }
  for (int i = 0; i < root->n; i++) {
    const char *k = root->key[i];
    ynode *v = root->v[i];
    if (!strcmp(k, "version")) {
      if (!get_str(v) || strcmp(v->s, "1")) { BAD(v->line, "version must be 1 (the format this redline reads)"); goto out; }
      version = 1;
    } else if (!strcmp(k, "server")) {
      if (!(v->k == Y_STR && !*v->s) && server(c, v, path, err, errn)) goto out;   // `server:` with every key commented out is empty
    } else if (!strcmp(k, "models")) {
      if (v->k != Y_MAP) { BAD(v->line, "'models' must be a mapping of model names"); goto out; }
      c->list = v;   // kept for cfg_models
      (root->v[i] = ynew(Y_STR, v->line))->s = strdup("");
    } else {
      BAD(root->kline[i], "unknown key '%s' (the file takes version, server, models)", k);
      goto out;
    }
  }
  if (!version) { BAD(root->line, "'version: 1' is missing (the version of the file's format)"); goto out; }
  rc = 0;
out:
  yfree(root);
  return rc;
}

// a directory with at least one .red file is a model folder
static int has_red(const char *dir) {
  DIR *d = opendir(dir);
  if (!d) return 0;
  int found = 0;
  for (struct dirent *e; !found && (e = readdir(d));) {
    const size_t l = strlen(e->d_name);
    found = l > 4 && e->d_name[0] != '.' && !strcmp(e->d_name + l - 4, ".red");
  }
  closedir(d);
  return found;
}

// One entry of the file's `models`: path, aliases, keep_alive, max_concurrent, gpu, draft, kv, request_defaults. `dir`: the models directory (absolute), or NULL when it does not exist.
static int model_entry(cfg *c, const char *name, int line, const ynode *y, const char *dir, char *err, size_t errn) {
  const char *path = c->file;
  if (c->n == CFG_MODELS) return BAD(line, "more than %d models", CFG_MODELS);
  if (add_name(c, path, line, name, err, errn)) return -1;
  if (y->k != Y_MAP && !(y->k == Y_STR && !*y->s)) return BAD(y->line, "models.%s must be a mapping (path, aliases, keep_alive, max_concurrent, gpu, draft, kv, images, request_defaults)", name);
  cfg_model *m = &c->m[c->n++];   // counted at once, so its aliases are checked against its name (an error ends the load)
  memset(m, 0, sizeof *m);
  m->name = strdup(name);
  m->keep_alive_ms = CFG_UNSET;
  const char *folder = name;
  int fline = line;
  char where[200];
  snprintf(where, sizeof where, "models.%.150s.", name);
  for (int i = 0; y->k == Y_MAP && i < y->n; i++) {
    const char *k = y->key[i];
    const ynode *v = y->v[i];
    if (!strcmp(k, "path")) {
      if (!get_str(v)) return BAD(v->line, "%spath must be a folder", where);
      folder = v->s;
      fline = v->line;
    } else if (!strcmp(k, "aliases")) {
      if (v->k != Y_SEQ) return BAD(v->line, "%saliases must be a list of names", where);
      if (v->n > CFG_ALIASES) return BAD(v->line, "at most %d aliases", CFG_ALIASES);
      for (int j = 0; j < v->n; j++) {
        if (!get_str(v->v[j])) return BAD(v->v[j]->line, "%saliases must be a list of names", where);
        if (add_name(c, path, v->v[j]->line, v->v[j]->s, err, errn)) return -1;
        m->alias[m->naliases++] = strdup(v->v[j]->s);
      }
    } else if (!strcmp(k, "keep_alive")) {
      if (get_keep_alive(v, &m->keep_alive_ms, where, path, err, errn)) return -1;
    } else if (!strcmp(k, "max_concurrent")) {
      if (get_sessions(v, &m->max_sessions, where, path, err, errn)) return -1;
    } else if (!strcmp(k, "gpu")) {
      long g;
      if (get_int(v, 0, CFG_GPUS - 1, &g)) return BAD(v->line, "%sgpu must be a GPU number, 0-%d", where, CFG_GPUS - 1);
      m->gpu = (int)g;
    } else if (!strcmp(k, "draft")) {
      if (get_bool(v) < 0) return BAD(v->line, "%sdraft must be true or false", where);
      m->opt[O_DRAFT] = strdup(get_bool(v) ? "1" : "0");
    } else if (!strcmp(k, "kv") || !strcmp(k, "images") || !strcmp(k, "request_defaults")) {
      if (model_opts(m, v, k, path, err, errn)) return -1;
    } else {
      return BAD(y->kline[i], "unknown key '%s' in models.%s (it takes path, aliases, keep_alive, max_concurrent, gpu, draft, kv, images, request_defaults)", k, name);
    }
  }
  if (folder[0] != '/' && !dir) return BAD(fline, "models.%s: no models directory to find '%s' in (set server.models_dir, or give an absolute path)", name, folder);
  char *full = join(dir, folder);
  m->path = full ? realpath(full, NULL) : NULL;
  const int ok = m->path && has_red(m->path);
  if (!ok) BAD(fline, "models.%s: %s is not a model folder (a folder with .red files)", name, full ? full : folder);
  free(full);
  return ok ? 0 : -1;
}

static int by_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

// every subfolder of `dir` with .red files, named after it, with no settings of its own
static int discover(cfg *c, const char *dir, char *err, size_t errn) {
  DIR *d = opendir(dir);
  if (!d) return snprintf(err, errn, "%s: cannot open the models directory", dir), -1;
  char **names = NULL;
  int n = 0, rc = 0;
  for (struct dirent *e; (e = readdir(d));) {
    char *sub = NULL;
    struct stat st;
    if (e->d_name[0] == '.' || asprintf(&sub, "%s/%s", dir, e->d_name) < 0) continue;
    if (!stat(sub, &st) && S_ISDIR(st.st_mode) && has_red(sub)) {
      names = realloc(names, (size_t)(n + 1) * sizeof *names);
      names[n++] = strdup(e->d_name);
    }
    free(sub);
  }
  closedir(d);
  qsort(names, (size_t)n, sizeof *names, by_name);
  if (!n) snprintf(err, errn, "%s: no model folders (a folder with .red files) in the models directory", dir), rc = -1;
  for (int i = 0; i < n && !rc; i++) {
    char *mdir = join(dir, names[i]);
    if (c->n == CFG_MODELS) rc = bad(err, errn, dir, 0, "more than %d models", CFG_MODELS);
    else if (!(rc = add_name(c, mdir, 0, names[i], err, errn))) {
      cfg_model *m = &c->m[c->n++];
      memset(m, 0, sizeof *m);
      m->name = strdup(names[i]);
      m->path = strdup(mdir);
      m->keep_alive_ms = CFG_UNSET;
    }
    free(mdir);
  }
  for (int i = 0; i < n; i++) free(names[i]);
  free(names);
  return rc;
}

int cfg_models(cfg *c, const char *models_dir, char *err, size_t errn) {
  char *dir = realpath(models_dir, NULL);   // absolute: the worker's paths must not depend on its cwd
  ynode *list = c->list;
  c->list = NULL;
  int rc = 0;
  if (!list) {
    if (!dir) snprintf(err, errn, "%s: cannot open the models directory", models_dir), rc = -1;
    else rc = discover(c, dir, err, errn);
  } else {
    if (!list->n) rc = bad(err, errn, c->file, list->line, "'models' lists no model");
    for (int i = 0; i < list->n && !rc; i++) rc = model_entry(c, list->key[i], list->kline[i], list->v[i], dir, err, errn);
  }
  for (int i = 0; i < c->n && !rc; i++) {
    char e[512];
    if ((c->m[i].engine = engine_of(c->m[i].path, e, sizeof e)) < 0) rc = bad(err, errn, c->m[i].path, 0, "%s", e);
  }
  yfree(list);
  free(dir);
  return rc;
}

int cfg_find(const cfg *c, const char *name) {
  for (int i = 0; i < c->n; i++) {
    if (!strcmp(c->m[i].name, name)) return i;
    for (int j = 0; j < c->m[i].naliases; j++)
      if (!strcmp(c->m[i].alias[j], name)) return i;
  }
  return -1;
}
