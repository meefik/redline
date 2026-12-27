// Qwen4-35B-A3B's chat protocol: a port of Qwen4ChatEncoder (encoding_qwen4.py of the checkpoint), held to it. OpenAI-style messages and
// tools become a list of segments, each a chunk of text that is either scaffolding (special-token strings recognised) or data (never: a "<|im_end|>" typed by a user
// stays plain text), and each segment is tokenized on its own. The model's tool calls come back to OpenAI tool_calls.
//
// What the protocol does, in the order it does it: the thinking controls become one effective reasoning effort; every conversation opens with a system turn "Reasoning
// effort is set to <effort>." (its tools block, if any, goes there too); a `developer` role is a system turn; historical assistant turns carry exactly one tight
// <think>...</think> block (empty when they had no reasoning) with the outer whitespace of reasoning and content trimmed; consecutive tool results are put in the order of the
// calls' ids when every id matches; the prompt ends with the generation prefix "<|im_start|>assistant\n<think>" (and "</think>" with the effort off).
// Video and audio are refused here, and images without a vision tower (the engine cannot run them; the reference renders pad tokens for them).
#define _POSIX_C_SOURCE 200809L   // strndup
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "chat.h"

typedef struct {
  const char *p;
  size_t n;
  int special;   // scaffolding: special-token strings in it are control tokens
} seg;

typedef struct {
  seg *v;
  size_t n, cap;
  char **own;    // strings the segments point into
  size_t nown, capown;
  chat_images *images;   // where the image parts' URLs go (NULL: refused)
} segs;

static void sg_add(segs *s, const char *p, size_t n, int special) {
  if (!n) return;
  if (s->n == s->cap) {
    s->cap = s->cap ? s->cap * 2 : 32;
    s->v = realloc(s->v, s->cap * sizeof *s->v);
  }
  s->v[s->n++] = (seg){p, n, special};
}
static void sg_lit(segs *s, const char *lit, int special) { sg_add(s, lit, strlen(lit), special); }
static char *sg_own(segs *s, char *p) {
  if (s->nown == s->capown) {
    s->capown = s->capown ? s->capown * 2 : 16;
    s->own = realloc(s->own, s->capown * sizeof *s->own);
  }
  return s->own[s->nown++] = p;
}
static void sg_free(segs *s) {
  for (size_t i = 0; i < s->nown; i++) free(s->own[i]);
  free(s->own);
  free(s->v);
}

#define FAIL(...)                           \
  do {                                      \
    snprintf(err, errn, __VA_ARGS__);       \
    return -1;                              \
  } while (0)

// json.dumps(v, ensure_ascii=False), owned by `s`
static const char *dumps(segs *s, const jv *v, size_t *n) {
  jbuf b = {0};
  jb_dumps(&b, v);
  jb_putc(&b, 0);
  *n = b.n - 1;
  return sg_own(s, b.p);
}

// Python's str.lstrip / rstrip / strip on the span (the span of tok_trim is the strip; one side is the strip's start or end)
static void py_lstrip(seg *g) {
  const char *q;
  size_t qn;
  tok_trim(g->p, g->n, &q, &qn);
  if (!qn) { g->n = 0; return; }
  g->n -= (size_t)(q - g->p);
  g->p = q;
}
static void py_rstrip(seg *g) {
  const char *q;
  size_t qn;
  tok_trim(g->p, g->n, &q, &qn);
  g->n = qn ? (size_t)(q + qn - g->p) : 0;
}

// ---------------------------------------------------------------------------------------------------- the thinking controls
// THINKING_MAPPING of the encoder: (enable_thinking, reasoning_effort) -> the effective effort, or a conflict.
static int effective_effort(const chat_opts *o, const char **eff, char *err, size_t errn) {
  static const char *const names[] = {"xhigh", "high", "low", "off"};
  int e = -1;
  if (o->effort) {
    for (int i = 0; i < 4; i++)
      if (!strcmp(o->effort, names[i])) e = i;
    if (e < 0) FAIL("unsupported reasoning_effort value: '%s', expected one of ('xhigh', 'high', 'low', 'off')", o->effort);
  }
  const int th = o->think;   // -1 unset, 0 false, 1 true
  if (th < -1 || th > 1) FAIL("unsupported enable_thinking value, expected True, False, or None");
  if (e < 0) { *eff = th == 0 ? "off" : "high"; return 0; }
  if (th == 0 && e != 3) FAIL("conflict thinking settings: enable_thinking=False reasoning_effort='%s'", names[e]);
  if (th == 1 && e == 3) FAIL("conflict thinking settings: enable_thinking=True reasoning_effort='off'");
  *eff = names[e];
  return 0;
}

// ---------------------------------------------------------------------------------------------------- messages
typedef struct {
  const char *role;
  const jv *content, *reasoning, *tool_calls, *src;
  const char *text;      // a synthesised message's content (the effort sentence)
  int clear_reasoning;   // preserve_thinking off: the reasoning of a turn before the last user message is dropped
} msgv;

static const char *ROLES[] = {"system", "user", "assistant", "tool"};

static int str_of_id(segs *s, const jv *id, const char **out) {   // str(id) for the ids that matter; NULL for None
  *out = NULL;
  if (!id || id->t == J_NULL) return 0;
  if (id->t == J_STR) { *out = id->s; return 0; }
  size_t n;
  if (id->t == J_BOOL) { *out = id->b ? "True" : "False"; return 0; }
  *out = dumps(s, id, &n);   // numbers: the lexeme of an int, Python's repr of a float
  return 0;
}

typedef struct { size_t pos, at; msgv m; } placed;

static int by_pos(const void *a, const void *b) {
  const placed *x = a, *y = b;
  return x->pos != y->pos ? (x->pos > y->pos) - (x->pos < y->pos) : (x->at > y->at) - (x->at < y->at);
}

// Reorder each run of consecutive tool messages to the order of the preceding assistant's tool_calls (matched by id); a run that cannot be fully matched stays as it is.
static void reorder_tools(segs *s, msgv *m, size_t n) {
  jo_item *idx = NULL;   // call id -> its first place among the calls, from 1 (`at`)
  size_t nidx = 0;
  for (size_t i = 0; i < n;) {
    if (!strcmp(m[i].role, "assistant")) {
      free(idx);
      idx = NULL;
      nidx = 0;
      const jv *tc = m[i].tool_calls;
      if (tc && tc->t == J_ARR) {
        idx = malloc((tc->n + 1) * sizeof *idx);
        for (size_t p = 0; p < tc->n; p++) {
          const jv *c = tc->v[p];
          if (c->t != J_OBJ) continue;
          const char *key;
          str_of_id(s, jo_get(c, "id"), &key);
          if (key) idx[nidx++] = (jo_item){key, NULL, p + 1};
        }
        jo_sort(idx, nidx);
      }
      i++;
      continue;
    }
    if (strcmp(m[i].role, "tool")) { i++; continue; }
    size_t j = i;
    while (j < n && !strcmp(m[j].role, "tool")) j++;
    size_t cnt = j - i;
    size_t *pos = malloc(cnt * sizeof *pos);
    int unresolved = 0;
    for (size_t k = 0; k < cnt; k++) {
      const jv *id = jo_get(m[i + k].src, "tool_call_id");
      if (!id) id = jo_get(m[i + k].src, "id");
      const char *key;
      str_of_id(s, id, &key);
      pos[k] = 0;
      const size_t q = key ? jo_find(idx, nidx, key) : nidx;
      if (q < nidx) pos[k] = idx[q].at;
      if (!pos[k]) unresolved = 1;
    }
    if (!unresolved) {   // stable by position
      placed *run = malloc(cnt * sizeof *run);
      for (size_t a = 0; a < cnt; a++) run[a] = (placed){pos[a], a, m[i + a]};
      qsort(run, cnt, sizeof *run, by_pos);
      for (size_t a = 0; a < cnt; a++) m[i + a] = run[a].m;
      free(run);
    }
    free(pos);
    i = j;
  }
  free(idx);
}

// ---------------------------------------------------------------------------------------------------- content
static int render_content(segs *s, const jv *c, const char *text, char *err, size_t errn) {
  if (text) { sg_lit(s, text, 0); return 0; }
  if (!c || c->t == J_NULL) return 0;
  if (c->t == J_STR) { sg_add(s, c->s, c->n, 0); return 0; }
  if (c->t == J_ARR) {
    for (size_t i = 0; i < c->n; i++) {
      const jv *p = c->v[i];
      if (p->t == J_STR) { sg_add(s, p->s, p->n, 0); continue; }
      if (p->t != J_OBJ) FAIL("a content part must be a string or an object");
      const jv *ty = jo_get(p, "type");
      const char *t = ty && ty->t == J_STR ? ty->s : NULL;
      if (t && !strcmp(t, "text")) {
        const jv *x = jo_get(p, "text");
        if (x && x->t != J_STR) FAIL("a text part's text must be a string");
        if (x) sg_add(s, x->s, x->n, 0);
      } else if (t && !strcmp(t, "image_url") && s->images) {
        const jv *u = jo_get(p, "image_url"), *url = u && u->t == J_OBJ ? jo_get(u, "url") : u;
        if (!url || url->t != J_STR) FAIL("an image_url part needs a url");
        if (s->images->n == RUN_IMAGES) FAIL("more than %d images in the request", RUN_IMAGES);
        s->images->v[s->images->n].url = url->s;
        s->images->v[s->images->n++].len = url->n;
        sg_lit(s, "<|vision_start|><|image_pad|><|vision_end|>", 1);
      } else if (t && (!strcmp(t, "image") || !strcmp(t, "image_url") || !strcmp(t, "video") || !strcmp(t, "video_url") || !strcmp(t, "audio") ||
                       !strcmp(t, "audio_url"))) {
        FAIL("content part type '%s' is not supported (this engine runs text only)", t);
      } else {
        FAIL("unsupported content part type: %s", t ? t : "None");
      }
    }
    return 0;
  }
  size_t n;
  const char *d = dumps(s, c, &n);
  sg_add(s, d, n, 0);
  return 0;
}

// reasoning_content as the text inside the think block: a string verbatim, a list of parts joined, anything else as JSON
static int reasoning_text(segs *s, const jv *r, const char **out, size_t *n, char *err, size_t errn) {
  *out = "";
  *n = 0;
  if (!r || r->t == J_NULL) return 0;
  if (r->t == J_STR) { *out = r->s; *n = r->n; return 0; }
  jbuf b = {0};
  if (r->t == J_ARR) {
    for (size_t i = 0; i < r->n; i++) {
      const jv *p = r->v[i];
      if (p->t == J_STR) { jb_put(&b, p->s, p->n); continue; }
      const jv *ty = p->t == J_OBJ ? jo_get(p, "type") : NULL;
      if (p->t == J_OBJ && (!ty || ty->t == J_NULL || (ty->t == J_STR && !strcmp(ty->s, "text")))) {
        const jv *x = jo_get(p, "text");
        if (x && x->t != J_STR) { jb_free(&b); FAIL("a reasoning part's text must be a string"); }
        if (x) jb_put(&b, x->s, x->n);
      } else {
        jb_dumps(&b, p);
      }
    }
    jb_putc(&b, 0);
    *n = b.n - 1;
    *out = sg_own(s, b.p);
    return 0;
  }
  jb_free(&b);
  *out = dumps(s, r, n);
  return 0;
}

// ---------------------------------------------------------------------------------------------------- tool calls
static int tool_call_segs(segs *s, const jv *tc, char *err, size_t errn) {
  if (tc->t != J_OBJ) FAIL("a tool call must be an object");
  const jv *fn = jo_get(tc, "function");
  const jv *src = fn && fn->t == J_OBJ ? fn : tc;
  const jv *nm = jo_get(src, "name"), *args = jo_get(src, "arguments");
  if (nm && nm->t != J_STR) FAIL("a tool call's name must be a string");
  jv *parsed = NULL;
  jo_item *pairs = NULL;
  size_t np = 0;
  if (args && args->t != J_NULL) {
    if (args->t == J_STR) {
      const char *q;
      size_t qn;
      tok_trim(args->s, args->n, &q, &qn);
      if (qn) {
        parsed = json_parse(q, qn, err, errn);
        if (!parsed) { char m[256]; snprintf(m, sizeof m, "tool arguments not valid JSON: %s", err); snprintf(err, errn, "%s", m); return -1; }
        args = parsed;
      } else {
        args = NULL;
      }
    }
    if (args && args->t == J_OBJ) {
      pairs = malloc((args->n + 1) * sizeof *pairs);
      np = jo_items(args, pairs, 0);
    } else if (args && args->t == J_ARR) {
      size_t cap = 1;
      for (size_t i = 0; i < args->n; i++) cap += args->v[i]->t == J_OBJ ? args->v[i]->n : 0;
      pairs = malloc(cap * sizeof *pairs);
      for (size_t i = 0; i < args->n; i++) {
        if (args->v[i]->t != J_OBJ) { free(pairs); json_free(parsed); FAIL("list argument element must be a dict"); }
        np += jo_items(args->v[i], pairs + np, 0);
      }
    } else if (args) {
      json_free(parsed);
      FAIL("unsupported arguments type");
    }
  }
  jbuf body = {0};
  jb_puts(&body, "<function=");
  if (nm) jb_put(&body, nm->s, nm->n);
  jb_puts(&body, ">\n");
  for (size_t i = 0; i < np; i++) {
    jb_puts(&body, "<parameter=");
    jb_puts(&body, pairs[i].k);
    jb_puts(&body, ">\n");
    if (pairs[i].v->t == J_STR) jb_put(&body, pairs[i].v->s, pairs[i].v->n);
    else jb_dumps(&body, pairs[i].v);
    jb_puts(&body, "\n</parameter>\n");
  }
  jb_puts(&body, "</function>\n");
  jb_putc(&body, 0);
  const size_t bn = body.n - 1;
  const char *bp = sg_own(s, body.p);
  free(pairs);
  json_free(parsed);
  sg_lit(s, "<tool_call>\n", 1);
  sg_add(s, bp, bn, 0);
  sg_lit(s, "</tool_call>", 1);
  return 0;
}

static int tools_block(segs *s, const jv *tools, char *err, size_t errn) {
  sg_lit(s, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", 1);
  for (size_t i = 0; i < tools->n; i++) {
    const jv *t = tools->v[i];
    if (t->t != J_OBJ) FAIL("unsupported tool spec");
    const jv *fn = jo_get(t, "function"), *ty = jo_get(t, "type");
    jbuf b = {0};
    if (fn && ty && ty->t == J_STR && !strcmp(ty->s, "function")) {
      jb_dumps(&b, t);
    } else {   // {"function": ...} or a bare function schema: wrapped as {"type": "function", "function": ...}
      jb_puts(&b, "{\"type\": \"function\", \"function\": ");
      jb_dumps(&b, fn ? fn : t);
      jb_putc(&b, '}');
    }
    jb_putc(&b, 0);
    const size_t n = b.n - 1;
    sg_add(s, sg_own(s, b.p), n, 0);
    sg_lit(s, "\n", 1);
  }
  sg_lit(s, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", 1);
  sg_lit(s, "<tool_call>\n", 1);
  sg_lit(s, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n", 0);
  sg_lit(s, "</tool_call>", 1);
  return 0;
}

// ---------------------------------------------------------------------------------------------------- the conversation
static int build(segs *s, const jv *messages, const jv *tools, const chat_opts *o, char *err, size_t errn) {
  const char *eff;
  if (effective_effort(o, &eff, err, errn)) return -1;
  const int preserve = o->preserve_thinking != 0;
  if (!messages || messages->t != J_ARR) FAIL("messages must be a list");
  size_t n = messages->n;
  msgv *m = calloc(n + 1, sizeof *m);
  size_t last_user = (size_t)-1;
  for (size_t i = 0; i < n; i++) {
    const jv *x = messages->v[i];
    if (x->t != J_OBJ) { free(m); FAIL("a message must be an object"); }
    const jv *r = jo_get(x, "role");
    if (!r) { free(m); FAIL("a message has no role"); }
    const char *role = r->t == J_STR ? r->s : NULL;
    if (role && !strcmp(role, "developer")) role = "system";
    int ok = 0;
    for (int k = 0; role && k < 4; k++)
      if (!strcmp(role, ROLES[k])) ok = 1;
    if (!ok) { free(m); FAIL("unsupported message role, expected ('system', 'user', 'assistant', 'tool')"); }
    const jv *rc = jo_get(x, "reasoning_content");
    if (!rc) rc = jo_get(x, "reasoning");
    m[i] = (msgv){role, jo_get(x, "content"), rc, jo_get(x, "tool_calls"), x, NULL, 0};
    if (!strcmp(role, "user")) last_user = i;
  }
  if (!preserve && last_user != (size_t)-1)   // no user turn: keep all reasoning rather than guess a history boundary
    for (size_t i = 0; i < last_user; i++)
      if (!strcmp(m[i].role, "assistant")) m[i].clear_reasoning = 1;
  reorder_tools(s, m, n);

  // the effort sentence is a system turn of its own in front of the conversation; the tools block goes into it
  char *sentence = malloc(64);
  snprintf(sentence, 64, "Reasoning effort is set to %s.", eff);
  sg_own(s, sentence);
  const int has_tools = tools && tools->t == J_ARR && tools->n;
  msgv first = {"system", NULL, NULL, NULL, NULL, sentence, 0};
  for (size_t i = 0; i <= n; i++) {
    const msgv *v = i == 0 ? &first : &m[i - 1];
    if (!strcmp(v->role, "system")) {
      sg_lit(s, "<|im_start|>system\n", 1);
      const size_t before = s->n;
      if (render_content(s, v->content, v->text, err, errn)) { free(m); return -1; }
      int nonempty = 0;
      for (size_t k = before; k < s->n; k++) nonempty |= s->v[k].n > 0;
      if (i == 0 && has_tools) {
        if (nonempty) sg_lit(s, "\n\n", 1);
        if (tools_block(s, tools, err, errn)) { free(m); return -1; }
      }
      sg_lit(s, "<|im_end|>\n", 1);
    } else if (!strcmp(v->role, "user")) {
      sg_lit(s, "<|im_start|>user\n", 1);
      if (render_content(s, v->content, NULL, err, errn)) { free(m); return -1; }
      sg_lit(s, "<|im_end|>\n", 1);
    } else if (!strcmp(v->role, "tool")) {
      sg_lit(s, "<|im_start|>tool\n", 1);
      if (render_content(s, v->content, NULL, err, errn)) { free(m); return -1; }
      sg_lit(s, "\n<|im_end|>\n", 1);
    } else {   // assistant
      sg_lit(s, "<|im_start|>assistant\n", 1);
      segs block = {.images = s->images};
      if (render_content(&block, v->content, NULL, err, errn)) { sg_free(&block); free(m); return -1; }
      for (size_t k = 0; k < block.n; k++) {   // the outer whitespace of the content's data, up to the first non-data segment
        if (!block.v[k].n) continue;
        if (block.v[k].special) break;
        py_lstrip(&block.v[k]);
        if (block.v[k].n) break;
      }
      for (size_t k = block.n; k-- > 0;) {
        if (!block.v[k].n) continue;
        if (block.v[k].special) break;
        py_rstrip(&block.v[k]);
        if (block.v[k].n) break;
      }
      const char *rp;
      size_t rn;
      if (v->clear_reasoning) { rp = ""; rn = 0; }
      else if (reasoning_text(s, v->reasoning, &rp, &rn, err, errn)) { sg_free(&block); free(m); return -1; }
      const char *q;
      size_t qn;
      tok_trim(rp, rn, &q, &qn);
      sg_lit(s, "<think>", 1);
      sg_add(s, q, qn, 0);
      sg_lit(s, "</think>", 1);
      for (size_t k = 0; k < block.n; k++) sg_add(s, block.v[k].p, block.v[k].n, block.v[k].special);
      // the strings the block's segments point into are the conversation's (message JSON) or `own` strings of the block: hand those over
      for (size_t k = 0; k < block.nown; k++) sg_own(s, block.own[k]);
      free(block.own);
      free(block.v);
      const jv *tc = v->tool_calls;
      if (tc && tc->t == J_ARR) {
        for (size_t k = 0; k < tc->n; k++)
          if (tool_call_segs(s, tc->v[k], err, errn)) { free(m); return -1; }
      } else if (tc && !(tc->t == J_NULL || (tc->t == J_BOOL && !tc->b) || (tc->t == J_STR && !tc->n) || (tc->t == J_NUM && tc->num == 0))) {
        free(m);
        FAIL("tool_calls must be a list");
      }
      sg_lit(s, "<|im_end|>", 1);
      sg_lit(s, "\n", 1);
    }
  }
  free(m);
  sg_lit(s, "<|im_start|>assistant\n", 1);
  sg_lit(s, "<think>", 1);
  if (!strcmp(eff, "off")) sg_lit(s, "</think>", 1);
  return 0;
}

int chat_encode(const tok *t, const jv *messages, const jv *tools, const chat_opts *o, ids *out, char *err, size_t errn) {
  segs s = {.images = o->images};
  int rc = build(&s, messages, tools, o, err, errn);
  for (size_t i = 0; !rc && i < s.n; i++)
    if (s.v[i].special ? tok_encode(t, s.v[i].p, s.v[i].n, out) : tok_encode_text(t, s.v[i].p, s.v[i].n, out)) {
      snprintf(err, errn, "the conversation is not valid UTF-8");
      rc = -1;
    }
  sg_free(&s);
  return rc;
}

// ---------------------------------------------------------------------------------------------------- the model's tool calls
// A call is "<tool_call>\n<function=NAME>\n" + parameters + "</function>\n</tool_call>" (a \r before a newline is accepted); a parameter is
// "<parameter=KEY>\n" + VALUE + "\n</parameter>" with a newline in front of every one but the first; a value is that text where the tool's schema types it "string", else the JSON it parses as, else the text.
static int nl_at(const char *t, size_t n, size_t i, size_t *len) {   // "\n" or "\r\n" at i
  if (i < n && t[i] == '\n') { *len = 1; return 1; }
  if (i + 1 < n && t[i] == '\r' && t[i + 1] == '\n') { *len = 2; return 1; }
  return 0;
}
static int at(const char *t, size_t n, size_t i, const char *lit) {
  const size_t l = strlen(lit);
  return i + l <= n && !memcmp(t + i, lit, l);
}

// one parameter at body[m...] (after its leading newline, if any): the key and value spans and the end of "</parameter>", or 0
static size_t one_param(const char *b, size_t n, size_t m, size_t *ks, size_t *ke, size_t *vs, size_t *ve) {
  if (!at(b, n, m, "<parameter=")) return 0;
  size_t k = m + 11, nl;
  *ks = k;
  while (k < n && !(b[k] == '>' && nl_at(b, n, k + 1, &nl))) k++;
  if (k >= n) return 0;
  *ke = k;
  nl_at(b, n, k + 1, &nl);
  *vs = k + 1 + nl;
  for (size_t v = *vs; v < n; v++)
    if (nl_at(b, n, v, &nl) && at(b, n, v + nl, "</parameter>")) {
      *ve = v;
      return v + nl + 12;
    }
  return 0;
}

size_t chat_parse_calls(const char *t, size_t n, const jv *tools, chat_call **calls, size_t *used) {
  size_t i = 0, nc = 0, cap = 0, good = 0;
  *calls = NULL;
  for (;;) {
    size_t j = i;
    while (j < n && (t[j] == ' ' || t[j] == '\t' || t[j] == '\r' || t[j] == '\n')) j++;
    size_t nl;
    if (!at(t, n, j, "<tool_call>")) break;
    j += 11;
    const char *close = NULL;   // the first </tool_call> delimits the call
    for (size_t k = j; k + 12 <= n; k++)
      if (!memcmp(t + k, "</tool_call>", 12)) { close = t + k; break; }
    if (!close) break;
    const size_t end = (size_t)(close - t);   // inner = t[j, end)
    if (!nl_at(t, end, j, &nl)) break;
    j += nl;
    if (!at(t, end, j, "<function=")) break;
    j += 10;
    size_t a = j;
    while (j < end && !(t[j] == '>' && nl_at(t, end, j + 1, &nl))) j++;
    if (j >= end) break;
    const size_t name_end = j;
    nl_at(t, end, j + 1, &nl);
    j += 1 + nl;
    // the inner text must end with "</function>" + newline: that is where the parameters stop
    size_t body_end = end;
    if (end >= 2 && t[end - 1] == '\n') body_end = end - 1 - (end >= 3 && t[end - 2] == '\r' ? 1 : 0); else break;
    if (body_end < 11 || body_end - 11 < j || memcmp(t + body_end - 11, "</function>", 11)) break;
    body_end -= 11;
    // the parameters: leftmost matches of (^|newline)<parameter=...
    const char *b = t + j;
    const size_t bn = body_end - j;
    jbuf args = {0};
    jb_putc(&args, '{');
    char **keys = NULL;
    jv **vals = NULL;
    size_t npar = 0;
    for (size_t m = 0; m < bn;) {
      size_t ks, ke, vs, ve, e = 0, nlm = 0;
      int tried = 0;
      if (m == 0 && at(b, bn, 0, "<parameter=")) tried = 1, e = one_param(b, bn, 0, &ks, &ke, &vs, &ve);
      if (!e && nl_at(b, bn, m, &nlm) && at(b, bn, m + nlm, "<parameter=")) tried = 1, e = one_param(b, bn, m + nlm, &ks, &ke, &vs, &ve);
      if (!e && tried) break;   // no end after this start, so none after a later one: looking again from each would be quadratic
      if (!e) { m++; continue; }
      keys = realloc(keys, (npar + 1) * sizeof *keys);
      vals = realloc(vals, (npar + 1) * sizeof *vals);
      keys[npar] = strndup(b + ks, ke - ks);
      // a parameter the schema types "string" stays text (but for the null of a type list that allows it); any other is its own JSON, and the text itself where it is none
      const jv *ty = chat_param_type(tools, t + a, name_end - a, keys[npar]), *all = chat_param_schema(tools, t + a, name_end - a, keys[npar]);
      int text = ty && ty->t == J_STR && !strcmp(ty->s, "string");
      for (size_t i = 0; text && ve - vs == 4 && !memcmp(b + vs, "null", 4) && all->t == J_ARR && i < all->n; i++)
        if (all->v[i]->t == J_STR && !strcmp(all->v[i]->s, "null")) text = 0;
      char err[128];
      jv *v = text ? NULL : json_parse(b + vs, ve - vs, err, sizeof err);
      if (!v) {   // a string value: a throwaway string node
        v = calloc(1, sizeof *v);
        v->t = J_STR;
        v->s = strndup(b + vs, ve - vs);
        v->n = ve - vs;
      }
      vals[npar++] = v;
      m = e;
    }
    // a dict: a repeated key keeps its first position and its last value
    const jv dict = {.t = J_OBJ, .n = npar, .k = keys, .v = vals};
    jo_item *it = malloc((npar ? npar : 1) * sizeof *it);
    const size_t outn = jo_items(&dict, it, 0);
    for (size_t p = 0; p < outn; p++) {
      if (p) jb_puts(&args, ", ");
      jb_str(&args, it[p].k, strlen(it[p].k));
      jb_puts(&args, ": ");
      jb_dumps(&args, it[p].v);
    }
    free(it);
    for (size_t p = 0; p < npar; p++) { free(keys[p]); json_free(vals[p]); }
    free(keys);
    free(vals);
    jb_putc(&args, '}');
    jb_putc(&args, 0);
    if (nc == cap) {
      cap = cap ? cap * 2 : 4;
      *calls = realloc(*calls, cap * sizeof **calls);
    }
    (*calls)[nc++] = (chat_call){strndup(t + a, name_end - a), args.p};
    i = good = end + 12;
  }
  *used = good;
  return nc;
}
