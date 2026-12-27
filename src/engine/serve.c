#define _GNU_SOURCE
#include "serve.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "http.h"
#include "image.h"
#include "json.h"
#include "model_api.h"
#include "run_base.h"   // SPEC_ROWS_MAX
#include "sample.h"

#define STOP_MAX 16

static serve_opts g_opt;   // the defaults of a request (serve_run)
static int g_ctl;          // the control socket to the supervisor (serve_run)

// Every request ends here, whatever happened to it: its client socket is closed and the supervisor told ("D"), which counts the requests a worker holds.
static void client_done(int fd) {
  close(fd);
  send(g_ctl, "D", 1, MSG_NOSIGNAL);
}

void serve_opts_init(serve_opts *o) {   // the checkpoint's generation_config.json and the model's chat defaults
  *o = (serve_opts){.temp = 1.0, .top_p = MODEL_TOP_P, .top_k = MODEL_TOP_K, .max_tokens = -1, .co = MODEL_CHAT_OPTS, .name = MODEL_ID, .draft = 1, .image_max_pixels = 2048 * 2048};
}

static volatile sig_atomic_t g_stop;
static void on_signal(int s) { (void)s; g_stop = 1; }

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

// xorshift64* seeded once from /dev/urandom: ids, and the seed of a request that names none (a clock-based seed repeats within a second)
static uint64_t rand64(void) {
  static uint64_t st;
  if (!st) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f || fread(&st, sizeof st, 1, f) != 1) st = (uint64_t)time(NULL) * 2654435761u ^ (uint64_t)getpid();
    if (f) fclose(f);
    st |= 1;
  }
  st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
  return st * 2685821657736338717ull;
}

// the prefill's cancel check (run_set_cancel): the client left, or the server is stopping
static int cancel_prefill(void *fd) { return g_stop || http_peer_gone((int)(intptr_t)fd); }

// ---------------------------------------------------------------------------------------------------- request
typedef struct {
  jv *doc;
  const jv *messages, *tools;
  chat_opts co;
  char effort[16];
  int stream, include_usage, ignore_eos;
  long max_tokens, min_tokens;   // max_tokens < 0: up to the context
  double temp, top_p;
  int top_k;
  uint64_t seed;
  char *stop[STOP_MAX];
  int nstop;
  char model[128];
} req;

static void req_free(req *q) {
  for (int i = 0; i < q->nstop; i++) free(q->stop[i]);
  json_free(q->doc);
  memset(q, 0, sizeof *q);
}

static int is_int(const jv *v) { return v->t == J_NUM && v->is_int; }

// Reads the optional numeric field `key` in [lo, hi]. Returns 0, or -1 after writing the 400.
static int num_field(int fd, const jv *doc, const char *key, double lo, double hi, double *out, int need_int) {
  const jv *v = jo_get(doc, key);
  if (!v || v->t == J_NULL) return 0;
  if (v->t != J_NUM || (need_int && !is_int(v)) || v->num < lo || v->num > hi) {
    HTTP_BAD(fd, "'%s' must be %s in [%g, %g]", key, need_int ? "an integer" : "a number", lo, hi);
    return -1;
  }
  *out = v->num;
  return 0;
}

// fields the engine does not implement: present with a non-default value means a 400, never a silent change of behaviour
static const char *unsupported(const jv *doc) {
  static const struct { const char *key; double dflt; } nums[] = {{"presence_penalty", 0}, {"frequency_penalty", 0}, {"repetition_penalty", 1}, {"min_p", 0}, {"top_logprobs", 0}};
  for (size_t i = 0; i < sizeof nums / sizeof *nums; i++) {
    const jv *v = jo_get(doc, nums[i].key);
    if (v && v->t != J_NULL && !(v->t == J_NUM && v->num == nums[i].dflt)) return nums[i].key;
  }
  const jv *v;
  if ((v = jo_get(doc, "n")) && v->t != J_NULL && !(v->t == J_NUM && v->num == 1)) return "n";
  if ((v = jo_get(doc, "logprobs")) && v->t != J_NULL && !(v->t == J_BOOL && !v->b)) return "logprobs";
  if ((v = jo_get(doc, "logit_bias")) && v->t != J_NULL && !(v->t == J_OBJ && v->n == 0)) return "logit_bias";
  if ((v = jo_get(doc, "functions")) && v->t != J_NULL) return "functions (use tools)";
  if ((v = jo_get(doc, "function_call")) && v->t != J_NULL) return "function_call (use tool_choice)";
  if ((v = jo_get(doc, "response_format")) && v->t != J_NULL) {
    const jv *t = jo_get(v, "type");
    if (!(t && t->t == J_STR && !strcmp(t->s, "text"))) return "response_format";
  }
  static const char *const GUIDED[] = {"guided_json", "guided_regex", "guided_choice", "guided_grammar"};
  for (int i = 0; i < 4; i++)
    if ((v = jo_get(doc, GUIDED[i])) && v->t != J_NULL) return "guided decoding";
  return NULL;
}

// Parses and validates the body. Returns 0, or -1 after writing the 400.
static int parse_request(int fd, const char *body, size_t n, req *q) {
  memset(q, 0, sizeof *q);
  char err[256];
  q->doc = json_parse(body, n, err, sizeof err);
  if (!q->doc) return HTTP_BAD(fd, "%s", err), -1;
  const jv *d = q->doc, *v;
  if (d->t != J_OBJ) return HTTP_BAD(fd, "the request body must be a JSON object"), -1;
  snprintf(q->model, sizeof q->model, "%s", (v = jo_get(d, "model")) && v->t == J_STR ? v->s : g_opt.name);
  q->messages = jo_get(d, "messages");
  if (!q->messages || q->messages->t != J_ARR) return HTTP_BAD(fd, "'messages' must be an array"), -1;
  const char *u = unsupported(d);
  if (u) return HTTP_BAD(fd, "'%s' is not supported by this engine", u), -1;

  q->tools = jo_get(d, "tools");
  if (q->tools && q->tools->t == J_NULL) q->tools = NULL;
  if (q->tools) {
    if (q->tools->t != J_ARR) return HTTP_BAD(fd, "'tools' must be an array"), -1;
    for (size_t i = 0; i < q->tools->n; i++) {
      const jv *f = jo_get(q->tools->v[i], "function"), *ty = jo_get(q->tools->v[i], "type"), *nm = jo_get(f, "name");
      if (!ty || ty->t != J_STR || strcmp(ty->s, "function") || !nm || nm->t != J_STR || !nm->n)
        return HTTP_BAD(fd, "tools[%zu] must be {\"type\": \"function\", \"function\": {\"name\": ...}}", i), -1;
    }
  }
  if ((v = jo_get(d, "tool_choice")) && v->t != J_NULL) {
    if (v->t == J_STR && !strcmp(v->s, "none")) q->tools = NULL;
    else if (!(v->t == J_STR && !strcmp(v->s, "auto"))) return HTTP_BAD(fd, "tool_choice other than \"auto\" or \"none\" is not supported by this engine"), -1;
  }
  if ((v = jo_get(d, "stream")) && v->t != J_NULL) {
    if (v->t != J_BOOL) return HTTP_BAD(fd, "'stream' must be a boolean"), -1;
    q->stream = v->b;
  }
  if ((v = jo_get(d, "stream_options")) && v->t != J_NULL) {
    const jv *iu = jo_get(v, "include_usage");
    if (v->t != J_OBJ || (iu && iu->t != J_BOOL)) return HTTP_BAD(fd, "'stream_options' must be {\"include_usage\": boolean}"), -1;
    q->include_usage = iu && iu->b;
  }
  if ((v = jo_get(d, "ignore_eos")) && v->t != J_NULL) {
    if (v->t != J_BOOL) return HTTP_BAD(fd, "'ignore_eos' must be a boolean"), -1;
    q->ignore_eos = v->b;
  }
  double x;
  q->max_tokens = g_opt.max_tokens;
  x = -1;
  if (num_field(fd, d, "max_tokens", 1, 1e9, &x, 1)) return -1;
  if (x > 0) q->max_tokens = (long)x;
  if (num_field(fd, d, "max_completion_tokens", 1, 1e9, &x, 1)) return -1;
  if (jo_get(d, "max_completion_tokens") && jo_get(d, "max_completion_tokens")->t == J_NUM) q->max_tokens = (long)x;
  x = 0;
  if (num_field(fd, d, "min_tokens", 0, 1e9, &x, 1)) return -1;
  q->min_tokens = (long)x;
  q->temp = g_opt.temp;
  q->top_p = g_opt.top_p;
  q->top_k = g_opt.top_k;
  if (num_field(fd, d, "temperature", 0, 2, &q->temp, 0)) return -1;
  if (num_field(fd, d, "top_p", 1e-6, 1, &q->top_p, 0)) return -1;
  x = g_opt.top_k;
  if (num_field(fd, d, "top_k", -1, 1e9, &x, 1)) return -1;
  q->top_k = x < 1 ? 0 : (int)x;   // 0 and -1 turn it off
  x = 0;
  if ((v = jo_get(d, "seed")) && v->t != J_NULL) {
    if (num_field(fd, d, "seed", 0, 9007199254740991.0, &x, 1)) return -1;
    q->seed = (uint64_t)x + 1;
  } else {
    q->seed = rand64();
  }
  if ((v = jo_get(d, "stop")) && v->t != J_NULL) {
    if (v->t == J_STR) {
      if (!v->n || strlen(v->s) != v->n) return HTTP_BAD(fd, "'stop' strings must not be empty or hold a NUL"), -1;
      q->stop[q->nstop++] = strdup(v->s);
    } else if (v->t == J_ARR && v->n <= STOP_MAX) {
      for (size_t i = 0; i < v->n; i++) {
        if (v->v[i]->t != J_STR || !v->v[i]->n || strlen(v->v[i]->s) != v->v[i]->n) return HTTP_BAD(fd, "'stop' must be a string or an array of non-empty strings without NUL"), -1;
        q->stop[q->nstop++] = strdup(v->v[i]->s);
      }
    } else {
      return HTTP_BAD(fd, "'stop' must be a string or an array of at most %d strings", STOP_MAX), -1;
    }
  }
  // chat template inputs: chat_template_kwargs and the OpenAI-style top-level reasoning_effort
  // the model's defaults (MODEL_CHAT_OPTS, or redline.yml's): e.g. Qwen3.8 serves medium (no effort text in the prompt; the template's own default, xhigh, stays in chat.c)
  q->co = g_opt.co;
  const jv *kw = jo_get(d, "chat_template_kwargs");
  if (kw && kw->t != J_NULL && kw->t != J_OBJ) return HTTP_BAD(fd, "'chat_template_kwargs' must be an object"), -1;
  if ((v = jo_get(kw, "enable_thinking"))) {
    if (v->t != J_BOOL) return HTTP_BAD(fd, "chat_template_kwargs.enable_thinking must be a boolean"), -1;
    q->co.think = v->b;
  }
  if ((v = jo_get(kw, "preserve_thinking"))) {
    if (v->t != J_BOOL) return HTTP_BAD(fd, "chat_template_kwargs.preserve_thinking must be a boolean"), -1;
    q->co.preserve_thinking = v->b;
  }
  v = jo_get(kw, "reasoning_effort");
  if (!v) v = jo_get(d, "reasoning_effort");
  if (v && v->t != J_NULL) {
    if (v->t != J_STR) return HTTP_BAD(fd, "'reasoning_effort' must be a string"), -1;
    memcpy(q->effort, v->n < sizeof q->effort ? v->s : "?", v->n < sizeof q->effort ? v->n + 1 : 2);   // too long to be any template's level
    q->co.effort = q->effort;
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------------- output pipeline
// model tokens -> bytes -> [reasoning | content] -> UTF-8 repair -> tool-call detector -> stop strings -> client
typedef struct {
  int fd, stream, dead;
  const req *q;
  const tok *t;
  char id[40];
  long created;
  // channel state
  int in_reasoning, skip_nl, in_header;   // in_header: a section header's text (model_header), not content
  char hdr[64];                // the header's text so far (model_header_channel reads it where the header names the channel)
  size_t hn;
  jbuf ubuf[2];                // incomplete UTF-8 tail per channel (0 content, 1 reasoning)
  jbuf tpend, tbuf, spend;     // tool-marker holdback, text from the marker on, stop-string holdback
  int in_tool, stopped;
  // non-stream accumulators
  jbuf content, reasoning;
  size_t ncalls;
  jbuf calls;                  // non-stream: the tool_calls array body
} gen;

static void gen_head(gen *g, jbuf *b) {
  jb_printf(b, "data: {\"id\": \"%s\", \"object\": \"chat.completion.chunk\", \"created\": %ld, \"model\": ", g->id, g->created);
  jb_str(b, g->q->model, strlen(g->q->model));
  jb_puts(b, ", \"choices\": [");
}

static void gen_send(gen *g, jbuf *b) {
  jb_puts(b, "\n\n");
  if (!g->dead && http_send(g->fd, b->p, b->n)) g->dead = 1;
}

// one delta chunk carrying a text field
static void emit_text(gen *g, const char *key, jbuf *acc, const char *s, size_t n) {
  if (!n || g->dead) return;
  if (!g->stream) { jb_put(acc, s, n); return; }
  jbuf b = {0};
  gen_head(g, &b);
  jb_printf(&b, "{\"index\": 0, \"delta\": {\"%s\": ", key);
  jb_str(&b, s, n);
  jb_puts(&b, "}, \"finish_reason\": null}]}");
  gen_send(g, &b);
  jb_free(&b);
}

static const char REPLACEMENT[] = "\xEF\xBF\xBD";

// complete, valid UTF-8 only goes on; an incomplete tail waits for the next token, an invalid byte becomes U+FFFD
static size_t u8_seq(const unsigned char *s, size_t n) {   // length of the valid sequence at s; 0 invalid; n + 1 incomplete (prefix of one)
  unsigned char c = s[0];
  size_t need = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
  if (!need) return 0;
  for (size_t i = 1; i < need && i < n; i++) {
    if ((s[i] & 0xC0) != 0x80) return 0;
    if (i == 1 && ((c == 0xE0 && s[1] < 0xA0) || (c == 0xED && s[1] >= 0xA0) || (c == 0xF0 && s[1] < 0x90) || (c == 0xF4 && s[1] >= 0x90))) return 0;
  }
  return n < need ? n + 1 : need;
}

static void stage_stop(gen *g, const char *s, size_t n, int final);

static void stage_tool(gen *g, const char *s, size_t n, int final) {
  static const char M[] = MODEL_TOOL_MARK;
  const size_t ml = sizeof M - 1;
  if (g->in_tool) { jb_put(&g->tbuf, s, n); return; }
  jb_put(&g->tpend, s, n);
  char *p = g->tpend.p;
  size_t len = g->tpend.n;
  if (!p) return;
  char *hit = memmem(p, len, M, ml);
  if (hit) {
    stage_stop(g, p, (size_t)(hit - p), 1);
    g->in_tool = !g->stopped;
    if (g->in_tool) jb_put(&g->tbuf, hit, len - (size_t)(hit - p));
    g->tpend.n = 0;
    return;
  }
  size_t hold = 0;
  if (!final)
    for (size_t k = len < ml - 1 ? len : ml - 1; k > 0; k--)
      if (!memcmp(p + len - k, M, k)) { hold = k; break; }
  stage_stop(g, p, len - hold, final);
  memmove(p, p + len - hold, hold);
  g->tpend.n = hold;
}

static void stage_stop(gen *g, const char *s, size_t n, int final) {
  if (g->stopped) return;
  jb_put(&g->spend, s, n);
  char *p = g->spend.p;
  size_t len = g->spend.n;
  if (!p) return;
  size_t cut = len;
  int found = 0;
  for (int i = 0; i < g->q->nstop; i++) {
    const char *st = g->q->stop[i];
    char *h = memmem(p, len, st, strlen(st));
    if (h && (size_t)(h - p) < cut) { cut = (size_t)(h - p); found = 1; }
  }
  if (found) {
    emit_text(g, "content", &g->content, p, cut);
    g->spend.n = 0;
    g->stopped = 1;
    return;
  }
  size_t hold = 0;
  if (!final)
    for (int i = 0; i < g->q->nstop; i++) {
      size_t sl = strlen(g->q->stop[i]);
      for (size_t k = len < sl - 1 ? len : sl - 1; k > hold; k--)
        if (!memcmp(p + len - k, g->q->stop[i], k)) { hold = k; break; }
    }
  emit_text(g, "content", &g->content, p, len - hold);
  memmove(p, p + len - hold, hold);
  g->spend.n = hold;
}

static void channel_feed(gen *g, int ch, const char *s, size_t n, int final) {
  jbuf *u = &g->ubuf[ch];
  jb_put(u, s, n);
  size_t i = 0;
  jbuf ok = {0};
  while (u->p && i < u->n) {
    size_t k = u8_seq((const unsigned char *)u->p + i, u->n - i);
    if (k == u->n - i + 1) {   // incomplete tail
      if (!final) break;
      k = 0;
    }
    if (k) { jb_put(&ok, u->p + i, k); i += k; }
    else { jb_put(&ok, REPLACEMENT, 3); i++; }
  }
  if (u->p) { memmove(u->p, u->p + i, u->n - i); u->n -= i; }
  if (ok.n) {
    if (ch == 0) stage_tool(g, ok.p, ok.n, 0);
    else emit_text(g, "reasoning_content", &g->reasoning, ok.p, ok.n);
  }
  if (final && ch == 0) stage_tool(g, "", 0, 1);
  jb_free(&ok);
}

static void random_hex(char *out, size_t n) {
  for (size_t i = 0; i < n; i++) out[i] = "0123456789abcdef"[rand64() >> 60];
  out[n] = 0;
}

// the tool calls at the end of the output (or, when the text does not parse as calls, plain content)
static void finish_tools(gen *g) {
  if (!g->in_tool || g->tbuf.n == 0) return;
  chat_call *calls;
  size_t used, nc = chat_parse_calls(g->tbuf.p, g->tbuf.n, g->q->tools, &calls, &used);
  for (size_t i = 0; i < nc; i++) {
    if (!calls[i].name) {   // text between two calls
      emit_text(g, "content", &g->content, calls[i].args, strlen(calls[i].args));
      continue;
    }
    char id[40] = "call_";
    random_hex(id + 5, 24);
    jbuf b = {0};
    if (g->stream) {
      gen_head(g, &b);
      jb_printf(&b, "{\"index\": 0, \"delta\": {\"tool_calls\": [{\"index\": %zu, \"id\": \"%s\", \"type\": \"function\", \"function\": {\"name\": ", g->ncalls, id);
      jb_str(&b, calls[i].name, strlen(calls[i].name));
      jb_puts(&b, ", \"arguments\": ");
      jb_str(&b, calls[i].args, strlen(calls[i].args));
      jb_puts(&b, "}}]}, \"finish_reason\": null}]}");
      gen_send(g, &b);
    } else {
      if (g->ncalls) jb_puts(&g->calls, ", ");
      jb_printf(&g->calls, "{\"id\": \"%s\", \"type\": \"function\", \"function\": {\"name\": ", id);
      jb_str(&g->calls, calls[i].name, strlen(calls[i].name));
      jb_puts(&g->calls, ", \"arguments\": ");
      jb_str(&g->calls, calls[i].args, strlen(calls[i].args));
      jb_puts(&g->calls, "}}");
    }
    g->ncalls++;
    jb_free(&b);
  }
  chat_calls_free(calls, nc);
  if (used < g->tbuf.n) emit_text(g, "content", &g->content, g->tbuf.p + used, g->tbuf.n - used);   // what is not a call is content
}

// ---------------------------------------------------------------------------------------------------- chat requests
typedef struct {
  const red *r;
  const tok *t;
  run *rn;
  float *logits;
} ctx;

static void gen_free(gen *g) {
  for (int i = 0; i < 2; i++) jb_free(&g->ubuf[i]);
  jb_free(&g->tpend); jb_free(&g->tbuf); jb_free(&g->spend);
  jb_free(&g->content); jb_free(&g->reasoning); jb_free(&g->calls);
}

// One chat request from its prefill to its last token. When the model batches (run_batch_max > 1) several are in progress at once, each on a session it holds,
// and their steps run together (serve_run).
typedef struct task {
  int fd;
  jbuf body;
  req q;
  ids prompt;
  gen g;
  sampler sm;   // the host sampler: the first token, and every token of a request the device cannot pick for
  int sid, reused, devpick, spec, begun, fatal, refused;
  long max_new, produced, spec_steps, spec_drafted;
  int32_t queue[16];   // a step's tokens, emitted one at a time
  int qn, qi;
  int32_t cur;         // the token being emitted, at position pos
  int pos;
  const char *finish;
  double t0, t_prefill, t_dec0;
  int32_t *out;        // the tokens produced, to hand the fed ones to the cache
  struct task *next;
} task;

// The token k->cur through the output pipeline. Returns 1 while the request wants another token, 0 when it is over (k->finish says why).
static int task_feed(ctx *c, task *k) {
  gen *g = &k->g;
  const int32_t cur = k->cur;
  if (model_stop(cur) && !k->q.ignore_eos) return 0;
  int ch = model_channel(cur);
  if (g->in_header && model_header_end(cur)) ch = model_header_channel(g->hdr, g->hn);
  const int lit = model_tool_text(cur) && (g->in_tool || model_tool_start(cur));
  if (ch >= 0) g->in_header = 0;
  if (!g->in_tool && model_header(cur)) {
    g->in_header = 1;
    g->hn = 0;
  } else if ((ch >= 0 && ch != g->in_reasoning) || lit) {
    if (ch >= 0 && ch != g->in_reasoning) {   // the reasoning ends (the newlines right after it are not content), or begins
      if (g->in_reasoning) channel_feed(g, 1, "", 0, 1);
      g->in_reasoning = ch;
      g->skip_nl = !ch;
    }
    if (lit) {   // a special token that is part of a tool call's text (MODEL_TOOL_MARK and what follows it)
      const uint8_t *piece;
      const size_t len = tok_piece(c->t, cur, &piece);
      g->skip_nl = 0;
      channel_feed(g, 0, (const char *)piece, len, 0);
    }
  } else if (g->in_header) {
    const uint8_t *piece;
    const size_t len = tok_is_special(c->t, cur) ? 0 : tok_piece(c->t, cur, &piece);
    if (len && g->hn + len < sizeof g->hdr) { memcpy(g->hdr + g->hn, piece, len); g->hn += len; }
  } else if (!tok_is_special(c->t, cur)) {
    const uint8_t *piece;
    size_t len = tok_piece(c->t, cur, &piece);
    if (g->skip_nl && !g->in_reasoning)
      while (len && *piece == '\n') { piece++; len--; }
    if (len) {
      g->skip_nl = 0;
      channel_feed(g, g->in_reasoning ? 1 : 0, (const char *)piece, len, 0);
    }
  }
  k->out[k->produced++] = cur;
  if (g->stopped) return 0;
  if (k->produced >= k->max_new) { k->finish = "length"; return 0; }
  if (g->dead || g_stop || http_peer_gone(k->fd)) { g->dead = 1; return 0; }
  return 1;
}

static int task_begin(ctx *c, task *k);

// the levels clients can ask for, over all models; a model takes some or all of them
static int effort_level(const char *e) {
  static const char *const L[] = {"low", "medium", "high", "xhigh", "max"};
  for (size_t i = 0; i < sizeof L / sizeof *L; i++)
    if (!strcmp(e, L[i])) return 1;
  return 0;
}

static void images_free(run_image *im, int n) {
  for (int i = 0; i < n; i++) free((void *)im[i].rgb);
}

// The request's images into the prompt: each pad of chat_encode's becomes one a merged patch, and im[i] says where, with the pixels the prefill reads (the caller's to free).
// -1: the request is answered.
static int images_open(int fd, const chat_images *urls, ids *prompt, run_image *im) {
  const long max = g_opt.image_max_pixels < MODEL_IMAGE_MAX_PIXELS ? g_opt.image_max_pixels : MODEL_IMAGE_MAX_PIXELS;
  char err[256];
  size_t n = prompt->n;
  for (int i = 0; i < urls->n; i++) {
    if (image_open(urls->v[i].url, urls->v[i].len, MODEL_IMAGE_PROC, MODEL_IMAGE_FACTOR, MODEL_IMAGE_MIN_PIXELS, max, &im[i], err, sizeof err)) {
      HTTP_BAD(fd, "image %d: %s", i + 1, err);
      return -1;
    }
    n += (size_t)im[i].gh * im[i].gw - 1;
  }
  int32_t *v = malloc(n * sizeof *v);
  if (!v) { HTTP_BAD(fd, "out of memory"); return -1; }
  size_t o = 0;
  int k = 0;
  for (size_t p = 0; p < prompt->n; p++) {
    if (prompt->v[p] != MODEL_IMAGE_PAD || k == urls->n) { v[o++] = prompt->v[p]; continue; }
    im[k].at = (int)o;
    for (int j = 0; j < im[k].gh * im[k].gw; j++) v[o++] = MODEL_IMAGE_PAD;
    k++;
  }
  free(prompt->v);
  *prompt = (ids){v, o, o};
  return 0;
}

// Parses the request, prefills its prompt on the session it continues and feeds the first token. Returns -1 when the request is already answered (an
// invalid one: nothing to finish), 0 when it wants more tokens, 1 when it is over (task_finish sends the end).
static int task_start(ctx *c, task *k) {
  if (parse_request(k->fd, k->body.p ? k->body.p : "", k->body.n, &k->q)) return -1;
  req *q = &k->q;
  char err[512];
  chat_images urls = {0};
  if (run_has_vision(c->rn)) q->co.images = &urls;   // else image parts are refused by the template
  if (chat_encode(c->t, q->messages, q->tools, &q->co, &k->prompt, err, sizeof err)) {
    // Clients send other servers' effort names: "off" or a name that is no level, where the template does not take it, turns thinking off instead of failing
    // the request. A level the model lacks stays an error. The templates stay strict (held to the originals), so the retry is here; it changes only the thinking
    // controls, and any other fault fails it again with the first message.
    int bad = 1;
    if (q->co.effort && !effort_level(q->co.effort)) {
      char again[sizeof err];
      q->co.think = 0;
      q->co.effort = NULL;
      ids_free(&k->prompt);
      k->prompt = (ids){0};
      urls.n = 0;
      bad = chat_encode(c->t, q->messages, q->tools, &q->co, &k->prompt, again, sizeof again);
    }
    if (bad) {
      HTTP_BAD(k->fd, "%s", err);
      return -1;
    }
  }
  run_image im[RUN_IMAGES] = {0};
  if (urls.n && images_open(k->fd, &urls, &k->prompt, im)) {
    images_free(im, urls.n);
    return -1;
  }
  const int max_ctx = run_max_ctx(c->rn);
  if (k->prompt.n >= (size_t)max_ctx) {
    http_error(k->fd, 400, "invalid_request_error", "context_length_exceeded",
                "This server's maximum context length is %d tokens. However, your messages resulted in %zu tokens.", max_ctx, k->prompt.n);
    images_free(im, urls.n);
    return -1;
  }
  const long room = max_ctx - (long)k->prompt.n;
  k->max_new = q->max_tokens > 0 && q->max_tokens < room ? q->max_tokens : room;
  k->finish = "stop";
  gen *g = &k->g;
  g->fd = k->fd; g->stream = q->stream; g->q = q; g->t = c->t; g->created = (long)time(NULL);
  g->in_reasoning = model_reasoning(q->co.think, q->co.effort);
  g->in_header = MODEL_PROMPT_HEADER;   // a prompt that ends inside a header (<|start|>assistant): the model writes the rest of it
  g->hn = 0;
  memcpy(g->id, "chatcmpl-", 9);
  random_hex(g->id + 9, 24);
  if (g->stream) {   // headers and the role chunk go out before the prefill, which can take minutes on a long prompt
    static const char h[] = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    if (http_send(k->fd, h, sizeof h - 1)) g->dead = 1;
    jbuf b = {0};
    gen_head(g, &b);
    jb_puts(&b, "{\"index\": 0, \"delta\": {\"role\": \"assistant\", \"content\": \"\"}, \"finish_reason\": null}]}");
    gen_send(g, &b);
    jb_free(&b);
  }
  k->t0 = now_ms();
  // checkpoints worth keeping: the start of the last message (Qwen3.8: the generation prompt's <|im_start|>; the
  // next turn of this conversation shares everything before it), the start of the one before it (the client's last message: an edited and re-sent message shares
  // everything before it, and only a checkpoint there spares the rest of the conversation) and the end of the first message (the system prompt and tool list that
  // other conversations share); message boundaries are special tokens (model_turn_start), so they are stable when a client re-renders its history. Rounded down to the
  // 64 grid the scan checkpoints on.
  // A checkpoint ends a prefill chunk, and the chunk after it streams the weights again: ~25 ms on Qwen4 (a 100-token prompt's prefill 63 ms, 38 without the mark), whatever
  // the tail's length. The tokens a resume spares cost ~0.09 ms each, so marks below CKPT_MIN do not pay for their pass.
  enum { CKPT_MIN = 512 };
  const ids *pr = &k->prompt;
  int want[3], nwant = 0, im2 = -1, prev_im = -1, last_im = -1, nim = 0;
  for (size_t i = 0; i < pr->n; i++)
    if (model_turn_start(pr->v[i])) {
      if (++nim == 2) im2 = (int)i;   // the second message start: where message 0 ends
      prev_im = last_im;
      last_im = (int)i;
    }
  const int marks[3] = {im2, prev_im, last_im};   // ascending where they differ; a mark at or below the previous one adds nothing
  for (int m = 0; m < 3; m++) {
    const int gm = marks[m] / 64 * 64;
    if (gm >= CKPT_MIN && (!nwant || gm > want[nwant - 1])) want[nwant++] = gm;
  }
  if (run_set_images(c->rn, im, urls.n)) k->fatal = 1;   // the pick matches them, the prefill reads them
  k->sid = k->fatal ? -1 : run_session_pick(c->rn, pr->v, (int)pr->n);   // the conversation this request continues, else an empty or the least recently used session
  int rc = -1;
  int fits = 1;
  if (k->sid >= 0) run_kv_fit(c->rn, &k->sid, &(long){(long)pr->n}, 1, &fits);
  if (!fits) k->refused = 1;
  else if (k->sid >= 0) {
    run_set_cancel(c->rn, cancel_prefill, (void *)(intptr_t)k->fd);
    rc = run_prefill_cached(c->rn, pr->v, (int)pr->n, want, nwant, &k->reused);
    run_set_cancel(c->rn, NULL, NULL);
    if (!rc) rc = run_logits_last(c->rn, c->logits);
  }
  images_free(im, urls.n);
  if (rc == 1) g->dead = 1;   // cancelled between chunks: the client is gone, the run state is valid, and there is nothing to decode
  else if (rc == RUN_REFUSED) k->refused = 1;
  else if (rc && fits) k->fatal = 1;
  k->t_prefill = now_ms() - k->t0;
  sampler_init(&k->sm, (float)q->temp, (float)q->top_p, q->top_k, q->seed);
  const int greedy = q->temp <= 0;
  // The device picks the tokens after the first (argmax, or a draw from the sampled distribution when the top_k is within RUN_SAMPLE_KMAX); a request without that top_k samples on the host.
  k->devpick = greedy || (q->top_k >= 1 && q->top_k <= RUN_SAMPLE_KMAX);
  if (!k->fatal && !k->refused && run_set_sampling(c->rn, greedy || !k->devpick ? 0.f : (float)q->temp, (float)q->top_p, q->top_k, q->seed)) k->fatal = 1;
  // drafted decode (greedy or device-sampled, no min_tokens): drafts verified several at a time against the picked tokens
  k->spec = g_opt.draft && k->devpick && (q->min_tokens == 0 || q->ignore_eos);   // under ignore_eos the end-of-text token never stops the run, so min_tokens needs no masking
  k->pos = (int)pr->n;
  k->out = malloc((size_t)(k->max_new + 1) * 4);
  if (k->fatal || k->refused || g->dead) return 1;
  const int nvocab = tok_count(c->t);
  for (int i = nvocab; i < MODEL_VOCAB; i++) c->logits[i] = -INFINITY;   // padding ids are never tokens
  if (q->min_tokens > 0)
    for (int i = 0; i < MODEL_NSTOP; i++) c->logits[MODEL_STOP[i]] = -INFINITY;
  k->cur = sampler_pick(&k->sm, c->logits, MODEL_VOCAB);
  k->t_dec0 = now_ms();
  if (!task_feed(c, k)) return 1;
  // A drafted loop begins now, while the prefill's context is at hand: another request's prefill, before this one's first step, would take it from a model that keeps
  // several requests in progress. (A greedy chain begins at its first step: it only sets the next input.)
  if (k->spec && task_begin(c, k)) return 1;   // a device error (fatal) or no room for a step: the request is over
  return 0;
}

// Whether the request's next step can be part of a batched step: the device picks its tokens (run_spec_step's or run_greedy_step's)
static int task_batchable(const task *k) { return k->spec || (k->devpick && k->produced >= k->q.min_tokens); }

// Starts the device loop of a batchable request on its (current) session; 1 when its context has no room for a drafted step (the request is over)
static int task_begin(ctx *c, task *k) {
  if (!k->begun) {
    k->begun = 1;
    if (k->spec ? run_spec_begin(c->rn, k->cur) : run_greedy_begin(c->rn, k->cur, k->pos)) { k->fatal = 1; return -1; }
  }
  if (k->spec && run_spec_room(c->rn) < 1) {
    k->finish = "length";
    k->qi = k->qn = -1;   // over (tasks_step)
    return 1;
  }
  return 0;
}

// One step of a request on its own; its tokens go to k->queue. Returns 0, 1 when the request is over, -1 after a device error.
static int task_step(ctx *c, task *k) {
  if (run_session_use(c->rn, k->sid)) { k->fatal = 1; return -1; }
  int rc = 0;
  k->qi = k->qn = 0;
  if (task_batchable(k)) {
    if ((rc = task_begin(c, k))) return rc;
    if (k->spec) {
      int nd = 0;
      rc = run_spec_step(c->rn, k->queue, &k->qn, &nd, NULL);
      k->spec_steps++;
      k->spec_drafted += nd > 0;
    } else {
      rc = run_greedy_step(c->rn, &k->queue[0]);
      k->qn = 1;
    }
  } else {
    rc = run_step(c->rn, k->cur, k->pos, c->logits);
    if (!rc) {
      for (int i = tok_count(c->t); i < MODEL_VOCAB; i++) c->logits[i] = -INFINITY;
      if (k->produced < k->q.min_tokens)
        for (int i = 0; i < MODEL_NSTOP; i++) c->logits[MODEL_STOP[i]] = -INFINITY;
      k->queue[0] = sampler_pick(&k->sm, c->logits, MODEL_VOCAB);
      k->qn = 1;
    }
  }
  if (rc) { k->fatal = 1; return -1; }
  return 0;
}

// The request's queued tokens through the pipeline; 0 when it is over
static int task_drain(ctx *c, task *k) {
  while (k->qi < k->qn) {
    k->cur = k->queue[k->qi++];
    k->pos++;
    if (!task_feed(c, k)) return 0;
  }
  return 1;
}

// The end of a request: the error, or the flushed channels, the tool calls, the final chunk or the whole reply; the log line; its session goes back. Returns 1
// after a device error (the run state is unknown: the caller stops the server).
static int task_finish(ctx *c, task *k) {
  gen *g = &k->g;
  const double t_dec = k->t_dec0 ? now_ms() - k->t_dec0 : 0;
  if (!k->fatal && !k->refused && !k->spec_steps && k->pos > (int)k->prompt.n && !run_session_use(c->rn, k->sid))
    run_cache_append(c->rn, k->out, k->pos - (int)k->prompt.n);   // the tokens whose KV the steps wrote: the next turn may extend them
  if (k->fatal || k->refused) {   // a refused request left the run as it was; a device error leaves its state unknown: the caller stops the server
    char err[512];
    snprintf(err, sizeof err, "%s", run_error(c->rn));
    const char *type = k->fatal ? "server_error" : "invalid_request_error";
    if (!g->stream) http_error(k->fd, k->fatal ? 500 : 400, type, NULL, "%s", err);
    else {
      jbuf b = {0};
      jb_puts(&b, "data: {\"error\": {\"message\": ");
      jb_str(&b, err, strlen(err));
      jb_printf(&b, ", \"type\": \"%s\"}}", type);
      gen_send(g, &b);
      jb_free(&b);
    }
    fprintf(stderr, "serve: %s\n", err);
    return k->fatal;
  }
  // flush the channels; the tool calls come last
  channel_feed(g, 1, "", 0, 1);
  channel_feed(g, 0, "", 0, 1);
  if (!g->stopped && g->in_tool) finish_tools(g);
  if (g->ncalls && !strcmp(k->finish, "stop")) k->finish = "tool_calls";
  const size_t pn = k->prompt.n;
  if (!g->dead) {
    jbuf b = {0};
    if (g->stream) {
      gen_head(g, &b);
      jb_printf(&b, "{\"index\": 0, \"delta\": {}, \"finish_reason\": \"%s\"}]}", k->finish);
      gen_send(g, &b);
      jb_free(&b);
      if (k->q.include_usage) {
        gen_head(g, &b);
        jb_printf(&b, "], \"usage\": {\"prompt_tokens\": %zu, \"completion_tokens\": %ld, \"total_tokens\": %ld, \"prompt_tokens_details\": {\"cached_tokens\": %d}}}", pn, k->produced,
                  (long)pn + k->produced, k->reused);
        gen_send(g, &b);
        jb_free(&b);
      }
      if (!g->dead && http_send(k->fd, "data: [DONE]\n\n", 14)) g->dead = 1;
    } else {
      jb_printf(&b, "{\"id\": \"%s\", \"object\": \"chat.completion\", \"created\": %ld, \"model\": ", g->id, g->created);
      jb_str(&b, k->q.model, strlen(k->q.model));
      jb_puts(&b, ", \"choices\": [{\"index\": 0, \"message\": {\"role\": \"assistant\", \"content\": ");
      if (g->ncalls && !g->content.n) jb_puts(&b, "null");
      else jb_str(&b, g->content.p ? g->content.p : "", g->content.n);
      if (g->reasoning.n) {
        jb_puts(&b, ", \"reasoning_content\": ");
        jb_str(&b, g->reasoning.p, g->reasoning.n);
      }
      if (g->ncalls) jb_printf(&b, ", \"tool_calls\": [%s]", g->calls.p);
      jb_printf(&b, "}, \"finish_reason\": \"%s\"}], \"usage\": {\"prompt_tokens\": %zu, \"completion_tokens\": %ld, \"total_tokens\": %ld, \"prompt_tokens_details\": {\"cached_tokens\": %d}}}",
                k->finish, pn, k->produced, (long)pn + k->produced, k->reused);
      if (http_reply(k->fd, 200, "application/json", b.p, b.n)) g->dead = 1;
      jb_free(&b);
    }
  }
  char sess_note[32] = "";
  if (run_session_count(c->rn) > 1) snprintf(sess_note, sizeof sess_note, ", session %d", k->sid);
  fprintf(stderr, "serve: %zu prompt tokens (%d cached), prefill %.0f ms (%.0f tok/s of the %zu computed), %ld tokens, %.1f ms/token, %ld drafted steps of %ld, finish %s%s%s\n", pn,
          k->reused, k->t_prefill, (double)(pn - (size_t)k->reused) / k->t_prefill * 1e3, pn - (size_t)k->reused, k->produced, k->produced > 1 ? t_dec / (double)(k->produced - 1) : 0.0,
          k->spec_drafted, k->spec_steps, k->finish, g->dead ? " (client gone)" : "", sess_note);
  return 0;
}

static void task_free(ctx *c, task *k) {
  if (k->sid >= 0) run_session_release(c->rn, k->sid);
  client_done(k->fd);
  jb_free(&k->body);
  free(k->out);
  gen_free(&k->g);
  ids_free(&k->prompt);
  req_free(&k->q);
  free(k);
}

// The next tokens of every request in progress: a request alone takes its own step (drafted, greedy or host-sampled); several take one batched step for those
// whose tokens the device picks (each with its drafts when drafted) and a step each for the others. Requests that end are finished and freed. Returns 1 after a
// device error.
static int tasks_step(ctx *c, task **list) {
  int n = 0, nb = 0, fatal = 0;
  task *b[64];
  int sid[64], nout[64];
  int32_t out[64 * 16];
  int sids[64], fits[64];
  long upto[64];
  const int max_ctx = run_max_ctx(c->rn);
  for (task *k = *list; k; k = k->next, n++) {
    sids[n] = k->sid;
    upto[n] = k->pos + SPEC_ROWS_MAX < max_ctx ? k->pos + SPEC_ROWS_MAX : max_ctx;   // the most a step writes
  }
  // A step that cannot get its pages would fail like a device error: the first such request ends here, and any after it waits for its pages.
  run_kv_fit(c->rn, sids, upto, n, fits);
  int i = 0, ended = 0;
  for (task *k = *list; k && !fatal; k = k->next, i++) {
    if (!fits[i]) {
      if (!ended++) k->finish = "length", k->qi = k->qn = -1;
      continue;
    }
    if (n > 1 && task_batchable(k) && nb < run_batch_max(c->rn)) {
      if (run_session_use(c->rn, k->sid)) { k->fatal = fatal = 1; break; }
      const int rc = task_begin(c, k);
      if (rc < 0) fatal = 1;
      else if (!rc) { b[nb] = k; sid[nb++] = k->sid; }
    } else if (task_step(c, k) < 0) {
      fatal = 1;
    }
  }
  if (!fatal && nb == 1 && task_step(c, b[0]) < 0) fatal = 1;
  if (!fatal && nb > 1) {
    if (run_batch_step(c->rn, sid, nb, out, nout)) {
      for (int i = 0; i < nb; i++) b[i]->fatal = 1;
      fatal = 1;
    } else {
      for (int i = 0; i < nb; i++) {
        memcpy(b[i]->queue, out + i * 16, (size_t)nout[i] * 4);
        b[i]->qi = 0;
        b[i]->qn = nout[i];
        if (b[i]->spec) b[i]->spec_steps++, b[i]->spec_drafted += nout[i] > 1;   // a drafted step that gained tokens (a model whose batched step has no drafts gains none)
      }
    }
  }
  for (task **p = list; *p;) {
    task *k = *p;
    const int over = fatal || k->qn < 0 || !task_drain(c, k);
    if (over) {
      if (fatal && !k->fatal) k->fatal = 1;
      task_finish(c, k);
      *p = k->next;
      task_free(c, k);
    } else {
      p = &k->next;
    }
  }
  return fatal;
}

// ---------------------------------------------------------------------------------------------------- control socket
// The supervisor hands over a request as one message on the control socket: its body length (uint64, host order) carrying the client's socket (SCM_RIGHTS),
// then the body. A thread reads them into a FIFO for the main thread, which owns the device; the supervisor holds back what would make the FIFO longer than
// HTTP_QUEUE_MAX, so nothing is turned away here.
typedef struct job {
  int fd;
  jbuf body;
  struct job *next;
} job;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cv = PTHREAD_COND_INITIALIZER;
static job *g_head, *g_tail;

static void enqueue(int fd, jbuf body) {
  job *j = malloc(sizeof *j);
  *j = (job){fd, body, NULL};
  pthread_mutex_lock(&g_mu);
  if (g_tail) g_tail->next = j;
  else g_head = j;
  g_tail = j;
  pthread_cond_signal(&g_cv);
  pthread_mutex_unlock(&g_mu);
}

// the oldest waiting request, or NULL: at once (wait 0: requests are in progress), or after 100 ms without one (the caller looks at g_stop)
static job *dequeue(int wait) {
  struct timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  ts.tv_nsec += 100000000;
  if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
  pthread_mutex_lock(&g_mu);
  if (!g_head && wait) pthread_cond_timedwait(&g_cv, &g_mu, &ts);
  job *j = g_head;
  if (j && !(g_head = j->next)) g_tail = NULL;
  pthread_mutex_unlock(&g_mu);
  return j;
}

static void *ctl_thread(void *arg) {
  (void)arg;
  for (;;) {
    uint64_t len;
    int fd = -1;
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec io = {&len, sizeof len};
    struct msghdr m = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = cbuf, .msg_controllen = sizeof cbuf};
    if (recvmsg(g_ctl, &m, MSG_WAITALL | MSG_CMSG_CLOEXEC) != (ssize_t)sizeof len) break;   // the supervisor closed the socket, or the worker is stopping
    const struct cmsghdr *cm = CMSG_FIRSTHDR(&m);
    if (cm && cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) memcpy(&fd, CMSG_DATA(cm), sizeof fd);
    jbuf body = {0};
    if (len) {
      body.p = malloc(len);
      body.cap = len;
      if (!body.p || recv(g_ctl, body.p, len, MSG_WAITALL) != (ssize_t)len) {
        if (fd >= 0) client_done(fd);
        jb_free(&body);
        break;
      }
      body.n = len;
    }
    if (fd < 0) {
      fprintf(stderr, "worker: a request came without its client socket\n");
      jb_free(&body);
      break;
    }
    enqueue(fd, body);
  }
  g_stop = 1;   // without the supervisor there is nobody to serve
  return NULL;
}

int serve_run(const red *r, const tok *t, run *rn, int ctl, const serve_opts *o) {
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_signal;   // the main thread polls g_stop
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
  signal(SIGPIPE, SIG_IGN);
  g_opt = *o;
  g_ctl = ctl;
  ctx c = {r, t, rn, malloc((size_t)MODEL_VOCAB * sizeof(float))};
  fprintf(stderr, "redline worker: model \"%s\" (%s), context %d, %d session%s, KV pool %ld tokens, host tier %ld tokens\n", o->name, MODEL_ID, run_max_ctx(rn),
          run_session_count(rn), run_session_count(rn) == 1 ? "" : "s", run_kv_pool_tokens(rn), run_host_kv_tokens(rn));
  char ready[5] = {'R'};
  const int32_t max_ctx = run_max_ctx(rn);
  memcpy(ready + 1, &max_ctx, 4);
  if (http_send(ctl, ready, sizeof ready)) return 1;
  // the signals are for this thread alone (it owns the device, and its loop sees g_stop); the thread started below inherits the block
  sigset_t all, old;
  sigfillset(&all);
  pthread_sigmask(SIG_BLOCK, &all, &old);
  pthread_t reader;
  const int started = !pthread_create(&reader, NULL, ctl_thread, NULL);
  pthread_sigmask(SIG_SETMASK, &old, NULL);
  if (!started) {
    fprintf(stderr, "worker: cannot start the control thread\n");
    return 1;
  }
  // Requests in progress, at most run_batch_max of them: a waiting one is admitted (its prefill runs) between the steps of the others while a session is free.
  // A device error (fatal) leaves the run state unknown: every request in progress gets the error, and the worker exits (the supervisor loads the model anew).
  int fatal = 0;
  task *list = NULL;
  const int maxb = run_batch_max(rn);
  while (!g_stop && !fatal) {
    int nact = 0;
    for (task *k = list; k; k = k->next) nact++;
    while (nact < maxb && !fatal) {
      job *j = dequeue(nact == 0);
      if (!j) break;
      task *k = calloc(1, sizeof *k);
      k->fd = j->fd;
      k->body = j->body;
      k->sid = -1;
      free(j);
      const int rc = http_peer_gone(k->fd) ? -1 : task_start(&c, k);   // a client that left while waiting costs nothing
      if (rc > 0) fatal = task_finish(&c, k);
      if (rc) { task_free(&c, k); continue; }
      task **p = &list;   // in arrival order
      while (*p) p = &(*p)->next;
      *p = k;
      nact++;
    }
    if (!fatal && list) fatal = tasks_step(&c, &list);
  }
  while (list) {   // stopped: the requests in progress end (their clients see the error, or the stop as a lost connection)
    task *k = list;
    list = k->next;
    if (fatal) k->fatal = 1;
    else k->g.dead = 1;
    task_finish(&c, k);
    task_free(&c, k);
  }
  shutdown(ctl, SHUT_RDWR);   // wakes the control thread
  pthread_join(reader, NULL);
  for (job *j; (j = dequeue(0));) {   // waiting requests never started: their clients see a lost connection
    client_done(j->fd);
    jb_free(&j->body);
    free(j);
  }
  free(c.logits);
  return fatal;   // not g_stop: the shutdown above ends the control thread, which sets it
}
