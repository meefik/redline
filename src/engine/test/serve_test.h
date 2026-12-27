// What the tests of `redline serve` on a real model share (include test.h, http_client.h and proc_test.h first): the skip rules, a server of one model on a free
// port with an api_key, chat requests (plain and streamed) with the answers folded into one result, and raw connections for the cases an HTTP library hides.
#ifndef SERVE_TEST_H
#define SERVE_TEST_H

#include <ctype.h>
#include <dirent.h>
#include <sys/stat.h>

#include "json_test.h"

#define SV_HELD 16      // chat requests a worker holds (engine/http.h HTTP_QUEUE_MAX)
#define SV_WAITING 64   // chat requests the supervisor keeps waiting beyond them

static int sv_port;
static char sv_key[300];   // the api_key of the server under test ("" for none)

// Why this test cannot run, or NULL: needs the built executable, the model folder under $MODELS_DIR and a GPU (another redline on it is fine while the VRAM holds both)
static inline const char *sv_skip(const char *folder) {
  static char why[512];
  const char *root = getenv("MODELS_DIR");
  if (!test_redline()) return "$REDLINE is not set (tests/run.sh sets it to the built executable)";
  snprintf(why, sizeof why, "%s/%s/core.red", root ? root : "", folder);
  if (!root || !*root || access(why, R_OK)) return TEST_NO_MODEL;
  if (access("/dev/kfd", R_OK | W_OK)) return "no GPU";
  return NULL;
}
static inline char *sv_model_dir(const char *folder) {
  char p[4200];
  snprintf(p, sizeof p, "%s/%s", getenv("MODELS_DIR"), folder);
  return strdup(p);
}

// Starts the server of one model (it loads on its first request): the folder of $MODELS_DIR under its own name, with the lines `extra` of its entry
// ("    kv: {gpu_tokens: 65536}\n"), so that the test's settings never touch the real folder; key may be NULL, max_sessions 0 for the default. `model` is the
// name requests use: the folder's. Returns 0 when /health answers.
static inline int sv_up(server *s, const char *name, const char *model, const char *folder, const char *key, int max_sessions, const char *extra) {
  (void)model;
  char srv[4800], models[4400];
  sv_port = test_free_port();
  snprintf(sv_key, sizeof sv_key, "%s", key ? key : "");
  int k = snprintf(srv, sizeof srv, "  models_dir: \"%s\"\n", getenv("MODELS_DIR"));
  if (key && *key) k += snprintf(srv + k, sizeof srv - (size_t)k, "  api_key: \"%s\"\n", key);
  if (max_sessions) snprintf(srv + k, sizeof srv - (size_t)k, "  max_concurrent: %d\n", max_sessions);
  snprintf(models, sizeof models, "models:\n  %s:\n%s", folder, extra ? extra : "");
  return srv_start(s, name, sv_port, srv, models);
}

// One request with the server's key (unless `extra` carries an Authorization of its own); extra: more header lines
static inline int sv_request(const char *method, const char *path, const char *extra, const char *body, hc_resp *r, int timeout_s) {
  char h[2048];
  snprintf(h, sizeof h, "Content-Type: application/json\r\n%s%s%s%s", sv_key[0] && !extra ? "Authorization: Bearer " : "", sv_key[0] && !extra ? sv_key : "",
           sv_key[0] && !extra ? "\r\n" : "", extra ? extra : "");
  return hc_request(sv_port, method, path, h, body, body ? strlen(body) : 0, r, timeout_s);
}
// POST /v1/chat/completions; the answer as JSON (NULL when it is not), the status in *st
static inline jv *sv_post(const char *body, int *st) {
  hc_resp r;
  *st = sv_request("POST", "/v1/chat/completions", NULL, body, &r, 600);
  jv *v = hc_json(&r);
  hc_free(&r);
  return v;
}

// `json` (an object) with more members: sv_with("{\"a\":1}", ",\"b\":2") is {"a":1,"b":2}. Malloc'ed.
static inline char *sv_with(const char *json, const char *more) {
  const size_t n = strlen(json);
  char *o = malloc(n + strlen(more) + 2);
  snprintf(o, n + strlen(more) + 2, "%.*s%s}", (int)n - 1, json, more);
  return o;
}
// A chat request of one user message, thinking off, greedy; `more` adds or overrides members (the last of a repeated key wins). Malloc'ed.
static inline char *sv_msg(const char *text, const char *more) {
  jbuf b = {0};
  jb_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": ");
  jb_str(&b, text, strlen(text));
  jb_puts(&b, "}], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"temperature\": 0}");
  char *o = sv_with(b.p, more ? more : "");
  jb_free(&b);
  return o;
}
// s without its leading and trailing whitespace (in place)
static inline char *sv_strip(char *s) {
  while (isspace((unsigned char)*s)) s++;
  for (size_t n = strlen(s); n && isspace((unsigned char)s[n - 1]);) s[--n] = 0;
  return s;
}
static inline const char *sv_content(const jv *r) { return hc_str(r, "choices.0.message.content"); }
// the answer's reasoning and content as one malloc'd string (a model may reason even with thinking off)
static inline char *sv_answer(const jv *r) {
  jbuf b = {0};
  jb_printf(&b, "%s%s", hc_str(r, "choices.0.message.reasoning_content"), sv_content(r));
  return b.p;
}
static inline long sv_cached(const jv *r) { return hc_int(r, "usage.prompt_tokens_details.cached_tokens"); }

// A streamed answer folded into one result: the text and the reasoning, the tool calls, the finish reason and the usage chunk
typedef struct {
  jbuf content, reasoning;
  char finish[32];
  const jv *usage;
  const jv *calls[8];
  int ncalls, ok, nev;
  jv **evs;
} sv_stream;

static inline void sv_fold(sv_stream *s, const hc_resp *r) {
  int done;
  memset(s, 0, sizeof *s);
  s->nev = hc_events(r, &s->evs, &done);
  s->ok = r->status == 200 && s->nev > 0 && done && !strcmp(hc_str(s->evs[0], "choices.0.delta.role"), "assistant") && !strcmp(hc_str(s->evs[0], "choices.0.delta.content"), "");
  for (int i = 0; i < s->nev; i++) {
    const jv *ch = s->evs[i], *u = jo_get(ch, "usage"), *cs = jo_get(ch, "choices");
    if (u && u->t == J_OBJ) { s->usage = u; s->ok &= cs && cs->n == 0; }
    for (size_t k = 0; cs && k < cs->n; k++) {
      const jv *d = jo_get(cs->v[k], "delta"), *tc = jo_get(d, "tool_calls"), *fr = jo_get(cs->v[k], "finish_reason");
      const char *c = hc_str(d, "content"), *rs = hc_str(d, "reasoning_content");
      jb_puts(&s->content, c);
      jb_puts(&s->reasoning, rs);
      for (size_t j = 0; tc && tc->t == J_ARR && j < tc->n && s->ncalls < 8; j++) s->calls[s->ncalls++] = tc->v[j];
      if (fr && fr->t == J_STR) snprintf(s->finish, sizeof s->finish, "%s", fr->s);
    }
  }
}
static inline void sv_stream_free(sv_stream *s) {
  jb_free(&s->content);
  jb_free(&s->reasoning);
  for (int i = 0; i < s->nev; i++) json_free(s->evs[i]);
  free(s->evs);
}
static inline const char *sv_text(const jbuf *b) { return b->p ? b->p : ""; }
// POST the request streamed (stream_options.include_usage) and fold the events; s->ok when the stream is well formed and ends with [DONE]
static inline void sv_stream_post(const char *body, sv_stream *s) {
  char *b = sv_with(body, ", \"stream\": true, \"stream_options\": {\"include_usage\": true}");
  hc_resp r;
  sv_request("POST", "/v1/chat/completions", NULL, b, &r, 600);
  char ct[100] = "";
  hc_header(&r, "Content-Type", ct, sizeof ct);
  sv_fold(s, &r);
  s->ok &= !strcmp(ct, "text/event-stream");
  hc_free(&r);
  free(b);
}

// A raw connection with the request sent (streamed when `stream`): for a client that then goes away, or waits
static inline int sv_open(const char *body, int stream) {
  char *b = stream ? sv_with(body, ", \"stream\": true") : strdup(body);
  const int fd = hc_connect(sv_port);
  hc_sendf(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n%s%s%s\r\n", strlen(b), sv_key[0] ? "Authorization: Bearer " : "", sv_key, sv_key[0] ? "\r\n" : "");
  hc_send(fd, b, strlen(b));
  free(b);
  return fd;
}
// Reads from fd until `want` events ("data:") have arrived; 0 when they did not (within 60 s of silence, or the connection closed first)
static inline int sv_wait_events(int fd, int want) {
  char *buf = NULL;
  size_t n = 0;
  hc_read(fd, &buf, &n, 60, "data:", want);
  int c = 0;
  for (const char *p = buf; (p = strstr(p, "data:")); p += 5) c++;
  free(buf);
  return c >= want;
}

#endif
