// The body of a model's serve_clients test (models/<m>/test/<m>_serve_clients_check.c describes the model in a clients_model and calls clients_main(); its extra() runs
// more requests on the same server before it stops, and check_log() looks at the server's log afterwards).
// C test of how `redline serve` treats its clients, on one server (the model loads once):
//  - connections: one that sends nothing is dropped after the 10 s header limit; a client that goes away mid-stream stops the generation and the next request is served
//    promptly; while a generation runs, /health, /v1/models and errors still answer at once, chat requests queue in order (SV_HELD in the worker, SV_WAITING more in the
//    supervisor), the one past them gets a 503 with Retry-After, and a client that left while waiting is never run;
//  - a client that leaves during a long prefill (about 50k tokens: three chunks): the prefill stops at the next chunk boundary, so the next request does not wait for all of
//    it and its output is unchanged, and the checkpoints from before the cancelled prefill are still there when the client edits and re-sends the conversation that was stopped;
// Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#pragma once
#include "test.h"
#include "http_client.h"
#include "proc_test.h"
#include "serve_test.h"

#define KEY "test-key-\xc3\xa9?x"
#define PRIMES "List the first twelve prime numbers separated by commas, then stop."
#define FILLER "The quick brown fox jumps over the lazy dog. "

static server srv;
static long left_prompt_tokens;   // the prompt tokens of the request that leaves while it waits (0: connections() did not run)
#define LEFT "Reply with the single word LEFT and nothing else, please."

// What differs between models. folder: its folder under $MODELS_DIR, also its name. max_len: the max_model_len /v1/models reports (0: not checked, for a default pool that is
// not the context). extra() runs more requests on the same server before it stops (Qwen3.8: drafting with sampling); check_log(log) looks at the log after it stopped. Either may be NULL.
// yml: the lines of the model's entry in the server's redline.yml (a pool that holds the longest prompt, for a model whose whole context does not fit the card next to its weights; NULL: the defaults).
// skip_connections: the connection checks (a silent client, one that leaves mid-stream, the queue and its 503) are the supervisor's and the worker's loop, which no model changes: they
// run on one model (Qwen4's), which takes 25 s of the others' time; every model still runs the long-prefill cancel, which depends on its chunking.
typedef struct { const char *folder; long max_len; void (*extra)(void); void (*check_log)(const char *log); const char *yml; int skip_connections; } clients_model;

static inline void connections(const clients_model *m) {
  int st;
  char *ok = sv_msg("Say OK.", ", \"max_tokens\": 3");
  jv *v = sv_post(ok, &st);   // loads the model
  CHECK(st == 200, "the first request: %d", st);
  json_free(v);
  char *leaving = sv_msg(LEFT, ", \"max_tokens\": 3");   // its prompt has a length of its own: the log shows whether it ran
  v = sv_post(leaving, &st);
  left_prompt_tokens = hc_int(v, "usage.prompt_tokens");
  json_free(v);

  // a connection that sends nothing is dropped after the 10 s header limit, not the 60 s request limit, so it cannot hold the server up for long
  int fd = hc_connect(sv_port);
  double t0 = hc_now();
  char *buf = NULL;
  size_t n = 0;
  const long k = hc_read(fd, &buf, &n, 30, NULL, 0);
  const double silent = hc_now() - t0;
  CHECK(k == 0 && silent > 5 && silent < 20, "a silent connection is closed by the server after %.1f s (read %ld)", silent, k);
  free(buf);
  close(fd);

  // a client that leaves mid-stream: generation stops and the next request is served promptly
  char *story = sv_msg("Write a very long story.", ", \"max_tokens\": 2000");
  fd = sv_open(story, 1);
  CHECK(sv_wait_events(fd, 6), "the stream starts");
  close(fd);
  fd = sv_open(story, 0);   // and a client that is not streaming: nothing is sent until the end, so only the peer check tells the worker
  sleep(1);
  close(fd);
  t0 = hc_now();
  v = sv_post(ok, &st);
  CHECK(st == 200 && hc_now() - t0 < 10, "after a client left mid-stream the next request is served after %.1f s: %d", hc_now() - t0, st);
  json_free(v);

  // while a generation runs: /health, /v1/models and errors answer at once, chat requests queue in order, the next one gets a 503, and a client that left while waiting is
  // never run
  const int busy = sv_open(story, 1);
  CHECK(sv_wait_events(busy, 6), "the long generation is running");
  t0 = hc_now();
  hc_resp r;
  CHECK(sv_request("GET", "/health", "X: y\r\n", NULL, &r, 30) == 200, "/health answers during a generation");
  hc_free(&r);
  sv_request("GET", "/v1/models", NULL, NULL, &r, 30);
  v = hc_json(&r);
  const jv *loaded = hc_at(v, "data.0.loaded");
  CHECK(!strcmp(hc_str(v, "data.0.id"), m->folder) && loaded && loaded->b && (!m->max_len || hc_int(v, "data.0.max_model_len") == m->max_len), "/v1/models during a generation: %s", r.body);
  json_free(v);
  hc_free(&r);
  CHECK(sv_request("GET", "/nope", NULL, NULL, &r, 30) == 404, "404 during a generation");
  hc_free(&r);
  CHECK(sv_request("GET", "/v1/models", "X: y\r\n", NULL, &r, 30) == 401, "401 during a generation");
  hc_free(&r);
  CHECK(hc_now() - t0 < 2, "they were answered in %.1f s", hc_now() - t0);

  const int left = sv_open(leaving, 0);   // waits behind the generation, then leaves
  int queued[SV_HELD + SV_WAITING - 2];
  for (size_t i = 0; i < sizeof queued / sizeof *queued; i++) queued[i] = sv_open(ok, 0);
  sleep(2);   // the connection threads have read every request
  const int st503 = sv_request("POST", "/v1/chat/completions", NULL, ok, &r, 30);
  char retry[32] = "";
  hc_header(&r, "Retry-After", retry, sizeof retry);
  v = hc_json(&r);
  CHECK(st503 == 503 && retry[0] && !strcmp(hc_str(v, "error.code"), "server_busy"), "the request past %d is a 503 with Retry-After: %d %s", SV_HELD + SV_WAITING, st503, r.body);
  json_free(v);
  hc_free(&r);
  close(left);
  close(busy);   // the generation stops; the queue drains in order
  int served = 0;
  for (size_t i = 0; i < sizeof queued / sizeof *queued; i++) {
    const int s = hc_reply(queued[i], 60, &r);
    served += s == 200 && strstr(r.body, "chat.completion") != NULL;
    hc_free(&r);
    close(queued[i]);
  }
  CHECK(served == SV_HELD + SV_WAITING - 2, "the queued requests were all served: %d of %d", served, SV_HELD + SV_WAITING - 2);
  free(story);
  free(leaving);
  free(ok);
}

// "<tag> " + the sentence `reps` times + "Say OK."
static inline char *long_text(const char *tag, int reps, const char *tail) {
  jbuf b = {0};
  jb_printf(&b, "%s ", tag);
  for (int i = 0; i < reps; i++) jb_puts(&b, FILLER);
  jb_puts(&b, tail);
  return b.p;
}

static inline void long_prefill(void) {
  int st;
  char *prompt = sv_msg(PRIMES, ", \"max_tokens\": 60");
  jv *v = sv_post(prompt, &st);
  char *text = sv_answer(v);
  CHECK(st == 200 && *text, "the reference answer: %s", text);
  json_free(v);

  // the two prompts differ at the first token, so neither hits the prefix cache
  char *la = long_text("A", 5000, "Say OK."), *lb = long_text("B", 5000, "Say OK.");
  char *ba = sv_msg(la, ", \"max_tokens\": 1"), *bb = sv_msg(lb, ", \"max_tokens\": 1");
  double t0 = hc_now();
  v = sv_post(ba, &st);
  const double t_full = hc_now() - t0;
  CHECK(st == 200, "a long prompt: %d", st);
  json_free(v);
  int fd = sv_open(bb, 1);
  CHECK(sv_wait_events(fd, 1), "the role chunk goes out before the prefill starts");
  usleep((useconds_t)(t_full / 4 * 1e6));
  close(fd);
  t0 = hc_now();
  v = sv_post(prompt, &st);
  const double t_wait = hc_now() - t0;
  char *again = sv_answer(v);
  CHECK(st == 200 && contract_text(again, text), "the next request's output is unchanged, up to a near-tie: %s", again);
  free(again);
  CHECK(t_wait < t_full * 0.5, "client disconnect during a %.0f s prefill: the next request was served after %.1f s", t_full, t_wait);
  json_free(v);

  // ... and the checkpoints from before the cancelled prefill are still there: the client edits and re-sends the conversation that was stopped (the rest is shorter than
  // the first: it still crosses a chunk)
  char *c1 = long_text("C", 1500, ""), *d1 = long_text("D", 2500, "");
  jbuf b = {0};
  jb_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": ");
  jb_str(&b, c1, strlen(c1));
  jb_puts(&b, "}], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"temperature\": 0, \"max_tokens\": 1}");
  v = sv_post(b.p, &st);
  const long first = hc_int(v, "usage.prompt_tokens");
  CHECK(st == 200 && first > 10000, "the first turn: %ld tokens", first);
  json_free(v);
  jb_free(&b);
  jb_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": ");
  jb_str(&b, c1, strlen(c1));
  jb_puts(&b, "}, {\"role\": \"assistant\", \"content\": \"OK\"}, {\"role\": \"user\", \"content\": ");
  jb_str(&b, d1, strlen(d1));
  jb_puts(&b, "}], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"temperature\": 0, \"max_tokens\": 1}");
  fd = sv_open(b.p, 1);
  CHECK(sv_wait_events(fd, 1), "the second turn's stream starts");
  sleep(1);   // inside the first chunk of the rest (chunks of 2,048 tokens)
  close(fd);
  v = sv_post(b.p, &st);
  const long cached = sv_cached(v);
  CHECK(st == 200 && (double)cached > 0.9 * (double)first, "the same conversation re-sent after the cancel: cached %ld of %ld (the turn before it: %ld)", cached, hc_int(v, "usage.prompt_tokens"), first);
  json_free(v);
}


// The server's log after connections(): the stories whose clients left (one streaming, one not) stopped well short of its 2000 tokens (a worker that kept generating for nobody would log all of them),
// and the request that left while it waited was never run (its prompt length is in the log once: the request that measured it).
static inline void log_of_connections(const char *log) {
  int stopped = 0, ran = 0;
  for (const char *l = log; l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
    long prompt, tokens;
    if (strncmp(l, "serve:", 6) || sscanf(l, "serve: %ld prompt tokens", &prompt) != 1) continue;
    const char *p = strstr(l, "), prefill ");
    p = p ? strstr(p, " tokens, ") : NULL;
    while (p && p > l && isdigit((unsigned char)p[-1])) p--;
    if (prompt == left_prompt_tokens) ran++;
    const char *eol = strchr(l, '\n');
    const char *gone = strstr(l, "(client gone)");
    if (p && sscanf(p, "%ld tokens, ", &tokens) == 1 && gone && (!eol || gone < eol) && tokens >= 2 && tokens < 1500) stopped++;
  }
  CHECK(stopped >= 2, "a client that left mid-stream, streaming or not, stopped its generation well before the 2000 tokens it asked for: %d of them", stopped);
  CHECK(ran == 1, "a request whose client left while it waited was never run: its prompt length is in the log %d times (want 1)", ran);
}

static inline int clients_main(const clients_model *m) {
  const char *why = sv_skip(m->folder);
  if (why) return test_skip(why);
  REQUIRE(sv_up(&srv, "serve_clients", m->folder, m->folder, KEY, 0, m->yml) == 0, "the server comes up");
  if (!m->skip_connections) connections(m);
  long_prefill();
  if (m->extra) m->extra();
  CHECK(srv_stop(&srv) == 0, "SIGTERM stops the server");
  char *log = test_slurp(srv.log);
  CHECK(strstr(log, "(client gone)") != NULL, "the log records the clients that went away");
  if (!m->skip_connections) log_of_connections(log);
  if (m->check_log) m->check_log(log);
  free(log);
  return test_end();
}
