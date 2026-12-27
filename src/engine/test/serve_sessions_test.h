// The body of a model's serve_sessions test (models/<m>/test/<m>_serve_sessions_check.c describes the model in a sessions_model and calls sessions_main()).
// C test of `redline serve` with max_sessions: 2 and a model's kv.gpu_tokens (engine/serve.c, run_session_pick). Two conversations alternate (A1 B1 A2 B2 A3): each
// follows its own session, so A2, B2 and A3 resume from their own caches (usage.prompt_tokens_details.cached_tokens) and A1, B1, A2, B2 answer exactly what a one-session
// server answers when the conversations do not interleave (A1 A2 B1 B2). The one-session server loses A's cache to B (A3 reuses only the shared start). /v1/models reports the
// context the pool allows; a prompt longer than that gets a 400; the log line names the session. Needs a GPU and the model folder under $MODELS_DIR.
#pragma once
#include "test.h"
#include "http_client.h"
#include "proc_test.h"
#include "serve_test.h"

#define POOL 65536   // tokens: room for both conversations, far below the full context

typedef struct { char text[256]; long cached, prompt; } answer;

// What differs between models. folder: its folder under $MODELS_DIR, also its name. ctx_pool: the max_model_len /v1/models reports with kv.gpu_tokens = POOL and 2 sessions
// (a paged pool: POOL, a session may hold all of it). ctx_default: the same without kv.gpu_tokens (0: not checked, for a
// default pool that is not the context). yml1: the lines of the model's entry in the one-session server's redline.yml (a pool, for a model whose whole context does not fit the card next to its weights;
// NULL: the defaults)
typedef struct { const char *folder; long ctx_pool, ctx_default; const char *yml1; } sessions_model;

// a long system prompt that differs from the other conversation's from its first sentence on
static char *system_text(const char *name, const char *const *words) {
  jbuf b = {0};
  jb_printf(&b, "You are assistant %s.", name);
  for (int i = 0; i < 160; i++) jb_printf(&b, " Fact %d of %s: the %s number %d is noted.", i, name, words[i % 5], i * 7 + (int)strlen(name));
  return b.p;
}

// Starts a server, sends the requests of `order` ('A' / 'B' = the next turn of that conversation), stops it; the answers in order, /v1/models' context, the long prompt's reply, the log
static inline int serve(const sessions_model *m, const char *extra, int max_sessions, const char *order, answer *out, long *max_len, int *long_status, char *long_code, char **log) {
  const char *words[2][5] = {{"river", "stone", "lantern", "meadow", "compass"}, {"engine", "ribbon", "orchard", "signal", "anchor"}}, *names[2] = {"Alpha", "Beta"};
  const char *questions[2][3] = {{"What is Fact 3 of Alpha?", "What is Fact 9 of Alpha?", "What is Fact 20 of Alpha?"},
                                 {"What is Fact 3 of Beta?", "What is Fact 9 of Beta?", "What is Fact 20 of Beta?"}};
  server srv;
  if (!CHECK(sv_up(&srv, "serve_sessions", m->folder, m->folder, NULL, max_sessions, extra) == 0, "the server comes up")) return -1;
  jbuf hist[2] = {{0}, {0}};   // the messages of each conversation, as a JSON array body
  int turn[2] = {0, 0}, count = 0;
  for (int k = 0; k < 2; k++) {
    char *sys = system_text(names[k], words[k]);
    jb_puts(&hist[k], "{\"role\": \"system\", \"content\": ");
    jb_str(&hist[k], sys, strlen(sys));
    jb_putc(&hist[k], '}');
    free(sys);
  }
  for (const char *o = order; *o; o++) {
    const int k = *o == 'B';
    jb_puts(&hist[k], ", {\"role\": \"user\", \"content\": ");
    jb_str(&hist[k], questions[k][turn[k]], strlen(questions[k][turn[k]]));
    jb_putc(&hist[k], '}');
    turn[k]++;
    jbuf body = {0};
    jb_printf(&body, "{\"messages\": [%s], \"temperature\": 0, \"max_tokens\": 24, \"chat_template_kwargs\": {\"enable_thinking\": false}}", hist[k].p);
    int st;
    jv *r = sv_post(body.p, &st);
    CHECK(st == 200, "request %d: %d", count, st);
    snprintf(out[count].text, sizeof out[count].text, "%s%s", hc_str(r, "choices.0.message.reasoning_content"), sv_content(r));   // a model may reason even with thinking off
    out[count].cached = sv_cached(r);
    out[count].prompt = hc_int(r, "usage.prompt_tokens");
    count++;
    jb_puts(&hist[k], ", {\"role\": \"assistant\", \"content\": ");
    jb_str(&hist[k], sv_content(r), strlen(sv_content(r)));
    jb_putc(&hist[k], '}');
    json_free(r);
    jb_free(&body);
  }
  hc_resp h;
  sv_request("GET", "/v1/models", NULL, NULL, &h, 30);   // the model is loaded now: its context is listed
  jv *mv = hc_json(&h);
  *max_len = hc_int(mv, "data.0.max_model_len");
  json_free(mv);
  hc_free(&h);
  jbuf lng = {0};
  jb_puts(&lng, "{\"messages\": [{\"role\": \"user\", \"content\": \"");
  for (int i = 0; i < POOL + 100; i++) jb_puts(&lng, "word ");
  jb_puts(&lng, "\"}], \"max_tokens\": 4, \"chat_template_kwargs\": {\"enable_thinking\": false}}");
  jv *r = sv_post(lng.p, long_status);
  snprintf(long_code, 512, "%s|%s", hc_str(r, "error.code"), hc_str(r, "error.message"));
  json_free(r);
  jb_free(&lng);
  for (int k = 0; k < 2; k++) jb_free(&hist[k]);
  CHECK(srv_stop(&srv) == 0, "SIGTERM stops the server");
  *log = test_slurp(srv.log);
  return 0;
}

static inline int sessions_main(const sessions_model *m) {
  const char *why = sv_skip(m->folder);
  if (why) return test_skip(why);
  answer two[5], one[5];
  long len2, len1;
  int st2, st1;
  char code2[512], code1[512], *log2, *log1;
  char pool[64];
  snprintf(pool, sizeof pool, "    kv: {gpu_tokens: %d}\n", POOL);
  REQUIRE(serve(m, pool, 2, "ABABA", two, &len2, &st2, code2, &log2) == 0, "the two-session server");
  REQUIRE(serve(m, m->yml1, 0, "AABBA", one, &len1, &st1, code1, &log1) == 0, "the one-session server");
  // two: A1 B1 A2 B2 A3; one: A1 A2 B1 B2 A3
  const answer *a1x = &two[0], *b1x = &two[1], *a2x = &two[2], *b2x = &two[3], *a3x = &two[4];
  const answer *a1y = &one[0], *a2y = &one[1], *b1y = &one[2], *b2y = &one[3], *a3y = &one[4];
  CHECK(contract_text(a1x->text, a1y->text) && contract_text(b1x->text, b1y->text) && contract_text(a2x->text, a2y->text) && contract_text(b2x->text, b2y->text),
        "A1, B1, A2, B2 answer what a one-session server answers, up to a near-tie: \"%s\" / \"%s\"", a2x->text, a2y->text);
  CHECK(a2x->cached == a2y->cached && a2y->cached > 1000 && b2x->cached == b2y->cached && b2y->cached > 1000,
        "each resumes from its own checkpoint (the start of its last generation prompt): A2 %ld / %ld, B2 %ld / %ld", a2x->cached, a2y->cached, b2x->cached, b2y->cached);
  CHECK(a3x->cached > 1000 && a3y->cached < a3x->cached / 2, "the one-session server lost A's cache to B, the two-session server did not: A3 cached %ld vs %ld", a3x->cached, a3y->cached);
  CHECK(len2 == m->ctx_pool && (!m->ctx_default || len1 == m->ctx_default), "/v1/models max_model_len: %ld with the pool, %ld without", len2, len1);
  char want[64];
  snprintf(want, sizeof want, "%ld", m->ctx_pool);
  CHECK(st2 == 400 && !strncmp(code2, "context_length_exceeded", 23) && strstr(code2, want) != NULL, "a prompt past the pool: %d %s", st2, code2);
  char poolline[64];
  snprintf(poolline, sizeof poolline, "2 sessions, KV pool %d tokens", POOL);
  CHECK(strstr(log2, ", session 0") && strstr(log2, ", session 1") && strstr(log2, poolline) && !strstr(log1, ", session "),
        "the log names the session of each request and the pool; the one-session log line is unchanged");
  (void)st1; (void)code1;
  free(log2);
  free(log1);
  return test_end();
}
