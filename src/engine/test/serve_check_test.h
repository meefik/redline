// The body of a model's serve test (models/<m>/test/<m>_serve_check.c describes the model in a serve_model and calls serve_check_main()).
// C test of `redline serve` over HTTP (the supervisor src/cli/super.c in front of the worker src/engine/serve.c, the model's chat and tool-call code): needs a GPU and the model
// folder under $MODELS_DIR (skipped without). Greedy output (reasoning and answer) equals `redline bench`; streaming equals non-streaming; stop strings, min_tokens / ignore_eos,
// max_tokens and the usage counts are exact; seeded sampling repeats itself and top_k 0 samples on the host; thinking is split into reasoning_content; a tool is called, the call
// is returned as OpenAI tool_calls and the tool's answer is used in the next turn; the api_key guards everything but /health; unsupported or invalid requests get a 400 with the
// reason; the prefix cache resumes the next turn of a conversation and an edited last message; a chunked body, Expect: 100-continue and malformed chunk sizes are handled.
// One server for all the checks.
#pragma once
#include "test.h"
#include "http_client.h"
#include "proc_test.h"
#include "serve_test.h"

#define KEY "test-key-\xc3\xa9?x"   // non-ASCII on purpose: compared as bytes
#define PROMPT "List the first twelve prime numbers separated by commas, then stop."

// What differs between models, one field each (0 / NULL is the default: the check is skipped or the common behaviour is expected). Say in a model's wrapper why it sets one.
//   folder            its folder under $MODELS_DIR, also its name
//   overflow_reps     "a " repeated this many times passes the context (a 400 context_length_exceeded); 0 skips it (Inkling, Qwen4: not set, so not checked)
//   bad_effort        a level of low / medium / high / xhigh / max the model does not have (NULL: it has them all, Inkling), and
//   bad_effort_want   what the 400 for it names (the template's own wording: "reasoning effort" for Qwen3.8, "reasoning_effort" for Qwen4 and Muse-Glimmer)
//   header            the header text the generation prompt leaves open (Muse-Glimmer: " to=self"): bench prints it in its answer, the server does not return it
//   short_cold        a short prompt takes no checkpoint, so a repeat of it is cold (found by the Qwen3.8 test: the usage chunk of a short prompt says 0 cached)
//   cache_align       the checkpoints are multiples of this many tokens and sit at the start of a generation prompt: a resume lands on one and never passes the previous
//                     prompt, and a repeat resumes later than the first turn did (Qwen3.8). Qwen4's resume passes the previous prompt (2964 cached of 2939), so it leaves this 0
//   reasons           the model writes reasoning first even with thinking off, so within a few tokens the answer is all reasoning: answers are judged by reasoning and
//                     content together, and the checks that need text of the answer (a stop string, the topic of a reply) are skipped (Inkling)
//   empty_ok          a request with no messages is answered, not refused (Qwen4: its chat template opens every conversation with a turn of its own, so an empty list still makes a prompt)
//   extra             the redline.yml lines of the model's entry in the shared server ("    kv: {gpu_tokens: 64k}\n": the context the checks need, not the model's whole one; NULL: the defaults)
//   before()          runs before the server of the shared checks starts, and may start servers of its own (Inkling: the host KV tier)
//   check_log(log)    looks at the log of the shared server after it stopped (Inkling: the load line)
typedef struct {
  const char *folder;
  const char *extra;
  int overflow_reps;
  const char *bad_effort, *bad_effort_want;
  const char *header;   // the header the generation prompt leaves open (MODEL_PROMPT_HEADER): `bench`'s answer starts with its text, the server does not return it
  int short_cold, cache_align, reasons, empty_ok;
  void (*before)(void);
  void (*check_log)(const char *log);
} serve_model;

// s without its newlines: the server drops the newlines right after the reasoning, `bench` keeps them
static inline char *flat(const char *s) {
  char *o = strdup(s);
  size_t k = 0;
  for (const char *p = s; *p; p++) if (*p != '\n') o[k++] = *p;
  o[k] = 0;
  return o;
}
static inline char *answer_json(const jv *v) {
  jbuf b = {0};
  jb_dumps(&b, v);
  return b.p;
}

static inline void auth_checks(void) {
  hc_resp r;
  CHECK(sv_request("GET", "/health", "X: y\r\n", NULL, &r, 30) == 200, "/health is open");
  hc_free(&r);
  const char *bad[] = {"", "Authorization: Bearer wrong\r\n", "Authorization: Bearer " KEY "x\r\n", "Authorization: Basic " KEY "\r\n", "Authorization: Bearer\r\n"};
  char trunc[100];
  snprintf(trunc, sizeof trunc, "Authorization: Bearer %.*s\r\n", (int)strlen(KEY) - 1, KEY);
  const char *methods[] = {"GET", "POST", "GET"}, *paths[] = {"/v1/models", "/v1/chat/completions", "/nope"};
  for (int i = 0; i < 6; i++)
    for (int k = 0; k < 3; k++) {
      char h[300];
      snprintf(h, sizeof h, "Content-Type: application/json\r\n%s", i < 5 ? bad[i] : trunc);
      const int st = hc_request(sv_port, methods[k], paths[k], h, k == 1 ? "{}" : NULL, k == 1 ? 2 : 0, &r, 30);
      char www[40] = "";
      hc_header(&r, "WWW-Authenticate", www, sizeof www);
      jv *v = hc_json(&r);
      CHECK(st == 401 && !strcmp(www, "Bearer") && !strcmp(hc_str(v, "error.code"), "invalid_api_key"), "key variant %d on %s %s: %d, %s", i, methods[k], paths[k], st, r.body);
      json_free(v);
      hc_free(&r);
    }
  CHECK(sv_request("GET", "/v1/models", "Authorization: bearer   " KEY "\r\n", NULL, &r, 30) == 200, "the scheme is case-insensitive, extra spaces are allowed");
  hc_free(&r);
}

static inline void invalid_requests(const serve_model *m) {
  char effort[96];   // the empty kwargs replace sv_msg's thinking off, under which a template may not read the effort
  snprintf(effort, sizeof effort, ", \"chat_template_kwargs\": {}, \"reasoning_effort\": \"%s\"", m->bad_effort ? m->bad_effort : "");
  struct { char *body; const char *want; } bad[] = {
      {strdup("{not json"), "invalid JSON"},
      {sv_msg("x", ", \"n\": 2"), "'n'"},
      {sv_msg("x", ", \"tool_choice\": \"required\""), "tool_choice"},
      {sv_msg("x", ", \"logprobs\": true"), "logprobs"},
      {sv_msg("x", ", \"guided_json\": null, \"guided_regex\": \"a\""), "guided"},   // every guided_* key is looked at
      {sv_msg("x", ", \"frequency_penalty\": 0.5"), "frequency_penalty"},
      {sv_msg("x", ", \"temperature\": -1"), "temperature"},
      {sv_msg("x", ", \"stop\": [\"\"]"), "stop"},
      {sv_msg("x", ", \"stop\": \"\\u0000\""), "stop"},
      {strdup("{}"), "messages"},
      {strdup("{\"messages\": []}"), m->empty_ok ? "" : "No messages"},
      {strdup("{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"u\"}}]}]}"), "image"},
      {sv_msg("x", ", \"response_format\": {\"type\": \"json_object\"}"), "response_format"},
      {sv_msg("x", ", \"tools\": [{\"type\": \"x\"}]"), "tools[0]"},
      {sv_msg("x", ", \"reasoning_effort\": 1"), "reasoning_effort"},
      {sv_msg("x", effort), m->bad_effort ? m->bad_effort_want : ""},
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
    if (!*bad[i].want) {   // answered by this model: not sent
      free(bad[i].body);
      continue;
    }
    int st;
    jv *r = sv_post(bad[i].body, &st);
    char low[512], want[64];
    snprintf(low, sizeof low, "%s", hc_str(r, "error.message"));
    for (char *p = low; *p; p++) *p = (char)tolower((unsigned char)*p);
    snprintf(want, sizeof want, "%s", bad[i].want);
    for (char *p = want; *p; p++) *p = (char)tolower((unsigned char)*p);
    CHECK(st == 400 && strstr(low, want) != NULL, "invalid request %zu is a 400 that names \"%s\": %d %s", i, bad[i].want, st, low);
    json_free(r);
    free(bad[i].body);
  }
  if (m->overflow_reps) {
    jbuf b = {0};
    jb_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": \"");
    for (int i = 0; i < m->overflow_reps; i++) jb_puts(&b, "a ");
    jb_puts(&b, "\"}]}");
    int st;
    jv *r = sv_post(b.p, &st);
    CHECK(st == 400 && !strcmp(hc_str(r, "error.code"), "context_length_exceeded"), "a prompt past the context: %d %s", st, hc_str(r, "error.code"));
    json_free(r);
    jb_free(&b);
  }
  {   // an effort no template has (and longer than any level's name) is thinking off, not a 400
    const char *how[] = {", \"chat_template_kwargs\": {\"enable_thinking\": false}", ", \"chat_template_kwargs\": {}, \"reasoning_effort\": \"no-such-reasoning-effort\""};
    long n[2];
    for (int i = 0; i < 2; i++) {
      char more[160];
      snprintf(more, sizeof more, ", \"temperature\": 0, \"max_tokens\": 4%s", how[i]);
      char *body = sv_msg("x", more);
      int st;
      jv *r = sv_post(body, &st);
      n[i] = hc_int(r, "usage.prompt_tokens");
      CHECK(st == 200, "thinking off, request %d: %d %s", i, st, hc_str(r, "error.message"));
      json_free(r);
      free(body);
    }
    CHECK(n[0] == n[1], "an unknown reasoning_effort makes the prompt of thinking off: %ld tokens, %ld", n[1], n[0]);
  }
  hc_resp h;
  CHECK(sv_request("GET", "/v1/chat/completions", NULL, NULL, &h, 30) == 405, "GET on the chat endpoint");
  hc_free(&h);
  CHECK(sv_request("GET", "/nope", NULL, NULL, &h, 30) == 404, "an unknown path");
  hc_free(&h);
}

// the messages of a conversation as a request: system (or NULL), then user / assistant turns, each given as role, text
static inline char *conv(const char *system, const char *const *turns, int n, const char *more) {
  jbuf b = {0};
  jb_puts(&b, "{\"messages\": [");
  int first = 1;
  if (system) { jb_puts(&b, "{\"role\": \"system\", \"content\": "); jb_str(&b, system, strlen(system)); jb_putc(&b, '}'); first = 0; }
  for (int i = 0; i < n; i++) {
    jb_printf(&b, "%s{\"role\": \"%s\", \"content\": ", first ? "" : ", ", i % 2 ? "assistant" : "user");
    jb_str(&b, turns[i], strlen(turns[i]));
    jb_putc(&b, '}');
    first = 0;
  }
  jb_puts(&b, "], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"temperature\": 0, \"max_tokens\": 24");
  jb_puts(&b, more ? more : "");
  jb_putc(&b, '}');
  return b.p;
}
static inline int any_of(const char *s, const char *const *words) {
  char low[1024];
  snprintf(low, sizeof low, "%s", s);
  for (char *p = low; *p; p++) *p = (char)tolower((unsigned char)*p);
  for (; *words; words++) if (strstr(low, *words)) return 1;
  return 0;
}

// Whether o[key] is the boolean `want`; 0 when the reply lacks it, so that a bad reply fails its check instead of crashing with the server still up.
static inline int jo_is(const jv *o, const char *key, int want) {
  const jv *x = jo_get(o, key);
  return x && x->t == J_BOOL && !x->b == !want;
}

static inline void prefix_cache(const serve_model *m) {
  const char *para = "The archive holds field notes on glaciers, tides, lichens and weather, numbered by season. ";
  jbuf notes = {0};
  jb_puts(&notes, "Notes:\n");
  for (int i = 0; i < 120; i++) jb_printf(&notes, "[%d] %s", i, para);
  jb_puts(&notes, "\nIn one sentence, what is the archive about?");
  const char *sys = "You are a careful archivist.", *words[] = {"glacier", "lichen", "tide", "weather", NULL};
  int st;
  char *q1 = conv(sys, (const char *[]){notes.p}, 1, NULL);
  jv *t1 = sv_post(q1, &st);
  const long d1 = sv_cached(t1), p1 = hc_int(t1, "usage.prompt_tokens");
  CHECK(st == 200 && d1 == 0 && p1 > 1500, "turn 1 is cold: cached %ld of %ld", d1, p1);
  // the next turn resumes from the checkpoint at the start of the previous generation prompt
  const char *turns[] = {notes.p, sv_content(t1), "Now name one thing it covers, in three words."};
  char *q2 = conv(sys, turns, 3, NULL);
  jv *t2 = sv_post(q2, &st);
  const long c2 = sv_cached(t2);
  CHECK(st == 200 && (!m->cache_align || (c2 % m->cache_align == 0 && c2 <= p1)) && 0.9 * (double)p1 < (double)c2, "turn 2 resumes: cached %ld of turn 1's %ld", c2, p1);
  sv_stream s;
  sv_stream_post(q2, &s);
  const long c3 = hc_int(s.usage, "prompt_tokens_details.cached_tokens");
  CHECK(s.ok && (!m->cache_align || c3 > c2), "a repeat resumes from the longer checkpoint: %ld after %ld", c3, c2);
  // a hit and a miss differ at the rounding of one resume: a near-tie in greedy decoding may flip a word, so the answer is held only to be sensible
  char *at2 = sv_answer(t2), *as = malloc(strlen(sv_text(&s.reasoning)) + strlen(sv_text(&s.content)) + 1);
  sprintf(as, "%s%s", sv_text(&s.reasoning), sv_text(&s.content));
  CHECK(m->reasons || (any_of(as, words) && any_of(at2, words)), "the answers are about the archive: %s / %s", as, at2);
  free(as); free(at2);
  sv_stream_free(&s);
  char *ok = sv_msg("Say OK.", ", \"max_tokens\": 3");   // an unrelated short prompt takes the cache over
  jv *x = sv_post(ok, &st);
  json_free(x);
  jv *t4 = sv_post(q2, &st);
  char *at4 = sv_answer(t4);
  CHECK(sv_cached(t4) == 0 && (m->reasons || any_of(at4, words)), "after an unrelated request the cache is gone: cached %ld, %s", sv_cached(t4), at4);
  free(at4);
  json_free(t4);

  // the client edits its last message (a long one) and sends it again: everything before that message is reused, even when the conversation was prefilled cold (an
  // unrelated request took the cache over): the checkpoint at the start of the client's last message is what spares the rest
  x = sv_post(ok, &st);
  json_free(x);
  jbuf lng = {0};
  jb_puts(&lng, "Details:\n");
  for (int i = 0; i < 30; i++) jb_printf(&lng, "[%d] %s", i, para);
  char *rev = malloc(lng.n + 100), *u1 = malloc(lng.n + 100);
  snprintf(u1, lng.n + 100, "%sNow name one thing it covers, in three words.", lng.p);
  snprintf(rev, lng.n + 100, "Details (revised):\n%sNow name one thing it covers, in three words.", lng.p + 9);
  char *q4 = conv(sys, (const char *[]){notes.p, sv_content(t1), u1}, 3, NULL), *q5 = conv(sys, (const char *[]){notes.p, sv_content(t1), rev}, 3, NULL);
  jv *t6 = sv_post(q4, &st), *t7 = sv_post(q5, &st);
  const long c7 = sv_cached(t7);
  CHECK(sv_cached(t6) == 0, "the cold conversation is cold: %ld", sv_cached(t6));
  CHECK(st == 200 && (!m->cache_align || c7 % m->cache_align == 0) && (double)c7 > 0.9 * (double)p1, "an edited last message resumes before it: cached %ld of %ld (turn 1: %ld)", c7, hc_int(t7, "usage.prompt_tokens"), p1);
  char *at7 = sv_answer(t7);
  CHECK(m->reasons || any_of(at7, words), "the edited conversation is answered about the archive: %s", at7);
  {   // the resumed answer is the one the same conversation gives cold, up to a near-tie (engine/test/contract.h)
    jv *x2 = sv_post(ok, &st);   // takes the cache over
    json_free(x2);
    jv *t8 = sv_post(q5, &st);
    // the answer's strings, not the messages' JSON: its shared opening would count towards the common prefix
    char *at8 = sv_answer(t8);
    CHECK(st == 200 && sv_cached(t8) == 0 && *at7 && contract_text(at7, at8), "the resumed answer is the cold one, up to a near-tie: %s / %s", at7, at8);
    free(at8);
    json_free(t8);
  }
  free(at7);
  json_free(t1); json_free(t2); json_free(t6); json_free(t7);
  free(q1); free(q2); free(q4); free(q5); free(u1); free(rev); free(ok);
  jb_free(&notes); jb_free(&lng);
}

// POST /v1/models/<model>/unload and /load: the listing follows, both repeat harmlessly, a chat request after an unload loads the model again, and they need the key
static inline void load_unload(const serve_model *m) {
  hc_resp r;
  char path[256];
  snprintf(path, sizeof path, "/v1/models/%s/unload", m->folder);
  CHECK(sv_request("POST", path, NULL, NULL, &r, 120) == 200, "unload: %s", r.body);
  jv *v = hc_json(&r);
  CHECK(!strcmp(hc_str(v, "id"), m->folder) && jo_is(v, "loaded", 0) && !jo_get(v, "max_model_len"), "unloaded: %s", r.body);
  json_free(v);
  hc_free(&r);
  CHECK(sv_request("POST", path, NULL, NULL, &r, 120) == 200 && jo_is((v = hc_json(&r)), "loaded", 0), "unloading an unloaded model is a no-op");
  json_free(v);
  hc_free(&r);
  sv_request("GET", "/v1/models", NULL, NULL, &r, 30);
  CHECK(jo_is(hc_at((v = hc_json(&r)), "data.0"), "loaded", 0), "/v1/models: not loaded");
  json_free(v);
  hc_free(&r);
  snprintf(path, sizeof path, "/v1/models/%s/load", m->folder);
  CHECK(sv_request("POST", path, "X: y\r\n", NULL, &r, 120) == 401, "load needs the key");
  hc_free(&r);
  for (int i = 0; i < 2; i++) {   // the second finds it loaded
    CHECK(sv_request("POST", path, NULL, NULL, &r, 300) == 200, "load: %s", r.body);
    v = hc_json(&r);
    CHECK(jo_is(v, "loaded", 1) && hc_int(v, "max_model_len") > 0, "loaded: %s", r.body);
    json_free(v);
    hc_free(&r);
  }
  CHECK(sv_request("POST", "/v1/models/nope/load", NULL, NULL, &r, 30) == 404 && sv_request("POST", "/v1/models/nope/unload", NULL, NULL, &r, 30) == 404, "an unknown model: 404");
  hc_free(&r);
  CHECK(sv_request("GET", path, NULL, NULL, &r, 30) == 405, "GET: 405");
  hc_free(&r);
  snprintf(path, sizeof path, "/v1/models/%s/other", m->folder);
  CHECK(sv_request("POST", path, NULL, NULL, &r, 30) == 404, "an unknown operation: 404");
  hc_free(&r);
}

// a chunked request body, and Expect: 100-continue, through the whole server (http_check covers the framing, and what is malformed, without a model)
static inline void framing(void) {
  char *payload = sv_msg("Say OK.", ", \"max_tokens\": 5");
  const size_t n = strlen(payload), half = n / 2;
  hc_resp r;
  int fd = hc_connect(sv_port);
  hc_sendf(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nAuthorization: Bearer %s\r\nTransfer-Encoding: chunked\r\n\r\n", KEY);
  hc_sendf(fd, "%zx\r\n", half);
  hc_send(fd, payload, half);
  hc_sendf(fd, "\r\n%zx\r\n", n - half);
  hc_send(fd, payload + half, n - half);
  hc_sendf(fd, "\r\n0\r\n\r\n");
  CHECK(hc_reply(fd, 60, &r) == 200 && strstr(r.body, "chat.completion") != NULL, "a chunked body: %d", r.status);
  hc_free(&r);
  close(fd);
  fd = hc_connect(sv_port);
  hc_sendf(fd, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\nAuthorization: Bearer %s\r\nExpect: 100-continue\r\n\r\n", n, KEY);
  char cont[26] = "";
  CHECK(recv(fd, cont, 25, MSG_WAITALL) == 25 && !strncmp(cont, "HTTP/1.1 100 Continue", 21), "the server answers 100 Continue: %s", cont);
  hc_send(fd, payload, n);
  CHECK(hc_reply(fd, 60, &r) == 200, "the request after 100 Continue is answered: %d", r.status);
  hc_free(&r);
  close(fd);
  free(payload);
}

static inline void tools(void) {
  const char *tools = "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Current weather for a city.\", \"parameters\": {"
                      "\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"]}}}]";
  jbuf more = {0};
  const char *user = "What's the weather in Paris right now? Use the tool.";
  jb_printf(&more, ", \"tools\": %s, \"max_tokens\": 400", tools);
  char *body = sv_msg(user, more.p);
  int st;
  jv *r = sv_post(body, &st);
  const jv *call = hc_at(r, "choices.0.message.tool_calls.0");
  CHECK(st == 200 && !strcmp(hc_str(r, "choices.0.finish_reason"), "tool_calls") && call, "a tool call: %d %s", st, hc_str(r, "choices.0.finish_reason"));
  if (!call) return;
  const char *content = hc_str(r, "choices.0.message.content");
  CHECK(!strstr(content, "get_weather") && !strstr(content, "<|"), "the call's section header is not content: \"%s\"", content);
  const char *args = hc_str(call, "function.arguments");
  jv *a = json_parse(args, strlen(args), (char[128]){0}, 128);
  char city[64] = "";
  for (const char *p = hc_str(a, "city"); *p && strlen(city) < 63; p++) city[strlen(city)] = (char)tolower((unsigned char)*p);
  CHECK(!strcmp(hc_str(call, "type"), "function") && !strncmp(hc_str(call, "id"), "call_", 5) && !strcmp(hc_str(call, "function.name"), "get_weather") && !strcmp(city, "paris"),
        "the call is an OpenAI tool_call of get_weather(city=Paris): %s %s", hc_str(call, "function.name"), args);
  sv_stream s;
  sv_stream_post(body, &s);
  const char *sargs = s.ncalls ? hc_str(s.calls[0], "function.arguments") : "";
  char *ca = test_canon(args), *cb = test_canon(sargs);
  CHECK(s.ok && !strcmp(s.finish, "tool_calls") && s.ncalls == (int)hc_at(r, "choices.0.message.tool_calls")->n && ca && cb && !strcmp(ca, cb) &&
            !strcmp(hc_str(s.calls[0], "function.name"), "get_weather"),
        "the streamed call equals the plain one: %s", sargs);
  sv_stream_free(&s);
  free(ca); free(cb);
  // the assistant's message and the tool's answer, then the next turn uses the answer
  jbuf b = {0};
  jb_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": ");
  jb_str(&b, user, strlen(user));
  jb_puts(&b, "}, ");
  jb_dumps(&b, hc_at(r, "choices.0.message"));
  jb_puts(&b, ", {\"role\": \"tool\", \"tool_call_id\": ");
  jb_str(&b, hc_str(call, "id"), strlen(hc_str(call, "id")));
  jb_puts(&b, ", \"content\": \"Sunny, 21 degrees Celsius\"}], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"temperature\": 0");
  jb_printf(&b, ", \"tools\": %s, \"max_tokens\": 400}", tools);
  jv *r2 = sv_post(b.p, &st);
  char *low = strdup(sv_content(r2));
  for (char *p = low; *p; p++) *p = (char)tolower((unsigned char)*p);
  CHECK(st == 200 && !strcmp(hc_str(r2, "choices.0.finish_reason"), "stop") && (strstr(low, "21") || strstr(low, "sunny")), "the tool's answer is used: %d %s", st, sv_content(r2));
  free(low);
  jb_free(&b);
  json_free(r2);
  char *none = sv_with(body, ", \"tool_choice\": \"none\"");
  jv *r3 = sv_post(none, &st);
  CHECK(st == 200 && !hc_at(r3, "choices.0.message.tool_calls"), "tool_choice none: no call");
  json_free(r3); json_free(r); json_free(a);
  free(none); free(body);
  jb_free(&more);
}

static inline int serve_check_main(const serve_model *m) {
  const char *why = sv_skip(m->folder);
  if (why) return test_skip(why);
  if (m->before) m->before();

  // the reference: the answer `redline bench` gives (greedy, thinking off as the requests below ask), before the server owns the GPU; 256 is the shortest context it takes, and a pool of 4,096 tokens spares the VRAM of the folder's own (the model's whole context)
  cmd_res bench = cmd_run(test_redline(), test_tmp(), NULL, (const char *[]){"bench", "--prompt", PROMPT, "--max-tokens", "60", "--temperature", "0", "--enable-thinking", "0", "--ctx", "256", "--kv-gpu-tokens", "4096", "--json", "--models", getenv("MODELS_DIR"), m->folder, NULL});
  REQUIRE(bench.rc == 0, "redline bench: %s", bench.err);
  jv *bj = json_parse(bench.out, strlen(bench.out), NULL, 0);
  REQUIRE(bj && hc_at(bj, "answer"), "redline bench prints the answer: %s", bench.out);
  const char *bans = hc_str(bj, "answer");
  if (m->header && !strncmp(bans, m->header, strlen(m->header))) bans += strlen(m->header);
  char *ref = strdup(bans);
  json_free(bj);

  server srv;
  REQUIRE(sv_up(&srv, "serve", m->folder, m->folder, KEY, 0, m->extra) == 0, "the server comes up");
  hc_resp h;
  CHECK(sv_request("GET", "/v1/models", NULL, NULL, &h, 30) == 200, "/v1/models");
  jv *mj = hc_json(&h);
  const jv *d0 = hc_at(mj, "data.0");
  const jv *data = hc_at(mj, "data");
  CHECK(data && data->t == J_ARR && data->n == 1 && !strcmp(hc_str(d0, "id"), m->folder) && !strcmp(hc_str(d0, "object"), "model") && hc_int(d0, "created") == 0 &&
            !strcmp(hc_str(d0, "owned_by"), "redline") && jo_is(d0, "loaded", 0),
        "the model is listed, loaded by its first request: %s", h.body);
  json_free(mj);
  hc_free(&h);
  auth_checks();

  int st;
  char *body = sv_msg(PROMPT, ", \"max_tokens\": 60");
  jv *r = sv_post(body, &st);
  char *text = sv_answer(r);
  const long pt = hc_int(r, "usage.prompt_tokens"), ct = hc_int(r, "usage.completion_tokens");
  char *want = flat(ref), *got = flat(text);
  CHECK(st == 200 && !strcmp(hc_str(r, "object"), "chat.completion") && !strcmp(hc_str(r, "choices.0.message.role"), "assistant"), "a chat completion: %d", st);
  // the server drops the newlines right after the reasoning, bench keeps them: compared without them
  CHECK(contract_text(sv_strip(got), sv_strip(want)), "greedy output equals `redline bench`, up to a near-tie: \"%s\" / \"%s\"", got, want);
  CHECK(hc_int(r, "usage.total_tokens") == pt + ct && ct <= 60, "usage adds up: %ld + %ld = %ld", pt, ct, hc_int(r, "usage.total_tokens"));

  sv_stream s;
  sv_stream_post(body, &s);
  char *stext = malloc(strlen(sv_text(&s.reasoning)) + strlen(sv_text(&s.content)) + 1);
  sprintf(stext, "%s%s", sv_text(&s.reasoning), sv_text(&s.content));
  CHECK(s.ok && !strcmp(stext, text) && !strcmp(s.finish, hc_str(r, "choices.0.finish_reason")), "streaming equals non-streaming: %s", stext);
  CHECK(hc_int(s.usage, "prompt_tokens") == pt && hc_int(s.usage, "completion_tokens") == ct && hc_int(s.usage, "total_tokens") == pt + ct &&
            (!m->short_cold || (hc_int(s.usage, "prompt_tokens_details.cached_tokens") == 0 && sv_cached(r) == 0)),
        "the usage chunk equals the usage; short prompts take no checkpoint");
  sv_stream_free(&s);
  json_free(r);
  free(body); free(text); free(stext); free(want); free(got);

  body = sv_msg(PROMPT, ", \"max_tokens\": 7");
  r = sv_post(body, &st);
  CHECK(!strcmp(hc_str(r, "choices.0.finish_reason"), "length") && hc_int(r, "usage.completion_tokens") == 7, "max_tokens 7 -> length: %s %ld", hc_str(r, "choices.0.finish_reason"), hc_int(r, "usage.completion_tokens"));
  json_free(r);
  free(body);

  for (int stream_it = 0; stream_it < 2 && !m->reasons; stream_it++) {
    body = sv_msg("Count from 1 to 12 separated by spaces, nothing else.", ", \"max_tokens\": 60, \"stop\": [\"5\"]");
    char content[256], finish[32];
    if (stream_it) {
      sv_stream_post(body, &s);
      snprintf(content, sizeof content, "%s", sv_text(&s.content));
      snprintf(finish, sizeof finish, "%s", s.finish);
      sv_stream_free(&s);
    } else {
      r = sv_post(body, &st);
      snprintf(content, sizeof content, "%s", sv_content(r));
      snprintf(finish, sizeof finish, "%s", hc_str(r, "choices.0.finish_reason"));
      json_free(r);
    }
    CHECK(!strcmp(sv_strip(content), "1 2 3 4") && !strcmp(finish, "stop"), "stop string \"5\" (%s): \"%s\" %s", stream_it ? "streaming" : "plain", content, finish);
    free(body);
  }

  body = sv_msg("Say hi.", ", \"max_tokens\": 24, \"min_tokens\": 24, \"ignore_eos\": true");   // a forced number of output tokens
  sv_stream_post(body, &s);
  CHECK(hc_int(s.usage, "completion_tokens") == 24 && !strcmp(s.finish, "length"), "min_tokens + ignore_eos force 24 tokens: %ld %s", hc_int(s.usage, "completion_tokens"), s.finish);
  sv_stream_free(&s);
  free(body);

  r = sv_post("{\"messages\": [{\"role\": \"user\", \"content\": \"What is 17*23? Answer briefly.\"}], \"temperature\": 0, \"max_tokens\": 700}", &st);
  const char *rc = hc_str(r, "choices.0.message.reasoning_content"), *ans = sv_content(r);
  CHECK(!strcmp(hc_str(r, "choices.0.finish_reason"), "stop") && *rc && strstr(ans, "391") && !strstr(ans, "</think>") && !strstr(rc, "</think>") && !strstr(ans, "<|") && !strstr(rc, "<|") && ans[0] != '\n',
        "thinking on: reasoning_content (%zu chars) and an answer: \"%.60s\"", strlen(rc), ans);
  json_free(r);

  // seeded sampling repeats itself; a top_k past the device range samples on the host
  const char *sampled = ", \"temperature\": 0.8, \"top_k\": 20, \"top_p\": 0.95, \"seed\": 7, \"max_tokens\": 40";
  char *sb = sv_msg("Write one sentence about the sea.", sampled);
  jv *s1 = sv_post(sb, &st), *s2 = sv_post(sb, &st);
  char *m1 = answer_json(hc_at(s1, "choices.0.message")), *m2 = answer_json(hc_at(s2, "choices.0.message"));
  CHECK(!strcmp(m1, m2), "seeded sampling repeats itself: %s / %s", m1, m2);
  char *sk = sv_with(sb, ", \"top_k\": 0");
  jv *s3 = sv_post(sk, &st);
  CHECK(st == 200 && hc_int(s3, "usage.completion_tokens") > 0, "top_k 0 samples on the host: %d", st);
  free(m1); free(m2); free(sb); free(sk);
  json_free(s1); json_free(s2); json_free(s3);

  tools();
  invalid_requests(m);
  prefix_cache(m);
  framing();
  load_unload(m);

  CHECK(srv_stop(&srv) == 0, "SIGTERM stops the server");
  char *log = test_slurp(srv.log);
  CHECK(strstr(log, "authentication on") != NULL && !strstr(log, KEY), "the log says authentication is on and never holds the key");
  if (m->check_log) m->check_log(log);
  free(log);
  cmd_free(&bench); free(ref);
  return test_end();
}
