// C test of `redline serve` running several requests at once (engine/serve.c's task list and run_batch_step), for every model (a request gets the tokens it would get alone, so the
// answers compare equal). Four conversations with long system prompts of their own, on a server of 4 sessions:
//  - three long generations stream at the same time, every one producing events within seconds (a server that serves one request at a time would not start the second
//    before the first has finished its thousands of tokens); a client that leaves leaves the others running;
//  - the first turns of the four conversations sent together, and then their second turns, give the answers of a one-session server that runs them one after the other
//    (greedy, up to a near-tie), and each second turn resumes from its conversation's own cache (usage.prompt_tokens_details.cached_tokens), whichever session it ran on; the log names the
//    sessions.
// Needs a GPU and the model folder under $MODELS_DIR. The body of a model's serve_concurrent test: models/<m>/test/<m>_serve_concurrent_check.c includes this and calls one_model().
#pragma once
#include "test.h"
#include "http_client.h"
#include "proc_test.h"
#include "serve_test.h"

#define NCONV 4

static const char *const NAMES[NCONV] = {"Alpha", "Beta", "Gamma", "Delta"};
static const char *const WORDS[NCONV][5] = {{"river", "stone", "lantern", "meadow", "compass"}, {"engine", "ribbon", "orchard", "signal", "anchor"},
                                            {"violin", "thunder", "paper", "harbor", "window"}, {"silver", "winter", "forest", "candle", "bridge"}};

typedef struct { char text[256]; long cached; } answer;

// a long system prompt that differs from the other conversations' from its first sentence on
static char *system_text(int k) {
  jbuf b = {0};
  jb_printf(&b, "You are assistant %s.", NAMES[k]);
  for (int i = 0; i < 160; i++) jb_printf(&b, " Fact %d of %s: the %s number %d is noted.", i, NAMES[k], WORDS[k][i % 5], i * 7 + (int)strlen(NAMES[k]));
  return b.p;
}

// the request body of conversation k: its messages so far (a JSON array's members) and the new user message
static char *turn_body(const jbuf *msgs, int k, int turn) {
  char q[64];
  snprintf(q, sizeof q, "What is Fact %d of %s?", turn ? 20 : 3, NAMES[k]);
  jbuf b = {0};
  jb_printf(&b, "{\"messages\": [%s, {\"role\": \"user\", \"content\": ", msgs->p);
  jb_str(&b, q, strlen(q));
  jb_puts(&b, "}], \"temperature\": 0, \"max_tokens\": 32, \"chat_template_kwargs\": {\"enable_thinking\": false}}");
  return b.p;
}

// the answer: Inkling writes part of it as reasoning, even with thinking off
static void take(const jv *r, answer *a) {
  snprintf(a->text, sizeof a->text, "%s%s", hc_str(r, "choices.0.message.reasoning_content"), sv_content(r));
  a->cached = sv_cached(r);
}

// The four requests of `body`, together (all sent before any is read) or one after the other
static void send_turn(char *const *body, int together, answer *out, const char *what) {
  int fd[NCONV], st;
  if (together)
    for (int k = 0; k < NCONV; k++) fd[k] = sv_open(body[k], 0);
  for (int k = 0; k < NCONV; k++) {
    jv *r;
    if (together) {
      hc_resp rr;
      st = hc_reply(fd[k], 120, &rr);
      r = hc_json(&rr);
      hc_free(&rr);
      close(fd[k]);
    } else {
      r = sv_post(body[k], &st);
    }
    CHECK(st == 200, "%s of %s: %d", what, NAMES[k], st);
    take(r, &out[k]);
    json_free(r);
  }
}

// the conversation histories (the system prompts, then each first turn and its answer)
static void history(jbuf *hist, const answer *first) {
  for (int k = 0; k < NCONV; k++) {
    jb_free(&hist[k]);
    char *sys = system_text(k);
    jb_puts(&hist[k], "{\"role\": \"system\", \"content\": ");
    jb_str(&hist[k], sys, strlen(sys));
    jb_putc(&hist[k], '}');
    free(sys);
    if (!first) continue;
    char q[64];
    snprintf(q, sizeof q, "What is Fact 3 of %s?", NAMES[k]);
    jb_puts(&hist[k], ", {\"role\": \"user\", \"content\": ");
    jb_str(&hist[k], q, strlen(q));
    jb_puts(&hist[k], "}, {\"role\": \"assistant\", \"content\": ");
    jb_str(&hist[k], first[k].text, strlen(first[k].text));
    jb_putc(&hist[k], '}');
  }
}

static inline int one_model(const char *folder, const char *extra) {
  const char *why = sv_skip(folder);
  if (why) {
    printf("  skipped %s: %s\n", folder, why);
    return 0;
  }
  answer c1[NCONV], c2[NCONV], s1[NCONV], s2[NCONV];
  jbuf hist[NCONV] = {{0}};
  char *body[NCONV];
  server srv;

  // the server of 4 sessions: three long generations at once (the model loads with them), then the turns of the conversations, each sent together
  REQUIRE(sv_up(&srv, "serve_concurrent", folder, folder, NULL, NCONV, extra) == 0, "%s: the server comes up", folder);
  char *story = sv_msg("Write a very long story about a lighthouse.", ", \"max_tokens\": 4000");
  int fd[3];
  const double t0 = hc_now();
  for (int i = 0; i < 3; i++) fd[i] = sv_open(story, 1);
  int up = 0;
  for (int i = 0; i < 3; i++) up += sv_wait_events(fd[i], 20);
  const double t_up = hc_now() - t0;
  CHECK(up == 3 && t_up < 40, "%s: three long generations stream at once: %d of 3 produced events after %.1f s", folder, up, t_up);
  close(fd[2]);
  CHECK(sv_wait_events(fd[0], 60) && sv_wait_events(fd[1], 60), "%s: the others go on after a client left", folder);
  close(fd[0]);
  close(fd[1]);
  free(story);
  history(hist, NULL);
  for (int k = 0; k < NCONV; k++) body[k] = turn_body(&hist[k], k, 0);
  send_turn(body, 1, c1, "first turn");
  for (int k = 0; k < NCONV; k++) free(body[k]);
  history(hist, c1);
  for (int k = 0; k < NCONV; k++) body[k] = turn_body(&hist[k], k, 1);
  send_turn(body, 1, c2, "second turn");
  for (int k = 0; k < NCONV; k++) free(body[k]);
  CHECK(srv_stop(&srv) == 0, "%s: SIGTERM stops the server", folder);
  char *log = test_slurp(srv.log);
  CHECK(strstr(log, "4 sessions") && strstr(log, ", session 1") && strstr(log, ", session 2") && strstr(log, ", session 3"), "%s: the log names the sessions the requests ran on", folder);
  free(log);

  // the reference: a server of one session, the turns one after the other (the second turns' history made of the first answers above, so that the prompts are the same)
  REQUIRE(sv_up(&srv, "serve_concurrent", folder, folder, NULL, 0, extra) == 0, "%s: the reference server comes up", folder);
  history(hist, NULL);
  for (int k = 0; k < NCONV; k++) body[k] = turn_body(&hist[k], k, 0);
  send_turn(body, 0, s1, "reference first turn");
  for (int k = 0; k < NCONV; k++) free(body[k]);
  history(hist, c1);
  for (int k = 0; k < NCONV; k++) body[k] = turn_body(&hist[k], k, 1);
  send_turn(body, 0, s2, "reference second turn");
  for (int k = 0; k < NCONV; k++) { free(body[k]); jb_free(&hist[k]); }
  CHECK(srv_stop(&srv) == 0, "%s: SIGTERM stops the reference server", folder);

  for (int k = 0; k < NCONV; k++) {
    CHECK(*c1[k].text && contract_text(c1[k].text, s1[k].text), "%s: %s's first turn, run together, is the one run alone, up to a near-tie: \"%s\" / \"%s\"", folder, NAMES[k], c1[k].text, s1[k].text);
    CHECK(*c2[k].text && contract_text(c2[k].text, s2[k].text), "%s: %s's second turn, run together, is the one run alone, up to a near-tie: \"%s\" / \"%s\"", folder, NAMES[k], c2[k].text, s2[k].text);
    CHECK(c2[k].cached > 1000, "%s: %s's second turn resumes from its own cache: %ld tokens cached", folder, NAMES[k], c2[k].cached);
  }
  return 0;
}
