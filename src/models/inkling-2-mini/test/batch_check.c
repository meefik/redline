// Inkling-2-Mini's batched step (run_batch_step) on the real model: every session in a batch must get, bit for bit, the tokens its own plain decoder gives (every kernel of a
// row has the arithmetic of a one-token step, whatever the other rows are). Sessions of different prompt lengths, each first alone (the reference: run_greedy_step), then all
// together from cold prefills, decoded by batched steps until each has n tokens: plain sessions (the greedy chain) and drafted ones (run_spec_begin: the batched step feeds
// their anchor and keeps the drafter's context) share steps; greedy and drawn tokens (a draw depends on the session's seed and the position only). On code, half the sessions leave
// the batch for a stretch of drafted single-session steps and come back: their tokens still equal the plain decoder's, and the steps after the batched ones must still draft well
// (more than one token a step: the drafter's context was kept). A batch of 4 plain sessions must also decode well above one session's rate (it reads the weights once for all of them).
// Sessions a request holds are not picked by another, and a conversation returns to its own session.
#define _GNU_SOURCE
#include "model_test.h"
#include "held_sessions_test.h"
#include "sample.h"

#include <time.h>

#define MAXS 8
#define CTX 4096   // tokens of one session

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static const int PROMPT[MAXS] = {150, 700, 1500, 90, 400, 1900, 300, 1100};

static test_model m;
static const int32_t *prose[MAXS];
static int32_t *codep[MAXS];
static int ncode[MAXS];

// The reference of session i (prompt, temperature, code or prose) does not depend on the batch around it, so the cases share it: the first case that needs one computes it, the others
// take it from here (a case wanting more tokens than are kept computes it again).
typedef struct { int code, i, n; float temp; int32_t *tok; } refc_t;
static refc_t refc[2 * MAXS * 2];
static int nrefc;

static refc_t *ref_find(int code, float temp, int i) {
  for (int k = 0; k < nrefc; k++)
    if (refc[k].code == code && refc[k].temp == temp && refc[k].i == i) return &refc[k];
  return NULL;
}

static void ref_keep(int code, float temp, int i, const int32_t *tok, int n) {
  refc_t *e = ref_find(code, temp, i);
  if (!e) e = &refc[nrefc++];
  free(e->tok);
  *e = (refc_t){code, i, n, temp, malloc((size_t)n * 4)};
  memcpy(e->tok, tok, (size_t)n * 4);
}

static run *fresh(int ns) {
  char err[512];
  const run_cfg cfg = {.sessions = ns, .kv_tokens = (long)ns * CTX};
  run *r = run_new_cfg(&m.rd, &m.w, 0, &cfg, err, sizeof err);
  if (!r) { printf("  FAILED: run_new_cfg: %s\n", err); exit(TEST_FAIL); }
  if (getenv("T_MEM")) { size_t f, t; dev_mem_info(&f, &t); printf("  %d sessions: %.2f GB free of %.2f\n", ns, (double)f / 1e9, (double)t / 1e9); }
  return r;
}

typedef struct {
  const char *mode;   // "plain", "spec" (drafted loops), "mix" (every second one drafted)
  int ns, n;
  float temp;
  int code;           // code prompts, and the odd sessions run alone for a stretch
  double min_speedup;
} bcase;

static void batch_case(const bcase *c) {
  const int ns = c->ns, n = c->n;
  run *r = fresh(ns);
  char tag[128];
  snprintf(tag, sizeof tag, "%s, %d sessions, temperature %g%s", c->mode, ns, c->temp, c->code ? ", code, some alone for a stretch" : "");
  CHECK(run_batch_max(r) == ns && run_session_count(r) == ns && run_max_ctx(r) == ns * CTX, "%s: %d sessions, a pool of %d tokens, whose all one session may hold (%d, %d)", tag, ns, ns * CTX, run_batch_max(r), run_max_ctx(r));
  float *lg = malloc((size_t)MODEL_VOCAB * 4);
  int32_t *ref[MAXS], *got[MAXS], first[MAXS], out[MAXS * 16];
  int have[MAXS], sid[MAXS], nout[MAXS], drafted[MAXS], T[MAXS];
  const int32_t *prompt[MAXS];
  for (int i = 0; i < ns; i++) {
    ref[i] = malloc((size_t)(n + 32) * 4);
    got[i] = malloc((size_t)(n + 32) * 4);
    drafted[i] = !strcmp(c->mode, "spec") || (!strcmp(c->mode, "mix") && i % 2 == 0);
    prompt[i] = c->code ? codep[i] : prose[i];
    T[i] = c->code ? ncode[i] : PROMPT[i];
  }
  double serial = 0;
  for (int pass = 0; pass < 2; pass++)
    for (int i = 0; i < ns; i++) {
      const refc_t *kept = ref_find(c->code, c->temp, i);
      if (pass == 0 && kept && kept->n >= n && c->min_speedup <= 0) {   // this reference is already known
        memcpy(ref[i], kept->tok, (size_t)n * 4);
        continue;
      }
      RUN_OK(r, run_session_use(r, i));
      RUN_OK(r, run_set_sampling(r, c->temp, 0.95f, 20, 7 + (uint64_t)i));
      RUN_OK(r, run_prefill(r, prompt[i], T[i]) || run_logits_last(r, lg));
      first[i] = i2m_argmax(lg);
      if (pass == 0) {
        ref[i][0] = first[i];
        RUN_OK(r, run_greedy_begin(r, first[i], T[i]));
        const double t0 = now_ms();
        for (int k = 1; k < n; k++) RUN_OK(r, run_greedy_step(r, &ref[i][k]));
        serial += now_ms() - t0;
        ref_keep(c->code, c->temp, i, ref[i], n);
      } else {
        got[i][0] = first[i];
        have[i] = 1;
        RUN_OK(r, drafted[i] ? run_spec_begin(r, first[i]) : run_greedy_begin(r, first[i], T[i]));
      }
    }
  const double t0 = now_ms();
  const int mix = !strcmp(c->mode, "mix");   // the drafted sessions (the even ones) leave the batch too, not only the plain ones
  int aloned = 0;
  long solo_tokens = 0, solo_steps = 0;
  for (;;) {
    int k = 0;
    for (int i = 0; i < ns; i++)
      if (have[i] < n) sid[k++] = i;
    if (!k) break;
    if (k == 1 && ns > 1) {   // the last one runs alone
      const int s = sid[0];
      RUN_OK(r, run_session_use(r, s));
      if (drafted[s]) {
        RUN_OK(r, run_spec_step(r, out, &nout[0], NULL, NULL));
        memcpy(got[s] + have[s], out, (size_t)nout[0] * 4);
        have[s] += nout[0];
      } else {
        RUN_OK(r, run_greedy_step(r, &got[s][have[s]++]));
      }
      continue;
    }
    RUN_OK(r, run_batch_step(r, sid, k, out, nout));
    for (int j = 0; j < k; j++) {
      memcpy(got[sid[j]] + have[sid[j]], out + j * 16, (size_t)nout[j] * 4);
      have[sid[j]] += nout[j];
    }
    if (c->code && !aloned && have[sid[0]] >= n / 3) {   // the odd sessions (every one, when some are drafted) run alone until they have n * 2 / 3 tokens, then rejoin
      aloned = 1;
      for (int i = mix ? 0 : 1; i < ns; i += mix ? 1 : 2) {
        RUN_OK(r, run_session_use(r, i));
        while (have[i] < n * 2 / 3) {
          if (drafted[i]) {
            RUN_OK(r, run_spec_step(r, out, &nout[0], NULL, NULL));
            memcpy(got[i] + have[i], out, (size_t)nout[0] * 4);
            have[i] += nout[0];
            solo_tokens += nout[0];
            solo_steps++;
          } else {
            RUN_OK(r, run_greedy_step(r, &got[i][have[i]++]));
          }
        }
      }
    }
  }
  const double batched = now_ms() - t0;
  for (int i = 0; i < ns; i++) {
    int diff = -1;
    for (int k = 0; k < n && diff < 0; k++)
      if (ref[i][k] != got[i][k]) diff = k;
    CHECK(diff < 0, "%s: session %d (prompt %d) differs from its own decoder at token %d (%d, expected %d)", tag, i, T[i], diff, diff >= 0 ? got[i][diff] : 0, diff >= 0 ? ref[i][diff] : 0);
    free(ref[i]);
    free(got[i]);
  }
  if (solo_steps)
    CHECK((double)solo_tokens / (double)solo_steps > 1.5, "%s: a drafted session that ran alone after batched steps yields %.2f tokens a step (its drafter's context was kept)", tag,
          (double)solo_tokens / (double)solo_steps);
  if (c->min_speedup > 0)
    CHECK(serial >= c->min_speedup * batched, "%s: batched decode takes %.0f ms, %d sessions one at a time %.0f ms (want a speedup of %.1f)", tag, batched, ns, serial, c->min_speedup);
  free(lg);
  run_free(r);
}

int main(void) {
  test_model_open(&m);
  static const char code[] =
    "static int lcp(const int32_t *a, int na, const int32_t *b, int nb) {\n  int n = na < nb ? na : nb, i = 0;\n  while (i < n && a[i] == b[i]) i++;\n  return i;\n}\n\n"
    "static void cache_set(run *r, const int32_t *tokens, int n) {\n  free(r->cache_tok);\n  r->cache_tok = malloc((size_t)n * sizeof *tokens);\n"
    "  memcpy(r->cache_tok, tokens, (size_t)n * sizeof *tokens);\n  r->cache_n = n;\n}\n\n";
  for (int i = 0; i < MAXS; i++) {
    prose[i] = test_prose(&m, 2200, (unsigned)i);
    char head[64];
    snprintf(head, sizeof head, "/* unit %d */\n", i);
    ids a = {0};
    if (tok_encode_text(m.tk, head, strlen(head), &a)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
    for (int k = 0; k < 2 + i % 3; k++)
      if (tok_encode_text(m.tk, code, strlen(code), &a)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
    codep[i] = malloc(a.n * 4);
    memcpy(codep[i], a.v, a.n * 4);
    ncode[i] = (int)a.n;
    ids_free(&a);
  }
  held_sessions(&m);
  const bcase cases[] = {
    {"plain", 4, 32, 0, 0, 1.5},
    {"mix", 8, 32, 0.7f, 0, 0},   // before the 2 sessions of 24 tokens, which take their references from this one
    {"spec", 4, 32, 0, 0, 0},
    {"plain", 2, 24, 0.7f, 0, 0},
    {"mix", 6, 48, 0, 1, 0},
  };
  for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) batch_case(&cases[i]);
  return test_end();
}
