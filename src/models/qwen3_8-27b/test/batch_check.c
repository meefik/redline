// C test of Qwen3.8's batched step (run_batch_step) on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU). A batched step runs every session's next token as a
// row of the verify step's GEMV (tq_gemm16), so a session in a batch gets, bit for bit, the tokens of its own verify chain: run_verify of one row and run_verify_commit,
// token after token (the plain decoder's M = 1 GEMV rounds differently, which flips a near-tie about once in 60 tokens: on word salad it would show within a few dozen tokens).
// Word-salad prompts of different lengths, each first alone (the reference), then all together from cold prefills until each has n tokens: plain sessions (the greedy chain) and
// drafted ones (run_spec_begin: the batched step feeds their anchor and keeps their drafter's ring) share steps; greedy and drawn tokens (the draw of a token depends on its
// session's seed and position only). On a repetitive text, where those flips do not occur and a drafted session equals the plain decoder, half the sessions leave the batch for a stretch of single-session steps
// (run_session_use, run_spec_step / run_greedy_step: a drafted one makes its drafts anew) and come back, which checks the hand-over of the live state in both directions.
// A batch of 8 plain sessions must also decode well above one session's rate (it reads the weights once for all of them). Sessions a request holds are not picked by another.
#define _GNU_SOURCE
#include "red.h"
#include "model_test.h"
#include "held_sessions_test.h"

#include <time.h>

#define MAXS 16
#define V MODEL_VOCAB

static test_model m;
static const int32_t *prose[MAXS];
static int32_t *codep[MAXS];
static int ncode[MAXS];

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// the prompt lengths of the word-salad sessions
static const int PROMPT[MAXS] = {150, 700, 1500, 90, 400, 2000, 300, 1100, 250, 600, 1200, 80, 900, 350, 1700, 500};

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
  return test_model_run(&m, &(run_cfg){.sessions = ns, .kv_tokens = (long)ns * 4096, .ck_slots = 1});
}

typedef struct {
  const char *mode;   // "plain" (greedy chains), "spec" (drafted loops), "mix" (every second one drafted)
  int ns, n;
  float temp;
  int code;           // repetitive code prompts, the plain decoder as the reference, and the odd sessions run alone for a stretch
  double min_speedup;
} bcase;

static void batch_case(const bcase *c) {
  const int ns = c->ns, n = c->n;
  run *r = fresh(ns);
  char tag[128];
  snprintf(tag, sizeof tag, "%s, %d sessions, temperature %g%s", c->mode, ns, c->temp, c->code ? ", repetitive code, some alone for a stretch" : "");
  CHECK(run_batch_max(r) == ns, "%s: batches of %d sessions (%d)", tag, ns, run_batch_max(r));
  static float lg[V];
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
      first[i] = q38_argmax(lg);
      if (pass == 0) {
        ref[i][0] = first[i];
        if (c->code) {   // the plain decoder
          RUN_OK(r, run_greedy_begin(r, first[i], T[i]));
          for (int k = 1; k < n; k++) RUN_OK(r, run_greedy_step(r, &ref[i][k]));
        } else {         // the verify chain: one row a step
          int32_t cur = first[i];
          for (int k = 1; k < n; k++) {
            RUN_OK(r, run_verify(r, &cur, 1, T[i] + k - 1, NULL, &ref[i][k]));
            RUN_OK(r, run_verify_commit(r, 1));
            cur = ref[i][k];
          }
        }
        if (c->min_speedup > 0) {   // the rate of one session on its own: the plain decoder's
          RUN_OK(r, run_prefill(r, prompt[i], T[i]) || run_greedy_begin(r, first[i], T[i]));
          int32_t t;
          const double t0 = now_ms();
          for (int k = 1; k < n; k++) RUN_OK(r, run_greedy_step(r, &t));
          serial += now_ms() - t0;
        }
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
  for (;;) {
    int k = 0;
    for (int i = 0; i < ns; i++)
      if (have[i] < n) sid[k++] = i;
    if (!k) break;
    if (k == 1 && ns > 1) {   // the last one runs alone
      const int s = sid[0];
      RUN_OK(r, run_session_use(r, s));
      if (drafted[s]) {
        int nd, mn;
        RUN_OK(r, run_spec_step(r, out, &nout[0], &nd, &mn));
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
            int nd, mn;
            RUN_OK(r, run_spec_step(r, out, &nout[0], &nd, &mn));
            memcpy(got[i] + have[i], out, (size_t)nout[0] * 4);
            have[i] += nout[0];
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
  if (c->min_speedup > 0)
    CHECK(serial >= c->min_speedup * batched, "%s: batched decode takes %.0f ms, %d sessions one at a time %.0f ms (want a speedup of %.1f)", tag, batched, ns, serial, c->min_speedup);
  run_free(r);
}

// A batched step may write the context's last row. One session on a pool of two pages, so that the context is short: the steps up to its end are the verify chain's.
static void last_row(void) {
  enum { LEFT = 8 };
  run *r = test_model_run(&m, &(run_cfg){.sessions = 1, .kv_tokens = 2048, .ck_slots = 1});
  const int T = run_max_ctx(r) - LEFT;
  static float lg[V];
  int32_t ref[LEFT + 1], got[LEFT + 16];
  RUN_OK(r, run_prefill(r, prose[0], T) || run_logits_last(r, lg));
  ref[0] = got[0] = q38_argmax(lg);
  for (int k = 0; k < LEFT; k++) RUN_OK(r, run_verify(r, &ref[k], 1, T + k, NULL, &ref[k + 1]) || run_verify_commit(r, 1));
  RUN_OK(r, run_prefill(r, prose[0], T) || run_greedy_begin(r, got[0], T));
  const int sid = 0;
  for (int k = 0; k < LEFT; k++) {
    int nout;
    RUN_OK(r, run_batch_step(r, &sid, 1, got + k + 1, &nout));
    CHECK(nout == 1, "one token a plain step: %d", nout);
  }
  test_same("batched steps to the end of the context", ref, got, (LEFT + 1) * sizeof *ref);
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
    ids a = {0};
    char head[64];
    const int hn = snprintf(head, sizeof head, "/* unit %d */\n", i);
    if (tok_encode_text(m.tk, head, (size_t)hn, &a)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
    for (int k = 0; k < 2 + i % 3; k++)
      if (tok_encode_text(m.tk, code, strlen(code), &a)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
    codep[i] = malloc(a.n * 4);
    memcpy(codep[i], a.v, a.n * 4);
    ncode[i] = (int)a.n;
    ids_free(&a);
  }
  held_sessions(&m);
  last_row();
  const bcase cases[] = {
    {"plain", 8, 48, 0, 0, 2.0},
    {"mix", 8, 48, 0.7f, 0, 0},   // before the 2 sessions of 32 tokens, which take their references from this one
    {"spec", 4, 48, 0, 0, 0},
    {"plain", 2, 32, 0.7f, 0, 0},
    {"plain", 16, 24, 0, 0, 0},
    {"mix", 6, 48, 0, 1, 0},
  };
  for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) batch_case(&cases[i]);
  return test_end();
}
