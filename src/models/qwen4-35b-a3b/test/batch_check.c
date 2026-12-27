// Qwen4's batched step (run_batch_step) on the real model must give every session the tokens its own plain decoder gives, bit for bit: each session's rows are that
// session's verify step, and the batched kernels read and write only that session's state. Prompts of mixed lengths, two of which cross the indexer's dense end (2,051)
// while decoding and one that starts past it, so dense and sparse sessions share a step. Rows plain, drafted and mixed; greedy and drawn. A batch of 8 plain sessions must
// also decode well above one session's rate (it reads the weights once for all of them).
#include "model_test.h"
#include "held_sessions_test.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXS 9

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

// the prompt lengths of the sessions; 2030 and 2045 cross position 2051 within the decoded tokens
static const int PROMPT[MAXS] = {150, 2030, 700, 2045, 2500, 400, 600, 90, 250};

// ns sessions, n tokens each: first every session alone (the reference), then all together from cold prefills until each has n.
// keep > 0: once the first session has a third of its tokens, the sessions past `keep` sit out until the first `keep` are done.
static void batch_case(const test_model *m, const int32_t *stream, const char *mode, int ns, int n, float temp, double min_speedup, int keep) {
  const run_cfg cfg = {.sessions = ns, .kv_tokens = 24576};
  run *r = test_model_run(m, &cfg);
  char tag[64];
  snprintf(tag, sizeof tag, "%s, %d sessions, temperature %g", mode, ns, temp);
  int drafting = 0;   // the most tokens a session got from a step of `keep` sessions or fewer
  if (run_batch_max(r) < ns) { printf("  FAILED: %s: batches of %d sessions at most\n", tag, run_batch_max(r)); exit(TEST_FAIL); }
  float *lg = malloc(MODEL_VOCAB * 4);
  int32_t *ref[MAXS], *got[MAXS], first[MAXS], out[MAXS * 16];
  int have[MAXS], sid[MAXS], nout[MAXS];
  for (int i = 0; i < ns; i++) {
    ref[i] = malloc((size_t)(n + 16) * 4);
    got[i] = malloc((size_t)(n + 16) * 4);
  }
  const int plain = !strcmp(mode, "plain");
  double serial = 0;
  for (int pass = 0; pass < 2; pass++)
    for (int i = 0; i < ns; i++) {
      const int32_t *p = stream + 311 * i;
      RUN_OK(r, run_session_use(r, i));
      RUN_OK(r, run_set_sampling(r, temp, 0.95f, 20, 7 + (uint64_t)i));
      RUN_OK(r, run_prefill(r, p, PROMPT[i]) || run_logits_last(r, lg));
      first[i] = first_token(lg, temp, 7 + (uint64_t)i);
      if (pass == 0) {
        ref[i][0] = first[i];
        RUN_OK(r, run_greedy_begin(r, first[i], PROMPT[i]));
        const double t0 = now_ms();
        for (int k = 1; k < n; k++) RUN_OK(r, run_greedy_step(r, &ref[i][k]));
        serial += now_ms() - t0;
      } else {
        got[i][0] = first[i];
        have[i] = 1;
        const int drafted = !strcmp(mode, "spec") || (!strcmp(mode, "mix") && i % 2 == 0);
        RUN_OK(r, drafted ? run_spec_begin(r, first[i]) : run_greedy_begin(r, first[i], PROMPT[i]));
      }
    }
  const double t0 = now_ms();
  for (;;) {
    int k = 0;
    for (int i = 0; i < ns; i++)
      if (have[i] < n) sid[k++] = i;
    if (keep && have[0] >= n / 3 && sid[0] < keep)
      while (k && sid[k - 1] >= keep) k--;
    if (!k) break;
    RUN_OK(r, run_batch_step(r, sid, k, out, nout));
    for (int j = 0; j < k; j++) {
      memcpy(got[sid[j]] + have[sid[j]], out + j * 16, (size_t)nout[j] * 4);
      if (k <= keep && nout[j] > drafting) drafting = nout[j];
      have[sid[j]] += nout[j];
    }
  }
  const double batched = now_ms() - t0;
  if (keep) CHECK(drafting > 1, "%s: %d sessions draft again after steps of %d, which have no rows for drafts (%d tokens a step at most)", tag, keep, ns, drafting);
  for (int i = 0; i < ns; i++) {
    int diff = -1;
    for (int k = 0; k < n && diff < 0; k++)
      if (ref[i][k] != got[i][k]) diff = k;
    CHECK(diff < 0, "%s: session %d (prompt %d) differs from its own decoder at token %d", tag, i, PROMPT[i], diff);
    free(ref[i]);
    free(got[i]);
  }
  if (plain && min_speedup > 0)
    CHECK(serial >= min_speedup * batched, "%s: batched decode takes %.0f ms, %d sessions one at a time %.0f ms (want a speedup of %.1f)", tag, batched, ns, serial, min_speedup);
  free(lg);
  run_free(r);
}

int main(void) {
  test_model m;
  test_model_open(&m);
  held_sessions(&m);
  int32_t *stream = text_stream(m.tk, 311 * MAXS + 2600);   // session i starts at 311 * i: their prompts differ
  batch_case(&m, stream, "plain", 8, 48, 0, 2.0, 0);
  batch_case(&m, stream, "spec", 4, 48, 0, 0, 0);
  batch_case(&m, stream, "mix", 8, 48, 0.7f, 0, 0);
  batch_case(&m, stream, "plain", 2, 32, 0.7f, 0, 0);
  batch_case(&m, stream, "spec", 9, 48, 0, 0, 4);
  free(stream);
  return test_end();
}
