// The body of a model's check that its drafter drafts again after plain steps that kept no context for it, on the real model: the drafts it makes then, and the tokens,
// which stay the plain decoder's. For a model whose drafted loop needs the context to reach the position (spec_ok). Include model_open_test.h and model.h first.
#ifndef SPEC_GAP_TEST_H
#define SPEC_GAP_TEST_H

static inline int32_t spec_gap_pick(const float *l) {
  int b = 0;
  for (int i = 1; i < MODEL_VOCAB; i++)
    if (l[i] > l[b]) b = i;
  return b;
}

static inline void spec_gap(run *r, const int32_t *prompt, int np) {
  enum { GAP = 3, N = 24 };   // plain steps first, then the drafted loop
  float *lg = malloc((size_t)MODEL_VOCAB * 4);
  int32_t ref[GAP + N], got[N + 16], tok;

  RUN_OK(r, run_prefill(r, prompt, np) || run_logits_last(r, lg));
  tok = spec_gap_pick(lg);
  for (int i = 0; i < GAP + N; i++) {
    ref[i] = tok;
    RUN_OK(r, run_step(r, tok, np + i, lg) || run_cache_append(r, &tok, 1));
    tok = spec_gap_pick(lg);
  }

  RUN_OK(r, run_prefill(r, prompt, np) || run_logits_last(r, lg));
  tok = spec_gap_pick(lg);
  for (int i = 0; i < GAP; i++) {   // no drafted loop: the drafter's context falls behind
    RUN_OK(r, run_step(r, tok, np + i, lg) || run_cache_append(r, &tok, 1));
    tok = spec_gap_pick(lg);
  }
  RUN_OK(r, run_spec_begin(r, tok));
  int have = 0, drafted = 0;
  got[have++] = tok;
  while (have < N) {
    int n, nd;
    RUN_OK(r, run_spec_step(r, got + have, &n, &nd, NULL));
    have += n, drafted += nd;
  }
  CHECK(drafted > 0, "drafts after %d plain steps: %d", GAP, drafted);
  test_same("the tokens drafted after a gap", ref + GAP, got, N * sizeof *got);
  free(lg);
}
#endif
