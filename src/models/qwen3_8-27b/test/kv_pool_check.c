// C test of the KV block table on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU). The engine reads and writes KV through a block table: the identity table and two
// shuffled ones (run_set_block_shuffle) must give bit-identical prefill logits, decode logits, device-greedy tokens, drafted-decode tokens (the DFlash2 drafter's blocks with the n-gram
// drafts) and prefix-cache continuation, for a prompt that spans three 1,024-token pages.
#include "red.h"
#include "model_test.h"

#define V MODEL_VOCAB
#define N 2200
#define EXTRA 300

int main(void) {
  test_model m;
  test_model_open(&m);
  run *rn = test_model_run(&m, &(run_cfg){.kv_tokens = Q38_TEST_KV, .ck_slots = 1});
  int32_t *tk = test_prose(&m, N + EXTRA + 40, 0);
  static float l[V];
  uint64_t h[3][5];
  const unsigned seeds[3] = {0, 1, 7};
  for (int s = 0; s < 3; s++) {
    RUN_OK(rn, run_set_block_shuffle(rn, seeds[s]));
    RUN_OK(rn, run_prefill(rn, tk, N) || run_logits_last(rn, l));
    h[s][0] = q38_fnv(Q38_FNV0, l, sizeof l);
    const int first = q38_argmax(l);
    h[s][1] = Q38_FNV0;
    for (int i = 0; i < 4; i++) {
      RUN_OK(rn, run_step(rn, tk[N + i], N + i, l));
      h[s][1] = q38_fnv(h[s][1], l, sizeof l);
    }
    int32_t nx;
    h[s][2] = Q38_FNV0;
    RUN_OK(rn, run_prefill(rn, tk, N) || run_greedy_begin(rn, first, N));
    for (int i = 0; i < 12; i++) {
      RUN_OK(rn, run_greedy_step(rn, &nx));
      h[s][2] = q38_fnv(h[s][2], &nx, 4);
    }
    h[s][3] = Q38_FNV0;
    RUN_OK(rn, run_prefill(rn, tk, N) || run_spec_begin(rn, first));
    for (int i = 0; i < 4; i++) {
      int32_t out[16];
      int nout = 0, nd = 0, mn = 0;
      RUN_OK(rn, run_spec_step(rn, out, &nout, &nd, &mn));
      h[s][3] = q38_fnv(q38_fnv(h[s][3], out, (size_t)nout * 4), &nd, 4);
    }
    int reused = 0;   // a checkpoint inside the first prompt: the continuation resumes from it
    RUN_OK(rn, run_prefill_cached(rn, tk, N, (int[]){1024}, 1, &reused) || run_prefill_cached(rn, tk, N + EXTRA, NULL, 0, &reused) || run_logits_last(rn, l));
    CHECK(reused == 1024, "table %u: the continuation reused %d tokens, expected 1024", seeds[s], reused);
    h[s][4] = q38_fnv(Q38_FNV0, l, sizeof l);
  }
  static const char *const what[5] = {"prefill logits", "decode logits", "device-greedy tokens", "drafted tokens", "cached continuation logits"};
  for (int s = 1; s < 3; s++)
    for (int k = 0; k < 5; k++) CHECK(h[s][k] == h[0][k], "table seed %u: %s equal the identity table's", seeds[s], what[k]);
  return test_end();
}
