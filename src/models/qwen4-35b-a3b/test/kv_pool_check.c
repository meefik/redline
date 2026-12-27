// Qwen4's KV page table on the real model (needs Qwen4-35B-A3B under $MODELS_DIR and the GPU). The engine reads and writes the KV and the indexer's pooled keys
// through the page table: the ascending pool and two shuffled ones (run_set_block_shuffle) must give bit-identical prefill logits, decode logits, device-greedy
// tokens, drafted-decode tokens and prefix-cache continuation, for a prompt that spans three 1,024-token pages.
#include "model_test.h"
#include "run_test.h"

#define V MODEL_VOCAB
#define N 2200
#define EXTRA 300
#define FNV0 14695981039346656037ull

static uint64_t fnv(uint64_t h, const void *p, size_t n) {
  const unsigned char *b = p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

int main(void) {
  test_model m;
  test_model_open(&m);
  run *rn = test_model_run(&m, &(run_cfg){.kv_tokens = 8192});
  int32_t *tk = test_prose(&m, N + EXTRA + 40, 0);
  static float l[V];
  uint64_t h[3][5];
  const unsigned seeds[3] = {0, 1, 7};
  for (int s = 0; s < 3; s++) {
    RUN_OK(rn, run_set_block_shuffle(rn, seeds[s]));
    RUN_OK(rn, run_prefill(rn, tk, N) || run_logits_last(rn, l));
    h[s][0] = fnv(FNV0, l, sizeof l);
    const int first = argmax_row(l);
    h[s][1] = FNV0;
    for (int i = 0; i < 4; i++) {
      RUN_OK(rn, run_step(rn, tk[N + i], N + i, l));
      h[s][1] = fnv(h[s][1], l, sizeof l);
    }
    int32_t nx;
    h[s][2] = FNV0;
    RUN_OK(rn, run_prefill(rn, tk, N) || run_greedy_begin(rn, first, N));
    for (int i = 0; i < 12; i++) {
      RUN_OK(rn, run_greedy_step(rn, &nx));
      h[s][2] = fnv(h[s][2], &nx, 4);
    }
    h[s][3] = FNV0;
    RUN_OK(rn, run_prefill(rn, tk, N) || run_spec_begin(rn, first));
    for (int i = 0; i < 4; i++) {
      int32_t out[16];
      int nout = 0, nd = 0, mn = 0;
      RUN_OK(rn, run_spec_step(rn, out, &nout, &nd, &mn));
      h[s][3] = fnv(fnv(h[s][3], out, (size_t)nout * 4), &nd, 4);
    }
    int reused = 0;   // the live state is a prefix of the longer prompt: the continuation resumes from all of it
    RUN_OK(rn, run_prefill_cached(rn, tk, N, (int[]){1024}, 1, &reused) || run_prefill_cached(rn, tk, N + EXTRA, NULL, 0, &reused) || run_logits_last(rn, l));
    CHECK(reused == N, "pool %u: the continuation reused %d tokens, expected %d", seeds[s], reused, N);
    h[s][4] = fnv(FNV0, l, sizeof l);
  }
  static const char *const what[5] = {"prefill logits", "decode logits", "device-greedy tokens", "drafted tokens", "cached continuation logits"};
  for (int s = 1; s < 3; s++)
    for (int k = 0; k < 5; k++) CHECK(h[s][k] == h[0][k], "pool seed %u: %s equal the ascending pool's", seeds[s], what[k]);
  return test_end();
}
