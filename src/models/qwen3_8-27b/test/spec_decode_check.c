// C test of the drafted decode loop on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU): run_spec_step after a prefill, N tokens generated.
// Mode 0 verifies the n-gram scan's drafts and, with the drafter loaded, the DFlash2 drafter's block (overridden by n-gram tails where the history agrees). Mode 1 forces drafts cut
// from an earlier continuation of the same prompt and corrupted at a random place (run_spec_force: random accept lengths, A = 0 included), which exercises the accept / flush / KV
// paths on any text. Every produced token must agree with a plain decode of its own prefix (the M = 1 path, teacher forced) at least 90 % of the time (95 % over a longer text): near-ties flip about 1 in 60,
// a state or KV error after a rejection would collapse it. A repetitive text must yield more than 2 tokens per step with the n-gram scan alone, and the drafter must pay on prose,
// where the scan finds nothing. Sampled picks (run_set_sampling with top_k 1, greedy through the sampling kernel) must behave as greedy ones.
#include "red.h"
#include "model_test.h"

#define N 64
#define V MODEL_VOCAB

typedef struct { double tps, agree; int hist[17], same; int32_t out[N + 16]; } sres;

static int32_t *encode(const test_model *m, const char *text, int reps, int *n) {
  ids a = {0};
  for (int i = 0; i < reps; i++)
    if (tok_encode_text(m->tk, text, strlen(text), &a)) { printf("  FAILED: tokenising\n"); exit(TEST_FAIL); }
  int32_t *v = malloc(a.n * 4);
  memcpy(v, a.v, a.n * 4);
  *n = (int)a.n;
  ids_free(&a);
  return v;
}

// A plain greedy continuation of the prompt (the device chain): the tokens mode 1 cuts its drafts from
static void plain(run *rn, const int32_t *prompt, int n0, int32_t *G) {
  static float lg[V];
  RUN_OK(rn, run_prefill(rn, prompt, n0) || run_logits_last(rn, lg));
  G[0] = q38_argmax(lg);
  RUN_OK(rn, run_greedy_begin(rn, G[0], n0));
  for (int i = 1; i < N + 16; i++) RUN_OK(rn, run_greedy_step(rn, &G[i]));
}

// One case on rn: prefill of the first n0 tokens, N tokens drafted; G is a plain continuation of the same prompt (N + 16 tokens, NULL: none): mode 1 draws its drafts from it,
// and o->same counts the leading tokens that equal it.
static void spec_case(run *rn, const int32_t *prompt, int n0, int mode, const int32_t *G, int sampled, sres *o) {
  static float lg[V];
  int32_t *S = o->out;
  int ns = 1, steps = 0;
  memset(o->hist, 0, sizeof o->hist);
  test_seed(1234 + (uint64_t)mode);
  RUN_OK(rn, run_prefill(rn, prompt, n0) || run_logits_last(rn, lg));
  S[0] = q38_argmax(lg);
  RUN_OK(rn, run_spec_begin(rn, S[0]));
  while (ns < N) {
    int32_t out[16];
    int nout, nd, mn;
    if (mode == 1) {   // drafts from G at the current position, corrupted at a random place (c = D: all correct)
      int32_t d[15];
      const int D = (int)(test_u64() % 9);
      int ok = 1;
      for (int i = 0; i < ns && ok; i++) ok = S[i] == G[i];
      for (int i = 0; i < D; i++) d[i] = ok && ns + i < N + 16 ? G[ns + i] : (int32_t)(test_u64() % MODEL_TOK_COUNT);
      if (D) {
        const int c = (int)(test_u64() % (D + 1));
        if (c < D) d[c] = (d[c] + 1 + (int)(test_u64() % 1000)) % MODEL_TOK_COUNT;
      }
      run_spec_force(rn, d, D);
    }
    RUN_OK(rn, run_spec_step(rn, out, &nout, &nd, &mn));
    for (int i = 0; i < nout && ns < N + 16; i++) S[ns++] = out[i];
    o->hist[nout]++;
    steps++;
  }
  o->tps = (double)(ns - 1) / steps;
  for (o->same = 0; G && o->same < N && S[o->same] == G[o->same];) o->same++;
  // teacher-forced agreement with a plain decode of the same prefixes
  RUN_OK(rn, run_prefill(rn, prompt, n0) || run_logits_last(rn, lg));
  int agree = q38_argmax(lg) == S[0];
  for (int k = 1; k < N; k++) {
    int pick;
    if (sampled) RUN_OK(rn, run_greedy_begin(rn, S[k - 1], n0 + k - 1) || run_greedy_step(rn, &pick));
    else {
      RUN_OK(rn, run_step(rn, S[k - 1], n0 + k - 1, lg));
      pick = q38_argmax(lg);
    }
    agree += pick == S[k];
  }
  o->agree = 100.0 * agree / N;
}

static void judge(const char *what, const sres *o) {
  int kinds = 0;
  for (int i = 1; i <= 16; i++) kinds += o->hist[i] > 0;
  CHECK(o->agree >= 90.0, "%s: %.2f tokens/step, agreement with a plain decode %.1f %% (>= 90), %d accept lengths", what, o->tps, o->agree, kinds);
}

int main(void) {
  test_model m;
  test_model_open(&m);
  static const char code[] =
    "static int lcp(const int32_t *a, int na, const int32_t *b, int nb) {\n  int n = na < nb ? na : nb, i = 0;\n  while (i < n && a[i] == b[i]) i++;\n  return i;\n}\n\n"
    "static void cache_set(run *r, const int32_t *tokens, int n) {\n  free(r->cache_tok);\n  r->cache_tok = malloc((size_t)n * sizeof *tokens);\n"
    "  memcpy(r->cache_tok, tokens, (size_t)n * sizeof *tokens);\n  r->cache_n = n;\n}\n\n"
    "static int kv_pages(long tokens) {\n  return (int)((tokens + PAGE - 1) / PAGE);\n}\n\n";
  static const char prose[] =
    "The old lighthouse keeper climbed the spiral stairs every evening, a habit he had kept for forty years. At the top, he would trim the wick, polish the great lens and "
    "wait for the last light to fade from the western sky. Ships passing in the dark knew nothing of him, only the steady beam that swept across the water and told them where "
    "the rocks lay. In winter the wind pulled at the shutters and the sea threw spray against the glass, and he would sit with a cup of tea and listen to the radio, "
    "thinking of the letters he meant to write to his daughter in the city. She had asked him many times to leave the island and live closer to her, but he always said the "
    "light needed him, and that a man who is needed is rarely lonely. ";
  int ncode, nprose;
  const int32_t *C = encode(&m, code, 3, &ncode), *P = encode(&m, prose, 1, &nprose);
  sres *r = calloc(6, sizeof *r);

  run *rn = test_model_run(&m, &(run_cfg){.no_drafter = 1, .kv_tokens = Q38_TEST_KV, .ck_slots = 1});   // n-gram drafts alone
  int32_t G[N + 16];
  plain(rn, C, ncode, G);
  spec_case(rn, C, ncode, 0, G, 0, &r[0]);
  judge("n-gram, repetitive code, mode 0", &r[0]);
  CHECK(r[0].same == N, "n-gram, repetitive code: the output equals the plain continuation for its first %d of %d tokens", r[0].same, N);
  CHECK(r[0].tps > 2.0, "n-gram, repetitive code: long tails accepted, %.2f tokens/step > 2", r[0].tps);
  spec_case(rn, P, nprose, 0, NULL, 0, &r[1]);
  judge("n-gram, prose, mode 0", &r[1]);
  RUN_OK(rn, run_set_sampling(rn, 1.0f, 0.95f, 1, 17));   // top_k 1: greedy through the sampling kernel
  spec_case(rn, C, ncode, 0, G, 1, &r[2]);
  judge("n-gram, repetitive code, sampled with top_k 1", &r[2]);
  CHECK(r[2].same == N, "sampled with top_k 1: the output equals the plain continuation for its first %d of %d tokens", r[2].same, N);
  CHECK(r[2].tps > 2.0, "sampled with top_k 1 on repetitive code: %.2f tokens/step > 2, as greedy", r[2].tps);
  run_free(rn);

  rn = test_model_run(&m, &(run_cfg){.kv_tokens = Q38_TEST_KV, .ck_slots = 1});   // with the drafter
  spec_case(rn, P, nprose, 0, NULL, 0, &r[3]);
  judge("drafter, prose, mode 0", &r[3]);
  CHECK(r[3].tps > r[1].tps + 0.3, "the drafter pays on prose: %.2f tokens/step against %.2f with the n-gram scan alone", r[3].tps, r[1].tps);
  spec_case(rn, C, ncode, 1, G, 0, &r[4]);
  judge("drafter, repetitive code, mode 1", &r[4]);
  CHECK(r[4].same == N, "forced drafts: the output equals the plain continuation for its first %d of %d tokens", r[4].same, N);
  int kinds = 0;
  for (int i = 1; i <= 16; i++) kinds += r[4].hist[i] > 0;
  CHECK(kinds >= 4 && r[4].hist[1] > 0, "forced drafts, random accept lengths: %d different lengths, A = 0 in %d steps", kinds, r[4].hist[1]);
  return test_end();
}
