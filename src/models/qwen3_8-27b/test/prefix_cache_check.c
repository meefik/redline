// C test of the prefix cache on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU): the GDN checkpoints taken inside a prefill pass (run_ckpt_request)
// and run_prefill_cached on top of them.
//  1. Asking for checkpoints changes neither the pass's logits nor its final state; every saved slot (fp16 recurrent state and conv window of the 48 recurrent layers)
//     equals the live state of a cold prefill of its first p tokens bit for bit, in one chunk, with checkpoints at chunk ends and inside chunks; a position off the
//     chunk's 64 grid or past the prompt is rejected with the reason.
//  2. A hit resumes from the largest checkpoint at or below the common prefix, and its last-position logits and next 8 greedy tokens equal a cold prefill split at the
//     resume point(s) bit for bit; a prompt sharing less than the first checkpoint is a plain cold prefill; generated tokens appended to the cache are reused; a full
//     16-slot store evicts by the documented rule.
#include "red.h"
#include "model_test.h"

static run *rn;
static int32_t *base;   // the prompts' common text; "other text" is a prose stream of another salt
static float lg[2][MODEL_VOCAB];


static int diff16(const uint16_t *a, const uint16_t *b, size_t n) {
  int d = 0;
  for (size_t i = 0; i < n; i++) d += a[i] != b[i];
  return d;
}

// n tokens, checkpoints at pos[0..np) (slot i for pos[i]), prefill chunks of `chunk` (0: default)
static void ckpt_case(const int32_t *tok, int n, const int *pos, int np, int chunk) {
  static uint16_t s0[Q38_SSM], c0[Q38_CONV], s1[Q38_SSM], c1[Q38_CONV], sk[4][Q38_SSM], ck[4][Q38_CONV];
  int slot[4], got[4];
  for (int i = 0; i < np; i++) slot[i] = i;
  run_set_chunk(rn, chunk);
  RUN_OK(rn, run_prefill(rn, tok, n) || run_logits_last(rn, lg[0]) || run_state_read(rn, s0, c0));
  RUN_OK(rn, run_ckpt_request(rn, pos, slot, np) || run_prefill(rn, tok, n) || run_logits_last(rn, lg[1]) || run_state_read(rn, s1, c1));
  CHECK(!memcmp(lg[0], lg[1], sizeof lg[0]) && !diff16(s0, s1, Q38_SSM) && !diff16(c0, c1, Q38_CONV), "n %d chunk %d: asking for checkpoints changes nothing", n, chunk);
  for (int i = 0; i < np; i++) RUN_OK(rn, run_ckpt_read(rn, slot[i], &got[i], sk[i], ck[i]));   // all slots first: a shorter cold prefill drops those beyond it
  for (int i = 0; i < np; i++) {
    RUN_OK(rn, run_prefill(rn, tok, pos[i]) || run_state_read(rn, s1, c1));
    CHECK(got[i] == pos[i] && !diff16(sk[i], s1, Q38_SSM) && !diff16(ck[i], c1, Q38_CONV), "n %d chunk %d: slot %d (position %d) equals the cold prefill's state", n, chunk, i, pos[i]);
  }
}

static void decode8(const float *l, int32_t *gen, int T) {   // the next 8 greedy tokens after the prompt's last logits (the first 7 are fed)
  gen[0] = q38_argmax(l);
  RUN_OK(rn, run_greedy_begin(rn, gen[0], T));
  for (int i = 1; i < 8; i++) RUN_OK(rn, run_greedy_step(rn, &gen[i]));
}

static int snap[16], snap_n;   // the slots right after the cached call (the reference prefill that follows drops some)

// B through run_prefill_cached asking for `want`, which must resume at exp_reused; then the reference, a cold prefill split at `splits`: equal bit for bit
static void cached_case(const char *name, const int32_t *B, int n, const int *want, int nwant, int exp_reused, const int *splits, int nsplits) {
  int32_t g1[8], g2[8], reused = -1;
  RUN_OK(rn, run_prefill_cached(rn, B, n, want, nwant, &reused));
  snap_n = run_ckpt_list(rn, snap);
  RUN_OK(rn, run_logits_last(rn, lg[0]));
  decode8(lg[0], g1, n);
  CHECK(reused == exp_reused, "%s: reused %d tokens, expected %d", name, reused, exp_reused);
  run_set_split(rn, splits, nsplits);
  RUN_OK(rn, run_prefill(rn, B, n) || run_logits_last(rn, lg[1]));
  run_set_split(rn, NULL, 0);
  decode8(lg[1], g2, n);
  test_same(name, lg[0], lg[1], sizeof lg[0]);
  CHECK(!memcmp(g1, g2, sizeof g1), "%s: the 8 greedy tokens equal", name);
}

static void reset(const int32_t *other) { RUN_OK(rn, run_prefill(rn, other, 128)); }   // drops every checkpoint

static int32_t *join(const int32_t *head, int nh, const int32_t *tail, int nt) {   // head, then other text
  int32_t *v = malloc((size_t)(nh + nt) * 4);
  memcpy(v, head, (size_t)nh * 4);
  memcpy(v + nh, tail, (size_t)nt * 4);
  return v;
}

int main(void) {

  test_model m;
  test_model_open(&m);
  rn = test_model_run(&m, &(run_cfg){.kv_tokens = Q38_TEST_KV});
  base = test_prose(&m, 6000, 0);
  const int32_t *other = test_prose(&m, 6000, 1), *A = base;
  int reused, pos[16];

  // 1. checkpoints inside the pass (chunk ends, and positions inside chunks)
  ckpt_case(base, 1100, (int[]){64, 512, 832, 1088}, 4, 0);
  ckpt_case(base, 1500, (int[]){512, 832, 1024}, 3, 512);
  run_set_chunk(rn, 700);
  RUN_OK(rn, run_ckpt_request(rn, (int[]){512, 832}, (int[]){0, 1}, 2));
  CHECK(run_prefill(rn, base, 1100) == -1 && strstr(run_error(rn), "64-token grid"), "a checkpoint off its chunk's grid is rejected: %s", run_error(rn));
  run_set_chunk(rn, 0);
  RUN_OK(rn, run_ckpt_request(rn, (int[]){1152}, (int[]){0}, 1));
  CHECK(run_prefill(rn, base, 1100) == -1 && strstr(run_error(rn), "past the prompt"), "a checkpoint past the prompt is rejected: %s", run_error(rn));

  // 2. the cache
  const int an = 1100;
  reset(other);
  RUN_OK(rn, run_prefill_cached(rn, A, an, (int[]){384, 768}, 2, &reused));
  CHECK(reused == 0 && run_ckpt_list(rn, pos) == 2, "cold start: reused %d, two slots in use", reused);
  { int32_t *B = join(A, 768, other + 1000, 500);
    cached_case("B = A[0:768) + other text", B, 1268, NULL, 0, 768, (int[]){768}, 1);
    free(B); }

  reset(other);
  RUN_OK(rn, run_prefill_cached(rn, A, an, (int[]){384, 768}, 2, &reused));
  cached_case("A again (the last token is still computed)", A, an, NULL, 0, 768, (int[]){768}, 1);

  reset(other);
  RUN_OK(rn, run_prefill_cached(rn, A, an, (int[]){384, 768}, 2, &reused));
  { int32_t *C = join(A, 40, other + 2000, 300);
    cached_case("C shares 40 tokens with A: a plain cold prefill", C, 340, NULL, 0, 0, NULL, 0);
    CHECK(snap_n == 0, "the checkpoints of A are gone (their KV was overwritten)");
    free(C); }

  reset(other);
  RUN_OK(rn, run_prefill_cached(rn, A, an, (int[]){64, 384}, 2, &reused));
  { int32_t *D = join(A, 450, other + 3000, 250);
    cached_case("D shares 450 tokens, asks for 320 (below the resume point: ignored) and 576", D, 700, (int[]){320, 576}, 2, 384, (int[]){384}, 1);
    int has[3] = {0};
    for (int s = 0; s < 16; s++) has[0] += snap[s] == 64, has[1] += snap[s] == 384, has[2] += snap[s] == 576;
    CHECK(snap_n == 3 && has[0] == 1 && has[1] == 1 && has[2] == 1, "slots: 64 and 384 kept, 576 added (%d in use)", snap_n);
    free(D); }

  reset(other);
  RUN_OK(rn, run_prefill_cached(rn, A, an, (int[]){768}, 1, &reused));
  { int32_t gen[8];
    RUN_OK(rn, run_logits_last(rn, lg[0]));
    decode8(lg[0], gen, an);
    RUN_OK(rn, run_cache_append(rn, gen, 7));
    int32_t *E = malloc((size_t)(an + 7 + 200) * 4);
    memcpy(E, A, (size_t)an * 4);
    memcpy(E + an, gen, 7 * 4);
    memcpy(E + an + 7, other + 4000, 200 * 4);
    cached_case("E = A + the tokens generated after it + a new turn", E, an + 7 + 200, NULL, 0, 768, (int[]){768}, 1);
    free(E); }

  // the full store: four requests of four checkpoints each, every one resuming from the previous one's last
  reset(other);
  { int old[16], k = 0;
    const int starts[4] = {0, 320, 576, 832}, ns[4] = {400, 600, 800, 1050};
    for (int r = 0; r < 4; r++) {
      int want[4];
      for (int i = 0; i < 4; i++) want[i] = old[k++] = starts[r] + 64 * (i + (r == 0));
      RUN_OK(rn, run_prefill_cached(rn, base, ns[r], want, 4, &reused));
    }
    CHECK(run_ckpt_list(rn, pos) == 16, "16 slots in use");
    const int w3[] = {1088, 1152, 1216};
    cached_case("a request that needs 3 more slots evicts", base, 1250, w3, 3, 1024, (int[]){256, 512, 768, 1024}, 4);
    int kept = 0, fresh = 0, lowest = 0, resume = 0;
    for (int s = 0; s < 16; s++) {
      for (int i = 0; i < 16; i++) kept += snap[s] == old[i];
      for (int i = 0; i < 3; i++) fresh += snap[s] == w3[i];
      lowest += snap[s] == 64;
      resume += snap[s] == 1024;
    }
    CHECK(snap_n == 16, "still 16 slots (%d)", snap_n);
    CHECK(lowest == 1, "the lowest position (64) was kept");
    CHECK(resume == 1 && fresh == 3, "the resume point and the three new positions are in");
    CHECK(kept == 13, "exactly three of the older 16 were evicted (kept %d)", kept); }
  return test_end();
}
