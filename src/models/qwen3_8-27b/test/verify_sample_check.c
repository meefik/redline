// C test of the verify step and the device's sampled picks on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU).
//  1. run_verify (the tq_gemm16 path over M rows) against M sequential run_step calls (the M = 1 GEMV path), teacher-forced on the same tokens: per row the logits' KL, whether
//     the argmax agrees up to a near-tie and whether the device's own argmax is the host's of the verify logits; after run_verify_commit(n) the GDN recurrent state and conv window against the
//     state after n sequential steps, and the logits of the next step in both worlds. The paths differ by rounding (activations quantised per K-slice or per token), which moves a
//     near-tie now and then, so the bounds separate rounding from a bug.
//  2. With run_set_sampling the plain chain (run_greedy_*) and the rows of a verify step draw their tokens on the device from the top_k / top_p / temperature distribution with a
//     uniform that depends on (seed, position of the token) only; the host replays the draw with sample.c on the step's own logits and must get the same token.
#include "red.h"
#include "model_test.h"
#include "sample.h"

#define V MODEL_VOCAB

static run *rn;
static int32_t *tk;

static double l2rel(const uint16_t *a, const uint16_t *b, size_t n, float (*f)(uint16_t)) {
  double d = 0, s = 0;
  for (size_t i = 0; i < n; i++) {
    const double x = f(a[i]), y = f(b[i]);
    d += (x - y) * (x - y);
    s += x * x;
  }
  return sqrt(d / s);
}

static void verify_case(int n0, int M, int cn) {
  static float ls[16 * V], lv[16 * V], nx_s[V], nx_v[V];
  static uint16_t ss[Q38_SSM], cs[Q38_CONV], sv[Q38_SSM], cv[Q38_CONV];
  int32_t am_v[16];
  // sequential: the M rows, and the state after cn tokens
  RUN_OK(rn, run_prefill(rn, tk, n0));
  for (int i = 0; i < M; i++) {
    RUN_OK(rn, run_step(rn, tk[n0 + i], n0 + i, ls + (size_t)i * V));
    if (i + 1 == cn) RUN_OK(rn, run_state_read(rn, ss, cs));
  }
  RUN_OK(rn, run_prefill(rn, tk, n0));   // the next step after cn tokens: replay them, then one more
  for (int i = 0; i <= cn; i++) RUN_OK(rn, run_step(rn, tk[n0 + i], n0 + i, nx_s));
  // verify
  RUN_OK(rn, run_prefill(rn, tk, n0) || run_verify(rn, tk + n0, M, n0, lv, am_v));
  double worst = 0;
  double flip = 0;   // the widest margin, in the sequential logits, by which the verify path's pick loses to the sequential one
  int dev_ok = 0;
  for (int i = 0; i < M; i++) {
    const float *a = ls + (size_t)i * V, *b = lv + (size_t)i * V;
    worst = test_max(worst, q38_kl(a, b));
    flip = test_max(flip, (double)a[q38_argmax(a)] - a[q38_argmax(b)]);
    dev_ok += am_v[i] == q38_argmax(b);
  }
  RUN_OK(rn, run_verify_commit(rn, cn) || run_state_read(rn, sv, cv) || run_step(rn, tk[n0 + cn], n0 + cn, nx_v));
  const double ssm = l2rel(ss, sv, Q38_SSM, test_f32_of_fp16), conv = l2rel(cs, cv, Q38_CONV, test_f32_of_bf16), next = q38_kl(nx_s, nx_v);
  CHECK(dev_ok == M, "verify of %d rows after %d tokens: the device argmax is the host's of the logits in %d rows", M, n0, dev_ok);
  CHECK(worst < 0.03, "verify of %d rows after %d tokens: worst row KL %.3g (< 0.03)", M, n0, worst);
  CHECK(flip < 0.3, "verify of %d rows after %d tokens: a different argmax only across a near-tie (widest margin %.3g < 0.3)", M, n0, flip);
  CHECK(next < 0.01, "verify of %d after %d, commit %d: next step KL %.3g (< 0.01)", M, n0, cn, next);
  CHECK(ssm < 0.05 && conv < 0.05, "verify of %d after %d, commit %d: state distance, recurrent %.4f, conv %.4f (< 0.05)", M, n0, cn, ssm, conv);
}

// the draw of the token at position tokpos (the device's formula: splitmix64 of the seed and the position)
static double draw(uint64_t seed, long tokpos) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t)(tokpos + 1);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static int host_pick(const float *row, float temp, float top_p, int top_k, uint64_t seed, long tokpos) {
  static float tmp[V];
  memcpy(tmp, row, sizeof tmp);
  for (int i = MODEL_TOK_COUNT; i < V; i++) tmp[i] = -INFINITY;   // padding ids are never tokens
  sampler s;
  sampler_init(&s, temp, top_p, top_k, 1);
  return sampler_pick_u(&s, tmp, V, draw(seed, tokpos));
}

int main(void) {
  test_model m;
  test_model_open(&m);
  rn = test_model_run(&m, &(run_cfg){.kv_tokens = Q38_TEST_KV, .ck_slots = 1});
  tk = test_prose(&m, 2000, 0);
  run_set_graph(rn, 0);

  verify_case(800, 8, 8);
  verify_case(600, 16, 5);
  verify_case(1200, 8, 3);
  verify_case(400, 2, 1);

  run_set_graph(rn, 1);
  static float lg[V], rows[8 * V];
  const struct { float temp, top_p; int top_k; uint64_t seed; } cfg[] = {{1.0f, 0.95f, 20, 11}, {0.7f, 0.9f, 40, 12}, {1.5f, 1.0f, 64, 13}, {1.0f, 0.5f, 5, 14}};
  for (unsigned c = 0; c < sizeof cfg / sizeof *cfg; c++) {
    RUN_OK(rn, run_set_sampling(rn, cfg[c].temp, cfg[c].top_p, cfg[c].top_k, cfg[c].seed));
    // the plain chain: 10 draws on the device, then the same inputs through run_step and the host's draw on each step's logits
    const int p = 500 + 7 * (int)c;
    int32_t chain[10];
    int agree = 0, distinct = 0;
    RUN_OK(rn, run_prefill(rn, tk, p) || run_greedy_begin(rn, tk[p], p));
    for (int i = 0; i < 10; i++) RUN_OK(rn, run_greedy_step(rn, &chain[i]));
    RUN_OK(rn, run_prefill(rn, tk, p));
    for (int i = 0; i < 10; i++) {
      RUN_OK(rn, run_step(rn, i ? chain[i - 1] : tk[p], p + i, lg));
      agree += chain[i] == host_pick(lg, cfg[c].temp, cfg[c].top_p, cfg[c].top_k, cfg[c].seed, p + i + 1);
      distinct += i && chain[i] != chain[i - 1];
    }
    CHECK(agree == 10, "sampling config %u: the device chain's draws equal the host sampler's in %d of 10 steps", c, agree);
    CHECK(distinct > 2, "sampling config %u: the chain is sampled, not constant (%d changes)", c, distinct);
    // the rows of a verify step
    for (int t = 0; t < 2; t++) {
      const int q = 700 + 13 * t;
      int32_t am[8];
      RUN_OK(rn, run_prefill(rn, tk, q) || run_verify(rn, tk + q, 8, q, rows, am));
      int ok = 0;
      for (int r = 0; r < 8; r++) ok += am[r] == host_pick(rows + (size_t)r * V, cfg[c].temp, cfg[c].top_p, cfg[c].top_k, cfg[c].seed, q + r + 1);
      CHECK(ok == 8, "sampling config %u: verify rows at %d: %d of 8 device draws equal the host sampler's", c, q, ok);
    }
  }
  return test_end();
}
