// C test of the decode loop's machinery on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU):
//  1. recorded-graph replay gives bit-identical logits to plain launches over 20 steps;
//  2. the device-side greedy step picks the host argmax of the same step's logits (lowest id on ties, padding ids excluded);
//  3. chunked prefill stays within rounding noise of a single pass, layer by layer: the recurrent state is rounded to fp16 at each chunk boundary, which a single pass never
//     does (bounds: 0.5 % after layer 0, under 10 % at every layer; 0.2 % and 3 % measured);
//  4. a decode step agrees with the prefill of the same position, layer by layer: the decode kernels quantise activations per K-slice and the prefill per token, so the
//     residual streams differ by rounding noise; a wrong state layout, a skipped state write or a wrong gate shows as a large difference already in layer 0.
#include "red.h"
#include "model_test.h"

#define LAYERS 64
#define H 5120
#define SSM_BOUND 0.05

static run *rn;

// the residual stream of the last position after every layer of the following prefill / step goes to dst
static float res[3][LAYERS * H];

static void layers_report(const char *what, const float *a, const float *b, double layer0, double all) {
  double worst = 0, first = q38_rel(a, b, H);
  for (int l = 0; l < LAYERS; l++) {
    const double d = q38_rel(a + l * H, b + l * H, H);
    worst = test_max(worst, d);
  }
  CHECK(first < layer0 && worst < all, "%s: layer 0 %.4f (< %g), worst layer %.4f (< %g)", what, first, layer0, worst, all);
}

int main(void) {
  test_model m;
  test_model_open(&m);
  rn = test_model_run(&m, &(run_cfg){.kv_tokens = Q38_TEST_KV, .ck_slots = 1});
  int32_t *tok = test_prose(&m, 3000, 0);
  static float la[20 * MODEL_VOCAB], lb[20 * MODEL_VOCAB];

  // 1. graph replay against plain launches
  const int p = 600, steps = 20;
  for (int mode = 0; mode < 2; mode++) {
    run_set_graph(rn, !mode);
    RUN_OK(rn, run_prefill(rn, tok, p));
    for (int i = 0; i < steps; i++) RUN_OK(rn, run_step(rn, tok[p + i], p + i, (mode ? lb : la) + (size_t)i * MODEL_VOCAB));
  }
  test_same("graph replay and plain launches: logits of 20 steps", la, lb, sizeof la);

  // 2. device greedy against the host argmax: a chain of 12 steps on the device, then the same inputs through run_step; the chain's token at every step is the argmax of the logits
  run_set_graph(rn, 1);
  int agree = 0;
  for (int c = 0; c < 2; c++) {
    const int q = p + 50 * c;
    int32_t chain[12];
    RUN_OK(rn, run_prefill(rn, tok, q) || run_greedy_begin(rn, tok[q], q));
    for (int i = 0; i < 12; i++) RUN_OK(rn, run_greedy_step(rn, &chain[i]));
    RUN_OK(rn, run_prefill(rn, tok, q));
    for (int i = 0; i < 12; i++) {
      RUN_OK(rn, run_step(rn, i ? chain[i - 1] : tok[q], q + i, la));
      agree += chain[i] == q38_argmax(la);
    }
  }
  CHECK(agree == 24, "device greedy equals the host argmax of the same step's logits in %d of 24 steps", agree);

  // 3. chunked prefill: three chunks (1000, 1000, 600) against one pass
  static uint16_t ssm[2][Q38_SSM], conv[Q38_CONV];
  run_debug_dump(rn, res[0]);
  RUN_OK(rn, run_prefill(rn, tok, 2600) || run_state_read(rn, ssm[0], conv));
  run_debug_dump(rn, res[1]);
  run_set_chunk(rn, 1000);
  RUN_OK(rn, run_prefill(rn, tok, 2600) || run_state_read(rn, ssm[1], conv));
  run_set_chunk(rn, 0);
  layers_report("chunked prefill of 2600 tokens in chunks of 1000", res[0], res[1], 0.005, 0.1);
  // the last position's residual hardly sees the state of earlier chunks, the recurrent state itself does
  double d = 0, n = 0;
  for (size_t i = 0; i < Q38_SSM; i++) {
    const double x = test_f32_of_fp16(ssm[0][i]), y = test_f32_of_fp16(ssm[1][i]);
    d += (x - y) * (x - y);
    n += x * x;
  }
  CHECK(sqrt(d / n) < SSM_BOUND, "recurrent state after chunked prefill: relative L2 distance to the single pass %.4f (< %g)", sqrt(d / n), (double)SSM_BOUND);

  // 4. decode step against prefill, at a long and a short context
  for (int c = 0; c < 2; c++) {
    const int q = c ? 40 : 700;
    run_debug_dump(rn, res[0]);
    RUN_OK(rn, run_prefill(rn, tok, q + 1));
    run_debug_dump(rn, res[2]);
    RUN_OK(rn, run_prefill(rn, tok, q) || run_step(rn, tok[q], q, NULL));
    char what[64];
    snprintf(what, sizeof what, "decode step after %d tokens against prefill of %d", q, q + 1);
    layers_report(what, res[0], res[2], 0.02, 0.1);
  }
  return test_end();
}
