// Token sampling from fp32 logits on the host (one vector of V logits per step, one request at a time; the device-side pick is in kernels/sample_row.h).
#ifndef SAMPLE_H
#define SAMPLE_H
#include <stdint.h>

typedef struct {
  uint64_t state;   // xorshift64*
  float temp, top_p;
  int top_k;   // 0: off
} sampler;

void sampler_init(sampler *s, float temp, float top_p, int top_k, uint64_t seed);
// temp <= 0: argmax (lowest id on ties). Otherwise softmax(logits / temp), top_k, then nucleus top_p within it, one draw. `logits` is clobbered.
int32_t sampler_pick(sampler *s, float *logits, int n);
// The same with the draw given: r in [0, 1) (sampler_pick takes it from the generator). The device sampler (layers/kernels/sample_row.h, bf16 logits) is this function with r = splitmix64(seed, token position).
int32_t sampler_pick_u(const sampler *s, float *logits, int n, double r);
#endif
