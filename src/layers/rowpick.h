// The device sampler's launcher (layers/kernels/rowpick.hip): returns -1 for what the kernel cannot take, -3 when the launch fails.
#ifndef ROWPICK_H
#define ROWPICK_H
#include <stdint.h>

// Sampling parameters in device memory (mirrors kernels/sample_row.h): temp <= 0 keeps the greedy pick, else the token is sampled (top_k 1..64, top_p in (0, 1]) with
// a uniform that depends on (seed, position of the token) only.
typedef struct { float temp, top_p; int top_k, pad; unsigned long long seed; } SampParams;

// The parameters of run.h's run_set_sampling: temp <= 0 is greedy, else top_p outside (0, 1) is off.
static inline SampParams samp_params(float temp, float top_p, int top_k, unsigned long long seed) {
  return temp > 0 ? (SampParams){temp, top_p > 0 && top_p < 1 ? top_p : 1.f, top_k, 0, seed} : (SampParams){0, 1, 0, 0, 1};
}

// The tokens of `M` (1..64) bf16 logits rows y [M][ldy] into out [M]: ids maps a column to its token id (columns with an id >= nvocab are padding and never chosen), pos
// [m] is the position of row m's input token, so the produced token's position is pos[m] + 1. Row m takes the parameters sp[m * sps]: sps 0 = one set for every row
// (a verify step), 1 = a set a row (a batched step of several sessions). The lowest token id wins ties.
int op_sample_rows(const uint16_t *y, long ldy, const int *ids, int V, int nvocab, int *out, int M, const SampParams *sp, const int *pos, long sps);
#endif
