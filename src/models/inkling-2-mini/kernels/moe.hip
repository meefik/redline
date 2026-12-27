// Inkling's expert routing (transformers' Inkling2LoopSparseMoeBlock): sigmoid scores, the chosen experts and their weights. The experts' projections are in texp.hip.
#include "common.h"
#include "topk.h"

#pragma clang fp contract(off)

#define NE 128
#define TOPK 8
#define RT_TOK 8   // tokens a block: a wave each

struct TopkArgs {
  const float *logits;   // [M][NE], x W_gate^T in f32
  const float *bias;     // [NE] e_score_correction_bias: added for the choice only
  int *idx;              // [M][TOPK]
  float *w;              // [M][TOPK]
  float scale;           // routed_scaling_factor
  int M;
};

// a wave a token: sigmoid scores, the TOPK largest score + bias (ties to the lower expert), weights = the chosen scores over their sum, times `scale`
extern "C" __global__ __launch_bounds__(32 * RT_TOK) void moe_topk(TopkArgs a) {
  const int lane = threadIdx.x & 31, m = blockIdx.x * RT_TOK + (threadIdx.x >> 5);
  if (m >= a.M) return;
  float s[NE / 32], key[NE / 32];
#pragma unroll
  for (int j = 0; j < NE / 32; j++) {
    s[j] = 1.0f / (1.0f + expf(-a.logits[(long)m * NE + lane + 32 * j]));
    key[j] = s[j] + a.bias[lane + 32 * j];
  }
  int ci;
  float cv, tot;
  topk_wave<NE / 32, TOPK>(key, s, lane, ci, cv, tot);
  if (lane < TOPK) {
    a.idx[(long)m * TOPK + lane] = ci;
    a.w[(long)m * TOPK + lane] = cv / (tot + 1e-20f) * a.scale;
  }
}
