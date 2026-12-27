// The top-k of a MoE router in one wave: NE = 32 * J scores a token, lane l holding experts l + 32 j (j < J). Each round takes the largest key (a tie goes to the lower
// expert, a total order, so the picks do not depend on the reduction's shape), and the chosen values are summed in pick order, as a block that picks one expert a round and
// then sums chosen[0 .. TOPK) does. What a score is (softmax or sigmoid, a choice bias) and how the weights are scaled are the model's: it passes `key` (the ranking) and
// `val` (what the weights are made of).
#pragma once
#include "common.h"

// lane k < TOPK gets the k-th pick's expert ci and value cv, and every lane tot = the sum of the TOPK chosen values in pick order
template <int J, int TOPK>
__device__ __forceinline__ void topk_wave(float (&key)[J], const float (&val)[J], int lane, int &ci, float &cv, float &tot) {
  cv = 0.f;
  tot = 0.f;
  ci = 0;
  for (int k = 0; k < TOPK; k++) {
    float bv = key[0];
    int bi = lane;
#pragma unroll
    for (int j = 1; j < J; j++)
      if (key[j] > bv) { bv = key[j]; bi = lane + 32 * j; }   // j ascending: a tie keeps the lower expert
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = lane_xor(bv, o);
      const int oi = lane_xor(bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    float pw = 0.f;
#pragma unroll
    for (int j = 0; j < J; j++)
      if (lane + 32 * j == bi) { pw = val[j]; key[j] = -INFINITY; }
    pw = __shfl(pw, bi & 31, 32);
    tot += pw;
    if (lane == k) { cv = pw; ci = bi; }
  }
}
