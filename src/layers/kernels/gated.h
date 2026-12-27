// The elementwise gates of the attention and GDN blocks, with one rounding rule for every model: the tensors between the ops are bf16 (each op's result is rounded), the math
// inside an op is f32, as a bf16 module computes it; the exponential is the accurate expf. A model whose reference fused the chain into one kernel (one rounding at the end) is
// held to this rule too: its quantised weights are the model's numerics already, and one rule is what lets the kernels be shared.
#pragma once
#include "common.h"

// the gated RMSNorm of one element, x * r (r = rsqrt(mean(x^2) + eps)) times the weight w, times act(z) (silu or sigmoid): bf16(bf16(w * bf16(x * r)) * act(z))
template <bool SILU>
__device__ __forceinline__ float gated_rms(float x, float r, float w, float z) {
  const float t = rbf(w * rbf(x * r));
  const float s = 1.0f / (1.0f + expf(-z));
  return rbf(t * (SILU ? z * s : s));
}

// the attention's output gate: bf16(x * bf16(sigmoid(g)))
__device__ __forceinline__ float gate_sigmoid(float x, float g) { return rbf(x * rbf(1.0f / (1.0f + expf(-g)))); }
