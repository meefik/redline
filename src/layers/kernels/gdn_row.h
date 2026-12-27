// The per-token arithmetic of the gated delta rule, shared by decode.hip (one token, state in memory) and gdn_spec.hip (M tokens, state in registers): the verify step
// must reproduce M sequential decode steps bit for bit, and the compiler fuses a * b + c differently depending on the surrounding code (a non-inlined copy costs 0.5 ms
// per decode step in scratch traffic), so the functions are inlined with contraction switched off inside them: every multiply and add is its own rounding, whatever the caller.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "lane.h"
#include "model.h"   // the model's own: the shared kernels are built per model, so its head counts are constants here

#define GDN_HV MODEL_GDN_V_HEADS
#define GDN_RATIO (MODEL_GDN_V_HEADS / MODEL_GDN_QK_HEADS)   // v heads per q / k head

__device__ __forceinline__ float d_f32(uint16_t b) { return __builtin_bit_cast(float, (unsigned)b << 16); }
__device__ __forceinline__ uint16_t d_bf16(float x) {   // round to nearest even
  unsigned u = __builtin_bit_cast(unsigned, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float d_trunc(float x) { return __builtin_bit_cast(float, __builtin_bit_cast(unsigned, x) & 0xffff0000u); }

// Causal conv (kernel 4) + SiLU for one channel and one token, shared by decode.hip's conv_update and the qkvz GEMV's epilogue
// (models/qwen3_8-27b/kernels/tqf.hip): st [3] (oldest first) becomes [tap1, tap2, xv], w [4]. Each bf16 x bf16 product is rounded to bf16 TOWARD ZERO (Triton's
// conversion), the four products are summed in fp32 in tap order, SiLU in fp32, the result rounded to bf16 (RNE). conv_out is that output from the window
// s0, s1, s2 without moving it (Qwen4's gdn_decode, whose workgroups share windows).
__device__ __forceinline__ uint16_t conv_out(uint16_t s0, uint16_t s1, uint16_t s2, uint16_t xv, const uint16_t* w) {
  float acc = 0.f;
  acc += d_trunc(d_f32(s0) * d_f32(w[0]));
  acc += d_trunc(d_f32(s1) * d_f32(w[1]));
  acc += d_trunc(d_f32(s2) * d_f32(w[2]));
  acc += d_trunc(d_f32(xv) * d_f32(w[3]));
  acc = acc / (1.f + __expf(-acc));
  return d_bf16(acc);
}
__device__ __forceinline__ uint16_t conv_row(uint16_t xv, const uint16_t* w, uint16_t* st) {
  const uint16_t s0 = st[0], s1 = st[1], s2 = st[2];
  const uint16_t o = conv_out(s0, s1, s2, xv, w);
  st[0] = s1; st[1] = s2; st[2] = xv;
  return o;
}

// q = l2norm(q) * 128^-0.5, k = l2norm(k) of q/k head qh from the conv row [q 2048 | k 2048 | v 6144]; lane l holds indices l, l + 32, l + 64, l + 96.
// gdn_qk_norm is that on q and k already in the lanes.
__device__ __forceinline__ void gdn_qk_norm(float* q, float* k) {
#pragma clang fp contract(off)
  float sq = 0.f, sk = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sq += q[j] * q[j];
    sk += k[j] * k[j];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) { sq += lane_xor(sq, o); sk += lane_xor(sk, o); }
  const float rq = (1.f / sqrtf(sq + 1e-6f)) * 0.08838834764831845f, rk = 1.f / sqrtf(sk + 1e-6f);
#pragma unroll
  for (int j = 0; j < 4; ++j) { q[j] *= rq; k[j] *= rk; }
}
__device__ __forceinline__ void gdn_qk(const uint16_t* conv, int qh, int lane, float* q, float* k) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = d_f32(conv[qh * 128 + lane + 32 * j]);
    k[j] = d_f32(conv[2048 + qh * 128 + lane + 32 * j]);
  }
  gdn_qk_norm(q, k);
}

// g = -exp(A_log) * softplus(a + dt_bias) -> eg = exp(g); beta = sigmoid(b), for v head hv from the ba row [b HV | a HV] (HV value heads).
template <int HV>
__device__ __forceinline__ void gdn_gates(const uint16_t* ba, const uint16_t* a_log, const uint16_t* dt_bias, int hv, float* eg, float* beta) {
#pragma clang fp contract(off)
  const float x = d_f32(ba[HV + hv]) + d_f32(dt_bias[hv]);
  const float sp = x <= 20.f ? __logf(1.f + __expf(x)) : x;
  const float g = -__expf(d_f32(a_log[hv])) * sp;
  *beta = 1.f / (1.f + __expf(-d_f32(ba[hv])));
  *eg = __expf(g);
}

// One state row (v index i, this lane's four k indices): h holds the fp16 state as floats and becomes the new state rounded to fp16; returns the output element o_i
// (fp32, before the bf16 rounding). h = h * eg; v' = (v - h k) * beta; h += v' k^T; o = h q.
__device__ __forceinline__ float gdn_row(float* h, const float* q, const float* k, float eg, float beta, float vi) {
#pragma clang fp contract(off)
  float hk[4], dot = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) { hk[j] = h[j] * eg; dot += hk[j] * k[j]; }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) dot += lane_xor(dot, o);
  const float vv = (vi - dot) * beta;
  float out = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    hk[j] += vv * k[j];
    h[j] = __half2float(__float2half_rn(hk[j]));
    out += hk[j] * q[j];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) out += lane_xor(out, o);
  return out;
}

// Packed gated delta rule for one token (K = V = 128, 16 q / k heads, HV v heads; v head hv uses q / k head hv / RATIO). conv: [q 2048 | k 2048 |
// v HV * 128] bf16, ba: [b HV | a HV] bf16, state [HV][128 v][128 k] fp16 updated in place, o [HV][128] bf16. The arithmetic is gdn_row.h's.
// Block (hv, 16-row slice of v): 4 waves x 4 rows; lane l holds k indices l, l + 32, l + 64, l + 96.
struct GDArgs {
  const uint16_t* conv; const uint16_t* ba; const uint16_t* a_log; const uint16_t* dt_bias; uint16_t* state; uint16_t* o;
};
// the body is a macro, not a template: the compiler schedules a templated body differently (loads reordered, 705 instructions for 707) and Qwen3.8's
// decode step must keep its code
#define GDN_DECODE_BODY(HV, RATIO)                                                                                               \
  const int hv = blockIdx.x, slice = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;                                 \
  float q[4], k[4], eg, beta;                                                                                                     \
  gdn_qk(a.conv, hv / RATIO, lane, q, k);                                                                                          \
  gdn_gates<HV>(a.ba, a.a_log, a.dt_bias, hv, &eg, &beta);                                                                         \
  for (int r = 0; r < 4; ++r) {                                                                                                   \
    const int i = slice * 16 + wave * 4 + r;                                                                                      \
    __half* st = reinterpret_cast<__half*>(a.state) + ((long)hv * 128 + i) * 128;                                                 \
    float h[4];                                                                                                                   \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) h[j] = __half2float(st[lane + 32 * j]);                                         \
    const float out = gdn_row(h, q, k, eg, beta, d_f32(a.conv[4096 + hv * 128 + i]));                                             \
    _Pragma("unroll") for (int j = 0; j < 4; ++j) st[lane + 32 * j] = __float2half_rn(h[j]);                                      \
    if (lane == 0) a.o[hv * 128 + i] = d_bf16(out);                                                                               \
  }
