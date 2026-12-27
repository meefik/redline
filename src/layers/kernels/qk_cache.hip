// Fused split + QK-RMSNorm + partial RoPE + gate copy + fp8 query quantisation + fp8 KV-cache write for gfx1201, one
// block per (token, q or k head). Defined by the model's attention, with the bf16 reference's rounding points:
//   * inv_rms = rsqrt(sum(x^2) / head_dim + eps) in fp32; x_norm = bf16((x * inv_rms) * (w + norm_beta)).
//   * rotary pairs (x1 at i, x2 at i + half) of the normed values: o1 = bf16(x1 c - x2 s), o2 = bf16(x2 c + x1 s),
//     each product rounded in fp32 (no contraction).
//   * the fp8 conversion is float8_e4m3fn as torch's .to() defines it (round to nearest even; overflow and inf
//     saturate to +-448, NaN stays NaN), written in integer arithmetic.
// The sum of squares is ours: thread t of head_dim / 2 holds elements 2t, 2t + 1 (their squares are exact in fp32 for
// bf16 inputs), a wave32 butterfly (xor 16, 8, 4, 2, 1) reduces it, and the waves' partials add in index order.
// Held against a double-precision reference by layers/test/qk_cache_check.c; head_dim 64, 128 and 256 only.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "lane.h"

#pragma clang fp contract(off)

struct QKArgs {
  const uint16_t* q_gate; const uint16_t* k; const uint16_t* v;   // bf16 activations, unit column stride
  uint8_t* q_out; uint16_t* gate_out;                 // fp8 query (T, nq hd); bf16 gate (T, nq hd)
  const uint16_t* q_w; const uint16_t* k_w;           // bf16 RMSNorm weights (head_dim)
  const uint16_t* cs;                                 // bf16 cos / sin cache (max_pos, rotary_dim): cos | sin halves
  const int* pos; const int* slot;                    // positions (T,); slot mapping (T,)
  const int* bt;                                      // block table (nullptr: a slot is a physical slot): a slot is then logical, block slot / block_size lives in physical block bt[...]
  uint8_t* kc; uint8_t* vc;                           // fp8 caches (byte offsets = element offsets)
  const float* q_scale; const float* k_scale; const float* v_scale;
  long q_gate_st, k_st, v_st, q_out_st, gate_out_st, cache_st, pos_st, block_st, page_st, head_st;
  int block_size, block_shift, nq, nkv, head_dim, rotary_dim, half, has_cache;
  float eps, norm_beta;
};

__device__ __forceinline__ float qk_bf(uint16_t u) { return __builtin_bit_cast(float, (unsigned)u << 16); }
__device__ __forceinline__ float qk_rbf(float x) {   // round to bf16 (nearest even), back to fp32
  unsigned u = __builtin_bit_cast(unsigned, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return __builtin_bit_cast(float, 0x7fff0000u);   // every NaN becomes bf16 0x7fff
  u += 0x7fffu + ((u >> 16) & 1u);
  return __builtin_bit_cast(float, u & 0xffff0000u);
}
// fp32 -> float8_e4m3fn as torch's .to() computes it: round to nearest even, overflow
// (|x| > 464, where the hardware rounds to its NaN code) and inf saturate to +-448, NaN stays NaN with its sign. The
// hardware conversion agrees on every other input; checked against torch on all 2^32 fp32 bit patterns.
__device__ __forceinline__ uint8_t qk_fp8(float f) {
  const unsigned b = __builtin_bit_cast(unsigned, f), m = b & 0x7fffffffu, sign = (b >> 24) & 0x80u;
  unsigned r = (unsigned)__builtin_amdgcn_cvt_pk_fp8_f32(f, 0.f, 0, false) & 0xffu;
  if (m > 0x43e80000u) r = (m > 0x7f800000u ? 0x7fu : 0x7eu) | sign;
  return (uint8_t)r;
}
__device__ __forceinline__ float qk_clamp(float x) { return fminf(fmaxf(x, -448.0f), 448.0f); }

__device__ __forceinline__ float qk_norm(float x, float inv, const uint16_t* w, int i, float nb) {
  return qk_rbf(x * inv * (qk_bf(w[i]) + nb));
}

// Thread t of head_dim / 2 owns the element pair (2t, 2t + 1) (the layout of the reduction): a pair is entirely a
// pass-through pair (>= rotary_dim; rotary_dim is even), a first-half rotary pair (< half: it also computes its
// partners at + half), or a second-half rotary pair (its partners do the work).
__device__ __forceinline__ void qk_rope_cache_body(const QKArgs& a) {
  const long token = blockIdx.x;
  const int head = blockIdx.y, tid = threadIdx.x, nt = blockDim.x, hd = a.head_dim;
  const bool is_k = head >= a.nq;
  const int lh = is_k ? head - a.nq : head;
  const uint16_t* in_base_p = is_k ? a.k : a.q_gate;
  const long in_off = is_k ? token * a.k_st + (long)lh * hd : token * a.q_gate_st + (long)lh * 2 * hd;
  const uint16_t* w = is_k ? a.k_w : a.q_w;
  const long slot = a.has_cache ? a.slot[token] : -1;
  const bool write = is_k && slot >= 0 && a.has_cache;
  long tgt = 0;
  if (write) {
    const long lblk = a.block_shift >= 0 ? slot >> a.block_shift : slot / a.block_size;
    const long in_blk = slot - lblk * a.block_size;
    const long blk = a.bt ? (long)a.bt[lblk] : lblk;
    tgt = blk * a.block_st + in_blk * a.page_st + (long)lh * a.head_st;
  }
  uint8_t* q_base = a.q_out + token * a.q_out_st + (long)lh * hd;
  const float q_rs = 1.0f / *a.q_scale;
  const float ks = *a.k_scale;
  const int e0 = 2 * tid, e1 = e0 + 1, half = a.half;

  // sum of squares
  __shared__ float ws[4];
  const float x0 = qk_bf(in_base_p[in_off + e0]), x1 = qk_bf(in_base_p[in_off + e1]);
  float s = x0 * x0 + x1 * x1;
  s += lane_xor(s, 16);
  s += lane_xor(s, 8);
  s += lane_xor(s, 4);
  s += lane_xor(s, 2);
  s += lane_xor(s, 1);
  const int nw = nt >> 5;
  if ((tid & 31) == 0) ws[tid >> 5] = s;
  __syncthreads();
  float tot = ws[0];
  for (int i = 1; i < nw; ++i) tot += ws[i];
  const float inv_rms = rsqrtf(tot / (float)hd + a.eps);

  if (e0 >= a.rotary_dim) {   // pass-through pair
    const float n0 = qk_norm(x0, inv_rms, w, e0, a.norm_beta), n1 = qk_norm(x1, inv_rms, w, e1, a.norm_beta);
    if (is_k) {
      if (write) { a.kc[tgt + e0] = qk_fp8(n0 / ks); a.kc[tgt + e1] = qk_fp8(n1 / ks); }
    } else {
      const unsigned p = (unsigned)qk_fp8(qk_clamp(n0 * q_rs)) | ((unsigned)qk_fp8(qk_clamp(n1 * q_rs)) << 8);
      *reinterpret_cast<uint16_t*>(q_base + e0) = (uint16_t)p;
    }
  } else if (e0 < half) {   // rotary pair with its partners at + half
    const float xa[2] = {qk_norm(x0, inv_rms, w, e0, a.norm_beta), qk_norm(x1, inv_rms, w, e1, a.norm_beta)};
    float xb[2], o1[2], o2[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = e0 + j;
      xb[j] = qk_norm(qk_bf(in_base_p[in_off + half + r]), inv_rms, w, half + r, a.norm_beta);
      const long pos = a.pos[token * a.pos_st];
      const float c = qk_bf(a.cs[pos * a.cache_st + r]), sn = qk_bf(a.cs[pos * a.cache_st + half + r]);
      o1[j] = qk_rbf(xa[j] * c - xb[j] * sn);
      o2[j] = qk_rbf(xb[j] * c + xa[j] * sn);
    }
    if (is_k) {
      if (write) {
        a.kc[tgt + e0] = qk_fp8(o1[0] / ks); a.kc[tgt + e1] = qk_fp8(o1[1] / ks);
        a.kc[tgt + half + e0] = qk_fp8(o2[0] / ks); a.kc[tgt + half + e1] = qk_fp8(o2[1] / ks);
      }
    } else {
      const unsigned p1 = (unsigned)qk_fp8(qk_clamp(o1[0] * q_rs)) | ((unsigned)qk_fp8(qk_clamp(o1[1] * q_rs)) << 8);
      const unsigned p2 = (unsigned)qk_fp8(qk_clamp(o2[0] * q_rs)) | ((unsigned)qk_fp8(qk_clamp(o2[1] * q_rs)) << 8);
      *reinterpret_cast<uint16_t*>(q_base + e0) = (uint16_t)p1;
      if ((half & 1) == 0) {
        *reinterpret_cast<uint16_t*>(q_base + half + e0) = (uint16_t)p2;
      } else {
        q_base[half + e0] = (uint8_t)p2; q_base[half + e1] = (uint8_t)(p2 >> 8);
      }
    }
  }
  if (is_k) {
    if (write) {
      const float vs = *a.v_scale;
      const long vo = token * a.v_st + (long)lh * hd;
      a.vc[tgt + e0] = qk_fp8(qk_bf(a.v[vo + e0]) / vs);
      a.vc[tgt + e1] = qk_fp8(qk_bf(a.v[vo + e1]) / vs);
    }
  } else {
    const uint16_t* g = a.q_gate + token * a.q_gate_st + (long)lh * 2 * hd + hd;
    uint16_t* go = a.gate_out + token * a.gate_out_st + (long)lh * hd;
    if ((((uintptr_t)(g + e0) | (uintptr_t)(go + e0)) & 3) == 0) {
      *reinterpret_cast<unsigned*>(go + e0) = *reinterpret_cast<const unsigned*>(g + e0);
    } else {
      go[e0] = g[e0]; go[e1] = g[e1];
    }
  }
}

extern "C" __global__ void qk_rope_cache(const QKArgs a) { qk_rope_cache_body(a); }
