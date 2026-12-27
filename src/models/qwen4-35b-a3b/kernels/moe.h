// Qwen4's routing and combine arithmetic (moe.hip, the header comment there), shared with the one-token expert kernels (exp.hip: exp_4_1r routes
// the token in its gate_up launch, exp_4_2c makes the combine in its down launch), so a decode step's routing and block output are those kernels' bits.
#pragma once
#include "common.h"
#include "topk.h"

#define NE 256
#define TOPK 8

struct RouteArgs {
  const uint16_t *logits;   // [M][NE]
  int *idx;                 // [M][TOPK], the largest probability first (equal ones: the lower expert)
  uint16_t *w;              // [M][TOPK]
  int M;
  const uint16_t *g, *u;    // the shared expert's gate and up [M][n] (row strides ldg, ldu)
  uint16_t *y;              // [M][n] (ldy)
  long ldg, ldu, ldy;
  int n;
};

// route: a block of NE threads a token (decode, verify: up to 16 tokens).
// A token's routing in one wave: lane l holds experts l + 32 j. The max and the top-k picks are order-free (ties to the lower expert, a total order); the
// softmax sum keeps the module's block tree's pairing (e with e + 128, + 64, + 32 in the lane, then + 16 .. + 1 across lanes), so every output is that tree's bits.
// route_w (more than 16 tokens, prefill): a wave a token, each forming its own activations, 8 tokens a block (a block tree a token: 83 -> 17.6 us at
// M = 2,048). route (16 or fewer): a block a token, its 8 waves sharing the 512 activations and wave 0 routing: the block tree's 80 barriers took 7.3 us
// a decode call, and one wave forming the activations alone 10.4.
__device__ __forceinline__ void route_act(const RouteArgs &a, int m, int t, int nt) {
  for (int c = t; c < a.n; c += nt) {
    const float g = bf2f(a.g[(long)m * a.ldg + c]);
    a.y[(long)m * a.ldy + c] = f2bf(rbf(g / (1.0f + expf(-g))) * bf2f(a.u[(long)m * a.ldu + c]));
  }
}

// lane k < TOPK gets the k-th pick: its expert ci and weight (before the bf16 round)
__device__ __forceinline__ void route_pick(const RouteArgs &a, int m, int lane, int &ci, float &cw) {
  float l[8], p[8];
#pragma unroll
  for (int j = 0; j < 8; j++) l[j] = bf2f(a.logits[(long)m * NE + lane + 32 * j]);
  float mx = l[0];
#pragma unroll
  for (int j = 1; j < 8; j++) mx = fmaxf(mx, l[j]);
  mx = wmax(mx);
  float ex[8];
#pragma unroll
  for (int j = 0; j < 8; j++) ex[j] = expf(l[j] - mx);
  float s4[4], s2[2];
#pragma unroll
  for (int j = 0; j < 4; j++) s4[j] = ex[j] + ex[j + 4];   // e + 128
  s2[0] = s4[0] + s4[2];                                     // e + 64
  s2[1] = s4[1] + s4[3];
  float sum = s2[0] + s2[1];                                 // e + 32
  for (int o = 16; o; o >>= 1) sum += __shfl_down(sum, o, 32);   // e + 16 .. e + 1: lane 0 ends with the block tree's sum
  sum = __shfl(sum, 0, 32);
#pragma unroll
  for (int j = 0; j < 8; j++) p[j] = ex[j] / sum;
  float key[8];
#pragma unroll
  for (int j = 0; j < 8; j++) key[j] = p[j];
  float cp, tot;
  topk_wave<8, TOPK>(key, p, lane, ci, cp, tot);   // the chosen probabilities summed in pick order, as the block summed chosen[0 .. TOPK)
  cw = cp / tot;
}

__device__ __forceinline__ void route_wave(const RouteArgs &a, int m, int lane) {
  int ci;
  float cw;
  route_pick(a, m, lane, ci, cw);
  if (lane < TOPK) {
    a.idx[(long)m * TOPK + lane] = ci;
    a.w[(long)m * TOPK + lane] = f2bf(cw);
  }
}


struct CombineArgs {
  const uint16_t *y, *w;   // y [M * TOPK][H] (slot = token * TOPK + k), w [M][TOPK]
  uint16_t *out;           // [M][H]
  int M, H;
  const int *pos;          // NULL: y rows in slot order; else the row of each slot (the expert-sorted prefill path)
  const uint16_t *s, *gate;   // the shared expert's output [M][H] and its gate logit [M]
  uint16_t *st;               // NULL, or the stream [M][4 * H] to update with out (hc_post's rounding)
  const uint16_t *inj;        // [M][4] with st
  const uint16_t *nw;         // with n: the next hyper-connection pre's norm weight [4 * H]
  uint16_t *n;                // NULL, or [M][4 * H]: that pre's norm of the updated stream (combine_rms)
  float eps;
};

template <int W> struct cvec { uint32_t w[W]; } __attribute__((aligned(4 * W)));
__device__ __forceinline__ float half16(uint32_t v, int hi) { return __uint_as_float(hi ? v & 0xffff0000u : v << 16); }

// A thread takes 2 W consecutive features: W = 4 (16-byte loads) for a prefill chunk, where a 2-byte load a slot row left the combine at half the
// bandwidth; W = 1 for a few tokens, where a block per 512 features keeps more of the GPU busy. The arithmetic of an element is the same in both.
template <int W> struct cin {
  cvec<W> y[TOPK], s;
  float w[TOPK], g;
};
// everything but the slots' rows y, which exp_2c's last workgroup forms itself
template <int W> __device__ __forceinline__ void combine_load_ws(const CombineArgs &a, long m, long c, cin<W> &in) {
#pragma unroll
  for (int k = 0; k < TOPK; k++) in.w[k] = bf2f(a.w[m * TOPK + k]);
  in.s = *(const cvec<W> *)(a.s + m * a.H + c);
  in.g = rbf(1.0f / (1.0f + expf(-bf2f(a.gate[m]))));
}
template <int W> __device__ __forceinline__ void combine_load(const CombineArgs &a, long m, long c, cin<W> &in) {
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const long row = a.pos ? a.pos[m * TOPK + k] : m * TOPK + k;
    in.y[k] = *(const cvec<W> *)(a.y + row * a.H + c);
  }
  combine_load_ws(a, m, c, in);
}
template <int W> __device__ __forceinline__ cvec<W> combine_out(const cin<W> &in) {
  cvec<W> o;
#pragma unroll
  for (int j = 0; j < W; j++) {
    uint16_t h[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < TOPK; k++) sum += rbf(in.w[k] * half16(in.y[k].w[j], e));
      h[e] = f2bf(rbf(sum) + rbf(in.g * half16(in.s.w[j], e)));
    }
    o.w[j] = h[0] | (uint32_t)h[1] << 16;
  }
  return o;
}
// token m's features c .. c + 2W - 1
template <int W> __device__ __forceinline__ void combine_in(const CombineArgs &a, long m, long c, const cin<W> &in) {
  typedef cvec<W> V;
  V stq[4];
  float ij[4];
  if (a.st)   // the stream words too, before the store to out (which the compiler cannot tell apart from them)
#pragma unroll
    for (int s = 0; s < 4; s++) {
      stq[s] = *(const V *)(a.st + (m * 4 + s) * a.H + c);
      ij[s] = bf2f(a.inj[m * 4 + s]);
    }
  const V o = combine_out(in);
  *(V *)(a.out + m * a.H + c) = o;
  if (a.st)
#pragma unroll
    for (int s = 0; s < 4; s++) {
      V r;
#pragma unroll
      for (int j = 0; j < W; j++) {
        const uint16_t lo = f2bf(half16(stq[s].w[j], 0) + rbf(half16(o.w[j], 0) * ij[s])), hi = f2bf(half16(stq[s].w[j], 1) + rbf(half16(o.w[j], 1) * ij[s]));
        r.w[j] = lo | (uint32_t)hi << 16;
      }
      *(V *)(a.st + (m * 4 + s) * a.H + c) = r;
    }
}
template <int W> __device__ __forceinline__ void combine_at(const CombineArgs &a, long m, long c) {
  cin<W> in;
  combine_load(a, m, c, in);
  combine_in(a, m, c, in);
}
