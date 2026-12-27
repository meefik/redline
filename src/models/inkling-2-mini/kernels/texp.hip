// Inkling's routed experts on trellis ("tq") weights, w13 [E][2304][2304] and w2 [E][2304][1152] (rows of w13: the 1,152 gate rows, then the 1,152 up rows), at
// 4 bits (layers 0-19), 6 (20-23), or 3 or 5 where the width search chose it (scripts/widths.py: 3 to 6 bits a layer, to fit the 1M-token KV pool). The bodies are layers/kernels/texp.h's, shared with Qwen4's experts (decode, int8 input and fold), instantiated here with Inkling's
// activation tanh(g / 4) 4 sigmoid(g) tanh(u / 25) 25 of the bf16 gate and up (Qwen4 has SiluAndMul), 128 experts and the bits a template. Weights are the
// experts' tensors stacked: words int32 [E][N / 256][K][8 bits], scale fp32 [E][N], no signs.
//   expv_<mode>_<bits>: a decode or verify step (up to 16 tokens, 128 slots): slots grouped by expert, up to 16 of one expert a workgroup, a K-slice of 128 columns a workgroup
//     (so that its int8 scale is the prefill's block scale: the same bits as expg's), split-K partials summed in slice order.
//   esort, eq_<mode>, expg_<bits>: a prefill chunk: the slots sorted by expert, every input rotated and quantised once, groups of up to 64 rows of one expert.
// Mode 1 is the gate_up (x the token's row), mode 2 the down (x the slot's [gate | up] row, the activation on load). Outputs are bf16, as the reference rounds each
// projection; xcomb sums the 8 routed outputs in f32 in slot order, each scaled by its routing weight, and rounds once.
#include "tq_gemv.h"

#pragma clang fp contract(off)

#define NE 128
#define TOPK 8

// the activation of one expert's bf16 gate g and up u, in f32 (rounded to bf16 by the caller)
__device__ __forceinline__ float inkling_act(float g, float u) { return tanhf(g / 4.0f) * 4.0f * (1.0f / (1.0f + expf(-g))) * (tanhf(u / 25.0f) * 25.0f); }

#define TEXP_NE NE
__device__ __forceinline__ float texp_act(float g, float u) { return inkling_act(g, u); }
#include "texp.h"
#define EXPV_K(M, B) extern "C" __global__ __launch_bounds__(256) void expv_##M##_##B(const ExpVArgs a) { expv_body<B, M>(a); }
EXPV_K(1, 3) EXPV_K(2, 3) EXPV_K(1, 4) EXPV_K(2, 4) EXPV_K(1, 5) EXPV_K(2, 5) EXPV_K(1, 6) EXPV_K(2, 6)
EQ_K(1) EQ_K(2)
extern "C" __global__ __launch_bounds__(256) void expg_3(const ExpGArgs a) { expg_body<3>(a); }
extern "C" __global__ __launch_bounds__(256) void expg_4(const ExpGArgs a) { expg_body<4>(a); }
extern "C" __global__ __launch_bounds__(256) void expg_5(const ExpGArgs a) { expg_body<5>(a); }
extern "C" __global__ __launch_bounds__(256) void expg_6(const ExpGArgs a) { expg_body<6>(a); }

// the block's output: row m = sum over its 8 slots k of y[row of slot m * 8 + k] * rw[m][k], in slot order in f32, rounded to bf16 once (pos: NULL, or the row of each slot)
struct XCombArgs {
  const uint16_t* y;   // [rows][H] bf16
  const float* rw;     // [M][TOPK]
  const int* pos;
  uint16_t* out;       // [M][H]
  int M, H;
};

extern "C" __global__ __launch_bounds__(256) void xcomb(const XCombArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= (long)a.M * a.H) return;
  const long m = i / a.H, n = i % a.H;
  float sum = 0.f;
  for (int k = 0; k < TOPK; k++) sum += bf2f(a.y[(long)(a.pos ? a.pos[m * TOPK + k] : m * TOPK + k) * a.H + n]) * a.rw[m * TOPK + k];
  a.out[i] = f2bf(sum);
}
