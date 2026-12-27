// The routed experts' trellis ("tq") projections of Qwen4-35B-A3B, one GEMV per (token, expert) slot: grid z is the slot, so a decode
// step, a verify step and a prefill chunk are the same launch. Each kernel is the Qwen3.8 M = 1 GEMV body (layers/kernels/tq_gemv.h:
// the workgroup rotates the unrotated bf16 input by 128-point Hadamard blocks, quantises it to int8 per K-slice and multiplies the
// decoded trellis weights on the int8 dot units) with the slot's pointers resolved from the router's choice:
//   exp_1: gate_up  y [N = 1024] = W_gate_up[e] x      x = the token's row (slot / xdiv)
//   exp_2: down     y [N = 2048] = W_down[e] (silu(gate) * up)   x = the slot's gate_up output [gate | up] (SiluAndMul on load)
// More than one token's slots (a verify step) take expv_<mode> (layers/kernels/texp.h, included below, shared with Inkling): the same rows, each expert's weights decoded once for up to 16 of its slots on the WMMA unit.
// Prefill takes the other route (also texp.h's): the slots are sorted by expert (esort), each slot's input is rotated and quantised once (eq_<mode>), and expg
// multiplies groups of up to 64 rows of one expert on the int8 WMMA unit, decoding each weight once a group where the per-slot GEMV decodes it once a slot.
// Weights are the experts' tensors stacked: words int32 [E][N / 256][K][8 * bits] and scale fp32 [E][N], no signs. A layer's experts are 4, 5 or 6 bits (every kernel
// below is instantiated at all three, as <name>_4, <name>_5 and <name>_6: the engine picks by the layer's tensors); a decode step, a verify row and a prefill row of one layer stay the same bits.
#include "tq_gemv.h"
#include "lin_small.h"
#include "moe.h"

struct ExpArgs {
  const __hip_bfloat16* x;
  const int* idx;                   // [slots] expert of each slot
  const uint32_t* words;
  const float* scale;
  float* acc;                       // split-K partials, slot s at s * accstride
  unsigned* cnt;                    // split-K tickets (zero on entry, left zero), slot s at s * cntstride
  __hip_bfloat16* y;                // slot s at s * ldy
  long ldx, ldy, wstride, sstride, accstride, cntstride;
  int xdiv, K, cols_per_block;
  uint32_t ca, cb;
};

template <int KB, class P>
__device__ __forceinline__ void exp_body(const ExpArgs& a, int s, int e) {
  P r{};
  static_cast<TqRx&>(r) = TqRx{a.x + (long)(s / a.xdiv) * a.ldx, nullptr, a.words + (long)e * a.wstride, a.acc + (long)s * a.accstride,
                               a.cnt + (long)s * a.cntstride, a.scale + (long)e * a.sstride, a.y + (long)s * a.ldy, a.K, a.cols_per_block,
                               a.ca, a.cb};
  tq_gemv_rx_body<KB>(r);
}

#define EXP_K(M, B) extern "C" __global__ __launch_bounds__(256) void exp_##M##_##B(const ExpArgs a) { exp_body<B, TqRxIn<M>>(a, blockIdx.z, a.idx[blockIdx.z]); }
EXP_K(1, 4) EXP_K(2, 4) EXP_K(1, 5) EXP_K(2, 5) EXP_K(1, 6) EXP_K(2, 6)

// A decode step's MoE in two launches after the projection of its input (router, shared gate and up), where it took five: a launch and its gap cost more
// than the routing's or the combine's work.
// exp_1r: the token's routing (route's) and its 8 experts' gate_up. Every workgroup routes the token itself, wave 0 (route_pick: a few hundred
// cycles, the 256 logits from L2) and takes its slot's expert; workgroup 0 writes the routing for the down launch, the z = 0 workgroups make the shared
// expert's activation. Each output is the separate kernels' bits.
struct ExpRArgs {
  ExpArgs e;
  RouteArgs r;
};
template <int KB>
__device__ __forceinline__ void exp_1r_body(const ExpRArgs& a) {
  __shared__ int se;
  const int tid = threadIdx.x, s = blockIdx.z;
  if (s == 0) route_act(a.r, 0, (blockIdx.y * gridDim.x + blockIdx.x) * 256 + tid, gridDim.x * gridDim.y * 256);
  if (tid < 32) {
    int ci;
    float cw;
    route_pick(a.r, 0, tid, ci, cw);
    if (tid == s) se = ci;
    if (!(blockIdx.x | blockIdx.y | s) && tid < TOPK) {
      a.r.idx[tid] = ci;
      a.r.w[tid] = f2bf(cw);
    }
  }
  __syncthreads();
  exp_body<KB, TqRxIn<1>>(a.e, s, se);
}
extern "C" __global__ __launch_bounds__(256) void exp_1r_4(const ExpRArgs a) { exp_1r_body<4>(a); }
extern "C" __global__ __launch_bounds__(256) void exp_1r_5(const ExpRArgs a) { exp_1r_body<5>(a); }
extern "C" __global__ __launch_bounds__(256) void exp_1r_6(const ExpRArgs a) { exp_1r_body<6>(a); }

// exp_2c: the 8 experts' down, the shared expert's down and the block's combine (CombineArgs, one token). Grid z 0-7 are the slots; the workgroups
// past them make the shared expert's down, lin_small's chain (lin_small.h), two 16-column tiles a workgroup with 4 waves on each tile's K chunks, 16 tiles
// (the 256 features of row block x) over the row block's workgroups past the slots. A slot's workgroup stores only its K-slice's partials (ExpPart); the
// last of a row block's workgroups to finish (a ticket in cnt [N / 256], zero on entry and left zero) makes the combine of its 256 features, forming
// each slot's rows of them in registers as splitk_finish and the body's output would (from zero, in slice order, then the row's bf16 of its scale), so
// y is never written. One ticket where the split-K's and the combine's were two in a row: 14.4 -> 13.7 us a launch (R9700, 300 W); with y written and
// read back by the last workgroup it was 18.2 us.
struct ExpCArgs {
  ExpArgs e;
  CombineArgs mix;
  unsigned* cnt;
  const uint16_t* sx;   // the shared expert's activation [K]
  const void* sw;       // its down [N][K]: bf16, or int8 codes with ss [N][K / 128]
  const float* ss;
  int sk;
};
struct ExpPart : TqRxIn<2> {
  static constexpr bool PART = true;
};
template <bool Q8>
__device__ __forceinline__ void shared_dn(const ExpCArgs& a, float* pk) {
  const int tid = threadIdx.x, half = tid >> 7, nch = (a.sk + KC - 1) / KC;
  const int f0 = blockIdx.x * 256 + 32 * ((blockIdx.z - TOPK) * gridDim.y + blockIdx.y);   // the workgroup's 32 features
  const LinGroup G = {a.sw, nullptr, a.sk, 0, a.mix.H, 0, 1, a.ss};
  lin_small_chunks<Q8>(G, a.sx, a.sk, f0 + 16 * half, (tid >> 5) & 3, 4, pk + half * nch * 256);
  __syncthreads();
  if (tid < 32) const_cast<uint16_t*>(a.mix.s)[f0 + tid] = f2bf(lin_small_total(pk + (tid >> 4) * nch * 256, nch, 0, tid & 15));   // row 0: the one token; s is the combine's input
}
template <int KB>
__device__ __forceinline__ void exp_2c_body(const ExpCArgs& a) {
  extern __shared__ __attribute__((aligned(16))) float lds[];
  __shared__ bool last;
  if (blockIdx.z < TOPK) exp_body<KB, ExpPart>(a.e, blockIdx.z, a.e.idx[blockIdx.z]);
  else if (a.ss) shared_dn<true>(a, lds);
  else shared_dn<false>(a, lds);
  __threadfence();   // the slots' workgroups wrote their partials, the shared workgroups their features of s
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(a.cnt + blockIdx.x, 1u) == gridDim.y * gridDim.z - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  if (threadIdx.x == 0) a.cnt[blockIdx.x] = 0;
  if (threadIdx.x >= 128) return;
  const ExpArgs& e = a.e;
  const long c = blockIdx.x * 256 + 2 * threadIdx.x, sst = (long)gridDim.x * 256;   // the thread's two features
  const int ns = gridDim.y;
  cin<1> in;
  combine_load_ws(a.mix, 0, c, in);
  float t[TOPK][2], sc[TOPK][2];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const float2 v = *reinterpret_cast<const float2*>(e.scale + e.idx[k] * e.sstride + c);
    sc[k][0] = v.x;
    sc[k][1] = v.y;
    t[k][0] = t[k][1] = 0.f;
  }
  for (int j = 0; j < ns; ++j)
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float v = __hip_atomic_load(e.acc + k * e.accstride + j * sst + c + h, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        t[k][h] = ns == 1 ? v : t[k][h] + v;   // one slice: the body's own value (0 + -0 would be +0)
      }
#pragma unroll
  for (int k = 0; k < TOPK; ++k)
    in.y[k].w[0] = f2bf(t[k][0] * sc[k][0]) | (uint32_t)f2bf(t[k][1] * sc[k][1]) << 16;
  combine_in(a.mix, 0, c, in);
}
extern "C" __global__ __launch_bounds__(256) void exp_2c_4(const ExpCArgs a) { exp_2c_body<4>(a); }
extern "C" __global__ __launch_bounds__(256) void exp_2c_5(const ExpCArgs a) { exp_2c_body<5>(a); }
extern "C" __global__ __launch_bounds__(256) void exp_2c_6(const ExpCArgs a) { exp_2c_body<6>(a); }

// expv_<mode>: a verify step's slots grouped by expert. Its tokens pick about 40 distinct experts of their 128 slots a layer, and the per-slot GEMV above
// reads and decodes a shared expert's weights once a slot. Here a workgroup takes up to 16 slots of one expert (grid z: a slot; the first slot of each run of 16
// of an expert, in slot order, leads and the others exit), decodes each weight once into an LDS tile and multiplies it with the 16 slots' inputs on the int8
// WMMA unit (expg's main loop). Each slot's input is rotated and quantised over the decode's K-slice with its own scale (the GEMV's prologue), int32 sums
// are exact in any order, and the split-K partials are summed in slice order: every slot's row is the per-slot GEMV's, bit for bit (so a verify row stays a
// decode step). The register GEMV with two slots a workgroup decoded each weight once a pair: 5.85 ms of a 16-row verify against ~3.9 ms of distinct bytes.
#define TEXP_NE 256
__device__ __forceinline__ float texp_act(float g, float u) { return g / (1.f + __expf(-g)) * u; }
#include "texp.h"
#define EXPV_K(M, B) extern "C" __global__ __launch_bounds__(256) void expv_##M##_##B(const ExpVArgs a) { expv_body<B, M>(a); }
EXPV_K(1, 4) EXPV_K(2, 4) EXPV_K(1, 5) EXPV_K(2, 5) EXPV_K(1, 6) EXPV_K(2, 6)
EQ_K(1) EQ_K(2)
extern "C" __global__ __launch_bounds__(256) void expg_4(const ExpGArgs a) { expg_body<4>(a); }
extern "C" __global__ __launch_bounds__(256) void expg_5(const ExpGArgs a) { expg_body<5>(a); }
extern "C" __global__ __launch_bounds__(256) void expg_6(const ExpGArgs a) { expg_body<6>(a); }
