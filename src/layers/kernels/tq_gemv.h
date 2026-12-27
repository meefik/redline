// The trellis ("tq") GEMV and GEMM bodies, as templates over the bits and an input/output policy: the kernels are thin
// instances of them, in layers/kernels/tq_gemv.hip (the plain inputs), a model's own kernels for its fused inputs and outputs
// (Qwen3.8's tqf.hip) and src/models/qwen4-35b-a3b/kernels/exp.hip (the routed experts: a slot per grid z).
#pragma once
// Trellis ("tq") GEMV for decode, M = 1. Format: the trellis code of the packer that builds the models.
//   words  int32 [N/256, K, NW]  (NW = KB*256/32), circular KB-bit stream per (row block, column), MSB-first per word
//   row t of a block: state_t = stream bits [t*KB + KB - L, t*KB + KB) (circular), value = code(state_t)
// y[r] = scale[r] * sum_c x[c] * v(r, c)
//
// Work split: one workgroup = one 256-row block x one K-slice, 8 waves. A wave takes 4 columns at a time: lane group
// g = lane / 8 takes column c + g, lane i = lane % 8 owns rows 32i .. 32i+31 of the block. Those rows' new bits are
// exactly words KB*i .. KB*i + KB-1 of the column's stream (word-aligned), plus the previous word for the first states'
// L-KB overlap bits, so every state is one alignbit with a compile-time shift.
// The 32 (wave, group) partials are reduced across lanes and in LDS; K-slices are combined by splitk_finish.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

#include "common.h"

// Split-K finish shared by the GEMVs (grid: x = row blocks, y = K-slices). Each workgroup stores its 256 row partials with
// plain stores to part[slice][N] and takes one ticket on cnt[rb]; the last slice of a row block sums the slices in slice
// order (deterministic) and calls fin(sum) with the whole workgroup. cnt must be zero on entry and is left zero; part
// holds no state between calls. One counter atomic per workgroup instead of one float atomic per row (measured:
// the per-row atomics cost a loads-only GEMV ~8 us on gate_up; the served rx GEMV gains 1 % at k3, 1-4 % at k4).
// v: this thread's partial (row r = rb * 256 + r_local); active: whether this thread holds a row.
template <typename T, typename F>
__device__ __forceinline__ void splitk_finish(T* __restrict__ part, unsigned* __restrict__ cnt, unsigned& last, int rb,
                                              int r_local, bool active, T v, F&& fin) {
  const size_t sst = (size_t)gridDim.x * 256;
  T* pp = part + (size_t)rb * 256 + r_local;
  if (active) pp[blockIdx.y * sst] = v;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + rb, 1u) == gridDim.y - 1;
  __syncthreads();
  if (last) {
    __threadfence();
    T t = 0;
    if (active)
      for (unsigned s0 = 0; s0 < gridDim.y; s0 += 8) {   // 8 independent loads in flight, summed in slice order
        T v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          v[j] = s0 + j < gridDim.y ? __hip_atomic_load(pp + (s0 + j) * sst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : T(0);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (s0 + j < gridDim.y) t += v[j];
      }
    if (threadIdx.x == 0) cnt[rb] = 0;
    fin(t);
  }
}

// ---- the code and the stream continuation, as every kernel below reads them -------------------------------------
// The 6-bit computed code: value = bytesum((st * A + B) & 0x3F3F3F3F) - 126, A < 2^24 and B from the model's header,
//         KB = 2..6, L = 16; the hash is dotted with the activation byte repeated in all four bytes, so the value times x is one
//         sudot4.

__device__ __forceinline__ void bf4(const __hip_bfloat16* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __hip_bfloat16* e = reinterpret_cast<const __hip_bfloat16*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(e[i]);
}

// SiluAndMul on load: v = silu(gate) * up in fp32, one bf16 rounding; up as 4 bf16 at an 8-byte aligned address (the
// M = 1 kernels) or as 4 values (M = 2..16)
__device__ __forceinline__ void silu_mul4(float (&v)[4], const __hip_bfloat16* up) {
  const uint2 rawu = *reinterpret_cast<const uint2*>(up);
  const __hip_bfloat16* eu = reinterpret_cast<const __hip_bfloat16*>(&rawu);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __bfloat162float(__float2bfloat16(v[i] / (1.f + __expf(-v[i])) * __bfloat162float(eu[i])));
}
__device__ __forceinline__ void silu_mul4(float (&v)[4], const float (&up)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = rbf(v[i] / (1.f + __expf(-v[i])) * up[i]);
}

// ---- unrotated bf16 x: the block-Hadamard rotation and int8 quantisation happen in the workgroup ------------------
// Each workgroup's K-range is whole 128-column blocks: it loads its x slice into LDS, applies the signs d (optional),
// a 128-point FWHT per block (unnormalised; 1/sqrt(128) folds into the dequant factor), takes the slice's amax and
// quantises to int8 in LDS. The int32 sums are converted with that per-workgroup factor and added as floats.
// Replaces the separate rotation kernel (one launch per linear) and quantises per slice instead of per token.
#define RX_MAXC 4352

// The M = 1 kernel's arguments: first in its by-value argument struct, a fused kernel's own fields following (layers/tq.c
// and a model's launchers mirror the whole struct).
struct TqRx {
  const __hip_bfloat16* x; const float* dsg; const uint32_t* words; float* acc; unsigned* cnt; const float* scale;
  __hip_bfloat16* y; int K, cols_per_block; uint32_t ca, cb;
  static constexpr bool PART = false;   // a policy's true: the body stores its slice's partial to acc[slice][N] and the caller sums the slices
};

// The workgroup, as the policy's hooks see it.
struct TqRxCtx {
  int rb, tid, lane, wave, c_begin, c_end, nc;
  int nbq;          // the tq row blocks; the policy's extra row blocks (XB) follow them in the grid
  bool isba;        // this workgroup is one of those
  float* xs;        // the slice's rotated input (LDS)
  unsigned* last;   // the split-K ticket (LDS)
};

// The input and the output of the M = 1 body: a policy is the kernel's argument struct, deriving from TqRx, with
//   LDS              the input rotated through LDS (any x alignment), else in registers (8-byte aligned x, 16-byte signs):
//                    two in-lane stages + five lane-xor stages, as rotq.hip, one barrier
//   XB               extra row blocks after the tq ones: xblocks() of them, which pre() computes
//   OWNB             > 0: pre() formed the input in registers, not read from x: State::blk[j] holds 128-column block wave + 8j
//                    of the row (lane's 4 columns), OWNB of them
//   State            registers the policy keeps between its hooks
//   pre(ps, cx)      before the rotation (whole workgroup); true: this workgroup is done
//   in(ps, cx, cl, v)  forms the input of the lane's 4 columns at local column cl from x's v, in place
//   out(cx, r, yb)   row r of the row block's output (whole workgroup)
// TqRxIn: IN 0 x through LDS; 1 x in registers; 2 x = [gate | up] of length 2K, silu(gate) * up on load (SiluAndMul folded
// into the down projection).
template <int IN>
struct TqRxIn : TqRx {
  static constexpr bool LDS = IN == 0, XB = false;
  static constexpr int OWNB = 0;
  struct State {};
  __device__ __forceinline__ int xblocks() const { return 0; }
  __device__ __forceinline__ bool pre(State&, const TqRxCtx&) const { return false; }
  __device__ __forceinline__ void in(State&, const TqRxCtx& cx, int cl, float (&v)[4]) const {
    if constexpr (IN == 2) silu_mul4(v, x + K + cx.c_begin + cl);
  }
  __device__ __forceinline__ void out(const TqRxCtx& cx, int r, __hip_bfloat16 yb) const { y[(size_t)cx.rb * 256 + r] = yb; }
};

// The multi-row policy (plain input in registers): rows ldx and ldy apart.
struct TqRxM : TqRxIn<1> {
  int ldx, ldy;
  __device__ __forceinline__ const __hip_bfloat16* xrow(int t) const { return x + (size_t)t * ldx; }
  __device__ __forceinline__ void outm(const TqRxCtx& cx, int t, int r, __hip_bfloat16 yb) const { y[(size_t)t * ldy + (size_t)cx.rb * 256 + r] = yb; }
};

// NT rows (2 are instantiated, plain registers input): one decode of every weight serves all the rows, each with its own rotated input, scale and int32 sums, so row t is the M = 1
// kernel's bits (the same slices, the same arithmetic). The dynamic LDS holds NT inputs of cols_per_block floats. The policy adds xrow(t), outm(cx, t, r, yb) and, for
// the slices' partials, acc[(slice * NT + t) * N + row].
template <int KB, class P, int NT = 1>
__device__ __forceinline__ void tq_gemv_rx_body(const P& a) {
  constexpr int NW = KB * 256 / 32;
  extern __shared__ float xs_[];
  __shared__ int red[8][256];
  __shared__ float wmax[NT][8];
  __shared__ unsigned last;
  const int K = a.K;
  const int rb = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int grp = lane >> 3;
  const int li = lane & 7;
  const int c_begin = blockIdx.y * a.cols_per_block;
  const int c_end = min(K, c_begin + a.cols_per_block);
  const int nc = c_end - c_begin;
  const int wp_idx = (KB * li + NW - 1) % NW;
  const int nbq = (int)gridDim.x - (P::XB ? a.xblocks() : 0);
  const bool isba = P::XB && rb >= nbq;
  const TqRxCtx cx{rb, tid, lane, wave, c_begin, c_end, nc, nbq, isba, xs_, &last};
  const uint32_t* base = a.words + (size_t)rb * K * NW + KB * li;
  const uint32_t* basep = a.words + (size_t)rb * K * NW + wp_idx;
  int c = c_begin + wave * 4 + grp;
  uint32_t W[KB + 1], W2[KB + 1];
  if (c < c_end && !isba) {  // the first two columns' words go out before the rotation prologue
    const size_t co = (size_t)c * NW;
    W[0] = basep[co];
#pragma unroll
    for (int q = 0; q < KB; ++q) W[q + 1] = base[co + q];
  }
  if (c + 32 < c_end && !isba) {
    const size_t co = (size_t)(c + 32) * NW;
    W2[0] = basep[co];
#pragma unroll
    for (int q = 0; q < KB; ++q) W2[q + 1] = base[co + q];
  }
  typename P::State ps;   // the policy's registers
  if (a.pre(ps, cx)) return;
  float mxs[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) mxs[t] = 0.f;
  float& mx = mxs[0];
  if constexpr (P::LDS) {
  for (int i = tid; i < nc; i += 256) {
    float v = __bfloat162float(a.x[c_begin + i]);
    if (a.dsg) v *= a.dsg[c_begin + i];
    xs_[i] = v;
  }
  __syncthreads();
#pragma unroll
  for (int h = 1; h < 128; h <<= 1) {
    for (int p = tid; p < nc / 2; p += 256) {
      const int i = (p / h) * 2 * h + (p % h);
      const float u = xs_[i], v = xs_[i + h];
      xs_[i] = u + v;
      xs_[i + h] = u - v;
    }
    __syncthreads();
  }
  for (int i = tid; i < nc; i += 256) mx = fmaxf(mx, fabsf(xs_[i]));
  } else {
    // register FWHT: wave w owns 128-blocks w, w+8, ...; lane holds columns 4l..4l+3 of each
    const int nb = nc >> 7;
    // signs, 128-point FWHT across the wave, store to LDS at local column cl, running amax
    auto rotst = [&](float (&v)[4], int cl, int t) {
      if (a.dsg) {
        const float4 dd = *reinterpret_cast<const float4*>(a.dsg + c_begin + cl);
        v[0] *= dd.x; v[1] *= dd.y; v[2] *= dd.z; v[3] *= dd.w;
      }
      float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
      v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
      for (int s = 1; s < 32; s <<= 1) {
        const float sg = (lane & s) ? -1.f : 1.f;   // butterfly: o - v (upper) / v + o (lower), as one fma
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float o = lane_xor(v[i], s);
          v[i] = fmaf(sg, v[i], o);
        }
      }
      *reinterpret_cast<float4*>(xs_ + (size_t)t * a.cols_per_block + cl) = make_float4(v[0], v[1], v[2], v[3]);
#pragma unroll
      for (int i = 0; i < 4; ++i) mxs[t] = fmaxf(mxs[t], fabsf(v[i]));
    };
    if constexpr (P::OWNB > 0) {
      const int b0 = c_begin >> 7, b1 = c_end >> 7;
#pragma unroll
      for (int j = 0; j < P::OWNB; ++j) {
        const int gb = wave + 8 * j;
        if (gb >= b0 && gb < b1) rotst(ps.blk[j], gb * 128 - c_begin + lane * 4, 0);
      }
    } else
    for (int b = wave; b < nb; b += 8) {
      const int cl = b * 128 + lane * 4;
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        float v[4];
        {
          const __hip_bfloat16* xr = a.x;
          if constexpr (NT > 1) xr = a.xrow(t);
          const uint2 raw = *reinterpret_cast<const uint2*>(xr + c_begin + cl);
          const __hip_bfloat16* e = reinterpret_cast<const __hip_bfloat16*>(&raw);
#pragma unroll
          for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(e[i]);
        }
        a.in(ps, cx, cl, v);
        rotst(v, cl, t);
      }
    }
  }
  float amax[NT], qinv[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float m = mxs[t];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, lane_xor(m, o));
    if (lane == 0) wmax[t][wave] = m;
  }
  __syncthreads();
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    float m = wmax[t][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, wmax[t][w]);
    amax[t] = fmaxf(m, 1e-20f);
    qinv[t] = 127.f / amax[t];
  }
  int acc[NT][32];
#pragma unroll
  for (int t = 0; t < NT; ++t)
#pragma unroll
    for (int j = 0; j < 32; ++j) acc[t][j] = 0;
  int sx[NT] = {};
  const uint32_t ca = a.ca, cb = a.cb;
  // one column of 32 rows: states -> hashes -> dot with x
  auto step = [&](const uint32_t (&Wc)[KB + 1], const float (&xv)[NT]) {
    int xrep[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int xc = __float2int_rn(xv[t] * qinv[t]);
      sx[t] += xc;
      xrep[t] = (int)(((uint32_t)xc & 0xFFu) * 0x01010101u);
    }
    uint32_t M[KB];
#pragma unroll
    for (int q = 0; q < KB; ++q) M[q] = __builtin_amdgcn_alignbit(Wc[q], Wc[q + 1], 16);
    // 16 hashes, then their 16 dot4s, twice: left free, the scheduler sometimes chained each dot4 behind its own hash
    // (~30 stalls a column on some (bits, kernel) pairs, which code elsewhere in the kernel decided)
#pragma unroll
    for (int g = 0; g < 32; g += 16) {
      uint32_t hv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int j = g + i;
        const int e = KB * (j + 1);
        const int q = (e - 1) >> 5;
        const int s = 32 * (q + 1) - e;
        const uint32_t st = (s + 16 <= 32) ? __builtin_amdgcn_ubfe(Wc[q + 1], s, 16)
                                           : __builtin_amdgcn_ubfe(M[q], s - 16, 16);
        hv[i] = (__umul24(st, ca) + cb) & 0x3F3F3F3Fu;
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int i = 0; i < 16; ++i)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][g + i] = __builtin_amdgcn_sudot4(false, (int)hv[i], true, xrep[t], acc[t][g + i], false);
      __builtin_amdgcn_sched_barrier(0);
    }
  };
  auto fetch = [&](uint32_t (&Wc)[KB + 1], int cc) {
    const size_t co = (size_t)cc * NW;
    Wc[0] = basep[co];
#pragma unroll
    for (int q = 0; q < KB; ++q) Wc[q + 1] = base[co + q];
  };
  // two columns in flight: W holds column c, W2 column c + 32
  while (c < c_end) {
    float xa[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xa[t] = xs_[(size_t)t * a.cols_per_block + c - c_begin];
    step(W, xa);
    if (c + 64 < c_end) fetch(W, c + 64);
    if (c + 32 >= c_end) break;
    float xb[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xb[t] = xs_[(size_t)t * a.cols_per_block + c + 32 - c_begin];
    step(W2, xb);
    if (c + 96 < c_end) fetch(W2, c + 96);
    c += 64;
  }
  const int r = tid;
  float part[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      int v = acc[t][j] - 126 * sx[t];
      v += lane_xor(v, 8);
      v += lane_xor(v, 16);
      acc[t][j] = v;
    }
    if (t) __syncthreads();   // every thread has read red before it is written again
    if (grp == 0) {
#pragma unroll
      for (int j = 0; j < 32; ++j) red[wave][32 * li + j] = acc[t][j];
    }
    __syncthreads();
    int si = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) si += red[w][r];
    part[t] = (float)si * (amax[t] * (1.f / (127.f * 11.313708498984761f)));
  }
  if constexpr (NT > 1) {
    // the slices' partials per row: acc[(slice * NT + t) * N + row]; the last slice sums them in slice order, as splitk_finish does
    const float sc = a.scale[rb * 256 + r];
    if (gridDim.y == 1) {
#pragma unroll
      for (int t = 0; t < NT; ++t) a.outm(cx, t, r, __float2bfloat16(part[t] * sc));
      return;
    }
    const size_t gsz = (size_t)gridDim.x * 256;
    float* pp = a.acc + (size_t)rb * 256 + r;
#pragma unroll
    for (int t = 0; t < NT; ++t) pp[((size_t)blockIdx.y * NT + t) * gsz] = part[t];
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(a.cnt + rb, 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) a.cnt[rb] = 0;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      float sum = 0.f;
      for (unsigned s0 = 0; s0 < gridDim.y; s0 += 8) {
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          v[j] = s0 + j < gridDim.y ? __hip_atomic_load(pp + ((s0 + j) * NT + t) * gsz, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (s0 + j < gridDim.y) sum += v[j];
      }
      a.outm(cx, t, r, __float2bfloat16(sum * sc));
    }
    return;
  } else {
  if constexpr (P::PART) {
    a.acc[(size_t)blockIdx.y * gridDim.x * 256 + (size_t)rb * 256 + r] = part[0];
    return;
  }
  auto fin = [&](float val) { a.out(cx, r, __float2bfloat16(val * a.scale[rb * 256 + r])); };
  if (gridDim.y == 1) {
    fin(part[0]);
    return;
  }
  splitk_finish(a.acc, a.cnt, last, rb, r, true, part[0], fin);
  }
}




// ---- M = 2..16 tokens (draft verification, small batches): decode each weight once, multiply on the int8 WMMA unit --
// x: unrotated bf16 rows (M <= 16, row stride ldx). One workgroup = one 256-row block x one K-slice (whole 128-column
// blocks), 8 waves. The slice is walked one 128-column block at a time: wave w forms tokens w and w + 8 of the next block
// (the policy's input, as the M = 1 kernel's), applies the signs and the 128-point FWHT in registers, quantises
// it to int8 with its own scale per (token, block) and stores it to a double-buffered LDS tile; one barrier per block.
// Meanwhile wave w decodes rows 32w .. 32w+31 of the current block 32 columns at a time (lane l: column c0 + l, the M = 1
// kernels' word pattern) into a per-wave LDS tile, read back as WMMA operands: A = 16 rows x 16 columns (lane: row
// l % 16, 8 columns at 8 (l / 16)), B = 16 columns x 16 tokens (lane: token l % 16; tokens >= M are zero rows), D = 16
// rows x 16 tokens (lane: token l % 16, rows 8 (l / 16) + i); layout checked on the GPU. At the end of a block
// the int32 sums take the block's scale into fp32 accumulators. The tile holds the byte sum - 126 as a signed int8 (the dot4's
// accumulator operand takes the bias off for free, so no per-token sum of x is needed).
// K-slices combine as splitk_finish does: plain fp32 partial stores, one ticket per workgroup, the last slice sums in
// order (deterministic).
typedef int tq_v2i __attribute__((ext_vector_type(2)));
typedef int tq_v8i __attribute__((ext_vector_type(8)));

// The M = 2..16 kernel's arguments, first in its by-value argument struct (as TqRx).
struct TqG16 {
  const __hip_bfloat16* x; int ldx; const float* dsg; int M;
  const uint32_t* words; float* part; unsigned* cnt; const float* scale;
  __hip_bfloat16* y; int ldy; int K; int cpb; uint32_t ca, cb;
  // SQ: one int8 scale per (token, K-slice) and int32 sums over the whole slice, the M = 1 kernel's arithmetic (with its split, every
  // row equals the M = 1 kernel's bit for bit: a drafted step then gives the tokens plain decode would); the policy's x must be
  // the input as is (form() a copy). Else one scale per (token, 128-block), finer.
  static constexpr bool SQ = false;
  // PQ (with SQ): the input arrives rotated and quantised, by tq_xq_pre (below): the int8 rows and the slice's amax a token, so no workgroup rotates it again
  static constexpr bool PQ = false;
  // where token tok's outputs r0 .. r0 + 15 go (one row block's): a policy may route row ranges to other matrices
  __device__ __forceinline__ __hip_bfloat16* yrow(int tok, size_t r0) const { return y + (size_t)tok * ldy + r0; }
};

#define TQ_G16_TS 40    // decode tile row stride (bytes)
#define TQ_G16_XS 136   // x tile row stride (bytes): 128 + 8, rows land on different banks

// The workgroup, as the policy's hooks see it.
struct TqG16Ctx {
  int rb, gb, tid, lane, w, tok, hk, c_begin, c_end, b0, b1;   // gb: the workspace slot (rb + the extra row blocks)
  bool isba;        // one of the policy's extra row blocks (XB)
  uint8_t* tile;    // [8][32 * TS] the waves' decode tiles; free before the main loop and after it
  uint8_t* xq;      // [2][16 * XS] the double-buffered int8 input
  float* xsc;       // [2][16] its scale per (token, block)
  unsigned* last;   // the split-K ticket
};

// The input and the output of the M = 2..16 body (as TqRxIn's): a policy is the kernel's argument struct, deriving from TqG16,
// with
//   XB, xblocks()     extra row blocks, before the tq ones in the grid; ba(ps, cx, load_in, make, pp, sst) runs them
//   State             registers the policy keeps between its hooks
//   pre(ps, cx)       before the first block (whole workgroup, then a barrier)
//   load(ps, cx, cg)  the block at column cg is about to be loaded; false: load nothing (the input arrives formed)
//   load_tok(ps, cx, s, t, cg)  token t's (= w + 8s) loads beside x
//   form(ps, cx, s, t, b, bf, cg, raw, v)  token t's input v from its x raw; false: the hook wrote buffer bf itself
//   post(ps, cx, f)   the 16 fp32 sums after the last block
//   yrow(tok, r0)     TqG16's: the output row's address (a policy that routes rows hides it)
//   epi(cx, tv, r0, yb)  after the outputs' store (whole workgroup): the lane's token tok (tv: < M), rows r0 + i (i < 8),
//                     r0 + 8 + i, values yb
// TqG16In: IN 1 x as is; 2 x = [gate | up] (2K), input silu(gate) * up.
template <int IN>
struct TqG16In : TqG16 {
  static constexpr bool XB = false;
  struct State { float up[2][4]; };
  __device__ __forceinline__ int xblocks() const { return 0; }
  __device__ __forceinline__ void pre(State&, const TqG16Ctx&) const {}
  __device__ __forceinline__ bool load(State&, const TqG16Ctx&, int) const { return true; }
  __device__ __forceinline__ void load_tok(State& st, const TqG16Ctx&, int s, int t, int cg) const {
    if constexpr (IN == 2) bf4(x + (size_t)t * ldx + K + cg, st.up[s]);
  }
  __device__ __forceinline__ bool form(State& st, const TqG16Ctx&, int s, int, int, int, int, const float (&raw)[4],
                                       float (&v)[4]) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = raw[i];
    if constexpr (IN == 2) silu_mul4(v, st.up[s]);
    return true;
  }
  template <class L, class Mk>
  __device__ __forceinline__ void ba(State&, const TqG16Ctx&, L&&, Mk&&, float*, size_t) const {}
  __device__ __forceinline__ void post(State&, const TqG16Ctx&, float (&)[16]) const {}
  __device__ __forceinline__ void epi(const TqG16Ctx&, bool, size_t, const __hip_bfloat16 (&)[16]) const {}
};

// One token's 128-column block held as 4 values per lane (columns 4 lane ..): signs, the 128-point FWHT in registers (two
// in-lane stages + five lane-xor stages), as the M = 1 kernel's rotation.
__device__ __forceinline__ void rot128(float (&v)[4], const float* dsg, int lane) {
  if (dsg) {
    const float4 dd = *reinterpret_cast<const float4*>(dsg);
    v[0] *= dd.x; v[1] *= dd.y; v[2] *= dd.z; v[3] *= dd.w;
  }
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
  for (int st = 1; st < 32; st <<= 1) {
    const float sg = (lane & st) ? -1.f : 1.f;   // butterfly: o - v (upper) / v + o (lower), as one fma
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = lane_xor(v[i], st);
      v[i] = fmaf(sg, v[i], o);
    }
  }
}

// rot128, then int8 with one scale per block. Returns the lane's 4 bytes; *sc = the block's dequantisation scale (max / (127 sqrt 128)).
__device__ __forceinline__ uint32_t rot_quant128(float (&v)[4], const float* dsg, int lane, float* sc) {
  rot128(v, dsg, lane);
  float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, lane_xor(mx, o));
  mx = fmaxf(mx, 1e-20f);
  const float qs = 127.f / mx;
  uint32_t pk = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) pk |= ((uint32_t)__float2int_rn(v[i] * qs) & 0xFFu) << (8 * i);
  *sc = mx * (1.f / (127.f * 11.313708498984761f));
  return pk;
}

// g16p's policy: g16q's arithmetic on an input that tq_xq_pre made: xq int8 [M][K] (the rotated, quantised rows) and xam [M][nsl] (a token's amax in each K-slice).
struct TqG16Pq : TqG16In<1> {
  const uint8_t* xq; const float* xam; int nsl;
  static constexpr bool SQ = true;
  static constexpr bool PQ = true;
};

// tq_xq_pre: once for the whole launch, the work every row block of g16q repeats: signs and FWHT of token blockIdx.y's slice blockIdx.x (rot128, the very
// function g16q's SQ passes call), its amax (a max, exact in any order), then the int8 rows q = rint(v * (127 / amax)) as g16q's make(). Waves take the slice's
// 128-column blocks round robin, the rotated values stay in registers between the amax and the quantisation (at most 6 blocks a wave: cpb <= 6144).
struct TqXqArgs {
  const __hip_bfloat16* x; int ldx; const float* dsg; int K, cpb; uint8_t* xq; float* xam;
};
__device__ __forceinline__ void tq_xq_pre_body(const TqXqArgs& a) {
  __shared__ float wm[8];
  const int t = blockIdx.y, sl = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int c_begin = sl * a.cpb, c_end = min(a.K, c_begin + a.cpb);
  const int b0 = c_begin >> 7, b1 = c_end >> 7;
  float v[6][4];
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int b = b0 + w + 8 * j;
    if (b < b1) {
      bf4(a.x + (size_t)t * a.ldx + b * 128 + lane * 4, v[j]);
      rot128(v[j], a.dsg ? a.dsg + b * 128 + lane * 4 : nullptr, lane);
#pragma unroll
      for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fabsf(v[j][i]));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, lane_xor(mx, o));
  if (lane == 0) wm[w] = mx;
  __syncthreads();
  float m = wm[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) m = fmaxf(m, wm[i]);
  m = fmaxf(m, 1e-20f);
  const float qinv = 127.f / m;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int b = b0 + w + 8 * j;
    if (b < b1) {
      uint32_t pk = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) pk |= ((uint32_t)__float2int_rn(v[j][i] * qinv) & 0xFFu) << (8 * i);
      *reinterpret_cast<uint32_t*>(a.xq + (size_t)t * a.K + b * 128 + lane * 4) = pk;
    }
  }
  if (threadIdx.x == 0) a.xam[t * gridDim.x + sl] = m;
}

template <int KB, class P>
__device__ __forceinline__ void tq_gemm16_body(const P& a) {
  constexpr int NW = KB * 256 / 32;
  constexpr int TS = TQ_G16_TS, XS = TQ_G16_XS;
  __shared__ __attribute__((aligned(16))) uint8_t tile[8][32 * TS];
  __shared__ __attribute__((aligned(16))) uint8_t xq[2][16 * XS];
  __shared__ float xsc[2][16];
  __shared__ float xam[16];   // SQ: the slice's amax per token
  __shared__ unsigned last;
  const int M = a.M, K = a.K;
  const int nbx = P::XB ? a.xblocks() : 0;
  const bool isba = P::XB && (int)blockIdx.x < nbx;   // the extra rows run first (no tail behind the tq blocks)
  const int rb = (int)blockIdx.x - nbx;                // tq row block (extra blocks: negative)
  const int gb = blockIdx.x;                           // workspace slot
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int tok = lane & 15, hk = lane >> 4;
  const int c_begin = blockIdx.y * a.cpb;
  const int c_end = min(K, c_begin + a.cpb);
  const int b0 = c_begin >> 7, b1 = c_end >> 7;
  const TqG16Ctx cx{rb, gb, tid, lane, w, tok, hk, c_begin, c_end, b0, b1, isba, &tile[0][0], &xq[0][0], &xsc[0][0], &last};
  const uint32_t* base = a.words + (size_t)(isba ? 0 : rb) * K * NW + KB * w;
  const uint32_t* basep = a.words + (size_t)(isba ? 0 : rb) * K * NW + (KB * w + NW - 1) % NW;
  uint8_t* T = tile[w];
  uint32_t W[KB + 1], Wn[KB + 1];
  auto fetch = [&](int c0, uint32_t* Wd) {
    const size_t co = (size_t)(c0 + lane) * NW;
    Wd[0] = basep[co];
#pragma unroll
    for (int q = 0; q < KB; ++q) Wd[q + 1] = base[co + q];
  };
  // the first two chunks' words go out before the prologue; then W and Wn alternate (ping-pong, as the M = 1 kernels'
  // W / W2): each buffer is refilled two chunks ahead, so its loads have the other buffer's chunk of work in front of
  // them (copying Wn into W after every chunk forced a wait on the next chunk's loads)
  if (!isba) { fetch(c_begin, W); fetch(c_begin + 32, Wn); }
  // tokens >= M: zero x rows / scales in both buffers (never written again)
  for (int i = tid; i < 2 * 16 * XS / 4; i += 256) reinterpret_cast<uint32_t*>(&xq[0][0])[i] = 0u;
  if (tid < 32) xsc[tid >> 4][tid & 15] = 0.f;
  typename P::State ps;   // the policy's registers
  a.pre(ps, cx);
  if constexpr (P::PQ) {   // tq_xq_pre made them
    if (tid < 16) xam[tid] = tid < M ? a.xam[tid * a.nsl + blockIdx.y] : 0.f;
  } else if constexpr (P::SQ) {   // the slice's amax per token, before any of it is quantised (the M = 1 kernel's, a max: exact in any order)
    if (tid >= M && tid < 16) xam[tid] = 0.f;   // tokens >= M (their sums are zero); not the others', which the waves write meanwhile
    if (!isba)
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int t = w + 8 * s;
        if (t >= M) continue;
        float mx = 0.f;
        for (int b = b0; b < b1; ++b) {
          float v[4];
          bf4(a.x + (size_t)t * a.ldx + b * 128 + lane * 4, v);
          rot128(v, a.dsg ? a.dsg + b * 128 + lane * 4 : nullptr, lane);
#pragma unroll
          for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fabsf(v[i]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, lane_xor(mx, o));
        if (lane == 0) xam[t] = fmaxf(mx, 1e-20f);
      }
  }
  __syncthreads();
  // raw inputs of tokens w, w + 8 for block b (global loads; formed by make() after the current block's decode)
  float rx[2][4];
  uint2 rq = {0u, 0u};   // PQ: 8 bytes of token pt's block, loaded by thread tid
  const int pt = tid >> 4;
  auto load_in = [&](int b) {
    if constexpr (P::PQ) {
      if (pt < M) rq = *reinterpret_cast<const uint2*>(a.xq + (size_t)pt * K + b * 128 + (tid & 15) * 8);
      return;
    }
    const int cg = b * 128 + lane * 4;
    if (!a.load(ps, cx, cg)) return;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int t = w + 8 * s;
      if (t >= M) continue;
      bf4(a.x + (size_t)t * a.ldx + cg, rx[s]);
      a.load_tok(ps, cx, s, t, cg);
    }
  };
  // form the GEMV input of block b from the raw loads, rotate, quantise into buffer bf
  auto make = [&](int b, int bf) {
    if constexpr (P::PQ) {
      if (pt < M) *reinterpret_cast<uint2*>(&xq[bf][pt * XS + (tid & 15) * 8]) = rq;
      return;
    }
    const int cg = b * 128 + lane * 4;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int t = w + 8 * s;
      if (t >= M) continue;
      float v[4];
      if (!a.form(ps, cx, s, t, b, bf, cg, rx[s], v)) continue;
      if constexpr (P::SQ) {   // the M = 1 kernel's quantisation: x * (127 / amax), rounded to nearest even
        rot128(v, a.dsg ? a.dsg + cg : nullptr, lane);
        const float qinv = 127.f / xam[t];
        uint32_t pk = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) pk |= ((uint32_t)__float2int_rn(v[i] * qinv) & 0xFFu) << (8 * i);
        *reinterpret_cast<uint32_t*>(&xq[bf][t * XS + lane * 4]) = pk;
        continue;
      }
      float sc;
      const uint32_t pk = rot_quant128(v, a.dsg ? a.dsg + cg : nullptr, lane, &sc);
      *reinterpret_cast<uint32_t*>(&xq[bf][t * XS + lane * 4]) = pk;
      if (lane == 0) xsc[bf][t] = sc;
    }
  };
  load_in(b0);
  make(b0, b0 & 1);
  __syncthreads();
  const size_t sst = (size_t)gridDim.x * 4096;
  // split-K partials, per workgroup slot and K-slice: [4 groups][256 threads][4] fp32, so a wave's b128 stores and the
  // last slice's b128 loads are contiguous (the reads after the ticket's fence: plain loads, the fence invalidates L0)
  float* pp = a.part + (size_t)gb * 4096 + tid * 4;
  if constexpr (P::XB) {
    if (isba) {
      a.ba(ps, cx, load_in, make, pp, sst);
      return;
    }
  }
  tq_v8i acc0 = {0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
  float f[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) f[i] = 0.f;
  for (int b = b0; b < b1; ++b) {
    if (b + 1 < b1) load_in(b + 1);
    const int bf = b & 1;
    const uint8_t* xb = &xq[bf][tok * XS + 8 * hk];
    // one 32-column chunk g of block b from words Wc: decode into the wave's tile, then 4 WMMAs
    auto chunk = [&](const uint32_t (&W)[KB + 1], int g) {
      uint32_t Ms[KB];   // words shifted by 16, so every state is one bfe
#pragma unroll
      for (int q = 0; q < KB; ++q) Ms[q] = __builtin_amdgcn_alignbit(W[q], W[q + 1], 16);
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int e = KB * (j + 1);
        const int q = (e - 1) >> 5;
        const int s = 32 * (q + 1) - e;
        const uint32_t st = (s + 16 <= 32) ? __builtin_amdgcn_ubfe(W[q + 1], s, 16)
                                           : __builtin_amdgcn_ubfe(Ms[q], s - 16, 16);
        const uint32_t h1 = (__umul24(st, a.ca) + a.cb) & 0x3F3F3F3Fu;
        const int v = (int)__builtin_amdgcn_udot4(h1, 0x01010101u, (uint32_t)-126, false);   // signed byte: sum - 126
        T[j * TS + lane] = (uint8_t)v;
      }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
      const tq_v2i A00 = *(const tq_v2i*)(T + tok * TS + 8 * hk);
      const tq_v2i A01 = *(const tq_v2i*)(T + tok * TS + 16 + 8 * hk);
      const tq_v2i A10 = *(const tq_v2i*)(T + (16 + tok) * TS + 8 * hk);
      const tq_v2i A11 = *(const tq_v2i*)(T + (16 + tok) * TS + 16 + 8 * hk);
      const tq_v2i B0 = *(const tq_v2i*)(xb + 32 * g);
      const tq_v2i B1 = *(const tq_v2i*)(xb + 32 * g + 16);
      acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A00, true, B0, acc0, false);
      acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A01, true, B1, acc0, false);
      acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A10, true, B0, acc1, false);
      acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A11, true, B1, acc1, false);
      __builtin_amdgcn_wave_barrier();   // every lane has read the tile before the next chunk overwrites it
    };
#pragma unroll 1
    for (int g = 0; g < 4; g += 2) {
      const int c0 = b * 128 + 32 * g;
      chunk(W, g);
      if (c0 + 64 < c_end) fetch(c0 + 64, W);
      chunk(Wn, g + 1);
      if (c0 + 96 < c_end) fetch(c0 + 96, Wn);
    }
    if constexpr (!P::SQ) {   // the block's scale (token tok) into the fp32 sums
      const float sc = xsc[bf][tok];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[i] += (float)acc0[i] * sc;
        f[8 + i] += (float)acc1[i] * sc;
        acc0[i] = 0; acc1[i] = 0;
      }
    }
    if (b + 1 < b1) make(b + 1, (b + 1) & 1);
    __syncthreads();
  }
  if constexpr (P::SQ) {   // the slice's int32 sums, converted once as the M = 1 kernel's
    const float sc = xam[tok] * (1.f / (127.f * 11.313708498984761f));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      f[i] = (float)acc0[i] * sc;
      f[8 + i] = (float)acc1[i] * sc;
    }
  }
  a.post(ps, cx, f);
  const bool tv = tok < M;
  // this lane's 16 outputs: token tok, rows 32w + 8hk + i (i < 8) and 32w + 16 + 8hk + (i - 8), i.e. two runs of 8
  // consecutive rows: scale and y move as 16-byte vectors where aligned (any row stride stays allowed: unaligned
  // rows take the scalar path). Whole workgroup.
  auto out = [&](const float* t) {
    const size_t r0 = (size_t)rb * 256 + 32 * w + 8 * hk;
    const float* sr = a.scale + r0;
    float sv[16];
    if (((uintptr_t)sr & 15) == 0) {
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float4 s4 = *reinterpret_cast<const float4*>(sr + (h < 2 ? 4 * h : 8 + 4 * h));
        sv[4 * h] = s4.x; sv[4 * h + 1] = s4.y; sv[4 * h + 2] = s4.z; sv[4 * h + 3] = s4.w;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) sv[i] = sr[i < 8 ? i : 8 + i];
    }
    __hip_bfloat16 yb[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) yb[i] = __float2bfloat16(t[i] * sv[i]);
    if (tv) {
      __hip_bfloat16* yr = a.yrow(tok, r0);
      if (((uintptr_t)yr & 15) == 0) {
        *reinterpret_cast<uint4*>(yr) = *reinterpret_cast<const uint4*>(&yb[0]);
        *reinterpret_cast<uint4*>(yr + 16) = *reinterpret_cast<const uint4*>(&yb[8]);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) yr[i < 8 ? i : 8 + i] = yb[i];
      }
    }
    a.epi(cx, tv, r0, yb);
  };
  if (gridDim.y == 1) { out(f); return; }
  if (tv)   // partials of real tokens only (lanes of tokens >= M hold zeros)
#pragma unroll
    for (int i = 0; i < 16; i += 4) *(float4*)(pp + blockIdx.y * sst + 256 * i) = make_float4(f[i], f[i + 1], f[i + 2], f[i + 3]);
  __threadfence(); __syncthreads();
  if (tid == 0) last = atomicAdd(a.cnt + gb, 1u) == gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  float t[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) t[i] = 0.f;
  if (tv)
    for (unsigned sl = 0; sl < gridDim.y; ++sl)
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float4 u = *(const float4*)(pp + sl * sst + 256 * i);
        t[i] += u.x; t[i + 1] += u.y; t[i + 2] += u.z; t[i + 3] += u.w;
      }
  if (tid == 0) a.cnt[gb] = 0;
  out(t);
}
