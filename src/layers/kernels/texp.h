// The routed experts' trellis ("tq") kernels shared by Qwen4 (qwen4-35b-a3b/kernels/exp.hip) and Inkling (inkling-2-mini/kernels/texp.hip): the verify step's expv_<mode>,
// the prefill's esort, eq_<mode> and expg. The including file defines TEXP_NE (experts), TOPK (slots a token), the activation texp_act(gate, up) in f32 (SiluAndMul, or
// Inkling's clamped one; the callers round to bf16) and instantiates the kernels with the bits it has: one body for both models, so that a fix or a speedup reaches both.
#pragma once
#include "tq_gemv.h"

struct ExpVArgs {   // ExpArgs with the launcher's fields: the kernel reads slots
  const __hip_bfloat16* x;
  const int* idx;
  const uint32_t* words;
  const float* scale;
  float* acc;
  unsigned* cnt;
  __hip_bfloat16* y;
  long ldx, ldy, wstride, sstride, accstride, cntstride;
  int xdiv, K, cols_per_block;
  uint32_t ca, cb;
  int N, splits, slots, down;
};

#define EV_G 16       // slots a workgroup: one WMMA token tile
#define EV_MAXC 2048  // the largest K-slice (columns): the input tile (EV_G rows, dynamic LDS) and the block maxima; the launcher rejects more

template <int KB, int MODE>
__device__ __forceinline__ void expv_body(const ExpVArgs& a) {
  constexpr int NW = KB * 256 / 32, TS = 40, BIAS = 126;
  __shared__ __attribute__((aligned(16))) uint8_t tile[8][32 * TS];
  extern __shared__ __attribute__((aligned(16))) int8_t xq[];   // [EV_G][XS]
  __shared__ float bmax[EV_G][EV_MAXC / 128];
  __shared__ int sl[EV_G];
  __shared__ int nsl;
  __shared__ unsigned last;
  const int s = blockIdx.z, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (s >= a.slots) return;
  const int e = a.idx[s];
  if (w == 0) {   // the slots of expert e before s (a leader starts a run of EV_G), then up to EV_G of them from s on, in slot order
    int before = 0;
    for (int c = 0; c < s; c += 32) before += __builtin_popcount(__builtin_amdgcn_ballot_w32(c + lane < s && a.idx[c + lane] == e));
    int n = 0;
    if (before % EV_G == 0)
      for (int c = s & ~31; c < a.slots && n < EV_G; c += 32) {
        unsigned m = __builtin_amdgcn_ballot_w32(c + lane >= s && c + lane < a.slots && a.idx[c + lane] == e);
        for (; m && n < EV_G; m &= m - 1) {
          if (lane == 0) sl[n] = c + __builtin_ctz(m);
          ++n;
        }
      }
    if (lane == 0) nsl = n;
  }
  __syncthreads();
  const int n = nsl;
  if (!n) return;
  const int rb = blockIdx.x, K = a.K, c_begin = blockIdx.y * a.cols_per_block, c_end = min(K, c_begin + a.cols_per_block), nc = c_end - c_begin;
  const int nb = nc >> 7, XS = a.cols_per_block + 8;   // XS: rows on different banks
  const uint32_t* wr = a.words + (long)e * a.wstride + (size_t)rb * K * NW;
  const uint32_t* base = wr + KB * w;
  const uint32_t* basep = wr + (KB * w + NW - 1) % NW;
  uint32_t W[KB + 1], Wn[KB + 1];
  auto fetch = [&](int cc, uint32_t* Wd) {
    const size_t co = (size_t)(cc + lane) * NW;
    Wd[0] = basep[co];
#pragma unroll
    for (int q = 0; q < KB; ++q) Wd[q + 1] = base[co + q];
  };
  fetch(c_begin, W);   // issued before the prologue: its latency hides behind the rotations
  if (c_begin + 32 < c_end) fetch(c_begin + 32, Wn);
  // each slot's input, as tq_gemv_rx_body's TqRxIn<1> / <2> input: a 128-block a wave (the register FWHT), the slice's amax, then int8 codes. The second pass
  // rotates again rather than keep a wave's blocks in registers (up to 32 x 4 floats at a 2,048-column slice).
  auto rot = [&](int g, int b, float (&v)[4]) {
    const __hip_bfloat16* x = a.x + (long)(sl[g] / a.xdiv) * a.ldx;
    const int cl = b * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(x + c_begin + cl);
    const __hip_bfloat16* eh = reinterpret_cast<const __hip_bfloat16*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = __bfloat162float(eh[k]);
    if constexpr (MODE == 2) {
      const uint2 rawu = *reinterpret_cast<const uint2*>(x + K + c_begin + cl);
      const __hip_bfloat16* eu = reinterpret_cast<const __hip_bfloat16*>(&rawu);
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = rbf(texp_act(v[k], __bfloat162float(eu[k])));
    }
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
      const float sg = (lane & sh) ? -1.f : 1.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float o = lane_xor(v[k], sh);
        v[k] = fmaf(sg, v[k], o);
      }
    }
  };
  for (int t = w; t < n * nb; t += 8) {
    float v[4];
    rot(t / nb, t % nb, v);
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, lane_xor(mx, o));
    if (lane == 0) bmax[t / nb][t % nb] = mx;
  }
  for (int i = tid; i < (EV_G - n) * (nc / 4); i += 256) reinterpret_cast<int*>(xq + (n + i / (nc / 4)) * XS)[i % (nc / 4)] = 0;   // rows past the group: no term
  __syncthreads();
  auto slot_amax = [&](int g) {
    float m = bmax[g][0];
    for (int j = 1; j < nb; ++j) m = fmaxf(m, bmax[g][j]);
    return fmaxf(m, 1e-20f);
  };
  for (int t = w; t < n * nb; t += 8) {
    const int g = t / nb, b = t % nb;
    float v[4];
    rot(g, b, v);
    const float qinv = 127.f / slot_amax(g);
    char4 q;
    q.x = (signed char)__float2int_rn(v[0] * qinv);
    q.y = (signed char)__float2int_rn(v[1] * qinv);
    q.z = (signed char)__float2int_rn(v[2] * qinv);
    q.w = (signed char)__float2int_rn(v[3] * qinv);
    *reinterpret_cast<char4*>(xq + g * XS + b * 128 + lane * 4) = q;
  }
  const int tok = lane & 15, hk = lane >> 4;
  const float amax = tok < n ? slot_amax(tok) : 0.f;   // lane tok's slot, on the output side
  __syncthreads();
  uint8_t* T = tile[w];
  tq_v8i acc0 = {0, 0, 0, 0, 0, 0, 0, 0}, acc1 = acc0;
  auto chunk = [&](const uint32_t (&Wc)[KB + 1], int c0) {
    uint32_t Ms[KB];
#pragma unroll
    for (int q = 0; q < KB; ++q) Ms[q] = __builtin_amdgcn_alignbit(Wc[q], Wc[q + 1], 16);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int ee = KB * (j + 1), q = (ee - 1) >> 5, sh = 32 * (q + 1) - ee;
      const uint32_t st = (sh + 16 <= 32) ? __builtin_amdgcn_ubfe(Wc[q + 1], sh, 16) : __builtin_amdgcn_ubfe(Ms[q], sh - 16, 16);
      const uint32_t h1 = (__umul24(st, a.ca) + a.cb) & 0x3F3F3F3Fu;
      T[j * TS + lane] = (uint8_t)__builtin_amdgcn_udot4(h1, 0x01010101u, (uint32_t)-BIAS, false);   // signed byte: sum - 126
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    const tq_v2i A00 = *(const tq_v2i*)(T + tok * TS + 8 * hk);
    const tq_v2i A01 = *(const tq_v2i*)(T + tok * TS + 16 + 8 * hk);
    const tq_v2i A10 = *(const tq_v2i*)(T + (16 + tok) * TS + 8 * hk);
    const tq_v2i A11 = *(const tq_v2i*)(T + (16 + tok) * TS + 16 + 8 * hk);
    const int8_t* xb = xq + tok * XS + (c0 - c_begin) + 8 * hk;
    const tq_v2i B0 = *(const tq_v2i*)xb;
    const tq_v2i B1 = *(const tq_v2i*)(xb + 16);
    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A00, true, B0, acc0, false);
    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A01, true, B1, acc0, false);
    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A10, true, B0, acc1, false);
    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A11, true, B1, acc1, false);
    __builtin_amdgcn_wave_barrier();   // every lane has read the tile before the next chunk overwrites it
  };
#pragma unroll 1
  for (int c0 = c_begin; c0 < c_end; c0 += 64) {
    chunk(W, c0);
    if (c0 + 64 < c_end) fetch(c0 + 64, W);
    if (c0 + 32 >= c_end) break;
    chunk(Wn, c0 + 32);
    if (c0 + 96 < c_end) fetch(c0 + 96, Wn);
  }
  // lane: slot tok, rows 32w + 8hk + i (acc0) and 32w + 16 + 8hk + i (acc1); the GEMV's fold: (float)int sum * amax / (127 sqrt(128))
  const float k = amax * (1.f / (127.f * 11.313708498984761f));
  const int r0 = rb * 256 + 32 * w + 8 * hk;
  const size_t sst = (size_t)gridDim.x * 256;
  if (tok < n) {
    const long so = sl[tok];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int r = r0 + (i < 8 ? i : 8 + i);
      const float part = (float)(i < 8 ? acc0[i] : acc1[i - 8]) * k;
      if (gridDim.y == 1) a.y[so * a.ldy + r] = __float2bfloat16(part * a.scale[(long)e * a.sstride + r]);
      else a.acc[so * a.accstride + blockIdx.y * sst + r] = part;
    }
  }
  if (gridDim.y == 1) return;
  // splitk_finish per slot, one ticket for the group (the leader's counter): the last slice sums each slot's slices in slice order
  __threadfence();
  __syncthreads();
  unsigned* cn = a.cnt + (long)s * a.cntstride + rb;
  if (tid == 0) last = atomicAdd(cn, 1u) == gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const int r = rb * 256 + tid;
  for (int g = 0; g < n; ++g) {
    const float* pp = a.acc + (long)sl[g] * a.accstride + r;
    float t = 0.f;
    for (unsigned s0 = 0; s0 < gridDim.y; s0 += 8) {
      float vv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        vv[j] = s0 + j < gridDim.y ? __hip_atomic_load(pp + (s0 + j) * sst, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) : 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        if (s0 + j < gridDim.y) t += vv[j];
    }
    a.y[(long)sl[g] * a.ldy + r] = __float2bfloat16(t * a.scale[(long)e * a.sstride + r]);
  }
  if (tid == 0) *cn = 0;
}


// ---- prefill: groups of up to GR slots of one expert ------------------------------------------------------------------------------------------------------------
// Decoding a weight costs ~5 VALU ops and the 16-token WMMA body decoded them once a 16-row tile: at 2,048 tokens (about 64 slots an expert) that was 4-5 decodes
// of every weight per chunk. A group of 4 tiles shares one decode; 4 tiles hold 64 int32 + 64 fp32 accumulators a lane, so more would spill.
#define GT 4                       // 16-row tiles a group
#define GR (16 * GT)               // rows a group

// esort: one block counts the slots of each expert, lays the experts out one after another (pos[slot] = its row; no padding rows) and fills the group table (the
// group's expert, first row and number of rows; a group past the end has 0 rows), and rtok[row] = the row's token (slot / 8). The row order inside an expert is
// arbitrary: rows are independent.
struct ESortArgs {
  const int* idx;
  int *pos, *g_e, *g_row, *g_rows, *rtok;
  int slots, g_max;
};

extern "C" __global__ __launch_bounds__(1024) void esort(ESortArgs a) {
  __shared__ int cnt[TEXP_NE], start[TEXP_NE], cur[TEXP_NE];
  const int tid = threadIdx.x;
  if (tid < TEXP_NE) { cnt[tid] = 0; cur[tid] = 0; }
  __syncthreads();
  for (int s = tid; s < a.slots; s += 1024) atomicAdd(&cnt[a.idx[s]], 1);
  __syncthreads();
  if (tid == 0) {
    int off = 0, t = 0;
    for (int e = 0; e < TEXP_NE; e++) {
      start[e] = off;
      const int c = cnt[e];
      for (int j = 0; j < c; j += GR, t++) { a.g_e[t] = e; a.g_row[t] = off + j; a.g_rows[t] = min(GR, c - j); }
      off += c;
    }
    for (; t < a.g_max; t++) { a.g_e[t] = 0; a.g_row[t] = 0; a.g_rows[t] = 0; }
  }
  __syncthreads();
  for (int s = tid; s < a.slots; s += 1024) {
    const int e = a.idx[s], p = start[e] + atomicAdd(&cur[e], 1);
    a.pos[s] = p;
    a.rtok[p] = s / TOPK;
  }
}

// eq_<mode>: an input rotated by 128-point Hadamard blocks and quantised to int8 per block, as the 16-token body's prologue forms it: K int8, then K / 128 fp32
// block scales (row stride ldq). Mode 1 (gate_up): row t of q = row t of x, a block a token (its 8 slots read it through esort's rtok: quantising it once a slot
// wrote 8 copies). Mode 2 (down): row pos[slot] of q = silu(gate) * up of row pos[slot] of x = [gate | up] (2K), one bf16 rounding, a block a slot. Wave w takes
// the 128-column blocks w, w + 8, ...
struct EqArgs {
  const __hip_bfloat16* x;
  const int* pos;
  uint8_t* q;
  long ldx, ldq;
  int K;
};

template <int MODE>
__device__ __forceinline__ void eq_body(const EqArgs& a) {
  const int s = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5, dst = MODE == 1 ? s : a.pos[s];
  const __hip_bfloat16* xr = a.x + (long)dst * a.ldx;
  uint8_t* qr = a.q + (long)dst * a.ldq;
  for (int b = w; b < (a.K >> 7); b += 8) {
    const int c = b * 128 + lane * 4;
    float v[4];
    bf4(xr + c, v);
    if constexpr (MODE == 2) {
      float u[4];
      bf4(xr + a.K + c, u);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = rbf(texp_act(v[i], u[i]));
    }
    float sc;
    *reinterpret_cast<uint32_t*>(qr + c) = rot_quant128(v, nullptr, lane, &sc);
    if (lane == 0) reinterpret_cast<float*>(qr + a.K)[b] = sc;
  }
}
#define EQ_K(M) extern "C" __global__ __launch_bounds__(256) void eq_##M(const EqArgs a) { eq_body<M>(a); }

// expg: grid (N / 256, 1, groups), 8 waves: one 256-row block of the group's expert over all of K (no split-K). The 16-token body's main loop (tq_gemm16_body,
// 4 bits) with GT token tiles: wave w decodes rows 32w .. 32w+31 of a 32-column chunk once into its LDS tile and runs the 4 WMMAs of every token tile on it.
// The block's input rows (ready int8 from eq) are copied to a double-buffered LDS tile one 128-column block ahead; rows past the group are zero, with scale 0.
// Every output equals the 16-token body's bit for bit: the same int8 input, decode, int32 sums per block, fp32 fold in block order and final scale.
struct ExpGArgs {
  const uint8_t* q;                   // [rows][ldq], eq's layout
  const int *g_e, *g_row, *g_rows;
  const int* xrow;                    // NULL: row r of a group reads row r of q; else row xrow[r]
  const uint32_t* words;
  const float* scale;
  __hip_bfloat16* y;                  // row r at r * ldy
  long ldq, ldy, wstride, sstride;
  int K;
  uint32_t ca, cb;
};

template <int KB>
__device__ __forceinline__ void expg_body(const ExpGArgs& a) {
  constexpr int NW = KB * 256 / 32, TS = 40, XS = 136;   // TS, XS: the 16-token body's tile strides (rows on different banks)
  __shared__ __attribute__((aligned(16))) uint8_t tile[8][32 * TS];
  __shared__ __attribute__((aligned(16))) uint8_t xq[2][GR * XS];
  __shared__ float xsc[2][GR];
  const int gi = blockIdx.z, rows = a.g_rows[gi];
  if (rows <= 0) return;
  const long e = a.g_e[gi];
  const int row0 = a.g_row[gi], rb = blockIdx.x, K = a.K, nb = K >> 7;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, tok = lane & 15, hk = lane >> 4;
  const uint32_t* wr = a.words + e * a.wstride + (size_t)rb * K * NW;
  const uint32_t* base = wr + KB * w;
  const uint32_t* basep = wr + (KB * w + NW - 1) % NW;
  uint8_t* T = tile[w];
  uint32_t W[KB + 1], Wn[KB + 1];
  auto fetch = [&](int c0, uint32_t* Wd) {
    const size_t co = (size_t)(c0 + lane) * NW;
    Wd[0] = basep[co];
#pragma unroll
    for (int q = 0; q < KB; ++q) Wd[q + 1] = base[co + q];
  };
  fetch(0, W);
  fetch(32, Wn);
  // the next block's input goes to registers at the top of a block and to LDS after its chunks, so its global latency hides behind them (loaded and
  // stored at once, every block waited for it: 61.5 -> 59.2 ms of a 2k prefill). Weights fetched 4 chunks ahead instead of 2, or as one 16-byte load
  // a lane, changed nothing.
  constexpr int XL = GR * 16 / 256;   // 8-byte pieces a thread
  uint2 xv[XL];
  float xs = 0.f;
  const uint8_t* xp[XL];   // the thread's input pieces, the same rows in every block (NULL past the group)
#pragma unroll
  for (int j = 0; j < XL; ++j) {
    const int i = tid + 256 * j, r = i >> 4;
    xp[j] = r < rows ? a.q + (size_t)(a.xrow ? a.xrow[row0 + r] : row0 + r) * a.ldq + (i & 15) * 8 : nullptr;
  }
  const float* xsp = tid < rows ? reinterpret_cast<const float*>(a.q + (size_t)(a.xrow ? a.xrow[row0 + tid] : row0 + tid) * a.ldq + K) : nullptr;
  auto gload = [&](int b) {   // 8-byte pieces: XS keeps rows 8-byte aligned only
#pragma unroll
    for (int j = 0; j < XL; ++j) xv[j] = xp[j] ? *reinterpret_cast<const uint2*>(xp[j] + b * 128) : make_uint2(0u, 0u);
    if (tid < GR) xs = xsp ? xsp[b] : 0.f;
  };
  auto sstore = [&](int bf) {
#pragma unroll
    for (int j = 0; j < XL; ++j) {
      const int i = tid + 256 * j, r = i >> 4, c = (i & 15) * 8;
      *reinterpret_cast<uint2*>(&xq[bf][r * XS + c]) = xv[j];
    }
    if (tid < GR) xsc[bf][tid] = xs;
  };
  gload(0);
  sstore(0);
  __syncthreads();
  tq_v8i acc[GT][2];
  float f[GT][16];
#pragma unroll
  for (int t = 0; t < GT; ++t) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[t][0][i] = 0; acc[t][1][i] = 0; }
#pragma unroll
    for (int i = 0; i < 16; ++i) f[t][i] = 0.f;
  }
  for (int b = 0; b < nb; ++b) {
    const int bf = b & 1;
    if (b + 1 < nb) gload(b + 1);
    auto chunk = [&](const uint32_t (&Wc)[KB + 1], int g) {
      uint32_t Ms[KB];   // words shifted by 16, so every state is one bfe
#pragma unroll
      for (int q = 0; q < KB; ++q) Ms[q] = __builtin_amdgcn_alignbit(Wc[q], Wc[q + 1], 16);
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        const int ee = KB * (j + 1);
        const int q = (ee - 1) >> 5;
        const int sh = 32 * (q + 1) - ee;
        const uint32_t st = (sh + 16 <= 32) ? __builtin_amdgcn_ubfe(Wc[q + 1], sh, 16) : __builtin_amdgcn_ubfe(Ms[q], sh - 16, 16);
        const uint32_t h1 = (__umul24(st, a.ca) + a.cb) & 0x3F3F3F3Fu;
        T[j * TS + lane] = (uint8_t)__builtin_amdgcn_udot4(h1, 0x01010101u, (uint32_t)-126, false);   // signed byte: sum - 126
      }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
      const tq_v2i A00 = *(const tq_v2i*)(T + tok * TS + 8 * hk);
      const tq_v2i A01 = *(const tq_v2i*)(T + tok * TS + 16 + 8 * hk);
      const tq_v2i A10 = *(const tq_v2i*)(T + (16 + tok) * TS + 8 * hk);
      const tq_v2i A11 = *(const tq_v2i*)(T + (16 + tok) * TS + 16 + 8 * hk);
#pragma unroll
      for (int t = 0; t < GT; ++t) {
        if (16 * t >= rows) break;   // uniform in the block: a group's empty tiles cost no WMMA
        const uint8_t* xb = &xq[bf][(16 * t + tok) * XS + 8 * hk + 32 * g];
        const tq_v2i B0 = *(const tq_v2i*)xb;
        const tq_v2i B1 = *(const tq_v2i*)(xb + 16);
        acc[t][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A00, true, B0, acc[t][0], false);
        acc[t][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A01, true, B1, acc[t][0], false);
        acc[t][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A10, true, B0, acc[t][1], false);
        acc[t][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, A11, true, B1, acc[t][1], false);
      }
      __builtin_amdgcn_wave_barrier();   // every lane has read the tile before the next chunk overwrites it
    };
#pragma unroll 1
    for (int g = 0; g < 4; g += 2) {
      const int c0 = b * 128 + 32 * g;
      chunk(W, g);
      if (c0 + 64 < K) fetch(c0 + 64, W);
      chunk(Wn, g + 1);
      if (c0 + 96 < K) fetch(c0 + 96, Wn);
    }
#pragma unroll
    for (int t = 0; t < GT; ++t) {
      const float sc = xsc[bf][16 * t + tok];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        f[t][i] += (float)acc[t][0][i] * sc;
        f[t][8 + i] += (float)acc[t][1][i] * sc;
        acc[t][0][i] = 0; acc[t][1][i] = 0;
      }
    }
    if (b + 1 < nb) sstore(bf ^ 1);   // that buffer was last read in block b - 1, before its closing barrier
    __syncthreads();
  }
  // lane: token tok of each tile, rows 32w + 8hk + i (i < 8) and 32w + 16 + 8hk + (i - 8)
  const size_t r0 = (size_t)rb * 256 + 32 * w + 8 * hk;
  const float* sr = a.scale + e * a.sstride + r0;
  float sv[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) sv[i] = sr[i < 8 ? i : 8 + i];
#pragma unroll
  for (int t = 0; t < GT; ++t) {
    if (16 * t + tok >= rows) continue;
    __hip_bfloat16 yb[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) yb[i] = __float2bfloat16(f[t][i] * sv[i]);
    __hip_bfloat16* yr = a.y + (size_t)(row0 + 16 * t + tok) * a.ldy + r0;
    *reinterpret_cast<uint4*>(yr) = *reinterpret_cast<const uint4*>(&yb[0]);
    *reinterpret_cast<uint4*>(yr + 16) = *reinterpret_cast<const uint4*>(&yb[8]);
  }
}

