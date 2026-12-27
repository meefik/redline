// Dense linear y = x W^T for every projection of a model that is not an expert (Inkling-2-Mini, Qwen4-35B-A3B): x [M, K] and W [N, K] bf16 (row strides
// ldx, ldw), y [M, N] f32 or bf16 rounded to nearest even (row stride ldy). K must be a multiple of 64 (the launcher,
// src/layers/lin.c, checks).
//
// Every output element is one fixed chain, independent of M, the grid and the tiling, so a token's row is the same bits in a
// one-token decode step and in any prefill chunk (the run's bit-identity checks rest on this): K is cut into chunks of KC = 128;
// a chunk is 8 WMMA steps (v_wmma_f32_16x16x16_bf16, x as the A operand, W as the B operand) from a zero accumulator; the chunk
// sums are added to a running f32 total in chunk order. Within a chunk a lane holds 64 consecutive k of its row (lane half h
// = lane / 16 owns k = 64 h .. 64 h + 63, step s takes 8 of them): the k order inside a step is fixed by the hardware, and the
// permutation is the same for x and W, so the sum is a plain dot product.
//   lin_small (M <= 16, decode): a block of 8 waves per 16 columns; the waves take the chunks round-robin and a wave
//     streams its 128-byte row slices straight from global memory, the chunk sums meet in LDS.
//   lin / lin_128 (M > 16, prefill): 128 rows x 96 or 128 columns per block of 8 waves, W staged through LDS.
// The 8-bit weights (Qwen4's dense projections) are int8 codes q [N][K] with a scale per 128 of a row's weights,
// s [N][K / 128] f32, and take x in 8 bits too: a chunk is one scale group of both, its sum of code products is an exact
// integer, times the weight scale, then the row's scale, added to the total in chunk order (lin_small.h: the codes and the products, shared by every
// kernel with this chain). lin_small_q8 forms the codes in registers; for M > 16 lin_xq writes them once a call and lin8_q8 runs the int8 WMMA.
#include "lin_small.h"

#pragma clang fp contract(off)

#define LIN_GROUPS 6
struct LinMultiArgs {
  const uint16_t *x;
  long ldx;
  int M, K, n;
  LinGroup g[LIN_GROUPS];
  int xq_ready;
};

// Up to LIN_GROUPS projections of one input at once (x [M][K], ldx; every weight [N][K]): a block of the grid belongs to the group
// whose column tiles contain it (tile0 counts tiles of the kernel's width: 16 for lin_small, 96 for lin, 128 for lin_128), so a narrow projection
// (a gate of 1 or 32 columns) fills its tiles next to a wide one instead of a launch of its own.
__device__ __forceinline__ int group_of(const LinMultiArgs &a, int tile) {
  int gi = 0;
  while (gi + 1 < a.n && tile >= a.g[gi + 1].tile0) gi++;
  return gi;
}

__device__ __forceinline__ void put(const LinMultiArgs &a, const LinGroup &G, long m, int n, float v) {
  if (m >= a.M || n >= G.N) return;
  if (G.ybf16) ((uint16_t *)G.y)[m * G.ldy + n] = f2bf(v);
  else ((float *)G.y)[m * G.ldy + n] = v;
}

// lin_small: grid (sum of ceil(N / 16), ceil(M / 16)), 256 threads, LDS 1 KiB per chunk.
template <bool Q8>
__device__ __forceinline__ void lin_small_body(const LinMultiArgs &a) {
  extern __shared__ float pk[];   // [chunk][m][n] chunk sums
  const LinGroup &G = a.g[group_of(a, blockIdx.x)];
  const int tid = threadIdx.x, n0 = ((int)blockIdx.x - G.tile0) * 16, m0 = blockIdx.y * 16;
  lin_small_chunks<Q8>(G, a.x + (long)min(m0 + (tid & 15), a.M - 1) * a.ldx, a.K, n0, tid >> 5, 8, pk);   // the waves take the chunks round-robin
  __syncthreads();
  const int m = tid >> 4, n = tid & 15;
  const float tot = lin_small_total(pk, (a.K + KC - 1) / KC, m, n);
  if (m0 + m < a.M && n0 + n < G.N) {
    if (G.ybf16) ((uint16_t *)G.y)[(long)(m0 + m) * G.ldy + n0 + n] = f2bf(tot);
    else ((float *)G.y)[(long)(m0 + m) * G.ldy + n0 + n] = tot;
  }
}
extern "C" __global__ __launch_bounds__(256) void lin_small(LinMultiArgs a) { lin_small_body<false>(a); }
extern "C" __global__ __launch_bounds__(256) void lin_small_q8(LinMultiArgs a) { lin_small_body<true>(a); }

// One row tile per wave and 8 waves per block (a 128 x 96 block tile): no spills, and the block's waves share the W chunk in LDS.
// RT = 2 row tiles per wave with 4 waves reached 52 TFLOPs (256 VGPRs, scratch), RT = 1 with 4 waves 73, with 8 waves 87.
#define RT 1                       // 16-row tiles per wave
#define NW 8                       // waves per block
#define NT (32 * NW)
#define BM (16 * RT * NW)
// grid (ceil(M / BM), sum of ceil(N / (16 TN))), NT threads. The chunk sums are formed tile by tile (a tile's 8 steps from zero, then
// added to its total), so only RT chunk sums are live besides the totals.
template <int TN>
__device__ __forceinline__ void lin_body(const LinMultiArgs &a) {
  constexpr int BN = 16 * TN, STAGE = (BN * CU + NT - 1) / NT;   // block columns; 16-byte loads of the W chunk per thread
  __shared__ lb_u4 sB[BN * (CU + 1)];
  const LinGroup G = a.g[group_of(a, blockIdx.y)];   // a copy: through a reference the loop re-read the kernel arguments (4 % slower)
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, ln = lane & 15, lg = lane >> 4;
  const long row0 = (long)blockIdx.x * BM + wave * 16 * RT;
  const int n0 = ((int)blockIdx.y - G.tile0) * BN;
  const uint16_t *xr[RT];
  lb_f8 acc[RT][TN];
#pragma unroll
  for (int i = 0; i < RT; i++) {
    xr[i] = a.x + min(row0 + 16 * i + ln, (long)a.M - 1) * a.ldx;
#pragma unroll
    for (int t = 0; t < TN; t++) acc[i][t] = lb_f8{0, 0, 0, 0, 0, 0, 0, 0};
  }
  const lb_u4 zero = {0, 0, 0, 0};
  lb_u4 bn[STAGE];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int j = 0; j < STAGE; j++) {
      const int u = tid + NT * j, row = u / CU, k = k0 + 8 * (u % CU), n = n0 + row;
      bn[j] = (u < BN * CU && n < G.N && k < a.K) ? *reinterpret_cast<const lb_u4 *>((const uint16_t *)G.w + (long)n * G.ldw + k) : zero;
    }
  };
  fetch(0);
  for (int k0 = 0; k0 < a.K; k0 += KC) {
#pragma unroll
    for (int j = 0; j < STAGE; j++) {
      const int u = tid + NT * j;
      if (u < BN * CU) sB[(u / CU) * (CU + 1) + u % CU] = bn[j];
    }
    lb_u4 af[RT][8];
#pragma unroll
    for (int i = 0; i < RT; i++)
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const int k = k0 + 64 * lg + 8 * s;
        af[i][s] = k < a.K ? *reinterpret_cast<const lb_u4 *>(xr[i] + k) : zero;
      }
    __syncthreads();
    if (k0 + KC < a.K) fetch(k0 + KC);
#pragma unroll
    for (int t = 0; t < TN; t++) {
      // uniform in the block: a narrow group's empty tiles cost no WMMA (Qwen4's hc inject, 4 columns of a 96-column block, next to the down
      // projection's blocks: 187 -> 154 us a call at M = 2,048). Not in lin_128, whose grids are wide anyway: the branch cost it 3 VGPRs and 1-3 %.
      if (TN == 6 && n0 + 16 * t >= G.N) break;
      lb_f8 part[RT];
#pragma unroll
      for (int i = 0; i < RT; i++) part[i] = lb_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const lb_u4 b = sB[(16 * t + ln) * (CU + 1) + 8 * lg + s];
#pragma unroll
        for (int i = 0; i < RT; i++) part[i] = mma(af[i][s], b, part[i]);
      }
#pragma unroll
      for (int i = 0; i < RT; i++) acc[i][t] += part[i];
    }
    __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < TN; t++)
#pragma unroll
    for (int i = 0; i < RT; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) put(a, G, row0 + 16 * i + 8 * lg + e, n0 + 16 * t + ln, acc[i][t][e]);
}

// The 8-bit prefill path (M > 16, _q8 weights). lin_xq makes x's codes once a call: a wave a (row, chunk) group, xq [M][K] int8 and xs [M][K / 128]
// (lin_small.h's codes and scale). lin8_* then run the chain on the int8 WMMA (v_wmma_i32_16x16x16_iu8): a chunk is 8 steps of 16 k (lane half h
// takes k = 64 h + 8 s .. + 7 of step s, the same for x and W), its integer sum is exact whatever the order, and acc += (sum * s_w) * s_x in chunk
// order, lin_small_chunks' products: a row's bits do not depend on M.
struct XqArgs {
  const uint16_t *x;
  long ldx;
  int8_t *q;
  float *s;
  int M, K;
};
extern "C" __global__ __launch_bounds__(256) void lin_xq(XqArgs a) {
  const int nch = a.K / KC, lane = threadIdx.x & 31;
  const long g = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
  if (g >= (long)a.M * nch) return;
  const long m = g / nch;
  const int k = (int)(g % nch) * KC + 4 * lane;
  const uint2 v = *reinterpret_cast<const uint2 *>(a.x + m * a.ldx + k);
  const float f[4] = {__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)};
  const float am = wmax(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
  const float inv = xq_inv(am);
  *reinterpret_cast<unsigned *>(a.q + m * a.K + k) = xq_pack(xq_byte(f[0], inv), xq_byte(f[1], inv), xq_byte(f[2], inv), xq_byte(f[3], inv));
  if (!lane) a.s[g] = am / 127.f;
}

struct Lin8Args {
  LinMultiArgs a;
  const int8_t *xq;   // [M][K]
  const float *xs;    // [M][K / 128]
};
// lin8_q8: grid (ceil(M / 256), sum of ceil(N / 96)), 256 threads. Two row tiles and six column tiles a wave (a 256 x 96 block), x's codes straight from
// xq into registers, W's through LDS. One row tile ran a 2k chunk's projections in 62.0 ms, two in 58.8, 128 columns with one 59.2 (with two it
// spills); an XOR-swizzled W tile (no padding, no bank conflicts) 60.1; x's next chunk loaded during the WMMAs fits only with one row tile, 61.2.
// Probes of this kernel at 58 ms: 44 without the LDS reads, 41 without x's loads, 30 with the WMMAs alone.
template <int RT8, int TN>
__device__ __forceinline__ void lin8_body(const Lin8Args &A) {
  constexpr int BM8 = 16 * RT8 * NW, BN = 16 * TN, WU = KC / 16, STAGE = (BN * WU + NT - 1) / NT;   // WU: 16-byte units of a row's chunk
  const LinMultiArgs &a = A.a;
  __shared__ uint4 sB[BN * (WU + 1)];
  const LinGroup G = a.g[group_of(a, blockIdx.y)];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, ln = lane & 15, lg = lane >> 4, nch = a.K / KC;
  const long row0 = (long)blockIdx.x * BM8 + wave * 16 * RT8;
  const int n0 = ((int)blockIdx.y - G.tile0) * BN;
  const int8_t *xr[RT8];
  const float *sr[RT8];
  lb_f8 acc[RT8][TN];
#pragma unroll
  for (int i = 0; i < RT8; i++) {
    const long m = min(row0 + 16 * i + ln, (long)a.M - 1);
    xr[i] = A.xq + m * a.K + 64 * lg;
    sr[i] = A.xs + m * nch;
#pragma unroll
    for (int t = 0; t < TN; t++) acc[i][t] = lb_f8{0, 0, 0, 0, 0, 0, 0, 0};
  }
  uint4 bn[STAGE];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int j = 0; j < STAGE; j++) {
      const int u = tid + NT * j, n = n0 + u / WU;
      bn[j] = (u < BN * WU && n < G.N) ? *reinterpret_cast<const uint4 *>((const int8_t *)G.w + (long)n * G.ldw + k0 + 16 * (u % WU)) : uint4{0, 0, 0, 0};
    }
  };
  fetch(0);
  for (int c = 0; c < nch; c++) {
    const int k0 = c * KC;
#pragma unroll
    for (int j = 0; j < STAGE; j++) {
      const int u = tid + NT * j;
      if (u < BN * WU) sB[(u / WU) * (WU + 1) + u % WU] = bn[j];
    }
    float sc[TN], sxr[RT8][8];
#pragma unroll
    for (int t = 0; t < TN; t++) sc[t] = G.s[(long)min(n0 + 16 * t + ln, G.N - 1) * nch + c];
    uint4 xf[RT8][4];
#pragma unroll
    for (int i = 0; i < RT8; i++) {
#pragma unroll
      for (int q = 0; q < 4; q++) xf[i][q] = *reinterpret_cast<const uint4 *>(xr[i] + k0 + 16 * q);
      const float sv = sr[i][c];
#pragma unroll
      for (int e = 0; e < 8; e++) sxr[i][e] = __shfl(sv, 8 * lg + e, 32);   // element e is row 8 lg + e
    }
    __syncthreads();
    if (c + 1 < nch) fetch(k0 + KC);
    // every tile, even a narrow group's empty ones: lin_body's early break cost this kernel its second row tile (spills)
#pragma unroll
    for (int t = 0; t < TN; t++) {
      const uint4 *brow = sB + (16 * t + ln) * (WU + 1) + 4 * lg;
      lb_i8 part[RT8];
#pragma unroll
      for (int i = 0; i < RT8; i++) part[i] = lb_i8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const uint4 b2 = brow[s >> 1];
        const lb_i2 bv = (s & 1) ? lb_i2{(int)b2.z, (int)b2.w} : lb_i2{(int)b2.x, (int)b2.y};
#pragma unroll
        for (int i = 0; i < RT8; i++) {
          const lb_i2 av = {(int)xf[i][s >> 1][2 * (s & 1)], (int)xf[i][s >> 1][2 * (s & 1) + 1]};
          part[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, part[i], false);
        }
      }
#pragma unroll
      for (int i = 0; i < RT8; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[i][t][e] += (float)part[i][e] * sc[t] * sxr[i][e];
      __builtin_amdgcn_sched_barrier(0);   // one tile's LDS reads at a time: hoisting them all cost the second row tile 12 VGPRs it lacks
    }
    __syncthreads();
  }
#pragma unroll
  for (int t = 0; t < TN; t++)
#pragma unroll
    for (int i = 0; i < RT8; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) put(a, G, row0 + 16 * i + 8 * lg + e, n0 + 16 * t + ln, acc[i][t][e]);
}

// 96 columns (6 tiles a wave) or 128 (8; 240 VGPRs, 34 KiB of LDS, no spills): op_lin_multi picks. At M = 2,048 the wider tile reads each x
// fragment for 8 WMMAs instead of 6: gdn qkv (N = 8,192, K = 2,048) 848 -> 791 us; it loses where it leaves too few blocks (N = 260, K = 8,192: 48
// blocks against 64). 7 tiles 809 us; 16 or 12 waves of 128 columns 830 / 775 us but slower elsewhere; two row tiles a wave (RT = 2) 903 us at 4
// column tiles, spills at 6.
extern "C" __global__ __launch_bounds__(NT) void lin(LinMultiArgs a) { lin_body<6>(a); }
extern "C" __global__ __launch_bounds__(NT) void lin_128(LinMultiArgs a) { lin_body<8>(a); }
extern "C" __global__ __launch_bounds__(NT) void lin8_q8(Lin8Args a) { lin8_body<2, 6>(a); }
// One row tile a wave (a 128 x 96 block) for the launches whose 256-row grid leaves CUs idle: the same sums per element, twice the blocks.
extern "C" __global__ __launch_bounds__(NT) void lin8_q8_1(Lin8Args a) { lin8_body<1, 6>(a); }
// ... and 48 columns where even that leaves under 64 blocks (a short prompt's narrow projections).
extern "C" __global__ __launch_bounds__(NT) void lin8_q8_s(Lin8Args a) { lin8_body<1, 3>(a); }
