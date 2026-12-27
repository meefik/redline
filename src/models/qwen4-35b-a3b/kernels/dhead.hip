// The drafter's copy of lm_head in 4 bits (Qwen4-35B-A3B): the drafter reads the head only to take the top 16 of each of its 7 rows, and the bf16 head was 1 GB of
// the drafted step's reads (1.64 ms). Each run of 32 weights of a row keeps a signed 4-bit code and an fp32 scale (amax / 7): 4.5 bits a weight, 0.32 GB. The
// verify step keeps the full head, so the output tokens are unchanged; only acceptance can move (code / prose / markdown / 9k-token code 4.27 / 7.07 / 2.92 / 2.73
// tokens a step against 4.34 / 6.95 / 2.92 / 2.66 with the bf16 head; 4-bit groups of 128 lost 6-8 %, 8 bits changed nothing but saved less).
//   dhq:   W [N][K] bf16 -> codes [N][K / 2] (k = 2 j in the low nibble of byte j) and scales fp32 [N][K / 32]; a thread a group of 32 (the engine
//             gives it the trellis lm_head's rows decoded to bf16, a chunk at a time)
//   dhead: y [M][N] bf16 = x W'^T for M <= 128, W' = bf16(code * scale): lin_small's chain (layers/kernels/lin.hip) on W' read from the codes, so the result is
//             lin_small's on the dequantised head bit for bit. Rows go in tiles of 16 inside a block (a batched step's drafts: 8 rows a session), so the block's
//             codes come from DRAM once and from cache for the later tiles, and a row's sum does not depend on M
#include "common.h"

typedef __bf16 dh_bf8 __attribute__((ext_vector_type(8)));
typedef float dh_f8 __attribute__((ext_vector_type(8)));
typedef unsigned dh_u4 __attribute__((ext_vector_type(4)));

#pragma clang fp contract(off)

struct DhqArgs {
  const void *w;
  uint8_t *code;
  float *scale;
  long groups;   // N * K / 32
};

extern "C" __global__ __launch_bounds__(256) void dhq(DhqArgs a) {
  const long g = (long)blockIdx.x * 256 + threadIdx.x;
  if (g >= a.groups) return;
  float v[32], am = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    v[i] = bf2f(((const uint16_t *)a.w)[g * 32 + i]);
    am = fmaxf(am, fabsf(v[i]));
  }
  const float sc = am / 7.0f;
  uint32_t out[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const float q = sc > 0.f ? fminf(fmaxf(rintf(v[i] / sc), -8.f), 7.f) : 0.f;
    out[i >> 3] |= ((uint32_t)(int)q & 15u) << (4 * (i & 7));
  }
  *reinterpret_cast<uint4 *>(a.code + g * 16) = make_uint4(out[0], out[1], out[2], out[3]);
  a.scale[g] = sc;
}

struct DheadArgs {
  const uint16_t *x;
  long ldx;
  const uint8_t *code;
  const float *scale;
  uint16_t *y;
  long ldy;
  int M, N, K;
};

#define DKC 128   // lin.hip's KC: the chunk whose sum starts from zero

__device__ __forceinline__ uint32_t dq2(uint32_t b, int sh, float sc) {   // the two codes of byte b >> sh as two bf16 weights, the low one first
  const int lo = (int)(b << (28 - sh)) >> 28, hi = (int)(b << (24 - sh)) >> 28;
  return (uint32_t)f2bf((float)lo * sc) | (uint32_t)f2bf((float)hi * sc) << 16;
}

extern "C" __global__ __launch_bounds__(256) void dhead(DheadArgs a) {
  extern __shared__ float pk[];   // [chunk][m][n] chunk sums
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, ln = lane & 15, lg = lane >> 4;
  const int n0 = blockIdx.x * 16, nch = a.K / DKC;
  const long n = min(n0 + ln, a.N - 1);   // rows past the edge read a valid row; their outputs are dropped
  const uint8_t *cr = a.code + n * (a.K / 2);
  const float *sr = a.scale + n * (a.K / 32);
  for (int m0 = 0; m0 < a.M; m0 += 16) {
  const uint16_t *xr = a.x + (long)min(m0 + ln, a.M - 1) * a.ldx;
  for (int c = wave; c < nch; c += 8) {
    const int kb = c * DKC + lg * 64;
    dh_u4 xb[8], wb[8];
    const uint4 c0 = *reinterpret_cast<const uint4 *>(cr + kb / 2), c1 = *reinterpret_cast<const uint4 *>(cr + kb / 2 + 16);
    const float2 sc = *reinterpret_cast<const float2 *>(sr + kb / 32);
#pragma unroll
    for (int s = 0; s < 8; s++) xb[s] = *reinterpret_cast<const dh_u4 *>(xr + kb + 8 * s);
    const uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
    for (int s = 0; s < 8; s++) {   // step s: k = kb + 8 s .. + 7, the 8 codes of word s
      const float f = s < 4 ? sc.x : sc.y;
      wb[s] = dh_u4{dq2(cw[s], 0, f), dq2(cw[s], 8, f), dq2(cw[s], 16, f), dq2(cw[s], 24, f)};
    }
    dh_f8 p = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < 8; s++)
      p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(dh_bf8, xb[s]), __builtin_bit_cast(dh_bf8, wb[s]), p);
#pragma unroll
    for (int e = 0; e < 8; e++) pk[(c * 16 + 8 * lg + e) * 16 + ln] = p[e];
  }
  __syncthreads();
  const int m = tid >> 4, nn = tid & 15;
  float tot = 0;
  for (int c = 0; c < nch; c++) tot += pk[(c * 16 + m) * 16 + nn];
  if (m0 + m < a.M && n0 + nn < a.N) a.y[(long)(m0 + m) * a.ldy + n0 + nn] = f2bf(tot);
  __syncthreads();   // the next tile overwrites pk
  }
}
