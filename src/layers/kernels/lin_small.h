// lin_small's chain (lin.hip, the header comment there: chunks of KC = 128, 8 WMMA steps each from zero, the chunk sums added in chunk order), shared with
// kernels that run a few-row projection beside other work in one launch (exp.hip's exp_4_2c: the shared expert's down in the routed experts' down
// launch). Every user forms the chunk sums and the total through these, so its outputs are lin_small's bits.
// _q8 (8-bit weights) also takes x in 8 bits: each row's 128 inputs of a chunk become int8 codes (xq_byte, xq_inv(amax)) with the scale amax / 127, the
// chunk sum of code products on the int8 WMMA is an exact integer (|sum| <= 128 * 127^2 < 2^24, also exact as a float) and is multiplied by the weight
// scale, then by the row's scale. lin.hip's prefill kernels (lin_xq, then lin8_*) form the same codes, sums and products, so a row keeps its bits.
#pragma once
#include "common.h"

typedef __bf16 lb_bf8 __attribute__((ext_vector_type(8)));
typedef float lb_f8 __attribute__((ext_vector_type(8)));
typedef unsigned lb_u4 __attribute__((ext_vector_type(4)));

#define KC 128
#define CU (KC / 8)   // 16-byte units per row of a chunk

__device__ __forceinline__ lb_f8 mma(lb_u4 a, lb_u4 b, lb_f8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(lb_bf8, a), __builtin_bit_cast(lb_bf8, b), c);
}

struct LinGroup {
  const void *w;   // [N][K]: bf16, or int8 codes (_q8)
  void *y;
  long ldw, ldy;
  int N, tile0, ybf16;   // tile0: the first column tile (of 16) of the group in the grid
  const float *s;        // _q8: [N][K / 128] scales
};

// the activation code of x for a group whose largest |x| is amax: rint(x * 127 / amax), every user through these two. xq_byte's low byte is the code
// (two's complement): adding 1.5 * 2^23 rounds x * inv to the nearest integer, ties to even, as rint does, and leaves it in the low mantissa bits. No clamp:
// |x * inv| <= 127 (1 + 2^-23)^2 < 127.5. In the decode kernels a separate rint and clamp per input were measurable.
__device__ __forceinline__ float xq_inv(float amax) { return amax > 0.f ? 127.f / amax : 0.f; }
__device__ __forceinline__ unsigned xq_byte(float x, float inv) {
#pragma clang fp contract(off)
  return __float_as_uint(x * inv + 12582912.f);
}
// 4 codes' bytes (the low bytes of b0..b3) -> one word, b0 lowest
__device__ __forceinline__ unsigned xq_pack(unsigned b0, unsigned b1, unsigned b2, unsigned b3) {
  return __builtin_amdgcn_perm(__builtin_amdgcn_perm(b3, b2, 0x0c0c0400u), __builtin_amdgcn_perm(b1, b0, 0x0c0c0400u), 0x05040100u);
}
typedef int lb_i2 __attribute__((ext_vector_type(2)));
typedef int lb_i8 __attribute__((ext_vector_type(8)));

// One wave's chunk sums of the 16 columns from n0 (rows past G.N read a valid row; their sums are dropped later): chunks c0, c0 + cstep, .. of K, x row
// xr for the lane's row (lane & 15), into pk [chunk][16 rows][16 columns]. _q8: K % 128 == 0.
template <bool Q8>
__device__ __forceinline__ void lin_small_chunks(const LinGroup &G, const uint16_t *xr, int K, int n0, int c0, int cstep, float *pk) {
#pragma clang fp contract(off)
  const int lane = threadIdx.x & 31, ln = lane & 15, lg = lane >> 4, nch = (K + KC - 1) / KC;
  const long wrow = (long)min(n0 + ln, G.N - 1);
  const uint16_t *wr = (const uint16_t *)G.w + wrow * G.ldw;
  const int8_t *qr = (const int8_t *)G.w + wrow * G.ldw;
  const lb_u4 zero = {0, 0, 0, 0};
  for (int c = c0; c < nch; c += cstep) {
    const int kb = c * KC + lg * 64;
    if (Q8) {   // the int8 WMMA on x's and W's codes: step s takes k = kb + 8 s .. + 7 of both
      uint4 wq[4], xb[8], xq[4];
#pragma unroll
      for (int s = 0; s < 4; s++) wq[s] = *reinterpret_cast<const uint4 *>(qr + kb + 16 * s);
#pragma unroll
      for (int s = 0; s < 8; s++) xb[s] = *reinterpret_cast<const uint4 *>(xr + kb + 8 * s);
      float f[64], am = 0.f;   // the row's 128 inputs: this lane's 64 and its partner's (lane ^ 16)
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const unsigned v[4] = {xb[s].x, xb[s].y, xb[s].z, xb[s].w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          f[8 * s + 2 * e] = __uint_as_float(v[e] << 16);
          f[8 * s + 2 * e + 1] = __uint_as_float(v[e] & 0xffff0000u);
        }
      }
#pragma unroll
      for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(f[i]));
      am = fmaxf(am, lane_xor(am, 16));
      const float inv = xq_inv(am), sx = am / 127.f;
      unsigned *xw = reinterpret_cast<unsigned *>(xq);
#pragma unroll
      for (int i = 0; i < 16; i++)
        xw[i] = xq_pack(xq_byte(f[4 * i], inv), xq_byte(f[4 * i + 1], inv), xq_byte(f[4 * i + 2], inv), xq_byte(f[4 * i + 3], inv));
      lb_i8 p = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const uint4 a2 = xq[s >> 1], b2 = wq[s >> 1];
        const lb_i2 av = (s & 1) ? lb_i2{(int)a2.z, (int)a2.w} : lb_i2{(int)a2.x, (int)a2.y};
        const lb_i2 bv = (s & 1) ? lb_i2{(int)b2.z, (int)b2.w} : lb_i2{(int)b2.x, (int)b2.y};
        p = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, av, true, bv, p, false);
      }
      const float sc = G.s[wrow * nch + c];
#pragma unroll
      for (int e = 0; e < 8; e++)   // element e is row 8 lg + e, whose scale lane 8 lg + e holds
        pk[(c * 16 + 8 * lg + e) * 16 + ln] = (float)p[e] * sc * __shfl(sx, 8 * lg + e, 32);
    } else {
      lb_u4 wb[8], xb[8];
#pragma unroll
      for (int s = 0; s < 8; s++) {
        const int k = kb + 8 * s;
        wb[s] = k < K ? *reinterpret_cast<const lb_u4 *>(wr + k) : zero;
        xb[s] = k < K ? *reinterpret_cast<const lb_u4 *>(xr + k) : zero;
      }
      lb_f8 p = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 8; s++) p = mma(xb[s], wb[s], p);
#pragma unroll
      for (int e = 0; e < 8; e++) pk[(c * 16 + 8 * lg + e) * 16 + ln] = p[e];
    }
  }
}

// row m, column n of the tile: its chunk sums in chunk order
__device__ __forceinline__ float lin_small_total(const float *pk, int nch, int m, int n) {
#pragma clang fp contract(off)
  float tot = 0;
  for (int c = 0; c < nch; c++) tot += pk[(c * 16 + m) * 16 + n];
  return tot;
}
