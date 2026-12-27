// Number helpers shared by the layer kernels: bf16 <-> f32 (round to nearest even, as torch's .to(bfloat16)) and wave32 reductions.
// A kernel that mirrors a bf16 reference module rounds to bf16 wherever the module's tensor does (rbf).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "lane.h"

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);   // NaN stays NaN
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }   // the value after a bf16 round trip

__device__ __forceinline__ float wsum(float v) {   // sum over a wave32
#pragma unroll
  for (int o = 16; o; o >>= 1) v += lane_xor(v, o);
  return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, lane_xor(v, o));
  return v;
}
