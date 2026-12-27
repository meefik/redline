// The few-row hyper-connection norm (hc.hip's hc_dn, hc_rms, hc_post_rms; moe.hip's combine_rms): a wave takes one stream of
// DN_H features, a lane DN_K words of 8 (features lane * 8 + k * 256). Every kernel that norms a row this way does it through these, so the rows
// are the same bits whichever of them made the norm.
#pragma once
#include "common.h"

#define DN_H 2048   // the launchers take this path for H == DN_H only: a lane's 8 words of its stream are all loaded before the first use
#define DN_K (DN_H / 256)

// A lane's sum of squares over DN_K / 2 words: one half of the stream, which a wave sum then completes (hc_norm's order).
__device__ __forceinline__ float hc_half(const uint4 *xq) {
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) {
    const uint32_t v[4] = {xq[k].x, xq[k].y, xq[k].z, xq[k].w};
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float lo = __uint_as_float(v[q] << 16), hi = __uint_as_float(v[q] & 0xffff0000u);
      ss += lo * lo + hi * hi;
    }
  }
  return ss;
}
__device__ __forceinline__ float hc_rsq(float s0, float s1, float eps) { return rsqrtf((s0 + s1) / (float)DN_H + eps); }
__device__ __forceinline__ float hc_inv(const uint4 *xq, float eps) { return hc_rsq(wsum(hc_half(xq)), wsum(hc_half(xq + DN_K / 2)), eps); }
// a word's normed values (weight 1 + w), rounded to bf16
__device__ __forceinline__ void hc_nn(const uint32_t *xv, const uint32_t *wv, float inv, float *nn) {
#pragma unroll
  for (int q = 0; q < 4; q++) {
    nn[2 * q] = rbf(__uint_as_float(xv[q] << 16) * inv * (1.0f + __uint_as_float(wv[q] << 16)));
    nn[2 * q + 1] = rbf(__uint_as_float(xv[q] & 0xffff0000u) * inv * (1.0f + __uint_as_float(wv[q] & 0xffff0000u)));
  }
}
__device__ __forceinline__ uint4 hc_nword(uint4 x, uint4 w, float inv) {
  const uint32_t xv[4] = {x.x, x.y, x.z, x.w}, wv[4] = {w.x, w.y, w.z, w.w};
  float nn[8];
  hc_nn(xv, wv, inv, nn);
  uint4 u;
  u.x = f2bf(nn[0]) | (uint32_t)f2bf(nn[1]) << 16;
  u.y = f2bf(nn[2]) | (uint32_t)f2bf(nn[3]) << 16;
  u.z = f2bf(nn[4]) | (uint32_t)f2bf(nn[5]) << 16;
  u.w = f2bf(nn[6]) | (uint32_t)f2bf(nn[7]) << 16;
  return u;
}
// hc_post's update of a word of stream x by the block output y: x + y * inj, the product rounded to bf16 first
__device__ __forceinline__ uint4 hc_pword(uint4 x, uint4 y, float in) {
  uint32_t *xv = &x.x;
  const uint32_t *yv = &y.x;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint32_t lo = f2bf(__uint_as_float(xv[q] << 16) + rbf(__uint_as_float(yv[q] << 16) * in));
    const uint32_t hi = f2bf(__uint_as_float(xv[q] & 0xffff0000u) + rbf(__uint_as_float(yv[q] & 0xffff0000u) * in));
    xv[q] = lo | hi << 16;
  }
  return x;
}
