// The launcher is op_rotq (layers/tq.c); one extern "C"
// kernel per (blocks per wave, prologue mode) instance: rotq_<NBW>_<GM>.
// Prefill activation rotation + per-token int8 quantisation in one read of x.
//
// One workgroup (8 wave32) per token row. Wave w owns the 128-column blocks w, w+8, ...; lane l holds columns 4l..4l+3
// of each. The 128-point FWHT (Sylvester order, unnormalised) is two in-register butterfly stages plus five lane-xor
// stages. The row's amax comes from a wave reduction and an 8-entry LDS exchange; the row is then quantised from
// registers (q = floor(y * 127 / amax + 0.5), as the Triton kernel) and written as int8, with sc[m] = amax / 127 in the
// caller's rotation scale (hs: the rotation matrix is hs * H). The Triton version reads x twice (amax, then quantise).
// Optional second input z, the value of column c at z[m * stride_zm + (c / zgrp) * zgst + c % zgrp] (zgrp a multiple
// of 4), combined on load with the unfused expression's fp32 math and one bf16 rounding: GM 1, the attention output gate:
// bf16(x * sigmoid(z)); GM 2, SiluAndMul (x the gate half, z the up half): bf16(silu(x) * z) = bf16(x / (1 + exp(-x)) * z). GM 5: the same with the silu rounded to bf16 first and the accurate expf (Glimmer's: bf16(bf16(silu(x)) * z)). Each mode uses the exp of the code it replaces, so the
// result is bit-identical: torch.sigmoid's accurate expf for the gate, Triton's tl.exp (the hardware exp, __expf) for
// the SiluAndMul kernel. GM 3, residual add + GemmaRMSNorm (z the residual): t = x + z
// (fp32), rout[m] = bf16(t), the input bf16(t * rsqrt(mean(t^2) + eps) * (nw + 1)), also stored to xno[m] when given
// (the GDN in_proj_ba product reads it). Its row sum runs in this kernel's order, not the Triton add + norm kernel's, so
// it matches that kernel to fp32 rounding (not bit for bit). GM 4, RMSNormGated per 128-column group, norm before gate
// (the GDN output projection; z the gate, nw the (128,) bf16 weight):
// bf16(x * rsqrt(mean_group(x^2) + eps) * nw * silu(z)), silu with __expf as the Triton gated-norm kernel; each group is
// one wave's 128-column block, so its sum is a wave reduction. That sum runs in this kernel's order, so it matches the
// Triton kernel to fp32 rounding.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

#include "lane.h"
#include "gated.h"

struct RQArgs {
  const __hip_bfloat16* x; long stride_xm; const float* d; float hs; int8_t* q; float* sc; int K;
  const __hip_bfloat16* z; long stride_zm; int zgrp, zgst; const __hip_bfloat16* nw; float eps;
  __hip_bfloat16* rout; __hip_bfloat16* xno;
};

template <int NBW, int GM>
__device__ __forceinline__ void rotq_rows_body(const __hip_bfloat16* __restrict__ x, long stride_xm,
                                               const float* __restrict__ d, float hs, int8_t* __restrict__ q,
                                               float* __restrict__ sc, int K, const __hip_bfloat16* __restrict__ z,
                                               long stride_zm, int zgrp, int zgst, const __hip_bfloat16* __restrict__ nw,
                                               float eps, __hip_bfloat16* __restrict__ rout,
                                               __hip_bfloat16* __restrict__ xno) {
  __shared__ float wmax[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int nblk = K >> 7;
  const __hip_bfloat16* xr = x + (long)m * stride_xm;
  float v[NBW][4];
#pragma unroll
  for (int j = 0; j < NBW; ++j) {
    const int b = wave + 8 * j;
    if (b < nblk) {
      const int c = b * 128 + lane * 4;
      const uint2 raw = *reinterpret_cast<const uint2*>(xr + c);
      const __hip_bfloat16* e = reinterpret_cast<const __hip_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[j][i] = __bfloat162float(e[i]);
      if constexpr (GM != 0) {
        const uint2 rawg = *reinterpret_cast<const uint2*>(z + (long)m * stride_zm + (c / zgrp) * zgst + c % zgrp);
        const __hip_bfloat16* eg = reinterpret_cast<const __hip_bfloat16*>(&rawg);
        if constexpr (GM == 4) {   // RMSNormGated over this 128-column group (one head): a wave-local sum
          float ss = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) ss = fmaf(v[j][i], v[j][i], ss);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
          const float r = rsqrtf(ss / 128.f + eps);
          const uint2 rw = *reinterpret_cast<const uint2*>(nw + lane * 4);
          const __hip_bfloat16* ew = reinterpret_cast<const __hip_bfloat16*>(&rw);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float g = __bfloat162float(eg[i]);
            v[j][i] = gated_rms<true>(v[j][i], r, __bfloat162float(ew[i]), g);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float g = __bfloat162float(eg[i]);
            if constexpr (GM == 3) v[j][i] += g;
            else if constexpr (GM == 1) v[j][i] = gate_sigmoid(v[j][i], g);
            else if constexpr (GM == 5) v[j][i] = __bfloat162float(__float2bfloat16(rbf(v[j][i] / (1.0f + expf(-v[j][i]))) * g));
            else v[j][i] = __bfloat162float(__float2bfloat16(v[j][i] / (1.f + __expf(-v[j][i])) * g));
          }
        }
      }
      if constexpr (GM == 3) {
        uint2 ro;
        __hip_bfloat16* eo = reinterpret_cast<__hip_bfloat16*>(&ro);
#pragma unroll
        for (int i = 0; i < 4; ++i) eo[i] = __float2bfloat16(v[j][i]);
        *reinterpret_cast<uint2*>(rout + (long)m * K + c) = ro;
      } else if (d) {
        const float4 dd = *reinterpret_cast<const float4*>(d + c);
        v[j][0] *= dd.x; v[j][1] *= dd.y; v[j][2] *= dd.z; v[j][3] *= dd.w;
      }
    }
  }
  if constexpr (GM == 3) {   // GemmaRMSNorm over the row: sum of squares, then scale, weight (nw + 1), bf16, signs
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < NBW; ++j)
      if (wave + 8 * j < nblk) {
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = fmaf(v[j][i], v[j][i], ss);
      }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
    if (lane == 0) wmax[wave] = ss;
    __syncthreads();
    ss = wmax[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) ss += wmax[w];
    __syncthreads();   // wmax is reused for the amax below
    const float r = rsqrtf(ss / (float)K + eps);
#pragma unroll
    for (int j = 0; j < NBW; ++j) {
      const int b = wave + 8 * j;
      if (b < nblk) {
        const int c = b * 128 + lane * 4;
        const uint2 rw = *reinterpret_cast<const uint2*>(nw + c);
        const __hip_bfloat16* ew = reinterpret_cast<const __hip_bfloat16*>(&rw);
        uint2 xo;
        __hip_bfloat16* ex = reinterpret_cast<__hip_bfloat16*>(&xo);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ex[i] = __float2bfloat16(v[j][i] * r * (__bfloat162float(ew[i]) + 1.f));
          v[j][i] = __bfloat162float(ex[i]);
        }
        if (xno) *reinterpret_cast<uint2*>(xno + (long)m * K + c) = xo;
        if (d) {
          const float4 dd = *reinterpret_cast<const float4*>(d + c);
          v[j][0] *= dd.x; v[j][1] *= dd.y; v[j][2] *= dd.z; v[j][3] *= dd.w;
        }
      }
    }
  }
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < NBW; ++j) {
    if (wave + 8 * j < nblk) {
      float a0 = v[j][0] + v[j][1], a1 = v[j][0] - v[j][1], a2 = v[j][2] + v[j][3], a3 = v[j][2] - v[j][3];
      v[j][0] = a0 + a2; v[j][1] = a1 + a3; v[j][2] = a0 - a2; v[j][3] = a1 - a3;
#pragma unroll
      for (int s = 1; s < 32; s <<= 1) {
        const float sg = (lane & s) ? -1.f : 1.f;   // butterfly: o - v (upper) / v + o (lower), as one fma
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float o = lane_xor(v[j][i], s);
          v[j][i] = fmaf(sg, v[j][i], o);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fabsf(v[j][i]));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, lane_xor(mx, o));
  if (lane == 0) wmax[wave] = mx;
  __syncthreads();
  mx = wmax[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) mx = fmaxf(mx, wmax[w]);
  const float amax = fmaxf(mx * hs, 1e-8f);
  const float qs = hs * 127.f / amax;
  int8_t* qr = q + (long)m * K;
#pragma unroll
  for (int j = 0; j < NBW; ++j) {
    const int b = wave + 8 * j;
    if (b < nblk) {
      uint32_t pk = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int qi = (int)floorf(v[j][i] * qs + 0.5f);
        pk |= ((uint32_t)(qi & 255)) << (8 * i);
      }
      *reinterpret_cast<uint32_t*>(qr + b * 128 + lane * 4) = pk;
    }
  }
  if (tid == 0) sc[m] = amax / 127.f;
}

#define RQ_CALL(N, G) rotq_rows_body<N, G>(a.x, a.stride_xm, a.d, a.hs, a.q, a.sc, a.K, a.z, a.stride_zm, a.zgrp, a.zgst, a.nw, a.eps, a.rout, a.xno)
#define RQ_KERNEL(N, G) extern "C" __global__ __launch_bounds__(256) void rotq_##N##_##G(const RQArgs a) { RQ_CALL(N, G); }
#define RQ_ALL(N) RQ_KERNEL(N, 0) RQ_KERNEL(N, 1) RQ_KERNEL(N, 2) RQ_KERNEL(N, 3) RQ_KERNEL(N, 4) RQ_KERNEL(N, 5)
RQ_ALL(2) RQ_ALL(4) RQ_ALL(6) RQ_ALL(17) RQ_ALL(33)   // layers/tq.c: NBW
