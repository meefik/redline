// The small per-token operations of a Muse-Glimmer layer, with the reference's rounding points (transformers' modeling_muse_glimmer.py: what it computes in f32, where it rounds to
// bf16). Tensors are bf16, row-major.
#include "common.h"
#include "gated.h"

// block-wide sum over 256 threads (8 waves)
__device__ __forceinline__ float bsum(float v, float *tmp) {
  v = wsum(v);
  __syncthreads();
  if (threadIdx.x % 32 == 0) tmp[threadIdx.x / 32] = v;
  __syncthreads();
  float s = 0;
  for (int i = 0; i < 8; i++) s += tmp[i];
  return s;
}

struct NormArgs {
  const uint16_t *x, *w, *res;   // [M][ldx]; weight [H] (NULL: none); residual [M][ldy] (NULL: none)
  uint16_t *y;                   // [M][ldy]
  long ldx, ldy;
  int M, H, mode;
  float eps;
  const uint16_t *w2;            // a second norm of the bf16 result y, into y2 [M][ldy] (y2 NULL: none)
  uint16_t *y2;
  int mode2;
  float eps2;
};

// 8 bf16 of a 16-byte vector to / from f32
__device__ __forceinline__ void unpack8(const uint4 u, float *f) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
  for (int k = 0; k < 4; k++) {
    f[2 * k] = __uint_as_float(w[k] << 16);
    f[2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u);
  }
}
__device__ __forceinline__ uint4 pack8(const float *f) {
  uint32_t w[4];
  for (int k = 0; k < 4; k++) w[k] = (uint32_t)f2bf(f[2 * k]) | ((uint32_t)f2bf(f[2 * k + 1]) << 16);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// MuseGlimmerRMSNorm / MuseGlimmerTextCenteredRMSNorm: x * rsqrt(mean(x^2) + eps) in f32, times the weight (mode 1: w, mode 2: 1 + w; mode 0: none), rounded once to bf16; with a residual the
// result is bf16(res + that), as the layer adds two bf16 tensors. With y2, the same on the bf16 y with the weight w2: the layer's post norm and the next norm in one pass over the row
// (the model's two bf16 tensors, so the numerics are those of two launches). One block per row, 16-byte loads; H % 8 == 0, H <= 256 * 8 * 4.
extern "C" __global__ __launch_bounds__(256) void norm(NormArgs a) {
  __shared__ float tmp[8];
  const long row = blockIdx.x;
  const int nv = a.H / 8;
  const uint4 *xr = (const uint4 *)(a.x + row * a.ldx);
  float v[4][8], ss = 0;
  // the weights and the residual do not depend on the row's sum: their loads are issued with x's, so the reduction hides their latency (the M = 1 step is latency-bound)
  uint4 rw[4], rr[4], rw2[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = threadIdx.x + 256 * j;
    if (i < nv) {
      if (a.mode) rw[j] = ((const uint4 *)a.w)[i];
      if (a.res) rr[j] = ((const uint4 *)(a.res + row * a.ldy))[i];
      if (a.y2 && a.mode2) rw2[j] = ((const uint4 *)a.w2)[i];
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = threadIdx.x + 256 * j;
    if (i < nv) {
      unpack8(xr[i], v[j]);
      for (int k = 0; k < 8; k++) ss += v[j][k] * v[j][k];
    }
  }
  const float r = rsqrtf(bsum(ss, tmp) / (float)a.H + a.eps);
  float ss2 = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = threadIdx.x + 256 * j;
    if (i >= nv) continue;
    float wf[8], rf[8];
    if (a.mode) unpack8(rw[j], wf);
    if (a.res) unpack8(rr[j], rf);
    for (int k = 0; k < 8; k++) {
      float o = v[j][k] * r;
      if (a.mode == 1) o = o * wf[k];
      else if (a.mode == 2) o = o * (1.0f + wf[k]);
      o = rbf(o);
      if (a.res) o = rf[k] + o;
      v[j][k] = bf2f(f2bf(o));   // the bf16 result: what the second norm reads
      ss2 += v[j][k] * v[j][k];
    }
    ((uint4 *)(a.y + row * a.ldy))[i] = pack8(v[j]);
  }
  if (!a.y2) return;
  const float r2 = rsqrtf(bsum(ss2, tmp) / (float)a.H + a.eps2);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = threadIdx.x + 256 * j;
    if (i >= nv) continue;
    float wf[8];
    if (a.mode2) unpack8(rw2[j], wf);
    for (int k = 0; k < 8; k++) {
      float o = v[j][k] * r2;
      if (a.mode2 == 1) o = o * wf[k];
      else if (a.mode2 == 2) o = o * (1.0f + wf[k]);
      v[j][k] = rbf(o);
    }
    ((uint4 *)(a.y2 + row * a.ldy))[i] = pack8(v[j]);
  }
}

struct SwiGluArgs {
  const uint16_t *gu;   // [M][ldg]: the gate row (I), then the up row (I)
  uint16_t *y;          // [M][I]
  long ldg;
  int M, I;
};
// act_fn(gate) * up: silu of the bf16 gate in f32 rounded to bf16, times the bf16 up, rounded to bf16
extern "C" __global__ __launch_bounds__(256) void swiglu(SwiGluArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= (long)a.M * a.I) return;
  const long m = i / a.I, c = i % a.I;
  const float g = bf2f(a.gu[m * a.ldg + c]), u = bf2f(a.gu[m * a.ldg + a.I + c]);
  const float s = rbf(g / (1.0f + expf(-g)));
  a.y[i] = f2bf(s * u);
}

struct GateArgs {
  const uint16_t *x, *g;
  uint16_t *y;
  long n;
};
// the attention's output gate: x * sigmoid(g), the product of the bf16 x and the bf16 sigmoid
extern "C" __global__ __launch_bounds__(256) void gate(GateArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i < a.n) a.y[i] = f2bf(gate_sigmoid(bf2f(a.x[i]), bf2f(a.g[i])));
}

struct CapArgs {
  const uint16_t *x;   // the head's bf16 logits [M][ldx]
  uint16_t *y;         // [M][V]
  long ldx;
  int M, V;
  float mult, cap;
};
// logits * output_multiplier, then cap * tanh(. / cap), in f32 from the bf16 logits, rounded once to bf16
extern "C" __global__ __launch_bounds__(256) void softcap(CapArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= (long)a.M * a.V) return;
  const long m = i / a.V, c = i % a.V;
  a.y[i] = f2bf(a.cap * tanhf(bf2f(a.x[m * a.ldx + c]) * a.mult / a.cap));
}
