// The vision towers' row operations (layers/vit.c): LayerNorm and RMSNorm, bias (and a second term) added, the two GELUs, 2D RoPE, the rotation and the
// moves of rows. Each mirrors its bf16 module: computed in fp32, rounded to bf16 where the module's tensor is.
// Every kernel: grid (M rows), 256 threads; a block past M does nothing.
#include "lin_small.h"
#include "tq_gemv.h"   // rot128

#define HEAD 128        // a head's columns as stored: the model's first, the rest zero
#define NHEAD 16

struct VisNormArgs { const uint16_t *x, *w, *b; uint16_t *y; int M, K; float eps; };
extern "C" __global__ __launch_bounds__(256) void vis_norm(const VisNormArgs a) {
  __shared__ float part[8];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  if ((int)blockIdx.x >= a.M) return;
  const uint16_t *x = a.x + (long)blockIdx.x * a.K;
  auto row_sum = [&](float s) {
    s = wsum(s);
    if (!lane) part[wave] = s;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) t += part[i];
    __syncthreads();
    return t;
  };
  float s = 0.f;
  for (int i = tid; i < a.K; i += 256) s += bf2f(x[i]);
  const float mean = a.w ? row_sum(s) / (float)a.K : 0.f;
  s = 0.f;
  for (int i = tid; i < a.K; i += 256) { const float d = bf2f(x[i]) - mean; s += d * d; }
  const float inv = rsqrtf(row_sum(s) / (float)a.K + a.eps);
  uint16_t *y = a.y + (long)blockIdx.x * a.K;
  for (int i = tid; i < a.K; i += 256) y[i] = f2bf(a.w ? (bf2f(x[i]) - mean) * inv * bf2f(a.w[i]) + bf2f(a.b[i]) : bf2f(x[i]) * inv);
}

// y [M][hc K] = x [M][K] written hc times side by side: an image's features into the hyper-connection streams
struct VisPlaceArgs { const uint16_t *x; uint16_t *y; int M, K, hc; };
extern "C" __global__ __launch_bounds__(256) void vis_place(const VisPlaceArgs a) {
  const long m = blockIdx.x;
  if (m >= a.M) return;
  for (int i = threadIdx.x; i < a.K; i += 256) {
    const uint16_t v = a.x[m * a.K + i];
    for (int c = 0; c < a.hc; c++) a.y[(m * a.hc + c) * a.K + i] = v;
  }
}

// Each 128 columns of x [M][K]: x = (x diag(sign)) H, H the orthonormal Hadamard, in place; vision.red's matrices are coded in that basis. K % 128 == 0.
struct VisRotArgs { uint16_t *x; const float *sign; unsigned *amax; int M, K; };
extern "C" __global__ __launch_bounds__(256) void vis_rot(const VisRotArgs a) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if ((int)blockIdx.x >= a.M) return;
  float mx = 0.f;
  for (int c = wave; c < a.K / 128; c += 8) {
    uint16_t *x = a.x + (long)blockIdx.x * a.K + c * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = bf2f(x[i]);
    rot128(v, a.sign + 4 * lane, lane);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      v[i] *= 0.088388347648318441f;   // 1 / sqrt(128)
      x[i] = f2bf(v[i]);
      mx = fmaxf(mx, fabsf(v[i]));
    }
  }
  if (a.amax) atomicMax(a.amax, __float_as_uint(wmax(mx)));
}

// x [M][K] -= q(x), in place: what lin's 8-bit input codes (lin_small.h: a scale per 128) lose of x. K % 128 == 0.
struct VisRestArgs { uint16_t *x; int M, K; };
extern "C" __global__ __launch_bounds__(256) void vis_rest(const VisRestArgs a) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if ((int)blockIdx.x >= a.M) return;
  for (int c = wave; c < a.K / 128; c += 8) {
    uint16_t *x = a.x + (long)blockIdx.x * a.K + c * 128 + 4 * lane;
    float v[4], am = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) { v[i] = bf2f(x[i]); am = fmaxf(am, fabsf(v[i])); }
    am = wmax(am);
    const float inv = xq_inv(am), s = am / 127.f;
#pragma unroll
    for (int i = 0; i < 4; i++) x[i] = f2bf(v[i] - (float)(int8_t)xq_byte(v[i], inv) * s);
  }
}

// y [M][K] = x [M][ldx] + b [K] (b NULL: none), then + r [M][K] (r NULL: none). y may be r.
struct VisAddArgs { const uint16_t *x, *b, *r; uint16_t *y; int M, K, ldx; };
extern "C" __global__ __launch_bounds__(256) void vis_add(const VisAddArgs a) {
  const long m = blockIdx.x;
  if (m >= a.M) return;
  for (int i = threadIdx.x; i < a.K; i += 256) {
    float v = a.b ? rbf(bf2f(a.x[m * a.ldx + i]) + bf2f(a.b[i])) : bf2f(a.x[m * a.ldx + i]);
    if (a.r) v = rbf(v + bf2f(a.r[m * a.K + i]));
    a.y[m * a.K + i] = f2bf(v);
  }
}

// x [M][K] = gelu(x + b), in place. exact: erf (the merger), else gelu_pytorch_tanh (the blocks).
struct VisGeluArgs { uint16_t *x; const uint16_t *b; int M, K, exact; };
extern "C" __global__ __launch_bounds__(256) void vis_gelu(const VisGeluArgs a) {
  const long m = blockIdx.x;
  if (m >= a.M) return;
  for (int i = threadIdx.x; i < a.K; i += 256) {
    const float v = a.b ? rbf(bf2f(a.x[m * a.K + i]) + bf2f(a.b[i])) : bf2f(a.x[m * a.K + i]);
    const float u = a.exact ? erff(v * 0.70710678118654752f) : tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v));
    a.x[m * a.K + i] = f2bf(0.5f * v * (1.f + u));
  }
}

// x [M][16 heads of 128] = x + b in place; then, with cs [M][half][2] (cos, sin of the patch's angles), the rotation of each head's first 2 half columns. The
// block's largest |result| goes into amax (bits of a float, starting at 0): the fp8 scale of the tensor.
struct VisRopeArgs { uint16_t *x; const uint16_t *b; const float *cs; unsigned *amax; int M, half; };
extern "C" __global__ __launch_bounds__(256) void vis_rope(const VisRopeArgs a) {
  const long m = blockIdx.x;
  if (m >= a.M) return;
  const int tid = threadIdx.x;
  uint16_t *x = a.x + m * NHEAD * HEAD;
  float mx = 0.f;
  for (int i = tid; i < NHEAD * HEAD; i += 256) {
    const float v = rbf(bf2f(x[i]) + bf2f(a.b[i]));
    x[i] = f2bf(v);
    mx = fmaxf(mx, fabsf(v));
  }
  if (a.cs) {
    __syncthreads();   // a pair is read by two threads' columns
    mx = 0.f;
    const int half = a.half;
    for (int j = tid; j < NHEAD * half; j += 256) {
      const int h = j / half, i = j % half;
      uint16_t *p = x + h * HEAD + i, *q = p + half;
      const float c = a.cs[(m * half + i) * 2], s = a.cs[(m * half + i) * 2 + 1], u = bf2f(*p), v = bf2f(*q);
      const float u1 = rbf(u * c - v * s), v1 = rbf(v * c + u * s);
      *p = f2bf(u1);
      *q = f2bf(v1);
      mx = fmaxf(mx, fmaxf(fabsf(u1), fabsf(v1)));   // columns past the model's are zero
    }
  }
  atomicMax(a.amax, __float_as_uint(wmax(mx)));
}

// y [M][K] = the rows idx[m] of x
struct VisGatherArgs { const uint16_t *x; const int *idx; uint16_t *y; int M, K; };
extern "C" __global__ __launch_bounds__(256) void vis_gather(const VisGatherArgs a) {
  const long m = blockIdx.x;
  if (m >= a.M) return;
  const uint16_t *x = a.x + (long)a.idx[m] * a.K;
  for (int i = threadIdx.x; i < a.K; i += 256) a.y[m * a.K + i] = x[i];
}
