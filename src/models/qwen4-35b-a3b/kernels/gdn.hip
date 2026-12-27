// The GDN layer's output norm of Qwen4-35B-A3B (Qwen4ExpTextRMSNormGated): per row of D = 128 (a token's value head), y = w * bf16(x * rsqrt(mean(x^2)
// + eps)) times sigmoid(z). The activation is the config's output_gate_type, "sigmoid" (Qwen3.5 / Qwen3.8 use silu). The module runs in bf16: the
// normalised row is rounded to bf16, then the product with w, and the gate multiplies in f32 into the final rounding.
#include "common.h"
#include "gdn_row.h"
#include "gated.h"

struct GnormArgs {
  const uint16_t *x, *z, *w;   // x, z [rows][128] bf16, w [128]
  uint16_t *y;
  long ldx, ldz, ldy;
  int rows;
  float eps;
};

// one row by one wave, 4 elements per lane (l, l + 32, l + 64, l + 96)
__device__ __forceinline__ void gnorm_row(const uint16_t *x, const uint16_t *z, const uint16_t *w, uint16_t *y, float eps, int lane) {
  float v[4], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = bf2f(x[lane + 32 * j]);
    ss += v[j] * v[j];
  }
  const float r = rsqrtf(wsum(ss) / 128.0f + eps);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    y[lane + 32 * j] = f2bf(gated_rms<false>(v[j], r, bf2f(w[lane + 32 * j]), bf2f(z[lane + 32 * j])));
  }
}

// 8 rows per block
extern "C" __global__ __launch_bounds__(256) void gnorm(GnormArgs a) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= a.rows) return;
  gnorm_row(a.x + (long)row * a.ldx, a.z + (long)row * a.ldz, a.w, a.y + (long)row * a.ldy, a.eps, threadIdx.x & 31);
}

// gdn_decode: a decode step's conv, recurrence (gdn_decode's: grid (HV v heads, 8 slices of 16 rows), 128 threads) and then gnorm on each
// head. Each workgroup forms the conv outputs it reads (conv_out, as conv_update) from the windows before the step: a v channel is read by one workgroup,
// which moves its window; q / k head qh is read by the 16 workgroups of v heads 2 qh and 2 qh + 1, and the last of them to finish (a ticket in cnt [32 + qh])
// moves its 256 windows, after every reader. The last of a head's 8 workgroups (a ticket in cnt [hv]) normalises its row o -> y. cnt [48] is zero on entry
// and left zero. Separate launches for the conv and the norm cost the step 60 launches and their gaps.
struct GdnDecArgs {
  const uint16_t *x, *cw;   // the conv's input [8192] (the projection's row) and weight [8192][4]
  uint16_t *cs;             // its windows [8192][3], moved on by the step
  const uint16_t *ba, *a_log, *dt_bias;
  uint16_t *state, *o;
  const uint16_t *z, *w;   // [32][128], [128]
  uint16_t *y;             // [32][128]
  unsigned *cnt;
  float eps;
};
__device__ __forceinline__ uint16_t gdn_conv1(const GdnDecArgs &a, int c) {
  const uint16_t *s = a.cs + (long)c * 3;
  return conv_out(s[0], s[1], s[2], a.x[c], a.cw + (long)c * 4);
}
extern "C" __global__ __launch_bounds__(128) void gdn_decode(GdnDecArgs a) {
  __shared__ bool last, lastqk;
  const int hv = blockIdx.x, slice = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, qh = hv / GDN_RATIO;
  float q[4], k[4], eg, beta;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = d_f32(gdn_conv1(a, qh * 128 + lane + 32 * j));
    k[j] = d_f32(gdn_conv1(a, 2048 + qh * 128 + lane + 32 * j));
  }
  gdn_qk_norm(q, k);
  gdn_gates<GDN_HV>(a.ba, a.a_log, a.dt_bias, hv, &eg, &beta);
  for (int r = 0; r < 4; ++r) {
    const int i = slice * 16 + wave * 4 + r, c = 4096 + hv * 128 + i;
    __half *st = reinterpret_cast<__half *>(a.state) + ((long)hv * 128 + i) * 128;
    float h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __half2float(st[lane + 32 * j]);
    uint16_t *cw = a.cs + (long)c * 3;
    const uint16_t s1 = cw[1], s2 = cw[2], xv = a.x[c];
    const float out = gdn_row(h, q, k, eg, beta, d_f32(conv_out(cw[0], s1, s2, xv, a.cw + (long)c * 4)));
#pragma unroll
    for (int j = 0; j < 4; ++j) st[lane + 32 * j] = __float2half_rn(h[j]);
    if (lane == 0) {
      a.o[hv * 128 + i] = d_bf16(out);
      cw[0] = s1; cw[1] = s2; cw[2] = xv;   // the channel's only reader
    }
  }
  __threadfence();   // each wave's lane 0 wrote its rows of o; every lane has read the q / k windows
  __syncthreads();
  if (tid == 0) {
    last = atomicAdd(a.cnt + hv, 1u) == 7;
    lastqk = atomicAdd(a.cnt + GDN_HV + qh, 1u) == 8 * GDN_RATIO - 1;
  }
  __syncthreads();
  if (lastqk) {
    if (tid == 0) a.cnt[GDN_HV + qh] = 0;
    for (int e = 0; e < 2; ++e) {   // q, then k: thread tid moves channel tid of each
      const int c = e * 2048 + qh * 128 + tid;
      uint16_t *cw = a.cs + (long)c * 3;
      const uint16_t s1 = cw[1], s2 = cw[2];
      cw[0] = s1; cw[1] = s2; cw[2] = a.x[c];
    }
  }
  if (!last || tid >= 32) return;
  __threadfence();
  if (tid == 0) a.cnt[hv] = 0;
  const long row = (long)hv * 128;
  gnorm_row(a.o + row, a.z + row, a.w, a.y + row, a.eps, tid);
}
