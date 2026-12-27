// Hyper-connections of Qwen4-35B-A3B (Qwen4ExpTextGatedResidual): the residual stream is hc = 4 streams of H = 2048 features.
//   hc_pre : the block's input and its injection weights from the stream x [M][hc * H]:
//     n = RMSNorm per stream (weight 1 + w), s = silu(down(n) / hc), g = sigmoid(up(s)), mixed = mean over streams of g * n,
//     inj = 2 * sigmoid(inject(n) / hc) [M][hc]   (inject == NULL: the model's final mixer, which needs no injection)
//   hc_post: x' = x + y * inj per stream, y the block's output [M][H]; hc_post_norm also makes the next hc_pre's norm of x'.
// (The start of the stream, the embedding row in every stream, is tq_embed_hc's: layers/kernels/tq_embed.hip.)
// The module runs in bf16, so every intermediate is rounded to bf16 where the module's tensor is (matmuls accumulate in f32).
#include "lin_small.h"
#include "hc.h"

// hc_pre is four steps (op_hc_pre): the norm below; the two dense projections (down, and the injection weights) on the shared 8-bit `lin` kernel, which
// spreads the weights over every compute unit (one block a token read the 8.4 MB of weights through one CU: 0.8 ms a decode launch, 80 of them a step); the
// small element-wise hc_s; and the up projection with the mix (hc_upmix). Every rounding point is the module's: a projection's output is a bf16 tensor, accumulated in f32.
struct HcNormArgs {
  const uint16_t *x, *nw;   // x [M][hc*H]; nw [hc*H]
  uint16_t *n;              // [M][hc*H]
  int M, H, hc;
  float eps;
};

// RMSNorm of each stream: mean of squares in f32, then (x * rsqrt) * (1 + w), rounded to bf16 like the module's type_as. One block a token.
extern "C" __global__ __launch_bounds__(256) void hc_norm(HcNormArgs a) {
  __shared__ float red[8][8];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const long HH = (long)a.hc * a.H;
  const uint16_t *x = a.x + m * HH;
  for (int g = 0; g < a.hc; g++) {
    float ss = 0.f;
    for (int i = tid; i < a.H; i += 256) { const float v = bf2f(x[g * a.H + i]); ss += v * v; }
    ss = wsum(ss);
    if (!lane) red[g][wave] = ss;
  }
  __syncthreads();
  for (int g = 0; g < a.hc; g++) {
    float ss = 0.f;
    for (int w = 0; w < 8; w++) ss += red[g][w];
    const float inv = rsqrtf(ss / (float)a.H + a.eps);
    for (int i = tid; i < a.H; i += 256) {
      const long k = (long)g * a.H + i;
      a.n[m * HH + k] = f2bf(bf2f(x[k]) * inv * (1.0f + bf2f(a.nw[k])));
    }
  }
}

struct HcSArgs {
  uint16_t *d;      // [M][ld]: the down projection (R columns) and the injection projection (hc columns after them), bf16; the first R become s
  uint16_t *inj;    // [M][hc] or NULL
  int M, R, hc, ld;
};

// s = silu(down(n) / hc); inj = 2 * sigmoid(inject(n) / hc)
extern "C" __global__ __launch_bounds__(256) void hc_s(HcSArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  const int w = a.R + (a.inj ? a.hc : 0);
  if (i >= (long)a.M * w) return;
  const long m = i / w;
  const int j = (int)(i % w);
  const float t = rbf(bf2f(a.d[m * a.ld + j]) / (float)a.hc);
  if (j < a.R) a.d[m * a.ld + j] = f2bf(t / (1.0f + expf(-t)));
  else a.inj[m * a.hc + (j - a.R)] = f2bf(2.0f * rbf(1.0f / (1.0f + expf(-t))));
}

// common.h's rounding without its branch: for a NaN f2bf's early return compiled to a branch (exec-mask save and restore) at every element of
// hc_upmix's mix, and so did a select; the mask gives the same bits for every input.
__device__ __forceinline__ uint32_t hc_bfbits(float f) {
  const uint32_t u = __float_as_uint(f), nan = 0u - (uint32_t)((u & 0x7fffffffu) > 0x7f800000u);   // a mask, so no branch either
  return (((u & 0xffff0000u) | 0x400000u) & nan) | (((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u) & ~nan);
}
__device__ __forceinline__ float hc_rbf(float f) { return __uint_as_float(hc_bfbits(f)); }
// rbf(1 / (1 + expf(-x))) for a bf16 x, as v_exp and v_rcp: the bits of the IEEE division of expf's result for all 65,536 bf16 inputs (checked
// exhaustively on the R9700; NaN included). The 2^-64 scaling keeps v_rcp out of the denormals it flushes (x near -88, results below 2^-126);
// without it 3 inputs differed. The division as written compiled to v_div_scale / v_div_fmas / v_div_fixup, even as __fdividef.
__device__ __forceinline__ float hc_sigmoid_bf(float x) {
  return hc_rbf(__builtin_amdgcn_rcpf((1.0f + __expf(-x)) * 0x1p-64f) * 0x1p-64f);
}

struct HcUpMixArgs {
  const uint16_t *d;            // [M][ld]: s in its first R columns
  const void *up;               // [hc*H][R]: int8 codes with up_s [hc*H][R / 128]
  const uint16_t *n;            // [M][hc*H]: the normed stream; with inv, the stream itself (hc_post_norm's out)
  uint16_t *mixed;              // [M][H]
  int M, H, hc, R, ld;
  const float *up_s;
  const float *inv;             // NULL, or [M][hc]: the streams' inverse RMS, and nw their norm weight [hc*H]: n is formed here, bit for bit hc_post_norm's
  const uint16_t *nw;
};

typedef __bf16 hb_bf8 __attribute__((ext_vector_type(8)));
typedef float hb_f8 __attribute__((ext_vector_type(8)));
typedef unsigned hb_u4 __attribute__((ext_vector_type(4)));

// 8 int8 codes -> 8 bf16 (exact: |q| <= 127 has at most 7 significant bits)
__device__ __forceinline__ hb_u4 hc_widen8(uint2 c) {
  hb_u4 o;
  const uint32_t v[2] = {c.x, c.y};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t w = v[i >> 1] >> (16 * (i & 1));
    const uint32_t lo = __float_as_uint((float)(int8_t)(w & 0xff)) >> 16, hi = __float_as_uint((float)(int8_t)(w >> 8)) >> 16;
    o[i] = lo | hi << 16;
  }
  return o;
}
// a lane's 8 products of int8 codes (two words) with 8 floats, summed in order: the 8-bit kernels' part of a 128-group, scaled before it joins a total
__device__ __forceinline__ float hc_dot8(uint32_t c0, uint32_t c1, const float *v) {
  const uint32_t c[2] = {c0, c1};
  float p = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) p += (float)(int8_t)(c[i >> 2] >> (8 * (i & 3))) * v[i];
  return p;
}

// The up projection u = s up^T and mixed[d] = mean over streams of sigmoid(u)[stream, d] * n[stream, d] in one kernel: u (16 KiB a token) is never
// stored. A wave takes 16 rows x 16 features x the hc = 4 streams (one 16-column tile a stream, so a lane holds all four streams of its feature) and
// forms each u exactly as layers/kernels/lin.hip does (chunks of 128 k, a chunk 8 WMMA steps from zero added to a total that starts at zero, the same
// lane / k assignment), so u and mixed are the bits of `lin` followed by a separate mix. The block's 64 rows of `up` (all R = 256 k, 32 KiB) go to LDS
// once for 512 rows of s (four passes of its 8 waves; at M = 2,048 in a prefill-shaped sequence, 256 rows 191 us against 176, 128 rows 262, 1,024
// rows 194). A pass issues its 32 n loads with no branch before the mix (with the row check as a `break` they went one row at a time: 269 against
// 214 us; issued before the WMMAs instead, 297 us). The sigmoid takes __expf and __fdividef: its input is a bf16 value, and for all 65,536 of them
// the bf16-rounded result equals expf's with the IEEE division (checked exhaustively on the R9700): 191 -> 176 us. W straight from global memory
// ran 193 us against 153 (old layout); the chunk loop stays rolled: unrolled, the compiler hoists all 64 LDS reads (256 VGPRs, spills, 307 us).
// Streams in the B operand instead (u transposed, 16-byte n and mixed accesses) ran 218 us against 153.
// grid (ceil(M / UPMIX_ROWS), H / 16), 256 threads.
// `up` is 8-bit: the codes are widened to bf16 in LDS and each 128-k chunk's sum takes its scale before it joins the total, as lin_small_q8 does;
// a lane's column is one row of `up`, so a scale is a lane's own.
#define UPMIX_ROWS 512
extern "C" __global__ __launch_bounds__(256) void hc_upmix(HcUpMixArgs a) {
#pragma clang fp contract(off)
  __shared__ hb_u4 sw[64 * 33];   // row 16 g + i: up row g * H + f0 + i, 32 16-byte units, padded to 33 (16 rows of one lane half on distinct banks)
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, ln = lane & 15, lg = lane >> 4;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int u = tid + 256 * j, r = u >> 5;
    const long e = ((long)(r >> 4) * a.H + blockIdx.y * 16 + (r & 15)) * a.R + 8 * (u & 31);
    sw[r * 33 + (u & 31)] = hc_widen8(*reinterpret_cast<const uint2 *>((const uint8_t *)a.up + e));
  }
  __syncthreads();
  const int f = blockIdx.y * 16 + ln;
  float sc[4][2];   // the scales of this lane's 4 rows of `up` (one a stream), R = 256 = 2 chunks
#pragma unroll
  for (int g = 0; g < 4; g++)
#pragma unroll
    for (int c = 0; c < 2; c++) sc[g][c] = a.up_s[((long)g * a.H + f) * 2 + c];
  const long HH = 4L * a.H, end = min((long)a.M, (long)(blockIdx.x + 1) * UPMIX_ROWS);
  uint16_t nw4[4];   // the lane's feature of each stream's norm weight (fused norm only)
#pragma unroll
  for (int g = 0; g < 4; g++) nw4[g] = a.inv ? a.nw[(long)g * a.H + f] : 0;
  for (long row0 = (long)blockIdx.x * UPMIX_ROWS + wave * 16; row0 < end; row0 += 128) {
    const uint16_t *xr = a.d + min(row0 + ln, (long)a.M - 1) * a.ld;   // rows past the edge read a valid row; their outputs are dropped
    hb_f8 acc[4];
#pragma unroll
    for (int g = 0; g < 4; g++) acc[g] = hb_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int c = 0; c < 2; c++) {
      hb_u4 x[8];
#pragma unroll
      for (int s = 0; s < 8; s++) x[s] = *reinterpret_cast<const hb_u4 *>(xr + 128 * c + 64 * lg + 8 * s);
#pragma unroll
      for (int g = 0; g < 4; g++) {
        hb_f8 part = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < 8; s++)
          part = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(hb_bf8, x[s]),
                                                                   __builtin_bit_cast(hb_bf8, sw[(16 * g + ln) * 33 + 16 * c + 8 * lg + s]), part);
        acc[g] += part * sc[g][c];
      }
    }
    uint16_t nv[8][4];
#pragma unroll
    for (int e = 0; e < 8; e++)
#pragma unroll
      for (int g = 0; g < 4; g++) nv[e][g] = a.n[min(row0 + 8 * lg + e, (long)a.M - 1) * HH + (long)g * a.H + f];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const long m = row0 + 8 * lg + e;
      float sum = 0.f;
      float4 iv = {1.f, 1.f, 1.f, 1.f};
      if (a.inv) iv = *reinterpret_cast<const float4 *>(a.inv + min(m, (long)a.M - 1) * 4);
#pragma unroll
      for (int g = 0; g < 4; g++) {
        const float nf = a.inv ? hc_rbf(bf2f(nv[e][g]) * (&iv.x)[g] * (1.0f + bf2f(nw4[g]))) : bf2f(nv[e][g]);
        sum += hc_rbf(hc_sigmoid_bf(hc_rbf(acc[g][e])) * nf);
      }
      if (m < a.M) a.mixed[m * a.H + f] = (uint16_t)(hc_bfbits(sum / 4.0f) >> 16);
    }
  }
}

// Few tokens (decode, verify: M <= 16) take two kernels instead of the five above: the dense projections of one token are 8 MB of weights, which must be spread over
// every compute unit, and a launch costs more than the work in it.
//   hc_dn: a block takes 2 x DN_ROWS weight rows of [down ; inject], a wave a stream of them, the norm formed on the fly -> s = silu(down / hc) [M][R + 8] bf16,
//             inj = 2 sigmoid(inject / hc) and the streams' inverse RMS (block 0)
//   hc_up: a wave a feature: the hc rows of `up` for it, the sigmoid, the products with the normed streams (recomputed from x and inv)
// More rows (a verify step, below hc_up) take hc_rms, hc_dnn and hc_upn, which give each row these two kernels' bits: the verify's rows
// must be the decode step's.
struct HcDnArgs {
  const uint16_t *x, *nw;
  const void *down, *inj_w; // int8 codes with down_s / inj_s [rows][hc*H / 128]
  uint16_t *d;              // [M][R + 8]: s = silu(down / hc) (hc_s's roundings)
  float *inv;               // [M][hc]
  int M, H, hc, R;
  float eps;
  uint16_t *inj;            // [M][hc] = 2 sigmoid(inject / hc), with inj_w
  uint16_t *n;              // hc_rms's output, hc_dnn's input: [M][hc * H] normed
  const float *down_s, *inj_s;
};

#define DN_ROWS 2
// A lane's weights of DN_ROWS rows of [down ; inject] for its stream g: DN_K words of 8 (features lane * 8 + k * 256), 8 codes in .x and .y with sc
// the scale of their 128-group (g * 16 + 2 k + lane / 16 of the row)
__device__ __forceinline__ void hc_dn_load(const HcDnArgs &a, int r0, int nr, int g, int lane, uint4 (*wq)[DN_K], float (*sc)[DN_K]) {
  const long HH = 4L * DN_H;
#pragma unroll
  for (int j = 0; j < DN_ROWS; j++) {
    const int row = min(r0 + j, nr - 1);
    const long off = (row < a.R ? (long)row : (long)(row - a.R)) * HH + (long)g * DN_H;
    const uint8_t *w = (const uint8_t *)(row < a.R ? a.down : a.inj_w) + off;
    const float *s = (row < a.R ? a.down_s : a.inj_s) + off / 128 + lane / 16;
#pragma unroll
    for (int k = 0; k < DN_K; k++) {
      const uint2 c = *(const uint2 *)(w + lane * 8 + k * 256);
      wq[j][k] = uint4{c.x, c.y, 0, 0};
      sc[j][k] = s[2 * k];
    }
  }
}
// a lane's contribution of one word k of a weight row to its total, on the 8 normed values nn: a 128-group's part, scaled before it joins the total
__device__ __forceinline__ void hc_dn_acc(float &acc, uint4 w, float sc, const float *nn) { acc += hc_dot8(w.x, w.y, nn) * sc; }

// A wave owns one stream (H features: hc == 4 streams, a block 2 row pairs x 4 streams) and DN_ROWS weight rows: it forms its stream's inverse RMS itself (the two
// halves' wave sums in hc_norm's order) and normalises its x on the fly, so the 8 waves of a block share no LDS. Each block redoing the whole norm into 32 KiB of
// LDS held two blocks a CU (130 blocks of one row pair: 15 us a call, 81 calls a step). Every product and sum is in the old order: the same bits.
// A lane's 8 weights of a k step are 8 bytes of one 128-group, so their sum takes the group's scale before it joins the lane's total.
extern "C" __global__ __launch_bounds__(256) void hc_dn(HcDnArgs a) {
  __shared__ float part[8][DN_ROWS];
  const int m = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, g = wave & 3;
  const long HH = 4L * DN_H;
  const uint16_t *x = a.x + m * HH + (long)g * DN_H, *nw = a.nw + (long)g * DN_H;
  const int nr = a.R + (a.inj_w ? 4 : 0), r0 = (2 * blockIdx.x + (wave >> 2)) * DN_ROWS;
  uint4 wq[DN_ROWS][DN_K], xq[DN_K], nq[DN_K];   // issued together: a dependent load an iteration left the loop bound by latency (15.6 us a call)
  float sc[DN_ROWS][DN_K];
  hc_dn_load(a, r0, nr, g, lane, wq, sc);
#pragma unroll
  for (int k = 0; k < DN_K; k++) {
    xq[k] = *(const uint4 *)(x + lane * 8 + k * 256);
    nq[k] = *(const uint4 *)(nw + lane * 8 + k * 256);
  }
  const float inv = hc_inv(xq, a.eps);
  if (!blockIdx.x && wave < 4 && !lane) a.inv[m * 4 + g] = inv;
  float acc[DN_ROWS] = {};
#pragma unroll
  for (int k = 0; k < DN_K; k++) {
    const uint32_t xv[4] = {xq[k].x, xq[k].y, xq[k].z, xq[k].w}, wv[4] = {nq[k].x, nq[k].y, nq[k].z, nq[k].w};
    float nn[8];
    hc_nn(xv, wv, inv, nn);
#pragma unroll
    for (int j = 0; j < DN_ROWS; j++) hc_dn_acc(acc[j], wq[j][k], sc[j][k], nn);
  }
#pragma unroll
  for (int j = 0; j < DN_ROWS; j++) {
    const float s = wsum(acc[j]);
    if (!lane) part[wave][j] = s;
  }
  __syncthreads();
  if (tid < 2 * DN_ROWS) {
    const int pr = tid / DN_ROWS, j = tid % DN_ROWS, row = (2 * blockIdx.x + pr) * DN_ROWS + j;
    if (row < nr) {   // the activation here, once a row: hc_up's 2,048 waves each formed all 256
      const float t = rbf(rbf(part[4 * pr][j] + part[4 * pr + 1][j] + part[4 * pr + 2][j] + part[4 * pr + 3][j]) / 4.0f);
      if (row < a.R) a.d[(long)m * (a.R + 8) + row] = f2bf(t / (1.0f + expf(-t)));
      else a.inj[m * 4 + row - a.R] = f2bf(2.0f * rbf(1.0f / (1.0f + expf(-t))));
    }
  }
}

// More than one row (a verify step): hc_dn's blocks would each redo the norm of every row (four fifths of its instructions: 25 us a call at 16 rows,
// bound by the ALU), so hc_rms norms each row once into n [M][hc * H], and hc_dnn and hc_upn read it. A wave a stream, a block a row.
// Most sites take the norm from what wrote the stream (hc_post_rms, moe.hip's combine_rms: op_hc_pre's normed); this runs at the rest.
extern "C" __global__ __launch_bounds__(128) void hc_rms(HcDnArgs a) {
  const int m = blockIdx.x, lane = threadIdx.x & 31, g = threadIdx.x >> 5;
  const long o = m * 4L * DN_H + (long)g * DN_H;
  uint4 xq[DN_K], nq[DN_K];
#pragma unroll
  for (int k = 0; k < DN_K; k++) {
    xq[k] = *(const uint4 *)(a.x + o + lane * 8 + k * 256);
    nq[k] = *(const uint4 *)(a.nw + (long)g * DN_H + lane * 8 + k * 256);
  }
  const float inv = hc_inv(xq, a.eps);
#pragma unroll
  for (int k = 0; k < DN_K; k++) *(uint4 *)(a.n + o + lane * 8 + k * 256) = hc_nword(xq[k], nq[k], inv);
}

// hc_dn on hc_rms's n: a block keeps its weight rows in registers for DNN_MB rows of n, all loaded before the first product (a row's load
// waited on in turn, or a block a row with four rounds of waves, left it bound by latency: 17-20 us at 16 rows, 13.4 so). Each row is summed in
// hc_dn's order.
#define DNN_MB 2   // ops.c's
extern "C" __global__ __launch_bounds__(256) void hc_dnn(HcDnArgs a) {
  __shared__ float part[DNN_MB][8][DN_ROWS];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, g = wave & 3, m0 = blockIdx.y * DNN_MB;
  const long HH = 4L * DN_H;
  const int nr = a.R + (a.inj_w ? 4 : 0), r0 = (2 * blockIdx.x + (wave >> 2)) * DN_ROWS;
  uint4 wq[DN_ROWS][DN_K], nq[DNN_MB][DN_K];
  float sc[DN_ROWS][DN_K];
  hc_dn_load(a, r0, nr, g, lane, wq, sc);
#pragma unroll
  for (int i = 0; i < DNN_MB; i++) {
    const uint16_t *n = a.n + min(m0 + i, a.M - 1) * HH + (long)g * DN_H;
#pragma unroll
    for (int k = 0; k < DN_K; k++) nq[i][k] = *(const uint4 *)(n + lane * 8 + k * 256);
  }
#pragma unroll
  for (int i = 0; i < DNN_MB; i++) {
    float acc[DN_ROWS] = {};
#pragma unroll
    for (int k = 0; k < DN_K; k++) {
      const uint32_t nv[4] = {nq[i][k].x, nq[i][k].y, nq[i][k].z, nq[i][k].w};
      float nn[8];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        nn[2 * q] = __uint_as_float(nv[q] << 16);
        nn[2 * q + 1] = __uint_as_float(nv[q] & 0xffff0000u);
      }
#pragma unroll
      for (int j = 0; j < DN_ROWS; j++) hc_dn_acc(acc[j], wq[j][k], sc[j][k], nn);
    }
#pragma unroll
    for (int j = 0; j < DN_ROWS; j++) {
      const float s = wsum(acc[j]);
      if (!lane) part[i][wave][j] = s;
    }
  }
  __syncthreads();
  if (tid < DNN_MB * 2 * DN_ROWS) {
    const int i = tid / (2 * DN_ROWS), pr = tid / DN_ROWS % 2, j = tid % DN_ROWS, row = (2 * blockIdx.x + pr) * DN_ROWS + j, m = m0 + i;
    if (row < nr && m < a.M) {
      const float t = rbf(rbf(part[i][4 * pr][j] + part[i][4 * pr + 1][j] + part[i][4 * pr + 2][j] + part[i][4 * pr + 3][j]) / 4.0f);
      if (row < a.R) a.d[(long)m * (a.R + 8) + row] = f2bf(t / (1.0f + expf(-t)));
      else a.inj[m * 4 + row - a.R] = f2bf(2.0f * rbf(1.0f / (1.0f + expf(-t))));
    }
  }
}

struct HcUpArgs {
  const uint16_t *x, *nw;
  const void *up;           // [hc*H][R]: int8 codes with up_s [hc*H][R / 128]
  const uint16_t *s;        // [M][R + 8]: hc_dn's activations
  const float *inv;
  uint16_t *mixed;          // [M][H]
  int M, H, hc, R;
  const float *up_s;
};

// A lane's 8 k of a row are in one 128-group (R = 256: lanes 0-15 the first, 16-31 the second), so its sum takes that scale before the wave sum
extern "C" __global__ __launch_bounds__(256) void hc_up(HcUpArgs a) {
  const int m = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const long HH = (long)a.hc * a.H, ld = a.R + 8;
  const int d = blockIdx.x * 8 + wave;
  if (d >= a.H) return;
  float sv[8];   // the lane's 8 k of s
  {
    const uint4 u = *(const uint4 *)(a.s + m * ld + lane * 8);
    const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 8; i++) sv[i] = __uint_as_float(i & 1 ? v[i >> 1] & 0xffff0000u : v[i >> 1] << 16);
  }
  uint4 q[4];   // the four streams' rows of `up` and their normed-stream inputs loaded together (hc == 4), before the reductions wait on them
  float xs[4], ns[4], is[4], sc[4];
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const long row = (long)g * a.H + d;
    const uint2 c = *(const uint2 *)((const uint8_t *)a.up + row * a.R + lane * 8);
    q[g] = uint4{c.x, c.y, 0, 0};
    sc[g] = a.up_s[row * (a.R / 128) + lane / 16];
    xs[g] = bf2f(a.x[m * HH + (long)g * a.H + d]);
    ns[g] = bf2f(a.nw[(long)g * a.H + d]);
    is[g] = a.inv[m * a.hc + g];
  }
  float sum = 0.f;
#pragma unroll
  for (int g = 0; g < 4; g++) {
    float acc = 0.f;
    hc_dn_acc(acc, q[g], sc[g], sv);
    const float u = rbf(wsum(acc));
    const float nv = rbf(xs[g] * is[g] * (1.0f + ns[g]));
    sum += rbf(rbf(1.0f / (1.0f + expf(-u))) * nv);
  }
  if (!lane) a.mixed[(long)m * a.H + d] = f2bf(sum / (float)a.hc);
}

// hc_up for more than one row, on hc_rms's n (x here): a block is 32 features of UPN_MB rows, a wave a stream, a lane a feature. hc_up spends
// a wave on each 256-long dot (8 products a lane, then five shuffle steps): at 16 rows ~8M wave instructions, 30-40 us bound by the ALU. Here a lane
// forms the 32 lane partials of hc_up's wave in turn and adds them in wsum's butterfly order (lane 0's: every lane of the butterfly holds the same
// bits), so a row is hc_up's, bit for bit; s is the block's row, uniform, so it comes from scalar loads. 2 rows a block: 4 ran 18.6 us at 16 rows
// and 12.4 at 2, 2 ran 18.2 and 7.1, 1 ran 33 and 6.2.
#define UPN_MB 2   // ops.c's
extern "C" __global__ __launch_bounds__(128) void hc_upn(HcUpArgs a) {
  __shared__ float t[4][UPN_MB][32];
  const int lane = threadIdx.x & 31, g = threadIdx.x >> 5, d = blockIdx.x * 32 + lane, m0 = blockIdx.y * UPN_MB;
  const long HH = 4L * a.H, ld = a.R + 8, row = (long)g * a.H + d;
  const float sc0 = a.up_s[row * 2], sc1 = a.up_s[row * 2 + 1];   // lane partials l and l + 16 are in the row's first and second 128-group
  float q[UPN_MB][16];   // the butterfly's first level: lane partials l and l + 16
#pragma unroll 4
  for (int l = 0; l < 16; l++) {
    const uint8_t *w = (const uint8_t *)a.up + row * a.R;
    const uint2 c0 = *(const uint2 *)(w + l * 8), c1 = *(const uint2 *)(w + (l + 16) * 8);
    const uint4 w0 = uint4{c0.x, c0.y, 0, 0}, w1 = uint4{c1.x, c1.y, 0, 0};
#pragma unroll
    for (int i = 0; i < UPN_MB; i++) {
      const uint32_t *sr = (const uint32_t *)(a.s + min(m0 + i, a.M - 1) * ld);
      float s0[8], s1[8];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint32_t u0 = sr[l * 4 + k], u1 = sr[(l + 16) * 4 + k];
        s0[2 * k] = __uint_as_float(u0 << 16);
        s0[2 * k + 1] = __uint_as_float(u0 & 0xffff0000u);
        s1[2 * k] = __uint_as_float(u1 << 16);
        s1[2 * k + 1] = __uint_as_float(u1 & 0xffff0000u);
      }
      float p0 = 0.f, p1 = 0.f;
      hc_dn_acc(p0, w0, sc0, s0);
      hc_dn_acc(p1, w1, sc1, s1);
      q[i][l] = p0 + p1;
    }
  }
#pragma unroll
  for (int i = 0; i < UPN_MB; i++) {
#pragma unroll
    for (int o = 8; o; o >>= 1)
#pragma unroll
      for (int l = 0; l < o; l++) q[i][l] = q[i][l] + q[i][l + o];
    const int m = min(m0 + i, a.M - 1);
    const float u = rbf(q[i][0]), nv = bf2f(a.x[m * HH + (long)g * a.H + d]);
    t[g][i][lane] = rbf(rbf(1.0f / (1.0f + expf(-u))) * nv);
  }
  __syncthreads();
  for (int i = g; i < UPN_MB && m0 + i < a.M; i += 4) {   // the streams' terms summed in hc_up's order
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) sum += t[k][i][lane];
    a.mixed[(long)(m0 + i) * a.H + d] = f2bf(sum / 4.0f);
  }
}

struct HcPostArgs {
  const uint16_t *x, *y, *inj;   // x [M][hc*H]; y [M][H]; inj [M][hc]
  uint16_t *out;                 // [M][hc*H]
  int M, H, hc;
  const uint16_t *nw;            // with n: the next hc_pre's norm weight [hc*H]
  uint16_t *n;                   // NULL, or [M][hc*H]: the RMSNorm of out, as hc_norm makes it
  float eps;
  int8_t *xq;                    // with n (hc_post_norm): n's int8 codes [M][hc*H] and scales xs [M][hc*H / 128], lin_xq's
  float *xs;
  float *inv;                    // with xq: instead of n, the streams' inverse RMS [M][hc] (hc_upmix forms n from out itself); n is not written
};

__device__ __forceinline__ uint16_t post1(const HcPostArgs &a, long m, long k) {
  const long i = m * a.hc * a.H + k;
  return f2bf(bf2f(a.x[i]) + rbf(bf2f(a.y[m * a.H + k % a.H]) * bf2f(a.inj[m * a.hc + k / a.H])));
}

extern "C" __global__ __launch_bounds__(256) void hc_post(HcPostArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x, HH = (long)a.hc * a.H;
  if (i >= a.M * HH) return;
  a.out[i] = post1(a, i / HH, i % HH);
}

// hc_post with the next hc_pre's norm (a post is always followed by a pre, save where the n-gram layer adds to the stream between them): the
// stream is written once and not read back by hc_norm (16 KiB a token). One block a token; the sums run in hc_norm's order, so n is the same bits.
// Prefill shape only (hc = 4, H = 2,048: op_hc_post checks): a thread takes 8 features of each stream with 16-byte accesses and keeps its out
// values in registers for the norm; the sums of squares still run over hc_norm's elements (thread t: features t, t + 256, ..., in order), read
// back from a bf16 copy in LDS, so n is the same bits. With a 2-byte access a feature and out read back from memory it ran 228 us at M = 2,048.
#define PN_H 2048
extern "C" __global__ __launch_bounds__(256) void hc_post_norm(HcPostArgs a) {
  __shared__ float red[4][8];
  __shared__ uint16_t ob[4 * PN_H];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const long HH = 4L * PN_H;
  typedef unsigned short pn_u8 __attribute__((ext_vector_type(8)));
  const pn_u8 yv = *reinterpret_cast<const pn_u8 *>(a.y + (long)m * PN_H + 8 * tid);
  pn_u8 o[4];
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const long k0 = (long)g * PN_H + 8 * tid;
    const pn_u8 xv = *reinterpret_cast<const pn_u8 *>(a.x + m * HH + k0);
    const float in = bf2f(a.inj[m * 4 + g]);
#pragma unroll
    for (int e = 0; e < 8; e++) o[g][e] = f2bf(bf2f(xv[e]) + rbf(bf2f(yv[e]) * in));
    *reinterpret_cast<pn_u8 *>(a.out + m * HH + k0) = o[g];
    *reinterpret_cast<pn_u8 *>(ob + k0) = o[g];
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < 4; g++) {
    float ss = 0.f;
    for (int i = tid; i < PN_H; i += 256) {
      const float v = bf2f(ob[g * PN_H + i]);
      ss += v * v;
    }
    ss = wsum(ss);
    if (!lane) red[g][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (int g = 0; g < 4; g++) {
    float ss = 0.f;
    for (int w = 0; w < 8; w++) ss += red[g][w];
    const float inv = rsqrtf(ss / (float)PN_H + a.eps);
    const long k0 = (long)g * PN_H + 8 * tid;
    const pn_u8 wv = *reinterpret_cast<const pn_u8 *>(a.nw + k0);
    pn_u8 nv;
#pragma unroll
    for (int e = 0; e < 8; e++) nv[e] = f2bf(bf2f(o[g][e]) * inv * (1.0f + bf2f(wv[e])));
    if (a.inv) { if (!tid) a.inv[m * 4 + g] = inv; } else *reinterpret_cast<pn_u8 *>(a.n + m * HH + k0) = nv;
    if (a.xq) {   // lin_xq of n: a group of 128 features is 16 lanes' 8, its largest |value| exact whatever the order
      float f[8], am = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) { f[e] = bf2f(nv[e]); am = fmaxf(am, fabsf(f[e])); }
#pragma unroll
      for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, 32));
      const float qi = xq_inv(am);
      uint2 c;
      c.x = xq_pack(xq_byte(f[0], qi), xq_byte(f[1], qi), xq_byte(f[2], qi), xq_byte(f[3], qi));
      c.y = xq_pack(xq_byte(f[4], qi), xq_byte(f[5], qi), xq_byte(f[6], qi), xq_byte(f[7], qi));
      *reinterpret_cast<uint2 *>(a.xq + m * HH + k0) = c;
      if (!(lane & 15)) a.xs[m * (HH / 128) + k0 / 128] = am / 127.f;
    }
  }
}

// 2 to 16 rows (a verify step): hc_post with the norm hc_rms would make of out next (hc_half / hc_nword on the same words: the same bits),
// which saves that launch at 40 of a step's 81 pre sites. A block a row; wave w takes stream w & 3 over half (w >> 2) of hc_rms's words, and the
// two halves' wave sums meet in LDS (a wave a whole stream, 4 waves a block: 7.8 us at 16 rows).
extern "C" __global__ __launch_bounds__(256) void hc_post_rms(HcPostArgs a) {
  __shared__ float red[2][4];
  const int m = blockIdx.x, lane = threadIdx.x & 31, g = (threadIdx.x >> 5) & 3, h = threadIdx.x >> 7;
  const long o = m * 4L * DN_H + (long)g * DN_H;
  const float in = bf2f(a.inj[m * 4 + g]);
  uint4 xq[DN_K / 2], yq[DN_K / 2], nq[DN_K / 2];
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) {
    const int f = lane * 8 + (h * DN_K / 2 + k) * 256;
    xq[k] = *(const uint4 *)(a.x + o + f);
    yq[k] = *(const uint4 *)(a.y + (long)m * DN_H + f);
    nq[k] = *(const uint4 *)(a.nw + (long)g * DN_H + f);
  }
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) {
    xq[k] = hc_pword(xq[k], yq[k], in);
    *(uint4 *)(a.out + o + lane * 8 + (h * DN_K / 2 + k) * 256) = xq[k];
  }
  const float ss = wsum(hc_half(xq));
  if (!lane) red[h][g] = ss;
  __syncthreads();
  const float inv = hc_rsq(red[0][g], red[1][g], a.eps);
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) *(uint4 *)(a.n + o + lane * 8 + (h * DN_K / 2 + k) * 256) = hc_nword(xq[k], nq[k], inv);
}
