// The small per-token operations of an Inkling layer, each with the reference's rounding points (transformers'
// modeling_inkling2_loop.py: what it computes in f32, where it rounds to bf16). Tensors are row-major; "bf16 or f32" inputs
// and outputs take a flag.
#include "formats.h"

__device__ __forceinline__ float ld(const void *p, long i, int f32) {
  return f32 ? ((const float *)p)[i] : bf2f(((const uint16_t *)p)[i]);
}
__device__ __forceinline__ void st(void *p, long i, float v, int f32) {
  if (f32) ((float *)p)[i] = v;
  else ((uint16_t *)p)[i] = f2bf(v);
}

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

// ---------------------------------------------------------------------------------------------------------------- norms
struct NormArgs {
  const void *x;          // [M][ldx]
  const uint16_t *w;      // [H] bf16 weight, NULL: unweighted
  void *y;                // [M][ldy]
  const int *ids;         // embedding lookup: x is the table, row ids[m]
  long ldx, ldy;
  int M, H, xf32, yf32;
  float eps;
  const void *x2;         // a second input [M][ldx] (same type): output row 2m is x's row m, 2m + 1 is x2's (M counts the output rows); NULL: none
};

// RMSNorm (Inkling2LoopRMSNorm / UnweightedRMSNorm): f32 x * rsqrt(mean(x^2) + eps), times the weight, rounded once to the
// output type. One block per row; H <= 256 * 16.
extern "C" __global__ __launch_bounds__(256) void norm(NormArgs a) {
  __shared__ float tmp[8];
  const long row = a.ids ? a.ids[blockIdx.x] : a.x2 ? blockIdx.x >> 1 : blockIdx.x;
  const void *x = a.x2 && (blockIdx.x & 1) ? a.x2 : a.x;
  float v[16], ss = 0;
  int n = 0;
  for (int i = threadIdx.x; i < a.H; i += 256, n++) {
    v[n] = ld(x, row * a.ldx + i, a.xf32);
    ss += v[n] * v[n];
  }
  const float r = rsqrtf(bsum(ss, tmp) / (float)a.H + a.eps);
  n = 0;
  for (int i = threadIdx.x; i < a.H; i += 256, n++) {
    float o = v[n] * r;
    if (a.w) o = bf2f(a.w[i]) * o;
    st(a.y, (long)blockIdx.x * a.ldy + i, o, a.yf32);
  }
}

// ---------------------------------------------------------------------------------------------------------------- L2 clip
struct ClipArgs {
  const uint16_t *x;      // [rows][D] bf16, rows = tokens * heads
  const uint16_t *scale;  // [heads][D] bf16 (the learned scale; NULL: none)
  uint16_t *y;
  int rows, heads, D, pos0, logscale;
  float thr, alpha, nfloor;
  const int *dpos;        // the first position on the device instead of pos0 (a recorded step); NULL: pos0
};

// (Log)ScaledL2Clip / L2Clip: x * scale, scaled down to norm thr when longer, rounded to bf16; with logscale, then times
// tau = 1 + alpha * log(max((pos + 1) / nfloor, 1)) and rounded again. One wave per row (D <= 128).
extern "C" __global__ __launch_bounds__(256) void clip(ClipArgs a) {
  const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= a.rows) return;
  const int h = row % a.heads;
  float v[4], ss = 0;
  for (int i = 0; i < 4; i++) {
    const int d = lane + 32 * i;
    v[i] = 0;
    if (d < a.D) {
      v[i] = bf2f(a.x[(long)row * a.D + d]);
      if (a.scale) v[i] *= bf2f(a.scale[h * a.D + d]);
      ss += v[i] * v[i];
    }
  }
  const float f = fminf(a.thr / (sqrtf(wsum(ss)) + 1e-6f), 1.0f);
  float tau = 1.0f;
  if (a.logscale) tau = 1.0f + a.alpha * logf(fmaxf((float)((a.dpos ? *a.dpos : a.pos0) + row / a.heads + 1) / a.nfloor, 1.0f));
  for (int i = 0; i < 4; i++) {
    const int d = lane + 32 * i;
    if (d >= a.D) continue;
    float o = rbf(v[i] * f);
    if (a.logscale) o = rbf(o * tau);
    a.y[(long)row * a.D + d] = f2bf(o);
  }
}

// ---------------------------------------------------------------------------------------------------------------- convolutions
struct ConvArgs {
  const uint16_t *x;      // [M][C] bf16 (row stride ldx)
  const uint16_t *w;      // static: [C][4] taps, oldest first (conv1d weight); dynamic: [4][C], index = backward distance
  const uint16_t *dyn;    // dynamic only: [M][heads * 4] per-token taps (bf16), index = backward distance
  float *state;           // [3][C]: the last three inputs before this chunk, oldest first; updated
  uint16_t *y;            // [M][C] bf16
  long ldx;
  int M, C, hd;           // hd: channels per head of the dynamic taps (0: static convolution)
  float *save;            // optional [3 + M][C]: the old state, then the chunk's inputs (f32): the state after any n <= M tokens is rows n .. n + 2
};

// Inkling2LoopShortConvolution (static): y = (conv(x) + x) / sqrt(5), conv over the current and three previous inputs.
// Inkling2LoopDynamicShortConvolution: y = (sum_lag x[t - lag] * (w[lag] + dyn[t][head][lag]) + x) / 3. Both in f32,
// rounded to bf16. An output depends on four inputs only, so a thread takes one channel of a segment of CONV_T tokens (grid
// (channels / 256, segments)); the three inputs before the chunk come from the state. The first segment's thread of a channel
// also writes the new state (the last three inputs, read from x), after it has read the old one: no other thread touches it.
#define CONV_T 16
template <bool SAVE>
__device__ __forceinline__ void conv_body(const ConvArgs &a) {
  const int c = blockIdx.x * 256 + threadIdx.x, t0 = blockIdx.y * CONV_T;
  if (c >= a.C) return;
  const int t1 = min(t0 + CONV_T, a.M);
  float h[3];   // x[t - 3], x[t - 2], x[t - 1]
#pragma unroll
  for (int j = 0; j < 3; j++) {
    const int t = t0 - 3 + j;
    h[j] = t >= 0 ? bf2f(a.x[(long)t * a.ldx + c]) : a.state[(3 + t) * a.C + c];
  }
  for (int t = t0; t < t1; t++) {
    const float x = bf2f(a.x[(long)t * a.ldx + c]);
    float o;
    if (!a.hd) {
      const uint16_t *w = a.w + (long)c * 4;
      o = bf2f(w[0]) * h[0] + bf2f(w[1]) * h[1] + bf2f(w[2]) * h[2] + bf2f(w[3]) * x;
      o = (o + x) / 2.2360679774997896f;
    } else {
      const uint16_t *d = a.dyn + (long)t * (a.C / a.hd) * 4 + (c / a.hd) * 4;
      o = x * (bf2f(a.w[c]) + bf2f(d[0])) + h[2] * (bf2f(a.w[a.C + c]) + bf2f(d[1])) + h[1] * (bf2f(a.w[2 * a.C + c]) + bf2f(d[2]))
          + h[0] * (bf2f(a.w[3 * a.C + c]) + bf2f(d[3]));
      o = (o + x) / 3.0f;
    }
    a.y[(long)t * a.C + c] = f2bf(o);
    h[0] = h[1];
    h[1] = h[2];
    h[2] = x;
  }
  if (t0 == 0) {   // the state after the chunk: x[M - 3 .. M - 1], the old state's tail where the chunk is shorter
    if (SAVE) {
      for (int j = 0; j < 3; j++) a.save[j * a.C + c] = a.state[j * a.C + c];
      for (int t = 0; t < a.M; t++) a.save[(3 + t) * a.C + c] = bf2f(a.x[(long)t * a.ldx + c]);
    }
    float n[3];
    for (int j = 0; j < 3; j++) {
      const int t = a.M - 3 + j;
      n[j] = t >= 0 ? bf2f(a.x[(long)t * a.ldx + c]) : a.state[(3 + t) * a.C + c];
    }
    for (int j = 0; j < 3; j++) a.state[j * a.C + c] = n[j];
  }
}

extern "C" __global__ __launch_bounds__(256) void conv(ConvArgs a) { conv_body<false>(a); }
// the same, also saving the old state and the inputs (a verify chunk's rollback): a variant of its own, so the plain kernel stays as it was
extern "C" __global__ __launch_bounds__(256) void conv_save(ConvArgs a) { conv_body<true>(a); }

// The states of every application's four convolutions after the first n tokens of a verified chunk, from the saves conv made:
// state rows j = save rows n + j. Layouts: state per application K [3][kd], V [3][kd], attention [3][h], MLP [3][h]; save the same
// with `rows` instead of 3. grid (ceil(max(kd, h) / 256), 4 convolutions, applications).
struct ConvRollArgs {
  float *state;
  const float *save;
  long sstride, vstride;   // floats per application
  int n, kd, h, rows;
};
extern "C" __global__ __launch_bounds__(256) void conv_roll(ConvRollArgs a) {
  const int k = blockIdx.y, C = k < 2 ? a.kd : a.h, c = blockIdx.x * 256 + threadIdx.x;
  if (c >= C) return;
  const long so = k == 0 ? 0 : k == 1 ? 3L * a.kd : k == 2 ? 6L * a.kd : 6L * a.kd + 3L * a.h;
  const long vo = k == 0 ? 0 : k == 1 ? (long)a.rows * a.kd : k == 2 ? 2L * a.rows * a.kd : 2L * a.rows * a.kd + (long)a.rows * a.h;
  float *st = a.state + blockIdx.z * a.sstride + so;
  const float *sv = a.save + blockIdx.z * a.vstride + vo;
  for (int j = 0; j < 3; j++) st[j * C + c] = sv[(long)(a.n + j) * C + c];
}

// ---------------------------------------------------------------------------------------------------------------- attention residual
#define MAXS 6
struct ResArgs {
  const void *s[MAXS];    // the stacked states, [M][H] each (bf16, or f32 where sf32 has its bit)
  const float *q;         // [nq][H] learned queries
  float *y;               // [nq][M][H] f32
  const uint16_t *nw[4];  // fused RMSNorm: each query's result times its weight (yb set), else unused
  uint16_t *yb;           // [nq][M][H] bf16, the normalised results; NULL: y is written instead
  int ns, sf32, nq, M, H;
  float eps;
};

// Block attention residual (Inkling2LoopBlockAttentionResidual, MessageAttentionResidual): every state RMS-normalised (no
// weight), each query's softmax over q . s / sqrt(H), the weighted sum of the normalised states. f32 throughout. The block's sums
// are each thread's partial over its stride-256 elements, the wave butterfly, then the eight wave sums added in order; all the
// states' sums (and then all the query-state dot products) go through that together, so a block needs four barriers, not
// twenty.
#define RES_PER 10   // elements per thread: H <= 2,560 (op_res checks)
// STAGE: the states are copied once into LDS (a decode step has one block, and its phases would each wait for the same global
// loads again); the chunks of a prefill run many blocks per CU, which LDS of ns * H floats would limit.
template <bool STAGE>
__device__ __forceinline__ void res_body(const ResArgs &a) {
  extern __shared__ float xs[];
  __shared__ float wsq[MAXS][8], wdt[4 * MAXS][8], rs[MAXS], pr[4][MAXS];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
  if (STAGE) {
    for (int s = 0; s < a.ns; s++)
#pragma unroll
      for (int k = 0; k < RES_PER; k++) {
        const int i = tid + 256 * k;
        if (i < a.H) xs[s * a.H + i] = ld(a.s[s], (long)m * a.H + i, (a.sf32 >> s) & 1);
      }
    __syncthreads();
  }
  // a state's elements of this thread are loaded together so that the loads overlap (the sums keep the order of the loop)
  auto load = [&](int s, float (&x)[RES_PER]) {
#pragma unroll
    for (int k = 0; k < RES_PER; k++) {
      const int i = tid + 256 * k;
      x[k] = i < a.H ? (STAGE ? xs[s * a.H + i] : ld(a.s[s], (long)m * a.H + i, (a.sf32 >> s) & 1)) : 0.0f;
    }
  };
  // every global load of the block is issued before the first reduction waits on one: the states (kept in registers for both passes) and the queries (a decode step is one
  // block, and the loads one after another were the kernel's 20 us)
  float xr[MAXS][RES_PER], qv[4][RES_PER];
#pragma unroll
  for (int s = 0; s < MAXS; s++)
    if (s < a.ns) load(s, xr[s]);
#pragma unroll
  for (int qi = 0; qi < 4; qi++)
#pragma unroll
    for (int k = 0; k < RES_PER; k++) qv[qi][k] = qi < a.nq && tid + 256 * k < a.H ? a.q[(long)qi * a.H + tid + 256 * k] : 0.0f;
#pragma unroll
  for (int s = 0; s < MAXS; s++)
    if (s < a.ns) {
      float ss = 0;
#pragma unroll
      for (int k = 0; k < RES_PER; k++)
        if (tid + 256 * k < a.H) ss += xr[s][k] * xr[s][k];
      ss = wsum(ss);
      if (lane == 0) wsq[s][wv] = ss;
    }
  __syncthreads();
  if (tid < a.ns) {
    float t = 0;
    for (int w = 0; w < 8; w++) t += wsq[tid][w];
    rs[tid] = rsqrtf(t / (float)a.H + 1e-6f);
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < MAXS; s++)
    if (s < a.ns) {
#pragma unroll
      for (int qi = 0; qi < 4; qi++) {
        float d = 0;
#pragma unroll
        for (int k = 0; k < RES_PER; k++)
          if (tid + 256 * k < a.H) d += qv[qi][k] * (xr[s][k] * rs[s]);
        d = wsum(d);
        if (lane == 0 && qi < a.nq) wdt[qi * MAXS + s][wv] = d;
      }
    }
  __syncthreads();
  if (tid < a.nq) {   // thread qi: its scores, the softmax
    for (int s = 0; s < a.ns; s++) {
      float t = 0;
      for (int w = 0; w < 8; w++) t += wdt[tid * MAXS + s][w];
      pr[tid][s] = t * rsqrtf((float)a.H);
    }
    float mx = -INFINITY, sum = 0;
    for (int s = 0; s < a.ns; s++) mx = fmaxf(mx, pr[tid][s]);
    for (int s = 0; s < a.ns; s++) sum += (pr[tid][s] = expf(pr[tid][s] - mx));
    for (int s = 0; s < a.ns; s++) pr[tid][s] /= sum;
  }
  __syncthreads();
  float o[4][RES_PER];
#pragma unroll
  for (int qi = 0; qi < 4; qi++)
#pragma unroll
    for (int k = 0; k < RES_PER; k++) o[qi][k] = 0;
#pragma unroll
  for (int s = 0; s < MAXS; s++)
    if (s < a.ns) {
#pragma unroll
      for (int qi = 0; qi < 4; qi++)
#pragma unroll
        for (int k = 0; k < RES_PER; k++) o[qi][k] += pr[qi][s] * (xr[s][k] * rs[s]);
    }
  if (a.yb) {   // RMSNorm of each result (norm's order: thread partials, wave butterfly, the eight wave sums in order), times its weight
    __shared__ float wn[4][8], rn[4];
#pragma unroll
    for (int qi = 0; qi < 4; qi++) {
      float ss = 0;
#pragma unroll
      for (int k = 0; k < RES_PER; k++)
        if (tid + 256 * k < a.H) ss += o[qi][k] * o[qi][k];
      ss = wsum(ss);
      if (lane == 0) wn[qi][wv] = ss;
    }
    __syncthreads();
    if (tid < a.nq) {
      float t = 0;
      for (int w = 0; w < 8; w++) t += wn[tid][w];
      rn[tid] = rsqrtf(t / (float)a.H + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int qi = 0; qi < 4; qi++)
#pragma unroll
      for (int k = 0; k < RES_PER; k++) {
        const int i = tid + 256 * k;
        if (qi < a.nq && i < a.H) a.yb[((long)qi * a.M + m) * a.H + i] = f2bf(bf2f(a.nw[qi][i]) * (o[qi][k] * rn[qi]));
      }
    return;
  }
#pragma unroll
  for (int qi = 0; qi < 4; qi++)
#pragma unroll
    for (int k = 0; k < RES_PER; k++)
      if (qi < a.nq && tid + 256 * k < a.H) a.y[((long)qi * a.M + m) * a.H + tid + 256 * k] = o[qi][k];
}

extern "C" __global__ __launch_bounds__(256) void res(ResArgs a) { res_body<false>(a); }
extern "C" __global__ __launch_bounds__(256) void res_stage(ResArgs a) { res_body<true>(a); }

// ---------------------------------------------------------------------------------------------------------------- elementwise
struct EwArgs {
  const void *a, *b;      // operands (bf16 or f32 by af32 / bf32)
  void *y;
  long n;
  int op, af32, bf32, yf32;
  int cols;
  long lda, ldy;
};
// op 0: y = a + b. op 1: y = a * sigmoid(b) (the attention output gate). op 2: y = tanh(rbf(a) / 30) * 30 (the final logit
// softcap of the head's bf16 logits; b unused). All in f32, rounded once to the output type.
extern "C" __global__ __launch_bounds__(256) void ew(EwArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= a.n) return;
  const long ia = a.cols ? i / a.cols * a.lda + i % a.cols : i, iy = a.cols ? i / a.cols * a.ldy + i % a.cols : i;
  const float x = ld(a.a, ia, a.af32);
  float o;
  if (a.op == 2) o = tanhf(rbf(x) / 30.0f) * 30.0f;
  else {
    const float z = ld(a.b, i, a.bf32);
    o = a.op == 0 ? x + z : x * (1.0f / (1.0f + expf(-z)));
  }
  st(a.y, iy, o, a.yf32);
}

struct GateArgs {
  const float *f, *g;     // [M][H] forget and message pre-activations (f32)
  const float *h, *msg;   // [M][H] f32
  float *y;
  long n;
};
// Inkling2LoopMessageGate: (1 - tanh(f)) * h + tanh(g) * msg, in f32
extern "C" __global__ __launch_bounds__(256) void gate(GateArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= a.n) return;
  a.y[i] = (1.0f - tanhf(a.f[i])) * a.h[i] + tanhf(a.g[i]) * a.msg[i];
}
