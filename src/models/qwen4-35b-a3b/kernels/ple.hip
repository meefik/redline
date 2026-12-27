// The layer of Qwen4-35B-A3B that injects the hashed n-gram features into the four residual streams (Qwen4ExpTextPLELayer, after the host has gathered
// the n-gram rows and two dense projections have made key = key_proj(rows) [T][8192] and value = value_proj(rows) [T][2048]). Every intermediate of
// the module is a bf16 tensor, so each is rounded to bf16 where the module's is (sums and norms accumulate in f32).
//   ple_gate: per token and stream g (a group of 2048): key_n = RMSNorm(key[g]) * (1 + w_key), query_n = RMSNorm(stream[g]) * (1 + w_query),
//                gate = sum(key_n * query_n) / sqrt(2048), gate = sqrt(max(|gate|, 1e-6)) * sign(gate), gv[g] = sigmoid(gate) * value,
//                gvn[g] = RMSNorm(gv[g]) * (1 + w_conv).
//   ple_conv: stream += gv + silu(conv(gvn)), the conv depthwise over 8192 channels, kernel 4, dilation 3: out[t] = sum_k w[k] * gvn[t - 9 + 3 k],
//                the first 9 inputs coming from `state` (the previous 9 rows of gvn, oldest first; zeros at the start of a sequence); state_out is the
//                state after the chunk.
//   ple_keep: the state after the first *n rows of a chunk instead: a verify step stream-adds all its rows, and its accepted count is known only after
//                the head, so the commit makes the state from the stashed gvn rows.
#include "common.h"

#define G 2048      // a stream's width
#define NS 4        // streams
#define CH (NS * G)
#define DIL 3
#define KS 4
#define SL ((KS - 1) * DIL)   // 9 rows of state

struct PleGateArgs {
  const uint16_t *stream, *key, *value;   // stream [T][ldh], key [T][8192], value [T][2048]
  const uint16_t *wk, *wq, *wc;           // norm_key, norm_query, norm_conv weights [8192] (applied as 1 + w)
  uint16_t *gv, *gvn;                     // [T][8192]
  long ldh;
  int T;
  float eps;
};

__device__ __forceinline__ float block_sum(float v, float *red) {   // 256 threads
  v = wsum(v);
  if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
  for (int w = 0; w < 8; w++) s += red[w];
  __syncthreads();
  return s;
}

extern "C" __global__ __launch_bounds__(256) void ple_gate(PleGateArgs a) {
  __shared__ float red[8];
  const int t = blockIdx.x, g = blockIdx.y, tid = threadIdx.x;
  const uint16_t *h = a.stream + (long)t * a.ldh + g * G, *k = a.key + (long)t * CH + g * G, *v = a.value + (long)t * G;
  float ssk = 0.f, ssq = 0.f;
  for (int i = tid; i < G; i += 256) {
    const float kk = bf2f(k[i]), hh = bf2f(h[i]);
    ssk += kk * kk;
    ssq += hh * hh;
  }
  const float ik = rsqrtf(block_sum(ssk, red) / (float)G + a.eps), iq = rsqrtf(block_sum(ssq, red) / (float)G + a.eps);
  float dot = 0.f;
  for (int i = tid; i < G; i += 256) {
    const float kn = rbf(bf2f(k[i]) * ik * (1.0f + bf2f(a.wk[g * G + i])));
    const float qn = rbf(bf2f(h[i]) * iq * (1.0f + bf2f(a.wq[g * G + i])));
    dot += rbf(kn * qn);
  }
  float gate = rbf(rbf(block_sum(dot, red)) / sqrtf((float)G));
  gate = rbf(sqrtf(fmaxf(fabsf(gate), rbf(1e-6f)))) * (gate > 0.f ? 1.f : gate < 0.f ? -1.f : 0.f);
  const float sg = rbf(1.0f / (1.0f + expf(-gate)));
  float ssg = 0.f;
  for (int i = tid; i < G; i += 256) {
    const float x = rbf(sg * bf2f(v[i]));
    a.gv[(long)t * CH + g * G + i] = f2bf(x);
    ssg += x * x;
  }
  const float ig = rsqrtf(block_sum(ssg, red) / (float)G + a.eps);
  for (int i = tid; i < G; i += 256)
    a.gvn[(long)t * CH + g * G + i] = f2bf(bf2f(a.gv[(long)t * CH + g * G + i]) * ig * (1.0f + bf2f(a.wc[g * G + i])));
}

struct PleConvArgs {
  const uint16_t *gv, *gvn, *w;           // [T][8192], [T][8192], conv weight [8192][4]
  const uint16_t *state_in;               // [9][8192]
  uint16_t *state_out;                    // [9][8192]
  uint16_t *stream;                       // [T][ldh], updated in place
  long ldh;
  int T;
};

// row t of channel c: the conv over gvn rows from t0 on (the sequence's first row) and the 9 state rows before them, then the stream add
__device__ __forceinline__ void ple_conv_row(const uint16_t *gv, const uint16_t *gvn, const uint16_t *w, const uint16_t *state_in, uint16_t *stream, long ldh, int t, int t0, int c) {
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < KS; k++) {
    const int j = t - SL + DIL * k;
    const uint16_t x = j >= t0 ? gvn[(long)j * CH + c] : state_in[(long)(SL + j - t0) * CH + c];
    acc += bf2f(w[(long)c * KS + k]) * bf2f(x);
  }
  const float conv = rbf(acc);
  const float s = rbf(conv / (1.0f + expf(-conv)));
  const float out = rbf(bf2f(gv[(long)t * CH + c]) + s);
  uint16_t *p = stream + (long)t * ldh + c;
  *p = f2bf(bf2f(*p) + out);
}

extern "C" __global__ __launch_bounds__(256) void ple_conv(PleConvArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (c >= CH) return;
  ple_conv_row(a.gv, a.gvn, a.w, a.state_in, a.stream, a.ldh, t, 0, c);
  if (t == 0)  // the state after the chunk: the last 9 rows of [state | gvn]
    for (int r = 0; r < SL; r++) {
      const int j = a.T + r - SL;
      a.state_out[(long)r * CH + c] = j >= 0 ? a.gvn[(long)j * CH + c] : a.state_in[(long)(SL + j) * CH + c];
    }
}

struct PleKeepArgs {
  const uint16_t *state_in, *gvn;   // [9][8192], the chunk's [T][8192]
  const int *n;                     // device scalar: the rows kept
  uint16_t *state_out;              // [9][8192]: the last 9 rows of [state_in | gvn[0 .. n)]
};

extern "C" __global__ __launch_bounds__(256) void ple_keep(PleKeepArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, n = *a.n;
  for (int r = 0; r < SL; r++) {
    const int j = n + r - SL;
    a.state_out[(long)r * CH + c] = j >= 0 ? a.gvn[(long)j * CH + c] : a.state_in[(long)(SL + j) * CH + c];
  }
}

// The batched step (run_batch_step): rows of several sequences, row t of sequence s for cu[s] <= t < cu[s + 1], each with its own conv state (sin[s]: its session's
// live state). batch_ple_conv is a verify step's ple_conv per sequence (the stream add; the state is the commit's), batch_ple_keep its ple_keep (into sout[s]).
struct BPleConvArgs {
  const uint16_t *gv, *gvn, *w;
  const uint16_t *const *sin;
  const int *cu;
  int nseq;
  uint16_t *stream;
  long ldh;
};

extern "C" __global__ __launch_bounds__(256) void batch_ple_conv(BPleConvArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (c >= CH) return;
  int s = 0;
  while (s + 1 < a.nseq && t >= a.cu[s + 1]) s++;
  ple_conv_row(a.gv, a.gvn, a.w, a.sin[s], a.stream, a.ldh, t, a.cu[s], c);
}

struct BPleKeepArgs {
  const uint16_t *const *sin;
  const uint16_t *gvn;
  const int *cu, *n;
  uint16_t *const *sout;
};

// grid (8192 / 256, nseq)
extern "C" __global__ __launch_bounds__(256) void batch_ple_keep(BPleKeepArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, n = a.n[s];
  const uint16_t *gvn = a.gvn + (long)a.cu[s] * CH, *sin = a.sin[s];
  uint16_t *out = a.sout[s];
  for (int r = 0; r < SL; r++) {
    const int j = n + r - SL;
    out[(long)r * CH + c] = j >= 0 ? gvn[(long)j * CH + c] : sin[(long)(SL + j) * CH + c];
  }
}
