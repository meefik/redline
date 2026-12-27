// Scorer statistics (KL and top-1 against a reference) shared by the models that score on the device.
#include "common.h"

#define TOP 512
#define VMAX 248320   // the head ids' bitmap lives in LDS (31 KB): the largest vocabulary a model here has
struct StatArgs {
  const void *y;          // [R][V] logits (after any softcap): f32, or bf16 when ybf16 (the lm_head's own output, as the reference rounds it)
  const int *ids, *inv;   // NULL: the columns in token order; else column i holds token ids[i] and token t is column inv[t] (Qwen3.8's stacked head)
  const int *hid;         // [R][TOP] the reference's head ids
  const int *next;        // [R] the token each row predicts
  float *xlp;             // [R][TOP] log p at the head ids
  float *xrows;           // [R][4] q_tail (mass outside the head), nll of next, argmax (lowest id on ties), logsumexp
  int R, V, ybf16;
};

// The candidate side of the KL scorer: one block per row.
extern "C" __global__ __launch_bounds__(256) void stats_rows(StatArgs a) {
  __shared__ unsigned bits[VMAX / 32];
  __shared__ float rf[8];
  __shared__ int ri[8];
  __shared__ float s_m, s_lse, s_tm;
  __shared__ int s_am;
  const long row = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
  const long base = row * a.V;
  auto Y = [&](long i) { return a.ybf16 ? bf2f(((const uint16_t *)a.y)[base + i]) : ((const float *)a.y)[base + i]; };
  auto tok = [&](int i) { return a.ids ? a.ids[i] : i; };
  auto col = [&](int t) { return a.inv ? a.inv[t] : t; };
  for (int i = tid; i < VMAX / 32; i += 256) bits[i] = 0;
  float m = -INFINITY;
  int am = 0x7fffffff;
  for (int i = tid; i < a.V; i += 256) {
    const float v = Y(i);
    const int t = tok(i);
    if (v > m || (v == m && t < am)) { m = v; am = t; }
  }
  for (int o = 16; o; o >>= 1) {
    const float m2 = __shfl_xor(m, o, 32);
    const int a2 = __shfl_xor(am, o, 32);
    if (m2 > m || (m2 == m && a2 < am)) { m = m2; am = a2; }
  }
  if (lane == 0) { rf[wv] = m; ri[wv] = am; }
  __syncthreads();
  if (tid == 0) {
    float bm = rf[0];
    int ba = ri[0];
    for (int w = 1; w < 8; w++)
      if (rf[w] > bm || (rf[w] == bm && ri[w] < ba)) { bm = rf[w]; ba = ri[w]; }
    s_m = bm;
    s_am = ba;
  }
  __syncthreads();
  m = s_m;
  float s = 0;
  for (int i = tid; i < a.V; i += 256) s += expf(Y(i) - m);
  s = wsum(s);
  if (lane == 0) rf[wv] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0;
    for (int w = 0; w < 8; w++) t += rf[w];
    s_lse = m + logf(t);
  }
  __syncthreads();
  const float lse = s_lse;
  for (int j = tid; j < TOP; j += 256) {
    const int id = a.hid[row * TOP + j];
    atomicOr(&bits[id >> 5], 1u << (id & 31));
    a.xlp[row * TOP + j] = (float)((double)Y(col(id)) - (double)lse);
  }
  __syncthreads();
  float tm = -INFINITY;
  for (int i = tid; i < a.V; i += 256)
    if (const int t = tok(i); !((bits[t >> 5] >> (t & 31)) & 1u)) tm = fmaxf(tm, Y(i));
  tm = wmax(tm);
  if (lane == 0) rf[wv] = tm;
  __syncthreads();
  if (tid == 0) {
    float t = rf[0];
    for (int w = 1; w < 8; w++) t = fmaxf(t, rf[w]);
    s_tm = t;
  }
  __syncthreads();
  tm = s_tm;
  float ts = 0;
  for (int i = tid; i < a.V; i += 256)
    if (const int t = tok(i); !((bits[t >> 5] >> (t & 31)) & 1u)) ts += expf(Y(i) - tm);
  ts = wsum(ts);
  if (lane == 0) rf[wv] = ts;
  __syncthreads();
  if (tid == 0) {
    float t = 0;
    for (int w = 0; w < 8; w++) t += rf[w];
    const double tail = (double)(tm + logf(t));
    a.xrows[row * 4 + 0] = (float)exp(tail - (double)lse);
    a.xrows[row * 4 + 1] = (float)((double)lse - (double)Y(col(a.next[row])));
    a.xrows[row * 4 + 2] = (float)s_am;
    a.xrows[row * 4 + 3] = lse;
  }
}
