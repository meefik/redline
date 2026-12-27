// Sampling one logits row on the device, for drafted decode with temperature > 0 (and the plain step chain): the same token distribution as src/engine/sample.c
// (softmax(logits / temp) over the top_k best, then the nucleus top_p inside it, one draw), so a drafted step can verify its drafts against *sampled* tokens.
//
// Why sampling-by-comparison is exact: a draft token d is accepted iff the token sampled from the target distribution at that position is d, and otherwise
// the sampled token is the output. For a draft that is a single token (n-gram drafts, the DFlash2 candidates) that is speculative sampling's accept /
// reject-and-resample rule: accepted with probability p(d), else a draw from p without d. The draw at a position uses a uniform that depends only on
// (seed, position of the produced token), never on the drafts, so a drafted run produces the same tokens as a plain one up to the numerics of the verify GEMM.
//
// The top_k best are found without sorting 248k values: bf16 logits are 16-bit, so a two-pass radix select over the order-preserving 16-bit key finds the
// k-th key exactly; ties at that key keep the lowest token ids (src/engine/sample.c's order: value descending, token id ascending), selected the same way over
// the 18-bit ids. A row is split over GR_BLOCKS workgroups of 1024 threads (sample_row_split, at the end); k <= SAMPLE_KMAX.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#define SAMPLE_KMAX 64

struct SampParams {   // device memory; temp <= 0: the callers keep their greedy argmax
  float temp, top_p;  // top_p in (0, 1]
  int top_k, pad;     // 1 .. SAMPLE_KMAX
  unsigned long long seed;
};

__device__ __forceinline__ float sr_f32(uint16_t b) { return __builtin_bit_cast(float, (unsigned)b << 16); }
// order-preserving 16-bit key of a bf16 value (as float compare: -0 == +0)
__device__ __forceinline__ unsigned sr_key(uint16_t b) {
  if ((b & 0x7fffu) == 0) b = 0;
  return (b & 0x8000u) ? (~(unsigned)b & 0xffffu) : ((unsigned)b | 0x8000u);
}
__device__ __forceinline__ float sr_val(unsigned key) { return sr_f32((uint16_t)((key & 0x8000u) ? (key & 0x7fffu) : (~key & 0xffffu))); }

// The elements a selection runs over: a slice of a logits row (ids >= nvocab are padding), or the candidates the blocks of a split row published.
struct SrRow {
  const uint16_t* row;
  const int* ids;
  int nvocab;
  __device__ __forceinline__ bool get(int i, unsigned& key, int& id) const {
    id = ids[i];
    if (id >= nvocab) return false;
    key = sr_key(row[i]);
    return true;
  }
};

// The k best of n elements: value descending, token id ascending (a total order, so any split of the elements gives the same k). They go to ck / cid in no order; the
// count is returned to every thread (K, or all the elements when fewer than K are valid). Every thread of the (1024-thread) block calls it.
template <class Src>
__device__ int sr_select(const Src& src, int n, int K, unsigned* ck, int* cid) {
  __shared__ int hist[512];
  __shared__ int sc[8];   // 0 hi byte, 1 count above it, 2 threshold key, 3 ties still needed, 4 ties at the key, 5 id bound, 6 candidates, 7 fewer than K valid: take all
  const int tid = threadIdx.x;
  unsigned key;
  int t;

  if (tid < 512) hist[tid] = 0;
  __syncthreads();
  for (int i = tid; i < n; i += 1024)
    if (src.get(i, key, t)) atomicAdd(&hist[key >> 8], 1);
  __syncthreads();
  if (tid == 0) {
    int cum = 0, b = 255;
    for (; b > 0; --b) { if (cum + hist[b] >= K) break; cum += hist[b]; }
    sc[0] = b;
    sc[1] = cum;
    sc[7] = b == 0 && cum + hist[0] < K;
    sc[2] = 0;
    sc[5] = 0x7fffffff;
    sc[6] = 0;
  }
  __syncthreads();
  const bool all = sc[7];
  if (!all) {
    const int bh = sc[0];
    if (tid < 512) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 1024)
      if (src.get(i, key, t) && (int)(key >> 8) == bh) atomicAdd(&hist[key & 255], 1);
    __syncthreads();
    if (tid == 0) {
      const int need = K - sc[1];
      int cum = 0, b = 255;
      for (; b > 0; --b) { if (cum + hist[b] >= need) break; cum += hist[b]; }
      sc[2] = (bh << 8) | b;
      sc[3] = need - cum;   // ties at the key that still have to be taken
      sc[4] = hist[b];
    }
    __syncthreads();
    const unsigned T = (unsigned)sc[2];
    if (sc[4] > sc[3]) {   // more tokens share the k-th key than fit: the lowest ids win, by a radix select over the ids (9 + 9 bits)
      if (tid < 512) hist[tid] = 0;
      __syncthreads();
      for (int i = tid; i < n; i += 1024)
        if (src.get(i, key, t) && key == T) atomicAdd(&hist[t >> 9], 1);
      __syncthreads();
      if (tid == 0) {
        int cum = 0, b = 0;
        for (; b < 511; ++b) { if (cum + hist[b] >= sc[3]) break; cum += hist[b]; }
        sc[5] = b;   // the bin holding the last tie that is taken
        sc[6] = sc[3] - cum;
      }
      __syncthreads();
      const int bi = sc[5];
      if (tid < 512) hist[tid] = 0;
      __syncthreads();
      for (int i = tid; i < n; i += 1024)
        if (src.get(i, key, t) && key == T && (t >> 9) == bi) atomicAdd(&hist[t & 511], 1);
      __syncthreads();
      if (tid == 0) {
        int cum = 0, b = 0;
        for (; b < 511; ++b) { if (cum + hist[b] >= sc[6]) break; cum += hist[b]; }
        sc[5] = (bi << 9) | b;   // ids <= this among the ties are taken
        sc[6] = 0;
      }
      __syncthreads();
    }
  }
  const unsigned T = (unsigned)sc[2];
  const int idmax = sc[5];
  for (int i = tid; i < n; i += 1024) {
    if (!src.get(i, key, t)) continue;
    if (all || key > T || (key == T && t <= idmax)) {
      const int s = atomicAdd(&sc[6], 1);
      if (s < SAMPLE_KMAX) { ck[s] = key; cid[s] = t; }
    }
  }
  __syncthreads();
  const int cnt = sc[6] < SAMPLE_KMAX ? sc[6] : SAMPLE_KMAX;
  __syncthreads();   // sc is the next call's
  return cnt;
}

// The token drawn from the K candidates (src/engine/sample.c's arithmetic on them sorted: e = expf((l - max) / temp), the nucleus inside the top_k, one draw u * kept
// mass), for the token at position tokpos. Every thread calls it; all get the token.
__device__ int sr_draw(const unsigned* ck, const int* cid, int K, const SampParams* sp, long tokpos) {
  __shared__ unsigned sk[SAMPLE_KMAX];
  __shared__ int sid[SAMPLE_KMAX];
  __shared__ int res;
  const int tid = threadIdx.x;
  if (tid < K) {   // rank = how many candidates are better (higher key, then lower id)
    int rank = 0;
    for (int j = 0; j < K; ++j)
      if (ck[j] > ck[tid] || (ck[j] == ck[tid] && cid[j] < cid[tid])) ++rank;
    sk[rank] = ck[tid];
    sid[rank] = cid[tid];
  }
  __syncthreads();
  if (tid == 0) {
    float e[SAMPLE_KMAX];
    const float mx = sr_val(sk[0]);
    double tot = 0;
    for (int i = 0; i < K; ++i) { e[i] = expf((sr_val(sk[i]) - mx) / sp->temp); tot += e[i]; }
    int keep = K;
    if (sp->top_p < 1.f) {
      double c = 0;
      keep = 0;
      while (keep < K && c < (double)sp->top_p * tot) c += e[keep++];
    }
    double t = 0;
    for (int i = 0; i < keep; ++i) t += e[i];
    unsigned long long z = sp->seed + 0x9E3779B97F4A7C15ull * (unsigned long long)(tokpos + 1);   // splitmix64 of (seed, position)
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u = (double)(z >> 11) * (1.0 / 9007199254740992.0) * t;
    double acc = 0;
    int pick = sid[keep - 1];
    for (int i = 0; i < keep; ++i) {
      acc += e[i];
      if (u < acc) { pick = sid[i]; break; }
    }
    res = pick;
  }
  __syncthreads();
  const int r = res;
  __syncthreads();
  return r;
}

// The greedy pick of one logits row, split over GR_BLOCKS blocks (one workgroup walking the 248k logits took 118 us, 13 GB/s from one CU): the block blockIdx.x
// of the row's blocks writes the (max, lowest id) partial of its slice, and the last to take the row's ticket combines them. (max, lowest id) is a total order, so
// the result does not depend on the split. `slot` (< GR_SLOTS) names the row's partials and ticket, which the last block resets. Every thread of every block of the
// row calls it with 1024 threads; true in the last block, whose thread 0 then has the token (the largest logit over the columns whose id < nvocab; the lowest id on ties).
#define GR_BLOCKS 64
#define GR_SLOTS 64
__device__ unsigned gr_ticket[GR_SLOTS];
__device__ float gr_m[GR_SLOTS * GR_BLOCKS];
__device__ int gr_i[GR_SLOTS * GR_BLOCKS];

__device__ __forceinline__ void gr_merge(float& m, int& am, float m2, int a2) {
  if (m2 > m || (m2 == m && a2 < am)) { m = m2; am = a2; }
}
__device__ __forceinline__ void gr_wave(float& m, int& am) {   // the wave's best, in every lane
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) gr_merge(m, am, __shfl_xor(m, o), __shfl_xor(am, o));
}

__device__ bool greedy_row(const uint16_t* row, const int* ids, int V, int nvocab, int slot, int* tok) {
  __shared__ float rf[32];
  __shared__ int ri[32];
  __shared__ unsigned last;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  float m = -INFINITY;
  int am = 0x7fffffff;
  for (int i = blockIdx.x * 1024 + tid; i < V; i += GR_BLOCKS * 1024) {
    const int t = ids[i];
    if (t >= nvocab) continue;
    gr_merge(m, am, sr_f32(row[i]), t);
  }
  gr_wave(m, am);
  if (lane == 0) { rf[wave] = m; ri[wave] = am; }
  __syncthreads();
  if (wave == 0) {
    m = rf[lane];
    am = ri[lane];
    gr_wave(m, am);
    if (lane == 0) {
      gr_m[slot * GR_BLOCKS + blockIdx.x] = m;
      gr_i[slot * GR_BLOCKS + blockIdx.x] = am;
      __threadfence();
      last = atomicAdd(&gr_ticket[slot], 1u) == GR_BLOCKS - 1;
    }
  }
  __syncthreads();
  if (!last) return false;
  if (wave == 0) {
    __threadfence();
    m = -INFINITY;
    am = 0x7fffffff;
    for (int b = lane; b < GR_BLOCKS; b += 32)
      gr_merge(m, am, __hip_atomic_load(gr_m + slot * GR_BLOCKS + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT),
               __hip_atomic_load(gr_i + slot * GR_BLOCKS + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    gr_wave(m, am);
    if (lane == 0) {
      gr_ticket[slot] = 0;
      *tok = am;
    }
  }
  return true;
}

// The sampled pick of one logits row split over GR_BLOCKS blocks, as greedy_row is: each block takes the k best of its slice (the k best of the row are among the slices'
// k best, in the same total order, so the token does not depend on the split), publishes them, and the last block to take the row's ticket selects the k best of the
// published and draws. One workgroup walking the 248k logits through three or four passes of atomics took 342 us. Every thread of every block of the row calls it with
// 1024 threads; true in the last block (all its threads), which has the token.
__device__ unsigned gs_ck[GR_SLOTS * GR_BLOCKS * SAMPLE_KMAX];
__device__ int gs_id[GR_SLOTS * GR_BLOCKS * SAMPLE_KMAX];
__device__ int gs_cnt[GR_SLOTS * GR_BLOCKS];

struct SrCand {   // the published candidates of a row's blocks: block b's are slots b * SAMPLE_KMAX .. + gs_cnt[b] - 1
  int slot;
  __device__ __forceinline__ bool get(int i, unsigned& key, int& id) const {
    const int b = slot * GR_BLOCKS + i / SAMPLE_KMAX;
    if (i % SAMPLE_KMAX >= __hip_atomic_load(gs_cnt + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return false;
    const long k = (long)b * SAMPLE_KMAX + i % SAMPLE_KMAX;
    key = __hip_atomic_load(gs_ck + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    id = __hip_atomic_load(gs_id + k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return true;
  }
};

__device__ bool sample_row_split(const uint16_t* row, const int* ids, int V, int nvocab, const SampParams* sp, long tokpos, int slot, int* tok) {
  __shared__ unsigned ck[SAMPLE_KMAX];
  __shared__ int cid[SAMPLE_KMAX];
  __shared__ unsigned last;
  const int tid = threadIdx.x;
  const int K = sp->top_k < 1 ? 1 : sp->top_k > SAMPLE_KMAX ? SAMPLE_KMAX : sp->top_k;
  const int S = (V + GR_BLOCKS - 1) / GR_BLOCKS, base = blockIdx.x * S, n = base >= V ? 0 : (V - base < S ? V - base : S);
  const int cnt = sr_select(SrRow{row + base, ids + base, nvocab}, n, K, ck, cid);
  const int b = slot * GR_BLOCKS + blockIdx.x;
  if (tid < cnt) {
    gs_ck[(long)b * SAMPLE_KMAX + tid] = ck[tid];
    gs_id[(long)b * SAMPLE_KMAX + tid] = cid[tid];
  }
  if (tid == 0) gs_cnt[b] = cnt;
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(&gr_ticket[slot], 1u) == GR_BLOCKS - 1;
  __syncthreads();
  if (!last) return false;
  __threadfence();
  const int m = sr_select(SrCand{slot}, GR_BLOCKS * SAMPLE_KMAX, K, ck, cid);
  if (tid == 0) gr_ticket[slot] = 0;
  __syncthreads();
  const int r = sr_draw(ck, cid, m, sp, tokpos);
  if (tid == 0) *tok = r;
  return true;
}
