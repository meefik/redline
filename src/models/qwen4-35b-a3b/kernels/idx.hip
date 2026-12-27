// Qwen4-35B-A3B's indexer (Qwen4ExpTextQSAIndexer) and the sparse attention it feeds, for the attention layers once a query sees more than 2,048 tokens. The model
// pools the keys of each block of 4 consecutive tokens, scores every complete block against the query (4 heads of 128: relu(q . k) summed, / sqrt(128)), and lets the
// query attend to the tokens of its 512 best blocks plus the 0-3 tokens after the last complete block. A block-wise CPU reference of the selection is what this follows.
//   idx_q:     the queries (RMSNorm 1 + w, RoPE of the first 64 of 128 dims) and the raw keys of the chunk into the layer's raw-key rows
//   idx_pool:  the pooled key of every block the chunk completes (mean of 4 raw keys rounded to bf16, RMSNorm 1 + w, RoPE at the block's first position)
//   idx_carry: the open block's raw keys (0-3 rows) back to the front of the raw-key rows for the next chunk (of the first n rows of this one: a verify
//                 step keeps its accepted rows)
//   idx_score: every query's scores against the blocks it sees, as bf16 WMMA
//   idx_select: per query the 512 best blocks (all of them while there are no more), by radix select on the scores' bits (scores are >= 0, so the bits order
//                 them); blocks tied at the threshold are taken in index order (ties are interchangeable: zero scores are common)
//   (the attention over the selection is av_sel_256, layers/kernels/attn_verify.hip)
#include "common.h"

// The pooled keys are paged like the KV cache: block b (positions 4 b .. 4 b + 3) is row b % 256 of pool page bt[b / 256] (a page holds 1,024 positions).
#define PG_BLOCKS 256
__device__ __forceinline__ long pooled_row(const int *bt, int b) { return (long)bt[b / PG_BLOCKS] * PG_BLOCKS + b % PG_BLOCKS; }

// float8 e4m3fn -> f32 (no NaN handling: the cache never holds one)
__device__ __forceinline__ float fp8f(uint32_t b) {
  const uint32_t a = b & 0x7f;
  const float v = a < 8 ? (float)a * (1.0f / 512.0f) : __uint_as_float((a << 20) + (120u << 23));
  return (b & 0x80) ? -v : v;
}

struct IdxQArgs {
  const uint16_t *qk;       // bf16 [M][ldqk]: 4 query heads of 128, then the raw key of 128
  long ldqk;
  const uint16_t *qw, *cs;  // q_layernorm weight [128]; the RoPE table [P][64] (cos 32 | sin 32)
  const int *pos;           // [M] positions
  const int *rp;            // [M] the RoPE table's row of each (pos, but after and inside an image: vision.h)
  uint16_t *q;              // bf16 [M][ldq] normalised, rotated queries (4 x 128)
  long ldq;
  uint16_t *raw;            // raw-key rows [3 + M][128]; token t's key goes to row pos[0] % 4 + t, after the open block's carried keys
  int M;
  float eps;
};

// one token: its raw key to rawrow, its normalised and rotated query (RoPE at position p) to o
__device__ __forceinline__ void idx_q_row(const uint16_t *row, const uint16_t *qw, const uint16_t *cs0, int p, uint16_t *rawrow, uint16_t *q, float eps) {
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  rawrow[threadIdx.x] = row[512 + threadIdx.x];
  float x[4], ss = 0;
  for (int j = 0; j < 4; j++) {
    x[j] = bf2f(row[w * 128 + l + 32 * j]);
    ss += x[j] * x[j];
  }
  const float r = rsqrtf(wsum(ss) * (1.0f / 128.0f) + eps);
  float y[4];
  for (int j = 0; j < 4; j++) y[j] = rbf(x[j] * r * (1.0f + bf2f(qw[l + 32 * j])));
  const uint16_t *cs = cs0 + (long)p * 64;
  const float c = bf2f(cs[l]), s = bf2f(cs[32 + l]);
  uint16_t *o = q + w * 128;
  o[l] = f2bf(y[0] * c - y[1] * s);
  o[l + 32] = f2bf(y[1] * c + y[0] * s);
  o[l + 64] = f2bf(y[2]);
  o[l + 96] = f2bf(y[3]);
}

extern "C" __global__ __launch_bounds__(128) void idx_q(IdxQArgs a) {
  const int t = blockIdx.x;
  idx_q_row(a.qk + (long)t * a.ldqk, a.qw, a.cs, a.rp[t], a.raw + (long)((a.pos[0] & 3) + t) * 128, a.q + (long)t * a.ldq, a.eps);
}

struct IdxPoolArgs {
  const uint16_t *raw;      // raw-key rows: block i of the chunk is rows 4 i .. 4 i + 3
  const uint16_t *kw, *cs;  // k_layernorm weight [128]; the RoPE table
  const int *pos;           // [M]: the chunk completes blocks pos[0] / 4 .. (pos[0] + M) / 4 - 1
  uint16_t *pooled;         // [pages][256][128]
  const int *bt;            // logical page -> pool page
  int M;
  float eps;
  const int *bp;            // the RoPE row of each of those blocks' first position
};

// the pooled key of a block from its 4 raw keys r into o (RoPE at the table row of the block's first position)
__device__ __forceinline__ void idx_pool_block(const uint16_t *r, const uint16_t *kw, const uint16_t *cs0, int row, uint16_t *o, float eps) {
  __shared__ float red[4], ys[128];
  const int d = threadIdx.x;
  const float m = rbf((((bf2f(r[d]) + bf2f(r[128 + d])) + bf2f(r[256 + d])) + bf2f(r[384 + d])) * 0.25f);
  const float ss = wsum(m * m);
  if ((d & 31) == 0) red[d >> 5] = ss;
  __syncthreads();
  const float rs = rsqrtf(((red[0] + red[1]) + (red[2] + red[3])) * (1.0f / 128.0f) + eps);
  ys[d] = rbf(m * rs * (1.0f + bf2f(kw[d])));
  __syncthreads();
  const uint16_t *cs = cs0 + (long)row * 64;
  if (d < 32) {
    const float c = bf2f(cs[d]), s = bf2f(cs[32 + d]);
    o[d] = f2bf(ys[d] * c - ys[d + 32] * s);
    o[d + 32] = f2bf(ys[d + 32] * c + ys[d] * s);
  } else if (d >= 64) {
    o[d] = f2bf(ys[d]);
  }
}

extern "C" __global__ __launch_bounds__(128) void idx_pool(IdxPoolArgs a) {
  const int bi = blockIdx.x, b0 = a.pos[0] >> 2;
  if (bi >= ((a.pos[0] + a.M) >> 2) - b0) return;   // grid M / 4 + 1: the most a chunk of M completes
  idx_pool_block(a.raw + (long)bi * 4 * 128, a.kw, a.cs, a.bp[bi], a.pooled + pooled_row(a.bt, b0 + bi) * 128, a.eps);
}

struct IdxCarryArgs {
  uint16_t *raw;
  const int *pos;     // device: the chunk's first position
  const int *n_dev;   // device: the rows kept (NULL: n)
  int n;
};

__device__ __forceinline__ void idx_carry(uint16_t *raw, int s0, int n) {
  const int s1 = s0 + n, nbn = s1 / 4 - s0 / 4, rem = s1 % 4;   // raw row of position p: p - 4 (s0 / 4)
  if (nbn)
    for (int r = 0; r < rem; r++) raw[(long)r * 128 + threadIdx.x] = raw[(long)(4 * nbn + r) * 128 + threadIdx.x];
}

extern "C" __global__ __launch_bounds__(128) void idx_carry(IdxCarryArgs a) { idx_carry(a.raw, *a.pos, a.n_dev ? *a.n_dev : a.n); }

// The batched step (run_batch_step): rows of several sequences, row t of sequence s for cu[s] <= t < cu[s + 1], each sequence's raw-key rows in its own session
// (raw[s] + raw_off: the layer's) and its pooled keys through its own page table (bt + cu[s] * sbt: the table of its first row). The single-sequence kernels' bodies.
struct BIdxArgs {
  const uint16_t *qk;
  long ldqk;
  const uint16_t *qw, *kw, *cs;
  const int *pos;             // [rows]
  const int *rp;              // [rows] the RoPE row: pos less the session's images' offset (a batched row is never inside one)
  uint16_t *q;                // [rows][ldq]
  long ldq;
  uint16_t *const *raw;
  long raw_off;
  uint16_t *pooled;
  const int *bt;
  long sbt;
  const int *cu, *n;          // row starts [nseq + 1]; carry: the rows each sequence keeps
  int nseq;
  float eps;
};

// grid rows
extern "C" __global__ __launch_bounds__(128) void batch_idx_q(BIdxArgs a) {
  const int t = blockIdx.x;
  int s = 0;
  while (s + 1 < a.nseq && t >= a.cu[s + 1]) s++;
  const int t0 = a.cu[s];
  idx_q_row(a.qk + (long)t * a.ldqk, a.qw, a.cs, a.rp[t], a.raw[s] + a.raw_off + (long)((a.pos[t0] & 3) + t - t0) * 128, a.q + (long)t * a.ldq, a.eps);
}

// grid (rows / 4 + 1, nseq): the blocks each sequence's rows complete
extern "C" __global__ __launch_bounds__(128) void batch_idx_pool(BIdxArgs a) {
  const int bi = blockIdx.x, s = blockIdx.y, t0 = a.cu[s], p0 = a.pos[t0], b0 = p0 >> 2;
  if (bi >= ((p0 + a.cu[s + 1] - t0) >> 2) - b0) return;
  // (an image ends 3 rows or more before its prompt does, so no open block starts inside one)
  idx_pool_block(a.raw[s] + a.raw_off + (long)bi * 4 * 128, a.kw, a.cs, 4 * (b0 + bi) - (p0 - a.rp[t0]), a.pooled + pooled_row(a.bt + (long)t0 * a.sbt, b0 + bi) * 128, a.eps);
}

// grid (nseq, attention layers: raw_off apart)
extern "C" __global__ __launch_bounds__(128) void batch_idx_carry(BIdxArgs a) {
  const int s = blockIdx.x;
  idx_carry(a.raw[s] + a.raw_off * blockIdx.y, a.pos[a.cu[s]], a.n[s]);
}

#define KSEL 512

typedef __bf16 ix_bf8 __attribute__((ext_vector_type(8)));
typedef float ix_f8 __attribute__((ext_vector_type(8)));
typedef unsigned ix_u4 __attribute__((ext_vector_type(4)));

struct IdxSelArgs {
  const uint16_t *q;        // bf16 [M][ldq] from idx_q
  long ldq;
  const uint16_t *pooled;   // [pages][256][128]
  const int *bt;            // logical page -> pool page
  float *scr;               // [rows][scr_ld] scores of this launch's queries
  long scr_ld;
  int *ids;                 // [M][KSEL] block ids, -1 after the last
  const int *pos;           // [M] the queries' positions
  int qoff, nbmax;          // this launch's first query; the grid's key tiles cover nbmax blocks
};

// idx_score: the scores of n queries (from qoff) against every block they see, as bf16 WMMA (keys as the A operand, 16 queries as the B operand, one
// 8-step chain per head from zero, relu, the heads summed in order). A scalar loop per query was LDS-bound: 106 us a 32-query launch at 8k, 17 % of the
// prefill. grid (key-tile groups, ceil(n / 16)), 256 threads; each wave holds its 16 queries' 4 heads in registers and walks key tiles of 16 blocks.
#define SC_TILES 4   // key tiles per wave: the query fragments (16 KiB a wave) are loaded once for these
struct IdxScoreArgs {
  IdxSelArgs a;
  int n;
};
// the tile of queries qoff + q0 .. + 15 (of n from qoff, one sequence: its page table bt), their scores at rows q0 .. of scr
__device__ __forceinline__ void idx_score_tile(const IdxSelArgs &a, int qoff, int n, int q0, const int *bt, float *scr) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, ln = lane & 15, lg = lane >> 4;
  const int last = min(q0 + 15, n - 1);
  const int nbt = (a.pos[qoff + last] + 1) >> 2;     // blocks the tile's last query sees
  const int ntile = (nbt + 15) >> 4, kt0 = (blockIdx.x * 8 + wave) * SC_TILES;
  if (nbt <= KSEL || kt0 >= ntile) return;           // its queries keep every block (no scores), or no key tile of this wave is seen
  const uint16_t *qr = a.q + (long)(qoff + min(q0 + ln, n - 1)) * a.ldq + lg * 64;
  ix_u4 qf[4][8];
#pragma unroll
  for (int h = 0; h < 4; h++)
#pragma unroll
    for (int s = 0; s < 8; s++) qf[h][s] = *reinterpret_cast<const ix_u4 *>(qr + h * 128 + 8 * s);
  float *orow = scr + (long)(q0 + ln) * a.scr_ld;
  for (int kt = kt0, ke = min(kt0 + SC_TILES, ntile); kt < ke; kt++) {
    const uint16_t *kr = a.pooled + pooled_row(bt, min(kt * 16 + ln, nbt - 1)) * 128 + lg * 64;
    ix_u4 kf[8];
#pragma unroll
    for (int s = 0; s < 8; s++) kf[s] = *reinterpret_cast<const ix_u4 *>(kr + 8 * s);
    ix_f8 tot = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int h = 0; h < 4; h++) {
      ix_f8 p = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int s = 0; s < 8; s++)
        p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(ix_bf8, kf[s]), __builtin_bit_cast(ix_bf8, qf[h][s]), p);
#pragma unroll
      for (int e = 0; e < 8; e++) tot[e] += fmaxf(p[e], 0.f);
    }
    if (q0 + ln < n) {
      const int b0 = kt * 16 + 8 * lg;
#pragma unroll
      for (int e = 0; e < 8; e++)
        if (b0 + e < nbt) orow[b0 + e] = tot[e] * 0.08838834764831845f;   // 128 ^ -0.5
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void idx_score(IdxScoreArgs b) { idx_score_tile(b.a, b.a.qoff, b.n, blockIdx.y * 16, b.a.bt, b.a.scr); }

// batch_idx_score: the batched step's queries of sequences s0 .. s0 + gridDim.y - 1, sequence s = s0 + blockIdx.y with rows cu[s] .. cu[s + 1] - 1 (at most 16:
// one tile) and its page table bt + cu[s] * sbt; their scores at rows cu[s] - qoff of scr, so idx_select from qoff reads them. A tile holds one
// sequence's queries because they share its key tiles.
struct BIdxScoreArgs {
  IdxSelArgs a;
  const int *cu;
  long sbt;
  int s0;
};
extern "C" __global__ __launch_bounds__(256) void batch_idx_score(BIdxScoreArgs b) {
  const int s = b.s0 + blockIdx.y, r0 = b.cu[s];
  idx_score_tile(b.a, r0, b.cu[s + 1] - r0, 0, b.a.bt + (long)r0 * b.sbt, b.a.scr + (long)(r0 - b.a.qoff) * b.a.scr_ld);
}

// idx_select: grid n (a block a query), 256 threads; the scores come from idx_score
#define HSUB 4   // sub-histograms a wave, by lane
extern "C" __global__ __launch_bounds__(256) void idx_select(IdxSelArgs a) {
  __shared__ int hist[8][256][HSUB], wg[8], we[8], sh[4];   // a histogram a wave: the scores sit in a few digits, and one shared set of bins serialises the atomics
  const int tid = threadIdx.x, i = blockIdx.x, t = a.qoff + i, lane = tid & 31, w = tid >> 5;
  const int p = a.pos[t], nb = (p + 1) >> 2;
  int *out = a.ids + (long)t * KSEL;
  const float *scr = a.scr + (long)i * a.scr_ld;
  if (nb <= KSEL) {   // every complete block: no scores needed
    for (int j = tid; j < KSEL; j += 256) out[j] = j < nb ? j : -1;
    return;
  }
  constexpr int HU = 16;
  // radix select: the KSEL-th largest score's bits, one byte at a time from the top
  unsigned long long prefix = 0;
  int need = KSEL;
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - 8 * pass;
    for (int k = 0; k < 8; k++)
      for (int j = 0; j < HSUB; j++) hist[k][tid][j] = 0;
    if (tid == 0) sh[0] = -1;
    __syncthreads();
    // HU loads in flight a thread: one block walks all of a long context's scores, and a load a time is memory latency (100k blocks: 268 us a call)
    for (int b0 = tid; b0 < nb; b0 += 256 * HU) {
      unsigned u[HU];
#pragma unroll
      for (int k = 0; k < HU; k++) u[k] = b0 + 256 * k < nb ? __float_as_uint(scr[b0 + 256 * k]) : 0u;
#pragma unroll
      for (int k = 0; k < HU; k++)
        if (b0 + 256 * k < nb && ((unsigned long long)u[k] >> (shift + 8)) == prefix) atomicAdd(&hist[w][(u[k] >> shift) & 255][lane & (HSUB - 1)], 1);
    }
    __syncthreads();
    // the largest digit d >= 1 whose count and those above it reach `need` (else 0), found by a suffix sum over the 256 digits instead of one thread's walk
    int h = 0;
    for (int k = 0; k < 8; k++)
      for (int j = 0; j < HSUB; j++) h += hist[k][tid][j];
    int sfx = h;
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_down(sfx, o, 32);
      if (lane + o < 32) sfx += v;
    }
    if (lane == 0) wg[w] = sfx;
    __syncthreads();
    for (int k = w + 1; k < 8; k++) sfx += wg[k];
    if (tid >= 1 && sfx >= need && sfx - h < need) { sh[0] = tid; sh[1] = need - (sfx - h); }
    if (tid == 0) { sh[2] = 0; sh[3] = need - (sfx - h); }
    __syncthreads();
    const bool found = sh[0] >= 0;
    prefix = (prefix << 8) | (unsigned)(found ? sh[0] : sh[2]);
    need = found ? sh[1] : sh[3];
    __syncthreads();
  }
  // prefix is the threshold's bits; `need` of the blocks tied at it are taken, after every block above it, both in index order
  const unsigned T = (unsigned)prefix;
  const int ngt = KSEL - need;
  // the blocks above the threshold, then `need` of those tied at it, each in index order: a thread takes EPT consecutive blocks of a 256 * EPT chunk, and one scan
  // of the threads' counts gives each its first output slot (two barriers a chunk, not two for every 256 blocks)
  constexpr int EPT = 8;
  int cg = 0, ce = 0;
  for (int base = 0; base < nb; base += 256 * EPT) {
    const int b0 = base + tid * EPT;
    unsigned gm = 0, em = 0;
    for (int j = 0; j < EPT; j++) {
      const unsigned u = b0 + j < nb ? __float_as_uint(scr[b0 + j]) : 0;
      gm |= (b0 + j < nb && u > T) << j;
      em |= (b0 + j < nb && u == T) << j;
    }
    int ig = __popc(gm), ie = __popc(em), sg = ig, se = ie;   // inclusive scans over the wave, then over the waves' totals
    for (int o = 1; o < 32; o <<= 1) {
      const int vg = __shfl_up(sg, o, 32), ve = __shfl_up(se, o, 32);
      if (lane >= o) { sg += vg; se += ve; }
    }
    if (lane == 31) { wg[w] = sg; we[w] = se; }
    __syncthreads();
    int og = sg - ig, oe = se - ie, tg = 0, te = 0;
    for (int k = 0; k < 8; k++) {
      if (k < w) { og += wg[k]; oe += we[k]; }
      tg += wg[k];
      te += we[k];
    }
    for (int j = 0; j < EPT; j++) {
      if (gm >> j & 1) out[cg + og++] = b0 + j;
      if ((em >> j & 1) && ce + oe < need) out[ngt + ce + oe++] = b0 + j;
    }
    cg += tg;
    ce += te;
    __syncthreads();
    if (cg >= ngt && ce >= need) break;
  }
}
