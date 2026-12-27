// DFlash2 drafter kernels for gfx1201 (drafted decode). A drafter is 5 layers that read the target's hidden states directly as context K/V and draft a block of 8
// tokens in one pass: plain-weight RMSNorm, a grouped 2-tap conv around attention and MLP, per-head q/k norm and 128-wide neox RoPE, a window attention over an fp8
// K/V ring, the top-16 of each position's logits and the pairwise selector walk. The shape (width, query / KV heads, whether the block is causal) is the model's (model.h:
// MODEL_DRAFT_*; Qwen3.8: 5120, 32 / 8, non-causal; Qwen4: 2048, 16 / 2, causal; Inkling: 2304, 32 / 8, non-causal; Muse-Glimmer: 6656, 32 / 8, non-causal), one instance per build; top-k, the selector and the block ids are shape-free.
// Arithmetic follows the drafter's definition for these ops (norm rounds twice, RoPE in bf16 cos / sin); the attention keeps the probabilities at ~16 mantissa bits (two bf16 terms on the WMMA). A drafter change can only
// move the acceptance, never the text, so these kernels are held to a host reference by tolerance, not bit for bit.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "lane.h"
#include "model.h"

#define HD 128
#define RING 4096
#define WIN 2048
#define BLK 8

__device__ __forceinline__ float b2f(uint16_t b) { return __builtin_bit_cast(float, (unsigned)b << 16); }
__device__ __forceinline__ uint16_t f2b(float x) {
  unsigned u = __builtin_bit_cast(unsigned, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float rbf(float x) { return b2f(f2b(x)); }
// fp32 -> float8_e4m3fn as torch's .to() computes it (see qk_cache.hip, qk_fp8)
__device__ __forceinline__ uint8_t to_fp8(float f) {
  const unsigned b = __builtin_bit_cast(unsigned, f), m = b & 0x7fffffffu, sign = (b >> 24) & 0x80u;
  unsigned r = (unsigned)__builtin_amdgcn_cvt_pk_fp8_f32(f, 0.f, 0, false) & 0xffu;
  if (m > 0x43e80000u) r = (m > 0x7f800000u ? 0x7fu : 0x7eu) | sign;
  return (uint8_t)r;
}
__device__ __forceinline__ float from_fp8(uint8_t v) { return __builtin_amdgcn_cvt_f32_fp8((unsigned)v, 0); }

// One workgroup (256 threads) per row.
__device__ __forceinline__ float block_sum256(float v, float* red) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += lane_xor(v, o);
  __syncthreads();
  if (lane == 0) red[wave] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) t += red[w];
  return t;
}

// ------------------------------------------------------------------------------------------------ RMSNorm with a plain weight, optionally fused with a residual add
// z = res ? bf16(x + res) : x; res_out = z (when not NULL); out = bf16(bf16(z * rsqrt(mean(z^2) + eps)) * w) (the plain-weight RMSNorm with a fused residual add).
struct RmsArgs { const uint16_t *x, *res, *w; uint16_t *out, *res_out; long ldx, ldo; float eps; };
template <int DH>
__device__ __forceinline__ void rms_body(const RmsArgs& a) {
  __shared__ float red[8];
  const long row = blockIdx.x;
  const uint16_t* x = a.x + row * a.ldx;
  float z[DH / 256];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < DH / 256; ++i) {
    const int c = threadIdx.x + i * 256;
    float v = b2f(x[c]);
    if (a.res) v = rbf(v + b2f(a.res[row * DH + c]));
    z[i] = v;
    ss += v * v;
  }
  ss = block_sum256(ss, red);
  const float s = rsqrtf(ss * (1.f / DH) + a.eps);
#pragma unroll
  for (int i = 0; i < DH / 256; ++i) {
    const int c = threadIdx.x + i * 256;
    if (a.res_out) a.res_out[row * DH + c] = f2b(z[i]);
    a.out[row * a.ldo + c] = f2b(rbf(z[i] * s) * b2f(a.w[c]));
  }
}
extern "C" __global__ __launch_bounds__(256) void drf_rms(const RmsArgs a) { rms_body<MODEL_DRAFT_DIM>(a); }

// ------------------------------------------------------------------------------------------------ grouped 2-tap conv (DFlashGroupedConv)
// d: the kernel projection's rows [rows][ldd], this side's two tap blocks of DH / 16 group coefficients at column `doff` (tap 0, tap 1); base: this side's [2][DH] bf16;
// row j of a block of 8: out[j] = (base0 + d0[j, g]) * x[j] + (j >= 1 ? (base1 + d1[j, g]) * x[j - 1] : 0), fp32, one bf16 rounding; group g = channel / 16.
// nb blocks (grid z; 0 means 1) are consecutive groups of 8 rows: several sessions' drafts in one launch (Qwen4's batched step).
struct ConvArgs { const uint16_t *x, *d, *base; uint16_t* out; long ldx, ldd, ldo; int doff, nb; };
template <int DH>
__device__ __forceinline__ void conv_body(const ConvArgs& a) {
  const int c = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
  if (c >= DH) return;
  const int g = c >> 4;
  const long row = (long)blockIdx.z * BLK + j;
  const uint16_t* d = a.d + row * a.ldd + a.doff;
  float acc = (b2f(a.base[c]) + b2f(d[g])) * b2f(a.x[row * a.ldx + c]);
  if (j >= 1) acc += (b2f(a.base[DH + c]) + b2f(d[DH / 16 + g])) * b2f(a.x[(row - 1) * a.ldx + c]);
  a.out[row * a.ldo + c] = f2b(acc);
}
extern "C" __global__ __launch_bounds__(256) void drf_conv(const ConvArgs a) { conv_body<MODEL_DRAFT_DIM>(a); }

// ------------------------------------------------------------------------------------------------ q / k norm + RoPE, K / V into the fp8 ring
// One workgroup of 128 threads per (row, head): heads 0..nq-1 are query heads (output bf16 q [row][nq][128]), then nkv k heads (norm + RoPE, fp8 into the ring), then nkv v
// heads (fp8 into the ring). The row's position is pos0 + row (pos0 from the device, *pos0); a row with row >= *nrows writes nothing (the context rows of a step are
// as many as it accepted). Ring layout: [kv head][RING][256 bytes: K 128 | V 128]; position p lives at p % RING. cos / sin: computed in fp32 then rounded to bf16.
// With rings set, grid z is a sequence b of several (Qwen4's batched step): its ring rings[b], its rows row0[b] + row for row < nrows[b] at positions pos0[b] + row.
struct PrepArgs {
  const uint16_t* qkv; long ld; int qoff, koff, voff;   // column offsets of q, k, v in the row (qoff < 0: no query)
  const uint16_t *qn, *kn;                              // per-head norm weights [128]
  uint16_t* q;                                          // [rows][nq][128] bf16
  uint8_t* ring;
  const int *pos0, *nrows;
  float eps;
  uint8_t* const* rings;
  const int* row0;
  int nb;
};
template <int NQ, int NKV>
__device__ __forceinline__ void prep_body(const PrepArgs& a) {
  __shared__ float red[4];
  __shared__ float xs[HD];
  const int b = blockIdx.z, hh = blockIdx.y, t = threadIdx.x;
  if ((int)blockIdx.x >= a.nrows[b]) return;
  const int pos = a.pos0[b] + blockIdx.x, row = (a.rings ? a.row0[b] : 0) + blockIdx.x;
  uint8_t* const ring = a.rings ? a.rings[b] : a.ring;
  const bool isq = hh < NQ, isk = !isq && hh < NQ + NKV;
  if (isq && a.qoff < 0) return;
  const int kvh = isq ? 0 : isk ? hh - NQ : hh - NQ - NKV;
  const uint16_t* src = a.qkv + (long)row * a.ld + (isq ? a.qoff + hh * HD : isk ? a.koff + kvh * HD : a.voff + kvh * HD);
  float v = b2f(src[t]);
  if (!isq && !isk) {   // V: straight to fp8
    ring[((long)kvh * RING + (pos & (RING - 1))) * 256 + HD + t] = to_fp8(v);
    return;
  }
  float ss = v * v;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
  if ((t & 31) == 0) red[t >> 5] = ss;
  __syncthreads();
  const float tot = red[0] + red[1] + red[2] + red[3];
  const float s = rsqrtf(tot * (1.f / HD) + a.eps);
  v = rbf(rbf(v * s) * b2f((isq ? a.qn : a.kn)[t]));
  xs[t] = v;
  __syncthreads();
  const int i = t & 63;   // neox: pairs (i, i + 64)
  const float inv = 1.0f / powf(MODEL_DRAFT_ROPE_THETA, (float)(2 * i) / 128.0f);
  const float f = (float)pos * inv;
  const float c = rbf(cosf(f)), sn = rbf(sinf(f));
  const float x1 = xs[i], x2 = xs[i + 64];
  const float o = t < 64 ? x1 * c - x2 * sn : x2 * c + x1 * sn;
  if (isq) a.q[((long)row * NQ + hh) * HD + t] = f2b(o);
  else ring[((long)kvh * RING + (pos & (RING - 1))) * 256 + t] = to_fp8(rbf(o));
}
extern "C" __global__ __launch_bounds__(128) void drf_prep(const PrepArgs a) { prep_body<MODEL_DRAFT_Q_HEADS, MODEL_DRAFT_KV_HEADS>(a); }

// ------------------------------------------------------------------------------------------------ block attention
// 8 query rows (anchor + 7 mask slots) at positions pa .. pa + 7 against the ring: key position kp is visible to the query at position qp iff max(lo, qp - 2047) <= kp < pa + 8
// (non-causal inside the block: a query also sees the later block rows), and kp <= qp too when causal. A workgroup takes 4 query heads (32 rows: 4 heads x 8 block rows) of
// one kv head: Qwen3.8's 4 heads per kv head make it one group per kv head, Qwen4's 8 two (64 rows would not fit the LDS). Pass A: grid (head group, key tile of 128):
// per tile the partial softmax (m, l) and the unnormalised output of the group's 32 rows; pass B merges the tiles. Keys: positions kmin .. pa + 7 with
// kmin = max(lo, pa - 2047) (the first row's bound). With rings set, grid z is a block b of several (Qwen4's batched step): its ring rings[b], its pa[b] and lo[b],
// its 8 query and output rows after b blocks', its partials after b blocks' (NQ / 4 groups each).
#define TILE 128
#define NTILES 17   // (WIN + BLK) / TILE rounded up: the longest key range is 2055 positions
struct AttnArgs {
  const uint16_t* q;      // [8][nq][128] bf16
  const uint8_t* ring;
  float* part;            // [head group][NTILES][32 rows][130]: o[128], m, l
  uint16_t* out;          // [8][nq][128] bf16
  const int *pa, *lo;
  float scale;
  const uint8_t* const* rings;
  int nb;
};
typedef short drf_v8s __attribute__((ext_vector_type(8)));
typedef float drf_v8f __attribute__((ext_vector_type(8)));
// two floats as bf16 (low, high), truncating: exact for the values of an fp8 byte (their low 16 bits are zero)
__device__ __forceinline__ unsigned pk_trunc(float lo, float hi) { return (__builtin_bit_cast(unsigned, lo) >> 16) | (__builtin_bit_cast(unsigned, hi) & 0xffff0000u); }

// QK^T and P V on bf16 WMMA (fp32 sums). Operands: K (fp8) and V (fp8) are exact in bf16, Q is bf16, P is split into two bf16 terms (hi + lo, ~16 mantissa bits). WMMA layouts as tq_gemv.hip's
// bf16 path: A lane = row l % 16, 8 consecutive k at 8 (l / 16); B lane = column l % 16, the same k; D lane = column l % 16, rows 8 (l / 16) + i. The mapping of k to the head dimension (QK) or to
// the keys (PV) is free as long as A and B agree; QK takes d = 32 c + 16 hk + 8 e + j for k-step 2 c + e so that a lane's 16 K bytes are one load.
template <int NQ, int NKV, bool CAUSAL>
__device__ __forceinline__ void attn_a_body(const AttnArgs& a) {
  __shared__ __attribute__((aligned(16))) uint16_t qb[32][HD + 8];
  __shared__ __attribute__((aligned(16))) float sc[32][TILE + 4];
  __shared__ __attribute__((aligned(16))) uint8_t vs[TILE][HD];
  const int grp = blockIdx.x, kvh = grp * 4 / (NQ / NKV), tile = blockIdx.y, tid = threadIdx.x, b = blockIdx.z;
  const int pa = a.pa[b], lo = a.lo[b];
  const uint8_t* const ring = a.rings ? a.rings[b] : a.ring;
  const uint16_t* const qin = a.q + (long)b * BLK * NQ * HD;
  const int kmin = max(lo, pa - (WIN - 1)), kend = pa + BLK;   // exclusive
  const int k0 = kmin + tile * TILE;
  float* po = a.part + (((long)b * (NQ / 4) + grp) * NTILES + tile) * 32 * 130;
  if (k0 >= kend) {
    for (int i = tid; i < 32; i += 256) { po[i * 130 + 128] = -INFINITY; po[i * 130 + 129] = 0.f; }
    return;
  }
  const int nk = min(TILE, kend - k0);
  const int wave = tid >> 5, lane = tid & 31, tok = lane & 15, hk = lane >> 4;
  // queries: row r = (block row j = r / 4, head hq = grp * 4 + r % 4), kept as bf16
  {
    const int r = tid >> 3, c = tid & 7;
    const uint4* src = reinterpret_cast<const uint4*>(qin + ((long)(r >> 2) * NQ + grp * 4 + (r & 3)) * HD) + 2 * c;
    uint4* dst = reinterpret_cast<uint4*>(&qb[r][16 * c]);
    dst[0] = src[0];
    dst[1] = src[1];
  }
  // V tile (bytes; rows past the key range are zero, so p = 0 never meets a NaN pattern)
  {
    const int key = tid & (TILE - 1), half = tid >> 7;
    const uint8_t* vr = ring + ((long)kvh * RING + ((k0 + key) & (RING - 1))) * 256 + HD + 64 * half;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<uint4*>(&vs[key][64 * half + 16 * i]) = key < nk ? *reinterpret_cast<const uint4*>(vr + 16 * i) : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  // scores: wave w takes the 16 keys 16 w .. 16 w + 15 against all 32 query rows (two column tiles)
  {
    const uint8_t* kr = ring + ((long)kvh * RING + ((k0 + 16 * wave + tok) & (RING - 1))) * 256;
    drf_v8f d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, d1 = d0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 u = *reinterpret_cast<const uint4*>(kr + 32 * c + 16 * hk);
      const unsigned wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        unsigned af[4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const unsigned x = wd[2 * e + q];
          af[2 * q] = pk_trunc(__builtin_amdgcn_cvt_f32_fp8(x, 0), __builtin_amdgcn_cvt_f32_fp8(x, 1));
          af[2 * q + 1] = pk_trunc(__builtin_amdgcn_cvt_f32_fp8(x, 2), __builtin_amdgcn_cvt_f32_fp8(x, 3));
        }
        const drf_v8s A = __builtin_bit_cast(drf_v8s, make_uint4(af[0], af[1], af[2], af[3]));
        const int dc = 32 * c + 16 * hk + 8 * e;
        const drf_v8s B0 = __builtin_bit_cast(drf_v8s, *reinterpret_cast<const uint4*>(&qb[tok][dc]));
        const drf_v8s B1 = __builtin_bit_cast(drf_v8s, *reinterpret_cast<const uint4*>(&qb[16 + tok][dc]));
        d0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, B0, d0);
        d1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, B1, d1);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int r = 16 * nt + tok;
      const int bound = max(lo, pa + (r >> 2) - (WIN - 1));   // the query row's first visible key
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int key = 16 * wave + 8 * hk + i;
        float s = (nt ? d1[i] : d0[i]) * a.scale;
        if (key >= nk || k0 + key < bound || (CAUSAL && k0 + key > pa + (r >> 2))) s = -INFINITY;
        sc[r][key] = s;
      }
    }
  }
  __syncthreads();
  // softmax statistics: 8 waves x 4 rows
  for (int rr = 0; rr < 4; ++rr) {
    const int r = wave * 4 + rr;
    float m = -INFINITY;
    for (int j = lane; j < TILE; j += 32) m = fmaxf(m, sc[r][j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, lane_xor(m, o));
    float l = 0.f;
    for (int j = lane; j < TILE; j += 32) {
      const float p = m == -INFINITY ? 0.f : __expf(sc[r][j] - m);
      sc[r][j] = p;
      l += p;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += lane_xor(l, o);
    if (lane == 0) { po[r * 130 + 128] = m; po[r * 130 + 129] = l; }
  }
  __syncthreads();
  // o[r][d] = sum_key p[r][key] v[key][d]: wave w takes the 16 head-dimension rows 16 w .. 16 w + 15 (A = V^T: lane = d, keys 16 s + 8 hk + j), B = p of the lane's query column
  {
    drf_v8f o0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, o1 = o0;
    const int dv = 16 * wave + tok;
#pragma unroll
    for (int s = 0; s < TILE / 16; ++s) {
      const int kb = 16 * s + 8 * hk;
      unsigned af[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) af[q] = pk_trunc(from_fp8(vs[kb + 2 * q][dv]), from_fp8(vs[kb + 2 * q + 1][dv]));
      const drf_v8s A = __builtin_bit_cast(drf_v8s, make_uint4(af[0], af[1], af[2], af[3]));
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float4 p0 = *reinterpret_cast<const float4*>(&sc[16 * nt + tok][kb]);
        const float4 p1 = *reinterpret_cast<const float4*>(&sc[16 * nt + tok][kb + 4]);
        const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        unsigned hi[4], lw[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const uint16_t h0 = f2b(pv[2 * q]), h1 = f2b(pv[2 * q + 1]);
          hi[q] = (unsigned)h0 | ((unsigned)h1 << 16);
          lw[q] = (unsigned)f2b(pv[2 * q] - b2f(h0)) | ((unsigned)f2b(pv[2 * q + 1] - b2f(h1)) << 16);
        }
        const drf_v8s Bh = __builtin_bit_cast(drf_v8s, make_uint4(hi[0], hi[1], hi[2], hi[3]));
        const drf_v8s Bl = __builtin_bit_cast(drf_v8s, make_uint4(lw[0], lw[1], lw[2], lw[3]));
        if (nt == 0) {
          o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, Bh, o0);
          o0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, Bl, o0);
        } else {
          o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, Bh, o1);
          o1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(A, Bl, o1);
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float* dst = po + (16 * nt + tok) * 130 + 16 * wave + 8 * hk;
      const drf_v8f& o = nt ? o1 : o0;
#pragma unroll
      for (int i = 0; i < 8; i += 2) *reinterpret_cast<float2*>(dst + i) = make_float2(o[i], o[i + 1]);
    }
  }
}

extern "C" __global__ __launch_bounds__(256) void drf_attn_a(const AttnArgs a) { attn_a_body<MODEL_DRAFT_Q_HEADS, MODEL_DRAFT_KV_HEADS, MODEL_DRAFT_CAUSAL>(a); }

template <int NQ>
__device__ __forceinline__ void attn_b_body(const AttnArgs& a) {
  const int r = blockIdx.x, grp = blockIdx.y, d = threadIdx.x, b = blockIdx.z;   // r: 0..31 (block row j = r / 4, head grp * 4 + r % 4)
  const float* p = a.part + ((long)b * (NQ / 4) + grp) * NTILES * 32 * 130;
  float m = -INFINITY;
  for (int t = 0; t < NTILES; ++t) m = fmaxf(m, p[((long)t * 32 + r) * 130 + 128]);
  float l = 0.f, o = 0.f;
  for (int t = 0; t < NTILES; ++t) {
    const float mt = p[((long)t * 32 + r) * 130 + 128];
    if (mt == -INFINITY) continue;
    const float w = __expf(mt - m);
    l += w * p[((long)t * 32 + r) * 130 + 129];
    o += w * p[((long)t * 32 + r) * 130 + d];
  }
  a.out[(((long)b * BLK + (r >> 2)) * NQ + grp * 4 + (r & 3)) * HD + d] = f2b(l > 0.f ? o / l : 0.f);
}
extern "C" __global__ __launch_bounds__(128) void drf_attn_b(const AttnArgs a) { attn_b_body<MODEL_DRAFT_Q_HEADS>(a); }

// ------------------------------------------------------------------------------------------------ top-16 of the logits, selector walk
// The logits rows y [R][ldy] bf16 are in the lm_head's stacked order (ids maps a column to its token; ids >= nvocab are padding). Per row the 16 largest (ties: the lowest
// token id) as (logit fp32, token id). Pass A: grid (row, 64 slices) each keeps its slice's 16 best; pass B merges the 64 x 16 candidates of a row.
#define TKS 64
struct TkArgs { const uint16_t* y; long ldy; const int* ids; int V, nvocab; float* pv; int* pi; float* ov; int* oi; };
__device__ __forceinline__ bool better(float v, int t, float bv, int bt) { return v > bv || (v == bv && t < bt); }

// one round of "block argmax over per-thread candidates"; returns the winning thread's (value, id) to everyone
__device__ __forceinline__ void block_argmax(float v, int t, float* rv, int* rt, float& wv, int& wt) {
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float v2 = lane_xor(v, o);
    const int t2 = lane_xor(t, o);
    if (better(v2, t2, v, t)) { v = v2; t = t2; }
  }
  __syncthreads();
  if (lane == 0) { rv[wave] = v; rt[wave] = t; }
  __syncthreads();
  v = rv[0]; t = rt[0];
  for (int w = 1; w < 8; ++w)
    if (better(rv[w], rt[w], v, t)) { v = rv[w]; t = rt[w]; }
  wv = v; wt = t;
}

extern "C" __global__ __launch_bounds__(256) void drf_topk_a(const TkArgs a) {
  __shared__ float rv[8];
  __shared__ int rt[8];
  const int row = blockIdx.x, sl = blockIdx.y, tid = threadIdx.x;
  const int per = (a.V + TKS - 1) / TKS, c0 = sl * per, c1 = min(a.V, c0 + per);
  const int n = (per + 255) / 256;   // <= 16 per thread
  float v[16];
  int id[16];
  for (int i = 0; i < 16; ++i) {
    const int c = c0 + tid + i * 256;
    v[i] = -INFINITY; id[i] = 0x7fffffff;
    if (i < n && c < c1) {
      const int t = a.ids[c];
      if (t < a.nvocab) { v[i] = b2f(a.y[(long)row * a.ldy + c]); id[i] = t; }
    }
  }
  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY; int bt = 0x7fffffff, bi = -1;
    for (int i = 0; i < 16; ++i)
      if (better(v[i], id[i], bv, bt)) { bv = v[i]; bt = id[i]; bi = i; }
    float wv; int wt;
    block_argmax(bv, bt, rv, rt, wv, wt);
    if (tid == 0) { a.pv[((long)row * TKS + sl) * 16 + k] = wv; a.pi[((long)row * TKS + sl) * 16 + k] = wt; }
    if (bi >= 0 && bt == wt && bv == wv) { v[bi] = -INFINITY; id[bi] = 0x7fffffff; }
  }
}

extern "C" __global__ __launch_bounds__(256) void drf_topk_b(const TkArgs a) {
  __shared__ float rv[8];
  __shared__ int rt[8];
  const int row = blockIdx.x, tid = threadIdx.x;
  float v[4];
  int id[4];
  for (int i = 0; i < 4; ++i) {
    v[i] = a.pv[((long)row * TKS) * 16 + tid + i * 256];
    id[i] = a.pi[((long)row * TKS) * 16 + tid + i * 256];
  }
  for (int k = 0; k < 16; ++k) {
    float bv = -INFINITY; int bt = 0x7fffffff, bi = -1;
    for (int i = 0; i < 4; ++i)
      if (better(v[i], id[i], bv, bt)) { bv = v[i]; bt = id[i]; bi = i; }
    float wv; int wt;
    block_argmax(bv, bt, rv, rt, wv, wt);
    if (tid == 0) { a.ov[row * 16 + k] = wv; a.oi[row * 16 + k] = wt; }
    if (bi >= 0 && bt == wt && bv == wv) { v[bi] = -INFINITY; id[bi] = 0x7fffffff; }
  }
}

// Selector (candidate_selector): per position s (0..6) with h = hidden_projection(hidden row s + 1) [256] bf16, candidates cand[s][0..15], logits u[s][..]: walking from
// prev = 0, score(c) = u[s][c] + sum_r bf16(pred[pid][r] * h[r]) * succ[cand[s][c]][r], pid = anchor for s = 0 else cand[s - 1][prev]; the draft is the argmax (ties: the
// lower index), which becomes prev. Only the row of the chosen predecessor is ever needed, so the walk computes 16 scores per position. One workgroup of 256 threads
// a block; block b of nb (Qwen4's batched step) reads h, u and cand 8 rows a block apart (its 7 and the next block's anchor row) and anchor[b], and writes out + 8 b.
struct SelArgs {
  const uint16_t *h;        // [7][256] bf16
  const int8_t *pred, *succ;      // [vocab][256] int8
  const float *pred_s, *succ_s;   // [vocab][2] f32, one a 128 (the q8 convention of the linears)
  const float* u; const int* cand;   // [7][16]
  const long long* anchor;  // the anchor token (device)
  int vocab;
  int* out;                 // [7] draft tokens
  int nb;
  int np, bs;               // positions to draft (0: 7); the rows a block apart in h, u and cand (0: BLK)
};
// the 16 values of codebook row `row` from column part * 16 (a part never crosses a 128 block)
__device__ __forceinline__ void cb_row(const int8_t* t, const float* sc, int row, int part, float* o) {
  const int8_t* q = t + (long)row * 256 + part * 16;
  const float f = sc[row * 2 + (part >> 3)];
#pragma unroll
  for (int r = 0; r < 16; ++r) o[r] = (float)q[r] * f;
}
extern "C" __global__ __launch_bounds__(256) void drf_select(const SelArgs a) {
  __shared__ float hs[256];
  __shared__ float sc[16];
  __shared__ int pv;
  const int tid = threadIdx.x, c = tid >> 4, part = tid & 15, b = blockIdx.x;
  const int np = a.np ? a.np : 7, bs = a.bs ? a.bs : BLK;
  const uint16_t* const h = a.h + (long)b * bs * 256;
  const float* const u = a.u + b * bs * 16;
  const int* const cand = a.cand + b * bs * 16;
  int* const out = a.out + b * BLK;
  int prev = 0;
  for (int s = 0; s < np; ++s) {
    int pid = s == 0 ? (int)a.anchor[b] : cand[(s - 1) * 16 + prev];
    pid = min(max(pid, 0), a.vocab - 1);
    hs[tid] = b2f(h[s * 256 + tid]);
    __syncthreads();
    const int cid = cand[s * 16 + c];
    float pv16[16], sv16[16];
    cb_row(a.pred, a.pred_s, pid, part, pv16);
    cb_row(a.succ, a.succ_s, cid, part, sv16);
    float acc = 0.f;
#pragma unroll
    for (int r = 0; r < 16; ++r) acc += rbf(pv16[r] * hs[part * 16 + r]) * sv16[r];
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) acc += lane_xor(acc, o);
    if (part == 0) sc[c] = u[s * 16 + c] + acc;
    __syncthreads();
    if (tid == 0) {
      int bi = 0;
      for (int i = 1; i < 16; ++i)
        if (sc[i] > sc[bi]) bi = i;
      pv = bi;
      out[s] = cand[s * 16 + bi];
    }
    __syncthreads();
    prev = pv;
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------------ context plumbing
// dst[row][slot * DH + c] = src[row][c] for `rows` rows of one aux state (the concatenation fc reads)
struct PutArgs { const uint16_t* src; uint16_t* dst; long ldd; int slot, rows; };
template <int DH>
__device__ __forceinline__ void put_body(const PutArgs& a) {
  const long row = blockIdx.y;
  for (int c = blockIdx.x * 256 + threadIdx.x; c < DH; c += gridDim.x * 256) a.dst[row * a.ldd + (long)a.slot * DH + c] = a.src[row * DH + c];
}
extern "C" __global__ __launch_bounds__(256) void drf_put(const PutArgs a) { put_body<MODEL_DRAFT_DIM>(a); }

// the MLP's activation where the down projection cannot take it on load (Qwen4's bf16 linear): out[r][c] = silu(g) * u in f32, one rounding; x [rows][ldx] holds
// gate [0, n) then up [n, 2n)
struct ActArgs { const uint16_t* x; uint16_t* out; long ldx, ldo; int n; };
extern "C" __global__ __launch_bounds__(256) void drf_act(const ActArgs a) {
  const long r = blockIdx.y;
  for (int c = blockIdx.x * 256 + threadIdx.x; c < a.n; c += gridDim.x * 256) {
    const float g = b2f(a.x[r * a.ldx + c]), u = b2f(a.x[r * a.ldx + a.n + c]);
    a.out[r * a.ldo + c] = f2b(g / (1.f + __expf(-g)) * u);
  }
}

// ids of the block: [anchor token, mask, mask, ...] (int64) from the device anchor
struct IdsArgs { const long long* anchor; long long* ids; long long mask; };
extern "C" __global__ void drf_ids(const IdsArgs a) {
  const int i = threadIdx.x;
  if (i < BLK) a.ids[i] = i == 0 ? *a.anchor : a.mask;
}
