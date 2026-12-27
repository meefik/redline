// A = (I + tril(beta K K^T e^(g_i - g_j), -1))^-1 per 64-token chunk of a gated-delta-rule prefill, bf16 out, for
// gfx1201: what FLA's chunk_scaled_dot_kkt_fwd + solve_tril return.
//
// One wave per (v head, chunk). Phase 1: the ten lower 16 x 16 blocks of (beta k) k^T from bf16 WMMAs (beta k rounded to
// bf16 as FLA does on RDNA, fp32 accumulation over K = 128), times e^(g_i - g_j), strictly lower (diagonal blocks
// masked to i > j), into LDS as fp32 (the strict lower triangle, rows padded to 4). Phase 2: forward substitution in fp32, row by row (Ai[i] = e_i - sum_{j < i}
// A[i][j] Ai[j]), the whole 64 x 64 inverse in registers (lane l owns columns 2 l and 2 l + 1), A[i][j] as LDS
// broadcasts (each row's dot in four partial sums); each row goes out as one bf16 pair per lane. FLA inverts the four 16 x 16 diagonal blocks the same way
// and merges them with block products; the plain substitution is the same arithmetic in a different order (its error
// against a float64 inverse is FLA's). Rows past the sequence end: k, beta, g load as zeros,
// their rows of A are zero and their stores are dropped (buffer range checks).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

typedef __bf16 gk_bf8 __attribute__((ext_vector_type(8)));
typedef float gk_f8 __attribute__((ext_vector_type(8)));
typedef unsigned gk_u4 __attribute__((ext_vector_type(4)));

// LDS row offsets (floats) of the strictly lower A: row t holds A[t][0..t), padded to a multiple of 4
struct GKOff {
  int v[65];
  constexpr GKOff() : v() {
    for (int t = 0; t < 64; ++t) v[t + 1] = v[t] + ((t + 3) & ~3);
  }
};
constexpr GKOff gk_off{};
__constant__ int gk_offs[64] = {
#define GK_O(t) gk_off.v[t]
  GK_O(0), GK_O(1), GK_O(2), GK_O(3), GK_O(4), GK_O(5), GK_O(6), GK_O(7), GK_O(8), GK_O(9), GK_O(10), GK_O(11),
  GK_O(12), GK_O(13), GK_O(14), GK_O(15), GK_O(16), GK_O(17), GK_O(18), GK_O(19), GK_O(20), GK_O(21), GK_O(22),
  GK_O(23), GK_O(24), GK_O(25), GK_O(26), GK_O(27), GK_O(28), GK_O(29), GK_O(30), GK_O(31), GK_O(32), GK_O(33),
  GK_O(34), GK_O(35), GK_O(36), GK_O(37), GK_O(38), GK_O(39), GK_O(40), GK_O(41), GK_O(42), GK_O(43), GK_O(44),
  GK_O(45), GK_O(46), GK_O(47), GK_O(48), GK_O(49), GK_O(50), GK_O(51), GK_O(52), GK_O(53), GK_O(54), GK_O(55),
  GK_O(56), GK_O(57), GK_O(58), GK_O(59), GK_O(60), GK_O(61), GK_O(62), GK_O(63)};
#undef GK_O

struct GKArgs {
  const __bf16* k; const float* beta; const float* g; __bf16* ai;
  const int* cu; const int* ci;   // cu_seqlens, chunk_indices (pairs: sequence, chunk) when varlen
  int T, H, Hg, varlen;
};

__device__ __forceinline__ __amdgpu_buffer_rsrc_t gk_rsrc(const void* p, unsigned bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0, (int)bytes, 0x31004000);
}
__device__ __forceinline__ unsigned gk_rn(float x) {   // fp32 -> bf16 bits (<< 16), round to nearest even
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ float gk_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }

extern "C" __global__ __launch_bounds__(32) void gdn_kkt(const GKArgs a) {
  __shared__ __attribute__((aligned(16))) float sA[gk_off.v[64]];   // A[t][s < t], fp32, rows at gk_off (8.3 KB)
  const int h = blockIdx.x, lane = threadIdx.x, ln = lane & 15, lg = lane >> 4;
  long bos;
  int T, c;
  if (a.varlen) {
    const int n = a.ci[2 * blockIdx.y];
    c = a.ci[2 * blockIdx.y + 1];
    bos = a.cu[n];
    T = a.cu[n + 1] - a.cu[n];
  } else {
    c = blockIdx.y % ((a.T + 63) / 64);
    bos = (long)(blockIdx.y / ((a.T + 63) / 64)) * a.T;
    T = a.T;
  }
  const int H = a.H, hg = h / (H / a.Hg), t0 = 64 * c;
  const unsigned kst = 2u * a.Hg * 128, gst = 4u * H, ast = 2u * H * 64;
  const __amdgpu_buffer_rsrc_t rK = gk_rsrc(a.k + bos * a.Hg * 128 + hg * 128, T * kst);
  const __amdgpu_buffer_rsrc_t rB = gk_rsrc(a.beta + bos * H + h, T * gst);
  const __amdgpu_buffer_rsrc_t rG = gk_rsrc(a.g + bos * H + h, T * gst);
  const __amdgpu_buffer_rsrc_t rO = gk_rsrc(a.ai + (bos * H + h) * 64, T * ast);

  // ---- phase 1: (beta k) k^T blocks (i, j <= i): A operand = beta k rows 16 i + ln, B operand = k rows 16 j + ln
  float bi[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    bi[i] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rB, (16 * i + ln) * gst, t0 * gst, 0));
  gk_f8 acc[10];
#pragma unroll
  for (int p = 0; p < 10; ++p) acc[p] = gk_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    gk_u4 raw[4], sc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      raw[i] = __builtin_bit_cast(gk_u4, __builtin_amdgcn_raw_buffer_load_b128(rK, (16 * i + ln) * kst + (16 * kt + 8 * lg) * 2,
                                                                               t0 * kst, 0));
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float lo = __builtin_bit_cast(float, raw[i][w] << 16) * bi[i];
        const float hi = __builtin_bit_cast(float, raw[i][w] & 0xffff0000u) * bi[i];
        sc[i][w] = __builtin_amdgcn_perm(gk_rn(hi), gk_rn(lo), 0x07060302u);
      }
    }
#pragma unroll
    for (int i = 0, p = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j <= i; ++j, ++p)
        acc[p] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(gk_bf8, sc[i]),
                                                                   __builtin_bit_cast(gk_bf8, raw[j]), acc[p]);
  }
  // C layout of block (i, j): lane column s = 16 j + ln, rows t = 16 i + 8 lg + e
  float gs[4], gt[4][8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    gs[i] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rG, (16 * i + ln) * gst, t0 * gst, 0));
#pragma unroll
    for (int e = 0; e < 8; ++e)
      gt[i][e] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(rG, (16 * i + 8 * lg + e) * gst, t0 * gst, 0));
  }
#pragma unroll
  for (int i = 0, p = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j <= i; ++j, ++p)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = 16 * i + 8 * lg + e, s = 16 * j + ln;
        if (s < t) sA[gk_offs[t] + s] = acc[p][e] * gk_exp(gt[i][e] - gs[j]);
      }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

  // ---- phase 2: forward substitution, lane columns 2 lane, 2 lane + 1
  float X0[64], X1[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    // four partial sums (j mod 4): the row's dot is four short FMA chains instead of one of length i
    float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
    const float4* ar = reinterpret_cast<const float4*>(sA + gk_off.v[i]);
#pragma unroll
    for (int j4 = 0; j4 < i; j4 += 4) {
      const float4 q = ar[j4 >> 2];
      const float aj[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (j4 + u < i) {
          p0[u] = __builtin_fmaf(aj[u], X0[j4 + u], p0[u]);
          p1[u] = __builtin_fmaf(aj[u], X1[j4 + u], p1[u]);
        }
    }
    const float x0 = (2 * lane == i ? 1.f : 0.f) - ((p0[0] + p0[1]) + (p0[2] + p0[3]));
    const float x1 = (2 * lane + 1 == i ? 1.f : 0.f) - ((p1[0] + p1[1]) + (p1[2] + p1[3]));
    X0[i] = x0;
    X1[i] = x1;
    __builtin_amdgcn_raw_buffer_store_b32(__builtin_amdgcn_perm(gk_rn(x1), gk_rn(x0), 0x07060302u), rO,
                                          i * ast + 4 * lane, t0 * ast, 0);
  }
}

// k (tokens, Hg, 128) bf16; beta, g (tokens, H) fp32 (g: chunk-local cumsum); ai (tokens, H, 64) bf16. Grid (H, chunks):
// varlen: chunk_indices (nchunks, 2) int32 (sequence, chunk); else N x T tokens, nchunks = N ceil(T / 64).
