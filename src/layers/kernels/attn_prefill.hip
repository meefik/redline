// Prefill attention on paged fp8 KV for gfx1201: causal, fp8 query (static
// query quantisation), head size D = 128 or 256, on the fp8 WMMA unit. Numerics recipe
// (exp2 online softmax with the lazy rescale, P scaled by 64 into e4m3, fp32 accumulation).
//
// Grid (query heads, M tiles (longest first), sequences). A workgroup holds 16 NW query rows of one head, 16 per wave.
// Keys go in stages of 16 KT (KT tiles of 16 keys); every wave loads part of each stage (K: 16-byte rows in the WMMA
// A-operand lane order of attn_verify.hip; V through the transposing load global_load_tr_b64 in B-operand order) into
// a two-deep LDS ring, the next stage's loads in flight in registers while the current stage is computed; one LDS-only
// barrier per stage. S^T = K Q^T (Q in registers, B operand), so S^T's accumulator layout is P's A-operand layout and P
// goes to the PV WMMA in registers (attn_verify.hip). Waves skip the tiles past their own diagonal; causal masking only
// on the tiles that need it.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include <type_traits>

typedef int ap_v2i __attribute__((ext_vector_type(2)));
typedef float ap_v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float ap_xor16(float v) {
  return __builtin_bit_cast(float, (int)__builtin_amdgcn_permlanex16((unsigned)__builtin_bit_cast(int, v),
                                                                     (unsigned)__builtin_bit_cast(int, v),
                                                                     0x76543210u, 0xfedcba98u, false, false));
}

__device__ __forceinline__ void ap_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

struct APArgs {
  const uint8_t* q; long sqt, sqh;                       // fp8 query (T, HQ, D)
  const uint8_t* k; const uint8_t* v; long skb, skn, skh, svb, svn, svh;   // fp8 caches (blocks, page, HK, D), bytes
  __hip_bfloat16* o; long sot, soh;                      // bf16 output (T, HQ, D)
  const int* cu; const int* su; const int* bt; long sbt; // cu_seqlens_q, seqused_k, block table
  const float* qs; const float* ks; const float* vs;     // per-tensor scales (first element)
  float sm_scale;
  int gqa, page, ntm;                                    // ntm: the grid's M tiles
  const uint16_t* sink; long ssk;                        // WS: bf16 sink logit of (token, head) at sink[token * ssk + head]
  int window;                                            // WS: a query sees only the last `window` keys (itself included)
  const uint16_t* rel; long srm, srh; int nrel;          // WS: bf16 score bias of (token, head) at distance d < nrel: rel[token * srm + head * srh + d] (0 past nrel)
  int full;                                              // read by the launcher only: it picks the _full instance
};

constexpr float AP_TAU = 2.f;

// WS: Inkling's attention: a sliding window, an attention sink and a relative-position score bias. The sink is one more key of value zero: it starts the running softmax (max = the sink logit, sum = 1), so a tile
// without a visible key leaves a row as it is and no -inf guard is needed; a window without a sink is not built (a row could start with a max of -inf).
// FULL: not causal, every query sees all `ctx` keys (Qwen4's vision tower).
template <int D, int NW, int KT, bool WS, bool FULL = false>
__device__ __forceinline__ void attn_prefill_body(const APArgs& a) {
  constexpr int KS2 = D / 32;                // K operand loads (16 bytes, 2 WMMA k-steps) per lane and 16-key tile
  constexpr int NC = D / 16;                 // output column tiles = V operand loads (8 bytes) per lane and tile
  constexpr int KB = KS2 * 32 * 16;          // K part of a tile in LDS
  constexpr int SB = KB + NC * 32 * 8;       // one 16-key tile (K + V)
  constexpr int TB = KT * SB;                // one stage
  constexpr int BM = 16 * NW, BN = 16 * KT;
  constexpr int KC = (KT * KS2 + NW - 1) / NW, VC = (KT * NC + NW - 1) / NW;   // chunks per wave and stage
  // chunk guards only when the waves do not split a stage evenly (a guard on the wave index is an exec-masked branch,
  // and the compiler then waits for every load in flight at its join)
  constexpr bool KG = KT * KS2 % NW != 0, VG = KT * NC % NW != 0;
  __shared__ __attribute__((aligned(16))) uint8_t lds[2 * TB];
  const int h = blockIdx.x, seq = blockIdx.z;
  const int win = a.window > 0 ? a.window : 0x7fffffff;   // WS: 0 = no window (a sink only)
  const int mt = a.ntm - 1 - (int)blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int n = lane & 15, g = lane >> 4;
  const int q0 = a.cu[seq], qlen = a.cu[seq + 1] - q0;
  if (mt * BM >= qlen) return;
  const int ctx = a.su[seq], pos0 = ctx - qlen;
  const int kvh = h / a.gqa;
  const int hi = FULL ? ctx : min(ctx, pos0 + min(qlen, (mt + 1) * BM));   // keys the workgroup sees
  const int ntiles = (hi + BN - 1) / BN;
  const int t0 = WS ? max(0, pos0 + mt * BM - win + 1) / BN : 0;   // the first stage with a key the workgroup's first query sees
  const int wq0 = mt * BM + 16 * wave;                         // this wave's first query
  const bool active = wq0 < qlen;
  const int whi = FULL ? ctx : min(ctx, pos0 + wq0 + 16);      // keys this wave sees
  const int wfull = FULL ? ctx : pos0 + wq0 + 1;               // keys every query of the wave sees
  const int* btr = a.bt + seq * a.sbt;

  // ---- loads: lane l, K chunk (tile kt, s): key 16 kt + l % 16, head dimension [g D/2 + 16 s, +16); V chunk (kt, c):
  // the transposing load's address for key 16 kt + 8 (l / 16) + (l & 3) + 4 ((l >> 3) & 1), column 8 ((l >> 2) & 1) + 16 c
  const long koff = kvh * a.skh + (long)n * a.skn + g * (D / 2);
  const long voff = kvh * a.svh + (long)(8 * g + (n & 3) + 4 * (n >> 3)) * a.svn + 8 * ((n >> 2) & 1);
  uint4 rk[KC];
  ap_v2i rv[VC];
  // stages are issued in order: the page and the offset in it advance without a division
  int ipg = t0 * BN / a.page, itk = t0 * BN % a.page;
  auto issue = [&](int) {
    const long blk = btr[ipg];
    const long tk = itk;
    itk += BN;
    if (itk >= a.page) {
      itk = 0;
      ++ipg;
    }
    const uint8_t* kp = a.k + blk * a.skb + tk * a.skn + koff;
    const uint8_t* vp = a.v + blk * a.svb + tk * a.svn + voff;
#pragma unroll
    for (int i = 0; i < KC; ++i) {
      const int j = wave + NW * i;
      if (!KG || j < KT * KS2) rk[i] = *reinterpret_cast<const uint4*>(kp + (j / KS2) * 16 * a.skn + 16 * (j % KS2));
    }
#pragma unroll
    for (int i = 0; i < VC; ++i) {
      const int j = wave + NW * i;
      if (!VG || j < KT * NC)
        rv[i] = __builtin_amdgcn_global_load_tr_b64_v2i32((ap_v2i*)(vp + (j / NC) * 16 * a.svn + 16 * (j % NC)));
    }
  };
  auto put = [&](int t) {
    uint8_t* dst = lds + (t & 1) * TB;
    const int lim = ctx - t * BN;              // valid keys from the stage start (keys past ctx: zeros)
#pragma unroll
    for (int i = 0; i < KC; ++i) {
      const int j = wave + NW * i;
      if (!KG || j < KT * KS2) {
        const int kt = j / KS2, s = j % KS2;
        const uint32_t mk = 16 * kt + n < lim ? ~0u : 0u;
        *reinterpret_cast<uint4*>(dst + kt * SB + (s * 32 + lane) * 16) =
            make_uint4(rk[i].x & mk, rk[i].y & mk, rk[i].z & mk, rk[i].w & mk);
      }
    }
#pragma unroll
    for (int i = 0; i < VC; ++i) {
      const int j = wave + NW * i;
      if (!VG || j < KT * NC) {
        const int kt = j / NC, c = j % NC;
        const int vc = min(max(lim - 16 * kt - 8 * g, 0), 8);
        const uint64_t mv = vc >= 8 ? ~0ull : ((1ull << (8 * vc)) - 1);
        *reinterpret_cast<ap_v2i*>(dst + kt * SB + KB + (c * 32 + lane) * 8) =
            ap_v2i{rv[i].x & (int)(uint32_t)mv, rv[i].y & (int)(uint32_t)(mv >> 32)};
      }
    }
  };

  // ---- Q rows wq0 + n (B operand of S^T), accumulator rows wq0 + 8 g + i
  ap_v2i qb[2 * KS2];
  {
    const int tq = min(wq0 + n, qlen - 1);
    const uint8_t* src = a.q + (long)(q0 + tq) * a.sqt + (long)h * a.sqh + g * (D / 2);
#pragma unroll
    for (int s = 0; s < KS2; ++s) {
      const uint4 u = *reinterpret_cast<const uint4*>(src + 16 * s);
      qb[2 * s] = ap_v2i{(int)u.x, (int)u.y};
      qb[2 * s + 1] = ap_v2i{(int)u.z, (int)u.w};
    }
  }
  // Q's loads go out before stage 0's (the load counter is in order: stage 0's wait then covers Q, and the loop needs
  // no wait for it)
  __builtin_amdgcn_sched_barrier(0);
  const float qk_scale = a.sm_scale * a.ks[0] * a.qs[0] * 1.4426950408889634f;
  const int qpos = pos0 + wq0 + n;
  const uint16_t* relp = WS ? a.rel + (long)(q0 + min(wq0 + n, qlen - 1)) * a.srm + (long)h * a.srh : nullptr;
  const float bscale = 1.4426950408889634f / qk_scale;   // the bias in the units of the raw logits
  ap_v8f acc[NC];
  float m_i = -INFINITY, l_i = 0.f;
  if constexpr (WS) {   // the sink: max = its logit, 64 P = 64; the two lanes of a row (g) hold halves of its sum, one of them the sink's
    m_i = __bfloat162float(__builtin_bit_cast(__hip_bfloat16, a.sink[(long)(q0 + min(wq0 + n, qlen - 1)) * a.ssk + h])) * 1.4426950408889634f;
    l_i = g == 0 ? 64.f : 0.f;
  }
#pragma unroll
  for (int c = 0; c < NC; ++c) acc[c] = ap_v8f{0, 0, 0, 0, 0, 0, 0, 0};

  // One 16-key tile: S^T, the online softmax, O += P V. MASK: causal / context-end mask (the wave's diagonal tiles).
  // No -inf guards: key 0 is visible to every row, so after the first tile every row's max is finite (before it,
  // exp2(-inf) = 0 makes the first rescale a no-op on the zero accumulator); v_exp_f32 directly (exp2 of the scaled
  // logits, flushing results below 2^-126 to zero, which the fp8 P cannot hold anyway).
  auto tile = [&](const uint8_t* kt_p, int n0, auto mask) {
    ap_v8f s0 = ap_v8f{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < KS2; ++s) {
      const uint4 u = *reinterpret_cast<const uint4*>(kt_p + (s * 32 + lane) * 16);
      s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(ap_v2i{(int)u.x, (int)u.y}, qb[2 * s], s0);
      s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(ap_v2i{(int)u.z, (int)u.w}, qb[2 * s + 1], s0);
    }
    // raw logits; the max in raw units (qk_scale > 0), the running max m_i in scaled log2 units. p64 = 64 P =
    // exp2(s qk_scale - m + 6): one FMA and one v_exp per element, already scaled for e4m3 (P <= 2^TAU, so 64 P <= 256);
    // l_i sums 64 P (the output divides by it, so the 64 cancels).
    float sv[8];
    float tmax = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x = s0[i];
      if constexpr (WS) {
        const int dist = qpos - (n0 + 8 * g + i);
        if (dist >= 0 && dist < a.nrel) x += __uint_as_float((uint32_t)relp[dist] << 16) * bscale;
      }
      if constexpr (decltype(mask)::value) {
        const int kp = n0 + 8 * g + i;
        x = (kp < ctx && (FULL || kp <= qpos) && (!WS || kp > qpos - win)) ? x : -INFINITY;
      }
      sv[i] = x;
      tmax = fmaxf(tmax, x);
    }
    tmax = fmaxf(tmax, ap_xor16(tmax));
    const float m_new = fmaxf(m_i, tmax * qk_scale);
    if (__any(m_new - m_i > AP_TAU)) {
      // each row decides for itself (the branch is wave-wide only to skip the work; a row that does not rescale multiplies by exactly 1): a row's bits do not depend on the rows
      // beside it, so not on where the chunk that holds it starts
      const bool up = m_new - m_i > AP_TAU;
      const float alpha = up ? __builtin_amdgcn_exp2f(m_i - m_new) : 1.f;
      l_i *= alpha;
      m_i = up ? m_new : m_i;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float ai = __shfl(alpha, 8 * g + i);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c][i] *= ai;
      }
    }
    const float mb = 6.f - m_i;
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      p[i] = __builtin_amdgcn_exp2f(__builtin_fmaf(sv[i], qk_scale, mb));
      l_i += p[i];
    }
    int pw0 = __builtin_amdgcn_cvt_pk_fp8_f32(p[0], p[1], 0, false);
    pw0 = __builtin_amdgcn_cvt_pk_fp8_f32(p[2], p[3], pw0, true);
    int pw1 = __builtin_amdgcn_cvt_pk_fp8_f32(p[4], p[5], 0, false);
    pw1 = __builtin_amdgcn_cvt_pk_fp8_f32(p[6], p[7], pw1, true);
    const ap_v2i pa = ap_v2i{pw0, pw1};
    const uint8_t* vt = kt_p + KB + lane * 8;
#pragma unroll
    for (int c = 0; c < NC; ++c)
      acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(pa, *reinterpret_cast<const ap_v2i*>(vt + c * 256),
                                                                     acc[c]);
  };

  issue(t0);
  put(t0);
  if (ntiles > t0 + 1) issue(t0 + 1);
  ap_sync();
  for (int t = t0; t < ntiles; ++t) {
    if (active) {
      const uint8_t* buf = lds + (t & 1) * TB;
      if ((t + 1) * BN <= wfull && (!WS || t * BN > pos0 + wq0 + 15 - win)) {   // the whole stage below the wave's diagonal and inside every window (uniform): no mask
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) tile(buf + kt * SB, t * BN + 16 * kt, std::false_type{});
      } else {
#pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
          const int n0 = t * BN + 16 * kt;
          if (n0 >= whi) break;                // past this wave's diagonal (uniform)
          if (WS && n0 + 16 <= pos0 + wq0 - win + 1) continue;   // before the window of the wave's first query
          tile(buf + kt * SB, n0, std::true_type{});
        }
      }
    }
    if (t + 1 < ntiles) {
      put(t + 1);
      if (t + 2 < ntiles) issue(t + 2);
    }
    ap_sync();
  }
  if (!active) return;
  l_i += ap_xor16(l_i);
  const float inv = l_i > 0.f ? a.vs[0] / l_i : 0.f;   // l_i: the row sum of 64 P
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float fi = __shfl(inv, 8 * g + i);
    const int r = wq0 + 8 * g + i;
    if (r < qlen) {
      __hip_bfloat16* dst = a.o + (long)(q0 + r) * a.sot + (long)h * a.soh + n;
#pragma unroll
      for (int c = 0; c < NC; ++c) dst[16 * c] = __float2bfloat16(acc[c][i] * fi);
    }
  }
}

#define AP_K(D, KT) extern "C" __global__ __launch_bounds__(256) void ap_##D##_8_##KT(const APArgs a) { attn_prefill_body<D, 8, KT, false>(a); }
#define AP_WS(D, KT) extern "C" __global__ __launch_bounds__(256) void ap_##D##_8_##KT##_ws(const APArgs a) { attn_prefill_body<D, 8, KT, true>(a); }
AP_K(256, 2) AP_K(256, 1) AP_K(128, 2) AP_K(128, 1)
AP_WS(128, 2) AP_WS(128, 1)
extern "C" __global__ __launch_bounds__(256) void ap_128_8_2_full(const APArgs a) { attn_prefill_body<128, 8, 2, false, true>(a); }
