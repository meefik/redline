// Chunked gated-delta-rule prefill scan for gfx1201 (bf16 WMMA): FLA's chunk_gated_delta_rule_fwd_h + chunk_fwd_o in
// one kernel, with nothing but o and the states written (the split Triton path writes h per chunk and v_new, ~1 GB per
// 16k-token layer, and reads them back). Per 64-token chunk, per v head (K = V = 128), state S (V x K) fp32:
//   kh = k S^T, r = beta (v - e^g kh), vn = A r                 (A: FLA's bf16 WY inverse, kernels/gdn_kkt.hip)
//   o  = scale (e^g q S^T + P vn), P = tril(q k^T e^(g_i - g_j))
//   S  = e^(g_last) S + (e^(g_last - g) vn)^T k
// with FLA's rounding points: S, r, P, vn (for P vn) and the decayed vn (for the update) go to bf16, products in fp32.
// One point more than FLA: after every chunk S is rounded to the fp16 it is stored in between calls (h0, ht, checkpoints). A split at a multiple of 64 (the
// server's: its prefill chunks and save points) then rounds nowhere the whole prefill does not, so both give the same bits. Carried in fp32 instead, one split
// moved a prompt's logits by a relative L2 of 0.1; fp32 states in memory would cost about 30 MB more a session and a checkpoint slot (Qwen4).
//
// Grid (H, sequences); one workgroup of 8 waves per (v head, sequence) walks the sequence's chunks; wave w owns the
// state columns v in [16 w, 16 w + 16) as eight 16 x 16 WMMA accumulators of S^T (rows k). Since a WMMA accumulator's
// lane layout is the B-operand layout of the same matrix and the A-operand layout of its transpose, S^T feeds k S^T and
// q S^T as is, r and vn feed A r and P vn as is, and P^T = k q^T comes out in P's A-operand layout. k, q (then P) and A
// of the chunk sit in LDS (16-byte chunks XOR-swizzled by row, so the A-operand reads are conflict-free); k^T (the
// update's A operand, tokens contiguous) is loaded with the transposing global_load_tr_b128 straight into LDS rows.
// The next chunk's loads are issued at the start of phase 2 and put into LDS after it (registers: phase 1 holds k S^T,
// q S^T and the P tiles, phase 2 the prefetch). Rows past the sequence end load as zeros (addresses clamped).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

typedef __bf16 gs_bf8 __attribute__((ext_vector_type(8)));
typedef float gs_f8 __attribute__((ext_vector_type(8)));
typedef unsigned gs_u4 __attribute__((ext_vector_type(4)));   // 8 bf16, packed: every bf16 operand is held as this

struct GSArgs {
  const __bf16* q; const __bf16* k; const __bf16* v; const float* g; const float* beta; const __bf16* A;
  __bf16* o; const _Float16* h0; _Float16* ht; const int* cu;   // h0 the fp16 state cache, ht the same (it may be h0: a block reads and writes its own columns)
  const int* ckc; const int* ckr; _Float16* cks;   // checkpoints: chunk, row per sequence; states. store_ck = checkpoints per
                                                // sequence (1: one; k: ckc / ckr hold k entries per sequence, ckc[n * k + i], ascending)
  float scale;
  int T, H, Hg, use_h0, store_ht, store_ck, varlen;
};

__device__ __forceinline__ void gs_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// byte offsets of 16-byte chunk `ch` of row `r`: rows of 128 bf16 (256 B) and of 64 bf16 (128 B), XOR-swizzled
__device__ __forceinline__ int gs_o128(int r, int ch) { return r * 256 + ((ch ^ (r & 15)) << 4); }
__device__ __forceinline__ int gs_o64(int r, int ch) { return r * 128 + ((ch ^ ((r >> 1) & 7)) << 4); }

__device__ __forceinline__ gs_f8 gs_mma(gs_u4 a, gs_u4 b, gs_f8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(gs_bf8, a), __builtin_bit_cast(gs_bf8, b), c);
}

// fp32 -> bf16, round to nearest even (no NaN inputs here), two per v_perm, kept packed
__device__ __forceinline__ unsigned gs_rn(float x) {
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ gs_u4 gs_pack(gs_f8 x) {
  gs_u4 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) r[i] = __builtin_amdgcn_perm(gs_rn(x[2 * i + 1]), gs_rn(x[2 * i]), 0x07060302u);
  return r;
}
// element e of 8 packed bf16, as fp32
__device__ __forceinline__ float gs_el(gs_u4 w, int e) {
  return __builtin_bit_cast(float, e & 1 ? w[e >> 1] & 0xffff0000u : w[e >> 1] << 16);
}

// raw buffer resource (gfx12 dword3 0x31004000): out-of-range dwords load as 0, out-of-range stores are dropped
__device__ __forceinline__ __amdgpu_buffer_rsrc_t gs_rsrc(const void* p, unsigned bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0, (int)bytes, 0x31004000);
}

// e^x by v_exp_f32 (exp2), branch-free; results below 2^-126 flush to zero
__device__ __forceinline__ float gs_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }

// eight consecutive floats of an LDS row array (two 16-byte reads)
__device__ __forceinline__ gs_f8 gs_ld8(const float* p) {
  const float4 x = reinterpret_cast<const float4*>(p)[0], y = reinterpret_cast<const float4*>(p)[1];
  return gs_f8{x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
}

// scheduling fence: keeps the compiler from hoisting every LDS operand read of a phase ahead of its WMMAs
#define GS_FENCE() __builtin_amdgcn_sched_barrier(0)

constexpr int GS_NW = 8;                 // waves; 16 state columns each: V = 128
constexpr int GS_NT = GS_NW * 32;
constexpr int GS_KC = 64 * 16 / GS_NT;   // 16-byte chunks of k (and of q) per thread and chunk
constexpr int GS_AC = 64 * 8 / GS_NT;    // ... of A
constexpr int GS_TC = 32 / GS_NW;        // 16 x 16 k^T tiles per wave
constexpr int GS_PC = (10 + GS_NW - 1) / GS_NW;   // lower-triangular 16 x 16 tiles of P per wave

extern "C" __global__ __launch_bounds__(GS_NT) void gdn_scan(const GSArgs a) {
  __shared__ __attribute__((aligned(16))) uint8_t sK[64 * 256];    // k (tokens x K), then P (tokens x tokens)
  __shared__ __attribute__((aligned(16))) uint8_t sKT[128 * 128];  // k^T (K x tokens)
  __shared__ __attribute__((aligned(16))) uint8_t sQP[64 * 256];   // q (tokens x K)
  __shared__ __attribute__((aligned(16))) uint8_t sA[64 * 128];    // A (tokens x tokens)
  __shared__ __attribute__((aligned(16))) float sG[64], sE[64], sB[64];                          // g, e^g, beta (zeros past the end)
  const int h = blockIdx.x, n = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15, lg = lane >> 4;
  long bos;
  int T;
  if (a.varlen) {
    bos = a.cu[n];
    T = a.cu[n + 1] - a.cu[n];
  } else {
    bos = (long)n * a.T;
    T = a.T;
  }
  const int H = a.H, hg = h / (H / a.Hg);
  const int c0 = 16 * wave;
  const long qks = (long)a.Hg * 128, vst = (long)H * 128, ast = (long)H * 64;
  const __bf16* kb = a.k + bos * qks + hg * 128;
  const __bf16* qb = a.q + bos * qks + hg * 128;
  const __bf16* vb = a.v + bos * vst + h * 128;
  __bf16* ob = a.o + bos * vst + h * 128;
  const __bf16* Ab = a.A + bos * ast + h * 64;
  const float* gb = a.g + bos * H + h;
  const float* bb = a.beta + bos * H + h;
  // A-operand reads of tile (row tile m, k tile j): lane row 16 m + ln, 16-byte chunk 2 j + lg; with the swizzles that
  // is a per-lane base XOR (j << 5) plus the immediate m * (16 rows)
  // (laundered at each phase start: otherwise loop-invariant code motion hoists every derived address out of the
  // chunk loop and keeps them all live, ~60 VGPRs that then spill)
  uint32_t lo128 = ln * 256 + ((lg ^ ln) << 4), lo64 = ln * 128 + ((lg ^ (ln >> 1)) << 4);
  auto op128 = [&](const uint8_t* base, int m, int j) {
    return *reinterpret_cast<const gs_u4*>(base + m * 4096 + (lo128 ^ (j << 5)));
  };
  auto op64 = [&](const uint8_t* base, int m, int j) {
    return *reinterpret_cast<const gs_u4*>(base + m * 2048 + (lo64 ^ (j << 5)));
  };
  const long sbase = ((long)(n * H + h) * 128 + c0 + ln) * 128 + 8 * lg;   // state[v = c0 + ln][k = 16 kt + 8 lg + i]

  gs_f8 S[8];   // S^T tiles: S[kt][i] = state[c0 + ln][16 kt + 8 lg + i]
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    if (a.use_h0) {
      const long e = sbase + 16 * kt;   // 8 consecutive elements
      const _Float16* p = a.h0 + e;
#pragma unroll
      for (int i = 0; i < 8; ++i) S[kt][i] = (float)p[i];
    } else {
      S[kt] = gs_f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }

  // ---- loads of a chunk into registers (issue) and from them into LDS (put)
  // (a value per chunk, not variables carried around the chunk loop: those would stay live through phase 1)
  // in two parts: A, k^T and g / beta go out at the start of phase 2, k and q after its output tiles (fewer
  // registers in flight while o is formed)
  struct Pre {
    uint4 ra[GS_AC];
    gs_u4 rt[GS_TC];
    float rgb;
  };
  struct PreKQ {
    uint4 rk[GS_KC], rq[GS_KC];
  };
  // buffer resources over this sequence's rows: rows past the end load as zeros, stores past it are dropped
  const unsigned kst = 2 * qks, ast2 = 2 * ast, vst2 = 2 * vst, gst4 = 4 * H;
  const __amdgpu_buffer_rsrc_t rK = gs_rsrc(kb, T * kst), rQ = gs_rsrc(qb, T * kst), rA = gs_rsrc(Ab, T * ast2);
  const __amdgpu_buffer_rsrc_t rG = gs_rsrc(gb, T * gst4), rB = gs_rsrc(bb, T * gst4), rO = gs_rsrc(ob, T * vst2);
  const unsigned ok_ = (tid >> 4) * kst + (tid & 15) * 16;     // k, q: row tid / 16 (+ 16 i), chunk tid % 16
  const unsigned oa_ = (tid >> 3) * ast2 + (tid & 7) * 16;     // A: row tid / 8 (+ 32 i), chunk tid % 8
  const unsigned og_ = (tid & 63) * gst4;
  auto issue_kq = [&](int t0) {
    PreKQ x;
#pragma unroll
    for (int i = 0; i < GS_KC; ++i) {
      x.rk[i] = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rK, ok_, (t0 + 16 * i) * kst, 0));
      x.rq[i] = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rQ, ok_, (t0 + 16 * i) * kst, 0));
    }
    return x;
  };
  auto issue = [&](int t0) {
    Pre x;
    auto& ra = x.ra;
    auto& rt = x.rt;
    x.rgb = 0.f;
#pragma unroll
    for (int i = 0; i < GS_AC; ++i)
      ra[i] = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rA, oa_, (t0 + 32 * i) * ast2, 0));
#pragma unroll
    for (int i = 0; i < GS_TC; ++i) {   // k^T tile (K tile kt, token block tb): transposing load of the k sub-block
      const int j = wave + GS_NW * i, kt = j & 7, tb = j >> 3;
      const int tok = t0 + 16 * tb + (lane & 7) + 8 * (lane >> 4);
      gs_u4 w = __builtin_bit_cast(gs_u4, __builtin_amdgcn_global_load_tr_b128_v8bf16(
          (gs_bf8*)(kb + (long)min(tok, T - 1) * qks + 16 * kt + 8 * ((lane >> 3) & 1))));
      const int lim = T - (t0 + 16 * tb + 8 * lg);   // element e is token t0 + 16 tb + 8 lg + e
#pragma unroll
      for (int e = 0; e < 4; ++e)
        w[e] &= (2 * e + 1 < lim ? 0xffff0000u : 0u) | (2 * e < lim ? 0xffffu : 0u);
      rt[i] = w;
    }
    if (tid < 128)
      x.rgb = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(tid < 64 ? rG : rB, og_, t0 * gst4, 0));
    return x;
  };
  auto put = [&](const Pre& x, const PreKQ& y) {
    const float rgb = x.rgb;
#pragma unroll
    for (int i = 0; i < GS_KC; ++i) {
      const int idx = tid + GS_NT * i, row = idx >> 4, ch = idx & 15;
      *reinterpret_cast<uint4*>(sK + gs_o128(row, ch)) = y.rk[i];
      *reinterpret_cast<uint4*>(sQP + gs_o128(row, ch)) = y.rq[i];
    }
#pragma unroll
    for (int i = 0; i < GS_AC; ++i) {
      const int idx = tid + GS_NT * i, row = idx >> 3, ch = idx & 7;
      *reinterpret_cast<uint4*>(sA + gs_o64(row, ch)) = x.ra[i];
    }
#pragma unroll
    for (int i = 0; i < GS_TC; ++i) {
      const int j = wave + GS_NW * i, kt = j & 7, tb = j >> 3;
      *reinterpret_cast<gs_u4*>(sKT + kt * 2048 + (lo64 ^ (tb << 5))) = x.rt[i];
    }
    if (tid < 64) {
      sG[tid] = rgb;
      sE[tid] = gs_exp(rgb);
    } else if (tid < 128) {
      sB[tid - 64] = rgb;
    }
  };

  const int nchunks = (T + 63) / 64;
  if (nchunks > 0) put(issue(0), issue_kq(0));
  gs_sync();
  const int nck = a.store_ck;
  for (int c = 0; c < nchunks; ++c) {
    const int t0 = 64 * c;
    for (int ci = 0; ci < nck; ++ci) {
      if (t0 != a.ckc[n * nck + ci] * 64) continue;   // checkpoint: the state before this chunk
      _Float16* p = a.cks + ((long)(a.ckr[n * nck + ci] * H + h) * 128 + c0 + ln) * 128 + 8 * lg;
#pragma unroll
      for (int kt = 0; kt < 8; ++kt)
#pragma unroll
        for (int e = 0; e < 8; ++e) p[16 * kt + e] = (_Float16)S[kt][e];
    }
    // v (this wave's columns) in accumulator layout, through the transposing load: column c0 + ln, tokens
    // 16 mt + 8 lg + e
    gs_u4 vt[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int tok = t0 + 16 * mt + (lane & 7) + 8 * (lane >> 4);
      vt[mt] = __builtin_bit_cast(gs_u4, __builtin_amdgcn_global_load_tr_b128_v8bf16(
          (gs_bf8*)(vb + (long)min(tok, T - 1) * vst + c0 + 8 * ((lane >> 3) & 1))));
    }
    // ---- phase 1: k S^T, this wave's P^T tiles
    asm volatile("" : "+v"(lo128), "+v"(lo64));
    gs_u4 sb[8];   // S^T in bf16: the B operand of S^T (k S^T now) and the A operand of S (S q^T in phase 2)
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) sb[kt] = gs_pack(S[kt]);
    gs_f8 kh[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) kh[mt] = gs_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) kh[mt] = gs_mma(op128(sK, mt, kt), sb[kt], kh[mt]);
      GS_FENCE();
    }
    // P^T tile (j, i) = k_j q_i^T: lane column t = 16 i + ln, rows s = 16 j + 8 lg + e = P's A operand for (i, j)
    gs_u4 pt[GS_PC];
#pragma unroll
    for (int r = 0; r < GS_PC; ++r) {
      const int p = wave + GS_NW * r;
      if (p < 10) {
        const int i = p < 1 ? 0 : p < 3 ? 1 : p < 6 ? 2 : 3;   // tiles (i, j <= i) in row order
        const int j = p - i * (i + 1) / 2;
        gs_f8 acc = gs_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
          acc = gs_mma(op128(sK, j, kt), op128(sQP, i, kt), acc);
          if (kt & 1) GS_FENCE();
        }
        const int t = 16 * i + ln;
        const float gt = sG[t];
        const gs_f8 gs = gs_ld8(sG + 16 * j + 8 * lg);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float d = acc[e] * gs_exp(gt - gs[e]);
          acc[e] = 16 * j + 8 * lg + e <= t ? d : 0.f;
        }
        pt[r] = gs_pack(acc);
      }
    }
    // r = beta (v - e^g kh), rows t = 16 mt + 8 lg + e (zero past the end: v and beta are zero there)
    gs_u4 rb[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      const int lim = T - (t0 + 16 * mt + 8 * lg);
      const gs_f8 ee = gs_ld8(sE + 16 * mt + 8 * lg), be = gs_ld8(sB + 16 * mt + 8 * lg);
      gs_f8 x;
#pragma unroll
      for (int e = 0; e < 8; ++e) x[e] = ((e < lim ? gs_el(vt[mt], e) : 0.f) - ee[e] * kh[mt][e]) * be[e];
      rb[mt] = gs_pack(x);
    }
    gs_sync();   // k reads done: P replaces k
#pragma unroll
    for (int r = 0; r < GS_PC; ++r) {
      const int p = wave + GS_NW * r;
      if (p < 10) {
        const int i = p < 1 ? 0 : p < 3 ? 1 : p < 6 ? 2 : 3;
        const int j = p - i * (i + 1) / 2;
        *reinterpret_cast<gs_u4*>(sK + i * 2048 + (lo64 ^ (j << 5))) = pt[r];
      }
    }
    gs_sync();
    // the next chunk's loads, in flight during phase 2
    // ---- phase 2: vn = A r, o = scale (e^g q S^T + P vn), S = e^gl S + k^T (e^(gl - g) vn)
    asm volatile("" : "+v"(lo128), "+v"(lo64));
    const int last = min(64, T - t0) - 1;
    const float gl = sG[last], egl = gs_exp(gl);
    gs_u4 vnb[4], vg[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      gs_f8 vn = gs_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j <= mi; ++j)
        vn = gs_mma(op64(sA, mi, j), rb[j], vn);
      vnb[mi] = gs_pack(vn);
      const gs_f8 gs = gs_ld8(sG + 16 * mi + 8 * lg);
      gs_f8 x;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float d = vn[e] * gs_exp(gl - gs[e]);
        x[e] = 16 * mi + 8 * lg + e <= last ? d : 0.f;
      }
      vg[mi] = gs_pack(x);
      GS_FENCE();
    }
    const Pre nx = issue(t0 + 64);   // past the end (last chunk) it loads zeros / clamped rows, unused
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      // o^T tile (rows v = c0 + 8 lg + e, column token 16 mi + ln) = (S q^T) e^g + vn^T P^T: the state's accumulator
      // is S's A operand, vn's is vn^T's; lane ln then holds 8 consecutive v of one token (one 16-byte store)
      gs_f8 qs = gs_f8{0, 0, 0, 0, 0, 0, 0, 0};   // with the state before this chunk's update
#pragma unroll
      for (int kt = 0; kt < 8; ++kt) qs = gs_mma(sb[kt], op128(sQP, mi, kt), qs);
      gs_f8 acc = qs * sE[16 * mi + ln];
#pragma unroll
      for (int j = 0; j <= mi; ++j) acc = gs_mma(vnb[j], op64(sK, mi, j), acc);
      __builtin_amdgcn_raw_buffer_store_b128(gs_pack(acc * a.scale), rO, (16 * mi + ln) * vst2 + (c0 + 8 * lg) * 2,
                                             t0 * vst2, 0);
      GS_FENCE();
    }
    const PreKQ nkq = issue_kq(t0 + 64);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      gs_f8 x = S[kt] * egl;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi)
        x = gs_mma(op64(sKT, kt, mi), vg[mi], x);
      for (int e = 0; e < 8; ++e) x[e] = (float)(_Float16)x[e];
      S[kt] = x;
      GS_FENCE();
    }
    gs_sync();   // every read of this chunk's LDS done
    if (c + 1 < nchunks) put(nx, nkq);
    gs_sync();
  }
  if (a.store_ht) {
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      _Float16* p = a.ht + sbase + 16 * kt;
#pragma unroll
      for (int e = 0; e < 8; ++e) p[e] = (_Float16)S[kt][e];
    }
  }
}

// q, k (tokens, Hg, 128), v, o (tokens, H, 128) bf16; g, beta (tokens, H) fp32; A (tokens, H, 64) bf16; states
// (N, H, 128, 128) fp16, rounded to nearest even from the fp32 the recurrence holds. N sequences: cu_seqlens (varlen) or N x T tokens.
