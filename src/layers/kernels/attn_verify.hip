// Draft-verification attention on paged fp8 KV for gfx1201: a few query tokens per
// sequence (the verify step of drafted decode) against a long context, fp8 query (static query quantisation),
// head size D = 128 or 256. Split-KV decomposition and numerics recipe (exp2 online
// softmax with the lazy rescale, P scaled by 64 into e4m3), on the fp8 WMMA unit, with the segment merge in the kernel.
//
// Grid (KV heads, NSEG segments, sequences). One workgroup holds every query row that reads its KV head (row r = token
// r / GQA, head r % GQA): 16 rows per compute wave (NW waves) and one loader wave. Keys go in 16-key tiles:
// - the loader wave streams the segment's tiles from global memory into a 2-deep LDS ring, AV_PF tiles ahead in
//   registers, already in WMMA operand layout and lane order (one LDS read per operand, no bank conflicts): K as the A
//   operand of S^T = K Q^T (lane: key l % 16, head dimension half l / 16; the head dimension is permuted the same way
//   for Q, which each compute wave holds in registers), V as the B operand of O += P V through the transposing load
//   global_load_tr_b64 (lane: column l % 16, keys 8 (l / 16) + j). Keys past the segment end are written as zeros;
// - S^T's accumulator layout (lane: query l % 16, keys 8 (l / 16) + i) is P's A-operand layout, so P goes from the
//   softmax to the PV WMMA in registers; output tile c holds columns 16 c + l % 16;
// - one LDS-only barrier per tile.
// Segments are fixed: segment j is keys [j seg, (j + 1) seg) of the sequence (of the selection, for SEL), whatever the launch. A row's result is then a function of its position and the
// cache alone, never of the other rows, the chunk it came in, the batch or the split of work over workgroups: a decode step, a verify row and a row of a batch are the same bits. A
// workgroup takes a run of consecutive segments (a.nseg workgroups share a sequence's); each segment starts a fresh softmax (so its partial does not depend on the run) and its partial
// is the normalised accumulator in fp16 with the row max and sum. The merge of the partials is a launch of its own (attn_verify_merge_body): the output of a row, applying the V scale,
// in bf16. All lengths are read on the device (CUDA-graph safe).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

typedef int av_v2i __attribute__((ext_vector_type(2)));
typedef float av_v8f __attribute__((ext_vector_type(8)));
typedef float av_v4f __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float av_xor16(float v) {
  return __builtin_bit_cast(float, (int)__builtin_amdgcn_permlanex16((unsigned)__builtin_bit_cast(int, v),
                                                                     (unsigned)__builtin_bit_cast(int, v),
                                                                     0x76543210u, 0xfedcba98u, false, false));
}

// a = a * wa + b * wb as two rounded products and one rounded add (IEEE: the same value with the operands swapped), in
// place (as one asm block the scheduler cannot hoist the products of a whole partial ahead of the adds)
__device__ __forceinline__ void av_comb(float& a, float b, float wa, float wb) {
  asm("v_mul_f32 %0, %0, %2\n\tv_mul_f32 %1, %1, %3\n\tv_add_f32 %0, %0, %1" : "+v"(a), "+v"(b) : "v"(wa), "v"(wb));
}

struct AVArgs {
  const uint8_t* q; long sqt, sqh;                       // fp8 query (T, HQ, D)
  const uint8_t* k; const uint8_t* v; long skb, skn, skh, svb, svn, svh;   // fp8 caches (blocks, page, HK, D), bytes
  __hip_bfloat16* o; long sot, soh;                      // bf16 output (T, HQ, D)
  const int* cu; const int* su; const int* bt; long sbt; // cu_seqlens_q, seqused_k, block table
  const float* qs; const float* ks; const float* vs;     // per-tensor scales (first element)
  float sm_scale;
  float* po; float* pm; float* pl;                       // partials: [slot][maxr * D] (fp16), [slot][maxr] x 2
  int nseg, gqa, page, maxr;   // nseg: the launch's workgroups per KV head (each of n real sequences takes max(1, nseg / n), at most AV_MAXSEG): they share the sequence's segments
  const uint16_t* sink; long ssk;   // WS: bf16 sink logit of (token, head) at sink[token * ssk + head]
  int window;                       // WS: a query sees only the last `window` keys (itself included)
  const uint16_t* rel; long srm, srh; int nrel;   // WS: bf16 score bias of (token, head) at distance d < nrel: rel[token * srm + head * srh + d] (0 past nrel)
  int maxseg;   // partial slots a (sequence, KV head) has: the segments its keys take, at most
  int seg;      // keys a segment has: a power of two, at least AV_BN; one value for all the launches that read the same cache
};

// Barrier over LDS only: __syncthreads()'s workgroup fence also waits for every outstanding global load, which would
// drain the loader's prefetch at each tile.
__device__ __forceinline__ void av_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

constexpr int AV_BN = 16;      // keys per tile
constexpr int AV_PF = 3;       // tiles in flight in the loader's registers
constexpr int AV_MAXSEG = 32;   // workgroups per (sequence, KV head) at most: a model passes the nseg it measured best (8 KV heads: 8 workgroups each, 64 in all; more were slower), one with 2 KV heads more
constexpr float AV_TAU = 2.f;  // lazy rescale threshold (log2 units), as the prefill kernel's

// Where a sequence's rows and keys are (shared by the attention and its merge): q0 the first query token, qlen its tokens (0: a padding sequence of a CUDA-graph batch), nreal and rank the
// real (non-empty) sequences of the launch and this one's index among them (its partial slots), ctx its keys, pos0 the position of its first query, kb the first key any query sees (down
// to a tile), sf the first segment, nsegs the segments of its keys. SEL: a query is a sequence of its own; its keys are its selection (nsel blocks of 4 and the open block's nb).
struct AVGeo { int q0, qlen, nreal, rank, ctx, pos0, nrows, kb, sf, nsegs, nsel, nb; };
template <bool SEL, bool WS>
__device__ __forceinline__ AVGeo av_geo(const AVArgs& a, const int* selpos, int ksel) {
  AVGeo g;
  const int seq = blockIdx.z, sh = __builtin_ctz(a.seg);
  g.q0 = SEL ? seq : a.cu[seq];
  g.qlen = SEL ? 1 : a.cu[seq + 1] - g.q0;
  g.nreal = 0;
  g.rank = 0;
  if (g.qlen == 0) return g;
  // Segments per sequence from the real sequences, counted here: a captured batch's host-side sequence count includes padding (a varlen decode graph of N tokens holds up to N sequences)
  if constexpr (SEL) {
    g.nreal = gridDim.z;
    g.rank = seq;
  } else {
    for (int s = 0; s < (int)gridDim.z; ++s) {
      const int r = a.cu[s + 1] > a.cu[s];
      g.nreal += r;
      g.rank += r & (s < seq);
    }
  }
  g.nsel = g.nb = 0;
  if constexpr (SEL) {
    const int pq = selpos[seq];
    g.nb = (pq + 1) >> 2;
    g.nsel = min(g.nb, ksel);
    g.ctx = 4 * g.nsel + (pq + 1 - 4 * g.nb);
  } else {
    g.ctx = a.su[seq];
  }
  g.pos0 = g.ctx - g.qlen;
  g.nrows = g.qlen * a.gqa;
  const int win = a.window > 0 ? a.window : 0x7fffffff;   // WS: 0 = no window (a sink only)
  g.kb = WS ? max(0, g.pos0 - win + 1) / AV_BN * AV_BN : 0;
  g.sf = g.kb >> sh;
  g.nsegs = ((g.ctx - 1) >> sh) - g.sf + 1;
  return g;
}

// SEL: the keys of a query are not a contiguous range but its selection (the indexer's top blocks of 4 tokens, then the open block's tokens: Qwen4's sparse attention). Every
// query is its own sequence of gqa rows (cu is not read: query seq is token q0 = seq, one token), its length from `pos` (the query's position, device memory) and `ksel` (blocks kept),
// the offsets of its keys are computed once into LDS from sel [seq][ksel] and the block table, and a single segment writes the output directly instead of through the merge.
// WS: Inkling's attention: a sliding window, an attention sink and a relative-position score bias. Only the segments the window of the first query reaches are run (its first tile is the
// first key it sees, down to a tile; the tiles before it are masked for every row, which changes no bit); the sink is one more key of value zero, added once in the merge (it needs the
// max over all segments).
template <int D, bool SEL, bool WS = false>
__device__ __forceinline__ void attn_verify_body(const AVArgs& a, const int* sel = nullptr, const int* selpos = nullptr, int ksel = 0) {
  constexpr int KS2 = D / 32;                // K operand loads (2 WMMA k-steps of 16 each) per lane and tile
  constexpr int NC = D / 16;                 // output column tiles = V operand loads per lane and tile
  constexpr int KB = KS2 * 32 * 16;          // K part of a tile in LDS: [s2][lane] x 16 bytes
  constexpr int TB = KB + NC * 32 * 8;       // + V part: [c][lane] x 8 bytes
  __shared__ __attribute__((aligned(16))) uint8_t lds[2 * TB];
  const int kvh = blockIdx.x, sg = blockIdx.y, seq = blockIdx.z;
  const int win = a.window > 0 ? a.window : 0x7fffffff;   // WS: 0 = no window (a sink only)
  const int HK = gridDim.x;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int NW = blockDim.x / 32 - 1;        // compute waves; wave NW loads
  const int n = lane & 15, g = lane >> 4;
  const AVGeo G = av_geo<SEL, WS>(a, selpos, ksel);
  if (G.qlen == 0) return;                   // a padding sequence: no output
  const int q0 = G.q0, qlen = G.qlen, rank = G.rank, ctx = G.ctx, pos0 = G.pos0, nrows = G.nrows, kb = G.kb, sf = G.sf, nsegs = G.nsegs, nsel = G.nsel, nb = G.nb;
  const int sh = __builtin_ctz(a.seg), segmask = a.seg - 1;
  const int nwg = min(AV_MAXSEG, max(1, a.nseg / G.nreal));
  const int per = (nsegs + nwg - 1) / nwg;                            // this launch's split of the segments over workgroups: no bit depends on it
  const int nact = (nsegs + per - 1) / per;                           // workgroups with segments
  if (sg >= nact) return;
  const int slo = sf + sg * per, shi = min(sf + nsegs, slo + per);
  const int lo = max(kb, slo << sh), hi = min(ctx, shi << sh);
  const int ntiles = hi > lo ? (hi - lo + AV_BN - 1) / AV_BN : 0;
  const int* btr = a.bt + seq * a.sbt;
  const bool active = wave < NW && 16 * wave < nrows;
  // SEL: byte offset in the cache (without the KV head) of the first key of selected block b of 4 (b == nsel: the open block); a block's 4 keys are consecutive in one
  // page (pages are multiples of 4 keys), so key j is at blkoff(j / 4) + (j % 4) * skn. Read by the loader a few tiles ahead, not kept in LDS: the table (2 KiB) held the
  // kernel to 7 blocks a WGP.
  auto blkoff = [&](int b) -> long {
    const int pk = b < nsel ? 4 * sel[(long)seq * ksel + b] : 4 * nb;
    return (long)btr[pk / a.page] * a.skb + (long)(pk & (a.page - 1)) * a.skn;
  };

  if (wave == NW) {
    // ---- loader. Straight-line loads (a branch or another vector load between a load and its use makes the compiler
    // wait for every load in flight: the counter is in order): tiles past the last one reload the last tile, keys past
    // the segment end are loaded (a tile lies in one page) and zeroed on the LDS store, the block-table entry is a
    // scalar load (own counter), once per page.
    // K: lane l loads key l % 16, head dimension [g D/2 + 16 s2, +16) for s2 < KS2.
    // V (transposing load, 8-bit elements; probed on the GPU): lane i gives the address of key
    // 8 (i / 16) + (i & 3) + 4 ((i >> 3) & 1), column 8 ((i >> 2) & 1) + 16 c, and receives column 16 c + l % 16, keys
    // 8 (l / 16) + j: the B operand of output tile c.
    __builtin_amdgcn_s_setprio(3);
    const int ri = lane & 15;
    const long koff = kvh * a.skh + (long)ri * a.skn + g * (D / 2);
    const long voff = kvh * a.svh + (long)(8 * g + (ri & 3) + 4 * (ri >> 3)) * a.svn + 8 * ((ri >> 2) & 1);
    uint4 rk[AV_PF][KS2];
    av_v2i rv[AV_PF][NC];
    int cpg = -1, blk = 0;
    auto issue = [&](int t, uint4 (&k4)[KS2], av_v2i (&v2)[NC]) {
      const int n0 = lo + min(t, ntiles - 1) * AV_BN;
      const uint8_t *kp, *vp;
      if constexpr (SEL) {   // each key's own page and slot; a key past the end reloads the last one (zeroed on the LDS store)
        const int jk = min(n0 + ri, ctx - 1), jv = min(n0 + 8 * g + (ri & 3) + 4 * (ri >> 3), ctx - 1);
        kp = a.k + blkoff(jk >> 2) + (long)(jk & 3) * a.skn + kvh * a.skh + g * (D / 2);
        vp = a.v + blkoff(jv >> 2) + (long)(jv & 3) * a.skn + kvh * a.svh + 8 * ((ri >> 2) & 1);
      } else {
        const int pg = __builtin_amdgcn_readfirstlane(n0 / a.page);   // the tile's page: uniform, and the scalar load below needs the compiler to know
        if (pg != cpg) {
          asm volatile("s_load_b32 %0, %1, 0x0\n\ts_wait_kmcnt 0x0" : "=s"(blk) : "s"(btr + pg));
          cpg = pg;
        }
        const long tk = n0 - (long)pg * a.page;
        kp = a.k + blk * a.skb + tk * a.skn + koff;
        vp = a.v + blk * a.svb + tk * a.svn + voff;
      }
#pragma unroll
      for (int s = 0; s < KS2; ++s) k4[s] = *reinterpret_cast<const uint4*>(kp + 16 * s);
#pragma unroll
      for (int c = 0; c < NC; ++c) v2[c] = __builtin_amdgcn_global_load_tr_b64_v2i32((av_v2i*)(vp + 16 * c));
    };
    auto put = [&](int t, const uint4 (&k4)[KS2], const av_v2i (&v2)[NC]) {
      uint8_t* dst = lds + (t & 1) * TB;
      const int lim = hi - (lo + t * AV_BN);             // valid keys in this tile
      const uint32_t mk = ri < lim ? ~0u : 0u;
      const int vc = min(max(lim - 8 * g, 0), 8);       // valid keys among this lane's 8 V bytes
      const uint64_t mv = vc >= 8 ? ~0ull : ((1ull << (8 * vc)) - 1);
      const int mv0 = (int)(uint32_t)mv, mv1 = (int)(uint32_t)(mv >> 32);
#pragma unroll
      for (int s = 0; s < KS2; ++s)
        *reinterpret_cast<uint4*>(dst + (s * 32 + lane) * 16) =
            make_uint4(k4[s].x & mk, k4[s].y & mk, k4[s].z & mk, k4[s].w & mk);
#pragma unroll
      for (int c = 0; c < NC; ++c)
        *reinterpret_cast<av_v2i*>(dst + KB + (c * 32 + lane) * 8) = av_v2i{v2[c].x & mv0, v2[c].y & mv1};
    };
    if (ntiles > 0) {
#pragma unroll
      for (int p = 0; p < AV_PF; ++p) issue(p, rk[p], rv[p]);
      put(0, rk[0], rv[0]);
      issue(AV_PF, rk[0], rv[0]);
    }
    av_sync();
    for (int base = 0; base < ntiles; base += AV_PF) {
#pragma unroll
      for (int p = 0; p < AV_PF; ++p) {
        const int t = base + p;
        if (t >= ntiles) break;
        const int nx = (p + 1) % AV_PF;
        put(t + 1, rk[nx], rv[nx]);     // t + 1 == ntiles: a buffer nobody reads
        issue(t + 1 + AV_PF, rk[nx], rv[nx]);
        av_sync();
      }
    }
  } else {
    // ---- compute wave: Q rows 16 wave + n (B operand), accumulator rows 16 wave + 8 g + i -----------------------
    const int rq = 16 * wave + n, tq = rq / a.gqa;
    av_v2i qb[2 * KS2];
    {
      const bool ok = tq < qlen;
      const uint8_t* src = a.q + (long)(q0 + (ok ? tq : 0)) * a.sqt + (long)(kvh * a.gqa + rq % a.gqa) * a.sqh + g * (D / 2);
#pragma unroll
      for (int s = 0; s < KS2; ++s) {
        const uint4 u = ok ? *reinterpret_cast<const uint4*>(src + 16 * s) : make_uint4(0, 0, 0, 0);
        qb[2 * s] = av_v2i{(int)u.x, (int)u.y};
        qb[2 * s + 1] = av_v2i{(int)u.z, (int)u.w};
      }
    }
    const float qk_scale = a.sm_scale * a.ks[0] * a.qs[0] * 1.4426950408889634f;
    const int qpos = pos0 + tq;              // this lane's query position (S^T column n)
    const uint16_t* relp = WS ? a.rel + (long)(q0 + min(tq, qlen - 1)) * a.srm + (long)(kvh * a.gqa + rq % a.gqa) * a.srh : nullptr;
    av_v8f acc[NC];
    float m_i = -INFINITY, l_i = 0.f;        // row n's running max; row sum (this lane's keys until the segment ends)
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = av_v8f{0, 0, 0, 0, 0, 0, 0, 0};
    av_sync();
    for (int t = 0; t < ntiles; ++t) {
      const int n0 = lo + t * AV_BN;
      if (active) {
        const uint8_t* kt = lds + (t & 1) * TB;
        av_v8f s0 = av_v8f{0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
#pragma unroll
        for (int s = 0; s < KS2; ++s) {
          const uint4 u = *reinterpret_cast<const uint4*>(kt + (s * 32 + lane) * 16);
          s0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av_v2i{(int)u.x, (int)u.y}, qb[2 * s], s0);
          s1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(av_v2i{(int)u.z, (int)u.w}, qb[2 * s + 1], s1);
        }
        float sv[8];
        float tmax = -INFINITY;
        const bool full = n0 + AV_BN <= ctx && n0 + AV_BN - 1 <= pos0 && (!WS || n0 > pos0 + qlen - 1 - win);   // uniform: no key masked in this tile
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float x = (s0[i] + s1[i]) * qk_scale;
          if constexpr (WS) {
            const int dist = qpos - (n0 + 8 * g + i);
            if (dist >= 0 && dist < a.nrel) x += __uint_as_float((uint32_t)relp[dist] << 16) * 1.4426950408889634f;
          }
          if (!full) {
            const int kp = n0 + 8 * g + i;
            x = (kp < ctx && kp <= qpos && (!WS || kp > qpos - win)) ? x : -INFINITY;
          }
          sv[i] = x;
          tmax = fmaxf(tmax, x);
        }
        tmax = fmaxf(tmax, av_xor16(tmax));
        const float m_new = fmaxf(m_i, tmax);
        const float d = m_new == -INFINITY ? 0.f : m_new - m_i;
        if (__any(d > AV_TAU)) {
          // each row decides for itself: the branch is wave-wide only to skip the work, and a row that does not rescale multiplies by exactly 1, so a row's bits do not depend on the
          // rows beside it
          const bool up = d > AV_TAU;
          const float alpha = up ? exp2f(m_i - m_new) : 1.f;
          l_i *= alpha;
          m_i = up ? m_new : m_i;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float ai = __shfl(alpha, 8 * g + i);
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c][i] *= ai;
          }
        }
        float p[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          p[i] = m_i == -INFINITY ? 0.f : exp2f(sv[i] - m_i);
          l_i += p[i];
        }
        int pw0 = __builtin_amdgcn_cvt_pk_fp8_f32(p[0] * 64.f, p[1] * 64.f, 0, false);
        pw0 = __builtin_amdgcn_cvt_pk_fp8_f32(p[2] * 64.f, p[3] * 64.f, pw0, true);
        int pw1 = __builtin_amdgcn_cvt_pk_fp8_f32(p[4] * 64.f, p[5] * 64.f, 0, false);
        pw1 = __builtin_amdgcn_cvt_pk_fp8_f32(p[6] * 64.f, p[7] * 64.f, pw1, true);
        const av_v2i pa = av_v2i{pw0, pw1};
        const uint8_t* vt = kt + KB + lane * 8;
#pragma unroll
        for (int c = 0; c < NC; ++c)
          acc[c] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(pa, *reinterpret_cast<const av_v2i*>(vt + c * 256),
                                                                         acc[c]);
        if (((n0 + AV_BN) & segmask) == 0 || t == ntiles - 1) {
          // this segment's partial, normalised (acc / l, |x| <= 448 * 64: fp16 holds it with ~5e-4 relative error, far below
          // the fp8 P rounding) and row-major in its slot: rows 16 wave + 8 g + i, columns 16 c + n; row max / sum
          l_i += av_xor16(l_i);                    // whole row sum, in lanes n and n + 16
          if (SEL && nsegs == 1) {                 // one segment: the output itself (rows 0 .. gqa - 1 of the one token), no partial and no merge
            if (g == 0) {
              const float inv = l_i > 0.f ? a.vs[0] * (1.f / 64.f) / l_i : 0.f;
#pragma unroll
              for (int i = 0; i < 8; ++i) {
                const float fi = __shfl(inv, i);
#pragma unroll
                for (int c = 0; c < NC; ++c)
                  a.o[(long)q0 * a.sot + (long)(kvh * a.gqa + i) * a.soh + 16 * c + n] = __float2bfloat16(acc[c][i] * fi);
              }
            }
          } else {
            const long sl = (long)(rank * HK + kvh) * a.maxseg + (n0 >> sh) - sf;
            _Float16* dst = reinterpret_cast<_Float16*>(a.po) + (sl * a.maxr + 16 * wave + 8 * g) * D + n;
            const float inv = l_i > 0.f ? 1.f / l_i : 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const float fi = __shfl(inv, 8 * g + i);
#pragma unroll
              for (int c = 0; c < NC; ++c) dst[i * D + 16 * c] = (_Float16)(acc[c][i] * fi);
            }
            if (g == 0) {
              a.pm[sl * a.maxr + 16 * wave + n] = m_i;
              a.pl[sl * a.maxr + 16 * wave + n] = l_i;
            }
          }
          m_i = -INFINITY;
          l_i = 0.f;
#pragma unroll
          for (int c = 0; c < NC; ++c) acc[c] = av_v8f{0, 0, 0, 0, 0, 0, 0, 0};
        }
      }
      av_sync();
    }
  }

}

// The segment merge, a launch of its own after the attention (one wave an output item: a row and a group of 8 columns). Segment s of a row has the max m_s, the sum l_s and the
// normalised partial h_s. With M the max over the segments (and the sink), e_s = l_s 2^(m_s - M) (0 for an empty segment), L = [sink: 2^(sink - M)] + the sum of the e_s, and the
// row is (V scale / 64 / L) the sum of e_s h_s. A sum is 32 lane sums (lane v: the segments v, v + 32, .. in order) added in lane order, whatever the launch and the wave count:
// the result is a function of the segments alone. SEL with one segment wrote its output directly.
template <int D, bool SEL, bool WS = false>
__device__ __forceinline__ void attn_verify_merge_body(const AVArgs& a, const int* selpos, int ksel) {
  constexpr int Q8 = D / 8;                   // 16-byte groups of 8 halves per row
  const int kvh = blockIdx.x, seq = blockIdx.z, HK = gridDim.x;
  const int lane = threadIdx.x & 31;
  const AVGeo G = av_geo<SEL, WS>(a, selpos, ksel);
  if (G.qlen == 0 || (SEL && G.nsegs == 1)) return;
  const int item = blockIdx.y * (blockDim.x / 32) + (threadIdx.x >> 5);
  if (item >= G.nrows * Q8) return;
  const int r = item / Q8, grp = item % Q8, ns = G.nsegs;
  const long sbase = (long)(G.rank * HK + kvh) * a.maxseg;
  float sk = -INFINITY, mx = -INFINITY;
  if constexpr (WS) {
    sk = __bfloat162float(__builtin_bit_cast(__hip_bfloat16, a.sink[(long)(G.q0 + r / a.gqa) * a.ssk + kvh * a.gqa + r % a.gqa])) * 1.4426950408889634f;
    mx = sk;
  }
  float ml = -INFINITY;
  for (int s = lane; s < ns; s += 32) ml = fmaxf(ml, a.pm[(sbase + s) * a.maxr + r]);
  for (int v = 0; v < 32; ++v) mx = fmaxf(mx, __shfl(ml, v));
  float Lv = 0.f;
  for (int s = lane; s < ns; s += 32) {
    const long ix = (sbase + s) * a.maxr + r;
    const float ms = a.pm[ix];
    Lv += ms == -INFINITY ? 0.f : a.pl[ix] * exp2f(ms - mx);
  }
  float L = WS ? exp2f(sk - mx) : 0.f;
  for (int v = 0; v < 32; ++v) L += __shfl(Lv, v);
  const float f = a.vs[0] * (1.f / 64.f) / L;
  const uint4* p16 = reinterpret_cast<const uint4*>(reinterpret_cast<const _Float16*>(a.po) + sbase * a.maxr * D);
  const long sst = (long)a.maxr * Q8;
  float ov[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) ov[j] = 0.f;
  for (int s = lane; s < ns; s += 32) {
    const long ix = (sbase + s) * a.maxr + r;
    const float ms = a.pm[ix];
    const float w = (ms == -INFINITY ? 0.f : a.pl[ix] * exp2f(ms - mx)) * f;
    const uint4 x = p16[s * sst + r * Q8 + grp];
    const _Float16* h = reinterpret_cast<const _Float16*>(&x);
#pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = __builtin_fmaf(w, (float)h[j], ov[j]);
  }
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float t = 0.f;
    for (int v = 0; v < 32; ++v) t += __shfl(ov[j], v);
    o[j] = t;
  }
  if (lane == 0) {
    uint32_t pk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __hip_bfloat16 b0 = __float2bfloat16(o[2 * j]), b1 = __float2bfloat16(o[2 * j + 1]);
      pk[j] = (uint32_t)__builtin_bit_cast(uint16_t, b0) | ((uint32_t)__builtin_bit_cast(uint16_t, b1) << 16);
    }
    *reinterpret_cast<uint4*>(a.o + (long)(G.q0 + r / a.gqa) * a.sot + (long)(kvh * a.gqa + r % a.gqa) * a.soh + grp * 8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
}

extern "C" __global__ __launch_bounds__(288) void av_256(const AVArgs a) { attn_verify_body<256, false>(a); }
extern "C" __global__ __launch_bounds__(288) void av_128(const AVArgs a) { attn_verify_body<128, false>(a); }
extern "C" __global__ __launch_bounds__(288) void av_128_ws(const AVArgs a) { attn_verify_body<128, false, true>(a); }

struct AVSelArgs {
  AVArgs base;
  const int* sel;   // [M][ksel] selected blocks (-1 after the last), M queries = grid z
  const int* pos;   // [M] the queries' positions
  int ksel;         // blocks kept at most
};
extern "C" __global__ __launch_bounds__(288) void av_sel_256(const AVSelArgs a) { attn_verify_body<256, true>(a.base, a.sel, a.pos, a.ksel); }

extern "C" __global__ __launch_bounds__(256) void avm_256(const AVArgs a) { attn_verify_merge_body<256, false>(a, nullptr, 0); }
extern "C" __global__ __launch_bounds__(256) void avm_128(const AVArgs a) { attn_verify_merge_body<128, false>(a, nullptr, 0); }
extern "C" __global__ __launch_bounds__(256) void avm_128_ws(const AVArgs a) { attn_verify_merge_body<128, false, true>(a, nullptr, 0); }
extern "C" __global__ __launch_bounds__(256) void avm_sel_256(const AVSelArgs a) { attn_verify_merge_body<256, true>(a.base, a.pos, a.ksel); }
