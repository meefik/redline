// The dense projections in the trellis (layers/tq.h's format), one decode row: the shared M = 1 body (layers/kernels/tq_gemv.h) with this model's
// fusions, so that a trellis projection takes no launch more than the 8-bit one it replaces.
//   rxg: an input group: the trellis rows of one input, rows [0, n1) to y and [n1, N) to y2, and the group's 8-bit projections (lin_small's chain and
//        bits, layers/kernels/lin_small.h) as extra workgroups of 16 columns: the GDN block's qkv | z with b and a, the attention's q | k | v with the
//        indexer's projection.
//   rxp: the block's output projection and the hyper-connection post on the stream in its epilogue (lin_post_q8's post, hc.hip).
//   g16g: rxg (and rxp's projection) for 2-16 rows (a verify or batched step) on the shared M = 2..16 body, with the 8-bit groups as its extra
//         row blocks (lin_small_q8's); its SQ arithmetic and the callers' equal K-slices make each row equal the one-row kernels' bit for bit.
#include "lin_small.h"
#include "tq_gemv.h"

// the extra workgroups' chunk sums [K / 128][16][16] live in the dynamic LDS, which the trellis workgroups use for their input slice: the launcher sizes it
// for both
struct RxG : TqRx {
  static constexpr bool LDS = false, XB = true;
  static constexpr int OWNB = 0;
  struct State {};
  __hip_bfloat16* y2;
  int n1;
  int ng, t0;        // 8-bit groups (0-2); the first one's column tiles of 16
  int nt;            // tiles of all of them
  LinGroup g[2];
  __device__ __forceinline__ int xblocks() const { return nt; }
  __device__ __forceinline__ bool pre(State&, const TqRxCtx& c) const {
    if (!c.isba) return false;
    if (blockIdx.y) return true;   // the 8-bit rows take the whole K in their slice-0 workgroup
    const int t = c.rb - c.nbq, gi = t >= t0;
    const LinGroup& G = g[gi];
    const int n0 = (t - (gi ? t0 : 0)) * 16;
    lin_small_chunks<true>(G, reinterpret_cast<const uint16_t*>(x), K, n0, c.wave, 8, c.xs);
    __syncthreads();
    if (c.tid < 16 && n0 + c.tid < G.N)
      reinterpret_cast<uint16_t*>(G.y)[n0 + c.tid] = f2bf(lin_small_total(c.xs, (K + KC - 1) / KC, 0, c.tid));
    return true;
  }
  __device__ __forceinline__ void in(State&, const TqRxCtx&, int, float (&)[4]) const {}
  __device__ __forceinline__ void out(const TqRxCtx& cx, int r, __hip_bfloat16 yb) const {
    const int n = cx.rb * 256 + r;
    if (n < n1) y[n] = yb;
    else y2[n - n1] = yb;
  }
};

struct RxP : TqRx {
  static constexpr bool LDS = false, XB = false;
  static constexpr int OWNB = 0;
  struct State {};
  uint16_t* st;          // the stream [4][N], updated in place
  const uint16_t* inj;   // [4]
  int N;
  __device__ __forceinline__ int xblocks() const { return 0; }
  __device__ __forceinline__ bool pre(State&, const TqRxCtx&) const { return false; }
  __device__ __forceinline__ void in(State&, const TqRxCtx&, int, float (&)[4]) const {}
  __device__ __forceinline__ void out(const TqRxCtx& cx, int r, __hip_bfloat16 yb) const {
    const int n = cx.rb * 256 + r;
    y[n] = yb;
    const float yf = __bfloat162float(yb);
#pragma unroll
    for (int g = 0; g < 4; g++) {
      const long i = (long)g * N + n;
      st[i] = f2bf(bf2f(st[i]) + rbf(yf * bf2f(inj[g])));
    }
  }
};

// the 8-bit tiles of 16 columns for all M rows, in the dynamic LDS (the body's own LDS is static)
struct G16G : TqG16 {
  static constexpr bool XB = true, SQ = true;   // rxg's and rxp's arithmetic: a verify row equals the decode row
  struct State {};
  __hip_bfloat16* y2;
  int ldy2, n1;
  int ng, t0, nt;
  LinGroup g[2];
  __device__ __forceinline__ int xblocks() const { return nt; }
  __device__ __forceinline__ __hip_bfloat16* yrow(int tok, size_t r0) const {
    return r0 < (size_t)n1 ? y + (size_t)tok * ldy + r0 : y2 + (size_t)tok * ldy2 + (r0 - n1);
  }
  __device__ __forceinline__ void pre(State&, const TqG16Ctx&) const {}
  __device__ __forceinline__ bool load(State&, const TqG16Ctx&, int) const { return true; }
  __device__ __forceinline__ void load_tok(State&, const TqG16Ctx&, int, int, int) const {}
  __device__ __forceinline__ bool form(State&, const TqG16Ctx&, int, int, int, int, int, const float (&raw)[4], float (&v)[4]) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = raw[i];
    return true;
  }
  template <class L, class Mk>
  __device__ __forceinline__ void ba(State&, const TqG16Ctx& c, L&&, Mk&&, float*, size_t) const {
    if (blockIdx.y) return;   // the 8-bit rows take the whole K in their slice-0 workgroup
    extern __shared__ float pk[];
    const int t = blockIdx.x, gi = t >= t0;
    const LinGroup& G = g[gi];
    const int n0 = (t - (gi ? t0 : 0)) * 16;
    lin_small_chunks<true>(G, reinterpret_cast<const uint16_t*>(x) + (size_t)min(c.tid & 15, M - 1) * ldx, K, n0, c.w, 8, pk);
    __syncthreads();
    const int m = c.tid >> 4, n = c.tid & 15;
    if (m < M && n0 + n < G.N) reinterpret_cast<uint16_t*>(G.y)[(size_t)m * G.ldy + n0 + n] = f2bf(lin_small_total(pk, (K + KC - 1) / KC, m, n));
  }
  __device__ __forceinline__ void post(State&, const TqG16Ctx&, float (&)[16]) const {}
  __device__ __forceinline__ void epi(const TqG16Ctx&, bool, size_t, const __hip_bfloat16 (&)[16]) const {}
};

#define TQD_K(KB)                                                                                                    \
  extern "C" __global__ __launch_bounds__(256) void rxg_##KB##_0(const RxG a) { tq_gemv_rx_body<KB>(a); }               \
  extern "C" __global__ __launch_bounds__(256) void rxp_##KB##_0(const RxP a) { tq_gemv_rx_body<KB>(a); }             \
  extern "C" __global__ __launch_bounds__(256) void g16g_##KB##_0(const G16G a) { tq_gemm16_body<KB>(a); }
TQD_K(3) TQD_K(4) TQD_K(5) TQD_K(6)   // a matrix's width is its own (the shared body's 3-6 bits)
