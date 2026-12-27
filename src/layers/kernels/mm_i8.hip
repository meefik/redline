// The launcher (geometry, argument checks) is op_mm_i8 in layers/tq.c; kernels are extern "C" so dev.c can load them by name.
// Prefill int8 GEMM for gfx1201 (iu8 WMMA 16 x 16 x 16) with the scale epilogue fused:
//   out[m, n] = bf16(sum_k a[m, k] b[n, k] * sa[m] * r[n])
// the same result as the Triton kernel it replaced, bit for bit. a (M, K) int8 row-major (per-token quantised activations);
// b the dequantised int8 weights in WMMA fragment order (layout as the packer writes it):
//   [N / 32][K / 64][f 2][c 2][h 2][l 16][16 B]: row 32 nb + 16 f + l, bytes 64 kb + 32 h + 16 c .. + 15
// so each wave loads its b fragments straight from global into registers (one coalesced 512-byte load per fragment
// half), a K block ahead, without LDS. a goes through LDS, double-buffered, 16-byte chunks XOR-swizzled by row.
//
// The WMMA runs transposed (b rows as the A operand, a rows as the B operand): a lane's accumulator holds 8 consecutive
// n of one m, one 16-byte store. The K order inside a WMMA is free (int32 sums): lane half h takes bytes
// [32 h, 32 h + 32) of each 64-byte K block of both operands. 128 x 256 tiles, 8 waves as 2 (m) x 4 (n) of 64 x 64
// (16 accumulators); one barrier per K block, mid-block, so the second half's fragment reads and the next block's
// first-half reads overlap the WMMAs. Grouped tile order (8 M tiles per group).
//
// On the R9700 the GEMM runs at the 300 W cap (~2.2 GHz): what sets the rate is the bytes moved per op, which is why b
// skips LDS (measured). Needs N % 256 == 0, K % 128 == 0, out rows 16-byte
// aligned; rows past M load as zeros and are not stored (buffer resources).
//
// mm_i8_silu is the gate_up GEMM of a SwiGLU MLP: b holds N rows, the gate rows then the up rows, and a tile takes 128 gate
// columns (waves wn 0, 1) with the same 128 up columns (wn 2, 3). The up waves hand their bf16 results to the gate waves through
// LDS, which store bf16(silu(g) * u) into an (M, N / 2) output with the unfused expression's bf16 roundings and exp (rotq's
// SiluAndMul): the (M, N) intermediate is never written or read back. Needs N % 256 == 0.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int mi_i2 __attribute__((ext_vector_type(2)));
typedef int mi_i8 __attribute__((ext_vector_type(8)));
typedef unsigned mi_u4 __attribute__((ext_vector_type(4)));

struct MMArgs { const int8_t* a; const int8_t* b; const float* sa; const float* r; void* o; int M, N, K, ldo; };

__device__ __forceinline__ __amdgpu_buffer_rsrc_t mi_rsrc(const void* p, unsigned bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0, (int)bytes, 0x31004000);
}
__device__ __forceinline__ void mi_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
// LDS byte offset of 16-byte chunk c (0..3) of row r (64-byte rows): 16 rows x one chunk hit distinct banks
__device__ __forceinline__ int mi_off(int r, int c) { return r * 64 + ((c ^ ((r >> 2) & 3)) << 4); }
// fp32 -> bf16 bits, round to nearest even (finite inputs)
__device__ __forceinline__ unsigned mi_rn(float x) {
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return u + 0x7fffu + ((u >> 16) & 1u);
}
// two fp32 -> packed bf16 (round to nearest even), lo in the low half
__device__ __forceinline__ unsigned mi_pack(float lo, float hi) {
  return __builtin_amdgcn_perm(mi_rn(hi), mi_rn(lo), 0x07060302u);
}
#define MI_FENCE() __builtin_amdgcn_sched_barrier(0)

constexpr int MI_GM = 8;

template <bool SW>
__device__ __forceinline__ void mm_i8_body(const MMArgs& p) {
  constexpr int BM = 128, BN = 256, WM = 2, TM = 4, TN = 4, LPT = BM * 4 / 256;
  __shared__ __attribute__((aligned(16))) char lds[2][BM * 64];
  const int tid = threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5), l16 = lane & 15,
            half = lane >> 4, wm = wave % WM, wn = wave / WM;
  const int npm = (p.M + BM - 1) / BM, npn = p.N / BN;
  const int pid = blockIdx.x, width = MI_GM * npn, first = (pid / width) * MI_GM;
  const int gs = min(npm - first, MI_GM);
  const int pm = first + (pid % width) % gs, pn = (pid % width) / gs;
  // SW: pn counts 128-column gate tiles; this wave's rows are gate rows (wn < 2) or the same columns of the up half
  const int m0 = pm * BM, n0 = SW ? pn * (BN / 2) : pn * BN;
  const int nw0 = SW ? n0 + (wn >> 1) * (p.N / 2) + (wn & 1) * 64 : n0 + wn * 64;   // first weight row of this wave
  const int nk = p.K / 64;
  const auto rA = mi_rsrc(p.a + (long)m0 * p.K, (unsigned)min(BM, p.M - m0) * p.K);
  // this wave's 64 b rows: two 32-row blocks of nk * 2 KB each
  const auto rB = mi_rsrc(p.b + (long)(nw0 / 32) * nk * 2048, (unsigned)(TN / 2) * nk * 2048);
  // a staging: chunk i = tid + 256 j is row i / 4, 16-byte column i % 4
  int goff[LPT], loff[LPT];
#pragma unroll
  for (int j = 0; j < LPT; ++j) {
    const int i = tid + 256 * j, row = i >> 2, c = i & 3;
    goff[j] = row * p.K + 16 * c;
    loff[j] = mi_off(row, c);
  }
  mi_u4 st[LPT];
  auto gload = [&](int k0) {
#pragma unroll
    for (int j = 0; j < LPT; ++j)
      st[j] = __builtin_bit_cast(mi_u4, __builtin_amdgcn_raw_buffer_load_b128(rA, goff[j] + k0, 0, 0));
  };
  auto lstore = [&](int buf) {
#pragma unroll
    for (int j = 0; j < LPT; ++j) *reinterpret_cast<mi_u4*>(lds[buf] + loff[j]) = st[j];
  };
  // b fragments of K block kb: [n tile f][chunk c]
  auto bload = [&](int kb, mi_u4 (&fb)[TN][2]) {
#pragma unroll
    for (int f = 0; f < TN; ++f)
#pragma unroll
      for (int c = 0; c < 2; ++c)
        fb[f][c] = __builtin_bit_cast(mi_u4, __builtin_amdgcn_raw_buffer_load_b128(
            rB, ((f >> 1) * nk + kb) * 2048 + (f & 1) * 1024 + c * 512 + lane * 16, 0, 0));
  };
  // a fragments of chunk c (two WMMA k-steps) from LDS
  auto ldfrag = [&](const char* L, int c, mi_u4 (&fa)[TM]) {
#pragma unroll
    for (int j = 0; j < TM; ++j) fa[j] = *reinterpret_cast<const mi_u4*>(L + mi_off(wm * TM * 16 + 16 * j + l16, 2 * half + c));
  };
  mi_i8 acc[TN][TM];
#pragma unroll
  for (int i = 0; i < TN; ++i)
#pragma unroll
    for (int j = 0; j < TM; ++j) acc[i][j] = mi_i8{0, 0, 0, 0, 0, 0, 0, 0};
  mi_u4 gate[2][TN];   // SW epilogue: the gate waves' values of the pair of j in flight
  auto mma = [&](const mi_u4 (&fa)[TM], const mi_u4 (&fb)[TN][2], int c) {
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int i = 0; i < TN; ++i)
#pragma unroll
        for (int j = 0; j < TM; ++j) {
          const mi_i2 x{(int)fb[i][c][2 * s], (int)fb[i][c][2 * s + 1]};
          const mi_i2 y{(int)fa[j][2 * s], (int)fa[j][2 * s + 1]};
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, x, true, y, acc[i][j], false);
        }
  };
  mi_u4 fa0[TM], fa1[TM], fbA[TN][2], fbB[TN][2];
  gload(0);
  bload(0, fbA);
  lstore(0);
  if (nk > 1) gload(64);
  mi_sync();
  ldfrag(lds[0], 0, fa0);
  // one K block: b fragments fb (the next block's go into fbn), a from LDS buffer cur
  auto step = [&](int kt, int cur, mi_u4 (&fb)[TN][2], mi_u4 (&fbn)[TN][2]) {
    if (kt + 1 < nk) bload(kt + 1, fbn);
    ldfrag(lds[cur], 1, fa1);
    MI_FENCE();
    mma(fa0, fb, 0);
    MI_FENCE();
    if (kt + 1 < nk) lstore(cur ^ 1);
    mi_sync();
    if (kt + 2 < nk) gload((kt + 2) * 64);
    if (kt + 1 < nk) ldfrag(lds[cur ^ 1], 0, fa0);
    MI_FENCE();
    mma(fa1, fb, 1);
    MI_FENCE();
  };
  for (int kt = 0; kt < nk; kt += 2) {   // nk even (K % 128 == 0): the b register sets alternate statically
    step(kt, 0, fbA, fbB);
    step(kt + 1, 1, fbB, fbA);
  }
  // epilogue: lane holds m = m0 + 64 wm + 16 j + l16, weight row nw0 + 16 i + 8 half + v
  const long ldo = p.ldo;
  const int mrows = min(BM, p.M - m0);
  // the bf16 of element (j, i): eight consecutive columns, packed
  auto outv = [&](int j, int i, float sa) {
    float rr[8];   // r may be any fp32 view: element loads
#pragma unroll
    for (int e = 0; e < 8; ++e) rr[e] = p.r[nw0 + 16 * i + 8 * half + e];
    mi_u4 w;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float y0 = (float)acc[i][j][2 * e] * sa * rr[2 * e];
      const float y1 = (float)acc[i][j][2 * e + 1] * sa * rr[2 * e + 1];
      w[e] = mi_pack(y0, y1);
    }
    return w;
  };
  if constexpr (!SW) {
    const auto rO = mi_rsrc((char*)p.o + 2 * ((long)m0 * ldo + n0), (unsigned)(((long)(mrows - 1) * ldo + BN) * 2));
#pragma unroll
    for (int j = 0; j < TM; ++j) {
      const int ml = wm * TM * 16 + 16 * j + l16;
      const float sa = m0 + ml < p.M ? p.sa[m0 + ml] : 0.f;
#pragma unroll
      for (int i = 0; i < TN; ++i)
        __builtin_amdgcn_raw_buffer_store_b128(outv(j, i, sa), rO, (int)(2 * ((long)ml * ldo + wn * 64 + 16 * i + 8 * half)), 0, 0);
    }
  } else {
    const auto rO = mi_rsrc((char*)p.o + 2 * ((long)m0 * ldo + n0), (unsigned)(((long)(mrows - 1) * ldo + BN / 2) * 2));
    const int slot = ((wn & 1) * WM + wm) * 2 * TN * 32 + lane;   // 16-byte units: an up wave's [jl][i][lane]
    mi_sync();   // every wave is done with the A tiles in LDS
#pragma unroll
    for (int jj = 0; jj < TM / 2; ++jj) {
#pragma unroll
      for (int jl = 0; jl < 2; ++jl) {
        const int j = 2 * jj + jl;
        const int ml = wm * TM * 16 + 16 * j + l16;
        const float sa = m0 + ml < p.M ? p.sa[m0 + ml] : 0.f;
        mi_u4 g[TN];
#pragma unroll
        for (int i = 0; i < TN; ++i) g[i] = outv(j, i, sa);
        if (wn >= 2) {
#pragma unroll
          for (int i = 0; i < TN; ++i) reinterpret_cast<mi_u4*>(lds)[slot + (jl * TN + i) * 32] = g[i];
        } else {
          // the up wave's values are read after the barrier below: keep the gate's in registers
#pragma unroll
          for (int i = 0; i < TN; ++i) gate[jl][i] = g[i];
        }
      }
      mi_sync();
      if (wn < 2) {
#pragma unroll
        for (int jl = 0; jl < 2; ++jl) {
          const int ml = wm * TM * 16 + 16 * (2 * jj + jl) + l16;
#pragma unroll
          for (int i = 0; i < TN; ++i) {
            const mi_u4 u = reinterpret_cast<const mi_u4*>(lds)[slot + (jl * TN + i) * 32];
            mi_u4 w;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              float o[2];
#pragma unroll
              for (int h = 0; h < 2; ++h) {   // the bf16 gate and up as floats; the product rounded once
                const unsigned sh = 16 * h;
                const float gv = __builtin_bit_cast(float, ((gate[jl][i][e] >> sh) & 0xffffu) << 16);
                const float uv = __builtin_bit_cast(float, ((u[e] >> sh) & 0xffffu) << 16);
                o[h] = gv / (1.f + __expf(-gv)) * uv;
              }
              w[e] = mi_pack(o[0], o[1]);
            }
            __builtin_amdgcn_raw_buffer_store_b128(w, rO, (int)(2 * ((long)ml * ldo + wn * 64 + 16 * i + 8 * half)), 0, 0);
          }
        }
      }
      mi_sync();   // the next pair of j reuses the LDS
    }
  }
}
extern "C" __global__ __launch_bounds__(256) void mm_i8(const MMArgs p) { mm_i8_body<false>(p); }
extern "C" __global__ __launch_bounds__(256) void mm_i8_silu(const MMArgs p) { mm_i8_body<true>(p); }
