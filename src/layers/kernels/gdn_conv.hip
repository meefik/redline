// GDN prefill front end for gfx1201: causal depthwise conv1d (width 4) + SiLU over the projected mixed_qkv, q / k
// l2norm, the q / k / v split, and the gates g = -e^A_log softplus(a + dt_bias) (or e^g), beta = sigmoid(b): what
// the model's causal conv1d plus the post-conv prep returns.
//
// A streaming kernel: each half-wave owns one 128-channel head (lane: 8 consecutive channels, one 16-byte load and
// store per token) and walks a block of BT tokens in order, keeping the three previous inputs in registers, so every
// mixed_qkv row is read once (plus three rows per block). A sequence's first three taps come from its conv state (or
// are zero without one); tokens of several sequences may share a block. q / k heads are l2-normalised across their
// half-wave with lane shuffles. Half-waves of v heads also write g and beta for their head. The conv-state update runs
// after this kernel (conv_state.hip), so nothing here reads a state another block has written.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

#include "lane.h"

typedef unsigned gc_u4 __attribute__((ext_vector_type(4)));

struct GCArgs {
  const uint16_t* x; long sx;                 // mixed_qkv (L, dim) bf16, row stride sx, unit channel stride
  const uint16_t* w; const uint16_t* bias;    // conv weight (dim, 4) bf16 contiguous; bias (dim) bf16 or null
  const uint16_t* cs; long cs_seq, cs_dim, cs_tok;   // conv states (lines, dim, 3) bf16 (read only here)
  const int* ci; const uint8_t* hi; const int* cu;   // cache indices, has_initial_state (bool), cu_seqlens (nseq + 1)
  const uint16_t* a; long sa; const uint16_t* b; long sb;   // (L, HV) bf16 views
  const uint16_t* alog; const uint16_t* dtb;  // (HV) bf16
  uint16_t* q; uint16_t* k; uint16_t* v; float* g; float* beta;
  int L, nseq, H, HV, null_id, pad_id, g_exp;
};

__device__ __forceinline__ __amdgpu_buffer_rsrc_t gc_rsrc(const void* p, long bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0,
                                           (int)(bytes < 0x7fffffffL ? bytes : 0x7fffffffL), 0x31004000);
}
__device__ __forceinline__ float gc_bf(uint16_t u) { return __builtin_bit_cast(float, (unsigned)u << 16); }
__device__ __forceinline__ float gc_lo(unsigned u) { return __builtin_bit_cast(float, u << 16); }
__device__ __forceinline__ float gc_hi(unsigned u) { return __builtin_bit_cast(float, u & 0xffff0000u); }
__device__ __forceinline__ unsigned gc_rn(float x) {   // fp32 -> bf16 bits (<< 16), round to nearest even
  const unsigned u = __builtin_bit_cast(unsigned, x);
  return u + 0x7fffu + ((u >> 16) & 1u);
}
__device__ __forceinline__ unsigned gc_pack(float lo, float hi) {
  return __builtin_amdgcn_perm(gc_rn(hi), gc_rn(lo), 0x07060302u);
}
__device__ __forceinline__ float gc_exp(float x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
__device__ __forceinline__ float gc_log(float x) { return __builtin_amdgcn_logf(x) * 0.6931471805599453f; }
__device__ __forceinline__ float gc_sigmoid(float x) { return 1.f / (1.f + gc_exp(-x)); }
__device__ __forceinline__ void gc_unpack(gc_u4 r, float (&f)[8]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) { f[2 * i] = gc_lo(r[i]); f[2 * i + 1] = gc_hi(r[i]); }
}

template <int BT>
__device__ __forceinline__ void gdn_conv_body(const GCArgs& a) {
  const int lane = threadIdx.x & 31, ln = lane & 15;
  const int hh = 2 * (blockIdx.x * 8 + (threadIdx.x >> 5)) + (lane >> 4);   // head of this half-wave
  const int H = a.H, HV = a.HV, nh = 2 * H + HV;
  const bool live = hh < nh;
  const int hq = live ? hh : nh - 1;                                     // idle half-waves shadow the last head
  const long c0 = (long)hq * 128 + 8 * ln;                               // first channel of this lane
  const int t0 = blockIdx.y * BT, t1 = min(t0 + BT, a.L);

  float w[4][8], bs[8];
  {
    const gc_u4* wp = reinterpret_cast<const gc_u4*>(a.w + c0 * 4);     // 8 channels x 4 taps, contiguous
    float wf[32];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f[8];
      gc_unpack(wp[i], f);
#pragma unroll
      for (int e = 0; e < 8; ++e) wf[8 * i + e] = f[e];
    }
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
      for (int j = 0; j < 4; ++j) w[j][c] = wf[4 * c + j];
#pragma unroll
    for (int c = 0; c < 8; ++c) bs[c] = a.bias ? gc_bf(a.bias[c0 + c]) : 0.f;
  }

  // the sequence of token t0, and the window x[t0 - 1], x[t0 - 2], x[t0 - 3] (state slots before the sequence start)
  int s = 0;
  while (s + 1 < a.nseq && a.cu[s + 1] <= t0) ++s;
  int start = a.cu[s], next = a.cu[s + 1];
  float win[3][8];
  auto seq_state = [&](int sq, bool& has, long& base) {
    const int cidx = a.ci[sq];
    has = a.hi[sq] != 0 && cidx != a.null_id && cidx != a.pad_id;
    base = (long)cidx * a.cs_seq + c0 * a.cs_dim;
  };
  bool has;
  long sbase;
  seq_state(s, has, sbase);
#pragma unroll
  for (int j = 1; j <= 3; ++j) {
    const int tj = t0 - j;
    if (tj >= start) {
      float f[8];
      gc_unpack(*reinterpret_cast<const gc_u4*>(a.x + (long)tj * a.sx + c0), f);
#pragma unroll
      for (int c = 0; c < 8; ++c) win[j - 1][c] = f[c];
    } else {
      const int back = start - tj;   // 1..3
#pragma unroll
      for (int c = 0; c < 8; ++c)
        win[j - 1][c] = has ? gc_bf(a.cs[sbase + c * a.cs_dim + (3 - back) * a.cs_tok]) : 0.f;
    }
  }

  const long rows = a.L - t0;
  const __amdgpu_buffer_rsrc_t rX = gc_rsrc(a.x + (long)t0 * a.sx, ((rows - 1) * a.sx + 2 * H * 128 + HV * 128) * 2);
  uint16_t* op;
  long ost;
  if (hq < H) { op = a.q + hq * 128; ost = (long)H * 128; }
  else if (hq < 2 * H) { op = a.k + (hq - H) * 128; ost = (long)H * 128; }
  else { op = a.v + (hq - 2 * H) * 128; ost = (long)HV * 128; }
  const __amdgpu_buffer_rsrc_t rO = gc_rsrc(op + (long)t0 * ost, live ? ((rows - 1) * ost + 128) * 2 : 0);
  const bool norm = hq < 2 * H;
  const unsigned xoff = 16 * ln + (unsigned)(hq * 256), sxb = (unsigned)(a.sx * 2), oxb = (unsigned)(ost * 2);

  // 8 rows in flight per lane, the next 8 loaded while these are used. Loads and stores carry the non-temporal hint
  // (aux 1): the stream is read and written once (measured: 1,305 -> ~1,180 us per 4,851 + 11,520-token pair of
  // layers, ~580 GB/s at 11,520 tokens = a plain copy of the same bytes).
  constexpr int U = 8;
  gc_u4 xr[U];
#pragma unroll
  for (int u = 0; u < U; ++u)
    xr[u] = __builtin_bit_cast(gc_u4, __builtin_amdgcn_raw_buffer_load_b128(rX, u * sxb + xoff, 0, 1));
  for (int tb = t0; tb < t1; tb += U) {
    gc_u4 cur[U];
#pragma unroll
    for (int u = 0; u < U; ++u) cur[u] = xr[u];
    if (tb + U < t1) {
#pragma unroll
      for (int u = 0; u < U; ++u)
        xr[u] = __builtin_bit_cast(gc_u4, __builtin_amdgcn_raw_buffer_load_b128(rX, (tb + U - t0 + u) * sxb + xoff,
                                                                                0, 1));
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int t = tb + u;
      if (t >= t1) break;
      if (t >= next) {   // first token of a new sequence: its taps before t come from its conv state
        while (t >= a.cu[s + 1]) ++s;
        start = a.cu[s];
        next = a.cu[s + 1];
        seq_state(s, has, sbase);
#pragma unroll
        for (int j = 0; j < 3; ++j)   // win[j] = x[t - 1 - j] = state slot 2 - j
#pragma unroll
          for (int c = 0; c < 8; ++c) win[j][c] = has ? gc_bf(a.cs[sbase + c * a.cs_dim + (2 - j) * a.cs_tok]) : 0.f;
      }
      float x0[8], y[8];
      gc_unpack(cur[u], x0);
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        float acc = x0[c] * w[3][c];
        acc = __builtin_fmaf(win[0][c], w[2][c], acc);
        acc = __builtin_fmaf(win[1][c], w[1][c], acc);
        acc = __builtin_fmaf(win[2][c], w[0][c], acc);
        acc += bs[c];
        y[c] = acc * gc_sigmoid(acc);
        ss = __builtin_fmaf(y[c], y[c], ss);
        win[2][c] = win[1][c];
        win[1][c] = win[0][c];
        win[0][c] = x0[c];
      }
#pragma unroll
      for (int m = 8; m >= 1; m >>= 1) ss += lane_xor(ss, m);
      const float r = norm ? 1.f / __builtin_sqrtf(ss + 1e-6f) : 1.f;
      gc_u4 o;
#pragma unroll
      for (int i = 0; i < 4; ++i) o[i] = gc_pack(y[2 * i] * r, y[2 * i + 1] * r);
      __builtin_amdgcn_raw_buffer_store_b128(o, rO, (t - t0) * oxb + 16 * ln, 0, 1);
    }
  }

  if (live && hq >= 2 * H) {   // gates of this v head for the block's tokens
    const int hv = hq - 2 * H;
    const float alog = gc_bf(a.alog[hv]), dtb = gc_bf(a.dtb[hv]);
    const float ea = gc_exp(alog);
    for (int t = t0 + ln; t < t1; t += 16) {
      const float av = gc_bf(a.a[(long)t * a.sa + hv]) + dtb;
      const float bv = gc_bf(a.b[(long)t * a.sb + hv]);
      float sp = av > 0.f ? av + gc_log(1.f + gc_exp(-av)) : gc_log(1.f + gc_exp(av));
      sp = av <= 20.f ? sp : av;
      float gg = -ea * sp;
      if (a.g_exp) gg = gc_exp(gg);
      a.g[(long)t * HV + hv] = gg;
      a.beta[(long)t * HV + hv] = gc_sigmoid(bv);
    }
  }
}

// grid (ceil((2 H + HV) / 16), ceil(L / BT)), 256 threads: 8 waves, two heads per wave

extern "C" __global__ __launch_bounds__(256) void gdn_conv_32(const GCArgs a) { gdn_conv_body<32>(a); }
extern "C" __global__ __launch_bounds__(256) void gdn_conv_64(const GCArgs a) { gdn_conv_body<64>(a); }
extern "C" __global__ __launch_bounds__(256) void gdn_conv_128(const GCArgs a) { gdn_conv_body<128>(a); }
