// Qwen3.8's fused trellis GEMV / GEMM: the shared bodies (layers/kernels/tq_gemv.h) with the decoder layer's neighbours folded
// into their input and output. Launchers: op_rxf and op_g16f (ops.c); one extern "C" kernel per instance, rxf_<bits>_<mode>
// (M = 1) and g16f_<bits>_<mode> (M = 2..16). The plain inputs without these outputs run the shared kernels instead.
//
// MODE 1: x as is. 2: x = [gate | up] (2K), input silu(gate) * up (the MLP's SiluAndMul folded into the down projection).
// 3: the GDN output norm rms(x) * w * silu(z) per 128-column group (w: nw, 128 bf16; RMSNormGated folded into out_proj).
// 4: x * sigmoid(gate) (the attention output gate folded into o_proj), the gate of column c at z[(c / zgrp) * zgst + c % zgrp]
// (zgrp a multiple of 4; 8-byte aligned). 5: GemmaRMSNorm(x + res) over the whole row (the decoder layer's residual add +
// norm folded into the next projection; res = z, weight nw (K bf16, used as w + 1); the row's sum of squares from pssin
// partials or read whole), row block 0 writing the new residual to rout; nbx extra row blocks computing bay = normed x @ bw^T
// for a bf16 bw (nba, K) in fp32.
// Any mode: with pss, the row block's sum of (y + pres)^2 (the partials a MODE 5 consumer takes instead of the whole row).
// M = 1, MODE 5: the first cnb row blocks become the causal conv + SiLU of the GDN layer's channels instead of y (qkvz).
// M = 2..16: qo / qpair, a producer writes its MODE 5 / SiluAndMul consumer's rotated int8 input; qi, that consumer reads it.
#include "tq_gemv.h"
#include "gdn_row.h"
#include "gated.h"

// the LDS of the fused outputs (one array per kernel: function-scope __shared__)
__device__ __forceinline__ float* rx_ssum() { __shared__ float s[8]; return s; }          // M = 1: per-wave sums of squares
__device__ __forceinline__ float* g16_rr5() { __shared__ float s[16]; return s; }         // MODE 5: per-token norm scale
__device__ __forceinline__ float (*g16_red())[16] { __shared__ float s[8][16]; return s; }   // pss: per-wave sums

// ---- M = 1 -----------------------------------------------------------------------------------------------------------
template <int MODE>
struct RxF : TqRx {
  const __hip_bfloat16* zg; const __hip_bfloat16* nw; float eps; int zgrp, zgst; __hip_bfloat16* rout; const int8_t* bq; const float* bs;
  int nbx, nba; __hip_bfloat16* bay; const __hip_bfloat16* pres; float* pss; const float* pssin; int npss;
  uint16_t* cst; const uint16_t* cw; uint16_t* cout; int cnb;   // the first cnb row blocks go through conv_row instead of y

  static constexpr bool LDS = false, XB = MODE == 5;
  static constexpr int RB5 = 6;   // MODE 5: blocks per wave over the full row (K <= 6144)
  static constexpr int OWNB = MODE == 5 ? RB5 : 0;   // MODE 5: the normed input, from registers
  struct State { float blk[MODE == 5 ? RB5 : 1][4]; };
  __device__ __forceinline__ int xblocks() const { return nbx; }

  // MODE 5: the input is GemmaRMSNorm(x + res) over the whole row (x = this layer's output, res = zg, weight nw stored
  // as w with the norm using w + 1), (fused add + RMSNorm): t = x + res in fp32, the new residual bf16(t),
  // out = bf16(t * rsqrt(mean(t^2) + eps) * (w + 1)). Every workgroup reads the whole row once (wave w: 128-blocks w,
  // w + 8, ..., held in registers), sums its squares, and normalises the blocks of its own K-slice from registers.
  __device__ __forceinline__ bool pre(State& s, const TqRxCtx& c) const {
    if constexpr (MODE == 5) {
      float (&t5)[RB5][4] = s.blk;
      float* wsum = rx_ssum();
      const int wave = c.wave, lane = c.lane, rb = c.rb, c_begin = c.c_begin, nc = c.nc, nbq = c.nbq;
      const bool isba = c.isba;
      float* xs_ = c.xs;
      const int b0 = c_begin >> 7, b1 = c.c_end >> 7;
      const int nkb = K >> 7;
      uint2 w5[RB5];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < RB5; ++j) {
        const int gb = wave + 8 * j;
        if (gb < nkb && (pssin == nullptr || (gb >= b0 && gb < b1))) {
          const int cg = gb * 128 + lane * 4;
          const uint2 rh = *reinterpret_cast<const uint2*>(x + cg);
          const uint2 rs = *reinterpret_cast<const uint2*>(zg + cg);
          if (gb >= b0 && gb < b1) w5[j] = *reinterpret_cast<const uint2*>(nw + cg);
          const __hip_bfloat16* eh = reinterpret_cast<const __hip_bfloat16*>(&rh);
          const __hip_bfloat16* es = reinterpret_cast<const __hip_bfloat16*>(&rs);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            t5[j][i] = __bfloat162float(eh[i]) + __bfloat162float(es[i]);
            ss += t5[j][i] * t5[j][i];
          }
        }
      }
      if (pssin != nullptr) {  // the producer GEMV's per-row-block partial sums: one load per lane, the same lane tree in
        // every workgroup (deterministic; a serial walk exposed ~20 dependent loads per workgroup)
        ss = 0.f;
        for (int i = lane; i < npss; i += 32) ss += pssin[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
      } else {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
        if (lane == 0) wsum[wave] = ss;
        __syncthreads();
        ss = wsum[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) ss += wsum[w];
      }
      const float rr = rsqrtf(ss / (float)K + eps);
#pragma unroll
      for (int j = 0; j < RB5; ++j) {
        const int gb = wave + 8 * j;
        if (gb < nkb && gb >= b0 && gb < b1) {
          const int cg = gb * 128 + lane * 4;
          const __hip_bfloat16* ew = reinterpret_cast<const __hip_bfloat16*>(&w5[j]);
          if (rb == 0) {
            uint2 ro;
            __hip_bfloat16* eo = reinterpret_cast<__hip_bfloat16*>(&ro);
#pragma unroll
            for (int i = 0; i < 4; ++i) eo[i] = __float2bfloat16(t5[j][i]);
            *reinterpret_cast<uint2*>(rout + cg) = ro;
          }
#pragma unroll
          for (int i = 0; i < 4; ++i)
            t5[j][i] = __bfloat162float(__float2bfloat16(t5[j][i] * rr * (__bfloat162float(ew[i]) + 1.f)));
          if (isba) *reinterpret_cast<float4*>(xs_ + cg - c_begin) = make_float4(t5[j][0], t5[j][1], t5[j][2], t5[j][3]);
        }
      }
      if (isba) {  // 8-bit GEMV rows (rb - nbq) * 32 .. + 31 of (bq, bs) (nba rows of K, a scale per 128) on the normed K-slice
        __syncthreads();
        const int r0 = (rb - nbq) * 32 + wave * 4;
        float sm[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = lane * 8; i < nc; i += 256) {
          const float4 xa = *reinterpret_cast<const float4*>(xs_ + i);
          const float4 xb = *reinterpret_cast<const float4*>(xs_ + i + 4);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (r0 + j < nba) {
              const uint2 wv = *reinterpret_cast<const uint2*>(bq + (size_t)(r0 + j) * K + c_begin + i);
              const int8_t* e = reinterpret_cast<const int8_t*>(&wv);
              const float sc = bs[(size_t)(r0 + j) * (K >> 7) + ((c_begin + i) >> 7)];   // a weight is bf16(code * scale), as lin's 8-bit chain reads it
              sm[j] += xa.x * rbf(e[0] * sc) + xa.y * rbf(e[1] * sc) + xa.z * rbf(e[2] * sc) + xa.w * rbf(e[3] * sc) +
                       xb.x * rbf(e[4] * sc) + xb.y * rbf(e[5] * sc) + xb.z * rbf(e[6] * sc) + xb.w * rbf(e[7] * sc);
            }
          }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) sm[j] += lane_xor(sm[j], o);
        }
        if (gridDim.y == 1) {
          if (lane < 4 && r0 + lane < nba) bay[r0 + lane] = __float2bfloat16(lane == 0 ? sm[0] : lane == 1 ? sm[1] : lane == 2 ? sm[2] : sm[3]);
          return true;
        }
        // row (rb - nbq) * 32 + wave * 4 + lane (lane < 4) -> local slot wave * 4 + lane of the block's 256
        const bool own = lane < 4 && r0 + lane < nba;
        const float sv = lane == 0 ? sm[0] : lane == 1 ? sm[1] : lane == 2 ? sm[2] : sm[3];
        splitk_finish(acc, cnt, *c.last, rb, wave * 4 + (lane & 3), own, own ? sv : 0.f, [&](float t) {
          if (own) bay[r0 + lane] = __float2bfloat16(t);
        });
        return true;
      }
    }
    return false;
  }

  __device__ __forceinline__ void in(State&, const TqRxCtx& c, int cl, float (&v)[4]) const {
    if constexpr (MODE == 2) silu_mul4(v, x + K + c.c_begin + cl);
    if constexpr (MODE == 4) {  // attention output gate: x * sigmoid(g), g of column c at zg[(c / zgrp) * zgst + c % zgrp]
      const int cg = c.c_begin + cl;
      const uint2 rawg = *reinterpret_cast<const uint2*>(zg + (cg / zgrp) * zgst + cg % zgrp);
      const __hip_bfloat16* eg = reinterpret_cast<const __hip_bfloat16*>(&rawg);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = gate_sigmoid(v[i], __bfloat162float(eg[i]));
    }
    if constexpr (MODE == 3) {  // gated RMSNorm per 128-column group (one wave block): rms(x) * w * silu(z), fp32
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
      const float r = rsqrtf(ss * (1.f / 128.f) + eps);
      const uint2 rawz = *reinterpret_cast<const uint2*>(zg + c.c_begin + cl);
      const __hip_bfloat16* ez = reinterpret_cast<const __hip_bfloat16*>(&rawz);
      const uint2 raww = *reinterpret_cast<const uint2*>(nw + c.lane * 4);
      const __hip_bfloat16* ew = reinterpret_cast<const __hip_bfloat16*>(&raww);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = gated_rms<true>(v[i], r, __bfloat162float(ew[i]), __bfloat162float(ez[i]));
    }
  }

  // the row block's 256 outputs; with pss, also the block's sum of (y + pres)^2 (the next residual-add norm's partial sum
  // of squares, read by a MODE 5 consumer instead of the whole row). Called by the whole workgroup.
  __device__ __forceinline__ void out(const TqRxCtx& c, int r, __hip_bfloat16 yb) const {
    const int rb = c.rb;
    if (rb < cnb) {   // MODE 5 qkvz: the causal conv + SiLU of the channel this row is, in place of storing it
      const int ch = rb * 256 + r;
      cout[ch] = conv_row(__builtin_bit_cast(uint16_t, yb), cw + (size_t)ch * 4, cst + (size_t)ch * 3);
    } else {
      y[(size_t)rb * 256 + r] = yb;
    }
    if (pss != nullptr) {
      float* wsum = rx_ssum();
      const float t = __bfloat162float(yb) + __bfloat162float(pres[(size_t)rb * 256 + r]);
      float q = t * t;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) q += lane_xor(q, o);
      if (c.lane == 0) wsum[c.wave] = q;
      __syncthreads();
      if (c.tid == 0) {
        float u = wsum[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) u += wsum[w];
        pss[rb] = u;
      }
    }
  }
};

// ---- M = 2..16 -------------------------------------------------------------------------------------------------------
template <int MODE>
struct G16F : TqG16 {
  const __hip_bfloat16* z; int ldz; const __hip_bfloat16* nw; float eps; int zgrp, zgst;
  __hip_bfloat16* rout; const int8_t* bq; const float* bs; int nbx, nba; __hip_bfloat16* bay;
  const __hip_bfloat16* pres; int ldres; float* pss; int ldpss; const float* pssin; int ldpssin, npss;
  uint8_t* qo; int ldqo; const __hip_bfloat16* nwo; const float* dsgo;   // producer: the next addnorm's rotated input
  int qpair;   // producer for a SiluAndMul consumer: y = [gate | up], qo = rotate(silu(gate) * up); row blocks per half
  const uint8_t* qi; int ldqi;                                           // consumer (MODE 2, 5): that input, ready

  static constexpr bool XB = MODE == 5;
  struct State {
    float rz[2][4], rw[4], nwg[4];   // the second input of tokens w, w + 8; MODE 5 the block's norm weight; MODE 3 the group's
    bool qin, qown;                  // the producer wrote this block's rotated int8 input; and this workgroup takes it as is
  };
  __device__ __forceinline__ int xblocks() const { return nbx; }

  __device__ __forceinline__ void pre(State& s, const TqG16Ctx& c) const {
    const int w = c.w, lane = c.lane;
    s.qin = qi != nullptr && !c.isba;
    s.qown = s.qin && !(MODE == 5 && c.rb == 0);   // MODE 5 row block 0 still forms the new residual
    if constexpr (MODE == 3) bf4(nw + lane * 4, s.nwg);
    if constexpr (MODE == 5) {   // per-token rsqrt(mean((x + res)^2) + eps): wave w takes tokens w, w + 8
      float* rr5 = g16_rr5();
#pragma unroll
      for (int si = 0; si < 2; ++si) {
        const int t = w + 8 * si;
        if (t >= M) {   // tokens >= M: a finite scale (the ready-input path scales every lane's outputs)
          if (lane == 0) rr5[t] = 0.f;
          continue;
        }
        float ss = 0.f;
        if (pssin != nullptr) {   // the producer's per-row-block partials: one load per lane (a serial walk exposed
          // ~20 dependent loads at every workgroup's start), summed by the same lane tree in every workgroup
          for (int i = lane; i < npss; i += 32) ss += pssin[(size_t)t * ldpssin + i];
        } else {
          for (int gb = 0; gb < (K >> 7); ++gb) {
            float u[4], r[4];
            bf4(x + (size_t)t * ldx + gb * 128 + lane * 4, u);
            bf4(z + (size_t)t * ldz + gb * 128 + lane * 4, r);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float q = u[i] + r[i]; ss += q * q; }
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
        if (lane == 0) rr5[t] = rsqrtf(ss / (float)K + eps);
      }
    }
  }

  __device__ __forceinline__ bool load(State& s, const TqG16Ctx&, int cg) const {
    if (s.qown) return false;
    if constexpr (MODE == 5) bf4(nw + cg, s.rw);
    return true;
  }

  __device__ __forceinline__ void load_tok(State& s, const TqG16Ctx&, int si, int t, int cg) const {
    if constexpr (MODE == 2) bf4(x + (size_t)t * ldx + K + cg, s.rz[si]);
    if constexpr (MODE == 3 || MODE == 5) bf4(z + (size_t)t * ldz + cg, s.rz[si]);
    if constexpr (MODE == 4) bf4(z + (size_t)t * ldz + (cg / zgrp) * zgst + cg % zgrp, s.rz[si]);
  }

  // the rotated int8 row and its block scale, as the producer's epilogue wrote them
  __device__ __forceinline__ void take(const TqG16Ctx& c, int t, int b, int bf, int cg) const {
    const uint8_t* qr = qi + (size_t)t * ldqi;
    *reinterpret_cast<uint32_t*>(&c.xq[bf * 16 * TQ_G16_XS + t * TQ_G16_XS + c.lane * 4]) = *reinterpret_cast<const uint32_t*>(qr + cg);
    if (c.lane == 0) c.xsc[bf * 16 + t] = reinterpret_cast<const float*>(qr + K)[b];
  }

  __device__ __forceinline__ bool form(State& s, const TqG16Ctx& c, int si, int t, int b, int bf, int cg, const float (&raw)[4],
                                       float (&v)[4]) const {
    if (s.qown) {
      take(c, t, b, bf, cg);
      return false;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = raw[i];
    if constexpr (MODE == 2) silu_mul4(v, s.rz[si]);
    if constexpr (MODE == 3) {
      float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += lane_xor(ss, o);
      const float r = rsqrtf(ss * (1.f / 128.f) + eps);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = gated_rms<true>(v[i], r, s.nwg[i], s.rz[si][i]);
    }
    if constexpr (MODE == 4) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = gate_sigmoid(v[i], s.rz[si][i]);
    }
    if constexpr (MODE == 5) {
      float tt[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) tt[i] = v[i] + s.rz[si][i];
      if (c.rb == 0) {
        uint2 ro;
        __hip_bfloat16* eo = reinterpret_cast<__hip_bfloat16*>(&ro);
#pragma unroll
        for (int i = 0; i < 4; ++i) eo[i] = __float2bfloat16(tt[i]);
        *reinterpret_cast<uint2*>(rout + (size_t)t * K + cg) = ro;
      }
      if (s.qin) {
        take(c, t, b, bf, cg);
        return false;
      }
      const float r = g16_rr5()[t];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = rbf(tt[i] * r * (s.rw[i] + 1.f));
      if (c.isba) {   // the extra rows' input: normed bf16 [2][16][128] in the (then free) decode tiles
        uint2 xo;
        __hip_bfloat16* eo = reinterpret_cast<__hip_bfloat16*>(&xo);
#pragma unroll
        for (int i = 0; i < 4; ++i) eo[i] = __float2bfloat16(v[i]);
        *reinterpret_cast<uint2*>(reinterpret_cast<__hip_bfloat16*>(c.tile) + (bf * 16 + t) * 128 + c.lane * 4) = xo;
        return false;
      }
    }
    return true;
  }

  // MODE 5's extra row blocks: 8-bit rows of (bq, bs) as bf16 (code * scale) on the normed bf16 input with the bf16 WMMA (fp32 sums): this workgroup's 32
  // rows are two 16-row tiles; wave w takes tile w & 1 and 16-column K-steps w >> 1 and (w >> 1) + 4 of every 128-column
  // block (A: lane = row l % 16, 8 columns at 8 (l / 16), from bq; B: lane = token l % 16, the same columns, from xfb)
  template <class L, class Mk>
  __device__ __forceinline__ void ba(State&, const TqG16Ctx& c, L&& load_in, Mk&& make, float* pp, size_t sst) const {
    typedef short tq_v8s __attribute__((ext_vector_type(8)));
    typedef float tq_v8f __attribute__((ext_vector_type(8)));
    const int w = c.w, tok = c.tok, hk = c.hk, tid = c.tid, b0 = c.b0, b1 = c.b1, gb = c.gb;
    const __hip_bfloat16* xfb = reinterpret_cast<const __hip_bfloat16*>(c.tile);
    const int rt = w & 1, ks = w >> 1;
    const int ra = (int)blockIdx.x * 32 + 16 * rt + tok;   // this lane's A row
    const bool rv = ra < nba;
    tq_v8f dacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = b0; b < b1; ++b) {
      if (b + 1 < b1) load_in(b + 1);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kc = 16 * (ks + 4 * h) + 8 * hk;   // column within the block
        uint4 wq = make_uint4(0u, 0u, 0u, 0u);
        if (rv) {
          const uint2 cq = *reinterpret_cast<const uint2*>(bq + (size_t)ra * K + b * 128 + kc);
          const int8_t* e = reinterpret_cast<const int8_t*>(&cq);
          const float sc = bs[(size_t)ra * (K >> 7) + b];
          __hip_bfloat16 wb[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) wb[i] = __float2bfloat16(e[i] * sc);
          wq = *reinterpret_cast<const uint4*>(wb);
        }
        const uint4 xq4 = *reinterpret_cast<const uint4*>(xfb + ((b & 1) * 16 + tok) * 128 + kc);
        dacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(tq_v8s, wq),
                                                                  __builtin_bit_cast(tq_v8s, xq4), dacc);
      }
      if (b + 1 < b1) make(b + 1, (b + 1) & 1);
      __syncthreads();
    }
    // the four waves of a tile, summed in a fixed order through LDS (the free tile, [8 waves][16 rows][16 tokens])
    float* rb4 = reinterpret_cast<float*>(c.tile);
#pragma unroll
    for (int i = 0; i < 8; ++i) rb4[(w * 16 + 8 * hk + i) * 16 + tok] = dacc[i];
    __syncthreads();
    // lane (tok, hk == 0) of wave w: rows 4w .. 4w + 3 of the workgroup's 32 (tile (4w + j) / 16)
    const int r0 = (int)blockIdx.x * 32 + 4 * w;
    float sb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int rl = 4 * w + j, t2 = rl >> 4, rr = rl & 15;
      float u = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) u += rb4[((2 * q + t2) * 16 + rr) * 16 + tok];
      sb[j] = u;
    }
    // lanes l < 16 hold token l, rows r0 .. r0 + 3
    auto outb = [&](const float* t4) {
      if (hk || tok >= M) return;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (r0 + j < nba) bay[(size_t)tok * nba + r0 + j] = __float2bfloat16(t4[j]);
    };
    if (gridDim.y == 1) { outb(sb); return; }
    *(float4*)(pp + blockIdx.y * sst) = make_float4(sb[0], sb[1], sb[2], sb[3]);
    __threadfence(); __syncthreads();
    if (tid == 0) *c.last = atomicAdd(cnt + gb, 1u) == gridDim.y - 1;
    __syncthreads();
    if (!*c.last) return;
    __threadfence();
    float t4[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned sl = 0; sl < gridDim.y; ++sl) {
      const float4 u = *(const float4*)(pp + sl * sst);
      t4[0] += u.x; t4[1] += u.y; t4[2] += u.z; t4[3] += u.w;
    }
    if (tid == 0) cnt[gb] = 0;
    outb(t4);
  }

  __device__ __forceinline__ void post(State& s, const TqG16Ctx& c, float (&f)[16]) const {
    if (MODE == 5 && s.qin) {   // the ready input left the per-token norm scale out (y = r W x')
      const float r = g16_rr5()[c.tok];
#pragma unroll
      for (int i = 0; i < 16; ++i) f[i] *= r;
    }
  }

  // After the outputs' store (whole workgroup): pss, then a producer's handoff of its consumer's input
  __device__ __forceinline__ void epi(const TqG16Ctx& c, bool tv, size_t r0, const __hip_bfloat16 (&yb)[16]) const {
    const int w = c.w, hk = c.hk, tok = c.tok, tid = c.tid, lane = c.lane, rb = c.rb;
    float q = 0.f, uq[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) uq[i] = 0.f;
    if (tv && pss != nullptr) {
      const __hip_bfloat16* pr = pres + (size_t)tok * ldres + r0;
      __hip_bfloat16 rv[16];
      if (((uintptr_t)pr & 15) == 0) {
        *reinterpret_cast<uint4*>(&rv[0]) = *reinterpret_cast<const uint4*>(pr);
        *reinterpret_cast<uint4*>(&rv[8]) = *reinterpret_cast<const uint4*>(pr + 16);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) rv[i] = pr[i < 8 ? i : 8 + i];
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float u = __bfloat162float(yb[i]) + __bfloat162float(rv[i]);
        q = fmaf(u, u, q);   // explicit: the sum the pss consumers were validated on (fma, row order)
        uq[i] = u;
      }
    }
    if (pss != nullptr) {
      float (*red)[16] = g16_red();
      q += lane_xor(q, 16);
      if (hk == 0) red[w][tok] = q;
      __syncthreads();   // also: every wave is past the main loop (the tile is free)
      if (tid < M) {
        float u = red[0][tid];
#pragma unroll
        for (int ww = 1; ww < 8; ++ww) u += red[ww][tid];
        pss[(size_t)tid * ldpss + rb] = u;
      }
    }
    if (qo != nullptr && !qpair) {
      // the next addnorm's input for this row block's two 128-column blocks, without its per-token norm scale (the
      // consumer applies that to its outputs): bf16((y + res) * (w + 1)) through LDS (the free tile, [16][256] bf16),
      // then wave w rotates and quantises tokens w, w + 8 as the consumer's prologue would
      __hip_bfloat16* vb = reinterpret_cast<__hip_bfloat16*>(c.tile);
      if (tv) {   // the two 8-row runs as 16-byte vectors (nwo: scalar loads where it is not 16-byte aligned)
        const int rl0 = 32 * w + 8 * hk;
        const __hip_bfloat16* nr = nwo + (size_t)rb * 256 + rl0;
        __hip_bfloat16 nv[16], vo[16];
        if (((uintptr_t)nr & 15) == 0) {
          *reinterpret_cast<uint4*>(&nv[0]) = *reinterpret_cast<const uint4*>(nr);
          *reinterpret_cast<uint4*>(&nv[8]) = *reinterpret_cast<const uint4*>(nr + 16);
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) nv[i] = nr[i < 8 ? i : 8 + i];
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) vo[i] = __float2bfloat16(uq[i] * (__bfloat162float(nv[i]) + 1.f));
        *reinterpret_cast<uint4*>(vb + tok * 256 + rl0) = *reinterpret_cast<const uint4*>(&vo[0]);
        *reinterpret_cast<uint4*>(vb + tok * 256 + rl0 + 16) = *reinterpret_cast<const uint4*>(&vo[8]);
      }
      __syncthreads();
      const int np = ((int)gridDim.x - nbx) * 256;
#pragma unroll
      for (int si = 0; si < 2; ++si) {
        const int tq = w + 8 * si;
        if (tq >= M) continue;
        uint8_t* qr = qo + (size_t)tq * ldqo;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float v[4];
          bf4(vb + tq * 256 + 128 * j + 4 * lane, v);
          const int col = rb * 256 + 128 * j + 4 * lane;
          float sc;
          const uint32_t pk = rot_quant128(v, dsgo ? dsgo + col : nullptr, lane, &sc);
          *reinterpret_cast<uint32_t*>(qr + col) = pk;
          if (lane == 0) reinterpret_cast<float*>(qr + np)[2 * rb + j] = sc;
        }
      }
    }
    if (qpair) {
      // SiluAndMul consumer: gate rows [256 j, +256) are row block j, up rows row block j + qpair. The second of the
      // pair to finish (ticket after both wrote y) forms bf16(silu(gate) * up) for those 256 columns, rotates and
      // quantises it (as the consumer's MODE 2 prologue would) into qo, and resets the ticket.
      __threadfence();
      __syncthreads();
      const int jp = rb % qpair;
      unsigned* tk = cnt + gridDim.x + jp;
      if (tid == 0) *c.last = atomicAdd(tk, 1u) == 1u;
      __syncthreads();
      if (*c.last) {
        __threadfence();
        const int hn = qpair * 256;   // the consumer's K
#pragma unroll
        for (int si = 0; si < 2; ++si) {
          const int tq = w + 8 * si;
          if (tq >= M) continue;
          const uint32_t* yr = reinterpret_cast<const uint32_t*>(y + (size_t)tq * ldy);
          uint8_t* qr = qo + (size_t)tq * ldqo;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int col = jp * 256 + 128 * j + 4 * lane;
            float v[4];
            // the pair's y as 8-byte loads where the row is 8-byte aligned (plain: after the ticket's fence, as the
            // split-K reduction's reads)
            uint2 g4, u4;
            if (((uintptr_t)yr & 7) == 0) {
              g4 = *reinterpret_cast<const uint2*>(yr + col / 2);
              u4 = *reinterpret_cast<const uint2*>(yr + (hn + col) / 2);
            } else {
              g4 = make_uint2(yr[col / 2], yr[col / 2 + 1]);
              u4 = make_uint2(yr[(hn + col) / 2], yr[(hn + col) / 2 + 1]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t g2 = h ? g4.y : g4.x, u2 = h ? u4.y : u4.x;
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const float g = __uint_as_float((e ? g2 >> 16 : g2 & 0xFFFFu) << 16);
                const float u = __uint_as_float((e ? u2 >> 16 : u2 & 0xFFFFu) << 16);
                v[2 * h + e] = rbf(g / (1.f + __expf(-g)) * u);
              }
            }
            float sc;
            const uint32_t pk = rot_quant128(v, dsgo ? dsgo + col : nullptr, lane, &sc);
            *reinterpret_cast<uint32_t*>(qr + col) = pk;
            if (lane == 0) reinterpret_cast<float*>(qr + hn)[col / 128] = sc;
          }
        }
        if (tid == 0) *tk = 0u;
      }
    }
  }
};

#define RXF_K(KB, M) extern "C" __global__ __launch_bounds__(256) void rxf_##KB##_##M(const RxF<M> a) { tq_gemv_rx_body<KB>(a); }
#define G16F_K(KB, M) extern "C" __global__ __launch_bounds__(256) void g16f_##KB##_##M(const G16F<M> a) { tq_gemm16_body<KB>(a); }
#define ALL(KB) RXF_K(KB, 1) RXF_K(KB, 2) RXF_K(KB, 3) RXF_K(KB, 4) RXF_K(KB, 5) G16F_K(KB, 1) G16F_K(KB, 2) G16F_K(KB, 3) G16F_K(KB, 4) G16F_K(KB, 5)
ALL(3) ALL(4) ALL(5) ALL(6)   // layers/tq.h: TQ_KB0, TQ_NKB
