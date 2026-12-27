// Trellis-coded embedding lookup. The launcher is op_tq_embed in
// layers/tq.c; the HIP port of a Triton kernel. For each requested token id: decode the row's 16-bit trellis windows (one per
// hidden column, 256-row tail-biting runs) to the "mad" value, scale by the (row, 128-column) group scale, and rotate
// each 128-block back with the symmetric orthonormal Hadamard H128 (fp32, accumulated in k order with fused
// multiply-adds from zero, the order Triton's FMA dot uses; the result rounds once to bf16).
//
// Block = 16 tokens x one 128-column block, 128 threads; thread c decodes column c of every token into LDS, then
// computes output column c of all 16 tokens against H128's column c.
// tq_embed: int64 ids, an id out of range traps (torch's embedding), rows H apart. tq_embed_hc: int32 ids, an id out of range gives a zero row
// (the host validates the tokenizer's ids; a kernel cannot report an error), the row written hc times side by side (Qwen4's hyper-connection
// streams), rows ldo apart.
#include <hip/hip_runtime.h>
#include <stdint.h>

#pragma clang fp contract(off)

struct TEArgs {
  const long* ids; const int* words; const uint16_t* gs; const float* h; uint16_t* out;   // ids int64 (T)
  long V;   // vocabulary rows (words rows * 256)
  int T, H, NW, k, L;
  unsigned ca, cb;
};

__device__ __forceinline__ uint16_t te_bf16(float x) {   // nearest even; NaN is bf16 0x7fff (Triton's conversion)
  unsigned u = __builtin_bit_cast(unsigned, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

struct TEHArgs { TEArgs t; long ldo; int hc; };

template <class Id, bool TRAP>
__device__ __forceinline__ void tq_embed_body(const TEArgs& a, const Id* ids, long ldo, int hc) {
  __shared__ float sv[16][128];
  const int c = threadIdx.x, g = blockIdx.y, t0 = blockIdx.x * 16;
  const int NB = a.NW * 32;
  const long col = (long)g * 128 + c;
#pragma unroll 4
  for (int i = 0; i < 16; ++i) {
    float vf = 0.f;
    if (t0 + i < a.T) {
      const long tok = ids[t0 + i];
      if (tok < 0 || tok >= a.V) {
        if (TRAP) __builtin_trap();   // as torch's embedding: a device-side assert
        sv[i][c] = 0.f;
        continue;
      }
      const long rb = tok / 256;
      const int t = (int)(tok % 256);
      const int p = (t * a.k + a.k - a.L + NB) % NB;
      const int wi = p >> 5;
      const int* base = a.words + (rb * a.H + col) * a.NW;
      const unsigned long long v64 = ((unsigned long long)(unsigned)base[wi] << 32) | (unsigned)base[(wi + 1) % a.NW];
      const unsigned st = (unsigned)((v64 >> (64 - (p & 31) - a.L)) & ((1ull << a.L) - 1));
      const unsigned x = (st * a.ca + a.cb) & 0x3F3F3F3Fu;
      const int v = (int)((x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)) - 126;
      const float s = __builtin_bit_cast(float, (unsigned)a.gs[tok * (a.H / 128) + g] << 16);
      vf = (float)v * s;
    }
    sv[i][c] = vf;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int k = 0; k < 128; ++k) {
    const float hk = a.h[k * 128 + c];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = __builtin_fmaf(sv[i][k], hk, acc[i]);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (t0 + i < a.T)
      for (int h = 0; h < hc; ++h) a.out[(long)(t0 + i) * ldo + (long)h * a.H + col] = te_bf16(acc[i]);
}

extern "C" __global__ __launch_bounds__(128) void tq_embed(const TEArgs a) { tq_embed_body<long, true>(a, a.ids, a.H, 1); }
extern "C" __global__ __launch_bounds__(128) void tq_embed_hc(const TEHArgs a) {
  tq_embed_body<int, false>(a.t, reinterpret_cast<const int*>(a.t.ids), a.ldo, a.hc);
}
