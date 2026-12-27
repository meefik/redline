// GDN conv-state update: the new
// conv state of each sequence = its last three conv inputs (older ones from the old state when the sequence is short),
// written in place. Same arithmetic as the Triton kernel: input and old-state values are each loaded as fp32 (masked
// ones as 0), added, and rounded once to bf16 (so the add of the zero partner is kept: -0 becomes +0).
#include <hip/hip_runtime.h>
#include <stdint.h>

struct CSArgs {
  const uint16_t* x; long sx;                      // (L, dim) bf16 conv inputs, row stride, unit channel stride
  uint16_t* cs; long cs_seq, cs_dim, cs_tok;       // conv states (lines, dim, 3) bf16 views, element strides
  const int* ci; const uint8_t* hi; const int* cu; // cache indices, has_initial_state (bool), cu_seqlens (nseq + 1)
  long dim, ci_st, hi_st, cu_st;                   // element strides of the per-sequence tensors (they may be column views)
  int nseq, null_id, pad_id;
};

__device__ __forceinline__ float cs_ldf(const uint16_t* p, long i) { return __builtin_bit_cast(float, (unsigned)p[i] << 16); }
__device__ __forceinline__ void cs_stf(uint16_t* p, long i, float v) {
  unsigned u = __builtin_bit_cast(unsigned, v);
  uint16_t r;
  if ((u & 0x7fffffffu) > 0x7f800000u) r = 0x7fff;   // Triton's fp32 -> bf16 NaN
  else { u += 0x7fffu + ((u >> 16) & 1u); r = (uint16_t)(u >> 16); }
  p[i] = r;
}

extern "C" __global__ __launch_bounds__(256) void conv_state(const CSArgs a) {
  const int s = blockIdx.x;
  // the per-sequence scalars are loaded together, before the null / pad test
  const long cidx = a.ci[s * a.ci_st];
  const long t0 = a.cu[s * a.cu_st];
  const long n = a.cu[(s + 1) * a.cu_st] - t0;
  const bool hinit = a.hi[s * a.hi_st] != 0;
  if (cidx == a.null_id || cidx == a.pad_id) return;
  // two channels per thread (512 per block); every load is issued before any store
  float v[2][3];
  long base[2];
  bool live[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const long ch = (long)blockIdx.y * 512 + threadIdx.x + 256 * j;
    live[j] = ch < a.dim;
    base[j] = cidx * a.cs_seq + ch * a.cs_dim;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      const long idx = n - 3 + p;
      float xv = 0.f, sv = 0.f;
      if (live[j]) {
        if (idx >= 0) xv = cs_ldf(a.x, (t0 + idx) * a.sx + ch);
        else if (hinit) sv = cs_ldf(a.cs, base[j] + (p + n) * a.cs_tok);
      }
      v[j][p] = xv + sv;
    }
  }
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int p = 0; p < 3; ++p)
      if (live[j]) cs_stf(a.cs, base[j] + p * a.cs_tok, v[j][p]);
}
