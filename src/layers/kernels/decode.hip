// Decode-step kernels (one token) for the GDN layers: the conv update and the packed recurrence, as the model's definition
// computes them (the causal conv1d update and the fused recurrent gated delta rule, packed decode).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "gdn_row.h"

// Causal conv update for one token: state [dim][3], x [dim], w [dim][4] (conv_row's arithmetic).
struct CUArgs {
  const uint16_t* x; const uint16_t* w; uint16_t* state; uint16_t* out; int dim;
};
extern "C" __global__ __launch_bounds__(256) void conv_update(const CUArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= a.dim) return;
  a.out[c] = conv_row(a.x[c], a.w + (long)c * 4, a.state + (long)c * 3);
}

// Packed gated delta rule for one token: gdn_row.h's GDN_DECODE_BODY (Qwen4's gdn_decode adds its output norm to the same body).
extern "C" __global__ __launch_bounds__(128) void gdn_decode(const GDArgs a) { GDN_DECODE_BODY(GDN_HV, GDN_RATIO) }
