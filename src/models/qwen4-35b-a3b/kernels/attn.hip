// Qwen4-35B-A3B's attention output gate (Qwen4ExpTextAttention: attn_output * torch.sigmoid(gate), both bf16 tensors): y = x * sigmoid(gate), the sigmoid
// rounded to bf16 as the module's tensor is, then the product. The kernels around it (QK norm, partial RoPE, the fp8 KV cache, the paged attention) are the
// shared ones of layers/kernels.
#include "gated.h"

struct SgateArgs {
  const uint16_t *x, *gate;   // [M][n]
  uint16_t *y;                // [M][n] (may be x)
  long n;                     // elements
};

extern "C" __global__ __launch_bounds__(256) void sgate(SgateArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= a.n) return;
  a.y[i] = f2bf(gate_sigmoid(bf2f(a.x[i]), bf2f(a.gate[i])));
}
