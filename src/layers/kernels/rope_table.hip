#include <hip/hip_runtime.h>
#include <stdint.h>

// fp32 -> bf16, round to nearest even (finite inputs)
__device__ __forceinline__ uint16_t m_bf16(float x) {
  unsigned u = __builtin_bit_cast(unsigned, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

// cos / sin cache [P, dim] bf16: the rotary embedding's cos / sin cache for rotary_dim `dim` and base `base` in fp32 on the GPU (inv_freq = 1 / base^(2i / dim),
// freqs = pos * inv_freq, cos | sin, then bf16): row = [cos (dim / 2) | sin (dim / 2)].
struct RopeArgs { uint16_t* cs; long P; int dim; float base; };
extern "C" __global__ __launch_bounds__(256) void rope_table(RopeArgs a) {
  const int h = a.dim / 2;
  const long idx = (long)blockIdx.x * 256 + threadIdx.x;
  if (idx >= a.P * h) return;
  const long pos = idx / h;
  const int i = (int)(idx % h);
  const float e = (float)(2 * i) / (float)a.dim;
  const float inv = 1.0f / powf(a.base, e);
  const float f = (float)pos * inv;
  a.cs[pos * a.dim + i] = m_bf16(cosf(f));
  a.cs[pos * a.dim + h + i] = m_bf16(sinf(f));
}
