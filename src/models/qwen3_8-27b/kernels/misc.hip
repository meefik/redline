// The greedy advance.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "sample_row.h"

// fp32 -> bf16, round to nearest even (finite inputs)
__device__ __forceinline__ uint16_t m_bf16(float x) {
  unsigned u = __builtin_bit_cast(unsigned, x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float m_f32(uint16_t b) { return __builtin_bit_cast(float, (unsigned)b << 16); }

// The next token, on the device: the pick of the stacked-order logits row y [V] (bf16; ids maps a column to its token id; token ids >= nvocab are padding and
// never chosen; the lowest token id wins ties: sample_row.h greedy_row), then the step state s = [token lo, token hi, pos, seqused, cu0, cu1, RoPE row] becomes the input of
// the next step: token = the pick, pos + 1, seqused + 1, row + 1. With sp->temp > 0 the token is sampled instead (sample_row.h sample_row_split) for position pos + 1.
extern "C" __global__ __launch_bounds__(1024) void argmax_advance(const uint16_t* y, const int* ids, int V, int nvocab, int* s, const SampParams* sp) {
  int tok = 0;
  if (!(sp->temp > 0.f ? sample_row_split(y, ids, V, nvocab, sp, (long)s[2] + 1, 0, &tok) : greedy_row(y, ids, V, nvocab, 0, &tok))) return;
  if (threadIdx.x == 0) {
    s[0] = tok;
    s[1] = 0;
    s[2] += 1;
    s[3] += 1;
    s[6] += 1;
  }
}
