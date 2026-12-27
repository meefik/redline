// The relative-position bias of Inkling's attention: rel[m][h][d] = sum_k rs[m,h,k] * proj[k][d] for d < 1024, the bf16 matmul of a token's relative states (after their clip and
// scale, 16 per head) and the layer's profile bank, as the reference rounds it. The attention itself is the shared paged kernel (layers/kernels/attn_prefill.hip, attn_verify.hip).
#include "formats.h"

#define QH 24
#define REL 1024

struct RelArgs {
  const uint16_t *rs;     // [M][QH * 16] relative states (after their clip and scale)
  const uint16_t *proj;   // [16][REL]
  uint16_t *rel;          // [M][QH][REL] bf16, the reference's bf16 matmul
  int M;
};

// A thread makes 8 adjacent outputs (one 16-byte store, its 16 states loaded once); each output's sum keeps the order k = 0..15. One output a
// thread (2-byte stores, the states loaded again for each) wrote ~100 MB a 2,048-token chunk at ~250 GB/s.
extern "C" __global__ __launch_bounds__(256) void rel(RelArgs a) {
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i >= (long)a.M * QH * (REL / 8)) return;
  const long mh = i / (REL / 8);
  const int d0 = (int)(i % (REL / 8)) * 8;
  float x[16], s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const uint4 *r4 = reinterpret_cast<const uint4 *>(a.rs + mh * 16);
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const uint4 v = r4[h];
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; j++) x[8 * h + 2 * j] = __uint_as_float(w[j] << 16), x[8 * h + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
  }
#pragma unroll
  for (int k = 0; k < 16; k++) {
    const uint4 p = *reinterpret_cast<const uint4 *>(a.proj + k * REL + d0);
    const unsigned w[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      s[2 * j] = fmaf(x[k], __uint_as_float(w[j] << 16), s[2 * j]);
      s[2 * j + 1] = fmaf(x[k], __uint_as_float(w[j] & 0xffff0000u), s[2 * j + 1]);
    }
  }
  uint4 o;
  unsigned *ow = &o.x;
#pragma unroll
  for (int j = 0; j < 4; j++) ow[j] = (unsigned)f2bf(s[2 * j]) | (unsigned)f2bf(s[2 * j + 1]) << 16;
  *reinterpret_cast<uint4 *>(a.rel + mh * REL + d0) = o;
}

