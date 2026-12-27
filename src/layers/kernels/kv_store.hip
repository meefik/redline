// Quantises a chunk's queries to fp8 and writes its keys and values, fp8, into the paged cache (layout [block][page][KV head][K | V], D bytes each; the block of
// position p is bt[p / page]; k NULL: the queries only), for the models whose queries, keys and values come out of their own projections and clips (Inkling) instead of the fused
// kernel of qk_cache.hip. Conversion: bf16 / scale to e4m3 by the hardware, saturating at +-448; one block a token.
#include <hip/hip_runtime.h>
#include <stdint.h>

struct KVStoreArgs {
  const uint16_t *q, *k, *v;   // bf16 [M][hq D] (q may be NULL), [M][hk D], [M][hk D] (k NULL: no keys and values)
  uint8_t *q8, *kv;            // fp8 queries [M][hq D]; the cache
  const int *bt;
  const float *qs, *ks, *vs;   // per-tensor scales (first element)
  long skb, skn, skh;          // bytes: block, row of a position, KV head
  int M, pos0, page, hq, hk, d;
  const int *dpos;             // the first position on the device instead of pos0 (a recorded step); NULL: pos0
};

__device__ __forceinline__ uint8_t kvs_f8(uint16_t b, float scale) {
  const float x = fminf(fmaxf(__builtin_bit_cast(float, (unsigned)b << 16) / scale, -448.0f), 448.0f);
  return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, 0, false) & 0xff);
}

extern "C" __global__ __launch_bounds__(256) void kv_store(const KVStoreArgs a) {
  const int m = blockIdx.x, pos = (a.dpos ? *a.dpos : a.pos0) + m, tid = threadIdx.x;
  if (a.q) {
    const float qs = a.qs[0];
    for (int i = tid; i < a.hq * a.d; i += 256) a.q8[(long)m * a.hq * a.d + i] = kvs_f8(a.q[(long)m * a.hq * a.d + i], qs);
  }
  if (!a.k) return;
  const float ks = a.ks[0], vs = a.vs[0];
  const long row = (long)a.bt[pos / a.page] * a.skb + (long)(pos % a.page) * a.skn;
  for (int i = tid; i < a.hk * a.d; i += 256) {
    const int h = i / a.d, c = i % a.d;
    uint8_t *dst = a.kv + row + (long)h * a.skh + c;
    dst[0] = kvs_f8(a.k[(long)m * a.hk * a.d + i], ks);
    dst[a.d] = kvs_f8(a.v[(long)m * a.hk * a.d + i], vs);
  }
}
