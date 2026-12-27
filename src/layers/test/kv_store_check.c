// op_kv_store (kernels/kv_store.hip): the fp8 queries and the paged keys and values equal the e4m3 conversion of x / scale (the scales are powers of two, so the quotient is
// exact), with every bit pattern of bf16 through the path (saturating at +-448), on pages of 64 and 960 with a random block table, chunks that cross pages and start at
// a position that is not a page's first, q NULL (keys and values only); bytes the op must not touch keep their fill. Rejections are return codes.
#include "attn.h"
#include "dev_test.h"

#define HQ 6
#define HK 2
#define D 128

static void run(int PG, int M, int pos0, int withq, double qs, double ks, double vs) {
  const int npg = (pos0 + M + PG - 1) / PG, nblk = npg + 3;
  const size_t cache = (size_t)nblk * PG * HK * 2 * D;
  test_seed((uint64_t)(PG * 131 + M * 7 + pos0));
  uint16_t *q = malloc((size_t)M * HQ * D * 2), *k = malloc((size_t)M * HK * D * 2), *v = malloc((size_t)M * HK * D * 2);
  for (size_t i = 0; i < (size_t)M * HQ * D; i++) q[i] = test_bf16((float)(test_normal() * (i % 97 ? 20 : 2000)));   // some past the e4m3 range
  for (size_t i = 0; i < (size_t)M * HK * D; i++) {
    k[i] = (uint16_t)test_u64();   // every finite bf16 pattern (huge ones saturate); a NaN has no defined byte, so it is re-drawn below
    v[i] = test_bf16((float)(test_normal() * 8));
    if ((k[i] & 0x7f80) == 0x7f80) k[i] = test_bf16(1.0f);
  }
  int *bt = malloc((size_t)npg * 4);
  for (int i = 0; i < npg; i++) bt[i] = nblk - 1 - i;   // blocks in the reverse order
  uint8_t *kv = malloc(cache), *q8 = malloc((size_t)M * HQ * D);
  memset(kv, 0xAB, cache);
  memset(q8, 0xAB, (size_t)M * HQ * D);
  const float sc[3] = {(float)qs, (float)ks, (float)vs};
  uint8_t *dkv = dput(kv, cache), *dq8 = dput(q8, (size_t)M * HQ * D);
  const KVStoreArgs a = {.q = withq ? dput(q, (size_t)M * HQ * D * 2) : NULL, .k = dput(k, (size_t)M * HK * D * 2), .v = dput(v, (size_t)M * HK * D * 2), .q8 = dq8, .kv = dkv,
                         .bt = dput(bt, (size_t)npg * 4), .qs = dput(sc, 4), .ks = dput(sc + 1, 4), .vs = dput(sc + 2, 4), .skb = (long)PG * HK * 2 * D, .skn = HK * 2 * D,
                         .skh = 2 * D, .M = M, .pos0 = pos0, .page = PG, .hq = HQ, .hk = HK, .d = D};
  const int rc = op_kv_store(&a);
  dev_sync();
  CHECK(rc == 0, "page %d, %d rows from %d: op returned %d", PG, M, pos0, rc);
  if (rc) return;
  dget(kv, dkv, cache);
  dget(q8, dq8, (size_t)M * HQ * D);
  size_t bad = 0, touched = 0;
  uint8_t *want = malloc(cache);
  memset(want, 0xAB, cache);
  for (int m = 0; m < M; m++) {
    const int p = pos0 + m;
    for (int h = 0; h < HK; h++)
      for (int c = 0; c < D; c++) {
        const size_t o = ((size_t)bt[p / PG] * PG + p % PG) * HK * 2 * D + (size_t)h * 2 * D + c;
        want[o] = fp8_enc(bfd(k[((size_t)m * HK + h) * D + c]) / ks);
        want[o + D] = fp8_enc(bfd(v[((size_t)m * HK + h) * D + c]) / vs);
      }
  }
  for (size_t i = 0; i < cache; i++) { bad += kv[i] != want[i]; touched += want[i] != 0xAB; }
  CHECK(bad == 0, "page %d, %d rows from %d: %zu of %zu cache bytes differ", PG, M, pos0, bad, touched);
  size_t badq = 0;
  for (size_t i = 0; i < (size_t)M * HQ * D; i++) badq += withq ? q8[i] != fp8_enc(bfd(q[i]) / qs) : q8[i] != 0xAB;
  CHECK(badq == 0, "page %d, %d rows from %d: %zu fp8 query bytes differ", PG, M, pos0, badq);
  free(q); free(k); free(v); free(bt); free(kv); free(q8); free(want);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  run(64, 200, 0, 1, 1, 1, 1);
  run(64, 130, 37, 1, 0.5, 2, 1);
  run(960, 1, 959, 1, 2, 0.5, 0.25);
  run(960, 300, 1000, 0, 1, 1, 1);
  run(960, 8, 1915, 1, 1, 1, 2);
  KVStoreArgs bad = {.M = 1, .d = 128, .page = 64, .hk = 2};
  bad.q = (const uint16_t *)&bad;
  CHECK(op_kv_store(&bad) == -1, "q without its output and scale: rejected");
  bad.q = NULL;
  CHECK(op_kv_store(&bad) == -1, "nothing to store: rejected");
  bad.k = (const uint16_t *)&bad;
  CHECK(op_kv_store(&bad) == -1, "k without v, the cache, the table and the scales: rejected");
  bad.page = 0;
  CHECK(op_kv_store(&bad) == -1, "page 0: rejected");
  return test_end();
}
