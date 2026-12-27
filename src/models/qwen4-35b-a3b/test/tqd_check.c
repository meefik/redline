// op_tqd_group, op_tqd_group16 and op_tqd_post (kernels/tqd.hip): the trellis dense projections of a decode row (and the input group of 2-16 rows) with this
// model's fusions. Bit for bit against the
// unfused launches they replace: the trellis rows equal op_tq_gemv's (the same body) split into the two outputs, the 8-bit groups op_lin_multi's at one
// row (lin_small_q8's chain), and the post equals op_hc_post's update of the stream computed on the host from op_tq_gemv's y. At Qwen4's shapes (GDN qkv | z
// with b and a, attention q | k | v with the indexer, the block outputs, the trellis lm_head), 6 bits and several K-slice counts, and 3-5 bits once; then the rejected arguments.
#pragma GCC optimize("O3")
#include "lin.h"
#include "ops.h"
#include "tq_gemv_test.h"

static void *q8_weights(int N, int K, void **s) {   // random int8 codes and per-128 scales (device)
  int8_t *q = malloc((size_t)N * K);
  float *sc = malloc((size_t)N * (K / 128) * 4);
  for (size_t i = 0; i < (size_t)N * K; i++) q[i] = (int8_t)((int)(test_u64() % 255) - 127);
  for (size_t i = 0; i < (size_t)N * (K / 128); i++) sc[i] = 0.002f + 0.02f * (float)test_uniform();
  void *d = dput(q, (size_t)N * K);
  *s = dput(sc, (size_t)N * (K / 128) * 4);
  free(q); free(sc);
  return d;
}

static tqw tq_of(const lin *l) { return (tqw){l->dwords, l->dscale, l->N, l->K, l->k, NULL}; }

// qkv | z (or q | k | v: n1 = N) and the 8-bit groups of N_g rows each
static void group_case(int N, int n1, int K, int kb, const int *gn, int ng, int splits) {
  lin L = lin_new(N, K, kb, 0);
  mat x = mat_new(1, K, 0, 1.f), ref = mat_zero(1, N, 0), y = mat_zero(1, n1, 0), y2 = mat_zero(1, N - n1 + 1, 0);
  LinGroup g[2];
  mat gy[2], gr[2];
  for (int i = 0; i < ng; i++) {
    void *s;
    void *w = q8_weights(gn[i], K, &s);
    gy[i] = mat_zero(1, gn[i], 0);
    gr[i] = mat_zero(1, gn[i], 0);
    g[i] = (LinGroup){w, gy[i].d, K, gn[i], gn[i], 0, 1, s};
  }
  CHECK(rx(&L, (rx_args){.x = x.d, .y = ref.d, .splits = splits}) == 0, "op_tq_gemv");
  LinMultiArgs m = {x.d, K, 1, K, ng, {{0}}, 0};
  for (int i = 0; i < ng; i++) m.g[i] = (LinGroup){g[i].w, gr[i].d, K, gn[i], gn[i], 0, 1, g[i].s};
  CHECK(!ng || op_lin_multi(&m) == 0, "op_lin_multi");
  const tqw t = tq_of(&L);
  CHECK(op_tqd_group(x.d, &t, n1, y.d, n1 < N ? y2.d : NULL, g, ng, tq_ws(0), tq_ws(1), splits, L.ca, L.cb) == 0, "op_tqd_group N %d K %d k %d", N, K, kb);
  mat_get(&ref, 1); mat_get(&y, 1); mat_get(&y2, 1);
  CHECK(!memcmp(y.h, ref.h, (size_t)n1 * 2) && !memcmp(y2.h, ref.h + n1, (size_t)(N - n1) * 2), "trellis rows equal op_tq_gemv's (N %d, %d bits, %d slices)", N,
        kb, splits);
  for (int i = 0; i < ng; i++) {
    mat_get(&gy[i], 1); mat_get(&gr[i], 1);
    CHECK(!memcmp(gy[i].h, gr[i].h, (size_t)gn[i] * 2), "8-bit group %d (%d rows) equals op_lin_multi's", i, gn[i]);
    dev_free((void *)g[i].w); dev_free((void *)g[i].s);
  }
  lin_free(&L);
}

// the same for M = 2..16 rows: op_tqd_group16 against op_tq_gemv on each row alone at the same K-slices (a verify row must equal the decode row
// bit for bit, or drafting would change the answer) and op_lin_multi at M rows
static void group16_case(int M, int N, int n1, int K, int kb, const int *gn, int ng, int splits) {
  lin L = lin_new(N, K, kb, 0);
  mat x = mat_new(M, K, 0, 1.f), ref = mat_zero(M, N, 0), y = mat_zero(M, n1 + 8, 0), y2 = mat_zero(M, N - n1 + 8, 0);
  LinGroup g[2];
  mat gy[2], gr[2];
  for (int i = 0; i < ng; i++) {
    void *s;
    void *w = q8_weights(gn[i], K, &s);
    gy[i] = mat_zero(M, gn[i] + 8, 0);
    gr[i] = mat_zero(M, gn[i] + 8, 0);
    g[i] = (LinGroup){w, gy[i].d, K, gn[i] + 8, gn[i], 0, 1, s};
  }
  for (int r = 0; r < M; r++)
    CHECK(rx(&L, (rx_args){.x = (uint16_t *)x.d + (size_t)r * K, .y = (uint16_t *)ref.d + (size_t)r * N, .splits = splits}) == 0, "op_tq_gemv row %d", r);
  LinMultiArgs m = {x.d, K, M, K, ng, {{0}}, 0};
  for (int i = 0; i < ng; i++) m.g[i] = (LinGroup){g[i].w, gr[i].d, K, gn[i] + 8, gn[i], 0, 1, g[i].s};
  CHECK(!ng || op_lin_multi(&m) == 0, "op_lin_multi");
  const tqw t = tq_of(&L);
  CHECK(op_tqd_group16(x.d, K, M, &t, n1, y.d, n1 + 8, n1 < N ? y2.d : NULL, N - n1 + 8, g, ng, tq_ws(0), tq_ws(1), splits, 8, L.ca, L.cb) > 0,
        "op_tqd_group16 M %d N %d k %d", M, N, kb);
  mat_get(&ref, M); mat_get(&y, M); mat_get(&y2, M);
  int same = 1;
  for (int r = 0; r < M; r++)
    same &= !memcmp(y.h + (size_t)r * y.ld, ref.h + (size_t)r * N, (size_t)n1 * 2) && !memcmp(y2.h + (size_t)r * y2.ld, ref.h + (size_t)r * N + n1, (size_t)(N - n1) * 2);
  CHECK(same, "trellis rows equal op_tq_gemv's on each row (M %d, N %d, %d bits, %d slices)", M, N, kb, splits);
  for (int i = 0; i < ng; i++) {
    mat_get(&gy[i], M); mat_get(&gr[i], M);
    CHECK(mat_same(&gy[i], &gr[i], M, gn[i]), "8-bit group %d (%d rows) equals op_lin_multi's at M %d", i, gn[i], M);
    dev_free((void *)g[i].w); dev_free((void *)g[i].s);
  }
  lin_free(&L);
}

static void post_case(int N, int K, int kb, int splits) {
  lin L = lin_new(N, K, kb, 0);
  mat x = mat_new(1, K, 0, 1.f), ref = mat_zero(1, N, 0), y = mat_zero(1, N, 0), st = mat_new(4, N, 0, 1.f);
  vec inj = vec_new(4, 0.5f, 0.f);
  CHECK(rx(&L, (rx_args){.x = x.d, .y = ref.d, .splits = splits}) == 0, "op_tq_gemv");
  const tqw t = tq_of(&L);
  CHECK(op_tqd_post(x.d, &t, y.d, st.d, inj.d, tq_ws(0), tq_ws(1), splits, L.ca, L.cb) == 0, "op_tqd_post N %d K %d k %d", N, K, kb);
  uint16_t *want = malloc((size_t)4 * N * 2);
  mat_get(&ref, 1);
  for (int g = 0; g < 4; g++)
    for (int n = 0; n < N; n++) {   // hc_post's update: st + rbf(y * inj), one bf16 rounding of each
      const float p = test_round_bf16((double)(test_f32_of_bf16(ref.h[n]) * test_f32_of_bf16(inj.h[g])));
      want[(size_t)g * N + n] = test_bf16(test_f32_of_bf16(st.h[(size_t)g * N + n]) + p);
    }
  mat_get(&y, 1); mat_get(&st, 4);
  CHECK(!memcmp(y.h, ref.h, (size_t)N * 2), "y equals op_tq_gemv's (N %d, %d bits, %d slices)", N, kb, splits);
  CHECK(!memcmp(st.h, want, (size_t)4 * N * 2), "the stream equals the post of op_tq_gemv's y (N %d, %d bits, %d slices)", N, kb, splits);
  free(want);
  lin_free(&L);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(41);
  const int ba[] = {32, 32}, iqk[] = {640};
  group_case(12288, 8192, 2048, 6, ba, 2, 1);
  group_case(9216, 9216, 2048, 6, iqk, 1, 4);
  post_case(2048, 4096, 6, 10);
  for (int M = 2; M <= 16; M += M < 5 ? 3 : 11) {
    group16_case(M, 12288, 8192, 2048, 6, ba, 2, 1);
    group16_case(M, 9216, 9216, 2048, 6, iqk, 1, 2);
  }
  group16_case(4, 12288, 8192, 2048, 6, ba, 2, 3);
  group16_case(7, 2048, 2048, 4096, 6, ba, 0, 5);   // a block output of 2-16 rows: no 8-bit groups
  for (int M = 2; M <= 16; M += 14) {   // the engine's K-slices (run.c's tq_splits)
    group16_case(M, 9216, 9216, 2048, 6, iqk, 1, 4);
    group16_case(M, 2048, 2048, 4096, 6, ba, 0, 8);
  }
  group_case(12288, 8192, 2048, 6, ba, 2, 3);   // the extra workgroups of the slices past the first do nothing
  group_case(512, 256, 2048, 6, ba, 0, 2);      // no 8-bit groups
  post_case(2048, 4096, 6, 1);
  post_case(2048, 2048, 6, 4);
  group_case(248320, 248320, 2048, 6, ba, 0, 1);   // lm_head in the trellis: decode, and the verify rows
  group16_case(2, 248320, 248320, 2048, 6, ba, 0, 1);
  group16_case(16, 248320, 248320, 2048, 6, ba, 0, 1);
  for (int kb = 3; kb <= 5; kb++) {   // the other widths a matrix may have (the shared body's 3-5 bits): one case of each op, with the slices of the 6-bit ones
    group_case(12288, 8192, 2048, kb, ba, 2, 3);
    group_case(9216, 9216, 2048, kb, iqk, 1, 4);
    post_case(2048, 4096, kb, 10);
    group16_case(5, 12288, 8192, 2048, kb, ba, 2, 3);
    group16_case(16, 2048, 2048, 4096, kb, ba, 0, 8);
  }
  // rejected: x not 8-byte aligned, a bf16 group, y2 missing with rows past n1
  lin L = lin_new(512, 2048, 6, 0);
  const tqw t = tq_of(&L);
  mat x = mat_new(1, 2048 + 8, 0, 1.f), y = mat_zero(1, 512, 0);
  LinGroup bf = {y.d, y.d, 2048, 16, 16, 0, 1, NULL};
  CHECK(op_tqd_group((const uint16_t *)x.d + 1, &t, 512, y.d, NULL, NULL, 0, tq_ws(0), tq_ws(1), 1, L.ca, L.cb) < 0, "unaligned x rejected");
  CHECK(op_tqd_group(x.d, &t, 512, y.d, NULL, &bf, 1, tq_ws(0), tq_ws(1), 1, L.ca, L.cb) < 0, "a bf16 group rejected");
  CHECK(op_tqd_group(x.d, &t, 256, y.d, NULL, NULL, 0, tq_ws(0), tq_ws(1), 1, L.ca, L.cb) < 0, "rows past n1 without y2 rejected");
  lin_free(&L);
  return test_end();
}
