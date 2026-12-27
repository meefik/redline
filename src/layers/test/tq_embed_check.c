// op_tq_embed (kernels/tq_embed.hip) against its definition in double: row `tok` = bf16([code value of the tok-th row's stream state per column] * group
// scale (bf16, one per 128 columns) @ M), M the 128 x 128 matrix the kernel is given (the Hadamard or a random one). The values are small integers, so only the
// kernel's fp32 dot rounds: every element lies within half a bf16 ulp of the exact result plus 2e-6 of the sum of its terms' magnitudes, and all but a handful
// are the correctly rounded one (cancellations to ~0 excepted, where fp32 noise decides). Cases: bits 2..5, hidden sizes 128..5120, token counts around the
// 16-token tiles, edge ids, 1MAD constants of any size, random matrices, bad arguments; with the model's embedding, the same on real weights.
// The host reference checks a spread of the rows of each call (the edge ids and every few-dozenth). op_tq_embed_hc (int32 ids, hc copies a row, ids out of
// range give zeros) must give op_tq_embed's rows bit for bit in every copy, zeros for the ids out of range, and leave the padding between rows alone.
#include "red.h"
#include "tq_test.h"

static float *hadamard(void) {
  float *h = malloc(128 * 128 * 4);
  for (int i = 0; i < 128; i++)
    for (int j = 0; j < 128; j++) h[i * 128 + j] = (float)((__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) / sqrt(128.0));
  return h;
}

// compares rows of `got` [T, H] (bf16) at the sampled positions; words / gs are the host's copies of the tables
static void compare(const char *what, const uint16_t *got, const int64_t *ids, int T, const int32_t *words, const uint16_t *gs, long H, int k, unsigned ca, unsigned cb,
                    const float *h) {
  const int L = 16;
  double *vs = malloc((size_t)H * 8);
  long worst_i = -1, bad_bound = 0, nexact = 0, nrows = 0;
  double worst = 0;
  for (int i = 0; i < T; i++) {
    if (!(i < 20 || i >= T - 20 || i % 53 == 0)) continue;
    nrows++;
    const long tok = ids[i];
    for (long c = 0; c < H; c++)
      vs[c] = tq_value(tq_state(words, H, k, L, (int)(tok / 256), (int)(tok % 256), c), ca, cb) * bfd(gs[tok * (H / 128) + c / 128]);
    for (long b = 0; b < H; b += 128)
      for (int j = 0; j < 128; j++) {
        double r = 0, absum = 0;
        for (int q = 0; q < 128; q++) { r += vs[b + q] * h[q * 128 + j]; absum += fabs(vs[b + q] * h[q * 128 + j]); }
        int e;
        frexp(r, &e);
        const double ulp = ldexp(1.0, e - 8), g = bfd(got[(size_t)i * H + b + j]);
        const double err = fabs(g - r), bound = 0.5 * ulp * (1 + 1e-6) + 2e-6 * absum + 1e-30;
        if (!(err <= bound)) { bad_bound++; if (worst_i < 0) worst_i = (long)i * H + b + j; }
        if (fabs(r) > 1e-3 * absum && got[(size_t)i * H + b + j] != test_bf16((float)r)) nexact++;
        worst = test_max(worst, err / ulp);
      }
  }
  CHECK(bad_bound == 0, "%s: %ld elements beyond half an ulp + fp32 noise (first at [%ld], worst %.3g ulp)", what, bad_bound, worst_i, worst);
  CHECK(nexact <= 3 + (long)(2e-3 * (double)nrows * (double)H), "%s: %ld elements differ from the correctly rounded value", what, nexact);
  free(vs);
}

// op_tq_embed_hc on the same ids, two out of range appended, 3 copies a row 8 columns apart from the next: each copy is `want` [T, H]
static void check_hc(const char *what, const uint16_t *want, const int32_t *dw, const uint16_t *dg, const float *dh, const int64_t *ids, long V, long H, int T,
                     int k, unsigned ca, unsigned cb) {
  const int hc = 3, R = T + 2;
  const long ldo = hc * H + 8;
  int32_t *id32 = malloc((size_t)R * 4);
  for (int i = 0; i < T; i++) id32[i] = (int32_t)ids[i];
  id32[T] = -1;
  id32[T + 1] = (int32_t)V;
  uint16_t *fill = malloc((size_t)R * ldo * 2);
  for (size_t i = 0; i < (size_t)R * ldo; i++) fill[i] = 0x7fc1;
  int32_t *di = dput(id32, (size_t)R * 4);
  uint16_t *out = dput(fill, (size_t)R * ldo * 2);
  const int rc = op_tq_embed_hc(di, dw, dg, dh, out, ldo, hc, V, R, (int)H, 8 * k, k, 16, ca, cb);
  if (CHECK(rc == 0, "%s hc: op returned %d", what, rc)) {
    uint16_t *got = dget(malloc((size_t)R * ldo * 2), out, (size_t)R * ldo * 2);
    long bad = 0;
    for (int i = 0; i < R; i++)
      for (long c = 0; c < ldo; c++) {
        const uint16_t g = got[(size_t)i * ldo + c];
        const uint16_t w = c >= hc * H ? 0x7fc1 : i >= T ? 0 : want[(size_t)i * H + c % H];
        bad += g != w;
      }
    CHECK(bad == 0, "%s hc: %ld elements differ from op_tq_embed's rows, zeros or the padding", what, bad);
    free(got);
  }
  free(id32); free(fill);
}

static int run(const char *what, const int32_t *words, const uint16_t *gs, long V, long H, int k, unsigned ca, unsigned cb, const float *h, const int64_t *ids, int T) {
  int32_t *dw = dput(words, (size_t)(V / 256) * H * 8 * k * 4);
  uint16_t *dg = dput(gs, (size_t)V * (H / 128) * 2);
  float *dh = dput(h, 128 * 128 * 4);
  int64_t *di = dput(ids, (size_t)T * 8);
  uint16_t *out = dput(NULL, (size_t)(T ? T : 1) * H * 2);
  const int rc = op_tq_embed(di, dw, dg, dh, out, V, T, (int)H, 8 * k, k, 16, ca, cb);
  if (!CHECK(rc == 0, "%s: op returned %d", what, rc)) return 0;
  if (T) {
    uint16_t *got = dget(malloc((size_t)T * H * 2), out, (size_t)T * H * 2);
    compare(what, got, ids, T, words, gs, H, k, ca, cb, h);
    check_hc(what, got, dw, dg, dh, ids, V, H, T, k, ca, cb);
    free(got);
  }
  return 1;
}

static void check(long V, long H, int k, int T, unsigned ca, unsigned cb, int random_matrix) {
  int32_t *words = tq_rand_words((size_t)(V / 256) * H * 8 * k);
  uint16_t *gs = malloc((size_t)V * (H / 128) * 2);
  for (size_t i = 0; i < (size_t)V * (H / 128); i++) gs[i] = test_bf16((float)((test_uniform() - 0.4) * 0.05));   // both signs
  float *h = hadamard();
  if (random_matrix)
    for (int i = 0; i < 128 * 128; i++) h[i] = 0.1f * test_normal();
  int64_t *ids = malloc((size_t)(T ? T : 1) * 8);
  for (int i = 0; i < T; i++) ids[i] = (int64_t)(test_u64() % (uint64_t)V);
  const int64_t edge[7] = {0, 1, 255, 256, V - 1, V - 256, 17};   // first / last row of a 256-row run, first / last id
  for (int i = 0; i < 7 && i < T; i++) ids[i] = edge[i];
  char what[160];
  snprintf(what, sizeof what, "V %ld H %ld k %d T %d ca %u cb %u%s", V, H, k, T, ca, cb, random_matrix ? " random matrix" : "");
  run(what, words, gs, V, H, k, ca, cb, h, ids, T);
  free(words); free(gs); free(h); free(ids);
}

static int check_real_weights(void) {
  red r;
  if (!test_model_dir(&r)) return 0;
  const red_ent *ew = red_find(&r, "embed_tokens.tq_words"), *eg = red_find(&r, "embed_tokens.tq_gscale");
  if (!ew || !eg || (ew->flags & 0xff) != 3) return 0;
  const long V = (long)ew->shape[0] * 256, H = (long)ew->shape[1];
  const int k = (int)ew->shape[2] / 8;
  float *h = hadamard();
  const int64_t edges[] = {0, 1, 255, 256, 257, V - 1, V - 256, V - 257, 248044, 248045, 248046, 248068, 248069, 248076};
  int64_t ids[300];
  int n = 0;
  for (int i = 0; i < 14; i++) ids[n++] = edges[i];
  for (int i = 0; i < 280; i++) ids[n++] = (int64_t)(test_u64() % (uint64_t)V);
  int32_t *dw = dput(red_data(&r, ew), ew->nbytes);
  uint16_t *dg = dput(red_data(&r, eg), eg->nbytes);
  float *dh = dput(h, 128 * 128 * 4);
  int64_t *di = dput(ids, sizeof ids);
  uint16_t *out = dput(NULL, (size_t)n * H * 2);
  const int counts[] = {n, 1, 17};
  for (int c = 0; c < 3; c++) {
    const int rc = op_tq_embed(di, dw, dg, dh, out, V, counts[c], (int)H, 8 * k, k, 16, r.mad[0], r.mad[1]);
    char what[64];
    snprintf(what, sizeof what, "real embedding, %d ids", counts[c]);
    if (!CHECK(rc == 0, "%s: op returned %d", what, rc)) continue;
    uint16_t *got = dget(malloc((size_t)counts[c] * H * 2), out, (size_t)counts[c] * H * 2);
    compare(what, got, ids, counts[c], red_data(&r, ew), red_data(&r, eg), H, k, r.mad[0], r.mad[1], h);
    free(got);
  }
  return 1;
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(5);
  for (int k = 2; k <= 5; k++) {
    const long Hs[] = {128, 256, 640, 5120};
    const int Ts[] = {0, 1, 15, 16, 17, 100, 1000};
    for (int hi = 0; hi < 4; hi++)
      for (int ti = 0; ti < 7; ti++) {
        if (Hs[hi] == 5120 && (Ts[ti] == 15 || Ts[ti] == 16 || Ts[ti] == 100)) continue;   // the host reference of the widest rows is the slow part
        check(2048, Hs[hi], k, Ts[ti], TQ_CA, TQ_CB, 0);
      }
  }
  check(4096, 5120, 3, 4096, TQ_CA, TQ_CB, 0);
  check(4096, 5120, 3, 4097, TQ_CA, TQ_CB, 0);
  const unsigned mad[][2] = {{2147483647u, 2147483646u}, {1999999999u, 4}, {2, 0}, {0, 2147483647u}, {34038481u, 76625530u}, {2147483653u, 4294967295u}, {4294967295u, 2147483648u}};
  for (int i = 0; i < 7; i++) check(2048, 640, 3, 500, mad[i][0], mad[i][1], 0);
  for (int H = 128; H <= 5120; H *= 5) check(2048, H, 3, 1000, TQ_CA, TQ_CB, 1);   // a random matrix in the Hadamard's place: the dot, not just its structure
  check(8192, 5120, 3, 1500, TQ_CA, TQ_CB, 1);

  int32_t *w = dput(NULL, 8 * 128 * 24 * 4);
  uint16_t *gs = dput(NULL, 2048 * 2);
  float *h = dput(NULL, 128 * 128 * 4);
  int64_t *ids = dput(NULL, 8);
  uint16_t *out = dput(NULL, 128 * 2);
  CHECK(op_tq_embed(ids, w, gs, h, out, 2048, 1, 100, 24, 3, 16, TQ_CA, TQ_CB) < 0, "H not a multiple of 128 rejected");
  CHECK(op_tq_embed(ids, w, gs, h, out, 2048, 1, 128, 12, 3, 16, TQ_CA, TQ_CB) < 0, "NW not a multiple of 8 rejected");
  CHECK(op_tq_embed(ids, w, gs, h, out, 2048, 1, 128, 24, 0, 16, TQ_CA, TQ_CB) < 0, "0 bits rejected");
  CHECK(op_tq_embed_hc((const int32_t *)ids, w, gs, h, out, 128, 0, 2048, 1, 128, 24, 3, 16, TQ_CA, TQ_CB) < 0, "hc 0 rejected");
  CHECK(op_tq_embed_hc((const int32_t *)ids, w, gs, h, out, 255, 2, 2048, 1, 128, 24, 3, 16, TQ_CA, TQ_CB) < 0, "rows closer than hc H rejected");
  if (!check_real_weights()) printf("  note: the real-embedding part needs the model under $MODELS_DIR\n");
  return test_end();
}
