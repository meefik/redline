// op_tq_dequant (kernels/tq_dequant.hip): trellis words -> int8 weights in fragment order, byte for byte against the format's definition (tq_test.h): bits
// 1..5, L 8..32, code constants of any size (also at or above 2^31), extreme word patterns, bad arguments rejected, an empty problem a no-op, and no byte
// written around the output.
#include "tq_test.h"

#define GUARD 256

// the weights in fragment order
static int8_t *reference(const int32_t *words, int nb, long K, int k, int L, unsigned ca, unsigned cb) {
  int8_t *w = malloc((size_t)nb * 256 * K);
  for (int rb = 0; rb < nb; rb++)
    for (int t = 0; t < 256; t++)
      for (long c = 0; c < K; c++) w[tq_frag_index(K, (long)rb * 256 + t, c)] = (int8_t)tq_value(tq_state(words, K, k, L, rb, t, c), ca, cb);
  return w;
}

// runs the op into a guarded buffer; returns the result bytes (nb * 256 * K) through *out and whether the guards survived
static int run(const int32_t *words, int nb, long K, int k, int L, unsigned ca, unsigned cb, int8_t **out) {
  const size_t n = (size_t)nb * 256 * K;
  uint8_t *host = malloc(n + 2 * GUARD);
  memset(host, 0x55, n + 2 * GUARD);
  uint8_t *d = dput(host, n + 2 * GUARD);
  int32_t *dw = dput(words, (size_t)nb * K * 8 * k * 4);
  const int rc = op_tq_dequant(dw, (int8_t *)d + GUARD, K, ca, cb, nb, k, L);
  dget(host, d, n + 2 * GUARD);
  int guards = 1;
  for (int i = 0; i < GUARD; i++) guards &= host[i] == 0x55 && host[GUARD + n + i] == 0x55;
  *out = malloc(n);
  memcpy(*out, host + GUARD, n);
  free(host);
  return rc == 0 ? guards : -1;
}

static void check_case(int nb, long K, int k, int L, unsigned ca, unsigned cb, int fill_mode, int32_t fill) {
  const size_t nw = (size_t)nb * K * 8 * k;
  int32_t *words = fill_mode ? malloc(nw * 4) : tq_rand_words(nw);
  if (fill_mode) for (size_t i = 0; i < nw; i++) words[i] = fill;
  int8_t *want = reference(words, nb, K, k, L, ca, cb), *got;
  const int ok = run(words, nb, K, k, L, ca, cb, &got);
  CHECK(ok == 1, "nb %d K %ld k %d L %d ca %u cb %u fill %d: op failed (%d) or wrote around the output", nb, K, k, L, ca, cb, fill_mode, ok);
  const size_t n = (size_t)nb * 256 * K;
  size_t i = 0;
  while (i < n && got[i] == want[i]) i++;
  CHECK(i == n, "nb %d K %ld k %d L %d ca %u cb %u fill %d: first wrong byte %zu (got %d, want %d)", nb, K, k, L, ca, cb, fill_mode, i,
        i < n ? got[i] : 0, i < n ? want[i] : 0);
  free(got);
  free(want);
  free(words);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(11);
  const long Ks[] = {128, 256, 1024, 5120, 17408};
  for (int ki = 0; ki < 5; ki++)
    for (int k = 1; k <= 5; k++) {
      if (Ks[ki] == 17408 && k != 3) continue;   // the largest K once, to bound the host reference
      check_case(Ks[ki] > 1024 ? 2 : 5, Ks[ki], k, 16, TQ_CA, TQ_CB, 0, 0);
    }
  const int Ls[] = {8, 12, 15, 20, 32};
  for (int li = 0; li < 5; li++) check_case(3, 384, 3, Ls[li], TQ_CA, TQ_CB, 0, 0);
  const unsigned cas[][2] = {{2147483653u, 4294967295u}, {3, 0}, {0, 7}, {6222501u, 3191790602u}, {4294967295u, 2147483648u}};
  for (int i = 0; i < 5; i++) check_case(2, 640, 3, 16, cas[i][0], cas[i][1], 0, 0);
  const int32_t fills[] = {0, -1, 0x55555555, -0x55555556};   // the byte sums' extremes
  for (int i = 0; i < 4; i++) check_case(2, 256, 3, 16, TQ_CA, TQ_CB, 1, fills[i]);

  // bad arguments are rejected, an empty problem is a no-op
  int32_t *w = dput(NULL, 2 * 256 * 24 * 4);
  int8_t *o = dput(NULL, 2 * 256 * 256);
  CHECK(op_tq_dequant(w, o, 256, TQ_CA, TQ_CB, 2, 3, 0) < 0, "L = 0 rejected");
  CHECK(op_tq_dequant(w, o, 256, TQ_CA, TQ_CB, 2, 3, 33) < 0, "L = 33 rejected");
  CHECK(op_tq_dequant(w, o, 130, TQ_CA, TQ_CB, 2, 3, 16) < 0, "K not a multiple of 128 rejected");
  CHECK(op_tq_dequant(w, o, 256, TQ_CA, TQ_CB, 0, 3, 16) == 0, "nb = 0 is a no-op");
  CHECK(op_tq_dequant(w, o, 0, TQ_CA, TQ_CB, 2, 3, 16) == 0, "K = 0 is a no-op");
  return test_end();
}
