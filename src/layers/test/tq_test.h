// What the trellis and int8 GEMM kernel tests share (header-only, on top of dev_test.h): the trellis format's definition in plain C, decoded one element at a
// time, and the block rotation in double. The format: words int32 [nb, K, NW = 8k], for row block b and column c a circular stream of 256 k bits (MSB first
// per word); row t of the block has the state of the L stream bits [t k + k - L, t k + k), circular.
#ifndef TQ_TEST_H
#define TQ_TEST_H
#include "dev_test.h"
#include "tq.h"

#define TQ_CA 16078309u   // code constants of the models (any others work too)
#define TQ_CB 482661503u

static inline int32_t *tq_rand_words(size_t n) {
  int32_t *w = malloc(n * 4 + 16);
  for (size_t i = 0; i < n; i++) w[i] = (int32_t)test_u64();
  return w;
}
// the L-bit state of row t of row block rb, column c
static inline uint64_t tq_state(const int32_t *words, long K, int k, int L, int rb, int t, long c) {
  const int NW = 8 * k, NB = NW * 32, p = (t * k + k - L + NB) % NB, wi = p >> 5, sh = 64 - (p & 31) - L;
  const uint32_t *cur = (const uint32_t *)words + ((long)rb * K + c) * NW;
  const uint64_t hi = cur[wi], lo = cur[(wi + 1) % NW];
  return (((hi << 32) | lo) >> sh) & ((1ull << L) - 1);
}
// the code's integer value, in [-126, 126]
static inline int tq_value(uint64_t st, unsigned ca, unsigned cb) {
  const uint32_t x = ((uint32_t)st * ca + cb) & 0x3F3F3F3Fu;
  return (int)(x & 255) + (int)((x >> 8) & 255) + (int)((x >> 16) & 255) + (int)(x >> 24) - 126;
}
// position of weight [n, c] of an N x K matrix (K % 64 == 0, N % 32 == 0) in the fragment order of the int8 GEMM's B operand
static inline size_t tq_frag_index(long K, long n, long c) {
  return (size_t)(((n / 32) * (K / 64) + c / 64) * 2048 + ((n / 16) % 2) * 1024 + ((c / 16) % 2) * 512 + ((c / 32) % 2) * 256 + (n % 16) * 16 + c % 16);
}

// one block rotation: out = (x * d) per 128 columns times the normalised Hadamard (d NULL: no signs)
static inline void tq_rotate(const double *x, const float *d, long K, double *out) {
  for (long b = 0; b < K; b += 128) {
    double v[128];
    for (int i = 0; i < 128; i++) v[i] = x[b + i] * (d ? d[b + i] : 1.0);
    for (int h = 1; h < 128; h *= 2)
      for (int i = 0; i < 128; i += 2 * h)
        for (int j = i; j < i + h; j++) { const double a = v[j], c = v[j + h]; v[j] = a + c; v[j + h] = a - c; }
    for (int i = 0; i < 128; i++) out[b + i] = v[i] / sqrt(128.0);
  }
}
#endif
