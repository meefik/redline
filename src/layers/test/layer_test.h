// What the shared layers' kernel tests have in common (header-only, on top of dev_test.h): the deterministic data of the goldens, which must be
// regenerated bit for bit, a SHA-256 to compare a result with a golden's digest, and a launch that stops the test when an op reports an error.
#ifndef LAYER_TEST_H
#define LAYER_TEST_H
#include "dev_test.h"

#define MUST0(call) do { const int rc_ = (call); if (rc_) { printf("  FAILED: %s returned %d\n", #call, rc_); exit(TEST_FAIL); } } while (0)

// frees every non-NULL pointer of the list with fn (free, or dev_free)
#define FREE_ALL(fn, ...) do { void *p_[] = {__VA_ARGS__}; for (size_t i_ = 0; i_ < sizeof p_ / sizeof *p_; i_++) if (p_[i_]) fn(p_[i_]); } while (0)

// Deterministic data a golden was made from: splitmix64 counters, so that the bytes do not depend on a library. det_n is a sum of twelve uniform 16-bit
// words (Irwin-Hall: mean 0, variance 1, |x| <= 6, exact in double); det_u a uniform in [0, 1) with 24 bits.
static inline uint64_t det_word(uint64_t seed, uint64_t i) {
  uint64_t z = i + (seed * 0x100000001B3ull + 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static inline float *det_n(uint64_t seed, size_t n) {
  float *x = malloc(n * 4 + 16);
  for (size_t i = 0; i < n; i++) {
    uint64_t s = 0;
    for (int j = 0; j < 3; j++) {
      const uint64_t w = det_word(seed, 3 * i + (size_t)j);
      s += (w & 0xFFFF) + ((w >> 16) & 0xFFFF) + ((w >> 32) & 0xFFFF) + (w >> 48);
    }
    x[i] = (float)(((double)s + 6.0 - 6.0 * 65536.0) / 65536.0);
  }
  return x;
}
static inline float *det_u(uint64_t seed, size_t n) {
  float *x = malloc(n * 4 + 16);
  for (size_t i = 0; i < n; i++) x[i] = (float)((double)((det_word(seed, i) >> 40) & 0xFFFFFF) / 16777216.0);
  return x;
}
// n values of the float array times scale (a float multiply, as numpy does), as bf16 / fp16 / the float rounded to dtype code dt (0 fp32, 1 fp16, 2 bf16)
static inline uint16_t *bf16_of(const float *f, size_t n, float scale) {
  uint16_t *h = malloc(n * 2 + 16);
  for (size_t i = 0; i < n; i++) h[i] = test_bf16(f[i] * scale);
  return h;
}
static inline uint16_t *fp16_of(const float *f, size_t n, float scale) {
  uint16_t *h = malloc(n * 2 + 16);
  for (size_t i = 0; i < n; i++) h[i] = test_fp16(f[i] * scale);
  return h;
}
// SHA-256 (FIPS 180-4); its constants are the fractional parts of the roots of the first primes
static inline void sha256(const void *data, size_t len, uint8_t out[32]) {
  static uint32_t K[64], H0[8];
  if (!K[0]) {
    int n = 0;
    for (int p = 2; n < 64; p++) {
      int prime = 1;
      for (int d = 2; d * d <= p; d++) prime &= p % d != 0;
      if (!prime) continue;
      const double c = cbrt((double)p), s = sqrt((double)p);
      K[n] = (uint32_t)((c - floor(c)) * 4294967296.0);
      if (n < 8) H0[n] = (uint32_t)((s - floor(s)) * 4294967296.0);
      n++;
    }
  }
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
  uint32_t h[8];
  memcpy(h, H0, sizeof h);
  const size_t total = (len + 9 + 63) / 64 * 64;
  uint8_t *m = calloc(total, 1);
  memcpy(m, data, len);
  m[len] = 0x80;
  for (int i = 0; i < 8; i++) m[total - 1 - (size_t)i] = (uint8_t)(((uint64_t)len * 8) >> (8 * i));
  for (size_t o = 0; o < total; o += 64) {
    uint32_t w[64], v[8];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)m[o + 4 * (size_t)i] << 24 | (uint32_t)m[o + 4 * (size_t)i + 1] << 16 | (uint32_t)m[o + 4 * (size_t)i + 2] << 8 | m[o + 4 * (size_t)i + 3];
    for (int i = 16; i < 64; i++) {
      const uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    memcpy(v, h, sizeof v);
    for (int i = 0; i < 64; i++) {
      const uint32_t t1 = v[7] + (ROR(v[4], 6) ^ ROR(v[4], 11) ^ ROR(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
      const uint32_t t2 = (ROR(v[0], 2) ^ ROR(v[0], 13) ^ ROR(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      memmove(v + 1, v, 7 * sizeof *v);
      v[4] += t1;
      v[0] = t1 + t2;
    }
    for (int i = 0; i < 8; i++) h[i] += v[i];
  }
#undef ROR
  for (int i = 0; i < 32; i++) out[i] = (uint8_t)(h[i / 4] >> (24 - 8 * (i % 4)));
  free(m);
}
// the bytes of a result equal a golden's digest of them
static inline int same_sha(const char *what, const void *data, size_t len, const void *digest) {
  uint8_t d[32];
  sha256(data, len, d);
  return CHECK(!memcmp(d, digest, 32), "%s: SHA-256 of %zu bytes equals the golden's", what, len);
}

// relative L2 error between two arrays
static inline double rel_norm(const double *got, const double *want, size_t n) {
  double e = 0, w = 0;
  for (size_t i = 0; i < n; i++) { const double d = got[i] - want[i]; e += d * d; w += want[i] * want[i]; }
  return sqrt(e / (w + 1e-300));
}
#endif
