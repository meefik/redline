// What the kernel tests share (header-only, on top of test.h; include after dev.h): device buffers filled from the host, random bf16 data, and the two
// comparisons the kernels are held to: bit for bit, or a bf16 result within two ulp of a double-precision reference.
#ifndef DEV_TEST_H
#define DEV_TEST_H
#include "dev.h"
#include "test.h"

// a device copy of n host bytes (NULL host: zeros); the tests never free: they exit
static inline void *dput(const void *h, size_t n) {
  void *d = dev_alloc(n ? n : 16);
  if (!d) { printf("  FAILED: dev_alloc(%zu): %s\n", n, dev_error()); exit(TEST_FAIL); }
  if (h) dev_upload(d, h, n);
  else dev_memset(d, 0, n);
  return d;
}
// n bytes of device memory back to the host, after everything launched so far
static inline void *dget(void *h, const void *d, size_t n) {
  dev_sync();
  dev_download(h, d, n);
  return h;
}
// n bf16 values of N(0, scale^2) / of a host float array
static inline uint16_t *rand_bf16(size_t n, float scale) {
  uint16_t *h = malloc(n * 2 + 16);
  for (size_t i = 0; i < n; i++) h[i] = test_bf16(scale * test_normal());
  return h;
}
static inline double bfd(uint16_t h) { return test_f32_of_bf16(h); }

// The rule of a bf16 result whose reference sums in another order (each intermediate of the module rounded to bf16 as torch rounds it): every value within
// two bf16 ulp of want plus rel_slack of the largest |want| (a sum of terms that cancel ends far below the ulp of its terms), and under 2 % of them beyond one.
static inline int close_bf16(const char *what, const uint16_t *got, const double *want, size_t n, double rel_slack) {
  double mx = 0;
  for (size_t i = 0; i < n; i++) mx = fmax(mx, fabs(want[i]));
  const double slack = rel_slack * mx + 1e-6;
  size_t worst = 0, off1 = 0;
  double excess = -INFINITY;
  for (size_t i = 0; i < n; i++) {
    const double err = fabs(bfd(got[i]) - want[i]), ulp = fabs(want[i]) * 0x1p-8 + 1e-30;
    const double e = isnan(err) ? INFINITY : err - (4 * ulp + slack);
    if (e > excess) { excess = e; worst = i; }
    off1 += !(err <= 2 * ulp + slack);
  }
  int ok = CHECK(excess <= 0, "%s: %zu values within two bf16 ulp (worst [%zu]: %g, want %g)", what, n, worst, n ? bfd(got[worst]) : 0, n ? want[worst] : 0);
  return ok & CHECK(off1 <= n / 50, "%s: %zu of %zu values beyond one bf16 ulp", what, off1, n);
}

// float8_e4m3fn (1-4-3, bias 7, no inf; 0x7f is NaN), as torch converts it: round to nearest even, anything past 448 saturates (inf too), NaN keeps its sign.
// The encoder searches the decoded table, so it shares no bit trick with the kernels it checks.
static inline double fp8_dec(uint8_t c) {
  const int e = (c >> 3) & 15, m = c & 7;
  if ((c & 0x7f) == 0x7f) return NAN;
  const double v = e ? ldexp(1 + m / 8.0, e - 7) : ldexp(m / 8.0, -6);
  return c & 0x80 ? -v : v;
}
static inline uint8_t fp8_enc(double x) {
  const uint8_t s = signbit(x) ? 0x80 : 0;
  if (isnan(x)) return s | 0x7f;
  const double a = fmin(fabs(x), 448);
  int lo = 0, hi = 0x7e;   // the largest code whose value is <= a
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (fp8_dec((uint8_t)mid) <= a) lo = mid;
    else hi = mid - 1;
  }
  if (lo < 0x7e) {
    const double below = a - fp8_dec((uint8_t)lo), above = fp8_dec((uint8_t)(lo + 1)) - a;
    if (above < below || (above == below && (lo & 1))) lo++;
  }
  return s | (uint8_t)lo;
}
// n fp8 bytes of about N(0, scale^2): a sum of eight random bytes (one xorshift draw, a table lookup) rather than test_normal, which takes seconds for a
// 16k-key cache; the tails past 5 sigma are missing, which attention and quantisation do not care about.
static inline uint8_t *rand_fp8(size_t n, double scale) {
  uint8_t tab[2041], *h = malloc(n + 16);
  for (int s = 0; s < 2041; s++) tab[s] = fp8_enc((s - 1020) / 209.0 * scale);
  for (size_t i = 0; i < n; i++) {
    const uint64_t u = test_u64();
    int s = 0;
    for (int b = 0; b < 8; b++) s += (int)((u >> (8 * b)) & 255);
    h[i] = tab[s];
  }
  return h;
}

// relative L2 error of n bf16 results against a double reference
static inline double rel_l2(const uint16_t *got, const double *want, size_t n) {
  double e = 0, w = 0;
  for (size_t i = 0; i < n; i++) { const double d = bfd(got[i]) - want[i]; e += d * d; w += want[i] * want[i]; }
  return sqrt(e / (w + 1e-300));
}
#endif
