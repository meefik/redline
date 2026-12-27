// op_rope_table (layers/kernels/rope_table.hip): the cos | sin cache [P, dim] bf16 for rotary_dim dim and a base (Qwen3.8, Qwen4: 64, 1e7; Muse-Glimmer: 128, 5e5),
// row = [cos (dim / 2) | sin (dim / 2)], against the formula in double. The device computes pos * inv_freq in fp32, so an entry is held to half a bf16 ulp plus the error
// that fp32 argument carries (4e-7 of it).
#include "layer_test.h"
#include "attn.h"

static void rope_table(int dim, float base, long P) {
  const int h = dim / 2;
  uint16_t *dev = dput(NULL, (size_t)P * dim * 2), *cs = malloc((size_t)P * dim * 2);
  MUST0(op_rope_table(dev, P, dim, base));
  dget(cs, dev, (size_t)P * dim * 2);
  double worst = 0;
  long worst_at = 0;
  for (long pos = 0; pos < P; pos++)
    for (int i = 0; i < h; i++) {
      const double f = (double)pos * pow((double)base, -2.0 * i / dim);
      for (int k = 0; k < 2; k++) {
        const double want = k ? sin(f) : cos(f);
        int e;
        frexp(want, &e);
        const double tol = 0.5 * ldexp(1, e - 8) + 4e-7 * f + 3e-7, err = fabs(bfd(cs[pos * dim + h * k + i]) - want) / tol;
        if (err > worst || isnan(err)) { worst = err; worst_at = pos * dim + h * k + i; }
      }
    }
  CHECK(worst <= 1, "rope_table %d, base %g: %ld positions within half a bf16 ulp plus the fp32 argument error (worst at [%ld, %ld]: %.4f of the bound)", dim, (double)base, P, worst_at / dim, worst_at % dim, worst);
  CHECK(cs[0] == test_bf16(1.f) && cs[h] == 0, "rope_table %d: position 0 is cos 1, sin 0", dim);
  free(cs);
  dev_free(dev);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  rope_table(64, 1.0e7f, 262144);
  rope_table(128, 500000.0f, 262144);
  return test_end();
}
