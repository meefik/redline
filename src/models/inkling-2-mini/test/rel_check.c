// op_rel (kernels/rel.hip): the bf16 matmul of the relative states and the profile bank, against the float64 sum. The attention that reads this bias is the shared paged kernel,
// held against a float64 reference at Inkling's shape (window, sink, bias) by layers/test/attn_ws_check.c.
#include "model_test.h"
#include "ops.h"

#define QH 24
#define REL 1024

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(11);
  const int M = 40;
  uint16_t *rs = rand_bf16((size_t)M * QH * 16, 1), *proj = rand_bf16(16 * REL, 0.5f);
  double *want = malloc((size_t)M * QH * REL * 8);
  for (size_t i = 0; i < (size_t)M * QH * REL; i++) {
    double s = 0;
    for (int k = 0; k < 16; k++) s += bfd(rs[i / REL * 16 + k]) * bfd(proj[k * REL + i % REL]);
    want[i] = s;
  }
  RelArgs a = {dput(rs, (size_t)M * QH * 32), dput(proj, 16 * REL * 2), dput(NULL, (size_t)M * QH * REL * 2), M};
  REQUIRE(op_rel(&a) == 0, "op_rel");
  close_bf16("op_rel", dget(malloc((size_t)M * QH * REL * 2), a.rel, (size_t)M * QH * REL * 2), want, (size_t)M * QH * REL, 0);
  return test_end();
}
