// Muse-Glimmer's small per-token kernels (kernels/misc.hip) against float64 references of the mathematics on random data, rounding to bf16 exactly where the model's module
// does (a bf16 result is within half a bf16 ulp of the exact one, plus the one rounding the kernel's f32 arithmetic may flip):
//   op_norm: the RMSNorm unweighted, weighted (x w) and centered (x (1 + w)), on rows with a stride, and with the residual added after the norm's rounding;
//   op_swiglu: silu(gate) up of the merged gate | up rows; op_gate: the attention output's sigmoid gate; op_softcap: the output multiplier and the logit softcap, on padded rows.
#include "model_test.h"
#include "ops.h"

// y = x / sqrt(mean(x^2) + eps) * (w ? w + shift : 1) for M rows of H values of x (stride ldx)
static double *ref_norm(const double *x, size_t ldx, const double *w, double shift, int M, int H, double eps) {
  double *y = malloc((size_t)M * H * 8);
  for (int m = 0; m < M; m++) {
    const double *r = x + (size_t)m * ldx;
    double ss = 0;
    for (int i = 0; i < H; i++) ss += r[i] * r[i];
    const double inv = 1 / sqrt(ss / H + eps);
    for (int i = 0; i < H; i++) y[(size_t)m * H + i] = r[i] * inv * (w ? w[i] + shift : 1);
  }
  return y;
}

static void norms(void) {
  const int H = MODEL_HIDDEN, M = 37, ld = H + 8;
  uint16_t *xb = rand_bf16((size_t)M * ld, 3), *w = rand_bf16(H, 1), *res = rand_bf16((size_t)M * H, 2);
  double *xd = dbl(xb, (size_t)M * ld), *wd = dbl(w, H), *rd = dbl(res, (size_t)M * H);
  void *dx = dput(xb, (size_t)M * ld * 2), *dw = dput(w, H * 2), *dr = dput(res, (size_t)M * H * 2), *dy = dput(NULL, (size_t)M * H * 2);
  static const char *const names[] = {"unweighted", "weighted", "centered"};
  for (int mode = NORM_NONE; mode <= NORM_CENTERED; mode++)
    for (int with_res = 0; with_res < 2; with_res++) {
      for (float eps = MODEL_EPS, k = 0; k < 2; k++, eps = MODEL_POST_EPS) {
        const NormArgs a = {dx, mode ? dw : NULL, with_res ? dr : NULL, dy, ld, H, M, H, mode, eps, NULL, NULL, 0, 0};
        char what[96];
        snprintf(what, sizeof what, "%s norm%s, eps %g", names[mode], with_res ? " + residual" : "", (double)eps);
        if (!CHECK(op_norm(&a) == 0, "%s: op_norm", what)) continue;
        double *want = ref_norm(xd, ld, mode ? wd : NULL, mode == NORM_CENTERED ? 1 : 0, M, H, eps), top = 0;
        for (int i = 0; i < M * H; i++) top = fmax(top, fabs(want[i]));
        if (with_res)
          for (int i = 0; i < M * H; i++) want[i] += rd[i];
        // the norm rounds to bf16 and the residual's sum again: the first rounding may flip against the exact value by an ulp of the norm, which the sum keeps
        check_dev(what, dy, 0, (size_t)M * H, want, with_res ? 0x1p-7 * top : 1e-30, BF_REL);
        free(want);
      }
    }
  // the second norm in the same pass is the two launches' result, bit for bit (post norm of the layer + residual, then the next input norm; and the plain final norm)
  uint16_t *w2 = rand_bf16(H, 5);
  void *dw2 = dput(w2, H * 2), *dz = dput(NULL, (size_t)M * H * 2), *dy2 = dput(NULL, (size_t)M * H * 2), *dy3 = dput(NULL, (size_t)M * H * 2);
  for (int mode2 = NORM_W; mode2 <= NORM_CENTERED; mode2++) {
    const NormArgs first = {dx, dw, dr, dy, ld, H, M, H, NORM_CENTERED, MODEL_POST_EPS, NULL, NULL, 0, 0}, second = {dy, dw2, NULL, dz, H, H, M, H, mode2, MODEL_EPS, NULL, NULL, 0, 0};
    const NormArgs both = {dx, dw, dr, dy2, ld, H, M, H, NORM_CENTERED, MODEL_POST_EPS, dw2, dy3, mode2, MODEL_EPS};
    CHECK(op_norm(&first) == 0 && op_norm(&second) == 0 && op_norm(&both) == 0, "norm + second norm: launches");
    uint16_t *a1 = dget(malloc((size_t)M * H * 2), dy, (size_t)M * H * 2), *a2 = dget(malloc((size_t)M * H * 2), dz, (size_t)M * H * 2), *b1 = dget(malloc((size_t)M * H * 2), dy2, (size_t)M * H * 2), *b2 = dget(malloc((size_t)M * H * 2), dy3, (size_t)M * H * 2);
    CHECK(!memcmp(a1, b1, (size_t)M * H * 2) && !memcmp(a2, b2, (size_t)M * H * 2), "the second norm of the pass equals the two launches (mode %d)", mode2);
    free(a1), free(a2), free(b1), free(b2);
  }
  const NormArgs bad = {dx, NULL, NULL, dy, ld, H, M, H, NORM_W, MODEL_EPS, NULL, NULL, 0, 0};
  CHECK(op_norm(&bad) == -1, "a weighted norm without its weight is rejected");
}

static void elementwise(void) {
  const int M = 9, FF = MODEL_INTER, n = 5000;
  // silu(gate) * up of the merged rows
  uint16_t *gu = rand_bf16((size_t)M * 2 * FF, 2);
  double *want = malloc((size_t)M * FF * 8);
  for (int m = 0; m < M; m++)
    for (int c = 0; c < FF; c++) {
      const double g = bfd(gu[(size_t)m * 2 * FF + c]), u = bfd(gu[(size_t)m * 2 * FF + FF + c]);
      want[(size_t)m * FF + c] = rb(g / (1 + exp(-g))) * u;
    }
  const SwiGluArgs sw = {dput(gu, (size_t)M * 2 * FF * 2), dput(NULL, (size_t)M * FF * 2), 2L * FF, M, FF};
  CHECK(op_swiglu(&sw) == 0, "op_swiglu");
  check_dev("swiglu (bf16)", sw.y, 0, (size_t)M * FF, want, 1e-30, BF_REL);
  free(want);
  // the attention's output gate: x * sigmoid(g), the sigmoid rounded to bf16 first
  uint16_t *x = rand_bf16(n, 1), *g = rand_bf16(n, 2);
  want = malloc(n * 8);
  for (int i = 0; i < n; i++) want[i] = bfd(x[i]) * rb(1 / (1 + exp(-bfd(g[i]))));
  const GateArgs ga = {dput(x, n * 2), dput(g, n * 2), dput(NULL, n * 2), n};
  CHECK(op_gate(&ga) == 0, "op_gate");
  check_dev("sigmoid gate (bf16)", ga.y, 0, n, want, 1e-30, BF_REL);
  // the head's padded bf16 logits [5][1000] to the vocabulary's width [5][900]: cap tanh(x mult / cap)
  uint16_t *pad = rand_bf16(5000, 60);
  for (int i = 0; i < 4500; i++) want[i] = MODEL_SOFTCAP * tanh(bfd(pad[i / 900 * 1000 + i % 900]) * (double)MODEL_OUT_MULT / MODEL_SOFTCAP);
  const CapArgs ca = {dput(pad, 5000 * 2), dput(NULL, 4500 * 2), 1000, 5, 900, MODEL_OUT_MULT, MODEL_SOFTCAP};
  CHECK(op_softcap(&ca) == 0, "op_softcap");
  check_dev("logit softcap of padded rows (bf16)", ca.y, 0, 4500, want, 1e-30, BF_REL);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(5);
  norms();
  elementwise();
  return test_end();
}
