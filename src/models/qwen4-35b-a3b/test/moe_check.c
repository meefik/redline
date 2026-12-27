// C test of Qwen4's routing and the ops around the experts (kernels/moe.hip, with layers/kernels/lin.hip for the projections), on random data against double references:
//   op_route    the router's bf16 logits (lin against the double product), then the 8 chosen experts (softmax over 256, the 8 largest, the lower expert on equal logits) exactly,
//               their weights (the 8 probabilities over their sum) within bf16 rounding, and the shared expert's activation silu(g) * u within two bf16 ulp; M = 1, 5 (one block
//               a token) and 37, 300 (a wave a token); the activation also on the halves of one fused gate_up row
//   shared expert and block   gate and up (lin_multi up to 16 rows, lin above), the activation, the down projection and the gate logit each against the double product of its own
//               input; op_combine bit for bit the module's rounding chain (each product weight * slot rounded to bf16, summed in f32, rounded, plus the sigmoid-gated shared
//               expert rounded the same way), M = 1 .. 130; with a stream, its hyper-connection post bit for bit op_hc_post on the combine's output, and with 2 to 16 rows the
//               next pre's norm too
//   inputs the ops cannot take are rejected
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

#define HID MODEL_HIDDEN
#define NE MODEL_EXPERTS
#define TOPK MODEL_TOPK
#define I MODEL_INTER

static float *floats(const uint16_t *h, size_t n) {
  float *f = malloc(n * 4);
  for (size_t i = 0; i < n; i++) f[i] = test_f32_of_bf16(h[i]);
  return f;
}

// the reference of op_route on token logits l [NE]: the experts of the 8 largest (equal logits: the lower expert) and their weights
static void route_ref(const float *l, int *idx, double *w) {
  int taken[NE] = {0};
  double lmax = l[0], den = 0, p[TOPK];
  for (int e = 1; e < NE; e++) lmax = fmax(lmax, l[e]);
  for (int k = 0; k < TOPK; k++) {
    int b = -1;
    for (int e = 0; e < NE; e++)
      if (!taken[e] && (b < 0 || l[e] > l[b])) b = e;
    taken[b] = 1;
    idx[k] = b;
    p[k] = exp((double)l[b] - lmax);
    den += p[k];
  }
  for (int k = 0; k < TOPK; k++) w[k] = p[k] / den;
}

static void check_route(const uint16_t *wr, const uint16_t *dwr, int M) {
  uint16_t *x = rand_bf16((size_t)M * HID, 2.0f), *dx = dput(x, (size_t)M * HID * 2);
  uint16_t *dl = qlin(dx, dwr, M, NE, HID), *logits = to_host(dl, (size_t)M * NE * 2);
  double *want_l = ref_gemm(x, wr, M, NE, HID);
  char what[64];
  snprintf(what, sizeof what, "M %d router logits", M);
  close_bf16(what, logits, want_l, (size_t)M * NE, 1e-4);
  uint16_t *g = rand_bf16((size_t)M * I, 2.0f), *u = rand_bf16((size_t)M * I, 2.0f);
  int *didx = dput(NULL, (size_t)M * TOPK * 4);
  uint16_t *dw = dput(NULL, (size_t)M * TOPK * 2), *dy = dput(NULL, (size_t)M * I * 2);
  const RouteArgs a = {dl, didx, dw, M, dput(g, (size_t)M * I * 2), dput(u, (size_t)M * I * 2), dy, I, I, I, I};
  MUST0(op_route(&a));
  int *idx = dget(malloc((size_t)M * TOPK * 4), didx, (size_t)M * TOPK * 4);
  uint16_t *w = to_host(dw, (size_t)M * TOPK * 2), *y = to_host(dy, (size_t)M * I * 2);
  size_t bad_idx = 0, bad_w = 0;
  float *lf = floats(logits, (size_t)M * NE);
  for (int m = 0; m < M; m++) {
    int ri[TOPK];
    double rw[TOPK];
    route_ref(lf + (size_t)m * NE, ri, rw);
    for (int k = 0; k < TOPK; k++) {
      bad_idx += idx[m * TOPK + k] != ri[k];
      // the kernel rounds the f32 weight once: within half a bf16 ulp of the exact one, plus f32 noise
      bad_w += fabs(bfd(w[m * TOPK + k]) - rw[k]) > rw[k] * 0x1.04p-8;
    }
  }
  CHECK(!bad_idx, "M %d: %zu of %d chosen experts differ from the 8 largest probabilities", M, bad_idx, M * TOPK);
  CHECK(!bad_w, "M %d: %zu of %d routing weights are not within a bf16 rounding of the normalised probabilities", M, bad_w, M * TOPK);
  double *want_y = malloc((size_t)M * I * 8);
  for (size_t i = 0; i < (size_t)M * I; i++) want_y[i] = test_round_bf16(silu_d(test_f32_of_bf16(g[i]))) * test_f32_of_bf16(u[i]);
  snprintf(what, sizeof what, "M %d shared activation", M);
  close_bf16(what, y, want_y, (size_t)M * I, 0);
  free(x); free(logits); free(want_l); free(g); free(u); free(idx); free(w); free(y); free(lf); free(want_y);
}

// op_combine's value of token m, feature c, from the rounding chain the kernel's header states
static uint16_t combine_ref(const uint16_t *y, const uint16_t *w, const uint16_t *s, const uint16_t *gate, int m, int c) {
  float sum = 0;
  for (int k = 0; k < TOPK; k++) sum += (float)test_round_bf16((double)(test_f32_of_bf16(w[m * TOPK + k]) * test_f32_of_bf16(y[((size_t)m * TOPK + k) * HID + c])));
  const float g = (float)test_round_bf16(sigmoid_d(test_f32_of_bf16(gate[m])));
  return test_bf16((float)test_round_bf16(sum) + (float)test_round_bf16((double)(g * test_f32_of_bf16(s[(size_t)m * HID + c]))));
}

static void check_block(const uint16_t *dwr, const uint16_t *wg, const uint16_t *wu, const uint16_t *wd, const uint16_t *wsg, int M) {
  char what[64];
  uint16_t *x = rand_bf16((size_t)M * HID, 2.0f), *dx = dput(x, (size_t)M * HID * 2);
  const uint16_t *dwg = dput(wg, (size_t)I * HID * 2), *dwu = dput(wu, (size_t)I * HID * 2), *dwd = dput(wd, (size_t)HID * I * 2);
  uint16_t *dg, *du;
  if (M <= 16) {   // a decode step takes gate and up in one launch
    dg = dput(NULL, (size_t)M * I * 2);
    du = dput(NULL, (size_t)M * I * 2);
    LinMultiArgs a = {dx, HID, M, HID, 2, {{dwg, dg, HID, I, I, 0, 1, NULL}, {dwu, du, HID, I, I, 0, 1, NULL}}, 0};
    MUST0(op_lin_multi(&a));
  } else {
    dg = qlin(dx, dwg, M, I, HID);
    du = qlin(dx, dwu, M, I, HID);
  }
  uint16_t *g = to_host(dg, (size_t)M * I * 2), *u = to_host(du, (size_t)M * I * 2);
  double *want = ref_gemm(x, wg, M, I, HID);
  snprintf(what, sizeof what, "M %d shared gate", M);
  close_bf16(what, g, want, (size_t)M * I, 1e-4);
  free(want);
  want = ref_gemm(x, wu, M, I, HID);
  snprintf(what, sizeof what, "M %d shared up", M);
  close_bf16(what, u, want, (size_t)M * I, 1e-4);
  free(want);
  uint16_t *dl = qlin(dx, dwr, M, NE, HID), *dact = dput(NULL, (size_t)M * I * 2);
  int *didx = dput(NULL, (size_t)M * TOPK * 4);
  uint16_t *drw = dput(NULL, (size_t)M * TOPK * 2);
  const RouteArgs ra = {dl, didx, drw, M, dg, du, dact, I, I, I, I};
  MUST0(op_route(&ra));
  uint16_t *act = to_host(dact, (size_t)M * I * 2);
  want = malloc((size_t)M * I * 8);
  for (size_t i = 0; i < (size_t)M * I; i++) want[i] = test_round_bf16(silu_d(test_f32_of_bf16(g[i]))) * test_f32_of_bf16(u[i]);
  snprintf(what, sizeof what, "M %d activation of the kernel's gate and up", M);
  close_bf16(what, act, want, (size_t)M * I, 0);
  free(want);
  uint16_t *dsh = qlin(dact, dwd, M, HID, I), *sh = to_host(dsh, (size_t)M * HID * 2);
  want = ref_gemm(act, wd, M, HID, I);
  snprintf(what, sizeof what, "M %d shared down", M);
  close_bf16(what, sh, want, (size_t)M * HID, 1e-4);
  free(want);
  uint16_t *dgate = qlin(dx, dput(wsg, (size_t)HID * 2), M, 1, HID), *gate = to_host(dgate, (size_t)M * 2);
  want = ref_gemm(x, wsg, M, 1, HID);
  snprintf(what, sizeof what, "M %d shared-expert gate", M);
  close_bf16(what, gate, want, (size_t)M, 1e-4);
  free(want);

  // the block's output from random slot outputs and weights, bit for bit
  uint16_t *y = rand_bf16((size_t)M * TOPK * HID, 1.0f), *w = rand_bf16((size_t)M * TOPK, 0.3f);
  for (int i = 0; i < M * TOPK; i++) w[i] &= 0x7fff;
  uint16_t *dy = dput(y, (size_t)M * TOPK * HID * 2), *dw = dput(w, (size_t)M * TOPK * 2), *dout = dput(NULL, (size_t)M * HID * 2);
  CombineArgs ca = {.y = dy, .w = dw, .out = dout, .M = M, .H = HID, .s = dsh, .gate = dgate};
  MUST0(op_combine(&ca));
  uint16_t *out = to_host(dout, (size_t)M * HID * 2);
  size_t bad = 0, first = 0;
  for (int m = 0; m < M; m++)
    for (int c = 0; c < HID; c++)
      if (out[(size_t)m * HID + c] != combine_ref(y, w, sh, gate, m, c) && !bad++) first = (size_t)m * HID + (size_t)c;
  CHECK(!bad, "M %d combine: %zu of %d outputs differ from the rounding chain (first at %zu)", M, bad, M * HID, first);

  // with the stream: op_hc_post's update of it with the output (inj per stream)
  uint16_t *st = rand_bf16((size_t)M * 4 * HID, 3.0f), *inj = rand_bf16((size_t)M * 4, 1.0f);
  for (int i = 0; i < M * 4; i++) inj[i] &= 0x7fff;
  uint16_t *dinj = dput(inj, (size_t)M * 4 * 2), *dwant = dput(st, (size_t)M * 4 * HID * 2), *dgot = dput(st, (size_t)M * 4 * HID * 2);
  const HcPostArgs pa = {.x = dwant, .y = dout, .inj = dinj, .out = dwant, .M = M, .H = HID, .hc = 4};
  MUST0(op_hc_post(&pa));
  uint16_t *dout2 = dput(NULL, (size_t)M * HID * 2);
  ca.out = dout2;
  ca.st = dgot;
  ca.inj = dinj;
  MUST0(op_combine(&ca));
  snprintf(what, sizeof what, "M %d combine with the stream: output", M);
  test_same(what, to_host(dout2, (size_t)M * HID * 2), out, (size_t)M * HID * 2);
  snprintf(what, sizeof what, "M %d combine with the stream: the updated stream", M);
  test_same(what, to_host(dgot, (size_t)M * 4 * HID * 2), to_host(dwant, (size_t)M * 4 * HID * 2), (size_t)M * 4 * HID * 2);

  // and the next pre's norm: 2 to 16 rows
  uint16_t *nw = rand_bf16((size_t)4 * HID, 0.1f), *dnw = dput(nw, (size_t)4 * HID * 2);
  uint16_t *dgot2 = dput(st, (size_t)M * 4 * HID * 2), *dgn = dput(NULL, (size_t)M * 4 * HID * 2);
  ca.st = dgot2;
  ca.nw = dnw;
  ca.n = dgn;
  ca.eps = 1e-6f;
  const int rc = op_combine(&ca);
  if (M < 2 || M > 16) {
    CHECK(rc == -1, "M %d: combine with the norm is rejected (2 to 16 rows only)", M);
  } else {
    uint16_t *dwst = dput(st, (size_t)M * 4 * HID * 2), *dwn = dput(NULL, (size_t)M * 4 * HID * 2);
    const HcPostArgs pn = {.x = dwst, .y = dout, .inj = dinj, .out = dwst, .M = M, .H = HID, .hc = 4, .nw = dnw, .n = dwn, .eps = 1e-6f};
    MUST0(op_hc_post(&pn));
    CHECK(rc == 0, "M %d: combine with the norm returns %d", M, rc);
    snprintf(what, sizeof what, "M %d combine with the post and norm: stream", M);
    test_same(what, to_host(dgot2, (size_t)M * 4 * HID * 2), to_host(dwst, (size_t)M * 4 * HID * 2), (size_t)M * 4 * HID * 2);
    snprintf(what, sizeof what, "M %d combine with the post and norm: norm", M);
    test_same(what, to_host(dgn, (size_t)M * 4 * HID * 2), to_host(dwn, (size_t)M * 4 * HID * 2), (size_t)M * 4 * HID * 2);
  }
  free(x); free(g); free(u); free(act); free(sh); free(gate); free(y); free(w); free(out); free(st); free(inj); free(nw);
}

int main(void) {
  if (dev_init()) return test_skip("no GPU");
  test_seed(11);
  uint16_t *wr = rand_bf16((size_t)NE * HID, 0.05f), *dwr = dput(wr, (size_t)NE * HID * 2);
  static const int route_ms[] = {1, 5, 37, 300};
  for (int i = 0; i < 4; i++) check_route(wr, dwr, route_ms[i]);

  uint16_t *wg = rand_bf16((size_t)I * HID, 0.03f), *wu = rand_bf16((size_t)I * HID, 0.03f), *wd = rand_bf16((size_t)HID * I, 0.03f), *wsg = rand_bf16(HID, 0.03f);
  static const int block_ms[] = {1, 3, 16, 37, 130};
  for (int i = 0; i < 5; i++) check_block(dwr, wg, wu, wd, wsg, block_ms[i]);

  {   // the activation on the halves of one fused gate_up row, and the rejections
    const int M = 20;
    uint16_t *fused = rand_bf16((size_t)M * 2 * I, 2.0f), *dfused = dput(fused, (size_t)M * 2 * I * 2);
    uint16_t *dlog = dput(rand_bf16((size_t)M * NE, 1.0f), (size_t)M * NE * 2), *dy = dput(NULL, (size_t)M * I * 2);
    int *di = dput(NULL, (size_t)M * TOPK * 4);
    uint16_t *dwt = dput(NULL, (size_t)M * TOPK * 2);
    RouteArgs a = {dlog, di, dwt, M, dfused, dfused + I, dy, 2 * I, 2 * I, I, I};
    MUST0(op_route(&a));
    uint16_t *y = to_host(dy, (size_t)M * I * 2);
    double *want = malloc((size_t)M * I * 8);
    for (int m = 0; m < M; m++)
      for (int c = 0; c < I; c++)
        want[m * I + c] = test_round_bf16(silu_d(test_f32_of_bf16(fused[(size_t)m * 2 * I + c]))) * test_f32_of_bf16(fused[(size_t)m * 2 * I + I + c]);
    close_bf16("activation on a fused row", y, want, (size_t)M * I, 0);
    RouteArgs bad[6];
    for (int i = 0; i < 6; i++) bad[i] = a;
    bad[0].ldy = I - 1;
    bad[1].ldg = I - 1;
    bad[2].n = 0;
    bad[3].g = NULL;
    bad[4].y = NULL;
    bad[5].M = -1;
    for (int i = 0; i < 6; i++) CHECK(op_route(&bad[i]) == -1, "route rejection %d", i);
  }
  return test_end();
}
