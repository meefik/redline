// op_g16f (kernels/tqf.hip, g16f_*): Qwen3.8's fused trellis GEMM of M = 2..16 rows, each fused input (gated RMSNorm, attention gate, residual add + GemmaRMSNorm)
// and output on the bits instances it serves. Each result is held to three references:
// - the product in double of the rotated, formed input with the dequantised weights on sampled output columns (the activations are quantised to int8
//   inside the kernel: 3 % relative error; a layout or mode bug gives ~1),
// - the engine's own prefill path of the same op (op_rotq + op_tq_dequant + op_mm_i8),
// - and, for the variants that only add outputs, the plain result bit for bit.
// Side outputs: rout (exact), the partial sums of squares (pss), the addnorm's extra row blocks (ba), the rotated-int8 handoff of a producer to its consumer
// (qo / qi, also in the tail of a padded row), the gate_up pair output.
#pragma GCC optimize("O3")
#define TOL 0.02   // the worst error seen is 0.013
#include "tqf_test.h"

static const int MSET[] = {2, 8, 16};

#define OK(rc) CHECK((rc) > 0, "%s:%d: op_g16f returned %d", __func__, __LINE__, (rc))

static void run_silu_pad(void) {
  lin Ld = lin_new(5120, 17408, 3, 0);
  for (int mi = 0; mi < 3; mi++) {
    const int m = MSET[mi];
    mat gu = mat_new(m, 34816, 0, 1), res = mat_new(m, 5120, 0, 1), y = mat_zero(m, 5120, 0), o = mat_zero(m, 5120 + PAD_SS, 0), zc = mat_cols(gu, 17408);
    OK(g16f(&Ld, m, (g16f_args){.x = gu.d, .ldx = gu.ld, .y = y.d, .ldy = y.ld, .gated = 1}));
    double *inp = malloc((size_t)m * 17408 * 8);
    form_silu(&gu, m, 17408, inp);
    lin_check("silu vs fp64", &Ld, &y, m, inp);
    mat yp = prefill(&Ld, m, &gu, 2, &zc, 17408, 17408, NULL, NULL);
    CHECK_REL("silu vs prefill path", rel_mat(&y, &yp, m, 5120), TOL);
    // silu_pad: y in the first N columns of a padded row, the partial sums in its tail
    float *pss = (float *)(o.d + 5120);
    OK(g16f(&Ld, m, (g16f_args){.x = gu.d, .ldx = gu.ld, .y = o.d, .ldy = o.ld, .gated = 1, .pres = res.d, .ldres = res.ld, .pss = pss, .ldpss = o.ld / 2}));
    mat_get(&o, m);
    CHECK(mat_same(&o, &y, m, 5120), "silu_pad y equals silu y bit for bit");
    pss_check("silu_pad pss", pss, o.ld / 2, &y, &res, m, 5120);
    free(inp);
  }
  lin_free(&Ld);
}

static void run_gnorm_sgate(void) {
  lin Lg = lin_new(5120, 6144, 4, 1), Ls = lin_new(5120, 6144, 5, 0);
  const int nh = 24, hd = 256;
  for (int mi = 0; mi < 3; mi++) {
    const int m = MSET[mi];
    mat res = mat_new(m, 5120, 0, 1), x = mat_new(m, 6144, 0, 1), z = mat_new(m, 6144, 0, 1), y = mat_zero(m, 5120, 0);
    vec nw = vec_new(128, 0.2f, 1);
    float *pss = dput(NULL, (size_t)m * 20 * 4);
    OK(g16f(&Lg, m, (g16f_args){.x = x.d, .ldx = x.ld, .y = y.d, .ldy = y.ld, .gated = 2, .z = z.d, .ldz = z.ld, .nw = nw.d, .pres = res.d, .ldres = res.ld, .pss = pss, .ldpss = 20}));
    double *inp = malloc((size_t)m * 6144 * 8);
    form_gnorm(&x, &z, &nw, m, 6144, inp);
    lin_check("gnorm vs fp64", &Lg, &y, m, inp);
    mat yp = prefill(&Lg, m, &x, 4, &z, 6144, 6144, &nw, NULL);
    CHECK_REL("gnorm vs prefill path", rel_mat(&y, &yp, m, 5120), TOL);
    pss_check("gnorm pss", pss, 20, &y, &res, m, 5120);
    // sgate (o_proj): qkv rows [q | gate] per head, then k, v
    mat xs = mat_new(m, nh * hd, 0, 1), qkv = mat_new(m, 2 * nh * hd + 2048, 0, 1), zz = mat_cols(qkv, hd), ys = mat_zero(m, 5120, 0);
    float *pss2 = dput(NULL, (size_t)m * 20 * 4);
    OK(g16f(&Ls, m, (g16f_args){.x = xs.d, .ldx = xs.ld, .y = ys.d, .ldy = ys.ld, .gated = 3, .z = zz.d, .ldz = zz.ld, .zgrp = hd, .zgst = 2 * hd, .pres = res.d, .ldres = res.ld, .pss = pss2, .ldpss = 20}));
    form_sgate(&xs, &zz, hd, 2 * hd, m, nh * hd, inp);
    lin_check("sgate vs fp64", &Ls, &ys, m, inp);
    mat yps = prefill(&Ls, m, &xs, 1, &zz, hd, 2 * hd, NULL, NULL);
    CHECK_REL("sgate vs prefill path", rel_mat(&ys, &yps, m, 5120), TOL);
    pss_check("sgate pss", pss2, 20, &ys, &res, m, 5120);
    // the gate as its own contiguous tensor: the same gate values, the same product
    mat gt = mat_zero(m, nh * hd, 0), y2 = mat_zero(m, 5120, 0);
    for (int r = 0; r < m; r++)
      for (int h = 0; h < nh; h++) memcpy(gt.h + (size_t)r * nh * hd + h * hd, qkv.h + (size_t)r * qkv.ld + h * 2 * hd + hd, hd * 2);
    dev_upload(gt.d, gt.h, (size_t)m * nh * hd * 2);
    OK(g16f(&Ls, m, (g16f_args){.x = xs.d, .ldx = xs.ld, .y = y2.d, .ldy = y2.ld, .gated = 3, .z = gt.d, .ldz = gt.ld, .zgrp = nh * hd, .zgst = nh * hd}));
    mat_get(&y2, m);
    CHECK(mat_same(&y2, &ys, m, 5120), "sgate with the gate as its own tensor equals the [q | gate] layout bit for bit");
    mat yp2 = prefill(&Ls, m, &xs, 1, &gt, nh * hd, nh * hd, NULL, NULL);
    CHECK_REL("sgate gate-only vs prefill path", rel_mat(&y2, &yp2, m, 5120), TOL);
    free(inp);
  }
  lin_free(&Lg);
  lin_free(&Ls);
}

static void run_addnorm(void) {
  lin La = lin_new(16384, 5120, 3, 0);
  for (int mi = 0; mi < 3; mi++) {
    const int m = MSET[mi];
    mat x = mat_new(m, 5120, 0, 1), res = mat_new(m, 5120, 0, 1), y = mat_zero(m, 16384, 0);
    q8mat bq = q8m_new(96, 5120, 0.02f);
    const mat bw = bq.m;
    vec nw = vec_new(5120, 0.1f, 0);
    double *nrm = malloc((size_t)m * 5120 * 8), *sums = malloc((size_t)m * 20 * 8);
    uint16_t *rout = malloc((size_t)m * 5120 * 2);
    form_addnorm(&x, &res, &nw, m, 5120, nrm, rout);
    sumsq(&x, &res, m, 5120, sums);
    mat ro2 = mat_zero(m, 5120, 0);
    mat yp = prefill(&La, m, &x, 3, &res, 5120, 5120, &nw, ro2.d);
    for (int usep = 0; usep < 2; usep++) {
      mat ro = mat_zero(m, 5120, 0), ba = mat_zero(m, 96, 0);
      OK(g16f(&La, m, (g16f_args){.x = x.d, .ldx = x.ld, .y = y.d, .ldy = y.ld, .gated = 4, .z = res.d, .ldz = res.ld, .nw = nw.d, .rout = ro.d, .bw = bq.q, .bs = bq.s, .nba = 96, .bay = ba.d,
                                .pssin = usep ? fdev(sums, m * 20) : NULL, .ldpssin = 20, .npss = usep ? 20 : 0}));
      char what[64];
      snprintf(what, sizeof what, "addnorm vs fp64 (pss %d)", usep);
      lin_check(what, &La, &y, m, nrm);
      CHECK_REL("addnorm vs prefill path", rel_mat(&y, &yp, m, 16384), TOL);
      mat_get(&ro, m);
      CHECK(!memcmp(ro.h, rout, (size_t)m * 5120 * 2), "addnorm rout is the exact bf16(x + res)");
      mat_get(&ba, m);
      double e = 0, w = 0;
      for (int r = 0; r < m; r++)
        for (int j = 0; j < 96; j++) {
          double s = 0;
          for (int c = 0; c < 5120; c++) s += nrm[(size_t)r * 5120 + c] * mat_at(&bw, j, c);
          e += (mat_at(&ba, r, j) - s) * (mat_at(&ba, r, j) - s);
          w += s * s;
        }
      CHECK_REL("addnorm ba", sqrt(e / w), 0.004);
    }
    // without bw: no extra row blocks
    mat y3 = mat_zero(m, 16384, 0);
    OK(g16f(&La, m, (g16f_args){.x = x.d, .ldx = x.ld, .y = y3.d, .ldy = y3.ld, .gated = 4, .z = res.d, .ldz = res.ld, .nw = nw.d, .rout = mat_zero(m, 5120, 0).d}));
    lin_check("addnorm without bw vs fp64", &La, &y3, m, nrm);
    mat_get(&ro2, m);
    CHECK(!memcmp(ro2.h, rout, (size_t)m * 5120 * 2), "prefill path rout is the exact bf16(x + res)");
    free(nrm); free(sums); free(rout);
  }
  lin_free(&La);
}

// the next layer's addnorm input (v = bf16((y + res) * (nw + 1))) from a producer's y [M, 5120] and its residual
static double *consumer_input(const mat *y, const mat *res, const vec *nw, int M) {
  double *v = malloc((size_t)M * 5120 * 8);
  for (int m = 0; m < M; m++)
    for (int c = 0; c < 5120; c++) v[(size_t)m * 5120 + c] = rbf((double)(((float)mat_at(y, m, c) + (float)mat_at(res, m, c)) * ((float)bfd(nw->h[c]) + 1.f)));
  return v;
}
// the consumer addnorm Lc on y [M, 5120] (rows y->ld apart) twice, forming its input itself and taking the producer's int8 one (qi): the same result, and both
// within tolerance of the double definition and of the prefill path
static void consumer_check(const char *name, lin *Lc, mat *y, const mat *res, const vec *nw, const q8mat *bq, const float *pssin, int ldpssin, const void *qi, const uint8_t *qhost, int ldqi, int M, int with_ba) {
  mat ro0 = mat_zero(M, 5120, 0), ro1 = mat_zero(M, 5120, 0), ro2 = mat_zero(M, 5120, 0), ba0 = mat_zero(M, 96, 0), ba1 = mat_zero(M, 96, 0), y0 = mat_zero(M, 16384, 0), y1 = mat_zero(M, 16384, 0);
  const g16f_args base = {.x = y->d, .ldx = y->ld, .gated = 4, .z = res->d, .ldz = res->ld, .nw = nw->d, .bw = with_ba ? bq->q : NULL, .bs = with_ba ? bq->s : NULL, .nba = with_ba ? 96 : 0,
                         .pssin = pssin, .ldpssin = ldpssin, .npss = 20, .ldy = 16384};
  g16f_args a0 = base, a1 = base;
  a0.y = y0.d; a0.rout = ro0.d; a0.bay = ba0.d;
  a1.y = y1.d; a1.rout = ro1.d; a1.bay = ba1.d; a1.qi = qi; a1.ldqi = ldqi;
  OK(g16f(Lc, M, a0));
  OK(g16f(Lc, M, a1));
  double *nrm = calloc((size_t)M * 5120, 8);
  uint16_t *rout = malloc((size_t)M * 5120 * 2);
  form_addnorm(y, res, nw, M, 5120, nrm, rout);
  mat_get(&y0, M); mat_get(&y1, M); mat_get(&ro0, M); mat_get(&ro1, M); mat_get(&ba0, M); mat_get(&ba1, M);
  mat yp = prefill(Lc, M, y, 3, res, 5120, 5120, nw, ro2.d);
  char what[96];
  snprintf(what, sizeof what, "addnorm qx %s vs own input", name);
  CHECK_REL(what, rel_mat(&y1, &y0, M, 16384), 0.012);   // both quantise the same input; they differ by 0.007
  snprintf(what, sizeof what, "addnorm qx %s vs fp64", name);
  lin_check(what, Lc, &y1, M, nrm);
  // what the consumer multiplies: the handed-over int8 input, dequantised, times the row's 1 / rms (the producer's partial sums give it)
  double *handed = calloc((size_t)M * 5120, 8), *sums = malloc((size_t)M * 20 * 8);
  qx_deq(qhost, ldqi, M, 5120, handed);
  sumsq(y, res, M, 5120, sums);
  for (int m = 0; m < M; m++) {
    double ss = 0;
    for (int b = 0; b < 20; b++) ss += sums[m * 20 + b];
    for (int c = 0; c < 5120; c++) handed[(size_t)m * 5120 + c] /= sqrt(ss / 5120 + EPS);
  }
  snprintf(what, sizeof what, "addnorm qx %s vs the handed-over input", name);
  lin_check_rot(what, Lc, &y1, M, handed, 2.5e-3);
  free(handed); free(sums);
  snprintf(what, sizeof what, "addnorm qx %s vs prefill path", name);
  CHECK_REL(what, rel_mat(&y1, &yp, M, 16384), TOL);
  mat_get(&ro2, M);
  CHECK(!memcmp(ro1.h, rout, (size_t)M * 5120 * 2) && !memcmp(ro0.h, rout, (size_t)M * 5120 * 2) && !memcmp(ro2.h, rout, (size_t)M * 5120 * 2), "addnorm qx %s: rout exact", name);
  if (with_ba) CHECK(mat_same(&ba1, &ba0, M, 96) || rel_mat(&ba1, &ba0, M, 96) < 1e-6, "addnorm qx %s: ba is the same for both inputs", name);
  free(nrm); free(rout);
}

// rotated-input handoff: producers (sgate / gnorm / plain, each with pss) write the consumer's int8 input; the consumer addnorm takes it (qi) instead of forming
// it itself; cross-layer: down_proj writes it into the tail of its padded row
static void run_qx(void) {
  lin Lc = lin_new(16384, 5120, 3, 1), Ls = lin_new(5120, 6144, 5, 0), Lg = lin_new(5120, 6144, 4, 1), Lp = lin_new(5120, 4096, 4, 0);
  const int nh = 24, hd = 256;
  for (int mi = 0; mi < 3; mi++) {
    const int m = MSET[mi];
    q8mat bq = q8m_new(96, 5120, 0.02f);
    mat res = mat_new(m, 5120, 0, 1), xs = mat_new(m, nh * hd, 0, 1), qkv = mat_new(m, 2 * nh * hd + 2048, 0, 1), zq = mat_cols(qkv, hd);
    mat xg = mat_new(m, 6144, 0, 1), zg = mat_new(m, 6144, 0, 1), xp = mat_new(m, 4096, 0, 1);
    vec nwc = vec_new(5120, 0.1f, 0), nwg = vec_new(128, 0.2f, 1);
    const struct { const char *name; lin *L; mat *x; g16f_args a; } prods[] = {
      {"sgate", &Ls, &xs, {.gated = 3, .z = zq.d, .ldz = zq.ld, .zgrp = hd, .zgst = 2 * hd}},
      {"gnorm", &Lg, &xg, {.gated = 2, .z = zg.d, .ldz = zg.ld, .nw = nwg.d}},
      {"plain", &Lp, &xp, {0}},
    };
    for (int p = 0; p < 3; p++) {
      const int ldq = 5120 + 5120 / 32;
      uint8_t *qx = dput(NULL, (size_t)m * ldq);
      float *pss = dput(NULL, (size_t)m * 20 * 4);
      mat y = mat_zero(m, 5120, 0);
      g16f_args a = prods[p].a;
      a.x = prods[p].x->d; a.ldx = prods[p].x->ld; a.y = y.d; a.ldy = y.ld; a.pres = res.d; a.ldres = res.ld; a.pss = pss; a.ldpss = 20;
      a.qo = qx; a.ldqo = ldq; a.nwo = nwc.d; a.dsgo = Lc.dd;
      const int rc = g16f(prods[p].L, m, a);
      if (!CHECK(rc > 0, "producer %s returned %d", prods[p].name, rc)) continue;
      mat_get(&y, m);
      char what[96];
      double *v = consumer_input(&y, &res, &nwc, m), *want = malloc((size_t)m * 5120 * 8);
      qx_ref(v, Lc.d, m, 5120, want);
      uint8_t *hq = dget(malloc((size_t)m * ldq), qx, (size_t)m * ldq);
      snprintf(what, sizeof what, "qx %s (dequantised, vs fp64)", prods[p].name);
      qx_check(what, hq, ldq, want, m, 5120, 1e-3);
      snprintf(what, sizeof what, "qx %s pss", prods[p].name);
      pss_check(what, pss, 20, &y, &res, m, 5120);
      consumer_check(prods[p].name, &Lc, &y, &res, &nwc, &bq, pss, 20, qx, hq, ldq, m, 1);
      free(v); free(want); free(hq);
    }
    // cross-layer: down_proj (silu_pad) writes the next layer's input into its padded row's tail, the addnorm takes it
    lin Ld = lin_new(5120, 17408, 3, 0);
    mat gu = mat_new(m, 2 * 17408, 0, 1), o = mat_zero(m, 5120 + PAD_SS, 0);
    float *pss = (float *)(o.d + 5120);
    const int ldqo = o.ld * 2;
    OK(g16f(&Ld, m, (g16f_args){.x = gu.d, .ldx = gu.ld, .y = o.d, .ldy = o.ld, .gated = 1, .pres = res.d, .ldres = res.ld, .pss = pss, .ldpss = o.ld / 2,
                              .qo = o.d + 5120 + QX_OFF, .ldqo = ldqo, .nwo = nwc.d, .dsgo = Lc.dd}));
    mat_get(&o, m);
    double *v = consumer_input(&o, &res, &nwc, m), *want = malloc((size_t)m * 5120 * 8);
    qx_ref(v, Lc.d, m, 5120, want);
    qx_check("qx silu_pad (padded row tail)", (uint8_t *)(o.h + 5120 + QX_OFF), ldqo, want, m, 5120, 1e-3);
    consumer_check("padq", &Lc, &o, &res, &nwc, &bq, pss, o.ld / 2, o.d + 5120 + QX_OFF, (uint8_t *)(o.h + 5120 + QX_OFF), ldqo, m, 0);
    free(v); free(want);
    lin_free(&Ld);
  }
  lin_free(&Lc); lin_free(&Ls); lin_free(&Lg); lin_free(&Lp);
}

// gate_up -> down: gate_up's paired row blocks form down_proj's SiluAndMul input; down takes it
static void run_pair(void) {
  lin Lgu = lin_new(34816, 5120, 3, 0), Ldn = lin_new(5120, 17408, 4, 1);
  const int ldq = 17408 + 17408 / 32;
  for (int mi = 0; mi < 3; mi++) {
    const int m = MSET[mi];
    mat x = mat_new(m, 5120, 0, 1), res = mat_new(m, 5120, 0, 1), gu = mat_zero(m, 34816, 0), gu0 = mat_zero(m, 34816, 0), ro = mat_zero(m, 5120, 0);
    vec nw = vec_new(5120, 0.1f, 0);
    double *sums = malloc((size_t)m * 20 * 8);
    sumsq(&x, &res, m, 5120, sums);
    float *pin = fdev(sums, m * 20);
    uint8_t *qd = dput(NULL, (size_t)m * ldq);
    g16f_args a = {.x = x.d, .ldx = x.ld, .y = gu.d, .ldy = gu.ld, .gated = 4, .z = res.d, .ldz = res.ld, .nw = nw.d, .rout = ro.d, .pssin = pin, .ldpssin = 20, .npss = 20};
    g16f_args ap = a;
    ap.qo = qd; ap.ldqo = ldq; ap.dsgo = Ldn.dd; ap.qpair = 34816 / 512;
    a.y = gu0.d; a.rout = mat_zero(m, 5120, 0).d;
    OK(g16f(&Lgu, m, ap));
    OK(g16f(&Lgu, m, a));
    mat_get(&gu, m); mat_get(&gu0, m);
    CHECK(mat_same(&gu, &gu0, m, 34816), "gate_up y is unchanged by the pair output, bit for bit");
    mat yp = prefill(&Lgu, m, &x, 3, &res, 5120, 5120, &nw, mat_zero(m, 5120, 0).d);
    CHECK_REL("gate_up vs prefill path", rel_mat(&gu, &yp, m, 34816), TOL);
    double *inp = malloc((size_t)m * 17408 * 8), *want = malloc((size_t)m * 17408 * 8);
    form_silu(&gu, m, 17408, inp);
    qx_ref(inp, Ldn.d, m, 17408, want);
    uint8_t *hq = dget(malloc((size_t)m * ldq), qd, (size_t)m * ldq);
    qx_check("qx gate_up pair (dequantised)", hq, ldq, want, m, 17408, 1e-3);
    mat y1 = mat_zero(m, 5120, 0), y0 = mat_zero(m, 5120, 0), zc = mat_cols(gu, 17408), o = mat_zero(m, 5120 + PAD_SS, 0);
    OK(g16f(&Ldn, m, (g16f_args){.x = gu.d, .ldx = gu.ld, .y = y1.d, .ldy = y1.ld, .gated = 1, .qi = qd, .ldqi = ldq}));
    OK(g16f(&Ldn, m, (g16f_args){.x = gu.d, .ldx = gu.ld, .y = y0.d, .ldy = y0.ld, .gated = 1}));
    mat_get(&y0, m);
    lin_check("down qx vs fp64", &Ldn, &y1, m, inp);
    CHECK_REL("down qx vs own input", rel_mat(&y1, &y0, m, 5120), 1e-6);
    mat yp2 = prefill(&Ldn, m, &gu, 2, &zc, 17408, 17408, NULL, NULL);
    CHECK_REL("down qx vs prefill path", rel_mat(&y1, &yp2, m, 5120), TOL);
    OK(g16f(&Ldn, m, (g16f_args){.x = gu.d, .ldx = gu.ld, .y = o.d, .ldy = o.ld, .gated = 1, .pres = res.d, .ldres = res.ld, .pss = o.d + 5120, .ldpss = o.ld / 2, .qi = qd, .ldqi = ldq}));
    mat_get(&o, m);
    CHECK(mat_same(&o, &y1, m, 5120), "down_pad with qi equals down with qi bit for bit");
    free(sums); free(inp); free(want); free(hq);
  }
  lin_free(&Lgu); lin_free(&Ldn);
}


// every prologue on most bits instances the kernel serves: the cases above reach each prologue on only some of them
static void run_variants(void) {
  static const int bc[] = {3, 4, 5, 6};
  const int m = 8, N = 1024, K = 6144, Ka = 5120, nh = 24, hd = 256;
  for (int i = 0; i < 4; i++) {
    lin L = lin_new(N, K, bc[i], 1), La = lin_new(N, Ka, bc[i], 1);
    char what[64];
    double *inp = malloc((size_t)m * K * 8);
    // gated 2: gated RMSNorm
    mat x = mat_new(m, K, 0, 1), z = mat_new(m, K, 0, 1), yg = mat_zero(m, N, 0);
    vec nwg = vec_new(128, 0.2f, 1);
    OK(g16f(&L, m, (g16f_args){.x = x.d, .ldx = x.ld, .y = yg.d, .ldy = yg.ld, .gated = 2, .z = z.d, .ldz = z.ld, .nw = nwg.d}));
    form_gnorm(&x, &z, &nwg, m, K, inp);
    snprintf(what, sizeof what, "gnorm k%d vs fp64", bc[i]);
    lin_check(what, &L, &yg, m, inp);
    mat ypg = prefill(&L, m, &x, 4, &z, K, K, &nwg, NULL);
    snprintf(what, sizeof what, "gnorm k%d vs prefill path", bc[i]);
    CHECK_REL(what, rel_mat(&yg, &ypg, m, N), TOL);
    // gated 3: attention gate on the gate halves of [q | gate] rows
    mat qkv = mat_new(m, 2 * nh * hd + 2048, 0, 1), zz = mat_cols(qkv, hd), ys = mat_zero(m, N, 0);
    OK(g16f(&L, m, (g16f_args){.x = x.d, .ldx = x.ld, .y = ys.d, .ldy = ys.ld, .gated = 3, .z = zz.d, .ldz = zz.ld, .zgrp = hd, .zgst = 2 * hd}));
    form_sgate(&x, &zz, hd, 2 * hd, m, K, inp);
    snprintf(what, sizeof what, "sgate k%d vs fp64", bc[i]);
    lin_check(what, &L, &ys, m, inp);
    mat yps = prefill(&L, m, &x, 1, &zz, hd, 2 * hd, NULL, NULL);
    snprintf(what, sizeof what, "sgate k%d vs prefill path", bc[i]);
    CHECK_REL(what, rel_mat(&ys, &yps, m, N), TOL);
    // gated 4: residual add + GemmaRMSNorm
    mat xa = mat_new(m, Ka, 0, 1), res = mat_new(m, Ka, 0, 1), ya = mat_zero(m, N, 0), ro = mat_zero(m, Ka, 0), ro2 = mat_zero(m, Ka, 0);
    vec nw = vec_new(Ka, 0.1f, 0);
    double *nrm = malloc((size_t)m * Ka * 8);
    uint16_t *rout = malloc((size_t)m * Ka * 2);
    form_addnorm(&xa, &res, &nw, m, Ka, nrm, rout);
    OK(g16f(&La, m, (g16f_args){.x = xa.d, .ldx = xa.ld, .y = ya.d, .ldy = ya.ld, .gated = 4, .z = res.d, .ldz = res.ld, .nw = nw.d, .rout = ro.d}));
    snprintf(what, sizeof what, "addnorm k%d vs fp64", bc[i]);
    lin_check(what, &La, &ya, m, nrm);
    mat_get(&ro, m);
    CHECK(!memcmp(ro.h, rout, (size_t)m * Ka * 2), "addnorm k%d: rout is the exact bf16(x + res)", bc[i]);
    mat ypa = prefill(&La, m, &xa, 3, &res, Ka, Ka, &nw, ro2.d);
    snprintf(what, sizeof what, "addnorm k%d vs prefill path", bc[i]);
    CHECK_REL(what, rel_mat(&ya, &ypa, m, N), TOL);
    free(inp); free(nrm); free(rout);
    lin_free(&L); lin_free(&La);
  }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(21);
  run_silu_pad();
  run_gnorm_sgate();
  run_addnorm();
  run_qx();
  run_pair();
  run_variants();
  return test_end();
}
