// op_rotq (kernels/rotq.hip): the prefill activation rotation (128-point normalised Hadamard per block, optional +-1 signs) with per-row int8
// quantisation, and four of its prologues that form the input on load: 1 attention gate, 2 SiluAndMul, 3 residual add + GemmaRMSNorm, 4 RMSNormGated per
// 128-column group. The plain rotation is held to a double-precision definition; a prologue is held to the plain rotation of the input it replaces, formed
// on the host in double and rounded to bf16 (the device forms it in fp32, so a rounding tie may fall the other way: a few q one step off, never more).
#include "dev_test.h"
#include "tq.h"

#define EPS 1e-6f

typedef struct {
  const uint16_t *x, *z, *nw;   // device
  uint16_t *rout, *xno;         // device
  const float *d;               // device signs, or NULL
  long sx, sz;
  int M, K, zgrp, zgst, gm;
  int8_t *q;                    // results on the host: M * K, M
  float *sc;
} rq;

static int rotq(rq *a) {
  const size_t m = a->M > 0 ? (size_t)a->M : 1;
  int8_t *dq = dput(NULL, m * a->K);
  float *dsc = dput(NULL, m * 4);
  const int rc = op_rotq(a->x, a->sx, a->d, (float)(1 / sqrt(128.0)), dq, dsc, a->M, a->K, a->z, a->sz, a->zgrp, a->zgst, a->gm, a->nw, EPS, a->rout, a->xno);
  a->q = malloc(m * a->K);
  a->sc = malloc(m * 4);
  dget(a->q, dq, m * a->K);
  dget(a->sc, dsc, m * 4);
  dev_free(dq);
  dev_free(dsc);
  return rc;
}
static void rq_free(rq *a) { free(a->q); free(a->sc); }

static float *rand_signs(int K) {
  float *s = malloc((size_t)K * 4);
  for (int i = 0; i < K; i++) s[i] = test_u64() & 1 ? 1.f : -1.f;
  return s;
}

// the rotation of one row in double: hs * H (d * x) per 128-column block (Sylvester order)
static void rotate_row(const double *x, const float *d, int K, double *y) {
  for (int b = 0; b < K; b += 128) {
    double *t = y + b;
    for (int i = 0; i < 128; i++) t[i] = x[b + i] * (d ? d[b + i] : 1.f);
    for (int h = 1; h < 128; h <<= 1)
      for (int i = 0; i < 128; i++)
        if (!(i & h)) { const double u = t[i], v = t[i + h]; t[i] = u + v; t[i + h] = u - v; }
    for (int i = 0; i < 128; i++) t[i] /= sqrt(128.0);
  }
}

// mode 0: scale and int8 rows against the double definition
static void plain_case(int M, int K, const float *dh, const float *dd, const uint16_t *xh, const uint16_t *dx) {
  rq a = {.x = dx, .sx = K, .d = dd, .M = M, .K = K};
  if (!CHECK(rotq(&a) == 0, "rotq M=%d K=%d", M, K)) return;
  double *x = malloc((size_t)K * 8), *y = malloc((size_t)K * 8);
  double worst_sc = 0, worst_q = 0;
  int all127 = 1;
  for (int m = 0; m < M; m++) {
    for (int c = 0; c < K; c++) x[c] = bfd(xh[(size_t)m * K + c]);
    rotate_row(x, dh, K, y);
    double amax = 0;
    int qmax = 0;
    for (int c = 0; c < K; c++) amax = fmax(amax, fabs(y[c]));
    const double sc = amax / 127;
    worst_sc = test_max(worst_sc, fabs(a.sc[m] - sc) / sc);
    for (int c = 0; c < K; c++) {
      const int q = a.q[(size_t)m * K + c];
      worst_q = test_max(worst_q, fabs(q - y[c] / sc));
      qmax = abs(q) > qmax ? abs(q) : qmax;
    }
    all127 &= qmax == 127;
  }
  CHECK(worst_sc < 2e-6, "M=%d K=%d signs=%d: scale rel error %.2e", M, K, dh != NULL, worst_sc);
  CHECK(worst_q <= 0.5 + 2e-3, "M=%d K=%d signs=%d: q within %.4f of y / sc", M, K, dh != NULL, worst_q);
  CHECK(all127, "M=%d K=%d signs=%d: every row reaches |q| = 127", M, K, dh != NULL);
  free(x); free(y);
  rq_free(&a);
}

// the q of a prologue run against those of the plain rotation of its formed input: |dq| <= max_dq, at most max_frac of them different, scales within sc_rtol
static void same_rows(const char *what, const rq *p, const rq *f, double sc_rtol, int max_dq, double max_frac) {
  size_t diff = 0;
  int dq = 0;
  double sc = 0;
  for (size_t i = 0; i < (size_t)f->M * f->K; i++) {
    const int e = abs(p->q[i] - f->q[i]);
    diff += e != 0;
    dq = e > dq ? e : dq;
  }
  for (int m = 0; m < f->M; m++) sc = test_max(sc, fabs(p->sc[m] - f->sc[m]) / p->sc[m]);
  const double frac = (double)diff / ((double)f->M * f->K);
  CHECK(dq <= max_dq && frac <= max_frac, "%s: q differs on %.2e of the elements by up to %d (limit %.0e, %d)", what, frac, dq, max_frac, max_dq);
  CHECK(sc <= sc_rtol, "%s: scales differ by %.2e (limit %.0e)", what, sc, sc_rtol);
}

// signs on the device (and their host copy) when on
static const float *signs(int K, int on, float **host) {
  *host = on ? rand_signs(K) : NULL;
  return on ? dput(*host, (size_t)K * 4) : NULL;
}

// the plain rotation of host bf16 rows, as run by the device
static rq plain_of(const uint16_t *h, int M, int K, const float *d_dev) {
  uint16_t *dh = dput(h, (size_t)M * K * 2);
  rq p = {.x = dh, .sx = K, .d = d_dev, .M = M, .K = K};
  if (rotq(&p)) { printf("  FAILED: plain rotq\n"); exit(TEST_FAIL); }
  dev_free(dh);
  return p;
}

// modes 1 and 2: gate with a separate tensor (layout 0) or the gate halves of [q | gate] rows (layout 1); SiluAndMul on a row-strided [gate | up] view (layout 2)
static void elementwise_case(int layout, int M, int K, int on) {
  const int hd = 256;
  const long sz = layout == 0 ? K : layout == 1 ? 2 * K + 2048 : 2 * K + 96;
  const size_t n = (size_t)M * K;
  float *dh;
  const float *dsg = signs(K, on, &dh);
  uint16_t *x = rand_bf16(n, 2), *w = rand_bf16((size_t)M * sz, 3), *form = malloc(n * 2);
  uint16_t *dx = dput(x, n * 2), *dw = dput(w, (size_t)M * sz * 2);
  rq f = {.x = dx, .sx = K, .z = dw, .sz = sz, .d = dsg, .M = M, .K = K, .gm = layout == 2 ? 2 : 1, .zgrp = K, .zgst = K};
  if (layout == 1) { f.zgrp = hd; f.zgst = 2 * hd; f.z = dw + hd; }
  if (layout == 2) {   // x is the gate half of the strided view, z its up half; the view starts 32 elements in
    f.x = dw + 32;
    f.sx = sz;
    f.z = dw + 32 + K;
  }
  for (int m = 0; m < M; m++)
    for (int c = 0; c < K; c++) {
      const size_t i = (size_t)m * K + c;
      if (layout == 2) {
        const double g = bfd(w[(size_t)m * sz + 32 + c]), up = bfd(w[(size_t)m * sz + 32 + K + c]);
        form[i] = test_bf16((float)(g / (1 + exp(-g)) * up));
      } else {
        const long zc = layout == 0 ? c : (c / hd) * 2 * hd + hd + c % hd;
        form[i] = test_bf16((float)(bfd(x[i]) * bfd(test_bf16((float)(1 / (1 + exp(-bfd(w[(size_t)m * sz + zc]))))))));   // x * bf16(sigmoid(g)), gated.h's rule
      }
    }
  char what[96];
  snprintf(what, sizeof what, "%s M=%d K=%d signs=%d", layout == 0 ? "gate" : layout == 1 ? "gate in [q | gate]" : "silu", M, K, on);
  if (CHECK(rotq(&f) == 0, "%s: rotq", what)) {
    rq p = plain_of(form, M, K, dsg);
    same_rows(what, &p, &f, 2e-6, 1, 1e-5);
    rq_free(&f); rq_free(&p);
  }
  dev_free(dx); dev_free(dw);
  if (dsg) dev_free((void *)dsg);
  free(dh); free(x); free(w); free(form);
}

// mode 3: residual add + GemmaRMSNorm, x a padded view (a down_proj output), with and without the normed row stored
static void addnorm_case(int M, int K, int on) {
  const int ldx = K + 64;
  const size_t n = (size_t)M * K;
  float *dh;
  const float *dsg = signs(K, on, &dh);
  uint16_t *xp = rand_bf16((size_t)M * ldx, 2), *res = rand_bf16(n, 4), *nw = rand_bf16(K, 0.1f);
  uint16_t *ro = malloc(n * 2), *xn = malloc(n * 2), *ro2 = malloc(n * 2);
  uint16_t *dx = dput(xp, (size_t)M * ldx * 2), *dz = dput(res, n * 2), *dnw = dput(nw, (size_t)K * 2), *drout = dput(NULL, n * 2), *dxno = dput(NULL, n * 2);
  rq f = {.x = dx, .sx = ldx, .z = dz, .sz = K, .zgrp = K, .zgst = K, .gm = 3, .nw = dnw, .rout = drout, .xno = dxno, .d = dsg, .M = M, .K = K};
  if (CHECK(rotq(&f) == 0, "addnorm M=%d: rotq", M)) {
    dget(ro, drout, n * 2);
    dget(xn, dxno, n * 2);
    size_t bad_ro = 0, off = 0;
    double worst = 0, *t = malloc((size_t)K * 8);
    for (int m = 0; m < M; m++) {
      double ss = 0;
      for (int c = 0; c < K; c++) {
        const float s = test_f32_of_bf16(xp[(size_t)m * ldx + c]) + test_f32_of_bf16(res[(size_t)m * K + c]);
        t[c] = s;
        ss += (double)s * s;
        bad_ro += ro[(size_t)m * K + c] != test_bf16(s);
      }
      const double r = 1 / sqrt(ss / K + EPS);
      for (int c = 0; c < K; c++) {
        const double exact = t[c] * r * (bfd(nw[c]) + 1);
        int e;
        frexp(exact, &e);
        const double ulp = ldexp(1, e - 8), err = fabs(bfd(xn[(size_t)m * K + c]) - exact);
        worst = test_max(worst, err / (0.5 * ulp * (1 + 1e-4) + 1e-6 * fabs(exact) + 1e-30));
        off += xn[(size_t)m * K + c] != test_bf16((float)exact);
      }
    }
    free(t);
    CHECK(bad_ro == 0, "addnorm M=%d signs=%d: %zu of %zu residual values differ from bf16(x + res)", M, on, bad_ro, n);
    CHECK(worst <= 1, "addnorm M=%d signs=%d: normed row at %.3f of its half-ulp bound", M, on, worst);
    CHECK(off < n / 100, "addnorm M=%d signs=%d: %zu of %zu normed values not the correctly rounded one", M, on, off, n);
    // the int8 rows are those of the normed row the kernel stores
    rq p = plain_of(xn, M, K, dsg);
    same_rows("addnorm: rows of the stored normed row", &p, &f, 0, 0, 0);
    rq_free(&p);
    // without xno: the same rows and residual
    rq g = f;
    uint16_t *drout2 = dput(NULL, n * 2);
    g.xno = NULL;
    g.rout = drout2;
    if (CHECK(rotq(&g) == 0, "addnorm without xno: rotq")) {
      dget(ro2, drout2, n * 2);
      CHECK(!memcmp(g.q, f.q, n) && !memcmp(g.sc, f.sc, (size_t)M * 4) && !memcmp(ro2, ro, n * 2), "addnorm M=%d: the same without xno", M);
      rq_free(&g);
    }
    dev_free(drout2);
    rq_free(&f);
  }
  dev_free(dx); dev_free(dz); dev_free(dnw); dev_free(drout); dev_free(dxno);
  if (dsg) dev_free((void *)dsg);
  free(dh); free(xp); free(res); free(nw); free(ro); free(xn); free(ro2);
}

// mode 4: RMSNormGated per 128-column group, z read in place from rows twice as wide
static void gnorm_case(int M, int K, int on) {
  const long sz = 2 * K + 256;
  float *dh;
  const float *dsg = signs(K, on, &dh);
  uint16_t *x = rand_bf16((size_t)M * K, 0.3f), *zw = rand_bf16((size_t)M * sz, 2), nw[128], *form = malloc((size_t)M * K * 2);
  for (int i = 0; i < 128; i++) nw[i] = test_bf16((float)(test_uniform() + 0.5));
  uint16_t *dx = dput(x, (size_t)M * K * 2), *dz = dput(zw, (size_t)M * sz * 2), *dnw = dput(nw, sizeof nw);
  rq f = {.x = dx, .sx = K, .z = dz + 128, .sz = sz, .zgrp = K, .zgst = K, .gm = 4, .nw = dnw, .d = dsg, .M = M, .K = K};
  for (int m = 0; m < M; m++)
    for (int g = 0; g < K; g += 128) {
      double ss = 0;
      for (int i = 0; i < 128; i++) ss += bfd(x[(size_t)m * K + g + i]) * bfd(x[(size_t)m * K + g + i]);
      const double r = 1 / sqrt(ss / 128 + EPS);
      for (int i = 0; i < 128; i++) {
        const double z = bfd(zw[(size_t)m * sz + 128 + g + i]);
        const double t = bfd(test_bf16((float)(bfd(nw[i]) * bfd(test_bf16((float)(bfd(x[(size_t)m * K + g + i]) * r))))));   // gated.h's rule: bf16 between the ops
        form[(size_t)m * K + g + i] = test_bf16((float)(t * (z / (1 + exp(-z)))));
      }
    }
  char what[64];
  snprintf(what, sizeof what, "gated norm M=%d K=%d signs=%d", M, K, on);
  if (CHECK(rotq(&f) == 0, "%s: rotq", what)) {
    rq p = plain_of(form, M, K, dsg);
    same_rows(what, &p, &f, 4e-3, 1, 2e-4);
    rq_free(&f); rq_free(&p);
  }
  dev_free(dx); dev_free(dz); dev_free(dnw);
  if (dsg) dev_free((void *)dsg);
  free(dh); free(x); free(zw); free(form);
}

static void bad_arguments(void) {
  const int K = 1024, M = 8;
  float *dh;
  const float *d = signs(K, 1, &dh);
  uint16_t *xb = dput(NULL, (size_t)M * K * 2 + 64), *zb = dput(NULL, (size_t)M * (K + 8) * 2 + 64), *nw = dput(NULL, K * 2 + 64), *ro = dput(NULL, (size_t)M * K * 2 + 64);
  const rq base = {.x = xb, .sx = K, .d = d, .M = M, .K = K, .z = zb, .sz = K + 8, .zgrp = K, .zgst = K, .gm = 1};
  struct { const char *what; rq a; } cases[] = {
    {"K % 128", base}, {"K > 33792", base}, {"M <= 0", base}, {"z not 8-byte aligned", base}, {"zgrp % 4", base}, {"zgst % 4", base}, {"stride of z % 4", base},
    {"zgrp = 0", base}, {"add + norm without rout", base}, {"add + norm without nw", base}, {"unaligned xno", base}, {"unaligned nw (add + norm)", base},
    {"gated norm without nw", base}, {"unaligned nw (gated norm)", base},
  };
  cases[0].a.K = 1000;
  cases[1].a.K = 33920; cases[1].a.M = 1; cases[1].a.z = NULL; cases[1].a.d = NULL;
  cases[2].a.M = 0;
  cases[3].a.z = zb + 1;
  cases[4].a.zgrp = K - 2;
  cases[5].a.zgst = K + 2;
  cases[6].a.sz = K + 2;
  cases[7].a.zgrp = 0;
  cases[8].a.gm = 3; cases[8].a.nw = nw; cases[8].a.rout = NULL;
  cases[9].a.gm = 3; cases[9].a.nw = NULL; cases[9].a.rout = ro;
  cases[10].a.gm = 3; cases[10].a.nw = nw; cases[10].a.rout = ro; cases[10].a.xno = ro + 1;
  cases[11].a.gm = 3; cases[11].a.nw = nw + 1; cases[11].a.rout = ro;
  cases[12].a.gm = 4; cases[12].a.nw = NULL;
  cases[13].a.gm = 4; cases[13].a.nw = nw + 1;
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
    const int rc = rotq(&cases[i].a);
    CHECK(rc < 0, "bad argument (%s) returns %d", cases[i].what, rc);
    rq_free(&cases[i].a);
  }
  rq ok = base;
  const int rc = rotq(&ok);
  CHECK(rc == 0, "the valid gated call returns %d", rc);
  rq_free(&ok);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(11);
  // mode 0: K in every blocks-per-wave bucket, signs on and off
  static const int Ks[] = {128, 1024, 2048, 4096, 5120, 8192, 12288, 17408, 24576, 25600, 32768, 33280, 33792}, Ms[] = {1, 7, 100};
  for (size_t ki = 0; ki < sizeof Ks / sizeof *Ks; ki++) {
    const int K = Ks[ki];
    float *dh;
    const float *dd = signs(K, 1, &dh);
    for (size_t mi = 0; mi < (K <= 5120 ? 3u : 2u); mi++) {
      const int M = Ms[mi];
      uint16_t *x = rand_bf16((size_t)M * K, 2), *dx = dput(x, (size_t)M * K * 2);
      plain_case(M, K, dh, dd, x, dx);
      plain_case(M, K, NULL, NULL, x, dx);
      dev_free(dx);
      free(x);
    }
    dev_free((void *)dd);
    free(dh);
  }
  {   // an all-zero row quantises to zeros with a tiny finite scale
    uint16_t z[3 * 256] = {0};
    uint16_t *dz = dput(z, sizeof z);
    rq a = {.x = dz, .sx = 256, .M = 3, .K = 256};
    REQUIRE(rotq(&a) == 0, "zero rows");
    int nz = 0, fin = 1;
    for (int i = 0; i < 3 * 256; i++) nz |= a.q[i] != 0;
    for (int m = 0; m < 3; m++) fin &= isfinite(a.sc[m]) && a.sc[m] > 0;
    CHECK(!nz && fin, "an all-zero row gives q = 0 and a finite scale");
    rq_free(&a);
    dev_free(dz);
  }
  // modes 1 and 2, signs on and off
  for (int on = 1; on >= 0; on--) {
    static const int Mg[] = {17, 1000, 2051}, Ms2[] = {17, 1000}, Kv[] = {5120, 17408};
    for (int i = 0; i < 3; i++) { elementwise_case(0, Mg[i], 6144, on); elementwise_case(1, Mg[i], 6144, on); }
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 2; j++) elementwise_case(2, Ms2[i], Kv[j], on);
  }
  // modes 3 and 4
  for (int on = 1; on >= 0; on--)
    for (int i = 0; i < 3; i++) {
      static const int Mn[] = {17, 1000, 2051};
      addnorm_case(Mn[i], 5120, on);
      gnorm_case(Mn[i], 6144, on);
    }
  // every prologue in every blocks-per-wave bucket: the kernel is instantiated per (bucket, mode)
  for (size_t ki = 1; ki < sizeof Ks / sizeof *Ks; ki++) {
    const int K = Ks[ki], on = (int)ki & 1;
    elementwise_case(0, 9, K, on);
    elementwise_case(1, 9, K, on);
    elementwise_case(2, 9, K, on);
    addnorm_case(9, K, on);
    gnorm_case(9, K, on);
  }
  bad_arguments();
  return test_end();
}
