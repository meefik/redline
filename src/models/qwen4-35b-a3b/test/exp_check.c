// C test of Qwen4's routed experts in the trellis format (kernels/exp.hip: the one-row GEMV body with a slot per (token, expert); combine in moe.hip), on
// random trellis words and scales (any bit stream is a valid tensor; the code values are decoded here from the format's definition) against double references:
//   (every check below runs at 4, 5 and 6 bits, the widths a layer's experts have)
//   op_exp    gate_up (N = 1024, K = 2048) and down (N = 2048, K = 512, SiluAndMul on load): each slot against the product of the block-rotated input with the
//             dequantised weights, relative L2 error under 1.5 % (the kernel quantises the rotated input to int8 per K-slice; a layout, expert-index or mode bug gives ~1), with 1,
//             2, 4 and 16 K-slices, repeated experts, tokens sharing an input row (xdiv), a slot count that is not a multiple of 8, a single slot; the tickets left zero
//   the expert path  gate_up, down and op_combine (zero shared expert) against the whole path in double, for 1, 4 and 37 tokens
//   the prefill route  op_esort / op_eq / op_expg: every slot on its own row of a group of its expert (up to 64 rows, experts with more than one group, partial groups), the
//             ready int8 input of op_eq against a host rotation and quantisation, sampled rows against double, and the whole route against the per-slot route
//   more than 8 slots (a verify step: an expert's weights decoded once for up to 16 of its slots) bit for bit each token's 8 slots run alone, with runs of 8 slots of one expert
//             in a token and of 40 across tokens, and a K-slice of the whole K
//   inputs the ops cannot take are rejected
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

#define HID MODEL_HIDDEN
#define INTER MODEL_INTER
#define TOPK MODEL_TOPK
#define E 16
static int KB;   // the experts' bits: main runs every check at 4, 5 and 6
#define EQX (HID + HID / 32)
#define EQD (INTER + INTER / 32)

typedef struct {
  int N, K;
  uint32_t *words;   // [E][N / 256][K][bits * 8]
  float *scale;      // [E][N]
  void *dwords, *dscale;
  int8_t *v[E];      // the code values of an expert [N][K], decoded on first use
} experts;
static experts GU, DN;

static void make_experts(experts *x, int N, int K) {
  x->N = N;
  x->K = K;
  for (int e = 0; e < E; e++) free(x->v[e]), x->v[e] = NULL;   // a width's code values are not the other's
  const size_t nw = (size_t)E * (N / 256) * K * KB * 8;
  x->words = malloc(nw * 4);
  for (size_t i = 0; i < nw; i += 2) {
    const uint64_t r = test_u64();
    x->words[i] = (uint32_t)r;
    x->words[i + 1] = (uint32_t)(r >> 32);
  }
  x->scale = malloc((size_t)E * N * 4);
  for (size_t i = 0; i < (size_t)E * N; i++) x->scale[i] = 0.005f + 0.01f * (float)test_uniform();
  x->dwords = dput(x->words, nw * 4);
  x->dscale = dput(x->scale, (size_t)E * N * 4);
}

// The format: a column of a 256-row block is a circular stream of 256 * bits bits (MSB first per word); row t has the state of the 16 bits ending at bit (t + 1) * bits,
// and its value is the byte sum of ((state * ca + cb) & 0x3F3F3F3F) minus 126.
static const int8_t *code_values(experts *x, int e) {
  if (x->v[e]) return x->v[e];
  int8_t *v = x->v[e] = malloc((size_t)x->N * x->K);
  for (int rb = 0; rb < x->N / 256; rb++)
    for (int c = 0; c < x->K; c++) {
      const uint32_t *w = x->words + (((size_t)e * (x->N / 256) + (size_t)rb) * x->K + (size_t)c) * KB * 8;
      for (int t = 0; t < 256; t++) {
        const int p = (t * KB + KB - 16 + 256 * KB) % (256 * KB), wi = p >> 5;
        const uint64_t win = (uint64_t)w[wi] << 32 | w[(wi + 1) % (KB * 8)];
        const uint32_t st = (uint32_t)(win >> (64 - (p & 31) - 16)) & 0xFFFF, m = (st * (uint32_t)MODEL_MAD0 + (uint32_t)MODEL_MAD1) & 0x3F3F3F3Fu;
        v[(size_t)(rb * 256 + t) * x->K + c] = (int8_t)((int)(m & 255) + (int)((m >> 8) & 255) + (int)((m >> 16) & 255) + (int)(m >> 24) - 126);
      }
    }
  return v;
}

// 128-point Hadamard (unnormalised, natural order) of every block of 128 of n values, in place
static void fwht(double *h, int n) {
  for (int b = 0; b < n; b += 128)
    for (int k = 1; k < 128; k *= 2)
      for (int i = 0; i < 128; i += 2 * k)
        for (int j = i; j < i + k; j++) {
          const double a = h[b + j], c = h[b + j + k];
          h[b + j] = a + c;
          h[b + j + k] = a - c;
        }
}

// the product of expert e's weights with the block-rotated input row (K bf16 values), scaled per output row: the rotated basis the weights are stored in
static double *ref_slot(experts *x, int e, const double *in) {
  const int8_t *v = code_values(x, e);
  double *r = malloc((size_t)x->K * 8), *y = malloc((size_t)x->N * 8);
  memcpy(r, in, (size_t)x->K * 8);
  fwht(r, x->K);
  for (int k = 0; k < x->K; k++) r[k] /= sqrt(128.0);
  for (int n = 0; n < x->N; n++) {
    double s = 0;
    for (int k = 0; k < x->K; k++) s += r[k] * v[(size_t)n * x->K + k];
    y[n] = s * x->scale[(size_t)e * x->N + n];
  }
  free(r);
  return y;
}

static double *row_of(const uint16_t *h, int K) {
  double *r = malloc((size_t)K * 8);
  for (int k = 0; k < K; k++) r[k] = bfd(h[k]);
  return r;
}
// SiluAndMul of a [gate | up] row of 2K bf16 values, one bf16 rounding (the down projection's input)
static double *silu_row(const uint16_t *gu, int K) {
  double *r = malloc((size_t)K * 8);
  for (int k = 0; k < K; k++) r[k] = test_round_bf16(silu_d(bfd(gu[k])) * bfd(gu[K + k]));
  return r;
}

// one launch of op_exp on `slots` slots; checks the tickets are left zero; returns the device output [slots][N]
static uint16_t *run_exp(const experts *x, const uint16_t *dx, long ldx, const int *didx, int xdiv, int down, int splits, int slots) {
  uint16_t *y = dput(NULL, (size_t)(slots ? slots : 1) * x->N * 2);
  float *acc = dput(NULL, (size_t)(slots ? slots : 1) * splits * x->N * 4);
  unsigned *cnt = dput(NULL, (size_t)(slots ? slots : 1) * (x->N / 256) * 4);
  ExpArgs a = {.x = dx, .idx = didx, .words = x->dwords, .scale = x->dscale, .acc = acc, .cnt = cnt, .y = y, .ldx = ldx, .ldy = x->N, .xdiv = xdiv, .K = x->K,
               .ca = MODEL_MAD0, .cb = MODEL_MAD1, .N = x->N, .splits = splits, .slots = slots, .down = down, .bits = KB};
  MUST0(op_exp(&a));
  unsigned *c = dget(malloc((size_t)(slots ? slots : 1) * (x->N / 256) * 4), cnt, (size_t)(slots ? slots : 1) * (x->N / 256) * 4);
  size_t nz = 0;
  for (size_t i = 0; i < (size_t)slots * (x->N / 256); i++) nz += c[i] != 0;
  CHECK(!nz, "%d tickets are not left zero (slots %d, splits %d)", (int)nz, slots, splits);
  free(c);
  dev_free(acc);
  dev_free(cnt);
  return y;
}

static int *random_experts(int slots) {
  int *idx = malloc((size_t)slots * 4);
  for (int i = 0; i < slots; i++) idx[i] = (int)(test_u64() % E);
  return idx;
}

// the per-slot route on M tokens: gate_up of x (slot s reads row s / xdiv), then down of its output, against the double references of each slot
static void check(const int *idx, int M, int xdiv, int splits_up, int splits_dn, const char *what) {
  const int slots = M * xdiv;
  uint16_t *x = rand_bf16((size_t)M * HID, 2.0f), *dx = dput(x, (size_t)M * HID * 2);
  int *didx = dput(idx, (size_t)slots * 4);
  uint16_t *dy1 = run_exp(&GU, dx, HID, didx, xdiv, 0, splits_up, slots), *y1 = to_host(dy1, (size_t)slots * 2 * INTER * 2);
  uint16_t *dy2 = run_exp(&DN, dy1, 2 * INTER, didx, 1, 1, splits_dn, slots), *y2 = to_host(dy2, (size_t)slots * HID * 2);
  double e1 = 0, e2 = 0;
  for (int s = 0; s < slots; s++) {
    double *in = row_of(x + (size_t)(s / xdiv) * HID, HID), *want1 = ref_slot(&GU, idx[s], in);
    e1 = test_max(e1, rel_l2(y1 + (size_t)s * 2 * INTER, want1, 2 * INTER));
    double *sin_ = silu_row(y1 + (size_t)s * 2 * INTER, INTER), *want2 = ref_slot(&DN, idx[s], sin_);
    e2 = test_max(e2, rel_l2(y2 + (size_t)s * HID, want2, HID));
    free(in); free(want1); free(sin_); free(want2);
  }
  CHECK(e1 < 1.5e-2, "%s: gate_up max relative error %.4f", what, e1);
  CHECK(e2 < 1.5e-2, "%s: down max relative error %.4f", what, e2);
  free(x); free(y1); free(y2);
}

static void check_per_slot(void) {
  static const int splits[][2] = {{1, 1}, {2, 2}, {4, 4}, {16, 3}};
  for (int i = 0; i < 4; i++) {
    char what[96];
    snprintf(what, sizeof what, "3 tokens x 8 experts, splits %d/%d", splits[i][0], splits[i][1]);
    int *idx = random_experts(3 * TOPK);
    check(idx, 3, TOPK, splits[i][0], splits[i][1], what);
    free(idx);
  }
  const int rep[16] = {5, 5, 5, 0, 15, 5, 0, 0, 7, 7, 7, 7, 7, 7, 7, 7};
  check(rep, 2, TOPK, 4, 4, "repeated experts");
  int *idx = random_experts(13);
  check(idx, 13, 1, 2, 2, "13 slots, one token each (xdiv 1)");
  check(idx, 1, 1, 4, 4, "a single slot");
  free(idx);
}

// more than 8 slots take the verify step's kernel; every row must equal each token's 8 slots run alone through the per-slot kernel, bit for bit
static void check_verify(void) {
  const int a[24] = {7, 7, 7, 7, 7, 7, 7, 7, 5, 5, 5, 0, 15, 5, 0, 0, 3, 1, 4, 2, 9, 6, 8, 11};
  int b[48], c[64];
  for (int i = 0; i < 48; i++) b[i] = i < 40 ? ((const int[]){2, 9, 2, 2, 9, 4, 2, 2})[i % 8] : 9;
  for (int i = 0; i < 64; i++) c[i] = (int)(test_u64() % E);
  const struct { const int *idx; int n; const char *what; } cases[] = {{a, 24, "runs of 8, 4 and 3 of an expert"}, {c, 64, "8 tokens, random experts"},
                                                                    {b, 48, "40 slots of one expert across 6 tokens"}};
  static const int splits[][2] = {{4, 4}, {2, 2}, {1, 1}};
  for (int ci = 0; ci < 3; ci++) {
    const int slots = cases[ci].n, M = slots / TOPK;
    uint16_t *x = rand_bf16((size_t)M * HID, 2.0f), *dx = dput(x, (size_t)M * HID * 2);
    int *didx = dput(cases[ci].idx, (size_t)slots * 4);
    for (int si = 0; si < 3; si++) {
      const int su = splits[si][0], sd = splits[si][1];
      uint16_t *dy1 = run_exp(&GU, dx, HID, didx, TOPK, 0, su, slots), *dy2 = run_exp(&DN, dy1, 2 * INTER, didx, 1, 1, sd, slots);
      uint16_t *y1 = to_host(dy1, (size_t)slots * 2 * INTER * 2), *y2 = to_host(dy2, (size_t)slots * HID * 2);
      int bad1 = 0, bad2 = 0;
      for (int t = 0; t < M; t++) {
        uint16_t *a1 = run_exp(&GU, dx + (size_t)t * HID, HID, didx + TOPK * t, TOPK, 0, su, TOPK);
        uint16_t *a2 = run_exp(&DN, dy1 + (size_t)TOPK * t * 2 * INTER, 2 * INTER, didx + TOPK * t, 1, 1, sd, TOPK);
        uint16_t *h1 = to_host(a1, (size_t)TOPK * 2 * INTER * 2), *h2 = to_host(a2, (size_t)TOPK * HID * 2);
        bad1 += !!memcmp(h1, y1 + (size_t)TOPK * t * 2 * INTER, (size_t)TOPK * 2 * INTER * 2);
        bad2 += !!memcmp(h2, y2 + (size_t)TOPK * t * HID, (size_t)TOPK * HID * 2);
        free(h1); free(h2);
        dev_free(a1); dev_free(a2);
      }
      CHECK(!bad1, "%s, splits %d: %d of %d tokens' gate_up rows differ from the per-slot kernel", cases[ci].what, su, bad1, M);
      CHECK(!bad2, "%s, splits %d: %d of %d tokens' down rows differ from the per-slot kernel", cases[ci].what, sd, bad2, M);
      free(y1); free(y2);
    }
  }
}

// the slots of M tokens: 8 distinct experts each, and softmax weights in bf16
static void random_route(int M, int *idx, uint16_t *w) {
  for (int m = 0; m < M; m++) {
    int perm[E];
    for (int i = 0; i < E; i++) perm[i] = i;
    for (int i = 0; i < TOPK; i++) {
      const int j = i + (int)(test_u64() % (uint64_t)(E - i)), t = perm[i];
      perm[i] = perm[j];
      perm[j] = t;
      idx[m * TOPK + i] = perm[i];
    }
    double l[TOPK], s = 0;
    for (int k = 0; k < TOPK; k++) s += exp(l[k] = test_normal());
    for (int k = 0; k < TOPK; k++) w[m * TOPK + k] = test_bf16((float)(exp(l[k]) / s));
  }
}

// the zero shared expert op_combine needs: s = 0 with any gate
static uint16_t *zeros_dev(int M) { return dput(NULL, (size_t)M * HID * 2); }

static void check_path(int M) {
  int *idx = malloc((size_t)M * TOPK * 4);
  uint16_t *w = malloc((size_t)M * TOPK * 2);
  random_route(M, idx, w);
  uint16_t *x = rand_bf16((size_t)M * HID, 2.0f), *dx = dput(x, (size_t)M * HID * 2);
  int *didx = dput(idx, (size_t)M * TOPK * 4);
  uint16_t *dy1 = run_exp(&GU, dx, HID, didx, TOPK, 0, 4, M * TOPK), *dy2 = run_exp(&DN, dy1, 2 * INTER, didx, 1, 1, 4, M * TOPK), *dout = dput(NULL, (size_t)M * HID * 2);
  uint16_t *z = zeros_dev(M);
  const CombineArgs ca = {.y = dy2, .w = dput(w, (size_t)M * TOPK * 2), .out = dout, .M = M, .H = HID, .s = z, .gate = z};
  MUST0(op_combine(&ca));
  uint16_t *out = to_host(dout, (size_t)M * HID * 2);
  double worst = 0;
  const int toks[] = {0, M / 2, M - 1};   // the double chain of a few tokens: every slot's gate_up, SiluAndMul, down, and the weighted sum
  for (int ti = 0; ti < 3; ti++) {
    const int m = toks[ti];
    double *want = calloc(HID, 8), *in = row_of(x + (size_t)m * HID, HID);
    for (int k = 0; k < TOPK; k++) {
      double *g = ref_slot(&GU, idx[m * TOPK + k], in);
      uint16_t gb[2 * INTER];
      for (int i = 0; i < 2 * INTER; i++) gb[i] = test_bf16((float)g[i]);
      double *sv = silu_row(gb, INTER), *d = ref_slot(&DN, idx[m * TOPK + k], sv);
      for (int c = 0; c < HID; c++) want[c] += bfd(w[m * TOPK + k]) * d[c];
      free(g); free(sv); free(d);
    }
    worst = test_max(worst, rel_l2(out + (size_t)m * HID, want, HID));
    free(want); free(in);
  }
  CHECK(worst < 2.5e-2, "M %d: the expert path's relative error against the double chain is %.4f", M, worst);
  free(idx); free(w); free(x); free(out);
}

// the prefill route's host reference of op_eq: the 128-point Hadamard of a block per row, int8 with scale max / (127 sqrt 128)
static void quant_ref(const uint16_t *row, int K, double *q, double *s) {
  double *h = row_of(row, K);
  fwht(h, K);
  for (int b = 0; b < K / 128; b++) {
    double mx = 1e-20;
    for (int j = 0; j < 128; j++) mx = fmax(mx, fabs(h[b * 128 + j]));
    for (int j = 0; j < 128; j++) q[b * 128 + j] = rint(h[b * 128 + j] * (127 / mx));
    s[b] = mx / (127 * sqrt(128.0));
  }
  free(h);
}

typedef struct { int *pos, *ge, *gr, *gn, *rtok; int gmax; uint16_t *y1, *y2, *out; uint8_t *qx; } routed;

static routed run_grouped(const uint16_t *dx, const int *didx, const uint16_t *dw, int M) {
  const int slots = M * TOPK;
  routed r;
  r.gmax = slots / 64 + 256;
  r.pos = dput(NULL, (size_t)slots * 4);
  r.ge = dput(NULL, (size_t)r.gmax * 4);
  r.gr = dput(NULL, (size_t)r.gmax * 4);
  r.gn = dput(NULL, (size_t)r.gmax * 4);
  int *m1 = malloc((size_t)slots * 4);
  memset(m1, 0xff, (size_t)slots * 4);
  r.rtok = dput(m1, (size_t)slots * 4);
  free(m1);
  const ESortArgs es = {didx, r.pos, r.ge, r.gr, r.gn, r.rtok, slots, r.gmax};
  MUST0(op_esort(&es));
  r.qx = dput(NULL, (size_t)M * EQX);
  const EqArgs e1 = {dx, r.pos, r.qx, HID, EQX, HID, slots, 0};
  MUST0(op_eq(&e1));
  r.y1 = dput(NULL, (size_t)slots * 2 * INTER * 2);
  const ExpGArgs g1 = {r.qx, r.ge, r.gr, r.gn, r.rtok, GU.dwords, GU.dscale, r.y1, EQX, 2 * INTER, 0, 0, HID, MODEL_MAD0, MODEL_MAD1, 2 * INTER, r.gmax, KB};
  MUST0(op_expg(&g1));
  uint8_t *qd = dput(NULL, (size_t)slots * EQD);
  const EqArgs e2 = {r.y1, r.pos, qd, 2 * INTER, EQD, INTER, slots, 1};
  MUST0(op_eq(&e2));
  r.y2 = dput(NULL, (size_t)slots * HID * 2);
  const ExpGArgs g2 = {qd, r.ge, r.gr, r.gn, NULL, DN.dwords, DN.dscale, r.y2, EQD, HID, 0, 0, INTER, MODEL_MAD0, MODEL_MAD1, HID, r.gmax, KB};
  MUST0(op_expg(&g2));
  r.out = dput(NULL, (size_t)M * HID * 2);
  uint16_t *z = zeros_dev(M);
  const CombineArgs ca = {.y = r.y2, .w = dw, .out = r.out, .M = M, .H = HID, .pos = r.pos, .s = z, .gate = z};
  MUST0(op_combine(&ca));
  return r;
}

static void check_grouped(int M) {
  const int slots = M * TOPK;
  int *idx = malloc((size_t)slots * 4);
  uint16_t *w = malloc((size_t)slots * 2);
  random_route(M, idx, w);
  uint16_t *x = rand_bf16((size_t)M * HID, 2.0f), *dx = dput(x, (size_t)M * HID * 2), *dw = dput(w, (size_t)slots * 2);
  int *didx = dput(idx, (size_t)slots * 4);
  routed r = run_grouped(dx, didx, dw, M);
  int *pos = to_host(r.pos, (size_t)slots * 4), *ge = to_host(r.ge, (size_t)r.gmax * 4), *gr = to_host(r.gr, (size_t)r.gmax * 4), *gn = to_host(r.gn, (size_t)r.gmax * 4),
      *rtok = to_host(r.rtok, (size_t)slots * 4);
  char *seen = calloc((size_t)slots, 1);
  int dup = 0;
  for (int s = 0; s < slots; s++) {
    dup += pos[s] < 0 || pos[s] >= slots || seen[pos[s]];
    if (pos[s] >= 0 && pos[s] < slots) seen[pos[s]] = 1;
  }
  if (!CHECK(!dup, "M %d: the slots must fill rows 0 .. %d once each (%d bad)", M, slots - 1, dup)) return;
  int *owner = calloc((size_t)slots, 4), covered = 0, ngroups = 0, big = 0, partial = 0, per_expert[E] = {0};
  for (int g = 0; g < r.gmax; g++) {
    if (gn[g] <= 0) continue;
    ngroups++;
    covered += gn[g];
    big |= gn[g] > 64 || gn[g] < 0;
    partial |= gn[g] % 16 != 0;
    per_expert[ge[g]]++;
    for (int i = 0; i < gn[g] && gr[g] + i < slots; i++) owner[gr[g] + i] = ge[g];
  }
  CHECK(covered == slots && !big, "M %d: the groups cover %d of %d slots (a group over 64 rows: %d)", M, covered, slots, big);
  int wrong = 0, wrong_tok = 0;
  for (int s = 0; s < slots; s++) {
    wrong += owner[pos[s]] != idx[s];
    wrong_tok += rtok[pos[s]] != s / TOPK;
  }
  CHECK(!wrong, "M %d: %d slots sit in a group of another expert", M, wrong);
  CHECK(!wrong_tok, "M %d: %d rows name the wrong token", M, wrong_tok);
  if (M == 700) {
    int maxg = 0;
    for (int e = 0; e < E; e++) maxg = per_expert[e] > maxg ? per_expert[e] : maxg;
    CHECK(maxg > 1 && partial, "M %d: the case needs an expert with more than one group (%d) and a partial tile (%d)", M, maxg, partial);
  }
  // op_eq's ready input: int8 codes within one step of the host's (the butterfly sums in f32), scales to f32 rounding
  uint8_t *qx = to_host(r.qx, (size_t)M * EQX);
  double *q = malloc(HID * 8), *s = malloc(HID / 128 * 8);
  int far = 0;
  double serr = 0;
  for (int m = 0; m < M; m++) {
    quant_ref(x + (size_t)m * HID, HID, q, s);
    float sc[HID / 128];
    memcpy(sc, qx + (size_t)m * EQX + HID, HID / 32);
    for (int k = 0; k < HID; k++) far += fabs((double)(int8_t)qx[(size_t)m * EQX + k] - q[k]) > 1;
    for (int b = 0; b < HID / 128; b++) serr = test_max(serr, fabs(sc[b] - s[b]) / s[b]);
  }
  CHECK(!far && serr < 1e-5, "M %d: op_eq: %d codes more than one step from the host's, scales differ by %.2g", M, far, serr);
  // sampled slots against double
  uint16_t *y1 = to_host(r.y1, (size_t)slots * 2 * INTER * 2), *y2 = to_host(r.y2, (size_t)slots * HID * 2);
  double e1 = 0, e2 = 0;
  for (int sl = 0; sl < slots; sl += slots / 80 > 1 ? slots / 80 : 1) {
    double *in = row_of(x + (size_t)(sl / TOPK) * HID, HID), *want1 = ref_slot(&GU, idx[sl], in);
    e1 = test_max(e1, rel_l2(y1 + (size_t)pos[sl] * 2 * INTER, want1, 2 * INTER));
    double *sv = silu_row(y1 + (size_t)pos[sl] * 2 * INTER, INTER), *want2 = ref_slot(&DN, idx[sl], sv);
    e2 = test_max(e2, rel_l2(y2 + (size_t)pos[sl] * HID, want2, HID));
    free(in); free(want1); free(sv); free(want2);
  }
  CHECK(e1 < 1.5e-2 && e2 < 1.5e-2, "M %d: grouped gate_up %.4f and down %.4f against double", M, e1, e2);
  // the whole route against the per-slot route (both quantise the input: they agree to the quantisation, not bit for bit)
  uint16_t *g1 = run_exp(&GU, dx, HID, didx, TOPK, 0, 4, slots), *g2 = run_exp(&DN, g1, 2 * INTER, didx, 1, 1, 4, slots), *gout = dput(NULL, (size_t)M * HID * 2);
  uint16_t *z = zeros_dev(M);
  const CombineArgs ca = {.y = g2, .w = dw, .out = gout, .M = M, .H = HID, .s = z, .gate = z};
  MUST0(op_combine(&ca));
  uint16_t *out = to_host(r.out, (size_t)M * HID * 2), *want = to_host(gout, (size_t)M * HID * 2);
  double *wd = malloc((size_t)M * HID * 8);
  for (size_t i = 0; i < (size_t)M * HID; i++) wd[i] = bfd(want[i]);
  const double e = rel_l2(out, wd, (size_t)M * HID);
  CHECK(e < 2.5e-2, "M %d (%d groups): the whole grouped route differs from the per-slot route by %.4f", M, ngroups, e);
  free(idx); free(w); free(x); free(pos); free(ge); free(gr); free(gn); free(rtok); free(seen); free(owner); free(qx); free(q); free(s); free(y1); free(y2); free(out); free(want); free(wd);
}

// every op on each of the inputs it must refuse
#define REJECT(op, arr, n) for (int i_ = 0; i_ < (n); i_++) CHECK(op(&arr[i_]) == -1, #op " rejection %d", i_)

static void check_rejections(void) {
  int *i0 = dput(NULL, 8 * 4), *r0 = dput(NULL, 8 * 4), *g0 = dput(NULL, 260 * 4);
  uint8_t *q0 = dput(NULL, 8 * EQX);
  uint16_t *x0 = dput(NULL, HID * 2), *y0 = dput(NULL, (size_t)8 * 2 * INTER * 2);
  const ESortArgs es = {i0, r0, g0, g0, g0, r0, 8, 256};
  CHECK(op_esort(&es) == 0, "op_esort of 8 slots");
  ESortArgs bad_es[4];
  for (int i = 0; i < 4; i++) bad_es[i] = es;
  bad_es[0].g_max = 255;   // a group table shorter than slots / 64 + 256
  bad_es[1].g_rows = NULL;
  bad_es[2].rtok = NULL;
  bad_es[3].slots = -1;
  REJECT(op_esort, bad_es, 4);

  const EqArgs eq = {x0, i0, q0, HID, EQX, HID, 8, 0};
  CHECK(op_eq(&eq) == 0, "op_eq of 8 slots");
  EqArgs bad_eq[10];
  for (int i = 0; i < 10; i++) bad_eq[i] = eq;
  bad_eq[0].K = HID + 64;
  bad_eq[1].K = 4096, bad_eq[1].ldx = 4096, bad_eq[1].ldq = 4096 + 128;   // past the 2,048 columns a block holds
  bad_eq[2].ldq = EQX - 4;
  bad_eq[3].down = 1;   // gate_up's ldx is not a down input's 2 K
  bad_eq[4].down = 2;
  bad_eq[5].ldx = HID + 2;
  bad_eq[6].slots = -1;
  bad_eq[7].slots = 12;   // gate_up: a multiple of 8
  bad_eq[8].x = (const uint16_t *)((const char *)x0 + 2);
  bad_eq[9].q = NULL;
  REJECT(op_eq, bad_eq, 10);

  const ExpGArgs eg = {q0, g0, g0, g0, NULL, GU.dwords, GU.dscale, y0, EQX, 2 * INTER, 0, 0, HID, MODEL_MAD0, MODEL_MAD1, 2 * INTER, 4, KB};
  dev_sync();
  dev_memset(g0, 0, 260 * 4);   // op_esort above wrote into the tables: all groups empty
  CHECK(op_expg(&eg) == 0, "op_expg with empty groups");
  ExpGArgs bad_eg[11];
  for (int i = 0; i < 11; i++) bad_eg[i] = eg;
  bad_eg[0].N = 2 * INTER + 128;
  bad_eg[1].K = HID + 64;
  bad_eg[2].ldq = EQX - 16;
  bad_eg[3].ldq = EQX + 4;
  bad_eg[4].ldy = 2 * INTER - 8;
  bad_eg[5].ldy = 2 * INTER + 4;
  bad_eg[6].groups = -1;
  bad_eg[7].q = (const uint8_t *)q0 + 8;
  bad_eg[8].y = (uint16_t *)((char *)y0 + 8);
  bad_eg[9].bits = 7;   // a width the kernels are not instantiated at
  bad_eg[10].bits = 0;
  REJECT(op_expg, bad_eg, 11);

  uint16_t *dx = dput(NULL, 2 * HID * 2), *dy = dput(NULL, (size_t)8 * 2 * INTER * 2);
  float *acc = dput(NULL, (size_t)8 * 4 * 2 * INTER * 4);
  unsigned *cnt = dput(NULL, 8 * 4 * 4);
  const ExpArgs ex = {.x = dx, .idx = i0, .words = GU.dwords, .scale = GU.dscale, .acc = acc, .cnt = cnt, .y = dy, .ldx = HID, .ldy = 2 * INTER, .xdiv = 8, .K = HID,
                      .ca = MODEL_MAD0, .cb = MODEL_MAD1, .N = 2 * INTER, .splits = 2, .slots = 8, .down = 0, .bits = KB};
  CHECK(op_exp(&ex) == 0, "op_exp of 8 slots");
  ExpArgs bad_ex[15];
  for (int i = 0; i < 15; i++) bad_ex[i] = ex;
  bad_ex[0].N = 2 * INTER + 128;
  bad_ex[1].K = HID + 64;
  bad_ex[2].xdiv = 0;
  bad_ex[3].splits = 0;
  bad_ex[4].splits = 33;
  bad_ex[5].down = 2;
  bad_ex[6].ldy = 2 * INTER - 1;
  bad_ex[7].ldx = HID + 2;
  bad_ex[8].ldx = HID - 4;
  bad_ex[9].down = 1;   // a down input's ldx is 2 K
  bad_ex[10].slots = -1;
  bad_ex[11].K = 2 * HID, bad_ex[11].ldx = 2 * HID, bad_ex[11].splits = 1, bad_ex[11].slots = 16;   // a verify step's K-slice past the 2,048 columns its kernel holds
  bad_ex[12].x = (const uint16_t *)((const char *)dx + 2);
  bad_ex[13].bits = 7;
  bad_ex[14].bits = 3;
  REJECT(op_exp, bad_ex, 15);
  ExpArgs none = ex;
  none.slots = 0;
  CHECK(op_exp(&none) == 0, "op_exp of no slots");
  dev_sync();
}

int main(void) {
  if (dev_init()) return test_skip("no GPU");
  test_seed(5);
  for (KB = 4; KB <= 6; KB++) {
    make_experts(&GU, 2 * INTER, HID);
    make_experts(&DN, HID, INTER);
    check_per_slot();
    check_verify();
    static const int paths[] = {1, 4, 37};
    for (int i = 0; i < 3; i++) check_path(paths[i]);
    static const int grouped[] = {33, 130, 700};
    for (int i = 0; i < 3; i++) check_grouped(grouped[i]);
    check_rejections();
  }
  return test_end();
}
