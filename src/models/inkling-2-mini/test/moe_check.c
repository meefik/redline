// Inkling's MoE kernels: the routing (kernels/moe.hip: op_moe_topk) and the routed experts on trellis weights (kernels/texp.hip: op_xv, op_xsort, op_xq, op_xg, op_xcomb)
// against float64 references of the mathematics, with the model's shapes (128 experts of width 1152, 8 per token), at 4 bits (NVFP4's layers), 3 and 5 (widths the search may give them) and 6 (MXFP8's).
//   routing: the 8 largest sigmoid(logit) + bias in order (ties to the lower expert), weights = scores over their sum times the scale;
//   experts: random trellis words and scales (any bit stream is a valid tensor; the code values are decoded here from the format's definition): the whole path (gate_up, the
//     activation tanh(g/4) 4 sigmoid(g) tanh(u/25) 25 of the bf16 gate and up, down, the routing-weighted sum) against the double chain for sampled tokens, within the
//     int8 input's error; the sort's contract; and a token's bits are the same whatever the others are: the decode launch (up to 16 tokens) against the prefill route.
#include <stdlib.h>
#include <string.h>

#include "model_test.h"
#include "ops.h"

#define H MODEL_HIDDEN
#define I MODEL_INTER
#define E MODEL_EXPERTS
#define TK MODEL_TOPK
#define NS 16   // the experts that have weights
#define EQX 2384
#define EQD 1200
#define MUST0(call) do { const int rc_ = (call); if (rc_) { printf("  FAILED line %d: %s returned %d\n", __LINE__, #call, rc_); exit(TEST_FAIL); } } while (0)
static inline void *to_host(const void *d, size_t bytes) { return dget(malloc(bytes), d, bytes); }

// ---------------------------------------------------------------------------------------------------------------- routing
static void routing(void) {
  const int M = 300;
  float *logits = malloc((size_t)M * E * 4), bias[E], zero[E] = {0};
  for (size_t i = 0; i < (size_t)M * E; i++) logits[i] = 2 * test_normal();
  for (int e = 0; e < E; e++) bias[e] = 0.2f * test_normal();
  // row 1: all scores equal (the ties go to the lowest experts); row 2: four tied maxima and four tied seconds (experts 31 63 95 127, then 30 62 94 126)
  for (int e = 0; e < E; e++) logits[E + e] = 0.5f, logits[2 * E + e] = 0.1f * (float)(e % 32);
  const float *biases[2] = {bias, zero};
  for (int b = 0; b < 2; b++) {
    TopkArgs a = {dput(logits, (size_t)M * E * 4), dput(biases[b], sizeof bias), dput(NULL, (size_t)M * TK * 4), dput(NULL, (size_t)M * TK * 4), MODEL_ROUTE_SCALE, M};
    if (!CHECK(op_moe_topk(&a) == 0, "op_moe_topk")) return;
    int *idx = dget(malloc((size_t)M * TK * 4), a.idx, (size_t)M * TK * 4), bad = 0;
    float *w = dget(malloc((size_t)M * TK * 4), a.w, (size_t)M * TK * 4);
    double *want_w = malloc((size_t)M * TK * 8);
    for (int m = 0; m < M; m++) {
      double key[E], s[E], sum = 0;
      char taken[E] = {0};
      for (int e = 0; e < E; e++) s[e] = 1 / (1 + exp(-(double)logits[(size_t)m * E + e])), key[e] = s[e] + (double)biases[b][e];
      int want[TK];
      for (int j = 0; j < TK; j++) {
        int best = -1;
        for (int e = 0; e < E; e++)
          if (!taken[e] && (best < 0 || key[e] > key[best])) best = e;
        taken[best] = 1, want[j] = best, sum += s[best];
      }
      for (int j = 0; j < TK; j++) bad += idx[m * TK + j] != want[j], want_w[m * TK + j] = s[want[j]] / (sum + 1e-20) * MODEL_ROUTE_SCALE;
    }
    CHECK(!bad, "routing %s bias: %d of %d chosen experts differ from the 8 largest scores in order", b ? "without" : "with", bad, M * TK);
    char what[64];
    snprintf(what, sizeof what, "routing weights %s bias", b ? "without" : "with");
    test_close(what, w, want_w, (size_t)M * TK, 1e-6, 1e-5);
  }
}

// ---------------------------------------------------------------------------------------------------------------- experts
typedef struct {
  int N, C, bits;
  uint32_t *words;   // [NS][N / 256][C][8 bits]
  float *scale;      // [NS][N]
  void *dwords, *dscale;
  int8_t *v[NS];     // the code values of an expert [N][C], decoded on first use
} proj;

static void make_proj(proj *p, int N, int C, int bits) {
  p->N = N, p->C = C, p->bits = bits;
  const size_t nw = (size_t)NS * (N / 256) * C * bits * 8;
  p->words = malloc(nw * 4);
  for (size_t i = 0; i < nw; i += 2) {
    const uint64_t r = test_u64();
    p->words[i] = (uint32_t)r, p->words[i + 1] = (uint32_t)(r >> 32);
  }
  p->scale = malloc((size_t)NS * N * 4);
  for (size_t i = 0; i < (size_t)NS * N; i++) p->scale[i] = 0.005f + 0.01f * (float)test_uniform();
  p->dwords = dput(p->words, nw * 4);
  p->dscale = dput(p->scale, (size_t)NS * N * 4);
  memset(p->v, 0, sizeof p->v);
}

// A column of a 256-row block is a circular stream of 256 bits bits (MSB first per word); row t's state is the 16 bits ending at bit (t + 1) bits, its value the byte sum of
// ((state * ca + cb) & 0x3F3F3F3F) minus 126.
static const int8_t *code_values(proj *p, int s) {
  if (p->v[s]) return p->v[s];
  const int B = p->bits;
  int8_t *v = p->v[s] = malloc((size_t)p->N * p->C);
  for (int rb = 0; rb < p->N / 256; rb++)
    for (int c = 0; c < p->C; c++) {
      const uint32_t *w = p->words + (((size_t)s * (p->N / 256) + (size_t)rb) * p->C + (size_t)c) * B * 8;
      for (int t = 0; t < 256; t++) {
        const int q = (t * B + B - 16 + 256 * B) % (256 * B), wi = q >> 5;
        const uint64_t win = (uint64_t)w[wi] << 32 | w[(wi + 1) % (B * 8)];
        const uint32_t st = (uint32_t)(win >> (64 - (q & 31) - 16)) & 0xFFFF, m = (st * (uint32_t)MODEL_MAD0 + (uint32_t)MODEL_MAD1) & 0x3F3F3F3Fu;
        v[(size_t)(rb * 256 + t) * p->C + c] = (int8_t)((int)(m & 255) + (int)((m >> 8) & 255) + (int)((m >> 16) & 255) + (int)(m >> 24) - 126);
      }
    }
  return v;
}

// 128-point Hadamard (unnormalised) of every block of 128 of n values, in place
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

// expert s's projection of a row: the block-rotated input times the dequantised weights, scaled per output row
static double *ref_proj(proj *p, int s, const double *in) {
  const int8_t *v = code_values(p, s);
  double *r = malloc((size_t)p->C * 8), *y = malloc((size_t)p->N * 8);
  memcpy(r, in, (size_t)p->C * 8);
  fwht(r, p->C);
  for (int k = 0; k < p->C; k++) r[k] /= sqrt(128.0);
  for (int n = 0; n < p->N; n++) {
    double sum = 0;
    for (int k = 0; k < p->C; k++) sum += r[k] * v[(size_t)n * p->C + k];
    y[n] = sum * p->scale[(size_t)s * p->N + n];
  }
  free(r);
  return y;
}

static double act_d(double g, double u) { return tanh(g / 4) * 4 * (1 / (1 + exp(-g))) * (tanh(u / 25) * 25); }

typedef struct {
  proj gu, dn;
  int *idx, *slot;   // the experts of the slots (of 0..127, as the model's) and their weights' index in proj
  uint16_t *x, *w;
  void *dx, *didx, *drw;   // the device copies; rw is f32 [M][TK]
  float *rw;
} setup;

// the M tokens routing: 8 distinct experts of the NS each, f32 weights summing to the route scale
static void route(setup *S, int M) {
  S->idx = malloc((size_t)M * TK * 4);
  S->slot = malloc((size_t)M * TK * 4);
  S->rw = malloc((size_t)M * TK * 4);
  for (int m = 0; m < M; m++) {
    int perm[NS];
    for (int i = 0; i < NS; i++) perm[i] = i;
    double l[TK], sum = 0;
    for (int i = 0; i < TK; i++) {
      const int j = i + (int)(test_u64() % (uint64_t)(NS - i)), t = perm[i];
      perm[i] = perm[j], perm[j] = t;
      S->slot[m * TK + i] = perm[i];
      S->idx[m * TK + i] = perm[i];
      sum += exp(l[i] = test_normal());
    }
    for (int i = 0; i < TK; i++) S->rw[m * TK + i] = (float)(exp(l[i]) / sum * MODEL_ROUTE_SCALE);
  }
  S->didx = dput(S->idx, (size_t)M * TK * 4);
  S->drw = dput(S->rw, (size_t)M * TK * 4);
}

// the decode launch: tokens x [t0, t0 + M) -> the block's output rows [M][H]
static uint16_t *run_decode(const setup *S, int t0, int M, uint16_t *dxs) {
  const int slots = M * TK;
  uint16_t *y1 = dput(NULL, (size_t)slots * 2 * I * 2), *y2 = dput(NULL, (size_t)slots * H * 2), *out = dput(NULL, (size_t)M * H * 2);
  float *acc = dput(NULL, (size_t)128 * (H / 128) * 2 * I * 4);
  unsigned *cnt = dput(NULL, (size_t)128 * 9 * 4);
  const XvArgs up = {dxs + (size_t)t0 * H, (const int *)S->didx + t0 * TK, S->gu.dwords, S->gu.dscale, acc, cnt, y1, H, 2 * I, H, 2 * I, slots, 0, S->gu.bits};
  MUST0(op_xv(&up));
  const XvArgs dn = {y1, (const int *)S->didx + t0 * TK, S->dn.dwords, S->dn.dscale, acc, cnt, y2, 2 * I, H, I, H, slots, 1, S->dn.bits};
  MUST0(op_xv(&dn));
  const XCombArgs c = {y2, (const float *)S->drw + t0 * TK, NULL, out, M, H};
  MUST0(op_xcomb(&c));
  unsigned *c0 = dget(malloc((size_t)128 * 9 * 4), cnt, (size_t)128 * 9 * 4);
  size_t nz = 0;
  for (int i = 0; i < 128 * 9; i++) nz += c0[i] != 0;
  CHECK(!nz, "%zu tickets are not left zero", nz);
  free(c0);
  dev_free(y1), dev_free(y2), dev_free(acc), dev_free(cnt);
  return out;
}

// the prefill route on M tokens: the sort's results are returned for checking
typedef struct { int *pos, *ge, *gr, *gn, *rtok, gmax; } sorted;
static uint16_t *xprefill(const setup *S, int M, sorted *so) {
  const int slots = M * TK;
  so->gmax = slots / 64 + E;
  so->pos = dput(NULL, (size_t)slots * 4), so->ge = dput(NULL, (size_t)so->gmax * 4), so->gr = dput(NULL, (size_t)so->gmax * 4);
  so->gn = dput(NULL, (size_t)so->gmax * 4), so->rtok = dput(NULL, (size_t)slots * 4);
  const XSortArgs es = {S->didx, so->pos, so->ge, so->gr, so->gn, so->rtok, slots, so->gmax};
  MUST0(op_xsort(&es));
  uint8_t *qx = dput(NULL, (size_t)M * EQX), *qd = dput(NULL, (size_t)slots * EQD);
  const XqArgs q1 = {S->dx, so->pos, qx, H, EQX, H, slots, 0};
  MUST0(op_xq(&q1));
  uint16_t *y1 = dput(NULL, (size_t)slots * 2 * I * 2), *y2 = dput(NULL, (size_t)slots * H * 2), *out = dput(NULL, (size_t)M * H * 2);
  const XgArgs g1 = {qx, so->ge, so->gr, so->gn, so->rtok, S->gu.dwords, S->gu.dscale, y1, EQX, 2 * I, H, 2 * I, so->gmax, S->gu.bits};
  MUST0(op_xg(&g1));
  const XqArgs q2 = {y1, so->pos, qd, 2 * I, EQD, I, slots, 1};
  MUST0(op_xq(&q2));
  const XgArgs g2 = {qd, so->ge, so->gr, so->gn, NULL, S->dn.dwords, S->dn.dscale, y2, EQD, H, I, H, so->gmax, S->dn.bits};
  MUST0(op_xg(&g2));
  const XCombArgs c = {y2, S->drw, so->pos, out, M, H};
  MUST0(op_xcomb(&c));
  dev_free(qx), dev_free(qd), dev_free(y1), dev_free(y2);
  return out;
}

static void check_sorted(const setup *S, const sorted *so, int M) {
  const int slots = M * TK;
  int *pos = to_host(so->pos, (size_t)slots * 4), *ge = to_host(so->ge, (size_t)so->gmax * 4), *gr = to_host(so->gr, (size_t)so->gmax * 4),
      *gn = to_host(so->gn, (size_t)so->gmax * 4), *rtok = to_host(so->rtok, (size_t)slots * 4);
  char *seen = calloc((size_t)slots, 1);
  int bad = 0, covered = 0;
  for (int s = 0; s < slots; s++) {
    bad += pos[s] < 0 || pos[s] >= slots || seen[pos[s]]++;
    if (pos[s] >= 0 && pos[s] < slots) bad += rtok[pos[s]] != s / TK;
  }
  for (int g = 0; g < so->gmax; g++) {
    if (gn[g] <= 0) continue;
    bad += gn[g] > 64;
    covered += gn[g];
    for (int i = 0; i < gn[g] && gr[g] + i < slots; i++)
      for (int s = 0; s < slots; s++)
        if (pos[s] == gr[g] + i) bad += S->idx[s] != ge[g];
  }
  CHECK(!bad && covered == slots, "M %d: the sort's contract: %d violations, %d of %d rows in groups", M, bad, covered, slots);
  free(pos), free(ge), free(gr), free(gn), free(rtok), free(seen);
}

// the double chain of token m: gate_up, the activation of the bf16 gate and up, down, the routing-weighted sum
static double *chain(setup *S, int m) {
  double *want = calloc(H, 8), *in = malloc((size_t)H * 8);
  for (int k = 0; k < H; k++) in[k] = bfd(S->x[(size_t)m * H + k]);
  for (int k = 0; k < TK; k++) {
    const int s = S->slot[m * TK + k];
    double *g = ref_proj(&S->gu, s, in), a[I];
    for (int i = 0; i < I; i++) a[i] = rb(act_d(rb(g[i]), rb(g[I + i])));
    double *d = ref_proj(&S->dn, s, a);
    for (int c = 0; c < H; c++) want[c] += rb(d[c]) * (double)S->rw[m * TK + k];
    free(g), free(d);
  }
  free(in);
  return want;
}

static void experts(int bits, int M) {
  setup S = {0};
  make_proj(&S.gu, 2 * I, H, bits);
  make_proj(&S.dn, H, I, bits);
  route(&S, M);
  S.x = rand_bf16((size_t)M * H, 2.0f);
  S.dx = dput(S.x, (size_t)M * H * 2);
  char what[96];
  sorted so;
  uint16_t *dout = xprefill(&S, M, &so);
  check_sorted(&S, &so, M);
  uint16_t *out = to_host(dout, (size_t)M * H * 2);
  double worst = 0;
  const int toks[] = {0, M / 2, M - 1};
  for (int i = 0; i < 3; i++) {
    double *want = chain(&S, toks[i]);
    worst = test_max(worst, rel_l2(out + (size_t)toks[i] * H, want, H));
    free(want);
  }
  CHECK(worst < 3e-2, "%d-bit experts, %d tokens (prefill route): relative error against the double chain %.4f", bits, M, worst);
  // a token's bits do not depend on the others: runs of 1, 7 and 16 tokens through the decode launch against the prefill route's rows
  const int runs[][2] = {{0, 1}, {0, 7}, {0, 16}, {M - 5, 5}};
  for (int i = 0; i < 4; i++) {
    uint16_t *d = run_decode(&S, runs[i][0], runs[i][1], S.dx), *h = to_host(d, (size_t)runs[i][1] * H * 2);
    snprintf(what, sizeof what, "%d-bit experts: tokens %d..%d by the decode launch give the prefill route's bits", bits, runs[i][0], runs[i][0] + runs[i][1]);
    test_same(what, h, out + (size_t)runs[i][0] * H, (size_t)runs[i][1] * H * 2);
    free(h), dev_free(d);
  }
  free(S.x), free(S.idx), free(S.slot), free(S.rw), free(out);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(3);
  routing();
  experts(3, 150);
  experts(4, 300);
  experts(5, 130);
  experts(6, 40);
  void *z = dput(NULL, 16);
  const XvArgs ok = {z, z, z, z, z, z, z, 2304, 2304, 2304, 2304, 8, 0, 4};
  XvArgs bits = ok, bits7 = ok, rows = ok, cols = ok, many = ok;
  bits.bits = 2, bits7.bits = 7, rows.N = 100, cols.K = 100, many.slots = 129;
  CHECK(op_xv(&bits) == -1 && op_xv(&bits7) == -1, "a width that is not 3 to 6 is rejected");
  CHECK(op_xv(&rows) == -1, "rows that are not a multiple of 256 are rejected");
  CHECK(op_xv(&cols) == -1, "columns that are not a multiple of 128 are rejected");
  CHECK(op_xv(&many) == -1, "more than 128 slots are rejected");
  return test_end();
}
