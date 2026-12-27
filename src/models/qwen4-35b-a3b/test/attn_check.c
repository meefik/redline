// C test of Qwen4's full-attention layer between the projections and the output projection, at the model's shapes (16 query heads and 2 KV heads of 256, partial RoPE of 64
// at base 1e7, the sigmoid output gate), on random projections (the dense projections are the dense linear's test): the shared paged fp8 attention (op_attn_prefill for a
// prompt, op_attn_verify for a decode step or a verify step) on the cache the shared fused op_qk_rope_cache wrote through a reversed block table across the 1,024-token
// page, and op_sgate. The fused op itself and the RoPE table are the shared layers' tests; here their output is only the input of the attention.
//   op_attn_prefill T = 1, 7, 100, 300, 1100 tokens from an empty cache; op_attn_verify 1, 2, 3, 8, 16 tokens after the prompt, each token a sequence of its own (the
//                   engine's launch) and all in one sequence: against the double softmax attention over the engine's own fp8 queries and cache (the probabilities go to the
//                   matrix unit as e4m3, which is the error left); a verify row equals the decode step of its token, bit for bit
//   op_sgate        x * sigmoid(gate) within a bf16 step, in place, rejections
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

#define NQ MODEL_Q_HEADS
#define NKV MODEL_KV_HEADS
#define HD MODEL_HEAD_DIM
#define ROT MODEL_ROPE_DIM
#define GQA (NQ / NKV)
#define PAGE 1024
#define QKV (NQ * HD * 2 + 2 * NKV * HD)   // q and gate of every head, then k, then v
#define NVER 16                            // the most tokens of a verify step
#define BLOCK_ST ((long)NKV * PAGE * 2 * HD)
#define PAGE_ST (2L * HD)
#define HEAD_ST ((long)PAGE * PAGE_ST)

static void *g_drope, *g_one;

typedef struct {
  int X, nb;                           // tokens in all (prompt + verify step), pages
  uint16_t *qkv, *qn, *kn;             // host: the projections [X][QKV] and the norm weights [HD]
  void *dqkv, *dqn, *dkn, *dpos, *dbt, *dkv;
} layer;

static layer make_layer(int X) {
  layer L = {.X = X, .nb = (X + PAGE - 1) / PAGE};
  L.qkv = rand_bf16((size_t)X * QKV, 2);
  L.qn = rand_bf16(HD, 0.1f);
  L.kn = rand_bf16(HD, 0.1f);
  int *pos = malloc((size_t)X * 4), *bt = malloc((size_t)L.nb * 4);
  for (int i = 0; i < X; i++) pos[i] = i;
  for (int i = 0; i < L.nb; i++) bt[i] = L.nb - 1 - i;   // a reversed block table: the physical page of logical page i
  L.dqkv = dput(L.qkv, (size_t)X * QKV * 2);
  L.dqn = dput(L.qn, HD * 2);
  L.dkn = dput(L.kn, HD * 2);
  L.dpos = dput(pos, (size_t)X * 4);
  L.dbt = dput(bt, (size_t)L.nb * 4);
  L.dkv = dput(NULL, (size_t)L.nb * (size_t)BLOCK_ST);
  free(pos); free(bt);
  return L;
}

// op_qk_rope_cache for tokens t0 .. t0 + M - 1 (positions the same) into q8 [M][NQ HD] and gate [M][NQ HD]
static void qk_step(const layer *L, int t0, int M, void *q8, void *gate) {
  const char *b = (const char *)L->dqkv + (size_t)t0 * QKV * 2;
  const int *pos = (const int *)L->dpos + t0;
  const QKArgs qk = {b, b + NQ * HD * 2 * 2, b + 2 * (NQ * HD * 2 + NKV * HD), q8, gate, L->dqn, L->dkn, g_drope, pos, pos, L->dbt, L->dkv, (uint8_t *)L->dkv + HD,
                     g_one, g_one, g_one, QKV, QKV, QKV, NQ * HD, NQ * HD, ROT, 1, BLOCK_ST, PAGE_ST, HEAD_ST, PAGE, 10, NQ, NKV, HD, ROT, ROT / 2, 1, MODEL_EPS, 1.0f};
  MUST0(op_qk_rope_cache(&qk, M));
}

// the cache of positions 0 .. X - 1 as the device holds it: K and V [NKV][X][HD] as floats (read through the block table)
typedef struct { float *k, *v; } cache_t;
static cache_t read_cache(const layer *L) {
  uint8_t *raw = malloc((size_t)L->nb * (size_t)BLOCK_ST);
  dget(raw, L->dkv, (size_t)L->nb * (size_t)BLOCK_ST);
  int bt[8];
  dget(bt, L->dbt, (size_t)L->nb * 4);
  const size_t n = (size_t)NKV * (size_t)L->X * HD;
  cache_t c = {malloc(n * 4), malloc(n * 4)};
  for (int j = 0; j < NKV; j++)
    for (int t = 0; t < L->X; t++) {
      const uint8_t *row = raw + (size_t)bt[t / PAGE] * (size_t)BLOCK_ST + (size_t)j * (size_t)HEAD_ST + (size_t)(t % PAGE) * (size_t)PAGE_ST;
      for (int d = 0; d < HD; d++) {
        const size_t i = ((size_t)j * (size_t)L->X + (size_t)t) * HD + (size_t)d;
        c.k[i] = (float)fp8_dec(row[d]);
        c.v[i] = (float)fp8_dec(row[HD + d]);
      }
    }
  free(raw);
  return c;
}

// the rows (token t0 + i of the cache, queries q8 [M][NQ HD] on the host) of an output got [M][NQ HD] against the reference, relative L2 over the rows `pick` selects
static double attn_error(const uint16_t *got, const uint8_t *q8, const cache_t *c, int X, int t0, int M, int T) {
  double e = 0, w = 0, o[NQ * HD];
  int pos[2 * PAGE];
  for (int i = 0; i < M; i++) {
    const int t = t0 + i;
    if (!(t0 > 0 || T <= 300 || t % 53 == 0 || t == T - 1 || t == 127 || t == 128 || t == 1023 || t == 1024)) continue;   // a prompt's rows: sampled when it is long
    for (int j = 0; j <= t; j++) pos[j] = j;
    attn_ref_row(q8 + (size_t)i * NQ * HD, c->k, c->v, X, pos, t + 1, o);
    for (int k = 0; k < NQ * HD; k++) {
      const double d = bfd(got[(size_t)i * NQ * HD + (size_t)k]) - o[k];
      e += d * d;
      w += o[k] * o[k];
    }
  }
  return sqrt(e / w);
}

#define ATTN_TOL 0.04   // the fp8 probabilities: measured 0.5-2.4 %; a wrong head, rotation or page is ~1

static void check_case(int T) {
  const int X = T + NVER;
  layer L = make_layer(X);
  void *q8 = dput(NULL, (size_t)X * NQ * HD), *gate = dput(NULL, (size_t)X * NQ * HD * 2);
  qk_step(&L, 0, T, q8, gate);

  uint8_t *hq = malloc((size_t)X * NQ * HD);
  dget(hq, q8, (size_t)T * NQ * HD);
  char what[128];

  // prefill from the empty cache
  const int cu[2] = {0, T}, su[1] = {T};
  void *dcu = dput(cu, sizeof cu), *dsu = dput(su, sizeof su), *aout = dput(NULL, (size_t)T * NQ * HD * 2);
  const APArgs ap = {q8, NQ * HD, HD, L.dkv, (uint8_t *)L.dkv + HD, BLOCK_ST, PAGE_ST, HEAD_ST, BLOCK_ST, PAGE_ST, HEAD_ST, aout, NQ * HD, HD, dcu, dsu, L.dbt, L.nb, g_one, g_one,
                     g_one, 1.0f / 16, GQA, PAGE, (T + 127) / 128, NULL, 0, 0, NULL, 0, 0, 0, 0};
  MUST0(op_attn_prefill(&ap, NQ, 1, 8, 2, HD));
  uint16_t *got = malloc((size_t)T * NQ * HD * 2);
  dget(got, aout, (size_t)T * NQ * HD * 2);
  // the verify step's tokens: written into the cache first, then attended
  void *vq8 = dput(NULL, (size_t)NVER * NQ * HD), *vgate = dput(NULL, (size_t)NVER * NQ * HD * 2);
  qk_step(&L, T, NVER, vq8, vgate);
  cache_t c = read_cache(&L);
  const double ep = attn_error(got, hq, &c, X, 0, T, T);
  CHECK(ep < ATTN_TOL, "T = %d: prefill within %.4f of the double attention (limit %g)", T, ep, ATTN_TOL);

  // verify steps of M tokens at positions T .. T + M - 1
  void *po = dput(NULL, (size_t)NVER * NKV * 8 * 128 * HD * 4), *pm = dput(NULL, (size_t)NVER * NKV * 8 * 128 * 4), *pl = dput(NULL, (size_t)NVER * NKV * 8 * 128 * 4);
  void *vout = dput(NULL, (size_t)NVER * NQ * HD * 2), *dout1 = dput(NULL, (size_t)NQ * HD * 2);
  uint8_t *vq = malloc((size_t)NVER * NQ * HD);
  uint16_t *vgot = malloc((size_t)NVER * NQ * HD * 2), *vrow = malloc((size_t)NQ * HD * 2);
  dget(vq, vq8, (size_t)NVER * NQ * HD);
  int ms[] = {1, 2, 3, 8, 16};
  for (int mi = 0; mi < 5; mi++) {
    const int M = ms[mi];
    // each token a sequence of its own with 8 segments (what the engine launches), one block table for all
    int cu1[NVER + 1], su1[NVER];
    for (int i = 0; i <= M; i++) cu1[i] = i;
    for (int i = 0; i < M; i++) su1[i] = T + i + 1;
    void *dcu1 = dput(cu1, sizeof cu1), *dsu1 = dput(su1, sizeof su1);
    const AVArgs av = {vq8, NQ * HD, HD, L.dkv, (uint8_t *)L.dkv + HD, BLOCK_ST, PAGE_ST, HEAD_ST, BLOCK_ST, PAGE_ST, HEAD_ST, vout, NQ * HD, HD, dcu1, dsu1, L.dbt, 0, g_one, g_one, g_one,
                       1.0f / 16, po, pm, pl, 8 * M, GQA, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, 8, 512};
    MUST0(op_attn_verify(&av, NKV, M, 1, HD));
    dget(vgot, vout, (size_t)M * NQ * HD * 2);
    const double ev = attn_error(vgot, vq, &c, X, T, M, T);
    CHECK(ev < ATTN_TOL, "T = %d: verify of %d tokens (a sequence each) within %.4f of the double attention (limit %g)", T, M, ev, ATTN_TOL);
    if (M == NVER) {   // a verify row is its token's decode step, bit for bit
      for (int i = 0; i < M; i += 5) {
        const int c1[2] = {0, 1}, s1[1] = {T + i + 1};
        const AVArgs one = {(uint8_t *)vq8 + (size_t)i * NQ * HD, NQ * HD, HD, L.dkv, (uint8_t *)L.dkv + HD, BLOCK_ST, PAGE_ST, HEAD_ST, BLOCK_ST, PAGE_ST, HEAD_ST, dout1, NQ * HD, HD,
                            dput(c1, sizeof c1), dput(s1, sizeof s1), L.dbt, 0, g_one, g_one, g_one, 1.0f / 16, po, pm, pl, 8, GQA, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, 8, 512};
        MUST0(op_attn_verify(&one, NKV, 1, 1, HD));
        dget(vrow, dout1, (size_t)NQ * HD * 2);
        snprintf(what, sizeof what, "T = %d: row %d of a 16-token verify is its token's decode step", T, i);
        test_same(what, vgot + (size_t)i * NQ * HD, vrow, (size_t)NQ * HD * 2);
      }
    }
    // the same tokens as one sequence: 16 query rows a wave
    const int cu2[2] = {0, M}, su2[1] = {T + M};
    const AVArgs av2 = {vq8, NQ * HD, HD, L.dkv, (uint8_t *)L.dkv + HD, BLOCK_ST, PAGE_ST, HEAD_ST, BLOCK_ST, PAGE_ST, HEAD_ST, vout, NQ * HD, HD, dput(cu2, sizeof cu2), dput(su2, sizeof su2),
                        L.dbt, L.nb, g_one, g_one, g_one, 1.0f / 16, po, pm, pl, 8, GQA, PAGE, 128, NULL, 0, 0, NULL, 0, 0, 0, 8, 512};
    MUST0(op_attn_verify(&av2, NKV, 1, (M * GQA + 15) / 16, HD));
    dget(vgot, vout, (size_t)M * NQ * HD * 2);
    const double e2 = attn_error(vgot, vq, &c, X, T, M, T);
    CHECK(e2 < ATTN_TOL, "T = %d: verify of %d tokens in one sequence within %.4f of the double attention (limit %g)", T, M, e2, ATTN_TOL);
  }

  free(L.qkv); free(L.qn); free(L.kn);
  free(hq); free(got); free(vq); free(vgot); free(vrow); free(c.k); free(c.v);
}

static void check_sgate(void) {
  enum { N = 5 * 4096 };
  uint16_t *x = rand_bf16(N, 2), *g = rand_bf16(N, 3), *y = malloc(N * 2), *y2 = malloc(N * 2);
  void *dx = dput(x, N * 2), *dg = dput(g, N * 2), *dy = dput(NULL, N * 2);
  SgateArgs a = {dx, dg, dy, N};
  MUST0(op_sgate(&a));
  dget(y, dy, N * 2);
  float got[N];
  double want[N];
  for (int i = 0; i < N; i++) {
    got[i] = (float)bfd(y[i]);
    want[i] = bfd(x[i]) * sigmoid_d(bfd(g[i]));
  }
  test_close("sgate x * sigmoid(gate)", got, want, N, 1e-6, 0x1p-7);
  a.y = dx;   // in place
  MUST0(op_sgate(&a));
  dget(y2, dx, N * 2);
  test_same("sgate in place", y2, y, N * 2);
  SgateArgs bad = {NULL, dg, dy, 8};
  CHECK(op_sgate(&bad) == -1, "sgate rejects no input");
  bad = (SgateArgs){dx, dg, dy, -1};
  CHECK(op_sgate(&bad) == -1, "sgate rejects a negative count");
  bad.n = 0;
  CHECK(op_sgate(&bad) == 0, "sgate accepts no elements");
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(11);
  g_one = dput((float[]){1.0f}, 4);
  g_drope = dput(NULL, (size_t)(1100 + NVER) * ROT * 2);
  MUST0(op_rope_table(g_drope, 1100 + NVER, 64, 1.0e7f));
  check_sgate();
  const int Ts[] = {1, 7, 100, 300, 1100};
  for (size_t i = 0; i < sizeof Ts / sizeof *Ts; i++) check_case(Ts[i]);
  return test_end();
}
