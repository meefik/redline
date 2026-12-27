// C test of Qwen4's indexer and the sparse attention it feeds (kernels/idx.hip, and attn_verify's selected-keys kernel), on a 2,700-token sequence (675 blocks of 4:
// 163 more than the 512 a query keeps, so the late queries are sparse), against the model's math in double:
//   op_idx_q, op_idx_pool, op_idx_carry  the queries (RMSNorm 1 + w per head, RoPE of 64 of 128 dims) and the pooled keys (mean of a block's 4 raw keys, RMSNorm 1 + w, RoPE
//                 at the block's first position), fed as two chunks that split a block (the open block's raw keys are carried), the pooled keys paged through a shuffled
//                 page table; then fed as verify steps whose last rows are wrong keys (the carry keeps the accepted rows, a device count): the pooled keys are bit for bit
//                 the plain run's
//   op_idx_select  every query keeps min(blocks it sees, 512) distinct blocks below its own, and (past the budget) a block set that is the best 512 by score, except among
//                 blocks tied at the 512th score (any of them is as good); scores from the engine's own queries and pooled keys
//   op_attn_verify_sel  16 query heads over 2 KV heads of 256, from a paged fp8 cache, tokens at positions 0 .. 2,699 with random fp8 keys, values and queries, against the
//                 double softmax over the selected blocks' tokens and the open block's tail: a whole chunk (one segment a query), a decode step (8 segments merged), and a few
//                 queries with several segments each
#include <stdlib.h>
#include <string.h>

#include "model_test.h"

#define T 2700
#define NBK (T / 4)
#define PG_BLK IDX_PG_BLOCKS
#define NQ MODEL_Q_HEADS
#define NKV MODEL_KV_HEADS
#define HD MODEL_HEAD_DIM
#define PAGE 1024
#define KSEL IDX_KSEL

static void *at(void *p, size_t bytes) { return (char *)p + bytes; }

static int descending(const void *a, const void *b) { return (*(const double *)a < *(const double *)b) - (*(const double *)a > *(const double *)b); }

// a head row of 128 through the norm (weight 1 + w): bf16 values
static void norm128(const double *x, const uint16_t *w, double *n) {
  double ss = 0;
  for (int i = 0; i < 128; i++) ss += x[i] * x[i];
  const double inv = 1 / sqrt(ss / 128 + MODEL_EPS);
  for (int i = 0; i < 128; i++) n[i] = rbd(x[i] * inv * (1 + bfd(w[i])));
}
// RoPE of the first 64 dims (halves of 32, the table's cos | sin of position p), bf16 after
static void rope128(const double *n, const uint16_t *cs, int p, double *o) {
  memcpy(o, n, 128 * sizeof *o);
  for (int i = 0; i < 32; i++) {
    const double c = bfd(cs[(size_t)p * 64 + (size_t)i]), s = bfd(cs[(size_t)p * 64 + 32 + (size_t)i]);
    o[i] = rbd(n[i] * c - n[i + 32] * s);
    o[i + 32] = rbd(n[i + 32] * c + n[i] * s);
  }
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(21);
  const int chunks[2] = {1301, 1399};

  // ---- the indexer
  uint16_t *q_raw = rand_bf16((size_t)T * 512, 1), *keys = rand_bf16((size_t)T * 128, 1), *qw = rand_bf16(128, 0.3f), *kw = rand_bf16(128, 0.3f);
  uint16_t *qk = malloc((size_t)T * 640 * 2);
  for (int t = 0; t < T; t++) {
    memcpy(qk + (size_t)t * 640, q_raw + (size_t)t * 512, 512 * 2);
    memcpy(qk + (size_t)t * 640 + 512, keys + (size_t)t * 128, 128 * 2);
  }
  void *drope = dput(NULL, (size_t)(T + 8) * 128);
  MUST0(op_rope_table(drope, T + 8, 64, 1.0e7f));
  uint16_t *cs = to_host(drope, (size_t)(T + 8) * 128);
  int *pos = malloc(T * 4);
  for (int i = 0; i < T; i++) pos[i] = i;
  int *bpos = malloc((size_t)(T / 4 + 8) * 4);   // block b starts at position 4 b
  for (int i = 0; i < T / 4 + 8; i++) bpos[i] = 4 * i;
  void *dbp = dput(bpos, (size_t)(T / 4 + 8) * 4);
  void *dpos = dput(pos, T * 4), *dqk = dput(qk, (size_t)T * 640 * 2), *dqw = dput(qw, 256), *dkw = dput(kw, 256), *dq = dput(NULL, (size_t)T * 512 * 2);
  // the pooled keys are paged like the KV (256 blocks a page) through a shuffled page table; `logical` reads them back in block order
  const int npg = (NBK + 1 + PG_BLK - 1) / PG_BLK;
  int pbt[3] = {2, 0, 1};
  REQUIRE(npg == 3, "the page table has 3 pages");
  void *dpbt = dput(pbt, sizeof pbt), *dpooled = dput(NULL, (size_t)npg * PG_BLK * 256), *draw = dput(NULL, (size_t)(3 + chunks[1]) * 256);
  int S = 0;
  for (int c = 0; c < 2; c++) {
    const int M = chunks[c];
    const IdxQArgs qa = {at(dqk, (size_t)S * 1280), 640, dqw, drope, at(dpos, (size_t)S * 4), at(dpos, (size_t)S * 4), at(dq, (size_t)S * 1024), 512, draw, M, MODEL_EPS};
    MUST0(op_idx_q(&qa));
    const IdxPoolArgs pa = {draw, dkw, drope, at(dpos, (size_t)S * 4), dpooled, dpbt, M, MODEL_EPS, at(dbp, (size_t)(S / 4) * 4)};
    MUST0(op_idx_pool(&pa));
    const IdxCarryArgs ca = {draw, at(dpos, (size_t)S * 4), NULL, M};
    MUST0(op_idx_carry(&ca));
    S += M;
  }

  // verify steps: a chunk of M rows (the accepted ones, then wrong keys) whose carry keeps n (a device count); the next chunk starts at the n-th row
  void *dpooled_v = dput(NULL, (size_t)npg * PG_BLK * 256), *draw_v = dput(NULL, (size_t)(3 + chunks[1]) * 256), *drows = dput(NULL, 16 * 1280), *dqtmp = dput(NULL, 16 * 1024),
       *dn = dput(NULL, 4);
  uint16_t *rows = malloc(16 * 1280), *junk = rand_bf16(16 * 640, 1);
  const int steps[][2] = {{16, 16}, {8, 3}, {8, 8}, {5, 1}, {16, 7}, {8, 2}, {3, 3}};
  for (S = 0; S < T;)
    for (size_t k = 0; k < sizeof steps / sizeof *steps && S < T; k++) {
      const int M = steps[k][0] < T - S ? steps[k][0] : T - S, n = steps[k][1] < T - S ? steps[k][1] : T - S;
      memcpy(rows, qk + (size_t)S * 640, (size_t)n * 1280);
      memcpy(rows + (size_t)n * 640, junk, (size_t)(M - n) * 1280);
      dev_sync();
      dev_upload(drows, rows, (size_t)M * 1280);
      dev_upload(dn, &n, 4);
      const IdxQArgs qa = {drows, 640, dqw, drope, at(dpos, (size_t)S * 4), at(dpos, (size_t)S * 4), dqtmp, 512, draw_v, M, MODEL_EPS};
      MUST0(op_idx_q(&qa));
      const IdxPoolArgs pa = {draw_v, dkw, drope, at(dpos, (size_t)S * 4), dpooled_v, dpbt, M, MODEL_EPS, at(dbp, (size_t)(S / 4) * 4)};
      MUST0(op_idx_pool(&pa));
      const IdxCarryArgs ca = {draw_v, at(dpos, (size_t)S * 4), dn, 0};
      MUST0(op_idx_carry(&ca));
      S += n;
    }
  uint16_t *pooled = malloc((size_t)npg * PG_BLK * 256), *pooled_v = malloc((size_t)npg * PG_BLK * 256), *phys = to_host(dpooled, (size_t)npg * PG_BLK * 256),
           *phys_v = to_host(dpooled_v, (size_t)npg * PG_BLK * 256);
  for (int p = 0; p < npg; p++) {
    memcpy(pooled + (size_t)p * PG_BLK * 128, phys + (size_t)pbt[p] * PG_BLK * 128, (size_t)PG_BLK * 256);
    memcpy(pooled_v + (size_t)p * PG_BLK * 128, phys_v + (size_t)pbt[p] * PG_BLK * 128, (size_t)PG_BLK * 256);
  }
  test_same("pooled keys after verify steps with rejected rows equal the plain run's", pooled_v, pooled, (size_t)NBK * 256);

  // the queries and the pooled keys against the model
  uint16_t *q_out = to_host(dq, (size_t)T * 1024);
  double *wq = malloc((size_t)T * 512 * 8), *wp = malloc((size_t)NBK * 128 * 8);
  for (int t = 0; t < T; t++)
    for (int h = 0; h < 4; h++) {
      double x[128], n[128];
      for (int i = 0; i < 128; i++) x[i] = bfd(q_raw[(size_t)t * 512 + (size_t)h * 128 + (size_t)i]);
      norm128(x, qw, n);
      rope128(n, cs, t, wq + (size_t)t * 512 + (size_t)h * 128);
    }
  for (int b = 0; b < NBK; b++) {
    double m[128], n[128];
    for (int d = 0; d < 128; d++) {
      const double s = bfd(keys[(size_t)(4 * b) * 128 + (size_t)d]) + bfd(keys[(size_t)(4 * b + 1) * 128 + (size_t)d]) + bfd(keys[(size_t)(4 * b + 2) * 128 + (size_t)d]) +
                       bfd(keys[(size_t)(4 * b + 3) * 128 + (size_t)d]);
      m[d] = rbd(s / 4);
    }
    norm128(m, kw, n);
    rope128(n, cs, 4 * b, wp + (size_t)b * 128);
  }
  const double eq = rel_l2(q_out, wq, (size_t)T * 512), ep = rel_l2(pooled, wp, (size_t)NBK * 128);
  CHECK(eq < 1e-4, "queries within %.5f (relative L2) of the model (limit 1e-4)", eq);
  CHECK(ep < 1e-4, "pooled keys within %.5f (relative L2) of the model (limit 1e-4)", ep);
  int untouched = 1;
  for (size_t i = (size_t)NBK * 128; i < (size_t)npg * PG_BLK * 128; i++) untouched &= pooled[i] == 0;
  CHECK(untouched, "no pooled key is written past the last complete block");

  // ---- the selection of every query
  void *dids = dput(NULL, (size_t)T * KSEL * 4), *dscr = dput(NULL, (size_t)64 * (NBK + 1) * 4);
  int *ids = malloc((size_t)T * KSEL * 4);
  for (size_t i = 0; i < (size_t)T * KSEL; i++) ids[i] = -9;
  dev_upload(dids, ids, (size_t)T * KSEL * 4);
  for (int q0 = 0; q0 < T; q0 += 64) {
    const int n = T - q0 < 64 ? T - q0 : 64;
    const IdxSelArgs sa = {dq, 512, dpooled, dpbt, dscr, NBK + 1, dids, dpos, q0, (q0 + n) / 4};
    MUST0(op_idx_select(&sa, n));
  }
  dget(ids, dids, (size_t)T * KSEL * 4);
  float *qf = malloc((size_t)T * 512 * 4), *pf = malloc((size_t)NBK * 128 * 4);
  for (size_t i = 0; i < (size_t)T * 512; i++) qf[i] = (float)bfd(q_out[i]);
  for (size_t i = 0; i < (size_t)NBK * 128; i++) pf[i] = (float)bfd(pooled[i]);
  int count_bad = 0, tie_bad = 0, first_count = -1, first_tie = -1, sparse_diff = 0;
  char *mark = malloc(NBK);
  double *sc = malloc(NBK * 8), *sorted = malloc(NBK * 8);
  for (int i = 0; i < T; i++) {
    const int nb = (i + 1) / 4, want = nb < KSEL ? nb : KSEL;
    int neg = 0, distinct = 0, bad = 0;
    memset(mark, 0, NBK);
    for (int k = 0; k < KSEL; k++) {
      const int id = ids[(size_t)i * KSEL + (size_t)k];
      if (id == -1) neg++;
      else if (id >= 0 && id < nb && !mark[id]) { mark[id] = 1; distinct++; }
      else bad = 1;
    }
    if (bad || neg != KSEL - want || distinct != want) { if (!count_bad++) first_count = i; continue; }
    if (nb <= KSEL) continue;
    // sparse: the kept set is the 512 best scores, up to ties at the 512th (the engine's queries and pooled keys, scores in double)
    for (int b = 0; b < nb; b++) {
      double s = 0;
      for (int h = 0; h < 4; h++) s += fmax(0, dot_fd(qf + (size_t)i * 512 + (size_t)h * 128, pf + (size_t)b * 128, 128));
      sc[b] = s / sqrt(128.0);
      sorted[b] = sc[b];
    }
    qsort(sorted, (size_t)nb, 8, descending);
    const double thr = sorted[KSEL - 1], tol = 1e-4 * fabs(thr) + 1e-6;
    int tied = 0;
    for (int b = 0; b < nb; b++) {
      if (mark[b] ? sc[b] < thr - tol : sc[b] > thr + tol) { if (!tie_bad++) first_tie = i; }
      tied += fabs(sc[b] - thr) <= tol;
    }
    sparse_diff += tied > 1;
  }
  CHECK(!count_bad, "%d of %d queries keep a wrong count of blocks, or repeated or out-of-range ones (first: query %d)", count_bad, T, first_count);
  CHECK(!tie_bad, "%d block choices are not the best 512 even up to ties (first: query %d)", tie_bad, first_tie);
  CHECK(sparse_diff > 0, "%d queries have another block tied with the 512th: the tie rule is exercised", sparse_diff);

  // ---- the sparse attention over random fp8 keys, values and queries
  const int npages = (T + PAGE - 1) / PAGE;
  const long block_st = (long)NKV * PAGE * 2 * HD, page_st = 2L * HD, head_st = (long)PAGE * page_st;
  uint8_t *kb = rand_fp8((size_t)NKV * T * 2 * HD, 0.7), *kvh = calloc((size_t)npages * (size_t)block_st, 1), *q8 = rand_fp8((size_t)T * NQ * HD, 0.5);
  float *kf = malloc((size_t)NKV * T * HD * 4), *vf = malloc((size_t)NKV * T * HD * 4);
  for (int j = 0; j < NKV; j++)
    for (int t = 0; t < T; t++) {
      const uint8_t *src = kb + ((size_t)j * T + (size_t)t) * 2 * HD;
      memcpy(kvh + (size_t)(t / PAGE) * (size_t)block_st + (size_t)j * (size_t)head_st + (size_t)(t % PAGE) * (size_t)page_st, src, 2 * HD);
      for (int d = 0; d < HD; d++) {
        kf[((size_t)j * T + (size_t)t) * HD + (size_t)d] = (float)fp8_dec(src[d]);
        vf[((size_t)j * T + (size_t)t) * HD + (size_t)d] = (float)fp8_dec(src[HD + d]);
      }
    }
  int bt[3] = {0, 1, 2};
  void *dkv = dput(kvh, (size_t)npages * (size_t)block_st), *dbt = dput(bt, sizeof bt), *dq8 = dput(q8, (size_t)T * NQ * HD), *one = dput((float[]){1.0f}, 4);

  // the reference rows: a spread of positions (dense, the budget's edge, sparse with each tail length) and the last 16
  int sample[64], ns = 0;
  for (int i = 0; i < 14; i++) sample[ns++] = (int[]){0, 1, 3, 4, 5, 777, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 2400}[i];
  for (int t = T - 16; t < T; t++) sample[ns++] = t;
  double *ref = malloc((size_t)ns * NQ * HD * 8);
  int *selpos = malloc((size_t)(KSEL * 4 + 4) * 4);
  for (int s = 0; s < ns; s++) {
    const int t = sample[s], nb = (t + 1) / 4, kept = nb < KSEL ? nb : KSEL;
    int n = 0;
    for (int k = 0; k < kept; k++)
      for (int j = 0; j < 4; j++) selpos[n++] = ids[(size_t)t * KSEL + (size_t)k] * 4 + j;
    for (int p = 4 * nb; p <= t; p++) selpos[n++] = p;   // the open block's tail
    attn_ref_row(q8 + (size_t)t * NQ * HD, kf, vf, T, selpos, n, ref + (size_t)s * NQ * HD);
  }
  const struct { int M, nseg; } cases[] = {{T, 1}, {1, 8}, {5, 40}, {16, 128}, {16, 16}};   // nseg: the launch's segments, a decode step's 8 a query
  for (size_t ci = 0; ci < sizeof cases / sizeof *cases; ci++) {
    const int M = cases[ci].M, nseg = cases[ci].nseg, t0 = T - M, segs = 8, maxr = 16;   // 8 partial slots a (query, KV head)
    const size_t slots = (size_t)M * NKV * (size_t)segs * (size_t)maxr;
    void *po = dput(NULL, slots * HD * 2), *pm = dput(NULL, slots * 4), *pl = dput(NULL, slots * 4), *o3 = dput(NULL, (size_t)M * NQ * HD * 2);
    const AVSelArgs a = {{at(dq8, (size_t)t0 * NQ * HD), NQ * HD, HD, dkv, at(dkv, HD), block_st, page_st, head_st, block_st, page_st, head_st, o3, NQ * HD, HD, NULL, NULL, dbt, 0,
                          one, one, one, 1.0f / 16, po, pm, pl, nseg, NQ / NKV, PAGE, maxr, NULL, 0, 0, NULL, 0, 0, 0, 8, 512},
                         at(dids, (size_t)t0 * KSEL * 4), at(dpos, (size_t)t0 * 4), KSEL};
    MUST0(op_attn_verify_sel(&a, NKV, M));
    uint16_t *got = to_host(o3, (size_t)M * NQ * HD * 2);
    double e = 0, w = 0, worst = 0;
    for (int s = 0; s < ns; s++) {
      if (sample[s] < t0) continue;
      const uint16_t *g = got + (size_t)(sample[s] - t0) * NQ * HD;
      const double *r = ref + (size_t)s * NQ * HD;
      double re = 0, rw = 0;
      for (int k = 0; k < NQ * HD; k++) { re += (bfd(g[k]) - r[k]) * (bfd(g[k]) - r[k]); rw += r[k] * r[k]; }
      e += re;
      w += rw;
      worst = test_max(worst, sqrt(re / rw));
    }
    CHECK(sqrt(e / w) < 0.045 && worst < 0.06, "sparse attention, %d queries in %d segments: %.4f relative to the double reference, worst query %.4f (limits 0.045, 0.06)", M, nseg,
          sqrt(e / w), worst);
    free(got);
  }
  return test_end();
}
