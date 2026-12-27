// The fused split + QK-RMSNorm + partial RoPE + gate copy + fp8 query + fp8 KV-cache write (kernels/qk_cache.hip, op_qk_rope_cache) against a
// double-precision reference of the same recipe, on random inputs over head sizes 64 / 128 / 256 with full and partial rotary, head counts, page sizes,
// padding slots, no cache, rows that are column slices of a wider row, and value extremes. Gate copy and V cache are exact; q and the K cache may differ from the double arithmetic by one e4m3 step on at most 2 %
// of their values (the reduction order of the sum of squares and the bf16 roundings differ in the last bit); bytes the op must not touch keep their fill.
// Also: every bf16 bit pattern through the V path equals the e4m3fn conversion; a block table equals the physical slots it maps to; rejections.
#include <math.h>

#include "attn.h"
#include "dev_test.h"

static void put(uint16_t *p, size_t i, double v) { p[i] = test_bf16((float)v); }
static double get(const uint16_t *p, size_t i) { return test_f32_of_bf16(p[i]); }

typedef struct {
  int T, hd, rot, nq, nkv, page, cache, pad, extreme, wide;
  uint64_t seed;
} cfg;
#define BASE_CFG { .T = 17, .hd = 128, .rot = 128, .nq = 6, .nkv = 2, .page = 16, .cache = 1, .pad = 1, .wide = 1 }

typedef struct {
  cfg c;
  int ld, nblk;
  uint16_t *x;   // [T][ld]: q|gate per head, k, v, then 24 spare columns when wide
  uint16_t *qwt, *kwt, *cs;
  int64_t *pos, *slot;
  float vs;
} in;

#define MAXPOS 700

static in gen(cfg c) {
  in s = {.c = c, .vs = 0.9f};
  test_seed(c.seed * 7919 + 12345);
  const int hd = c.hd, half = c.rot / 2;
  s.ld = (c.nq * 2 + 2 * c.nkv) * hd + (c.wide ? 24 : 0);
  s.x = malloc((size_t)c.T * s.ld * 2 + 16);
  for (size_t i = 0; i < (size_t)c.T * s.ld; i++) {
    double v = test_normal();
    if (c.extreme) {
      const double u = test_uniform(), r = test_normal();
      if (u < 0.02) v = fmax(-3e4, fmin(3e4, 1e4 * r));
      else if (u < 0.025) v = 0;
      else if (u < 0.035) v = 1e-7 * r;
    }
    put(s.x, i, v);
  }
  s.qwt = malloc((size_t)hd * 2);
  s.kwt = malloc((size_t)hd * 2);
  for (int i = 0; i < hd; i++) put(s.qwt, i, 1 + 0.3 * test_normal());
  for (int i = 0; i < hd; i++) put(s.kwt, i, 1 + 0.3 * test_normal());
  s.cs = malloc((size_t)MAXPOS * c.rot * 2);
  for (int p = 0; p < MAXPOS; p++)
    for (int i = 0; i < half; i++) {
      put(s.cs, (size_t)p * c.rot + i, cos(test_uniform() * 6));
      put(s.cs, (size_t)p * c.rot + half + i, sin(test_uniform() * 6));
    }
  s.pos = malloc((size_t)c.T * 8 + 8);
  for (int i = 0; i < c.T; i++) s.pos[i] = (int64_t)(test_u64() % MAXPOS);
  s.slot = malloc((size_t)c.T * 8 + 8);
  s.nblk = (c.T + c.page - 1) / c.page + 3;
  const int ns = s.nblk * c.page;
  int64_t *perm = malloc((size_t)ns * 8);
  for (int i = 0; i < ns; i++) perm[i] = i;
  for (int i = ns - 1; i > 0; i--) { const int j = (int)(test_u64() % (uint64_t)(i + 1)); const int64_t t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
  for (int t = 0; t < c.T; t++) s.slot[t] = c.pad && test_uniform() < 0.2 ? -1 : perm[t];
  free(perm);
  return s;
}

static int32_t *idx_dev(const int64_t *v, size_t n) {
  int32_t *h = malloc(n * 4 + 4);
  for (size_t i = 0; i < n; i++) h[i] = (int32_t)v[i];
  int32_t *d = dput(h, n * 4);
  free(h);
  return d;
}

// Runs the op on s with these slots (and block table, or NULL); returns the op's code and fills the outputs
static int launch(const in *s, const int64_t *slot, const int *table, uint8_t *q, uint16_t *gate, uint8_t *kv) {
  const cfg *c = &s->c;
  const size_t T = (size_t)c->T, qn = T * c->nq * c->hd, kvn = (size_t)s->nblk * c->nkv * c->page * 2 * c->hd;
  const int hd = c->hd;
  const float sc[3] = {0.7f, 1.3f, s->vs};
  uint8_t *fill = malloc(kvn);
  memset(fill, 0x55, kvn);
  uint8_t *dx = dput(s->x, T * s->ld * 2), *dq = dput(NULL, qn), *dkv = c->cache ? dput(fill, kvn) : NULL;
  void *dg = dput(NULL, qn * 2);
  free(fill);
  const long hs = (long)c->page * 2 * hd;
  QKArgs a = {.q_gate = dx, .k = dx + 2L * c->nq * 2 * hd, .v = dx + 2L * (c->nq * 2 + c->nkv) * hd, .q_out = dq, .gate_out = dg,
              .q_w = dput(s->qwt, (size_t)hd * 2), .k_w = dput(s->kwt, (size_t)hd * 2), .cs = dput(s->cs, (size_t)MAXPOS * c->rot * 2),
              .pos = idx_dev(s->pos, T), .slot = c->cache ? idx_dev(slot, T) : NULL, .bt = table ? dput(table, (size_t)s->nblk * 4) : NULL,
              .kc = dkv, .vc = dkv ? dkv + hd : NULL, .q_scale = dput(sc, 12), .k_scale = dput(sc + 1, 8), .v_scale = dput(sc + 2, 4),
              .q_gate_st = s->ld, .k_st = s->ld, .v_st = s->ld, .q_out_st = c->nq * hd, .gate_out_st = c->nq * hd, .cache_st = c->rot,
              .pos_st = 1, .block_st = c->nkv * hs, .page_st = 2 * hd, .head_st = hs, .block_size = c->page,
              .block_shift = (c->page & (c->page - 1)) ? -1 : __builtin_ctz((unsigned)c->page), .nq = c->nq, .nkv = c->nkv, .head_dim = hd,
              .rotary_dim = c->rot, .half = c->rot / 2, .has_cache = c->cache, .eps = 1e-6f,
              .norm_beta = 1.0f};
  const int rc = op_qk_rope_cache(&a, c->T);
  dev_sync();
  if (!rc && T) {
    dget(q, dq, qn);
    dget(gate, dg, qn * 2);
    if (dkv) dget(kv, dkv, kvn);
  }
  dev_free(dx); dev_free(dq); dev_free(dg); dev_free(dkv);
  dev_free((void *)a.q_w); dev_free((void *)a.k_w); dev_free((void *)a.cs); dev_free((void *)a.pos); dev_free((void *)a.slot); dev_free((void *)a.bt);
  dev_free((void *)a.q_scale); dev_free((void *)a.k_scale); dev_free((void *)a.v_scale);
  return rc;
}

// What the op must produce on s: q, gate and the cache, with the absolute slack the fp8 codes of q and K may differ by (kvslack < 0: an exact byte). A
// rotated value is a difference of two products, so one bf16 ulp of a normalised input (the last bit of the sum of squares decides it) moves it by up to
// 2^-7 of the products' size, however small the difference is.
static void reference(const in *s, uint8_t *q8, uint16_t *gate, uint8_t *kv, float *qslack, float *kvslack) {
  const cfg *c = &s->c;
  const int hd = c->hd, rot = c->rot, half = rot / 2, nq = c->nq, nkv = c->nkv;
  const float rs = 1.0f / 0.7f, ks = 1.3f;
  double n[256], o[256];
  for (int t = 0; t < c->T; t++)
    for (int head = 0; head < nq + nkv; head++) {
      const int is_k = head >= nq, lh = is_k ? head - nq : head;
      const size_t col = is_k ? (size_t)(nq * 2 + lh) * hd : (size_t)lh * 2 * hd, row = (size_t)t * s->ld;
      double ss = 0;
      for (int i = 0; i < hd; i++) { const double v = get(s->x, row + col + i); ss += v * v; }
      const double inv = 1 / sqrt(ss / hd + 1e-6);
      for (int i = 0; i < hd; i++) n[i] = test_round_bf16(get(s->x, row + col + i) * inv * (get(is_k ? s->kwt : s->qwt, i) + 1.0));
      memcpy(o, n, sizeof n);
      double slack[256];
      for (int i = 0; i < hd; i++) slack[i] = 0x1p-7 * fabs(n[i]);
      for (int i = 0; i < half; i++) {
        const size_t p = (size_t)s->pos[t] * rot + i;
        const double cs = get(s->cs, p), sn = get(s->cs, p + half);
        o[i] = test_round_bf16(n[i] * cs - n[i + half] * sn);
        o[i + half] = test_round_bf16(n[i + half] * cs + n[i] * sn);
        slack[i] = 0x1p-7 * (fabs(n[i] * cs) + fabs(n[i + half] * sn));
        slack[i + half] = 0x1p-7 * (fabs(n[i + half] * cs) + fabs(n[i] * sn));
      }
      if (!is_k) {
        for (int i = 0; i < hd; i++) {
          q8[(size_t)t * nq * hd + (size_t)lh * hd + i] = fp8_enc(fmin(fmax(o[i] * rs, -448), 448));
          qslack[(size_t)t * nq * hd + (size_t)lh * hd + i] = (float)(slack[i] * rs);
          gate[(size_t)t * nq * hd + (size_t)lh * hd + i] = s->x[row + col + hd + i];
        }
      } else if (c->cache && s->slot[t] >= 0) {
        const int64_t sl = s->slot[t];
        const size_t at = (size_t)(sl / c->page) * nkv * c->page * 2 * hd + (size_t)(sl % c->page) * 2 * hd + (size_t)lh * c->page * 2 * hd;
        for (int i = 0; i < hd; i++) {
          kv[at + i] = fp8_enc(o[i] / ks);
          kvslack[at + i] = (float)(slack[i] / ks);
          kv[at + hd + i] = fp8_enc((float)get(s->x, row + (size_t)(nq * 2 + nkv + lh) * hd + i) / s->vs);
        }
      }
    }
}

// got within one e4m3 step (or the slack) of want where slack >= 0, exact elsewhere; at most 2 % of the loose values differ at all
static void cmp_fp8(const char *what, const char *name, const uint8_t *got, const uint8_t *want, const float *slack, size_t n) {
  size_t exact_bad = 0, step_bad = 0, off = 0, nloose = 0;
  for (size_t i = 0; i < n; i++) {
    if (got[i] == want[i]) { nloose += slack[i] >= 0; continue; }
    const double a = fp8_dec(got[i]), b = fp8_dec(want[i]);
    if (slack[i] < 0) { exact_bad++; continue; }
    nloose++;
    off++;
    step_bad += !(fabs(a - b) <= fmax(0.13 * fabs(b), 0x1p-9 * 1.01) + slack[i]);
  }
  CHECK(exact_bad == 0, "%s: %s: %zu exact bytes differ", name, what, exact_bad);
  CHECK(step_bad == 0 && off * 50 <= nloose, "%s: %s: %zu of %zu values differ, %zu by more than one e4m3 step", name, what, off, nloose, step_bad);
}

static void check(const char *name, const in *s) {
  const cfg *c = &s->c;
  const size_t qn = (size_t)c->T * c->nq * c->hd, kvn = (size_t)s->nblk * c->nkv * c->page * 2 * c->hd;
  uint8_t *q = calloc(qn + 1, 1), *want_q = calloc(qn + 1, 1), *kv = malloc(kvn), *want_kv = malloc(kvn);
  float *qslack = malloc((qn + 1) * 4), *kvslack = malloc(kvn * 4);
  uint16_t *g = calloc(qn + 1, 2), *want_g = calloc(qn + 1, 2);
  memset(kv, 0x55, kvn);
  memset(want_kv, 0x55, kvn);
  for (size_t i = 0; i < kvn; i++) kvslack[i] = -1;
  const int rc = launch(s, s->slot, NULL, q, g, kv);
  CHECK(rc == 0, "%s: op returned %d", name, rc);
  if (rc) return;
  reference(s, want_q, want_g, want_kv, qslack, kvslack);
  test_same(name, g, want_g, qn * 2);
  cmp_fp8("q", name, q, want_q, qslack, qn);
  if (c->cache) cmp_fp8("cache", name, kv, want_kv, kvslack, kvn);
  free(q); free(want_q); free(kv); free(want_kv); free(qslack); free(kvslack); free(g); free(want_g);
}

static void sweep(cfg c) {
  char name[160];
  snprintf(name, sizeof name, "hd%d rot%d heads %d/%d T%d page%d cache%d pad%d ex%d wide%d seed%d", c.hd, c.rot, c.nq, c.nkv, c.T, c.page, c.cache, c.pad,
           c.extreme, c.wide, (int)c.seed);
  const in s = gen(c);
  check(name, &s);
  free(s.x); free(s.qwt); free(s.kwt); free(s.cs); free(s.pos); free(s.slot);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  const cfg base = BASE_CFG;
  const int hr[][2] = {{64, 64}, {64, 32}, {128, 128}, {128, 64}, {128, 16}, {256, 64}, {256, 256}, {256, 128}};
  for (int h = 0; h < 8; h++)
    for (int ti = 0; ti < 4; ti++)
      for (int ex = 0; ex < 2; ex++) {
        cfg c = base;
        c.hd = hr[h][0]; c.rot = hr[h][1]; c.T = (int[]){1, 2, 17, 513}[ti]; c.extreme = ex; c.seed = (uint64_t)(c.T + c.hd);
        sweep(c);
      }
  { cfg c = base; c.T = 0; sweep(c); }
  const int heads[][2] = {{1, 1}, {4, 1}, {24, 4}, {16, 2}, {48, 8}};
  for (int i = 0; i < 5; i++) { cfg c = base; c.hd = 256; c.rot = 64; c.nq = heads[i][0]; c.nkv = heads[i][1]; c.T = 130; c.extreme = 1; sweep(c); }
  for (int r = 0; r < 2; r++) { cfg c = base; c.hd = r ? 128 : 256; c.rot = r ? 128 : 64; c.T = 97; c.extreme = 1; sweep(c); }
  for (int pg = 0; pg < 5; pg++) { cfg c = base; c.page = (int[]){1, 16, 32, 64, 544}[pg]; c.hd = 256; c.rot = 64; c.T = 300; c.extreme = 1; sweep(c); }
  { cfg c = base; c.hd = 256; c.rot = 64; c.T = 33; c.extreme = 1; c.cache = 0; sweep(c); }
  { cfg c = base; c.hd = 256; c.rot = 64; c.T = 33; c.extreme = 1; c.pad = 0; sweep(c); c.pad = 1; c.wide = 0; sweep(c); }
  { cfg c = base; c.hd = 256; c.rot = 64; c.nq = 24; c.nkv = 4; c.T = 4096; c.extreme = 1; c.page = 64; sweep(c); }
  for (int sd = 0; sd < 4; sd++) { cfg c = base; c.hd = 256; c.rot = 64; c.nq = 24; c.nkv = 4; c.T = 257; c.extreme = 1; c.seed = 100 + (uint64_t)sd; sweep(c); }

  // every bf16 pattern (NaN, inf, overflow, subnormals) through the V path, scale 1, equals the e4m3fn conversion
  {
    cfg c = base;
    c.T = 256; c.rot = 128; c.nq = 1; c.nkv = 2; c.pad = 0; c.wide = 0; c.seed = 3;
    in s = gen(c);
    s.vs = 1.0f;
    for (int t = 0; t < 256; t++) {
      s.slot[t] = t;
      for (int j = 0; j < 256; j++) s.x[(size_t)t * s.ld + 4 * 128 + j] = (uint16_t)(t * 256 + j);
    }
    check("all bf16 patterns", &s);
  }

  // logical slots through a shuffled block table are the physical slots the table maps them to (power-of-two page and not; padding)
  const int pages[3] = {16, 64, 24};
  for (int k = 0; k < 3; k++) {
    cfg c = base;
    c.hd = 128; c.rot = 64; c.nq = 2; c.nkv = 2; c.T = 300; c.page = pages[k]; c.pad = 0; c.seed = 11;
    in s = gen(c);
    int *table = malloc((size_t)s.nblk * 4);
    int64_t *logical = malloc(300 * 8), *phys = malloc(300 * 8);
    for (int i = 0; i < s.nblk; i++) table[i] = i;
    for (int i = s.nblk - 1; i > 0; i--) { const int j = (int)(test_u64() % (uint64_t)(i + 1)); const int t = table[i]; table[i] = table[j]; table[j] = t; }
    for (int t = 0; t < 300; t++) {
      logical[t] = t % 7 ? t : -1;
      phys[t] = logical[t] < 0 ? -1 : (int64_t)table[logical[t] / c.page] * c.page + logical[t] % c.page;
    }
    const size_t qn = 300 * 2 * 128, kvn = (size_t)s.nblk * 2 * c.page * 256;
    uint8_t *q[2] = {malloc(qn), malloc(qn)}, *kv[2] = {malloc(kvn), malloc(kvn)};
    uint16_t *g[2] = {malloc(qn * 2), malloc(qn * 2)};
    CHECK(launch(&s, phys, NULL, q[0], g[0], kv[0]) == 0 && launch(&s, logical, table, q[1], g[1], kv[1]) == 0, "block table page %d: op failed", c.page);
    CHECK(!memcmp(kv[0], kv[1], kvn) && !memcmp(q[0], q[1], qn) && !memcmp(g[0], g[1], qn * 2), "block table page %d: output differs from physical slots", c.page);
  }

  // what the op rejects itself: an error code, nothing launched
  const int bad_hd[] = {96, 512};
  for (int i = 0; i < 2; i++) {
    QKArgs a = {.head_dim = bad_hd[i], .nq = 2, .nkv = 1};
    CHECK(op_qk_rope_cache(&a, 4) == -1, "head_dim %d not rejected", bad_hd[i]);
  }
  return test_end();
}
