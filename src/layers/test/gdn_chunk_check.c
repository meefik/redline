// The chunked gated-delta-rule prefill kernels: gdn_kkt (A = (I + tril(beta K K^T e^(g_i - g_j), -1))^-1 per 64-token chunk, bf16) and gdn_scan (the chunk scan o and
// the state recurrence, h0 the fp16 state cache, final state, prefix-cache checkpoints). Two kinds of reference:
// - the mathematics in double: the inverse per chunk (the rms error must stay within that of the Triton kernel, stored in the golden, plus 2 %); the scan against the
//   sequential recurrence S = e^g S, S += beta (v - S k) k^T, o = scale S q (relative L2 error of o and of the final state under 2e-2: the kernel rounds S, r, P, vn to
//   bf16 as FLA does), with the engine's whole pipeline (gdn_kkt then gdn_scan);
// - goldens of the Triton path on small shapes (gdn_chunk_*.gold: A, o), for what depends on its rounding: A within
//   1e-4 of the elements (at most 1e-3 apart), o within 2e-4 relative L2, 1e-3 max and 1e-3 of the elements differing (the two round P vn and sum e^g q S^T in another
//   order) of the Triton o fed the same A. That o is the Triton path's with one change, the one point this scan adds to it: the state is rounded to fp16 after every
//   64-token chunk (without the change the reference gives the earlier goldens byte for byte);
//   the golden of the final and checkpoint states (the Triton scan's fp32, SHA-256) is gone: this scan rounds them to fp16, checked against the recurrence and, for a checkpoint, bit for bit against the final state of the prefix run; the cases whose golden started from an fp32 or bf16
//   state are checked against the recurrence only.
// Inputs: varlen batches with tails, 1-token and chunk-boundary sequences, a long one, a dense batch (B = 2, no cu_seqlens); with and without an initial state
// (fp16) and a final state; checkpoints incl. a sequence with none, chunk 0 (the initial state) and one past the sequence's end; Qwen3.8's head counts (16 q / k,
// 48 v) and Qwen4's (16 / 32) next to the golden shapes (1 q / k head, 1 or 3 v heads). A checkpoint equals the final state of the same kernel on that sequence's prefix
// alone, several per sequence; asking for them leaves outputs and final states unchanged, and rows not assigned untouched.
#include "gdn.h"
#include "layer_test.h"

#define HD 128   // key and value width
#define BT 64    // tokens per chunk

typedef struct {
  int B, T, Hg, H, N, varlen;   // B rows of T tokens (a dense batch), or one row of all the tokens with N sequences at cu
  int *cu;                      // N + 1 offsets of the sequences in the flattened tokens
  uint16_t *q, *k, *v;          // (B T, Hg, HD), (B T, Hg, HD), (B T, H, HD)
  float *g, *beta, *h0f;        // (B T, H) log gate, (B T, H), (N, H, HD, HD)
} Chunk;
typedef struct { int seq, j, c0, n; } Blk;   // chunk j of sequence seq: n tokens from c0

static Chunk make_chunk(int Hg, int H, int B, int T, const int *lens, int N, int seed) {
  Chunk c = {lens ? 1 : B, 0, Hg, H, lens ? N : B, lens != NULL, malloc((size_t)(N + 1) * sizeof(int)), 0, 0, 0, 0, 0, 0};
  if (lens) {
    c.cu[0] = 0;
    for (int i = 0; i < N; i++) c.cu[i + 1] = c.cu[i] + lens[i];
    T = c.cu[N];
  } else {
    for (int i = 0; i <= N; i++) c.cu[i] = i * T;
  }
  c.T = T;
  const size_t nt = (size_t)c.B * T, s = (size_t)seed * 100;
  const float sc = (float)(1 / sqrt(128.0));
  float *f = det_n(s, nt * Hg * HD);
  c.q = bf16_of(f, nt * Hg * HD, sc);
  free(f);
  f = det_n(s + 1, nt * Hg * HD);
  c.k = bf16_of(f, nt * Hg * HD, sc);
  free(f);
  f = det_n(s + 2, nt * H * HD);
  c.v = bf16_of(f, nt * H * HD, 0.5f);
  free(f);
  c.g = det_u(s + 3, nt * H);
  for (size_t i = 0; i < nt * H; i++) c.g[i] = -c.g[i] * 0.2f;
  c.beta = det_u(s + 4, nt * H);
  c.h0f = det_n(s + 5, (size_t)c.N * H * HD * HD);
  for (size_t i = 0; i < (size_t)c.N * H * HD * HD; i++) c.h0f[i] *= 0.1f;
  return c;
}

static Blk *blocks(const Chunk *c, int *nb) {
  Blk *b = malloc(((size_t)c->B * c->T / BT + (size_t)c->N + 1) * sizeof *b);
  int n = 0;
  for (int s = 0; s < c->N; s++)
    for (int j = 0, c0 = c->cu[s]; c0 < c->cu[s + 1]; c0 += BT, j++) b[n++] = (Blk){s, j, c0, c->cu[s + 1] - c0 < BT ? c->cu[s + 1] - c0 : BT};
  *nb = n;
  return b;
}

// the chunk-local (64 tokens, restarting at every sequence start) cumulative sum of g, in double, as float
static float *local_cumsum(const Chunk *c) {
  int nb;
  Blk *b = blocks(c, &nb);
  float *gc = malloc((size_t)c->B * c->T * c->H * 4 + 16);
  for (int i = 0; i < nb; i++)
    for (int h = 0; h < c->H; h++) {
      double s = 0;
      for (int t = b[i].c0; t < b[i].c0 + b[i].n; t++) { s += c->g[(size_t)t * c->H + h]; gc[(size_t)t * c->H + h] = (float)s; }
    }
  free(b);
  return gc;
}

static double *dbl_bf(const uint16_t *x, size_t n) {
  double *d = malloc(n * 8 + 16);
  for (size_t i = 0; i < n; i++) d[i] = bfd(x[i]);
  return d;
}
static double *dbl_h(const uint16_t *x, size_t n) {
  double *d = malloc(n * 8);
  for (size_t i = 0; i < n; i++) d[i] = test_f32_of_fp16(x[i]);
  return d;
}
// rms error of A against the float64 (I + tril(bf16(beta k) k^T e^(g_i - g_j), -1))^-1 of every chunk and head, as the kernel forms it (beta k rounded to bf16
// first, as FLA does); only the n x n block of a short chunk counts
static double kkt_rms(const Chunk *c, const float *gc, const uint16_t *A) {
  static double a[BT][BT], x[BT][BT];
  static float kb[BT][HD];
  int nb;
  Blk *bl = blocks(c, &nb);
  double se = 0;
  size_t cnt = 0;
  for (int i = 0; i < nb; i++)
    for (int h = 0; h < c->H; h++) {
      const int n = bl[i].n, c0 = bl[i].c0, hg = h / (c->H / c->Hg);
      const uint16_t *kk = c->k + ((size_t)c0 * c->Hg + (size_t)hg) * HD;
      for (int r = 0; r < n; r++)
        for (int d = 0; d < HD; d++) kb[r][d] = test_round_bf16(test_f32_of_bf16(kk[(size_t)r * c->Hg * HD + d]) * c->beta[(size_t)(c0 + r) * c->H + (size_t)h]);
      for (int r = 0; r < n; r++)
        for (int j = 0; j < r; j++) {
          double s = 0;
          for (int d = 0; d < HD; d++) s += (double)kb[r][d] * bfd(kk[(size_t)j * c->Hg * HD + d]);
          a[r][j] = s * exp((double)gc[(size_t)(c0 + r) * c->H + (size_t)h] - (double)gc[(size_t)(c0 + j) * c->H + (size_t)h]);
        }
      for (int r = 0; r < n; r++)
        for (int j = 0; j <= r; j++) {
          double s = r == j;
          for (int m = j; m < r; m++) s -= a[r][m] * x[m][j];
          x[r][j] = s;
        }
      for (int r = 0; r < n; r++)
        for (int j = 0; j < n; j++) {
          const double e = bfd(A[((size_t)(c0 + r) * c->H + (size_t)h) * BT + (size_t)j]) - (j <= r ? x[r][j] : 0);
          se += e * e;
          cnt++;
        }
    }
  free(bl);
  return sqrt(se / (double)cnt);
}

// the share of A's block entries that differ from b's, and the largest difference
static void a_diff(const Chunk *c, const uint16_t *A, const uint16_t *b, double *frac, double *mx) {
  int nb;
  Blk *bl = blocks(c, &nb);
  size_t cnt = 0, diff = 0;
  *mx = 0;
  for (int i = 0; i < nb; i++)
    for (int r = 0; r < bl[i].n; r++)
      for (int h = 0; h < c->H; h++)
        for (int j = 0; j < bl[i].n; j++) {
          const size_t at = ((size_t)(bl[i].c0 + r) * c->H + (size_t)h) * BT + (size_t)j;
          const double d = fabs(bfd(A[at]) - bfd(b[at]));
          diff += d != 0;
          *mx = test_max(*mx, d);
          cnt++;
        }
  free(bl);
  *frac = (double)diff / (double)cnt;
}

// the gated delta rule as its sequential recurrence in float64, no chunking and no bf16 rounding points; the per-token gate is the difference of the chunk-local
// cumulative sums. o (T, H, HD) and the final states (N, H, HD, HD); h0 (N, H, HD, HD) or NULL
static void scan_ref(const Chunk *c, const float *gc, const float *h0, double *o, double *ht) {
  const int H = c->H, grp = H / c->Hg;
  const double scale = 1 / sqrt(128.0);
  double *S = malloc((size_t)H * HD * HD * 8), kt[HD], qt[HD];
  for (int n = 0; n < c->N; n++) {
    for (size_t i = 0; i < (size_t)H * HD * HD; i++) S[i] = h0 ? h0[(size_t)n * H * HD * HD + i] : 0;
    for (int t = c->cu[n]; t < c->cu[n + 1]; t++)
      for (int h = 0; h < H; h++) {
        const double gt = (double)gc[(size_t)t * H + (size_t)h] - ((t - c->cu[n]) % BT ? (double)gc[(size_t)(t - 1) * H + (size_t)h] : 0), e = exp(gt);
        const size_t hg = (size_t)(h / grp);
        for (int d = 0; d < HD; d++) { kt[d] = bfd(c->k[((size_t)t * c->Hg + hg) * HD + (size_t)d]); qt[d] = bfd(c->q[((size_t)t * c->Hg + hg) * HD + (size_t)d]); }
        for (int vi = 0; vi < HD; vi++) {
          double *row = S + ((size_t)h * HD + (size_t)vi) * HD, dot = 0, od = 0;
          for (int d = 0; d < HD; d++) { row[d] *= e; dot += row[d] * kt[d]; }
          const double u = (bfd(c->v[((size_t)t * H + (size_t)h) * HD + (size_t)vi]) - dot) * c->beta[(size_t)t * H + (size_t)h];
          for (int d = 0; d < HD; d++) { row[d] += u * kt[d]; od += row[d] * qt[d]; }
          o[((size_t)t * H + (size_t)h) * HD + (size_t)vi] = od * scale;
        }
      }
    memcpy(ht + (size_t)n * H * HD * HD, S, (size_t)H * HD * HD * 8);
  }
  free(S);
}

static void run_kkt(const Chunk *c, const float *gc, uint16_t *A) {
  const size_t nt = (size_t)c->B * c->T;
  int nb;
  Blk *bl = blocks(c, &nb);
  int *pairs = malloc((size_t)nb * 8);
  for (int i = 0; i < nb; i++) { pairs[2 * i] = bl[i].seq; pairs[2 * i + 1] = bl[i].j; }
  void *dk = dput(c->k, nt * c->Hg * HD * 2), *db = dput(c->beta, nt * (size_t)c->H * 4), *dg = dput(gc, nt * (size_t)c->H * 4), *da = dput(NULL, nt * (size_t)c->H * BT * 2);
  void *dcu = c->varlen ? dput(c->cu, (size_t)(c->N + 1) * 4) : NULL, *dci = c->varlen ? dput(pairs, (size_t)nb * 8) : NULL;
  const GKArgs a = {dk, db, dg, da, dcu, dci, c->T, c->H, c->Hg, c->varlen};
  MUST0(op_gdn_kkt(&a, nb));
  dget(A, da, nt * (size_t)c->H * BT * 2);
  FREE_ALL(dev_free, dk, db, dg, da, dcu, dci);
  free(pairs);
  free(bl);
}

typedef struct {
  const uint16_t *h0;   // fp16 initial states; NULL: none
  int final;           // store the final state
  const int *ck, *rows;   // checkpoint chunk and buffer row per (sequence, checkpoint); NULL: none
  int nck, ck_rows;
} ScanOpt;

// o (T, H, HD) bf16, ht (N, H, HD, HD) fp16 when asked, cks (ck_rows, H, HD, HD) fp16 (7.0 where nothing is stored)
static void run_scan(const Chunk *c, const float *gc, const uint16_t *A, const ScanOpt *z, uint16_t *o, uint16_t *ht, uint16_t *cks) {
  const size_t nt = (size_t)c->B * c->T, hvk = (size_t)c->H * HD * HD;
  uint16_t *o3 = malloc(nt * (size_t)c->H * HD * 2);
  for (size_t i = 0; i < nt * (size_t)c->H * HD; i++) o3[i] = 0x4040;   // 3.0: a row the kernel does not write shows
  void *dq = dput(c->q, nt * c->Hg * HD * 2), *dk = dput(c->k, nt * c->Hg * HD * 2), *dv = dput(c->v, nt * (size_t)c->H * HD * 2), *dg = dput(gc, nt * (size_t)c->H * 4);
  void *db = dput(c->beta, nt * (size_t)c->H * 4), *dA = dput(A, nt * (size_t)c->H * BT * 2), *dout = dput(o3, nt * (size_t)c->H * HD * 2);
  void *dh0 = z->h0 ? dput(z->h0, (size_t)c->N * hvk * 2) : NULL, *dht = z->final ? dput(NULL, (size_t)c->N * hvk * 2) : NULL;
  void *dcu = c->varlen ? dput(c->cu, (size_t)(c->N + 1) * 4) : NULL;
  void *dckc = z->ck ? dput(z->ck, (size_t)c->N * (size_t)z->nck * 4) : NULL, *dckr = z->ck ? dput(z->rows, (size_t)c->N * (size_t)z->nck * 4) : NULL, *dcks = NULL;
  if (z->ck) {
    uint16_t *seven = malloc((size_t)z->ck_rows * hvk * 2);
    for (size_t i = 0; i < (size_t)z->ck_rows * hvk; i++) seven[i] = test_fp16(7.0f);
    dcks = dput(seven, (size_t)z->ck_rows * hvk * 2);
    free(seven);
  }
  const GSArgs a = {dq, dk, dv, dg, db, dA, dout, dh0, dht, dcu, dckc, dckr, dcks, (float)(1 / sqrt(128.0)), c->T, c->H, c->Hg, z->h0 != NULL, z->final, z->ck ? z->nck : 0, c->varlen};
  MUST0(op_gdn_scan(&a, c->N));
  dget(o, dout, nt * (size_t)c->H * HD * 2);
  if (dht) dget(ht, dht, (size_t)c->N * hvk * 2);
  if (dcks) dget(cks, dcks, (size_t)z->ck_rows * hvk * 2);
  FREE_ALL(dev_free, dq, dk, dv, dg, db, dA, dout, dh0, dht, dcu, dckc, dckr, dcks);
  free(o3);
}

// scan outputs of the engine's A against the recurrence; returns nothing, checks
static void scan_vs_recurrence(const char *what, const Chunk *c, const float *gc, const uint16_t *A, const uint16_t *h0) {
  const size_t nt = (size_t)c->B * c->T, hvk = (size_t)c->H * HD * HD;
  uint16_t *o = malloc(nt * (size_t)c->H * HD * 2);
  uint16_t *ht = malloc((size_t)c->N * hvk * 2);
  const ScanOpt z = {h0, 1, NULL, NULL, 0, 0};
  run_scan(c, gc, A, &z, o, ht, NULL);
  float *h0r = NULL;
  if (h0) { h0r = malloc((size_t)c->N * hvk * 4); for (size_t i = 0; i < (size_t)c->N * hvk; i++) h0r[i] = test_f32_of_fp16(h0[i]); }
  double *ro = malloc(nt * (size_t)c->H * HD * 8), *rht = malloc((size_t)c->N * hvk * 8);
  scan_ref(c, gc, h0r, ro, rht);
  double *go = dbl_bf(o, nt * (size_t)c->H * HD), *ght = dbl_h(ht, (size_t)c->N * hvk);
  const double e_o = rel_norm(go, ro, nt * (size_t)c->H * HD), e_s = rel_norm(ght, rht, (size_t)c->N * hvk);
  CHECK(e_o < 2e-2, "%s: o against the recurrence: relative L2 error %.2e", what, e_o);
  CHECK(e_s < 2e-2, "%s: final state against the recurrence: relative L2 error %.2e", what, e_s);
  FREE_ALL(free, o, ht, h0r, ro, rht, go, ght);
}

typedef struct { const char *name; int Hg, H, B, T, nl, lens[5], h0dt, final, ck[3], seed; } Golden;   // h0dt -1: none; ck[0] -2: no checkpoints
static const Golden golden[] = {
  {"SA", 1, 3, 1, 0, 5, {1, 63, 64, 65, 129}, 0, 1, {-2}, 1},
  {"SB", 1, 3, 1, 0, 2, {63, 65}, -1, 1, {-2}, 2},
  {"SC", 1, 1, 1, 0, 1, {1000}, 2, 1, {9}, 3},
  {"SD", 1, 3, 1, 0, 3, {200, 64, 5}, 1, 0, {3, 0, 1}, 4},
  {"KD", 1, 3, 2, 130, 0, {0}, -1, 0, {-2}, 5},   // a dense batch, no cu_seqlens: kkt only here
};

static void golden_case(const Golden *g) {
  char file[64];
  test_gold gold;
  snprintf(file, sizeof file, "gdn_chunk_%s.gold", g->name);
  if (!CHECK(test_gold_open(&gold, file), "%s: golden file", g->name)) return;
  Chunk c = make_chunk(g->Hg, g->H, g->B, g->T, g->nl ? g->lens : NULL, g->nl ? g->nl : g->B, g->seed);
  const size_t nt = (size_t)c.B * c.T, nA = nt * (size_t)c.H * BT;
  const float *gc = test_gold_get(&gold, "gc", NULL, NULL, NULL, NULL);
  const uint16_t *A_tri = test_gold_get(&gold, "A", NULL, NULL, NULL, NULL);
  const double *rms_tri = test_gold_get(&gold, "rms", NULL, NULL, NULL, NULL);
  uint16_t *A = malloc(nA * 2);
  run_kkt(&c, gc, A);
  const double e_hip = kkt_rms(&c, gc, A);
  CHECK(e_hip <= 1.02 * *rms_tri, "%s: kkt rms error against float64 %.3e (Triton %.3e)", g->name, e_hip, *rms_tri);
  double frac, mx;
  a_diff(&c, A, A_tri, &frac, &mx);
  CHECK(frac < 1e-4 && mx <= 1e-3, "%s: kkt against Triton: %.1e of the elements differ, largest difference %.1e", g->name, frac, mx);
  if (g->nl) {
    const size_t no = nt * (size_t)c.H * HD, hvk = (size_t)c.H * HD * HD;
    uint16_t *h0 = g->h0dt >= 0 ? fp16_of(c.h0f, (size_t)c.N * hvk, 1) : NULL;
    int ck[8], rows[8];
    for (int n = 0; n < c.N; n++) { ck[n] = g->ck[0] == -2 ? 0 : g->ck[n]; rows[n] = c.N - 1 - n; }
    const ScanOpt z = {h0, g->final, g->ck[0] == -2 ? NULL : ck, rows, 1, c.N};
    uint16_t *o = malloc(no * 2);
    uint16_t *ht = malloc((size_t)c.N * hvk * 2), *cks = malloc((size_t)c.N * hvk * 2);
    run_scan(&c, gc, A_tri, &z, o, ht, cks);
    if (g->h0dt == 1 || g->h0dt < 0) {   // the goldens are the Triton scan's: its fp32 and bf16 initial states are not an input of this one
      const uint16_t *o_tri = test_gold_get(&gold, "o", NULL, NULL, NULL, NULL);
      double *go = dbl_bf(o, no), *gt = dbl_bf(o_tri, no);
      size_t differ = 0;
      double omx = 0;
      for (size_t i = 0; i < no; i++) { differ += o[i] != o_tri[i]; omx = test_max(omx, fabs(go[i] - gt[i])); }
      const double rel = rel_norm(go, gt, no);
      CHECK(rel < 2e-4 && omx < 1e-3 && (double)differ / (double)no < 1e-3, "%s: o against Triton: relative L2 %.1e, max %.1e, %.1e of the elements differ", g->name, rel, omx, (double)differ / (double)no);
      FREE_ALL(free, go, gt);
    }
    scan_vs_recurrence(g->name, &c, gc, A, h0);
    FREE_ALL(free, h0, o, ht, cks);
  }
  test_gold_close(&gold);
  free(A);
}

// Qwen3.8's (48 value heads) and Qwen4's (32) head counts: the whole pipeline against the recurrence
static void head_case(int hv, const int *lens, int n, int has_h0) {
  Chunk c = make_chunk(16, hv, 1, 0, lens, n, 7);
  char what[96];
  snprintf(what, sizeof what, "heads 16 / %d, %d sequences, %d tokens%s", hv, n, c.T, has_h0 ? ", fp16 h0" : "");
  float *gc = local_cumsum(&c);
  uint16_t *A = malloc((size_t)c.T * (size_t)hv * BT * 2);
  run_kkt(&c, gc, A);
  const double e = kkt_rms(&c, gc, A);
  CHECK(e < 2e-3, "%s: kkt rms error %.1e", what, e);
  uint16_t *h0 = has_h0 ? fp16_of(c.h0f, (size_t)n * (size_t)hv * HD * HD, 1) : NULL;
  scan_vs_recurrence(what, &c, gc, A, h0);
  free(h0);
  free(A);
  free(gc);
}

// a dense batch (no cu_seqlens): kkt (the golden above) and the scan against the recurrence on the same bytes
static void dense_case(void) {
  test_gold gold;
  if (!CHECK(test_gold_open(&gold, "gdn_chunk_KD.gold"), "KD: golden file")) return;
  Chunk c = make_chunk(1, 3, 2, 130, NULL, 2, 5);
  const float *gc = test_gold_get(&gold, "gc", NULL, NULL, NULL, NULL);
  uint16_t *A = malloc((size_t)c.B * c.T * 3 * BT * 2);
  run_kkt(&c, gc, A);
  uint16_t *h0 = fp16_of(c.h0f, (size_t)c.N * 3 * HD * HD, 1);
  scan_vs_recurrence("dense batch B = 2", &c, gc, A, h0);
  FREE_ALL(free, A, h0);
  test_gold_close(&gold);
}

// Three sequences with initial states in one call: each stored state equals the final state of the same kernel on the sequence's prefix alone
static int all_sevens(const uint16_t *x, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (x[i] != test_fp16(7.0f)) return 0;
  return 1;
}
static const int ck_lens[3] = {2000, 777, 300};
static void ckpt_case(const Chunk *c, const float *gc, const uint16_t *A, const int *chunks, int nck, const int *rows, int nrows, int expect_written) {
  const size_t hvk = (size_t)c->H * HD * HD, nt = (size_t)c->T, no = nt * (size_t)c->H * HD;
  char what[96];
  snprintf(what, sizeof what, "checkpoints (%d per sequence)", nck);
  uint16_t *hh = fp16_of(c->h0f, 3 * hvk, 1);
  uint16_t *oa = malloc(no * 2), *ob = malloc(no * 2);
  uint16_t *hta = malloc(3 * hvk * 2), *htb = malloc(3 * hvk * 2), *cks = malloc((size_t)(nrows + 1) * hvk * 2), *want = malloc(hvk * 2);
  const ScanOpt plain = {hh, 1, NULL, NULL, 0, 0}, with = {hh, 1, chunks, rows, nck, nrows + 1};
  run_scan(c, gc, A, &plain, oa, hta, NULL);
  run_scan(c, gc, A, &with, ob, htb, cks);
  test_same(what, oa, ob, no * 2);
  test_same(what, hta, htb, 3 * hvk * 2);
  int written = 0, start = 0;
  CHECK(all_sevens(cks + (size_t)nrows * hvk, hvk), "%s: the unassigned buffer row was written", what);
  for (int n = 0; n < 3; n++) {
    for (int i = 0; i < nck; i++) {
      const int ch = chunks[n * nck + i], r = rows[n * nck + i];
      const uint16_t *got = cks + (size_t)r * hvk;
      if (ch < 0 || ch * BT >= ck_lens[n]) {   // none, or past the sequence's end (chunk 0 is the initial state, in any sequence)
        CHECK(all_sevens(got, hvk), "%s: a row was written for an absent checkpoint (sequence %d, slot %d)", what, n, i);
        continue;
      }
      if (ch == 0) {
        for (size_t j = 0; j < hvk; j++) want[j] = hh[(size_t)n * hvk + j];
      } else {
        const int L = ch * BT;
        Chunk p = *c;
        int cu[2] = {0, L};
        p.N = 1; p.T = L; p.cu = cu;
        p.q = c->q + (size_t)start * c->Hg * HD; p.k = c->k + (size_t)start * c->Hg * HD; p.v = c->v + (size_t)start * c->H * HD;
        p.g = c->g + (size_t)start * c->H; p.beta = c->beta + (size_t)start * c->H;
        const ScanOpt one = {hh + (size_t)n * hvk, 1, NULL, NULL, 0, 0};
        uint16_t *o1 = malloc((size_t)L * (size_t)c->H * HD * 2);
        run_scan(&p, gc + (size_t)start * c->H, A + (size_t)start * c->H * BT, &one, o1, want, NULL);
        free(o1);
      }
      test_same(what, got, want, hvk * 2);
      written++;
    }
    start += ck_lens[n];
  }
  CHECK(written == expect_written, "%s: %d states stored, want %d", what, written, expect_written);
  FREE_ALL(free, hh, oa, ob, hta, htb, cks, want);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  for (size_t i = 0; i < sizeof golden / sizeof *golden; i++) golden_case(&golden[i]);
  head_case(48, (int[]){130, 64, 1, 257}, 4, 1);
  head_case(48, (int[]){65}, 1, 0);
  head_case(32, (int[]){200, 64, 5, 300}, 4, 1);
  head_case(32, (int[]){1, 63, 64, 65, 129}, 5, 0);
  head_case(32, (int[]){700}, 1, 1);
  dense_case();
  Chunk c = make_chunk(2, 6, 1, 0, ck_lens, 3, 9);
  float *gc = local_cumsum(&c);
  uint16_t *A = malloc((size_t)c.T * 6 * BT * 2);
  run_kkt(&c, gc, A);
  // sequence 0 after 960 tokens (15 chunks), sequence 1 none, sequence 2 after 64 tokens; a spare row
  ckpt_case(&c, gc, A, (int[]){15, -1, 1}, 1, (int[]){0, 2, 1}, 3, 2);
  // several per sequence, ascending, with chunk 0 and one past the end; the checkpoints and the final states are fp16
  ckpt_case(&c, gc, A, (int[]){1, 3, 31, 0, 5, 12, 2, 4, 9}, 3, (int[]){8, 7, 6, 5, 4, 3, 2, 1, 0}, 9, 8);
  return test_end();
}
