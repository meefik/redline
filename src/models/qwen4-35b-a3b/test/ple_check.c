// C test of Qwen4's n-gram layer (ple.c on the host, kernels/ple.hip, with op_lin for the two projections), on a reduced table (the primes, offsets and multipliers
// are built the way the model builds them from ngram_vocab_size_base 1000: 16 heads, 8 per n-gram, rows of 128):
//   ngram_rows + ngram_gather   the rows a token reads and the gathered embedding exactly (the hash as the model states it, tokens shifted by two with an end-of-text id
//               cutting the context) on random sequences with end-of-text ids in them, runs of them, a token after one, with and without a two-token context from a previous chunk
//   the layer   op_ple_gate and op_ple_conv against the double chain of the model on the key / value projections of the gathered rows; a sequence in chunks (the two-token
//               context and the conv state carried) gives exactly the bits of the whole; a verify step (all rows stream-added, op_ple_keep committing the state of the first n)
//               gives the state of processing those n alone
//   rejections of inputs the host functions and the ops cannot take
#include <stdlib.h>
#include <string.h>

#include "ple.h"
#include "model_test.h"

#define CH 8192
#define G 2048   // a stream's width
#define VOCAB 5000
#define EOS 7
#define SL 9   // rows of conv state

static int64_t mult[3], size[NGRAM_HEADS], off[NGRAM_HEADS];
static uint16_t *table;
static int64_t nrows;

static int is_prime(int64_t v) {
  for (int64_t d = 2; d * d <= v; d++)
    if (v % d == 0) return 0;
  return v >= 2;
}

static void make_table(void) {
  int64_t p = 999, total = 0;
  for (int h = 0; h < NGRAM_HEADS; h++) {   // head h: the (h + 1)-th prime after 999
    do p++; while (!is_prime(p));
    size[h] = p;
    off[h] = total;
    total += p;
  }
  const int64_t half = (INT64_MAX / VOCAB) / 2;
  for (int j = 0; j < 3; j++) mult[j] = 2 * (int64_t)(test_u64() % (uint64_t)half) + 1;
  nrows = (total + 127) / 128 * 128;
  table = rand_bf16((size_t)nrows * NGRAM_DIM, 1.0f);
}

// the model's _shift_right_ignore_eos: element p of the history shifted by `shift`: the token `shift` back, unless an end-of-text id sits between (then eos)
static int64_t shifted(const int32_t *h, int shift, int p) {
  if (!shift) return h[p];
  int prev_eos = -1;
  for (int j = 0; j < p; j++)
    if (h[j] == EOS) prev_eos = j;
  return p - (prev_eos + 1) >= shift && p - shift >= 0 ? h[p - shift] : EOS;
}

// the rows token i of a chunk reads, from hist = [two tokens of context | chunk]
static void rows_ref(const int32_t *hist, int T, int64_t *rows) {
  for (int i = 0; i < T; i++) {
    const int p = i + 2;
    const int64_t m2 = shifted(hist, 0, p) * mult[0] ^ shifted(hist, 1, p) * mult[1], m3 = m2 ^ shifted(hist, 2, p) * mult[2];
    for (int h = 0; h < NGRAM_HEADS / 2; h++) {
      rows[i * NGRAM_HEADS + h] = m2 % size[h] + off[h];
      rows[i * NGRAM_HEADS + NGRAM_HEADS / 2 + h] = m3 % size[NGRAM_HEADS / 2 + h] + off[NGRAM_HEADS / 2 + h];
    }
  }
}

static int32_t *tokens(int T, double eos_every) {
  int32_t *ids = malloc((size_t)T * 4);
  for (int i = 0; i < T; i++) {
    ids[i] = (int32_t)(test_u64() % VOCAB);
    if (eos_every > 0 && test_uniform() < 1.0 / eos_every) ids[i] = EOS;
  }
  return ids;
}

// the n-gram embedding of a chunk after its two tokens of context: [T][2048] bf16, through the engine's rows and gather; the rows are checked against the reference
static uint16_t *embed(const char *what, const int32_t *ids, int T, const int32_t ctx[2]) {
  int32_t *hist = malloc((size_t)(T + 2) * 4);
  hist[0] = ctx[0];
  hist[1] = ctx[1];
  memcpy(hist + 2, ids, (size_t)T * 4);
  int64_t *rows = malloc((size_t)T * NGRAM_HEADS * 8 + 8), *want = malloc((size_t)T * NGRAM_HEADS * 8 + 8);
  uint16_t *out = malloc((size_t)T * G * 2 + 2);
  const ngram_table tb = {table, NULL, nrows};
  rows_ref(hist, T, want);
  const int rc = ngram_rows(hist, T, mult, size, off, EOS, rows), rg = ngram_gather(&tb, rows, T * NGRAM_HEADS, out, 0);
  CHECK(rc == 0 && rg == 0, "%s: ngram_rows returns %d, ngram_gather %d", what, rc, rg);
  test_same(what, rows, want, (size_t)T * NGRAM_HEADS * 8);
  int bad = 0;
  for (int i = 0; i < T * NGRAM_HEADS && rg == 0; i++) bad += !!memcmp(out + (size_t)i * NGRAM_DIM, table + (size_t)rows[i] * NGRAM_DIM, NGRAM_DIM * 2);
  CHECK(!bad, "%s: %d of %d gathered rows are not the table's", what, bad, T * NGRAM_HEADS);
  free(hist); free(rows); free(want);
  return out;
}

static void check_host(void) {
  static const struct { int T; double eos_every; } cases[] = {{1, 0}, {2, 0}, {5, 3}, {64, 4}, {300, 10}, {40, 1.2}};
  const int32_t eos2[2] = {EOS, EOS};
  for (int i = 0; i < 6; i++) {
    int32_t *ids = tokens(cases[i].T, cases[i].eos_every);
    char what[64];
    snprintf(what, sizeof what, "T %d, an end-of-text every %g", cases[i].T, cases[i].eos_every);
    free(embed(what, ids, cases[i].T, eos2));
    free(ids);
  }
  const int32_t runs[9] = {EOS, EOS, 3, EOS, 4, 5, EOS, EOS, 9};
  free(embed("runs of end-of-text ids", runs, 9, eos2));
  // a chunk with the two tokens before it as its context reads the rows the whole sequence reads
  int32_t *ids = tokens(50, 6);
  uint16_t *whole = embed("a whole sequence", ids, 50, eos2);
  static const int cuts[] = {1, 2, 17, 49};
  for (int i = 0; i < 4; i++) {
    const int cut = cuts[i];
    const int32_t ctx[2] = {cut >= 2 ? ids[cut - 2] : EOS, ids[cut - 1]};
    uint16_t *part = embed("the rest of a sequence after its context", ids + cut, 50 - cut, ctx);
    CHECK(!memcmp(part, whole + (size_t)cut * G, (size_t)(50 - cut) * G * 2), "a chunk starting at token %d does not read the whole sequence's rows", cut);
    free(part);
  }
  free(whole); free(ids);
}

// ---- the layer
typedef struct { uint16_t *wk, *wq, *wc, *conv, *dwk, *dwq, *dwc, *dconv, *dkey_w, *dval_w; } ple_w;
static ple_w W;

typedef struct { uint16_t *state; int32_t ctx[2]; } ple_state;   // the conv state on the device

static ple_state fresh(void) {
  ple_state s = {dput(NULL, (size_t)SL * CH * 2), {EOS, EOS}};
  return s;
}
static ple_state clone(const ple_state *p) {
  ple_state s = {dput(to_host(p->state, (size_t)SL * CH * 2), (size_t)SL * CH * 2), {p->ctx[0], p->ctx[1]}};
  return s;
}

typedef struct { uint16_t *key, *value, *gv, *gvn; } mid;   // the chunk's device intermediates

// one chunk: ids, the stream [T][8192] on the device updated in place; carries the two-token context and the conv state of its first `keep` tokens (keep < 0: all)
static mid ple_chunk(ple_state *p, const int32_t *ids, int T, uint16_t *dstream, int keep) {
  uint16_t *e = embed("a chunk", ids, T, p->ctx), *de = dput(e, (size_t)T * G * 2);
  free(e);
  mid m;
  m.key = qlin(de, W.dkey_w, T, CH, G);
  m.value = qlin(de, W.dval_w, T, G, G);
  m.gv = dput(NULL, (size_t)T * CH * 2);
  m.gvn = dput(NULL, (size_t)T * CH * 2);
  const PleGateArgs ga = {dstream, m.key, m.value, W.dwk, W.dwq, W.dwc, m.gv, m.gvn, CH, T, 1e-6f};
  MUST0(op_ple_gate(&ga));
  uint16_t *next = dput(NULL, (size_t)SL * CH * 2);
  const PleConvArgs ca = {m.gv, m.gvn, W.dconv, p->state, next, dstream, CH, T};
  MUST0(op_ple_conv(&ca));
  if (keep >= 0) {   // a verify step: the state of the first `keep` rows from the old state and the rows' gvn
    int *dn = dput(&keep, 4);
    const PleKeepArgs ka = {p->state, m.gvn, dn, next};
    MUST0(op_ple_keep(&ka));
  }
  p->state = next;
  const int used = keep < 0 ? T : keep;
  const int32_t c0 = used >= 2 ? ids[used - 2] : used == 1 ? p->ctx[1] : p->ctx[0], c1 = used >= 1 ? ids[used - 1] : p->ctx[1];
  p->ctx[0] = c0;
  p->ctx[1] = c1;
  return m;
}

// the model's addend on the stream, in double: key / query norms, the signed square-root gate, the sigmoid-gated value, the norm of that and the dilated conv
static void layer_ref(const uint16_t *x, const uint16_t *key, const uint16_t *value, int T, double *gv, double *gvn, double *out) {
  for (int t = 0; t < T; t++)
    for (int g = 0; g < CH / G; g++) {
      double sk = 0, sq = 0;
      for (int i = 0; i < G; i++) {
        sk += bfd(key[(size_t)t * CH + g * G + i]) * bfd(key[(size_t)t * CH + g * G + i]);
        sq += bfd(x[(size_t)t * CH + g * G + i]) * bfd(x[(size_t)t * CH + g * G + i]);
      }
      const double rk = 1 / sqrt(sk / G + 1e-6), rq = 1 / sqrt(sq / G + 1e-6);
      double dot = 0;
      for (int i = 0; i < G; i++) {
        const int c = g * G + i;
        dot += bfd(key[(size_t)t * CH + c]) * rk * (1 + bfd(W.wk[c])) * bfd(x[(size_t)t * CH + c]) * rq * (1 + bfd(W.wq[c]));
      }
      double gate = dot / sqrt((double)G);
      gate = sqrt(fmax(fabs(gate), 1e-6)) * (gate > 0 ? 1 : gate < 0 ? -1 : 0);
      const double sg = sigmoid_d(gate);
      double sv = 0;
      for (int i = 0; i < G; i++) {
        gv[(size_t)t * CH + g * G + i] = sg * bfd(value[(size_t)t * G + i]);
        sv += gv[(size_t)t * CH + g * G + i] * gv[(size_t)t * CH + g * G + i];
      }
      const double rg = 1 / sqrt(sv / G + 1e-6);
      for (int i = 0; i < G; i++) gvn[(size_t)t * CH + g * G + i] = gv[(size_t)t * CH + g * G + i] * rg * (1 + bfd(W.wc[g * G + i]));
    }
  for (int t = 0; t < T; t++)
    for (int c = 0; c < CH; c++) {
      double acc = 0;
      for (int k = 0; k < 4; k++)
        if (t - SL + 3 * k >= 0) acc += bfd(W.conv[c * 4 + k]) * gvn[(size_t)(t - SL + 3 * k) * CH + c];
      out[(size_t)t * CH + c] = bfd(x[(size_t)t * CH + c]) + gv[(size_t)t * CH + c] + silu_d(acc);
    }
}

// a sequence from an empty state against the double chain; with `chunks` (a zero ends the list), the same sequence in chunks must be the whole one bit for bit
static void check_layer(int T, double eos_every, const int *chunks) {
  int32_t *ids = tokens(T, eos_every);
  uint16_t *x = rand_bf16((size_t)T * CH, 1.0f);
  uint16_t *dwhole = dput(x, (size_t)T * CH * 2);
  ple_state p = fresh();
  mid m = ple_chunk(&p, ids, T, dwhole, -1);
  uint16_t *whole = to_host(dwhole, (size_t)T * CH * 2), *key = to_host(m.key, (size_t)T * CH * 2), *value = to_host(m.value, (size_t)T * G * 2);
  uint16_t *gv = to_host(m.gv, (size_t)T * CH * 2), *gvn = to_host(m.gvn, (size_t)T * CH * 2);
  double *rgv = malloc((size_t)T * CH * 8), *rgvn = malloc((size_t)T * CH * 8), *want = malloc((size_t)T * CH * 8);
  layer_ref(x, key, value, T, rgv, rgvn, want);
  const double egv = rel_l2(gv, rgv, (size_t)T * CH), egvn = rel_l2(gvn, rgvn, (size_t)T * CH), eo = rel_l2(whole, want, (size_t)T * CH);
  CHECK(egv < 6e-3 && egvn < 6e-3 && eo < 5e-3, "T %d, an end-of-text every %g: relative error of the gated value %.4f, its norm %.4f, the stream %.4f", T, eos_every, egv, egvn, eo);
  if (chunks) {
    uint16_t *dch = dput(x, (size_t)T * CH * 2);
    ple_state q = fresh();
    int a = 0;
    for (int i = 0; chunks[i] && a < T; i++) {
      const int n = chunks[i] < T - a ? chunks[i] : T - a;
      ple_chunk(&q, ids + a, n, dch + (size_t)a * CH, -1);
      a += n;
    }
    if (a < T) ple_chunk(&q, ids + a, T - a, dch + (size_t)a * CH, -1);
    CHECK(!memcmp(to_host(dch, (size_t)T * CH * 2), whole, (size_t)T * CH * 2), "T %d: the sequence in chunks differs from the whole one", T);
    CHECK(!memcmp(to_host(q.state, (size_t)SL * CH * 2), to_host(p.state, (size_t)SL * CH * 2), (size_t)SL * CH * 2), "T %d: the conv state after the chunks differs", T);
  }
  free(ids); free(x); free(whole); free(key); free(value); free(gv); free(gvn); free(rgv); free(rgvn); free(want);
}

// a verify step stream-adds all its rows and commits the state of the accepted ones only
static void check_verify(int T, int n, double eos_every) {
  ple_state base = fresh();
  int32_t *bids = tokens(5, 4);
  ple_chunk(&base, bids, 5, dput(rand_bf16((size_t)5 * CH, 1.0f), (size_t)5 * CH * 2), -1);   // a live state
  int32_t *ids = tokens(T, eos_every);
  uint16_t *x = rand_bf16((size_t)T * CH, 1.0f);
  ple_state full = clone(&base), verify = clone(&base), seq = clone(&base);
  uint16_t *xa = dput(x, (size_t)T * CH * 2), *xb = dput(x, (size_t)T * CH * 2);
  ple_chunk(&full, ids, T, xa, -1);
  ple_chunk(&verify, ids, T, xb, n);
  CHECK(!memcmp(to_host(xa, (size_t)T * CH * 2), to_host(xb, (size_t)T * CH * 2), (size_t)T * CH * 2), "T %d, keep %d: the stream output depends on keep", T, n);
  if (n) ple_chunk(&seq, ids, n, dput(x, (size_t)n * CH * 2), -1);   // n tokens one after another
  CHECK(!memcmp(to_host(verify.state, (size_t)SL * CH * 2), to_host(seq.state, (size_t)SL * CH * 2), (size_t)SL * CH * 2), "T %d, keep %d: the committed state differs from processing the accepted tokens", T, n);
  CHECK(verify.ctx[0] == seq.ctx[0] && verify.ctx[1] == seq.ctx[1], "T %d, keep %d: the committed context differs", T, n);
  free(bids); free(ids); free(x);
}

static void check_rejections(void) {
  const int32_t hist[4] = {EOS, EOS, 1, 2};
  int64_t rows[2 * NGRAM_HEADS];
  CHECK(ngram_rows(hist, 2, mult, size, off, EOS, rows) == 0 && ngram_rows(hist, 0, mult, size, off, EOS, rows) == 0, "ngram_rows of 2 and of 0 tokens");
  const int32_t neg[4] = {EOS, EOS, -1, 2}, big[4] = {EOS, EOS, 0x7fffffff, 2};
  CHECK(ngram_rows(neg, 2, mult, size, off, EOS, rows) == -1, "a negative token is rejected");
  int64_t m[3] = {1, 0, 1}, z[NGRAM_HEADS] = {0}, huge[3] = {(int64_t)1 << 62, 1, 1};
  CHECK(ngram_rows(hist, 2, m, size, off, EOS, rows) == -1, "a zero multiplier is rejected");
  CHECK(ngram_rows(hist, 2, mult, z, off, EOS, rows) == -1, "a zero table size is rejected");
  CHECK(ngram_rows(big, 2, huge, size, off, EOS, rows) == -1, "a product that overflows int64 is rejected");
  const ngram_table tb = {table, NULL, nrows};
  const int64_t past[2] = {0, nrows};
  uint16_t out[2 * NGRAM_DIM];
  CHECK(ngram_gather(&tb, past, 2, out, 0) == -1, "a row past the table is rejected");

  uint16_t *st = dput(NULL, (size_t)SL * CH * 2), *x = dput(NULL, (size_t)2 * CH * 2);
  const PleConvArgs ca = {x, x, W.dconv, st, st, x, CH, 2};
  CHECK(op_ple_conv(&ca) == -1, "op_ple_conv with its state out aliasing the state in is rejected");
  int *nk = dput(&(int){1}, 4);
  const PleKeepArgs ka = {st, x, nk, st};
  CHECK(op_ple_keep(&ka) == -1, "op_ple_keep with its state out aliasing the state in is rejected");
  const PleGateArgs ga = {x, x, x, x, x, x, x, x, CH - 1, 2, 1e-6f};
  CHECK(op_ple_gate(&ga) == -1, "op_ple_gate with a short row stride is rejected");
}

int main(void) {
  test_seed(9);
  make_table();
  check_host();
  if (dev_init()) return test_bad ? TEST_FAIL : test_skip("no GPU");
  W.wk = rand_bf16(CH, 0.1f);
  W.wq = rand_bf16(CH, 0.1f);
  W.wc = rand_bf16(CH, 0.1f);
  W.conv = rand_bf16((size_t)CH * 4, 0.4f);
  uint16_t *key_w = rand_bf16((size_t)CH * G, 0.03f), *val_w = rand_bf16((size_t)G * G, 0.03f);
  W.dwk = dput(W.wk, CH * 2);
  W.dwq = dput(W.wq, CH * 2);
  W.dwc = dput(W.wc, CH * 2);
  W.dconv = dput(W.conv, (size_t)CH * 8);
  W.dkey_w = dput(key_w, (size_t)CH * G * 2);
  W.dval_w = dput(val_w, (size_t)G * G * 2);
  static const int c1[] = {1, 1, 0}, c2[] = {5, 0}, c3[] = {1, 8, 20, 0}, c4[] = {9, 64, 3, 0}, c5[] = {130, 0};
  check_layer(1, 0, NULL);
  check_layer(3, 0, c1);
  check_layer(12, 4, c2);
  check_layer(64, 5, c3);
  check_layer(200, 8, c4);
  check_layer(130, 0, c5);
  static const struct { int T, n; double eos_every; } verify[] = {{8, 3, 0}, {8, 8, 4}, {12, 1, 3}, {5, 0, 0}, {16, 9, 5}, {4, 2, 0}};
  for (int i = 0; i < 6; i++) check_verify(verify[i].T, verify[i].n, verify[i].eos_every);
  check_rejections();
  return test_end();
}
