// The device sampler (op_sample_rows, layers/kernels/rowpick.hip + sample_row.h), against a C implementation of the rule on the same bf16 logits (rowpick_test.h).
// The kernel must return the same token for every row: random logits (bf16 rounding makes ties at the k-th value common), logits with a few distinct values (huge
// ties at the k-th value: the lowest ids win), a dominant tail, the production shape (248,320 columns, 248,077 tokens, a permuted id map), padding ids that carry
// the largest logits and must never be chosen. Also: k = 1 and temp 0 are the greedy token (lowest id on ties), the greedy scan is split over blocks (a
// maximum at the slices' edges, ties spread over many blocks, several rows in one launch, the same launch twice in a row: the tickets must be left reset), a
// set of parameters a row, rejections; and the draws follow the distribution (chi-square on a row with known probabilities).
#include "layer_test.h"
#include "rowpick_test.h"

static void run_rows(const rows *r, float temp, float top_p, int k, uint64_t seed, const int *pos, int *got) {
  uint16_t *dy = dput(r->y, (size_t)r->M * r->V * 2);
  int *dids = dput(r->ids, (size_t)r->V * 4), *dpos = dput(pos, (size_t)r->M * 4), *dout = dput(NULL, (size_t)r->M * 4);
  SampParams *sp = dparams(temp, top_p, k, seed);
  MUST0(op_sample_rows(dy, r->V, dids, r->V, r->nvocab, dout, r->M, sp, dpos, 0));
  dget(got, dout, (size_t)r->M * 4);
  dev_free(dy); dev_free(dids); dev_free(dpos); dev_free(dout); dev_free(sp);
}

static void sampled_rows(void) {
  static const struct { int V, nvocab, kind; } shapes[] = {{5000, 4900, RANDOM}, {5000, 4900, TIES}, {3000, 2950, TAIL}, {248320, 248077, RANDOM}, {248320, 248077, TIES}};
  static const struct { int k; float temp, top_p; } cases[] = {{1, 1.f, .95f}, {2, .3f, 1.f}, {5, 1.f, .5f}, {20, 1.f, .95f}, {20, 1.7f, 1.f}, {33, .7f, .9f}, {64, 1.f, .95f}, {64, .3f, .5f}};
  int n = 0, bad = 0;
  for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++)
    for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
      const int M = shapes[s].V < 10000 ? 16 : 4;
      rows r = make(M, shapes[s].V, shapes[s].nvocab, shapes[s].kind);
      const uint64_t seed = 1 + (test_u64() >> 3) % ((1ull << 62) - 1);
      int pos[16], got[16];
      for (int m = 0; m < M; m++) pos[m] = 1 + (int)(test_u64() % 200000);
      run_rows(&r, cases[c].temp, cases[c].top_p, cases[c].k, seed, pos, got);
      for (int m = 0; m < M; m++) {
        const int want = ref_pick(r.row + (size_t)m * r.V, r.ids, r.V, r.nvocab, cases[c].temp, cases[c].top_p, cases[c].k, seed, (uint64_t)pos[m] + 1);
        if (got[m] != want) {
          bad++;
          CHECK(0, "V=%d kind=%d k=%d temp=%g top_p=%g row %d: token %d, the rule says %d", shapes[s].V, shapes[s].kind, cases[c].k, cases[c].temp, cases[c].top_p, m, got[m], want);
        }
        n++;
      }
      rows_free(&r);
    }
  CHECK(bad == 0, "%d of %d sampled rows differ from the rule", bad, n);
}

static void greedy_rows(void) {
  for (int kind = RANDOM; kind <= TIES; kind++) {
    rows r = make(8, 5000, 4900, kind);
    int pos[8], g[8], s1[8];
    for (int m = 0; m < 8; m++) pos[m] = m;
    run_rows(&r, 0.f, 1.f, 1, 5, pos, g);
    run_rows(&r, 0.8f, .95f, 1, 5, pos, s1);
    for (int m = 0; m < 8; m++) {
      const int want = greedy_ref(r.row + (size_t)m * r.V, r.ids, r.V, r.nvocab);
      CHECK(g[m] == want && s1[m] == want, "kind %d row %d: temp 0 gives %d, k = 1 gives %d, the greedy token is %d", kind, m, g[m], s1[m], want);
    }
    rows_free(&r);
  }
}

// a row with six candidates, k = 4, top_p = 0.9, 6,000 positions
static void distribution(void) {
  enum { V = 64, NV = 60, N = 6016 };
  rows r = {16, V, NV, malloc(V * 4), malloc(V * 4), malloc(16 * V * 2)};
  for (int i = 0; i < V; i++) { r.ids[i] = i; r.row[i] = -30; }
  static const int tok[6] = {3, 9, 17, 25, 40, 51};
  static const float lg[6] = {2.f, 1.5f, 1.f, .5f, 0.f, -.5f};
  for (int i = 0; i < 6; i++) r.row[tok[i]] = lg[i];
  for (int m = 0; m < 16; m++) for (int i = 0; i < V; i++) r.y[m * V + i] = test_bf16(r.row[i]);
  int counts[V] = {0};
  for (int b = 0; b < N / 16; b++) {
    int pos[16], got[16];
    for (int m = 0; m < 16; m++) pos[m] = b * 16 + m;
    run_rows(&r, 1.f, .9f, 4, 11, pos, got);
    for (int m = 0; m < 16; m++) counts[got[m]]++;
  }
  double e[4], tot = 0, p[4], chi = 0, c = 0;
  for (int i = 0; i < 4; i++) { e[i] = exp(lg[i] - lg[0]); tot += e[i]; }
  int keep = 0;
  while (keep < 4 && c < 0.9 * tot) c += e[keep++];
  double kept = 0;
  for (int i = 0; i < keep; i++) kept += e[i];
  int outside = 0;
  for (int t = 0; t < V; t++) {
    int in = 0;
    for (int i = 0; i < keep; i++) in |= t == tok[i];
    outside += in ? 0 : counts[t];
  }
  for (int i = 0; i < keep; i++) { p[i] = e[i] / kept; chi += pow(counts[tok[i]] - N * p[i], 2) / (N * p[i]); }
  CHECK(outside == 0, "%d draws outside the nucleus", outside);
  CHECK(chi < 16.3, "chi-square %.2f over %d draws (%d dof; the 0.1%% tail is 16.3)", chi, N, keep - 1);
  rows_free(&r);
}

// the greedy scan at production size over many rows: ties spread over the blocks, the maximum at the slices' edges (a block is 1,024 columns x 64 blocks), call after call
static void greedy_split(void) {
  rows r = make(64, 248320, 248077, TIES);
  for (int m = 0; m < 64; m++) {   // a unique maximum at the edges of the first slices, and in the padding (never picked)
    const int col[] = {0, 1023, 1024, 65535, 65536, 248076, 248077, 248319};
    const int c = col[m % 8];
    if (r.ids[c] >= r.nvocab) continue;
    r.row[(size_t)m * r.V + c] = 100.f;
    r.y[(size_t)m * r.V + c] = test_bf16(100.f);
  }
  uint16_t *dy = dput(r.y, (size_t)r.M * r.V * 2);
  int *dids = dput(r.ids, (size_t)r.V * 4), *dpos = dput(NULL, 64 * 4), *dout = dput(NULL, 64 * 4);
  SampParams *sp = dparams(0.f, 1.f, 1, 1);
  for (int rep = 0; rep < 3; rep++)
    for (int mi = 0; mi < 3; mi++) {
      const int M = (int[]){1, 16, 64}[mi];
      int got[64], ok = 1;
      MUST0(op_sample_rows(dy, r.V, dids, r.V, r.nvocab, dout, M, sp, dpos, 0));
      dget(got, dout, (size_t)M * 4);
      for (int m = 0; m < M; m++) ok &= got[m] == greedy_ref(r.row + (size_t)m * r.V, r.ids, r.V, r.nvocab);
      CHECK(ok, "%d rows in one launch (run %d): every row's own greedy token", M, rep);
    }
  CHECK(op_sample_rows(dy, r.V, dids, r.V, r.nvocab, dout, 0, sp, dpos, 0) == -1, "no rows rejected");
  CHECK(op_sample_rows(dy, r.V, dids, r.V, r.nvocab, dout, 65, sp, dpos, 0) == -1, "more rows than the tickets rejected");
  CHECK(op_sample_rows(dy, r.V, dids, r.V, r.nvocab, dout, 2, sp, dpos, 2) == -1, "a bad parameter stride rejected");
  rows_free(&r);
}

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  test_seed(7);
  sampled_rows();
  greedy_rows();
  greedy_split();
  distribution();
  return test_end();
}
