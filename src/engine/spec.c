// The drafted decode loop, once for every model: the drafts (the drafter's, merged with the tokens that followed the text being copied), how many rows to verify, the verify,
// the acceptance and its rates, and the greedy chain's bookkeeping. The model supplies the drafter and the verify / commit (run.h), and may take a greedy step in one device round
// trip (spec_fused: Qwen4's). Measured on Qwen3.8, whose loop was device kernels in one recorded graph: this host loop gave the same drafted speed (53.7 / 114.4 tok/s against
// 52.6 / 112.8), so its kernels were removed.
#include <stdio.h>
#include <string.h>

#include "model_ops.h"
#include "ngram_draft.h"
#include "run_base.h"

#define SPEC_RATE 0.1f   // the running average's weight of a step

// The rows a drafter step verifies, of its M: the count that maximises the expected tokens (1 + the products of the acceptance rates over the drafts kept) per millisecond of the step
// (verify and the next draft) at that count. A draft that is seldom accepted costs more than it gains, and how seldom depends on the text (markdown's later drafts ~10 %, prose's
// ~75 %), so the rates are learnt from the request's own steps. A copied tail keeps all its rows. Which rows run never changes the tokens, only how many come from a step.
int run_spec_rows(const run_base *b, const esess *x, int M, int ns) {
  if (b->spec_width) return M < b->spec_width ? M : b->spec_width;
  if (!b->row_ms) return M;
  int c = 0;   // a step of several sessions costs more a row (the weights are read once, the rows add up), so it has its own table
  while (c + 1 < b->row_ms_n && (2 << c) <= ns) c++;
  const float *ms = b->row_ms + (size_t)c * (b->verify_rows + 1);
  float best = 0.f, acc = 1.f, e = 1.f;
  int W = M;
  for (int w = 1; w <= M; w++) {
    if (w > 1) acc *= x->spec_conf ? x->spec_p[w - 2] : x->spec_acc[w - 2], e += acc;
    if ((w > 1 || M == 1) && e / ms[w] > best) best = e / ms[w], W = w;   // a drafted step keeps at least one draft
  }
  return W;
}

// A step of M rows kept n: draft j was judged, and the ones before it held.
void run_spec_judge(esess *x, int M, int n) {
  for (int j = 0; j + 1 < M && j < n; j++) x->spec_acc[j] += SPEC_RATE * ((n >= j + 2) - x->spec_acc[j]);
}

void run_spec_force(run *r, const int32_t *drafts, int n) {
  run_base *b = (run_base *)r;
  b->force_n = (n < 0 ? 0 : n > SPEC_ROWS_MAX - 1 ? SPEC_ROWS_MAX - 1 : n) + 1;   // 1: no drafts, a plain step
  memcpy(b->force_tok, drafts, (size_t)(b->force_n - 1) * 4);
}

int run_spec_begin(run *r, int32_t first) {
  run_base *b = (run_base *)r;
  esess *x = b->s;
  x->spec_on = 0;
  x->spec_conf = 0;
  x->spec_dpos = -1;
  for (int j = 0; j < SPEC_ROWS_MAX - 1; j++) x->spec_acc[j] = 0.7f;
  if (run_greedy_begin(r, first, x->n)) return -1;
  if (!model.spec_begin) { x->spec_on = 1; return 0; }
  return model.spec_begin(b, (msess *)x, first);
}

int run_spec_step(run *r, int32_t *out, int *nout, int *ndraft, int *match_n) {
  run_base *b = (run_base *)r;
  esess *x = b->s;
  if (match_n) *match_n = 0;
  if (!x->spec_on || (model.spec_ok && !model.spec_ok(b, (msess *)x))) {
    if (ndraft) *ndraft = 0;
    if (run_greedy_step(r, out)) return -1;
    *nout = 1;
    return 0;
  }
  const int pos = x->n, room = b->max_ctx - pos, vm = b->verify_rows;
  int32_t in[SPEC_ROWS_MAX], pick[SPEC_ROWS_MAX], tail[SPEC_ROWS_MAX - 1];
  in[0] = x->gnext;
  x->tok[pos] = x->gnext;   // the history ends with the anchor (the verify writes it there too)
  x->spec_on = 0;           // a failure below leaves the loop
  int n_match = 0, nt = 0, M, copied = 0;
  if (b->draft_block && x->spec_dpos != pos && model.draft(b, (msess *)x, x->gnext, pos)) return -1;
  x->spec_dpos = pos;
  if (b->force_n) {
    M = b->force_n;
    memcpy(in + 1, b->force_tok, (size_t)(M - 1) * 4);
    b->force_n = 0;
  } else {
    nt = copy_scan(x->tok, pos + 1, tail, &n_match, vm - 1);
    if (b->draft_block) {
      M = 1 + copy_merge(x->spec_d, b->draft_block, vm - 1, tail, nt, n_match, in + 1);
      copied = nt > 0 && tail[0] == x->spec_d[0];
    } else {   // no drafter: the copied text's tail alone
      M = 1 + nt;
      memcpy(in + 1, tail, (size_t)nt * 4);
      copied = 1;
    }
    if (!copied || b->spec_width) M = run_spec_rows(b, x, M, 1);
  }
  if (M > room) M = room;
  if (M == 1 && !b->draft_block) {   // nothing to verify: a plain step
    x->spec_on = 1;
    if (run_greedy_step(r, out)) return -1;
    *nout = 1;
    if (ndraft) *ndraft = 0;
    return 0;
  }
  if (match_n && nt) *match_n = n_match;
  int n = 1;
  const int fused = x->sp.temp <= 0 && model.spec_fused ? model.spec_fused(b, (msess *)x, in, M, pick, &n) : 1;   // a drawn step takes the host loop: the fused graph is greedy
  if (fused < 0) return -1;
  if (fused) {
    if (run_verify(r, in, M, pos, NULL, pick)) return -1;   // row i is the step that feeds in[i] at pos + i: its pick is the plain decoder's (a verify row's logits are its bit for bit)
    while (n < M && pick[n - 1] == in[n]) n++;
    if (run_verify_commit(r, n) || model.draft_ingest(b, (msess *)x, pos, n, M, in)) return -1;
  }
  run_spec_judge(x, M, n);
  memcpy(out, pick, (size_t)n * 4);
  *nout = n;
  if (ndraft) *ndraft = M - 1;
  x->gnext = pick[n - 1];   // a plain step after the loop continues from here
  x->gpos = x->n;
  x->spec_on = x->n + 1 < b->max_ctx;
  return 0;
}

int run_spec_room(const run *r) { return ((const run_base *)r)->max_ctx - ((const run_base *)r)->s->n - 1; }
