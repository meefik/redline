// The batched step: one decode step for several sessions in one forward. The engine chooses each session's rows (its anchor, and the drafts of the drafted loop when the model takes
// several rows a session: run_base.batch_rows), the model runs the forward over all of them and draws every row's token with its session's sampling (batch_forward), the engine
// keeps the rows the draws agree with, and the model moves its state on by them (batch_commit). The scheduler that picks which sessions go together is the server's (serve.c) and
// the CLI's.
#include <stdio.h>
#include <string.h>

#include "model_ops.h"
#include "ngram_draft.h"
#include "run_base.h"

int run_batch_max(const run *r) {
  const run_base *b = (const run_base *)r;
  return b->nsess < b->batch_cap ? b->nsess : b->batch_cap;
}

int run_batch_step(run *r, const int *sid, int ns, int32_t *out, int *nout) {
  run_base *b = (run_base *)r;
  if (ns < 1 || ns > run_batch_max(r)) {
    snprintf(b->err, sizeof b->err, "a batched step of %d sessions (1..%d)", ns, run_batch_max(r));
    return -1;
  }
  esess *x[SPEC_ROWS_MAX];
  for (int i = 0; i < ns; i++) {
    if (sid[i] < 0 || sid[i] >= b->nsess) { snprintf(b->err, sizeof b->err, "no session %d", sid[i]); return -1; }
    for (int j = 0; j < i; j++)
      if (sid[j] == sid[i]) { snprintf(b->err, sizeof b->err, "session %d twice in a batched step", sid[i]); return -1; }
    x[i] = run_sess(b, sid[i]);
    if (!x[i]->gon || x[i]->gpos < 1 || x[i]->gpos + 1 > b->max_ctx) {
      snprintf(b->err, sizeof b->err, "session %d: no decode loop to step (position %d, context %d; run_spec_begin or run_greedy_begin first)", sid[i], x[i]->gpos, b->max_ctx);
      return -1;
    }
  }
  int32_t rows[SPEC_ROWS_MAX][SPEC_ROWS_MAX], pick[SPEC_ROWS_MAX][SPEC_ROWS_MAX];
  int cnt[SPEC_ROWS_MAX], copied[SPEC_ROWS_MAX], drafts[SPEC_ROWS_MAX], need[SPEC_ROWS_MAX], nn = 0;
  const int cap = b->batch_rows < SPEC_ROWS_MAX / ns ? b->batch_rows : SPEC_ROWS_MAX / ns;
  for (int i = 0; i < ns; i++) {
    // without a drafter, a model with spec_ok takes plain steps (as in spec.c); one without it verifies the copied text's tail alone
    drafts[i] = x[i]->spec_on && cap > 1 && x[i]->n + 1 < b->max_ctx && (b->draft_block || !model.spec_ok);
    if (drafts[i] && b->draft_block && x[i]->spec_dpos != x[i]->n) {   // its drafts are of an older anchor (a solo step ran since): draft again below
      if (model.spec_ok) {   // it reads the current session
        if (run_session_use(r, sid[i])) return -1;
        if (!model.spec_ok(b, (msess *)x[i])) { drafts[i] = 0; continue; }
      }
      need[nn++] = i;
    }
  }
  if (nn > 1 && model.draft_batch) {   // the drafter's blocks of all of them in one launch
    int ds[SPEC_ROWS_MAX];
    for (int k = 0; k < nn; k++) ds[k] = sid[need[k]];
    if (model.draft_batch(b, ds, nn, cap - 1)) return -1;
    for (int k = 0; k < nn; k++) x[need[k]]->spec_dpos = x[need[k]]->n;
  } else {
    for (int k = 0; k < nn; k++) {
      const int i = need[k];
      if (run_session_use(r, sid[i]) || model.draft(b, (msess *)x[i], x[i]->gnext, x[i]->n)) return -1;
      x[i]->spec_dpos = x[i]->n;
    }
  }
  for (int i = 0; i < ns; i++) {
    int M = 1;
    copied[i] = 0;
    rows[i][0] = x[i]->gnext;
    if (drafts[i]) {
      int32_t tail[SPEC_ROWS_MAX - 1];
      int nm;
      x[i]->tok[x[i]->n] = x[i]->gnext;
      const int nt = copy_scan(x[i]->tok, x[i]->n + 1, tail, &nm, b->verify_rows - 1);
      if (b->draft_block) {
        M = 1 + copy_merge(x[i]->spec_d, b->draft_block, b->verify_rows - 1, tail, nt, nm, rows[i] + 1);
        copied[i] = nt > 0 && tail[0] == x[i]->spec_d[0];
      } else {
        M = 1 + nt;
        memcpy(rows[i] + 1, tail, (size_t)nt * 4);
        copied[i] = 1;
      }
      if (!copied[i] || b->spec_width) M = run_spec_rows(b, x[i], M < cap ? M : cap, ns);
    }
    if (M > b->max_ctx - x[i]->n) M = b->max_ctx - x[i]->n;
    cnt[i] = M < cap ? M : cap;
  }
  if (model.batch_forward(r, sid, ns, cnt, rows, pick)) return -1;
  int acc[SPEC_ROWS_MAX];
  for (int i = 0; i < ns; i++) {
    int n = 1;
    while (n < cnt[i] && pick[i][n - 1] == rows[i][n]) n++;
    if (x[i]->spec_on && !copied[i]) run_spec_judge(x[i], cnt[i], n);
    acc[i] = n;
  }
  if (model.batch_commit(r, sid, ns, acc)) return -1;
  for (int i = 0; i < ns; i++) {
    memcpy(out + (size_t)i * 16, pick[i], (size_t)acc[i] * 4);
    nout[i] = acc[i];
    x[i]->gnext = pick[i][acc[i] - 1];
    x[i]->gpos += acc[i];
  }
  return 0;
}
