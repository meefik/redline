// run.h's single-session calls (the step, the verify step, the greedy chain's step, the logits, the scorer), once: each is the model's primitive on the current session, with the
// chain's bookkeeping (the next input and its position) kept here.
#include <stddef.h>
#include <stdio.h>

#include "dev.h"
#include "model_ops.h"
#include "stats.h"
#include "run_base.h"

#define CURS(r) ((msess *)((run_base *)(r))->s)

int run_step(run *r, int32_t token, int pos, float *logits) { return model.step(r, CURS(r), token, pos, logits); }

int run_greedy_step(run *r, int32_t *next) {
  esess *x = ((run_base *)r)->s;
  if (model.greedy_step(r, (msess *)x, next)) return -1;
  x->gnext = *next;
  x->gpos++;
  return 0;
}

int run_verify(run *r, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax) { return model.verify(r, CURS(r), tokens, M, pos0, logits, argmax); }
int run_verify_commit(run *r, int n) { return model.verify_commit(r, CURS(r), n); }
int run_logits_last(run *r, float *logits) { return model.logits_last(r, CURS(r), logits); }

int run_cache_append(run *r, const int32_t *tokens, int k) { return model.append ? model.append(r, CURS(r), tokens, k) : k < 0 ? -1 : 0; }

#define SC_CK(x) do { if (x) { snprintf(b->err, sizeof b->err, "score: %s", dev_error()); return -1; } } while (0)
int run_score(run *r, int from, const int32_t *hid, float *xlp, float *xrows) {
  run_base *b = (run_base *)r;
  if (!model.score_rows || !model.score_logits) {
    snprintf(b->err, sizeof b->err, "this model has no scorer");
    return -1;
  }
  const int rows = model.score_rows(r, CURS(r), from);
  if (rows < 1) {
    if (!rows) snprintf(b->err, sizeof b->err, "run_score needs rows to score");
    return -1;
  }
  if (b->score_block < 1) { snprintf(b->err, sizeof b->err, "run was not created for scoring"); return -1; }
  if (!b->sc_hid && (!(b->sc_hid = dev_alloc((size_t)b->score_block * SCORE_IDS * 4)) || !(b->sc_next = dev_alloc((size_t)b->score_block * 4)) ||
                     !(b->sc_xlp = dev_alloc((size_t)b->score_block * SCORE_IDS * 4)) || !(b->sc_xrows = dev_alloc((size_t)b->score_block * SCORE_XROW * 4)))) {
    snprintf(b->err, sizeof b->err, "score: %s", dev_error());
    return -1;
  }
  for (int k = 0; k < rows; k += b->score_block) {
    const int R = rows - k < b->score_block ? rows - k : b->score_block;
    const uint16_t *lg;
    const int *ids;
    int vocab;
    if (model.score_logits(r, CURS(r), from + k, R, &lg, &ids, &vocab)) return -1;
    SC_CK(dev_upload(b->sc_hid, hid + (size_t)k * SCORE_IDS, (size_t)R * SCORE_IDS * 4));
    SC_CK(dev_upload(b->sc_next, b->s->tok + from + k + 1, (size_t)R * 4));
    const StatArgs a = {lg, ids, ids, b->sc_hid, b->sc_next, b->sc_xlp, b->sc_xrows, R, vocab, 1};
    SC_CK(op_stats(&a));
    SC_CK(dev_download(xlp + (size_t)k * SCORE_IDS, b->sc_xlp, (size_t)R * SCORE_IDS * 4));
    SC_CK(dev_download(xrows + (size_t)k * SCORE_XROW, b->sc_xrows, (size_t)R * SCORE_XROW * 4));
  }
  return 0;
}

void run_debug_dump(run *r, float *buf) { ((run_base *)r)->dbg = buf; }

// bench --spec-rows: a drafted step (a session's, or each session of a batched one) verifies w rows when it has them, instead of the count run_spec_rows chooses (0: it chooses)
void run_set_spec_rows(run *r, int w) { ((run_base *)r)->spec_width = w; }

void run_set_chunk(run *r, int n) {
  run_base *b = (run_base *)r;
  b->chunk = n < 1 || n > b->chunk_max ? b->chunk_max : n;
}

int run_set_block_shuffle(run *r, unsigned seed) {
  run_base *b = (run_base *)r;
  for (int i = 0; i < b->nsess; i++) run_sess_clear(b, run_sess(b, i));
  run_tier_clear(b);   // and the conversations in the host tier
  kvpool_shuffle(&b->pool, seed);
  return model.select ? model.select(b, (msess *)b->s, (msess *)b->s) : 0;   // the model reads the current session's block table again
}

// ---- test and introspection hooks (every model's harnesses may use them)
int run_session_info(run *r, int i, int *tokens, int *pages) {
  run_base *b = (run_base *)r;
  if (i < 0 || i >= b->nsess) return -1;
  *tokens = run_sess(b, i)->n;
  *pages = run_sess(b, i)->pages.ndev;
  return 0;
}

int run_ckpt_list(const run *r, int *pos) {
  const run_base *b = (const run_base *)r;
  int n = 0;
  for (int s = 0; s < CKPT_MAX; s++) {
    pos[s] = s < b->s->ck.n ? b->s->ck.pos[s] : -1;
    n += pos[s] >= 0;
  }
  return n;
}

int run_ckpt_request(run *r, const int *pos, const int *slot, int n) {
  run_base *b = (run_base *)r;
  if (n < 0 || n > WANT_MAX) { snprintf(b->err, sizeof b->err, "at most %d checkpoints per prefill", WANT_MAX); return -1; }
  for (int i = 0; i < n; i++) {
    if (pos[i] <= 0 || pos[i] % 64 || (i && pos[i] <= pos[i - 1]) || slot[i] < 0 || slot[i] >= b->s->ck.n) {
      snprintf(b->err, sizeof b->err, "checkpoint request %d: position %d (a multiple of 64, ascending) or slot %d is invalid", i, pos[i], slot[i]);
      return -1;
    }
    b->want_pos[i] = pos[i];
    b->want_slot[i] = slot[i];
  }
  b->want_n = n;
  return 0;
}
