// The prompt's prefill, once for every model that keeps recurrent state in checkpoints (Qwen3.8, Qwen4): where it resumes (the live state, or the checkpoint holding the largest
// position inside the prefix it shares with the cached tokens), which landmarks it saves a state at, the chunks, the cancel poll, and what a failure or a stop leaves. The model
// computes a chunk and saves / restores a state (model_ops).
#include <stdio.h>
#include <string.h>

#include "dev.h"
#include "model_ops.h"
#include "run_base.h"

void run_set_split(run *r, const int *p, int n) {
  run_base *b = (run_base *)r;
  b->nsplit = n < 0 ? 0 : n > 8 ? 8 : n;
  for (int i = 0; i < b->nsplit; i++) b->split[i] = p[i];
}

int run_resume(const run_base *b, const esess *x, const int32_t *tokens, int n, int *slot) {
  int m = 0;
  const int lim = x->n < n - 1 ? x->n : n - 1;   // the last prompt token is always computed: its logits are the point
  while (m < lim && x->tok[m] == tokens[m]) m++;
  for (int i = 0; i < x->nimg || i < b->npimg; i++) {   // equal pads are not equal pictures: the shared prefix ends at the first image that differs
    const run_image *u = i < x->nimg ? &x->img[i] : NULL, *v = i < b->npimg ? &b->pimg[i] : NULL;
    if (u && v && u->at == v->at && u->gh == v->gh && u->gw == v->gw && u->hash == v->hash) continue;
    const int at = !u ? v->at : !v || u->at < v->at ? u->at : v->at;
    if (at < m) m = at;
    break;
  }
  *slot = -1;
  if (b->live_resume && x->n > 0 && m == x->n) return m;
  int at = 0;
  for (int k = 0; k < x->ck.n; k++) {
    const int q = x->ck.pos[k];
    if (q > at && q <= m && (!model.ckpt_ok || model.ckpt_ok((void *)b, (msess *)x, q))) at = q, *slot = k;
  }
  return at;
}

// The prompt on the state a resume point gives. cold: from empty, the checkpoints that still describe a prefix stay, and the landmarks are those a test requested
// (run_ckpt_request). Returns 0, -1 (error: the state is dropped), or 1 (stopped between chunks: what was fed stays, so the next prefill can resume from it).
static int prefill(run *r, const int32_t *tokens, int n, const int *want, int nwant, int *reused, int cold) {
  run_base *b = (run_base *)r;
  esess *x = b->s;
  if (reused) *reused = 0;
  if (n < 1 || n > b->max_ctx) {
    snprintf(b->err, sizeof b->err, n < 1 ? "empty prompt" : "prompt of %d tokens: 1..%d are supported", n, b->max_ctx);
    return -1;
  }
  int ps = -1;
  const int p = cold ? 0 : run_resume(b, x, tokens, n, &ps);
  for (int w = 0; cold && w < b->want_n; w++)
    if (b->want_pos[w] >= n) {
      snprintf(b->err, sizeof b->err, "checkpoint at %d: past the prompt of %d tokens", b->want_pos[w], n);
      b->want_n = 0;   // a request is for one prefill
      return -1;
    }
  const int refused = model.prefill_begin ? model.prefill_begin(b, (msess *)x, tokens, n, p) : 0;
  if (refused) { b->want_n = 0; return refused > 0 ? RUN_REFUSED : -1; }
  for (int i = 0; i < b->npimg; i++) x->img[i] = b->pimg[i], x->img[i].rgb = NULL;
  x->nimg = b->npimg;
  if (p) ckpt_drop_above(&x->ck, p);   // their KV rows are about to be overwritten
  else ckpt_clear(&x->ck);              // nothing resumes: a state is not reused across chunkings (a landmark's state is the one a cold prefill with it makes)
  if (!cold) {
    b->want_n = 0;
    const int np = ckpt_plan(&x->ck, ps, p, want, nwant, n, WANT_MAX, b->want_pos, b->want_slot, b->err, sizeof b->err);
    if (np < 0) { b->want_n = 0; return -1; }
    b->want_n = np;
  }
  int rc = 0;
  if (!p) {
    x->n = 0;
    rc = model.state_reset((void *)b, (msess *)x);
  } else if (ps >= 0) {
    x->n = p;
    rc = model.state_load(b, (msess *)x, ps);
  }
  memcpy(x->tok + p, tokens + p, (size_t)(n - p) * 4);   // past x->n they are not part of the state yet; a chunk's gather reads them
  int marks[WANT_MAX + 8], nm = 0;
  for (int i = 0; b->cut_landmarks && i < b->want_n; i++) marks[nm++] = b->want_pos[i];
  for (int i = 0; i < b->nsplit; i++) marks[nm++] = b->split[i];
  for (int i = 1; i < nm; i++)   // ascending: the first mark inside a chunk is the lowest
    for (int j = i; j > 0 && marks[j] < marks[j - 1]; j--) { const int t = marks[j]; marks[j] = marks[j - 1]; marks[j - 1] = t; }
  int done = 0;   // the landmarks whose state is saved
  const int c0 = x->n;
  for (int c = c0; !rc && c < n;) {
    if (c > c0) {   // x->n counts the finished chunks, so the state stays valid when the prefill is stopped
      const int cancelled = run_cancel_poll(r, 1);
      if (cancelled < 0) { snprintf(b->err, sizeof b->err, "%s", dev_error()); rc = -1; break; }
      if (cancelled) { rc = 1; break; }
    }
    const int M = run_chunk_cut(c, n - c < b->chunk ? n - c : b->chunk, marks, nm);
    const int next = c + M < n ? run_chunk_cut(c + M, n - c - M < b->chunk ? n - c - M : b->chunk, marks, nm) : 0;
    if (model.forward(b, (msess *)x, tokens + c, M, c, next, c + M == n ? MF_LAST : 0)) { rc = -1; break; }
    x->n = c += M;
    for (; done < b->want_n && b->want_pos[done] <= x->n; done++) {
      if (b->want_pos[done] == x->n && model.state_save(b, (msess *)x, b->want_slot[done])) { rc = -1; break; }
      ckpt_set(&x->ck, b->want_slot[done], b->want_pos[done]);
    }
    if (rc) break;
  }
  b->want_n = 0;
  if (model.prefill_end && model.prefill_end(b, (msess *)x, n, p, rc) && !rc) rc = -1;
  if (rc < 0) {   // the device state is unknown
    x->n = 0;
    ckpt_clear(&x->ck);
  } else if (!rc && reused) {
    *reused = p;
  }
  return rc;
}

// run_set_images' images are for one prefill, however it ends
static int prefill_once(run *r, const int32_t *tokens, int n, const int *want, int nwant, int *reused, int cold) {
  const int rc = prefill(r, tokens, n, want, nwant, reused, cold);
  ((run_base *)r)->npimg = 0;
  return rc;
}

int run_prefill(run *r, const int32_t *tokens, int n) { return prefill_once(r, tokens, n, NULL, 0, NULL, 1); }

int run_prefill_cached(run *r, const int32_t *tokens, int n, const int *want, int nwant, int *reused) { return prefill_once(r, tokens, n, want, nwant, reused, 0); }
