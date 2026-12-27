// The sessions of run.h, once for every model: which session a request continues, holding and releasing, the current session, the request's sampling. A model supplies the
// rest of a session through its model_ops (rewind, image_out, image_in) and begins its own session struct with an esess (run_base.h).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev.h"
#include "model_ops.h"
#include "run_base.h"

void run_sess_clear(run_base *b, esess *x) {
  kvpool_release(&b->pool, &x->pages);
  x->n = x->gon = x->nimg = 0;
  ckpt_clear(&x->ck);
  if (model.rewind) model.rewind(b, (msess *)x, 0);
}

// Whether the pool can take image i's pages: the free ones and those of every session no request holds
static int image_fits(const run_base *b, int i) {
  long avail = b->pool.nfree;
  for (int k = 0; k < b->nsess; k++)
    if (!b->pool.s[k]->held) avail += b->pool.s[k]->ndev;
  return (b->img[i].meta.n + b->page_tokens - 1) / b->page_tokens <= avail;
}

// The session a request continues: the live state is a prefix of the prompt, or its newest checkpoint (the start of its last generation prompt) is inside the shared
// prefix; else an empty one, else the least recently picked idle one. A session that only shares the system prompt is not taken while a spare exists.
int run_session_pick(run *r, const int32_t *tokens, int n) {
  run_base *b = (run_base *)r;
  if (n < 1) { snprintf(b->err, sizeof b->err, "empty prompt"); return -1; }
  int best = -1, bestp = 0, bimg = -1, empty = -1, lru = -1, slot = -1, slotp = 0;   // slot: the best of the sessions alone
  for (int k = 0; k < b->nsess + (b->tier ? TIER_IMG_MAX : 0); k++) {   // the sessions, then the host tier's images
    const int in_slot = k < b->nsess, ii = k - b->nsess;
    const esess *x = in_slot ? run_sess(b, k) : &b->img[ii].meta;
    if (in_slot ? x->pages.held : !b->img[ii].used) continue;
    if (in_slot) {
      if (!x->n && !x->pages.ndev && empty < 0) empty = k;
      if (lru < 0 || x->pages.lru < run_sess(b, lru)->pages.lru) lru = k;
    }
    int ks;
    const int q = run_resume(b, x, tokens, n, &ks), p = ks < 0 || x->ck.pos[ks] == ckpt_newest(&x->ck) ? q : 0;   // a checkpoint counts when it is the newest (the end of the last prompt)
    if (p > bestp) { best = k; bestp = p; bimg = in_slot ? -1 : ii; }
    if (in_slot && p > slotp) { slot = k; slotp = p; }
  }
  // no room for its pages: it stays in the tier, and the prompt takes the best session, else runs cold (or run_kv_fit refuses it). A failed restore is a device error.
  if (bimg >= 0 && !image_fits(b, bimg)) { best = slot; bimg = -1; }
  const int pick = best >= 0 && bimg < 0 ? best : empty >= 0 ? empty : lru;
  if (pick < 0) { snprintf(b->err, sizeof b->err, "all %d sessions are held by requests in progress", b->nsess); return -1; }
  if (bimg >= 0 || (best < 0 && b->tier)) {   // a slot gives up its conversation to the tier (an empty one has nothing to give); an image comes in
    if (run_sess(b, pick)->n > 0) run_tier_offload(b, pick, bimg);
    if (bimg >= 0 && run_tier_restore(b, pick, bimg)) return -1;
  }
  if (run_sess(b, pick) != b->s && model.select && model.select(b, (msess *)b->s, (msess *)run_sess(b, pick))) return -1;
  b->s = run_sess(b, pick);
  b->s->gon = 0;
  b->s->pages.held = 1;
  b->s->pages.lru = ++b->lru_ctr;
  return pick;
}

void run_session_release(run *r, int s) {
  run_base *b = (run_base *)r;
  if (s >= 0 && s < b->nsess) run_sess(b, s)->pages.held = 0;
}

int run_session_use(run *r, int s) {
  run_base *b = (run_base *)r;
  if (s < 0 || s >= b->nsess) { snprintf(b->err, sizeof b->err, "no session %d", s); return -1; }
  if (run_sess(b, s) != b->s && model.select && model.select(b, (msess *)b->s, (msess *)run_sess(b, s))) return -1;
  b->s = run_sess(b, s);
  return 0;
}

int run_has_vision(const run *r) { return ((const run_base *)r)->vision; }

int run_set_images(run *r, const run_image *img, int n) {
  run_base *b = (run_base *)r;
  b->npimg = 0;
  if (n < 0 || n > RUN_IMAGES || (n && (!img || !b->vision))) {
    snprintf(b->err, sizeof b->err, n && !b->vision ? "the model has no vision tower" : "%d images, at most %d", n, RUN_IMAGES);
    return -1;
  }
  if (n) memcpy(b->pimg, img, (size_t)n * sizeof *img);
  b->npimg = n;
  return 0;
}

int run_session_count(const run *r) { return ((const run_base *)r)->nsess; }
int run_max_ctx(const run *r) { return ((const run_base *)r)->max_ctx; }
const char *run_error(const run *r) { return ((const run_base *)r)->err; }

int run_set_sampling(run *r, float temp, float top_p, int top_k, uint64_t seed) {
  run_base *b = (run_base *)r;
  if (temp > 0 && (top_k < 1 || top_k > RUN_SAMPLE_KMAX)) {
    snprintf(b->err, sizeof b->err, "sampling needs 1 <= top_k <= %d", RUN_SAMPLE_KMAX);
    return -1;
  }
  b->s->sp = samp_params(temp, top_p, top_k, seed);
  if (b->s->dsp && dev_upload(b->s->dsp, &b->s->sp, sizeof b->s->sp)) { snprintf(b->err, sizeof b->err, "sampling: %s", dev_error()); return -1; }
  return model.sampling ? model.sampling(b, (msess *)b->s) : 0;
}

int run_greedy_begin(run *r, int32_t token, int pos) {
  esess *x = ((run_base *)r)->s;
  if (model.greedy && model.greedy(r, (msess *)x, token, pos)) return -1;
  x->gnext = token;
  x->gpos = pos;
  x->gon = 1;
  return 0;
}

int run_sess_alloc(run_base *b, esess *x, int nbmax, int ck_slots) {
  x->tok = malloc((size_t)(b->max_ctx + SPEC_ROWS_MAX) * 4);   // a step writes its rows past the position before it knows how many it keeps
  x->pages.dev = calloc((size_t)nbmax, 4);
  ckpt_init(&x->ck, ck_slots);
  if (x->tok && x->pages.dev) return 0;
  snprintf(b->err, sizeof b->err, "out of memory");
  return -1;
}

void run_sess_free(esess *x) {
  free(x->tok);
  free(x->pages.dev);
}

long run_kv_pool_tokens(const run *r) { return (long)((const run_base *)r)->pool.pages * ((const run_base *)r)->page_tokens; }
long run_host_kv_tokens(const run *r) { return ((const run_base *)r)->host_tokens; }

void run_kv_fit(run *r, const int *s, const long *upto, int n, int *fits) {
  run_base *b = (run_base *)r;
  long avail = b->pool.nfree;
  for (int i = 0; i < b->nsess; i++) {
    int listed = 0;
    for (int j = 0; j < n; j++) listed |= s[j] == i;
    if (!listed && !b->pool.s[i]->held) avail += b->pool.s[i]->ndev;
  }
  for (int j = 0; j < n; j++) {
    const long need = (upto[j] + b->page_tokens - 1) / b->page_tokens - b->pool.s[s[j]]->ndev;
    fits[j] = need <= avail;
    if (!fits[j]) snprintf(b->err, sizeof b->err, "KV pool exhausted: %ld tokens do not fit beside the requests in progress (%d pages of %d tokens)", upto[j], b->pool.pages, b->page_tokens);
    else if (need > 0) avail -= need;
  }
}

int run_base_size(run_base *b, const run_cfg *cfg, const run_geom *g, char *err, size_t errn) {
  b->nsess = cfg->sessions > 0 ? cfg->sessions : 1;
  b->ck_n = g->ck_fixed ? g->ck_fixed : cfg->ck_slots > 0 ? cfg->ck_slots : b->nsess == 1 ? g->ck_one : g->ck_many;
  const long dflt = b->nsess > 1 ? g->ctx_many : g->ctx_one;
  const long ctx = cfg->kv_tokens > 0 ? cfg->kv_tokens : dflt ? dflt : g->max_ctx;
  if (cfg->sessions < 0 || b->nsess > g->max_sessions || b->ck_n > CKPT_MAX || cfg->kv_tokens < 0 || cfg->host_kv_tokens < 0) {
    snprintf(err, errn, "%s: %d sessions (1..%d), %d checkpoint slots (1..%d), %ld KV tokens, %ld host KV tokens", g->name, cfg->sessions, g->max_sessions, b->ck_n, CKPT_MAX,
             cfg->kv_tokens, cfg->host_kv_tokens);
    return -1;
  }
  b->page_tokens = g->page;
  b->pool.pages = (int)((ctx + g->page - 1) / g->page);
  b->host_tokens = (int)cfg->host_kv_tokens;
  b->max_ctx = (long)b->pool.pages * g->page < g->max_ctx ? b->pool.pages * g->page : (int)g->max_ctx;   // the pool's capacity: the other sessions' pages can all be taken
  return 0;
}

int run_base_pool(run_base *b, size_t token_bytes) {
  if (kvpool_init(&b->pool, b->pool.pages, b->nsess)) { snprintf(b->err, sizeof b->err, "out of memory"); return -1; }
  b->pool.m = b;
  b->pool.drop = run_pool_drop;
  for (int i = 0; i < b->nsess; i++) b->pool.s[i] = &run_sess(b, i)->pages;
  b->img_keep = -1;
  b->tier_bytes = (size_t)b->host_tokens * token_bytes;
  if (b->tier_bytes && !(b->tier = dev_host_alloc(b->tier_bytes))) {
    snprintf(b->err, sizeof b->err, "host KV tier: cannot pin %.1f GB", (double)b->tier_bytes / 1e9);
    return -1;
  }
  return 0;
}

void run_base_free(run_base *b) {
  for (int i = 0; b->sb && i < b->nsess; i++) run_sess_free(run_sess(b, i));
  kvpool_free(&b->pool);
  dev_free(b->sc_hid); dev_free(b->sc_next); dev_free(b->sc_xlp); dev_free(b->sc_xrows);
  run_tier_free(b);
}
