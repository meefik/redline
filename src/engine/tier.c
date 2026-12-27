// The host tier of whole conversations, once for every model: an idle session's state is copied out of its slot into a pinned arena, so that
// the slot can serve another conversation, and copied back when its conversation returns. The engine owns what picks a conversation (the tokens, the checkpoint table, the
// recency), the arena's extents and which image goes when the arena is full; the model owns the bytes (model_ops.h). The session pick that finds a conversation in an image is
// engine/session.c's.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../layers/drafter.h"
#include "dev.h"
#include "model_ops.h"
#include "run_base.h"

int image_move(image_io *io, void *dev, size_t bytes) {
  if (io->h && bytes && (io->up ? dev_upload_async(dev, io->h + io->off, bytes) : dev_download_async(io->h + io->off, dev, bytes))) return -1;
  io->off += bytes;
  return 0;
}

int image_pages(image_io *io, void *pool, size_t page_bytes, const kvsess *s, int n) {
  for (int k = 0; k < n; k++)
    if (image_move(io, (uint8_t *)pool + (size_t)s->dev[k] * page_bytes, page_bytes)) return -1;
  return 0;
}

int image_rings(image_io *io, uint8_t *const *ring, int layers, int heads, int pos) {
  const size_t rows = pos < DRF_RING ? pos : DRF_RING;   // a position is at its slot modulo DRF_RING
  for (int l = 0; l < layers; l++)
    for (int h = 0; h < heads; h++)
      if (image_move(io, ring[l] + (size_t)h * DRF_RING * 256, rows * 256)) return -1;
  return 0;
}

static void drop_img(timg *m) {
  free(m->meta.tok);
  memset(m, 0, sizeof *m);
}

void run_tier_clear(run_base *b) {
  for (int i = 0; i < TIER_IMG_MAX; i++) drop_img(&b->img[i]);
}

void run_tier_free(run_base *b) {
  run_tier_clear(b);
  dev_host_free(b->tier);
}

// A free extent of the arena of `len` bytes (first fit among the images), or (size_t)-1
static size_t find_extent(const run_base *b, size_t len) {
  size_t at = 0;
  for (;;) {
    size_t next = b->tier_bytes;   // the lowest image start at or past `at`
    int hit = 0;
    for (int i = 0; i < TIER_IMG_MAX; i++) {
      const timg *m = &b->img[i];
      if (!m->used) continue;
      if (m->off < at + len && m->off + m->len > at) { at = m->off + m->len; hit = 1; break; }
      if (m->off >= at && m->off < next) next = m->off;
    }
    if (hit) continue;
    return next - at >= len ? at : (size_t)-1;
  }
}

// The least recently picked image other than `keep` (an index, or -1), dropped; 0 when there is none
static int evict(run_base *b, int keep) {
  int v = -1;
  for (int i = 0; i < TIER_IMG_MAX; i++)
    if (b->img[i].used && i != keep && (v < 0 || b->img[i].meta.pages.lru < b->img[v].meta.pages.lru)) v = i;
  if (v < 0) return 0;
  drop_img(&b->img[v]);
  return 1;
}

static int free_entry(const run_base *b) {
  for (int i = 0; i < TIER_IMG_MAX; i++)
    if (!b->img[i].used) return i;
  return -1;
}

// Either way the slot is empty afterwards. v is any session but not one a request holds.
int run_tier_offload(run_base *b, int v, int keep) {
  esess *x = run_sess(b, v);
  int stored = 0;
  if (b->tier && x->n > 0) {
    const size_t len = model.image_out(b, (msess *)x, NULL);
    int slot = free_entry(b);
    size_t at = (size_t)-1;
    while (len != (size_t)-1 && len <= b->tier_bytes) {
      at = find_extent(b, len);
      if (slot < 0) {   // all the entries are in use: one goes
        if (!evict(b, keep)) break;
        slot = free_entry(b);
        continue;
      }
      if (at != (size_t)-1 || !evict(b, keep)) break;
    }
    if (slot >= 0 && at != (size_t)-1 && len <= b->tier_bytes && model.image_out(b, (msess *)x, b->tier + at) == len) {
      timg *m = &b->img[slot];
      memset(m, 0, sizeof *m);
      m->used = 1;
      m->off = at;
      m->len = len;
      m->meta.tok = malloc((size_t)x->n * 4);
      memcpy(m->meta.tok, x->tok, (size_t)x->n * 4);
      m->meta.n = x->n;
      m->meta.ck = x->ck;
      memcpy(m->meta.img, x->img, sizeof x->img);
      m->meta.nimg = x->nimg;
      m->meta.pages.lru = x->pages.lru;
      stored = 1;
    }
  }
  run_sess_clear(b, x);
  return stored;
}

// Image i back into slot v (empty), which then holds the conversation; the image is freed.
int run_tier_restore(run_base *b, int v, int i) {
  timg *m = &b->img[i];
  esess *x = run_sess(b, v);
  x->n = m->meta.n;   // image_in takes the pages for it, and reads which checkpoint slots the image holds
  x->ck = m->meta.ck;
  b->img_keep = i;    // they may come from sessions that go to the tier: not at the cost of this image
  const int rc = model.image_in(b, (msess *)x, b->tier + m->off);
  b->img_keep = -1;
  if (rc) { run_sess_clear(b, x); return -1; }
  memcpy(x->tok, m->meta.tok, (size_t)m->meta.n * 4);
  memcpy(x->img, m->meta.img, sizeof x->img);
  x->nimg = m->meta.nimg;
  x->pages.lru = m->meta.pages.lru;
  drop_img(m);
  return 0;
}

void run_pool_drop(void *m, int i) {
  run_base *b = m;
  if (b->tier) run_tier_offload(b, i, b->img_keep);
  else run_sess_clear(b, run_sess(b, i));
}
