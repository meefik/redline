#include "drafter.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lin.h"

#include "dev.h"
#include "model.h"

// the blocks of a launch: nb, 0 meaning 1
static unsigned nblk(int nb) { return nb > 1 ? (unsigned)nb : 1; }

#define DRF_LAUNCH(fn, gx, gy, bx)  \
  DEV_KERNEL(f, "drafter", fn, -3); \
  return dev_launch(f, gx, gy, 1, bx, 1, 1, 0, a, sizeof *a) ? -3 : 0;

int op_drf_rms(const DRmsArgs *a, int rows) {
  if (rows < 1) return -1;
  DRF_LAUNCH("drf_rms", (unsigned)rows, 1, 256)
}
int op_drf_conv(const DConvArgs *a) {
  if (a->nb < 0) return -1;
  DEV_KERNEL(f, "drafter", "drf_conv", -3);
  return dev_launch(f, (MODEL_DRAFT_DIM + 255) / 256, 8, nblk(a->nb), 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}
int op_drf_prep(const DPrepArgs *a, int rows) {
  if (rows < 1 || a->nb < 0 || (a->nb > 1 && !a->rings) || (a->rings && !a->row0)) return -1;
  DEV_KERNEL(f, "drafter", "drf_prep", -3);
  // the query heads, then the K and the V heads
  return dev_launch(f, (unsigned)rows, MODEL_DRAFT_Q_HEADS + 2 * MODEL_DRAFT_KV_HEADS, nblk(a->nb), 128, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}
int op_drf_attn(const DAttnArgs *a) {
  if (a->nb < 0 || (a->nb > 1 && !a->rings)) return -1;
  DEV_KERNEL(fa, "drafter", "drf_attn_a", -3);
  DEV_KERNEL(fb, "drafter", "drf_attn_b", -3);
  const unsigned groups = MODEL_DRAFT_Q_HEADS / 4, nb = nblk(a->nb);
  if (dev_launch(fa, groups, DRF_TILES, nb, 256, 1, 1, 0, a, sizeof *a)) return -3;
  return dev_launch(fb, 32, groups, nb, 128, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}
int op_drf_topk(const DTkArgs *a, int rows) {
  if (rows < 1 || a->V > 248320) return -1;
  static dev_fn *fa, *fb;
  if (!fa && !(fa = dev_kernel("drafter", "drf_topk_a"))) return -3;
  if (!fb && !(fb = dev_kernel("drafter", "drf_topk_b"))) return -3;
  if (dev_launch(fa, (unsigned)rows, 64, 1, 256, 1, 1, 0, a, sizeof *a)) return -3;
  return dev_launch(fb, (unsigned)rows, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}
int op_drf_select(const DSelArgs *a) {
  if (a->nb < 0) return -1;
  DRF_LAUNCH("drf_select", nblk(a->nb), 1, 256)
}
int op_drf_put(const DPutArgs *a) {
  if (a->rows < 1) return -1;
  DRF_LAUNCH("drf_put", 20, (unsigned)a->rows, 256)
}
int op_drf_ids(const DIdsArgs *a) { DRF_LAUNCH("drf_ids", 1, 1, 32) }
int op_drf_act(const DActArgs *a, int rows) {
  if (rows < 1 || a->n < 1) return -1;
  DRF_LAUNCH("drf_act", 8, (unsigned)rows, 256)
}

// ---------------------------------------------------------------------------------------------------- the forward
#define H MODEL_DRAFT_DIM
#define QD (MODEL_DRAFT_Q_HEADS * 128)
#define KVD (MODEL_DRAFT_KV_HEADS * 128)
#define CF (H / 4)                  // the conv's kernel projection: [side][tap][group], groups of 16 channels
#define CFP ((CF + 255) / 256 * 256)   // its rows as coded: whole 256-row blocks
#define NB(p) ((p)->nb > 1 ? (p)->nb : 1)
#define CK(x) do { const int rc_ = (x); if (rc_) return rc_; } while (0)

int drf_alloc(DrfBuf *b, int rows, int brows) {
  const size_t R = (size_t)rows, B = (size_t)brows;
  uint16_t **bf[] = {&b->h0, &b->h1, &b->kv, &b->x, &b->res, &b->hn, &b->h2, &b->cv, &b->cf, &b->qkv, &b->q, &b->ao, &b->big, &b->act, &b->hp};
  const size_t n[] = {R * H, R * H, R * 2 * KVD, B * H, B * H, B * H, B * H, B * H, B * CFP, B * (QD + 2 * KVD), B * QD, B * QD, B * 2 * MODEL_DRAFT_INTER,
                      B * MODEL_DRAFT_INTER, B * 256};
  for (int i = 0; i < 15; i++)
    if (!(*bf[i] = dev_alloc(n[i] * 2))) return -1;
  if (!(b->part = dev_alloc((size_t)(MODEL_DRAFT_Q_HEADS / 4) * DRF_TILES * 32 * 130 * 4 * (brows / DRF_BLOCK > 1 ? brows / DRF_BLOCK : 1))) ||
      !(b->ptv = dev_alloc(B * 64 * 16 * 4)) || !(b->pti = dev_alloc(B * 64 * 16 * 4)) || !(b->ov = dev_alloc(B * 16 * 4)) || !(b->oi = dev_alloc(B * 16 * 4)) ||
      !(b->drafts = dev_alloc(B * 4)) || !(b->meta = dev_alloc(8 * 4)) || !(b->anchor = dev_alloc(B * 8)) ||
      !(b->host = dev_host_alloc((DRF_BLOCK - 1) * 33 * 4)))
    return -1;
  // the largest matrix by rows (op_tq_lin: gemm16's 8 slices of 16 rows, gemv's 12 slices of N / 256 blocks of 4096), by weights, and the widest input
  const long nmax = 2L * MODEL_DRAFT_INTER > H ? 2L * MODEL_DRAFT_INTER : H, wmax = (long)nmax * H > (long)H * MODEL_DRAFT_AUX ? nmax * H : (long)H * MODEL_DRAFT_AUX;
  tq_work *w = &b->ws;
  w->part_n = 192 * nmax;
  if (!(w->part = dev_alloc((size_t)w->part_n * 4)) || !(w->cnt = dev_alloc((size_t)nmax / 256 * 4)) || !(w->xq = dev_alloc((size_t)R * MODEL_DRAFT_AUX)) ||
      !(w->sa = dev_alloc(R * 4)) || !(w->w8 = dev_alloc((size_t)wmax)) || dev_memset(w->cnt, 0, (size_t)nmax / 256 * 4))
    return -1;
  w->xq_n = (long)R * MODEL_DRAFT_AUX; w->sa_n = (long)R;
  if (dev_memset(b->drafts, 0, B * 4)) return -1;   // a batched step drafts fewer than 7 a block: the rest stay valid token ids
  const int m[8] = {0, 0, 0, 0, DRF_BLOCK, 0, 0, 0};
  return dev_upload(b->meta, m, sizeof m);
}

void drf_conf(const float *ov, const int *oi, const int32_t *drafts, float *p) {
  for (int j = 0; j < DRF_BLOCK - 1; j++) {
    float z = 0.f, c = 0.f;
    for (int k = 0; k < 16; k++) {
      const float e = expf(ov[j * 16 + k] - ov[j * 16]);
      z += e;
      if (oi[j * 16 + k] == drafts[j]) c = e;
    }
    p[j] = c / z;
  }
}

int drf_drafts_get(const DrfBuf *b, int32_t *drafts, float *p) {
  int *d = b->host, *oi = d + 17 * (DRF_BLOCK - 1);
  float *ov = (float *)(d + DRF_BLOCK - 1);
  if (dev_download_async(d, b->drafts, (DRF_BLOCK - 1) * 4) || dev_download_async(ov, b->ov, 16 * (DRF_BLOCK - 1) * 4) ||
      dev_download_async(oi, b->oi, 16 * (DRF_BLOCK - 1) * 4) || dev_sync())
    return -1;
  memcpy(drafts, d, (DRF_BLOCK - 1) * 4);
  drf_conf(ov, oi, drafts, p);
  return 0;
}

void drf_free(DrfBuf *b) {
  void *ps[] = {b->h0, b->h1, b->kv, b->x, b->res, b->hn, b->h2, b->cv, b->cf, b->qkv, b->q, b->ao, b->big, b->act, b->hp, b->part, b->ptv, b->pti, b->ov, b->oi,
                b->drafts, b->meta, b->anchor, b->ws.part, b->ws.cnt, b->ws.xq, b->ws.sa, b->ws.w8};
  for (size_t i = 0; i < sizeof ps / sizeof *ps; i++) dev_free(ps[i]);
  dev_host_free(b->host);
  *b = (DrfBuf){0};
}

static int lin(const DrfModel *d, const DrfBuf *b, const DrfW *w, const uint16_t *x, long ldx, uint16_t *y, long ldy, int M) {
  return op_tq_lin(&b->ws, x, ldx, NULL, w->words, w->scale, y, ldy, M, w->N, w->K, DRF_BITS, d->ca, d->cb);
}

int drf_ingest(const DrfModel *d, const DrfBuf *b, const uint16_t *aux, int m, const DrfPlace *p) {
  CK(lin(d, b, &d->fc, aux, MODEL_DRAFT_AUX, b->h0, H, m));
  const DRmsArgs rm = {b->h0, NULL, d->hnorm, b->h1, NULL, H, H, d->eps};
  CK(op_drf_rms(&rm, m));
  for (int l = 0; l < DRF_LAYERS; l++) {
    const DrfLayer *y = &d->l[l];
    CK(lin(d, b, &y->kv, b->h1, H, b->kv, 2 * KVD, m));
    const DPrepArgs pr = {b->kv, 2 * KVD, -1, 0, KVD, y->qn, y->kn, NULL, p->nb ? NULL : p->ring[l], p->pos0, p->nrows, d->eps,
                          p->nb ? p->rings + l * p->rstride : NULL, p->row0, p->nb};
    CK(op_drf_prep(&pr, p->nb ? p->maxrows : m));
  }
  return 0;
}

static int conv(const DrfBuf *b, const uint16_t *x, const uint16_t *base, int side, uint16_t *out, int nb) {
  const DConvArgs c = {x, b->cf, base + (size_t)side * 2 * H, out, H, CFP, H, side * CF / 2, nb};
  return op_drf_conv(&c);
}

int drf_block(const DrfModel *d, const DrfBuf *b, const DrfPlace *p, int np, const DrfHooks *h) {
  const int nb = p->nb, R8 = DRF_BLOCK * NB(p);
  CK(h->embed(h->ctx, b->x, R8));
  for (int l = 0; l < DRF_LAYERS; l++) {
    const DrfLayer *y = &d->l[l];
    const DRmsArgs rm = {b->x, l ? b->res : NULL, y->in_ln, b->hn, b->res, H, H, d->eps};
    CK(op_drf_rms(&rm, R8));
    CK(lin(d, b, &y->ca, b->hn, H, b->cf, CFP, R8));
    CK(conv(b, b->hn, y->base_a, 0, b->cv, nb));
    CK(lin(d, b, &y->qkv, b->cv, H, b->qkv, QD + 2 * KVD, R8));
    const DPrepArgs pr = {b->qkv, QD + 2 * KVD, 0, QD, QD + KVD, y->qn, y->kn, b->q, nb ? NULL : p->ring[l], p->pos0, p->nrows, d->eps,
                          nb ? p->rings + l * p->rstride : NULL, p->row0, nb};
    CK(op_drf_prep(&pr, DRF_BLOCK));
    const DAttnArgs at = {b->q, nb ? NULL : p->ring[l], b->part, b->ao, p->pos0, p->lo, 0.08838834764831845f /* 128 ^ -0.5 */, nb ? (const uint8_t *const *)p->rings + l * p->rstride : NULL, nb};
    CK(op_drf_attn(&at));
    CK(lin(d, b, &y->o, b->ao, QD, b->h2, H, R8));
    CK(conv(b, b->h2, y->base_a, 1, b->cv, nb));
    const DRmsArgs rm2 = {b->cv, b->res, y->post_ln, b->hn, b->res, H, H, d->eps};
    CK(op_drf_rms(&rm2, R8));
    CK(lin(d, b, &y->cm, b->hn, H, b->cf, CFP, R8));
    CK(conv(b, b->hn, y->base_m, 0, b->cv, nb));
    CK(lin(d, b, &y->gu, b->cv, H, b->big, 2 * MODEL_DRAFT_INTER, R8));
    const DActArgs ac = {b->big, b->act, 2 * MODEL_DRAFT_INTER, MODEL_DRAFT_INTER, MODEL_DRAFT_INTER};
    CK(op_drf_act(&ac, R8));
    CK(lin(d, b, &y->down, b->act, MODEL_DRAFT_INTER, b->h2, H, R8));
    CK(conv(b, b->h2, y->base_m, 1, b->x, nb));
  }
  const DRmsArgs rf = {b->x, b->res, d->norm, b->hn, NULL, H, H, d->eps};
  CK(op_drf_rms(&rf, R8));
  const int cmp = nb && np > 0;   // compact rows [block][np], read in place (one draft) or gathered from the blocks' first np mask rows
  const int R = cmp ? nb * np : R8 - 1;   // rows 1 .. R8 - 1: every block's mask rows (the anchor rows of the blocks after the first are unused)
  const uint16_t *hx = b->hn + H;
  long ld = H;
  if (cmp && np == 1) ld = (long)DRF_BLOCK * H;
  else if (cmp) {
    for (int k = 0; k < nb; k++) CK(dev_copy(b->h2 + (size_t)k * np * H, b->hn + ((size_t)k * DRF_BLOCK + 1) * H, (size_t)np * H * 2));
    hx = b->h2;
  }
  DTkArgs tk = {0};
  CK(h->head(h->ctx, hx, ld, R, &tk));
  tk.pv = b->ptv; tk.pi = b->pti; tk.ov = b->ov; tk.oi = b->oi;
  CK(op_drf_topk(&tk, R));
  const LinArgs hp = {hx, d->hp, b->hp, ld, H, 256, R, 256, H, 1, d->hp_s};
  CK(op_lin(&hp));
  const DSelArgs sl = {b->hp, d->pcb, d->scb, d->pcb_s, d->scb_s, b->ov, b->oi, b->anchor, d->vocab, b->drafts, nb, cmp ? np : 0, cmp ? np : 0};
  return op_drf_select(&sl);
}

int drf_batch_alloc(DrfBatch *bt, int max) {
  bt->max = max;
  bt->ring = dev_alloc((size_t)2 * DRF_LAYERS * max * sizeof(void *));
  bt->ints = dev_alloc((size_t)7 * max * 4);
  return bt->ring && bt->ints ? 0 : -1;
}

void drf_batch_free(DrfBatch *bt) {
  dev_free(bt->ring);
  dev_free(bt->ints);
  *bt = (DrfBatch){0};
}

int drf_batch_step(const DrfModel *d, const DrfBuf *b, const DrfBatch *bt, const uint16_t *aux, int m, const DrfIngest *in, int ni, const DrfJob *jobs, int nb, int np,
                   const DrfHooks *h, int32_t (*drafts)[DRF_BLOCK - 1], float (*p)[DRF_BLOCK - 1]) {
  const int mx = bt->max;
  uint8_t *rg[2 * DRF_LAYERS * 64] = {0};
  int iv[7 * 64] = {0}, mrows = 0;
  long long anc[64] = {0};
  if (ni > mx || nb > mx || mx > 64) return -1;
  // the ring tables: ingest's rings [DRF_LAYERS][mx] then the blocks'; the ints: the ingest's positions, counts and first rows, then the blocks' positions, lowest positions, counts and first rows
  for (int k = 0; k < ni; k++) {
    for (int l = 0; l < DRF_LAYERS; l++) rg[l * mx + k] = in[k].ring[l];
    iv[k] = in[k].pos;
    iv[mx + k] = in[k].n;
    iv[2 * mx + k] = in[k].row0;
    mrows = in[k].n > mrows ? in[k].n : mrows;
  }
  for (int k = 0; k < nb; k++) {
    for (int l = 0; l < DRF_LAYERS; l++) rg[(DRF_LAYERS + l) * mx + k] = jobs[k].ring[l];
    iv[3 * mx + k] = jobs[k].pos;
    iv[4 * mx + k] = jobs[k].lo;
    iv[5 * mx + k] = DRF_BLOCK;       // the rows a block takes and where they start (prep's row counts and starts)
    iv[6 * mx + k] = DRF_BLOCK * k;
    anc[k] = jobs[k].anchor;
  }
  CK(dev_upload(bt->ring, rg, sizeof rg[0] * (size_t)2 * DRF_LAYERS * mx));
  CK(dev_upload(bt->ints, iv, sizeof iv[0] * (size_t)7 * mx));
  if (nb) CK(dev_upload(b->anchor, anc, (size_t)nb * 8));
  if (ni) {
    const DrfPlace pi = {.nb = ni, .rings = bt->ring, .rstride = mx, .maxrows = mrows, .pos0 = bt->ints, .nrows = bt->ints + mx, .row0 = bt->ints + 2 * mx};
    CK(drf_ingest(d, b, aux, m, &pi));
  }
  if (!nb) return 0;
  const DrfPlace pl = {.nb = nb, .rings = bt->ring + DRF_LAYERS * mx, .rstride = mx, .pos0 = bt->ints + 3 * mx, .lo = bt->ints + 4 * mx, .nrows = bt->ints + 5 * mx, .row0 = bt->ints + 6 * mx};
  CK(drf_block(d, b, &pl, np, h));
  CK(dev_sync());
  // the head's top 16 of the drafted rows: block k's draft j is row k * np + j (np compact rows a block) or 8 k + j (every mask row)
  const int rows = np ? nb * np : DRF_BLOCK * nb - 1;
  int32_t dr[DRF_BLOCK * 64];
  float ov[16 * DRF_BLOCK * 64];
  int oi[16 * DRF_BLOCK * 64];
  CK(dev_download(dr, b->drafts, (size_t)DRF_BLOCK * nb * 4));
  CK(dev_download(ov, b->ov, (size_t)rows * 16 * 4));
  CK(dev_download(oi, b->oi, (size_t)rows * 16 * 4));
  for (int k = 0; k < nb; k++) {
    memcpy(drafts[k], dr + DRF_BLOCK * k, (DRF_BLOCK - 1) * 4);
    const int row0 = np ? k * np : DRF_BLOCK * k, nj = np ? np : DRF_BLOCK - 1;
    drf_conf(ov + row0 * 16, oi + row0 * 16, drafts[k], p[k]);
    for (int j = nj; j < DRF_BLOCK - 1; j++) p[k][j] = 0.f;   // not drafted this step
  }
  return 0;
}
