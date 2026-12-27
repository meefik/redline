// DFlash2 drafter launchers (layers/kernels/drafter.hip), shared by the models (the width and head counts are the model's: model.h MODEL_DRAFT_*, fixed when the kernels are built);
// the argument structs mirror the kernels'.
#ifndef DRAFTER_H
#define DRAFTER_H
#include <stdint.h>

#define DRF_RING 4096   // positions of the drafter's K/V ring
#define DRF_TILES 17    // key tiles of the block attention (2055 keys at most)
typedef struct { const uint16_t *x, *res, *w; uint16_t *out, *res_out; long ldx, ldo; float eps; } DRmsArgs;
// nb (0 meaning 1): blocks of 8 rows in one launch, one per sequence (Qwen4's batched step); prep and attention then take each block's ring from rings[]
typedef struct { const uint16_t *x, *d, *base; uint16_t *out; long ldx, ldd, ldo; int doff, nb; } DConvArgs;
typedef struct {
  const uint16_t *qkv; long ld; int qoff, koff, voff;
  const uint16_t *qn, *kn;
  uint16_t *q;
  uint8_t *ring;
  const int *pos0, *nrows;
  float eps;
  uint8_t *const *rings;   // set: sequence b's ring, its rows row0[b] .. + nrows[b] at pos0[b] ..
  const int *row0;
  int nb;
} DPrepArgs;
typedef struct { const uint16_t *q; const uint8_t *ring; float *part; uint16_t *out; const int *pa, *lo; float scale; const uint8_t *const *rings; int nb; } DAttnArgs;
typedef struct { const uint16_t *y; long ldy; const int *ids; int V, nvocab; float *pv; int *pi; float *ov; int *oi; } DTkArgs;
typedef struct { const uint16_t *h; const int8_t *pred, *succ; const float *pred_s, *succ_s, *u; const int *cand; const long long *anchor; int vocab; int *out; int nb; int np, bs; } DSelArgs;   // np positions (0: 7), the rows a block apart in h, u and cand (0: 8); the codebooks are int8 with a scale a 128 (pred_s, succ_s)
typedef struct { const uint16_t *src; uint16_t *dst; long ldd; int slot, rows; } DPutArgs;
typedef struct { const long long *anchor; long long *ids; long long mask; } DIdsArgs;
typedef struct { const uint16_t *x; uint16_t *out; long ldx, ldo; int n; } DActArgs;
int op_drf_rms(const DRmsArgs *a, int rows);
int op_drf_conv(const DConvArgs *a);         // nb blocks of 8 rows
int op_drf_prep(const DPrepArgs *a, int rows);     // rows of one K/V write (and the query when qoff >= 0); with rings, at most rows a sequence
int op_drf_attn(const DAttnArgs *a);               // part: [query heads / 4][DRF_TILES][32][130] fp32
int op_drf_topk(const DTkArgs *a, int rows);
int op_drf_select(const DSelArgs *a);
int op_drf_put(const DPutArgs *a);
int op_drf_ids(const DIdsArgs *a);
int op_drf_act(const DActArgs *a, int rows);                 // silu(gate) * up, for a model whose down projection does not apply it

// ---- the drafter's forward, one for every model (layers/drafter.c): the model supplies the target's embedding and lm_head (hooks), its rings and the taps' buffer.
// Shapes come from model.h (MODEL_DRAFT_*), the weights are the one format of scripts/quantize.py's drafter(): the big matrices 4-bit trellis (DrfW) with the
// q | k | v and gate | up rows merged (pack.py), the selector's projection and codebooks int8 with a scale per 128.
#include "tq.h"
#define DRF_LAYERS 5
#define DRF_BLOCK 8   // the anchor and 7 mask rows
#define DRF_BITS 4
typedef struct { const int32_t *words; const float *scale; int N, K; } DrfW;
typedef struct {
  DrfW qkv, kv, o, gu, down, ca, cm;   // kv: the k and v row blocks of qkv (the context's K / V projection)
  const uint16_t *in_ln, *post_ln, *qn, *kn, *base_a, *base_m;
} DrfLayer;
typedef struct {
  DrfLayer l[DRF_LAYERS];
  DrfW fc;
  const uint16_t *hnorm, *norm;
  const int8_t *hp, *pcb, *scb;    // int8 codes: the selector's projection [256][dim], the codebooks [vocab][256]
  const float *hp_s, *pcb_s, *scb_s;
  int vocab;                       // the codebooks' rows
  unsigned ca, cb;                 // the target's trellis constants
  float eps;
} DrfModel;
// device buffers of the forward; rows: the most context rows one ingest takes, brows: the most block rows of a launch (8 a block)
typedef struct {
  uint16_t *h0, *h1, *kv, *x, *res, *hn, *h2, *cv, *cf, *qkv, *q, *ao, *big, *act, *hp;
  float *part, *ptv, *ov;
  int *pti, *oi, *drafts, *meta;   // meta: [anchor position, first context position, context rows, lowest ring position, 8]
  long long *anchor;
  int *host;    // pinned: a block's drafts, then its rows' 16 values and ids, read back with one sync (drf_drafts_get)
  tq_work ws;   // the trellis linears' workspace (op_tq_lin): the prefill path's scratch for rows > 16
} DrfBuf;
int drf_alloc(DrfBuf *b, int rows, int brows);
// The drafter's probability of each of a block's 7 drafts among the 16 best candidates of its head (ov, oi: the block's rows, 16 each; b->ov, b->oi on the device): the weight
// of a verify row in the engine's choice of rows. drf_drafts_get reads a block's 7 drafts and their p back once its launch is enqueued: three async copies
// to pinned memory and one sync (a synchronous copy each waited a host round trip, ~30 us under the profiler).
void drf_conf(const float *ov, const int *oi, const int32_t *drafts, float *p);
int drf_drafts_get(const DrfBuf *b, int32_t *drafts, float *p);
void drf_free(DrfBuf *b);
// where a launch reads and writes the rings: one session (nb 0: ring[l], the positions and counts at pos0[0] ..) or nb sessions (rings + l * rstride: ring l of session s)
typedef struct {
  int nb, rstride;
  uint8_t *ring[DRF_LAYERS];
  uint8_t *const *rings;
  int maxrows;   // nb > 0, an ingest: the most rows of one session
  const int *pos0, *nrows, *row0, *lo;
} DrfPlace;
// the model's side of the block: the target's embedding of the block ids [rows] into x [rows][dim]; the target's lm_head on hx [R][dim] (rows ld apart) into logits the top-16 reads
typedef struct {
  int (*embed)(void *ctx, uint16_t *x, int rows);   // the block's ids are the model's
  int (*head)(void *ctx, const uint16_t *hx, long ld, int R, DTkArgs *tk);   // sets tk->y, ldy, ids, V, nvocab
  void *ctx;
} DrfHooks;
// m context rows aux [m][MODEL_DRAFT_AUX] into every layer's ring; the rows past nrows are computed and not written
int drf_ingest(const DrfModel *d, const DrfBuf *b, const uint16_t *aux, int m, const DrfPlace *p);
// a block (nb blocks) with the anchors in b->anchor; its drafts to b->drafts. np: the drafts a batched step will use (0: all 7)
int drf_block(const DrfModel *d, const DrfBuf *b, const DrfPlace *p, int np, const DrfHooks *h);
// A batched step's drafter for sessions that each have their own rings, in one launch: the ni sessions' accepted rows into their rings (aux [m][MODEL_DRAFT_AUX]; session k's n
// rows start at row0 and go to positions pos ..), then nb blocks of 8 rows through drf_block, so the drafter's weights are read once for all of them. bt holds the device tables of
// a launch (the rings' pointers, the ints); b is the scratch of drf_alloc with at least DRF_BLOCK * nb block rows, its drafts and anchor [DRF_BLOCK * nb] too; the hooks' embed reads
// the model's ids for the blocks (the anchor, then the mask token, 8 a block) which the caller made. np: the drafts each block makes (1 to 6, compact rows; 0: all 7, for nb <= 2 as
// the head takes 16 rows); drafts[k] and p[k] (the drafter's confidence, 0 past np) of block k. The rows of an ingest past a session's n are computed and not written.
typedef struct { uint8_t **ring; int *ints; int max; } DrfBatch;
typedef struct { int pos, lo; int32_t anchor; uint8_t *const *ring; } DrfJob;   // a block at pos with its anchor; the session's ring[DRF_LAYERS], its lowest context position lo
typedef struct { int pos, n, row0; uint8_t *const *ring; } DrfIngest;
int drf_batch_alloc(DrfBatch *bt, int max);
void drf_batch_free(DrfBatch *bt);
int drf_batch_step(const DrfModel *d, const DrfBuf *b, const DrfBatch *bt, const uint16_t *aux, int m, const DrfIngest *in, int ni, const DrfJob *jobs, int nb, int np,
                   const DrfHooks *h, int32_t (*drafts)[DRF_BLOCK - 1], float (*p)[DRF_BLOCK - 1]);
#endif
