// Muse-Glimmer-1.5-30B's forward pass (transformers' MuseGlimmerTextModel, modeling_muse_glimmer.py) on the shared kernels of src/layers and the few of
// src/models/muse-glimmer-1_5-30b/kernels, behind run.h. Per chunk of M tokens at positions pos0..: the embedding rows and their weightless RMSNorm, 52 layers
// (attention, then the SwiGLU MLP, each closed by a norm before it joins the residual stream), the final norm; the head and its softcap on demand.
//
// Attention: separate q / k / v / gate projections coded as one matrix (per query head its query rows then its gate rows, then the keys and the values: quantize.py),
// a weightless QK norm (the queries times qk_scale_factor, folded into the softmax scale), RoPE on the sliding layers only (the global ones, every fourth, are NoPE),
// and the output times sigmoid(gate). The KV is paged fp8 in the shared layout of layers/attn.h: the 13 global layers on pages of GPG positions from the shared pool, the
// 39 sliding ones in a ring of RING_PAGES pages of SPG on a wrapping block table, read through the shared kernels' window with a constant sink of -9984 (exp = 0) and no
// bias, so the window needs no kernel of its own.
//
// There is no recurrent state: a checkpoint is a position (the KV below it is not disturbed by later positions while the ring has not wrapped over the window before
// it), a verify step writes the KV of its rows and the commit moves the position. The picks run_set_sampling asks for are made on the device (layers/rowpick.h) from
// the step's logits rounded to bf16, the draw being splitmix64(seed, the token's position). Prefill and decode share one code path (a step is a chunk of one token).
#include "vision.h"
#include "run.h"
#include "run_base.h"
#include "model_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev.h"
#include "drafter_bind.h"
#include "kvpool.h"
#include "model.h"
#include "ops.h"
#include "rowpick.h"

#define H MODEL_HIDDEN
#define FF MODEL_INTER
#define QD (MODEL_Q_HEADS * MODEL_HEAD_DIM)     // 4096
#define KD (MODEL_KV_HEADS * MODEL_HEAD_DIM)    // 256
#define QKV_N (2 * QD + 2 * KD)                 // 8704: per query head its query and gate rows, then the keys, then the values
#define HEAD_BLOCK 8192
#define HEAD_N MODEL_VOCAB_PAD                  // the head's rows: the vocabulary padded to a multiple of 256, the trellis' row block
#define CH 4096                                 // the longest prefill chunk (a model-own size: the weights are dequantised once a chunk)
#define GPG 1024                                // a global layer's page (the shared attention reads the cache through a block table)
#define SPG 64                                  // a sliding layer's page: its ring is RING_PAGES of them, the block table wraps
#define RING_PAGES ((MODEL_WINDOW + CH) / SPG + 1)   // the ring holds the window, the longest chunk (it is written before it attends) and a page
#define RING (RING_PAGES * SPG)
#define SCORE_BLOCK 128
#define NSNAP 6                                 // checkpoint slots: the landmarks of the last prompt (the serve loop's) and its end
#define SNAP_REACH ((RING_PAGES - 1) * SPG - MODEL_WINDOW + 1 - ATTN_VER_MAX)   // a checkpoint is resumable while no more tokens than this were fed after it: the ring still holds the window before it
#define GLOBAL_SEG 512                          // keys a segment of the decode attention has (layers/attn.h): the global layers' long contexts, a few of them for the merge
#define SEG_WG_GLOBAL 32                        // workgroups for each KV head of the decode attention: 2 KV heads, so 64 in all (the 8 KV heads of the other models take 8 each)
#define SEG_WG_RING 16
#define RING_SEG 128                            // the sliding ones' window in several, for their workgroups
#define GLOBAL_NSEG AV_NSEG(MODEL_MAX_CTX, GLOBAL_SEG)   // the attention's partial slots for a KV head: the segments of the longest context
#define MAXR (16 * ATTN_VER_MAX)                // rows of a verify launch: 16 query heads of each of its tokens
#define DRAFT_BLOCK DRF_BLOCK                   // the anchor and 7 mask rows
#define DRAFT_WINDOW 2048                       // the drafter's attention window (config sliding_window)
#define DRF_RING_BYTES ((size_t)MODEL_DRAFT_KV_HEADS * DRF_RING * 256)   // one layer's ring: K and V, fp8
#define DBMAX 8                                 // blocks of one launch: the sessions of a batched step that draft (each needs 2 rows at least, of the step's 16)
#define IBMAX 16                                // sessions in one batched step: the rows of the batch's linear layers and the head
#define TIER_TOKEN_BYTES (MODEL_GLOBALS * KD * 2)   // the host budget a token of `ram_tokens` stands for: the K and V (fp8) of the global layers

typedef struct {
  tqw qkv, o, gu, down;
  const uint16_t *in_ln, *post_attn_ln, *pre_ff_ln, *post_ff_ln;
} layer_w;

typedef struct {
  uint8_t *kv;   // the paged fp8 cache [block][page][KV head][K | V]: global GPG-position pages from the pool, sliding RING_PAGES pages of SPG on a wrapping table
  const int *bt; // its block table (device): logical page -> block
  int ring;      // sliding: the ring's rows; 0: global
} app_s;

// A conversation resident in the engine: its caches, block tables and token list. Weights and scratch are shared.
typedef struct {
  esess;         // the engine's part: tokens, position (n: the token list's length), KV pages (held while a request uses it), sampling, the decode chain's input (engine/run_base.h)
  app_s A[MODEL_LAYERS];
  int *btg, *bts;   // the block tables, on the device: the pages above, and the wrap of the sliding ring
  uint8_t *dring[DRF_LAYERS];   // the drafter's K / V rings
  int pos, ctx_pos, vm;
  int dr_lo;   // the drafter's rings hold [dr_lo, ctx_pos): later than 0 after steps that kept no context
  int32_t vtok[ATTN_VER_MAX];
  dev_graph *g[ATTN_VER_MAX + 1][2];   // its forward of M <= ATTN_VER_MAX rows recorded, by M and tapon (forward); recorded at its second run
  uint8_t gw[ATTN_VER_MAX + 1][2];
} isess;

struct run {
  run_base;      // first, anonymous (-fms-extensions): the engine's part of a run (engine/run_base.h): err, max_ctx, chunk, the sessions, the KV pool
  const red *rd;
  const weights *w;
  layer_w L[MODEL_LAYERS];
  const uint16_t *norm;
  const int32_t *emb_w;                    // the embedding in the trellis: words, bf16 scales per (row, 128 columns), its bits; hmat the H128 it rotates back with
  const uint16_t *emb_gs;
  int emb_k;
  float *hmat;
  uint16_t *embr;                          // the embedding rows before their norm [CH][H]
  tqw thead;                               // the head in the trellis, its rows padded to HEAD_N
  tq_work tw;                              // op_tq_lin's workspace
  uint16_t *hb;                            // the head's bf16 logits [rows][HEAD_N] before the softcap
  uint16_t *rope;                          // the cos | sin table [max_ctx][128] of the sliding layers
  uint16_t *ones;                          // the weight of the QK norms: 1 (the norms have none)
  uint16_t *sinkc, *zrel;                  // the sliding window's constant sink logits [32] (-9984) and its zero bias [1]
  // the drafter (draft: loaded; the tensors are the .red's `drafter.*`)
  int draft;
  int tapon;                               // the forward in progress captures the taps
  DrfModel dm;
  DrfBuf db;
  uint16_t *tapbuf, *daux, *dY;            // the last forward's taps [5][CH][H]; the taps of rows concatenated [CH][MODEL_DRAFT_AUX]; the head's logits of the mask rows
  int *dids;                               // the block's ids (the anchor, then the mask token); a batched launch: DBMAX blocks
  DrfBatch bdr;                            // the device tables of a launch of the blocks of several sessions
  uint16_t *lgb;                           // the picked rows' logits, bf16 (the device sampler's input), [hrows][MODEL_VOCAB]
  SampParams *psp;                         // their sampling and positions on the device, and their picks [hrows]
  int *ppos, *pick_d;
  int *idt;                                // the identity map of the head's columns to token ids
  // scratch, CH rows
  int32_t *ids;
  int *d_pos;                              // the position of each row
  int *hpos;                               // host: the same, for the synchronous uploads
  uint8_t *q8;                             // the queries as fp8 [CH][QD]
  float *one, *po, *pm, *pl;               // the scale 1; the verify kernel's partial rows, row maxima and sums
  int *d_cu, *d_su;                        // the attention's sequence bounds a segment (a session's rows): {0, rows} and its keys (IBMAX)
  struct vin {   // pinned: a step's small inputs and picks, copied async. A field is written again only after a sync that follows its copy: each pick ends with one, a
                 //   chunk's or batched step's synchronous id upload comes before its forward
    int cu[2 * IBMAX], su[IBMAX], ids[ATTN_VER_MAX], tpos[ATTN_VER_MAX], pos[SPEC_ROWS_MAX], pick[SPEC_ROWS_MAX], cmeta[2], dids[DRAFT_BLOCK], bmeta[4];
    SampParams sp[SPEC_ROWS_MAX];
    long long anc;
  } *vin;
  int bt0[IBMAX], bcnt[IBMAX];             // the last batched step: each session's first row and its rows
  int32_t btok[SPEC_ROWS_MAX];             // its rows' tokens
  uint16_t *xa, *xb, *x2, *xn, *qkv, *gate, *ao, *og, *o, *pn, *gu, *act, *dn, *hfin, *ylast;
  int score;
  uint16_t *yall;                          // scoring run: the final hidden state of every prefilled position
  int yall_cap, yall_n;
  void **al;                               // every device buffer the run allocated (alloc), for run_free
  int nal, cal;
  isess *ss;                               // the sessions (run_base's sb / s point into them)
  vision vis;                              // the tower (vision.red), for the requests' images
  uint16_t *vis_feat[RUN_IMAGES];          // host, the current prefill's: the tower's output [gh gw][H] of the images it computes rows of
  uint8_t *gkv[MODEL_LAYERS];
};
#define SETCUR(r, x) ((r)->s = (esess *)(x))
#define CUR(r) ((isess *)(r)->s)   // the current session (run_base's esess *s)
#define CURI(r) ((int)(CUR(r) - (r)->ss))

// ---------------------------------------------------------------------------------------------------------------- weights
// dst = the tensor (dtype dt, numel elements, the name printf-style), else ok = 0
#define T(dst, dt, numel, ...) (ok &= ((dst) = weights_get(r->w, r->err, sizeof r->err, dt, 0, numel, __VA_ARGS__)) != NULL)

static int bind(run *r) {
  int ok = 1;
  const red_ent *ee;
  r->emb_w = weights_named(r->w, "embed_tokens.tq_words", &ee);
  if (!r->emb_w || ee->dtype != RED_I32 || (long)ee->shape[0] * 256 != HEAD_N || ee->shape[1] != H || ee->shape[2] % 8 || ee->shape[2] / 8 < 3 || ee->shape[2] / 8 > 6 ||
      r->rd->group != MODEL_EMBED_GROUP) {
    snprintf(r->err, sizeof r->err, "embed_tokens.tq_words: not a %d x %d trellis of 3-6 bits, scales per %d columns", HEAD_N, H, MODEL_EMBED_GROUP);
    ok = 0;
  } else {
    r->emb_k = (int)(ee->shape[2] / 8);
    T(r->emb_gs, RED_BF16, (long)HEAD_N * (H / MODEL_EMBED_GROUP), "embed_tokens.tq_gscale");
  }
  T(r->norm, RED_BF16, H, "norm.weight");
  ok &= !weights_tq(r->w, r->err, sizeof r->err, &r->thead, HEAD_N, H, "lm_head");
  for (int l = 0; l < MODEL_LAYERS; l++) {
    layer_w *L = &r->L[l];
    ok &= !weights_tq(r->w, r->err, sizeof r->err, &L->qkv, QKV_N, H, "layers.%d.self_attn.qkv_proj", l) &&
          !weights_tq(r->w, r->err, sizeof r->err, &L->o, H, QD, "layers.%d.self_attn.o_proj", l) &&
          !weights_tq(r->w, r->err, sizeof r->err, &L->gu, 2 * FF, H, "layers.%d.mlp.gate_up_proj", l) &&
          !weights_tq(r->w, r->err, sizeof r->err, &L->down, H, FF, "layers.%d.mlp.down_proj", l);
    T(L->in_ln, RED_BF16, H, "layers.%d.input_layernorm.weight", l);
    T(L->post_attn_ln, RED_BF16, H, "layers.%d.post_attention_layernorm.weight", l);
    T(L->pre_ff_ln, RED_BF16, H, "layers.%d.pre_feedforward_layernorm.weight", l);
    T(L->post_ff_ln, RED_BF16, H, "layers.%d.post_feedforward_layernorm.weight", l);
  }
  return ok ? 0 : -1;
}

// ---------------------------------------------------------------------------------------------------------------- ops
// a trellis projection of any row count (layers/tq.h's op_tq_lin): y bf16 [M][N]
static int tlin(run *r, const uint16_t *x, long ldx, const tqw *t, void *y, long ldy, int M) {
  CK(op_tq_lin(&r->tw, x, ldx, t->dsg, t->words, t->scale, y, ldy, M, t->N, t->K, t->k, MODEL_MAD0, MODEL_MAD1));
  return 0;
}
// the same of M > 16 rows whose input is x combined with z by op_rotq's prologue (gm 1 the attention gate, 5 SwiGLU), in place of a kernel before it
static int tlin_z(run *r, const uint16_t *x, long ldx, const uint16_t *z, long ldz, int zgrp, int gm, const tqw *t, void *y, long ldy, int M) {
  CK(op_tq_lin_z(&r->tw, x, ldx, z, ldz, zgrp, gm, t->dsg, t->words, t->scale, y, ldy, M, t->N, t->K, t->k, MODEL_MAD0, MODEL_MAD1));
  return 0;
}
// rows [n0, n0 + n) of a trellis matrix (n0 and n multiples of 256)
static tqw rows_of(const tqw *t, int n0, int n) { return (tqw){t->words + (size_t)n0 / 256 * t->K * 8 * t->k, t->scale + n0, n, t->K, t->k, t->dsg}; }
// y = [res +] norm(x) with the layer's norm weight w (mode: NORM_NONE, NORM_W: times w, NORM_CENTERED: times 1 + w), M rows of H
static int norm(run *r, const uint16_t *x, const uint16_t *w, int mode, float eps, const uint16_t *res, uint16_t *y, int M) {
  const NormArgs a = {x, w, res, y, H, H, M, H, mode, eps, NULL, NULL, 0, 0};
  CK(op_norm(&a));
  return 0;
}
// the same, then a second norm of y (weight w2, mode2, eps2) into y2: the layer's post norm and the next one in one pass
static int norm2(run *r, const uint16_t *x, const uint16_t *w, int mode, float eps, const uint16_t *res, uint16_t *y, const uint16_t *w2, int mode2, float eps2, uint16_t *y2, int M) {
  const NormArgs a = {x, w, res, y, H, H, M, H, mode, eps, w2, y2, mode2, eps2};
  CK(op_norm(&a));
  return 0;
}

// The paged cache of a layer: its page and the strides of AVArgs / APArgs
static int app_page(const app_s *A) { return A->ring ? SPG : GPG; }

// Attention of M tokens at pos0 (queries q8 [M][QD] fp8) on the cache of A into o [M][QD]: a verify-sized chunk through the split-KV kernel, a longer one through the
// prefill kernel. cu / su: the device sequence bounds ({0, M}, {pos0 + M}). A sliding layer reads through the window with the constant sink and no bias.
static int attend(const run *r, const app_s *A, const uint8_t *q8, uint16_t *o, int M, const int *cu, const int *su) {
  const int page = app_page(A), window = A->ring ? MODEL_WINDOW : 0;
  const uint16_t *sink = A->ring ? r->sinkc : NULL, *rel = A->ring ? r->zrel : NULL;
  const int nrel = A->ring ? 1 : 0;
  const long skb = (long)page * KD * 2, skn = KD * 2, skh = 2 * MODEL_HEAD_DIM;
  const float sm_scale = 0.08838834764831845f * MODEL_QK_SCALE;   // head_dim^-0.5, and the queries' qk_scale_factor
  const int gqa = MODEL_Q_HEADS / MODEL_KV_HEADS;
  if (M <= ATTN_VER_MAX) {
    const AVArgs v = {.q = q8, .sqt = QD, .sqh = MODEL_HEAD_DIM, .k = A->kv, .v = A->kv + MODEL_HEAD_DIM, .skb = skb, .skn = skn, .skh = skh, .svb = skb, .svn = skn, .svh = skh,
                      .o = o, .sot = QD, .soh = MODEL_HEAD_DIM, .cu = cu, .su = su, .bt = A->bt, .sbt = 0, .qs = r->one, .ks = r->one, .vs = r->one, .sm_scale = sm_scale,
                      .po = r->po, .pm = r->pm, .pl = r->pl, .nseg = A->ring ? SEG_WG_RING : SEG_WG_GLOBAL, .gqa = gqa, .page = page, .maxr = MAXR, .sink = sink, .ssk = 0, .window = window, .rel = rel,
                      .srm = 0, .srh = 0, .nrel = nrel, .maxseg = A->ring ? AV_NSEG(MODEL_WINDOW + ATTN_VER_MAX, RING_SEG) + 1 : GLOBAL_NSEG, .seg = A->ring ? RING_SEG : GLOBAL_SEG};
    return op_attn_verify(&v, MODEL_KV_HEADS, 1, (M * gqa + 15) / 16, MODEL_HEAD_DIM);
  }
  const APArgs ap = {.q = q8, .sqt = QD, .sqh = MODEL_HEAD_DIM, .k = A->kv, .v = A->kv + MODEL_HEAD_DIM, .skb = skb, .skn = skn, .skh = skh, .svb = skb, .svn = skn, .svh = skh,
                     .o = o, .sot = QD, .soh = MODEL_HEAD_DIM, .cu = cu, .su = su, .bt = A->bt, .sbt = 0, .qs = r->one, .ks = r->one, .vs = r->one, .sm_scale = sm_scale, .gqa = gqa,
                     .page = page, .ntm = (M + 127) / 128, .sink = sink, .ssk = 0, .window = window, .rel = rel, .srm = 0, .srh = 0, .nrel = nrel};
  return op_attn_prefill(&ap, MODEL_Q_HEADS, 1, 8, 2, MODEL_HEAD_DIM);
}

// A forward over the rows of one or more sessions: segment i is session s[i]'s cnt[i] rows from row t0[i], at its positions pos[i] .. Everything that does not look at the sequence
// (the projections, the norms, the MLP, the head) runs once on all the rows, so the weights are read once; the K / V caches and the attention run for each segment on its
// session's own caches, with the kernels of a verify chunk, so a row's logits are its session's own verify row's, bit for bit.
typedef struct {
  int n;
  isess *s[IBMAX];
  int t0[IBMAX], cnt[IBMAX];
  int pos[IBMAX];
} bat;

// ---------------------------------------------------------------------------------------------------------------- one layer
// Layer l on the M rows of the segments of B: x [M][H] bf16 in with its input norm in r->xn, out [M][H] bf16 with the next norm of it in r->xn (the next layer's input norm, or the
// final norm into r->hfin after the last layer).
static int layer(run *r, int l, int M, const bat *B, const uint16_t *x, uint16_t *out) {
  const layer_w *L = &r->L[l];
  const int full = model_full_layer(l);
  CK(tlin(r, r->xn, H, &L->qkv, r->qkv, QKV_N, M));
  // the queries (normed, rotated on the sliding layers, fp8), the gate rows, and the K / V rows into their positions in their session's cache
  for (int i = 0; i < B->n; i++) {
    const app_s *A = &B->s[i]->A[l];
    const int page = app_page(A), t0 = B->t0[i];
    const uint16_t *qg = r->qkv + (long)t0 * QKV_N;
    const QKArgs qk = {.q_gate = qg, .k = qg + 2 * QD, .v = qg + 2 * QD + KD, .q_out = r->q8 + (long)t0 * QD, .gate_out = r->gate + (long)t0 * QD, .q_w = r->ones, .k_w = r->ones,
                       .cs = r->rope, .pos = r->d_pos + t0, .slot = r->d_pos + t0, .bt = A->bt, .kc = A->kv, .vc = A->kv + MODEL_HEAD_DIM, .q_scale = r->one, .k_scale = r->one,
                       .v_scale = r->one, .q_gate_st = QKV_N, .k_st = QKV_N, .v_st = QKV_N, .q_out_st = QD, .gate_out_st = QD, .cache_st = 128, .pos_st = 1,
                       .block_st = (long)page * KD * 2, .page_st = KD * 2, .head_st = 2 * MODEL_HEAD_DIM, .block_size = page, .block_shift = page == GPG ? 10 : 6,
                       .nq = MODEL_Q_HEADS, .nkv = MODEL_KV_HEADS, .head_dim = MODEL_HEAD_DIM, .rotary_dim = full ? 0 : 128, .half = 64, .has_cache = 1, .eps = MODEL_EPS, .norm_beta = 0.0f};
    CK(op_qk_rope_cache(&qk, B->cnt[i]));
  }
  for (int i = 0; i < B->n; i++) {
    const long t0 = B->t0[i];
    CK(attend(r, &B->s[i]->A[l], r->q8 + t0 * QD, r->ao + t0 * QD, B->cnt[i], r->d_cu + 2 * i, r->d_su + i));
  }
  if (M > 16) {
    CK(tlin_z(r, r->ao, QD, r->gate, QD, QD, 1, &L->o, r->o, H, M));
  } else {
    const GateArgs g = {r->ao, r->gate, r->og, (long)M * QD};
    CK(op_gate(&g));
    CK(tlin(r, r->og, QD, &L->o, r->o, H, M));
  }
  CK(norm2(r, r->o, L->post_attn_ln, NORM_CENTERED, MODEL_POST_EPS, x, r->x2, L->pre_ff_ln, NORM_CENTERED, MODEL_EPS, r->xn, M));
  if (M <= 16) {
    CK(tlin(r, r->xn, H, &L->gu, r->gu, 2 * FF, M));
  } else {   // the prefill path dequantises the whole matrix into the int8 scratch: the gate rows and the up rows one after the other halve it
    const tqw gt = rows_of(&L->gu, 0, FF), ut = rows_of(&L->gu, FF, FF);
    CK(tlin(r, r->xn, H, &gt, r->gu, 2 * FF, M));
    CK(tlin(r, r->xn, H, &ut, r->gu + FF, 2 * FF, M));
  }
  if (M > 16) {
    CK(tlin_z(r, r->gu, 2L * FF, r->gu + FF, 2L * FF, FF, 5, &L->down, r->dn, H, M));
  } else {
    const SwiGluArgs sw = {r->gu, r->act, 2L * FF, M, FF};
    CK(op_swiglu(&sw));
    CK(tlin(r, r->act, FF, &L->down, r->dn, H, M));
  }
  if (l + 1 < MODEL_LAYERS) return norm2(r, r->dn, L->post_ff_ln, NORM_CENTERED, MODEL_POST_EPS, r->x2, out, r->L[l + 1].in_ln, NORM_CENTERED, MODEL_EPS, r->xn, M);
  return norm2(r, r->dn, L->post_ff_ln, NORM_CENTERED, MODEL_POST_EPS, r->x2, out, r->norm, NORM_W, MODEL_EPS, r->hfin, M);
}

// ---------------------------------------------------------------------------------------------------------------- the model
// M token ids' (device, int32) embedding rows from the trellis, then their weightless RMS norm, into out [M][H]
// the embedding's lookup and its weightless norm into out; with in_ln, layer 0's input norm of it into r->xn in the same pass
static int embed(run *r, const int *ids, uint16_t *out, int M, const uint16_t *in_ln) {
  CK(op_tq_embed_hc(ids, r->emb_w, r->emb_gs, r->hmat, r->embr, H, 1, MODEL_VOCAB, M, H, 8 * r->emb_k, r->emb_k, MODEL_L, MODEL_MAD0, MODEL_MAD1));
  if (!in_ln) return norm(r, r->embr, NULL, NORM_NONE, MODEL_EPS, NULL, out, M);
  return norm2(r, r->embr, NULL, NORM_NONE, MODEL_EPS, NULL, out, in_ln, NORM_CENTERED, MODEL_EPS, r->xn, M);
}
static int pages_ensure(run *r, isess *x, int upto);
// the launches of forward: nothing from the host but their shapes and buffers, so a one-session step of M rows can be recorded and replayed at any position
// Whether rows [pos0, pos0 + M) of the current session hold image tokens of the prefill in progress (decode and verify rows never do)
static int image_rows(const run *r, int pos0, int M) {
  for (int i = 0; i < CUR(r)->nimg; i++) {
    const run_image *m = &CUR(r)->img[i];
    if (r->vis_feat[i] && m->at < pos0 + M && m->at + m->gh * m->gw > pos0) return 1;
  }
  return 0;
}
// The embedding rows of the current session's tokens from pos0, with the tower's features in place of an image's pads, then layer 0's input norm
static int embed_images(run *r, int M, int pos0) {
  CK(embed(r, r->ids, r->xa, M, NULL));
  CK(dev_sync());   // the uploads go behind the norm that writes xa
  for (int i = 0; i < CUR(r)->nimg; i++) {
    const run_image *m = &CUR(r)->img[i];
    const int a = m->at > pos0 ? m->at : pos0, b = m->at + m->gh * m->gw < pos0 + M ? m->at + m->gh * m->gw : pos0 + M;
    if (a < b && r->vis_feat[i]) CK(dev_upload(r->xa + (size_t)(a - pos0) * H, r->vis_feat[i] + (size_t)(a - m->at) * H, (size_t)(b - a) * H * 2));
  }
  return norm(r, r->xa, r->L[0].in_ln, NORM_CENTERED, MODEL_EPS, NULL, r->xn, M);
}
static int forward_dev(run *r, int M, const bat *B) {
  if (B->n == 1 && image_rows(r, B->pos[0], M)) CK(embed_images(r, M, B->pos[0]));
  else CK(embed(r, r->ids, r->xa, M, r->L[0].in_ln));
  uint16_t *cur = r->xa, *bufs[2] = {r->xa, r->xb};
  int flip = 0;
  for (int l = 0; l < MODEL_LAYERS; l++) {
    uint16_t *out = bufs[flip ^= 1];
    CK(layer(r, l, M, B, cur, out));
    cur = out;
    if (r->tapon && model_tap(l) >= 0) CK(dev_copy(r->tapbuf + (long)model_tap(l) * CH * H, cur, (long)M * H * 2));   // the drafter's taps
  }
  return 0;   // the last layer's norm made hfin
}

// The M tokens r->ids through the model, as the segments of B (NULL: the current session's M tokens at pos0); the final norm's output in r->hfin [M][H]. A one-session step
// of up to ATTN_VER_MAX rows (a decode or verify step) replays the session's recording of its shape: a step is ~700 launches, and a replayed launch costs ~0.6 us less
// (R9700: 2.55 against 3.15 us a dependent launch, measured unprofiled). Prefill chunks and batched steps launch directly.
static int forward(run *r, int M, int pos0, const bat *B) {
  bat one = {.n = 1, .s = {CUR(r)}, .t0 = {0}, .cnt = {M}, .pos = {pos0}};
  if (!B) {
    B = &one;
    if (pages_ensure(r, &r->ss[CURI(r)], pos0 + M)) return -1;
  }
  const int async = B == &one && M <= ATTN_VER_MAX && !image_rows(r, pos0, M);   // a recorded step has no image rows
  int *tp = async ? r->vin->tpos : r->hpos;
  for (int i = 0; i < B->n; i++) {   // each row's position, and the attention's sequence bounds a segment: its rows, and its keys up to its last row
    for (int j = 0; j < B->cnt[i]; j++) tp[B->t0[i] + j] = B->pos[i] + j;
    r->vin->cu[2 * i] = 0;
    r->vin->cu[2 * i + 1] = B->cnt[i];
    r->vin->su[i] = B->pos[i] + B->cnt[i];
  }
  if (async) CK(dev_upload_async(r->d_pos, tp, (size_t)M * 4));
  else CK(dev_upload(r->d_pos, tp, (size_t)M * 4));
  CK(dev_upload_async(r->d_cu, r->vin->cu, sizeof r->vin->cu));
  CK(dev_upload_async(r->d_su, r->vin->su, sizeof r->vin->su));
  if (!async) return forward_dev(r, M, B);
  isess *x = CUR(r);
  const int t = r->tapon != 0;
  dev_graph **g = &x->g[M][t];
  if (!*g && x->gw[M][t]) {   // the first run loaded the kernels; the second records
    CK(dev_record_begin());
    const int rc = forward_dev(r, M, B);
    *g = dev_record_end();
    if (rc || !*g) { snprintf(r->err, sizeof r->err, "recording a step of %d rows: %s", M, dev_error()); return -1; }
  }
  if (*g) { CK(dev_replay(*g)); return 0; }
  x->gw[M][t] = 1;
  return forward_dev(r, M, B);
}

// the head of rows x [M][H] bf16 into y bf16 [M][HEAD_N]: the whole matrix for up to 16 rows, else in blocks of 8,192 vocabulary rows (the prefill path
// dequantises a block into op_tq_lin's int8 scratch each time)
static int head_lin(run *r, const uint16_t *x, long ldx, uint16_t *y, int M) {
  const tqw *t = &r->thead;
  if (M <= 16) return tlin(r, x, ldx, t, y, HEAD_N, M);
  for (int n0 = 0; n0 < HEAD_N; n0 += HEAD_BLOCK) {
    const int n = HEAD_N - n0 < HEAD_BLOCK ? HEAD_N - n0 : HEAD_BLOCK;
    const tqw c = rows_of(t, n0, n);
    CK(tlin(r, x, ldx, &c, y + n0, HEAD_N, M));
  }
  return 0;
}

// logits of rows [M][H] bf16 into lgb [M][MODEL_VOCAB] bf16: the head's bf16 logits, then the output multiplier and the softcap. The sampler, the scorer and the host's callers
// all read these.
static int head(run *r, const uint16_t *x, int M) {
  CK(head_lin(r, x, H, r->hb, M));
  const CapArgs c = {r->hb, r->lgb, HEAD_N, M, MODEL_VOCAB, MODEL_OUT_MULT, MODEL_SOFTCAP};
  CK(op_softcap(&c));
  return 0;
}

// the M rows of the last head as f32 on the host
static int logits_get(run *r, float *y, int M) {
  const size_t n = (size_t)M * MODEL_VOCAB;
  uint16_t *b = malloc(n * 2);
  if (!b) { snprintf(r->err, sizeof r->err, "out of memory"); return -1; }
  const int rc = dev_download(b, r->lgb, n * 2);
  for (size_t i = 0; !rc && i < n; i++) {
    const uint32_t u = (uint32_t)b[i] << 16;
    memcpy(&y[i], &u, 4);
  }
  free(b);
  if (rc) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  return 0;
}

// The tokens of M rows of x, picked on the device (the shared sampler, layers/rowpick.h) from their logits: row i with sampling sp[i] for the token after the input at pos[i].
static int pick_rows(run *r, const uint16_t *x, int M, const SampParams *sp, const int *pos, int32_t *out) {
  CK(head(r, x, M));
  struct vin *v = r->vin;
  memcpy(v->sp, sp, (size_t)M * sizeof *sp);
  memcpy(v->pos, pos, (size_t)M * 4);
  CK(dev_upload_async(r->psp, v->sp, (size_t)M * sizeof *sp));
  CK(dev_upload_async(r->ppos, v->pos, (size_t)M * 4));
  CK(op_sample_rows(r->lgb, MODEL_VOCAB, r->idt, MODEL_VOCAB, MODEL_VOCAB, r->pick_d, M, r->psp, r->ppos, 1));
  CK(dev_download_async(v->pick, r->pick_d, (size_t)M * 4));
  CK(dev_sync());
  memcpy(out, v->pick, (size_t)M * 4);
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------- the drafter
static void *alloc(run *r, size_t n, int *ok);

// The shared DFlash2 forward (layers/drafter.c). The target's taps of the last forward (the outputs of layers 1, 13, 25, 37 and 49: the config's target_layer_ids) of M tokens
// (tapbuf rows row0 ..) at pos0 .. go through fc into the drafter's rings; the first n are written.
static int draft_put(run *r, int M, int row0) {
  for (int k = 0; k < 5; k++) {
    const DPutArgs pu = {r->tapbuf + ((long)k * CH + row0) * H, r->daux, MODEL_DRAFT_AUX, k, M};
    CK(op_drf_put(&pu));
  }
  return 0;
}

static int draft_ctx(run *r, int M, int pos0, int row0, int n) {
  CK(draft_put(r, M, row0));
  r->vin->cmeta[0] = pos0, r->vin->cmeta[1] = n;
  CK(dev_upload_async(r->db.meta + 1, r->vin->cmeta, 8));
  DrfPlace p = {.pos0 = r->db.meta + 1, .nrows = r->db.meta + 2};
  memcpy(p.ring, CUR(r)->dring, sizeof p.ring);
  return drf_ingest(&r->dm, &r->db, r->daux, M, &p);
}

static int draft_embed(void *c, uint16_t *x, int rows) {
  run *r = c;
  CK(embed(r, r->dids, x, rows, NULL));
  return 0;
}

// the target's head on the mask rows, the logits as they are
static int draft_head(void *c, const uint16_t *hx, long ld, int R, DTkArgs *tk) {
  run *r = c;
  CK(head_lin(r, hx, ld, r->dY, R));
  *tk = (DTkArgs){.y = r->dY, .ldy = HEAD_N, .ids = r->idt, .V = MODEL_VOCAB, .nvocab = MODEL_VOCAB};
  return 0;
}

// The cost of a drafted step by its verify rows relative to a step of 2 rows (36.6 ms at 4k: R9700, 210 W, mean of prose and code, measured by forcing each width with
// scripts/perf.py rows, base and new builds alternating; 3 to 8 rows measured 41.0 / 40.7 / 42.2 / 42.7 / 43.8 / 43.5 ms, kept non-decreasing). The 2-row step takes the
// two-row GEMV (op_tq_lin), the WMMA kernel's cost is flat in the rows, so 3 rows cost 12 % more than 2. The row choice weighs only the ratios, which move far less with the power
// cap than the milliseconds.
static const float SPEC_MS[ATTN_VER_MAX + 1] = {0, 0.901f, 1.000f, 1.068f, 1.068f, 1.077f, 1.087f, 1.117f, 1.117f};

// One draft: the 7 tokens after `anchor` (at position t, not fed yet; positions < t have their keys and values in the rings) into out7.
static int draft_step(run *r, int32_t anchor, int t, int32_t *out7) {
  struct vin *v = r->vin;
  for (int i = 0; i < DRAFT_BLOCK; i++) v->dids[i] = i ? MODEL_DRAFT_MASK : anchor;
  const int lo = t > DRAFT_WINDOW ? t - DRAFT_WINDOW : 0;
  v->bmeta[0] = t, v->bmeta[3] = lo > CUR(r)->dr_lo ? lo : CUR(r)->dr_lo, v->anc = anchor;
  CK(dev_upload_async(r->dids, v->dids, sizeof v->dids));
  CK(dev_upload_async(r->db.meta, v->bmeta, 4));
  CK(dev_upload_async(r->db.meta + 3, v->bmeta + 3, 4));
  CK(dev_upload_async(r->db.anchor, &v->anc, 8));
  DrfPlace p = {.pos0 = r->db.meta, .lo = r->db.meta + 3, .nrows = r->db.meta + 4};
  memcpy(p.ring, CUR(r)->dring, sizeof p.ring);
  const DrfHooks h = {draft_embed, draft_head, r};
  CK(drf_block(&r->dm, &r->db, &p, 0, &h));
  CK(drf_drafts_get(&r->db, out7, CUR(r)->spec_p));
  CUR(r)->spec_conf = 1;
  return 0;
}

// The blocks of n sessions in one launch (drf_batch_step): the drafts after each one's anchor gnext at its position
static int draft_batch_op(void *m, const int *sid, int n, int nd) {
  run *r = m;
  DrfJob jobs[DBMAX];
  int ids[DRAFT_BLOCK * DBMAX];
  int32_t d[DBMAX][DRAFT_BLOCK - 1];
  float p[DBMAX][DRAFT_BLOCK - 1];
  if (n < 2 || n > DBMAX || nd < 1) { snprintf(r->err, sizeof r->err, "batched drafts of %d sessions, %d each (up to %d sessions)", n, nd, DBMAX); return -1; }
  for (int k = 0; k < n; k++) {
    const isess *x = &r->ss[sid[k]];
    const int lo = x->n > DRAFT_WINDOW ? x->n - DRAFT_WINDOW : 0;
    jobs[k] = (DrfJob){.pos = x->n, .lo = lo > x->dr_lo ? lo : x->dr_lo, .anchor = x->gnext, .ring = x->dring};
    for (int j = 0; j < DRAFT_BLOCK; j++) ids[DRAFT_BLOCK * k + j] = j ? MODEL_DRAFT_MASK : x->gnext;
  }
  CK(dev_upload(r->dids, ids, (size_t)DRAFT_BLOCK * n * 4));
  const DrfHooks h = {draft_embed, draft_head, r};
  CK(drf_batch_step(&r->dm, &r->db, &r->bdr, NULL, 0, NULL, 0, jobs, n, nd < DRAFT_BLOCK - 1 ? nd : 0, &h, d, p));
  for (int k = 0; k < n; k++) {
    isess *x = &r->ss[sid[k]];
    memcpy(x->spec_d, d[k], sizeof d[k]);
    memcpy(x->spec_p, p[k], sizeof p[k]);
    x->spec_conf = 1;
  }
  return 0;
}

static int draft_setup(run *r) {
  int ok = 1;
  if (drafter_bind(&r->dm, r->w, r->rd->mad[0], r->rd->mad[1], MODEL_EPS, r->err, sizeof r->err)) return -1;
  if (drf_alloc(&r->db, CH, DRAFT_BLOCK * DBMAX) || drf_batch_alloc(&r->bdr, IBMAX)) { snprintf(r->err, sizeof r->err, "drafter: %s", dev_error()); return -1; }
  r->tapbuf = alloc(r, (size_t)5 * CH * H * 2, &ok);
  r->daux = alloc(r, (size_t)CH * MODEL_DRAFT_AUX * 2, &ok);
  r->dY = alloc(r, (size_t)16 * HEAD_N * 2, &ok);   // the head's rows of a launch (at most 16)
  r->dids = alloc(r, DRAFT_BLOCK * DBMAX * 4, &ok);
  if (!ok) return -1;
  r->draft = 1;   // after the allocations: forward starts capturing taps
  r->draft_block = DRAFT_BLOCK;
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------- run.h
static void *alloc(run *r, size_t n, int *ok) {
  void *p = *ok ? dev_alloc(n) : NULL;
  if (*ok && !p) {
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    *ok = 0;
  }
  if (p) {   // the run's device buffers, for run_free
    if (r->nal == r->cal) {
      r->cal = r->cal ? 2 * r->cal : 256;
      r->al = realloc(r->al, (size_t)r->cal * sizeof *r->al);
    }
    r->al[r->nal++] = p;
  }
  return p;
}

static void vis_drop(run *r);
void run_free(run *r) {
  if (!r) return;
  vis_drop(r);
  for (int i = 0; i < r->nal; i++) dev_free(r->al[i]);
  free(r->al);
  dev_host_free(r->vin);
  dev_free(r->yall);
  run_base_free((run_base *)r);
  for (int i = 0; r->ss && i < r->nsess; i++)
    for (int j = 0; j < 2 * (ATTN_VER_MAX + 1); j++) dev_graph_free((&r->ss[i].g[0][0])[j]);
  free(r->ss);
  free(r->hpos);
  drf_free(&r->db);
  drf_batch_free(&r->bdr);
  free(r);
}

// The pages of positions below `upto` of session x: the pool gives them, taking them from the least recently picked idle session when it has none (that one's conversation goes to
// the host tier, or is dropped).
static int pages_ensure(run *r, isess *x, int upto) {
  const int need = (upto + GPG - 1) / GPG, from = x->pages.ndev;
  while (x->pages.ndev < need) {
    const int pg = kvpool_page(&r->pool, &x->pages);
    if (pg < 0) { snprintf(r->err, sizeof r->err, "KV pool exhausted (%d pages of %d tokens, the rest held by requests in progress)", r->pool.pages, GPG); return -1; }
    x->pages.dev[x->pages.ndev++] = pg;
  }
  if (need > from && dev_upload(x->btg + from, x->pages.dev + from, (size_t)(need - from) * 4)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  return 0;
}

// The buffers of one session: the K / V rings of the sliding layers and the page tables (the global layers' pages come from the pool), the token list.
static int sess_alloc(run *r, isess *x) {
  int ok = 1;
  const int npg = (r->max_ctx + SPG - 1) / SPG, ngp = (r->max_ctx + GPG - 1) / GPG;
  int *ts = malloc((size_t)npg * 4);
  for (int i = 0; i < npg; i++) ts[i] = i % RING_PAGES;
  x->btg = alloc(r, (size_t)ngp * 4, &ok);
  x->bts = alloc(r, (size_t)npg * 4, &ok);
  if (ok && dev_upload(x->bts, ts, (size_t)npg * 4)) {
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    ok = 0;
  }
  free(ts);
  // the rings of the sliding layers are one allocation: apart, each rounds up to the allocator's 2 MiB
  const size_t ring_bytes = (size_t)RING * KD * 2;
  int nring = MODEL_LAYERS - MODEL_GLOBALS;
  uint8_t *rings = alloc(r, nring * ring_bytes, &ok);
  if (ok && dev_memset(rings, 0, nring * ring_bytes)) {   // a masked key still multiplies its value by a zero probability: stale bytes must be finite
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    ok = 0;
  }
  for (int a = 0; a < MODEL_LAYERS; a++) {
    app_s *S = &x->A[a];
    S->ring = model_full_layer(a) ? 0 : RING;
    S->bt = S->ring ? x->bts : x->btg;
    S->kv = S->ring ? rings + (size_t)--nring * ring_bytes : r->gkv[a];
  }
  for (int i = 0; ok && r->draft && i < DRF_LAYERS; i++) {
    x->dring[i] = alloc(r, DRF_RING_BYTES, &ok);
    if (ok && dev_memset(x->dring[i], 0, DRF_RING_BYTES)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); ok = 0; }
  }
  if (run_sess_alloc((run_base *)r, (esess *)x, ngp, NSNAP)) ok = 0;
  x->sp = samp_params(0, 1, 0, 1);   // greedy until run_set_sampling
  return ok ? 0 : -1;
}

run *run_new_cfg(const red *rd, const weights *w, int score, const run_cfg *cfg, char *err, size_t errn) {
  run *r = calloc(1, sizeof *r);
  r->rd = rd;
  r->w = w;
  r->score = score;
  r->score_block = score ? SCORE_BLOCK : 0;
  r->chunk = r->chunk_max = CH;
  // the pool's default is the whole 1M context: 6,656 bytes a token, 7 GB; kv.gpu_tokens in redline.yml (or --kv-gpu-tokens) sets another
  static const run_geom geom = {.name = "Muse-Glimmer-1.5-30B", .page = GPG, .max_ctx = MODEL_MAX_CTX, .ctx_one = MODEL_MAX_CTX, .ctx_many = MODEL_MAX_CTX, .max_sessions = MODEL_MAX_CONCURRENT,
                                .ck_fixed = NSNAP};
  const run_cfg none = {0};
  if (run_base_size((run_base *)r, cfg ? cfg : &none, &geom, err, errn)) { free(r); return NULL; }
  const int pages = r->pool.pages;
  int ok = 1;
#define A_(p, n) ((p) = alloc(r, (size_t)(n), &ok))
  const long M = CH, MH = M * H;
  A_(r->ids, M * 4);
  A_(r->d_pos, M * 4);
  r->hpos = malloc((size_t)M * 4);
  A_(r->embr, MH * 2);
  {   // the H128 that tq_embed rotates back with
    float hm[128 * 128];
    for (int i = 0; i < 128; i++)
      for (int j = 0; j < 128; j++) hm[i * 128 + j] = (float)((__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) / sqrt(128.0));
    A_(r->hmat, sizeof hm);
    if (ok && dev_upload(r->hmat, hm, sizeof hm)) ok = 0;
  }
  uint16_t **b16[] = {&r->xa, &r->xb, &r->x2, &r->xn, &r->o, &r->dn, &r->hfin};
  for (size_t i = 0; i < sizeof b16 / sizeof *b16; i++) A_(*b16[i], MH * 2);
  A_(r->qkv, M * QKV_N * 2);
  A_(r->gate, M * QD * 2); A_(r->ao, M * QD * 2); A_(r->og, M * QD * 2);
  A_(r->gu, M * 2 * FF * 2); A_(r->act, M * FF * 2);
  A_(r->q8, M * QD);
  A_(r->one, 4);
  A_(r->po, (size_t)MODEL_KV_HEADS * GLOBAL_NSEG * MAXR * MODEL_HEAD_DIM * 2); A_(r->pm, (size_t)MODEL_KV_HEADS * GLOBAL_NSEG * MAXR * 4); A_(r->pl, (size_t)MODEL_KV_HEADS * GLOBAL_NSEG * MAXR * 4);   // a slot for each segment of a KV head's keys
  A_(r->d_cu, IBMAX * 8); A_(r->d_su, IBMAX * 4);
  A_(r->ylast, H * 2);
  A_(r->ones, MODEL_HEAD_DIM * 2); A_(r->sinkc, MODEL_Q_HEADS * 2); A_(r->zrel, 8);
  A_(r->rope, (size_t)r->max_ctx * 128 * 2);
  const int hrows = score ? SCORE_BLOCK : IBMAX > ATTN_VER_MAX ? IBMAX : ATTN_VER_MAX;   // a verify step's rows, or a batched step's
  A_(r->hb, (size_t)hrows * HEAD_N * 2);
  A_(r->lgb, (size_t)hrows * MODEL_VOCAB * 2); A_(r->psp, (size_t)hrows * sizeof(SampParams)); A_(r->ppos, hrows * 4); A_(r->pick_d, hrows * 4); A_(r->idt, (size_t)MODEL_VOCAB * 4);
  // op_tq_lin's workspace: the partials, the counters of the head's row blocks, and the prefill path's codes of the input and the dequantised weights of the largest matrix it
  // takes whole (the down projection, or half of the gate and up rows: 19,968 x 6,656)
  r->tw.part_n = 128L * HEAD_N;   // 16 rows of 8 slices of the head (the K-slices of its row blocks: layers/tq.c)
  A_(r->tw.part, r->tw.part_n * 4); A_(r->tw.cnt, HEAD_N / 256 * 4); A_(r->tw.xq, (size_t)CH * FF); A_(r->tw.sa, CH * 4); A_(r->tw.w8, (size_t)FF * H); r->tw.xq_n = (long)CH * FF; r->tw.sa_n = CH;
  if (ok && dev_memset(r->tw.cnt, 0, HEAD_N / 256 * 4)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); ok = 0; }
#undef A_
  {
    int *id = malloc((size_t)MODEL_VOCAB * 4);
    for (int i = 0; id && i < MODEL_VOCAB; i++) id[i] = i;
    if (!id || (ok && dev_upload(r->idt, id, (size_t)MODEL_VOCAB * 4))) ok = 0;
    free(id);
  }
  r->ss = calloc((size_t)r->nsess, sizeof *r->ss);
  r->sb = (char *)r->ss;
  r->live_resume = r->cut_landmarks = 1;
  r->verify_rows = ATTN_VER_MAX;
  r->row_ms = SPEC_MS;
  r->batch_cap = IBMAX;
  r->batch_rows = ATTN_VER_MAX;
  r->ssz = sizeof *r->ss;
  SETCUR(r, r->ss);
  if (!r->ss || run_base_pool((run_base *)r, TIER_TOKEN_BYTES)) ok = 0;
  for (int a = 0; a < MODEL_LAYERS; a++) {
    if (!model_full_layer(a)) continue;
    const size_t bytes = (size_t)pages * GPG * KD * 2;
    r->gkv[a] = alloc(r, bytes, &ok);
    if (ok && dev_memset(r->gkv[a], 0, bytes)) {   // a masked key still multiplies its value by a zero probability: stale bytes must be finite
      snprintf(r->err, sizeof r->err, "%s", dev_error());
      ok = 0;
    }
  }
  if (ok && !(r->vin = dev_host_alloc(sizeof *r->vin))) ok = 0;
  if (ok) {   // the constants: the scale 1, the QK norms' weight 1, the window's sink and bias, the RoPE table
    const float one = 1.0f;
    uint16_t ones[MODEL_HEAD_DIM], sink[MODEL_Q_HEADS], zero[4] = {0};
    for (int i = 0; i < MODEL_HEAD_DIM; i++) ones[i] = 0x3f80;
    for (int i = 0; i < MODEL_Q_HEADS; i++) sink[i] = 0xc61c;   // bf16 -9,984: exp(-9,984 - the row's maximum) is 0
    if (dev_upload(r->one, &one, 4) || dev_upload(r->ones, ones, sizeof ones) || dev_upload(r->sinkc, sink, sizeof sink) || dev_upload(r->zrel, zero, sizeof zero) ||
        op_rope_table(r->rope, r->max_ctx, 128, MODEL_ROPE_THETA)) {
      snprintf(r->err, sizeof r->err, "%s", dev_error());
      ok = 0;
    }
  }
  // the vision tower (vision.red), for the requests' images; not for a scoring run
  if (ok && !score && red_find(r->rd, "vision.pos_embed.weight")) {
    if (vision_bind(&r->vis, r->rd, r->w, r->err, sizeof r->err)) ok = 0;
    else r->vision = 1;
  }
  if (!ok || !r->ss || !r->hpos || bind(r) || (!(cfg && cfg->no_drafter) && red_find(r->rd, "drafter.norm.weight") && draft_setup(r))) {
    snprintf(err, errn, "%s", r->err);
    run_free(r);
    return NULL;
  }
  for (int i = 0; i < r->nsess; i++)
    if (sess_alloc(r, &r->ss[i])) {
      snprintf(err, errn, "session %d of %d: %s", i, r->nsess, r->err);
      run_free(r);
      return NULL;
    }
  return r;
}

run *run_new(const red *rd, const weights *w, int score, char *err, size_t errn) { return run_new_cfg(rd, w, score, NULL, err, errn); }

// tokens [0, n) on top of the live state at CUR(r)->pos, one chunk. ctx: keep the drafter's context (taps and keys / values) of these tokens: a prefill always does, a one-token step
// only in a drafted request.
static int chunk(run *r, const int32_t *tokens, int M, int ctx) {
  if (r->score && r->yall_n + M > r->yall_cap) {   // a scoring run keeps every position's final hidden state
    const int cap = r->yall_n + M;
    uint16_t *y = dev_alloc((size_t)cap * H * 2);
    if (!y) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
    if (r->yall_n) CK(dev_copy(y, r->yall, (size_t)r->yall_n * H * 2));
    dev_free(r->yall);
    r->yall = y;
    r->yall_cap = cap;
  }
  CK(dev_upload(r->ids, tokens, (size_t)M * 4));
  if (ctx && r->draft && CUR(r)->ctx_pos < CUR(r)->pos) CUR(r)->dr_lo = CUR(r)->ctx_pos = CUR(r)->pos;   // a gap: the drafter's context starts again here
  r->tapon = ctx && r->draft && CUR(r)->ctx_pos == CUR(r)->pos;
  const int rc = forward(r, M, CUR(r)->pos, NULL);
  r->tapon = 0;
  if (rc) return -1;
  if (ctx && r->draft && CUR(r)->ctx_pos == CUR(r)->pos) {
    CK(draft_ctx(r, M, CUR(r)->pos, 0, M));
    CUR(r)->ctx_pos = CUR(r)->pos + M;
  }
  CK(dev_copy(r->ylast, r->hfin + (long)(M - 1) * H, H * 2));
  if (r->score) CK(dev_copy(r->yall + (long)r->yall_n * H, r->hfin, (size_t)M * H * 2));
  r->yall_n += r->score ? M : 0;
  CUR(r)->pos += M;
  CUR(r)->n = CUR(r)->pos;
  return 0;
}

// The prefill's hooks (engine/prefill.c). A checkpoint is a position (the KV does not need a snapshot: later positions do not disturb it while the sliding ring has not
// wrapped over the window before it, so a checkpoint can resume only within SNAP_REACH positions of the live one); it has no payload.
static int forward_op(void *m, msess *s, const int32_t *tok, int n, int pos0, int next, unsigned flags) {
  (void)s, (void)pos0, (void)next, (void)flags;
  return chunk(m, tok, n, 1);
}
static int state_reset_op(void *m, msess *s) {
  run *r = m;
  (void)s;
  CUR(r)->pos = CUR(r)->n = r->yall_n = CUR(r)->ctx_pos = CUR(r)->dr_lo = CUR(r)->spec_on = CUR(r)->vm = 0;
  return 0;
}
static int state_save_op(void *m, msess *s, int slot) { (void)m, (void)s, (void)slot; return 0; }
static int state_load_op(void *m, msess *s, int slot) {
  (void)slot;
  CUR((run *)m)->pos = ((esess *)s)->n;
  return 0;
}
static int ckpt_ok_op(void *m, msess *s, int pos) {
  (void)m;
  return ((esess *)s)->n - pos <= SNAP_REACH;
}
static void vis_drop(run *r) {
  for (int i = 0; i < RUN_IMAGES; i++) {
    free(r->vis_feat[i]);
    r->vis_feat[i] = NULL;
  }
}

// The tower's output of one image of the next prefill, into host memory (the device holds one image's at a time, and nothing between requests)
static int vis_features(run *r, int i) {
  const run_image *m = &r->pimg[i];
  const size_t bytes = (size_t)m->gh * m->gw * H * 2;
  float *px = vis_patches(m->rgb, 2 * m->gh, 2 * m->gw);
  uint16_t *out = dev_alloc(bytes);
  int rc = !px || !out || !(r->vis_feat[i] = malloc(bytes));
  rc = rc || vision_forward(&r->vis, px, 2 * m->gh, 2 * m->gw, out, NULL) || dev_download(r->vis_feat[i], out, bytes);
  free(px);
  dev_free(out);
  if (rc) snprintf(r->err, sizeof r->err, "the vision tower on a %d x %d image: %s", m->gw * MODEL_IMAGE_FACTOR, m->gh * MODEL_IMAGE_FACTOR, dev_error());
  return rc ? -1 : 0;
}

static int prefill_begin_op(void *m, msess *s, const int32_t *tokens, int n, int p) {
  run *r = m;
  esess *x = (esess *)s;
  (void)tokens;
  for (int i = 0, end = 0; i < r->npimg; i++) {
    const run_image *v = &r->pimg[i];
    if (v->gh < 1 || v->gw < 1 || v->at < end || (long)v->at + (long)v->gh * v->gw >= n || (v->at + v->gh * v->gw > p && !v->rgb)) {
      snprintf(r->err, sizeof r->err, "image %d of the prompt does not fit its tokens", i);
      return -1;
    }
    end = v->at + v->gh * v->gw;
    // a picture too large for the free memory refuses its own request: the tower has freed what it took, and nothing else was touched yet
    if (end > p && vis_features(r, i)) { vis_drop(r); return dev_sync() ? -1 : 1; }
  }
  for (int k = 0; k < x->ck.n; k++)   // the checkpoints the ring has lost the window of can no longer be resumed
    if (x->ck.pos[k] >= 0 && CUR(r)->pos - x->ck.pos[k] > SNAP_REACH) x->ck.pos[k] = -1;
  // the rows a ring's length behind its newest (a draft block's included) are overwritten: a rewind must not bring them back into the drafter's context
  if (CUR(r)->dr_lo < CUR(r)->ctx_pos + DRF_BLOCK - DRF_RING) CUR(r)->dr_lo = CUR(r)->ctx_pos + DRF_BLOCK - DRF_RING;
  if (CUR(r)->ctx_pos > p) CUR(r)->ctx_pos = p;
  if (CUR(r)->dr_lo > CUR(r)->ctx_pos) CUR(r)->dr_lo = CUR(r)->ctx_pos;
  CUR(r)->spec_on = CUR(r)->vm = 0;
  return 0;
}
// A checkpoint at the prompt's end too: the next turn of the conversation starts there.
static int prefill_end_op(void *m, msess *s, int n, int p, int rc) {
  esess *x = (esess *)s;
  (void)p;
  vis_drop(m);
  if (rc) return 0;
  int k = -1;
  for (int i = 0; i < x->ck.n && k < 0; i++)
    if (x->ck.pos[i] == n) k = i;
  if (k < 0) k = ckpt_alloc(&x->ck, 0);
  if (k >= 0) ckpt_set(&x->ck, k, n);
  return 0;
}

// Every token fed to the model is recorded as it goes (the prefill driver, run_step), so the list is complete already.
static int logits_last_op(void *m, msess *s, float *logits) {
  run *r = m;
  (void)s;
  CK(head(r, r->ylast, 1));
  return logits_get(r, logits, 1);
}

static int step_op(void *m, msess *s, int32_t token, int pos, float *logits) {
  run *r = m;
  (void)s;
  if (pos != CUR(r)->pos) {
    snprintf(r->err, sizeof r->err, "step at position %d, but the state is at %d (this model cannot rewind)", pos, CUR(r)->pos);
    return -1;
  }
  if (CUR(r)->pos + 1 > r->max_ctx) {
    snprintf(r->err, sizeof r->err, "context of %d tokens exceeds the %d this run holds", CUR(r)->pos + 1, r->max_ctx);
    return -1;
  }
  CUR(r)->tok[CUR(r)->pos] = token;
  if (chunk(r, &token, 1, CUR(r)->spec_on)) return -1;
  if (logits) return logits_last_op(r, NULL, logits);
  return 0;
}

// A verify step: M <= ATTN_VER_MAX tokens at the live position through the model, the rows' logits (host f32 [M][MODEL_VOCAB]) from the head. The position does not advance: the
// K / V rows of the M positions are written, and verify_commit(n) keeps the first n tokens (the rows past them are overwritten later, and no query reads a key past its own position).
static int verify_op(void *m, msess *s, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax) {
  run *r = m;
  (void)s;
  if (M < 1 || M > ATTN_VER_MAX || pos0 != CUR(r)->pos || CUR(r)->pos + M > r->max_ctx) {
    snprintf(r->err, sizeof r->err, "verify of %d tokens at %d, the state is at %d (up to %d tokens, within the %d-token context)", M, pos0, CUR(r)->pos, ATTN_VER_MAX, r->max_ctx);
    return -1;
  }
  memcpy(r->vin->ids, tokens, (size_t)M * 4);
  CK(dev_upload_async(r->ids, r->vin->ids, (size_t)M * 4));   // the step before ended with a sync (a pick or a read-back)
  r->tapon = r->draft;
  const int rc = forward(r, M, CUR(r)->pos, NULL);
  r->tapon = 0;
  if (rc) return -1;
  memcpy(CUR(r)->vtok, tokens, (size_t)M * 4);
  CUR(r)->vm = M;
  if (logits) {
    CK(head(r, r->hfin, M));
    if (logits_get(r, logits, M)) return -1;
  }
  if (argmax) {   // each row's pick: the token the plain decoder would take there (greedy when the session is)
    SampParams sp[ATTN_VER_MAX];
    int pos[ATTN_VER_MAX];
    for (int i = 0; i < M; i++) sp[i] = CUR(r)->sp, pos[i] = pos0 + i;
    CK(pick_rows(r, r->hfin, M, sp, pos, argmax));
  }
  return 0;
}

static int verify_commit_op(void *m, msess *s, int n) {
  run *r = m;
  (void)s;
  if (n < 1 || n > CUR(r)->vm) {
    snprintf(r->err, sizeof r->err, "commit of %d tokens, the verify step fed %d", n, CUR(r)->vm);
    return -1;
  }
  memcpy(CUR(r)->tok + CUR(r)->pos, CUR(r)->vtok, (size_t)n * 4);
  CUR(r)->pos += n;
  CUR(r)->n = CUR(r)->pos;
  CUR(r)->vm = 0;
  return 0;
}

static int greedy_step_op(void *m, msess *s, int32_t *next) {
  run *r = m;
  (void)s;
  const int pos = CUR(r)->gpos;
  return step_op(r, NULL, CUR(r)->gnext, pos, NULL) || pick_rows(r, r->ylast, 1, &CUR(r)->sp, &pos, next) ? -1 : 0;
}

static int score_rows_op(void *m, msess *s, int from) {
  run *r = m;
  (void)s;
  const int rows = r->yall_n - 1 - from;
  if (!r->score || from < 0 || rows < 1) { snprintf(r->err, sizeof r->err, "run_score needs a scoring run and rows to score"); return -1; }
  return rows;
}

static int score_logits_op(void *m, msess *s, int from, int R, const uint16_t **logits, const int **ids, int *vocab) {
  run *r = m;
  (void)s;
  CK(head(r, r->yall + (long)from * H, R));
  *logits = r->lgb;
  *ids = NULL;
  *vocab = MODEL_VOCAB;
  return 0;
}

// ---- the host tier (engine/tier.c keeps the images; these are the bytes)
// An image is the conversation's caches at x->n positions fed: a header with the drafter's ctx_pos and dr_lo, then the blocks of every layer's cache in use (the global ones through the session's pages). With h the copies go to
// (up = 0) or from (up = 1) the arena at h, stream-ordered; without, only the size. Returns it, or (size_t)-1 on a failed copy.
static size_t image_xfer(const run *r, const isess *x, int pos, int ctx_pos, uint8_t *h, int up) {
  image_io io = {h, 2 * sizeof(int), up};
  for (int a = 0; a < MODEL_LAYERS; a++) {
    const app_s *A = &x->A[a];
    const int page = app_page(A), pages = (pos + page - 1) / page;
    if (!A->ring) {   // a global layer's pages in use
      if (image_pages(&io, A->kv, (size_t)GPG * KD * 2, &x->pages, pages)) return (size_t)-1;
    } else if (image_move(&io, A->kv, (size_t)(pages > RING_PAGES ? RING_PAGES : pages) * page * KD * 2)) {   // a ring's blocks in use: the first ones, all once it has wrapped
      return (size_t)-1;
    }
  }
  if (r->draft && image_rings(&io, x->dring, DRF_LAYERS, MODEL_DRAFT_KV_HEADS, ctx_pos)) return (size_t)-1;
  return io.off;
}

static size_t image_out_op(void *m, msess *s, uint8_t *h) {
  isess *x = (isess *)s;
  const int ctx = x->ctx_pos < x->n ? x->ctx_pos : x->n;
  if (h) memcpy(h, (const int[2]){ctx, x->dr_lo}, 2 * sizeof(int));
  return image_xfer(m, x, x->n, ctx, h, 0);
}

// The session (empty, its n the image's) takes its pages and the image's bytes.
static int image_in_op(void *m, msess *s, const uint8_t *h) {
  run *r = m;
  isess *x = (isess *)s;
  int at[2];   // ctx_pos, dr_lo
  memcpy(at, h, sizeof at);
  const int ctx = at[0];
  if (pages_ensure(r, x, x->n)) return -1;
  if (image_xfer(r, x, x->n, ctx, (uint8_t *)h, 1) == (size_t)-1) { snprintf(r->err, sizeof r->err, "KV restore: %s", dev_error()); return -1; }
  x->pos = x->n;
  x->ctx_pos = ctx;
  x->dr_lo = at[1] < ctx ? at[1] : ctx;
  return 0;
}

// What a session forgets when it is emptied.
static int rewind_op(void *m, msess *s, int pos) {
  isess *x = (isess *)s;
  (void)m, (void)pos;
  x->pos = x->ctx_pos = x->dr_lo = x->spec_on = x->vm = 0;
  return 0;
}

// One decode step for each of up to IBMAX sessions in one forward (see `bat`): the rows of each session (the greedy chain's next token) are one segment, the weights are read
// once, and a row's logits are its session's own verify row's. The picks are the device sampler's, each row with its session's sampling and the position of its token, as a
// verify step makes them, so a session gets the tokens its own run_greedy_step would give.
static int batch_forward_op(void *m, const int *sid, int ns, const int *cnt, int32_t (*rows)[SPEC_ROWS_MAX], int32_t (*pick)[SPEC_ROWS_MAX]) {
  run *r = m;
  bat B = {.n = ns};
  int32_t tok[SPEC_ROWS_MAX];
  SampParams sp[SPEC_ROWS_MAX];
  int pos[SPEC_ROWS_MAX], anyctx = 0, M = 0;
  for (int i = 0; i < ns; i++) {
    const int s = sid[i];
    if (run_session_use(r, s)) return -1;
    if (CUR(r)->gpos != CUR(r)->pos) {
      snprintf(r->err, sizeof r->err, "session %d: step at position %d, the state is at %d (a decode loop must begin at the end of the prefill)", s, CUR(r)->gpos, CUR(r)->pos);
      return -1;
    }
    if (M + cnt[i] > SPEC_ROWS_MAX || cnt[i] > ATTN_VER_MAX || CUR(r)->pos + cnt[i] > r->max_ctx) {
      snprintf(r->err, sizeof r->err, "session %d: %d rows at position %d (%d rows in the step so far)", s, cnt[i], CUR(r)->pos, M);
      return -1;
    }
    B.s[i] = &r->ss[s];
    B.pos[i] = CUR(r)->pos;
    B.t0[i] = M;
    B.cnt[i] = cnt[i];
    for (int j = 0; j < cnt[i]; j++, M++) {
      tok[M] = rows[i][j];
      sp[M] = CUR(r)->sp;
      pos[M] = B.pos[i] + j;
    }
    anyctx |= CUR(r)->spec_on && r->draft && CUR(r)->ctx_pos == CUR(r)->pos;
  }
  int held[IBMAX], pg_rc = 0;
  for (int i = 0; i < ns; i++) held[i] = B.s[i]->pages.held, B.s[i]->pages.held = 1;   // the pages of one session of the step are not taken for another
  for (int i = 0; i < ns && !pg_rc; i++) pg_rc = pages_ensure(r, B.s[i], B.pos[i] + B.cnt[i]);
  for (int i = 0; i < ns; i++) B.s[i]->pages.held = held[i];
  if (pg_rc) return -1;
  CK(dev_upload(r->ids, tok, (size_t)M * 4));
  r->tapon = anyctx;
  const int rc = forward(r, M, 0, &B);
  r->tapon = 0;
  if (rc) return -1;
  int32_t pk[SPEC_ROWS_MAX];
  CK(pick_rows(r, r->hfin, M, sp, pos, pk));
  for (int i = 0; i < ns; i++) {
    r->bt0[i] = B.t0[i];
    r->bcnt[i] = B.cnt[i];
    for (int j = 0; j < cnt[i]; j++) pick[i][j] = pk[B.t0[i] + j];
  }
  memcpy(r->btok, tok, (size_t)M * 4);
  return 0;
}

// The first acc[i] rows of session i are kept: its tokens are appended and its position moves on.
static int batch_commit_op(void *m, const int *sid, int ns, const int *acc) {
  run *r = m;
  DrfIngest in[IBMAX];
  int ni = 0, mr = 0;
  for (int i = 0; i < ns; i++) {
    if (run_session_use(r, sid[i])) return -1;
    const int t = CUR(r)->pos, t0 = r->bt0[i], n = acc[i];
    memcpy(CUR(r)->tok + t, r->btok + t0, (size_t)n * 4);
    CUR(r)->pos = CUR(r)->n = t + n;
    if (CUR(r)->spec_on && r->draft && CUR(r)->ctx_pos == t) {
      in[ni++] = (DrfIngest){.pos = t, .n = n, .row0 = t0, .ring = CUR(r)->dring};
      mr = t0 + r->bcnt[i] > mr ? t0 + r->bcnt[i] : mr;
      CUR(r)->ctx_pos = t + n;
    }
  }
  // the taps of every drafted session's rows, and their rows into the rings in one launch (the drafter's weights are read once)
  if (!ni) return 0;
  CK(draft_put(r, mr, 0));
  return drf_batch_step(&r->dm, &r->db, &r->bdr, r->daux, mr, in, ni, NULL, 0, 0, NULL, NULL, NULL);
}

// Drafted decode (engine/spec.c): the drafter's hooks. The drafts come from a block made at each step for its anchor; without the drafter, or near the end of the context, a step is
// a plain one.
static int spec_ok_op(void *m, msess *s) {
  run *r = m;
  (void)s;
  return r->draft && CUR(r)->ctx_pos == CUR(r)->pos && CUR(r)->pos >= 1 && CUR(r)->pos + ATTN_VER_MAX <= r->max_ctx;
}
static int draft_op(void *m, msess *s, int32_t anchor, int pos) {
  (void)s;
  return draft_step(m, anchor, pos, CUR((run *)m)->spec_d);
}
static int draft_ingest_op(void *m, msess *s, int pos, int n, int M, const int32_t *tok) {
  run *r = m;
  (void)s, (void)tok;
  CK(draft_ctx(r, M, pos, 0, n));
  CUR(r)->ctx_pos = CUR(r)->pos;
  return 0;
}

const model_ops model = {.step = step_op, .greedy_step = greedy_step_op, .verify = verify_op, .verify_commit = verify_commit_op, .score_rows = score_rows_op, .score_logits = score_logits_op,
                         .logits_last = logits_last_op, .forward = forward_op, .state_reset = state_reset_op, .state_save = state_save_op, .state_load = state_load_op, .ckpt_ok = ckpt_ok_op,
                         .prefill_begin = prefill_begin_op, .prefill_end = prefill_end_op, .image_out = image_out_op, .image_in = image_in_op, .rewind = rewind_op,
                         .batch_forward = batch_forward_op, .batch_commit = batch_commit_op, .spec_ok = spec_ok_op, .draft = draft_op, .draft_batch = draft_batch_op,
                         .draft_ingest = draft_ingest_op};
