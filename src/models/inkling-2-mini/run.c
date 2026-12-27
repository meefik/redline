// Inkling-2-Mini's forward pass (transformers' Inkling2LoopTextModel, modeling_inkling2_loop.py) on the kernels of
// src/models/inkling-2-mini/kernels, behind run.h. Per chunk of M tokens at positions pos0..: the normed embedding, layers 0..5, the loop
// layers 6..17 three times (the later passes start again from layer 5's output and gate their inputs with messages read
// from the previous pass), layers 18..23, the final attention residual and norm; the head and its softcap on demand.
// Each of the 48 layer applications keeps its own paged fp8 K / V cache in the shared layout of layers/attn.h (the global layers:
// pages of GPG positions on an identity table; the sliding layers: a ring of RING_PAGES pages of SPG on a wrapping table) and the
// states of its four short convolutions (the last three inputs). The shared attention kernels read it, with the window, the sink
// and the relative-position bias as their WS instance.
//
// What run.h offers beyond that is reduced to what the model has: the prefix cache resumes where the live state
// ends or at one of up to NSNAP snapshot positions (the end of the last prompt and the serve loop's landmarks in it: the state
// there is the KV, which later positions do not disturb while the sliding ring has not wrapped over the window before it, and
// the convolutions' last inputs, 3.8 MB, snapshotted then); the picks run_set_sampling asks for are made on the device (layers/rowpick.h) from the step's
// logits rounded to bf16, the draw being splitmix64(seed, the token's position). Prefill and decode share one code path (a step is a chunk of one token).
//
// Drafted decode (the .red's `drafter.*` tensors, the DFlash2 drafter of layers/drafter.c): every forward
// also leaves the target's hidden states at four taps (the inputs of layer applications 5, 23 and 41 and the output of the last)
// of its tokens, from which each draft layer's keys and values of those positions are made (draft_ctx). A step drafts 7 tokens
// from the anchor (the token chosen but not yet fed), verifies the anchor and the 7 in one
// forward (run_verify: a row's logits are those of a one-token step to the numerics contract, engine/test/contract.h),
// keeps the longest prefix the picks agree with and rolls the convolution states back to it (run_verify_commit). The output is
// the plain decoder's up to a near-tie.
#include "run.h"
#include "run_base.h"
#include "model_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev.h"
#include "kvpool.h"
#include "model.h"
#include "drafter_bind.h"
#include "ngram_draft.h"
#include "ops.h"
#include "rowpick.h"

#define H MODEL_HIDDEN
#define QD (MODEL_Q_HEADS * MODEL_HEAD_DIM)     // 3072
#define KD (MODEL_KV_HEADS * MODEL_HEAD_DIM)    // 1024
#define RD (MODEL_Q_HEADS * MODEL_D_REL)        // 384
#define HEAD_BLOCK 8192
#define HEAD_N 200192                           // the unembedding's rows: the vocabulary padded to a multiple of 256, the trellis' row block
#define CH PREFILL_CHUNK                          // the longest prefill chunk
#define EQX 2384                                // the experts' quantised input rows: H codes and H / 128 scales, padded to 16 bytes
#define EQD 1200                                // the same for the down projection's (MODEL_INTER)
#define GPG 1024                                // a global application's page (the shared attention reads the cache through a block table)
#define SPG 64                                  // a sliding application's page: its ring is RING_PAGES of them, the block table wraps
#define RING_PAGES 65                           // the ring holds the window, the longest chunk (it is written before it attends) and a page
#define RING (RING_PAGES * SPG)
#define SCORE_BLOCK 128
#define CONV_PER_APP (6 * KD + 6 * H)           // floats: three inputs of the K, V, post-attention and post-MLP convolutions
#define CONV_BYTES ((size_t)MODEL_APPS * CONV_PER_APP * 4)
#define NSNAP 6                                 // convolution snapshots: the landmarks of the last prompt (the serve loop's checkpoints) and its end
#define SNAP_REACH ((RING_PAGES - 1) * SPG - MODEL_WINDOW + 1 - ATTN_VER_MAX)   // a snapshot is resumable while no more tokens than this were fed after it: the sliding ring still holds the window before it
#define DRAFT_WINDOW 2048                       // the drafter's attention window (config sliding_window)
#define DRF_RING_BYTES ((size_t)MODEL_DRAFT_KV_HEADS * DRF_RING * 256)   // one layer's ring: K and V, fp8
#define GLOBAL_SEG 1024                          // keys a segment of the decode attention has (layers/attn.h): the global applications' long contexts, a few of them for the merge
#define RING_SEG 256                             // the sliding ones' window of 1,024 keys in several, for their workgroups
#define GLOBAL_NSEG AV_NSEG(MODEL_MAX_CTX, GLOBAL_SEG)   // the attention's partial slots for a KV head: the segments of the longest context
#define SAVE_ROWS (ATTN_VER_MAX + 3)            // a convolution's save: its old state and a verified chunk's inputs
#define SAVE_PER_APP ((long)SAVE_ROWS * (2 * KD + 2 * H))

typedef struct {
  const uint32_t *w;   // the experts' trellis words [E][R / 256][C][8 bits]
  const float *s;      // [E][R]
  int bits;            // 3 to 6
} expw;

typedef struct {
  int full;
  tqw wq, wk, wv, wo, gate;                // the attention's big projections in the trellis (6 bits)
  wt wr, sink;                             // the relative-position and sink projections in 8 bits
  const uint16_t *qscale, *rscale, *proj;
  const uint16_t *kconv, *vconv;           // sliding: [1024][4] taps; global: static_w [4][1024]
  wt kdyn, vdyn;                           // global: weight_proj [32][2304]
  const uint16_t *norm_q, *norm_k, *norm_v, *mlp_norm, *aconv, *mconv;
  wt router;
  const float *rbias;
  expw w13, w2;
  const float *aq, *mq;                    // the attention-input queries ([3][H] on global layers; none on layer 0), the MLP-input query
  wt gdown[4];                             // loop layers' message gates: query, key, value, MLP (the down projection in 8 bits)
  const uint16_t *gforget[4], *ggain[4];   // their forget and gain matrices: K = 64, as stored
} layer_w;

typedef struct {
  uint8_t *kv;                             // the paged fp8 cache [block][page][KV head][K | V]: global GPG-position pages in order, sliding RING_PAGES pages of SPG on a wrapping table
  const int *bt;                           // its block table (device): logical page -> block
  int ring;                                // sliding: the ring's rows; 0: global
  float *ck, *cv, *ca, *cm;                // the K, V, post-attention and post-MLP convolutions' last three inputs
  float *sk, *sv, *sa, *sm;                // a verified chunk's saves of them (op_conv_roll)
} app_s;

#define DBMAX 8   // blocks of one launch: the sessions of a batched step that draft (each needs 2 rows at least, of the step's 16)
#define IBMAX 16   // sessions in one batched step: the rows of the batch's linear layers and the head

// A conversation resident in the engine: its caches, convolution states, snapshots and token list, the drafter's caches and its decode loop. CUR(r) is the current
// one. The caches never move, so a batched step reads every session's from this list. Weights and scratch are shared.
typedef struct {
  esess;                                   // the engine's part: tokens, position (n: the token list's length), KV pages (held while a request uses it), sampling, the decode chain's input (engine/run_base.h)
  app_s A[MODEL_APPS];
  float *conv, *snap, *csave;
  int *btg, *bts;                          // the block tables, on the device: the pages above, and the wrap of the sliding ring
  uint8_t *dring[DRF_LAYERS];              // the drafter's K / V rings
  int pos, ctx_pos, vm;
  int dr_lo;   // the drafter's rings hold [dr_lo, ctx_pos): later than 0 after steps that kept no context
  int32_t vtok[ATTN_VER_MAX];
  dev_graph *g[ATTN_VER_MAX + 1][2][2];    // its forward of M <= ATTN_VER_MAX rows recorded, by M, vsave and tapon (forward); recorded at its second run
  uint8_t gw[ATTN_VER_MAX + 1][2][2];
} isess;

#define TIER_TOKEN_BYTES (16 * 1024)             // the host budget a token of `ram_tokens` stands for: the K and V (fp8) of the 8 global applications

struct run {
  run_base;                                // first, anonymous (-fms-extensions): the engine's part of a run (engine/run_base.h): err, max_ctx, chunk, the sessions, the KV pool
  const red *rd;
  const weights *w;
  layer_w L[MODEL_LAYERS];
  const uint16_t *embed_norm, *norm;
  const int32_t *emb_w;                    // the embedding in the trellis: words, bf16 scales per (row, 128 columns), its bits; hmat the H128 it rotates back with
  const uint16_t *emb_gs;
  int emb_k;
  float *hmat;
  uint16_t *embr;                          // the embedding rows before their norm [CH][H]
  tqw thead;                               // the unembedding in the trellis, its rows padded to HEAD_N
  tq_work tw;                              // op_tq_lin's workspace
  uint16_t *hb;                            // the head's bf16 logits [rows][HEAD_N] before the softcap
  const float *outq;
  float *msgq;                             // [12][4][H] the message queries of each loop layer (query, key, value, MLP)
  int vsave;                               // the forward in progress is a verify chunk: its convolutions save
  // the drafter (draft: loaded; the tensors are the .red's `drafter.*`)
  int draft;
  int tapon;                               // the forward in progress captures the taps
  DrfModel dm;
  DrfBuf db;
  uint16_t *tapbuf, *daux, *dY;            // the last forward's taps [4][CH][H]; the taps of rows concatenated [CH][MODEL_DRAFT_AUX]; the head's logits of the mask rows
  int *dids;                               // the block's ids (the anchor, then the mask token); a batched launch: DBMAX blocks
  DrfBatch bdr;                            // the device tables of a launch of the blocks of several sessions
  uint16_t *lgb;                           // the picked rows' logits, bf16 (the device sampler's input), [hrows][MODEL_VOCAB]
  SampParams *psp;                         // their sampling and positions on the device, and their picks [hrows]
  int *ppos, *pick_d;
  int *idt;                                // the identity map of the head's columns to token ids
  // scratch, CH rows
  int32_t *ids;
  uint8_t *q8;                             // the queries as fp8 [CH][QD]
  float *one, *po, *pm, *pl;               // the scale 1; the verify kernel's partial rows, row maxima and sums
  int *d_cu, *d_su;                        // the attention's sequence bounds a segment (a session's rows): {0, rows} and its keys (IBMAX)
  int *d_pos0;                             // a one-session forward's first position (the clips and the K / V store read it, so a recorded step replays at any position)
  struct vin {   // pinned: a step's small inputs and picks, copied async. A field is written again only after a sync that follows its copy: each pick ends with one, a
                 //   chunk's or batched step's synchronous id upload comes before its forward, and the drafter's read-back ends a block
    int pos0, cu[2 * IBMAX], su[IBMAX], ids[ATTN_VER_MAX], pos[SPEC_ROWS_MAX], pick[SPEC_ROWS_MAX], cmeta[2], dids[DRAFT_BLOCK], bmeta[4];
    SampParams sp[SPEC_ROWS_MAX];
    long long anc;
  } *vin;
  int bt0[IBMAX], bcnt[IBMAX];             // the last batched step: each session's first row and its rows
  int32_t btok[SPEC_ROWS_MAX], bpick[SPEC_ROWS_MAX];   // its rows' tokens and picks
  uint16_t *emb, *xa, *xb, *b6, *b12, *b18, *prex, *pb12, *pout, *xn, *q, *q2, *k, *k2, *k3, *v, *v2, *v3, *rs, *rs2, *sinkv,
      *ao, *gp, *og, *o, *pc, *mn, *y1, *y2, *mo, *mc, *cat, *dn, *dyn, *dynv, *hfin, *ylast, *rel;
  float *apart, *hq, *hg, *r, *h2, *h2g, *rl, *rw, *xacc, *msg, *gf, *gg, *hf;
  uint8_t *eqx, *eqd;   // the prefill's quantised expert inputs
  unsigned *xcnt;
  int *idx, *epos, *ge, *grow, *grows, *rtok;
  // logits and scoring
  int score;
  uint16_t *yall;                          // scoring run: the final hidden state of every prefilled position
  int yall_cap, yall_n;
  void **al;                               // every device buffer the run allocated (alloc), for run_free
  int nal, cal;
  isess *ss;                               // the sessions (run_base's sb / s point into them)
  uint8_t *gkv[MODEL_APPS];
};
#define SETCUR(r, x) ((r)->s = (esess *)(x))
#define CUR(r) ((isess *)(r)->s)   // the current session (run_base's esess *s)
#define CURI(r) ((int)(CUR(r) - (r)->ss))


// ---------------------------------------------------------------------------------------------------------------- weights
// dst = the tensor (dtype dt, numel elements, the name printf-style), else ok = 0
#define T(dst, dt, numel, ...) (ok &= ((dst) = weights_get(r->w, r->err, sizeof r->err, dt, 0, numel, __VA_ARGS__)) != NULL)
static int has(run *r, const char *name) { return red_find(r->rd, name) != NULL; }

static int bind(run *r) {
  int ok = 1;
  char n[128];
  const red_ent *ee;
  r->emb_w = weights_named(r->w, "embed.tq_words", &ee);
  if (!r->emb_w || ee->dtype != RED_I32 || (long)ee->shape[0] * 256 != HEAD_N || ee->shape[1] != H || ee->shape[2] % 8 || ee->shape[2] / 8 < 3 || ee->shape[2] / 8 > 6 ||
      r->rd->group != MODEL_EMBED_GROUP) {
    snprintf(r->err, sizeof r->err, "embed.tq_words: not a %d x %d trellis of 3-6 bits, scales per %d columns", HEAD_N, H, MODEL_EMBED_GROUP);
    ok = 0;
  } else {
    r->emb_k = (int)(ee->shape[2] / 8);
    T(r->emb_gs, RED_BF16, (long)HEAD_N * (H / MODEL_EMBED_GROUP), "embed.tq_gscale");
  }
  T(r->embed_norm, RED_BF16, H, "embed_norm.weight");
  T(r->norm, RED_BF16, H, "norm.weight");
  ok &= !weights_tq(r->w, r->err, sizeof r->err, &r->thead, HEAD_N, H, "unembed");
  T(r->outq, RED_F32, H, "attn_res.output_query");
  const float *qa, *qkv;
  T(qa, RED_F32, 24L * H, "middle_cycle_cross_pass_queries");
  T(qkv, RED_F32, 24L * H, "middle_cycle_cross_pass_kv_queries");
  for (int l = 0; l < MODEL_LAYERS; l++) {
    layer_w *L = &r->L[l];
    const int full = L->full = model_full_layer(l);
    ok &= !weights_tq(r->w, r->err, sizeof r->err, &L->wq, QD, H, "layers.%d.attn.wq_du", l) && !weights_tq(r->w, r->err, sizeof r->err, &L->wk, KD, H, "layers.%d.attn.wk_dv", l) &&
          !weights_tq(r->w, r->err, sizeof r->err, &L->wv, KD, H, "layers.%d.attn.wv_dv", l) && !weights_tq(r->w, r->err, sizeof r->err, &L->gate, QD, H, "layers.%d.attn.gate_attn", l) &&
          !weights_tq(r->w, r->err, sizeof r->err, &L->wo, H, QD, "layers.%d.attn.wo_ud", l);
    ok &= !weights_q8(r->w, r->err, sizeof r->err, &L->wr, RD, H, "layers.%d.attn.wr_du", l) && !weights_q8(r->w, r->err, sizeof r->err, &L->sink, MODEL_Q_HEADS, H, "layers.%d.attn.attn_sink_proj", l);
    T(L->qscale, RED_BF16, QD, "layers.%d.attn.q_l2_clip.scale", l);
    T(L->rscale, RED_BF16, RD, "layers.%d.attn.rel_l2_clip.scale", l);
    T(L->proj, RED_BF16, (long)MODEL_D_REL * 1024, "layers.%d.attn.rel_logits_proj.proj", l);
    if (full) {
      T(L->kconv, RED_BF16, 4L * KD, "layers.%d.attn.k_sconv.static_w", l);
      T(L->vconv, RED_BF16, 4L * KD, "layers.%d.attn.v_sconv.static_w", l);
      ok &= !weights_q8(r->w, r->err, sizeof r->err, &L->kdyn, 32, H, "layers.%d.attn.k_sconv.weight_proj", l) && !weights_q8(r->w, r->err, sizeof r->err, &L->vdyn, 32, H, "layers.%d.attn.v_sconv.weight_proj", l);
      T(L->norm_q, RED_BF16, H, "layers.%d.q_input_norm.weight", l);
      T(L->norm_k, RED_BF16, H, "layers.%d.k_input_norm.weight", l);
      T(L->norm_v, RED_BF16, H, "layers.%d.v_input_norm.weight", l);
    } else {
      T(L->kconv, RED_BF16, 4L * KD, "layers.%d.attn.k_sconv.weight", l);
      T(L->vconv, RED_BF16, 4L * KD, "layers.%d.attn.v_sconv.weight", l);
      T(L->norm_q, RED_BF16, H, "layers.%d.attn_norm.weight", l);
      L->norm_k = L->norm_v = L->norm_q;
    }
    T(L->mlp_norm, RED_BF16, H, "layers.%d.mlp_norm.weight", l);
    T(L->aconv, RED_BF16, 4L * H, "layers.%d.attn_sconv.weight", l);
    T(L->mconv, RED_BF16, 4L * H, "layers.%d.mlp_sconv.weight", l);
    ok &= !weights_q8(r->w, r->err, sizeof r->err, &L->router, MODEL_EXPERTS, H, "layers.%d.mlp.gate", l);
    T(L->rbias, RED_F32, MODEL_EXPERTS, "layers.%d.mlp.gate.bias", l);
    for (int j = 0; j < 2; j++) {
      expw *E = j ? &L->w2 : &L->w13;
      const char *wn = j ? "w2" : "w13";
      const long R = j ? H : 2 * MODEL_INTER, C = j ? MODEL_INTER : H;
      snprintf(n, sizeof n, "layers.%d.mlp.experts.%s.tq_words", l, wn);
      const red_ent *e = red_find(r->rd, n);
      E->bits = e ? (int)(e->nbytes * 8 / (MODEL_EXPERTS * R * C)) : 0;
      if (E->bits < 3 || E->bits > 6) {
        snprintf(r->err, sizeof r->err, "%s: not a 3- to 6-bit trellis tensor", n);
        ok = 0;
        continue;
      }
      T(E->w, RED_I32, MODEL_EXPERTS * R * C / 32 * E->bits, "layers.%d.mlp.experts.%s.tq_words", l, wn);
      T(E->s, RED_F32, MODEL_EXPERTS * R, "layers.%d.mlp.experts.%s.tq_scale", l, wn);
    }
    // the checkpoint's attn_queries.i belongs to layer i + 1 (transformers' Inkling2IndexOffsetWeightRename)
    if (l > 0) T(L->aq, RED_F32, (full ? 3L : 1L) * H, "attn_res.attn_queries.%d", l - 1);
    T(L->mq, RED_F32, H, "attn_res.mlp_queries.%d", l);
    if (l >= MODEL_LOOP_START && l < MODEL_LOOP_END) {
      static const char *const G[4] = {"attn", "k", "v", "mlp"};
      for (int g = 0; g < 4; g++) {
        ok &= !weights_q8(r->w, r->err, sizeof r->err, &L->gdown[g], MODEL_GATE_RANK, 2 * H, "layers.%d.controllers.%s.down_weight", l, G[g]);
        T(L->gforget[g], RED_BF16, (long)H * MODEL_GATE_RANK, "layers.%d.controllers.%s.forget_weight", l, G[g]);
        T(L->ggain[g], RED_BF16, (long)H * MODEL_GATE_RANK, "layers.%d.controllers.%s.gain_weight", l, G[g]);
      }
    }
  }
  if (!ok) return -1;
  // message queries of loop layer i (transformers' Inkling2LoopMergeMessageQueries): query and MLP are rows 2i and 2i + 1 of
  // the cross-pass queries, key and value rows 2i and 2i + 1 of the key-value ones
  for (int i = 0; i < MODEL_LOOP_END - MODEL_LOOP_START; i++) {
    const float *src[4] = {qa + 2 * i * H, qkv + 2 * i * H, qkv + (2 * i + 1) * H, qa + (2 * i + 1) * H};
    for (int g = 0; g < 4; g++) CK(dev_copy(r->msgq + ((long)i * 4 + g) * H, src[g], H * 4));
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------- ops
static int lin(run *r, const uint16_t *x, long ldx, const wt *w, void *y, int ybf16, long ldy, int M, int N, int K) {
  const LinArgs a = {x, w->w, y, ldx, K, ldy, M, N, K, ybf16, w->s};
  CK(op_lin(&a));
  return 0;
}
// projections of one input: one launch for a decode step, one each for a prefill chunk
typedef struct {
  wt w;
  void *y;
  int N;
  long ldy;
  int f32;   // the output is f32 (default: bf16)
} lin_g;
#define LB(w, y, n) {w, y, n, n, 0}   // a bf16 output of n columns, row stride n
static int lin_group(run *r, const uint16_t *x, long ldx, int K, int M, const lin_g *g, int n) {
  LinMultiArgs a = {x, ldx, M, K, n, {{0}}, 0};
  for (int i = 0; i < n; i++) a.g[i] = (LinGroup){g[i].w.w, g[i].y, K, g[i].ldy, g[i].N, 0, !g[i].f32, g[i].w.s};
  CK(op_lin_multi(&a));
  return 0;
}
// a trellis projection of any row count (layers/tq.h's op_tq_lin): y bf16 [M][N]
static int tlin(run *r, const uint16_t *x, long ldx, const tqw *t, void *y, long ldy, int M) {
  CK(op_tq_lin(&r->tw, x, ldx, t->dsg, t->words, t->scale, y, ldy, M, t->N, t->K, t->k, MODEL_MAD0, MODEL_MAD1));
  return 0;
}
static int norm(run *r, const void *x, int xf32, const uint16_t *w, void *y, int yf32, int M, int Hd, long ldy) {
  const NormArgs a = {x, w, y, NULL, Hd, ldy, M, Hd, xf32, yf32, MODEL_EPS, NULL};
  CK(op_norm(&a));
  return 0;
}
static int ew(run *r, int op, const void *a, int af32, const void *b, int bf32, void *y, int yf32, long n) {
  const EwArgs e = {.a = a, .b = b, .y = y, .n = n, .op = op, .af32 = af32, .bf32 = bf32, .yf32 = yf32};
  CK(op_ew(&e));
  return 0;
}
// block attention residual: ns states [M][H] (bf16; bit s of sf32: f32), nq queries -> y [nq][M][H] f32
static int res(run *r, const void *const *s, int ns, int sf32, const float *q, int nq, float *y, int M) {
  ResArgs a = {{0}, q, y, {0}, NULL, ns, sf32, nq, M, H, MODEL_EPS};
  for (int i = 0; i < ns; i++) a.s[i] = s[i];
  CK(op_res(&a));
  return 0;
}
// the same with each query's result RMS-normalised, times its weight nw[i], into yb [nq][M][H] bf16 (what norm would do after it)
static int res_norm(run *r, const void *const *s, int ns, int sf32, const float *q, int nq, const uint16_t *const *nw, uint16_t *yb, int M) {
  ResArgs a = {{0}, q, NULL, {0}, yb, ns, sf32, nq, M, H, MODEL_EPS};
  for (int i = 0; i < ns; i++) a.s[i] = s[i];
  for (int i = 0; i < nq; i++) a.nw[i] = nw[i];
  CK(op_res(&a));
  return 0;
}
static int conv(run *r, const uint16_t *x, const uint16_t *w, const uint16_t *dyn, float *state, float *save, uint16_t *y, int M, int C, int hd) {
  const ConvArgs a = {x, w, dyn, state, y, C, M, C, hd, r->vsave ? save : NULL};
  CK(op_conv(&a));
  return 0;
}

// Inkling2LoopMessageGate: (1 - tanh(forget)) h + tanh(gain) msg, the gates from a rank-64 projection of [norm(h), norm(msg)]
static int mgate(run *r, const layer_w *L, int g, const float *h, const float *msg, float *y, int M) {
  const NormArgs nc = {h, NULL, r->cat, NULL, H, H, 2 * M, H, 1, 0, MODEL_EPS, msg};   // [norm(h), norm(msg)] a row: one launch, rows 2m and 2m + 1
  CK(op_norm(&nc));
  CK(lin(r, r->cat, 2 * H, &L->gdown[g], r->dn, 1, MODEL_GATE_RANK, M, MODEL_GATE_RANK, 2 * H));
  const lin_g fg[2] = {{{L->gforget[g], NULL}, r->gf, H, H, 1}, {{L->ggain[g], NULL}, r->gg, H, H, 1}};
  CK(lin_group(r, r->dn, MODEL_GATE_RANK, MODEL_GATE_RANK, M, fg, 2));
  const GateArgs a = {r->gf, r->gg, h, msg, y, (long)M * H};
  CK(op_gate(&a));
  return 0;
}

// the routed experts (kernels/texp.hip): up to 16 tokens in one launch a projection, more sorted by expert
static int moe(run *r, const layer_w *L, const uint16_t *x, uint16_t *y, int M) {
  CK(lin(r, x, H, &L->router, r->rl, 0, MODEL_EXPERTS, M, MODEL_EXPERTS, H));
  const TopkArgs t = {r->rl, L->rbias, r->idx, r->rw, MODEL_ROUTE_SCALE, M};
  CK(op_moe_topk(&t));
  const int slots = M * MODEL_TOPK;
  if (M <= 16) {
    const XvArgs up = {x, r->idx, L->w13.w, L->w13.s, r->xacc, r->xcnt, r->y1, H, 2 * MODEL_INTER, H, 2 * MODEL_INTER, slots, 0, L->w13.bits};
    CK(op_xv(&up));
    const XvArgs dn = {r->y1, r->idx, L->w2.w, L->w2.s, r->xacc, r->xcnt, r->y2, 2 * MODEL_INTER, H, MODEL_INTER, H, slots, 1, L->w2.bits};
    CK(op_xv(&dn));
    const XCombArgs c = {r->y2, r->rw, NULL, y, M, H};
    return op_xcomb(&c);
  }
  const int groups = slots / 64 + MODEL_EXPERTS;
  const XSortArgs es = {r->idx, r->epos, r->ge, r->grow, r->grows, r->rtok, slots, groups};
  CK(op_xsort(&es));
  const XqArgs qx = {x, r->epos, r->eqx, H, EQX, H, slots, 0};
  CK(op_xq(&qx));
  const XgArgs up = {r->eqx, r->ge, r->grow, r->grows, r->rtok, L->w13.w, L->w13.s, r->y1, EQX, 2 * MODEL_INTER, H, 2 * MODEL_INTER, groups, L->w13.bits};
  CK(op_xg(&up));
  const XqArgs qd = {r->y1, r->epos, r->eqd, 2 * MODEL_INTER, EQD, MODEL_INTER, slots, 1};
  CK(op_xq(&qd));
  const XgArgs dn = {r->eqd, r->ge, r->grow, r->grows, NULL, L->w2.w, L->w2.s, r->y2, EQD, H, MODEL_INTER, H, groups, L->w2.bits};
  CK(op_xg(&dn));
  const XCombArgs c = {r->y2, r->rw, r->epos, y, M, H};
  return op_xcomb(&c);
}

// The paged cache of an application: its page and the strides of KVStoreArgs / APArgs
static int app_page(const app_s *A) { return A->ring ? SPG : GPG; }
#define KV_STRIDES(page) .skb = (long)(page) * KD * 2, .skn = KD * 2, .skh = 2 * MODEL_HEAD_DIM

// the keys and values of rows [pos0, pos0 + M) (src [M][KD], bf16) into the cache of A as fp8
static int kv_write(const run *r, const app_s *A, const uint16_t *k, const uint16_t *v, int pos0, const int *dpos, int M) {
  const KVStoreArgs a = {.k = k, .v = v, .kv = A->kv, .bt = A->bt, .ks = r->one, .vs = r->one, KV_STRIDES(app_page(A)), .M = M, .pos0 = pos0, .page = app_page(A),
                         .hk = MODEL_KV_HEADS, .d = MODEL_HEAD_DIM, .dpos = dpos};
  return op_kv_store(&a);
}

// Attention of M tokens at pos0 (queries q8 [M][QD] fp8, their sink logits and bias rows) on the cache of A into o [M][QD]: a verify-sized chunk through the split-KV kernel, a
// longer one through the prefill kernel. cu / su: the device sequence bounds ({0, M}, {pos0 + M}).
static int attend(const run *r, const app_s *A, const uint8_t *q8, const uint16_t *sink, const uint16_t *rel, uint16_t *o, int M, const int *cu, const int *su) {
  const int page = app_page(A), window = A->ring ? MODEL_WINDOW : 0;
  AVArgs v = {.q = q8, .sqt = QD, .sqh = MODEL_HEAD_DIM, .k = A->kv, .v = A->kv + MODEL_HEAD_DIM, KV_STRIDES(page), .svb = (long)page * KD * 2, .svn = KD * 2, .svh = 2 * MODEL_HEAD_DIM,
              .o = o, .sot = QD, .soh = MODEL_HEAD_DIM, .cu = cu, .su = su, .bt = A->bt, .sbt = 0, .qs = r->one, .ks = r->one, .vs = r->one,
              .sm_scale = 0.08838834764831845f, .po = r->po, .pm = r->pm, .pl = r->pl, .nseg = 8, .gqa = MODEL_Q_HEADS / MODEL_KV_HEADS, .page = page,
              .maxr = 32, .maxseg = A->ring ? AV_NSEG(MODEL_WINDOW + ATTN_VER_MAX, RING_SEG) + 1 : GLOBAL_NSEG, .seg = A->ring ? RING_SEG : GLOBAL_SEG, .sink = sink, .ssk = MODEL_Q_HEADS, .window = window, .rel = rel, .srm = MODEL_Q_HEADS * 1024, .srh = 1024, .nrel = 1024};
  if (M <= ATTN_VER_MAX) return op_attn_verify(&v, MODEL_KV_HEADS, 1, (M * v.gqa + 15) / 16, MODEL_HEAD_DIM);
  const APArgs ap = {.q = q8, .sqt = QD, .sqh = MODEL_HEAD_DIM, .k = v.k, .v = v.v, .skb = v.skb, .skn = v.skn, .skh = v.skh, .svb = v.svb, .svn = v.svn, .svh = v.svh, .o = o,
                     .sot = QD, .soh = MODEL_HEAD_DIM, .cu = cu, .su = su, .bt = A->bt, .sbt = 0, .qs = r->one, .ks = r->one, .vs = r->one, .sm_scale = v.sm_scale, .gqa = v.gqa,
                     .page = page, .ntm = (M + 127) / 128, .sink = sink, .ssk = MODEL_Q_HEADS, .window = window, .rel = rel, .srm = MODEL_Q_HEADS * 1024, .srh = 1024, .nrel = 1024};
  return op_attn_prefill(&ap, MODEL_Q_HEADS, 1, 8, 2, MODEL_HEAD_DIM);
}

// A forward over the rows of one or more sessions: segment i is session s[i]'s cnt[i] rows from row t0[i], at its positions pos[i] .. Everything that does not look at the sequence
// (the projections, the norms, the residuals, the MoE, the head) runs once on all the rows, so the weights are read once; the rest (the positions' scaling, the convolutions, the
// K / V caches, the attention) runs for each segment on its session's own caches, with the kernels of a verify chunk, so a row's logits are its session's own verify row's, bit for bit.
typedef struct {
  int n;
  isess *s[IBMAX];
  int t0[IBMAX], cnt[IBMAX];
  int pos[IBMAX];
  const int *dpos;   // one session: pos[0] on the device (r->d_pos0); NULL: the positions as arguments
} bat;

// the clip of `a` (rows = tokens * heads) with each segment at its own position
static int clip_rows(run *r, const ClipArgs *a, int M, const bat *B) {
  const int heads = a->rows / M;
  for (int i = 0; i < B->n; i++) {
    ClipArgs c = *a;
    c.x += (long)B->t0[i] * heads * a->D;
    c.y += (long)B->t0[i] * heads * a->D;
    c.rows = B->cnt[i] * heads;
    c.pos0 = B->pos[i];
    c.dpos = B->dpos;
    CK(op_clip(&c));
  }
  return 0;
}

// the convolution k of an application (0 keys, 1 values, 2 attention output, 3 MLP output): its state, and its save of a verify chunk's inputs
static float *cstate(const app_s *A, int k) { return k == 0 ? A->ck : k == 1 ? A->cv : k == 2 ? A->ca : A->cm; }
static float *csave_of(const app_s *A, int k) { return k == 0 ? A->sk : k == 1 ? A->sv : k == 2 ? A->sa : A->sm; }

// the convolution k of application a over the M rows x [M][C] into y: each segment one chain from its session's state
static int conv_rows(run *r, const bat *B, int a, int k, const uint16_t *x, const uint16_t *w, const uint16_t *dyn, uint16_t *y, int C, int hd) {
  for (int i = 0; i < B->n; i++) {
    const app_s *A = &B->s[i]->A[a];
    const long t0 = B->t0[i];
    CK(conv(r, x + t0 * C, w, dyn && hd ? dyn + t0 * (C / hd) * 4 : NULL, cstate(A, k), csave_of(A, k), y + t0 * C, B->cnt[i], C, hd));
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------- one layer
// Layer l as application a (its KV and convolution states) on the M rows of the segments of B: x [M][H] bf16 in, out [M][H] bf16. blk: the
// attention-residual blocks so far (bf16), msg: the four messages [4][M][H] in the later loop passes (else NULL).
static int layer(run *r, int l, int a, int M, const bat *B, const uint16_t *x, const void *const *blk, int nb, const float *msg, uint16_t *out) {
  const layer_w *L = &r->L[l];
  const int full = L->full, boundary = l % MODEL_BLOCK == 0, nq = full ? 3 : 1;
  const long MH = (long)M * H;
  // the inputs of the query, key and value projections: the attention residual and the RMSNorms (one kernel without messages)
  const int distinct = full || msg;
  const uint16_t *nw[3] = {L->norm_q, L->norm_k, L->norm_v};
  if (l > 0 && !msg) {
    const void *st[8];
    for (int i = 0; i < nb; i++) st[i] = blk[i];
    st[nb] = x;
    CK(res_norm(r, st, nb + 1, 0, L->aq, nq, nw, r->xn, M));
  } else {
    const void *src[3] = {x, x, x};
    int sf32 = 0;
    if (l > 0) {
      const void *st[8];
      for (int i = 0; i < nb; i++) st[i] = blk[i];
      st[nb] = x;
      CK(res(r, st, nb + 1, 0, L->aq, nq, r->hq, M));
      for (int i = 0; i < 3; i++) src[i] = r->hq + (full ? i : 0) * MH;
      sf32 = 1;
    }
    if (msg) {
      for (int i = 0; i < 3; i++) {
        CK(mgate(r, L, i, (const float *)src[i], msg + i * MH, r->hg + i * MH, M));
        src[i] = r->hg + i * MH;
      }
    }
    for (int i = 0; i < (distinct ? 3 : 1); i++) CK(norm(r, src[i], sf32, nw[i], r->xn + i * MH, 0, M, H, H));
  }
  const uint16_t *qn = r->xn, *kn = distinct ? r->xn + MH : r->xn, *vn = distinct ? r->xn + 2 * MH : r->xn;
  // The projections of the three inputs (one launch per input in a decode step; with one shared input, one launch): the queries,
  // the relative states, the sink logits and the output gate from qn; the keys (and on a global layer their convolution taps)
  // from kn; the values (and their taps) from vn.
  if (!distinct) {
    CK(tlin(r, qn, H, &L->wq, r->q, QD, M));
    CK(tlin(r, qn, H, &L->wk, r->k, KD, M));
    CK(tlin(r, qn, H, &L->wv, r->v, KD, M));
    CK(tlin(r, qn, H, &L->gate, r->gp, QD, M));
    const lin_g g[2] = {LB(L->wr, r->rs, RD), LB(L->sink, r->sinkv, MODEL_Q_HEADS)};
    CK(lin_group(r, qn, H, H, M, g, 2));
  } else {
    CK(tlin(r, qn, H, &L->wq, r->q, QD, M));
    CK(tlin(r, qn, H, &L->gate, r->gp, QD, M));
    const lin_g gq[2] = {LB(L->wr, r->rs, RD), LB(L->sink, r->sinkv, MODEL_Q_HEADS)};
    CK(lin_group(r, qn, H, H, M, gq, 2));
    CK(tlin(r, kn, H, &L->wk, r->k, KD, M));
    CK(tlin(r, vn, H, &L->wv, r->v, KD, M));
    if (full) {
      const lin_g gk[1] = {LB(L->kdyn, r->dyn, 32)}, gv[1] = {LB(L->vdyn, r->dynv, 32)};
      CK(lin_group(r, kn, H, H, M, gk, 1));
      CK(lin_group(r, vn, H, H, M, gv, 1));
    }
  }
  const ClipArgs cq = {r->q, L->qscale, r->q2, M * MODEL_Q_HEADS, MODEL_Q_HEADS, MODEL_HEAD_DIM, 0, full, MODEL_QK_CLIP, MODEL_LOG_ALPHA, MODEL_LOG_FLOOR, NULL};
  CK(clip_rows(r, &cq, M, B));
  // keys and values: short convolution (dynamic on the global layers), then the key clip / the value norm
  if (full) {
    CK(conv_rows(r, B, a, 0, r->k, L->kconv, r->dyn, r->k2, KD, MODEL_HEAD_DIM));
    CK(conv_rows(r, B, a, 1, r->v, L->vconv, r->dynv, r->v2, KD, MODEL_HEAD_DIM));
  } else {
    CK(conv_rows(r, B, a, 0, r->k, L->kconv, NULL, r->k2, KD, 0));
    CK(conv_rows(r, B, a, 1, r->v, L->vconv, NULL, r->v2, KD, 0));
  }
  const ClipArgs ck = {r->k2, NULL, r->k3, M * MODEL_KV_HEADS, MODEL_KV_HEADS, MODEL_HEAD_DIM, 0, 0, MODEL_QK_CLIP, 0, 1, NULL};
  CK(op_clip(&ck));
  CK(norm(r, r->v2, 0, NULL, r->v3, 0, M * MODEL_KV_HEADS, MODEL_HEAD_DIM, MODEL_HEAD_DIM));
  // the K / V rows go to their positions in their session's caches
  for (int i = 0; i < B->n; i++)
    CK(kv_write(r, &B->s[i]->A[a], r->k3 + (long)B->t0[i] * KD, r->v3 + (long)B->t0[i] * KD, B->pos[i], B->dpos, B->cnt[i]));
  const KVStoreArgs qq = {.q = r->q2, .q8 = r->q8, .qs = r->one, .M = M, .page = 1, .hq = MODEL_Q_HEADS, .d = MODEL_HEAD_DIM};
  CK(op_kv_store(&qq));
  // relative position bias, sinks, attention, the gated output projection
  const ClipArgs cr = {r->rs, L->rscale, r->rs2, M * MODEL_Q_HEADS, MODEL_Q_HEADS, MODEL_D_REL, 0, full, MODEL_REL_CLIP, MODEL_LOG_ALPHA, MODEL_LOG_FLOOR, NULL};
  CK(clip_rows(r, &cr, M, B));
  const RelArgs ra = {r->rs2, L->proj, r->rel, M};
  CK(op_rel(&ra));
  for (int i = 0; i < B->n; i++) {
    const long t0 = B->t0[i];
    CK(attend(r, &B->s[i]->A[a], r->q8 + t0 * QD, r->sinkv + t0 * MODEL_Q_HEADS, r->rel + t0 * MODEL_Q_HEADS * 1024, r->ao + t0 * QD, B->cnt[i], r->d_cu + 2 * i, r->d_su + i));
  }
  CK(ew(r, EW_SIGMOID_GATE, r->ao, 0, r->gp, 0, r->og, 0, (long)M * QD));
  CK(tlin(r, r->og, QD, &L->wo, r->o, H, M));
  CK(conv_rows(r, B, a, 2, r->o, L->aconv, NULL, r->pc, H, 0));
  // the residual: a block boundary keeps the layer's input as a block instead of adding it
  const void *st[8];
  int ns = 0;
  for (int i = 0; i < nb; i++) st[ns++] = blk[i];
  if (boundary) st[ns++] = x;
  const void *resid = r->pc;
  int rf32 = 0;
  if (!boundary) {
    CK(ew(r, EW_ADD, x, 0, r->pc, 0, r->r, 1, MH));
    resid = r->r;
    rf32 = 1;
  }
  st[ns] = resid;
  if (msg) {
    CK(res(r, st, ns + 1, rf32 << ns, L->mq, 1, r->h2, M));
    CK(mgate(r, L, 3, r->h2, msg + 3 * MH, r->h2g, M));
    CK(norm(r, r->h2g, 1, L->mlp_norm, r->mn, 0, M, H, H));
  } else {
    CK(res_norm(r, st, ns + 1, rf32 << ns, L->mq, 1, &L->mlp_norm, r->mn, M));
  }
  CK(moe(r, L, r->mn, r->mo, M));
  CK(conv_rows(r, B, a, 3, r->mo, L->mconv, NULL, r->mc, H, 0));
  CK(ew(r, EW_ADD, resid, rf32, r->mc, 0, out, 0, MH));
  return 0;
}

// ---------------------------------------------------------------------------------------------------------------- the model
// The M tokens r->ids through the model, as the segments of B (NULL: the current session's M tokens at pos0); the final norm's output in r->hfin [M][H].
// M token ids' (device, int32) embedding rows from the trellis, then their RMS norm, into out [M][H]
static int embed(run *r, const int *ids, uint16_t *out, int M) {
  CK(op_tq_embed_hc(ids, r->emb_w, r->emb_gs, r->hmat, r->embr, H, 1, MODEL_VOCAB, M, H, 8 * r->emb_k, r->emb_k, MODEL_L, MODEL_MAD0, MODEL_MAD1));
  const NormArgs e = {r->embr, r->embed_norm, out, NULL, H, H, M, H, 0, 0, MODEL_EPS, NULL};
  CK(op_norm(&e));
  return 0;
}
static int pages_ensure(run *r, isess *x, int upto);
// the launches of forward: nothing from the host but their shapes and buffers, so a one-session step of M rows can be recorded and replayed at any position
static int forward_dev(run *r, int M, const bat *B) {
  const long MH = (long)M * H;
  CK(embed(r, r->ids, r->emb, M));
  const void *blk[4];
  int nb = 0;
  uint16_t *cur = r->emb, *bufs[2] = {r->xa, r->xb};
  int flip = 0;
#define STEP(l, a, msgp)                                                                                         \
  do {                                                                                                           \
    uint16_t *out_ = bufs[flip ^= 1];                                                                            \
    CK(layer(r, l, a, M, B, cur, blk, nb, msgp, out_));                                                    \
    if ((l) % MODEL_BLOCK == 0) { /* the block is the layer's input; ping-pong buffers are reused, so copy it */ \
      uint16_t *keep = (l) == 0 ? r->emb : (l) == 6 ? r->b6 : (l) == 12 ? r->b12 : r->b18;                       \
      if (keep != cur) CK(dev_copy(keep, cur, MH * 2));                                                          \
      blk[nb++] = keep;                                                                                          \
    }                                                                                                            \
    cur = out_;                                                                                                  \
  } while (0)
#define TAP(k) do { if (r->tapon) CK(dev_copy(r->tapbuf + (long)(k) * CH * H, cur, MH * 2)); } while (0)   // the drafter's taps: inputs of applications 5, 23, 41
  for (int l = 0; l < MODEL_LOOP_START; l++) {
    if (l == 5) TAP(0);
    STEP(l, l, NULL);
  }
  CK(dev_copy(r->prex, cur, MH * 2));
  for (int l = MODEL_LOOP_START; l < MODEL_LOOP_END; l++) STEP(l, l, NULL);
  const int nloop = MODEL_LOOP_END - MODEL_LOOP_START;
  for (int p = 1; p < MODEL_PASSES; p++) {
    // the previous pass's last block and output are what the messages read; this pass starts again from layer 5's output
    CK(dev_copy(r->pb12, r->b12, MH * 2));
    CK(dev_copy(r->pout, cur, MH * 2));
    CK(dev_copy(r->xa, r->prex, MH * 2));
    cur = r->xa;
    flip = 0;
    nb = 1;
    for (int i = 0; i < nloop; i++) {
      const void *prev[2] = {r->pb12, r->pout};
      CK(res(r, prev, 2, 0, r->msgq + (long)i * 4 * H, 4, r->msg, M));
      if ((p == 1 && i == 5) || (p == 2 && i == 11)) TAP(p);
      STEP(MODEL_LOOP_START + i, MODEL_LAYERS + (p - 1) * nloop + i, r->msg);
    }
  }
  for (int l = MODEL_LOOP_END; l < MODEL_LAYERS; l++) STEP(l, l, NULL);
  TAP(3);   // the last application's output
#undef TAP
#undef STEP
  const void *st[5];
  for (int i = 0; i < nb; i++) st[i] = blk[i];
  st[nb] = cur;
  CK(res(r, st, nb + 1, 0, r->outq, 1, r->hf, M));
  CK(norm(r, r->hf, 1, r->norm, r->hfin, 0, M, H, H));
  return 0;
}

// A one-session step of up to ATTN_VER_MAX rows (a decode or verify step) replays the session's recording of its shape: a step is ~2,000 launches, and a replayed
// launch costs ~0.6 us less (R9700: 2.55 against 3.15 us a dependent launch, measured unprofiled). Prefill chunks and batched steps launch directly.
static int forward(run *r, int M, int pos0, const bat *B) {
  bat one = {.n = 1, .s = {CUR(r)}, .t0 = {0}, .cnt = {M}, .pos = {pos0}, .dpos = r->d_pos0};
  if (!B) {
    B = &one;
    if (pages_ensure(r, &r->ss[CURI(r)], pos0 + M)) return -1;
    r->vin->pos0 = pos0;
    CK(dev_upload_async(r->d_pos0, &r->vin->pos0, 4));
  }
  for (int i = 0; i < B->n; i++) {   // the attention's sequence bounds a segment: its rows, and its keys up to its last row
    r->vin->cu[2 * i] = 0;
    r->vin->cu[2 * i + 1] = B->cnt[i];
    r->vin->su[i] = B->pos[i] + B->cnt[i];
  }
  CK(dev_upload_async(r->d_cu, r->vin->cu, sizeof r->vin->cu));
  CK(dev_upload_async(r->d_su, r->vin->su, sizeof r->vin->su));
  if (B != &one || M > ATTN_VER_MAX) return forward_dev(r, M, B);
  isess *x = CUR(r);
  const int v = r->vsave != 0, t = r->tapon != 0;
  dev_graph **g = &x->g[M][v][t];
  if (!*g && x->gw[M][v][t]) {   // the first run loaded the kernels; the second records
    CK(dev_record_begin());
    const int rc = forward_dev(r, M, B);
    *g = dev_record_end();
    if (rc || !*g) { snprintf(r->err, sizeof r->err, "recording a step of %d rows: %s", M, dev_error()); return -1; }
  }
  if (*g) { CK(dev_replay(*g)); return 0; }
  x->gw[M][v][t] = 1;
  return forward_dev(r, M, B);
}

// the unembedding of rows x [M][H] bf16 into y bf16 [M][HEAD_N]: the whole matrix for up to 16 rows, else in blocks of 8,192 vocabulary rows (the prefill path
// dequantises a block into op_tq_lin's int8 scratch each time)
static int head_lin(run *r, const uint16_t *x, long ldx, uint16_t *y, int M) {
  const tqw *t = &r->thead;
  if (M <= 16) return tlin(r, x, ldx, t, y, HEAD_N, M);
  for (int n0 = 0; n0 < HEAD_N; n0 += HEAD_BLOCK) {
    const int n = HEAD_N - n0 < HEAD_BLOCK ? HEAD_N - n0 : HEAD_BLOCK;
    const tqw c = {t->words + (size_t)n0 / 256 * H * 8 * t->k, t->scale + n0, n, H, t->k, t->dsg};
    CK(tlin(r, x, ldx, &c, y + n0, HEAD_N, M));
  }
  return 0;
}

// logits of rows [M][H] bf16 into lgb [M][MODEL_VOCAB] bf16: the head's bf16 logits, then the softcap. The sampler, the scorer and the host's callers all read these, as in the
// other models.
static int head(run *r, const uint16_t *x, int M) {
  CK(head_lin(r, x, H, r->hb, M));
  EwArgs e = {r->hb, NULL, r->lgb, (long)M * MODEL_VOCAB, EW_SOFTCAP30, 0, 0, 0, MODEL_VOCAB, HEAD_N, MODEL_VOCAB};
  CK(op_ew(&e));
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

// The shared DFlash2 forward (layers/drafter.c). The target's taps of the last forward (inputs of applications 5, 23 and 41 and the output of the last: the config's
// target_layer_ids 5, 23, 41, 48) of M tokens (tapbuf rows row0 ..) at pos0 .. go through fc into the drafter's rings; the first n are written.
static int draft_put(run *r, int M, int row0) {
  for (int k = 0; k < 4; k++) {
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
  CK(embed(r, r->dids, x, rows));
  return 0;
}

// the target's unembedding on the mask rows, the logits as they are (the selector's softcap acts after its correction, which does not change the pick)
static int draft_head(void *c, const uint16_t *hx, long ld, int R, DTkArgs *tk) {
  run *r = c;
  CK(head_lin(r, hx, ld, r->dY, R));
  *tk = (DTkArgs){.y = r->dY, .ldy = HEAD_N, .ids = r->idt, .V = MODEL_VOCAB, .nvocab = MODEL_VOCAB};
  return 0;
}

// The cost of a drafted step by its verify rows relative to a step of 2 rows (25.7 ms; 22.8 at 1 row, 27.8 at 3, 36.4 at 8: R9700, 16k context, 300 W, mean of prose and code, measured by
// forcing each width with scripts/perf.py rows). The row choice weighs only the ratios, which move far less with the power cap than the milliseconds.
static const float SPEC_MS[ATTN_VER_MAX + 1] = {0, 0.887f, 1.000f, 1.082f, 1.156f, 1.222f, 1.284f, 1.350f, 1.416f};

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
  r->tapbuf = alloc(r, (size_t)4 * CH * H * 2, &ok);
  r->daux = alloc(r, (size_t)CH * MODEL_DRAFT_AUX * 2, &ok);
  r->dY = alloc(r, (size_t)16 * HEAD_N * 2, &ok);   // the head's rows of a launch (at most 16)
  r->dids = alloc(r, DRAFT_BLOCK * DBMAX * 4, &ok);
  if (!ok) return -1;
  r->draft = 1;   // after the allocations: forward starts capturing taps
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

void run_free(run *r) {
  if (!r) return;
  for (int i = 0; i < r->nal; i++) dev_free(r->al[i]);
  free(r->al);
  dev_host_free(r->vin);
  dev_free(r->yall);
  run_base_free((run_base *)r);
  for (int i = 0; r->ss && i < r->nsess; i++)
    for (int j = 0; j < (int)(sizeof r->ss[i].g / sizeof(dev_graph *)); j++) dev_graph_free((&r->ss[i].g[0][0][0])[j]);
  free(r->ss);
  drf_free(&r->db);
  drf_batch_free(&r->bdr);
  free(r);
}


// application a (a layer application: the loop layers run three times) is a global one
static int app_global(int a) { return model_full_layer(a < MODEL_LAYERS ? a : MODEL_LOOP_START + (a - MODEL_LAYERS) % (MODEL_LOOP_END - MODEL_LOOP_START)); }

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

// The buffers of one session: the K / V rings of the sliding applications and the page tables (the global applications' pages come from the pool), the convolution states, their snapshots and saves, the drafter's caches and last taps, the token list.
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
  // the rings of the sliding applications are one allocation: apart, each rounds up to the allocator's 2 MiB (10 MiB for 8.5), 80 MB a session
  const size_t ring_bytes = (size_t)RING * KD * 2;
  int nring = 0;
  for (int a = 0; a < MODEL_APPS; a++) nring += !app_global(a);
  uint8_t *rings = alloc(r, nring * ring_bytes, &ok);
  if (ok && dev_memset(rings, 0, nring * ring_bytes)) {   // a masked key still multiplies its value by a zero probability: stale bytes must be finite
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    ok = 0;
  }
  for (int a = 0; a < MODEL_APPS; a++) {
    app_s *S = &x->A[a];
    S->ring = app_global(a) ? 0 : RING;
    S->bt = S->ring ? x->bts : x->btg;
    S->kv = S->ring ? rings + (size_t)--nring * ring_bytes : r->gkv[a];
  }
  x->conv = alloc(r, CONV_BYTES, &ok);
  x->snap = alloc(r, (size_t)NSNAP * CONV_BYTES, &ok);
  x->csave = alloc(r, (size_t)MODEL_APPS * SAVE_PER_APP * 4, &ok);
  for (int a = 0; ok && a < MODEL_APPS; a++) {
    float *sv = x->csave + (long)a * SAVE_PER_APP;
    x->A[a].sk = sv;
    x->A[a].sv = sv + (long)SAVE_ROWS * KD;
    x->A[a].sa = sv + 2L * SAVE_ROWS * KD;
    x->A[a].sm = sv + 2L * SAVE_ROWS * KD + (long)SAVE_ROWS * H;
    float *c = x->conv + (long)a * CONV_PER_APP;
    x->A[a].ck = c;
    x->A[a].cv = c + 3 * KD;
    x->A[a].ca = c + 6 * KD;
    x->A[a].cm = c + 6 * KD + 3 * H;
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
  // the pool's default is the whole 1M context: 16 GB at 16 KiB a token, which with the core nearly fills a 32 GB card (two sessions load, three run out of memory: each takes
  // about 0.5 GB); kv.gpu_tokens in redline.yml (or --kv-gpu-tokens) sets a smaller one
  static const run_geom geom = {.name = "Inkling-2-Mini", .page = GPG, .max_ctx = MODEL_MAX_CTX, .ctx_one = MODEL_MAX_CTX, .ctx_many = MODEL_MAX_CTX, .max_sessions = MODEL_MAX_CONCURRENT, .ck_fixed = NSNAP};
  const run_cfg none = {0};
  if (run_base_size((run_base *)r, cfg ? cfg : &none, &geom, err, errn)) { free(r); return NULL; }
  const int pages = r->pool.pages;
  int ok = 1;
#define A_(p, n) ((p) = alloc(r, (size_t)(n), &ok))
  A_(r->msgq, (size_t)(MODEL_LOOP_END - MODEL_LOOP_START) * 4 * H * 4);
  const long M = CH, MH = M * H;
  A_(r->ids, M * 4);
  A_(r->embr, MH * 2);
  {   // the H128 that tq_embed rotates back with
    float hm[128 * 128];
    for (int i = 0; i < 128; i++)
      for (int j = 0; j < 128; j++) hm[i * 128 + j] = (float)((__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) / sqrt(128.0));
    A_(r->hmat, sizeof hm);
    if (ok && dev_upload(r->hmat, hm, sizeof hm)) ok = 0;
  }
  uint16_t **b16[] = {&r->emb, &r->xa, &r->xb, &r->b6, &r->b12, &r->b18, &r->prex, &r->pb12, &r->pout, &r->o, &r->pc, &r->mn, &r->mo, &r->mc, &r->hfin};
  for (size_t i = 0; i < sizeof b16 / sizeof *b16; i++) A_(*b16[i], MH * 2);
  A_(r->xn, 3 * MH * 2);
  A_(r->q, M * QD * 2); A_(r->q2, M * QD * 2); A_(r->ao, M * QD * 2); A_(r->gp, M * QD * 2); A_(r->og, M * QD * 2);
  A_(r->k, M * KD * 2); A_(r->k2, M * KD * 2); A_(r->k3, M * KD * 2);
  A_(r->v, M * KD * 2); A_(r->v2, M * KD * 2); A_(r->v3, M * KD * 2);
  A_(r->rs, M * RD * 2); A_(r->rs2, M * RD * 2);
  A_(r->sinkv, M * MODEL_Q_HEADS * 2);
  A_(r->dyn, M * 32 * 2);
  A_(r->dynv, M * 32 * 2);
  A_(r->y1, M * MODEL_TOPK * 2 * MODEL_INTER * 2); A_(r->y2, M * MODEL_TOPK * H * 2);
  A_(r->xacc, (size_t)16 * MODEL_TOPK * (H / 128) * 2 * MODEL_INTER * 4); A_(r->xcnt, (size_t)16 * MODEL_TOPK * (2 * MODEL_INTER / 256) * 4);
  A_(r->eqx, M * EQX); A_(r->eqd, M * MODEL_TOPK * EQD);
  A_(r->cat, M * 2 * H * 2);
  A_(r->dn, M * MODEL_GATE_RANK * 2);
  A_(r->hq, 3 * MH * 4); A_(r->hg, 3 * MH * 4);
  A_(r->rel, M * MODEL_Q_HEADS * 1024 * 2);
  A_(r->q8, M * QD);
  A_(r->one, 4);
  A_(r->po, (size_t)MODEL_KV_HEADS * GLOBAL_NSEG * 32 * MODEL_HEAD_DIM * 2); A_(r->pm, (size_t)MODEL_KV_HEADS * GLOBAL_NSEG * 32 * 4); A_(r->pl, (size_t)MODEL_KV_HEADS * GLOBAL_NSEG * 32 * 4);   // a slot for each segment of a KV head's keys, 32 rows (halves)
  A_(r->d_cu, IBMAX * 8); A_(r->d_su, IBMAX * 4);
  A_(r->r, MH * 4); A_(r->h2, MH * 4); A_(r->h2g, MH * 4); A_(r->hf, MH * 4); A_(r->gf, MH * 4); A_(r->gg, MH * 4);
  A_(r->msg, 4 * MH * 4);
  A_(r->rl, M * MODEL_EXPERTS * 4);
  A_(r->rw, M * MODEL_TOPK * 4);
  A_(r->idx, M * MODEL_TOPK * 4);
  A_(r->epos, M * MODEL_TOPK * 4); A_(r->rtok, M * MODEL_TOPK * 4);
  A_(r->ge, (M * MODEL_TOPK / 64 + MODEL_EXPERTS) * 4); A_(r->grow, (M * MODEL_TOPK / 64 + MODEL_EXPERTS) * 4); A_(r->grows, (M * MODEL_TOPK / 64 + MODEL_EXPERTS) * 4);
  A_(r->ylast, H * 2);
  const int hrows = score ? SCORE_BLOCK : IBMAX > ATTN_VER_MAX ? IBMAX : ATTN_VER_MAX;   // a verify step's rows, or a batched step's
  A_(r->hb, (size_t)hrows * HEAD_N * 2);
  A_(r->lgb, (size_t)hrows * MODEL_VOCAB * 2); A_(r->psp, (size_t)hrows * sizeof(SampParams)); A_(r->ppos, hrows * 4); A_(r->pick_d, hrows * 4); A_(r->idt, (size_t)MODEL_VOCAB * 4);
  // op_tq_lin's workspace: the partials, the counters of the head's row blocks, and the prefill path's codes of the input and the dequantised weights of a block of 8,192 rows
  r->tw.part_n = 128L * HEAD_N;   // 16 rows of 8 slices of the head (the K-slices of its row blocks: layers/tq.c)
  A_(r->tw.part, r->tw.part_n * 4); A_(r->tw.cnt, HEAD_N / 256 * 4); A_(r->tw.xq, (size_t)CH * QD); A_(r->tw.sa, CH * 4); A_(r->tw.w8, (size_t)HEAD_BLOCK * H); r->tw.xq_n = (long)CH * QD; r->tw.sa_n = CH;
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
  r->draft_block = DRAFT_BLOCK;
  r->ssz = sizeof *r->ss;
  SETCUR(r, r->ss);
  if (!r->ss || run_base_pool((run_base *)r, TIER_TOKEN_BYTES)) ok = 0;
  for (int a = 0; a < MODEL_APPS; a++) {
    if (!app_global(a)) continue;
    const size_t bytes = (size_t)pages * GPG * KD * 2;
    r->gkv[a] = alloc(r, bytes, &ok);
    if (ok && dev_memset(r->gkv[a], 0, bytes)) {   // a masked key still multiplies its value by a zero probability: stale bytes must be finite
      snprintf(r->err, sizeof r->err, "%s", dev_error());
      ok = 0;
    }
  }
  const float one = 1.0f;
  if (ok && !(r->vin = dev_host_alloc(sizeof *r->vin))) ok = 0;
  r->d_pos0 = alloc(r, 4, &ok);
  if (ok && (dev_memset(r->xcnt, 0, (size_t)16 * MODEL_TOPK * (2 * MODEL_INTER / 256) * 4) || dev_upload(r->one, &one, 4))) {
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    ok = 0;
  }
  if (!ok || !r->ss || bind(r) || (!(cfg && cfg->no_drafter) && has(r, "drafter.norm.weight") && draft_setup(r))) {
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

// The prefill's hooks (engine/prefill.c). A checkpoint is a snapshot of the convolution states (the KV does not need one: later positions do not disturb it while the sliding ring has
// not wrapped over the window before it, so a snapshot can resume only within SNAP_REACH positions of the live one).
static int forward_op(void *m, msess *s, const int32_t *tok, int n, int pos0, int next, unsigned flags) {
  (void)s, (void)pos0, (void)next, (void)flags;
  return chunk(m, tok, n, 1);
}
static int state_reset_op(void *m, msess *s) {
  run *r = m;
  (void)s;
  CUR(r)->pos = CUR(r)->n = r->yall_n = CUR(r)->ctx_pos = CUR(r)->dr_lo = CUR(r)->spec_on = CUR(r)->vm = 0;
  CK(dev_memset(CUR(r)->conv, 0, CONV_BYTES));
  return 0;
}
static int state_save_op(void *m, msess *s, int slot) {
  run *r = m;
  (void)s;
  CK(dev_copy(CUR(r)->snap + (size_t)slot * (CONV_BYTES / 4), CUR(r)->conv, CONV_BYTES));
  return 0;
}
static int state_load_op(void *m, msess *s, int slot) {
  run *r = m;
  CK(dev_copy(CUR(r)->conv, CUR(r)->snap + (size_t)slot * (CONV_BYTES / 4), CONV_BYTES));
  CUR(r)->pos = ((esess *)s)->n;
  return 0;
}
static int ckpt_ok_op(void *m, msess *s, int pos) {
  (void)m;
  return ((esess *)s)->n - pos <= SNAP_REACH;
}
static int prefill_begin_op(void *m, msess *s, const int32_t *tokens, int n, int p) {
  run *r = m;
  esess *x = (esess *)s;
  (void)tokens, (void)n;
  for (int k = 0; k < x->ck.n; k++)   // the snapshots the ring has lost the window of can no longer be resumed
    if (x->ck.pos[k] >= 0 && CUR(r)->pos - x->ck.pos[k] > SNAP_REACH) x->ck.pos[k] = -1;
  // the rows a ring's length behind its newest (a draft block's included) are overwritten: a rewind must not bring them back into the drafter's context
  if (CUR(r)->dr_lo < CUR(r)->ctx_pos + DRF_BLOCK - DRF_RING) CUR(r)->dr_lo = CUR(r)->ctx_pos + DRF_BLOCK - DRF_RING;
  if (CUR(r)->ctx_pos > p) CUR(r)->ctx_pos = p;
  if (CUR(r)->dr_lo > CUR(r)->ctx_pos) CUR(r)->dr_lo = CUR(r)->ctx_pos;
  CUR(r)->spec_on = CUR(r)->vm = 0;
  return 0;
}
// A snapshot at the prompt's end too: the next turn of the conversation starts there.
static int prefill_end_op(void *m, msess *s, int n, int p, int rc) {
  run *r = m;
  esess *x = (esess *)s;
  (void)p;
  if (rc) return 0;
  int k = -1;
  for (int i = 0; i < x->ck.n && k < 0; i++)
    if (x->ck.pos[i] == n) k = i;
  if (k < 0) k = ckpt_alloc(&x->ck, 0);
  if (k < 0) return 0;
  CK(dev_copy(CUR(r)->snap + (size_t)k * (CONV_BYTES / 4), CUR(r)->conv, CONV_BYTES));
  ckpt_set(&x->ck, k, n);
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

// Drafted decode's verify step: M <= ATTN_VER_MAX tokens (an anchor and its drafts) at the live position through the model, the rows'
// logits (host f32 [M][MODEL_VOCAB]) from the head. The state does not advance: the convolutions saved their inputs, the K / V rows of
// the M positions are written, and run_verify_commit(n) keeps the first n tokens (the rows past them are overwritten later, and no
// query reads a key past its own position).
static int verify_op(void *m, msess *s, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax) {
  run *r = m;
  (void)s;
  if (M < 1 || M > ATTN_VER_MAX || pos0 != CUR(r)->pos || CUR(r)->pos + M > r->max_ctx) {
    snprintf(r->err, sizeof r->err, "verify of %d tokens at %d, the state is at %d (up to %d tokens, within the %d-token context)", M, pos0, CUR(r)->pos,
             ATTN_VER_MAX, r->max_ctx);
    return -1;
  }
  memcpy(r->vin->ids, tokens, (size_t)M * 4);
  CK(dev_upload_async(r->ids, r->vin->ids, (size_t)M * 4));   // the step before ended with a sync (a pick or the drafter's read-back)
  r->vsave = 1;
  r->tapon = r->draft;
  const int rc = forward(r, M, CUR(r)->pos, NULL);
  r->vsave = r->tapon = 0;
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
    for (int m = 0; m < M; m++) sp[m] = CUR(r)->sp, pos[m] = pos0 + m;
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
  const ConvRollArgs a = {CUR(r)->conv, CUR(r)->csave, CONV_PER_APP, SAVE_PER_APP, n, KD, H, SAVE_ROWS};
  CK(op_conv_roll(&a, MODEL_APPS));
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
// An image is the conversation's caches at x->n positions fed (the drafter's context at its ctx_pos): a header with that ctx_pos and dr_lo, then the blocks of every application's cache in
// use (the global ones through the session's pages), the convolution states, the snapshots and the drafter's rows. With h the copies go to (up = 0) or from (up = 1) the arena at h,
// stream-ordered; without, only the size. Returns it, or (size_t)-1 on a failed copy.
static size_t image_xfer(run *r, const isess *x, int pos, int ctx_pos, uint8_t *h, int up) {
  image_io io = {h, 2 * sizeof(int), up};
  for (int a = 0; a < MODEL_APPS; a++) {
    const app_s *A = &x->A[a];
    const int page = app_page(A), pages = (pos + page - 1) / page;
    if (!A->ring) {   // a global application's pages in use
      if (image_pages(&io, A->kv, (size_t)GPG * KD * 2, &x->pages, pages)) return (size_t)-1;
    } else if (image_move(&io, A->kv, (size_t)(pages > RING_PAGES ? RING_PAGES : pages) * page * KD * 2)) {   // a ring's blocks in use: the first ones, all once it has wrapped
      return (size_t)-1;
    }
  }
  if (image_move(&io, x->conv, CONV_BYTES) || image_move(&io, x->snap, (size_t)NSNAP * CONV_BYTES)) return (size_t)-1;
  if (r->draft && image_rings(&io, x->dring, DRF_LAYERS, MODEL_DRAFT_KV_HEADS, ctx_pos)) return (size_t)-1;
  return io.off;
}

static size_t image_out_op(void *m, msess *s, uint8_t *h) {
  run *r = m;
  isess *x = (isess *)s;
  const int ctx = x->ctx_pos < x->n ? x->ctx_pos : x->n;
  if (h) memcpy(h, (const int[2]){ctx, x->dr_lo}, 2 * sizeof(int));
  return image_xfer(r, x, x->n, ctx, h, 0);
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
static int batch_forward_op(void *m, const int *sid, int ns, const int *cnt, int32_t (*rows)[SPEC_ROWS_MAX], int32_t (*pick)[SPEC_ROWS_MAX]);
static int batch_commit_op(void *m, const int *sid, int ns, const int *acc);
static int step_op(void *m, msess *s, int32_t token, int pos, float *logits);
static int greedy_step_op(void *m, msess *s, int32_t *next);
static int verify_op(void *m, msess *s, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax);
static int verify_commit_op(void *m, msess *s, int n);
static int score_rows_op(void *m, msess *s, int from);
static int score_logits_op(void *m, msess *s, int from, int R, const uint16_t **logits, const int **ids, int *vocab);
static int logits_last_op(void *m, msess *s, float *logits);
const model_ops model = {.step = step_op, .greedy_step = greedy_step_op, .verify = verify_op, .verify_commit = verify_commit_op, .score_rows = score_rows_op, .score_logits = score_logits_op, .logits_last = logits_last_op, .forward = forward_op, .state_reset = state_reset_op, .state_save = state_save_op, .state_load = state_load_op, .ckpt_ok = ckpt_ok_op,
                         .prefill_begin = prefill_begin_op, .prefill_end = prefill_end_op, .image_out = image_out_op, .image_in = image_in_op, .rewind = rewind_op, .batch_forward = batch_forward_op, .batch_commit = batch_commit_op, .spec_ok = spec_ok_op, .draft = draft_op, .draft_batch = draft_batch_op, .draft_ingest = draft_ingest_op};

// One decode step for each of up to IBMAX sessions in one forward (see `bat`): the rows of each session (the drafted loop's anchor and its drafts, or the greedy chain's next token) are
// one segment, the weights are read once, and a row's logits are its session's own verify row's. The convolutions save their inputs, as a verify step's do, so the commit keeps the
// rows the picks agree with. The picks are the device sampler's, each row with its session's sampling and the position of its token, as a verify step makes them, so a session gets
// the tokens its own run_spec_step / run_greedy_step would give.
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
  r->vsave = 1;
  r->tapon = anyctx;
  const int rc = forward(r, M, 0, &B);
  r->vsave = r->tapon = 0;
  if (rc) return -1;
  int32_t pk[SPEC_ROWS_MAX];
  CK(pick_rows(r, r->hfin, M, sp, pos, pk));
  for (int i = 0; i < ns; i++) {
    r->bt0[i] = B.t0[i];
    r->bcnt[i] = B.cnt[i];
    for (int j = 0; j < cnt[i]; j++) pick[i][j] = pk[B.t0[i] + j];
  }
  memcpy(r->btok, tok, (size_t)M * 4);
  memcpy(r->bpick, pk, (size_t)M * 4);
  return 0;
}

// The first acc[i] rows of session i are kept: its convolutions roll back to them, its tokens are appended and its drafter takes the rows' context (the next drafts are made when the
// engine needs them: spec_dpos).
static int batch_commit_op(void *m, const int *sid, int ns, const int *acc) {
  run *r = m;
  DrfIngest in[IBMAX];
  int ni = 0, mr = 0;
  for (int i = 0; i < ns; i++) {
    if (run_session_use(r, sid[i])) return -1;
    const int t = CUR(r)->pos, t0 = r->bt0[i], n = acc[i];
    const ConvRollArgs a = {CUR(r)->conv, CUR(r)->csave, CONV_PER_APP, SAVE_PER_APP, n, KD, H, SAVE_ROWS};
    CK(op_conv_roll(&a, MODEL_APPS));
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
