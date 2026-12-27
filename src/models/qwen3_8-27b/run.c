#include "run_test.h"
#include "ckpt.h"
#include "kvpool.h"
#include "run_base.h"
#include "model_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dev.h"
#include "model.h"
#include "ops.h"
#include "drafter_bind.h"
#include "vit_qwen.h"
#include "stats.h"

#define PAGE 1024
#define PAGE_SHIFT 10
#define KV_BLOCKS (MODEL_MAX_CTX / PAGE)
#define KV_BLOCK_BYTES ((size_t)MODEL_KV_HEADS * PAGE * 2 * MODEL_HEAD_DIM)   // one page of one attention layer: K and V of PAGE tokens
// the cache strides the attention kernels take: block, key (a K | V row of fp8) and KV head
#define KV_STRIDES const long page_st = 2 * MODEL_HEAD_DIM, head_st = (long)PAGE * page_st, block_st = (long)MODEL_KV_HEADS * head_st
#define GDN_LAYERS 48
#define ATTN_LAYERS 16
#define CONV_DIM 10240
#define STATE_ELEMS (MODEL_GDN_V_HEADS * MODEL_GDN_DIM * MODEL_GDN_DIM)
#define V_REAL_ROWS 248320
#define SCORE_BLOCK 512
#define SSM_BYTES ((size_t)STATE_ELEMS * 2)       // one GDN layer's recurrent state, fp16
#define CONV_BYTES ((size_t)CONV_DIM * 3 * 2)     // ... and its conv window (3 rows), bf16
#define CK_EMIT 4      // checkpoints emitted inside one prefill chunk
#define QLD5 5280      // a hand-off row of 5120 int8 and 40 fp32 block scales
#define QLD17 17952    // ... of 17408 int8 and 136 scales (the SiluAndMul pair)
#define NULL_ID (-2)   // the conv kernels skip cache lines equal to this (0 is the engine's one line, so use an id it never has)

typedef struct {
  const int32_t *words;
  const float *scale;
  int k, nb, N, K;
  const float *dsg;   // the signs of its input columns, when it is coded with them
} lin;

typedef struct {
  const uint16_t *in_ln, *post_ln;
  lin gate_up, down;
  lin qkvz, out;                                    // GDN
  const uint16_t *conv_w, *a_log, *dt_bias, *gnorm;
  wt in_ba;   // 8-bit [96, 5120] = [b; a]
  lin qkv, o;                                       // attention
  const uint16_t *qn, *kn;
} layer;

#define DR_CTX 2048                                 // prompt rows the drafter ingests (its attention window)

#define ATT_SEG 1024                       // keys a segment of the decode attention has (layers/attn.h)
#define ATT_NSEG AV_NSEG(MODEL_MAX_CTX, ATT_SEG)   // the segments of the longest context: a slot for each, for each KV head and sequence
#define BMAX 16   // sessions in one batched step: the rows of the verify GEMV (one row a session)

// What a session's decode loop keeps on the device: the live recurrent state (its addresses are baked into the recorded steps, so they are the session's own), the sampling
// parameters, the greedy chain's input, the drafted loop's history and chain, and the recorded steps. They are read through the session.
typedef struct {
  uint16_t *conv_state[GDN_LAYERS], *ssm_state[GDN_LAYERS];   // views into the arenas (one block each: a checkpoint is two copies)
  uint16_t *conv_arena, *ssm_arena;
  SampParams *d_samp;
  int *s_dev;                    // the step's inputs: [token (int64), pos, seqused, cu0, cu1, the RoPE table's row of pos]
  dev_graph *graph;
  DrfBuf db;                     // the drafter's buffers as this session uses them: its own drafts, meta and anchor, the shared scratch of the run's r->db for the rest
  dev_graph *vgraph[17];
  int vwarm[17];
} dstate;

// A conversation resident in the engine: what the prefix cache owns (the tokens, the GDN checkpoints, the KV pages), the drafter's K/V ring, its decode loop (the next token and
// position, the sampling, the drafted loop's state) and its device state (dstate: the live recurrent state, the loop's buffers, the recorded steps). A
// session's own fields, device pointers and recorded graphs, all read through the session (CUR): a session change moves nothing but the current-session pointer. Weights and
// scratch are shared.
typedef struct {
  esess;             // the engine's part: tokens, position, checkpoint table, KV pages (held from run_session_pick to run_session_release), sampling, the greedy chain's input (engine/run_base.h)
  uint16_t *ck_conv, *ck_ssm;
  uint8_t *dr_ring[DRF_LAYERS];
  int dr_lo, dr_hi, dr_plo;
  dstate d;                         // its device state: the recurrent state, the decode loop's buffers and the recorded steps
  int stale;                        // the decode loop's device inputs (s_dev, the drafted loop's history) no longer hold its next step: made again from the host's copies (bundle_load)
} session;
// The cost of a drafted step by its verify rows relative to a step of 2 rows (32.0 ms; 31.4 at 1 row, 32.6 at 3, 34.6 at 8: R9700, 16k context, 300 W, mean of prose and code, measured by
// forcing each width with scripts/perf.py rows; 9-16 extended at the last rows' slope). The row choice weighs only the ratios, which move far less with the power cap than the milliseconds.
static const float SPEC_MS[17] = {0, 0.981f, 1.000f, 1.019f, 1.031f, 1.047f, 1.062f, 1.072f, 1.081f, 1.091f, 1.100f, 1.109f, 1.119f, 1.128f, 1.137f, 1.147f, 1.156f};
#define SETCUR(r, x) ((r)->s = (esess *)(x))
#define CUR(r) ((session *)(r)->s)   // the session the single-session calls act on (run_base's esess *s)
#define CURI(r) ((int)(CUR(r) - (r)->sess))

struct run {
  run_base;                      // first, anonymous (-fms-extensions): the engine's part of a run (engine/run_base.h): err, max_ctx, chunk, the sessions, the KV pool
  const red *red;
  const weights *w;
  int score;
  layer L[MODEL_LAYERS];
  // embedding, head
  const int32_t *emb_words;
  const uint16_t *emb_gs;
  int emb_k;
  long emb_V;
  float *hmat;
  const uint16_t *final_norm;
  lin head;
  const int *head_ids;   // the head's columns' token ids (device): the identity, which the sampling kernels take as a table (as Qwen4's and Inkling's)
  int8_t *wlm;   // dequantised lm_head (score mode), fragment order
  uint16_t *rope;   // [MODEL_MAX_CTX + PREFILL_CHUNK] rows: behind the positions, a chunk's mixed image rows (vit_qwen.h)
  int *d_rp;        // [PREFILL_CHUNK] the RoPE table's row of each row of a launch (its position, but after and inside an image)
  vision vis;       // the tower (run_base.vision: vision.red is loaded)
  uint16_t *vis_feat[RUN_IMAGES];   // host, the current prefill's: the tower's output [gh gw][H] of the images it computes rows of
  // persistent state
  // GDN checkpoint store: slot s holds the states of ck.pos[s] tokens (-1: empty), laid out like the arenas
  uint16_t *ck_ht;                    // fp16 states emitted by the scan for one layer, CK_EMIT rows
  int *d_ck;                          // device: chunk indices [CK_EMIT], rows [CK_EMIT], conv window ends {0, e} [2 * CK_EMIT]
  int em_n, em_e[CK_EMIT], em_slot[CK_EMIT];                 // emitted inside the current chunk: window end (tokens into the chunk), slot
  uint8_t *kv[ATTN_LAYERS];            // the KV pool: pool.pages pages per layer
  // sessions and the KV page pool
  session *sess;                       // the sessions (run_base's sb / s point into them); the current one's small fields are the run's own
  int gpos;                            // device greedy decode: the position the next step writes
  int gon;                             // the greedy chain is on (run_greedy_begin); gtok: the token the next step feeds
  int32_t gtok;
  // batched step (run_batch_step): per-row inputs, the sessions' arena pointers, and the recorded steps per row count
  int *d_bslot, *d_bsu, *d_bcu, *d_bvbt;   // per row: its cache slot, seqused, the identity cu (a row is its own sequence for attention) and its page table
  int *d_bscu, *d_bn;                      // per session: its first row (cu [ns + 1]) and the rows it keeps (the commit)
  SampParams *d_bsamp;
  uint16_t **d_bconv, **d_bssm;
  dev_graph *bgraph[BMAX + 1][BMAX + 1];   // by sessions and rows: the kernels' grids follow both, the rows of a session are read from d_bscu
  int bwarm[BMAX + 1][BMAX + 1];
  int bt0[BMAX + 1];                       // the last batched step: each session's first row (host), the rows' tokens and picks
  int32_t btok[BMAX], bpick[BMAX];
  // scratch
  int64_t *d_ids;
  int *d_pos, *d_bt, *d_cu, *d_ci, *d_su;
  uint8_t *d_hi;
  float *d_one;
  uint16_t *zero_row;
  uint16_t *h, *res, *res2, *n;
  uint16_t *big;                 // qkvz [T, 16384] / attention qkv [T, 14336] / gate_up [T, 34816]
  int8_t *xq, *wscratch;
  float *sa;
  uint16_t *ba;
  uint16_t *gq, *gk, *gv, *core, *ai;
  float *gg, *gbeta;
  uint8_t *q8;
  uint16_t *gate, *aout;
  int T;                         // tokens of the last prefill
  int chunk_start;               // first token of the last chunk, whose hidden rows are in n
  uint16_t *yall;                // a scoring run: the lm_head input of every prefilled position from yall_from, [yall_cap][5120] (a chunk is PREFILL_CHUNK rows, a document is longer)
  int yall_cap, yall_from;
  int32_t *tok;                  // host copy of those tokens
  // decode (one token)
  int *s_host;           // per-step inputs: [token (int64), pos, seqused, cu0, cu1, RoPE row], device copy and pinned host staging
  struct vin {           // pinned: a drafted step's small inputs (verify, commit, drafter ingest and block), copied async. A field is written again only after
    int64_t ids[16];     //   a sync that follows its copy: each verify ends with one, and the drafter block after the commit and ingest
    int pos[16], rp[16], cu[2], su, vn, imeta[2], bmeta[4];
    long long anc;
  } *vin;
  int use_graph;
  uint16_t *bay, *cvo, *Yd;
  float *pss;                    // per-256-column partial sums of squares handed from a GEMV to the next add-norm (20 values)
  float *acc;
  unsigned *cnt;
  float *po, *pm, *pl;
  // drafted decode: the verify step's stash (per GDN layer: post-conv rows, pre-conv rows, ba rows; 16 tokens), its logits rows and per-row argmax
  uint16_t *spec_cv, *spec_xin, *spec_ba, *Yv;
  uint8_t *qa, *qb, *qc;         // the verify step's rotated-input hand-offs: out / o -> gate_up, down -> the next layer's first projection (rows of 5120 int8 + 40 fp32 scales), gate_up -> down (17408 + 136)
  float *pssv;                   // the verify step's partial-sum hand-off: [16 tokens][32] sums of squares per 256 columns of (y + residual)
  int *d_vn, *d_vam;
  // drafted decode loop (run_spec_*): device token history, the n-gram scan's and the accept kernel's outputs; host mirrors
  const uint16_t **d_alog_tbl, **d_dtb_tbl;   // device tables: the 48 GDN layers' a_log / dt_bias pointers (the flush walks the layers in one launch)
  // DFlash2 drafter
  int dr_on;                                       // the drafter is loaded (drafter.red is there and run_cfg.no_drafter is not set)
  int dr_from, dr_cap;                             // the prefill in progress captures the aux states of prompt rows from dr_from on; dr_cap: a capture is waiting for run_spec_begin
  DrfModel dm;
  DrfBuf db;                                       // the drafter's scratch buffers, shared by the sessions (each session's own drafts, meta and anchor are its dstate's)
  uint16_t *dr_Y, *dr_auxv, *dr_auxp;              // the drafter's head: logits of the block's mask rows; the taps of a verify step, of a prefill
  long long *dr_ids;                               // the block's ids: the anchor, then the mask token (a batched launch: DBMAX blocks)
  DrfBatch bdr;                                    // the device tables of a launch of the blocks of several sessions
  // scoring
  uint16_t *Y;
};



// ---------------------------------------------------------------------------------------------------- loading
static int get_lin(run *r, lin *l, const char *fmt, int idx) {
  char nm[160];
  const red_ent *e, *es;
  snprintf(nm, sizeof nm, fmt, idx);
  size_t n = strlen(nm);
  snprintf(nm + n, sizeof nm - n, ".tq_words");
  l->words = weights_named(r->w, nm, &e);
  snprintf(nm + n, sizeof nm - n, ".tq_scale");
  l->scale = weights_named(r->w, nm, &es);
  if (!l->words || !l->scale) {
    snprintf(r->err, sizeof r->err, "missing tensor %s", nm);
    return -1;
  }
  l->nb = (int)e->shape[0];
  l->K = (int)e->shape[1];
  l->k = (int)(e->shape[2] / 8);
  l->N = l->nb * 256;
  l->dsg = NULL;
  if ((e->flags & RED_SIGNED) && !(l->dsg = weights_signs(r->w, l->K))) return -1;
  return 0;
}

// a tensor of the file on the device (the name printf-style): any (GT), or of `count` elements (DRT)
#define GT(...) weights_get(r->w, r->err, sizeof r->err, -1, 0, -1, __VA_ARGS__)
#define DRT(count, ...) weights_get(r->w, r->err, sizeof r->err, -1, 0, count, __VA_ARGS__)

static int step_enqueue(run *r);

// ---------------------------------------------------------------------------------------------------- the drafter's weights and buffers
static int dr_load(run *r) { return drafter_bind(&r->dm, r->w, r->red->mad[0], r->red->mad[1], 1e-6f, r->err, sizeof r->err); }

#define DALLOC(p, bytes)                                                                  \
  do {                                                                                    \
    (p) = dev_alloc(bytes);                                                               \
    if (!(p)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }          \
  } while (0)

#define DBMAX 8   // blocks of one launch: the sessions of a batched step that draft (each needs 2 rows at least, of the step's 16)

static int dr_alloc(run *r) {
  if (drf_alloc(&r->db, DR_CTX, DRF_BLOCK * DBMAX) || drf_batch_alloc(&r->bdr, SPEC_ROWS_MAX)) { snprintf(r->err, sizeof r->err, "drafter: %s", dev_error()); return -1; }
  DALLOC(r->dr_Y, (size_t)16 * V_REAL_ROWS * 2); DALLOC(r->dr_ids, 8 * 8 * DBMAX);
  DALLOC(r->dr_auxv, (size_t)17 * MODEL_DRAFT_AUX * 2); DALLOC(r->dr_auxp, (size_t)DR_CTX * MODEL_DRAFT_AUX * 2);
  return 0;
}

static void dr_free(run *r) {
  drf_free(&r->db);
  drf_batch_free(&r->bdr);
  void *ps[] = {r->dr_Y, r->dr_ids, r->dr_auxv, r->dr_auxp};
  for (unsigned i = 0; i < sizeof ps / sizeof *ps; i++) dev_free(ps[i]);
}

static int dstate_alloc(run *r, dstate *d) {
  DALLOC(d->conv_arena, GDN_LAYERS * CONV_BYTES);
  DALLOC(d->ssm_arena, GDN_LAYERS * SSM_BYTES);
  dev_memset(d->conv_arena, 0, GDN_LAYERS * CONV_BYTES);
  dev_memset(d->ssm_arena, 0, GDN_LAYERS * SSM_BYTES);
  for (int i = 0; i < GDN_LAYERS; i++) {
    d->conv_state[i] = d->conv_arena + (size_t)i * CONV_DIM * 3;
    d->ssm_state[i] = d->ssm_arena + (size_t)i * STATE_ELEMS;
  }
  DALLOC(d->d_samp, sizeof *d->d_samp);
  dev_memset(d->d_samp, 0, sizeof *d->d_samp);
  DALLOC(d->s_dev, 64);
  dev_memset(d->s_dev, 0, 64);
  if (r->dr_on) {
    d->db = r->db;
    DALLOC(d->db.drafts, DRF_BLOCK * 4);
    DALLOC(d->db.meta, 8 * 4);
    DALLOC(d->db.anchor, DRF_BLOCK * 8);
    dev_memset(d->db.drafts, 0, DRF_BLOCK * 4);   // a batched step drafts fewer than 7 a block: the rest stay valid token ids
    const int m[8] = {0, 0, 0, 0, DRF_BLOCK, 0, 0, 0};
    dev_upload(d->db.meta, m, sizeof m);
  }
  return 0;
}

static void dstate_free(dstate *d) {
  dev_graph_free(d->graph);
  for (int i = 0; i < 17; i++) dev_graph_free(d->vgraph[i]);
  void *ps[] = {d->conv_arena, d->ssm_arena, d->d_samp, d->s_dev, d->db.drafts, d->db.meta, d->db.anchor};
  for (unsigned i = 0; i < sizeof ps / sizeof *ps; i++) dev_free(ps[i]);
}

#define ALLOC(p, bytes)                                                                             \
  do {                                                                                              \
    (p) = dev_alloc(bytes);                                                                         \
    if (!(p)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); goto bad; }                     \
  } while (0)

run *run_new(const red *rd, const weights *w, int score, char *err, size_t errn) {
  const run_cfg cfg = {0};
  return run_new_cfg(rd, w, score, &cfg, err, errn);
}

run *run_new_cfg(const red *rd, const weights *w, int score, const run_cfg *cfg, char *err, size_t errn) {
  run *r = calloc(1, sizeof *r);
  r->red = rd;
  r->w = w;
  r->score = score;
  r->score_block = score ? SCORE_BLOCK : 0;
  r->chunk = r->chunk_max = PREFILL_CHUNK;
  r->batch_cap = BMAX;
  r->batch_rows = 16;
  r->verify_rows = 16;
  r->row_ms = SPEC_MS;
  static const run_geom geom = {.name = "Qwen3.8-27B", .page = PAGE, .max_ctx = MODEL_MAX_CTX, .max_sessions = 64, .ck_one = CKPT_MAX, .ck_many = 4};
  if (run_base_size((run_base *)r, cfg, &geom, err, errn)) { free(r); return NULL; }
  const red_ent *e;
  for (int l = 0; l < MODEL_LAYERS; l++) {
    layer *y = &r->L[l];
    if (!(y->in_ln = GT("layers.%d.input_layernorm.weight", l)) || !(y->post_ln = GT("layers.%d.post_attention_layernorm.weight", l))
        || get_lin(r, &y->gate_up, "layers.%d.mlp.gate_up_proj", l) || get_lin(r, &y->down, "layers.%d.mlp.down_proj", l))
      goto bad;
    if (model_layer_kind(l) == LAYER_GDN) {
      if (get_lin(r, &y->qkvz, "layers.%d.linear_attn.in_proj_qkvz", l)
          || get_lin(r, &y->out, "layers.%d.linear_attn.out_proj", l) || !(y->conv_w = GT("layers.%d.linear_attn.conv1d.weight", l))
          || !(y->a_log = GT("layers.%d.linear_attn.A_log", l)) || !(y->dt_bias = GT("layers.%d.linear_attn.dt_bias", l))
          || !(y->gnorm = GT("layers.%d.linear_attn.norm.weight", l)) || weights_q8(r->w, r->err, sizeof r->err, &y->in_ba, 96, 5120, "layers.%d.linear_attn.in_proj_ba", l))
        goto bad;
    } else {
      if (get_lin(r, &y->qkv, "layers.%d.self_attn.qkv_proj", l) || get_lin(r, &y->o, "layers.%d.self_attn.o_proj", l)
          || !(y->qn = GT("layers.%d.self_attn.q_norm.weight", l)) || !(y->kn = GT("layers.%d.self_attn.k_norm.weight", l)))
        goto bad;
    }
  }
  r->emb_words = weights_named(w, "embed_tokens.tq_words", &e);
  r->emb_gs = weights_named(w, "embed_tokens.tq_gscale", NULL);
  if (!r->emb_words || !r->emb_gs) { snprintf(r->err, sizeof r->err, "missing embedding"); goto bad; }
  r->emb_k = (int)(e->shape[2] / 8);
  r->emb_V = (long)e->shape[0] * 256;
  r->final_norm = weights_named(w, "norm.weight", NULL);
  if (!r->final_norm || get_lin(r, &r->head, "lm_head%.0d", 0)) goto bad;
  if (!cfg->no_drafter && red_find(rd, "drafter.norm.weight")) {
    if (dr_load(r) || dr_alloc(r)) goto bad;
    r->dr_on = 1;
    r->draft_block = DRF_BLOCK;
  }
  // small device tables
  {
    float hm[128 * 128];
    for (int i = 0; i < 128; i++)
      for (int j = 0; j < 128; j++) hm[i * 128 + j] = (float)((__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) / sqrt(128.0));
    ALLOC(r->hmat, sizeof hm);
    dev_upload(r->hmat, hm, sizeof hm);
    float one = 1.f;
    ALLOC(r->d_one, 4);
    dev_upload(r->d_one, &one, 4);
    ALLOC(r->zero_row, 5120 * 2);
    dev_memset(r->zero_row, 0, 5120 * 2);
  }
  ALLOC(r->rope, (size_t)(MODEL_MAX_CTX + PREFILL_CHUNK) * MODEL_ROPE_DIM * 2);
  if (op_rope_table(r->rope, MODEL_MAX_CTX, 64, 1.0e7f)) { snprintf(r->err, sizeof r->err, "rope table: %s", dev_error()); goto bad; }
  {
    int *id = malloc((size_t)V_REAL_ROWS * 4), *d = NULL;
    for (int i = 0; i < V_REAL_ROWS; i++) id[i] = i;
    ALLOC(d, (size_t)V_REAL_ROWS * 4);
    const int rc = dev_upload(d, id, (size_t)V_REAL_ROWS * 4);
    free(id);
    if (rc) { snprintf(r->err, sizeof r->err, "token ids: %s", dev_error()); goto bad; }
    r->head_ids = d;
  }
  // state
  ALLOC(r->ck_ht, (size_t)CK_EMIT * STATE_ELEMS * 2);
  ALLOC(r->d_ck, 4 * CK_EMIT * 4);
  for (int i = 0; i < ATTN_LAYERS; i++) ALLOC(r->kv[i], (size_t)r->pool.pages * KV_BLOCK_BYTES);
  // scratch for one prefill pass
  const size_t T = PREFILL_CHUNK;
  ALLOC(r->d_ids, T * 8);
  ALLOC(r->d_pos, T * 4);
  ALLOC(r->d_rp, T * 4);
  ALLOC(r->d_bt, KV_BLOCKS * 4);
  ALLOC(r->d_bslot, BMAX * 4);
  ALLOC(r->d_bsu, BMAX * 4);
  ALLOC(r->d_bcu, (BMAX + 1) * 4);
  ALLOC(r->d_bscu, (BMAX + 1) * 4);
  ALLOC(r->d_bn, BMAX * 4);
  ALLOC(r->d_bvbt, (size_t)BMAX * KV_BLOCKS * 4);
  ALLOC(r->d_bsamp, BMAX * sizeof *r->d_bsamp);
  ALLOC(r->d_bconv, 2 * BMAX * sizeof(void *));
  r->d_bssm = r->d_bconv + BMAX;
  // sessions: sess[0] is the one the run's own fields describe now; the others get buffers of their own
  r->sess = calloc((size_t)r->nsess, sizeof *r->sess);
  r->sb = (char *)r->sess;
  r->ssz = sizeof *r->sess;
  SETCUR(r, &r->sess[0]);
  if (run_base_pool((run_base *)r, (size_t)ATTN_LAYERS * KV_BLOCK_BYTES / PAGE)) goto bad;
  for (int i = 0; i < r->nsess; i++) {
    session *x = &r->sess[i];
    if (run_sess_alloc((run_base *)r, (esess *)x, KV_BLOCKS, r->ck_n)) goto bad;
    if (dstate_alloc(r, &x->d)) goto bad;
    x->stale = 1;
    ALLOC(x->ck_conv, (size_t)r->ck_n * GDN_LAYERS * CONV_BYTES);
    ALLOC(x->ck_ssm, (size_t)r->ck_n * GDN_LAYERS * SSM_BYTES);
    for (int l = 0; l < (r->dr_on ? DRF_LAYERS : 0); l++) {
      ALLOC(x->dr_ring[l], (size_t)8 * DRF_RING * 256);
      dev_memset(x->dr_ring[l], 0, (size_t)8 * DRF_RING * 256);
    }
  }
  if (r->dr_on) {   // the drafter's single block (drf_alloc's meta) gives way to the sessions': r->db keeps the scratch buffers they share, and the drafts and anchors of a launch of blocks
    dev_free(r->db.meta);
    r->db.meta = NULL;
  }
  if (run_set_block_shuffle(r, 0)) { snprintf(r->err, sizeof r->err, "block table: %s", dev_error()); goto bad; }
  ALLOC(r->d_cu, 8);
  ALLOC(r->d_su, 4);
  ALLOC(r->d_ci, 4);
  ALLOC(r->d_hi, 4);
  dev_memset(r->d_ci, 0, 4);
  dev_memset(r->d_hi, 0, 4);
  ALLOC(r->h, T * 5120 * 2);
  ALLOC(r->res, T * 5120 * 2);
  ALLOC(r->res2, T * 5120 * 2);
  ALLOC(r->n, T * 5120 * 2);
  ALLOC(r->big, T * 34816 * 2);
  ALLOC(r->xq, T * 17408);
  ALLOC(r->sa, T * 4);
  ALLOC(r->wscratch, (size_t)34816 * 5120);
  ALLOC(r->ba, T * 96 * 2);
  ALLOC(r->gq, T * 2048 * 2);
  ALLOC(r->gk, T * 2048 * 2);
  ALLOC(r->gv, T * 6144 * 2);
  ALLOC(r->core, T * 6144 * 2);
  ALLOC(r->ai, T * 48 * 64 * 2);
  ALLOC(r->gg, T * 48 * 4);
  ALLOC(r->gbeta, T * 48 * 4);
  ALLOC(r->q8, T * 6144);
  ALLOC(r->gate, T * 6144 * 2);
  ALLOC(r->aout, T * 6144 * 2);
  r->s_host = dev_host_alloc(64);
  r->vin = dev_host_alloc(sizeof *r->vin);
  if (!r->s_host || !r->vin) { snprintf(r->err, sizeof r->err, "pinned host allocation failed"); goto bad; }
  r->use_graph = 1;
  ALLOC(r->pss, 32 * 4);
  ALLOC(r->bay, 96 * 2);
  ALLOC(r->cvo, CONV_DIM * 2);
  ALLOC(r->Yd, (size_t)V_REAL_ROWS * 2);
  ALLOC(r->spec_cv, (size_t)GDN_LAYERS * 16 * CONV_DIM * 2);
  ALLOC(r->spec_xin, (size_t)GDN_LAYERS * 16 * CONV_DIM * 2);
  ALLOC(r->spec_ba, (size_t)GDN_LAYERS * 16 * 96 * 2);
  ALLOC(r->Yv, (size_t)16 * V_REAL_ROWS * 2);
  ALLOC(r->pssv, 16 * 32 * 4);
  ALLOC(r->qa, 16 * QLD5);
  ALLOC(r->qb, 16 * QLD5);
  ALLOC(r->qc, 16 * QLD17);
  ALLOC(r->d_vn, 4);
  ALLOC(r->d_vam, 16 * 4);
  ALLOC(r->d_alog_tbl, GDN_LAYERS * sizeof(void *));
  ALLOC(r->d_dtb_tbl, GDN_LAYERS * sizeof(void *));
  {
    const uint16_t *al[GDN_LAYERS], *dt[GDN_LAYERS];
    for (int gi = 0; gi < GDN_LAYERS; gi++) { al[gi] = r->L[gi + gi / 3].a_log; dt[gi] = r->L[gi + gi / 3].dt_bias; }
    dev_upload(r->d_alog_tbl, al, sizeof al);
    dev_upload(r->d_dtb_tbl, dt, sizeof dt);
  }
  ALLOC(r->acc, (size_t)32 * (173824 + 256 * 3) * 4);
  ALLOC(r->cnt, 4096 * 4);
  dev_memset(r->cnt, 0, 4096 * 4);
  // the attention's partials: a slot for each segment of each (sequence, KV head), maxr rows of 256 fp16 (a batched step: BMAX sequences of 16 rows; a verify chunk: one of 128)
  ALLOC(r->po, (size_t)BMAX * 4 * ATT_NSEG * 16 * 256 * 2);
  ALLOC(r->pm, (size_t)BMAX * 4 * ATT_NSEG * 16 * 4);
  ALLOC(r->pl, (size_t)BMAX * 4 * ATT_NSEG * 16 * 4);
  if (score) {
    const lin *l = &r->head;
    ALLOC(r->wlm, (size_t)l->N * 5120);
    if (op_tq_dequant(l->words, r->wlm, l->K, rd->mad[0], rd->mad[1], l->nb, l->k, MODEL_L)) {
      snprintf(r->err, sizeof r->err, "lm_head dequant: %s", dev_error());
      goto bad;
    }
    ALLOC(r->Y, (size_t)SCORE_BLOCK * V_REAL_ROWS * 2);
  }
  // the vision tower (vision.red), for the requests' images; not for a scoring run
  if (!score && red_find(rd, "vision.pos_embed.weight")) {
    char why[256];
    if (vision_bind(&r->vis, rd, w, MODEL_HIDDEN, why, sizeof why)) {
      snprintf(r->err, sizeof r->err, "%s", why);
      goto bad;
    }
    r->vision = 1;
  }
  {   // one warm-up decode step so that every kernel is loaded before a step is recorded (prefill resets the states it touches)
    int cu[5] = {0, 0, 0, 1, 0};
    dev_upload(CUR(r)->d.s_dev, cu, 20);
    if (step_enqueue(r)) goto bad;
  }
  if (dev_sync()) { snprintf(r->err, sizeof r->err, "%s", dev_error()); goto bad; }
  return r;
bad:
  snprintf(err, errn, "%s", r->err);
  run_free(r);
  return NULL;
}

// ---------------------------------------------------------------------------------------------------- images
static void vis_drop(run *r) {
  for (int i = 0; i < RUN_IMAGES; i++) {
    free(r->vis_feat[i]);
    r->vis_feat[i] = NULL;
  }
}

// The RoPE table's row of position pos, past every image of session x: what a decode, verify or batched row turns by
static int rope_at(const session *x, int pos) {
  int thw[3];
  vis_position(x->img, x->nimg, pos, thw);
  return thw[0];
}

// The tower's output of one image of the next prefill, into host memory (the device holds one image's at a time, and nothing between requests)
static int vis_features(run *r, int i) {
  const run_image *m = &r->pimg[i];
  const size_t bytes = (size_t)m->gh * m->gw * MODEL_HIDDEN * 2;
  float *px = vis_patches(m->rgb, 2 * m->gh, 2 * m->gw);
  uint16_t *out = dev_alloc(bytes);
  int rc = !px || !out || !(r->vis_feat[i] = malloc(bytes));
  rc = rc || vision_forward(&r->vis, px, 1, 2 * m->gh, 2 * m->gw, out, NULL) || dev_download(r->vis_feat[i], out, bytes);
  free(px);
  dev_free(out);
  if (rc) snprintf(r->err, sizeof r->err, "the vision tower on a %d x %d image: %s", m->gw * MODEL_IMAGE_FACTOR, m->gh * MODEL_IMAGE_FACTOR, dev_error());
  return rc ? -1 : 0;
}

void run_free(run *r) {
  if (!r) return;
  void *ps[] = {r->hmat, (void *)r->head_ids, r->wlm, r->rope, r->d_ids, r->d_pos, r->d_bt, r->d_cu, r->d_ci, r->d_su, r->d_hi, r->d_one,
                r->zero_row, r->h, r->res, r->res2, r->n, r->yall, r->big, r->xq, r->wscratch, r->sa, r->ba, r->gq, r->gk, r->gv, r->core, r->ai,
                r->gg, r->gbeta, r->q8, r->gate, r->aout, r->Y};
  for (unsigned i = 0; i < sizeof ps / sizeof *ps; i++) dev_free(ps[i]);
  dev_free(r->ck_ht); dev_free(r->d_ck); dev_free(r->d_rp);
  vis_drop(r);
  dev_host_free(r->s_host); dev_host_free(r->vin);
  for (int i = 0; i <= BMAX; i++)
    for (int j = 0; j <= BMAX; j++) dev_graph_free(r->bgraph[i][j]);
  dev_free(r->d_bslot); dev_free(r->d_bsu); dev_free(r->d_bcu); dev_free(r->d_bscu); dev_free(r->d_bn); dev_free(r->d_bvbt); dev_free(r->d_bsamp); dev_free(r->d_bconv);
  dev_free(r->pssv); dev_free(r->qa); dev_free(r->qb); dev_free(r->qc); dev_free(r->spec_cv); dev_free(r->spec_xin); dev_free(r->spec_ba); dev_free(r->Yv); dev_free(r->d_vn); dev_free(r->d_vam); dev_free(r->d_alog_tbl); dev_free(r->d_dtb_tbl);
  dev_free(r->pss); dev_free(r->bay); dev_free(r->cvo); dev_free(r->Yd); dev_free(r->acc); dev_free(r->cnt); dev_free(r->po); dev_free(r->pm); dev_free(r->pl);;
  for (int i = 0; i < ATTN_LAYERS; i++) dev_free(r->kv[i]);
  dr_free(r);
  for (int i = 0; r->sess && i < r->nsess; i++) {
    session *x = &r->sess[i];
    dev_free(x->ck_conv);
    dev_free(x->ck_ssm);
    dstate_free(&x->d);
    for (int l = 0; l < DRF_LAYERS; l++) dev_free(x->dr_ring[l]);
  }
  run_base_free((run_base *)r);
  free(r->sess);
  free(r->tok);
  free(r);
}



// debug hook: residual stream of row `row` after layer l (h + res), into r->dbg
static void dbg_dump(run *r, int l, const uint16_t *res, const uint16_t *h, int row) {
  if (!r->dbg) return;
  uint16_t a[5120], b[5120];
  dev_sync();
  dev_download(a, res + (size_t)row * 5120, sizeof a);
  dev_download(b, h + (size_t)row * 5120, sizeof b);
  for (int i = 0; i < 5120; i++) {
    uint32_t ua = (uint32_t)a[i] << 16, ub = (uint32_t)b[i] << 16;
    float fa, fb;
    memcpy(&fa, &ua, 4);
    memcpy(&fb, &ub, 4);
    r->dbg[(size_t)l * 5120 + i] = fa + fb;
  }
}

// ---------------------------------------------------------------------------------------------------- prefill
static const float HS = 0.08838834764831845f;   // 128 ^ -0.5: the rotation's scale (a C float)

// rotation + int8 quantisation of x [M, K] into r->xq / r->sa; gm selects the prologue (see ops.h op_rotq)
static int quant(run *r, const uint16_t *x, long ldx, const float *d, int M, int K, int gm, const uint16_t *z, long ldz, int zgrp,
                 int zgst, const uint16_t *nw, uint16_t *rout, uint16_t *xno) {
  CK(op_rotq(x, ldx, d, HS, r->xq, r->sa, M, K, gm ? z : NULL, ldz, zgrp, zgst, gm, nw, 1e-6f, rout, xno));
  return 0;
}

// out [M, N] (row stride ldo) = dequantised weight x quantised input
static int gemm(run *r, const lin *l, int M, uint16_t *out, int ldo, int silu) {
  if ((size_t)l->N * l->K > (size_t)34816 * 5120) { snprintf(r->err, sizeof r->err, "weight larger than the dequantisation scratch"); return -1; }
  CK(op_tq_dequant(l->words, r->wscratch, l->K, r->red->mad[0], r->red->mad[1], l->nb, l->k, MODEL_L));
  CK((silu ? op_mm_i8_silu : op_mm_i8)(r->xq, r->wscratch, r->sa, l->scale, out, M, l->N, l->K, ldo));
  return 0;
}

static int gdn_prefill(run *r, int l, int T, int S) {   // S: tokens of earlier chunks (their conv / recurrent state is the initial state)
  const layer *y = &r->L[l];
  uint16_t *qkvz = r->big;
  CK(gemm(r, &y->qkvz, T, qkvz, 16384, 0));
  CK(op_lin(&(LinArgs){.x = r->n, .w = y->in_ba.w, .s = y->in_ba.s, .y = r->ba, .ldx = 5120, .ldw = 5120, .ldy = 96, .M = T, .N = 96, .K = 5120, .ybf16 = 1}));
  GCArgs gc = {qkvz, 16384, y->conv_w, NULL, CUR(r)->d.conv_state[l - l / 4], (long)CONV_DIM * 3, 3, 1, r->d_ci, r->d_hi, r->d_cu, r->ba + 48, 96,
               r->ba, 96, y->a_log, y->dt_bias, r->gq, r->gk, r->gv, r->gg, r->gbeta, T, 1, 16, 48, NULL_ID, -1, 0};
  CK(op_gdn_conv(&gc, 32));
  CSArgs cs = {qkvz, 16384, CUR(r)->d.conv_state[l - l / 4], (long)CONV_DIM * 3, 3, 1, r->d_ci, r->d_hi, r->d_cu, CONV_DIM, 1, 1, 1, 1, NULL_ID, -1};
  CK(op_conv_state(&cs));
  CK(op_gdn_cumsum(r->gg, T, 48));
  GKArgs gk = {r->gk, r->gbeta, r->gg, r->ai, NULL, NULL, T, 48, 16, 0};
  CK(op_gdn_kkt(&gk, (T + 63) / 64));
  uint16_t *ssm = CUR(r)->d.ssm_state[l - l / 4];   // the scan reads its initial state from it and writes the final state back in place
  GSArgs gs = {r->gq, r->gk, r->gv, r->gg, r->gbeta, r->ai, r->core, S ? ssm : NULL, ssm, NULL, r->d_ck, r->d_ck + CK_EMIT,
               r->ck_ht, HS, T, 48, 16, S > 0, 1, r->em_n, 0};
  CK(op_gdn_scan(&gs, 1));
  const int gi = l - l / 4;
  for (int i = 0; i < r->em_n; i++) {   // checkpoints inside this chunk: the state before chunk c, fp16 like a chunk boundary leaves it; the conv window ends at e
    const size_t slot = (size_t)r->em_slot[i];
    CK(dev_copy(CUR(r)->ck_ssm + (slot * GDN_LAYERS + (size_t)gi) * STATE_ELEMS, r->ck_ht + (size_t)i * STATE_ELEMS, (size_t)STATE_ELEMS * 2));
    CSArgs ck = cs;
    ck.cs = CUR(r)->ck_conv + (slot * GDN_LAYERS + (size_t)gi) * CONV_DIM * 3;
    ck.cu = r->d_ck + 2 * CK_EMIT + 2 * i;
    CK(op_conv_state(&ck));
  }
  // gated RMSNorm (per 128-column head) with the z gate, then the output projection
  CK(quant(r, r->core, 6144, y->out.dsg, T, 6144, 4, qkvz + CONV_DIM, 16384, 6144, 6144, y->gnorm, NULL, NULL));
  CK(gemm(r, &y->out, T, r->h, 5120, 0));
  return 0;
}

static int attn_prefill(run *r, int l, int T, int S) {
  const layer *y = &r->L[l];
  uint8_t *kv = r->kv[l / 4];
  uint16_t *qkv = r->big;
  CK(gemm(r, &y->qkv, T, qkv, 14336, 0));
  KV_STRIDES;
  QKArgs qk = {qkv, qkv + 12288, qkv + 13312, r->q8, r->gate, y->qn, y->kn, r->rope, r->d_rp, r->d_pos, r->d_bt, kv, kv + MODEL_HEAD_DIM, r->d_one,
               r->d_one, r->d_one, 14336, 14336, 14336, 6144, 6144, 64, 1, block_st, page_st, head_st, PAGE, PAGE_SHIFT, 24, 4, 256, 64, 32,
               1, 1e-6f, 1.0f};
  CK(op_qk_rope_cache(&qk, T));
  APArgs ap = {r->q8, 6144, 256, kv, kv + MODEL_HEAD_DIM, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, 6144, 256, r->d_cu,
               r->d_su, r->d_bt, KV_BLOCKS, r->d_one, r->d_one, r->d_one, 0.0625f, 6, PAGE, (T + 127) / 128, NULL, 0, 0, NULL, 0, 0, 0, 0};
  (void)S;
  CK(op_attn_prefill(&ap, 24, 1, 8, 2, 256));
  // output gate (sigmoid) on the attention output, then o_proj
  CK(quant(r, r->aout, 6144, y->o.dsg, T, 6144, 1, r->gate, 6144, 6144, 6144, NULL, NULL, NULL));
  CK(gemm(r, &y->o, T, r->h, 5120, 0));
  return 0;
}

// One chunk: tokens [S, S + T) of the prompt, with the conv / recurrent state and the KV cache of tokens [0, S) already in place.
// tokens: the chunk's rows, at [S, S + T)
static int prefill_chunk(run *r, const int32_t *tokens, int S, int T, int last) {
  {
    int64_t *ids = malloc((size_t)T * 8);
    int *pos = malloc((size_t)T * 4);
    for (int i = 0; i < T; i++) { ids[i] = tokens[i]; pos[i] = S + i; }
    int cu[2] = {0, T}, su = S + T;
    uint8_t hi = S > 0;
    dev_upload(r->d_ids, ids, (size_t)T * 8);
    dev_upload(r->d_pos, pos, (size_t)T * 4);
    dev_upload(r->d_cu, cu, 8);
    dev_upload(r->d_su, &su, 4);
    dev_upload(r->d_hi, &hi, 1);
    free(ids);
    free(pos);
  }
  {
    int rp[PREFILL_CHUNK];
    if (vis_rope_rows(r->rope, MODEL_ROPE_DIM, MODEL_MAX_CTX, CUR(r)->img, CUR(r)->nimg, S, T, rp, NULL) || dev_upload(r->d_rp, rp, (size_t)T * 4)) {
      snprintf(r->err, sizeof r->err, "the positions of a chunk: %s", dev_error());
      return -1;
    }
  }
  {   // checkpoints inside this chunk (the others, at the chunk's end, are copied by run_prefill)
    int ck[4 * CK_EMIT] = {0};
    r->em_n = 0;
    for (int w = 0; w < r->want_n; w++) {
      const int p = r->want_pos[w];
      if (p <= S || p >= S + T) continue;
      if ((p - S) % 64 || r->em_n == CK_EMIT) {
        snprintf(r->err, sizeof r->err, "checkpoint at %d: not on the 64-token grid of its chunk, or more than %d in one chunk", p, CK_EMIT);
        return -1;
      }
      const int i = r->em_n++;
      r->em_e[i] = p - S;
      r->em_slot[i] = r->want_slot[w];
      ck[i] = (p - S) / 64;
      ck[CK_EMIT + i] = i;
      ck[2 * CK_EMIT + 2 * i + 1] = p - S;
    }
    if (r->em_n) CK(dev_upload(r->d_ck, ck, sizeof ck));
  }
  CK(op_tq_embed(r->d_ids, r->emb_words, r->emb_gs, r->hmat, r->h, r->emb_V, T, 5120, 8 * r->emb_k, r->emb_k, MODEL_L, r->red->mad[0], r->red->mad[1]));
  for (int i = 0; i < CUR(r)->nimg; i++) {   // the tower's features in place of the pads' embeddings
    const run_image *m = &CUR(r)->img[i];
    const int a = m->at > S ? m->at : S, b = m->at + m->gh * m->gw < S + T ? m->at + m->gh * m->gw : S + T;
    if (a >= b || !r->vis_feat[i]) continue;
    CK(dev_upload_async(r->h + (size_t)(a - S) * MODEL_HIDDEN, r->vis_feat[i] + (size_t)(a - m->at) * MODEL_HIDDEN, (size_t)(b - a) * MODEL_HIDDEN * 2));
  }
  uint16_t *res = r->res, *res2 = r->res2;
  for (int l = 0; l < MODEL_LAYERS; l++) {
    const layer *y = &r->L[l];
    const int gdn = model_layer_kind(l) == LAYER_GDN;
    // input norm: x = layer input, residual = previous residual (zero for layer 0); new residual to res2, normed row to n (GDN: the
    // in_proj_ba input) and quantised into xq / sa
    CK(quant(r, r->h, 5120, NULL, T, 5120, 3, l ? res : r->zero_row, l ? 5120 : 0, 5120, 5120, y->in_ln, res2, gdn ? r->n : NULL));
    { uint16_t *t = res; res = res2; res2 = t; }
    if (r->dr_on && l >= 6 && (l - 6) % 14 == 0 && l <= 62) {   // res is now the residual stream after layer l - 1: one of the drafter's aux states
      const int lo = S > r->dr_from ? S : r->dr_from;
      if (lo < S + T) {
        DPutArgs pu = {res + (size_t)(lo - S) * 5120, r->dr_auxp + (size_t)(lo - r->dr_from) * MODEL_DRAFT_AUX, MODEL_DRAFT_AUX, (l - 6) / 14, S + T - lo};
        CK(op_drf_put(&pu));
      }
    }
    CK(gdn ? gdn_prefill(r, l, T, S) : attn_prefill(r, l, T, S));
    CK(quant(r, r->h, 5120, NULL, T, 5120, 3, res, 5120, 5120, 5120, y->post_ln, res2, NULL));
    { uint16_t *t = res; res = res2; res2 = t; }
    uint16_t *gu = r->big;
    CK(gemm(r, &y->gate_up, T, gu, 17408, 1));   // silu(gate) * up, in the GEMM's epilogue
    CK(quant(r, gu, 17408, NULL, T, 17408, 0, NULL, 0, 17408, 17408, NULL, NULL, NULL));
    CK(gemm(r, &y->down, T, r->h, 5120, 0));
    dbg_dump(r, l, res, r->h, T - 1);
  }
  if (last || r->score) CK(quant(r, r->h, 5120, NULL, T, 5120, 3, res, 5120, 5120, 5120, r->final_norm, res2, r->n));   // lm_head input of every row of the chunk
  if (r->score) CK(dev_copy(r->yall + (size_t)S * 5120, r->n, (size_t)T * 5120 * 2));
  CK(dev_sync());
  return 0;
}

// ---------------------------------------------------------------------------------------------------- sessions and the KV page pool
// Pages for `tokens` tokens of session x; the device block table is the current session's, so x's entries go up only when it is.
static int kv_ensure_session(run *r, session *x, long tokens) {
  const long need = (tokens + PAGE - 1) / PAGE;
  if (need <= x->pages.ndev) return 0;
  if (need > KV_BLOCKS) { snprintf(r->err, sizeof r->err, "KV: %ld tokens are past the %d-token context", tokens, MODEL_MAX_CTX); return -1; }
  while (x->pages.ndev < need) {
    const int pg = kvpool_page(&r->pool, &x->pages);
    if (pg == -1) snprintf(r->err, sizeof r->err, "KV pool exhausted: %ld tokens need %ld pages of %d tokens, the pool has %d", tokens, need, PAGE, r->pool.pages);
    if (pg < 0) return -1;
    x->pages.dev[x->pages.ndev] = pg;
    if (x == CUR(r) && dev_upload(r->d_bt + x->pages.ndev, &pg, 4)) { snprintf(r->err, sizeof r->err, "KV block table: %s", dev_error()); return -1; }
    x->pages.ndev++;
  }
  return 0;
}
static int kv_ensure(run *r, long tokens) { return kv_ensure_session(r, CUR(r), tokens); }

// The engine's hooks (engine/model_ops.h). A session change moves nothing: every field is read through the current session; select only points the device block table at its pages.
static int bundle_load(run *r);
static int select_op(void *m, msess *from, msess *to) {
  run *r = m;
  (void)from;
  r->dr_cap = 0;   // a pending drafter capture belongs to the session that prefilled
  r->want_n = 0;
  CK(dev_upload(r->d_bt, ((session *)to)->pages.dev, KV_BLOCKS * sizeof(int)));
  return 0;
}
// ---- the host tier (engine/tier.c keeps the images; these are the bytes)
// An image is the session: a header with the drafter's range, then the KV pages of x->n positions, the live recurrent state, the checkpoints held and the drafter's rows.
static size_t image_xfer(const run *r, const session *x, uint8_t *h, int up) {
  image_io io = {h, 2 * sizeof(int), up};
  for (int l = 0; l < ATTN_LAYERS; l++)
    if (image_pages(&io, r->kv[l], KV_BLOCK_BYTES, &x->pages, (x->n + PAGE - 1) / PAGE)) return (size_t)-1;
  if (image_move(&io, x->d.ssm_arena, GDN_LAYERS * SSM_BYTES) || image_move(&io, x->d.conv_arena, GDN_LAYERS * CONV_BYTES)) return (size_t)-1;
  for (int s = 0; s < r->ck_n; s++)
    if (x->ck.pos[s] >= 0 && (image_move(&io, x->ck_ssm + (size_t)s * GDN_LAYERS * STATE_ELEMS, GDN_LAYERS * SSM_BYTES) ||
                              image_move(&io, x->ck_conv + (size_t)s * GDN_LAYERS * CONV_DIM * 3, GDN_LAYERS * CONV_BYTES)))
      return (size_t)-1;
  if (r->dr_on && image_rings(&io, x->dr_ring, DRF_LAYERS, MODEL_DRAFT_KV_HEADS, x->dr_hi)) return (size_t)-1;
  return io.off;
}
static size_t image_out_op(void *m, msess *s, uint8_t *h) {
  const session *x = (session *)s;
  if (h) memcpy(h, (const int[2]){x->dr_lo, x->dr_hi}, 2 * sizeof(int));
  return image_xfer(m, x, h, 0);
}
static int image_in_op(void *m, msess *s, const uint8_t *h) {
  run *r = m;
  session *x = (session *)s;
  int dr[2];
  memcpy(dr, h, sizeof dr);
  x->dr_lo = dr[0];
  x->dr_hi = dr[1];
  if (kv_ensure_session(r, x, x->n)) return -1;
  if (image_xfer(r, x, (uint8_t *)h, 1) == (size_t)-1) { snprintf(r->err, sizeof r->err, "KV restore: %s", dev_error()); return -1; }
  return 0;
}
// What the session forgets besides the engine's part: the drafter's range, the drafted loop, the live state.
static int rewind_op(void *m, msess *s, int pos) {
  session *x = (session *)s;
  (void)m, (void)pos;
  x->dr_lo = x->dr_hi = x->dr_plo = 0;
  x->spec_on = 0;
  x->stale = 1;
  return 0;
}
// Sampling for the device chain (run_greedy_*) and the drafted steps lives in one shared device buffer, made from the session's host copy when its turn comes.
static int sampling_op(void *m, msess *s) {
  run *r = m;
  (void)s;
  CK(bundle_load(r));
  CK(dev_upload(CUR(r)->d.d_samp, &CUR(r)->sp, sizeof CUR(r)->sp));
  return 0;
}
static int greedy_op(void *m, msess *s, int32_t token, int pos) {
  run *r = m;
  (void)s;
  if (pos < 1 || pos >= MODEL_MAX_CTX || token < 0 || token >= (int)r->emb_V) { snprintf(r->err, sizeof r->err, "bad decode start (pos %d, token %d)", pos, token); return -1; }
  if (kv_ensure(r, pos + 1)) return -1;
  CK(bundle_load(r));
  const int64_t id = token;
  memcpy(r->s_host, &id, 8);
  r->s_host[2] = pos;
  r->s_host[3] = pos + 1;
  r->s_host[4] = 0;
  r->s_host[5] = 1;
  r->s_host[6] = rope_at(CUR(r), pos);
  CK(dev_upload_async(CUR(r)->d.s_dev, r->s_host, 28));
  return 0;
}


// ---------------------------------------------------------------------------------------------------- the decode loop on the device
// A new request on the current session: no decode loop yet, and its device inputs hold nothing of this request.
static void request_reset(run *r) {
  CUR(r)->spec_on = 0;
  CUR(r)->gon = 0;
  CUR(r)->stale = 1;
}

// The session's device inputs of a decode loop (d_samp, the greedy chain's s_dev) are made from the host's copies when a step of another kind
// (run_step, a verify, a batched step) or a new request replaced them.
static int bundle_load(run *r) {
  if (!CUR(r)->stale) return 0;
  CK(dev_upload(CUR(r)->d.d_samp, &CUR(r)->sp, sizeof CUR(r)->sp));
  if (CUR(r)->gon) {
    const int64_t id = CUR(r)->gnext;
    memcpy(r->s_host, &id, 8);
    r->s_host[2] = CUR(r)->gpos;
    r->s_host[3] = CUR(r)->gpos + 1;
    r->s_host[4] = 0;
    r->s_host[5] = 1;
    r->s_host[6] = rope_at(CUR(r), CUR(r)->gpos);
    CK(dev_upload_async(CUR(r)->d.s_dev, r->s_host, 28));
  }
  CUR(r)->stale = 0;
  return 0;
}

// The prefill's hooks (engine/prefill.c). A chunk saves the landmarks inside it itself (em_*); the engine saves those at its end.
static int forward_op(void *m, msess *s, const int32_t *tok, int n, int pos0, int next, unsigned flags) {
  run *r = m;
  (void)s, (void)next;
  r->chunk_start = pos0;
  return prefill_chunk(r, tok, pos0, n, flags & MF_LAST);   // (the message is prefill_chunk's own)
}
static int state_reset_op(void *m, msess *s) { (void)m, (void)s; return 0; }   // a chunk at position 0 starts the scan from zero
static int state_save_op(void *m, msess *s, int slot) {
  run *r = m;
  (void)s;
  CK(dev_copy(CUR(r)->ck_ssm + (size_t)slot * GDN_LAYERS * STATE_ELEMS, CUR(r)->d.ssm_arena, GDN_LAYERS * SSM_BYTES));
  CK(dev_copy(CUR(r)->ck_conv + (size_t)slot * GDN_LAYERS * CONV_DIM * 3, CUR(r)->d.conv_arena, GDN_LAYERS * CONV_BYTES));
  return 0;
}
static int state_load_op(void *m, msess *s, int slot) {
  run *r = m;
  (void)s;
  if (dev_copy(CUR(r)->d.ssm_arena, CUR(r)->ck_ssm + (size_t)slot * GDN_LAYERS * STATE_ELEMS, GDN_LAYERS * SSM_BYTES) ||
      dev_copy(CUR(r)->d.conv_arena, CUR(r)->ck_conv + (size_t)slot * GDN_LAYERS * CONV_DIM * 3, GDN_LAYERS * CONV_BYTES)) {
    snprintf(r->err, sizeof r->err, "restoring a checkpoint: %s", dev_error());
    return -1;
  }
  return 0;
}
static int prefill_begin_op(void *m, msess *s, const int32_t *tokens, int n, int p) {
  run *r = m;
  (void)s;
  if (n > r->max_ctx - 1) {
    snprintf(r->err, sizeof r->err, "prompt of %d tokens: 1..%d are supported", n, r->max_ctx - 1);
    return -1;
  }
  for (int i = 0; i < n; i++)
    if (tokens[i] < 0 || tokens[i] >= (int)r->emb_V) {
      snprintf(r->err, sizeof r->err, "token id %d out of range", tokens[i]);
      return -1;
    }
  for (int i = 0, end = 0; i < r->npimg; i++) {
    const run_image *v = &r->pimg[i];
    if (v->gh < 1 || v->gw < 1 || v->at < end || (long)v->at + (long)v->gh * v->gw > n || (v->at + v->gh * v->gw > p && !v->rgb)) {
      snprintf(r->err, sizeof r->err, "image %d of the prompt does not fit its tokens", i);
      return -1;
    }
    end = v->at + v->gh * v->gw;
    // a picture too large for the free memory refuses its own request: the tower has freed what it took, and nothing else was touched yet
    if (end > p && vis_features(r, i)) { vis_drop(r); return dev_sync() ? -1 : 1; }
  }
  if (kv_ensure(r, n)) { vis_drop(r); return -1; }
  request_reset(r);
  r->dr_cap = 0;
  if (r->dr_on) r->dr_from = n - DR_CTX > p ? n - DR_CTX : p;
  r->T = n;   // the head reads the last chunk's hidden rows, the scorer those of every chunk
  if (r->score && n > r->yall_cap) {
    dev_free(r->yall);
    r->yall_cap = 0;
    if (!(r->yall = dev_alloc((size_t)n * 5120 * 2))) { snprintf(r->err, sizeof r->err, "scoring rows: %s", dev_error()); return -1; }
    r->yall_cap = n;
  }
  r->yall_from = p;
  free(r->tok);
  r->tok = malloc((size_t)n * 4);
  if (!r->tok) { snprintf(r->err, sizeof r->err, "out of memory"); return -1; }
  memcpy(r->tok, tokens, (size_t)n * 4);
  r->chunk_start = p;
  return 0;
}
static int prefill_end_op(void *m, msess *s, int n, int p, int rc) {
  run *r = m;
  (void)s;
  if (rc) dev_sync();   // a queued image upload reads vis_feat
  vis_drop(r);
  if (rc) return 0;
  CK(dev_sync());
  if (r->dr_on) {   // the drafter's ring: positions from p on change; the rows [dr_from, n) are ingested by run_spec_begin (the capture waits in dr_auxp)
    if (CUR(r)->dr_lo < CUR(r)->dr_hi + DRF_BLOCK - DRF_RING) CUR(r)->dr_lo = CUR(r)->dr_hi + DRF_BLOCK - DRF_RING;   // overwritten rows: a rewind must not bring them back
    const int keep = CUR(r)->dr_hi >= p && CUR(r)->dr_lo <= p && r->dr_from == p;   // the old rows below p are all there and join the new ones without a gap
    CUR(r)->dr_plo = keep ? (CUR(r)->dr_lo > n - DRF_RING ? CUR(r)->dr_lo : n - DRF_RING) : r->dr_from;
    if (CUR(r)->dr_hi > p) CUR(r)->dr_hi = p;
    if (CUR(r)->dr_lo > CUR(r)->dr_hi) CUR(r)->dr_lo = CUR(r)->dr_hi;
    r->dr_cap = 1;
  }
  return 0;
}

static int batch_forward_op(void *m, const int *sid, int ns, const int *cnt, int32_t (*rows)[SPEC_ROWS_MAX], int32_t (*pick)[SPEC_ROWS_MAX]);
static int batch_commit_op(void *m, const int *sid, int ns, const int *acc);
static int spec_begin_op(void *m, msess *s, int32_t first);
static int draft_op(void *m, msess *s, int32_t anchor, int pos);
static int draft_batch_op(void *m, const int *sid, int n, int nd);
static int draft_ingest_op(void *m, msess *s, int pos, int n, int M, const int32_t *tok);
static int step_op(void *m, msess *s, int32_t token, int pos, float *logits);
static int greedy_step_op(void *m, msess *s, int32_t *next);
static int verify_op(void *m, msess *s, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax);
static int verify_commit_op(void *m, msess *s, int n);
static int score_rows_op(void *m, msess *s, int from);
static int score_logits_op(void *m, msess *s, int from, int R, const uint16_t **logits, const int **ids, int *vocab);
static int logits_last_op(void *m, msess *s, float *logits);
static int append_op(void *m, msess *s, const int32_t *tokens, int k);
const model_ops model = {.step = step_op, .greedy_step = greedy_step_op, .verify = verify_op, .verify_commit = verify_commit_op, .score_rows = score_rows_op, .score_logits = score_logits_op, .logits_last = logits_last_op, .append = append_op, .spec_begin = spec_begin_op, .draft = draft_op, .draft_batch = draft_batch_op, .draft_ingest = draft_ingest_op, .batch_forward = batch_forward_op, .batch_commit = batch_commit_op, .forward = forward_op, .state_reset = state_reset_op, .state_save = state_save_op, .state_load = state_load_op, .prefill_begin = prefill_begin_op,
                         .prefill_end = prefill_end_op, .select = select_op, .image_out = image_out_op, .image_in = image_in_op, .rewind = rewind_op, .sampling = sampling_op, .greedy = greedy_op};

static int append_tokens(run *r, session *x, const int32_t *tokens, int k) {
  if (x->n + k > MODEL_MAX_CTX) { snprintf(r->err, sizeof r->err, "cache: past the context limit"); return -1; }
  memcpy(x->tok + x->n, tokens, (size_t)k * 4);
  x->n += k;
  return 0;
}
static int append_op(void *m, msess *s, const int32_t *tokens, int k) {
  (void)s;
  return append_tokens(m, CUR((run *)m), tokens, k);
}



int run_ckpt_read(run *r, int slot, int *pos, uint16_t *ssm, uint16_t *conv) {
  if (slot < 0 || slot >= r->ck_n) { snprintf(r->err, sizeof r->err, "no checkpoint slot %d", slot); return -1; }
  *pos = CUR(r)->ck.pos[slot];
  CK(dev_download(ssm, CUR(r)->ck_ssm + (size_t)slot * GDN_LAYERS * STATE_ELEMS, GDN_LAYERS * SSM_BYTES));
  CK(dev_download(conv, CUR(r)->ck_conv + (size_t)slot * GDN_LAYERS * CONV_DIM * 3, GDN_LAYERS * CONV_BYTES));
  return 0;
}

int run_state_read(run *r, uint16_t *ssm, uint16_t *conv) {
  CK(dev_download(ssm, CUR(r)->d.ssm_arena, GDN_LAYERS * SSM_BYTES));
  CK(dev_download(conv, CUR(r)->d.conv_arena, GDN_LAYERS * CONV_BYTES));
  return 0;
}

// ---------------------------------------------------------------------------------------------------- decode (one token)
// K-slice count of the M = 1 GEMV, keyed on the MERGED weight's row blocks (the slice width is part of the numerics)
static int rx_splits(int nb, int K, int k) {
  if (nb <= 32) return k >= 4 ? 4 : 6;
  return K > 8192 ? 12 : (k >= 4 && nb <= 64) ? 6 : 8;
}

// y [N] = lin(x [K]) with the prologue `gated` (0 plain, 1 silu(gate) * up on x = [gate | up], 2 gated RMSNorm, 3 sigmoid gate, 4 residual
// add + RMSNorm); nb_merged: row blocks of the module this weight belongs to
static int rx(run *r, const lin *l, int nb_merged, const uint16_t *x, const float *d, int gated, const uint16_t *z, const uint16_t *nw,
              int zgrp, int zgst, uint16_t *rout, const wt *bw, int nba, uint16_t *bay, uint16_t *y, const uint16_t *pres, float *pss,
              const float *pssin, const rx_conv *cv) {
  CK(op_rxf(x, d, l->words, l->scale, r->acc, r->cnt, y, l->N, l->K, l->k, rx_splits(nb_merged, l->K, l->k),
            r->red->mad[0], r->red->mad[1], gated, z, nw, 1e-6f, zgrp, zgst, rout, bw ? bw->w : NULL, bw ? bw->s : NULL, nba, bay, pres, pss, pssin, pssin ? 20 : 0, cv));
  return 0;
}

static int decode_layer(run *r, int l, int pos, const uint16_t *zin, uint16_t *rout, const float *pssin) {
  const layer *y = &r->L[l];
  uint16_t *qkv = r->big;
  if (model_layer_kind(l) == LAYER_GDN) {
    const int gi = l - l / 4;
    const rx_conv cv = {CUR(r)->d.conv_state[gi], y->conv_w, r->cvo, CONV_DIM};
    CK(rx(r, &y->qkvz, 64, r->h, NULL, 4, zin, y->in_ln, 0, 0, rout, &y->in_ba, 96, r->bay, qkv, NULL, NULL, pssin, &cv));
    CK(op_gdn_decode(r->cvo, r->bay, y->a_log, y->dt_bias, CUR(r)->d.ssm_state[gi], r->core));
    CK(rx(r, &y->out, 20, r->core, y->out.dsg, 2, qkv + CONV_DIM, y->gnorm, 0, 0, NULL, NULL, 0, NULL, r->h, rout, r->pss, NULL, NULL));
  } else {
    uint8_t *kv = r->kv[l / 4];
    CK(rx(r, &y->qkv, 56, r->h, NULL, 4, zin, y->in_ln, 0, 0, rout, NULL, 0, NULL, qkv, NULL, NULL, pssin, NULL));
    KV_STRIDES;
    QKArgs qk = {qkv, qkv + 12288, qkv + 13312, r->q8, r->gate, y->qn, y->kn, r->rope, CUR(r)->d.s_dev + 6, CUR(r)->d.s_dev + 2, r->d_bt, kv, kv + MODEL_HEAD_DIM, r->d_one,
                 r->d_one, r->d_one, 14336, 14336, 14336, 6144, 6144, 64, 1, block_st, page_st, head_st, PAGE, PAGE_SHIFT, 24, 4, 256, 64, 32,
                 1, 1e-6f, 1.0f};
    CK(op_qk_rope_cache(&qk, 1));
    AVArgs av = {r->q8, 6144, 256, kv, kv + MODEL_HEAD_DIM, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, 6144, 256, CUR(r)->d.s_dev + 4,
                 CUR(r)->d.s_dev + 3, r->d_bt, KV_BLOCKS, r->d_one, r->d_one, r->d_one, 0.0625f, r->po, r->pm, r->pl, 8, 6, PAGE, 128, NULL, 0, 0, NULL, 0, 0, 0, ATT_NSEG, ATT_SEG};
    CK(op_attn_verify(&av, 4, 1, 1, 256));
    CK(rx(r, &y->o, 20, r->aout, y->o.dsg, 3, r->gate, NULL, 6144, 6144, NULL, NULL, 0, NULL, r->h, rout, r->pss, NULL, NULL));
  }
  (void)pos;
  return 0;
}

// lm_head on a final-norm row (device, bf16 [5120]): the stacked-order logits row lands in r->Yd
static int head_enqueue(run *r, const uint16_t *hn) {
  const lin *l = &r->head;
  CK(op_tq_gemv(hn, NULL, l->words, l->scale, r->acc, r->cnt, r->Yd, l->N, 5120, l->k, rx_splits(l->nb, 5120, l->k), r->red->mad[0], r->red->mad[1], 0));
  return 0;
}

// r->Yd to the host in token order (fp32 [V])
static int head_download(run *r, float *logits) {
  uint16_t *y = malloc((size_t)V_REAL_ROWS * 2);
  CK(dev_download(y, r->Yd, (size_t)V_REAL_ROWS * 2));
  for (int i = 0; i < V_REAL_ROWS; i++) {
    const uint32_t u = (uint32_t)y[i] << 16;
    float f;
    memcpy(&f, &u, 4);
    logits[i] = f;
  }
  free(y);
  return 0;
}

static int head_logits(run *r, const uint16_t *hn, float *logits) {
  CK(head_enqueue(r, hn));
  return logits ? head_download(r, logits) : 0;
}

static int logits_last_op(void *m, msess *s, float *logits) {
  run *r = m;
  (void)s; return head_logits(r, r->n + (size_t)(r->T - 1 - r->chunk_start) * 5120, logits); }

// every launch of one decode step; the token, position and sequence length come from CUR(r)->d.s_dev
static int step_enqueue(run *r) {
  CK(op_tq_embed((const int64_t *)CUR(r)->d.s_dev, r->emb_words, r->emb_gs, r->hmat, r->h, r->emb_V, 1, 5120, 8 * r->emb_k, r->emb_k, MODEL_L, r->red->mad[0], r->red->mad[1]));
  uint16_t *res = r->res, *res2 = r->res2;
  for (int l = 0; l < MODEL_LAYERS; l++) {
    const layer *y = &r->L[l];
    CK(decode_layer(r, l, 0, l ? res : r->zero_row, res2, l ? r->pss : NULL));
    { uint16_t *t = res; res = res2; res2 = t; }
    uint16_t *gu = r->big;
    CK(rx(r, &y->gate_up, 136, r->h, NULL, 4, res, y->post_ln, 0, 0, res2, NULL, 0, NULL, gu, NULL, NULL, r->pss, NULL));
    { uint16_t *t = res; res = res2; res2 = t; }
    CK(rx(r, &y->down, 20, gu, NULL, 1, NULL, NULL, 0, 0, NULL, NULL, 0, NULL, r->h, res, r->pss, NULL, NULL));
    dbg_dump(r, l, res, r->h, 0);
  }
  CK(quant(r, r->h, 5120, NULL, 1, 5120, 3, res, 5120, 5120, 5120, r->final_norm, res2, r->n));
  CK(head_enqueue(r, r->n));
  CK(op_argmax_advance(r->Yd, r->head_ids, V_REAL_ROWS, MODEL_TOK_COUNT, CUR(r)->d.s_dev, CUR(r)->d.d_samp));
  return 0;
}

void run_set_graph(run *r, int on) { r->use_graph = on; }

static int step_run(run *r) {
  if (r->use_graph && !r->dbg) {
    if (!CUR(r)->d.graph) {   // first step: record the launches (the kernels were all launched once at start-up), then run them
      CK(dev_record_begin());
      const int rc = step_enqueue(r);
      CUR(r)->d.graph = dev_record_end();
      if (rc || !CUR(r)->d.graph) { snprintf(r->err, sizeof r->err, "recording the decode step: %s", dev_error()); return -1; }
    }
    CK(dev_replay(CUR(r)->d.graph));
  } else {
    CK(step_enqueue(r));
  }
  return 0;
}

static int greedy_step_op(void *m, msess *s, int32_t *next) {
  run *r = m;
  (void)s;
  if (kv_ensure(r, (long)CUR(r)->gpos + 1)) return -1;   // the device advances the position; the host follows it to hand out the page before it is written
  CK(bundle_load(r));
  CK(step_run(r));
  CK(dev_download(next, CUR(r)->d.s_dev, 4));   // the token the step chose; the step state already holds it as the next input
  return 0;
}

static int step_op(void *m, msess *s, int32_t token, int pos, float *logits) {
  run *r = m;
  (void)s;
  if (pos < 1 || pos >= MODEL_MAX_CTX || token < 0 || token >= (int)r->emb_V) { snprintf(r->err, sizeof r->err, "bad decode step (pos %d, token %d)", pos, token); return -1; }
  if (kv_ensure(r, pos + 1)) return -1;
  const int64_t id = token;
  memcpy(r->s_host, &id, 8);
  r->s_host[2] = pos;
  r->s_host[3] = pos + 1;
  r->s_host[4] = 0;
  r->s_host[5] = 1;
  r->s_host[6] = rope_at(CUR(r), pos);
  CK(dev_upload_async(CUR(r)->d.s_dev, r->s_host, 28));
  CUR(r)->stale = 1;   // the step overwrote the greedy chain's input
  CK(step_run(r));
  return logits ? head_download(r, logits) : 0;
}

// ---------------------------------------------------------------------------------------------------- scoring
static int score_rows_op(void *m, msess *s, int from) {
  run *r = m;
  (void)s;
  if (!r->score) { snprintf(r->err, sizeof r->err, "run was not created for scoring"); return -1; }
  if (from < r->yall_from || from >= r->T - 1) {   // the hidden rows kept are those of the prefilled positions (a resumed prefill: from the resume point)
    snprintf(r->err, sizeof r->err, "score_from %d outside %d..%d (the prefill started at %d)", from, r->yall_from, r->T - 2, r->yall_from);
    return -1;
  }
  return r->T - 1 - from;
}

static int score_logits_op(void *m, msess *s, int from, int R, const uint16_t **logits, const int **ids, int *vocab) {
  run *r = m;
  (void)s;
  CK(quant(r, r->yall + (size_t)from * 5120, 5120, NULL, R, 5120, 0, NULL, 0, 1, 1, NULL, NULL, NULL));   // row p predicts token p + 1
  CK(op_mm_i8(r->xq, r->wlm, r->sa, r->head.scale, r->Y, R, r->head.N, 5120, V_REAL_ROWS));
  *logits = r->Y;
  *ids = r->head_ids;
  *vocab = V_REAL_ROWS;
  return 0;
}

// ---------------------------------------------------------------------------------------------------- drafted decode: the verify step
// M = 1..16 rows of one sequence through all layers with tq_gemm16. The GDN layers run the conv and the recurrence
// from the pre-step state and store nothing but the stash; run_verify_commit(n) replays the first n tokens into the live state.

// The rotated-input hand-offs of one call: qo = this call also writes its consumer's input (qpair: the SiluAndMul pair's), qi = it reads its own input from there.
typedef struct { uint8_t *qo; int ldqo; const uint16_t *nwo; const uint8_t *qi; int ldqi; int qpair; } g16h;

// y [M, N] = lin(x [M, K]) with the prologue `gated` (as rx, per row). The K-slice count follows the split rule for the merged module's row blocks.
static int g16(run *r, const lin *l, int M, const uint16_t *x, long ldx, const float *d, int gated, const uint16_t *z, long ldz, const uint16_t *nw,
               int zgrp, int zgst, uint16_t *rout, const wt *bw, int nba, uint16_t *bay, uint16_t *y, long ldy, const uint16_t *pres, float *pss,
               const float *pssin, const g16h *h) {
  const int nb = l->N / 256, nbx = (gated == 4 && bw && bw->w) ? (nba + 31) / 32 : 0, ne = nb + nbx, kb = l->K / 256;
  int splits = 240 / ne >= 2 ? (240 / ne < kb ? 240 / ne : kb) : (((384 + ne - 1) / ne) < kb ? ((384 + ne - 1) / ne) : kb);
  if (splits > 8) splits = 8;
  if (splits < 1) splits = 1;
  const long accn = 32L * (173824 + 256 * 3);
  int mx = (int)(accn / (16L * (l->N + 256L * nbx)));
  if (mx > 32) mx = 32;
  if (splits > mx) splits = mx;
  const int rc = op_g16f(x, (int)ldx, d, M, l->words, l->scale, r->acc, r->cnt, y, (int)ldy, l->N, l->K, l->k, splits, mx, r->red->mad[0],
                          r->red->mad[1], gated, z, (int)ldz, nw, 1e-6f, zgrp, zgst, rout, bw ? bw->w : NULL, bw ? bw->s : NULL, nba, bay, pres, 5120, pss, 32, pssin, 32, pssin ? 20 : 0, h ? h->qo : NULL, h ? h->ldqo : 0,
                          h ? h->nwo : NULL, NULL, h ? h->qi : NULL, h ? h->ldqi : 0, h ? h->qpair : 0);
  if (rc <= 0) { snprintf(r->err, sizeof r->err, "tq_gemm16 (N %d, K %d, M %d, mode %d) failed (%d) %s", l->N, l->K, M, gated, rc, dev_error()); return -1; }
  return 0;
}

static int verify_layer(run *r, int l, int M, const uint16_t *zin, long ldz, uint16_t *rout, const float *pssin) {
  const layer *y = &r->L[l];
  uint16_t *qkv = r->big;
  const g16h hin = {NULL, 0, NULL, l ? r->qb : NULL, QLD5, 0};   // layer 0 has no partial sums to take the norm scale from
  const g16h hout = {r->qa, QLD5, y->post_ln, NULL, 0, 0};
  if (model_layer_kind(l) == LAYER_GDN) {
    const size_t gi = (size_t)(l - l / 4);
    uint16_t *cv = r->spec_cv + gi * 16 * CONV_DIM, *xin = r->spec_xin + gi * 16 * CONV_DIM, *ba = r->spec_ba + gi * 16 * 96;
    if (g16(r, &y->qkvz, M, r->h, 5120, NULL, 4, zin, ldz, y->in_ln, 0, 0, rout, &y->in_ba, 96, ba, qkv, 16384, NULL, NULL, pssin, &hin)) return -1;
    CK(op_conv_spec(qkv, 16384, y->conv_w, CUR(r)->d.conv_state[gi], cv, xin, CONV_DIM, M));
    GSpArgs gs = {cv, ba, y->a_log, y->dt_bias, CUR(r)->d.ssm_state[gi], r->core, NULL, M, 0, CONV_DIM, 96, 6144, 0, 0, 0, 0, NULL, NULL};
    CK(op_gdn_spec(&gs, 1));
    if (g16(r, &y->out, M, r->core, 6144, y->out.dsg, 2, qkv + CONV_DIM, 16384, y->gnorm, 0, 0, NULL, NULL, 0, NULL, r->h, 5120, rout, r->pssv, NULL, &hout)) return -1;
  } else {
    uint8_t *kv = r->kv[l / 4];
    if (g16(r, &y->qkv, M, r->h, 5120, NULL, 4, zin, ldz, y->in_ln, 0, 0, rout, NULL, 0, NULL, qkv, 14336, NULL, NULL, pssin, &hin)) return -1;
    KV_STRIDES;
    QKArgs qk = {qkv, qkv + 12288, qkv + 13312, r->q8, r->gate, y->qn, y->kn, r->rope, r->d_rp, r->d_pos, r->d_bt, kv, kv + MODEL_HEAD_DIM, r->d_one,
                 r->d_one, r->d_one, 14336, 14336, 14336, 6144, 6144, 64, 1, block_st, page_st, head_st, PAGE, PAGE_SHIFT, 24, 4, 256, 64, 32,
                 1, 1e-6f, 1.0f};
    CK(op_qk_rope_cache(&qk, M));
    AVArgs av = {r->q8, 6144, 256, kv, kv + MODEL_HEAD_DIM, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, 6144, 256, r->d_cu,
                 r->d_su, r->d_bt, KV_BLOCKS, r->d_one, r->d_one, r->d_one, 0.0625f, r->po, r->pm, r->pl, 8, 6, PAGE, 128, NULL, 0, 0, NULL, 0, 0, 0, ATT_NSEG, ATT_SEG};
    CK(op_attn_verify(&av, 4, 1, (M * 6 + 15) / 16, 256));
    if (g16(r, &y->o, M, r->aout, 6144, y->o.dsg, 3, r->gate, 6144, NULL, 6144, 6144, NULL, NULL, 0, NULL, r->h, 5120, rout, r->pssv, NULL, &hout)) return -1;
  }
  return 0;
}

static int verify_enqueue(run *r, int M) {
  CK(op_tq_embed(r->d_ids, r->emb_words, r->emb_gs, r->hmat, r->h, r->emb_V, M, 5120, 8 * r->emb_k, r->emb_k, MODEL_L, r->red->mad[0], r->red->mad[1]));
  uint16_t *res = r->res, *res2 = r->res2;
  for (int l = 0; l < MODEL_LAYERS; l++) {
    const layer *y = &r->L[l];
    if (verify_layer(r, l, M, l ? res : r->zero_row, l ? 5120 : 0, res2, l ? r->pssv : NULL)) return -1;
    { uint16_t *t = res; res = res2; res2 = t; }
    if (r->dr_on && l >= 6 && (l - 6) % 14 == 0 && l <= 62) {   // the aux states of the M rows for the drafter's context
      DPutArgs pu = {res, r->dr_auxv, MODEL_DRAFT_AUX, (l - 6) / 14, M};
      CK(op_drf_put(&pu));
    }
    uint16_t *gu = r->big;
    const g16h hgu = {r->qc, QLD17, NULL, r->qa, QLD5, 68};
    const g16h hdn = {l < MODEL_LAYERS - 1 ? r->qb : NULL, QLD5, l < MODEL_LAYERS - 1 ? r->L[l + 1].in_ln : NULL, r->qc, QLD17, 0};
    if (g16(r, &y->gate_up, M, r->h, 5120, NULL, 4, res, 5120, y->post_ln, 0, 0, res2, NULL, 0, NULL, gu, 34816, NULL, NULL, r->pssv, &hgu)) return -1;
    { uint16_t *t = res; res = res2; res2 = t; }
    if (g16(r, &y->down, M, gu, 34816, NULL, 1, NULL, 0, NULL, 0, 0, NULL, NULL, 0, NULL, r->h, 5120, res, r->pssv, NULL, &hdn)) return -1;
  }
  CK(quant(r, r->h, 5120, NULL, M, 5120, 3, res, 5120, 5120, 5120, r->final_norm, res2, r->n));
  if (g16(r, &r->head, M, r->n, 5120, NULL, 0, NULL, 0, NULL, 1, 1, NULL, NULL, 0, NULL, r->Yv, V_REAL_ROWS, NULL, NULL, NULL, NULL)) return -1;
  CK(op_sample_rows(r->Yv, V_REAL_ROWS, r->head_ids, V_REAL_ROWS, MODEL_TOK_COUNT, r->d_vam, M, CUR(r)->d.d_samp, r->d_pos, 0));
  return 0;
}

static int commit_enqueue(run *r);

// One verify step with M rows, replayed from a recorded graph from its second run on (M <= 16: the graph per M is ~1,000 launches; replaying it removes the launch gaps).
static int verify_run(run *r, int M) {
  dev_graph **slot = &CUR(r)->d.vgraph[M];
  int *warm = &CUR(r)->d.vwarm[M];
  if (r->use_graph && !r->dbg) {
    if (!*slot && *warm) {
      CK(dev_record_begin());
      const int rc = verify_enqueue(r, M);
      *slot = dev_record_end();
      if (rc || !*slot) { snprintf(r->err, sizeof r->err, "recording the verify step (M %d): %s", M, dev_error()); return -1; }
    }
    if (*slot) { CK(dev_replay(*slot)); return 0; }
    *warm = 1;
  }
  return verify_enqueue(r, M);
}

// uploads the step's inputs (tokens, positions, cu_seqlens, seqused) and checks them
static int verify_prepare(run *r, const int32_t *tokens, int M, int pos0) {
  if (M < 1 || M > 16 || pos0 < 1 || pos0 + M > MODEL_MAX_CTX) {
    snprintf(r->err, sizeof r->err, "verify of %d rows at position %d: 1..16 rows within the %d-token context", M, pos0, MODEL_MAX_CTX);
    return -1;
  }
  struct vin *v = r->vin;
  for (int i = 0; i < M; i++) {
    if (tokens[i] < 0 || tokens[i] >= (int)r->emb_V) { snprintf(r->err, sizeof r->err, "token id %d out of range", tokens[i]); return -1; }
    v->ids[i] = tokens[i];
    v->pos[i] = pos0 + i;
    v->rp[i] = rope_at(CUR(r), pos0 + i);
  }
  v->cu[0] = 0, v->cu[1] = M, v->su = pos0 + M;
  CK(dev_upload_async(r->d_ids, v->ids, (size_t)M * 8));
  CK(dev_upload_async(r->d_pos, v->pos, (size_t)M * 4));
  CK(dev_upload_async(r->d_rp, v->rp, (size_t)M * 4));
  CK(dev_upload_async(r->d_cu, v->cu, 8));
  CK(dev_upload_async(r->d_su, &v->su, 4));
  return 0;
}

static int verify_op(void *m, msess *s, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax) {
  run *r = m;
  (void)s;
  if (kv_ensure(r, (long)pos0 + M)) return -1;
  if (verify_prepare(r, tokens, M, pos0)) return -1;
  CUR(r)->stale = 1;   // the step's inputs replaced the drafted loop's
  if (verify_run(r, M)) return -1;
  CK(dev_sync());
  if (argmax) CK(dev_download(argmax, r->d_vam, (size_t)M * 4));
  if (logits) {
    uint16_t *y = malloc((size_t)M * V_REAL_ROWS * 2);
    CK(dev_download(y, r->Yv, (size_t)M * V_REAL_ROWS * 2));
    for (int m = 0; m < M; m++)
      for (int i = 0; i < V_REAL_ROWS; i++) {
        const uint32_t u = (uint32_t)y[(size_t)m * V_REAL_ROWS + i] << 16;
        memcpy(&logits[(size_t)m * MODEL_VOCAB + i], &u, 4);
      }
    free(y);
  }
  return 0;
}

// the flush of the first *d_vn tokens, enqueued (n on the device)
static int commit_enqueue(run *r) {   // all 48 layers in one launch (grid z = layer): stash, state and conv arenas are contiguous, the weights' pointers come from the tables
  GSpArgs gs = {r->spec_cv, r->spec_ba, NULL, NULL, CUR(r)->d.ssm_arena, NULL, r->d_vn, 0, 1, CONV_DIM, 96, 6144, 16L * CONV_DIM, 16L * 96, (long)STATE_ELEMS, 0,
                (const uint16_t *const *)r->d_alog_tbl, (const uint16_t *const *)r->d_dtb_tbl};
  CK(op_gdn_spec(&gs, GDN_LAYERS));
  CK(op_conv_flush(r->spec_xin, CUR(r)->d.conv_arena, r->d_vn, CONV_DIM, 16L * CONV_DIM, (long)CONV_DIM * 3, GDN_LAYERS));
  return 0;
}

static int verify_commit_op(void *m, msess *s, int n) {
  run *r = m;
  (void)s;
  if (n < 1 || n > 16) { snprintf(r->err, sizeof r->err, "commit of %d tokens: 1..16", n); return -1; }
  r->vin->vn = n;
  CK(dev_upload_async(r->d_vn, &r->vin->vn, 4));
  return commit_enqueue(r);   // not waited for: the drafter block's or the next verify's sync orders it
}



// ---------------------------------------------------------------------------------------------------- the DFlash2 drafter
// Context: the five aux states of the target (the residual stream after layers 5, 19, 33, 47, 61), concatenated per row [25600], go through fc and hidden_norm; each drafter layer
// projects the result to K and V (k_norm, RoPE) and writes them, fp8, into its ring at the row's position. The block of 8 rows (the anchor token, then 7 mask tokens at the next
// positions) runs the 5 layers (conv, attention over the ring, conv, MLP), and the 7 mask rows' hidden states give the drafts: top-16 of the target's lm_head, then the selector walk.

// y [M, N] = lin(x [M, K]) with the plain prologue (gated 0) or SiluAndMul on the input (gated 1), M = 2..16
static int dg16(run *r, const lin *l, int M, const uint16_t *x, long ldx, int gated, uint16_t *y, long ldy) {
  const int z = gated == 0;
  return g16(r, l, M, x, ldx, NULL, gated, NULL, 0, NULL, z, z, NULL, NULL, 0, NULL, y, ldy, NULL, NULL, NULL, NULL);
}

// Enqueues the ingestion of m context rows (aux [m][MODEL_DRAFT_AUX], positions and valid count from db.meta[1], db.meta[2]) into every layer's ring. Rows past the valid
// count are computed and not written (a step that accepted fewer tokens than it verified).
static int dr_ingest_enqueue(run *r, const uint16_t *aux, int m) {
  DrfPlace p = {.pos0 = CUR(r)->d.db.meta + 1, .nrows = CUR(r)->d.db.meta + 2};
  memcpy(p.ring, CUR(r)->dr_ring, sizeof p.ring);
  return drf_ingest(&r->dm, &CUR(r)->d.db, aux, m, &p);
}

// n context rows from the host's point of view (the prompt after a prefill): positions c0 .. c0 + n - 1
static int dr_ingest(run *r, const uint16_t *aux, int n, int c0) {
  r->vin->imeta[0] = c0, r->vin->imeta[1] = n;
  CK(dev_upload_async(CUR(r)->d.db.meta + 1, r->vin->imeta, 8));
  return dr_ingest_enqueue(r, aux, n);
}

static int dr_embed(void *c, uint16_t *x, int rows) {
  run *r = c;
  return op_tq_embed((const int64_t *)r->dr_ids, r->emb_words, r->emb_gs, r->hmat, x, r->emb_V, rows, 5120, 8 * r->emb_k, r->emb_k, MODEL_L, r->red->mad[0], r->red->mad[1]);
}

// the target's lm_head on the block's 7 mask rows (its three tiers)
static int dr_head(void *c, const uint16_t *hx, long ld, int R, DTkArgs *tk) {
  run *r = c;
  if (dg16(r, &r->head, R, hx, ld, 0, r->dr_Y, V_REAL_ROWS)) return -1;
  *tk = (DTkArgs){.y = r->dr_Y, .ldy = V_REAL_ROWS, .ids = r->head_ids, .V = V_REAL_ROWS, .nvocab = MODEL_TOK_COUNT};
  return 0;
}

// The block of 8 rows at positions pa .. pa + 7 (db.meta[0]) with the anchor token db.anchor, both on the device; lo = db.meta[3]. The 7 drafts are left in db.drafts.
static int dr_block_enqueue(run *r) {
  DIdsArgs ia = {CUR(r)->d.db.anchor, r->dr_ids, MODEL_DRAFT_MASK};
  CK(op_drf_ids(&ia));
  DrfPlace p = {.pos0 = CUR(r)->d.db.meta, .lo = CUR(r)->d.db.meta + 3, .nrows = CUR(r)->d.db.meta + 4};
  memcpy(p.ring, CUR(r)->dr_ring, sizeof p.ring);
  const DrfHooks h = {dr_embed, dr_head, r};
  return drf_block(&r->dm, &CUR(r)->d.db, &p, 0, &h);
}

static int dr_block(run *r, int pa, int32_t anchor) {   // from the host: the block at pa with this anchor token
  int *meta = r->vin->bmeta;
  meta[0] = pa, meta[3] = CUR(r)->dr_lo, r->vin->anc = anchor;
  CK(dev_upload_async(CUR(r)->d.db.meta, meta, 4));
  CK(dev_upload_async(CUR(r)->d.db.meta + 3, meta + 3, 4));
  CK(dev_upload_async(CUR(r)->d.db.anchor, &r->vin->anc, 8));
  return dr_block_enqueue(r);
}


// ---------------------------------------------------------------------------------------------------- drafted decode loop
// After a prefill (cached or cold) and the first token (the argmax of its logits), run_spec_begin starts the loop; every run_spec_step runs one drafted step and returns the
// tokens it produced (1..16), all of which are final: the first is the target's own next token. The step: the n-gram scan (device) over the token history gives up to
// SPEC_MAXD_SHORT (SPEC_MAXD_LONG for a match of SPEC_LONG_N+) draft tokens, merged with the drafter's; the verify step runs [anchor, drafts] (M = 1 + drafts); the accept
// kernel keeps the longest prefix the target agrees with plus its next token; the flush replays the accepted tokens into the GDN / conv state (rejected KV rows are
// overwritten by the next step). Without drafts the step is a plain decode step.

static int spec_begin_op(void *m, msess *s, int32_t first) {
  run *r = m;
  (void)first;
  session *x = (session *)s;
  if (r->dr_on) {
    if (!r->dr_cap || r->T != x->n) { snprintf(r->err, sizeof r->err, "drafted decode with the drafter must follow the prefill that captured its context"); return -1; }
    if (dr_ingest(r, r->dr_auxp, x->n - r->dr_from, r->dr_from)) return -1;
    x->dr_lo = x->dr_plo;
    x->dr_hi = x->n;
    r->dr_cap = 0;
  }
  x->spec_on = 1;
  return 0;
}
// The drafts after the anchor at pos, into the session in use's spec_d with the drafter's confidence in each
static int draft_op(void *m, msess *s, int32_t anchor, int pos) {
  run *r = m;
  (void)s;
  if (dr_block(r, pos, anchor)) return -1;
  CK(drf_drafts_get(&CUR(r)->d.db, CUR(r)->spec_d, CUR(r)->spec_p));
  CUR(r)->spec_conf = 1;
  return 0;
}
// The blocks of n sessions in one launch (drf_batch_step): the drafts after each one's anchor gnext at its position
static int draft_batch_op(void *m, const int *sid, int n, int nd) {
  run *r = m;
  DrfJob jobs[DBMAX];
  long long ids[8 * DBMAX];
  int32_t d[DBMAX][DRF_BLOCK - 1];
  float p[DBMAX][DRF_BLOCK - 1];
  if (n < 2 || n > DBMAX || nd < 1) { snprintf(r->err, sizeof r->err, "batched drafts of %d sessions, %d each (up to %d sessions)", n, nd, DBMAX); return -1; }
  for (int k = 0; k < n; k++) {
    const session *x = &r->sess[sid[k]];
    jobs[k] = (DrfJob){.pos = x->n, .lo = x->dr_lo, .anchor = x->gnext, .ring = x->dr_ring};
    for (int j = 0; j < 8; j++) ids[8 * k + j] = j ? MODEL_DRAFT_MASK : x->gnext;
  }
  CK(dev_upload(r->dr_ids, ids, (size_t)8 * n * 8));
  const DrfHooks h = {dr_embed, dr_head, r};
  CK(drf_batch_step(&r->dm, &r->db, &r->bdr, NULL, 0, NULL, 0, jobs, n, nd < DRF_BLOCK - 1 ? nd : 0, &h, d, p));
  for (int k = 0; k < n; k++) {
    session *x = &r->sess[sid[k]];
    memcpy(x->spec_d, d[k], sizeof d[k]);
    memcpy(x->spec_p, p[k], sizeof p[k]);
    x->spec_conf = 1;
  }
  return 0;
}
static int draft_ingest_op(void *m, msess *s, int pos, int n, int M, const int32_t *tok) {
  run *r = m;
  session *x = (session *)s;
  (void)M;
  if (append_op(r, NULL, tok, n)) return -1;
  if (!r->dr_on) return 0;
  x->dr_hi = pos + n;
  return dr_ingest(r, r->dr_auxv, n, pos);
}

// ---------------------------------------------------------------------------------------------------- the batched step
// One decode step for each of up to BMAX sessions in one forward: every session's next input (the drafted loop's anchor, or the greedy chain's token) is a row of its own
// sequence, so the weights are read once for all of them (the verify step's g16 GEMV takes the rows; attention reads each row's KV through its session's page table, the
// GDN layers move each session's conv window and recurrent state in its own arena, kernels/batch.hip). A row's logits are its session's own decode step's, bit for
// bit, and its token is drawn with the session's own sampling parameters (op_sample_rows, one set a row), so a session gets the tokens its own run_spec_step / run_greedy_step
// would give. A session's rows are its anchor and the drafts the engine gives it (engine/batch.c: the step's rows are divided among the sessions). A drafted session's
// drafter ring takes the row's context (the aux states the forward captured) as its own step would add it; its next drafts are made when the engine next needs
// them.
static int batch_layer(run *r, int l, int M, int ns, const uint16_t *zin, long ldz, uint16_t *rout, const float *pssin) {
  const layer *y = &r->L[l];
  uint16_t *qkv = r->big;
  const g16h hin = {NULL, 0, NULL, l ? r->qb : NULL, QLD5, 0};
  const g16h hout = {r->qa, QLD5, y->post_ln, NULL, 0, 0};
  if (model_layer_kind(l) == LAYER_GDN) {
    const long gi = l - l / 4;
    uint16_t *cv = r->spec_cv + gi * 16 * CONV_DIM, *xin = r->spec_xin + gi * 16 * CONV_DIM, *ba = r->spec_ba + gi * 16 * 96;   // the stash a commit replays
    if (g16(r, &y->qkvz, M, r->h, 5120, NULL, 4, zin, ldz, y->in_ln, 0, 0, rout, &y->in_ba, 96, ba, qkv, 16384, NULL, NULL, pssin, &hin)) return -1;
    const BConvArgs bc = {qkv, 16384, y->conv_w, r->d_bconv, gi * CONV_DIM * 3, 0, cv, xin, 0, r->d_bscu, NULL, CONV_DIM};
    CK(op_conv_spec_batch(&bc, ns));
    const BGdnArgs bg = {cv, ba, CONV_DIM, 96, 0, 0, r->d_alog_tbl, r->d_dtb_tbl, r->d_bssm, STATE_ELEMS, r->d_bscu, NULL, r->core, 6144, (int)gi, 1};
    CK(op_gdn_spec_batch(&bg, ns));
    if (g16(r, &y->out, M, r->core, 6144, y->out.dsg, 2, qkv + CONV_DIM, 16384, y->gnorm, 0, 0, NULL, NULL, 0, NULL, r->h, 5120, rout, r->pssv, NULL, &hout)) return -1;
  } else {
    uint8_t *kv = r->kv[l / 4];
    if (g16(r, &y->qkv, M, r->h, 5120, NULL, 4, zin, ldz, y->in_ln, 0, 0, rout, NULL, 0, NULL, qkv, 14336, NULL, NULL, pssin, &hin)) return -1;
    KV_STRIDES;
    // row t is its own sequence: its page table is row t of d_bvbt, and its cache slot t * KV_BLOCKS * PAGE + position resolves through it
    QKArgs qk = {qkv, qkv + 12288, qkv + 13312, r->q8, r->gate, y->qn, y->kn, r->rope, r->d_rp, r->d_bslot, r->d_bvbt, kv, kv + MODEL_HEAD_DIM, r->d_one,
                 r->d_one, r->d_one, 14336, 14336, 14336, 6144, 6144, 64, 1, block_st, page_st, head_st, PAGE, PAGE_SHIFT, 24, 4, 256, 64, 32,
                 1, 1e-6f, 1.0f};
    CK(op_qk_rope_cache(&qk, M));
    // 8 segments a sequence, as a decode step of one sequence splits its keys (op_attn_verify)
    AVArgs av = {r->q8, 6144, 256, kv, kv + MODEL_HEAD_DIM, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, 6144, 256, r->d_bcu,
                 r->d_bsu, r->d_bvbt, KV_BLOCKS, r->d_one, r->d_one, r->d_one, 0.0625f, r->po, r->pm, r->pl, 8 * M, 6, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, ATT_NSEG, ATT_SEG};
    CK(op_attn_verify(&av, 4, M, 1, 256));
    if (g16(r, &y->o, M, r->aout, 6144, y->o.dsg, 3, r->gate, 6144, NULL, 6144, 6144, NULL, NULL, 0, NULL, r->h, 5120, rout, r->pssv, NULL, &hout)) return -1;
  }
  return 0;
}

// verify_enqueue's launches for the batched step's M rows (inputs on the device: d_ids, d_pos, d_bslot, d_bsu, d_bcu, d_bvbt, d_bsamp, the arena tables)
static int batch_enqueue(run *r, int M, int ns) {
  CK(op_tq_embed(r->d_ids, r->emb_words, r->emb_gs, r->hmat, r->h, r->emb_V, M, 5120, 8 * r->emb_k, r->emb_k, MODEL_L, r->red->mad[0], r->red->mad[1]));
  uint16_t *res = r->res, *res2 = r->res2;
  for (int l = 0; l < MODEL_LAYERS; l++) {
    const layer *y = &r->L[l];
    if (batch_layer(r, l, M, ns, l ? res : r->zero_row, l ? 5120 : 0, res2, l ? r->pssv : NULL)) return -1;
    { uint16_t *t = res; res = res2; res2 = t; }
    if (r->dr_on && l >= 6 && (l - 6) % 14 == 0 && l <= 62) {   // the aux states of the rows, for the drafter's context
      DPutArgs pu = {res, r->dr_auxv, MODEL_DRAFT_AUX, (l - 6) / 14, M};
      CK(op_drf_put(&pu));
    }
    uint16_t *gu = r->big;
    const g16h hgu = {r->qc, QLD17, NULL, r->qa, QLD5, 68};
    const g16h hdn = {l < MODEL_LAYERS - 1 ? r->qb : NULL, QLD5, l < MODEL_LAYERS - 1 ? r->L[l + 1].in_ln : NULL, r->qc, QLD17, 0};
    if (g16(r, &y->gate_up, M, r->h, 5120, NULL, 4, res, 5120, y->post_ln, 0, 0, res2, NULL, 0, NULL, gu, 34816, NULL, NULL, r->pssv, &hgu)) return -1;
    { uint16_t *t = res; res = res2; res2 = t; }
    if (g16(r, &y->down, M, gu, 34816, NULL, 1, NULL, 0, NULL, 0, 0, NULL, NULL, 0, NULL, r->h, 5120, res, r->pssv, NULL, &hdn)) return -1;
  }
  CK(quant(r, r->h, 5120, NULL, M, 5120, 3, res, 5120, 5120, 5120, r->final_norm, res2, r->n));
  if (g16(r, &r->head, M, r->n, 5120, NULL, 0, NULL, 0, NULL, 1, 1, NULL, NULL, 0, NULL, r->Yv, V_REAL_ROWS, NULL, NULL, NULL, NULL)) return -1;
  CK(op_sample_rows(r->Yv, V_REAL_ROWS, r->head_ids, V_REAL_ROWS, MODEL_TOK_COUNT, r->d_vam, M, r->d_bsamp, r->d_pos, 1));
  return 0;
}

// the step of M rows of ns sessions, replayed from a recorded graph from its second run of that layout on (all its addresses are fixed: the per-step inputs are in device buffers)
static int batch_run(run *r, int M, int ns) {
  if (r->use_graph && !r->dbg) {
    if (!r->bgraph[ns][M] && r->bwarm[ns][M]) {
      CK(dev_record_begin());
      const int rc = batch_enqueue(r, M, ns);
      r->bgraph[ns][M] = dev_record_end();
      if (rc || !r->bgraph[ns][M]) { snprintf(r->err, sizeof r->err, "recording the batched step (%d sessions, %d rows): %s", ns, M, dev_error()); return -1; }
    }
    if (r->bgraph[ns][M]) { CK(dev_replay(r->bgraph[ns][M])); return 0; }
    r->bwarm[ns][M] = 1;
  }
  return batch_enqueue(r, M, ns);
}

static int batch_forward_op(void *m, const int *sid, int ns, const int *cnt, int32_t (*rows)[SPEC_ROWS_MAX], int32_t (*pick)[SPEC_ROWS_MAX]) {
  run *r = m;
  int64_t ids[BMAX];
  int pos[BMAX], rp[BMAX], slot[BMAX], su[BMAX], cu[BMAX + 1], scu[BMAX + 1];
  int32_t am[BMAX];
  SampParams sp[BMAX];
  uint16_t *tconv[2 * BMAX], **tssm = tconv + BMAX;
  static int vbt[BMAX * KV_BLOCKS];
  int M = 0;
  scu[0] = 0;
  r->dr_cap = r->want_n = 0;   // as a change of session (select_op) does; the batch reads each session's own state, so the current one stays and no block table goes up
  for (int i = 0; i < ns; i++) {
    const int s = sid[i];
    session *x = &r->sess[s];
    const int pos0 = x->gpos;
    if (pos0 < 1 || pos0 + cnt[i] > run_max_ctx(r) || M + cnt[i] > BMAX) {
      snprintf(r->err, sizeof r->err, "session %d: bad decode step (pos %d, %d rows)", s, pos0, cnt[i]);
      return -1;
    }
    if (kv_ensure_session(r, x, pos0 + cnt[i])) return -1;
    for (int j = 0; j < cnt[i]; j++, M++) {
      const int32_t tk = rows[i][j];
      if (tk < 0 || tk >= (int)r->emb_V) { snprintf(r->err, sizeof r->err, "session %d: token id %d out of range", s, tk); return -1; }
      ids[M] = tk;
      r->btok[M] = tk;
      pos[M] = pos0 + j;
      rp[M] = rope_at(x, pos[M]);
      slot[M] = M * KV_BLOCKS * PAGE + pos[M];
      su[M] = pos[M] + 1;
      cu[M] = M;
      memcpy(vbt + (size_t)M * KV_BLOCKS, x->pages.dev, KV_BLOCKS * sizeof(int));
      sp[M] = x->sp;
    }
    scu[i + 1] = M;
    tconv[i] = r->sess[s].d.conv_arena;
    tssm[i] = r->sess[s].d.ssm_arena;
  }
  cu[M] = M;
  memcpy(r->bt0, scu, (size_t)(ns + 1) * sizeof *scu);
  CK(dev_upload(r->d_ids, ids, (size_t)M * 8));
  CK(dev_upload(r->d_pos, pos, (size_t)M * 4));
  CK(dev_upload(r->d_rp, rp, (size_t)M * 4));
  CK(dev_upload(r->d_bslot, slot, (size_t)M * 4));
  CK(dev_upload(r->d_bsu, su, (size_t)M * 4));
  CK(dev_upload(r->d_bcu, cu, (size_t)(M + 1) * 4));
  CK(dev_upload(r->d_bscu, scu, (size_t)(ns + 1) * 4));
  CK(dev_upload(r->d_bvbt, vbt, (size_t)M * KV_BLOCKS * 4));
  CK(dev_upload(r->d_bsamp, sp, (size_t)M * sizeof *sp));
  CK(dev_upload(r->d_bconv, tconv, (size_t)ns * sizeof(void *)));
  CK(dev_upload(r->d_bssm, tssm, (size_t)ns * sizeof(void *)));
  CK(batch_run(r, M, ns));
  CK(dev_sync());
  CK(dev_download(am, r->d_vam, (size_t)M * 4));
  memcpy(r->bpick, am, (size_t)M * 4);
  for (int i = 0; i < ns; i++)
    for (int j = 0; j < cnt[i]; j++) pick[i][j] = am[scu[i] + j];
  return 0;
}

// The first acc[i] rows of session i are kept: every session's recurrent state and conv window move on by them (the forward left them as they were, with the rows' stash), a drafted
// session's tokens are appended and its drafter takes the rows' context (the next drafts are made when the engine needs them: spec_dpos).
static int batch_commit_op(void *m, const int *sid, int ns, const int *acc) {
  run *r = m;
  CK(dev_upload(r->d_bn, acc, (size_t)ns * 4));
  const BGdnArgs bg = {r->spec_cv, r->spec_ba, CONV_DIM, 96, 16L * CONV_DIM, 16L * 96, r->d_alog_tbl, r->d_dtb_tbl, r->d_bssm, STATE_ELEMS, r->d_bscu, r->d_bn, NULL, 0, 0, GDN_LAYERS};
  const BConvArgs bf = {NULL, 0, NULL, r->d_bconv, 0, CONV_DIM * 3, NULL, r->spec_xin, 16L * CONV_DIM, r->d_bscu, r->d_bn, CONV_DIM};
  CK(op_gdn_spec_batch(&bg, ns));
  CK(op_conv_flush_batch(&bf, ns, GDN_LAYERS));
  DrfIngest in[SPEC_ROWS_MAX];
  int ni = 0, mr = 0;
  for (int i = 0; i < ns; i++) {
    session *x = &r->sess[sid[i]];
    x->stale = 1;   // its decode loop moved on in the batch: the single-session inputs are made again
    if (!x->spec_on) continue;
    const int pos = x->gpos, t0 = r->bt0[i];
    if (append_tokens(r, x, r->btok + t0, acc[i])) return -1;   // the rows fed (their KV is written)
    if (!r->dr_on) continue;
    in[ni++] = (DrfIngest){.pos = pos, .n = acc[i], .row0 = t0, .ring = x->dr_ring};
    mr = t0 + acc[i] > mr ? t0 + acc[i] : mr;
    x->dr_hi = pos + acc[i];
  }
  // every session's rows into its rings in one launch (the drafter's weights are read once)
  return ni ? drf_batch_step(&r->dm, &r->db, &r->bdr, r->dr_auxv, mr, in, ni, NULL, 0, 0, NULL, NULL, NULL) : 0;
}
