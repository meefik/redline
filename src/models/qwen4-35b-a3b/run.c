// Qwen4-35B-A3B's forward pass (transformers' Qwen4ExpTextModel, modeling_qwen4_exp.py) on the kernels of src/models/qwen4-35b-a3b/kernels and the shared engine ones,
// behind run.h. Per chunk of M tokens at positions S..: the embedding repeated into the four hyper-connection streams, then per layer the n-gram layer
// (layer 1), the attention-side hyper-connection mix and its block (GDN or indexed attention), the MLP-side mix and the MoE (routed experts as 4- to 6-bit trellis
// GEMVs, a gated shared expert); the final mixer and lm_head on the last row only. A decode step is a chunk of one token: the GDN layers then take the
// decode kernels, the attention layers the verify kernel; prefill chunks take the chunked kernels. The weights are the .red's tensors: trellis-coded experts,
// projections, embedding and head, 8-bit small matrices, bf16 norms and scalars; the n-gram table (41 GB in bf16, 21.1 GB in int8 rows) is not on the device: the host reads its rows from the mapped file.
//
// What run.h offers beyond that is reduced to what the model has: the prefix cache resumes from the live state when the tokens fed so far are a
// prefix of the prompt, else from one of up to 16 checkpoints of the recurrent state (the GDN recurrences and conv windows, the n-gram layer's conv state: 33 MB each)
// that prefills save at the landmarks the server passes (message boundaries), the KV and the pooled keys being indexed by position; sampling is on the device (the shared
// sampler, layers/rowpick.h); drafted decode (run_verify / run_verify_commit, the DFlash2 drafter and copy drafts in run_spec_step); scoring.
//
// The attention layers attend to the tokens of the 512 best-scoring blocks of 4 (the model's indexer) plus the open block's: up to position 2,050 that is every
// token, so the paged fp8 attention kernels run as they are; from position 2,051 on (a chunk that reaches it) the indexer's kernels select and the sparse attention
// reads only the selected blocks. Every chunk pools the keys of the blocks it completes, so the pooled keys are there when the selection starts.
#define _POSIX_C_SOURCE 200809L   // sysconf
#include "vit_qwen.h"
#include "run.h"
#include "ckpt.h"
#include "kvpool.h"
#include "run_base.h"
#include "model_ops.h"

#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dev.h"
#include "drafter.h"
#include "drafter_bind.h"
#include "ngram_draft.h"
#include "model.h"
#include "ops.h"
#include "ple.h"
#include "run_test.h"

#define H MODEL_HIDDEN
#define ST MODEL_STREAM
#define NQ MODEL_Q_HEADS
#define NKV MODEL_KV_HEADS
#define HD MODEL_HEAD_DIM
#define HV MODEL_GDN_V_HEADS
#define HQK MODEL_GDN_QK_HEADS
#define GD MODEL_GDN_DIM
#define DIM MODEL_GDN_CONV
#define QKV (NQ * HD * 2 + 2 * NKV * HD)        // q and gate of every head, k, v
#define CH PREFILL_CHUNK                          // the longest prefill chunk
#define EXG 32                                  // tokens from which the routed experts run grouped by expert (groups of up to 64 rows) instead of a GEMV per slot; the GEMV's split-K workspace is sized for EXG
#define SPLITS 4                                // K slices of the expert GEMV
#define EQX (H + H / 32)                        // row of a rotated int8 expert input: K bytes, K / 128 fp32 scales
#define EQD (MODEL_INTER + MODEL_INTER / 32)
#define PAGE 1024
#define DENSE_END 2051                          // a query at position i keeps every block while (i + 1) / 4 <= 512, i.e. below this position
#define BGRAPHS 128                             // the batched step's recorded layouts
#define SCR_ELEMS (16L << 20)                   // indexer scores of one selection launch (64 MiB): all 2,048 queries of a chunk up to 32k tokens of context, 256 at 262k, 64 at 1M
#define STATE_ELEMS (HV * GD * GD)
#define MAXMEM 512                              // device allocations: the scratch, the pools and 15 a session
#define SCORE_BLOCK 64                          // logits rows a scoring pass keeps (64 x 248,320 bf16)
#define CONV_ELEMS (2 * DIM * 3)               // a GDN layer's conv window: slot 0 is the null slot, slot 1 the sequence
#define KV_PAGE_BYTES ((size_t)NKV * PAGE * 2 * HD)       // one pool page of one attention layer: the fp8 K and V of PAGE tokens
// the cache strides the attention kernels take: block, key (a K | V row of fp8) and KV head
#define KV_STRIDES const long page_st = 2 * HD, head_st = (long)PAGE * page_st, block_st = (long)NKV * head_st
#define POOLED_PAGE_BYTES ((size_t)(PAGE / 4) * 128 * 2)  // ... and its pooled indexer keys
#define PAGE_BYTES (KV_PAGE_BYTES + POOLED_PAGE_BYTES)
#define RAW_ROWS (3 + CH)                       // an attention layer's raw-key rows: the open block's carried keys, then a chunk's
#define CHUNK_SEG 4096                         // a prefill chunk's sparse attention: a query's keys (at most 2,051) are one segment, written without a merge: a chunk's numerics, not a decode step's
#define ATT_SEG 512                            // keys a segment of the decode attention has (layers/attn.h)
#define SA_SEG AV_NSEG(4 * IDX_KSEL + 3, ATT_SEG)       // segments of a query's selection: its blocks of 4 keys and the open block's tail
#define VMAX 16                                 // rows of a verify step
#define HEAD_CHUNK (DIM + HV * GD)              // rows of a trellis head the prefill path decodes at once (r->tw8's rows of H)
#define TQ_MAXS 8                               // K slices of a trellis projection of 2-16 rows (its partials workspace)
// the DFlash2 drafter (incoai/Qwen4-35B-A3B-DFlash2; the packer checks the config these constants are)
#define DR_TAP0 20                              // its context: the block inputs of layers 20, 24, 28, 32, 36 (the config's target_layer_ids + 1)
#define DR_CTX 2048                             // its attention window: the prompt rows a prefill captures

typedef struct { const uint16_t *nw; wt down, up, inj; } hcw;


typedef struct {
  int attn, has_ple;
  hcw ha, hm;
  tqw tin, tout;   // the block's input projections as one trellis matrix (GDN qkv | z, attention q | k | v) and its output projection
  wt wb, wa;                                                               // GDN's gates (the trellis launch's 8-bit groups)
  const uint16_t *conv, *alog, *dtb, *gnorm;
  wt iqk;                                                                  // attention's indexer
  const uint16_t *qn, *kn, *iqn, *ikn;
  wt gate, sg, su, sd, sgate;                                              // MoE: router, shared expert (gate, up, down, its gate)
  const uint32_t *guw, *dnw;                                               // the routed experts' trellis words, eb bits a weight
  int eb;                                                                  // 4 to 6: the layer's expert width (its tensors' last dimension / 8)
  const float *gus, *dns;
  wt pkey, pval;                                                           // n-gram layer
  const uint16_t *pconv, *pnc, *pnk, *pnq;
  int64_t mult[3], size[NGRAM_HEADS], off[NGRAM_HEADS];
} layer;

// A session: one conversation's state, resident between its requests. The weights, the scratch and the KV pool are the run's; a session holds its pages of the pool
// (bt: logical page -> pool page, for the KV rows and the pooled keys of those positions), its recurrent state and checkpoints, the drafter's ring and its decode loop.
#define MAXSESS MODEL_MAX_CONCURRENT
typedef struct {
  esess;                 // the engine's part: tokens, position, checkpoint table, KV pages, sampling, the decode loop's input (engine/run_base.h)
  int ple_cur;           // which of pst holds the n-gram layer's live conv state
  uint16_t *ssm_arena, *conv_arena, *pst[2];   // the GDN recurrences [GDN layers][HV][128][128] fp16 and conv windows; the n-gram layer's conv state
  uint16_t *raw;         // the indexer's raw-key rows [attention layers][RAW_ROWS][128]
  uint16_t *ck_ssm, *ck_conv, *ck_ple;   // checkpoint slots, laid out like the live state
  int *bt_d;             // pages.dev on the device
  uint8_t *ring[DRF_LAYERS];   // the drafter's fp8 K and V of every position [2 heads][DRF_RING][256], indexed by position modulo the ring
  int dr_lo, dr_hi;      // the ring holds the positions [dr_lo, dr_hi) of the live sequence
  int cap_from, cap_n;   // a capture waiting for run_spec_begin's ingest
  dev_graph *dg[2][2], *drg;   // decode-step graphs by [sparse attention][n-gram conv state parity], and the drafter's block: their pointers are this session's
  int dg_seen[2][2], drg_seen;
  int vm;                // rows of the verify step awaiting a commit (0: none)
} sess;

struct run {
  run_base;                // first, anonymous (-fms-extensions): the engine's part of a run (engine/run_base.h): err, max_ctx, chunk, the sessions, the KV pool
  const red *rd;
  const weights *w;
  int nl;
  layer L[MODEL_LAYERS];
  const uint16_t *mnw;
  const int32_t *emb_tq;   // the embedding in the trellis: words, bf16 scales per (row, 128 columns), its bits; hmat the H128 it rotates back with
  const uint16_t *emb_gs;
  int emb_k;
  float *hmat;
  wt mdown, mup;
  tqw thead;             // lm_head in the trellis: decode and verify on the dense projections' kernels, scoring on their prefill path
  ngram_table ng;        // data NULL: no table (a file of the first layers, made for tests)
  const char *ng_lo;     // the table's span in the mapped file (rows and scales), which the preload reads
  size_t ng_bytes;
  ngram_warm *warm;      // the table's preload thread
  void *mem[MAXMEM];
  int nmem;
  sess ss[MAXSESS];      // the sessions (run_base's ss / s point into them)
  int gix[MODEL_LAYERS], aix[MODEL_LAYERS], nattn;   // a layer's index among the GDN / attention layers
  int nbmax;                                       // a session's most pages (max_ctx)
  // device buffers
  int *ids, *pos, *cu, *su, *ci, *ridx, *cu1, *su1;   // cu1 / su1: up to 16 tokens as one-token sequences (cu 0, 1, ..; their own seqused)
  int *rp, *bp;          // the RoPE table's row of each token and of each block's first (the positions of pos without images)
  vision vis;            // the tower (run_base.vision: vision.red is loaded)
  uint16_t *vis_feat[RUN_IMAGES];   // host, the current prefill's: the tower's output [gh gw][H] of the images it computes rows of
  uint16_t *vis_rows;               // device [CH][H]: a chunk's image rows on their way into the stream
  uint8_t *hi, *q8;
  float *one, *gg, *gbeta, *acc;
  unsigned *cnt;
  float *tacc;               // the trellis projections' split-K partials (op_tq_gemv / op_tq_gemm16), with their tickets tcnt
  unsigned *tcnt;
  int8_t *txq, *tw8;         // their prefill: the rotated input's int8 codes [CH][4096] and per-row scales tsa, the dequantised weight (fragment order)
  float *tsa;
  uint16_t *hcw, *st, *mixed, *inj, *yb, *fin, *lastrow, *lg;
  uint16_t *qkv, *z, *ba, *gq, *gk, *gv, *ai, *core, *gy;
  uint16_t *aqkv, *agate, *aout, *asg, *rope, *iqkv, *iq, *pooled[MODEL_LAYERS];   // pooled: [pool pages][PAGE / 4][128], paged like the KV
  float *scr, *sa_po, *sa_pm, *sa_pl;   // scr: indexer scores; sa_*: the partials of a sparse-attention step of up to 16 tokens (8 segments, 16 rows; sa_po holds halves)
  int *iids;
  uint8_t *eqx, *eqd;             // the grouped experts: rows in expert-sorted order; their rotated int8 inputs (gate_up, down)
  uint16_t *y1s, *y2s;
  int *epos, *ge, *grow, *grows, *rtok;
  uint16_t *rlog, *rw, *y1, *y2, *sgv, *sup, *sact, *sh, *sgt;
  uint16_t *pe, *pkey, *pval, *pgv, *pgvn, *pst[2];
  int ngdn;              // GDN layers
  uint8_t *kv[MODEL_LAYERS];
  float *po, *pm, *pl;
  // host
  uint16_t *tap_h;      // test hook (run_tap_dump): the block inputs of the layers tap_l, [tap_n][tap_cap][2048] by position
  const int *tap_l;
  int tap_n, tap_cap;
  uint16_t *mt_x, *mt_w;   // test hook (run_moe_dump): the MoE input [2048] and the routing (expert ids, weights [8]) of the layers mt_l, by position
  int32_t *mt_i;
  const int *mt_l;
  int mt_n, mt_cap;
  uint16_t *ot_x, *ot_s;   // test hook (run_out_dump): the output projection's input [4096] and the shared expert's activation [512] of the layers ot_l, by position
  const int *ot_l;
  int ot_n, ot_cap;
  int score;               // scoring run: the final stream of every prefilled position stays in yall
  uint16_t *yall, *sfin;   // [n][ST]; the final mixer's rows of one score block
  uint16_t *slg;           // their logits in bf16, as the trellis head makes them (the reference keeps f32: bf16 ties 9 % of rows at the top)
  int yall_cap;
  // a decode-step graph's first step runs eagerly (its kernels load), its second is recorded, later ones replay it
  int rec;               // recording: grids are sized for any position up to the context
  int pe_ready;          // the n-gram rows of the step are on the device already (gathered before the replay)
  int next_S, next_M;    // the prefill chunk after this one (M 0: none): ple() starts its n-gram gather once its own rows are up
  struct {               // that gather, on a thread while the GPU runs the rest of this chunk (30-60 ms of host time a 2,048-token chunk)
    pthread_t th;
    const void *y;
    int on, S, M, rc;
    uint16_t *e;
  } pre;
  int *step_h;           // pinned per-step inputs: id, position, cu (0, 1), seqused; then the greedy pick read back
  int *pk_out;           // the head's pick (op_sample_rows)
  unsigned *gcnt;   // gcnt [HV + HQK]: gdn_decode's tickets
  unsigned *mixcnt;          // [H / 256]: the one-token expert down's tickets (op_exp's combine)
  uint16_t *pe_h;        // pinned n-gram rows of one token
  struct vin {           // pinned: a verify step's inputs, its commit's row count and the drafter ingest's place, uploaded async. A field is written again
    SampParams sp[VMAX]; //   only after a sync that follows its copy: each verify ends with one, and so does the drafter block after the commit and ingest
    int ids[VMAX], pos[VMAX], su1[VMAX], cu[2], su, vn, meta[2], rp[VMAX], bp[VMAX / 4 + 2];
    uint8_t hi;
  } *vin_h;
  uint16_t *vpe_h;       // pinned n-gram rows of a verify step [VMAX][H]
  uint16_t *row_h;       // pinned: one logits row on its way to the host
  // the verify step (drafted decode): M rows on the live state, which stays as it was; the commit of the first n moves it on
  int vfy;               // the forward in progress is a verify step: the GDN layers stash their rows and leave the state, the n-gram layer and the indexer defer their commit
  // the batched step in progress (run_batch_step; a verify step of several sessions): bn sessions bs[], rows bc[i] .. bc[i + 1] - 1 of session i at its positions
  // bpos[i] .., sessions bsel.. attending to the indexer's selection (their rows after the dense sessions' rows); on the device the row starts, the rows each
  // session keeps, every row's page table (sbt nbmax) and virtual cache slot, and per session pointers to its states
  int bn, bsel, bc[MAXSESS + 1], bpos[MAXSESS];
  sess *bs[MAXSESS];
  // its forward and head from recorded graphs, one per row layout (rows, sessions, dense sessions, dense rows: what sizes a launch or offsets a session); a
  // layout's first step runs eagerly, the second records; the least recently used graph goes when the table is full
  struct { int key; unsigned lru; dev_graph *g; } bg[BGRAPHS];
  int nbg;
  unsigned bg_ctr;
  int *b_cu, *b_n, *b_slot, *b_vbt;
  uint16_t **b_ssm, **b_conv, **b_pin, **b_pout, **b_raw;
  uint16_t *spec_cv, *spec_xin, *spec_ba;   // per GDN layer [VMAX][DIM] post- and pre-conv rows, [VMAX][2 HV] gates (b | a)
  const uint16_t **d_alog_tbl, **d_dtb_tbl; // device tables of the GDN layers' A_log / dt_bias: the commit walks every layer in one launch
  int *d_vn;             // the rows to commit (device)
  uint16_t *vfin, *vlg;  // the final mixer's rows and the logits of the verify rows [VMAX][MODEL_VOCAB]
  int *vam;              // the verify rows' picks
  SampParams *vsp;       // the verify rows' sampling [VMAX], uploaded before each verify or batched step
  int *idt;              // the identity map of columns to token ids
  // the DFlash2 drafter: its context is the taps of every position fed (in its K/V ring), its block of 8 at the next position gives 7 drafts
  int dr_on;
  DrfModel dm;
  DrfBuf db;
  uint8_t *dhq;   // the drafter's 4-bit lm_head (dhead.hip): codes and scales
  float *dhs;
  int dr_from;             // the prefill in progress captures the taps of positions from dr_from on into dr_auxp (-1: none)
  uint16_t *dr_auxp, *dr_auxv;   // taps [DR_CTX][MODEL_DRAFT_AUX] of a prefill, [VMAX][MODEL_DRAFT_AUX] of a verify step
  uint16_t *dr_Y;        // the drafter's head: logits of the block's mask rows, the token id of each column
  int *dr_ids, *dr_cid;  // the block's ids (int32)
  int *dr_h;             // pinned: a block's anchor position, lowest ring position, anchor id, then the anchor as 8 bytes; from [8] a greedy step's picks [VMAX], its
                        // accepted count and the next drafts (spec_step_dev)
  DrfBatch bdr;          // the device tables of the batched step's drafter launch (drf_batch_step)
};

// The cost of a drafted step by its verify rows, relative to a step of 2 rows, for 1, 2, 4 and 8 sessions in the step: the engine's row choice weighs the cost ratios within a table,
// so only their shape matters, not the milliseconds (they move with the power cap and the clocks, the ratios far less). A session gets at most 16 / sessions rows. Made by
// scripts/perf.py rows (forced widths, mean of prose and code): one session at 16k context, several at 4k, measured at 210 W (the 2-row step took 14.0, 19.5 and 26.4 ms for 2, 4, 8
// sessions). At 300 W those steps take 13.3, 18.3 and 24.5 ms (5-7 % less) and the ratios differ by 1-2.5 % at most, too little to change a choice.
static const float SPEC_MS[4][VMAX + 1] = {
    {0, 0.861f, 1.000f, 1.082f, 1.115f, 1.156f, 1.197f, 1.246f, 1.279f, 1.328f, 1.377f, 1.426f, 1.475f, 1.525f, 1.574f, 1.623f, 1.672f},
    {0, 0.814f, 1.000f, 1.107f, 1.200f, 1.307f, 1.393f, 1.486f, 1.586f},
    {0, 0.759f, 1.000f, 1.144f, 1.282f},
    {0, 0.720f, 1.000f}};
#define SETCUR(r, x) ((r)->s = (esess *)(x))
#define CUR(r) ((sess *)(r)->s)   // the session the single-session calls act on (run_base's esess *s)
#define SSM(r, l) (CUR(r)->ssm_arena + (size_t)(r)->gix[l] * STATE_ELEMS)
#define CONV(r, l) (CUR(r)->conv_arena + (size_t)(r)->gix[l] * CONV_ELEMS)
#define RAW(r, l) (CUR(r)->raw + (size_t)(r)->aix[l] * RAW_ROWS * 128)



// ---------------------------------------------------------------------------------------------------- setup
static void *alloc(run *r, size_t n, int *ok) {
  void *p = *ok && r->nmem < MAXMEM ? dev_alloc(n ? n : 1) : NULL;
  if (!p) {
    if (*ok) snprintf(r->err, sizeof r->err, "%s", r->nmem < MAXMEM ? dev_error() : "too many device allocations (MAXMEM)");
    *ok = 0;
    return NULL;
  }
  r->mem[r->nmem++] = p;
  return p;
}

// a tensor of the file on the device: dtype, first dimension (0: any) and element count checked
#define TW(dt, n0, numel, ...) weights_get(r->w, r->err, sizeof r->err, dt, n0, numel, __VA_ARGS__)
#define BF(n0, a, b, ...) ((const uint16_t *)TW(RED_BF16, n0, (long)(a) * (b), __VA_ARGS__))

// an 8-bit matrix (NULL w: missing or different, r->err says)
static wt dw(run *r, long N, long K, const char *fmt, int l) {
  wt t;
  weights_q8(r->w, r->err, sizeof r->err, &t, N, K, fmt, l);
  return t;
}

// a projection in the trellis, at its own width (3-6 bits: weights_tq checks the range)
static int tq_get(run *r, tqw *t, long N, long K, const char *fmt, int l) {
  if (weights_tq(r->w, r->err, sizeof r->err, t, N, K, fmt, l)) return -1;
  if (t->dsg) {
    char n[112];
    snprintf(n, sizeof n, fmt, l);
    snprintf(r->err, sizeof r->err, "weights: %s is signed, which kernels/tqd.hip does not take", n);
    return -1;
  }
  return 0;
}

static int bind_hc(run *r, hcw *h, const char *kind, int l, int inject) {
  char f[96];
  snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.hc_norm.weight", kind);
  h->nw = BF(ST, ST, 1, f, l);
  snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.input_mix_weight_down", kind);
  h->down = dw(r, MODEL_HC_RANK, ST, f, l);
  snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.input_mix_weight_up", kind);
  h->up = dw(r, ST, MODEL_HC_RANK, f, l);
  if (inject) {
    snprintf(f, sizeof f, "layers.%%d.%s_hyper_connection.block_inject_weight", kind);
    h->inj = dw(r, MODEL_HC, ST, f, l);
  }
  return h->nw && h->down.w && h->up.w && (!inject || h->inj.w) ? 0 : -1;
}

// The n-gram table, host tensors: bf16 rows (`.weight`) or int8 ones (`.q8` U8 [rows, 128], `.q8s` F32 [rows, 1]; ple.h). Neither is in a file made for the
// layers' tests.
static int ngram_bind(run *r, int l) {
  char nm[160], sn[161];
  snprintf(nm, sizeof nm, "layers.%d.ple.ple_embedding.ngram_embedding.weight", l);
  const red_ent *e = red_find(r->rd, nm), *s = NULL;
  if (e) {
    if (e->dtype != RED_BF16 || e->shape[1] != NGRAM_DIM || !(e->flags & RED_HOST)) goto bad;
    r->ng = (ngram_table){red_data(r->rd, e), NULL, (int64_t)e->shape[0]};
    r->ng_lo = r->ng.data;
    r->ng_bytes = e->nbytes;
    return 0;
  }
  snprintf(nm, sizeof nm, "layers.%d.ple.ple_embedding.ngram_embedding.q8", l);
  snprintf(sn, sizeof sn, "%ss", nm);
  if (!(e = red_find(r->rd, nm))) return 0;
  if (!(s = red_find(r->rd, sn)) || e->dtype != RED_U8 || e->shape[1] != NGRAM_DIM || s->dtype != RED_F32 || s->nbytes != e->shape[0] * 4 ||
      !(e->flags & s->flags & RED_HOST) || red_part_of(r->rd, e) != red_part_of(r->rd, s))
    goto bad;
  r->ng = (ngram_table){red_data(r->rd, e), red_data(r->rd, s), (int64_t)e->shape[0]};
  const char *a = r->ng.data, *b = (const char *)r->ng.scale;   // the two tensors of one part: the preload reads the span from the first to the end of the second
  r->ng_lo = a < b ? a : b;
  r->ng_bytes = (size_t)((a < b ? b + s->nbytes : a + e->nbytes) - r->ng_lo);
  return 0;
bad:
  snprintf(r->err, sizeof r->err, "%s: wrong dtype or shape, or not a host tensor (the n-gram table)", nm);
  return -1;
}

// the embedding in the trellis: `embed_tokens.tq_words` [vocab/256][H][8k] with `embed_tokens.tq_gscale` bf16 [vocab][H/128]
static int bind_emb(run *r) {
  const red_ent *e;
  r->emb_tq = weights_named(r->w, "embed_tokens.tq_words", &e);
  r->emb_k = r->emb_tq ? (int)(e->shape[2] / 8) : 0;
  if (!r->emb_tq || e->dtype != RED_I32 || (long)e->shape[0] * 256 != MODEL_VOCAB || e->shape[1] != H || e->shape[2] % 8 || r->emb_k < 2 ||
      r->emb_k > 8 || r->rd->group != MODEL_EMBED_GROUP) {
    snprintf(r->err, sizeof r->err, "embed_tokens.tq_words: not a %d x %d trellis of 2-8 bits, scales per %d columns", MODEL_VOCAB, H, MODEL_EMBED_GROUP);
    return -1;
  }
  return !(r->emb_gs = BF(MODEL_VOCAB, (long)MODEL_VOCAB, H / MODEL_EMBED_GROUP, "embed_tokens.tq_gscale"));
}

// M token ids' embedding rows into out [M][ldo], hc copies side by side (an id outside the vocabulary gives zeros)
static int embed(run *r, const int *ids, uint16_t *out, int M, long ldo, int hc) {
  return op_tq_embed_hc(ids, r->emb_tq, r->emb_gs, r->hmat, out, ldo, hc, MODEL_VOCAB, M, H, 8 * r->emb_k, r->emb_k, MODEL_L, r->rd->mad[0], r->rd->mad[1]);
}

static int bind(run *r) {
  if (bind_emb(r)) return -1;
  if (tq_get(r, &r->thead, MODEL_VOCAB, H, "lm_head%.0d", 0)) return -1;
  r->mnw = BF(ST, ST, 1, "hyper_connection_mixer.hc_norm.weight");
  r->mdown = dw(r, MODEL_HC_RANK, ST, "hyper_connection_mixer.input_mix_weight_down%.0d", 0);
  r->mup = dw(r, ST, MODEL_HC_RANK, "hyper_connection_mixer.input_mix_weight_up%.0d", 0);
  if (!r->mnw || !r->mdown.w || !r->mup.w) return -1;
  // a file of the first N layers (tests) runs a truncated model; a complete one has all of them
  for (r->nl = 0; r->nl < MODEL_LAYERS; r->nl++) {
    char nm[64];
    snprintf(nm, sizeof nm, "layers.%d.mlp.experts.down_proj.tq_scale", r->nl);
    if (!red_find(r->rd, nm)) break;
  }
  if (r->nl < 1) { snprintf(r->err, sizeof r->err, "no layers in the weights file"); return -1; }
  for (int l = 0; l < r->nl; l++) {
    layer *y = &r->L[l];
    y->attn = model_layer_kind(l) == LAYER_ATTN;
    if (bind_hc(r, &y->ha, "attn", l, 1) || bind_hc(r, &y->hm, "mlp", l, 1)) return -1;
    if (y->attn) {
      if (tq_get(r, &y->tin, QKV, H, "layers.%d.self_attn.qkv_proj", l) || tq_get(r, &y->tout, H, NQ * HD, "layers.%d.self_attn.o_proj", l)) return -1;
      y->qn = BF(HD, HD, 1, "layers.%d.self_attn.q_norm.weight", l);
      y->kn = BF(HD, HD, 1, "layers.%d.self_attn.k_norm.weight", l);
      y->iqk = dw(r, 5 * 128, H, "layers.%d.self_attn.indexer.index_qk_proj", l);
      y->iqn = BF(128, 128, 1, "layers.%d.self_attn.indexer.q_layernorm.weight", l);
      y->ikn = BF(128, 128, 1, "layers.%d.self_attn.indexer.k_layernorm.weight", l);
      if (!(y->qn && y->kn && y->iqk.w && y->iqn && y->ikn)) return -1;
    } else {
      if (tq_get(r, &y->tin, DIM + HV * GD, H, "layers.%d.linear_attn.in_proj_qkvz", l) || tq_get(r, &y->tout, H, HV * GD, "layers.%d.linear_attn.out_proj", l))
        return -1;
      y->wb = dw(r, HV, H, "layers.%d.linear_attn.in_proj_b", l);
      y->wa = dw(r, HV, H, "layers.%d.linear_attn.in_proj_a", l);
      y->conv = BF(DIM, DIM, 4, "layers.%d.linear_attn.conv1d.weight", l);
      y->alog = BF(HV, HV, 1, "layers.%d.linear_attn.A_log", l);
      y->dtb = BF(HV, HV, 1, "layers.%d.linear_attn.dt_bias", l);
      y->gnorm = BF(GD, GD, 1, "layers.%d.linear_attn.norm.weight", l);
      if (!(y->wb.w && y->wa.w && y->conv && y->alog && y->dtb && y->gnorm)) return -1;
    }
    y->gate = dw(r, MODEL_EXPERTS, H, "layers.%d.mlp.gate", l);
    y->sg = dw(r, MODEL_INTER, H, "layers.%d.mlp.shared_expert.gate_proj", l);
    y->su = dw(r, MODEL_INTER, H, "layers.%d.mlp.shared_expert.up_proj", l);
    y->sd = dw(r, (long)H, MODEL_INTER, "layers.%d.mlp.shared_expert.down_proj", l);
    y->sgate = dw(r, 1, H, "layers.%d.mlp.shared_expert_gate", l);
    if (!(y->gate.w && y->sg.w && y->su.w && y->sd.w && y->sgate.w)) return -1;
    char nm[96];
    snprintf(nm, sizeof nm, "layers.%d.mlp.experts.gate_up_proj.tq_words", l);
    const red_ent *eg = red_find(r->rd, nm);
    snprintf(nm, sizeof nm, "layers.%d.mlp.experts.down_proj.tq_words", l);
    const red_ent *ed = red_find(r->rd, nm);
    y->eb = eg && (eg->flags & 0xff) == 4 ? (int)(eg->shape[3] / 8) : 0;
    if ((y->eb < 4 || y->eb > 6) || !ed || (ed->flags & 0xff) != 4 || ed->shape[3] != eg->shape[3]) {
      snprintf(r->err, sizeof r->err, "layer %d: the routed experts' words are not [E, N / 256, K, 8 * bits] of 4, 5 or 6 bits, both alike", l);
      return -1;
    }
    const long gu = (long)MODEL_EXPERTS * (2 * MODEL_INTER) * H * y->eb / 32, dn = (long)MODEL_EXPERTS * H * MODEL_INTER * y->eb / 32;   // int32 words: eb bits a weight
    y->guw = TW(RED_I32, MODEL_EXPERTS, gu, "layers.%d.mlp.experts.gate_up_proj.tq_words", l);
    y->dnw = TW(RED_I32, MODEL_EXPERTS, dn, "layers.%d.mlp.experts.down_proj.tq_words", l);
    y->gus = TW(RED_F32, MODEL_EXPERTS, (long)MODEL_EXPERTS * 2 * MODEL_INTER, "layers.%d.mlp.experts.gate_up_proj.tq_scale", l);
    y->dns = TW(RED_F32, MODEL_EXPERTS, (long)MODEL_EXPERTS * H, "layers.%d.mlp.experts.down_proj.tq_scale", l);
    if (!(y->guw && y->dnw && y->gus && y->dns)) return -1;
    snprintf(nm, sizeof nm, "layers.%d.ple.conv1d.weight", l);
    if ((y->has_ple = red_find(r->rd, nm) != NULL)) {
      for (int k = 0; k < l; k++)
        if (r->L[k].has_ple) { snprintf(r->err, sizeof r->err, "more than one n-gram layer (its conv state and rows are single buffers)"); return -1; }
      y->pconv = BF(ST, ST, 4, "layers.%d.ple.conv1d.weight", l);
      y->pkey = dw(r, ST, H, "layers.%d.ple.key_proj", l);
      y->pval = dw(r, (long)H, H, "layers.%d.ple.value_proj", l);
      y->pnc = BF(ST, ST, 1, "layers.%d.ple.norm_conv.weight", l);
      y->pnk = BF(ST, ST, 1, "layers.%d.ple.norm_key.weight", l);
      y->pnq = BF(ST, ST, 1, "layers.%d.ple.norm_query.weight", l);
      if (!(y->pconv && y->pkey.w && y->pval.w && y->pnc && y->pnk && y->pnq)) return -1;
      static const struct { const char *n; int cnt; size_t off; } buf[3] = {
          {"layers.%d.ple.ple_embedding.layer_multipliers", 3, offsetof(layer, mult)},
          {"layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes", NGRAM_HEADS, offsetof(layer, size)},
          {"layers.%d.ple.ple_embedding.ngram_heads_offsets", NGRAM_HEADS, offsetof(layer, off)}};
      for (int b = 0; b < 3; b++) {   // the hash buffers are read on the host, from the mapped file
        snprintf(nm, sizeof nm, buf[b].n, l);
        const red_ent *e = red_find(r->rd, nm);
        if (!e || e->dtype != RED_I64 || e->nbytes != (size_t)buf[b].cnt * 8) {
          snprintf(r->err, sizeof r->err, "%s: missing or wrong shape", nm);
          return -1;
        }
        memcpy((char *)y + buf[b].off, red_data(r->rd, e), (size_t)buf[b].cnt * 8);
      }
      if (ngram_bind(r, l)) return -1;
    }
  }
  return 0;
}

// the drafter's tensors (the packer's drafter part); absent: no drafter, and run_spec_step is a plain step
static int dr_bind(run *r) { return drafter_bind(&r->dm, r->w, MODEL_MAD0, MODEL_MAD1, MODEL_EPS, r->err, sizeof r->err); }

static void pre_drop(run *r);
// the identity map of columns to token ids (the padding ids past MODEL_TOK_COUNT never win) and every session's parameters, on the device
static int setup_sampling(run *r) {
  int *id = malloc((size_t)MODEL_VOCAB * 4);
  if (!id) return -1;
  for (int i = 0; i < MODEL_VOCAB; i++) id[i] = i;
  int rc = dev_upload(r->idt, id, (size_t)MODEL_VOCAB * 4);
  free(id);
  for (int k = 0; !rc && k < r->nsess; k++) rc = dev_upload(r->ss[k].dsp, &r->ss[k].sp, sizeof(SampParams));
  return rc;
}

static void vis_drop(run *r) {
  for (int i = 0; i < RUN_IMAGES; i++) {
    free(r->vis_feat[i]);
    r->vis_feat[i] = NULL;
  }
}

void run_free(run *r) {
  if (!r) return;
  pre_drop(r);
  for (int i = 0; i < r->nbg; i++) dev_graph_free(r->bg[i].g);
  for (int k = 0; k < r->nsess; k++) {
    sess *x = &r->ss[k];
    for (int i = 0; i < 4; i++) dev_graph_free(x->dg[i / 2][i % 2]);
    dev_graph_free(x->drg);
  }
  run_base_free((run_base *)r);
  for (int i = 0; i < r->nmem; i++) dev_free(r->mem[i]);
  dev_free(r->yall);
  drf_batch_free(&r->bdr);
  vis_drop(r);
  dev_host_free(r->step_h);
  dev_host_free(r->pe_h);
  dev_host_free(r->vin_h);
  dev_host_free(r->vpe_h);
  dev_host_free(r->row_h);
  dev_host_free(r->dr_h);
  ngram_warm_stop(r->warm);
  free(r);
}

static int step(run *r, int32_t token, int pos, float *logits, int32_t *pick);
static int warm_up(run *r);

// The drafter's 4-bit copy of lm_head (op_dhq): the trellis head's rows decoded to bf16 in the original basis by tq_embed's decode (the row scale,
// rounded to bf16, as every 128-column group's), r->tw8's bytes of rows at a time.
static int head_q4(run *r) {
  const tqw *t = &r->thead;
  const int rows = HEAD_CHUNK / 2;   // r->tw8 holds HEAD_CHUNK int8 rows of H: half as many bf16 ones
  float *sc = malloc((size_t)MODEL_VOCAB * 4);
  uint16_t *gs = malloc((size_t)MODEL_VOCAB * (H / 128) * 2);
  int32_t *ids = malloc((size_t)MODEL_VOCAB * 4);
  int32_t *d_ids = dev_alloc((size_t)MODEL_VOCAB * 4);
  uint16_t *d_gs = dev_alloc((size_t)MODEL_VOCAB * (H / 128) * 2);
  int rc = !sc || !gs || !ids || !d_ids || !d_gs || dev_download(sc, t->scale, (size_t)MODEL_VOCAB * 4);
  if (!rc) {
    for (long n = 0; n < MODEL_VOCAB; n++) {
      uint32_t u;
      memcpy(&u, &sc[n], 4);
      u += 0x7fffu + ((u >> 16) & 1u);   // nearest even
      for (int g = 0; g < H / 128; g++) gs[n * (H / 128) + g] = (uint16_t)(u >> 16);
      ids[n] = (int32_t)n;
    }
    rc = dev_upload(d_gs, gs, (size_t)MODEL_VOCAB * (H / 128) * 2) || dev_upload(d_ids, ids, (size_t)MODEL_VOCAB * 4);
  }
  for (int n0 = 0; !rc && n0 < MODEL_VOCAB; n0 += rows) {
    const int n = MODEL_VOCAB - n0 < rows ? MODEL_VOCAB - n0 : rows;
    rc = op_tq_embed_hc(d_ids + n0, t->words, d_gs, r->hmat, (uint16_t *)r->tw8, H, 1, MODEL_VOCAB, n, H, 8 * t->k, t->k, MODEL_L, MODEL_MAD0, MODEL_MAD1) ||
         op_dhq(&(DhqArgs){r->tw8, r->dhq + (size_t)n0 * H / 2, r->dhs + (size_t)n0 * H / 32, (long)n * H / 32});
  }
  rc = rc || dev_sync();
  dev_free(d_ids); dev_free(d_gs); free(sc); free(gs); free(ids);
  return rc ? -1 : 0;
}


run *run_new_cfg(const red *rd, const weights *w, int score, const run_cfg *cfg, char *err, size_t errn) {
  run *r = calloc(1, sizeof *r);
  r->rd = rd;
  r->w = w;
  r->chunk = r->chunk_max = CH;
  r->score = score;
  r->score_block = score ? SCORE_BLOCK : 0;
  // the pool's default: 512k tokens. The whole 1M context (10 KiB of fp8 KV and 768 bytes of pooled keys and RoPE a token) no longer fits the R9700
  // beside the 5-bit core (about 34.4 of 34.21 GB), and more sessions need ~180 MB each (recurrent state, 4 checkpoints, the
  // drafter's ring); kv.gpu_tokens in redline.yml sets another
  static const run_geom geom = {.name = "Qwen4-35B-A3B", .page = PAGE, .max_ctx = MODEL_MAX_CTX, .ctx_one = MODEL_MAX_CTX / 2, .ctx_many = MODEL_MAX_CTX / 2, .max_sessions = MAXSESS, .ck_one = CKPT_MAX, .ck_many = 4};
  const run_cfg none = {0};
  if (run_base_size((run_base *)r, cfg ? cfg : &none, &geom, err, errn)) { free(r); return NULL; }
  r->live_resume = 1;
  r->cut_landmarks = 1;
  r->verify_rows = VMAX;
  r->batch_cap = VMAX;
  r->batch_rows = VMAX;
  r->draft_block = DRF_BLOCK;
  r->row_ms = SPEC_MS[0], r->row_ms_n = 4;
  r->sb = (char *)r->ss;
  r->ssz = sizeof(sess);
  SETCUR(r, &r->ss[0]);
  r->nbmax = (r->max_ctx + PAGE - 1) / PAGE;
  int ok = 1;
#define A_(p, n) ((p) = alloc(r, (size_t)(n), &ok))
  if (bind(r)) {
    snprintf(err, errn, "%s", r->err);
    run_free(r);
    return NULL;
  }
  {   // the H128 that tq_embed rotates back with (the embedding, and the head's rows for the drafter's 4-bit copy)
    float hm[128 * 128];
    for (int i = 0; i < 128; i++)
      for (int j = 0; j < 128; j++) hm[i * 128 + j] = (float)((__builtin_popcount(i & j) & 1 ? -1.0 : 1.0) / sqrt(128.0));
    A_(r->hmat, sizeof hm);
    if (ok && dev_upload(r->hmat, hm, sizeof hm)) ok = 0;
  }
  const long M = CH;
  A_(r->ids, M * 4); A_(r->pos, M * 4); A_(r->rp, M * 4); A_(r->bp, (M / 4 + 2) * 4); A_(r->cu, 8); A_(r->su, 4); A_(r->cu1, (VMAX + 1) * 4); A_(r->su1, VMAX * 4); A_(r->ci, 4); A_(r->hi, 4);
  A_(r->st, M * ST * 2); A_(r->hcw, HC_WORK(M, H, MODEL_HC, MODEL_HC_RANK) * 2);
  A_(r->mixed, M * H * 2); A_(r->inj, M * MODEL_HC * 2); A_(r->yb, M * H * 2);
  A_(r->fin, H * 2); A_(r->lastrow, ST * 2); A_(r->lg, (size_t)MODEL_VOCAB * 2);
  A_(r->pk_out, 4); A_(r->gcnt, (HV + HQK) * 4); A_(r->mixcnt, H / 256 * 4);
  A_(r->qkv, M * DIM * 2); A_(r->z, M * HV * GD * 2); A_(r->ba, M * 2 * HV * 2);
  A_(r->gq, M * HQK * GD * 2); A_(r->gk, M * HQK * GD * 2); A_(r->gv, M * HV * GD * 2);
  A_(r->gg, M * HV * 4); A_(r->gbeta, M * HV * 4); A_(r->ai, M * HV * 64 * 2);
  A_(r->core, M * HV * GD * 2); A_(r->gy, M * HV * GD * 2);
  A_(r->aqkv, M * QKV * 2); A_(r->q8, M * NQ * HD); A_(r->agate, M * NQ * HD * 2); A_(r->aout, M * NQ * HD * 2); A_(r->asg, M * NQ * HD * 2);
  A_(r->iqkv, M * 640 * 2); A_(r->iq, M * 512 * 2); A_(r->iids, M * IDX_KSEL * 4); A_(r->scr, (size_t)SCR_ELEMS * 4);
  A_(r->sa_po, (size_t)M * NKV * SA_SEG * 16 * HD * 2); A_(r->sa_pm, (size_t)M * NKV * SA_SEG * 16 * 4); A_(r->sa_pl, (size_t)M * NKV * SA_SEG * 16 * 4);   // each of a chunk's queries
  A_(r->rope, ((size_t)r->nbmax * PAGE + CH + 4) * MODEL_ROPE_DIM * 2); A_(r->one, 4);   // the table and, behind it, a chunk's image rows
  // the dense attention's partials: 8 slots for each (sequence, KV head) of 16 rows (a query keeps at most DENSE_END keys: 3 segments)
  A_(r->po, (size_t)VMAX * NKV * 8 * 16 * HD * 2); A_(r->pm, VMAX * NKV * 8 * 16 * 4); A_(r->pl, VMAX * NKV * 8 * 16 * 4);
  A_(r->rlog, (size_t)M * MODEL_EXPERTS * 2); A_(r->ridx, M * MODEL_TOPK * 4); A_(r->rw, M * MODEL_TOPK * 2);
  A_(r->y1, (size_t)EXG * MODEL_TOPK * 2 * MODEL_INTER * 2); A_(r->y2, (size_t)EXG * MODEL_TOPK * H * 2);
  A_(r->acc, (size_t)EXG * MODEL_TOPK * SPLITS * H * 4); A_(r->cnt, (size_t)EXG * MODEL_TOPK * 8 * 4);
  // the trellis projections' workspace (the row blocks and the extra workgroups) and prefill buffers
  A_(r->tacc, (size_t)TQ_MAXS * ((DIM + HV * GD) / 256 + 640 / 16) * 4096 * 4); A_(r->tcnt, 256 * 4);
  A_(r->txq, (size_t)CH * 4096); A_(r->tsa, (size_t)CH * 4); A_(r->tw8, (size_t)(DIM + HV * GD) * H);
  A_(r->sgv, M * 2); A_(r->sup, M * MODEL_INTER * 2); A_(r->sgt, M * MODEL_INTER * 2); A_(r->sact, M * MODEL_INTER * 2);
  A_(r->sh, M * H * 2);
  const size_t slots = (size_t)M * MODEL_TOPK, gmax = slots / 64 + MODEL_EXPERTS;
  A_(r->eqx, slots * EQX); A_(r->eqd, slots * EQD); A_(r->y1s, slots * 2 * MODEL_INTER * 2); A_(r->y2s, slots * H * 2);
  A_(r->epos, slots * 4); A_(r->ge, gmax * 4); A_(r->grow, gmax * 4); A_(r->grows, gmax * 4); A_(r->rtok, slots * 4);
  A_(r->pe, M * H * 2); A_(r->pkey, M * ST * 2); A_(r->pval, M * H * 2); A_(r->pgv, M * ST * 2); A_(r->pgvn, M * ST * 2);
  if (score) {
    A_(r->sfin, (size_t)SCORE_BLOCK * H * 2); A_(r->slg, (size_t)SCORE_BLOCK * MODEL_VOCAB * 2);
  }
  for (int l = 0; l < r->nl; l++) r->ngdn += !r->L[l].attn;
  A_(r->spec_cv, (size_t)r->ngdn * VMAX * DIM * 2); A_(r->spec_xin, (size_t)r->ngdn * VMAX * DIM * 2); A_(r->spec_ba, (size_t)r->ngdn * VMAX * 2 * HV * 2);
  A_(r->d_alog_tbl, (size_t)r->ngdn * sizeof(void *)); A_(r->d_dtb_tbl, (size_t)r->ngdn * sizeof(void *)); A_(r->d_vn, 4);
  A_(r->vfin, (size_t)VMAX * H * 2); A_(r->vlg, (size_t)VMAX * MODEL_VOCAB * 2);
  A_(r->b_cu, (MAXSESS + 1) * 4); A_(r->b_n, MAXSESS * 4); A_(r->b_slot, VMAX * 4); A_(r->b_vbt, (size_t)VMAX * r->nbmax * 4);
  A_(r->b_ssm, MAXSESS * sizeof(void *)); A_(r->b_conv, MAXSESS * sizeof(void *)); A_(r->b_pin, MAXSESS * sizeof(void *)); A_(r->b_pout, MAXSESS * sizeof(void *));
  A_(r->b_raw, MAXSESS * sizeof(void *));
  A_(r->vam, VMAX * 4); A_(r->vsp, VMAX * sizeof(SampParams)); A_(r->idt, MODEL_VOCAB * 4);
  // the drafter: a complete model's file with its tensors, not a scoring run (nor a test that leaves it out); found by a tensor the quantiser keeps in bf16
  if (!score && !(cfg && cfg->no_drafter) && r->nl == MODEL_LAYERS && red_find(rd, "drafter.norm.weight")) {
    if (dr_bind(r)) {
      snprintf(err, errn, "%s", r->err);
      run_free(r);
      return NULL;
    }
    r->dr_on = 1;
    A_(r->dr_auxp, (size_t)DR_CTX * MODEL_DRAFT_AUX * 2); A_(r->dr_auxv, (size_t)(2 * VMAX + 1) * MODEL_DRAFT_AUX * 2);   // a batched step ingests a session's rows from any of them: fc reads 17
    const int B = DRF_BLOCK * r->nsess;   // a block a session: the batched step drafts for all of them at once
    if (drf_alloc(&r->db, DR_CTX, B)) { snprintf(err, errn, "drafter: %s", dev_error()); run_free(r); return NULL; }
    A_(r->dr_Y, (size_t)(B - 1) * MODEL_VOCAB * 2);
    A_(r->dhq, (size_t)MODEL_VOCAB * H / 2); A_(r->dhs, (size_t)MODEL_VOCAB * H / 32 * 4);
    A_(r->dr_ids, (size_t)B * 4); A_(r->dr_cid, (size_t)MODEL_VOCAB * 4);
    if (drf_batch_alloc(&r->bdr, MAXSESS)) { snprintf(err, errn, "drafter: %s", dev_error()); run_free(r); return NULL; }
  }
  // the vision tower (vision.red), for the requests' images; not for a scoring run, nor the files of the first layers
  if (!score && r->nl == MODEL_LAYERS && red_find(rd, "vision.pos_embed.weight")) {
    char why[256];
    if (vision_bind(&r->vis, rd, w, H, why, sizeof why)) {
      snprintf(err, errn, "%s", why);
      run_free(r);
      return NULL;
    }
    A_(r->vis_rows, (size_t)CH * H * 2);
    r->vision = 1;
  }
  for (int l = 0, g = 0, a = 0; l < r->nl; l++) {
    r->gix[l] = r->L[l].attn ? -1 : g++;
    r->aix[l] = r->L[l].attn ? a++ : -1;
    r->nattn = a;
  }
  for (int l = 0; ok && l < r->nl; l++)
    if (r->L[l].attn) {
      A_(r->kv[l], (size_t)r->pool.pages * KV_PAGE_BYTES);
      A_(r->pooled[l], (size_t)r->pool.pages * (PAGE / 4) * 128 * 2);
    }
  for (int k = 0; ok && k < r->nsess; k++) {
    sess *x = &r->ss[k];
    x->sp = samp_params(0, 1, 0, 1);   // greedy until run_set_sampling
    A_(x->dsp, sizeof(SampParams));
    A_(x->ssm_arena, (size_t)r->ngdn * STATE_ELEMS * 2); A_(x->conv_arena, (size_t)r->ngdn * CONV_ELEMS * 2);
    A_(x->ck_ssm, (size_t)r->ck_n * r->ngdn * STATE_ELEMS * 2); A_(x->ck_conv, (size_t)r->ck_n * r->ngdn * CONV_ELEMS * 2); A_(x->ck_ple, (size_t)r->ck_n * 9 * ST * 2);
    for (int i = 0; i < 2; i++) A_(x->pst[i], 9 * ST * 2);
    A_(x->raw, (size_t)r->nattn * RAW_ROWS * 128 * 2);
    A_(x->bt_d, (size_t)r->nbmax * 4);
    for (int l = 0; r->dr_on && l < DRF_LAYERS; l++) A_(x->ring[l], 2L * DRF_RING * 256);
    if (run_sess_alloc((run_base *)r, (esess *)x, r->nbmax, r->ck_n)) ok = 0;
  }
#undef A_
  if (ok && run_base_pool((run_base *)r, (size_t)r->nattn * PAGE_BYTES / PAGE)) ok = 0;
  if (ok && (!(r->step_h = dev_host_alloc(8 * 4)) || !(r->pe_h = dev_host_alloc((size_t)H * 2)) || !(r->vin_h = dev_host_alloc(sizeof *r->vin_h)) ||
             !(r->vpe_h = dev_host_alloc((size_t)VMAX * H * 2)) || !(r->row_h = dev_host_alloc((size_t)MODEL_VOCAB * 2)) ||
             !(r->dr_h = dev_host_alloc((8 + VMAX + DRF_BLOCK + 2 * 16 * (DRF_BLOCK - 1)) * 4)))) {
    snprintf(r->err, sizeof r->err, "pinned host memory: %s", dev_error());
    ok = 0;
  }
  if (!ok) {
    snprintf(err, errn, "%s", r->err);
    run_free(r);
    return NULL;
  }
  // constants: the fp8 scales of 1, the RoPE table, zeroed split-K tickets
  const float one = 1.0f;
  const int ci = 1;   // the sequence lives in slot 1 of the GDN conv states; slot 0 is the null slot
  if (dev_upload(r->one, &one, 4) || dev_upload(r->ci, &ci, 4) || dev_memset(r->cnt, 0, (size_t)EXG * MODEL_TOPK * 8 * 4) || (r->tcnt && dev_memset(r->tcnt, 0, 256 * 4)) || dev_memset(r->gcnt, 0, (HV + HQK) * 4) || dev_memset(r->mixcnt, 0, H / 256 * 4) ||
      op_rope_table(r->rope, (long)r->nbmax * PAGE, 64, 1.0e7f) ||
      (r->dr_on && head_q4(r))) {
    snprintf(err, errn, "setup: %s", dev_error());
    run_free(r);
    return NULL;
  }
  int cu1[VMAX + 1];
  for (int i = 0; i <= VMAX; i++) cu1[i] = i;
  const uint16_t *tbl[2][MODEL_LAYERS];
  for (int l = 0, g = 0; l < r->nl; l++)
    if (!r->L[l].attn) { tbl[0][g] = r->L[l].alog; tbl[1][g++] = r->L[l].dtb; }
  if (dev_upload(r->d_alog_tbl, tbl[0], (size_t)r->ngdn * sizeof(void *)) || dev_upload(r->d_dtb_tbl, tbl[1], (size_t)r->ngdn * sizeof(void *)) || dev_upload(r->cu1, cu1, sizeof cu1) ||
      setup_sampling(r)) {
    snprintf(err, errn, "setup: %s", dev_error());
    run_free(r);
    return NULL;
  }
  if (r->dr_on) {   // the block's ids after the anchor are the mask token; the head's columns are the token ids; the rings start empty
    int *cid = malloc((size_t)MODEL_VOCAB * 4), ids[DRF_BLOCK * MAXSESS], meta[8] = {0, 0, 0, 0, DRF_BLOCK, 0, 0, 0};
    for (int i = 0; i < MODEL_VOCAB; i++) cid[i] = i;
    for (int i = 0; i < DRF_BLOCK * MAXSESS; i++) ids[i] = MODEL_DRAFT_MASK;
    int rc = !cid || dev_upload(r->dr_cid, cid, (size_t)MODEL_VOCAB * 4) || dev_upload(r->dr_ids, ids, (size_t)DRF_BLOCK * r->nsess * 4) ||
             dev_upload(r->db.meta, meta, sizeof meta);
    for (int k = 0; k < r->nsess; k++)
      for (int l = 0; !rc && l < DRF_LAYERS; l++) rc = dev_memset(r->ss[k].ring[l], 0, 2L * DRF_RING * 256);
    free(cid);
    if (rc) {
      snprintf(err, errn, "setup: %s", dev_error());
      run_free(r);
      return NULL;
    }
  }
  r->dr_from = -1;
  if (r->ng.data) {   // the table is read through the mapped file: keep it in RAM
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGESIZE);
    r->warm = ngram_warm_start(r->ng_lo, r->ng_bytes, pages > 0 && psz > 0 ? (size_t)pages * (size_t)psz : 0);
  }
  if (warm_up(r)) {
    snprintf(err, errn, "%s", r->err);
    run_free(r);
    return NULL;
  }
  return r;
}

run *run_new(const red *rd, const weights *w, int score, char *err, size_t errn) { return run_new_cfg(rd, w, score, NULL, err, errn); }

// ---------------------------------------------------------------------------------------------------- the layers
static int lin_to(run *r, const uint16_t *x, long ldx, wt w, void *y, long ldy, int M, int N, int K) {
  const LinArgs a = {x, w.w, y, ldx, K, ldy, M, N, K, 1, w.s};
  CK(op_lin(&a));
  return 0;
}

// A trellis projection of x [M][K] (rows K apart), M > 1: rows [0, n1) to y (rows ldy apart), [n1, N) to y2 (ldy2), and the 8-bit groups g [ng] of the same x
// in the same launch up to 16 rows (op_tqd_group16); more rows: the prefill path (the input rotated and quantised per row, the weight dequantised, the int8
// GEMM), the groups left to the caller. One row is the callers' (op_tqd_group, op_tqd_post: their fusions).
// K slices, measured at one row (qkv | z 1, q | k | v 4, the outputs 10, which tq_rx_split makes 8 of 4 blocks); the same at 2-16 rows, whose
// rows then equal the one-row kernels' bit for bit (G16G's SQ): a drafted step gives the tokens plain decode would
static int tq_splits(const tqw *t) {
  if (t->K > H) return 10;
  return t->N < DIM + HV * GD ? 4 : 1;
}
static int tq_rows(run *r, const tqw *t, const uint16_t *x, int M, void *y, int ldy, int n1, void *y2, int ldy2, const LinGroup *g, int ng) {
  const int K = t->K;
  if (M <= 16) {
    const int rc = op_tqd_group16(x, K, M, t, n1, y, ldy, y2, ldy2, g, ng, r->tacc, r->tcnt, tq_splits(t), TQ_MAXS, MODEL_MAD0, MODEL_MAD1);
    if (rc < 0) CK(rc);
    return 0;
  }
  CK(op_rotq(x, K, NULL, 0.08838834764831845f, r->txq, r->tsa, M, K, NULL, 0, 0, 0, 0, NULL, 0.f, NULL, NULL));
  CK(op_tq_dequant(t->words, r->tw8, K, MODEL_MAD0, MODEL_MAD1, t->N / 256, t->k, MODEL_L));
  CK(op_mm_i8(r->txq, r->tw8, r->tsa, t->scale, y, M, n1, K, ldy));
  if (n1 < t->N) CK(op_mm_i8(r->txq, r->tw8 + (size_t)n1 * K, r->tsa, t->scale + n1, y2, M, t->N - n1, K, ldy2));
  return 0;
}

// an attention or GDN block's output projection x [M][K] -> r->yb; with one row it also makes the hyper-connection post on r->st (op_tqd_post), which
// forward then skips
static int block_out(run *r, const uint16_t *x, const tqw *t, int M) {
  if (M > 1) return tq_rows(r, t, x, M, r->yb, H, H, NULL, 0, NULL, 0);
  CK(op_tqd_post(x, t, r->yb, r->st, r->inj, r->tacc, r->tcnt, tq_splits(t), MODEL_MAD0, MODEL_MAD1));
  return 0;
}

// several projections of one input x [M][K] in one launch (bf16 outputs); a narrow one (a gate of 1 or 32 columns) shares the grid with the wide ones
typedef struct {
  wt w;
  void *y;
  long ldy;
  int N;
} proj;
static int lin_group(run *r, const uint16_t *x, long ldx, int K, int M, const proj *p, int n) {
  LinMultiArgs a = {x, ldx, M, K, n, {{0}}, 0};
  for (int i = 0; i < n; i++) a.g[i] = (LinGroup){p[i].w.w, p[i].y, K, p[i].ldy, p[i].N, 0, 1, p[i].w.s};
  CK(op_lin_multi(&a));
  return 0;
}

// a block's input projections with the trellis matrix t: its rows and the 8-bit groups p [n] of the same x [M][H], in one launch up to 16 rows
static int tq_in(run *r, const tqw *t, const uint16_t *x, int M, void *y, int ldy, int n1, void *y2, int ldy2, const proj *p, int n) {
  if (M > 16) return tq_rows(r, t, x, M, y, ldy, n1, y2, ldy2, NULL, 0) || lin_group(r, x, H, H, M, p, n) ? -1 : 0;
  LinGroup g[2];
  for (int i = 0; i < n; i++) g[i] = (LinGroup){p[i].w.w, p[i].y, H, p[i].ldy, p[i].N, 0, 1, p[i].w.s};
  if (M > 1) return tq_rows(r, t, x, M, y, ldy, n1, y2, ldy2, g, n);
  CK(op_tqd_group(x, t, n1, y, y2, g, n, r->tacc, r->tcnt, tq_splits(t), MODEL_MAD0, MODEL_MAD1));
  return 0;
}

static int hc_pre(run *r, const hcw *h, const uint16_t *x, uint16_t *mixed, uint16_t *inj, int M, int normed) {
  const HcPreArgs a = {x, h->nw, h->down.w, h->up.w, inj ? h->inj.w : NULL, mixed, inj, r->hcw, M, H, MODEL_HC, MODEL_HC_RANK, MODEL_EPS, normed,
                       h->down.s, h->up.s, inj ? h->inj.s : NULL};
  CK(op_hc_pre(&a));
  return 0;
}

// next: the hc_pre that follows (NULL: something else writes the stream first); with more than one row the post also makes its norm. Returns
// whether it did (that hc_pre's `normed`: 1, or 2 when it also left the norm's 8-bit codes for that hc_pre's projections, past 16 rows), or -1.
static int hc_post(run *r, const uint16_t *x, const uint16_t *y, const uint16_t *inj, int M, const hcw *next) {
  const int fuse = next && M > 1, codes = fuse && M > 16;
  int8_t *xq = NULL;
  float *xs = NULL;
  if (codes && op_lin_xq(&xq, &xs)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  const HcPostArgs a = {x, y, inj, r->st, M, H, MODEL_HC, fuse ? next->nw : NULL, fuse ? r->hcw : NULL, MODEL_EPS, xq, xs, codes ? (float *)r->hcw : NULL};
  CK(op_hc_post(&a));
  return fuse + codes;
}

// The n-gram layer's rows for M tokens at S..: the host's hash and gather from the file's table
static int ngram_embed(run *r, const layer *y, int M, int S, uint16_t *out) {
  if (!r->ng.data) { snprintf(r->err, sizeof r->err, "the n-gram table is not in the weights file"); return -1; }
  int32_t *hist = malloc((size_t)(2 + M) * 4);
  int64_t *rows = malloc((size_t)M * NGRAM_HEADS * 8);
  hist[0] = S >= 2 ? CUR(r)->tok[S - 2] : TOK_EOS;
  hist[1] = S >= 1 ? CUR(r)->tok[S - 1] : TOK_EOS;
  memcpy(hist + 2, CUR(r)->tok + S, (size_t)M * 4);
  int rc = ngram_rows(hist, M, y->mult, y->size, y->off, TOK_EOS, rows);
  if (rc) snprintf(r->err, sizeof r->err, "n-gram hash out of range");
  if (!rc) {
    rc = ngram_gather(&r->ng, rows, M * NGRAM_HEADS, out, ngram_warm_state(r->warm) != NGRAM_RESIDENT);
    if (rc) snprintf(r->err, sizeof r->err, "n-gram row outside the table");
  }
  free(hist);
  free(rows);
  return rc ? -1 : 0;
}

static void *pre_main(void *p) {
  run *r = p;
  r->pre.rc = ngram_embed(r, r->pre.y, r->pre.M, r->pre.S, r->pre.e);
  return NULL;
}

// the gather of the next chunk's rows (tokens CUR(r)->tok[S - 2 .. S + M), in place already), on a thread; done inline if no thread starts
static void pre_start(run *r, const layer *y, int S, int M) {
  if (!(r->pre.e = malloc((size_t)M * H * 2))) return;
  r->pre.y = y;
  r->pre.S = S;
  r->pre.M = M;
  r->pre.on = 1;
  if (pthread_create(&r->pre.th, NULL, pre_main, r)) pre_main(r), r->pre.on = 2;
}

// its rows if it gathered chunk (S, M), else NULL; either way it is over
static uint16_t *pre_take(run *r, int S, int M, int *rc) {
  if (!r->pre.on) return NULL;
  if (r->pre.on == 1) pthread_join(r->pre.th, NULL);
  r->pre.on = 0;
  if (r->pre.S == S && r->pre.M == M) { *rc = r->pre.rc; return r->pre.e; }
  free(r->pre.e);
  return NULL;
}

static void pre_drop(run *r) {
  int rc;
  free(pre_take(r, -1, 0, &rc));
}

static int ple(run *r, const layer *y, int M, int S) {
  if (r->bn) {   // a batched step: each session's rows from its own history, gathered before the launches (run_batch_step)
    CK(lin_to(r, r->pe, H, y->pkey, r->pkey, ST, M, ST, H));
    CK(lin_to(r, r->pe, H, y->pval, r->pval, H, M, H, H));
    const PleGateArgs g = {r->st, r->pkey, r->pval, y->pnk, y->pnq, y->pnc, r->pgv, r->pgvn, ST, M, MODEL_EPS};
    CK(op_ple_gate(&g));
    const BPleConvArgs c = {r->pgv, r->pgvn, y->pconv, (const uint16_t *const *)r->b_pin, r->b_cu, r->bn, r->st, ST};
    CK(op_bple_conv(&c, M));
    return 0;
  }
  if (!r->pe_ready && r->vfy) {   // a verify step: pinned and async, so the host does not wait for the GPU here
    if (ngram_embed(r, y, M, S, r->vpe_h)) return -1;
    CK(dev_upload_async(r->pe, r->vpe_h, (size_t)M * H * 2));
  } else if (!r->pe_ready) {
    int rc = 0;
    uint16_t *e = pre_take(r, S, M, &rc);
    if (!e && (!(e = malloc((size_t)M * H * 2)) || (rc = ngram_embed(r, y, M, S, e)))) rc = -1;
    if (rc) { free(e); return -1; }
    rc = dev_upload(r->pe, e, (size_t)M * H * 2);
    free(e);
    if (rc) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
    if (r->next_M) pre_start(r, y, r->next_S, r->next_M);   // the next chunk's rows while the GPU runs this one
    r->next_M = 0;
  }
  CK(lin_to(r, r->pe, H, y->pkey, r->pkey, ST, M, ST, H));
  CK(lin_to(r, r->pe, H, y->pval, r->pval, H, M, H, H));
  const PleGateArgs g = {r->st, r->pkey, r->pval, y->pnk, y->pnq, y->pnc, r->pgv, r->pgvn, ST, M, MODEL_EPS};
  CK(op_ple_gate(&g));
  const PleConvArgs c = {r->pgv, r->pgvn, y->pconv, CUR(r)->pst[CUR(r)->ple_cur], CUR(r)->pst[!CUR(r)->ple_cur], r->st, ST, M};
  CK(op_ple_conv(&c));
  if (!r->vfy) CUR(r)->ple_cur = !CUR(r)->ple_cur;   // a verify step's state is made by the commit, from the accepted rows
  return 0;
}

// a GDN layer's block on x = r->mixed [M][2048] -> r->yb; S tokens came before (their conv window and recurrence are the initial state)
static int gdn(run *r, int l, int M, int S) {
  const layer *y = &r->L[l];
  uint16_t *cs = CONV(r, l);   // [2][DIM][3]: slot 1 is the sequence, slot 0 the null slot
  const size_t gi = (size_t)r->gix[l];
  uint16_t *ba = r->vfy ? r->spec_ba + gi * VMAX * 2 * HV : r->ba;   // a verify step keeps the gates for its commit
  const proj in[] = {{y->wb, ba, 2 * HV, HV}, {y->wa, ba + HV, 2 * HV, HV}};
  CK(tq_in(r, &y->tin, r->mixed, M, r->qkv, DIM, DIM, r->z, HV * GD, in, 2));
  if (r->bn) {   // a batched step: each session's rows from its own state, as its verify step
    uint16_t *cv = r->spec_cv + gi * VMAX * DIM;
    const BConvArgs bc = {r->qkv, DIM, y->conv, r->b_conv, (long)r->gix[l] * CONV_ELEMS + DIM * 3, 0, cv, r->spec_xin + gi * VMAX * DIM, 0, r->b_cu, NULL, DIM};
    CK(op_conv_spec_batch(&bc, r->bn));
    const BGdnArgs bg = {cv, ba, DIM, 2 * HV, 0, 0, r->d_alog_tbl, r->d_dtb_tbl, r->b_ssm, STATE_ELEMS, r->b_cu, NULL, r->core, HV * GD, r->gix[l], 1};
    CK(op_gdn_spec_batch(&bg, r->bn));
    const GnormArgs g = {r->core, r->z, y->gnorm, r->gy, GD, GD, GD, M * HV, MODEL_EPS};
    CK(op_gnorm(&g));
  } else if (r->vfy) {   // the rows as M decode steps from the untouched state; their conv inputs and outputs are stashed for the commit
    uint16_t *cv = r->spec_cv + gi * VMAX * DIM;
    CK(op_conv_spec(r->qkv, DIM, y->conv, cs + (size_t)DIM * 3, cv, r->spec_xin + gi * VMAX * DIM, DIM, M));
    const GSpArgs gs = {cv, ba, y->alog, y->dtb, SSM(r, l), r->core, NULL, M, 0, DIM, 2 * HV, HV * GD, 0, 0, 0, 0, NULL, NULL};
    CK(op_gdn_spec(&gs, 1));
    const GnormArgs g = {r->core, r->z, y->gnorm, r->gy, GD, GD, GD, M * HV, MODEL_EPS};
    CK(op_gnorm(&g));
  } else if (M == 1 && S > 0) {   // decode step
    const GdnDecArgs d = {r->qkv, y->conv, cs + (size_t)DIM * 3, r->ba, y->alog, y->dtb, SSM(r, l), r->core, r->z, y->gnorm, r->gy, r->gcnt, MODEL_EPS};   // the conv, the step, the output norm
    CK(op_gdn_decode_norm(&d));
  } else {
    const GCArgs gc = {r->qkv, DIM, y->conv, NULL, cs, (long)DIM * 3, 3, 1, r->ci, r->hi, r->cu, r->ba + HV, 2 * HV, r->ba, 2 * HV,
                       y->alog, y->dtb, r->gq, r->gk, r->gv, r->gg, r->gbeta, M, 1, HQK, HV, 0, -1, 0};
    CK(op_gdn_conv(&gc, 64));
    const CSArgs c = {r->qkv, DIM, cs, (long)DIM * 3, 3, 1, r->ci, r->hi, r->cu, DIM, 1, 1, 1, 1, 0, -1};
    CK(op_conv_state(&c));
    CK(op_gdn_cumsum(r->gg, M, HV));
    const GKArgs k = {r->gk, r->gbeta, r->gg, r->ai, NULL, NULL, M, HV, HQK, 0};
    CK(op_gdn_kkt(&k, (M + 63) / 64));
    const GSArgs s = {r->gq, r->gk, r->gv, r->gg, r->gbeta, r->ai, r->core, S ? SSM(r, l) : NULL, SSM(r, l), NULL, NULL, NULL, NULL,
                      0.08838834764831845f, M, HV, HQK, S > 0, 1, 0, 0};
    CK(op_gdn_scan(&s, 1));
    const GnormArgs g = {r->core, r->z, y->gnorm, r->gy, GD, GD, GD, M * HV, MODEL_EPS};
    CK(op_gnorm(&g));
  }
  return block_out(r, r->gy, &y->tout, M);
}

// The attention of a batched step, its projections in r->aqkv / r->iqkv: every row is its own sequence with its session's page table (row t's at b_vbt + t * nbmax;
// the cache slot of position p of row t is t * nbmax * PAGE + p, so the shared cache-write kernel finds the page through that table). The dense sessions' rows take
// the split-KV kernel, the others (bsel..) the indexer's selection, as each session's own verify step would.
static int attention_batch(run *r, int l, int M) {
  const layer *y = &r->L[l];
  uint8_t *kv = r->kv[l];
  KV_STRIDES;
  const QKArgs qk = {r->aqkv, r->aqkv + NQ * HD * 2, r->aqkv + NQ * HD * 2 + NKV * HD, r->q8, r->agate, y->qn, y->kn, r->rope, r->rp, r->b_slot, r->b_vbt, kv,
                     kv + HD, r->one, r->one, r->one, QKV, QKV, QKV, NQ * HD, NQ * HD, MODEL_ROPE_DIM, 1, block_st, page_st, head_st, PAGE, 10, NQ, NKV, HD,
                     MODEL_ROPE_DIM, MODEL_ROPE_DIM / 2, 1, MODEL_EPS, 1.0f};
  CK(op_qk_rope_cache(&qk, M));
  const BIdxArgs bi = {r->iqkv, 640, y->iqn, y->ikn, r->rope, r->pos, r->rp, r->iq, 512, r->b_raw, (long)r->aix[l] * RAW_ROWS * 128, r->pooled[l], r->b_vbt, r->nbmax,
                       r->b_cu, NULL, r->bn, MODEL_EPS};
  CK(op_bidx_q(&bi, M));
  CK(op_bidx_pool(&bi, M));
  const int rd = r->bc[r->bsel];   // rows of the dense sessions
  if (rd) {
    const AVArgs av = {r->q8, NQ * HD, HD, kv, kv + HD, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, NQ * HD, HD, r->cu1, r->su1, r->b_vbt,
                       r->nbmax, r->one, r->one, r->one, 0.0625f, r->po, r->pm, r->pl, 8 * rd, NQ / NKV, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, 8, ATT_SEG};
    CK(op_attn_verify(&av, NKV, rd, 1, HD));
  }
  if (rd < M) {
    long ld = 0;   // the blocks of the last query of any sparse session (a recorded step: of any position)
    for (int i = r->bsel; i < r->bn; i++) ld = (r->bpos[i] + r->bc[i + 1] - r->bc[i]) / 4 > ld ? (r->bpos[i] + r->bc[i + 1] - r->bc[i]) / 4 : ld;
    if (r->rec) ld = r->max_ctx / 4;
    const IdxSelArgs is = {r->iq, 512, r->pooled[l], r->b_vbt, r->scr, ld, r->iids, r->pos, rd, (int)ld};   // each session's queries against its own pooled keys
    CK(op_bidx_select(&is, r->b_cu, r->nbmax, r->bsel, r->bn - r->bsel, M - rd));
    const size_t q0 = (size_t)rd * NQ * HD;
    const AVSelArgs sa = {{r->q8 + q0, NQ * HD, HD, kv, kv + HD, block_st, page_st, head_st, block_st, page_st, head_st, r->aout + q0, NQ * HD, HD, NULL, NULL,
                           r->b_vbt + (size_t)rd * r->nbmax, r->nbmax, r->one, r->one, r->one, 0.0625f, r->sa_po, r->sa_pm, r->sa_pl, 8 * (M - rd),
                           NQ / NKV, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, SA_SEG, ATT_SEG},
                          r->iids + (size_t)rd * IDX_KSEL, r->pos + rd, IDX_KSEL};
    CK(op_attn_verify_sel(&sa, NKV, M - rd));
  }
  const SgateArgs sg = {r->aout, r->agate, r->asg, (long)M * NQ * HD};
  CK(op_sgate(&sg));
  return block_out(r, r->asg, &y->tout, M);
}

// an attention layer's block on r->mixed -> r->yb: dense attention below position 2,051, the indexer's selection and sparse attention from there
static int attention(run *r, int l, int M, int S) {
  const layer *y = &r->L[l];
  uint8_t *kv = r->kv[l];
  const proj in[] = {{y->iqk, r->iqkv, 640, 640}};   // the indexer's queries and raw keys too
  CK(tq_in(r, &y->tin, r->mixed, M, r->aqkv, QKV, QKV, NULL, 0, in, 1));
  KV_STRIDES;
  if (r->bn) return attention_batch(r, l, M);
  const QKArgs qk = {r->aqkv, r->aqkv + NQ * HD * 2, r->aqkv + NQ * HD * 2 + NKV * HD, r->q8, r->agate, y->qn, y->kn, r->rope, r->rp, r->pos, CUR(r)->bt_d, kv,
                     kv + HD, r->one, r->one, r->one, QKV, QKV, QKV, NQ * HD, NQ * HD, MODEL_ROPE_DIM, 1, block_st, page_st, head_st, PAGE, 10, NQ, NKV, HD,
                     MODEL_ROPE_DIM, MODEL_ROPE_DIM / 2, 1, MODEL_EPS, 1.0f};
  CK(op_qk_rope_cache(&qk, M));
  // the indexer's side: the queries, the raw keys, the pooled key of every block this chunk completes
  const IdxQArgs iq = {r->iqkv, 640, y->iqn, r->rope, r->pos, r->rp, r->iq, 512, RAW(r, l), M, MODEL_EPS};
  CK(op_idx_q(&iq));
  const IdxPoolArgs ip = {RAW(r, l), y->ikn, r->rope, r->pos, r->pooled[l], CUR(r)->bt_d, M, MODEL_EPS, r->bp};
  CK(op_idx_pool(&ip));
  const IdxCarryArgs ic = {RAW(r, l), r->pos, NULL, M};
  if (!r->vfy && (S + M) / 4 > S / 4 && (S + M) % 4) CK(op_idx_carry(&ic));   // a verify step's carry is the commit's (it keeps the accepted rows)
  if (S + M > DENSE_END) {   // some query keeps fewer than all its blocks: select, then attend to the selection
    const long ld = r->rec ? r->max_ctx / 4 : (S + M) / 4;   // the blocks of the chunk's last query (a recorded step: of any position)
    const int qb = M <= SCR_ELEMS / ld ? M : (int)(SCR_ELEMS / ld) & ~15;
    for (int q0 = 0; q0 < M; q0 += qb) {
      const IdxSelArgs is = {r->iq, 512, r->pooled[l], CUR(r)->bt_d, r->scr, ld, r->iids, r->pos, q0, (int)ld};
      CK(op_idx_select(&is, M - q0 < qb ? M - q0 : qb));
    }
    // every query attends to its own selection on the fp8 WMMA verify kernel: a decode step splits the keys into segments, a chunk takes one block and one segment a query
    const AVSelArgs sa = {{r->q8, NQ * HD, HD, kv, kv + HD, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, NQ * HD, HD, NULL, NULL, CUR(r)->bt_d, 0,
                           r->one, r->one, r->one, 0.0625f, r->sa_po, r->sa_pm, r->sa_pl, M <= 16 ? 8 * M : 1, NQ / NKV, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, M <= 16 ? SA_SEG : 1, M <= 16 ? ATT_SEG : CHUNK_SEG},
                          r->iids, r->pos, IDX_KSEL};
    CK(op_attn_verify_sel(&sa, NKV, M));
  } else if (M <= 16 && S > 0) {   // a decode step, or a few tokens after a prompt: split-KV attention
    // each token a sequence of its own with 8 segments, its keys split by its own position: a verify step's rows are decode steps bit for bit (one
    // block table for all: stride 0)
    const AVArgs av = {r->q8, NQ * HD, HD, kv, kv + HD, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, NQ * HD, HD, M == 1 ? r->cu : r->cu1,
                       M == 1 ? r->su : r->su1, CUR(r)->bt_d, 0, r->one, r->one, r->one, 0.0625f, r->po, r->pm, r->pl, 8 * M, NQ / NKV, PAGE, 16, NULL, 0, 0, NULL, 0, 0, 0, 8, ATT_SEG};
    CK(op_attn_verify(&av, NKV, M, 1, HD));
  } else {
    const APArgs ap = {r->q8, NQ * HD, HD, kv, kv + HD, block_st, page_st, head_st, block_st, page_st, head_st, r->aout, NQ * HD, HD, r->cu, r->su, CUR(r)->bt_d, r->nbmax,
                       r->one, r->one, r->one, 0.0625f, NQ / NKV, PAGE, (M + 127) / 128, NULL, 0, 0, NULL, 0, 0, 0, 0};
    CK(op_attn_prefill(&ap, NQ, 1, 8, 2, HD));
  }
  const SgateArgs sg = {r->aout, r->agate, r->asg, (long)M * NQ * HD};
  CK(op_sgate(&sg));
  return block_out(r, r->asg, &y->tout, M);
}

// the MoE of one layer on x [m][2048] (m <= CH) -> out; post: the combine also makes the hyper-connection post on r->st with r->inj, and with nw
// (2-16 rows) the next pre's norm of it into r->hcw
static int moe(run *r, const layer *y, const uint16_t *x, uint16_t *out, int m, int post, const uint16_t *nw) {
  const int slots = m * MODEL_TOPK;
  const proj in[] = {{y->gate, r->rlog, MODEL_EXPERTS, MODEL_EXPERTS}, {y->sg, r->sgt, MODEL_INTER, MODEL_INTER}, {y->su, r->sup, MODEL_INTER, MODEL_INTER},
                     {y->sgate, r->sgv, 1, 1}};   // the router and the shared expert's gate, up and output gate
  CK(lin_group(r, x, H, H, m, in, 4));
  const RouteArgs ra = {r->rlog, r->ridx, r->rw, m, r->sgt, r->sup, r->sact, MODEL_INTER, MODEL_INTER, MODEL_INTER, MODEL_INTER};   // and the shared expert's activation
  if (m == 1) {   // a decode step: the routing in the gate_up's launch, the shared expert's down and the combine in the down's (op_exp)
    const ExpArgs up = {x, r->ridx, y->guw, y->gus, r->acc, r->cnt, r->y1, H, 2 * MODEL_INTER, 0, 0, 0, 0, MODEL_TOPK, H, 0, MODEL_MAD0, MODEL_MAD1,
                        2 * MODEL_INTER, SPLITS, slots, 0, &ra, NULL, NULL, NULL, y->eb};
    CK(op_exp(&up));
    const CombineArgs ca = {r->y2, r->rw, out, m, H, NULL, r->sh, r->sgv, post ? r->st : NULL, r->inj, NULL, NULL, 0};
    const ExpShared sd = {r->sact, y->sd.w, y->sd.s, MODEL_INTER};
    const ExpArgs dn = {r->y1, r->ridx, y->dnw, y->dns, r->acc, r->cnt, r->y2, 2 * MODEL_INTER, H, 0, 0, 0, 0, 1, MODEL_INTER, 0, MODEL_MAD0, MODEL_MAD1, H, SPLITS,
                        slots, 1, NULL, &ca, &sd, r->mixcnt, y->eb};
    CK(op_exp(&dn));
    return 0;
  }
  CK(op_route(&ra));
  CK(lin_to(r, r->sact, MODEL_INTER, y->sd, r->sh, H, m, H, MODEL_INTER));
  if (m >= EXG) {   // sort the slots by expert: each expert's weights are decoded once a group of up to 64 rows, not once a slot
    const int groups = slots / 64 + MODEL_EXPERTS;
    const ESortArgs es = {r->ridx, r->epos, r->ge, r->grow, r->grows, r->rtok, slots, groups};
    CK(op_esort(&es));
    const EqArgs qx = {x, r->epos, r->eqx, H, EQX, H, slots, 0};
    CK(op_eq(&qx));
    const ExpGArgs up = {r->eqx, r->ge, r->grow, r->grows, r->rtok, y->guw, y->gus, r->y1s, EQX, 2 * MODEL_INTER, 0, 0, H, MODEL_MAD0, MODEL_MAD1, 2 * MODEL_INTER, groups, y->eb};
    CK(op_expg(&up));
    const EqArgs qd = {r->y1s, r->epos, r->eqd, 2 * MODEL_INTER, EQD, MODEL_INTER, slots, 1};
    CK(op_eq(&qd));
    const ExpGArgs dn = {r->eqd, r->ge, r->grow, r->grows, NULL, y->dnw, y->dns, r->y2s, EQD, H, 0, 0, MODEL_INTER, MODEL_MAD0, MODEL_MAD1, H, groups, y->eb};
    CK(op_expg(&dn));
    const CombineArgs ca = {r->y2s, r->rw, out, m, H, r->epos, r->sh, r->sgv, post ? r->st : NULL, r->inj, NULL, NULL, 0};
    CK(op_combine(&ca));
  } else {
    ExpArgs up = {x, r->ridx, y->guw, y->gus, r->acc, r->cnt, r->y1, H, 2 * MODEL_INTER, 0, 0, 0, 0, MODEL_TOPK, H, 0, MODEL_MAD0, MODEL_MAD1,
                  2 * MODEL_INTER, SPLITS, slots, 0, NULL, NULL, NULL, NULL, y->eb};
    CK(op_exp(&up));
    ExpArgs dn = {r->y1, r->ridx, y->dnw, y->dns, r->acc, r->cnt, r->y2, 2 * MODEL_INTER, H, 0, 0, 0, 0, 1, MODEL_INTER, 0, MODEL_MAD0, MODEL_MAD1, H, SPLITS, slots,
                  1, NULL, NULL, NULL, NULL, y->eb};
    CK(op_exp(&dn));
    const CombineArgs ca = {r->y2, r->rw, out, m, H, NULL, r->sh, r->sgv, post ? r->st : NULL, r->inj, nw, nw ? r->hcw : NULL, MODEL_EPS};
    CK(op_combine(&ca));
  }
  return 0;
}

static float bf2f(uint16_t b) {
  const uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static int moe_rows(run *r, int l, int M, int S) {
  for (int k = 0; k < r->mt_n; k++) {
    const size_t o = (size_t)k * r->mt_cap + S;
    if (r->mt_l[k] == l && S + M <= r->mt_cap &&
        (dev_sync() || dev_download(r->mt_x + o * H, r->mixed, (size_t)M * H * 2) || dev_download(r->mt_i + o * MODEL_TOPK, r->ridx, (size_t)M * MODEL_TOPK * 4) ||
         dev_download(r->mt_w + o * MODEL_TOPK, r->rw, (size_t)M * MODEL_TOPK * 2)))
      return -1;
  }
  return 0;
}

static int out_rows(run *r, int l, int M, int S) {
  for (int k = 0; k < r->ot_n; k++) {
    const size_t o = (size_t)k * r->ot_cap + S;
    if (r->ot_l[k] == l && S + M <= r->ot_cap &&
        (dev_sync() || dev_download(r->ot_x + o * (NQ * HD), r->L[l].attn ? r->asg : r->gy, (size_t)M * NQ * HD * 2) ||
         dev_download(r->ot_s + o * MODEL_INTER, r->sact, (size_t)M * MODEL_INTER * 2)))
      return -1;
  }
  return 0;
}

static int tap_rows(run *r, int l, int M, int S) {
  for (int k = 0; k < r->tap_n; k++)
    if (r->tap_l[k] == l && S + M <= r->tap_cap &&
        (dev_sync() || dev_download(r->tap_h + ((size_t)k * r->tap_cap + S) * H, r->mixed, (size_t)M * H * 2))) {
      snprintf(r->err, sizeof r->err, "%s", dev_error());
      return -1;
    }
  return 0;
}

static int dbg_row(run *r, int idx, int M) {
  if (!r->dbg) return 0;
  uint16_t row[ST];
  if (dev_sync() || dev_download(row, r->st + (size_t)(M - 1) * ST, sizeof row)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  for (int i = 0; i < ST; i++) r->dbg[(size_t)idx * ST + i] = bf2f(row[i]);
  return 0;
}

// The drafter's context: a tap layer's block input of the rows it needs, into the concatenation fc reads. A verify step keeps all its rows (the accepted ones are
// ingested after the commit); a prefill the rows from dr_from on (the window of its last position).
static int dr_tap(run *r, int l, int M, int S) {
  if (l < DR_TAP0 || (l - DR_TAP0) % 4 || (l - DR_TAP0) / 4 >= 5) return 0;
  const int k = (l - DR_TAP0) / 4;
  if (r->vfy) {
    const DPutArgs pu = {r->mixed, r->dr_auxv, MODEL_DRAFT_AUX, k, M};
    CK(op_drf_put(&pu));
  } else if (r->dr_from >= 0 && S + M > r->dr_from) {
    const int lo = S > r->dr_from ? S : r->dr_from;
    const DPutArgs pu = {r->mixed + (size_t)(lo - S) * H, r->dr_auxp + (size_t)(lo - r->dr_from) * MODEL_DRAFT_AUX, MODEL_DRAFT_AUX, k, S + M - lo};
    CK(op_drf_put(&pu));
  }
  return 0;
}

static int forward_dev(run *r, int M, int S);
static int pages_ensure(run *r, sess *s, int upto);

// Positions (layers/vit_qwen.h): a chunk's mixed rows go behind the table's last position.
static int rope_rows(run *r, int S, int M, int *rp, int *bp) {
  if (!vis_rope_rows(r->rope, MODEL_ROPE_DIM, r->nbmax * PAGE, CUR(r)->img, CUR(r)->nimg, S, M, rp, bp)) return 0;
  snprintf(r->err, sizeof r->err, "the positions of an image: %s", dev_error());
  return -1;
}

// The tower's output of one image of the next prefill, into host memory (the device holds one image's at a time, and nothing between requests)
static int vis_features(run *r, int i) {
  const run_image *m = &r->pimg[i];
  const size_t bytes = (size_t)m->gh * m->gw * H * 2;
  float *px = vis_patches(m->rgb, 2 * m->gh, 2 * m->gw);
  uint16_t *out = dev_alloc(bytes);
  int rc = !px || !out || !(r->vis_feat[i] = malloc(bytes));
  rc = rc || vision_forward(&r->vis, px, 1, 2 * m->gh, 2 * m->gw, out, NULL) || dev_download(r->vis_feat[i], out, bytes);
  free(px);
  dev_free(out);
  if (rc) snprintf(r->err, sizeof r->err, "the vision tower on a %d x %d image: %s", m->gw * MODEL_IMAGE_FACTOR, m->gh * MODEL_IMAGE_FACTOR, dev_error());
  return rc ? -1 : 0;
}

// One chunk: CUR(r)->tok[S .. S + M) through every layer; leaves the last row of the stream in r->lastrow
static int forward(run *r, int M, int S) {
  int pos[CH], rp[CH], bp[CH / 4 + 2];
  for (int i = 0; i < M; i++) pos[i] = S + i;
  const int cu[2] = {0, M}, su = S + M;
  const uint8_t hi = S > 0;
  int su1[VMAX];   // a short chunk's attention runs its tokens as sequences of their own
  for (int i = 0; i < M && i < VMAX; i++) su1[i] = S + i + 1;
  if (pages_ensure(r, CUR(r), S + M) || rope_rows(r, S, M, rp, bp)) return -1;
  const size_t nbp = (size_t)(M / 4 + 1) * 4;
  if (r->vfy) {   // a verify step (M <= VMAX): its inputs from pinned memory, async, as decode_step's; a prefill's chunks have no sync between them, so they copy synchronously
    struct vin *v = r->vin_h;
    memcpy(v->ids, CUR(r)->tok + S, (size_t)M * 4);
    memcpy(v->pos, pos, (size_t)M * 4);
    memcpy(v->rp, rp, (size_t)M * 4);
    memcpy(v->bp, bp, nbp);
    memcpy(v->su1, su1, (size_t)M * 4);
    v->cu[0] = 0, v->cu[1] = M, v->su = su, v->hi = hi;
    CK(dev_upload_async(r->ids, v->ids, (size_t)M * 4)); CK(dev_upload_async(r->pos, v->pos, (size_t)M * 4)); CK(dev_upload_async(r->cu, v->cu, 8));
    CK(dev_upload_async(r->rp, v->rp, (size_t)M * 4)); CK(dev_upload_async(r->bp, v->bp, nbp));
    CK(dev_upload_async(r->su, &v->su, 4)); CK(dev_upload_async(r->hi, &v->hi, 1));
    if (M > 1) CK(dev_upload_async(r->su1, v->su1, (size_t)M * 4));
    return forward_dev(r, M, S);
  }
  if (dev_upload(r->ids, CUR(r)->tok + S, (size_t)M * 4) || dev_upload(r->pos, pos, (size_t)M * 4) || dev_upload(r->rp, rp, (size_t)M * 4) || dev_upload(r->bp, bp, nbp) || dev_upload(r->cu, cu, 8) || dev_upload(r->su, &su, 4) ||
      dev_upload(r->hi, &hi, 1) || (M > 1 && M <= VMAX && dev_upload(r->su1, su1, (size_t)M * 4))) {
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    return -1;
  }
  return forward_dev(r, M, S);
}

// The launches of one chunk, its inputs (ids, pos, cu, su, hi) on the device already
static int forward_dev(run *r, int M, int S) {
  CK(embed(r, r->ids, r->st, M, ST, MODEL_HC));
  for (int i = 0; i < CUR(r)->nimg; i++) {   // the tower's features in place of the pads' embeddings (the n-gram layer keeps hashing the pads, as the reference does)
    const run_image *m = &CUR(r)->img[i];
    const int a = m->at > S ? m->at : S, b = m->at + m->gh * m->gw < S + M ? m->at + m->gh * m->gw : S + M;
    if (a >= b || !r->vis_feat[i]) continue;   // features: a prefill's alone, and decode rows are never image tokens
    CK(dev_upload(r->vis_rows, r->vis_feat[i] + (size_t)(a - m->at) * H, (size_t)(b - a) * H * 2));
    CK(op_vis_place(r->vis_rows, r->st + (size_t)(a - S) * ST, b - a, H, MODEL_HC));
  }
  int normed = 0;
  for (int l = 0; l < r->nl; l++) {
    const layer *y = &r->L[l];
    if (y->has_ple && ple(r, y, M, S)) return -1;   // adds to the stream: the post before it cannot make the norm
    CK(hc_pre(r, &y->ha, r->st, r->mixed, r->inj, M, normed));
    if (r->tap_h && tap_rows(r, l, M, S)) return -1;
    if (r->dr_on && dr_tap(r, l, M, S)) return -1;
    if (y->attn ? attention(r, l, M, S) : gdn(r, l, M, S)) return -1;
    if (M > 1 && (normed = hc_post(r, r->st, r->yb, r->inj, M, &y->hm)) < 0) return -1;   // one row: block_out made the post
    CK(hc_pre(r, &y->hm, r->st, r->mixed, r->inj, M, normed));
    const layer *nx = l + 1 < r->nl ? &r->L[l + 1] : NULL;
    const uint16_t *nnw = M > 1 && M <= 16 && nx && !nx->has_ple ? nx->ha.nw : NULL;   // and with 2-16 rows the next pre's norm
    if (moe(r, y, r->mixed, r->yb, M, M <= 16, nnw)) return -1;   // 16 rows or fewer: the combine makes the post (a launch costs more than its work)
    if (r->mt_x && moe_rows(r, l, M, S)) return -1;
    if (r->ot_x && out_rows(r, l, M, S)) return -1;
    if (M <= 16) normed = nnw != NULL;
    else if ((normed = hc_post(r, r->st, r->yb, r->inj, M, nx && !nx->has_ple ? &nx->ha : NULL)) < 0) return -1;
    if (dbg_row(r, l, M)) return -1;
  }
  CK(dev_copy(r->lastrow, r->st + (size_t)(M - 1) * ST, (size_t)ST * 2));
  return 0;
}

// the final mixer, lm_head and the pick of r->lastrow: bf16 logits [MODEL_VOCAB] in r->lg
static int head_dev(run *r) {
  const HcPreArgs a = {r->lastrow, r->mnw, r->mdown.w, r->mup.w, NULL, r->fin, NULL, r->hcw, 1, H, MODEL_HC, MODEL_HC_RANK, MODEL_EPS, 0, r->mdown.s, r->mup.s, NULL};
  CK(op_hc_pre(&a));
  CK(op_tqd_group(r->fin, &r->thead, MODEL_VOCAB, r->lg, NULL, NULL, 0, r->tacc, r->tcnt, tq_splits(&r->thead), MODEL_MAD0, MODEL_MAD1));
  CK(op_sample_rows(r->lg, MODEL_VOCAB, r->idt, MODEL_VOCAB, MODEL_TOK_COUNT, r->pk_out, 1, CUR(r)->dsp, r->pos, 0));   // the step's token, ready if the caller wants it (~3 us)
  return 0;
}

// the pick of the last head_dev: 4 bytes instead of the logits row
static int head_pick(run *r, int32_t *tok) {
  int *h = r->step_h + 5;
  CK(dev_download_async(h, r->pk_out, 4));
  CK(dev_sync());
  *tok = *h;
  return 0;
}

// a bf16 logits row on the device to the host as f32, through pinned memory (a drawn row whose top candidates do not decide it; run_step)
static int row_get(run *r, const uint16_t *row, float *logits) {
  CK(dev_sync());
  CK(dev_download(r->row_h, row, (size_t)MODEL_VOCAB * 2));
  for (int i = 0; i < MODEL_VOCAB; i++) logits[i] = bf2f(r->row_h[i]);
  return 0;
}

static int head_get(run *r, float *logits) {
  if (row_get(r, r->lg, logits)) return -1;
  if (r->dbg) {
    uint16_t f[H];
    if (dev_download(f, r->fin, sizeof f)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
    for (int i = 0; i < H; i++) r->dbg[(size_t)r->nl * ST + i] = bf2f(f[i]);
  }
  return 0;
}

static int head(run *r, float *logits) { return head_dev(r) || head_get(r, logits) ? -1 : 0; }

// A decode step (one token at S > 0) and the head, from a recorded graph. Its inputs go up from pinned memory on the stream; the n-gram rows are gathered on the host
// before the launches, so the step has no host work or synchronous copy inside it (launching it kernel by kernel left ~2.4 ms of gaps in a 14 ms step).
static int decode_step(run *r, int S) {
  const int sp = S + 1 > DENSE_END, par = CUR(r)->ple_cur;
  if (pages_ensure(r, CUR(r), S + 1)) return -1;
  int *h = r->step_h;
  h[0] = CUR(r)->tok[S]; h[1] = S; h[2] = 0; h[3] = 1; h[4] = S + 1;
  int thw[3];
  vis_position(CUR(r)->img, CUR(r)->nimg, S, thw);
  h[6] = thw[0]; h[7] = thw[0] - (S & 3);   // S is past every image
  CK(dev_upload_async(r->rp, h + 6, 4)); CK(dev_upload_async(r->bp, h + 7, 4));
  CK(dev_upload_async(r->ids, h, 4)); CK(dev_upload_async(r->pos, h + 1, 4)); CK(dev_upload_async(r->cu, h + 2, 8)); CK(dev_upload_async(r->su, h + 4, 4));
  int np = 0;
  for (int l = 0; l < r->nl; l++)
    if (r->L[l].has_ple) {
      if (ngram_embed(r, &r->L[l], 1, S, r->pe_h)) return -1;
      CK(dev_upload_async(r->pe, r->pe_h, (size_t)H * 2));
      np = 1;
    }
  r->pe_ready = 1;
  dev_graph **g = &CUR(r)->dg[sp][par];
  int rc = 0;
  if (!*g && !CUR(r)->dg_seen[sp][par]) {
    CUR(r)->dg_seen[sp][par] = 1;
    rc = forward_dev(r, 1, S) || head_dev(r);
  } else {
    if (!*g) {
      if (dev_record_begin()) { r->pe_ready = 0; snprintf(r->err, sizeof r->err, "recording a decode step: %s", dev_error()); return -1; }
      r->rec = 1;
      rc = forward_dev(r, 1, S) || head_dev(r);
      r->rec = 0;
      dev_graph *d = dev_record_end();
      if (!rc && !d) { r->pe_ready = 0; snprintf(r->err, sizeof r->err, "recording a decode step: %s", dev_error()); return -1; }
      *g = d;
    }
    if (!rc && dev_replay(*g)) { r->pe_ready = 0; snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  }
  r->pe_ready = 0;
  CUR(r)->ple_cur = np ? !par : par;   // a recorded step flips the n-gram conv state's buffers without running ple()
  return rc ? -1 : 0;
}

// ---------------------------------------------------------------------------------------------------- run.h
// A checkpoint of the live recurrent state at position CUR(r)->n in slot s: the GDN recurrences and conv windows (two arena copies) and the n-gram layer's conv state. The KV rows and
// the pooled keys are indexed by position, so they need no copy: rows below the position stay valid while later ones are overwritten. A landmark is on the 64 grid, so no
// open indexer block (raw keys) straddles it.
static int ck_save(run *r, int s) {
  const size_t gs = (size_t)r->ngdn * STATE_ELEMS, gc = (size_t)r->ngdn * CONV_ELEMS;
  CK(dev_copy(CUR(r)->ck_ssm + (size_t)s * gs, CUR(r)->ssm_arena, gs * 2));
  CK(dev_copy(CUR(r)->ck_conv + (size_t)s * gc, CUR(r)->conv_arena, gc * 2));
  CK(dev_copy(CUR(r)->ck_ple + (size_t)s * 9 * ST, CUR(r)->pst[CUR(r)->ple_cur], 9 * ST * 2));
  return 0;
}

// The pages of positions below `upto` for session s
static int pages_ensure(run *r, sess *s, int upto) {
  const int need = (upto + PAGE - 1) / PAGE, from = s->pages.ndev;
  if (need <= from) return 0;
  while (s->pages.ndev < need) {
    const int pg = kvpool_page(&r->pool, &s->pages);
    if (pg == -1) { snprintf(r->err, sizeof r->err, "KV pool exhausted (%d pages of %d tokens, the rest held by requests in progress)", r->pool.pages, PAGE); return -1; }
    if (pg < 0) return -1;
    s->pages.dev[s->pages.ndev++] = pg;
  }
  CK(dev_upload(s->bt_d + from, s->pages.dev + from, (size_t)(need - from) * 4));
  return 0;
}

static int ck_restore(run *r, int s) {
  const size_t gs = (size_t)r->ngdn * STATE_ELEMS, gc = (size_t)r->ngdn * CONV_ELEMS;
  CK(dev_copy(CUR(r)->ssm_arena, CUR(r)->ck_ssm + (size_t)s * gs, gs * 2));
  CK(dev_copy(CUR(r)->conv_arena, CUR(r)->ck_conv + (size_t)s * gc, gc * 2));
  CK(dev_copy(CUR(r)->pst[0], CUR(r)->ck_ple + (size_t)s * 9 * ST, 9 * ST * 2));
  CUR(r)->ple_cur = 0;
  return 0;
}

// A scoring run keeps the final stream of every position (16 KB each), grown to the prompt: the head runs on a block of them afterwards, in run_score.
static int keep_streams(run *r, int M) {
  if (CUR(r)->n + M > r->yall_cap) {
    const int cap = CUR(r)->n + M;
    uint16_t *y = dev_alloc((size_t)cap * ST * 2);
    if (!y) { snprintf(r->err, sizeof r->err, "scoring streams: %s", dev_error()); return -1; }
    if (CUR(r)->n) CK(dev_copy(y, r->yall, (size_t)CUR(r)->n * ST * 2));
    dev_free(r->yall);
    r->yall = y;
    r->yall_cap = cap;
  }
  CK(dev_copy(r->yall + (size_t)CUR(r)->n * ST, r->st, (size_t)M * ST * 2));
  return 0;
}

// One chunk of rows on top of the live state (a decode step's first token): its rows are the tokens at [n, n + 1).
static int feed(run *r, const int32_t *tokens, int n) {
  memcpy(CUR(r)->tok + CUR(r)->n, tokens, (size_t)n * 4);
  r->next_M = 0;
  if (forward(r, n, CUR(r)->n) || (r->score && keep_streams(r, n))) { pre_drop(r); return -1; }
  CUR(r)->n += n;
  return 0;
}

// The prefill's hooks (engine/prefill.c): a chunk, the states, and the drafter's capture of the prompt's last window (run_spec_begin ingests it).
static int forward_op(void *m, msess *s, const int32_t *tok, int n, int pos0, int next, unsigned flags) {
  run *r = m;
  (void)s, (void)tok, (void)flags;
  r->next_S = pos0 + n;
  r->next_M = next;
  return forward(r, n, pos0) || (r->score && keep_streams(r, n)) ? -1 : 0;
}
static int state_reset_op(void *m, msess *s) {
  run *r = m;
  sess *x = (sess *)s;
  x->ple_cur = 0;
  if (dev_memset(x->pst[0], 0, 9 * ST * 2) || dev_memset(x->pst[1], 0, 9 * ST * 2) || dev_memset(x->conv_arena, 0, (size_t)r->ngdn * CONV_ELEMS * 2) ||
      dev_memset(x->ssm_arena, 0, (size_t)r->ngdn * STATE_ELEMS * 2)) {
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    return -1;
  }
  return 0;
}
static int state_save_op(void *m, msess *s, int slot) { (void)s; return ck_save(m, slot); }
static int state_load_op(void *m, msess *s, int slot) { (void)s; return ck_restore(m, slot); }
static int prefill_begin_op(void *m, msess *s, const int32_t *tokens, int n, int p) {
  run *r = m;
  sess *x = (sess *)s;
  (void)tokens;
  x->vm = 0;
  // every later token's position depends on the images before it, so an image ends 3 tokens or more before the prompt: the block the indexer completes in a decode step
  // never begins inside one
  for (int i = 0, end = 0; i < r->npimg; i++) {
    const run_image *v = &r->pimg[i];
    if (v->gh < 1 || v->gw < 1 || v->at < end || (long)v->at + (long)v->gh * v->gw + 3 > n || (v->at + v->gh * v->gw > p && !v->rgb)) {
      snprintf(r->err, sizeof r->err, "image %d of the prompt does not fit its tokens", i);
      return -1;
    }
    end = v->at + v->gh * v->gw;
    // a picture too large for the free memory refuses its own request: the tower has freed what it took, and nothing else was touched yet
    if (end > p && vis_features(r, i)) { vis_drop(r); return dev_sync() ? -1 : 1; }
  }
  // the rows a ring's length behind its newest (a draft block's included) are overwritten: a rewind must not bring them back into the drafter's context
  if (x->dr_lo < x->dr_hi + DRF_BLOCK - DRF_RING) x->dr_lo = x->dr_hi + DRF_BLOCK - DRF_RING;
  if (x->dr_hi > p) x->dr_hi = p;   // the drafter's ring: positions from p on change
  if (x->dr_lo > x->dr_hi) x->dr_lo = x->dr_hi;
  x->cap_n = 0;
  r->dr_from = r->dr_on ? (n - DR_CTX > p ? n - DR_CTX : p) : -1;   // the rows of the last window are captured
  return 0;
}
static int prefill_end_op(void *m, msess *s, int n, int p, int rc) {
  run *r = m;
  sess *x = (sess *)s;
  (void)p;
  if (rc) pre_drop(r);
  vis_drop(r);
  if (!rc && r->dr_on) {
    x->cap_from = r->dr_from;
    x->cap_n = n - r->dr_from;
  }
  r->dr_from = -1;
  if (rc < 0) x->dr_lo = x->dr_hi = 0;
  return 0;
}

// Modules load on a kernel's first launch (about half a second over a prefill): one short prefill and a decode step at start-up put that before the first request. The
// prompt has more tokens than EXG, so the grouped experts and the chunked GDN run too. The state is dropped afterwards.
static int warm_up(run *r) {
  if (!r->ng.data) return 0;   // a file of the first layers has no table, and its n-gram layer cannot run
  int32_t tok[72];
  for (int i = 0; i < 72; i++) tok[i] = 1000 + 7 * i;
  float *lg = malloc((size_t)MODEL_VOCAB * 4);
  int rc = run_prefill(r, tok, 72);
  if (!rc) rc = step(r, tok[0], CUR(r)->n, lg, NULL) ? -1 : 0;
  free(lg);
  CUR(r)->n = 0;
  CUR(r)->ple_cur = 0;
  CUR(r)->dr_lo = CUR(r)->dr_hi = CUR(r)->cap_n = 0;
  ckpt_clear(&CUR(r)->ck);
  return rc;
}

static int logits_last_op(void *m, msess *s, float *logits) {
  run *r = m;
  (void)s; return head(r, logits); }

// One token on the live state, then its logits (logits != NULL) and / or its greedy pick (pick != NULL)
static int step(run *r, int32_t token, int pos, float *logits, int32_t *pick) {
  CUR(r)->vm = 0;
  CUR(r)->spec_on = 0;
  if (pos != CUR(r)->n) {
    snprintf(r->err, sizeof r->err, "step at position %d, but the state is at %d", pos, CUR(r)->n);
    return -1;
  }
  if (CUR(r)->n + 1 > r->max_ctx) { snprintf(r->err, sizeof r->err, "the %d-token context is full", r->max_ctx); return -1; }
  if (CUR(r)->n == 0 || r->dbg) {   // the first token (a prefill of one), or a debug run (rows read back per layer)
    if (feed(r, &token, 1) || ((logits || pick) && head_dev(r))) return -1;
  } else {
    CUR(r)->tok[CUR(r)->n] = token;
    if (decode_step(r, CUR(r)->n)) { CUR(r)->n = 0; ckpt_clear(&CUR(r)->ck); return -1; }   // the device state is unknown
    CUR(r)->n++;
  }
  if (logits && head_get(r, logits)) return -1;
  return pick ? head_pick(r, pick) : 0;
}

static int step_op(void *m, msess *s, int32_t token, int pos, float *logits) {
  run *r = m;
  (void)s; return step(r, token, pos, logits, NULL); }

// ---------------------------------------------------------------------------------------------------- the verify step
// M rows (the anchor, then drafts) at the live position: every kernel takes them as M decode steps would (the GDN layers through conv_spec / gdn_spec from the untouched
// state, the attention layers write their KV rows by position), so row m's logits are those of the m-th step. Nothing that a rejected row could spoil moves until the commit
// of the first n rows: the GDN recurrences and conv windows (from the stashed rows), the n-gram layer's conv state (ple_keep) and the indexer's open block (idx_carry
// with the count). The KV rows and pooled keys of rejected rows are rewritten by the next step, which covers their positions again.

// every verify row of the session samples as the session does
static int vsp_fill(run *r, int M) {
  for (int i = 0; i < M; i++) r->vin_h->sp[i] = CUR(r)->sp;
  CK(dev_upload_async(r->vsp, r->vin_h->sp, (size_t)M * sizeof(SampParams)));
  return 0;
}

// the final mixer, lm_head and the pick of each of the M rows of r->st (row i's sampling: vsp[i]; its input token's position: r->pos[i])
static int vhead_dev(run *r, int M) {
  const HcPreArgs a = {r->st, r->mnw, r->mdown.w, r->mup.w, NULL, r->vfin, NULL, r->hcw, M, H, MODEL_HC, MODEL_HC_RANK, MODEL_EPS, 0, r->mdown.s, r->mup.s, NULL};
  CK(op_hc_pre(&a));
  CK(tq_rows(r, &r->thead, r->vfin, M, r->vlg, MODEL_VOCAB, MODEL_VOCAB, NULL, 0, NULL, 0));
  CK(op_sample_rows(r->vlg, MODEL_VOCAB, r->idt, MODEL_VOCAB, MODEL_TOK_COUNT, r->vam, M, r->vsp, r->pos, 1));
  return 0;
}

// the commit of the first *d_vn rows of the last verify step, enqueued
static int commit_enqueue(run *r) {
  const GSpArgs gs = {r->spec_cv, r->spec_ba, NULL, NULL, CUR(r)->ssm_arena, NULL, r->d_vn, 0, 1, DIM, 2 * HV, HV * GD, (long)VMAX * DIM, (long)VMAX * 2 * HV,
                      (long)STATE_ELEMS, 0, r->d_alog_tbl, r->d_dtb_tbl};
  CK(op_gdn_spec(&gs, r->ngdn));
  CK(op_conv_flush(r->spec_xin, CUR(r)->conv_arena + (size_t)DIM * 3, r->d_vn, DIM, (long)VMAX * DIM, CONV_ELEMS, r->ngdn));
  for (int l = 0; l < r->nl; l++)
    if (r->L[l].has_ple) {
      const PleKeepArgs pk = {CUR(r)->pst[CUR(r)->ple_cur], r->pgvn, r->d_vn, CUR(r)->pst[!CUR(r)->ple_cur]};
      CK(op_ple_keep(&pk));
    } else if (r->L[l].attn) {
      const IdxCarryArgs ic = {RAW(r, l), r->pos, r->d_vn, 0};
      CK(op_idx_carry(&ic));
    }
  return 0;
}

static int has_ple(const run *r) {
  for (int l = 0; l < r->nl; l++)
    if (r->L[l].has_ple) return 1;
  return 0;
}

static int verify_op(void *m, msess *s, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax) {
  run *r = m;
  (void)s;
  CUR(r)->vm = 0;
  if (M < 1 || M > VMAX || pos0 != CUR(r)->n || pos0 < 1 || pos0 + M > r->max_ctx) {
    snprintf(r->err, sizeof r->err, "verify of %d rows at position %d: 1..%d rows at the live position %d (after a prefill) within the %d-token context", M, pos0, VMAX, CUR(r)->n,
             r->max_ctx);
    return -1;
  }
  for (int i = 0; i < M; i++)
    if (tokens[i] < 0 || tokens[i] >= MODEL_VOCAB) { snprintf(r->err, sizeof r->err, "token id %d out of range", tokens[i]); return -1; }
  ckpt_drop_above(&CUR(r)->ck, pos0);   // their KV rows are about to be overwritten
  memcpy(CUR(r)->tok + pos0, tokens, (size_t)M * 4);
  r->vfy = 1;
  const int rc = vsp_fill(r, M) || forward(r, M, pos0) || vhead_dev(r, M);
  r->vfy = 0;
  if (rc) { CUR(r)->n = 0; ckpt_clear(&CUR(r)->ck); return -1; }   // the device state is unknown
  CUR(r)->vm = M;
  CK(dev_sync());
  if (argmax) CK(dev_download(argmax, r->vam, (size_t)M * 4));
  for (int i = 0; logits && i < M; i++)
    if (row_get(r, r->vlg + (size_t)i * MODEL_VOCAB, logits + (size_t)i * MODEL_VOCAB)) return -1;
  return 0;
}

static int verify_commit_op(void *m, msess *s, int n) {
  run *r = m;
  (void)s;
  if (n < 1 || n > CUR(r)->vm) { snprintf(r->err, sizeof r->err, "commit of %d rows after a verify step of %d", n, CUR(r)->vm); return -1; }
  r->vin_h->vn = n;
  CK(dev_upload_async(r->d_vn, &r->vin_h->vn, 4));
  if (commit_enqueue(r)) { CUR(r)->n = 0; ckpt_clear(&CUR(r)->ck); return -1; }   // not waited for: the drafter block's or the next verify's sync orders it
  if (has_ple(r)) CUR(r)->ple_cur = !CUR(r)->ple_cur;
  CUR(r)->n += n;
  CUR(r)->vm = 0;
  return 0;
}

static int greedy_step_op(void *m, msess *s, int32_t *next) {
  run *r = m;
  (void)s;
  return step(r, CUR(r)->gnext, CUR(r)->gpos, NULL, next);   // the token is picked on the device (op_sample_rows)
}

// ---------------------------------------------------------------------------------------------------- the DFlash2 drafter
// Context: the taps of a position (dr_tap), concatenated [10240], through fc and hidden_norm; each drafter layer projects that to K (k_norm, RoPE) and V and writes them,
// fp8, into its ring at the position. The block of 8 rows at the next position (the anchor token, then 7 mask tokens: the target's embedding rows) runs the 5 layers (conv,
// causal attention over the ring and the block, conv, MLP), and the 7 mask rows' hidden states give the drafts: top-16 of the target's lm_head, then the selector's walk.
// The model's reference implementation of the drafter keeps its ring in bf16; ours is fp8, which can only move the acceptance.

// m context rows (aux [m][MODEL_DRAFT_AUX]) at the positions db.meta[1] .. into every layer's ring of the session; only the first db.meta[2] are written
static int dr_ingest_enqueue(run *r, const uint16_t *aux, int m) {
  DrfPlace p = {.pos0 = r->db.meta + 1, .nrows = r->db.meta + 2};
  memcpy(p.ring, CUR(r)->ring, sizeof p.ring);
  return drf_ingest(&r->dm, &r->db, aux, m, &p);
}

static int dr_ingest(run *r, const uint16_t *aux, int n, int c0) {
  r->vin_h->meta[0] = c0, r->vin_h->meta[1] = n;
  CK(dev_upload_async(r->db.meta + 1, r->vin_h->meta, 8));
  if (dr_ingest_enqueue(r, aux, n)) return -1;
  if (CUR(r)->dr_hi != c0) CUR(r)->dr_lo = c0;   // a gap: the ring starts again here
  CUR(r)->dr_hi = c0 + n;
  return 0;
}

static int dr_embed(void *c, uint16_t *x, int rows) { run *r = c; return embed(r, r->dr_ids, x, rows, H, 1); }

// the target's lm_head on the block's mask rows: the 4-bit copy of it (dhead.hip), the top 16 only
static int dr_head(void *c, const uint16_t *hx, long ld, int R, DTkArgs *tk) {
  run *r = c;
  const DheadArgs dh = {hx, ld, r->dhq, r->dhs, r->dr_Y, MODEL_VOCAB, R, MODEL_VOCAB, H};
  CK(op_dhead(&dh));
  *tk = (DTkArgs){.y = r->dr_Y, .ldy = MODEL_VOCAB, .ids = r->dr_cid, .V = MODEL_VOCAB, .nvocab = MODEL_TOK_COUNT};
  return 0;
}

// The block of the session at positions db.meta[0] .. + 7 with the anchor dr_ids[0] (= db.anchor[0]); its 7 drafts to db.drafts (the batched step's blocks: drf_batch_step)
static int dr_launch(run *r) {
  DrfPlace p = {.pos0 = r->db.meta, .lo = r->db.meta + 3, .nrows = r->db.meta + 4};
  memcpy(p.ring, CUR(r)->ring, sizeof p.ring);
  const DrfHooks h = {dr_embed, dr_head, r};
  return drf_block(&r->dm, &r->db, &p, 0, &h);
}

// The block's ~85 launches from a recorded graph, their inputs on the device already. The first run launches them one by one (it loads the kernels), the second
// records them.
static int dr_run(run *r) {
  if (!CUR(r)->drg && !CUR(r)->drg_seen) {
    CUR(r)->drg_seen = 1;
    return dr_launch(r);
  }
  if (!CUR(r)->drg) {
    if (dev_record_begin()) { snprintf(r->err, sizeof r->err, "recording the drafter: %s", dev_error()); return -1; }
    const int rc = dr_launch(r);
    dev_graph *g = dev_record_end();
    if (rc) return -1;
    if (!g) { snprintf(r->err, sizeof r->err, "recording the drafter: %s", dev_error()); return -1; }
    CUR(r)->drg = g;
  }
  if (dev_replay(CUR(r)->drg)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  return 0;
}

// The block at pa with this anchor: its inputs (the positions and the anchor) go up from pinned memory on the stream, then dr_run; the drafts come back
static int dr_block(run *r, int pa, int32_t anchor) {
  const int lo = CUR(r)->dr_lo > pa - DR_CTX ? CUR(r)->dr_lo : pa - DR_CTX;
  int *h = r->dr_h;
  h[0] = pa; h[1] = lo < 0 ? 0 : lo; h[2] = anchor;
  *(long long *)(h + 4) = anchor;
  CK(dev_upload_async(r->db.meta, h, 4)); CK(dev_upload_async(r->db.meta + 3, h + 1, 4)); CK(dev_upload_async(r->dr_ids, h + 2, 4));
  CK(dev_upload_async(r->db.anchor, h + 4, 8));
  if (dr_run(r)) return -1;
  CK(drf_drafts_get(&r->db, CUR(r)->spec_d, CUR(r)->spec_p));
  CUR(r)->spec_conf = 1;
  return 0;
}

// A greedy drafted step of M rows at the live position with one host round trip: the verify, spec_accept (the accepted rows, on the device), the commit, the
// drafter's ingest of all M rows' taps (it writes only the accepted ones) and its next block are enqueued back to back, and the picks, the count and the drafts
// come back at the end. The same launches as run_verify, run_verify_commit, dr_ingest and dr_block with their inputs made on the device, so the same tokens
// and drafts. The caller leaves room for the next block (pos + M + 1 within the context) and has recorded the drafter's graph.
static int spec_step_dev(run *r, const int32_t *in, int M, int32_t *am, int *n) {
  const int pos = CUR(r)->n, lo = CUR(r)->dr_hi != pos ? pos : CUR(r)->dr_lo;
  int *h = r->dr_h + 8;
  ckpt_drop_above(&CUR(r)->ck, pos);   // their KV rows are about to be overwritten
  memcpy(CUR(r)->tok + pos, in, (size_t)M * 4);
  r->err[0] = 0;
  r->vfy = 1;
  int rc = vsp_fill(r, M) || forward(r, M, pos) || vhead_dev(r, M);
  r->vfy = 0;
  const SpecAcceptArgs sa = {r->vam, r->ids, M, pos, lo, DR_CTX, r->d_vn, r->db.meta, r->dr_ids, r->db.anchor};
  if (!rc && (op_spec_accept(&sa) || commit_enqueue(r) || dr_ingest_enqueue(r, r->dr_auxv, M) || dr_run(r) ||
              dev_download_async(h, r->vam, (size_t)M * 4) || dev_download_async(h + VMAX, r->d_vn, 4) ||
              dev_download_async(h + VMAX + 1, r->db.drafts, (DRF_BLOCK - 1) * 4) ||
              dev_download_async(h + VMAX + DRF_BLOCK, r->db.ov, 16 * (DRF_BLOCK - 1) * 4) ||
              dev_download_async(h + VMAX + DRF_BLOCK + 16 * (DRF_BLOCK - 1), r->db.oi, 16 * (DRF_BLOCK - 1) * 4) || dev_sync())) {
    if (!r->err[0]) snprintf(r->err, sizeof r->err, "a drafted step: %s", dev_error());
    rc = -1;
  }
  if (rc) { CUR(r)->n = 0; ckpt_clear(&CUR(r)->ck); return -1; }   // the device state is unknown
  *n = h[VMAX];
  memcpy(am, h, (size_t)M * 4);
  memcpy(CUR(r)->spec_d, h + VMAX + 1, (DRF_BLOCK - 1) * 4);
  drf_conf((const float *)(h + VMAX + DRF_BLOCK), h + VMAX + DRF_BLOCK + 16 * (DRF_BLOCK - 1), CUR(r)->spec_d, CUR(r)->spec_p);
  CUR(r)->spec_conf = 1;
  if (has_ple(r)) CUR(r)->ple_cur = !CUR(r)->ple_cur;
  CUR(r)->n += *n;
  if (CUR(r)->dr_hi != pos) CUR(r)->dr_lo = pos;
  CUR(r)->dr_hi = pos + *n;
  return 0;
}

// ---------------------------------------------------------------------------------------------------- drafted decode
// The loop is the engine's (engine/spec.c): these are its drafter hooks and the fused greedy step. A file without the drafter: plain steps.
static int spec_begin_op(void *m, msess *s, int32_t first) {   // ingests the prompt's captured window and drafts from the first token
  run *r = m;
  sess *x = (sess *)s;
  if (!r->dr_on || x->n < 1) return 0;
  if (x->cap_n && x->cap_from + x->cap_n == x->n && dr_ingest(r, r->dr_auxp, x->cap_n, x->cap_from)) return -1;
  x->cap_n = 0;
  if (x->dr_hi != x->n) x->dr_lo = x->dr_hi = x->n;   // the steps since the last capture fed no taps: draft without context
  if (x->n + 1 >= r->max_ctx) return 0;
  if (dr_block(r, x->n, first)) return -1;
  x->spec_dpos = x->n;
  x->spec_on = 1;
  return 0;
}
static int draft_op(void *m, msess *s, int32_t anchor, int pos) { (void)s; return dr_block(m, pos, anchor); }
static int draft_ingest_op(void *m, msess *s, int pos, int n, int M, const int32_t *tok) { (void)s, (void)M, (void)tok; return dr_ingest(m, ((run *)m)->dr_auxv, n, pos); }
static int spec_fused_op(void *m, msess *s, const int32_t *in, int M, int32_t *pick, int *n) {
  run *r = m;
  sess *x = (sess *)s;
  if (x->n + M + 1 >= r->max_ctx || !x->drg) return 1;   // the caller leaves room for the next block, and has recorded the drafter's graph
  if (spec_step_dev(r, in, M, pick, n)) return -1;
  x->spec_dpos = x->n;   // the step ended with the next block
  return 0;
}


// ---------------------------------------------------------------------------------------------------- the batched step
// Several sessions' steps in one forward: each session's rows (its anchor, and its drafts when its drafted loop is on, chosen as run_spec_step chooses them, at most
// VMAX / n a session) are a verify step of its own sequence. The weights are read once for all the rows; every kernel that mixes state takes each row from its own
// session (attention through the session's page table, the GDN, n-gram and indexer state through per-session pointers), so a row's logits are its session's own
// verify row's, and the tokens the plain decoder's, bit for bit. Then each session keeps the rows its picks agree with, the commit moves every session's state on in
// one launch per kind, and the drafter ingests and drafts per session.

// The step's forward and head (its inputs on the device): the n-gram rows gathered on the host first, then the launches of its row layout from a graph
static int batch_forward(run *r, int M) {
  for (int l = 0; l < r->nl; l++)
    if (r->L[l].has_ple) {
      uint16_t *e = malloc((size_t)M * H * 2);
      sess *cur = CUR(r);
      int rc = !e;
      for (int i = 0; !rc && i < r->bn; i++) {
        SETCUR(r, r->bs[i]);
        rc = ngram_embed(r, &r->L[l], r->bc[i + 1] - r->bc[i], r->bpos[i], e + (size_t)r->bc[i] * H);
      }
      SETCUR(r, cur);
      if (!rc && dev_upload(r->pe, e, (size_t)M * H * 2)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); rc = -1; }
      free(e);
      if (rc) return -1;
    }
  const int key = ((M * (MAXSESS + 1) + r->bn) * (MAXSESS + 1) + r->bsel) * (VMAX + 1) + r->bc[r->bsel];
  int e = 0;
  while (e < r->nbg && r->bg[e].key != key) e++;
  if (e == r->nbg) {   // a new layout: run it eagerly (its kernels load), in a free slot or the least recently used one's
    if (r->nbg < BGRAPHS) e = r->nbg++;
    else {
      for (int i = e = 0; i < BGRAPHS; i++) if (r->bg[i].lru < r->bg[e].lru) e = i;
      dev_graph_free(r->bg[e].g);
    }
    r->bg[e].key = key;
    r->bg[e].g = NULL;
    r->bg[e].lru = ++r->bg_ctr;
    return forward_dev(r, M, 0) || vhead_dev(r, M) ? -1 : 0;
  }
  r->bg[e].lru = ++r->bg_ctr;
  if (!r->bg[e].g) {
    if (dev_record_begin()) { snprintf(r->err, sizeof r->err, "recording a batched step: %s", dev_error()); return -1; }
    r->rec = 1;
    const int rc = forward_dev(r, M, 0) || vhead_dev(r, M);
    r->rec = 0;
    dev_graph *g = dev_record_end();
    if (rc) return -1;
    if (!g) { snprintf(r->err, sizeof r->err, "recording a batched step: %s", dev_error()); return -1; }
    r->bg[e].g = g;
  }
  if (dev_replay(r->bg[e].g)) { snprintf(r->err, sizeof r->err, "%s", dev_error()); return -1; }
  return 0;
}

static int batch_forward_op(void *m, const int *sid, int ns, const int *cnt, int32_t (*rows)[SPEC_ROWS_MAX], int32_t (*pick)[SPEC_ROWS_MAX]) {
  run *r = m;
  sess *const cur = CUR(r);
  int want[MAXSESS], order[MAXSESS];
  for (int i = 0; i < ns; i++) {
    sess *x = &r->ss[sid[i]];
    if (x->n < 1 || x->n + 1 > r->max_ctx) { snprintf(r->err, sizeof r->err, "session %d: no state to step from, or its context is full", sid[i]); return -1; }
    want[i] = cnt[i];
  }
  // the dense sessions' rows first, then those that attend to the indexer's selection
  int no = 0;
  for (int sp = 0; sp < 2; sp++) {
    if (sp) r->bsel = no;
    for (int i = 0; i < ns; i++)
      if ((r->ss[sid[i]].n + want[i] > DENSE_END) == sp) order[no++] = i;
  }
  r->bc[0] = 0;
  for (int k = 0; k < ns; k++) {
    const int i = order[k];
    r->bs[k] = &r->ss[sid[i]];
    r->bpos[k] = r->bs[k]->n;
    r->bc[k + 1] = r->bc[k] + want[i];
  }
  const int M = r->bc[ns];
  // pages, tokens, the per-row and per-session inputs
  int ids[VMAX], pos[VMAX], rp[VMAX], su1[VMAX], slot[VMAX];
  int *vbt = malloc((size_t)M * r->nbmax * 4);
  uint16_t *tb[5][MAXSESS];
  int rc = !vbt;
  for (int k = 0; !rc && k < ns; k++) {
    sess *x = r->bs[k];
    SETCUR(r, x);
    const int i = order[k], t0 = r->bc[k], m = want[i];
    if ((rc = pages_ensure(r, CUR(r), x->n + m))) break;
    ckpt_drop_above(&x->ck, x->n);   // their KV rows are about to be overwritten
    memcpy(x->tok + x->n, rows[i], (size_t)m * 4);
    for (int j = 0; j < m; j++) {
      const int t = t0 + j;
      ids[t] = rows[i][j];
      pos[t] = x->n + j;
      int thw[3];
      vis_position(x->img, x->nimg, pos[t], thw);
      rp[t] = thw[0];
      su1[t] = pos[t] + 1;
      slot[t] = t * r->nbmax * PAGE + pos[t];
      memcpy(vbt + (size_t)t * r->nbmax, x->pages.dev, (size_t)x->pages.ndev * 4);
    }
    tb[0][k] = x->ssm_arena; tb[1][k] = x->conv_arena; tb[2][k] = x->pst[x->ple_cur]; tb[3][k] = x->pst[!x->ple_cur]; tb[4][k] = x->raw;
  }
  SETCUR(r, cur);
  SampParams vsp[VMAX];
  for (int k = 0; k < ns; k++)
    for (int j = 0; j < want[order[k]]; j++) vsp[r->bc[k] + j] = r->bs[k]->sp;
  uint16_t **dt[5] = {r->b_ssm, r->b_conv, r->b_pin, r->b_pout, r->b_raw};
  if (!rc && (dev_upload(r->vsp, vsp, (size_t)M * sizeof *vsp) || dev_upload(r->ids, ids, (size_t)M * 4) || dev_upload(r->pos, pos, (size_t)M * 4) || dev_upload(r->rp, rp, (size_t)M * 4) || dev_upload(r->su1, su1, (size_t)M * 4) ||
              dev_upload(r->b_slot, slot, (size_t)M * 4) || dev_upload(r->b_vbt, vbt, (size_t)M * r->nbmax * 4) || dev_upload(r->b_cu, r->bc, (size_t)(ns + 1) * 4))) {
    snprintf(r->err, sizeof r->err, "%s", dev_error());
    rc = -1;
  }
  for (int k = 0; !rc && k < 5; k++)
    if (dev_upload(dt[k], tb[k], (size_t)ns * sizeof(void *))) { snprintf(r->err, sizeof r->err, "%s", dev_error()); rc = -1; }
  free(vbt);
  if (rc) return -1;
  r->bn = ns;
  r->vfy = 1;
  rc = batch_forward(r, M);
  r->vfy = 0;
  r->bn = 0;
  if (rc) {   // the device state of every session in the step is unknown
    for (int k = 0; k < ns; k++) run_sess_clear((run_base *)r, (esess *)r->bs[k]);
    return -1;
  }
  // the picks: every row's, from the device sampler
  int32_t am[VMAX];
  CK(dev_sync());
  CK(dev_download(am, r->vam, (size_t)M * 4));
  for (int k = 0; k < ns; k++)
    for (int j = 0; j < want[order[k]]; j++) pick[order[k]][j] = am[r->bc[k] + j];
  return 0;
}

static int batch_commit_op(void *m, const int *sid, int ns, const int *acc_in) {
  run *r = m;
  int order_inv[MAXSESS], acc[MAXSESS];
  (void)sid;
  for (int k = 0; k < ns; k++) {   // r->bs is the step's session order (dense rows first): the engine's acc is by the caller's order
    order_inv[k] = 0;
    for (int i = 0; i < ns; i++)
      if (r->bs[k] == &r->ss[sid[i]]) order_inv[k] = i;
    acc[k] = acc_in[order_inv[k]];
  }
  const int M = r->bc[ns];
  int32_t am[VMAX];
  CK(dev_download(am, r->vam, (size_t)M * 4));
  // the commit: every session's GDN recurrences and windows, n-gram conv state and indexer carry after its accepted rows
  CK(dev_upload(r->b_n, acc, (size_t)ns * 4));
  const BGdnArgs bg = {r->spec_cv, r->spec_ba, DIM, 2 * HV, (long)VMAX * DIM, (long)VMAX * 2 * HV, r->d_alog_tbl, r->d_dtb_tbl, r->b_ssm, STATE_ELEMS, r->b_cu, r->b_n,
                       NULL, 0, 0, r->ngdn};
  const BConvArgs bf = {NULL, 0, NULL, r->b_conv, DIM * 3, CONV_ELEMS, NULL, r->spec_xin, (long)VMAX * DIM, r->b_cu, r->b_n, DIM};
  const BPleKeepArgs bk = {(const uint16_t *const *)r->b_pin, r->pgvn, r->b_cu, r->b_n, r->b_pout};
  const BIdxArgs bi = {NULL, 0, NULL, NULL, NULL, r->pos, NULL, NULL, 0, r->b_raw, (long)RAW_ROWS * 128, NULL, NULL, 0, r->b_cu, r->b_n, ns, 0};
  if (op_gdn_spec_batch(&bg, ns) || op_conv_flush_batch(&bf, ns, r->ngdn) || (has_ple(r) && op_bple_keep(&bk, ns)) || (r->nattn && op_bidx_carry(&bi, r->nattn))) {
    snprintf(r->err, sizeof r->err, "batched commit: %s", dev_error());
    for (int k = 0; k < ns; k++) run_sess_clear((run_base *)r, (esess *)r->bs[k]);
    return -1;
  }
  // the drafter, for all the sessions at once (drf_batch_step): every session's accepted rows into its rings, then a block for each drafted session
  int nd = 0, ni = 0, db[MAXSESS];
  DrfIngest in[MAXSESS];
  DrfJob jobs[MAXSESS];
  int32_t bid[DRF_BLOCK * MAXSESS];
  for (int k = 0; k < ns; k++) {
    sess *x = r->bs[k];
    const int t0 = r->bc[k], n = acc[k], p0 = x->n;
    x->n += n;
    if (has_ple(r)) x->ple_cur = !x->ple_cur;
    x->vm = 0;
    const int32_t last = am[t0 + n - 1];
    if (!r->dr_on) continue;
    if (x->dr_hi != p0) x->dr_lo = p0;   // a gap: the ring starts again here
    x->dr_hi = p0 + n;
    in[ni++] = (DrfIngest){.pos = p0, .n = n, .row0 = t0, .ring = x->ring};
    if (x->spec_on && VMAX / ns >= 2) {   // 9 or more sessions step one row each: no drafts to make, and a later step with fewer drafts again (spec_dpos)
      x->spec_on = 0;
      if (x->n + 1 < r->max_ctx) {
        const int lo = x->dr_lo > x->n - DR_CTX ? x->dr_lo : x->n - DR_CTX;
        for (int j = 0; j < DRF_BLOCK; j++) bid[DRF_BLOCK * nd + j] = j ? MODEL_DRAFT_MASK : last;
        jobs[nd] = (DrfJob){.pos = x->n, .lo = lo < 0 ? 0 : lo, .anchor = last, .ring = x->ring};
        db[nd++] = k;
      }
    }
  }
  if (!r->dr_on) return 0;
  if (nd) CK(dev_upload(r->dr_ids, bid, (size_t)DRF_BLOCK * nd * 4));
  const int np = VMAX / ns < DRF_BLOCK ? VMAX / ns - 1 : 0;   // the drafts a block makes: the head takes 16 rows
  int32_t dr[MAXSESS][DRF_BLOCK - 1];
  float pr[MAXSESS][DRF_BLOCK - 1];
  const DrfHooks h = {dr_embed, dr_head, r};
  if (drf_batch_step(&r->dm, &r->db, &r->bdr, r->dr_auxv, M, in, ni, jobs, nd, np, &h, dr, pr)) { snprintf(r->err, sizeof r->err, "batched drafter: %s", dev_error()); return -1; }
  for (int d = 0; d < nd; d++) {
    sess *x = r->bs[db[d]];
    memcpy(x->spec_d, dr[d], sizeof dr[d]);
    memcpy(x->spec_p, pr[d], sizeof pr[d]);
    x->spec_conf = 1;
    x->spec_dpos = x->n;
    x->spec_on = 1;
  }
  return 0;
}

static int score_rows_op(void *m, msess *s, int from) {
  run *r = m;
  (void)s;
  const int rows = CUR(r)->n - 1 - from;
  if (!r->score || from < 0 || rows < 1) { snprintf(r->err, sizeof r->err, "run_score needs a scoring run and rows to score"); return -1; }
  return rows;
}

static int score_logits_op(void *m, msess *s, int from, int R, const uint16_t **logits, const int **ids, int *vocab) {
  run *r = m;
  (void)s;
  const HcPreArgs a = {r->yall + (size_t)from * ST, r->mnw, r->mdown.w, r->mup.w, NULL, r->sfin, NULL, r->hcw, R, H, MODEL_HC, MODEL_HC_RANK, MODEL_EPS, 0, r->mdown.s, r->mup.s, NULL};
  CK(op_hc_pre(&a));
  const tqw *t = &r->thead;
  for (int n0 = 0; n0 < MODEL_VOCAB; n0 += HEAD_CHUNK) {   // bf16 logits, a chunk of the head at a time: the prefill path's int8 weight buffer holds HEAD_CHUNK rows
    const int n = MODEL_VOCAB - n0 < HEAD_CHUNK ? MODEL_VOCAB - n0 : HEAD_CHUNK;
    const tqw c = {t->words + (size_t)n0 / 256 * H * 8 * t->k, t->scale + n0, n, H, t->k, t->dsg};
    CK(tq_rows(r, &c, r->sfin, R, (uint16_t *)r->slg + n0, MODEL_VOCAB, n, NULL, 0, NULL, 0));
  }
  *logits = (const uint16_t *)r->slg;
  *ids = NULL;
  *vocab = MODEL_VOCAB;
  return 0;
}

// test hook: the head's input (the final mixer's rows, [2048] bf16) of the scored positions from .. n - 2 of a scoring run, to out
int run_fin_rows(run *r, int from, uint16_t *out) {
  const int rows = CUR(r)->n - 1 - from;
  if (!r->score || from < 0 || rows < 1) { snprintf(r->err, sizeof r->err, "run_fin_rows needs a scoring run and rows"); return -1; }
  for (int b = 0; b < rows; b += SCORE_BLOCK) {
    const int R = rows - b < SCORE_BLOCK ? rows - b : SCORE_BLOCK;
    const HcPreArgs a = {r->yall + (size_t)(from + b) * ST, r->mnw, r->mdown.w, r->mup.w, NULL, r->sfin, NULL, r->hcw, R, H, MODEL_HC, MODEL_HC_RANK, MODEL_EPS, 0, r->mdown.s, r->mup.s, NULL};
    CK(op_hc_pre(&a));
    CK(dev_sync());
    CK(dev_download(out + (size_t)b * H, r->sfin, (size_t)R * H * 2));
  }
  return 0;
}

void run_tap_dump(run *r, const int *layers, int n, uint16_t *host, int cap) { r->tap_l = layers; r->tap_n = n; r->tap_h = host; r->tap_cap = cap; }
void run_moe_dump(run *r, const int *layers, int n, uint16_t *x, int32_t *ids, uint16_t *w, int cap) {
  r->mt_l = layers; r->mt_n = n; r->mt_x = x; r->mt_i = ids; r->mt_w = w; r->mt_cap = cap;
}
void run_out_dump(run *r, const int *layers, int n, uint16_t *x, uint16_t *sact, int cap) {
  r->ot_l = layers; r->ot_n = n; r->ot_x = x; r->ot_s = sact; r->ot_cap = cap;
}
void run_state_sizes(const run *r, long *ssm, long *conv, long *ple, long *raw) {
  *ssm = (long)r->ngdn * STATE_ELEMS;
  *conv = (long)r->ngdn * DIM * 3;
  *ple = 9L * ST;
  *raw = (long)(r->nl - r->ngdn) * 4 * 128;
}
int run_state_read(run *r, uint16_t *ssm, uint16_t *conv, uint16_t *ple, uint16_t *raw) {
  CK(dev_sync());
  CK(dev_download(ssm, CUR(r)->ssm_arena, (size_t)r->ngdn * STATE_ELEMS * 2));
  for (int g = 0; g < r->ngdn; g++) CK(dev_download(conv + (size_t)g * DIM * 3, CUR(r)->conv_arena + (size_t)g * CONV_ELEMS + (size_t)DIM * 3, (size_t)DIM * 3 * 2));
  CK(dev_download(ple, CUR(r)->pst[CUR(r)->ple_cur], 9L * ST * 2));
  for (int l = 0, a = 0; l < r->nl; l++)
    if (r->L[l].attn) CK(dev_download(raw + (size_t)a++ * 4 * 128, RAW(r, l), 4 * 128 * 2));
  return 0;
}

// ---------------------------------------------------------------------------------------------------- the model's ops (engine/model_ops.h)
static int rewind_op(void *m, msess *s, int pos) {
  (void)m;
  sess *x = (sess *)s;
  x->vm = 0;
  x->spec_on = 0;
  if (x->dr_lo < x->dr_hi + DRF_BLOCK - DRF_RING) x->dr_lo = x->dr_hi + DRF_BLOCK - DRF_RING;   // overwritten rows (see the prefill's)
  if (x->dr_hi > pos) x->dr_hi = pos;
  if (x->dr_lo > x->dr_hi) x->dr_lo = x->dr_hi;
  x->cap_n = 0;
  return 0;
}
// ---- the host tier (engine/tier.c keeps the images; these are the bytes)
// An image is the session: a header with the drafter's range, then the KV rows and pooled keys of x->n positions, the live state (GDN recurrences and conv windows, the n-gram
// layer's conv state, the indexer's open block: at most 4 raw keys a layer), the checkpoints held and the drafter's rows.
static size_t image_xfer(const run *r, const sess *x, uint8_t *h, int up) {
  image_io io = {h, 2 * sizeof(int), up};
  const size_t gs = (size_t)r->ngdn * STATE_ELEMS, gc = (size_t)r->ngdn * CONV_ELEMS;
  const int pages = (x->n + PAGE - 1) / PAGE;
  for (int l = 0; l < r->nl; l++)
    if (r->L[l].attn && (image_pages(&io, r->kv[l], KV_PAGE_BYTES, &x->pages, pages) || image_pages(&io, r->pooled[l], POOLED_PAGE_BYTES, &x->pages, pages) ||
                         image_move(&io, x->raw + (size_t)r->aix[l] * RAW_ROWS * 128, 4 * 128 * 2)))
      return (size_t)-1;
  if (image_move(&io, x->ssm_arena, gs * 2) || image_move(&io, x->conv_arena, gc * 2) || image_move(&io, x->pst[x->ple_cur], 9 * ST * 2)) return (size_t)-1;
  for (int s = 0; s < r->ck_n; s++)
    if (x->ck.pos[s] >= 0 && (image_move(&io, x->ck_ssm + (size_t)s * gs, gs * 2) || image_move(&io, x->ck_conv + (size_t)s * gc, gc * 2) ||
                              image_move(&io, x->ck_ple + (size_t)s * 9 * ST, 9 * ST * 2)))
      return (size_t)-1;
  if (r->dr_on && image_rings(&io, x->ring, DRF_LAYERS, MODEL_DRAFT_KV_HEADS, x->dr_hi)) return (size_t)-1;
  return io.off;
}
static size_t image_out_op(void *m, msess *s, uint8_t *h) {
  const sess *x = (sess *)s;
  if (h) memcpy(h, (const int[2]){x->dr_lo, x->dr_hi}, 2 * sizeof(int));
  return image_xfer(m, x, h, 0);
}
static int image_in_op(void *m, msess *s, const uint8_t *h) {
  run *r = m;
  sess *x = (sess *)s;
  int dr[2];
  memcpy(dr, h, sizeof dr);
  x->dr_lo = dr[0];
  x->dr_hi = dr[1];
  x->ple_cur = 0;
  if (pages_ensure(r, x, x->n)) return -1;
  if (image_xfer(r, x, (uint8_t *)h, 1) == (size_t)-1) { snprintf(r->err, sizeof r->err, "KV restore: %s", dev_error()); return -1; }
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
const model_ops model = {.step = step_op, .greedy_step = greedy_step_op, .verify = verify_op, .verify_commit = verify_commit_op, .score_rows = score_rows_op, .score_logits = score_logits_op, .logits_last = logits_last_op, .forward = forward_op, .state_reset = state_reset_op, .state_save = state_save_op, .state_load = state_load_op, .batch_forward = batch_forward_op, .batch_commit = batch_commit_op, .spec_begin = spec_begin_op, .draft = draft_op, .draft_ingest = draft_ingest_op, .spec_fused = spec_fused_op, .prefill_begin = prefill_begin_op,
                         .prefill_end = prefill_end_op, .rewind = rewind_op, .image_out = image_out_op, .image_in = image_in_op};
