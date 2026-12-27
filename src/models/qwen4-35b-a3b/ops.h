// Qwen4-35B-A3B kernel launchers (src/models/qwen4-35b-a3b/kernels): one per kernel, each checks what its kernel cannot take and returns -1 for
// it (never a fallback), -2 when the launch fails. The argument structs are the kernels' by-value arguments, field for field.
#ifndef OPS_H
#define OPS_H
#include <stdint.h>

#include "attn.h"   // the paged fp8 attention path and the RoPE table (layers/kernels/qk_cache.hip, attn_prefill.hip, attn_verify.hip, rope_table.hip)
#include "gdn.h"   // the GDN prefill and decode ops (layers/kernels/gdn_*.hip, conv_state.hip, decode.hip)
#include "lin.h"   // the dense linear (layers/kernels/lin.hip)
#include "rowpick.h"   // the device sampler (layers/kernels/rowpick.hip)
#include "stats.h"   // the scorer statistics (layers/kernels/stats.hip)
#include "tq.h"   // the trellis format and its launchers (layers/tq.c)

// hc.hip: hyper-connections (the stream is hc streams of H features; R is the low rank of the mix)
typedef struct {
  const uint16_t *x, *nw;                       // bf16: x [M][hc*H]; nw [hc*H]
  const void *down, *up, *inj_w;                // down [R][hc*H]; up [hc*H][R]; inj_w [hc][hc*H] (NULL: no injection): int8 codes (down_s below)
  uint16_t *mixed, *inj;                        // bf16 [M][H]; [M][hc] (NULL with inj_w)
  uint16_t *work;                               // bf16 scratch of HC_WORK(M, H, hc, R) elements
  int M, H, hc, R;
  float eps;
  int normed;                                   // the work's first M * hc * H elements already hold the norm of x (op_hc_post's n; M > 1 only); 2: and op_hc_post left n's 8-bit codes in op_lin_xq's buffers (8-bit, M > 16)
  const float *down_s, *up_s, *inj_s;           // w = q * s with a scale per 128 of a row, s [N][K / 128] (inj_s NULL with inj_w)
} HcPreArgs;
#define HC_WORK(M, H, hc, R) ((long)(M) * ((long)(hc) * (H) + (R) + 8))   // the normed stream and the down / injection projections (row stride R + 8)
int op_hc_pre(const HcPreArgs *a);   // four steps on hc.hip's kernels and the shared dense linear (the structs below are the kernels' by-value arguments)
typedef struct {
  const uint16_t *x, *nw;
  uint16_t *n;
  int M, H, hc;
  float eps;
} HcNormArgs;
typedef struct {
  uint16_t *d, *inj;
  int M, R, hc, ld;
} HcSArgs;
typedef struct {
  const uint16_t *d;
  const void *up;
  const uint16_t *n;
  uint16_t *mixed;
  int M, H, hc, R, ld;
  const float *up_s;
  const float *inv;
  const uint16_t *nw;
} HcUpMixArgs;
typedef struct {
  const uint16_t *x, *nw;
  const void *down, *inj_w;
  uint16_t *d;
  float *inv;
  int M, H, hc, R;
  float eps;
  uint16_t *inj;
  uint16_t *n;              // hc_rms's output, hc_dnn's input (more than one row): [M][hc * H] normed
  const float *down_s, *inj_s;
} HcDnArgs;
typedef struct {
  const uint16_t *x, *nw;
  const void *up;
  const uint16_t *s;
  const float *inv;
  uint16_t *mixed;
  int M, H, hc, R;
  const float *up_s;
} HcUpArgs;

typedef struct {
  const uint16_t *x, *y, *inj;   // bf16: x [M][hc*H]; y [M][H]; inj [M][hc]
  uint16_t *out;                 // bf16 [M][hc*H] (may be x)
  int M, H, hc;
  const uint16_t *nw;            // with n: the next op_hc_pre's norm weight
  uint16_t *n;                   // NULL, or that op_hc_pre's work (M > 1): the norm of out, which it then takes with normed = 1
  float eps;
  int8_t *xq;                    // with n and M > 16: also the 8-bit codes of n (op_lin_xq's buffers; the op_hc_pre that follows takes them with xq = 1)
  float *xs;
  float *inv;
} HcPostArgs;
int op_hc_post(const HcPostArgs *a);

// tqd.hip: a dense projection in the trellis (layers/tq.h's format, no input signs), one decode row, x bf16 [K] (8-byte aligned); acc / cnt
// op_tq_gemv's split-K workspace. op_tqd_group: rows [0, n1) of w x to y and [n1, N) to y2, and the 8-bit groups g [ng <= 2] of the same x (op_lin_multi's
// outputs and bits) in the same launch. op_tqd_post: y = w x and op_hc_post's update of st [4][N] with y and inj. Return op_tq_gemv's codes.
int op_tqd_group(const uint16_t *x, const tqw *w, int n1, void *y, void *y2, const LinGroup *g, int ng, void *acc, void *cnt, int splits, unsigned ca,
                 unsigned cb);
// op_tqd_group16: op_tqd_group for M = 2..16 rows x [M][K] (rows ldx apart), y and y2 rows ldy and ldy2 apart; part / cnt op_tq_gemm16's workspace (for
// N / 256 + the groups' 16-column tiles workgroups). Returns the K-slices used (> 0) or op_tq_gemm16's codes.
int op_tqd_group16(const uint16_t *x, int ldx, int M, const tqw *w, int n1, void *y, int ldy, void *y2, int ldy2, const LinGroup *g, int ng, void *part,
                   void *cnt, int splits, int max_splits, unsigned ca, unsigned cb);
int op_tqd_post(const uint16_t *x, const tqw *w, void *y, uint16_t *st, const uint16_t *inj, void *acc, void *cnt, int splits, unsigned ca, unsigned cb);

// moe.hip: routing (256 experts, 8 per token) and the ops around the experts. op_route also makes the shared expert's activation y = silu(g) * u
// (bf16, row strides ldg, ldu, ldy >= n; g and u may be the halves of one fused row).
typedef struct {
  const uint16_t *logits;   // bf16 [M][256]
  int *idx;                 // [M][8]
  uint16_t *w;              // bf16 [M][8]
  int M;
  const uint16_t *g, *u;
  uint16_t *y;
  long ldg, ldu, ldy;
  int n;
} RouteArgs;
int op_route(const RouteArgs *a);

// pick.hip spec_accept: a greedy drafted step's accepted rows from its picks, and the inputs of what follows it on the stream: the commit's count, the drafter's
// ingest (positions pos .., n rows) and its next block (anchor position pos + n, lowest ring position, anchor id = am[n - 1])
typedef struct {
  const int *am;         // [M] the verify rows' picks
  const int *ids;        // [M] the verify rows' tokens: the anchor, then the drafts
  int M, pos, lo, ctx;   // lo: the lowest ring position once the ingest is in; ctx: the drafter's context window
  int *vn;               // the commit's row count
  int *meta;             // the drafter's dr_meta [anchor position, first context position, context rows, lowest ring position]
  int *ids_out;          // dr_ids[0]
  long long *anchor;     // dr_anchor[0]
} SpecAcceptArgs;
int op_spec_accept(const SpecAcceptArgs *a);

// dhead.hip: the drafter's 4-bit copy of lm_head (32 weights a group: signed 4-bit codes [N][K / 2], fp32 scales [N][K / 32]). op_dhq makes it once from
// bf16 head rows; op_dhead is y [M][N] bf16 = x W'^T for M <= 16, bit for bit op_lin on the dequantised head W'.
typedef struct {
  const void *w;
  uint8_t *code;
  float *scale;
  long groups;   // N * K / 32
} DhqArgs;
int op_dhq(const DhqArgs *a);
typedef struct {
  const uint16_t *x;
  long ldx;
  const uint8_t *code;
  const float *scale;
  uint16_t *y;
  long ldy;
  int M, N, K;
} DheadArgs;
int op_dhead(const DheadArgs *a);

// moe.hip: the MoE block output (combine; one token's also in op_exp's down launch, below)
typedef struct {
  const uint16_t *y, *w;   // bf16: y [M * 8][H] (slot = token * 8 + k), w [M][8]
  uint16_t *out;           // bf16 [M][H]
  int M, H;
  const int *pos;          // NULL: y rows in slot order; else the row of each slot (op_esort's)
  const uint16_t *s, *gate;   // bf16: the shared expert's output [M][H] and its gate logit [M]; out = routed + sigmoid(gate) * s
  uint16_t *st;               // NULL, or the 4-stream residual [M][4 * H] that op_hc_post would update with out next (inj [M][4])
  const uint16_t *inj;
  const uint16_t *nw;         // with n: the next op_hc_pre's norm weight
  uint16_t *n;                // NULL, or that op_hc_pre's work (2 to 16 rows, with st): the norm of the updated stream, which it then takes with normed = 1
  float eps;
} CombineArgs;
int op_combine(const CombineArgs *a);

// exp.hip: the routed experts' trellis projections, one GEMV per (token, expert) slot. words int32 [E][N / 256][K][32], scale fp32
// [E][N] (the experts' tensors stacked), 4, 5 or 6 bits (`bits`, one layer's both tensors), CODE 1 with the model's pair (ca, cb), no signs.
//   down = 0: gate_up, N = 2 * inter, K = hidden: slot s reads row s / xdiv of x (ldx), so xdiv = 8 with the token's activation rows
//   down = 1: down,    N = hidden, K = inter: slot s reads its own row of x, the gate_up output [gate | up] (ldx = 2 * K), SiluAndMul on load
// acc fp32 [slots][splits * N] and cnt uint32 [slots][N / 256] are the split-K workspace (cnt zero on entry, left zero). `splits` is a
// request: the launcher cuts K into at most that many slices of whole 128-column blocks.
typedef struct {
  const uint16_t *x;
  const int *idx;                       // [slots]
  const uint32_t *words;
  const float *scale;
  float *acc;
  unsigned *cnt;
  uint16_t *y;                          // bf16 [slots][ldy]
  long ldx, ldy, wstride, sstride, accstride, cntstride;   // strides in elements; the last four are set by the launcher
  int xdiv, K, cols_per_block;          // cols_per_block: set by the launcher
  uint32_t ca, cb;
  int N, splits, slots, down;           // launcher only (the kernel's struct ends at cb)
  // One token (8 slots, a decode step), the rest of its MoE block in the same two launches, or NULL: gate_up (down 0) routes the token first (route: M 1,
  // its idx is idx here); down (down 1) also makes the shared expert's down y = sw sx (sh: N here, K sh->K; y is mix->s) and then the combine (mix: M 1,
  // y and H as here, no norm) with the tickets mixcnt (uint32 [N / 256], zero on entry, left zero).
  const RouteArgs *route;
  const CombineArgs *mix;
  const struct ExpShared *sh;
  unsigned *mixcnt;
  int bits;                             // 4 to 6: the words' width (launcher only)
} ExpArgs;
typedef struct ExpShared {
  const uint16_t *x;   // bf16 [K]
  const void *w;       // [N][K]: bf16 (s NULL), or int8 codes with fp32 s [N][K / 128] (layers/lin.h)
  const float *s;
  int K;
} ExpShared;
int op_exp(const ExpArgs *a);


// The prefill route through the experts (exp.hip): op_esort lays the slots out by expert (pos[slot] = its row, rows 0 .. slots - 1) in groups of up to 64 rows of
// one expert (g_e / g_row / g_rows [g_max]: the group's expert, first row and rows, 0 rows past the last group; g_max >= slots / 64 + 256; rtok [slots]: each row's
// token); op_eq writes an input rotated and quantised to int8 (K bytes, then K / 128 fp32 scales: ldq >= K + K / 32): gate_up a row a token (slots / 8 rows), down
// a row a slot at pos[slot]; op_expg multiplies each group by its expert's weights into row pos[slot] of y, its input rows through xrow (gate_up: rtok).
typedef struct {
  const int *idx;
  int *pos, *g_e, *g_row, *g_rows, *rtok;
  int slots, g_max;
} ESortArgs;
int op_esort(const ESortArgs *a);
typedef struct {
  const uint16_t *x;     // down: [gate | up] rows (ldx >= 2 K), read at row pos[slot]; gate_up: token rows (slots / 8 of them)
  const int *pos;
  uint8_t *q;
  long ldx, ldq;
  int K;
  int slots, down;       // launcher only
} EqArgs;
int op_eq(const EqArgs *a);
typedef struct {
  const uint8_t *q;
  const int *g_e, *g_row, *g_rows;
  const int *xrow;                    // NULL, or the q row of each group row
  const uint32_t *words;
  const float *scale;
  uint16_t *y;
  long ldq, ldy, wstride, sstride;    // wstride, sstride: set by op_expg
  int K;
  uint32_t ca, cb;
  int N, groups;                      // launcher only: groups = g_max
  int bits;                           // 4 to 6: the words' width (launcher only)
} ExpGArgs;
int op_expg(const ExpGArgs *a);

// gdn.hip: the GDN output norm, rows of 128 (a token's value head): y = w * bf16(x * rsqrt(mean(x^2) + eps)) * sigmoid(z), bf16 in and out
typedef struct {
  const uint16_t *x, *z, *w;   // bf16: x, z [rows][128], w [128]
  uint16_t *y;
  long ldx, ldz, ldy;          // row strides, >= 128
  int rows;
  float eps;
} GnormArgs;
int op_gnorm(const GnormArgs *a);
// A decode step's GDN core: op_conv_update (x [8192] the projection's row, cw [8192][4], cs [8192][3] moved on), op_gdn_decode
// (layers/gdn.h) and op_gnorm on its output o: z, y [32][128] (row stride 128), cnt [48] zero (left zero). The bits of those three.
typedef struct {
  const uint16_t *x, *cw;
  uint16_t *cs;
  const uint16_t *ba, *a_log, *dt_bias;
  uint16_t *state, *o;
  const uint16_t *z, *w;
  uint16_t *y;
  unsigned *cnt;
  float eps;
} GdnDecArgs;
int op_gdn_decode_norm(const GdnDecArgs *a);

// attn.hip: the attention output gate, y = x * sigmoid(gate) over n bf16 elements (y may be x)
typedef struct {
  const uint16_t *x, *gate;
  uint16_t *y;
  long n;
} SgateArgs;
int op_sgate(const SgateArgs *a);

// ple.hip: the n-gram layer after the host's gather and the key / value projections (streams 4 x 2048 per token). All bf16.
//   op_ple_gate: gv, gvn [T][8192] from the stream (row stride ldh), key [T][8192], value [T][2048]; wk, wq, wc [8192] are norm_key, norm_query, norm_conv
//   op_ple_conv: stream += gv + silu(dilated conv of gvn); state_in [9][8192] -> state_out [9][8192] (a different buffer); w [8192][4]
typedef struct {
  const uint16_t *stream, *key, *value;
  const uint16_t *wk, *wq, *wc;
  uint16_t *gv, *gvn;
  long ldh;
  int T;
  float eps;
} PleGateArgs;
int op_ple_gate(const PleGateArgs *a);

typedef struct {
  const uint16_t *gv, *gvn, *w;
  const uint16_t *state_in;
  uint16_t *state_out;
  uint16_t *stream;
  long ldh;
  int T;
} PleConvArgs;
int op_ple_conv(const PleConvArgs *a);
typedef struct {
  const uint16_t *state_in, *gvn;
  const int *n;   // device scalar
  uint16_t *state_out;
} PleKeepArgs;
int op_ple_keep(const PleKeepArgs *a);   // state_out = the state after the first *n rows of gvn (a verify step's accepted rows)

// idx.hip: the indexer and the sparse attention (see the kernel file). Row strides in elements; the structs are the kernels' by-value arguments.
#define IDX_PG_BLOCKS 256   // pooled keys a page holds (1,024 positions, the KV page; idx.hip's PG_BLOCKS)
typedef struct {
  const uint16_t *qk;       // bf16 [M][ldqk]: 4 query heads of 128, then the raw key of 128
  long ldqk;
  const uint16_t *qw, *cs;  // q_layernorm weight [128]; RoPE table [P][64]
  const int *pos;           // [M], device
  const int *rp;            // [M], device: the RoPE table's row of each
  uint16_t *q;              // bf16 [M][ldq]
  long ldq;
  uint16_t *raw;            // raw-key rows: token t's key goes to row pos[0] % 4 + t (the open block's carried keys come first)
  int M;
  float eps;
} IdxQArgs;
int op_idx_q(const IdxQArgs *a);

typedef struct {
  const uint16_t *raw, *kw, *cs;
  const int *pos;           // [M], device: the chunk completes blocks pos[0] / 4 .. (pos[0] + M) / 4 - 1
  uint16_t *pooled;         // [pages][IDX_PG_BLOCKS][128]: block b in row b % IDX_PG_BLOCKS of page bt[b / IDX_PG_BLOCKS], paged like the KV
  const int *bt;            // logical page -> pool page
  int M;
  float eps;
  const int *bp;            // device: the RoPE row of each completed block's first position
} IdxPoolArgs;
int op_idx_pool(const IdxPoolArgs *a);

typedef struct {
  uint16_t *raw;
  const int *pos;     // device: the chunk's first position
  const int *n_dev;   // device: the rows kept, or NULL: n
  int n;
} IdxCarryArgs;
int op_idx_carry(const IdxCarryArgs *a);

#define IDX_KSEL 512   // blocks a query keeps
typedef struct {
  const uint16_t *q;
  long ldq;
  const uint16_t *pooled;   // as IdxPoolArgs's, all the launch's queries in one sequence
  const int *bt;
  float *scr;               // [launch queries][scr_ld] scores
  long scr_ld;
  int *ids;                 // [M][IDX_KSEL]
  const int *pos;           // [M], device: the queries' positions
  int qoff, nbmax;          // this launch's first query; at least the blocks its last query sees ((pos + 1) / 4): it sizes the grids, so a recorded step replays at any position up to it
} IdxSelArgs;
// n queries from a->qoff; needs nbmax <= scr_ld
int op_idx_select(const IdxSelArgs *a, int n);
// the batched step's: the rows of sequences s0 .. s0 + nseq - 1 (rows cu[s] .. cu[s + 1] - 1, at most 16 a sequence, its page table a->bt + cu[s] * sbt), n
// queries from a->qoff = cu[s0]; the grids depend on n, nseq and nbmax only, so a recorded step replays for any split of the rows
int op_bidx_select(const IdxSelArgs *a, const int *cu, long sbt, int s0, int nseq, int n);

typedef struct {
  const uint16_t *gv, *gvn, *w;
  const uint16_t *const *sin;   // per sequence: its live n-gram conv state [9][8192]
  const int *cu;
  int nseq;
  uint16_t *stream;
  long ldh;
} BPleConvArgs;
int op_bple_conv(const BPleConvArgs *a, int rows);
typedef struct {
  const uint16_t *const *sin;
  const uint16_t *gvn;
  const int *cu, *n;
  uint16_t *const *sout;   // per sequence: the state after its n[s] rows (not sin[s])
} BPleKeepArgs;
int op_bple_keep(const BPleKeepArgs *a, int nseq);
typedef struct {
  const uint16_t *qk;
  long ldqk;
  const uint16_t *qw, *kw, *cs;
  const int *pos;        // [rows]
  const int *rp;         // [rows]: RoPE rows
  uint16_t *q;
  long ldq;
  uint16_t *const *raw;  // per sequence: its raw-key rows [attention layers][rows][128]
  long raw_off;          // the layer's offset in them (q, pool), the layer stride (carry)
  uint16_t *pooled;
  const int *bt;         // row t's page table at bt + t * sbt: a sequence's pooled keys go through its first row's
  long sbt;
  const int *cu, *n;     // n: the rows each sequence keeps (carry)
  int nseq;
  float eps;
} BIdxArgs;
int op_bidx_q(const BIdxArgs *a, int rows);
int op_bidx_pool(const BIdxArgs *a, int rows);
int op_bidx_carry(const BIdxArgs *a, int nlayers);

#endif
