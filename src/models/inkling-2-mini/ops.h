// Inkling-2-Mini kernel launchers (src/models/inkling-2-mini/kernels): one per kernel, each checks what its kernel cannot take and returns
// -1 for it (never a fallback), -2 when the launch fails. The argument structs are the kernels' by-value arguments, field for
// field.
#ifndef OPS_H
#define OPS_H
#include <stdint.h>

#include "attn.h"   // the shared paged attention and op_kv_store (layers/kernels/attn_prefill.hip, attn_verify.hip, kv_store.hip)
#include "lin.h"   // the dense linear (layers/kernels/lin.hip), shared with Qwen4
#include "stats.h"   // the scorer statistics (layers/kernels/stats.hip), shared with Qwen4

// moe.hip
typedef struct {
  const float *logits, *bias;
  int *idx;
  float *w;
  float scale;
  int M;
} TopkArgs;
int op_moe_topk(const TopkArgs *a);

// texp.hip: the routed experts on trellis weights (words int32 [E][N / 256][K][8 bits], scale fp32 [E][N]; 3 to 6 bits). A decode or verify step (slots <= 128) is op_xv
// alone for each projection; a prefill chunk sorts the slots (op_xsort: pos[slot] = its row in expert order, groups of up to 64 rows of one expert, rtok[row] = the
// row's token), quantises the inputs (op_xq) and multiplies each group (op_xg); op_xcomb then sums each token's 8 outputs scaled by the routing weights.
// gate_up: N = 2 I rows (the I gate rows, then the I up rows), x the token's row (slot / 8), y [slot][N]; down: N = H, x the slot's [gate | up] row (ldx >= 2 K, the
// activation made on load), y [slot][N].
typedef struct {
  const uint16_t *x;
  const int *idx;          // [slots] expert of each slot (slot = token * 8 + k)
  const uint32_t *words;
  const float *scale;
  float *acc;              // split-K partials [slots][K / 128][N]
  unsigned *cnt;           // [slots][N / 256] tickets, zero on entry and left zero
  uint16_t *y;
  long ldx, ldy;
  int K, N, slots, down, bits;
} XvArgs;
int op_xv(const XvArgs *a);

typedef struct {
  const int *idx;
  int *pos, *g_e, *g_row, *g_rows, *rtok;
  int slots, g_max;        // g_max >= slots / 64 + 128
} XSortArgs;
int op_xsort(const XSortArgs *a);

typedef struct {
  const uint16_t *x;       // gate_up: token rows (slots / 8); down: [gate | up] rows read at pos[slot]
  const int *pos;
  uint8_t *q;              // rows of K int8 codes then K / 128 fp32 scales (ldq >= K + K / 32)
  long ldx, ldq;
  int K, slots, down;
} XqArgs;
int op_xq(const XqArgs *a);

typedef struct {
  const uint8_t *q;
  const int *g_e, *g_row, *g_rows;
  const int *xrow;         // NULL, or the q row of each group row
  const uint32_t *words;
  const float *scale;
  uint16_t *y;             // row r of the expert order at r * ldy
  long ldq, ldy;
  int K, N, groups, bits;
} XgArgs;
int op_xg(const XgArgs *a);

typedef struct {
  const uint16_t *y;
  const float *rw;
  const int *pos;          // NULL: y rows in slot order
  uint16_t *out;
  int M, H;
} XCombArgs;
int op_xcomb(const XCombArgs *a);

// rel.hip
typedef struct {
  const uint16_t *rs, *proj;
  uint16_t *rel;   // [M][24][1024] bf16
  int M;
} RelArgs;
int op_rel(const RelArgs *a);

// misc.hip
typedef struct {
  const void *x;
  const uint16_t *w;
  void *y;
  const int *ids;
  long ldx, ldy;
  int M, H, xf32, yf32;
  float eps;
  const void *x2;   // a second input (same type): output row 2m is x's row m, 2m + 1 is x2's (M counts the output rows, even); NULL: none
} NormArgs;
int op_norm(const NormArgs *a);

typedef struct {
  const uint16_t *x, *scale;
  uint16_t *y;
  int rows, heads, D, pos0, logscale;
  float thr, alpha, nfloor;
  const int *dpos;   // the first position on the device instead of pos0 (a recorded step); NULL: pos0
} ClipArgs;
int op_clip(const ClipArgs *a);

typedef struct {
  const uint16_t *x, *w, *dyn;
  float *state;
  uint16_t *y;
  long ldx;
  int M, C, hd;
  float *save;   // optional [3 + M][C] f32 (M <= ATTN_VER_MAX): the old state and the inputs, for op_conv_roll
} ConvArgs;
int op_conv(const ConvArgs *a);

// The convolution states of `apps` applications (layout: misc.hip) after the first n of the M <= ATTN_VER_MAX tokens op_conv saved
typedef struct {
  float *state;
  const float *save;
  long sstride, vstride;
  int n, kd, h, rows;
} ConvRollArgs;
int op_conv_roll(const ConvRollArgs *a, int apps);

#define RES_MAXS 6
typedef struct {
  const void *s[RES_MAXS];
  const float *q;
  float *y;
  const uint16_t *nw[4];   // yb set: the result of query i is RMS-normalised, times nw[i] (bf16), into yb [nq][M][H]
  uint16_t *yb;
  int ns, sf32, nq, M, H;
  float eps;
} ResArgs;
int op_res(const ResArgs *a);

typedef struct {
  const void *a, *b;
  void *y;
  long n;
  int op, af32, bf32, yf32;
  int cols;     // > 0: n elements are rows of `cols`, read lda and written ldy apart (a row of the head's padded logits to the vocabulary's width)
  long lda, ldy;
} EwArgs;
enum { EW_ADD, EW_SIGMOID_GATE, EW_SOFTCAP30 };
int op_ew(const EwArgs *a);

typedef struct {
  const float *f, *g, *h, *msg;
  float *y;
  long n;
} GateArgs;
int op_gate(const GateArgs *a);

#define DRAFT_BLOCK 8   // the drafter's block: the anchor and 7 mask rows (layers/drafter.h DRF_BLOCK)


// the most queries the segment-parallel attention takes (a drafted step: the anchor and 7 drafts); more run the chunk kernel
#define ATTN_VER_MAX 8

#endif
