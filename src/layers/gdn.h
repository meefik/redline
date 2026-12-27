// Chunked gated-delta-net prefill launchers (layers/kernels/conv_state.hip, gdn_conv.hip, gdn_cumsum.hip, gdn_kkt.hip, gdn_scan.hip), shared by the models
// with GDN layers. A kernel that cannot take an input rejects it with an explicit error (-1; -3 when the launch fails); there is no fallback to other
// numerics. The head counts are arguments (H query / key heads, HV value heads), not constants. The argument structs mirror the kernels' field for field.
#ifndef GDN_H
#define GDN_H
#include <stdint.h>

typedef struct {
  const uint16_t* x; long sx;                      // (L, dim) bf16 conv inputs, row stride, unit channel stride
  uint16_t* cs; long cs_seq, cs_dim, cs_tok;       // conv states (lines, dim, 3) bf16 views, element strides
  const int* ci; const uint8_t* hi; const int* cu; // cache indices, has_initial_state (bool), cu_seqlens (nseq + 1)
  long dim, ci_st, hi_st, cu_st;                   // element strides of the per-sequence tensors (they may be column views)
  int nseq, null_id, pad_id;
} CSArgs;

typedef struct {
  const uint16_t* x; long sx;                 // mixed_qkv (L, dim) bf16, row stride sx, unit channel stride
  const uint16_t* w; const uint16_t* bias;    // conv weight (dim, 4) bf16 contiguous; bias (dim) bf16 or null
  const uint16_t* cs; long cs_seq, cs_dim, cs_tok;   // conv states (lines, dim, 3) bf16 (read only here)
  const int* ci; const uint8_t* hi; const int* cu;   // cache indices, has_initial_state (bool), cu_seqlens (nseq + 1)
  const uint16_t* a; long sa; const uint16_t* b; long sb;   // (L, HV) bf16 views
  const uint16_t* alog; const uint16_t* dtb;  // (HV) bf16
  uint16_t* q; uint16_t* k; uint16_t* v; float* g; float* beta;
  int L, nseq, H, HV, null_id, pad_id, g_exp;
} GCArgs;

typedef struct {
  const uint16_t* k; const float* beta; const float* g; uint16_t* ai;
  const int* cu; const int* ci;   // cu_seqlens, chunk_indices (pairs: sequence, chunk) when varlen
  int T, H, Hg, varlen;
} GKArgs;

typedef struct {
  const uint16_t* q; const uint16_t* k; const uint16_t* v; const float* g; const float* beta; const uint16_t* A;
  uint16_t* o; const uint16_t* h0; uint16_t* ht; const int* cu;   // h0 the fp16 state cache; ht the final states, fp16 rounded from the scan's fp32 (may be h0: a block reads and writes its own columns)
  const int* ckc; const int* ckr; uint16_t* cks;   // checkpoints: chunk, row per sequence; fp16 states
  float scale;
  int T, H, Hg, use_h0, store_ht, store_ck, varlen;
} GSArgs;

// Gated delta net. conv_state: updates the conv states. gdn_conv: causal conv + gating front end with tile `bt` in {32, 64, 128}.
int op_conv_state(const CSArgs *a);
int op_gdn_conv(const GCArgs *a, int bt);
// k, beta, g -> A inverse (chunk of 64), grid (H, nchunks).
int op_gdn_kkt(const GKArgs *a, int nchunks);
// chunked scan over nseq sequences.
int op_gdn_scan(const GSArgs *a, int nseq);

// In-place chunk-local (64 tokens) inclusive cumsum of g [T, H] fp32.
int op_gdn_cumsum(float *g, int T, int H);

// Decode step of a GDN layer (one token). conv_update: x [dim] bf16, w [dim, 4], state [dim, 3] (updated), out [dim] bf16.
int op_conv_update(const uint16_t *x, const uint16_t *w, uint16_t *state, uint16_t *out, int dim);
// Packed gated delta rule: conv [2 * 2048 + hv * 128] (q | k | v), ba [2 * hv] (b | a), A_log / dt_bias [hv] bf16, state [hv, 128, 128] fp16 (in place),
// o [hv, 128] bf16; hv (the value heads) and the 16 q / k heads are the model's (model.h: MODEL_GDN_V_HEADS), fixed when the kernels are built.
int op_gdn_decode(const uint16_t *conv, const uint16_t *ba, const uint16_t *a_log, const uint16_t *dt_bias, uint16_t *state, uint16_t *o);

// Drafted decode, the GDN verify step (kernels/gdn_spec.hip). conv_spec: M tokens of the causal conv from the untouched state `state`, post-conv rows to out [M][dim], pre-conv rows to xin [M][dim].
// gdn_spec: the recurrence over nt tokens as gdn_decode per token (store 0: outputs only; store 1: the final fp16 state written back); launch (hv, 8, nlayers): the per-layer
// strides step the pointers (nlayers 1: all zero). conv_flush: the conv state after *n_dev tokens for nlayers layers.
int op_conv_spec(const uint16_t *x, long ldx, const uint16_t *w, const uint16_t *state, uint16_t *out, uint16_t *xin, int dim, int M);
typedef struct {
  const uint16_t *conv, *ba, *a_log, *dt_bias;
  uint16_t *state, *o;
  const int *nt_dev;
  int nt_fix, store;
  long conv_ld, ba_ld, o_ld;
  long layer_conv, layer_ba, layer_state, layer_alog;
  const uint16_t *const *tbl_alog, *const *tbl_dtb;   // NULL, or per-layer pointer tables for a_log / dt_bias (device)
} GSpArgs;
int op_gdn_spec(const GSpArgs *a, int nlayers);
int op_conv_flush(const uint16_t *xin, uint16_t *state, const int *n_dev, int dim, long layer_x, long layer_s, int nlayers);

// The batched step (Qwen4's run_batch_step): the rows of nseq sequences in one forward, row t of sequence s for cu[s] <= t < cu[s + 1] (cu device [nseq + 1]), each
// sequence's state in its own session (device tables of pointers, one a sequence). Per row the verify step's kernels above, so a row equals its sequence's own
// verify row bit for bit.
typedef struct {
  const uint16_t *x;
  long ldx;
  const uint16_t *w;
  uint16_t *const *st;   // per sequence: its conv arena
  long st_off, layer_st; // the first layer's window (slot 1) in it; the next layer's stride (flush)
  uint16_t *out, *xin;   // the stash [rows][dim]: post- and pre-conv rows (flush: xin, layer_x apart)
  long layer_x;
  const int *cu, *n;     // n: the rows each sequence keeps (flush)
  int dim;
} BConvArgs;
int op_conv_spec_batch(const BConvArgs *a, int nseq);
int op_conv_flush_batch(const BConvArgs *a, int nseq, int nlayers);
typedef struct {
  const uint16_t *conv, *ba;
  long conv_ld, ba_ld, layer_conv, layer_ba;
  const uint16_t *const *tbl_alog, *const *tbl_dtb;   // per GDN layer
  uint16_t *const *st;   // per sequence: its recurrent states [GDN layers][hv][128][128] fp16
  long layer_state;
  const int *cu, *n;     // n NULL: the forward (every row, outputs to o, states untouched); else the rows each sequence commits into its state (o unused)
  uint16_t *o;
  long o_ld;
  int g0, nl;            // the first GDN layer and the layer count
} BGdnArgs;
int op_gdn_spec_batch(const BGdnArgs *a, int nseq);

#endif
