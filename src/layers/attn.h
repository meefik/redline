// Paged fp8 attention launchers (layers/kernels/qk_cache.hip, attn_prefill.hip, attn_verify.hip, rope_table.hip), shared by the models with full-attention
// layers. A kernel that cannot take an input rejects it with an explicit error (-1, -2 for a shape or dtype; -3 when the launch fails); there is no fallback to
// other numerics. Head counts, head size (128 or 256) and the query-to-KV head ratio are arguments. The argument structs mirror the kernels' (field for field).
#ifndef ATTN_H
#define ATTN_H
#include <stdint.h>

// Fused split + QK-RMSNorm + partial RoPE + gate copy + fp8 query quantisation + fp8 KV-cache write. The argument struct mirrors the
// kernel's (kernels/qk_cache.hip): bf16 activations, norm weights and cos / sin cache; int32 positions and slots.
typedef struct {
  const void *q_gate, *k, *v;
  uint8_t *q_out;
  void *gate_out;
  const void *q_w, *k_w, *cs;
  const int32_t *pos, *slot;
  const int *bt;   // block table: NULL = a slot is a physical slot; else slot is logical and block slot / block_size is stored in physical block bt[...]
  uint8_t *kc, *vc;
  const float *q_scale, *k_scale, *v_scale;
  long q_gate_st, k_st, v_st, q_out_st, gate_out_st, cache_st, pos_st, block_st, page_st, head_st;
  int block_size, block_shift, nq, nkv, head_dim, rotary_dim, half, has_cache;
  float eps, norm_beta;
} QKArgs;
int op_qk_rope_cache(const QKArgs *a, int T);

// Argument structs mirror the kernels' (src/layers/kernels/*.hip).
typedef struct {
  const uint8_t* q; long sqt, sqh;                       // fp8 query (T, HQ, D)
  const uint8_t* k; const uint8_t* v; long skb, skn, skh, svb, svn, svh;   // fp8 caches (blocks, page, HK, D), bytes
  uint16_t* o; long sot, soh;                      // bf16 output (T, HQ, D)
  const int* cu; const int* su; const int* bt; long sbt; // cu_seqlens_q, seqused_k, block table
  const float* qs; const float* ks; const float* vs;     // per-tensor scales (first element)
  float sm_scale;
  int gqa, page, ntm;                                    // ntm: the grid's M tiles
  const uint16_t* sink; long ssk;                        // sink logits, bf16: sink[token * ssk + head] (NULL: none, and no window). Inkling's attention: a sink and a window
  int window;                                            // keys a query sees (itself included; 0: all); needs a sink (head size 128)
  const uint16_t* rel; long srm, srh; int nrel;          // with a sink: bf16 score bias at distance d < nrel (0 past it): rel[token * srm + head * srh + d]; required
  int full;                                              // not causal: every query sees all su keys. d = 128, kt = 2, no sink
} APArgs;

typedef struct {
  const uint8_t* q; long sqt, sqh;                       // fp8 query (T, HQ, D)
  const uint8_t* k; const uint8_t* v; long skb, skn, skh, svb, svn, svh;   // fp8 caches (blocks, page, HK, D), bytes
  uint16_t* o; long sot, soh;                      // bf16 output (T, HQ, D)
  const int* cu; const int* su; const int* bt; long sbt; // cu_seqlens_q, seqused_k, block table
  const float* qs; const float* ks; const float* vs;     // per-tensor scales (first element)
  float sm_scale;
  float* po; float* pm; float* pl;                       // partials: [slot][maxr * D] (fp16), [slot][maxr] x 2
  int nseg, gqa, page, maxr;   // nseg: the launch's workgroups for each KV head (each of n real sequences takes max(1, nseg / n), at most 32); they share the sequence's segments
  const uint16_t* sink; long ssk;                        // as APArgs
  int window;
  const uint16_t* rel; long srm, srh; int nrel;
  int maxseg;   // partial slots for each (sequence, KV head): at least the segments of its keys, AV_NSEG(keys, seg); pm / pl hold nseq * hk * maxseg * maxr floats, po twice that times d
  int seg;      // keys a segment has: a power of two, 16 or more
} AVArgs;
// The segments are fixed (segment j is keys [j seg, (j + 1) seg)), so that a row's result depends on its position and the cache alone: not on the other rows of the launch, the chunk,
// the batch or the workgroups' split of the work (attn_verify.hip). A cache takes one `seg` for good (every launch that reads it passes the same): a short seg gives a short context
// more workgroups, a long one fewer partials to merge. The keys of a window are AV_NSEG(window + rows, seg) + 1 segments at most.
#define AV_NSEG(keys, seg) (((keys) + (seg) - 1) / (seg))

// Paged fp8 attention. prefill: hq query heads, nw waves (8), kt the key stage in 16-key tiles (2 or 1), head size d in {128, 256}.
int op_attn_prefill(const APArgs *a, int hq, int nseq, int nw, int kt, int d);
// verify (decode of a few tokens, split-KV): hk KV heads, nw 1..8 waves of 16 query rows, d in {128, 256}; a->nseg <= 32 per sequence (32 nseq for the launch).
int op_attn_verify(const AVArgs *a, int hk, int nseq, int nw, int d);

// verify on selected keys (Qwen4's sparse attention): each of the grid's nseq queries is one token of its own sequence attending to its selection: sel [nseq][ksel] block ids of
// 4 tokens (the first min((p + 1) / 4, ksel) of a query at position p = pos[its index], device memory, so a recorded step replays at any position), then the tokens of the open block; q row (token, head) as in AVArgs with d = 256,
// gqa = 8 (one wave of 16 rows, half of them padding); one segment writes the output, up to AV_MAXSEG merge; query i reads the block table bt + i * sbt (0: one table for all); a.cu / a.su are not read.
typedef struct {
  AVArgs base;
  const int *sel, *pos;
  int ksel;
} AVSelArgs;
int op_attn_verify_sel(const AVSelArgs *a, int hk, int nseq);

// Queries to fp8 and the chunk's keys and values into the paged cache (kernels/kv_store.hip): rows pos0 .. pos0 + M - 1, the cache [block][page][KV head][K | V of d bytes]
// (skb, skn, skh the bytes between blocks, positions, heads), the block of a position bt[pos / page]; q NULL: the keys and values only, k NULL: the queries only.
typedef struct {
  const uint16_t *q, *k, *v;   // bf16 [M][hq d], [M][hk d], [M][hk d]
  uint8_t *q8, *kv;            // the queries as fp8 [M][hq d]; the cache
  const int *bt;
  const float *qs, *ks, *vs;   // per-tensor scales (first element, device memory): a value is stored as fp8(x / scale)
  long skb, skn, skh;
  int M, pos0, page, hq, hk, d;
  const int *dpos;   // the first position on the device instead of pos0 (a recorded step); NULL: pos0
} KVStoreArgs;
int op_kv_store(const KVStoreArgs *a);

// RoPE cos/sin table [P, dim] bf16 for rotary_dim dim (even) and the given base: a row is [cos (dim / 2) | sin (dim / 2)] (device memory, P rows). Qwen3.8 and Qwen4: 64, 1e7f.
int op_rope_table(uint16_t *cs, long P, int dim, float base);
#endif
