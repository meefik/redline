// Host side of every kernel: argument validation and launch geometry (the launchers' work). A kernel that cannot take an input rejects it with an explicit error; there is no fallback to other numerics.
#ifndef OPS_H
#define OPS_H
#include <stdint.h>

#include "attn.h"   // the paged fp8 attention path and the RoPE table (layers/kernels/qk_cache.hip, attn_prefill.hip, attn_verify.hip, rope_table.hip), shared with Qwen4
#include "drafter.h"   // the DFlash2 drafter (layers/kernels/drafter.hip), shared with Qwen4
#include "rowpick.h"   // the device sampler (layers/kernels/rowpick.hip), shared
#include "gdn.h"   // the chunked GDN prefill path (layers/kernels/gdn_*.hip, conv_state.hip), shared with Qwen4
#include "tq.h"    // the trellis weights' launchers (layers/kernels/tq_*.hip, rotq.hip, mm_i8.hip)

// The trellis GEMV / GEMM with the decoder layer's neighbours fused in (kernels/tqf.hip); a call with none of them runs the shared
// op_tq_gemv / op_tq_gemm16. `gated` selects the input: 0 plain, 1 SiluAndMul, 2 gated RMSNorm (z, nw), 3 attention gate (z, zgrp,
// zgst), 4 residual add + RMSNorm (z = the residual, nw, rout; bq / bs / nba / bay its extra 8-bit rows (int8 codes and a scale per 128); pssin / npss the producer's partial
// sums of squares). pss: the output row blocks' sums of (y + pres)^2. M = 1, cv: the first cv->rows outputs (a multiple of 256) become
// the causal conv + SiLU update of the GDN layer's channels instead of being stored (gated 4): x = the bf16 GEMV row, w [rows][4], state
// [rows][3] (updated), out [rows] bf16 (what op_conv_update computes on y). M = 2..16: qo / ldqo / nwo / dsgo, the producer writes its
// gated-4 consumer's rotated int8 input (qpair: its SiluAndMul consumer's); qi / ldqi, the consumer reads it. The fused kernels need an
// 8-byte aligned x. Returns as op_tq_gemv / op_tq_gemm16.
typedef struct { uint16_t *state; const uint16_t *w; uint16_t *out; int rows; } rx_conv;
int op_rxf(const void *x, const void *dsg, const void *words, const void *scale, void *acc, void *cnt, void *y, int N, int K, int kb,
           int splits, unsigned ca, unsigned cb, int gated, const void *z, const void *nw, float eps, int zgrp, int zgst,
           void *rout, const void *bq, const float *bs, int nba, void *bay, const void *pres, void *pss, const void *pssin, int npss, const rx_conv *cv);
int op_g16f(const void *x, int ldx, const void *dsg, int M, const void *words, const void *scale, void *part, void *cnt, void *y, int ldy,
            int N, int K, int kb, int splits, int max_splits, unsigned ca, unsigned cb, int gated, const void *z, int ldz,
            const void *nw, float eps, int zgrp, int zgst, void *rout, const void *bq, const float *bs, int nba, void *bay, const void *pres, int ldres,
            void *pss, int ldpss, const void *pssin, int ldpssin, int npss, void *qo, int ldqo, const void *nwo, const void *dsgo,
            const void *qi, int ldqi, int qpair);

// Greedy next token on the device (see kernels/misc.hip): argmax over y [V] (stacked order, ids = token of each column, ids >= nvocab skipped),
// then s = [token lo, hi, pos, seqused, cu0, cu1] is advanced to the next step's input (sampled with the SampParams sp when sp->temp > 0).
int op_argmax_advance(const uint16_t *y, const int *ids, int V, int nvocab, int *s, const SampParams *sp);

#endif
