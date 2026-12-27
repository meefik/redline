// Trellis ("tq") weights: the format and its launchers (layers/tq.c). Format: words int32 [N / 256, K, NW = 8k], one circular k-bit stream of 256 rows a
// (row block, column), MSB first per word; row t's state is the L = 16 stream bits ending at bit t k + k, its value the computed code of the state
// (byte sum of (state * ca + cb) & 0x3f3f3f3f, minus 126; (ca, cb) from the model's header); a scale per row, the input features rotated by 128-point
// Hadamard blocks. A launcher returns 0 (or what it says) or a negative code: it never falls back to other numerics.
#ifndef TQ_H
#define TQ_H
#include <stdint.h>

#include "dev.h"

// Trellis embedding lookup: T token ids (int64, device) -> bf16 [T, H]. words int32 [V/256, H, NW], gs bf16 [V, H/128],
// h the 128x128 fp32 Hadamard (device). Returns 0, or a negative code (-1 bad arguments, -2 launch failure).
int op_tq_embed(const int64_t *ids, const int32_t *words, const uint16_t *gs, const float *h, uint16_t *out, long V, int T,
                int H, int NW, int k, int L, unsigned ca, unsigned cb);

// The same with int32 ids, an id out of range giving a zero row, each row written hc times side by side (out [T][ldo], copy j at column j H).
int op_tq_embed_hc(const int32_t *ids, const int32_t *words, const uint16_t *gs, const float *h, uint16_t *out, long ldo, int hc, long V, int T,
                   int H, int NW, int k, int L, unsigned ca, unsigned cb);

// Trellis words int32 [nb, K, 8k] -> int8 weights [nb*256, K] in the WMMA fragment order; K % 128 == 0.
int op_tq_dequant(const int32_t *words, int8_t *out, long K, unsigned ca, unsigned cb, int nb, int k, int L);
// out[m, n] = sum_k a[m, k] b[n, k] * sa[m] * r[n] rounded to bf16; b in fragment order.
// Needs K % 128 == 0, N % 256 == 0, ldo % 8 == 0.
int op_mm_i8(const int8_t *a, const int8_t *b, const float *sa, const float *r, void *o, int M, int N, int K, int ldo);
// The gate_up GEMM of a SwiGLU MLP: b holds N rows, the gate rows then the up rows; out [M, N / 2] = bf16(silu(g) * u) of the bf16 results
// g, u that op_mm_i8 would give, with op_rotq's SiluAndMul expression. N % 256 == 0.
int op_mm_i8_silu(const int8_t *a, const int8_t *b, const float *sa, const float *r, void *o, int M, int N, int K, int ldo);
// Prefill activation rotation (128-point Hadamard, signs d, scale hs) + per-row int8 quantisation: q int8 [M, K], sc fp32 [M].
// z != NULL combines x with a second input on load: gm 1 attention gate, 2 SiluAndMul, 3 residual add + GemmaRMSNorm (needs nw, rout;
// xno optional), 4 gated RMSNorm per 128-column group (needs nw), 5 as 2 with the silu rounded to bf16 first. K % 128 == 0, K <= 33792.
int op_rotq(const uint16_t *x, long stride_xm, const float *d, float hs, int8_t *q, float *sc, int M, int K, const uint16_t *z,
            long stride_zm, int zgrp, int zgst, int gm, const uint16_t *nw, float eps, uint16_t *rout, uint16_t *xno);

// Trellis GEMV / GEMM (decode and drafted verify; layers/kernels/tq_gemv.hip): x is the unrotated bf16 input (silu: x = [gate | up] of
// length 2K, the input silu(gate) * up), dsg the input signs (or NULL), words the trellis words, y the bf16 output, kb the bits per weight
// (3-6); acc / part fp32 [splits * N] / [max_splits * (N / 256) * 4096] and cnt uint32 [N / 256] (zero on entry, left zero) the split-K
// workspace. Returns 0 (op_tq_gemv) or the splits used (op_tq_gemm16, > 0), or a negative code: -1 unsupported bits, -2 shape, -3
// alignment or launch, -4 too many splits.
int op_tq_gemv(const void *x, const void *dsg, const void *words, const void *scale, void *acc, void *cnt, void *y, int N, int K, int kb,
               int splits, unsigned ca, unsigned cb, int silu);
int op_tq_gemm16(const void *x, int ldx, const void *dsg, int M, const void *words, const void *scale, void *part, void *cnt, void *y,
                 int ldy, int N, int K, int kb, int splits, int max_splits, unsigned ca, unsigned cb, int silu);

// One linear of the trellis for any row count: y [M][N] (bf16, rows ldy apart) = x [M][K] (rows ldx apart) times the weights, plain input. M = 1 takes op_tq_gemv, 2-16
// op_tq_gemm16, more the prefill path (op_rotq, op_tq_dequant into w8, op_mm_i8 with the scales sa). The caller owns the workspace: part fp32 (part_n floats), cnt uint32
// (zero on entry, left zero; one per 256 rows of N), and for M > 16 xq int8 [M][K], sa fp32 [M], w8 int8 [N][K]. Returns 0 or a negative code of the ops it runs.
// A trellis matrix of a model: words int32 [N / 256][K][8 k], a scale per row, k bits; dsg the signs of its input columns (device, f32 [K]) when it was coded
// with them, else NULL.
typedef struct { const int32_t *words; const float *scale; int N, K, k; const float *dsg; } tqw;

typedef struct {
  float *part;
  uint32_t *cnt;
  long part_n;
  int8_t *xq, *w8;
  float *sa;
  long xq_n, sa_n;   // the capacity of xq (bytes) and sa (floats); op_tq_lin's 3-16 row linears quantise their input once into them when it fits (0: not offered)
} tq_work;
int op_tq_lin(const tq_work *ws, const void *x, long ldx, const void *dsg, const void *words, const void *scale, void *y, long ldy, int M, int N, int K, int kb,
              unsigned ca, unsigned cb);
int op_tq_lin_z(const tq_work *ws, const void *x, long ldx, const void *z, long ldz, int zgrp, int gm, const void *dsg, const void *words, const void *scale, void *y,
                long ldy, int M, int N, int K, int kb, unsigned ca, unsigned cb);   // M > 16, the input formed by op_rotq's gm with the second input z

// For a model's own instances of the bodies (its fused inputs and outputs): the kernels' shared arguments, first in a fused kernel's
// argument struct (TqRx / TqG16 of layers/kernels/tq_gemv.h, field for field), and what the launchers above check and compute.
typedef struct {
  const void *x; const void *dsg; const void *words; void *acc; void *cnt; const void *scale; void *y;
  int K, cols_per_block;
  uint32_t ca, cb;
} tq_rx;
typedef struct {
  tq_rx rx;
  int ldx, ldy;
} tq_rxm;
typedef struct {
  const void *x; int ldx; const void *dsg; int M;
  const void *words; void *part; void *cnt; const void *scale;
  void *y; int ldy, K, cpb; uint32_t ca, cb;
} tq_g16;
#define TQ_KB0 3   // the instances' bits per weight: TQ_KB0 .. TQ_KB0 + TQ_NKB - 1
#define TQ_NKB 4
// The columns a workgroup takes (> 0; *splits becomes the slices that gives) or the launchers' negative code.
int tq_rx_split(int K, int kb, int *splits);
int tq_g16_split(int M, int N, int K, int kb, int *splits, int max_splits);
// Kernel <fam>_<kb>_<mode> of a module, looked up once into cache.
dev_fn *tq_kernel(const char *module, const char *fam, int kb, int mode, dev_fn *cache[TQ_NKB][6]);

#endif
