// The vision towers' shared part (vit.c, kernels/vit.hip): the patch embedding's linear, the transformer blocks (LayerNorm, attention with 2D RoPE, GELU
// MLP) with full or windowed attention, and their row operations. A model (models/<model>/vision.c) adds its patches, its positions and its merger. Every
// matrix is int8 with a scale per 128, coded rotated (quantize.py); heads are 16 of 128 columns as stored, the model's the first `hd`.
#ifndef VIT_H
#define VIT_H
#include <stddef.h>
#include <stdint.h>

#include "lin.h"

#define VIT_HEADS 16
#define VIT_HEAD 128
#define VIT_QKV (VIT_HEADS * VIT_HEAD)
#define VIT_CHUNK 2048   // rows a launch of the MLP and the projections takes (lin's 8-bit input buffer)

typedef struct {
  wt qkv, proj, fc1, fc2;
  const uint16_t *qkv_b, *proj_b, *fc1_b, *fc2_b, *n1_w, *n1_b, *n2_w, *n2_b;
} vit_block;

typedef struct {
  int H, rows, mlp;     // the width; the rows of an H-row matrix and of the MLP's first, as stored
  int hd, gelu_exact;   // a head's columns of the model; the MLP's GELU: erf, else tanh
  int rot_qk;           // q and k rotated before fp8 (their products are unchanged): a few large columns no longer carry the rounding error of a score
  float eps;            // LayerNorm's
  const float *sign;    // [128] device: the signs of the rotation the matrices are coded in
} vit_shape;

// kernels/vit.hip
// y [M][hc K] = x [M][K] written hc times side by side
int op_vis_place(const uint16_t *x, uint16_t *y, int M, int K, int hc);
// y [M][K] = the rows idx[m] of x
int op_vis_gather(const uint16_t *x, const int *idx, uint16_t *y, int M, int K);
// LayerNorm; w and b NULL: RMSNorm without a scale
int op_vis_norm(const uint16_t *x, const uint16_t *w, const uint16_t *b, uint16_t *y, int M, int K, float eps);
// each 128 of x's columns rotated as the towers' matrices: signs, then the orthonormal Hadamard; K % 128 == 0. amax (or NULL) takes the largest
// magnitude of the result, as op_vis_rope's
int op_vis_rot(uint16_t *x, const float *sign, unsigned *amax, int M, int K);
// x [M][K] -= q(x) (lin's 8-bit input codes), K % 128 == 0
int op_vis_rest(uint16_t *x, int M, int K);
// y [M][K] = x [M][ldx] + b [K] + r [M][K]; b or r NULL: left out
int op_vis_add(const uint16_t *x, const uint16_t *b, const uint16_t *r, uint16_t *y, int M, int K, int ldx);
// x = gelu(x + b), in place; b NULL: none
int op_vis_gelu(uint16_t *x, const uint16_t *b, int M, int K, int exact);
// x [M][16 heads of 128] += b; with cs [M][half][2], columns i and i + half of each head rotated; the largest magnitude into amax
int op_vis_rope(uint16_t *x, const uint16_t *b, const float *cs, unsigned *amax, int M, int half);

// y [M][rows] = x [M][K] w^T
int vit_lin(const wt *w, const uint16_t *x, int K, int rows, int M, uint16_t *y);
// The patch embedding: out [N][s->H] = in [N][K] w^T (+ bias, or NULL) + pos [N][s->H], in two passes: the second multiplies what the 8-bit codes of `in`
// lost. in is rotated and then overwritten; tmp has VIT_CHUNK rows of s->rows. 0 or -2.
int vit_embed(const vit_shape *s, const wt *w, const uint16_t *bias, uint16_t *in, int K, const uint16_t *pos, int N, uint16_t *tmp, uint16_t *out);
// x [N][s->H] (device) through `depth` blocks, in place. cs [N][hd / 2][2]: each row's RoPE (cos, sin), device. windows: the rows lie window by window,
// nwin windows of win[i] rows, and block l attends inside them where windowed[l]; nwin 0 and windowed NULL: every block attends to all. *total grows by
// the device bytes allocated. 0, or -2 when the device fails.
int vit_blocks(const vit_shape *s, const vit_block *b, int depth, uint16_t *x, const float *cs, int N, const int *win, int nwin, const uint8_t *windowed, size_t *total);
#endif
