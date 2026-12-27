// Dense linear launchers (layers/kernels/lin.hip), shared by the models that have bf16 projections: each checks what its kernel
// cannot take and returns -1 for it (never a fallback), -2 when the launch fails. The argument structs are the kernels' by-value
// arguments, field for field.
#ifndef LIN_H
#define LIN_H
#include <stdint.h>

// y [M][N] = x [M][K] W [N][K]^T, x bf16, a fixed k order whatever M is; K % 64 == 0. W bf16, or with s: int8 codes, w = q * s with a scale
// per 128 of a row's weights, s [N][K / 128] (K % 128 == 0).
// A dense matrix [N][K] of a model in 8 bits: int8 codes and an fp32 scale per 128 weights of a row (LinArgs.w and .s).
typedef struct { const void *w; const float *s; } wt;

typedef struct {
  const uint16_t *x;
  const void *w;
  void *y;
  long ldx, ldw, ldy;
  int M, N, K;
  int ybf16;
  const float *s;
} LinArgs;
int op_lin(const LinArgs *a);

// Several projections of one input in one launch, any M: x [M][K] times each group's w [N][K]^T (op_lin is one group); every group bf16, or every
// group 8-bit (s set).
#define LIN_GROUPS 6
typedef struct {
  const void *w;
  void *y;
  long ldw, ldy;
  int N, tile0, ybf16;   // tile0: set by op_lin_multi
  const float *s;
} LinGroup;
typedef struct {
  const uint16_t *x;
  long ldx;
  int M, K, n;
  LinGroup g[LIN_GROUPS];
  int xq_ready;   // M > 16, 8-bit: x's codes are in op_lin_xq's buffers already (a producer wrote them as lin_xq would), so lin8 skips its own pass
} LinMultiArgs;
int op_lin_multi(const LinMultiArgs *a);
// The buffers of the 8-bit prefill path's input codes (int8 [M][K] and f32 scales [M][K / 128], lin_xq's layout), allocated at the first call and never moved
int op_lin_xq(int8_t **q, float **s);
#endif
