// Muse-Glimmer-1.5-30B kernel launchers (src/models/muse-glimmer-1_5-30b/kernels): each checks what its kernel cannot take and returns -1 for it (never a fallback), -2 when the launch
// fails. The argument structs are the kernels' by-value arguments, field for field.
#ifndef OPS_H
#define OPS_H
#include <stdint.h>

#include "attn.h"   // the shared paged attention, the fused QK / RoPE / cache write and op_kv_store (layers/kernels)
#include "lin.h"
#include "stats.h"

typedef struct {
  const uint16_t *x, *w, *res;   // x [M][ldx]; weight [H] (NULL: none); residual [M][ldy] (NULL: none)
  uint16_t *y;                   // [M][ldy]
  long ldx, ldy;
  int M, H, mode;
  float eps;
  const uint16_t *w2;            // a second norm of the bf16 result y into y2 (NULL: none), with its mode and eps: the next norm in the same pass
  uint16_t *y2;
  int mode2;
  float eps2;
} NormArgs;
enum { NORM_NONE, NORM_W, NORM_CENTERED };   // y = x r, times w, times 1 + w
int op_norm(const NormArgs *a);

typedef struct {
  const uint16_t *gu;   // [M][ldg]: the gate row, then the up row (I each)
  uint16_t *y;          // [M][I]
  long ldg;
  int M, I;
} SwiGluArgs;
int op_swiglu(const SwiGluArgs *a);

typedef struct {
  const uint16_t *x, *g;
  uint16_t *y;
  long n;
} GateArgs;
int op_gate(const GateArgs *a);

typedef struct {
  const uint16_t *x;   // the head's bf16 logits [M][ldx]
  uint16_t *y;         // [M][V]
  long ldx;
  int M, V;
  float mult, cap;
} CapArgs;
int op_softcap(const CapArgs *a);

#define ATTN_VER_MAX 8   // the most queries the segment-parallel attention takes of this model's 16 queries a KV head (8 waves of 16 rows); more run the chunk kernel

#endif
