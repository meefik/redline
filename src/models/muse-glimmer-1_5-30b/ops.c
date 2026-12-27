#include "ops.h"

#include "dev.h"
#include "model.h"

#define LAUNCH(f, gx, b, a) (dev_launch(f, (unsigned)(gx), 1, 1, b, 1, 1, 0, a, sizeof *(a)) ? -2 : 0)

static unsigned blocks(long n, int per) { return (unsigned)((n + per - 1) / per); }

int op_norm(const NormArgs *a) {
  if (a->M < 0 || a->H < 8 || a->H % 8 || a->H > 256 * 8 * 4 || a->ldx % 8 || a->ldy % 8 || (a->mode < 0 || a->mode > 2) || (a->mode && !a->w) || !a->x || !a->y) return -1;
  if (a->y2 && (a->mode2 < 0 || a->mode2 > 2 || (a->mode2 && !a->w2))) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "misc", "norm", -2);
  return LAUNCH(f, a->M, 256, a);
}

int op_swiglu(const SwiGluArgs *a) {
  if (a->M < 0 || a->I < 1 || a->ldg < 2L * a->I || !a->gu || !a->y) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "misc", "swiglu", -2);
  return LAUNCH(f, blocks((long)a->M * a->I, 256), 256, a);
}

int op_gate(const GateArgs *a) {
  if (a->n < 0 || !a->x || !a->g || !a->y) return -1;
  if (!a->n) return 0;
  DEV_KERNEL(f, "misc", "gate", -2);
  return LAUNCH(f, blocks(a->n, 256), 256, a);
}

int op_softcap(const CapArgs *a) {
  if (a->M < 0 || a->V < 1 || a->ldx < a->V || !a->x || !a->y || a->cap <= 0) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "misc", "softcap", -2);
  return LAUNCH(f, blocks((long)a->M * a->V, 256), 256, a);
}
