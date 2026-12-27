#include "rowpick.h"

#include "dev.h"

int op_sample_rows(const uint16_t *y, long ldy, const int *ids, int V, int nvocab, int *out, int M, const SampParams *sp, const int *pos, long sps) {
  if (M < 1 || M > 64 || (sps != 0 && sps != 1)) return -1;   // GR_SLOTS (sample_row.h)
  DEV_KERNEL(f, "rowpick", "pick_rows", -3);
  struct { const uint16_t *y; long ldy; const int *ids; int V, nvocab; int *out; const SampParams *sp; const int *pos; long sps; } a = {y, ldy, ids, V, nvocab, out, sp, pos, sps};
  return dev_launch(f, 64, (unsigned)M, 1, 1024, 1, 1, 0, &a, sizeof a) ? -3 : 0;   // GR_BLOCKS
}
