// The next token of each of `rows` logits rows, on the device: greedy (sp->temp <= 0: the largest logit over the real tokens, the lowest id on ties) or sampled (the
// rule of src/engine/sample.c, kernels/sample_row.h), for the token that follows position pos[row]. grid (GR_BLOCKS, rows): a greedy row is split over the blocks of
// its slice of the grid, a sampled one the same way (each block's best k, merged by the last).
#include "sample_row.h"

struct PickRows {
  const uint16_t* y;
  long ldy;
  const int* ids;
  int V, nvocab;
  int* out;
  const SampParams* sp;
  const int* pos;
  long sps;
};

extern "C" __global__ __launch_bounds__(1024) void pick_rows(PickRows a) {
  const int r = blockIdx.y;
  const uint16_t* row = a.y + (long)r * a.ldy;
  const SampParams* sp = a.sp + (long)r * a.sps;
  int tok = 0;
  const bool done = sp->temp > 0.f ? sample_row_split(row, a.ids, a.V, a.nvocab, sp, (long)a.pos[r] + 1, r, &tok) : greedy_row(row, a.ids, a.V, a.nvocab, r, &tok);
  if (done && threadIdx.x == 0) a.out[r] = tok;
}
