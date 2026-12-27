// Qwen4-35B-A3B's drafted step on the device: the accepted rows of a greedy verify step (the picks are layers/kernels/rowpick.hip's).
#include "common.h"

// A greedy drafted step's accepted rows (run_spec_step): row i's pick agrees with the token of row i + 1 for the first n - 1 rows. Written where the commit, the
// drafter's ingest and its next block read them, so those follow the verify on the stream with no host round trip.
struct SpecAcceptArgs {
  const int *am, *ids;
  int M, pos, lo, ctx;
  int *vn, *meta, *ids_out;
  long long *anchor;
};

extern "C" __global__ __launch_bounds__(32) void spec_accept(SpecAcceptArgs a) {
  if (threadIdx.x) return;
  int n = 1;
  while (n < a.M && a.am[n - 1] == a.ids[n]) n++;
  const int pa = a.pos + n, t = a.am[n - 1];
  *a.vn = n;
  a.meta[0] = pa;
  a.meta[1] = a.pos;
  a.meta[2] = n;
  a.meta[3] = max(0, max(a.lo, pa - a.ctx));
  *a.ids_out = t;
  *a.anchor = t;
}
