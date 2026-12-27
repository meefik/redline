#include "stats.h"

#include "dev.h"

int op_stats(const StatArgs *a) {
  if (a->R < 0 || a->V <= 512 || a->V > 248320) return -1;   // the head ids' bitmap in LDS covers 248,320 ids
  if (!a->R) return 0;
  DEV_KERNEL(f, "stats", "stats_rows", -2);
  return dev_launch(f, (unsigned)a->R, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}
