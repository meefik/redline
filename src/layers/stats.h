// Scorer statistics launcher (layers/kernels/stats.hip), shared by the models that score on the device: returns -1 for what the kernel cannot take, -2 when the launch fails.
#ifndef STATS_H
#define STATS_H

// the candidate side of the KL scorer for R logits rows (f32, or bf16 with ybf16) against the reference's 512 head ids; ids / inv: the columns' tokens and the
// tokens' columns when the columns are not in token order (else NULL); the struct is the kernel's by-value argument
typedef struct {
  const void *y;
  const int *ids, *inv;
  const int *hid, *next;
  float *xlp, *xrows;
  int R, V, ybf16;
} StatArgs;
int op_stats(const StatArgs *a);
#endif
