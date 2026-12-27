// Test hooks of src/models/qwen4-35b-a3b/run.c.
#ifndef RUN_TEST_H
#define RUN_TEST_H
#include <stdint.h>

#include "run.h"

void run_tap_dump(run *r, const int *layers, int n, uint16_t *host, int cap);   // copy the block input (hc-mixed, [2048] bf16) of these layers, position p to host[k][p]; NULL ends it
// copy the MoE input (hc-mixed, [2048] bf16) and the routing (expert ids int32 [8], weights bf16 [8]) of these layers, position p to x / ids / w [k][p]; NULL x ends it
void run_moe_dump(run *r, const int *layers, int n, uint16_t *x, int32_t *ids, uint16_t *w, int cap);
// copy the output projection's input ([4096] bf16) and the shared expert's activation ([512] bf16) of these layers, position p to x / sact [k][p]; NULL x ends it
void run_out_dump(run *r, const int *layers, int n, uint16_t *x, uint16_t *sact, int cap);
// the head's input rows (final mixer, [2048] bf16) of the positions from .. n - 2 of a scoring run (run_new with score = 1) after its prefill
int run_fin_rows(run *r, int from, uint16_t *out);
// The recurrent state at the live position, for the verify check: the GDN recurrences [GDN layers][32][128][128] fp16 and conv windows [GDN layers][8192][3], the
// n-gram layer's conv state [9][8192] and the indexer's raw-key rows of the open block [attention layers][4][128] (rows 0 .. position % 4 - 1 hold its keys).
// Sizes in elements: run_state_sizes.
void run_state_sizes(const run *r, long *ssm, long *conv, long *ple, long *raw);
int run_state_read(run *r, uint16_t *ssm, uint16_t *conv, uint16_t *ple, uint16_t *raw);
#endif
