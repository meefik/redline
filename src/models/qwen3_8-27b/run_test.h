// Test hooks of src/models/qwen3_8-27b/run.c, which only test harnesses call: the GDN checkpoint store, graph replay and the page pool's order. Nothing in src/engine/ uses them, and the other models do not implement them.
#ifndef RUN_TEST_H
#define RUN_TEST_H
#include <stdint.h>

#include "run.h"

// GDN checkpoint and live state reads (host: ssm 48 x 786,432 fp16, conv 48 x 30,720). run_ckpt_request / run_ckpt_list are run.h's.
int run_ckpt_read(run *r, int slot, int *pos, uint16_t *ssm, uint16_t *conv);
int run_state_read(run *r, uint16_t *ssm, uint16_t *conv);

// Decode steps are recorded into a graph on the first step and replayed (default on); off runs the launches one by one.
void run_set_graph(run *r, int on);
#endif
