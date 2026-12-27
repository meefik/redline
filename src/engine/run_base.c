#include "run_base.h"

#include "dev.h"

void run_set_cancel(run *r, int (*fn)(void *), void *arg) {
  run_base *b = (run_base *)r;   // the first member of every model's struct run
  b->cancel = fn;
  b->cancel_arg = arg;
}

int run_cancel_poll(const run *r, int sync) {
  const run_base *b = (const run_base *)r;
  if (!b->cancel) return 0;
  if (sync && dev_sync()) return -1;
  return b->cancel(b->cancel_arg) ? 1 : 0;
}
