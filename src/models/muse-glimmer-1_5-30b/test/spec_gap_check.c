// Muse-Glimmer's drafter after plain steps (the shared body: engine/test/spec_gap_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "model_test.h"
#include "spec_gap_test.h"

int main(void) {
  test_model m;
  test_model_open(&m);
  run *r = test_model_run(&m, &(run_cfg){.kv_tokens = 8192});
  spec_gap(r, test_prose(&m, 600, 1), 600);
  run_free(r);
  return test_end();
}
