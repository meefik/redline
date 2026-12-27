// Muse-Glimmer-1.5-30B's host tier on the real model (needs Muse-Glimmer-1.5-30B under $MODELS_DIR and the GPU): the shared body engine/test/host_kv_test.h.
#include "model_test.h"
#include "host_kv_test.h"

int main(void) {
  test_model m;
  test_model_open(&m);
  host_kv(&m, gl_argmax);
  return test_end();
}
