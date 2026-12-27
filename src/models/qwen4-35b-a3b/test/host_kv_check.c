// Qwen4-35B-A3B's host tier on the real model (needs Qwen4-35B-A3B under $MODELS_DIR and the GPU): the shared body engine/test/host_kv_test.h.
#include "model_test.h"
#include "host_kv_test.h"

int main(void) {
  test_model m;
  test_model_open(&m);
  host_kv(&m, argmax_row);
  return test_end();
}
