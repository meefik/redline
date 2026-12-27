// Qwen3.8-27B's host tier on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU): the shared body engine/test/host_kv_test.h.
#include "model_test.h"
#include "host_kv_test.h"

int main(void) {
  test_model m;
  test_model_open(&m);
  host_kv(&m, q38_argmax);
  return test_end();
}
