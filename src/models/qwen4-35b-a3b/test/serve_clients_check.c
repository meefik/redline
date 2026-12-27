// C test of how `redline serve` treats its clients for Qwen4-35B-A3B (the shared body: engine/test/serve_clients_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_clients_test.h"

int main(void) {
  static const clients_model m = {"qwen4-35b-a3b", 65536, NULL, NULL, "    kv: {gpu_tokens: 64k}\n", 0};   // the pool the checks need, not the whole 1M-token context, which no longer fits next to the weights
  return clients_main(&m);
}
