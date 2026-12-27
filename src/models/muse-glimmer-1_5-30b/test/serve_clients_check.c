// C test of how `redline serve` treats its clients for Muse-Glimmer-1.5-30B (the shared body: engine/test/serve_clients_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_clients_test.h"

int main(void) {
  static const clients_model m = {"muse-glimmer-1_5-30b", 65536, NULL, NULL, "    kv: {gpu_tokens: 64k}\n", 1};   // the connection checks run on Qwen4
  return clients_main(&m);
}
