// C test of how `redline serve` routes conversations over 2 sessions for Qwen4-35B-A3B (the shared body: engine/test/serve_sessions_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_sessions_test.h"

int main(void) {
  static const sessions_model m = {"qwen4-35b-a3b", 65536, 524288, NULL};   // a paged pool like Qwen3.8's: the context is the pool, by default 512k (the whole 1M-token context does not fit next to the weights)
  return sessions_main(&m);
}
