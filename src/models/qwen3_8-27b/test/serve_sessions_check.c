// C test of how `redline serve` routes conversations over 2 sessions for this model (the shared body: engine/test/serve_sessions_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_sessions_test.h"

int main(void) {
  static const sessions_model m = {"qwen3_8-27b", 65536, 262144, NULL};
  return sessions_main(&m);
}
