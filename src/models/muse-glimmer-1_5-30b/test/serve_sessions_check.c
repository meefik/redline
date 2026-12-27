// C test of how `redline serve` routes conversations over 2 sessions for this model (the shared body: engine/test/serve_sessions_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_sessions_test.h"

int main(void) {
  static const sessions_model m = {"muse-glimmer-1_5-30b", 65536, 0, "    kv: {gpu_tokens: 64k}\n"};   // the whole pool: a session may hold it all
  return sessions_main(&m);
}
