// C test of several concurrent requests on `redline serve` for Qwen4-35B-A3B (the shared body: engine/test/serve_concurrent_test.h). Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_concurrent_test.h"

int main(void) {
  const char *why = sv_skip("qwen4-35b-a3b");
  if (why) return test_skip(why);
  int rc = one_model("qwen4-35b-a3b", "    kv: {gpu_tokens: 64k}\n");
  return rc ? rc : test_end();
}
