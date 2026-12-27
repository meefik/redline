// C test of `redline serve` for Qwen4-35B-A3B (the shared body: engine/test/serve_check_test.h), and of its requests with images (engine/test/serve_images_test.h).
// Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_images_test.h"

#define FOLDER "qwen4-35b-a3b"

static void images(void) { sv_images(FOLDER); }

int main(void) {
  // extra: the KV pool the checks need
  static const serve_model m = {.folder = FOLDER, .bad_effort = "max", .bad_effort_want = "reasoning_effort", .empty_ok = 1,
                                  .extra = "    kv: {gpu_tokens: 64k}\n", .before = images};
  return serve_check_main(&m);
}
