// C test of `redline serve` for Qwen3.8 (the shared body: engine/test/serve_check_test.h), and of its requests with images (engine/test/serve_images_test.h).
// Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_images_test.h"

static void images(void) { sv_images("qwen3_8-27b"); }

int main(void) {
  static const serve_model m = {.folder = "qwen3_8-27b", .bad_effort = "max", .bad_effort_want = "reasoning effort", .overflow_reps = 70000, .extra = "    kv: {gpu_tokens: 64k}\n", .short_cold = 1, .cache_align = 64,
                                .before = images};
  return serve_check_main(&m);
}
