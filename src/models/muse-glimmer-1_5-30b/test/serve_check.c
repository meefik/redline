// C test of `redline serve` for Muse-Glimmer-1.5-30B (the shared body: engine/test/serve_check_test.h), and of its requests with images (engine/test/serve_images_test.h).
// Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_images_test.h"

#define FOLDER "muse-glimmer-1_5-30b"

static void images(void) { sv_images(FOLDER); }

int main(void) {
  // the model opens its own reasoning message, so within a few tokens the answer is all reasoning (reasons)
  static const serve_model m = {.folder = FOLDER, .bad_effort = "max", .bad_effort_want = "reasoning_effort", .header = " to=self", .reasons = 1, .extra = "    kv: {gpu_tokens: 64k}\n",
                                .before = images};
  return serve_check_main(&m);
}
