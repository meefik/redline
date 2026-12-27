// C test of the chat protocol of the model this engine is built for (chat_encode: models/<model>/chat.c, engine/chat_text.c, engine/json.c, the tokenizer) on the model's
// own tokenizer data (its folder under $MODELS_DIR): conversations with tools, tool calls and results, reasoning, every effort setting, special-token strings inside
// data, and requests that must be refused, against the prompt ids the checkpoint's reference template / encoder makes (tests/golden/chat_<MODEL_ID>.gold).
#include "chat.h"
#include "model.h"
#include "red.h"
#include "tok.h"
#include "test.h"
#include "text_test.h"

#define GOLD "chat_" MODEL_ID ".gold"

int main(void) {
  test_gold g = {0};
  REQUIRE(test_gold_open(&g, GOLD), "%s is in tests/golden", GOLD);
  red r;
  tok *t = test_model_tok(&r);
  if (!t) return test_skip(TEST_NO_MODEL);

  size_t shape[4];
  const char *names = test_gold_get(&g, "name", NULL, shape, NULL, NULL);
  const uint8_t *ok = test_gold_get(&g, "ok", NULL, NULL, NULL, NULL);
  const size_t n = test_gold_items(&g, "req"), w = shape[1];
  REQUIRE(names && n > 10 && shape[0] == n, "the golden holds the conversations");
  size_t accepted = 0, refused = 0;
  for (size_t i = 0; i < n; i++) {
    char name[64], err[512];
    snprintf(name, sizeof name, "%.*s", (int)w, names + i * w);
    size_t len = 0, nids = 0;
    const char *req = test_gold_item(&g, "req", i, &len);
    const int32_t *want = test_gold_item(&g, "ids", i, &nids);
    jv *v = json_parse(req, len, err, sizeof err);
    REQUIRE(v != NULL, "%s: the request parses: %s", name, err);
    chat_opts o = MODEL_CHAT_OPTS;   // the model's default thinking; the request's own settings below
    o.effort = NULL;
    o.date = "2026-01-01";   // the template prints the current date: the golden pins it (a template without one ignores it)
    const jv *x;
    if ((x = jo_get(v, "enable_thinking"))) o.think = x->b;
    if ((x = jo_get(v, "reasoning_effort"))) o.effort = x->s;
    if ((x = jo_get(v, "preserve_thinking"))) o.preserve_thinking = x->b;
    ids out = {0};
    err[0] = 0;
    const int rc = chat_encode(t, jo_get(v, "messages"), jo_get(v, "tools"), &o, &out, err, sizeof err);
    if (ok[i]) {
      accepted++;
      CHECK(rc == 0 && out.n == nids && !memcmp(out.v, want, nids * 4), "%s: %zu ids (rc %d: %s), want %zu", name, out.n, rc, err, nids);
    } else {
      refused++;
      CHECK(rc == -1 && err[0], "%s is refused with a reason (rc %d)", name, rc);
    }
    ids_free(&out);
    json_free(v);
  }
  CHECK(accepted > 10 && refused > 3, "%zu conversations and %zu refusals", accepted, refused);
  tok_free(t);
  red_close(&r);
  test_gold_close(&g);
  return test_end();
}
