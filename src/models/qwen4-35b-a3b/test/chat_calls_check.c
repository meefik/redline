// C test of Qwen4's tool calls: a parameter the tool's schema types "string" stays text whatever it looks like; any other is its own JSON, and text where it is none.
// Needs no GPU; the order of results needs the model's tokenizer.
#include "chat.h"
#include "model.h"
#include "red.h"
#include "tok.h"
#include "test.h"
#include "chat_test.h"
#include "text_test.h"

// results go to the order of their calls; an id used twice keeps its first call's place
static int results_in_call_order(const tok *t) {
  static const char req[] = "[{\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"x\", \"function\": {\"name\": \"f\", \"arguments\": \"{}\"}}, {\"id\": \"y\", \"function\": {\"name\": \"g\", \"arguments\": \"{}\"}}, {\"id\": \"z\", \"function\": {\"name\": \"h\", \"arguments\": \"{}\"}}, {\"id\": \"x\", \"function\": {\"name\": \"i\", \"arguments\": \"{}\"}}]}, {\"role\": \"tool\", \"tool_call_id\": \"z\", \"content\": \"third\"}, {\"role\": \"tool\", \"tool_call_id\": \"x\", \"content\": \"first\"}, {\"role\": \"tool\", \"tool_call_id\": \"y\", \"content\": \"second\"}]";
  char err[256] = "";
  jv *m = json_parse(req, sizeof req - 1, err, sizeof err);
  REQUIRE(m != NULL, "the messages parse: %s", err);
  const chat_opts o = {-1, NULL, -1, NULL, NULL};
  ids enc = {0};
  REQUIRE(chat_encode(t, m, NULL, &o, &enc, err, sizeof err) == 0, "encode: %s", err);
  jbuf out = {0};
  for (size_t i = 0; i < enc.n; i++) {
    const uint8_t *p;
    const size_t n = tok_piece(t, enc.v[i], &p);
    jb_put(&out, (const char *)p, n);
  }
  jb_putc(&out, 0);
  CHECK(strstr(out.p, "first") < strstr(out.p, "second") && strstr(out.p, "second") < strstr(out.p, "third"), "the order: %s", out.p);
  jb_free(&out);
  ids_free(&enc);
  json_free(m);
  return 0;
}

int main(void) {
  char err[256];
  const char *schema = "[{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"properties\": "
                       "{\"s\": {\"type\": \"string\"}, \"n\": {\"type\": [\"string\", \"null\"]}, \"i\": {\"type\": \"integer\"}}}}}]";
  jv *tools = json_parse(schema, strlen(schema), err, sizeof err);
  REQUIRE(tools != NULL, "tools parse: %s", err);
  const char *call = "<tool_call>\n<function=f>\n<parameter=s>\n123\n</parameter>\n<parameter=n>\ntrue\n</parameter>\n<parameter=i>\n7\n</parameter>\n"
                     "<parameter=x>\n[1]\n</parameter>\n</function>\n</tool_call>";
  test_calls("typed by the schema", call, tools, strlen(call), 1, (const char *[]){"f"}, (const char *[]){"{\"s\": \"123\", \"n\": \"true\", \"i\": 7, \"x\": [1]}"});
  const char *null = "<tool_call>\n<function=f>\n<parameter=s>\nnull\n</parameter>\n<parameter=n>\nnull\n</parameter>\n</function>\n</tool_call>";
  test_calls("null where the type allows it", null, tools, strlen(null), 1, (const char *[]){"f"}, (const char *[]){"{\"s\": \"null\", \"n\": null}"});
  json_free(tools);
  red r;
  tok *t = test_model_tok(&r);   // the template is encoded by the model's tokenizer: without its folder this part does not run
  if (t && results_in_call_order(t)) return test_end();
  return test_end();
}
