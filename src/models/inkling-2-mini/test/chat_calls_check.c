// C test of Inkling-2-Mini's tool calls: the parser of the model's output (JSON sections between special tokens), its tolerance of cut-off output and of what follows
// a call, and the round trip with the template: what chat_render writes for an assistant's calls, chat_parse_calls reads back. Needs no GPU and no model.
#include "test.h"
#include "chat.h"
#include "chat_test.h"

// an unnamed result takes the names of all calls with its id, in order, as the template's loop does
static int named_by_id(void) {
  static const char req[] = "[{\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"2\", \"function\": {\"name\": \"b\", \"arguments\": \"{}\"}}, {\"id\": \"1\", \"function\": {\"name\": \"a\", \"arguments\": \"{}\"}}]}, {\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"1\", \"function\": {\"name\": \"c\", \"arguments\": \"{}\"}}]}, {\"role\": \"tool\", \"tool_call_id\": \"1\", \"content\": \"r\"}]";
  char err[256] = "";
  jv *m = json_parse(req, sizeof req - 1, err, sizeof err);
  REQUIRE(m != NULL, "the messages parse: %s", err);
  const chat_opts o = {1, NULL, -1, NULL, NULL};
  jbuf out = {0};
  REQUIRE(chat_render(m, NULL, &o, &out, err, sizeof err) == 0, "render: %s", err);
  jb_putc(&out, 0);
  CHECK(strstr(out.p, "<|message_tool|>ac<") != NULL, "the tool's name: %s", out.p);
  jb_free(&out);
  json_free(m);
  return 0;
}

int main(void) {
  if (named_by_id()) return test_end();
  char err[256];
  const char *a = "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":3,\"nested\":{\"b\":[1,2.5,null]}}}", *b = "{\"name\":\"search\",\"args\":{}}";
  char two[512], good[256], longer[512];
  snprintf(two, sizeof two, "<|message_model|>get_weather<|content_invoke_tool_json|>%s<|end_message|><|content_invoke_tool_json|>%s<|end_message|>", a, b);
  test_calls("two calls", two, NULL, strlen(two), 2, (const char *[]){"get_weather", "search"},
             (const char *[]){"{\"city\":\"Paris\",\"days\":3,\"nested\":{\"b\":[1,2.5,null]}}", "{}"});

  snprintf(good, sizeof good, "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"k\":1}}<|end_message|>");
  char cut[256];
  snprintf(cut, sizeof cut, "%.*s", (int)strlen(good) - 5, good);   // a cut-off call is not a call: nothing is consumed
  test_calls("cut off", cut, NULL, 0, 0, NULL, NULL);
  // a good call followed by the end of the turn or other text: the call is returned, the rest is left
  const char *rests[] = {"<|content_model_end_sampling|>", "<|message_model|><|content_text|>then text<|end_message|>"};
  for (int i = 0; i < 2; i++) {
    snprintf(longer, sizeof longer, "%s%s", good, rests[i]);
    test_calls(i ? "a call then text" : "a call then the end of the turn", longer, NULL, strlen(good), 1, (const char *[]){"f"}, (const char *[]){"{\"k\":1}"});
  }
  // not the call object: the section ends the calls
  test_calls("not a call object", "<|content_invoke_tool_json|>{\"tool\":\"f\"}<|end_message|>", NULL, 0, 0, NULL, NULL);

  const char *req =
      "{\"messages\": [{\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"content\": null, \"tool_calls\": ["
      "{\"function\": {\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Z\\u00fcrich\\\", \\\"days\\\": 2, \\\"detail\\\": false, \\\"x\\\": {\\\"b\\\": 1, \\\"a\\\": [null]}}\"}}, "
      "{\"function\": {\"name\": \"ping\", \"arguments\": \"{}\"}}]}]}";
  jv *v = json_parse(req, strlen(req), err, sizeof err);
  REQUIRE(v != NULL, "request parses: %s", err);
  chat_opts o = {1, NULL, -1, NULL, NULL};
  jbuf text = {0};
  REQUIRE(chat_render(jo_get(v, "messages"), NULL, &o, &text, err, sizeof err) == 0, "render: %s", err);
  const char *user = test_rfind(text.p, "<|message_user|>"), *from = user ? strstr(user, "<|message_model|>") : NULL, *to = test_rfind(text.p, "<|content_model_end_sampling|>");
  REQUIRE(from && to && from < to, "the rendered prompt holds the assistant's calls");
  char *body = strndup(from, (size_t)(to - from));
  test_calls("round trip", body, NULL, strlen(body), 2, (const char *[]){"get_weather", "ping"},
             (const char *[]){"{\"city\": \"Z\xc3\xbcrich\", \"days\": 2, \"detail\": false, \"x\": {\"b\": 1, \"a\": [null]}}", "{}"});
  free(body);
  jb_free(&text);
  json_free(v);
  return test_end();
}
