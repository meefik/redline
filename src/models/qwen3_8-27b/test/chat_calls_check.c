// C test of Qwen3.8's tool calls: the parser of the model's output (the qwen3_coder XML format) with the schema typing the values, its tolerance of truncated and
// terse output, and the round trip with the template: what chat_render writes for an assistant's call, chat_parse_calls reads back. Needs no GPU and no model.
#include "test.h"
#include "chat.h"
#include "chat_test.h"

static const char *TOOLS =
    "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, "
    "\"days\": {\"type\": \"integer\"}, \"units\": {\"enum\": [\"c\", \"f\"]}, \"ratio\": {\"type\": \"number\"}, \"detail\": {\"type\": \"boolean\"}}}}}, "
    "{\"type\": \"function\", \"function\": {\"name\": \"search\", \"parameters\": {\"type\": \"object\", \"properties\": {\"q\": {\"type\": \"string\"}, "
    "\"filters\": {\"type\": \"object\"}, \"tags\": {\"type\": \"array\"}, \"limit\": {\"type\": [\"integer\", \"null\"]}}}}}]";

int main(void) {
  char err[256];
  jv *tools = json_parse(TOOLS, strlen(TOOLS), err, sizeof err);
  REQUIRE(tools != NULL, "tools parse: %s", err);

  const char *two =
      "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
      "<parameter=detail>\ntrue\n</parameter>\n<parameter=ratio>\n0.25\n</parameter>\n<parameter=units>\nc\n</parameter>\n"
      "</function>\n</tool_call>\n<tool_call>\n<function=search>\n<parameter=q>\nline1\nline2\n</parameter>\n"
      "<parameter=filters>\n{\"a\": [1, 2]}\n</parameter>\n<parameter=tags>\n[\"x\"]\n</parameter>\n<parameter=limit>\nnull\n"
      "</parameter>\n<parameter=extra>\n42\n</parameter>\n</function>\n</tool_call>";
  // typed by the schema (days 3, detail true), a multi-line string kept whole, JSON values parsed, a parameter the schema does not know stays a string
  test_calls("two calls", two, tools, strlen(two), 2, (const char *[]){"get_weather", "search"},
             (const char *[]){"{\"city\": \"Paris\", \"days\": 3, \"detail\": true, \"ratio\": 0.25, \"units\": \"c\"}",
                              "{\"q\": \"line1\\nline2\", \"filters\": {\"a\": [1, 2]}, \"tags\": [\"x\"], \"limit\": null, \"extra\": \"42\"}"});

  // no closing </tool_call> at the end of the output is accepted; a value that does not convert stays a string
  const char *terse = "<tool_call>\n<function=get_weather>\n<parameter=days>\nmany\n</parameter>\n</function>";
  test_calls("terse end", terse, tools, strlen(terse), 1, (const char *[]){"get_weather"}, (const char *[]){"{\"days\": \"many\"}"});
  // a truncated call is not a call: nothing is consumed and the caller keeps the text
  test_calls("truncated", "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar", tools, 0, 0, NULL, NULL);
  test_calls("no call", "plain text <tool_call>", tools, 0, 0, NULL, NULL);
  // a good call followed by other text: the call is returned, the rest is left
  const char *good = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
  char rest[128];
  snprintf(rest, sizeof rest, "%s\nthen text", good);
  test_calls("a call then text", rest, NULL, strlen(good), 1, (const char *[]){"f"}, (const char *[]){"{}"});

  // the template's own call, read back
  const char *req =
      "{\"messages\": [{\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"content\": \"\", \"tool_calls\": [{\"function\": {\"name\": \"get_weather\", "
      "\"arguments\": \"{\\\"city\\\": \\\"Z\\u00fcrich\\\", \\\"days\\\": 2, \\\"units\\\": \\\"f\\\", \\\"detail\\\": false}\"}}]}, "
      "{\"role\": \"tool\", \"content\": \"x\"}]}";
  jv *v = json_parse(req, strlen(req), err, sizeof err);
  REQUIRE(v != NULL, "request parses: %s", err);
  chat_opts o = {1, NULL, -1, NULL, NULL};
  jbuf text = {0};
  REQUIRE(chat_render(jo_get(v, "messages"), tools, &o, &text, err, sizeof err) == 0, "render: %s", err);
  const char *start = test_rfind(text.p, "<tool_call>"), *end = start ? strstr(start, "<|im_end|>") : NULL;   // the tools preamble holds an example call earlier
  REQUIRE(start && end, "the rendered prompt holds the assistant's call");
  char *body = strndup(start, (size_t)(end - start));
  test_calls("round trip", body, tools, strlen(body), 1, (const char *[]){"get_weather"},
             (const char *[]){"{\"city\": \"Z\xc3\xbcrich\", \"days\": 2, \"units\": \"f\", \"detail\": false}"});
  free(body);
  jb_free(&text);
  json_free(v);
  json_free(tools);
  return test_end();
}
