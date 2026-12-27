// C test of what Muse-Glimmer's chat code does with output the template's round trip does not write: text between two calls, a parameter whose schema lists several types,
// a tool whose name starts like the reasoning recipient, and text split over content parts. Needs no GPU and no model.
#include "test.h"
#include "chat.h"
#include "chat_test.h"
#include "json.h"
#include "model.h"

#define CALL(f, v) "<atem:function_calls>\n<atem:invoke name=\"" f "\">\n<atem:parameter name=\"q\">" v "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
#define TO(r) "<|eom|><|start|>assistant to=" r "<|message|>"

// a parameter typed ["string", "null"] is a string: a value that reads as a number stays text
static int listed_types(void) {
  static const char schema[] = "[{\"type\": \"function\", \"function\": {\"name\": \"search\", \"parameters\": {\"properties\": {\"q\": {\"type\": [\"null\", \"string\"]}}}}}]";
  const char *t = CALL("search", "123");
  char err[256] = "";
  jv *tools = json_parse(schema, sizeof schema - 1, err, sizeof err);
  REQUIRE(tools != NULL, "the schema parses: %s", err);
  chat_call *c;
  size_t used, n = chat_parse_calls(t, strlen(t), tools, &c, &used);
  REQUIRE(n == 1, "%zu calls", n);
  CHECK(!strcmp(c[0].args, "{\"q\": \"123\"}"), "the value stays text: %s", c[0].args);
  chat_calls_free(c, n);
  json_free(tools);
  return 0;
}

// content parts are joined with nothing between them: a special token or a media placeholder split over two parts is escaped as one string
static int split_parts(void) {
  static const char req[] = "[{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"a<\"}, {\"type\": \"text\", \"text\": \"|eot|>b<ima\"}, "
                            "{\"type\": \"text\", \"text\": \"ge>\"}]}]";
  char err[256] = "";
  jv *m = json_parse(req, sizeof req - 1, err, sizeof err);
  REQUIRE(m != NULL, "the messages parse: %s", err);
  const chat_opts o = {1, NULL, -1, NULL, NULL};
  jbuf out = {0};
  REQUIRE(chat_render(m, NULL, &o, &out, err, sizeof err) == 0, "render: %s", err);
  jb_putc(&out, 0);
  CHECK(strstr(out.p, "a< |eot|>b< image>") != NULL, "the split token and placeholder are broken: %s", out.p);
  jb_free(&out);
  json_free(m);
  return 0;
}

// an unnamed result takes the name of the last call with its id
static int named_by_id(void) {
  static const char req[] = "[{\"role\": \"user\", \"content\": \"q\"}, {\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"2\", \"function\": {\"name\": \"other\", \"arguments\": \"{}\"}}, {\"id\": \"1\", \"function\": {\"name\": \"first\", \"arguments\": \"{}\"}}]}, {\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"1\", \"function\": {\"name\": \"last\", \"arguments\": \"{}\"}}]}, {\"role\": \"tool\", \"tool_call_id\": \"1\", \"content\": \"r\"}]";
  char err[256] = "";
  jv *m = json_parse(req, sizeof req - 1, err, sizeof err);
  REQUIRE(m != NULL, "the messages parse: %s", err);
  const chat_opts o = {1, NULL, -1, NULL, NULL};
  jbuf out = {0};
  REQUIRE(chat_render(m, NULL, &o, &out, err, sizeof err) == 0, "render: %s", err);
  jb_putc(&out, 0);
  CHECK(strstr(out.p, "<|start|>tool last<|message|>") != NULL, "the tool's name: %s", out.p);
  jb_free(&out);
  json_free(m);
  return 0;
}

static int channel(const char *h) { return model_header_channel(h, strlen(h)); }

int main(void) {
  if (listed_types() || split_parts() || named_by_id()) return test_end();
  CHECK(channel("assistant to=self") && channel("assistant to=self<|message|>"), "to=self is reasoning");
  CHECK(!channel("assistant to=selfcheck"), "a tool named self... is not");
  const char *t = CALL("search", "a") TO("commentary") "One more." TO("search") CALL("search", "b");
  chat_call *c;
  size_t used, n = chat_parse_calls(t, strlen(t), NULL, &c, &used);
  REQUIRE(n == 3 && used == strlen(t), "%zu entries, %zu of %zu bytes", n, used, strlen(t));
  CHECK(c[0].name && !strcmp(c[0].name, "search"), "the first call");
  CHECK(!c[1].name && !strcmp(c[1].args, "One more."), "the commentary between the calls is text");
  CHECK(c[2].name && !strcmp(c[2].args, "{\"q\": \"b\"}"), "the call after it: %s", c[2].args);
  chat_calls_free(c, n);
  return test_end();
}
