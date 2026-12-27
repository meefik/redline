// Muse-Glimmer-1.5-30B's chat template, hard-coded (chat_template.jinja of the checkpoint), and its tool calls read back from the model's output (the `response_template`
// of tokenizer_config.json: <atem:invoke> blocks). Held to the Jinja template's output.
//
// Choices that are the engine's, not the template's: thinking off (chat_opts.think = 0) is reasoning_effort "low" (the template has no switch; its lowest strength lowers
// reasoning but does not remove it), tool-call arguments given as a JSON string, as the OpenAI API carries them, are parsed into the object the template requires (an empty
// string is an empty object), and images without a vision tower (and by types other than image_url), video, namespace tools and deferred tools are refused: the
// engine has no tool search.
#define _GNU_SOURCE
#include "chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "tok.h"

static int bad(char *err, size_t n, const char *what, const char *arg) {
  snprintf(err, n, "%s%s", what, arg ? arg : "");
  return -1;
}

// Jinja truthiness: undefined, null, false, 0, "" and empty containers are false
static int truthy(const jv *v) {
  if (!v) return 0;
  switch (v->t) {
    case J_NULL: return 0;
    case J_BOOL: return v->b;
    case J_NUM: return v->num != 0;
    case J_STR: return v->n > 0;
    default: return v->n > 0;
  }
}
static int is_str(const jv *v, const char *s) { return v && v->t == J_STR && !strcmp(v->s, s); }
static const char *str_or_null(const jv *v) { return v && v->t == J_STR ? v->s : NULL; }

// the template's esc(): "<|" is broken so no caller text is a special token, and the media placeholders so none stays a placeholder
static void esc(jbuf *o, const char *s, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (s[i] == '<') {
      if (i + 1 < n && s[i + 1] == '|') { jb_puts(o, "< "); continue; }   // "<|" becomes "< |": the "|" follows as it is
      if (n - i >= 7 && !memcmp(s + i, "<image>", 7)) { jb_puts(o, "< image>"); i += 6; continue; }
      if (n - i >= 7 && !memcmp(s + i, "<video>", 7)) { jb_puts(o, "< video>"); i += 6; continue; }
    }
    jb_putc(o, s[i]);
  }
}

// esc_header (no line breaks) and esc_attr (and the XML characters, for an attribute)
static void esc_head(jbuf *o, const char *s, size_t n, int attr) {
  jbuf t = {0};
  esc(&t, s, n);
  for (size_t i = 0; i < t.n; i++) {
    const char c = t.p[i];
    if (c == '\r' || c == '\n') jb_putc(o, ' ');
    else if (attr && c == '&') jb_puts(o, "&amp;");
    else if (attr && c == '"') jb_puts(o, "&quot;");
    else if (attr && c == '\'') jb_puts(o, "&#39;");
    else if (attr && c == '<') jb_puts(o, "&lt;");
    else if (attr && c == '>') jb_puts(o, "&gt;");
    else jb_putc(o, c);
  }
  jb_free(&t);
}

// esc(value | tojson)
static void esc_json(jbuf *o, const jv *v) {
  jbuf t = {0};
  jb_dumps(&t, v);
  esc(o, t.p ? t.p : "", t.n);
  jb_free(&t);
}

// render_content: a string, or the text parts of a list. Adjacent text parts are escaped as the one string they make: a "<|" split over two parts is one in the prompt.
static void flush_text(jbuf *o, jbuf *text) {
  esc(o, text->p ? text->p : "", text->n);
  text->n = 0;
}
static int content_parts(const jv *c, jbuf *o, chat_images *images, jbuf *text, char *err, size_t errn) {
  for (size_t i = 0; i < c->n; i++) {
    const jv *p = c->v[i];
    if (p->t != J_OBJ) return bad(err, errn, "a content part must be an object", NULL);
    const jv *ty = jo_get(p, "type");
    const char *t = str_or_null(ty);
    if (!t) t = "";
    if (!strcmp(t, "image_url") && images) {   // the template's <|patch|>, and what the processor makes of it: the pads between the image's marks
      const jv *u = jo_get(p, "image_url"), *url = u && u->t == J_OBJ ? jo_get(u, "url") : u;
      if (!url || url->t != J_STR) return bad(err, errn, "an image_url part needs a url", NULL);
      if (images->n == RUN_IMAGES) return bad(err, errn, "too many images in the request", NULL);
      images->v[images->n].url = url->s;
      images->v[images->n++].len = url->n;
      flush_text(o, text);
      jb_puts(o, "<|image_start|><|patch|><|image_end|>");
      continue;
    }
    if (!strcmp(t, "image") || !strcmp(t, "input_image") || !strcmp(t, "image_url") || !strcmp(t, "video") || !strcmp(t, "input_video") || !strcmp(t, "video_url"))
      return bad(err, errn, "image and video content is not supported by this engine (text only)", NULL);
    if (!strcmp(t, "text") || !strcmp(t, "input_text") || !strcmp(t, "output_text")) {
      const jv *x = jo_get(p, "text");
      if (x && x->t == J_STR) jb_put(text, x->s, x->n);
    }
  }
  return 0;
}

static int content(const jv *c, jbuf *o, chat_images *images, char *err, size_t errn) {
  if (!c || c->t == J_NULL) return 0;
  if (c->t == J_STR) { esc(o, c->s, c->n); return 0; }
  if (c->t != J_ARR) return bad(err, errn, "content must be a string or an array of parts", NULL);
  jbuf text = {0};
  const int rc = content_parts(c, o, images, &text, err, errn);
  if (!rc) flush_text(o, &text);
  jb_free(&text);
  return rc;
}

// The tools: the template's render_tool_defs for function tools
static int tool_defs(const jv *tools, jbuf *o, char *err, size_t errn) {
  jb_puts(o,
          "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
          "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
          "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
          "</atem:invoke>\n</atem:function_calls>\n\n"
          "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. "
          "The output is not expected to be valid XML and is parsed with regular expressions.\n"
          "Here are the functions available in JSONSchema format:\n"
          "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
  for (size_t i = 0; i < tools->n; i++) {
    const jv *t = tools->v[i];
    if (t->t != J_OBJ) return bad(err, errn, "a tool must be an object", NULL);
    if (is_str(jo_get(t, "type"), "namespace")) return bad(err, errn, "namespace tools are not supported by this engine", NULL);
    const jv *f = jo_get(t, "function");
    if (!f) f = t;
    const jv *nm = jo_get(f, "name"), *d = jo_get(f, "description"), *p = jo_get(f, "parameters");
    if (!nm || nm->t != J_STR) return bad(err, errn, "a tool has no function name", NULL);
    if (truthy(jo_get(f, "defer_loading"))) return bad(err, errn, "deferred tools are not supported by this engine", NULL);
    jb_puts(o, "\n{\"name\": ");
    esc_json(o, nm);
    jb_puts(o, ", \"description\": ");
    static const jv empty = {.t = J_STR, .s = "", .n = 0};
    esc_json(o, truthy(d) ? d : &empty);
    jb_puts(o, ", \"parameters\": ");
    if (!truthy(p)) {
      jb_puts(o, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    } else if (p->t == J_OBJ && !jo_get(p, "additionalProperties")) {   // (p | tojson)[:-1] ~ ', "additionalProperties": false}'
      jbuf t2 = {0};
      jb_dumps(&t2, p);
      esc(o, t2.p, t2.n - 1);
      jb_puts(o, ", \"additionalProperties\": false}");
      jb_free(&t2);
    } else {
      esc_json(o, p);
    }
    jb_putc(o, '}');
  }
  jb_puts(o,
          "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in "
          "consecutive messages, as shown below:\n"
          "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
          "to=example_tool_name_1.example_function_name_1\n\n"
          "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
          "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
          "</atem:invoke>\n</atem:function_calls>\n\n"
          "to=example_tool_name_2.example_function_name_2\n\n"
          "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
          "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
          "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
          "</atem:invoke>\n</atem:function_calls>\n\n"
          "Tool Use Constraints:\n"
          "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
  return 0;
}

// the first tool's name, the one the template's recipient list shows as an example
static const char *first_tool(const jv *tools) {
  const jv *t = tools->v[0], *f = jo_get(t, "function");
  return str_or_null(jo_get(f ? f : t, "name"));
}

static void recipients(const jv *tools, jbuf *o) {
  jb_puts(o,
          "Use the appropriate recipient for each message:\n\n"
          "- \"self\": private reasoning and tool planning.\n"
          "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
  if (tools) jb_puts(o, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
  jb_puts(o,
          "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool "
          "updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", ");
  if (tools) {
    jb_putc(o, '"');
    esc_head(o, "[func_name] (e.g., ", 19, 0);
    esc_head(o, first_tool(tools), strlen(first_tool(tools)), 0);
    jb_puts(o, ")\", ");
  }
  jb_puts(o, "\"user\".");
}

// replace(old, new) on the system message, the four spellings the template lists
static void strength(jbuf *o, const char *s, size_t n) {
  static const char *const W[][2] = {{"Reasoning effort", "Reasoning strength"}, {"Reasoning Effort", "Reasoning Strength"},
                                     {"reasoning effort", "reasoning strength"}, {"REASONING EFFORT", "REASONING STRENGTH"}};
  for (size_t i = 0; i < n;) {
    size_t k = 0;
    for (; k < 4; k++)
      if (n - i >= 16 && !memcmp(s + i, W[k][0], 16)) break;
    if (k < 4) { jb_puts(o, W[k][1]); i += 16; }
    else jb_putc(o, s[i++]);
  }
}

static int has_strength(const char *s, size_t n) {   // 'reasoning strength:' in the lower-cased instructions
  static const char K[] = "reasoning strength:";
  for (size_t i = 0; i + sizeof K - 1 <= n; i++) {
    size_t k = 0;
    while (k < sizeof K - 1 && (s[i + k] | 0x20) == K[k]) k++;
    if (k == sizeof K - 1) return 1;
  }
  return 0;
}

static const char *EFFORT[][2] = {{"low", "8"}, {"medium", "32"}, {"high", "256"}, {"xhigh", "512"}};

// The calls of the whole conversation by id, made at the first tool message that needs it: a request may bring tens of thousands.
typedef struct { jo_item *a; size_t n; int built; } call_index;

static void index_calls(call_index *x, const jv *messages) {
  size_t cap = 1;
  for (size_t a = 0; a < messages->n; a++) {
    const jv *tcs = jo_get(messages->v[a], "tool_calls");
    if (tcs && tcs->t == J_ARR) cap += tcs->n;
  }
  x->a = malloc(cap * sizeof *x->a);
  x->built = 1;
  for (size_t a = 0; a < messages->n; a++) {
    const jv *tcs = jo_get(messages->v[a], "tool_calls");
    if (!tcs || tcs->t != J_ARR) continue;
    for (size_t j = 0; j < tcs->n; j++) {
      const jv *tid = jo_get(tcs->v[j], "id"), *fname = jo_get(jo_get(tcs->v[j], "function"), "name");
      if (tid && tid->t == J_STR && fname && fname->t == J_STR) x->a[x->n] = (jo_item){tid->s, fname, x->n}, x->n++;
    }
  }
  jo_sort(x->a, x->n);
  size_t n = 0;   // only the last call of an id counts: ids may all be one, and a walk over them for every result would be quadratic
  for (size_t i = 0; i < x->n; i++)
    if (n && !strcmp(x->a[n - 1].k, x->a[i].k)) x->a[n - 1] = x->a[i];
    else x->a[n++] = x->a[i];
  x->n = n;
}

static int render(const jv *messages, const jv *tools, const chat_opts *o, call_index *calls, jbuf *out, char *err, size_t errn) {
  if (!messages || messages->t != J_ARR || messages->n == 0) return bad(err, errn, "No messages provided.", NULL);
  if (truthy(tools) && tools->t != J_ARR) return bad(err, errn, "tools must be an array", NULL);
  if (!truthy(tools)) tools = NULL;
  const char *eff = o->think ? (o->effort && *o->effort ? o->effort : "xhigh") : "low";
  size_t e = 0;
  while (e < 4 && strcmp(EFFORT[e][0], eff)) e++;
  if (e == 4) {
    snprintf(err, errn, "Unsupported reasoning_effort: %s. Expected one of: low, medium, high, xhigh.", eff);
    return -1;
  }
  char today[16];
  if (!o->date) {
    const time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(today, sizeof today, "%Y-%m-%d", &tm);
  }
  const char *date = o->date ? o->date : today;

  jb_puts(out, "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
  jb_puts(out, "Current date: ");
  jb_puts(out, date);
  jb_puts(out, ".\n\n");
  size_t first = 0;
  jbuf ins = {0};
  const jv *m0 = messages->v[0];
  if (m0->t == J_OBJ && (is_str(jo_get(m0, "role"), "system") || is_str(jo_get(m0, "role"), "developer"))) {
    jbuf raw = {0};
    int rc = content(jo_get(m0, "content"), &raw, o->images, err, errn);
    if (rc) { jb_free(&raw); return rc; }
    strength(&ins, raw.p ? raw.p : "", raw.n);
    jb_free(&raw);
    first = 1;
  }
  if (ins.n) {
    jb_put(out, ins.p, ins.n);
    jb_puts(out, "\n\n");
  }
  if (tools) {
    jbuf td = {0};
    int rc = tool_defs(tools, &td, err, errn);
    if (rc) { jb_free(&td); jb_free(&ins); return rc; }
    jb_put(out, td.p, td.n);
    jb_puts(out, "\n\n");
    jb_free(&td);
  }
  if (!has_strength(ins.p ? ins.p : "", ins.n)) {
    jb_puts(out, "Reasoning strength: ");
    jb_puts(out, EFFORT[e][1]);
    jb_puts(out, ".\n\n");
  }
  jb_free(&ins);
  recipients(tools, out);
  jb_puts(out, "<|eot|>");

  int rc = 0;
  for (size_t i = first; i < messages->n && !rc; i++) {
    if (out->n > CHAT_PROMPT_MAX) return bad(err, errn, "the prompt is too long", NULL);
    const jv *m = messages->v[i];
    const char *role = m->t == J_OBJ ? str_or_null(jo_get(m, "role")) : NULL;
    if (!role) return bad(err, errn, "each message must be an object with a string role", NULL);
    const int last = i + 1 == messages->n;
    const char *next = !last && messages->v[i + 1]->t == J_OBJ ? str_or_null(jo_get(messages->v[i + 1], "role")) : NULL;
    const char *end_token = next && !strcmp(next, role) ? "<|eom|>" : "<|eot|>";
    if (!strcmp(role, "system") || !strcmp(role, "developer") || !strcmp(role, "user")) {
      jb_puts(out, "<|start|>");
      jb_puts(out, role);
      jb_puts(out, "<|message|>");
      if ((rc = content(jo_get(m, "content"), out, o->images, err, errn))) break;
      jb_puts(out, "<|eot|>");
    } else if (!strcmp(role, "tool")) {
      const jv *nm = jo_get(m, "name"), *id = jo_get(m, "tool_call_id");
      const char *tname = truthy(nm) ? str_or_null(nm) : NULL;
      if (truthy(nm) && !tname) return bad(err, errn, "message name must be a string", NULL);
      if (!tname) {
        tname = truthy(id) ? str_or_null(id) : "";
        if (truthy(id) && !tname) return bad(err, errn, "tool_call_id must be a string", NULL);
        if (id && id->t == J_STR) {
          if (!calls->built) index_calls(calls, messages);
          const size_t a = jo_find(calls->a, calls->n, id->s);
          if (a < calls->n) tname = calls->a[a].v->s;
        }
      }
      if (!*tname) return bad(err, errn, "tool message has no name and no matching tool_call_id", NULL);
      jb_puts(out, "<|start|>tool ");
      esc_head(out, tname, strlen(tname), 0);
      jb_puts(out, "<|message|><tool_output name=\"");
      esc_head(out, tname, strlen(tname), 1);
      jb_puts(out, "\">\n");
      if ((rc = content(jo_get(m, "content"), out, o->images, err, errn))) break;
      jb_puts(out, "\n</tool_output><|eot|>");
    } else if (!strcmp(role, "assistant")) {
      const jv *rs = jo_get(m, "reasoning_content");
      if (!truthy(rs)) rs = jo_get(m, "reasoning");
      const int has_reasoning = truthy(rs);
      if (has_reasoning) {
        if (rs->t != J_STR) return bad(err, errn, "reasoning_content must be a string", NULL);
        jb_puts(out, "<|start|>assistant to=self<|message|>");
        esc(out, rs->s, rs->n);
        jb_puts(out, "<|eom|>");
      }
      jbuf body = {0};
      if ((rc = content(jo_get(m, "content"), &body, o->images, err, errn))) { jb_free(&body); break; }
      const jv *tcs = jo_get(m, "tool_calls");
      if (truthy(tcs)) {
        if (tcs->t != J_ARR) { jb_free(&body); return bad(err, errn, "tool_calls must be an array", NULL); }
        if (body.n) {
          jb_puts(out, "<|start|>assistant to=commentary<|message|>");
          jb_put(out, body.p, body.n);
          jb_puts(out, "<|eom|>");
        }
        for (size_t k = 0; k < tcs->n && !rc; k++) {
          const jv *fn = jo_get(tcs->v[k], "function"), *nm = jo_get(fn, "name");
          if (!nm || nm->t != J_STR) { rc = bad(err, errn, "tool call function name must be a string", NULL); break; }
          const jv *a = jo_get(fn, "arguments");
          jv *parsed = NULL;
          if (a && a->t == J_STR) {
            if (a->n) {
              char perr[128];
              if (!(parsed = json_parse(a->s, a->n, perr, sizeof perr))) { rc = bad(err, errn, "tool call arguments are not JSON: ", perr); break; }
              a = parsed;
            } else {
              a = NULL;
            }
          }
          if (a && a->t != J_OBJ) { json_free(parsed); rc = bad(err, errn, "tool call arguments must be an object", NULL); break; }
          jb_puts(out, "<|start|>assistant to=");
          esc_head(out, nm->s, nm->n, 0);
          jb_puts(out, "<|message|><atem:function_calls>\n<atem:invoke name=\"");
          esc_head(out, nm->s, nm->n, 1);
          jb_puts(out, "\">\n");
          jo_item *it = a ? malloc((a->n ? a->n : 1) * sizeof *it) : NULL;
          const size_t ni = a ? jo_items(a, it, 0) : 0;
          for (size_t q = 0; q < ni; q++) {
            const jv *v = it[q].v;
            jb_puts(out, "<atem:parameter name=\"");
            esc_head(out, it[q].k, strlen(it[q].k), 1);
            jb_puts(out, "\">");
            if (v->t == J_BOOL) jb_puts(out, v->b ? "true" : "false");
            else if (v->t == J_NULL) jb_puts(out, "null");
            else if (v->t == J_OBJ || v->t == J_ARR) esc_json(out, v);
            else if (v->t == J_STR) esc(out, v->s, v->n);
            else {
              jbuf t = {0};
              jb_dumps(&t, v);
              esc(out, t.p, t.n);
              jb_free(&t);
            }
            jb_puts(out, "</atem:parameter>\n");
          }
          free(it);
          jb_puts(out, "</atem:invoke>\n</atem:function_calls>");
          jb_puts(out, k + 1 == tcs->n ? end_token : "<|eom|>");
          json_free(parsed);
        }
      } else if (body.n || !has_reasoning) {
        const jv *rcp = jo_get(m, "recipient"), *et = jo_get(m, "end_turn");
        const char *rec = truthy(rcp) ? str_or_null(rcp) : "user";
        if (!rec) { jb_free(&body); return bad(err, errn, "recipient must be a string", NULL); }
        int end_turn = 0;
        if (!strcmp(rec, "user")) end_turn = 1;
        else if (!strcmp(rec, "self") || !strcmp(rec, "commentary")) end_turn = 0;
        else if (et && et->t != J_NULL) end_turn = truthy(et);
        jb_puts(out, "<|start|>assistant to=");
        esc_head(out, rec, strlen(rec), 0);
        jb_puts(out, "<|message|>");
        jb_put(out, body.p ? body.p : "", body.n);
        jb_puts(out, end_turn ? "<|eot|>" : "<|eom|>");
      }
      jb_free(&body);
    }
  }
  if (!rc) jb_puts(out, "<|start|>assistant");
  return rc;
}

int chat_render(const jv *messages, const jv *tools, const chat_opts *o, jbuf *out, char *err, size_t errn) {
  call_index calls = {0};
  const int rc = render(messages, tools, o, &calls, out, err, errn);
  free(calls.a);
  return rc;
}

// The model's calls, back to back from the start of `t`: <atem:function_calls> <atem:invoke name="F"> <atem:parameter name="P">V</atem:parameter>... </atem:invoke>
// </atem:function_calls>, and between two calls the next message's header (<|eom|><|start|>assistant to=F<|message|>), or a commentary message, returned as text.
// A call that is cut off ends the calls.
// A value is JSON when it parses (a number, a list, true), else the text as it is; a parameter the tool's schema types "string" stays text whatever it looks like.
size_t chat_parse_calls(const char *t, size_t n, const jv *tools, chat_call **calls, size_t *used) {
  static const char OPEN[] = "<atem:function_calls>", INV[] = "<atem:invoke name=\"", PAR[] = "<atem:parameter name=\"", PEND[] = "</atem:parameter>",
                    IEND[] = "</atem:invoke>", CEND[] = "</atem:function_calls>", EOM[] = "<|eom|><|start|>assistant to=", MSG[] = "<|message|>",
                    SAY[] = "<|eom|><|start|>assistant to=commentary<|message|>";
  size_t nc = 0, i = 0;
  *calls = NULL;
  *used = 0;
  for (;;) {
    size_t p = i;
    if (i && n - p >= sizeof SAY - 1 && !memcmp(t + p, SAY, sizeof SAY - 1)) {   // a message to the user between two calls
      p += sizeof SAY - 1;
      const char *e = memmem(t + p, n - p, EOM, 7);   // its <|eom|>
      i = e ? (size_t)(e - t) : n;
      *calls = realloc(*calls, (nc + 1) * sizeof **calls);
      (*calls)[nc++] = (chat_call){NULL, strndup(t + p, i - p)};
      *used = i;
      continue;
    }
    if (i && n - p >= sizeof EOM - 1 && !memcmp(t + p, EOM, sizeof EOM - 1)) {
      const char *m = memmem(t + p, n - p, MSG, sizeof MSG - 1);
      if (!m) break;
      p = (size_t)(m - t) + sizeof MSG - 1;
    }
    if (n - p < sizeof OPEN - 1 || memcmp(t + p, OPEN, sizeof OPEN - 1)) break;
    p += sizeof OPEN - 1;
    while (p < n && t[p] == '\n') p++;
    if (n - p < sizeof INV - 1 || memcmp(t + p, INV, sizeof INV - 1)) break;
    p += sizeof INV - 1;
    const char *q = memchr(t + p, '"', n - p);
    if (!q) break;
    const char *fname = t + p;
    const size_t fl = (size_t)(q - fname);
    p = (size_t)(q - t) + 1;
    if (p >= n || t[p] != '>') break;
    p++;
    jbuf args = {0};
    jb_putc(&args, '{');
    size_t np = 0;
    int ok = 0;
    for (;;) {
      while (p < n && t[p] == '\n') p++;
      if (n - p >= sizeof IEND - 1 && !memcmp(t + p, IEND, sizeof IEND - 1)) { p += sizeof IEND - 1; ok = 1; break; }
      if (n - p < sizeof PAR - 1 || memcmp(t + p, PAR, sizeof PAR - 1)) break;
      p += sizeof PAR - 1;
      const char *kq = memchr(t + p, '"', n - p);
      if (!kq) break;
      const char *key = t + p;
      const size_t kl = (size_t)(kq - key);
      p = (size_t)(kq - t) + 1;
      if (p >= n || t[p] != '>') break;
      p++;
      const char *ve = memmem(t + p, n - p, PEND, sizeof PEND - 1);
      if (!ve) break;
      const char *val = t + p;
      const size_t vl = (size_t)(ve - val);
      p = (size_t)(ve - t) + sizeof PEND - 1;
      char *k0 = strndup(key, kl);
      const jv *ty = chat_param_type(tools, fname, fl, k0);
      free(k0);
      char perr[64];
      jv *j = is_str(ty, "string") ? NULL : json_parse(val, vl, perr, sizeof perr);
      if (np++) jb_putc(&args, ',');
      jb_str(&args, key, kl);
      jb_puts(&args, ": ");
      if (j) jb_dumps(&args, j);
      else jb_str(&args, val, vl);
      json_free(j);
    }
    if (!ok) { jb_free(&args); break; }
    jb_putc(&args, '}');
    jb_putc(&args, 0);
    while (p < n && t[p] == '\n') p++;
    if (n - p >= sizeof CEND - 1 && !memcmp(t + p, CEND, sizeof CEND - 1)) p += sizeof CEND - 1;
    *calls = realloc(*calls, (nc + 1) * sizeof **calls);
    (*calls)[nc++] = (chat_call){strndup(fname, fl), args.p};
    i = p;
    *used = i;
  }
  return nc;
}
