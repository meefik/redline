// Inkling-2-Mini's chat template, hard-coded (chat_template.jinja of the checkpoint), and its tool calls read back from the
// model's output (the `response_template` of tokenizer_config.json: sections between special tokens, the call as JSON).
// Held to the Jinja template's output.
//
// Two choices are the engine's, not the template's: thinking off (chat_opts.think = 0) is reasoning_effort "none" (the
// template has no switch; effort 0 lowers reasoning but does not remove it), and tool-call arguments given as a JSON string,
// as the OpenAI API carries them, are parsed into the object the template requires ("canonicalize upstream").
// Images are refused: the engine is text only.
#define _GNU_SOURCE
#include "chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

// effort_map of the template, its values as Jinja prints them
static const char *const EFFORT[][2] = {{"none", "0"},  {"minimal", "0.1"}, {"low", "0.2"}, {"medium", "0.7"},
                                        {"high", "0.9"}, {"xhigh", "0.99"},  {"max", "0.99"}};

static int emit_effort(const chat_opts *o, jbuf *out, char *err, size_t errn) {
  const char *num = "0.9";   // the template's default
  const char *eff = o->think ? o->effort : "none";
  if (eff) {
    const char *k;
    size_t kn, i;
    tok_trim(eff, strlen(eff), &k, &kn);
    for (i = 0; i < sizeof EFFORT / sizeof *EFFORT; i++)
      if (strlen(EFFORT[i][0]) == kn && !memcmp(EFFORT[i][0], k, kn)) break;
    if (i == sizeof EFFORT / sizeof *EFFORT) return bad(err, errn, "Unknown reasoning_effort: ", eff);
    num = EFFORT[i][1];
  }
  jb_puts(out, "<|message_system|><|content_text|>Thinking effort level: ");
  jb_puts(out, num);
  jb_puts(out, "<|end_message|>");
  return 0;
}

static void section(jbuf *out, const char *rtok, const char *kind, const char *s, size_t n) {
  jb_puts(out, rtok);
  jb_puts(out, kind);
  jb_put(out, s, n);
  jb_puts(out, "<|end_message|>");
}

// The assistant's calls by id, made at the first tool message that needs it: a request may bring tens of thousands.
typedef struct { jo_item *a; size_t n; int built; } call_index;

static void index_calls(call_index *x, const jv *messages) {
  size_t cap = 1;
  for (size_t i = 0; i < messages->n; i++) {
    const jv *tcs = jo_get(messages->v[i], "tool_calls");
    if (tcs && tcs->t == J_ARR) cap += tcs->n;
  }
  x->a = malloc(cap * sizeof *x->a);
  x->built = 1;
  for (size_t i = 0; i < messages->n; i++) {
    const jv *p = messages->v[i], *tcs = jo_get(p, "tool_calls");
    if (!is_str(jo_get(p, "role"), "assistant") || !tcs || tcs->t != J_ARR) continue;
    for (size_t j = 0; j < tcs->n; j++) {
      const jv *tid = jo_get(tcs->v[j], "id"), *fname = jo_get(jo_get(tcs->v[j], "function"), "name");
      if (tid && tid->t == J_STR && str_or_null(fname) && *fname->s) x->a[x->n] = (jo_item){tid->s, fname, x->n}, x->n++;
    }
  }
  jo_sort(x->a, x->n);
}

// The role header: the role token, then the tool's or the assistant's name (a tool result without a name takes the name of
// every earlier call with its tool_call_id, as the template's loop does).
static int header(const jv *messages, const jv *m, const char *role, call_index *calls, jbuf *h, char *err, size_t errn) {
  static const char *const ROLES[][2] = {{"user", "<|message_user|>"}, {"assistant", "<|message_model|>"},
                                         {"system", "<|message_system|>"}, {"tool", "<|message_tool|>"}};
  size_t r = 0;
  while (r < 4 && strcmp(ROLES[r][0], role)) r++;
  if (r == 4) return bad(err, errn, "Unknown message role: ", role);
  h->n = 0;
  jb_puts(h, ROLES[r][1]);
  const jv *name = jo_get(m, "name"), *id = jo_get(m, "tool_call_id");
  if ((r == 0 || r == 2) || !truthy(name)) name = NULL;
  if (name) {
    if (name->t != J_STR) return bad(err, errn, "message name must be a string", NULL);
    jb_puts(h, name->s);
  } else if (r == 3 && truthy(id) && (truthy(jo_get(m, "content")) || (jo_get(m, "content") && jo_get(m, "content")->t == J_STR))) {
    // (only a header that will be written: then the walk over calls sharing an id is paid for in output, which is capped)
    if (id->t == J_STR) {
      if (!calls->built) index_calls(calls, messages);
      for (size_t i = jo_find(calls->a, calls->n, id->s); i < calls->n && !strcmp(calls->a[i].k, id->s); i++) jb_puts(h, calls->a[i].v->s);
    }
  }
  jb_putc(h, 0);
  h->n--;
  return 0;
}

static int content(const jv *m, const char *role, const char *rtok, int has_calls, int has_reasoning, jbuf *out, char *err,
                   size_t errn) {
  const jv *c = jo_get(m, "content");
  const int assistant = !strcmp(role, "assistant");
  if (c && c->t == J_STR) {
    if (c->n || !(assistant && (has_calls || has_reasoning))) section(out, rtok, "<|content_text|>", c->s, c->n);
    return 0;
  }
  if (!truthy(c)) return 0;
  if (c->t != J_ARR) return bad(err, errn, "content must be a string or an array of parts", NULL);
  for (size_t i = 0; i < c->n; i++) {
    const jv *p = c->v[i];
    if (out->n > CHAT_PROMPT_MAX) return bad(err, errn, "the prompt is too long", NULL);
    if (p->t == J_STR) {
      section(out, rtok, "<|content_text|>", p->s, p->n);
      continue;
    }
    const jv *ty = jo_get(p, "type");
    if (!ty || is_str(ty, "text") || is_str(ty, "input_text")) {   // a part that is no object has no type either
      const jv *t = jo_get(p, "text");
      if (t && t->t == J_STR) section(out, rtok, "<|content_text|>", t->s, t->n);
      else section(out, rtok, "<|content_text|>", "", 0);
    } else if (is_str(ty, "image") || is_str(ty, "input_image") || is_str(ty, "image_url")) {
      return bad(err, errn, "image content is not supported by this engine (text only)", NULL);
    } else if (is_str(ty, "audio") || is_str(ty, "input_audio") || is_str(ty, "audio_url")) {
      return bad(err, errn, "Inkling 2 does not accept audio input", NULL);
    } else {
      return bad(err, errn, "Unsupported content part type: ", ty->t == J_STR ? ty->s : "(not a string)");
    }
  }
  return 0;
}

static int tool_calls(const jv *m, const jv *tcs, jbuf *out, char *err, size_t errn) {
  if (tcs->t != J_ARR) return bad(err, errn, "tool_calls must be an array", NULL);
  const jv *mname = jo_get(m, "name");
  for (size_t i = 0; i < tcs->n; i++) {
    const jv *fn = jo_get(tcs->v[i], "function"), *nm = jo_get(fn, "name");
    if (!nm || nm->t != J_STR) return bad(err, errn, "tool call function name must be a string", NULL);
    if (truthy(mname) && !is_str(mname, nm->s))
      return bad(err, errn, "assistant name does not match its tool call ", nm->s);
    const jv *a = jo_get(fn, "arguments");
    jv *parsed = NULL;
    if (truthy(a) && a->t == J_STR) {
      char perr[128];
      if (!(parsed = json_parse(a->s, a->n, perr, sizeof perr))) return bad(err, errn, "tool call arguments are not JSON: ", perr);
      a = parsed;
    }
    if (truthy(a) && a->t != J_OBJ) {
      json_free(parsed);
      return bad(err, errn, "tool call arguments must be an object", NULL);
    }
    jb_puts(out, "<|message_model|>");
    jb_puts(out, nm->s);
    jb_puts(out, "<|content_invoke_tool_json|>{\"name\":");
    jb_dumps_with(out, nm, 1, 1);
    jb_puts(out, ",\"args\":{");
    if (truthy(a)) {   // dictsort: keys in code-point order, each value compact in its own key order
      jo_item *it = malloc(a->n * sizeof *it);
      const size_t m = jo_items(a, it, 1);
      for (size_t k = 0; k < m; k++) {
        if (k) jb_putc(out, ',');
        jb_str(out, it[k].k, strlen(it[k].k));
        jb_putc(out, ':');
        jb_dumps_with(out, it[k].v, 1, 0);
      }
      free(it);
    }
    jb_puts(out, "}}<|end_message|>");
    json_free(parsed);
  }
  return 0;
}

static int render(const jv *messages, const jv *tools, const chat_opts *o, call_index *calls, jbuf *out, char *err, size_t errn) {
  if (!messages || messages->t != J_ARR || messages->n == 0) return bad(err, errn, "No messages provided.", NULL);
  if (truthy(tools)) {
    if (tools->t != J_ARR) return bad(err, errn, "tools must be an array", NULL);
    jb_puts(out, "<|message_system|>tool_declare<|content_xml|>[");
    for (size_t i = 0; i < tools->n; i++) {
      // the template's spec, keys in sort_keys order: description, name, parameters, type
      const jv *t = tools->v[i], *f = jo_get(t, "function");
      if (!f) f = t;
      const jv *d = jo_get(f, "description"), *nm = jo_get(f, "name"), *p = jo_get(f, "parameters"), *ty = jo_get(t, "type");
      if (!nm) return bad(err, errn, "a tool has no function name", NULL);
      if (i) jb_putc(out, ',');
      jb_puts(out, "{\"description\":");
      if (truthy(d)) jb_dumps_with(out, d, 1, 1);
      else jb_puts(out, "\"\"");
      jb_puts(out, ",\"name\":");
      jb_dumps_with(out, nm, 1, 1);
      jb_puts(out, ",\"parameters\":");
      if (truthy(p)) jb_dumps_with(out, p, 1, 1);
      else jb_puts(out, "{}");
      jb_puts(out, ",\"type\":");
      if (truthy(ty)) jb_dumps_with(out, ty, 1, 1);
      else jb_puts(out, "\"function\"");
      jb_putc(out, '}');
    }
    jb_puts(out, "]<|end_message|>");
  }
  int effort_done = 0, rc = 0;
  jbuf h = {0};
  for (size_t i = 0; i < messages->n && !rc; i++) {
    const jv *m = messages->v[i];
    const char *role = m->t == J_OBJ ? str_or_null(jo_get(m, "role")) : NULL;
    if (!role) { rc = bad(err, errn, "each message must be an object with a string role", NULL); break; }
    if ((rc = header(messages, m, role, calls, &h, err, errn))) break;
    if (!effort_done && strcmp(role, "system")) {
      if ((rc = emit_effort(o, out, err, errn))) break;
      effort_done = 1;
    }
    const int assistant = !strcmp(role, "assistant");
    const jv *rc_ = jo_get(m, "reasoning_content"), *tcs = jo_get(m, "tool_calls");
    const int has_reasoning = assistant && truthy(rc_), has_calls = assistant && truthy(tcs);
    if (has_reasoning) {
      if (rc_->t != J_STR) { rc = bad(err, errn, "reasoning_content must be a string", NULL); break; }
      section(out, h.p, "<|content_thinking|>", rc_->s, rc_->n);
    }
    if ((rc = content(m, role, h.p, truthy(tcs), truthy(rc_), out, err, errn))) break;
    if (out->n > CHAT_PROMPT_MAX) { rc = bad(err, errn, "the prompt is too long", NULL); break; }
    if (has_calls && (rc = tool_calls(m, tcs, out, err, errn))) break;
    if (assistant) jb_puts(out, "<|content_model_end_sampling|>");
  }
  jb_free(&h);
  if (!rc && !effort_done) rc = emit_effort(o, out, err, errn);
  return rc;
}

int chat_render(const jv *messages, const jv *tools, const chat_opts *o, jbuf *out, char *err, size_t errn) {
  call_index calls = {0};
  const int rc = render(messages, tools, o, &calls, out, err, errn);
  free(calls.a);
  return rc;
}

// The model's calls, one section each: (<|message_model|> name)? <|content_invoke_tool_json|> {"name": ..., "args": {...}}
// <|end_message|>, back to back from the start of `t`. A section that is cut off or does not hold that object ends the calls.
size_t chat_parse_calls(const char *t, size_t n, const jv *tools, chat_call **calls, size_t *used) {
  (void)tools;   // the arguments are JSON already: unlike a text format, nothing needs the parameter types
  static const char MM[] = "<|message_model|>", OPEN[] = "<|content_invoke_tool_json|>", CLOSE[] = "<|end_message|>";
  size_t nc = 0, i = 0;
  *calls = NULL;
  *used = 0;
  for (;;) {
    size_t p = i;
    if (n - p >= sizeof MM - 1 && !memcmp(t + p, MM, sizeof MM - 1)) {
      p += sizeof MM - 1;
      while (p < n && t[p] != '<') p++;   // the name the section header repeats; the JSON's is the one used
    }
    if (n - p < sizeof OPEN - 1 || memcmp(t + p, OPEN, sizeof OPEN - 1)) break;
    p += sizeof OPEN - 1;
    const char *e = memmem(t + p, n - p, CLOSE, sizeof CLOSE - 1);
    if (!e) break;
    char perr[64];
    jv *j = json_parse(t + p, (size_t)(e - (t + p)), perr, sizeof perr);
    const jv *nm = jo_get(j, "name"), *a = jo_get(j, "args");
    if (!nm || nm->t != J_STR || !a || a->t != J_OBJ) {
      json_free(j);
      break;
    }
    jbuf args = {0};
    jb_dumps(&args, a);
    jb_putc(&args, 0);
    *calls = realloc(*calls, (nc + 1) * sizeof **calls);
    (*calls)[nc++] = (chat_call){strdup(nm->s), args.p};
    json_free(j);
    i = (size_t)(e - t) + sizeof CLOSE - 1;
    *used = i;
  }
  return nc;
}
