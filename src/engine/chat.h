// The model's chat template, hard-coded in src/models/<model>/chat.c (chat_template.jinja of its checkpoint): OpenAI-style messages and
// tools to the prompt text, and the model's tool calls (Qwen3.8 and Qwen4: the qwen3_coder XML format; Inkling-2-Mini: JSON sections) back
// to OpenAI tool_calls. Held to the Jinja template's output; a conversation the template
// rejects is rejected here with the template's own reason.
#ifndef CHAT_H
#define CHAT_H
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "run.h"
#include "tok.h"

typedef struct {
  int think;               // enable_thinking (default on); off: Qwen3.8 ends the prompt in an empty think block, Inkling uses effort "none"
  const char *effort;      // reasoning_effort, the model template's names (NULL: its default); only read when think is on
  int preserve_thinking;   // Qwen3.8: -1 unset (template default: every assistant turn keeps its think block), 0, 1
  const char *date;        // "YYYY-MM-DD" a template that prints the current date (Muse-Glimmer) uses; NULL: today by the clock (a test pins it)
  struct chat_images *images;   // set: image_url parts are taken, their URLs listed here in the prompt's order, one image pad emitted each; NULL: refused
} chat_opts;

typedef struct chat_images {
  int n;
  struct { const char *url; size_t len; } v[RUN_IMAGES];   // strings of the request
} chat_images;

// A rendered prompt past this is refused: a template that repeats a name for every content part turns a small request into gigabytes. Far above any context.
#define CHAT_PROMPT_MAX (128u << 20)
// Appends the prompt text to `out`. `messages` is the request's array; `tools` the request's array or NULL (also when empty).
// Returns 0, or -1 with a message in err (the request is invalid: 400).
int chat_render(const jv *messages, const jv *tools, const chat_opts *o, jbuf *out, char *err, size_t errn);

// The id-level form (a model whose protocol tokenizes its segments separately, so that data can never inject a control token: Qwen4): the prompt as token
// ids, the generation prompt included. Same contract as chat_render, and a model implements one or the other. chat_opts for Qwen4: think -1 unset, 0 or 1
// enable_thinking; effort "xhigh" / "high" / "low" / "off" or NULL; preserve_thinking -1 unset (true), 0, 1.
int chat_encode(const tok *t, const jv *messages, const jv *tools, const chat_opts *o, ids *out, char *err, size_t errn);

typedef struct {
  char *name;
  char *args;   // a JSON object, as json.dumps writes it; with name NULL, text the model wrote between two calls (content)
} chat_call;

// Parses the model's tool calls at the start of `text` (Qwen3.8: from its first "<tool_call>" on). Returns the number of calls parsed (malloc'ed in *calls, free with
// chat_calls_free); *used is how many bytes of `text` they consumed, so the caller can return the rest as plain content.
size_t chat_parse_calls(const char *text, size_t n, const jv *tools, chat_call **calls, size_t *used);
// The "type" the tools' schema gives parameter `key` of function fn[0..fnl): a string node or a list of them (["string", "null"]), or NULL where the schema says nothing
static inline const jv *chat_param_schema(const jv *tools, const char *fn, size_t fnl, const char *key) {
  for (size_t i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {
    const jv *t = tools->v[i], *f = jo_get(t, "function");
    if (!f) f = t;
    const jv *nm = jo_get(f, "name");
    if (!nm || nm->t != J_STR || nm->n != fnl || memcmp(nm->s, fn, fnl)) continue;
    return jo_get(jo_get(jo_get(jo_get(f, "parameters"), "properties"), key), "type");
  }
  return NULL;
}
// ... and as one type: of a list, the first that is not "null"
static inline const jv *chat_param_type(const jv *tools, const char *fn, size_t fnl, const char *key) {
  const jv *ty = chat_param_schema(tools, fn, fnl, key);
  if (ty && ty->t == J_ARR)
    for (size_t k = 0; k < ty->n; k++)
      if (ty->v[k]->t == J_STR && strcmp(ty->v[k]->s, "null")) return ty->v[k];
  return ty;
}
static inline void chat_calls_free(chat_call *c, size_t n) {
  for (size_t i = 0; i < n; i++) {
    free(c[i].name);
    free(c[i].args);
  }
  free(c);
}

#endif
