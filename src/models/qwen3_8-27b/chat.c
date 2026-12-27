#define _GNU_SOURCE
#include "chat.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tok.h"

static const char EFFORT_XHIGH[] =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible "
    "alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
static const char EFFORT_LOW[] =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary "
    "elaboration.";
static const char TOOLS_HEAD[] = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
static const char TOOLS_TAIL[] =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
    "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be "
    "nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning "
    "for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, "
    "answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

static int bad(char *err, size_t n, const char *what) {
  snprintf(err, n, "%s", what);
  return -1;
}

// render_content(content, ...) |trim: the text of a message's content in `tmp` (reset first), as a span
static int content_text(const jv *c, int is_system, chat_images *images, jbuf *tmp, const char **s, size_t *n, char *err, size_t errn) {
  tmp->n = 0;
  if (tmp->p) tmp->p[0] = 0;
  if (!c || c->t == J_NULL) {
  } else if (c->t == J_STR) {
    jb_put(tmp, c->s, c->n);
  } else if (c->t == J_ARR) {
    for (size_t i = 0; i < c->n; i++) {
      const jv *it = c->v[i];
      if (it->t != J_OBJ) return bad(err, errn, "Unexpected item type in content.");
      const jv *ty = jo_get(it, "type");
      const int tstr = ty && ty->t == J_STR;
      if (images && !is_system && tstr && !strcmp(ty->s, "image_url")) {
        const jv *u = jo_get(it, "image_url"), *url = u && u->t == J_OBJ ? jo_get(u, "url") : u;
        if (!url || url->t != J_STR) return bad(err, errn, "an image_url part needs a url");
        if (images->n == RUN_IMAGES) return bad(err, errn, "too many images in the request");
        images->v[images->n].url = url->s;
        images->v[images->n++].len = url->n;
        jb_puts(tmp, "<|vision_start|><|image_pad|><|vision_end|>");
        continue;
      }
      if (jo_get(it, "image") || jo_get(it, "image_url") || (tstr && !strcmp(ty->s, "image")) || jo_get(it, "video") ||
          (tstr && !strcmp(ty->s, "video")))
        return bad(err, errn, is_system ? "System message cannot contain images or videos."
                                        : "image and video content is not supported by this engine (text only)");
      const jv *tx = jo_get(it, "text");
      if (!tx) return bad(err, errn, "Unexpected item type in content.");
      if (tx->t != J_STR) return bad(err, errn, "content text must be a string");
      jb_put(tmp, tx->s, tx->n);
    }
  } else {
    return bad(err, errn, "Unexpected content type.");
  }
  if (!tmp->p) jb_put(tmp, "", 0);
  tok_trim(tmp->p, tmp->n, s, n);
  return 0;
}

static int starts(const char *s, size_t n, const char *p) {
  size_t k = strlen(p);
  return n >= k && !memcmp(s, p, k);
}
static int ends(const char *s, size_t n, const char *p) {
  size_t k = strlen(p);
  return n >= k && !memcmp(s + n - k, p, k);
}

static const char *role_of(const jv *m) {
  const jv *r = jo_get(m, "role");
  return r && r->t == J_STR ? r->s : NULL;
}

int chat_render(const jv *messages, const jv *tools, const chat_opts *o, jbuf *out, char *err, size_t errn) {
  if (!messages || messages->t != J_ARR || messages->n == 0) return bad(err, errn, "No messages provided.");
  for (size_t i = 0; i < messages->n; i++)
    if (messages->v[i]->t != J_OBJ || !role_of(messages->v[i])) return bad(err, errn, "each message must be an object with a string role");
  const size_t nm = messages->n;
  jbuf tmp = {0};
  const char *c;
  size_t cn;
  int rc = -1;

  const char *instr = "";
  if (o->think) {
    const char *eff = o->effort ? o->effort : "xhigh";
    if (!strcmp(eff, "xhigh")) instr = EFFORT_XHIGH;
    else if (!strcmp(eff, "low")) instr = EFFORT_LOW;
    else if (strcmp(eff, "medium")) {
      snprintf(err, errn, "Unexpected reasoning effort %s. Supported types are xhigh (default), medium, and low.", eff);
      goto done;
    }
  }
  const int have_tools = tools && tools->t == J_ARR && tools->n > 0;
  const jv *m0 = messages->v[0];
  const int sys0 = !strcmp(role_of(m0), "system");
  if (have_tools) {
    jb_puts(out, "<|im_start|>system\n");
    if (*instr) { jb_puts(out, instr); jb_puts(out, "\n\n"); }
    jb_puts(out, TOOLS_HEAD);
    for (size_t i = 0; i < tools->n; i++) {
      jb_putc(out, '\n');
      jb_dumps(out, tools->v[i]);
    }
    jb_puts(out, TOOLS_TAIL);
    if (sys0) {
      if (content_text(jo_get(m0, "content"), 1, NULL, &tmp, &c, &cn, err, errn)) goto done;
      if (cn) { jb_puts(out, "\n\n"); jb_put(out, c, cn); }
    }
    jb_puts(out, "<|im_end|>\n");
  } else if (sys0) {
    if (content_text(jo_get(m0, "content"), 1, NULL, &tmp, &c, &cn, err, errn)) goto done;
    if (cn) {
      jb_puts(out, "<|im_start|>system\n");
      if (*instr) { jb_puts(out, instr); jb_puts(out, "\n\n"); }
      jb_put(out, c, cn);
      jb_puts(out, "<|im_end|>\n");
    } else if (*instr) {
      jb_printf(out, "<|im_start|>system\n%s<|im_end|>\n", instr);
    }
  } else if (*instr) {
    jb_printf(out, "<|im_start|>system\n%s<|im_end|>\n", instr);
  }

  // the last user message that is not entirely tool responses
  long last_query = -1;
  for (size_t i = nm; i-- > 0;) {
    if (strcmp(role_of(messages->v[i]), "user")) continue;
    const int seen = o->images ? o->images->n : 0;   // this pass only looks: the render below lists the images
    if (content_text(jo_get(messages->v[i], "content"), 0, o->images, &tmp, &c, &cn, err, errn)) goto done;
    if (o->images) o->images->n = seen;
    if (!(starts(c, cn, "<tool_response>") && ends(c, cn, "</tool_response>"))) { last_query = (long)i; break; }
  }
  if (last_query < 0) { bad(err, errn, "No user query found in messages."); goto done; }

  for (size_t i = 0; i < nm; i++) {
    const jv *m = messages->v[i];
    const char *role = role_of(m);
    if (content_text(jo_get(m, "content"), 0, strcmp(role, "system") ? o->images : NULL, &tmp, &c, &cn, err, errn)) goto done;
    if (!strcmp(role, "system")) {
      if (i) { bad(err, errn, "System message must be at the beginning."); goto done; }
    } else if (!strcmp(role, "user")) {
      jb_puts(out, "<|im_start|>user\n");
      jb_put(out, c, cn);
      jb_puts(out, "<|im_end|>\n");
    } else if (!strcmp(role, "assistant")) {
      char *content = strndup(c, cn);   // tmp is reused below
      const jv *rc_ = jo_get(m, "reasoning_content");
      jb_puts(out, "<|im_start|>assistant\n");
      if (o->preserve_thinking != 0 || (long)i > last_query) {
        const char *r = "";
        size_t rn = 0;
        if (rc_ && rc_->t == J_STR) tok_trim(rc_->s, rc_->n, &r, &rn);
        jb_puts(out, "<think>\n");
        jb_put(out, r, rn);
        jb_puts(out, "\n</think>\n\n");
      }
      jb_puts(out, content);
      const jv *tcs = jo_get(m, "tool_calls");
      if (tcs && tcs->t == J_ARR) {
        for (size_t k = 0; k < tcs->n; k++) {
          const jv *tc = tcs->v[k];
          if (tc->t != J_OBJ) { free(content); bad(err, errn, "tool_calls must be objects"); goto done; }
          if (jo_get(tc, "function")) tc = jo_get(tc, "function");
          const jv *name = jo_get(tc, "name"), *args = jo_get(tc, "arguments");
          if (!name || name->t != J_STR) { free(content); bad(err, errn, "tool call without a function name"); goto done; }
          if (!k) jb_puts(out, cn ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
          else jb_puts(out, "\n<tool_call>\n<function=");
          jb_put(out, name->s, name->n);
          jb_puts(out, ">\n");
          jv *parsed = NULL;
          if (args && args->t == J_STR && args->n) {
            char e2[256];
            parsed = json_parse(args->s, args->n, e2, sizeof e2);
            if (!parsed || parsed->t != J_OBJ) {
              json_free(parsed);
              free(content);
              bad(err, errn, "tool call arguments must be a JSON object");
              goto done;
            }
            args = parsed;
          } else if (args && args->t == J_STR) {
            args = NULL;
          } else if (args && args->t != J_OBJ) {
            free(content);
            bad(err, errn, "tool call arguments must be a JSON object");
            goto done;
          }
          if (args) {
            jo_item *it = malloc((args->n ? args->n : 1) * sizeof *it);
            const size_t ni = jo_items(args, it, 0);
            for (size_t a = 0; a < ni; a++) {
              jb_printf(out, "<parameter=%s>\n", it[a].k);
              if (it[a].v->t == J_STR) jb_put(out, it[a].v->s, it[a].v->n);
              else jb_dumps(out, it[a].v);
              jb_puts(out, "\n</parameter>\n");
            }
            free(it);
          }
          json_free(parsed);
          jb_puts(out, "</function>\n</tool_call>");
        }
      }
      free(content);
      jb_puts(out, "<|im_end|>\n");
    } else if (!strcmp(role, "tool")) {
      const int prev_tool = i && !strcmp(role_of(messages->v[i - 1]), "tool");
      if (i && !prev_tool) jb_puts(out, "<|im_start|>user");
      jb_puts(out, "\n<tool_response>\n");
      jb_put(out, c, cn);
      jb_puts(out, "\n</tool_response>");
      if (i + 1 == nm || strcmp(role_of(messages->v[i + 1]), "tool")) jb_puts(out, "<|im_end|>\n");
    } else {
      bad(err, errn, "Unexpected message role.");
      goto done;
    }
  }
  jb_puts(out, "<|im_start|>assistant\n");
  jb_puts(out, o->think ? "<think>\n" : "<think>\n\n</think>\n\n");
  rc = 0;
done:
  jb_free(&tmp);
  return rc;
}

// ---------------------------------------------------------------------------------------------------- tool calls
static void skip_ws(const char *t, size_t n, size_t *i) {
  while (*i < n && isspace((unsigned char)t[*i])) (*i)++;
}
static int eat(const char *t, size_t n, size_t *i, const char *lit) {
  size_t k = strlen(lit);
  if (n - *i < k || memcmp(t + *i, lit, k)) return 0;
  *i += k;
  return 1;
}

// one parameter's value as JSON text: converted by the declared type, a string when it does not convert
static void put_value(jbuf *o, const char *type, const char *v, size_t n) {
  if (n == 4 && !strncasecmp(v, "null", 4)) { jb_puts(o, "null"); return; }
  jtype want = J_STR;
  if (!strcmp(type, "integer") || !strcmp(type, "int") || !strcmp(type, "number") || !strcmp(type, "float")) want = J_NUM;
  else if (!strcmp(type, "boolean") || !strcmp(type, "bool")) want = J_BOOL;
  else if (!strcmp(type, "object")) want = J_OBJ;
  else if (!strcmp(type, "array")) want = J_ARR;
  if (want != J_STR) {
    char e[64];
    jv *j = json_parse(v, n, e, sizeof e);
    const int want_int = !strcmp(type, "integer") || !strcmp(type, "int");
    const int ok = j && j->t == want && (!want_int || j->is_int);
    if (ok) jb_dumps(o, j);
    json_free(j);
    if (ok) return;
  }
  jb_str(o, v, n);
}

size_t chat_parse_calls(const char *t, size_t n, const jv *tools, chat_call **calls, size_t *used) {
  size_t i = 0, nc = 0, cap = 0, good = 0;
  *calls = NULL;
  for (;;) {
    size_t j = i;
    skip_ws(t, n, &j);
    if (!eat(t, n, &j, "<tool_call>")) break;
    skip_ws(t, n, &j);
    if (!eat(t, n, &j, "<function=")) break;
    size_t a = j;
    while (j < n && t[j] != '>') j++;
    if (j >= n) break;
    char *name = strndup(t + a, j - a);
    j++;
    jbuf args = {0};
    jb_putc(&args, '{');
    int np = 0, ok = 0;
    for (;;) {
      skip_ws(t, n, &j);
      if (eat(t, n, &j, "</function>")) { ok = 1; break; }
      if (!eat(t, n, &j, "<parameter=")) break;
      size_t b = j;
      while (j < n && t[j] != '>') j++;
      if (j >= n) break;
      char *pn = strndup(t + b, j - b);
      j++;
      size_t vs = j;
      while (j < n && strncmp(t + j, "</parameter>", 12)) j++;
      if (j >= n) { free(pn); break; }
      size_t ve = j;
      j += 12;
      if (vs < ve && t[vs] == '\n') vs++;   // one newline after the tag and one before the closing tag are the format's
      if (ve > vs && t[ve - 1] == '\n') ve--;
      if (np++) jb_puts(&args, ", ");
      jb_str(&args, pn, strlen(pn));
      jb_puts(&args, ": ");
      const jv *ty = chat_param_type(tools, name, strlen(name), pn);
      // "null" is JSON null, but not where the schema types the parameter "string" and no type list allows null: there it is text
      const jv *all = chat_param_schema(tools, name, strlen(name), pn);
      int text = ty && ty->t == J_STR && !strcmp(ty->s, "string");
      for (size_t i = 0; text && all->t == J_ARR && i < all->n; i++)
        if (all->v[i]->t == J_STR && !strcmp(all->v[i]->s, "null")) text = 0;
      if (text) jb_str(&args, t + vs, ve - vs);
      else put_value(&args, ty && ty->t == J_STR ? ty->s : "string", t + vs, ve - vs);
      free(pn);
    }
    if (!ok) { free(name); jb_free(&args); break; }
    jb_putc(&args, '}');
    skip_ws(t, n, &j);
    eat(t, n, &j, "</tool_call>");   // optional: a truncated or terse model may end after </function>
    if (nc == cap) {
      cap = cap ? cap * 2 : 4;
      *calls = realloc(*calls, cap * sizeof **calls);
    }
    (*calls)[nc++] = (chat_call){name, args.p};
    i = good = j;
  }
  *used = good;
  return nc;
}
