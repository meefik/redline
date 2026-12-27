// chat_encode for the models whose template renders text (src/models/<model>/chat.c implements chat_render): render, then tokenize with the special tokens recognised, as the
// server always did. Qwen4's protocol tokenizes its segments itself (src/models/qwen4-35b-a3b/chat.c).
#include <stdio.h>

#include "chat.h"

int chat_encode(const tok *t, const jv *messages, const jv *tools, const chat_opts *o, ids *out, char *err, size_t errn) {
  jbuf text = {0};
  if (chat_render(messages, tools, o, &text, err, errn)) {
    jb_free(&text);
    return -1;
  }
  const int rc = tok_encode(t, text.p, text.n, out);
  jb_free(&text);
  if (rc) {
    snprintf(err, errn, "the messages are not valid UTF-8");
    return -1;
  }
  return 0;
}
