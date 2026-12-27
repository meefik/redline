// What the tests of a model's tool-call parser share (include chat.h and test.h first).
#ifndef CHAT_TEST_H
#define CHAT_TEST_H

#include "json_test.h"

// chat_parse_calls(text) returns the calls (name, arguments as an object equal in value to args[i]) and consumes `used` bytes of text
static inline int test_calls(const char *what, const char *text, const jv *tools, size_t used, size_t n, const char *const *names, const char *const *args) {
  chat_call *c;
  size_t u, k = chat_parse_calls(text, strlen(text), tools, &c, &u);
  int ok = k == n && u == used;
  for (size_t i = 0; ok && i < n; i++) {
    char *got = test_canon(c[i].args), *want = test_canon(args[i]);
    ok = !strcmp(c[i].name, names[i]) && got && want && !strcmp(got, want);
    if (!ok) printf("  call %zu: %s %s, want %s %s\n", i, c[i].name, c[i].args, names[i], args[i]);
    free(got);
    free(want);
  }
  chat_calls_free(c, k);
  return CHECK(ok, "%s: %zu calls, %zu bytes used (want %zu, %zu)", what, k, u, n, used);
}

// The last occurrence of `needle` in s, or NULL
static inline const char *test_rfind(const char *s, const char *needle) {
  const char *last = NULL;
  for (const char *p = s; (p = strstr(p, needle)); p++) last = p;
  return last;
}

#endif
