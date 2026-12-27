// JSON helpers for tests (include test.h and json.h first).
#ifndef JSON_TEST_H
#define JSON_TEST_H

// A JSON text with its keys sorted: equal for equal values whatever the order the keys came in. Malloc'ed; NULL when it is not JSON.
static inline char *test_canon(const char *json) {
  char err[128];
  jv *v = json_parse(json, strlen(json), err, sizeof err);
  if (!v) return NULL;
  jbuf b = {0};
  jb_dumps_with(&b, v, 0, 1);
  json_free(v);
  return b.p;
}

#endif
