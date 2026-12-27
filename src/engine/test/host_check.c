// C test of the host code no model needs: the sampler (engine/sample.c) against exact probabilities, and the JSON parser and writer (engine/json.c)
// against Python's json.dumps. Prints "ok" or the failing line.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include <time.h>
#include "sample.h"

#define OK(c) do { if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); return 1; } } while (0)

// draws per id over `draws` picks from `logits` (n <= 8)
static void count(const float *logits, int n, float temp, float top_p, int top_k, uint64_t seed, int draws, int *c) {
  sampler s;
  sampler_init(&s, temp, top_p, top_k, seed);
  float w[8];
  memset(c, 0, (size_t)n * sizeof *c);
  for (int i = 0; i < draws; i++) {
    memcpy(w, logits, (size_t)n * 4);
    c[sampler_pick(&s, w, n)]++;
  }
}

// the share of every id within `tol` of p (p[i] == 0: never drawn)
static int near(const int *c, const double *p, int n, int draws, double tol) {
  for (int i = 0; i < n; i++)
    if (p[i] == 0 ? c[i] != 0 : fabs((double)c[i] / draws - p[i]) > tol) return 0;
  return 1;
}

static int sampler_checks(void) {
  int c[8];
  const float tie[] = {0.1f, 3, 3, -1, 2};
  count(tie, 5, 0, 1, 0, 1, 5, c);
  OK(c[1] == 5);   // greedy: the lowest id of the tied maxima

  const float lg[] = {2, 1, 0, -1, 0.5f};
  for (int t = 0; t < 2; t++) {   // softmax(logits / temp)
    const double temp = t ? 0.5 : 1.0;
    double p[5], z = 0;
    for (int i = 0; i < 5; i++) z += p[i] = exp(lg[i] / temp);
    for (int i = 0; i < 5; i++) p[i] /= z;
    count(lg, 5, (float)temp, 1, 0, 3, 40000, c);
    OK(near(c, p, 5, 40000, 0.01));
  }

  const float nuc[] = {logf(0.5f), logf(0.3f), logf(0.15f), logf(0.05f)};
  count(nuc, 4, 1, 0.7f, 0, 5, 20000, c);   // 0.5 + 0.3 >= 0.7: only the first two remain
  OK(near(c, (const double[]){0.5 / 0.8, 0.3 / 0.8, 0, 0}, 4, 20000, 0.015));

  const float k[] = {logf(0.4f), logf(0.3f), logf(0.2f), logf(0.06f), logf(0.04f)};
  count(k, 5, 1, 1, 2, 7, 30000, c);
  OK(near(c, (const double[]){0.4 / 0.7, 0.3 / 0.7, 0, 0, 0}, 5, 30000, 0.012));
  count(k, 5, 1, 0.5f, 2, 7, 2000, c);   // top-p within the renormalised top-k: 0.4 / 0.7 >= 0.5 keeps the first id alone
  OK(c[0] == 2000);
  count(k, 5, 1, 0.6f, 2, 7, 2000, c);   // 0.57 < 0.6 keeps both
  OK(c[1] > 0);

  int a[8] = {0}, b[8] = {0};
  count(lg, 5, 1, 1, 0, 11, 500, a);
  count(lg, 5, 1, 1, 0, 11, 500, b);
  OK(!memcmp(a, b, sizeof a));   // one seed, one sequence
  count(lg, 5, 1, 1, 0, 12, 500, b);
  OK(memcmp(a, b, sizeof a));
  return 0;
}

// `in` parsed and written back equals `out` (json.dumps(json.loads(in), ensure_ascii=False))
static int roundtrip(const char *in, const char *out, int compact, int sort) {
  char err[128];
  jv *v = json_parse(in, strlen(in), err, sizeof err);
  if (!v) return 0;
  jbuf b = {0};
  jb_dumps_with(&b, v, compact, sort);
  jb_putc(&b, 0);
  const int same = !strcmp(b.p, out);
  if (!same) printf("  %s -> %s, want %s\n", in, b.p, out);
  jb_free(&b);
  json_free(v);
  return same;
}

static int rejected(const char *in, size_t n) {
  char err[128];
  jv *v = json_parse(in, n, err, sizeof err);
  json_free(v);
  return !v && err[0];
}

static int json_checks(void) {
  OK(roundtrip("{\"b\": [1, 2.5, -0, 1e3, true, null], \"a\": \"x\"}", "{\"b\": [1, 2.5, 0, 1000.0, true, null], \"a\": \"x\"}", 0, 0));
  OK(roundtrip("{\"b\":1,\"a\":{\"d\":2,\"c\":3}}", "{\"a\":{\"c\":3,\"d\":2},\"b\":1}", 1, 1));
  OK(roundtrip("\"\\u00e9\\ud83d\\ude00\\n\\t\\\"\\\\\\/\\u0001\"", "\"é😀\\n\\t\\\"\\\\/\\u0001\"", 0, 0));
  OK(roundtrip("[0.1, 1E-7, 123456789012345678901234567890]", "[0.1, 1e-07, 123456789012345678901234567890]", 0, 0));
  char err[64];
  jv *v = json_parse("{\"a\": 1, \"a\": 2}", 16, err, sizeof err);
  OK(v && jo_get(v, "a")->num == 2 && !jo_get(v, "b"));   // the last duplicate wins
  json_free(v);

  // repeated keys are one member: the first one's place, the last one's value, sorted or not
  OK(roundtrip("{\"c\":1,\"a\":2,\"c\":3,\"b\":4,\"a\":5}", "{\"c\":3,\"a\":5,\"b\":4}", 1, 0));
  OK(roundtrip("{\"c\":1,\"a\":2,\"c\":3,\"b\":4,\"a\":5}", "{\"a\":5,\"b\":4,\"c\":3}", 1, 1));
  OK(roundtrip("{}", "{}", 0, 1));
  jbuf big = {0};   // as many keys as a request's tool schema may bring: written in n log n (quadratic, this took a minute and more)
  jb_putc(&big, '{');
  for (int i = 0; i < 200000; i++) jb_printf(&big, "%s\"k%d\":1", i ? "," : "", 199999 - i);
  jb_putc(&big, '}');
  v = json_parse(big.p, big.n, err, sizeof err);
  OK(v);
  jbuf w = {0};
  const clock_t t0 = clock();
  jb_dumps_with(&w, v, 1, 1);
  OK(clock() - t0 < 2 * CLOCKS_PER_SEC && w.n == big.n);
  jb_free(&w);
  jb_free(&big);
  json_free(v);

  static const char *const bad[] = {"", "[1,]", "{\"a\" 1}", "01", "1.", "[1] x", "'a'", "\"\\x\"", "\"\\ud800\"", "nul", "{\"a\":1,}", "\"a\tb\""};
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) OK(rejected(bad[i], strlen(bad[i])));
  OK(rejected("\"\xff\"", 3));                 // not UTF-8
  OK(rejected("\"\xc0\xaf\"", 4));             // overlong
  OK(rejected("\"a\0b\"", 5));                 // a NUL byte inside the document
  char deep[256];
  memset(deep, '[', 100);
  memset(deep + 100, ']', 100);
  OK(rejected(deep, 200));                     // nesting deeper than 64
  OK(!rejected(deep + 36, 128));              // 64 levels
  return 0;
}

int main(void) {
  if (sampler_checks() || json_checks()) return 1;
  printf("ok\n");
  return 0;
}
