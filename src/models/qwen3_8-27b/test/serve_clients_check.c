// C test of how `redline serve` treats its clients for Qwen3.8 (the shared body: engine/test/serve_clients_test.h), plus what is Qwen3.8's: drafting and sampling at the same
// time. A request at the server's default sampling (temperature 1.0, top_p 0.95, top_k 20) uses drafted decode (the log reports drafted steps and more than one token per
// step on code), is reproducible with a seed and differs between seeds; a request without a device-sampling top_k (top_k 0) samples on the host without drafts; temperature 0
// still drafts; min_tokens keeps the plain path. Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_clients_test.h"

#define LRU "Write a Python class implementing an LRU cache with get and put, with type hints and docstrings."

typedef struct { long tokens, drafted, steps; } steps;

// the answer's text to the prompt at the server's default sampling (no temperature, top_p or top_k in the request) plus `more` members
static char *post_text(const char *more) {
  jbuf b = {0};
  jb_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": \"" LRU "\"}], \"max_tokens\": 300, \"chat_template_kwargs\": {\"enable_thinking\": false}}");
  char *body = sv_with(b.p, more);
  int st;
  jv *v = sv_post(body, &st);
  char *text = strdup(st == 200 ? sv_content(v) : "");
  CHECK(st == 200, "request (%s): %d", more, st);
  json_free(v);
  jb_free(&b);
  free(body);
  return text;
}

// "serve: ... N tokens, X ms/token, D drafted steps of S, ..." of each request, from the log
static int parse_log(const char *log, steps *out, int max) {
  int n = 0;
  for (const char *l = log; l && n < max; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL) {
    if (strncmp(l, "serve:", 6)) continue;
    const char *p = strstr(l, " tokens, ");
    if (!p) continue;
    while (p > l && isdigit((unsigned char)p[-1])) p--;
    float ms;
    steps s;
    if (sscanf(p, "%ld tokens, %f ms/token, %ld drafted steps of %ld", &s.tokens, &ms, &s.drafted, &s.steps) == 4) out[n++] = s;
  }
  return n;
}

// the six requests of this section are the last six lines of the log
static void sampling(void) {
  char *a = post_text(", \"seed\": 1"),   // default sampling: temperature 1.0, top_p 0.95, top_k 20
       *b = post_text(", \"seed\": 1"), *c = post_text(", \"seed\": 2");
  free(post_text(", \"top_k\": 0, \"seed\": 3"));   // no device path: host sampling, no drafts
  free(post_text(", \"temperature\": 0"));
  free(post_text(", \"seed\": 4, \"min_tokens\": 20"));   // min_tokens without ignore_eos: plain device chain, no drafts
  CHECK(!strcmp(a, b) && strcmp(a, c) && strlen(a) > 200, "a seed reproduces the sampled text, another seed gives another (%zu chars)", strlen(a));
  free(a); free(b); free(c);
}

static void check_log(const char *log) {
  steps all[512], *s;
  const int n = parse_log(log, all, 512);
  if (!CHECK(n >= 6, "the log has a line per request: %d\n%s", n, log)) return;
  s = all + n - 6;   // the six requests of sampling() are the last six lines of the log
  CHECK(s[0].drafted > 0 && s[0].drafted == s[0].steps && s[1].drafted == s[1].steps && s[0].steps == s[1].steps, "the sampled requests are drafted, and a seed gives the same steps");
  CHECK((double)s[0].tokens / (double)s[0].steps > 1.5, "code: several tokens per step at the default sampling: %ld in %ld steps", s[0].tokens, s[0].steps);
  CHECK(s[2].drafted > 0 && s[4].drafted > 0 && (double)s[4].tokens / (double)s[4].steps > 1.5, "another seed and temperature 0 draft too");
  CHECK(s[3].drafted == 0 && s[3].steps == 0 && s[5].drafted == 0 && s[5].steps == 0, "top_k 0 and min_tokens: no drafted steps");
}

int main(void) {
  static const clients_model m = {"qwen3_8-27b", 65536, sampling, check_log, "    kv: {gpu_tokens: 64k}\n", 1};   // the connection checks run on Qwen4
  return clients_main(&m);
}
