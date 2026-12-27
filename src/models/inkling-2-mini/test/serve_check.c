// C test of `redline serve` for Inkling-2-Mini (the shared body: engine/test/serve_check_test.h), plus a host KV tier that is pinned when the model loads and the log line of
// the load. Needs a GPU and the model folder under $MODELS_DIR (skipped without).
#include "serve_check_test.h"

#define FOLDER "inkling-2-mini"

// a host KV tier is pinned when the model loads, and the server answers as without it
static void host_tier(void) {
  server srv;
  int st;
  if (!CHECK(sv_up(&srv, "serve_inkling", FOLDER, FOLDER, KEY, 0, "    kv: {gpu_tokens: 64k, ram_tokens: 1024}\n") == 0, "the server with a host tier comes up")) return;
  jv *r = sv_post("{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}], \"max_tokens\": 4}", &st);
  CHECK(st == 200, "kv.ram_tokens is accepted: %d %s", st, hc_str(r, "error.message"));
  json_free(r);
  CHECK(srv_stop(&srv) == 0, "SIGTERM stops the server with a host tier");
  char *log = test_slurp(srv.log);
  CHECK(strstr(log, "host tier 1024 tokens") != NULL, "the log names the host tier");
  free(log);
}

static void check_log(const char *log) { CHECK(strstr(log, "1 session, KV pool") != NULL, "one session by default"); }

int main(void) {
  static const serve_model m = {.folder = FOLDER, .reasons = 1, .extra = "    kv: {gpu_tokens: 64k}\n", .before = host_tier, .check_log = check_log};
  return serve_check_main(&m);
}
