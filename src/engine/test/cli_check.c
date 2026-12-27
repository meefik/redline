// C test of the redline executable's command line and supervisor (src/cli/) without a GPU or a model: `score` / `bench` find the model's folder (--models DIR, else the default
// models folder, and the model's NAME) and exec the engine the weights' header names; `serve` takes its settings from redline.yml (--config, else ./redline.yml, else
// redline.yml next to the executable), its models from the file's list or the folders of server.models_dir (else ./models, else models/ next to the executable),
// refuses a bad argument or file with its line, and supervises: /health, /v1/models, authentication,
// routing by "model" (names and aliases), and a model whose worker fails to load answered with a 500 while the server stays up. The weights are fake: a .red header whose
// body is missing, so every engine fails while opening the file, before any GPU work. Runs $REDLINE (tests/run.sh sets it and $TEST_TMP).
#include "test.h"
#include <sys/stat.h>
#include "http_client.h"
#include "proc_test.h"

static char tmp[4096];   // this test's directory under $TEST_TMP

static char *path(const char *name) {
  static char p[8][4700];
  static int k;
  k = (k + 1) % 8;
  snprintf(p[k], sizeof p[k], "%s/%s", tmp, name);
  return p[k];
}

// a version-3 .red header naming model_id (engine/red.h: the model field at byte 58), with nothing after it
static char *fake_red(const char *name, int model_id) {
  uint8_t h[64] = "REDLINE";
  h[8] = 3;
  h[58] = (uint8_t)model_id;
  h[59] = (uint8_t)(model_id >> 8);
  char *p = strdup(path(name));
  FILE *f = fopen(p, "wb");
  fwrite(h, 1, sizeof h, f);
  fclose(f);
  return p;
}
// models directory `root`/`name`/ with a fake weights file of model_id (core.red)
static void mkmodel(const char *root, const char *name, int model_id) {
  char rel[600];
  snprintf(rel, sizeof rel, "%s/%s", root, name);
  mkdir(path(root), 0755);
  mkdir(path(rel), 0755);
  snprintf(rel, sizeof rel, "%s/%s/core.red", root, name);
  free(fake_red(rel, model_id));
}
// the settings file `name` holding `text`; its path (one of path()'s buffers)
static char *yml(const char *name, const char *text) {
  char *p = path(name);
  FILE *f = fopen(p, "w");
  fputs(text, f);
  fclose(f);
  return p;
}

static const char *REDLINE;

// Two engines of this redline (tests/run.sh exports $REDLINE_ENGINES, a file of "<code> <model id>" lines): A and B stand for any two models, the fake weights name an engine by id
static struct { char code[32]; int id; } eng[2];
#define ENG_A eng[0]
#define ENG_B eng[1]
static int load_engines(void) {
  const char *path_ = getenv("REDLINE_ENGINES");
  FILE *f = path_ ? fopen(path_, "r") : NULL;
  int n = 0;
  while (f && n < 2 && fscanf(f, "%31s %d", eng[n].code, &eng[n].id) == 2) n++;
  if (f) fclose(f);
  return n == 2;
}

static int copy_file(const char *from, const char *to) {
  FILE *in = fopen(from, "rb"), *out = fopen(to, "wb");
  char buf[65536];
  size_t n;
  while (in && out && (n = fread(buf, 1, sizeof buf, in))) fwrite(buf, 1, n, out);
  if (in) fclose(in);
  if (out) fclose(out);
  return in && out && !chmod(to, 0755);
}

// redline with args, in cwd (default tmp)
static cmd_res call(const char *exe, const char *cwd, const char *const *args) { return cmd_run(exe ? exe : REDLINE, cwd ? cwd : tmp, NULL, args); }
// the command exits with `rc` and `stream` (out or err) holds `want`
static void expect(const char *what, cmd_res r, int rc, int err_stream, const char *want) {
  const char *s = err_stream ? r.err : r.out;
  CHECK(r.rc == rc && strstr(s, want), "%s: exit %d (want %d), %s %s%.300s want \"%s\"", what, r.rc, rc, err_stream ? "stderr" : "stdout", strstr(s, want) ? "ok " : "", s, want);
  cmd_free(&r);
}

static void run_and_score(void) {
  expect("help", call(NULL, NULL, (const char *[]){"help", NULL}), 0, 0, "usage: redline <command>");
  cmd_res h = call(NULL, NULL, (const char *[]){"help", NULL});
  int major, minor, patch;
  CHECK(sscanf(h.out, "redline %d.%d.%d\n", &major, &minor, &patch) == 3, "help starts with the version (\"redline X.Y.Z\"): %.60s", h.out);
  cmd_free(&h);
  expect("a wrong command", call(NULL, NULL, (const char *[]){"bogus", NULL}), 2, 1, "usage: redline <command>");

  // score and bench take the model's name: the folder NAME of --models (else ./models, models/ next to the executable)
  mkmodel("m", "alpha", ENG_A.id);
  mkmodel("m", "beta", ENG_B.id);
  mkmodel("m", "other", 77);
  char *m = path("m"), want[4300];
  const char *body = "file size differs from the header";   // the header names an engine: it is exec'd, opens the file and finds the body missing
  expect("bench NAME", call(NULL, NULL, (const char *[]){"bench", "--models", m, "alpha", NULL}), 1, 1, body);
  snprintf(want, sizeof want, "--models=%s", m);
  expect("--models=", call(NULL, NULL, (const char *[]){"bench", want, "--max-tokens", "16", "alpha", NULL}), 1, 1, body);
  expect("score NAME", call(NULL, NULL, (const char *[]){"score", "--models", m, "beta", NULL}), 1, 1, body);
  expect("score NAME -", call(NULL, NULL, (const char *[]){"score", "--models", m, "alpha", "-", NULL}), 1, 1, body);
  expect("a model id no engine has", call(NULL, NULL, (const char *[]){"bench", "--models", m, "other", NULL}), 1, 1, "(id 77) this redline has no engine for");
  expect("the engine's own command line check", call(NULL, NULL, (const char *[]){"score", "--models", m, "beta", "extra", NULL}), 2, 1, "redline score [--models DIR] NAME");
  expect("a name is needed", call(NULL, NULL, (const char *[]){"bench", "--models", m, NULL}), 2, 1, "needs the model's name");
  expect("score: a name is needed", call(NULL, NULL, (const char *[]){"score", "--models", m, "-", NULL}), 2, 1, "needs the model's name");
  expect("--models without a value", call(NULL, NULL, (const char *[]){"bench", "--models", NULL}), 2, 1, "--models needs a value");
  snprintf(want, sizeof want, "no model 'nope' in %s", m);
  expect("an unknown name", call(NULL, NULL, (const char *[]){"bench", "--models", m, "nope", NULL}), 2, 1, want);
  expect("a name with a slash", call(NULL, NULL, (const char *[]){"bench", "--models", path("."), "m/alpha", NULL}), 2, 1, "no model 'm/alpha' in");
  expect("bench: two names", call(NULL, NULL, (const char *[]){"bench", "--models", m, "alpha", "beta", NULL}), 2, 1, "one model name");
  expect("bench: an option's value is not the name", call(NULL, NULL, (const char *[]){"bench", "--prompt", "beta", "--models", m, "alpha", NULL}), 1, 1, body);
  // --model is gone
  expect("bench --model", call(NULL, NULL, (const char *[]){"bench", "--model", m, "alpha", NULL}), 2, 1, "no --model option");
  expect("bench -m", call(NULL, NULL, (const char *[]){"bench", "-m", m, "alpha", NULL}), 2, 1, "no --model option");
  expect("score --model=", call(NULL, NULL, (const char *[]){"score", "--model=x", "alpha", NULL}), 2, 1, "no --model option");

  // bench's sampling: its own options are checked before the weights load
  expect("bench --temperature out of range", call(NULL, NULL, (const char *[]){"bench", "--temperature", "3", "--models", m, "alpha", NULL}), 2, 1, "--temperature must be a number in [0, 2]");
  expect("bench --top-k with a temperature", call(NULL, NULL, (const char *[]){"bench", "--temperature", "1", "--top-k", "100", "--models", m, "alpha", NULL}), 2, 1, "--top-k: 1 to 64");
  expect("bench: greedy takes any top_k", call(NULL, NULL, (const char *[]){"bench", "alpha", "--models", m, "--temperature", "0", "--top-k", "100", NULL}), 1, 1, body);
  expect("bench takes no --config", call(NULL, NULL, (const char *[]){"bench", "--config", "x.yml", "--models", m, "alpha", NULL}), 2, 1, "unknown option --config");

  // without --models: ./models, else models/ next to the executable
  mkdir(path("bin"), 0755);
  char *exe = strdup(path("bin/redline"));   // path() reuses its buffers
  CHECK(copy_file(REDLINE, exe), "copy the executable");   // a copy: /proc/self/exe names the file that runs
  snprintf(want, sizeof want, "no model 'alpha' in %s", path("bin/models"));
  expect("bench without --models", call(exe, path("bin"), (const char *[]){"bench", "alpha", NULL}), 2, 1, want);
  snprintf(want, sizeof want, "%s: cannot open the models directory", path("bin/models"));
  expect("serve without models", call(exe, path("bin"), (const char *[]){"serve", NULL}), 2, 1, want);   // no ./models: models/ beside the executable
  expect("redline.example.yml reads", call(exe, path("bin"), (const char *[]){"serve", "--config", TEST_GOLDEN "/../../redline.example.yml", NULL}), 2, 1, want);
  mkmodel("bin/models", "alpha", ENG_A.id);
  expect("bench: models/ beside the executable", call(exe, path("bin"), (const char *[]){"bench", "alpha", NULL}), 1, 1, body);   // ./models is bin/models here
}

// serve takes --config alone: everything else is the file's
static void serve_args(void) {
  const char *usage = "usage: redline serve [--config FILE]";
  const char *const gone[] = {"--model", "--models", "--listen", "--api-key", "--keep-alive", "--max-concurrent"};
  for (size_t i = 0; i < sizeof gone / sizeof *gone; i++) expect(gone[i], call(NULL, NULL, (const char *[]){"serve", gone[i], "x", NULL}), 2, 1, usage);
  expect("--config twice", call(NULL, NULL, (const char *[]){"serve", "--config", "a.yml", "--config", "b.yml", NULL}), 2, 1, usage);
  expect("--config without a value", call(NULL, NULL, (const char *[]){"serve", "--config", NULL}), 2, 1, "--config needs a value");
  expect("--config of a missing file", call(NULL, NULL, (const char *[]){"serve", "--config", "x.yml", NULL}), 2, 1, "x.yml: cannot open the file");

  char want[4300];
  yml("nothere.yml", "version: 1\nserver: {models_dir: nothere}\n");
  snprintf(want, sizeof want, "%s: cannot open the models directory", path("nothere"));
  expect("models_dir missing", call(NULL, NULL, (const char *[]){"serve", "--config", "nothere.yml", NULL}), 2, 1, want);
  mkdir(path("empty"), 0755);
  mkdir(path("empty/notamodel"), 0755);   // a folder without .red files is not a model
  yml("empty.yml", "version: 1\nserver: {models_dir: empty}\n");
  expect("no model folders", call(NULL, NULL, (const char *[]){"serve", "--config", "empty.yml", NULL}), 2, 1, "no model folders");
  mkmodel("other", "x", 77);
  yml("other.yml", "version: 1\nserver: {models_dir: other}\n");
  snprintf(want, sizeof want, "%s/x: %s/x/core.red: weights file is for a model (id 77)", path("other"), path("other"));
  expect("a model no engine has", call(NULL, NULL, (const char *[]){"serve", "--config", "other.yml", NULL}), 2, 1, want);
  mkdir(path("cwd"), 0755);
  mkmodel("cwd/models", "q", ENG_B.id);   // ./models and ./redline.yml are the defaults
  yml("cwd/redline.yml", "version: 1\nmodels:\n  q:\n    kv: {gpu_tokens: 1}\n");
  expect("./redline.yml", call(NULL, path("cwd"), (const char *[]){"serve", NULL}), 2, 1, "redline.yml:4: kv.gpu_tokens must be");
  yml("cwd/redline.yml", "version: 1\nmodels:\n  q:\n    path: nowhere\n");
  snprintf(want, sizeof want, "redline.yml:4: models.q: %s/nowhere is not a model folder", path("cwd/models"));
  expect("a path under ./models", call(NULL, path("cwd"), (const char *[]){"serve", NULL}), 2, 1, want);
  yml("cwd/redline.yml", "version: 1\nserver: {models_dir: elsewhere}\n");
  snprintf(want, sizeof want, "%s: cannot open the models directory", path("cwd/elsewhere"));
  expect("server.models_dir is relative to the file", call(NULL, path("."), (const char *[]){"serve", "--config", "cwd/redline.yml", NULL}), 2, 1, want);
}

static void config_errors(void) {
  const struct { const char *text, *want; } cases[] = {
      {"", ": the file must be a mapping"},
      {"server: {}\n", ":1: 'version: 1' is missing"},
      {"version: 2\n", ":1: version must be 1"},
      {"version: 1\nbogus: 1\n", ":2: unknown key 'bogus' (the file takes version, server, models)"},
      {"version: 1\nserver:\n  port: 1\n", ":3: unknown key 'port' in 'server' (it takes listen, api_key, models_dir, keep_alive, max_concurrent)"},
      {"version: 1\nserver: {listen: localhost:80}\n", ":2: server.listen must be IPV4-ADDRESS:PORT"},
      {"version: 1\nserver: {listen: \"localhost:80\"}\n", ":2: server.listen must be IPV4-ADDRESS:PORT"},
      {"version: 1\nserver: {api_key: \"\"}\n", ":2: server.api_key must be 1-256 bytes"},
      {"version: 1\nserver: {keep_alive: 5 minutes}\n", ":2: server.keep_alive must be a duration"},
      {"version: 1\nserver: {max_concurrent: 17}\n", ":2: server.max_concurrent must be 1-16"},
      {"version: 1\nmodels: [q]\n", ":2: 'models' must be a mapping of model names"},
      {"version: 1\nmodels: {}\n", ":2: 'models' lists no model"},
      {"version: 1\nmodels:\n  q:\n    bogus: 1\n", ":4: unknown key 'bogus' in models.q (it takes path, aliases, keep_alive, max_concurrent, gpu, draft, kv, images, request_defaults)"},
      {"version: 1\nmodels:\n  q:\n    defaults: {}\n", ":4: unknown key 'defaults' in models.q"},
      {"version: 1\nmodels:\n  q: 1\n", ":3: models.q must be a mapping"},
      {"version: 1\nmodels:\n  q:\n\tkv: {}\n", ":4: a tab in the indentation"},
      {"version: 1\nmodels:\n  q:\n    aliases: [a]\n    aliases: [b]\n", ":5: 'aliases' is set twice (first on line 4)"},
      {"version: 1\nmodels:\n  q: {draft: true, draft: false}\n", ":3: 'draft' is set twice"},
      {"version: 1\nserver: {api_key: it's}   # a comment\nbogus: 1\n", ":3: unknown key 'bogus'"},
      {"version: 1\nmodels:\n  q: {aliases: x}\n", ":3: models.q.aliases must be a list of names"},
      {"version: 1\nmodels:\n  q:\n    aliases:\n      - [x]\n", ":5: models.q.aliases must be a list of names"},
      {"version: 1\nmodels:\n  q:\n    aliases: [${REDLINE_TEST_UNSET}]\n", ":4: ${REDLINE_TEST_UNSET} is not set"},
      {"version: 1\nmodels:\n  q:\n    kv: {gpu_tokens: 12}\n", ":4: kv.gpu_tokens must be a whole number"},
      {"version: 1\nmodels:\n  q:\n    kv:\n      host_tokens: 1\n", ":5: unknown key 'host_tokens' in 'kv' (it takes gpu_tokens, ram_tokens)"},
      {"version: 1\nmodels:\n  q:\n    request_defaults:\n      enable_thinking: yes\n", ":5: request_defaults.enable_thinking must be true or false"},
      {"version: 1\nmodels:\n  q:\n    request_defaults: {temperature: 3}\n", ":4: request_defaults.temperature must be a number in [0, 2]"},
      {"version: 1\nmodels:\n  q: {draft: no}\n", ":3: models.q.draft must be true or false"},
      {"version: 1\nmodels:\n  q: {keep_alive: 1d}\n", ":3: models.q.keep_alive must be a duration"},
      {"version: 1\nmodels:\n  q: {max_concurrent: 0}\n", ":3: models.q.max_concurrent must be 1-16"},
      {"version: 1\nmodels:\n  q: {gpu: -1}\n", ":3: models.q.gpu must be a GPU number, 0-15"},
      {"version: 1\nmodels:\n  q: {gpu: 16}\n", ":3: models.q.gpu must be a GPU number, 0-15"},
      {"version: 1\nmodels:\n  q: {gpu: first}\n", ":3: models.q.gpu must be a GPU number, 0-15"},
      {"version: 1\nmodels:\n  q:\n    aliases: [q]\n", ":4: the model name or alias 'q' is used twice"},
      {"version: 1\nmodels:\n  q: {}\n  r:\n    path: q\n    aliases: [q]\n", ":6: the model name or alias 'q' is used twice"},
      {"version: 1\nmodels:\n  q: {path: /nonexistent}\n", ":3: models.q: /nonexistent is not a model folder"},
      {"version: 1\nmodels:\n  q:\n    aliases: [[a]]\n", ":4: nested '[' in a flow value"},
      {"version: 1\na: &x\n", ":2: '&' at the start of a value"},
      {"version: 1\nmodels:\n  q: {}\n    x: 1\n", ":4: unexpected indentation"},
      {"version: \"unterminated\n", ":1: an unterminated quoted string"},
      {"---\n", ":1: YAML document markers"},
  };
  mkdir(path("errs"), 0755);
  mkmodel("errs/models", "q", ENG_B.id);
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
    char want[300];
    yml("errs/redline.yml", cases[i].text);
    snprintf(want, sizeof want, "redline.yml%s", cases[i].want);
    expect(cases[i].want, call(NULL, path("errs"), (const char *[]){"serve", NULL}), 2, 1, want);
  }
}

// every key, quoting and comment form; the server comes up (and is stopped at once)
static void config_accepts(void) {
  mkmodel("ok", "beta", ENG_B.id);
  mkmodel("ok", "alpha", ENG_A.id);
  char listen[64], err[4200], text[2048];
  snprintf(listen, sizeof listen, "127.0.0.1:%d", test_free_port());
  snprintf(text, sizeof text,
           "# the server\nversion: 1\nserver:\n  listen: %s\n  api_key: k\n  models_dir: ok\n  keep_alive: -1\n  max_concurrent: 8\nmodels:\n"
           "  beta:\n    aliases:\n      - Beta-1\n      - 'b#1'   # a quoted '#'\n    keep_alive: 30s\n    max_concurrent: 4\n    gpu: 1\n    draft: false\n    kv: {gpu_tokens: 512k, ram_tokens: 0}\n"
           "    request_defaults:\n      temperature: 0.6\n      top_p: 0.95\n      top_k: -1\n      max_tokens: 1k\n      enable_thinking: false\n      preserve_thinking: true\n"
           "      reasoning_effort: \"off\"\n  alpha:\n  alpha-2: {path: %s}\n", listen, path("ok/alpha"));
  char *file = strdup(yml("ok.yml", text));
  char *args[] = {(char *)REDLINE, "serve", "--config", file, NULL};
  snprintf(err, sizeof err, "%s/accepts.err", tmp);
  const pid_t pid = cmd_spawn(REDLINE, args, NULL, NULL, path("accepts.out"), err);
  char *log = strdup("");
  for (int i = 0; i < 300 && !strchr(log, '\n'); i++) { usleep(100000); free(log); log = test_slurp(err); }
  kill(pid, SIGTERM);
  CHECK(cmd_wait(pid, 30) == 0, "SIGTERM stops the server with status 0");
  free(log);
  log = test_slurp(err);
  CHECK(strstr(log, "models: beta, alpha, alpha-2; max concurrent 8; an idle model unloads after never") != NULL, "the start line names the models in the file's order: %.300s", log);
  CHECK(strstr(log, "authentication on") != NULL, "the file's api_key: %.300s", log);
  free(log);
  free(file);
}

static jv *ask(int port, const char *method, const char *path_, const char *body, const char *key, int *status) {
  char extra[600];
  hc_resp r;
  snprintf(extra, sizeof extra, "Content-Type: application/json\r\n%s%s%s", key ? "Authorization: Bearer " : "", key ? key : "", key ? "\r\n" : "");
  *status = hc_request(port, method, path_, extra, body, body ? strlen(body) : 0, &r, 30);
  jv *v = hc_json(&r);
  hc_free(&r);
  return v;
}

static void supervisor(void) {
  // The supervisor indexes a model's `gpu` into its own ROCR_VISIBLE_DEVICES list (a restricted server keeps to its GPUs), so a run under ROCR_VISIBLE_DEVICES=0
  // would refuse `gpu: 1` before the load this test looks at. The fake engines fail opening the file, before any GPU work: the test needs the names, not two cards.
  unsetenv("ROCR_VISIBLE_DEVICES");
  const int port = test_free_port();
  char *sup = path("sup"), qdir[4300], idir[4300];
  mkmodel("sup", "beta", ENG_B.id);
  mkmodel("sup", "alpha", ENG_A.id);
  snprintf(qdir, sizeof qdir, "%s/beta", sup);
  snprintf(idir, sizeof idir, "%s/alpha", sup);
  server s;
  char lines[4400];
  snprintf(lines, sizeof lines, "  api_key: sekrit\n  models_dir: %s\n", sup);
  if (!CHECK(srv_start(&s, "supervisor", port, lines, "models:\n  alpha:\n    gpu: 1\n  beta:\n    aliases: [b1]\n") == 0, "the supervisor comes up")) return;
  int st;
  jv *v = ask(port, "GET", "/health", NULL, NULL, &st);
  CHECK(st == 200 && !strcmp(hc_str(v, "status"), "ok"), "/health needs no key: %d", st);
  json_free(v);
  v = ask(port, "GET", "/v1/models", NULL, NULL, &st);
  CHECK(st == 401 && !strcmp(hc_str(v, "error.code"), "invalid_api_key"), "no key: %d", st);
  json_free(v);
  v = ask(port, "GET", "/v1/models", NULL, "wrong", &st);
  CHECK(st == 401, "a wrong key: %d", st);
  json_free(v);
  v = ask(port, "GET", "/v1/models", NULL, "sekrit", &st);
  const jv *l0 = hc_at(v, "data.0.loaded"), *l1 = hc_at(v, "data.1.loaded");
  CHECK(st == 200 && !strcmp(hc_str(v, "data.0.id"), "alpha") && !strcmp(hc_str(v, "data.1.id"), "beta") && hc_at(v, "data")->n == 2 && l0 && l1 && !l0->b && !l1->b,
        "the models, none loaded: %d", st);
  json_free(v);
  v = ask(port, "GET", "/v1/chat/completions", NULL, "sekrit", &st);
  CHECK(st == 405, "GET on the chat endpoint: %d", st);
  json_free(v);
  v = ask(port, "GET", "/v1/nothing", NULL, "sekrit", &st);
  CHECK(st == 404, "an unknown path: %d", st);
  json_free(v);

  const char *msg = "\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]";
  char body[512];
  snprintf(body, sizeof body, "{\"model\": \"gpt-4\", %s}", msg);
  v = ask(port, "POST", "/v1/chat/completions", body, "sekrit", &st);
  CHECK(st == 404 && !strcmp(hc_str(v, "error.code"), "model_not_found") && strstr(hc_str(v, "error.message"), "this server has: alpha, beta"), "an unknown model: %d", st);
  json_free(v);
  snprintf(body, sizeof body, "{\"model\": 3, %s}", msg);
  v = ask(port, "POST", "/v1/chat/completions", body, "sekrit", &st);
  CHECK(st == 400, "a model that is not a string: %d", st);
  json_free(v);
  // no model: the loaded one, else the first; the name or an alias routes
  const char *models[] = {"b1", "alpha", NULL}, *names[] = {"beta", "alpha", "alpha"};
  for (int i = 0; i < 3; i++) {
    if (models[i]) snprintf(body, sizeof body, "{\"model\": \"%s\", %s}", models[i], msg);
    else snprintf(body, sizeof body, "{%s}", msg);
    v = ask(port, "POST", "/v1/chat/completions", body, "sekrit", &st);
    char want[128];
    snprintf(want, sizeof want, "the model '%s' failed to load", names[i]);
    CHECK(st == 500 && strstr(hc_str(v, "error.message"), want), "request %d: a model whose worker fails to load: %d, want \"%s\"", i, st, want);
    json_free(v);
  }
  v = ask(port, "GET", "/health", NULL, "sekrit", &st);
  CHECK(st == 200, "still up after the failed loads: %d", st);
  json_free(v);
  CHECK(srv_stop(&s) == 0, "SIGTERM stops the server with status 0");
  char *log = test_slurp(s.log), want[4400];
  snprintf(want, sizeof want, "loading beta on GPU 0 (%s, %s engine)", qdir, ENG_B.code);
  CHECK(strstr(log, want) != NULL, "the log names the beta load: %.400s", log);
  snprintf(want, sizeof want, "loading alpha on GPU 1 (%s, %s engine)", idir, ENG_A.code);
  CHECK(strstr(log, want) != NULL, "the log names the alpha load");
  snprintf(want, sizeof want, "%s/core.red: file size differs from the header", qdir);
  CHECK(strstr(log, want) != NULL, "the log has the engine's reason");
  CHECK(strstr(log, "the beta worker exited with status 1") != NULL, "the log has the worker's exit");
  free(log);
}

int main(void) {
  REDLINE = test_redline();
  if (!REDLINE) return test_skip("$REDLINE is not set (tests/run.sh sets it to the built executable)");
  if (!load_engines()) return test_skip("$REDLINE_ENGINES does not list two engines (tests/run.sh sets it; make engine writes the list)");
  char real[4096];
  snprintf(real, sizeof real, "%s/cli", test_tmp());
  mkdir(real, 0755);
  if (!realpath(real, tmp)) return test_skip("no scratch directory");
  run_and_score();
  serve_args();
  config_errors();
  config_accepts();
  supervisor();
  return test_end();
}
