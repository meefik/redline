// Running the built `redline` executable ($REDLINE, set by tests/run.sh; scratch space in $TEST_TMP) from a test: one command to its end with its output captured,
// or `redline serve` in the background on a free port. Include test.h and http_client.h first.
#ifndef PROC_TEST_H
#define PROC_TEST_H
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>

static inline const char *test_redline(void) {
  const char *e = getenv("REDLINE");
  return e && *e && !access(e, X_OK) ? e : NULL;
}
static inline const char *test_tmp(void) {
  const char *d = getenv("TEST_TMP");
  return d && *d ? d : "/tmp";
}
static inline char *test_slurp(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return strdup("");
  fseek(f, 0, SEEK_END);
  const long n = ftell(f);
  rewind(f);
  char *b = malloc((size_t)n + 1);
  b[fread(b, 1, (size_t)n, f)] = 0;
  fclose(f);
  return b;
}

typedef struct {
  int rc;         // the exit status; -1 killed by a signal or by the time limit
  char *out, *err;
} cmd_res;

// Starts exe with args (NULL-terminated, args[0] is the program name) in directory cwd (NULL: the current one) with stdin from /dev/null, stdout to out, stderr to err,
// and environment changes env ("NAME=value" sets, "NAME" unsets; NULL-terminated or NULL). Returns the pid, or -1.
static inline pid_t cmd_spawn(const char *exe, char *const *args, const char *cwd, const char *const *env, const char *out, const char *err) {
  const pid_t pid = fork();
  if (pid) return pid;
  if (cwd && chdir(cwd)) _exit(126);
  for (; env && *env; env++) {
    const char *eq = strchr(*env, '=');
    if (eq) { char k[128]; snprintf(k, sizeof k, "%.*s", (int)(eq - *env), *env); setenv(k, eq + 1, 1); }
    else unsetenv(*env);
  }
  int in = open("/dev/null", O_RDONLY), o = open(out, O_WRONLY | O_CREAT | O_TRUNC, 0600), e = open(err, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  dup2(in, 0);
  dup2(o, 1);
  dup2(e, 2);
  execv(exe, args);
  _exit(127);
}
// Waits for pid up to timeout_s; returns its exit status, or -1 when it was killed (a time limit sends SIGKILL)
static inline int cmd_wait(pid_t pid, int timeout_s) {
  int st = 0;
  for (double t0 = hc_now();;) {
    const pid_t w = waitpid(pid, &st, WNOHANG);
    if (w == pid) return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    if (hc_now() - t0 > timeout_s) { kill(pid, SIGKILL); waitpid(pid, &st, 0); return -1; }
    usleep(5000);
  }
}
// Runs exe with args (NULL-terminated, up to 23, argv[0] is exe) to the end (60 s)
static inline cmd_res cmd_run(const char *exe, const char *cwd, const char *const *env, const char *const *args) {
  char *argv[25] = {(char *)exe};
  int n = 1;
  for (; n < 24 && *args; args++) argv[n++] = (char *)*args;
  char out[4200], err[4200];
  snprintf(out, sizeof out, "%s/cmd.out", test_tmp());
  snprintf(err, sizeof err, "%s/cmd.err", test_tmp());
  const pid_t pid = cmd_spawn(exe, argv, cwd, env, out, err);
  cmd_res r = {.rc = pid < 0 ? -1 : cmd_wait(pid, 60)};
  r.out = test_slurp(out);
  r.err = test_slurp(err);
  return r;
}
static inline void cmd_free(cmd_res *r) { free(r->out); free(r->err); }

static inline int test_free_port(void) {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  socklen_t l = sizeof a;
  int port = -1;
  if (fd >= 0 && !bind(fd, (struct sockaddr *)&a, sizeof a) && !getsockname(fd, (struct sockaddr *)&a, &l)) port = ntohs(a.sin_port);
  if (fd >= 0) close(fd);
  return port;
}

typedef struct {
  pid_t pid;
  int port;
  char log[4200];   // the server's stderr
} server;

// `redline serve --config <name>.yml` with the file "version: 1", a server section of the listen address 127.0.0.1:<port> (from test_free_port), keep_alive -1
// and the lines `server` ("  api_key: k\n"), then `rest` (the models section, or NULL); its stderr in <name>.log. Run in $TEST_TMP, so that no ./redline.yml or
// ./models of the caller's folder is read. Returns 0 once /health answers.
static inline int srv_start(server *s, const char *name, int port, const char *server_lines, const char *rest) {
  char out[4200], conf[4200];
  snprintf(s->log, sizeof s->log, "%s/%s.log", test_tmp(), name);
  snprintf(out, sizeof out, "%s/%s.out", test_tmp(), name);
  snprintf(conf, sizeof conf, "%s/%s.yml", test_tmp(), name);
  FILE *f = fopen(conf, "w");
  if (!f) return -1;
  fprintf(f, "version: 1\nserver:\n  listen: 127.0.0.1:%d\n  keep_alive: -1\n%s%s", port, server_lines ? server_lines : "", rest ? rest : "");
  fclose(f);
  char *argv[] = {(char *)test_redline(), "serve", "--config", conf, NULL};
  s->port = port;
  s->pid = cmd_spawn(test_redline(), argv, test_tmp(), NULL, out, s->log);
  for (int i = 0; i < 200; i++) {
    hc_resp r;
    if (hc_request(port, "GET", "/health", NULL, NULL, 0, &r, 2) == 200) { hc_free(&r); return 0; }
    hc_free(&r);
    usleep(100000);
  }
  kill(s->pid, SIGTERM);
  cmd_wait(s->pid, 30);
  return -1;
}
// SIGTERM, then the supervisor's exit status (the test never signals a process it did not start)
static inline int srv_stop(server *s) {
  kill(s->pid, SIGTERM);
  const int rc = cmd_wait(s->pid, 60);
  return rc;
}

#endif
