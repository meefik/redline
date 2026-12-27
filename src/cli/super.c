#define _GNU_SOURCE
#include "super.h"

#include <limits.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/eventfd.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "engines.h"
#include "http.h"
#include "json.h"

#define WAIT_MAX 64     // chat requests waiting for their model; the next one gets a 503
#define CONN_MAX 128    // connections being read at once; the next one is closed
#define STOP_SECONDS 60 // a worker that has not exited this long after SIGTERM is killed

extern char **environ;

// Threads: one per connection reads the request and answers what needs no model (/health, /v1/models, errors); a chat request goes on the wait list. The
// main thread is the manager: it alone starts and stops workers and hands them requests, so the switching rule below needs no lock beyond the list's.
// One model is loaded on a GPU at a time (one R9700 holds one of these models), so each GPU has a slot: a model's `gpu` says which. Models on different
// GPUs are loaded together and served independently. Within a slot the requests are served in arrival order, and when the oldest waiting request names
// another model than the slot's loaded one, nothing more goes to the loaded model; the switch waits until the requests it holds are finished.
// what a queued request asks of its model: a chat completion, to have it loaded (answered once it is), or to unload it (once the requests it holds are done)
enum { J_CHAT, J_LOAD, J_UNLOAD };
typedef struct sjob {
  int fd, m, kind;
  jbuf body;
  struct sjob *next;
} sjob;

static const cfg *C;
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static sjob *g_head, *g_tail;
static int g_nwait, g_conns, g_ev = -1;
static volatile sig_atomic_t g_stop;
// The worker of a GPU. model, ready and max_ctx are written by the manager under g_mu, so /v1/models can read them; the rest is the manager's alone.
typedef struct {
  int model, ready, max_ctx;   // model: -1 when no worker runs
  pid_t pid;
  int ctl, held;               // its control socket; requests handed to it and not yet finished
  double t0, idle_since;
  unsigned char buf[8];        // a partial message from the worker
  int nbuf;
} slot;
static slot S[CFG_GPUS];   // set up in super_run
static slot *slot_of(int m) { return &S[C->m[m].gpu]; }

static void wake(void) {
  const uint64_t one = 1;
  (void)!write(g_ev, &one, sizeof one);
}

static void on_signal(int s) {
  (void)s;
  g_stop = 1;
  wake();
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

// ---------------------------------------------------------------------------------------------------- connections
// "Bearer <key>" (scheme case-insensitive) with the key equal to api_key; compared without an early exit
static int authorized(const char *auth) {
  if (strncasecmp(auth, "bearer", 6) || (auth[6] != ' ' && auth[6] != '\t')) return 0;
  const char *k = auth + 6;
  while (*k == ' ' || *k == '\t') k++;
  const size_t n = strlen(k), kn = strlen(C->api_key);
  unsigned diff = (unsigned)(n ^ kn);
  for (size_t i = 0; i < kn; i++) diff |= (unsigned char)(i < n ? k[i] : 0) ^ (unsigned char)C->api_key[i];
  return diff == 0;
}

// model i as /v1/models lists it; under g_mu
static void model_json(jbuf *b, int i) {
  jb_puts(b, "{\"id\": ");
  jb_str(b, C->m[i].name, strlen(C->m[i].name));
  const slot *s = slot_of(i);
  const int loaded = s->model == i && s->ready;
  jb_printf(b, ", \"object\": \"model\", \"created\": 0, \"owned_by\": \"redline\", \"loaded\": %s", loaded ? "true" : "false");
  if (loaded) jb_printf(b, ", \"max_model_len\": %d", s->max_ctx);
  jb_putc(b, '}');
}

static void models_reply(int fd) {
  jbuf b = {0};
  jb_puts(&b, "{\"object\": \"list\", \"data\": [");
  pthread_mutex_lock(&g_mu);
  for (int i = 0; i < C->n; i++) {
    if (i) jb_puts(&b, ", ");
    model_json(&b, i);
  }
  pthread_mutex_unlock(&g_mu);
  jb_puts(&b, "]}");
  http_reply(fd, 200, "application/json", b.p, b.n);
  jb_free(&b);
}

// The model a chat request names: its "model" (a name or an alias), else a loaded model (the one on the lowest GPU), else the first. -1 after the error reply.
static int route(int fd, const jbuf *body) {
  char err[256];
  jv *d = json_parse(body->p ? body->p : "", body->n, err, sizeof err);
  if (!d) return HTTP_BAD(fd, "%s", err), -1;
  const jv *v = jo_get(d, "model");
  int m = -1;
  if (d->t != J_OBJ) HTTP_BAD(fd, "the request body must be a JSON object");
  else if (v && v->t != J_NULL && v->t != J_STR) HTTP_BAD(fd, "'model' must be a string");
  else if (v && v->t == J_STR) {
    if ((m = cfg_find(C, v->s)) < 0) {
      jbuf names = {0};
      for (int i = 0; i < C->n; i++) jb_printf(&names, "%s%s", i ? ", " : "", C->m[i].name);
      http_error(fd, 404, "invalid_request_error", "model_not_found", "The model '%s' does not exist (this server has: %s)", v->s, names.p);
      jb_free(&names);
    }
  } else {
    pthread_mutex_lock(&g_mu);
    m = 0;
    for (int g = 0; g < CFG_GPUS; g++)
      if (S[g].model >= 0) { m = S[g].model; break; }
    pthread_mutex_unlock(&g_mu);
  }
  json_free(d);
  return m;
}

// 1 if the request went on the wait list (the manager then owns fd and body), 0 if it is answered here (a 503 when the list is full)
static int enqueue(int fd, int m, int kind, const jbuf *body) {
  sjob *j = malloc(sizeof *j);
  int queued = 0;
  if (!j) return 0;
  *j = (sjob){fd, m, kind, *body, NULL};
  pthread_mutex_lock(&g_mu);
  if ((queued = g_nwait < WAIT_MAX)) {
    if (g_tail) g_tail->next = j;
    else g_head = j;
    g_tail = j;
    g_nwait++;
  }
  pthread_mutex_unlock(&g_mu);
  if (queued) wake();
  else {
    free(j);
    http_error(fd, 503, "server_error", "server_busy", "%d requests are already waiting for a model; retry later", WAIT_MAX);
  }
  return queued;
}

// POST /v1/models/<name or alias>/load or /unload; 1 if it went on the wait list
static int model_op(int fd, const http_req *q) {
  const char *rest = q->path + strlen("/v1/models/"), *slash = strrchr(rest, '/');
  const int kind = !slash ? -1 : !strcmp(slash, "/load") ? J_LOAD : !strcmp(slash, "/unload") ? J_UNLOAD : -1;
  if (kind < 0) return http_error(fd, 404, "invalid_request_error", "not_found", "no such endpoint: %s (use POST /v1/models/<model>/load or /unload)", q->path), 0;
  if (strcmp(q->method, "POST")) return http_error(fd, 405, "invalid_request_error", NULL, "use POST"), 0;
  char name[sizeof q->path];
  snprintf(name, sizeof name, "%.*s", (int)(slash - rest), rest);
  const int m = cfg_find(C, name);
  if (m < 0) return http_error(fd, 404, "invalid_request_error", "model_not_found", "The model '%s' does not exist", name), 0;
  return enqueue(fd, m, kind, &(jbuf){0});
}

// every endpoint but /health needs the key: before anything else is looked at, so that there is no endpoint enumeration without it
static int refuse(int fd, const http_req *q) {
  if (!C->api_key || !strcmp(q->path, "/health") || authorized(q->auth)) return 0;
  http_error(fd, 401, "invalid_request_error", "invalid_api_key", "%s", *q->auth ? "Incorrect API key provided." : "Missing 'Authorization: Bearer <key>' header.");
  return 1;
}

// 1 if the request went on the wait list (the manager then owns fd and body), 0 if it is answered here
static int handle_conn(int fd) {
  http_req q;
  if (http_read(fd, &q, refuse)) return 0;
  int queued = 0;
  if (!strcmp(q.path, "/health") || !strcmp(q.path, "/v1/models")) {
    if (strcmp(q.method, "GET")) http_error(fd, 405, "invalid_request_error", NULL, "use GET");
    else if (!strcmp(q.path, "/health")) http_reply(fd, 200, "application/json", "{\"status\": \"ok\"}", 16);
    else models_reply(fd);
  } else if (!strncmp(q.path, "/v1/models/", 11)) {
    queued = model_op(fd, &q);
  } else if (strcmp(q.path, "/v1/chat/completions")) {
    http_error(fd, 404, "invalid_request_error", "not_found",
               "no such endpoint: %s (this server has /v1/chat/completions, /v1/models, /v1/models/<model>/load, /v1/models/<model>/unload, /health)", q.path);
  } else if (strcmp(q.method, "POST")) {
    http_error(fd, 405, "invalid_request_error", NULL, "use POST");
  } else {
    const int m = route(fd, &q.body);
    if (m >= 0) queued = enqueue(fd, m, J_CHAT, &q.body);
  }
  if (!queued) jb_free(&q.body);
  return queued;
}

static void *conn_thread(void *arg) {
  const int fd = (int)(intptr_t)arg;
  if (!handle_conn(fd)) close(fd);
  pthread_mutex_lock(&g_mu);
  g_conns--;
  pthread_mutex_unlock(&g_mu);
  return NULL;
}

static void *accept_thread(void *arg) {
  const int ls = (int)(intptr_t)arg;
  for (;;) {
    int fd = accept4(ls, NULL, NULL, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EBADF || errno == EINVAL) return NULL;   // the listening socket was shut down
      if (errno != EINTR && errno != ECONNABORTED) usleep(100000);   // EMFILE and the like persist: do not spin on them
      continue;
    }
    pthread_mutex_lock(&g_mu);
    const int full = g_conns >= CONN_MAX;
    if (!full) g_conns++;
    pthread_mutex_unlock(&g_mu);
    pthread_t th;
    if (!full && !pthread_create(&th, NULL, conn_thread, (void *)(intptr_t)fd)) {
      pthread_detach(th);
      continue;
    }
    if (!full) {
      pthread_mutex_lock(&g_mu);
      g_conns--;
      pthread_mutex_unlock(&g_mu);
    }
    close(fd);
  }
}

// ---------------------------------------------------------------------------------------------------- the worker
static void set_worker(slot *s, int m, int ready, int max_ctx) {
  pthread_mutex_lock(&g_mu);
  s->model = m;
  s->ready = ready;
  s->max_ctx = max_ctx;
  pthread_mutex_unlock(&g_mu);
}

// The environment of a worker on GPU number `gpu`: its own, with ROCR_VISIBLE_DEVICES naming that one GPU. When the server itself runs with a
// ROCR_VISIBLE_DEVICES list, `gpu` indexes it (so a restricted server keeps to its GPUs). Built before the fork: the child may not allocate. NULL if that
// list has no such entry.
static char **worker_env(int gpu, char **var) {
  const char *have = getenv("ROCR_VISIBLE_DEVICES"), *item = NULL;
  size_t len = 0;
  if (have && *have) {
    item = have;
    for (int i = 0; i < gpu && item; i++) item = (item = strchr(item, ',')) ? item + 1 : NULL;
    if (!item) return NULL;
    len = strcspn(item, ",");
  }
  if (item ? asprintf(var, "ROCR_VISIBLE_DEVICES=%.*s", (int)len, item) < 0 : asprintf(var, "ROCR_VISIBLE_DEVICES=%d", gpu) < 0) return NULL;
  int n = 0;
  while (environ[n]) n++;
  char **env = malloc((size_t)(n + 2) * sizeof *env);
  if (!env) return NULL;
  int k = 0;
  for (int i = 0; i < n; i++)
    if (strncmp(environ[i], "ROCR_VISIBLE_DEVICES=", 21)) env[k++] = environ[i];
  env[k++] = *var;
  env[k] = NULL;
  return env;
}

// Starts the worker of model m on its GPU's slot: the model's engine from its memfd, with the model's settings as options and the control socket as fd 3. The
// child is killed with the supervisor (PR_SET_PDEATHSIG; the main thread forks it and lives as long as the process).
static int spawn(int m) {
  const cfg_model *md = &C->m[m];
  slot *s = slot_of(m);
  char err[256], sessions[16], *var = NULL;
  const int efd = engine_fd(md->engine, err, sizeof err);
  if (efd < 0) { fprintf(stderr, "redline: %s\n", err); return -1; }
  char **env = worker_env(md->gpu, &var);
  if (!env) { fprintf(stderr, "redline: %s: GPU %d is not in this server's ROCR_VISIBLE_DEVICES\n", md->name, md->gpu); free(var); return -1; }
  snprintf(sessions, sizeof sessions, "%d", md->max_sessions ? md->max_sessions : C->max_sessions);
  char *argv[8 + 2 * O_N + 1], flags[O_N][32];
  int a = 0;
  argv[a++] = "redline";
  argv[a++] = "worker";
  argv[a++] = "--model";
  argv[a++] = md->path;
  argv[a++] = "--name";
  argv[a++] = md->name;
  argv[a++] = "--sessions";
  argv[a++] = sessions;
  for (int o = 0; o < O_N; o++)
    if (md->opt[o]) {
      snprintf(flags[o], sizeof flags[o], "--%s", cfg_flag[o]);
      argv[a++] = flags[o];
      argv[a++] = md->opt[o];
    }
  argv[a] = NULL;
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv)) { fprintf(stderr, "redline: socketpair: %s\n", strerror(errno)); free(env); free(var); return -1; }
  const pid_t parent = getpid(), pid = fork();
  if (pid == 0) {   // async-signal-safe calls only until the exec
    if (sv[1] == 3) fcntl(3, F_SETFD, 0);
    else dup2(sv[1], 3);
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() != parent) _exit(1);
    sigset_t none;
    sigemptyset(&none);
    sigprocmask(SIG_SETMASK, &none, NULL);
    signal(SIGPIPE, SIG_DFL);
    fexecve(efd, argv, env);
    _exit(127);
  }
  free(env);
  free(var);
  close(sv[1]);
  if (pid < 0) { close(sv[0]); fprintf(stderr, "redline: fork: %s\n", strerror(errno)); return -1; }
  s->pid = pid;
  s->ctl = sv[0];
  s->held = s->nbuf = 0;
  s->t0 = now_ms();
  set_worker(s, m, 0, 0);
  fprintf(stderr, "redline: loading %s on GPU %d (%s, %s engine)\n", md->name, md->gpu, md->path, redline_engines[md->engine].code);
  return 0;
}

// the worker has exited: reaped, and its socket closed
static void reaped(slot *s, int status) {
  if (WIFSIGNALED(status) && WTERMSIG(status) != SIGTERM) fprintf(stderr, "redline: the %s worker died of signal %d\n", C->m[s->model].name, WTERMSIG(status));
  else if (WIFEXITED(status) && WEXITSTATUS(status)) fprintf(stderr, "redline: the %s worker exited with status %d\n", C->m[s->model].name, WEXITSTATUS(status));
  close(s->ctl);
  s->ctl = -1;
  s->pid = 0;
  s->held = 0;
  set_worker(s, -1, 0, 0);
}

// SIGTERM, then a wait for the exit (its VRAM is free only then), SIGKILL after STOP_SECONDS
static void stop_worker(slot *s, const char *why) {
  fprintf(stderr, "redline: unloading %s (%s)\n", C->m[s->model].name, why);
  kill(s->pid, SIGTERM);
  int status = 0;
  const double t_end = now_ms() + STOP_SECONDS * 1e3;
  while (waitpid(s->pid, &status, WNOHANG) == 0) {
    if (now_ms() > t_end) {
      fprintf(stderr, "redline: the %s worker did not stop in %d s: killed\n", C->m[s->model].name, STOP_SECONDS);
      kill(s->pid, SIGKILL);
      waitpid(s->pid, &status, 0);
      break;
    }
    usleep(20000);
  }
  reaped(s, status);
}

// Hands request j to the worker of its GPU: its body length with the client socket attached, then the body (the protocol in engine/serve.c). -1 when the worker is gone.
static int hand_over(slot *s, const sjob *j) {
  uint64_t len = j->body.n;
  char cbuf[CMSG_SPACE(sizeof(int))];
  memset(cbuf, 0, sizeof cbuf);
  struct iovec io = {&len, sizeof len};
  struct msghdr msg = {.msg_iov = &io, .msg_iovlen = 1, .msg_control = cbuf, .msg_controllen = sizeof cbuf};
  struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
  cm->cmsg_level = SOL_SOCKET;
  cm->cmsg_type = SCM_RIGHTS;
  cm->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(cm), &j->fd, sizeof(int));
  if (sendmsg(s->ctl, &msg, MSG_NOSIGNAL) != (ssize_t)sizeof len) return -1;
  return len ? http_send(s->ctl, j->body.p, len) : 0;
}

// What the worker said: "R" + its context once loaded, "D" per finished request. 0 at the end of its output (it exited).
static int read_worker(slot *s) {
  unsigned char b[256];
  const ssize_t k = recv(s->ctl, b, sizeof b, MSG_DONTWAIT);
  if (k == 0 || (k < 0 && errno != EAGAIN && errno != EINTR)) return 0;
  for (ssize_t i = 0; i < k; i++) {
    s->buf[s->nbuf++] = b[i];
    if (s->buf[0] == 'D') {
      s->held--;
      if (!s->held) s->idle_since = now_ms();
      s->nbuf = 0;
    } else if (s->buf[0] == 'R' && s->nbuf == 5) {
      int32_t max_ctx;
      memcpy(&max_ctx, s->buf + 1, 4);
      set_worker(s, s->model, 1, max_ctx);
      s->idle_since = now_ms();
      s->nbuf = 0;
      fprintf(stderr, "redline: %s loaded in %.1f s (context %d)\n", C->m[s->model].name, (now_ms() - s->t0) / 1e3, max_ctx);
    } else if (s->buf[0] != 'R') {
      fprintf(stderr, "redline: the %s worker sent an unknown message\n", C->m[s->model].name);
      return 0;
    }
  }
  return 1;
}

// ---------------------------------------------------------------------------------------------------- the manager
static sjob *pop(void) {   // under g_mu
  sjob *j = g_head;
  if (j && !(g_head = j->next)) g_tail = NULL;
  if (j) g_nwait--;
  return j;
}

// answers a load or unload with the model's entry of /v1/models
static void model_reply(const sjob *j) {
  jbuf b = {0};
  pthread_mutex_lock(&g_mu);
  model_json(&b, j->m);
  pthread_mutex_unlock(&g_mu);
  http_reply(j->fd, 200, "application/json", b.p, b.n);
  jb_free(&b);
}

static void drop(sjob *j) {
  close(j->fd);
  jb_free(&j->body);
  free(j);
}

// A model that cannot be started, or whose worker exited before it was ready: the requests waiting for it get the error rather than a loop of retries
static void fail_waiting(int m, const char *what) {
  pthread_mutex_lock(&g_mu);
  for (sjob **p = &g_head; *p;) {
    sjob *k = *p;
    if (k->m != m || k->kind == J_UNLOAD) { p = &k->next; continue; }   // an unload of a model that did not load is done: dispatch answers it
    *p = k->next;
    g_nwait--;
    http_error(k->fd, 500, "server_error", NULL, "the model '%s' %s (see the server log)", C->m[m].name, what);
    drop(k);
  }
  g_tail = NULL;
  for (sjob *k = g_head; k; k = k->next) g_tail = k;
  pthread_mutex_unlock(&g_mu);
}

// takes *p off the wait list; under g_mu
static sjob *unlink_job(sjob **p) {
  sjob *k = *p;
  *p = k->next;
  g_nwait--;
  g_tail = NULL;
  for (sjob *q = g_head; q; q = q->next) g_tail = q;
  return k;
}

// What dispatch does next with the oldest request it can act on
enum { A_NONE, A_SERVE, A_STOP, A_SPAWN };

// The waiting requests in order, each GPU's apart: those for the loaded model of their GPU go to it while it holds fewer than HTTP_QUEUE_MAX; the oldest for
// another model makes the manager unload the GPU's worker once it holds none, and load that model; the GPU's later requests wait behind it, while the other
// GPUs go on. A request whose client has gone is dropped before it can cause a switch.
static void dispatch(void) {
  for (;;) {
    int blocked[CFG_GPUS] = {0}, act = A_NONE;
    sjob *j = NULL;
    pthread_mutex_lock(&g_mu);
    for (sjob **p = &g_head; *p && act == A_NONE;) {
      sjob *k = *p;
      slot *s = slot_of(k->m);
      const int g = C->m[k->m].gpu;
      if (http_peer_gone(k->fd)) {
        drop(unlink_job(p));
        continue;
      }
      if (blocked[g]) {
        p = &k->next;
      } else if (k->kind == J_UNLOAD && s->model != k->m) {   // not loaded: nothing to do but answer
        j = unlink_job(p);
        act = A_SERVE;
      } else if (s->model == k->m) {
        if (!s->ready || (k->kind == J_UNLOAD && s->held) || (k->kind == J_CHAT && s->held >= HTTP_QUEUE_MAX)) {
          blocked[g] = 1;
          p = &k->next;
        } else {
          j = unlink_job(p);
          act = A_SERVE;
        }
      } else if (s->model >= 0) {
        blocked[g] = 1;
        if (!s->held && s->ready) j = k, act = A_STOP;
        else p = &k->next;
      } else {
        j = k;
        act = A_SPAWN;
      }
    }
    pthread_mutex_unlock(&g_mu);
    if (act == A_NONE) return;
    slot *s = slot_of(j->m);
    if (act == A_STOP) {
      char why[192];
      snprintf(why, sizeof why, "switching to %s", C->m[j->m].name);
      stop_worker(s, why);
    } else if (act == A_SPAWN) {
      if (spawn(j->m)) fail_waiting(j->m, "cannot be started");
    } else if (s->model != j->m) {
      model_reply(j);   // an unload of a model that is not loaded
      drop(j);
    } else if (j->kind == J_LOAD) {
      s->idle_since = now_ms();   // a load counts as use: the keep-alive runs from here
      model_reply(j);
      drop(j);
    } else if (j->kind == J_UNLOAD) {
      stop_worker(s, "requested");
      model_reply(j);
      drop(j);
    } else {
      if (hand_over(s, j)) http_error(j->fd, 503, "server_error", NULL, "the %s worker has stopped; retry", C->m[j->m].name);
      else s->held++;
      drop(j);   // the worker has its own copy of the socket
    }
  }
}

int super_run(const cfg *c) {
  C = c;
  for (int g = 0; g < CFG_GPUS; g++) S[g] = (slot){.model = -1, .ctl = -1};
  g_ev = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = on_signal;
  sigaction(SIGINT, &sa, NULL);
  sigaction(SIGTERM, &sa, NULL);
  signal(SIGPIPE, SIG_IGN);
  const int ls = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  int one = 1;
  setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  struct sockaddr_in addr = {.sin_family = AF_INET, .sin_port = htons((uint16_t)c->port)};
  inet_pton(AF_INET, c->host, &addr.sin_addr);
  if (g_ev < 0 || ls < 0 || bind(ls, (struct sockaddr *)&addr, sizeof addr) || listen(ls, 64)) {
    fprintf(stderr, "redline serve: cannot listen on %s:%d: %s\n", c->host, c->port, strerror(errno));
    return 1;
  }
  jbuf names = {0};
  for (int i = 0; i < c->n; i++) jb_printf(&names, "%s%s", i ? ", " : "", c->m[i].name);
  char ka[32] = "never";
  if (c->keep_alive_ms >= 0) snprintf(ka, sizeof ka, "%ld s", c->keep_alive_ms / 1000);
  fprintf(stderr, "redline serve: http://%s:%d/v1/chat/completions (models: %s; max concurrent %d; an idle model unloads after %s)\n", c->host, c->port, names.p,
          c->max_sessions, ka);
  jb_free(&names);
  if (c->api_key) fprintf(stderr, "redline serve: authentication on: every endpoint but /health needs \"Authorization: Bearer <key>\"\n");
  else if (strncmp(c->host, "127.", 4))
    fprintf(stderr, "redline serve: warning: %s is not a loopback address and there is no authentication (set server.api_key in redline.yml): anyone who can reach it can use the GPU\n", c->host);
  // the signals are for this thread alone (its poll sees them through g_ev); the threads started below inherit the block
  sigset_t all, old;
  sigfillset(&all);
  pthread_sigmask(SIG_BLOCK, &all, &old);
  pthread_t acceptor;
  const int started = !pthread_create(&acceptor, NULL, accept_thread, (void *)(intptr_t)ls);
  pthread_sigmask(SIG_SETMASK, &old, NULL);
  if (!started) {
    fprintf(stderr, "redline serve: cannot start the accept thread\n");
    return 1;
  }
  while (!g_stop) {
    int timeout = -1, waiting[CFG_GPUS] = {0};
    pthread_mutex_lock(&g_mu);
    for (const sjob *k = g_head; k; k = k->next) waiting[c->m[k->m].gpu] = 1;
    pthread_mutex_unlock(&g_mu);
    int stopped = 0;
    for (int g = 0; g < CFG_GPUS && !stopped; g++) {   // an idle worker unloads when its keep-alive has run out
      slot *s = &S[g];
      if (!s->ready || s->held || waiting[g]) continue;
      const long keep = c->m[s->model].keep_alive_ms == CFG_UNSET ? c->keep_alive_ms : c->m[s->model].keep_alive_ms;
      if (keep < 0) continue;
      const double left = s->idle_since + (double)keep - now_ms();
      if (left <= 0) {
        stop_worker(s, "idle");
        stopped = 1;
      } else if (timeout < 0 || left + 1 < timeout) {
        timeout = left < INT_MAX - 1 ? (int)left + 1 : INT_MAX;   // weeks do not fit poll's int: wake and look again
      }
    }
    if (stopped) continue;
    struct pollfd pf[1 + CFG_GPUS] = {{g_ev, POLLIN, 0}};
    for (int g = 0; g < CFG_GPUS; g++) pf[1 + g] = (struct pollfd){S[g].ctl, POLLIN, 0};   // a negative fd is ignored
    if (poll(pf, 1 + CFG_GPUS, timeout) < 0 && errno != EINTR) break;
    uint64_t ev;
    (void)!read(g_ev, &ev, sizeof ev);
    for (int g = 0; g < CFG_GPUS; g++) {
      slot *s = &S[g];
      if (s->ctl < 0 || !(pf[1 + g].revents & (POLLIN | POLLHUP | POLLERR)) || read_worker(s)) continue;
      const int m = s->model, was_ready = s->ready;
      int status = 0;
      kill(s->pid, SIGTERM);   // a worker that sent garbage is stopped; one at the end of its output is exiting anyway
      waitpid(s->pid, &status, 0);
      reaped(s, status);
      if (!was_ready) fail_waiting(m, "failed to load");
    }
    if (!g_stop) dispatch();
  }
  shutdown(ls, SHUT_RDWR);
  pthread_join(acceptor, NULL);
  close(ls);
  for (int g = 0; g < CFG_GPUS; g++)   // every worker is told first, so they exit together
    if (S[g].pid) kill(S[g].pid, SIGTERM);
  for (int g = 0; g < CFG_GPUS; g++)
    if (S[g].pid) stop_worker(&S[g], "the server is stopping");
  pthread_mutex_lock(&g_mu);
  for (sjob *j; (j = pop());) drop(j);
  pthread_mutex_unlock(&g_mu);
  return 0;
}
