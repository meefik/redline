// A tiny HTTP/1.1 client for the tests of `redline serve` (include test.h and json.h first; link engine/json.c). The server answers one request per
// connection and closes it: a reply is Content-Length bytes, a stream (text/event-stream) runs to the close. Over a plain socket, so a test can also send what no
// HTTP library sends: a chunked body, a malformed chunk size, Expect: 100-continue, a request that is never finished.
#ifndef HTTP_CLIENT_H
#define HTTP_CLIENT_H
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "json.h"

typedef struct {
  int status;     // 0: no reply (the connection closed first)
  char *head;     // the status line and the headers, without the blank line
  char *body;     // NUL-terminated
  size_t n;       // the body's length
} hc_resp;

static inline double hc_now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// A connection to 127.0.0.1:port, or -1
static inline int hc_connect(int port) {
  const int fd = socket(AF_INET, SOCK_STREAM, 0);
  struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
  if (fd < 0 || connect(fd, (struct sockaddr *)&a, sizeof a)) { if (fd >= 0) close(fd); return -1; }
  return fd;
}
static inline int hc_send(int fd, const void *p, size_t n) {
  for (size_t k = 0; k < n;) {
    const ssize_t w = send(fd, (const char *)p + k, n - k, MSG_NOSIGNAL);
    if (w <= 0) return -1;
    k += (size_t)w;
  }
  return 0;
}
static inline int hc_sendf(int fd, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static inline int hc_sendf(int fd, const char *fmt, ...) {
  char b[4096];
  __builtin_va_list ap;
  __builtin_va_start(ap, fmt);
  const int n = vsnprintf(b, sizeof b, fmt, ap);
  __builtin_va_end(ap);
  return hc_send(fd, b, (size_t)n);
}

// Reads what arrives into *buf (NUL-terminated, grown) until the peer closes, or `timeout_s` passes with nothing arriving, or the buffer holds `want` occurrences
// of `needle` (when needle is not NULL). Returns the length read, -1 on a timeout with the peer still open.
static inline long hc_read(int fd, char **buf, size_t *n, int timeout_s, const char *needle, int want) {
  size_t cap = *n + 65536;
  *buf = realloc(*buf, cap);
  (*buf)[*n] = 0;   // the needle is searched for before anything has been read
  for (;;) {
    if (needle) {
      int c = 0;
      for (const char *p = *buf; (p = strstr(p, needle)) && c < want; p += strlen(needle)) c++;
      if (c >= want) break;
    }
    struct pollfd pf = {fd, POLLIN, 0};
    if (poll(&pf, 1, timeout_s * 1000) <= 0) { (*buf)[*n] = 0; return -1; }
    if (cap - *n < 65536) { cap *= 2; *buf = realloc(*buf, cap); }
    const ssize_t k = recv(fd, *buf + *n, cap - *n - 1, 0);
    if (k <= 0) break;
    *n += (size_t)k;
    (*buf)[*n] = 0;
  }
  (*buf)[*n] = 0;
  return (long)*n;
}

// The reply on fd: everything to the close, split into status, headers and body. Returns the status (0 when nothing parseable came); r is filled either way.
static inline int hc_reply(int fd, int timeout_s, hc_resp *r) {
  char *raw = NULL;
  size_t n = 0;
  memset(r, 0, sizeof *r);
  hc_read(fd, &raw, &n, timeout_s, NULL, 0);
  const char *end = strstr(raw, "\r\n\r\n");
  if (n < 12 || strncmp(raw, "HTTP/1.", 7) || !end) {
    r->head = raw;
    r->body = strdup("");
    return 0;
  }
  r->status = atoi(raw + 9);
  r->head = strndup(raw, (size_t)(end - raw));
  r->n = n - (size_t)(end + 4 - raw);
  r->body = strndup(end + 4, r->n);
  free(raw);
  return r->status;
}
static inline void hc_free(hc_resp *r) { free(r->head); free(r->body); memset(r, 0, sizeof *r); }

// The value of header `name` (any case) in a reply, copied into out; 0 when absent
static inline int hc_header(const hc_resp *r, const char *name, char *out, size_t outn) {
  const size_t l = strlen(name);
  for (const char *p = strstr(r->head, "\r\n"); p; p = strstr(p + 2, "\r\n")) {
    if (!strncasecmp(p + 2, name, l) && p[2 + l] == ':') {
      const char *v = p + 3 + l;
      while (*v == ' ') v++;
      snprintf(out, outn, "%.*s", (int)strcspn(v, "\r\n"), v);
      return 1;
    }
  }
  return 0;
}

// One request on a new connection (`extra`: header lines, each ending in \r\n, or NULL), and its reply. A body (`method` POST) gets its Content-Length.
static inline int hc_request(int port, const char *method, const char *path, const char *extra, const char *body, size_t n, hc_resp *r, int timeout_s) {
  const int fd = hc_connect(port);
  memset(r, 0, sizeof *r);
  if (fd < 0) return 0;
  char head[4096];
  const int k = snprintf(head, sizeof head, "%s %s HTTP/1.1\r\nHost: x\r\n%s", method, path, extra ? extra : "");
  const int k2 = body ? snprintf(head + k, sizeof head - (size_t)k, "Content-Length: %zu\r\n\r\n", n) : snprintf(head + k, sizeof head - (size_t)k, "\r\n");
  hc_send(fd, head, (size_t)(k + k2));
  if (body) hc_send(fd, body, n);
  const int st = hc_reply(fd, timeout_s, r);
  close(fd);
  return st;
}

// The reply body as JSON (NULL when it is not)
static inline jv *hc_json(const hc_resp *r) {
  char err[128];
  return json_parse(r->body, r->n, err, sizeof err);
}

// The events of a text/event-stream body: each "data: <json>" in order into evs (parsed), the "data: [DONE]" setting *done. Returns the number of events, -1 when the
// stream is malformed (a block that does not start with "data: ", or is not JSON).
static inline int hc_events(const hc_resp *r, jv ***evs, int *done) {
  int n = 0;
  *evs = NULL;
  *done = 0;
  for (const char *p = r->body; *p;) {
    const char *e = strstr(p, "\n\n");
    if (!e) return -1;
    if (strncmp(p, "data: ", 6)) return -1;
    if (!strncmp(p + 6, "[DONE]", 6)) *done = 1;
    else {
      char err[128];
      jv *v = json_parse(p + 6, (size_t)(e - p - 6), err, sizeof err);
      if (!v) return -1;
      *evs = realloc(*evs, (size_t)(n + 1) * sizeof **evs);
      (*evs)[n++] = v;
    }
    p = e + 2;
  }
  return n;
}

// The members of the JSON path a.b.c / a.0.b (array indexes), or NULL
static inline const jv *hc_at(const jv *v, const char *path) {
  char key[64];
  while (v && *path) {
    const size_t l = strcspn(path, ".");
    snprintf(key, sizeof key, "%.*s", (int)l, path);
    if (v->t == J_ARR) { const size_t i = (size_t)atoi(key); v = i < v->n ? v->v[i] : NULL; }
    else v = jo_get(v, key);
    path += l + (path[l] == '.');
  }
  return v;
}
static inline const char *hc_str(const jv *v, const char *path) { const jv *x = hc_at(v, path); return x && x->t == J_STR ? x->s : ""; }
static inline long hc_int(const jv *v, const char *path) { const jv *x = hc_at(v, path); return x && x->t == J_NUM ? (long)x->num : -1; }

#endif
