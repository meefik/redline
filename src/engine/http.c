#define _GNU_SOURCE
#include "http.h"

#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>

#define HEADER_MAX (64u << 10)
#define CHUNK_LINE_MAX 4096   // a chunk's size and extensions
#define BODY_MAX (64u << 20)
#define REQUEST_SECONDS 60   // a request (headers and body) that takes longer to arrive is dropped
#define HEADER_SECONDS 10    // the headers alone get less: a silent connection must not hold a thread for long
#define SEND_SECONDS 10      // a reply or a stream chunk a client does not take: the worker's one device thread sends them, so it cannot wait for long

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

// The socket's send timeout (http_read sets it) ends a send that makes no room: a short count, then EAGAIN.
// That timeout starts anew with every send, so the whole of one reply also has a deadline: a client trickling it at under 64 kB/s is dropped.
int http_send(int fd, const char *p, size_t n) {
  const double deadline = now_ms() + SEND_SECONDS * 1e3 + (double)n / 64;
  while (n) {
    ssize_t k = send(fd, p, n, MSG_NOSIGNAL);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0 || ((size_t)k < n && now_ms() > deadline)) return -1;
    p += k;
    n -= (size_t)k;
  }
  return 0;
}

int http_peer_gone(int fd) {
  char c;
  ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  return k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static const char *status_text(int s) {
  switch (s) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "Error";
  }
}

int http_reply(int fd, int status, const char *ctype, const char *body, size_t n) {
  char h[320];
  int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n", status, status_text(status), ctype, n,
                   status == 401 ? "WWW-Authenticate: Bearer\r\n" : status == 503 ? "Retry-After: 5\r\n" : "");
  if (http_send(fd, h, (size_t)k)) return -1;
  return http_send(fd, body, n);
}

int http_error(int fd, int status, const char *type, const char *code, const char *fmt, ...) {
  char msg[1024];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  jbuf b = {0};
  jb_puts(&b, "{\"error\": {\"message\": ");
  jb_str(&b, msg, strlen(msg));
  jb_printf(&b, ", \"type\": \"%s\", \"param\": null, \"code\": ", type);
  if (code) jb_printf(&b, "\"%s\"", code);
  else jb_puts(&b, "null");
  jb_puts(&b, "}}");
  int rc = http_reply(fd, status, "application/json", b.p, b.n);
  jb_free(&b);
  return rc;
}

typedef struct {
  int fd;
  char *b;
  size_t n, cap, pos;
  double deadline;
} rd;

static int rd_fill(rd *r) {
  if (now_ms() > r->deadline) return -1;
  if (r->n == r->cap) {
    const size_t cap = r->cap ? r->cap * 2 : 8192;
    char *b = realloc(r->b, cap);
    if (!b) return -1;
    r->b = b;
    r->cap = cap;
  }
  ssize_t k;
  do k = recv(r->fd, r->b + r->n, r->cap - r->n, 0);
  while (k < 0 && errno == EINTR);
  if (k <= 0) return -1;
  r->n += (size_t)k;
  return 0;
}

static int fail(rd *r, http_req *q, int status, const char *msg) {
  if (status) http_error(r->fd, status, "invalid_request_error", NULL, "%s", msg);
  free(r->b);
  jb_free(&q->body);
  return -1;
}

// A refused request's body is read and dropped: closing on unread bytes resets the connection, and the client would lose the answer.
static void drain(rd *r) {
  shutdown(r->fd, SHUT_WR);
  char sink[16384];
  while (now_ms() < r->deadline && recv(r->fd, sink, sizeof sink, 0) > 0) {
  }
}

int http_read(int fd, http_req *q, http_gate gate) {
  memset(q, 0, sizeof *q);
  struct timeval tv = {HEADER_SECONDS, 0};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  const struct timeval send_tv = {SEND_SECONDS, 0};   // stays with the socket when it is handed to a worker
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_tv, sizeof send_tv);
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  const double t_start = now_ms();
  rd r = {.fd = fd, .deadline = t_start + HEADER_SECONDS * 1e3};
  char *hend = NULL;
  while (!(r.n >= 4 && (hend = memmem(r.b, r.n, "\r\n\r\n", 4)))) {
    if (r.n > HEADER_MAX) return fail(&r, q, 400, "request headers too large");
    if (rd_fill(&r)) return fail(&r, q, 0, NULL);
  }
  r.deadline = t_start + REQUEST_SECONDS * 1e3;
  tv.tv_sec = REQUEST_SECONDS;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  const size_t hlen = (size_t)(hend - r.b) + 4;
  r.b[hlen - 2] = 0;   // the header block as a C string
  if (sscanf(r.b, "%15s %511s", q->method, q->path) != 2) return fail(&r, q, 400, "malformed request line");
  char *qs = strchr(q->path, '?');
  if (qs) *qs = 0;
  long clen = -1;
  int chunked = 0, expect = 0;
  for (char *l = strstr(r.b, "\r\n"); l;) {
    l += 2;
    char *e = strstr(l, "\r\n");
    if (!e) break;
    *e = 0;   // one header line as a C string
    if (!strncasecmp(l, "content-length:", 15)) clen = atol(l + 15);
    else if (!strncasecmp(l, "transfer-encoding:", 18)) chunked = strcasestr(l, "chunked") != NULL;
    else if (!strncasecmp(l, "authorization:", 14)) {
      const char *v = l + 14;
      while (*v == ' ' || *v == '\t') v++;
      snprintf(q->auth, sizeof q->auth, "%s", v);
    } else if (!strncasecmp(l, "expect:", 7)) expect = strcasestr(l, "100-continue") != NULL;
    *e = '\r';
    l = e;
  }
  if (gate && gate(fd, q)) {   // before the body: a client without the key must not make the server hold 64 MiB
    drain(&r);
    return fail(&r, q, 0, NULL);
  }
  if (strcmp(q->method, "POST")) {   // no body is read for any other method
    free(r.b);
    return 0;
  }
  if (clen < 0) clen = 0;   // neither a length nor chunks: no body (RFC 9112 6.3), as for `curl -X POST` with nothing to send
  if (clen > (long)BODY_MAX) return fail(&r, q, 413, "request body larger than 64 MiB");
  if (expect) http_send(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25);
  r.pos = hlen;
  if (!chunked) {
    while (r.n - r.pos < (size_t)clen)
      if (rd_fill(&r)) return fail(&r, q, 408, "the request body did not arrive");
    jb_put(&q->body, r.b + r.pos, (size_t)clen);
  } else {   // chunked request body: <hex size>[;ext]\r\n <data>\r\n ... 0\r\n [trailers] \r\n
    for (;;) {
      if (r.pos > (64u << 10)) {   // else many small chunks would keep every byte of their framing
        memmove(r.b, r.b + r.pos, r.n - r.pos);
        r.n -= r.pos;
        r.pos = 0;
      }
      char *eol;
      while (!(eol = memmem(r.b + r.pos, r.n - r.pos, "\r\n", 2))) {
        if (r.n - r.pos > CHUNK_LINE_MAX) return fail(&r, q, 400, "chunk size line too long");
        if (rd_fill(&r)) return fail(&r, q, 408, "the request body did not arrive");
      }
      if ((size_t)(eol - (r.b + r.pos)) > CHUNK_LINE_MAX) return fail(&r, q, 400, "chunk size line too long");
      const char *hex = r.b + r.pos;
      char *hend2;
      const size_t sz = strtoull(hex, &hend2, 16);
      const int bad = !isxdigit((unsigned char)*hex) || hend2 > eol;   // strtoull takes a sign and leading blanks; a chunk size is bare hex digits
      r.pos = (size_t)(eol - r.b) + 2;
      if (bad) return fail(&r, q, 400, "malformed chunk size");
      if (sz > BODY_MAX - q->body.n) return fail(&r, q, 413, "request body larger than 64 MiB");   // not body.n + sz: a size near 2^64 wraps
      while (r.n - r.pos < sz + 2)
        if (rd_fill(&r)) return fail(&r, q, 408, "the request body did not arrive");
      if (!sz) break;
      jb_put(&q->body, r.b + r.pos, sz);
      r.pos += sz + 2;
    }
  }
  free(r.b);
  return 0;
}
