// C test of the HTTP layer of `redline serve` (engine/http.c) on a socket pair, without a GPU or a model: http_read's framing (Content-Length, chunked bodies with extensions and
// trailers, Expect: 100-continue, no body for other methods), its limits (headers, body size, chunk sizes that overflow or are not bare hex) and what it answers when the request is
// malformed or cut short, and the headers of http_reply / http_error. The serve tests run one chunked request and one 100-continue through the whole server; the cases here
// are the ones that need no model.
#include "test.h"
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include "http.h"

// Writes `req` (n bytes) to one end of a socket pair, closes that end's writing side when `shut` (the request is cut short there), and reads it on the other with http_read.
// Returns http_read's result; what the server wrote back is in `reply`.
static int run(const char *req, size_t n, int shut, http_req *q, char *reply, size_t cap) {
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); exit(TEST_FAIL); }
  if (send(sv[0], req, n, MSG_NOSIGNAL) != (ssize_t)n) { perror("send"); exit(TEST_FAIL); }
  if (shut) shutdown(sv[0], SHUT_WR);
  const int rc = http_read(sv[1], q, NULL);
  ssize_t k = recv(sv[0], reply, cap - 1, MSG_DONTWAIT);
  reply[k > 0 ? k : 0] = 0;
  close(sv[0]);
  close(sv[1]);
  return rc;
}
#define RUN(req, shut, q, reply) run(req, strlen(req), shut, q, reply, sizeof reply)

static int status(const char *reply) { int s = 0; sscanf(reply, "HTTP/1.1 %d", &s); return s; }

static int no_key(int fd, const http_req *q) {
  if (*q->auth) return 0;
  http_error(fd, 401, "invalid_request_error", "invalid_api_key", "no key");
  return 1;
}

// the gate sees the headers alone: a request it refuses is answered while its body has not come, and none of it is kept
static void refused_by_the_gate(void) {
  static const char req[] = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1000000\r\n\r\n{";
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); exit(TEST_FAIL); }
  if (send(sv[0], req, sizeof req - 1, MSG_NOSIGNAL) != (ssize_t)(sizeof req - 1)) { perror("send"); exit(TEST_FAIL); }
  shutdown(sv[0], SHUT_WR);
  http_req q;
  const int rc = http_read(sv[1], &q, no_key);
  char reply[2048];
  const ssize_t k = recv(sv[0], reply, sizeof reply - 1, MSG_DONTWAIT);
  reply[k > 0 ? k : 0] = 0;
  CHECK(rc == -1 && status(reply) == 401 && !q.body.p, "refused before the body: %d %s", rc, reply);
  close(sv[0]);
  close(sv[1]);
}

static void accepted(void) {
  http_req q;
  char reply[2048];
  CHECK(RUN("GET /v1/models?x=1&y=2 HTTP/1.1\r\nHost: x\r\nAuthorization: \t Bearer abc\r\n\r\n", 0, &q, reply) == 0 && !strcmp(q.method, "GET") && !strcmp(q.path, "/v1/models")
        && !strcmp(q.auth, "Bearer abc") && q.body.n == 0 && !*reply, "a GET: method, path without its query, the key without its blanks, no body, no answer: %s %s \"%s\"", q.method, q.path, q.auth);
  jb_free(&q.body);

  // a GET with a Content-Length gets no body read: its bytes stay unread
  CHECK(RUN("GET /health HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello", 0, &q, reply) == 0 && q.body.n == 0, "no body is read for a GET");
  jb_free(&q.body);

  CHECK(RUN("POST /v1/chat/completions HTTP/1.1\r\ncontent-LENGTH: 11\r\n\r\n{\"a\": [1]}\n", 0, &q, reply) == 0 && q.body.n == 11 && !memcmp(q.body.p, "{\"a\": [1]}\n", 11),
        "a POST with a Content-Length (header names in any case): %zu bytes", q.body.n);
  jb_free(&q.body);

  CHECK(RUN("POST /x HTTP/1.1\r\nHost: x\r\n\r\n", 0, &q, reply) == 0 && q.body.n == 0, "a POST with neither a length nor chunks has no body");
  jb_free(&q.body);

  CHECK(RUN("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nhello\r\nA\r\n, world!!!\r\n0\r\nX-Trailer: 1\r\n\r\n", 0, &q, reply) == 0 && q.body.n == 15
        && !memcmp(q.body.p, "hello, world!!!", 15), "a chunked body with an extension and a trailer: %zu bytes", q.body.n);
  jb_free(&q.body);

  CHECK(RUN("POST /x HTTP/1.1\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\nok", 0, &q, reply) == 0 && !strncmp(reply, "HTTP/1.1 100 Continue\r\n\r\n", 25) && q.body.n == 2,
        "Expect: 100-continue is answered before the body is read: \"%.30s\"", reply);
  jb_free(&q.body);
}

// Every one of these is answered with `want` (0: dropped without an answer) and returns -1.
static void rejected(void) {
  http_req q;
  char reply[2048];
  static const struct { const char *req; int want; const char *what; } bad[] = {
    {"\r\n\r\n", 400, "an empty request line"},
    {"GET\r\n\r\n", 400, "a request line without a path"},
    {"POST /x HTTP/1.1\r\nContent-Length: 70000000\r\n\r\n", 413, "a Content-Length over 64 MiB"},
    {"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\nx\r\n", 413, "a chunk size of 2^64 - 1"},
    {"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\nffffffffffffffff\r\nx\r\n", 413, "a chunk size of 2^64 - 1 after a chunk (it wrapped the size check)"},
    {"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n-1\r\nx\r\n", 400, "a negative chunk size"},
    {"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n", 400, "a chunk size with a leading blank"},
    {"POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", 400, "a chunk size that is not hex"},
  };
  for (size_t i = 0; i < sizeof bad / sizeof *bad; i++) {
    const int rc = RUN(bad[i].req, 0, &q, reply);
    CHECK(rc == -1 && status(reply) == bad[i].want, "%s: %d, answered %d (want %d)", bad[i].what, rc, status(reply), bad[i].want);
  }

  // headers that never end: more than 64 KiB without the blank line
  static char big[70000];
  memset(big, 'a', sizeof big);
  memcpy(big, "GET /", 5);
  int rc = run(big, sizeof big, 0, &q, reply, sizeof reply);
  CHECK(rc == -1 && status(reply) == 400 && strstr(reply, "headers too large"), "headers past 64 KiB: %d, %d", rc, status(reply));

  // a chunk size line without an end is refused once it is past its limit, not buffered until the client stops
  static char line[9000];
  int hlen = snprintf(line, sizeof line, "POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5;");
  memset(line + hlen, 'a', sizeof line - (size_t)hlen);
  rc = run(line, sizeof line, 0, &q, reply, sizeof reply);
  CHECK(rc == -1 && status(reply) == 400 && strstr(reply, "too long"), "an endless chunk size line: %d, %d", rc, status(reply));

  // cut short: the peer closes in the middle of the headers (dropped, no answer), of a body (408) and of a chunked body (408)
  rc = RUN("GET /health HTTP/1.1\r\nHost:", 1, &q, reply);
  CHECK(rc == -1 && !*reply, "a request cut in the headers is dropped without an answer: %d \"%s\"", rc, reply);
  rc = RUN("", 1, &q, reply);
  CHECK(rc == -1 && !*reply, "a connection that sends nothing is dropped without an answer");
  rc = RUN("POST /x HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc", 1, &q, reply);
  CHECK(rc == -1 && status(reply) == 408, "a body cut short is a 408: %d", status(reply));
  rc = RUN("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhel", 1, &q, reply);
  CHECK(rc == -1 && status(reply) == 408, "a chunk cut short is a 408: %d", status(reply));
  rc = RUN("POST /x HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n", 1, &q, reply);
  CHECK(rc == -1 && status(reply) == 408, "a chunked body without its last chunk is a 408: %d", status(reply));
}

// what a reply says: its status line, Content-Length, and the headers of a 401 and a 503; the error body's shape; a peer that left
static void replies(void) {
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); exit(TEST_FAIL); }
  char buf[2048];
  CHECK(!http_peer_gone(sv[1]), "an open connection is not gone");
  CHECK(http_reply(sv[1], 200, "text/plain", "hi", 2) == 0, "a reply is sent");
  ssize_t k = recv(sv[0], buf, sizeof buf - 1, 0);
  buf[k > 0 ? k : 0] = 0;
  CHECK(!strncmp(buf, "HTTP/1.1 200 OK\r\n", 17) && strstr(buf, "Content-Type: text/plain\r\n") && strstr(buf, "Content-Length: 2\r\n") && strstr(buf, "Connection: close\r\n")
        && !strstr(buf, "WWW-Authenticate") && !strstr(buf, "Retry-After") && k >= 2 && !strcmp(buf + k - 2, "hi"), "a 200 reply: %s", buf);
  http_error(sv[1], 401, "invalid_request_error", "invalid_api_key", "bad \"key\"\n");
  k = recv(sv[0], buf, sizeof buf - 1, 0);
  buf[k > 0 ? k : 0] = 0;
  const char *body = strstr(buf, "\r\n\r\n");
  jv *v = body ? json_parse(body + 4, strlen(body + 4), NULL, 0) : NULL;
  const jv *e = v ? jo_get(v, "error") : NULL;
  CHECK(status(buf) == 401 && strstr(buf, "WWW-Authenticate: Bearer\r\n") && e && !strcmp(jo_get(e, "message")->s, "bad \"key\"\n") && !strcmp(jo_get(e, "code")->s, "invalid_api_key")
        && !strcmp(jo_get(e, "type")->s, "invalid_request_error") && jo_get(e, "param"), "a 401 error: %s", buf);
  json_free(v);
  http_error(sv[1], 503, "server_error", NULL, "busy");
  k = recv(sv[0], buf, sizeof buf - 1, 0);
  buf[k > 0 ? k : 0] = 0;
  body = strstr(buf, "\r\n\r\n");
  v = body ? json_parse(body + 4, strlen(body + 4), NULL, 0) : NULL;
  CHECK(status(buf) == 503 && strstr(buf, "Retry-After: 5\r\n") && v && jo_get(jo_get(v, "error"), "code")->t == J_NULL, "a 503 has Retry-After and a null code: %s", buf);
  json_free(v);
  close(sv[0]);
  CHECK(http_peer_gone(sv[1]), "a connection the peer closed is gone");
  close(sv[1]);

  // a client that reads nothing: the send ends at the socket's timeout (http_read sets one; shorter here)
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); exit(TEST_FAIL); }
  const struct timeval tv = {1, 0};
  setsockopt(sv[1], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  static char much[8 << 20];
  CHECK(http_send(sv[1], much, sizeof much) == -1, "a send that nobody takes ends at the timeout");
  close(sv[0]);
  close(sv[1]);
}

int main(void) {
  refused_by_the_gate();
  accepted();
  rejected();
  replies();
  return test_end();
}
