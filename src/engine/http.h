// HTTP/1.1 for `redline serve`, shared by the supervisor (src/cli/super.c: reads every request, answers what needs no model) and the worker
// (src/engine/serve.c: answers the chat requests the supervisor hands it, on the client's own socket). One request per connection (`Connection: close`).
#ifndef HTTP_H
#define HTTP_H
#include <stddef.h>

#include "json.h"

#define HTTP_QUEUE_MAX 16   // chat requests a worker holds unanswered; the supervisor never hands it more, so a worker never turns one away

int http_send(int fd, const char *p, size_t n);
// the peer has closed (or reset) the connection: with `Connection: close` and the request fully read, nothing more is ever sent
int http_peer_gone(int fd);
int http_reply(int fd, int status, const char *ctype, const char *body, size_t n);
// an OpenAI-style error body {"error": {"message", "type", "param", "code"}}; code NULL is JSON null
int http_error(int fd, int status, const char *type, const char *code, const char *fmt, ...) __attribute__((format(printf, 5, 6)));
#define HTTP_BAD(fd, ...) http_error(fd, 400, "invalid_request_error", NULL, __VA_ARGS__)

typedef struct {
  char method[16], path[512];   // the path without its query
  char auth[320];               // the Authorization header's value, "" when absent
  jbuf body;
} http_req;

// Reads one request (the headers within 10 s, the whole request within 60 s; Content-Length or a chunked body, at most 64 MiB; Expect: 100-continue).
// Returns 0, or -1 after answering a malformed or late request (or dropping a silent one); the caller closes fd either way when it keeps no request.
// `gate` (NULL: none) sees the request once its headers are in (method, path, auth; no body yet): nonzero refuses it, after answering it itself.
typedef int (*http_gate)(int fd, const http_req *r);
int http_read(int fd, http_req *r, http_gate gate);

#endif
