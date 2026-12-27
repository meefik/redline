// The model worker behind `redline serve` (the engine's `worker` command, started by the supervisor in src/cli/super.c): answers the chat requests
// (POST /v1/chat/completions, streaming and tools) the supervisor hands it over a control socket, each with its client's own socket. Behaviour and limits: README.md.
#ifndef SERVE_H
#define SERVE_H
#include "chat.h"
#include "red.h"
#include "run.h"
#include "tok.h"

// What a request that does not set a field gets: the checkpoint's generation_config and the model's MODEL_CHAT_OPTS (serve_opts_init), each overridable
// by the model's `request_defaults` in redline.yml (the worker's options).
typedef struct {
  double temp, top_p;
  int top_k;          // 0: off
  long max_tokens;    // -1: up to the context
  chat_opts co;
  const char *name;   // the model a reply names when the request names none: its folder's name
  int draft;          // 0: never a drafted decode (redline.yml's draft: false)
  long image_max_pixels;   // a request's image above it is scaled down to it (redline.yml's images.max_pixels)
} serve_opts;
void serve_opts_init(serve_opts *o);

// The control socket `ctl` (a stream socket to the supervisor; the protocol is in serve.c) carries the requests in and, once the model is loaded, "R" + the
// context (int32) out, then a "D" for each request when its client socket is closed. Serves until SIGTERM / SIGINT or the supervisor closing ctl. Returns 0
// after a clean stop, 1 after a device error (the run state is unknown: the supervisor loads the model anew for the next request).
int serve_run(const red *r, const tok *t, run *rn, int ctl, const serve_opts *o);

#endif
