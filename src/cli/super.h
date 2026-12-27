// `redline serve`: the supervisor. Listens on the address of server.listen, answers /health and /v1/models itself and hands each chat request, with its client's
// socket, to the worker of the model it names, which it starts on demand (one model loaded at a time), and stops when another model is asked for or the
// model has been idle for keep_alive. Behaviour: README.md.
#ifndef SUPER_H
#define SUPER_H
#include "config.h"

// Serves until SIGINT / SIGTERM; returns 0 then, 1 when the socket cannot be set up
int super_run(const cfg *c);

#endif
