// The DFlash2 drafter's tensors of a model's .red (`drafter.*`, scripts/quantize.py's drafter() format), checked against the shapes of model.h, as the layers' forward
// (layers/drafter.h) takes them. Returns 0, or -1 with the reason in err.
#ifndef DRAFTER_BIND_H
#define DRAFTER_BIND_H
#include "drafter.h"
#include "weights.h"

int drafter_bind(DrfModel *d, const weights *w, unsigned ca, unsigned cb, float eps, char *err, size_t errn);
#endif
