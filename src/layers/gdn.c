#include "gdn.h"

#include <stdio.h>

#include "dev.h"
#include "model.h"

int op_conv_state(const CSArgs *a) {
  if (a->dim <= 0 || a->nseq < 0) return -1;
  if (a->nseq == 0) return 0;
  DEV_KERNEL(f, "conv_state", "conv_state", -3);
  return dev_launch(f, (unsigned)a->nseq, (unsigned)((a->dim + 511) / 512), 1, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_gdn_conv(const GCArgs *a, int bt) {
  static dev_fn *f[3];
  const int i = bt == 32 ? 0 : bt == 64 ? 1 : bt == 128 ? 2 : -1;
  if (i < 0) return -1;
  if (!f[i]) {
    char name[24];
    snprintf(name, sizeof name, "gdn_conv_%d", bt);
    if (!(f[i] = dev_kernel("gdn_conv", name))) return -3;
  }
  return dev_launch(f[i], (unsigned)(2 * a->H + a->HV + 15) / 16, (unsigned)(a->L + bt - 1) / bt, 1, 256, 1, 1, 0, a, sizeof *a)
             ? -3 : 0;
}

int op_gdn_kkt(const GKArgs *a, int nchunks) {
  DEV_KERNEL(f, "gdn_kkt", "gdn_kkt", -3);
  return dev_launch(f, (unsigned)a->H, (unsigned)nchunks, 1, 32, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

#define GS_NT 256   // kernels/gdn_scan.hip: GS_NW (8) waves
int op_gdn_scan(const GSArgs *a, int nseq) {
  DEV_KERNEL(f, "gdn_scan", "gdn_scan", -3);
  return dev_launch(f, (unsigned)a->H, (unsigned)nseq, 1, GS_NT, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_gdn_cumsum(float *g, int T, int H) {
  if (T <= 0) return 0;
  DEV_KERNEL(f, "gdn_cumsum", "gdn_cumsum", -3);
  struct { float *g; int T, H; } a = {g, T, H};
  return dev_launch(f, (unsigned)((T + 63) / 64), (unsigned)H, 1, 32, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}

int op_conv_update(const uint16_t *x, const uint16_t *w, uint16_t *state, uint16_t *out, int dim) {
  if (dim <= 0) return -1;
  DEV_KERNEL(f, "decode", "conv_update", -3);
  struct { const uint16_t *x, *w; uint16_t *state, *out; int dim; } a = {x, w, state, out, dim};
  return dev_launch(f, (unsigned)((dim + 255) / 256), 1, 1, 256, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}

int op_gdn_decode(const uint16_t *conv, const uint16_t *ba, const uint16_t *a_log, const uint16_t *dt_bias, uint16_t *state, uint16_t *o) {
  DEV_KERNEL(f, "decode", "gdn_decode", -3);
  struct { const uint16_t *conv, *ba, *a_log, *dt_bias; uint16_t *state, *o; } a = {conv, ba, a_log, dt_bias, state, o};
  return dev_launch(f, MODEL_GDN_V_HEADS, 8, 1, 128, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}

int op_conv_spec(const uint16_t *x, long ldx, const uint16_t *w, const uint16_t *state, uint16_t *out, uint16_t *xin, int dim, int M) {
  if (dim <= 0 || M < 1) return -1;
  DEV_KERNEL(f, "gdn_spec", "conv_spec", -3);
  struct { const uint16_t *x; long ldx; const uint16_t *w, *state; uint16_t *out, *xin; int dim, M; } a = {x, ldx, w, state, out, xin, dim, M};
  return dev_launch(f, (unsigned)((dim + 255) / 256), 1, 1, 256, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}

int op_gdn_spec(const GSpArgs *a, int nlayers) {
  DEV_KERNEL(f, "gdn_spec", "gdn_spec", -3);
  return dev_launch(f, MODEL_GDN_V_HEADS, 8, (unsigned)nlayers, 128, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_conv_flush(const uint16_t *xin, uint16_t *state, const int *n_dev, int dim, long layer_x, long layer_s, int nlayers) {
  DEV_KERNEL(f, "gdn_spec", "conv_flush", -3);
  struct { const uint16_t *xin; uint16_t *state; const int *n_dev; int dim; long layer_x, layer_s; } a = {xin, state, n_dev, dim, layer_x, layer_s};
  return dev_launch(f, (unsigned)((dim + 255) / 256), (unsigned)nlayers, 1, 256, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}

int op_conv_spec_batch(const BConvArgs *a, int nseq) {
  if (nseq < 1 || a->dim <= 0 || a->ldx < a->dim || !a->x || !a->w || !a->st || !a->out || !a->xin || !a->cu) return -1;
  DEV_KERNEL(f, "gdn_spec", "batch_conv_spec", -3);
  return dev_launch(f, (unsigned)((a->dim + 255) / 256), (unsigned)nseq, 1, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_conv_flush_batch(const BConvArgs *a, int nseq, int nlayers) {
  if (nseq < 1 || nlayers < 1 || a->dim <= 0 || !a->st || !a->xin || !a->cu || !a->n) return -1;
  DEV_KERNEL(f, "gdn_spec", "batch_conv_flush", -3);
  return dev_launch(f, (unsigned)((a->dim + 255) / 256), (unsigned)nlayers, (unsigned)nseq, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_gdn_spec_batch(const BGdnArgs *a, int nseq) {
  if (nseq < 1 || a->nl < 1 || a->g0 < 0 || !a->conv || !a->ba || !a->tbl_alog || !a->tbl_dtb || !a->st || !a->cu || (!a->n && !a->o)) return -1;
  DEV_KERNEL(f, "gdn_spec", "batch_gdn", -3);
  return dev_launch(f, MODEL_GDN_V_HEADS, 8, (unsigned)(nseq * a->nl), 128, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}
