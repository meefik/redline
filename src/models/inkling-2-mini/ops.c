#include "ops.h"

#include <stdio.h>

#include "dev.h"
#include "model.h"

#define LAUNCH(f, gx, gy, gz, b, a) (dev_launch(f, (unsigned)(gx), (unsigned)(gy), (unsigned)(gz), b, 1, 1, 0, a, sizeof *(a)) ? -2 : 0)

static unsigned blocks(long n, int per) { return (unsigned)((n + per - 1) / per); }

int op_moe_topk(const TopkArgs *a) {
  if (a->M < 0) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "moe", "moe_topk", -2);
  return LAUNCH(f, blocks(a->M, 8), 1, 1, 256, a);
}

// the kernels' constants: the code's multiplier and offset (the model header's)
#define XA MODEL_MAD0
#define XB MODEL_MAD1

int op_xv(const XvArgs *a) {
  if (a->slots < 0 || a->slots > 128 || a->N <= 0 || a->N % 256 || a->K <= 0 || a->K % 128 || (a->bits < 3 || a->bits > 6) || (a->down != 0 && a->down != 1) ||
      a->ldx < (a->down ? 2L * a->K : a->K) || a->ldx % 4 || a->ldy < a->N || !a->x || !a->idx || !a->words || !a->scale || !a->y || !a->acc || !a->cnt ||
      (uintptr_t)a->x % 8)
    return -1;
  if (!a->slots) return 0;
  const int splits = a->K / 128;   // a 128-column slice a workgroup: its int8 scale is the prefill's block scale, so the rows are expg's bit for bit
  const struct {
    const uint16_t *x;
    const int *idx;
    const uint32_t *words;
    const float *scale;
    float *acc;
    unsigned *cnt;
    uint16_t *y;
    long ldx, ldy, wstride, sstride, accstride, cntstride;
    int xdiv, K, cols_per_block;
    uint32_t ca, cb;
    int N, splits, slots, down;
  } k = {a->x, a->idx, a->words, a->scale, a->acc, a->cnt, a->y, a->ldx, a->ldy, (long)(a->N / 256) * a->K * (a->bits * 8), a->N, (long)splits * a->N, a->N / 256,
         a->down ? 1 : MODEL_TOPK, a->K, 128, XA, XB, a->N, splits, a->slots, a->down};
  static dev_fn *f[2][4];
  dev_fn **v = &f[a->down][a->bits - 3];
  if (!*v) {
    char n[24];
    snprintf(n, sizeof n, "expv_%d_%d", a->down + 1, a->bits);
    if (!(*v = dev_kernel("texp", n))) return -2;
  }
  const long nb = (long)(a->N / 256) * splits * a->slots;
  return dev_launch(*v, (unsigned)(a->N / 256), (unsigned)splits, (unsigned)(a->slots + dev_slow_grid(nb, 256)), 256, 1, 1, 16 * (128 + 8), &k, sizeof k) ? -2 : 0;
}

int op_xsort(const XSortArgs *a) {
  if (a->slots < 0 || a->g_max < a->slots / 64 + MODEL_EXPERTS || !a->idx || !a->pos || !a->g_e || !a->g_row || !a->g_rows || !a->rtok) return -1;
  if (!a->slots) return 0;
  DEV_KERNEL(f, "texp", "esort", -2);
  return dev_launch(f, 1, 1, 1, 1024, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_xq(const XqArgs *a) {
  if (a->slots < 0 || a->K <= 0 || a->K % 128 || (a->down != 0 && a->down != 1) || a->ldx < (a->down ? 2L * a->K : a->K) || a->ldx % 4 || a->ldq < a->K + a->K / 32 ||
      a->ldq % 4 || !a->x || !a->pos || !a->q || (uintptr_t)a->x % 8 || (uintptr_t)a->q % 4 || (!a->down && a->slots % MODEL_TOPK))
    return -1;
  if (!a->slots) return 0;
  static dev_fn *f[2];
  if (!f[a->down] && !(f[a->down] = dev_kernel("texp", a->down ? "eq_2" : "eq_1"))) return -2;
  const struct {
    const uint16_t *x;
    const int *pos;
    void *q;
    long ldx, ldq;
    int K;
  } k = {a->x, a->pos, a->q, a->ldx, a->ldq, a->K};
  const unsigned nt = (unsigned)(a->K / 128 * 32 < 256 ? a->K / 128 * 32 : 256);   // a wave per 128-column block, at most 8
  return dev_launch(f[a->down], (unsigned)(a->down ? a->slots : a->slots / MODEL_TOPK), 1, 1, nt, 1, 1, 0, &k, sizeof k) ? -2 : 0;
}

int op_xg(const XgArgs *a) {
  if (a->groups < 0 || a->N <= 0 || a->N % 256 || a->K <= 0 || a->K % 128 || (a->bits < 3 || a->bits > 6) || a->ldq < a->K + a->K / 32 || a->ldq % 16 || a->ldy < a->N ||
      a->ldy % 8 || !a->q || !a->g_e || !a->g_row || !a->g_rows || !a->words || !a->scale || !a->y || (uintptr_t)a->q % 16 || (uintptr_t)a->y % 16)
    return -1;
  if (!a->groups) return 0;
  const struct {
    const uint8_t *q;
    const int *g_e, *g_row, *g_rows, *xrow;
    const uint32_t *words;
    const float *scale;
    uint16_t *y;
    long ldq, ldy, wstride, sstride;
    int K;
    uint32_t ca, cb;
  } k = {a->q, a->g_e, a->g_row, a->g_rows, a->xrow, a->words, a->scale, a->y, a->ldq, a->ldy, (long)(a->N / 256) * a->K * (a->bits * 8), a->N, a->K, XA, XB};
  static dev_fn *f[4];
  dev_fn **g = &f[a->bits - 3];
  if (!*g) {
    char n[16];
    snprintf(n, sizeof n, "expg_%d", a->bits);
    if (!(*g = dev_kernel("texp", n))) return -2;
  }
  return dev_launch(*g, (unsigned)(a->N / 256), 1, (unsigned)a->groups, 256, 1, 1, 0, &k, sizeof k) ? -2 : 0;
}

int op_xcomb(const XCombArgs *a) {
  if (a->M < 0 || a->H <= 0 || !a->y || !a->rw || !a->out) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "texp", "xcomb", -2);
  return LAUNCH(f, blocks((long)a->M * a->H, 256), 1, 1, 256, a);
}

int op_rel(const RelArgs *a) {
  if (a->M < 0) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "rel", "rel", -2);
  return LAUNCH(f, blocks((long)a->M * 24 * 1024 / 8, 256), 1, 1, 256, a);
}

int op_norm(const NormArgs *a) {
  if (a->M < 0 || a->H <= 0 || a->H > 256 * 16 || (!a->ids && a->ldx < a->H) || a->ldy < a->H || (a->x2 && (a->ids || a->M % 2))) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "misc", "norm", -2);
  return LAUNCH(f, a->M, 1, 1, 256, a);
}

int op_clip(const ClipArgs *a) {
  if (a->rows < 0 || a->heads <= 0 || a->D <= 0 || a->D > 128 || a->rows % a->heads) return -1;
  if (!a->rows) return 0;
  DEV_KERNEL(f, "misc", "clip", -2);
  return LAUNCH(f, blocks(a->rows, 8), 1, 1, 256, a);
}

int op_conv(const ConvArgs *a) {
  if (a->M < 0 || a->C <= 0 || a->ldx < a->C || (a->hd && (a->C % a->hd || !a->dyn)) || (a->save && a->M > ATTN_VER_MAX)) return -1;
  if (!a->M) return 0;
  if (a->save) {
    DEV_KERNEL(g, "misc", "conv_save", -2);
    return LAUNCH(g, blocks(a->C, 256), blocks(a->M, 16), 1, 256, a);
  }
  DEV_KERNEL(f, "misc", "conv", -2);
  return LAUNCH(f, blocks(a->C, 256), blocks(a->M, 16), 1, 256, a);
}

int op_conv_roll(const ConvRollArgs *a, int apps) {
  if (apps < 1 || a->n < 1 || a->rows < a->n + 3 || a->kd <= 0 || a->h <= 0) return -1;
  DEV_KERNEL(f, "misc", "conv_roll", -2);
  return LAUNCH(f, blocks(a->kd > a->h ? a->kd : a->h, 256), 4, apps, 256, a);
}

int op_res(const ResArgs *a) {
  if (a->ns < 1 || a->ns > RES_MAXS || a->nq < 1 || a->nq > 4 || a->M < 0 || a->H <= 0 || a->H > 2560) return -1;
  for (int i = 0; a->yb && i < a->nq; i++)
    if (!a->nw[i]) return -1;
  if (!a->M) return 0;
  // Always the chunk kernel, also for a decode step (the staged one, res_stage, rounds some data differently where the compiler fuses the multiply-adds differently, so that a
  // step was not always the bits of a prefill's row: run_paths_check on the fp8 cache at 4,400 tokens)
  DEV_KERNEL(f, "misc", "res", -2);
  return LAUNCH(f, a->M, 1, 1, 256, a);
}

int op_ew(const EwArgs *a) {
  if (a->n < 0 || a->op < EW_ADD || a->op > EW_SOFTCAP30) return -1;
  if (!a->n) return 0;
  DEV_KERNEL(f, "misc", "ew", -2);
  return LAUNCH(f, blocks(a->n, 256), 1, 1, 256, a);
}

int op_gate(const GateArgs *a) {
  if (a->n < 0) return -1;
  if (!a->n) return 0;
  DEV_KERNEL(f, "misc", "gate", -2);
  return LAUNCH(f, blocks(a->n, 256), 1, 1, 256, a);
}
