#include "ops.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "dev.h"
#include "model.h"


// The kernels' lanes hold 8 elements of the rank-R vector (R == 256), `lin` reads 16 bytes of a row at a time (hc * H % 64 == 0), and hc_upmix
// takes one 16-column tile a stream for 4 streams (hc == 4, H % 16 == 0).
#define UPMIX_ROWS 512   // kernels/hc.hip
#define DNN_MB 2   // kernels/hc.hip: rows a block of hc_dnn and hc_upn
#define UPN_MB 2
int op_hc_pre(const HcPreArgs *a) {
  if (a->M < 0 || a->hc != 4 || a->H <= 0 || a->H % 16 || a->R != 256) return -1;
  if (!a->x || !a->nw || !a->down || !a->up || !a->mixed || !a->work || !!a->inj_w != !!a->inj) return -1;
  // every matrix 8-bit (hc * H and R are multiples of the scales' 128)
  if (!a->down_s || !a->up_s || !a->inj_w != !a->inj_s || (a->hc * a->H) % 128) return -1;
  if (!a->M) return 0;
  const long HH = (long)a->hc * a->H;
  const int ld = a->R + 8;
  if (a->normed && a->M == 1) return -1;   // op_hc_post makes the norm for more than one row (hc_dn forms its own)
  if (a->normed == 2 && a->M <= 16) return -1;   // codes exist only for hc_post_norm's n, read by lin8_q8
  if (a->M <= 16 && a->H == 2048) {   // two kernels for one row, three for more (two with normed): see hc.hip (hc_dn's DN_H)
    uint16_t *n = a->work, *d = a->M == 1 ? n : n + a->M * HH;   // n: hc_rms's norm (more than one row), where the larger path keeps it too
    float *inv = (float *)(d + ld);                               // hc_dn's, one row: n is not used
    const HcDnArgs da = {a->x, a->nw, a->down, a->inj_w, d, inv, a->M, a->H, a->hc, a->R, a->eps, a->inj, n, a->down_s, a->inj_s};
    const int nr = a->R + (a->inj_w ? a->hc : 0);
    if (a->M == 1) {
      DEV_KERNEL(fd, "hc", "hc_dn", -2);
      if (dev_launch(fd, (unsigned)((nr + 3) / 4), 1, 1, 256, 1, 1, 0, &da, sizeof da)) return -2;   // 4 rows a block (DN_ROWS 2)
    } else {
      DEV_KERNEL(fr, "hc", "hc_rms", -2);
      DEV_KERNEL(fd, "hc", "hc_dnn", -2);
      if ((!a->normed && dev_launch(fr, (unsigned)a->M, 1, 1, 128, 1, 1, 0, &da, sizeof da)) ||
          dev_launch(fd, (unsigned)((nr + 3) / 4), (unsigned)((a->M + DNN_MB - 1) / DNN_MB), 1, 256, 1, 1, 0, &da, sizeof da))
        return -2;
    }
    const HcUpArgs ua = {a->M == 1 ? a->x : n, a->nw, a->up, d, inv, a->mixed, a->M, a->H, a->hc, a->R, a->up_s};
    if (a->M > 1) {
      DEV_KERNEL(fn, "hc", "hc_upn", -2);
      return dev_launch(fn, (unsigned)(a->H / 32), (unsigned)((a->M + UPN_MB - 1) / UPN_MB), 1, 128, 1, 1, 0, &ua, sizeof ua) ? -2 : 0;   // 32 features a block, a wave a stream
    }
    DEV_KERNEL(fu, "hc", "hc_up", -2);
    const long nb = (a->H + 7) / 8;   // a wave a feature; a block past the features is idle (dev_slow_grid: H = 2,048 is 256 blocks)
    return dev_launch(fu, (unsigned)(nb + dev_slow_grid(nb, 256)), 1, 1, 256, 1, 1, 0, &ua, sizeof ua) ? -2 : 0;
  }
  uint16_t *n = a->work, *d = n + a->M * HH;
  const HcNormArgs na = {a->x, a->nw, n, a->M, a->H, a->hc, a->eps};
  DEV_KERNEL(fn, "hc", "hc_norm", -2);
  if (!a->normed && dev_launch(fn, (unsigned)a->M, 1, 1, 256, 1, 1, 0, &na, sizeof na)) return -2;
  const LinMultiArgs dn = {n, HH, a->M, (int)HH, a->inj_w ? 2 : 1, {{a->down, d, HH, ld, a->R, 0, 1, a->down_s}, {a->inj_w, d + a->R, HH, ld, a->hc, 0, 1, a->inj_s}}, a->normed == 2};   // one launch: inj is 4 columns
  // (8-bit: lin8_q8 on int8 codes of n, as every 8-bit projection of a prefill)
  int rc = op_lin_multi(&dn);
  if (rc) return rc;
  const HcSArgs sa = {d, a->inj, a->M, a->R, a->hc, ld};
  DEV_KERNEL(fs, "hc", "hc_s", -2);
  const long ns = (long)a->M * (a->R + (a->inj ? a->hc : 0));
  if (dev_launch(fs, (unsigned)((ns + 255) / 256), 1, 1, 256, 1, 1, 0, &sa, sizeof sa)) return -2;
  // normed == 2: hc_post_norm left the streams' inverse RMS at the start of n instead of n; hc_upmix forms n from the stream (the same bits)
  const HcUpMixArgs ma = {d, a->up, a->normed == 2 ? a->x : n, a->mixed, a->M, a->H, a->hc, a->R, ld, a->up_s, a->normed == 2 ? (const float *)n : NULL, a->nw};
  DEV_KERNEL(fm, "hc", "hc_upmix", -2);
  return dev_launch(fm, (unsigned)((a->M + UPMIX_ROWS - 1) / UPMIX_ROWS), (unsigned)(a->H / 16), 1, 256, 1, 1, 0, &ma, sizeof ma) ? -2 : 0;
}

int op_hc_post(const HcPostArgs *a) {
  if (a->M < 0 || a->hc < 2 || a->H <= 0 || !a->x || !a->y || !a->inj || !a->out) return -1;
  if (a->n && (a->hc != 4 || a->H != 2048 || !a->nw || a->M == 1)) return -1;   // hc_post_norm's and hc_post_rms's shape; one row's hc_dn forms its norm
  if (a->n && ((uintptr_t)a->x | (uintptr_t)a->y | (uintptr_t)a->out | (uintptr_t)a->n | (uintptr_t)a->nw) & 15) return -1;   // 16-byte accesses
  if (a->xq && (!a->n || a->M <= 16 || !a->xs)) return -1;   // hc_post_norm only
  if (a->inv && !a->xq) return -1;   // the inverse RMS replaces n only where op_hc_pre's normed == 2 follows
  if (!a->M) return 0;
  if (a->n && a->M <= 16) {   // hc_rms's bits for the verify's rows
    DEV_KERNEL(fr, "hc", "hc_post_rms", -2);
    return dev_launch(fr, (unsigned)a->M, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
  }
  if (a->n) {
    DEV_KERNEL(fn, "hc", "hc_post_norm", -2);
    return dev_launch(fn, (unsigned)a->M, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
  }
  DEV_KERNEL(f, "hc", "hc_post", -2);
  const long n = (long)a->M * a->hc * a->H, nb = (n + 255) / 256;   // a verify step's 8 rows are 256 blocks (dev_slow_grid): one idle block more
  return dev_launch(f, (unsigned)(nb + dev_slow_grid(nb, 256)), 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_route(const RouteArgs *a) {
  if (a->M < 0 || !a->logits || !a->idx || !a->w || a->n <= 0 || a->ldg < a->n || a->ldu < a->n || a->ldy < a->n || !a->g || !a->u || !a->y) return -1;
  if (!a->M) return 0;
  if (a->M <= 16) {
    DEV_KERNEL(f, "moe", "route", -2);
    return dev_launch(f, (unsigned)a->M, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
  }
  DEV_KERNEL(f, "moe", "route_w", -2);
  const long nb = (a->M + 7) / 8;   // a wave a token, 8 a block (moe.hip RT_TOK); M = 2,048 is 256 blocks (dev_slow_grid)
  return dev_launch(f, (unsigned)(nb + dev_slow_grid(nb, 256)), 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_combine(const CombineArgs *a) {
  if (a->M < 0 || a->H <= 0 || !a->y || !a->w || !a->out || !a->s || !a->gate || (a->st && !a->inj)) return -1;
  if (!a->M) return 0;
  if (a->H % 8 || ((uintptr_t)a->y | (uintptr_t)a->out | (uintptr_t)a->s | (uintptr_t)a->st) & 15) return -1;   // 16-byte rows (8 features a thread)
  if (a->n) {   // combine_rms: hc_rms's layout (a block a token, 8 features a thread)
    if (a->M == 1 || a->M > 16 || a->H != 2048 || !a->st || !a->nw || a->pos || ((uintptr_t)a->n | (uintptr_t)a->nw) & 15) return -1;
    DEV_KERNEL(fr, "moe", "combine_rms", -2);
    return dev_launch(fr, (unsigned)a->M, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
  }
  const int few = a->M <= 16;   // 2 features a thread instead of 8 (moe.hip)
  static dev_fn *fv, *f1;
  dev_fn **f = few ? &f1 : &fv;
  if (!*f && !(*f = dev_kernel("moe", few ? "combine_1" : "combine"))) return -2;
  const long n = (long)a->M * a->H / (few ? 2 : 8);
  return dev_launch(*f, (unsigned)((n + 255) / 256), 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

// an expert kernel's name at a width: <base>[_<mode>]_<bits> (exp_1_4, exp_1r_5, expv_2_4, expg_5)
static const char *kname(const char *base, int mode, int bits) {
  static __thread char n[24];   // dev_kernel looks the name up at once
  if (mode) snprintf(n, sizeof n, "%s_%d_%d", base, mode, bits);
  else snprintf(n, sizeof n, "%s_%d", base, bits);
  return n;
}

#define RX_MAXC 4352   // kernels/tq_gemv.h: the K-slice a workgroup holds in LDS (floats)
#define EK ((offsetof(ExpArgs, N) + 7) & ~(size_t)7)   // the kernel's ExpArgs, padded to 8
int op_exp(const ExpArgs *in) {
  ExpArgs a = *in;
  // the body reads x as 4 bf16 per lane (8-byte aligned rows), a row block is 256 outputs over whole 128-column blocks
  if (a.slots < 0 || a.N <= 0 || a.N % 256 || a.K <= 0 || a.K % 128 || a.xdiv < 1 || a.splits < 1 || a.splits > 32 ||
      (a.down != 0 && a.down != 1) || (a.bits < 4 || a.bits > 6) || a.ldx < (a.down ? 2L * a.K : a.K) || a.ldx % 4 || a.ldy < a.N)
    return -1;
  if (!a.x || !a.idx || !a.words || !a.scale || !a.y || (uintptr_t)a.x % 8 || (a.splits > 1 && (!a.acc || !a.cnt))) return -1;
  if (!a.slots) return 0;
  const int nkb = a.K / 128;
  int bpb = (nkb + a.splits - 1) / a.splits;   // 128-column blocks per workgroup
  while (bpb * 128 > RX_MAXC) --bpb;
  // the slices come from one token's grid (8 slots), whatever the slot count: a verify step's row then sums K as the decode step does, bit for bit (a slot
  // count that makes the whole grid slow pays the ~16 us; a decode step's down, 8 x 4 x 8 blocks, is reshaped)
  const int tok = a.slots < MODEL_TOPK ? a.slots : MODEL_TOPK;
  while (dev_slow_grid((long)(a.N / 256) * ((nkb + bpb - 1) / bpb) * tok, 256) && (bpb + 1) * 128 <= RX_MAXC) ++bpb;
  const int splits = (nkb + bpb - 1) / bpb;
  if (splits > 32) return -1;
  a.cols_per_block = bpb * 128;
  a.splits = splits;
  a.wstride = (long)(a.N / 256) * a.K * 8 * a.bits;
  a.sstride = a.N;
  a.accstride = (long)splits * a.N;
  a.cntstride = a.N / 256;
  if (a.slots > MODEL_TOPK) {   // a verify step: up to 16 slots of an expert a workgroup (expv_*), grid z a slot; the same bits as the per-slot GEMV
    if (a.cols_per_block > 2048) return -1;   // exp.hip: EV_MAXC
    static dev_fn *fv[2][3];
    dev_fn **v = &fv[a.down][a.bits - 4];
    if (!*v && !(*v = dev_kernel("exp", kname("expv", a.down + 1, a.bits)))) return -2;
    const long nb = (long)(a.N / 256) * splits * a.slots;
    return dev_launch(*v, (unsigned)(a.N / 256), (unsigned)splits, (unsigned)(a.slots + dev_slow_grid(nb, 256)), 256, 1, 1,
                      (unsigned)(16 * (a.cols_per_block + 8)), &a, sizeof a)
               ? -2 : 0;   // the whole struct: the kernel reads slots
  }
  if ((a.route || a.mix) && (a.slots != MODEL_TOPK || (a.route && a.down) || (a.mix && !a.down))) return -1;
  if (a.route) {   // exp_1r: the token's routing (op_route's checks), then the gate_up
    const RouteArgs *q = a.route;
    if (q->M != 1 || q->idx != a.idx || !q->logits || !q->w || q->n <= 0 || q->ldg < q->n || q->ldu < q->n || q->ldy < q->n || !q->g || !q->u || !q->y) return -1;
    struct {
      char e[EK];
      RouteArgs r;
    } c;
    memcpy(c.e, &a, EK);
    c.r = *q;
    static dev_fn *fr[3];
    if (!fr[a.bits - 4] && !(fr[a.bits - 4] = dev_kernel("exp", kname("exp_1r", 0, a.bits)))) return -2;
    return dev_launch(fr[a.bits - 4], (unsigned)(a.N / 256), (unsigned)splits, MODEL_TOPK, 256, 1, 1, (unsigned)a.cols_per_block * 4, &c, sizeof c) ? -2 : 0;
  }
  if (a.mix) {   // exp_2c: the down, the shared expert's down (two 16-column tiles a workgroup past the slots) and the combine (op_combine's checks)
    const CombineArgs *m = a.mix;
    const ExpShared *h = a.sh;
    const int zs = 256 / 32 / splits;   // workgroups a row block past the slots: its 16 tiles, two each
    if (!h || !a.mixcnt || m->M != 1 || m->H != a.N || m->y != a.y || a.ldy != a.N || m->pos || m->n || !m->w || !m->out || !m->s || !m->gate ||
        (m->st && !m->inj) || ((uintptr_t)m->out | (uintptr_t)m->s | (uintptr_t)m->st) & 3 || (256 / 32) % splits || !h->x || !h->w || h->K <= 0 || h->K % 128 ||
        ((uintptr_t)h->x | (uintptr_t)h->w) & 15 || dev_slow_grid((long)(a.N / 256) * splits * (MODEL_TOPK + zs), 256))
      return -1;
    struct {
      char e[EK];
      CombineArgs mix;
      unsigned *cnt;
      const uint16_t *sx;
      const void *sw;
      const float *ss;
      int sk;
    } c;
    memcpy(c.e, &a, EK);
    c.mix = *m;
    c.cnt = a.mixcnt;
    c.sx = h->x;
    c.sw = h->w;
    c.ss = h->s;
    c.sk = h->K;
    const unsigned lds = (unsigned)(a.cols_per_block * 4 > 2 * (h->K / 128) * 1024 ? a.cols_per_block * 4 : 2 * (h->K / 128) * 1024);   // lin_small's chunk sums of two tiles
    static dev_fn *fc[3];
    if (!fc[a.bits - 4] && !(fc[a.bits - 4] = dev_kernel("exp", kname("exp_2c", 0, a.bits)))) return -2;
    return dev_launch(fc[a.bits - 4], (unsigned)(a.N / 256), (unsigned)splits, (unsigned)(MODEL_TOPK + zs), 256, 1, 1, lds, &c, sizeof c) ? -2 : 0;
  }
  static dev_fn *f[2][3];
  dev_fn **k = &f[a.down][a.bits - 4];
  if (!*k && !(*k = dev_kernel("exp", kname("exp", a.down + 1, a.bits)))) return -2;
  return dev_launch(*k, (unsigned)(a.N / 256), (unsigned)splits, (unsigned)a.slots, 256, 1, 1, (unsigned)a.cols_per_block * 4, &a, EK) ? -2 : 0;
}

int op_esort(const ESortArgs *a) {
  if (a->slots < 0 || a->g_max < a->slots / 64 + 256 || !a->idx || !a->pos || !a->g_e || !a->g_row || !a->g_rows || !a->rtok) return -1;
  if (!a->slots) return 0;
  DEV_KERNEL(f, "exp", "esort", -2);
  return dev_launch(f, 1, 1, 1, 1024, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_eq(const EqArgs *a) {
  if (a->slots < 0 || a->K <= 0 || a->K % 128 || a->K > 2048 || (a->down != 0 && a->down != 1) || a->ldx < (a->down ? 2L * a->K : a->K) || a->ldx % 4 ||
      a->ldq < a->K + a->K / 32 || a->ldq % 4 || !a->x || !a->pos || !a->q || (uintptr_t)a->x % 8 || (uintptr_t)a->q % 4 || (!a->down && a->slots % 8))
    return -1;
  if (!a->slots) return 0;
  static dev_fn *f[2];
  if (!f[a->down] && !(f[a->down] = dev_kernel("exp", a->down ? "eq_2" : "eq_1"))) return -2;
  const struct { const void *x; const int *pos; void *q; long ldx, ldq; int K; } k = {a->x, a->pos, a->q, a->ldx, a->ldq, a->K};
  const unsigned nt = (unsigned)(a->K / 128 * 32 < 256 ? a->K / 128 * 32 : 256);   // a wave per 128-column block, at most 8
  return dev_launch(f[a->down], (unsigned)(a->down ? a->slots : a->slots / 8), 1, 1, nt, 1, 1, 0, &k, sizeof k) ? -2 : 0;   // gate_up: a block a token
}

int op_expg(const ExpGArgs *in) {
  ExpGArgs a = *in;
  if (a.groups < 0 || (a.bits < 4 || a.bits > 6) || a.N <= 0 || a.N % 256 || a.K <= 0 || a.K % 128 || a.ldq < a.K + a.K / 32 || a.ldq % 16 || a.ldy < a.N || a.ldy % 8) return -1;
  if (!a.q || !a.g_e || !a.g_row || !a.g_rows || !a.words || !a.scale || !a.y || (uintptr_t)a.q % 16 || (uintptr_t)a.y % 16) return -1;
  if (!a.groups) return 0;
  a.wstride = (long)(a.N / 256) * a.K * 8 * a.bits;
  a.sstride = a.N;
  static dev_fn *f[3];
  if (!f[a.bits - 4] && !(f[a.bits - 4] = dev_kernel("exp", kname("expg", 0, a.bits)))) return -2;
  return dev_launch(f[a.bits - 4], (unsigned)(a.N / 256), 1, (unsigned)a.groups, 256, 1, 1, 0, &a, (offsetof(ExpGArgs, N) + 7) & ~(size_t)7) ? -2 : 0;
}

int op_gnorm(const GnormArgs *a) {
  if (a->rows < 0 || a->ldx < 128 || a->ldz < 128 || a->ldy < 128 || !a->x || !a->z || !a->w || !a->y || !(a->eps >= 0)) return -1;
  if (!a->rows) return 0;
  DEV_KERNEL(f, "gdn", "gnorm", -2);
  return dev_launch(f, (unsigned)((a->rows + 7) / 8), 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_gdn_decode_norm(const GdnDecArgs *a) {
  if (!a->x || !a->cw || !a->cs || !a->ba || !a->a_log || !a->dt_bias || !a->state || !a->o || !a->z || !a->w || !a->y || !a->cnt || !(a->eps >= 0)) return -1;
  DEV_KERNEL(f, "gdn", "gdn_decode", -2);
  return dev_launch(f, MODEL_GDN_V_HEADS, 8, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_sgate(const SgateArgs *a) {
  if (a->n < 0 || !a->x || !a->gate || !a->y) return -1;
  if (!a->n) return 0;
  DEV_KERNEL(f, "attn", "sgate", -2);
  return dev_launch(f, (unsigned)((a->n + 255) / 256), 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_ple_gate(const PleGateArgs *a) {
  if (a->T < 0 || a->ldh < 8192 || !a->stream || !a->key || !a->value || !a->wk || !a->wq || !a->wc || !a->gv || !a->gvn || !(a->eps >= 0)) return -1;
  if (!a->T) return 0;
  DEV_KERNEL(f, "ple", "ple_gate", -2);
  return dev_launch(f, (unsigned)a->T, 4, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_ple_conv(const PleConvArgs *a) {
  // state_out must not alias state_in: blocks of other tokens still read the old state
  if (a->T < 0 || a->ldh < 8192 || !a->gv || !a->gvn || !a->w || !a->state_in || !a->state_out || !a->stream || a->state_in == a->state_out) return -1;
  if (!a->T) return 0;
  DEV_KERNEL(f, "ple", "ple_conv", -2);
  return dev_launch(f, 8192 / 256, (unsigned)a->T, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_ple_keep(const PleKeepArgs *a) {
  if (!a->state_in || !a->gvn || !a->n || !a->state_out || a->state_in == a->state_out) return -1;
  DEV_KERNEL(f, "ple", "ple_keep", -2);
  return dev_launch(f, 8192 / 256, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_spec_accept(const SpecAcceptArgs *a) {
  if (a->M < 1 || a->pos < 1 || a->ctx < 1 || !a->am || !a->ids || !a->vn || !a->meta || !a->ids_out || !a->anchor) return -1;
  DEV_KERNEL(f, "pick", "spec_accept", -2);
  return dev_launch(f, 1, 1, 1, 32, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_dhq(const DhqArgs *a) {
  if (a->groups < 0 || !a->w || !a->code || !a->scale || (uintptr_t)a->code % 16) return -1;
  if (!a->groups) return 0;
  DEV_KERNEL(f, "dhead", "dhq", -2);
  const long nb = (a->groups + 255) / 256;
  return dev_launch(f, (unsigned)(nb + dev_slow_grid(nb, 256)), 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_dhead(const DheadArgs *a) {
  // a lane reads 32 bytes of codes and 64 k of x (16-byte aligned rows), a chunk is 128 columns (lin.hip's KC)
  if (a->M < 0 || a->M > 128 || a->N <= 0 || a->K <= 0 || a->K % 128 || a->ldx < a->K || a->ldx % 8 || a->ldy < a->N) return -1;
  if (!a->x || !a->code || !a->scale || !a->y || (uintptr_t)a->x % 16 || (uintptr_t)a->code % 16 || (uintptr_t)a->scale % 8) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "dhead", "dhead", -2);
  const long nb = (a->N + 15) / 16;
  return dev_launch(f, (unsigned)(nb + dev_slow_grid(nb, 256)), 1, 1, 256, 1, 1, (unsigned)(a->K / 128) * 1024, a, sizeof *a) ? -2 : 0;   // an idle block past N
}

int op_idx_q(const IdxQArgs *a) {
  if (a->M < 0 || a->ldqk < 640 || a->ldq < 512 || !a->qk || !a->qw || !a->cs || !a->pos || !a->rp || !a->q || !a->raw || !(a->eps >= 0)) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "idx", "idx_q", -2);
  return dev_launch(f, (unsigned)a->M, 1, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_idx_pool(const IdxPoolArgs *a) {
  if (a->M < 0 || !a->raw || !a->kw || !a->cs || !a->pos || !a->bp || !a->pooled || !a->bt || !(a->eps >= 0)) return -1;
  if (!a->M) return 0;
  DEV_KERNEL(f, "idx", "idx_pool", -2);
  return dev_launch(f, (unsigned)(a->M / 4 + 1), 1, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;   // the most blocks M tokens complete
}

int op_idx_carry(const IdxCarryArgs *a) {
  if (!a->raw || !a->pos || (!a->n_dev && a->n < 0)) return -1;
  DEV_KERNEL(f, "idx", "idx_carry", -2);
  return dev_launch(f, 1, 1, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_idx_select(const IdxSelArgs *a, int n) {
  if (n < 0 || a->nbmax < 0 || !a->pos || a->qoff < 0 || a->ldq < 512 || !a->q || !a->pooled || !a->bt || !a->scr || !a->ids || (uintptr_t)a->q % 16 || a->ldq % 8 || (uintptr_t)a->pooled % 16) return -1;
  if (a->nbmax > a->scr_ld) return -1;
  if (!n) return 0;
  DEV_KERNEL(fs, "idx", "idx_score", -2);
  DEV_KERNEL(f, "idx", "idx_select", -2);
  const struct { IdxSelArgs a; int n; } sc = {*a, n};
  const int ntile = (a->nbmax + 15) / 16, gx = (ntile + 8 * 4 - 1) / (8 * 4), gy = (n + 15) / 16;
  if (dev_launch(fs, (unsigned)(gx + dev_slow_grid((long)gx * gy, 256)), (unsigned)gy, 1, 256, 1, 1, 0, &sc, sizeof sc)) return -2;   // waves past the tiles are idle
  return dev_launch(f, (unsigned)n, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_bidx_select(const IdxSelArgs *a, const int *cu, long sbt, int s0, int nseq, int n) {
  if (nseq < 1 || n < nseq || n > 16 * nseq || s0 < 0 || sbt < 0 || !cu || a->nbmax < 0 || !a->pos || a->qoff < 0 || a->ldq < 512 || !a->q || !a->pooled || !a->bt ||
      !a->scr || !a->ids || (uintptr_t)a->q % 16 || a->ldq % 8 || (uintptr_t)a->pooled % 16 || a->nbmax > a->scr_ld)
    return -1;
  DEV_KERNEL(fs, "idx", "batch_idx_score", -2);
  DEV_KERNEL(f, "idx", "idx_select", -2);
  const struct { IdxSelArgs a; const int *cu; long sbt; int s0; } sc = {*a, cu, sbt, s0};
  const int ntile = (a->nbmax + 15) / 16, gx = (ntile + 8 * 4 - 1) / (8 * 4);
  if (dev_launch(fs, (unsigned)(gx + dev_slow_grid((long)gx * nseq, 256)), (unsigned)nseq, 1, 256, 1, 1, 0, &sc, sizeof sc)) return -2;
  return dev_launch(f, (unsigned)n, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}


// ---- the batched step
int op_bple_conv(const BPleConvArgs *a, int rows) {
  if (rows < 1 || a->nseq < 1 || a->ldh < 8192 || !a->gv || !a->gvn || !a->w || !a->sin || !a->cu || !a->stream) return -1;
  DEV_KERNEL(f, "ple", "batch_ple_conv", -2);
  return dev_launch(f, 8192 / 256, (unsigned)rows, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_bple_keep(const BPleKeepArgs *a, int nseq) {
  if (nseq < 1 || !a->sin || !a->gvn || !a->cu || !a->n || !a->sout) return -1;
  DEV_KERNEL(f, "ple", "batch_ple_keep", -2);
  return dev_launch(f, 8192 / 256, (unsigned)nseq, 1, 256, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_bidx_q(const BIdxArgs *a, int rows) {
  if (rows < 1 || a->nseq < 1 || a->ldqk < 640 || a->ldq < 512 || !a->qk || !a->qw || !a->cs || !a->pos || !a->rp || !a->q || !a->raw || !a->cu || !(a->eps >= 0)) return -1;
  DEV_KERNEL(f, "idx", "batch_idx_q", -2);
  return dev_launch(f, (unsigned)rows, 1, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

int op_bidx_pool(const BIdxArgs *a, int rows) {
  if (rows < 1 || a->nseq < 1 || !a->raw || !a->kw || !a->cs || !a->pos || !a->rp || !a->pooled || !a->bt || a->sbt < 0 || !a->cu || !(a->eps >= 0)) return -1;
  DEV_KERNEL(f, "idx", "batch_idx_pool", -2);
  return dev_launch(f, (unsigned)(rows / 4 + 1), (unsigned)a->nseq, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;   // the most blocks a sequence's rows complete
}

int op_bidx_carry(const BIdxArgs *a, int nlayers) {
  if (nlayers < 1 || a->nseq < 1 || !a->raw || !a->pos || !a->cu || !a->n) return -1;
  DEV_KERNEL(f, "idx", "batch_idx_carry", -2);
  return dev_launch(f, (unsigned)a->nseq, (unsigned)nlayers, 1, 128, 1, 1, 0, a, sizeof *a) ? -2 : 0;
}

// ---- tqd.hip: the trellis dense projections, one row
typedef struct { tq_rx t; void *y2; int n1, ng, t0, nt; LinGroup g[2]; } RxGArgs;   // RxG
typedef struct { tq_rx t; uint16_t *st; const uint16_t *inj; int N; } RxPArgs;      // RxP

int op_tqd_group(const uint16_t *x, const tqw *w, int n1, void *y, void *y2, const LinGroup *g, int ng, void *acc, void *cnt, int splits, unsigned ca,
                 unsigned cb) {
  const int cpb = tq_rx_split(w->K, w->k, &splits);
  if (cpb < 0) return cpb;
  if ((uintptr_t)x % 8 || ng < 0 || ng > 2 || n1 < 0 || n1 > w->N || (n1 < w->N && !y2)) return -3;
  RxGArgs a = {{x, NULL, w->words, acc, cnt, w->scale, y, w->K, cpb, ca, cb}, y2, n1, ng, 0, 0, {{0}}};
  for (int i = 0; i < ng; i++) {
    if (!g[i].s || g[i].N < 1) return -3;   // 8-bit only: lin_small_q8's chain
    a.g[i] = g[i];
    a.nt += (g[i].N + 15) / 16;
    if (!i) a.t0 = a.nt;
  }
  const unsigned lds = (unsigned)cpb * 4, pk = a.nt ? (unsigned)(w->K / 128) * 256 * 4 : 0;   // the extra workgroups' chunk sums share the input's LDS
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tqd", "rxg", w->k, 0, cache);
  if (!f) return -3;
  return dev_launch(f, (unsigned)(w->N / 256 + a.nt), (unsigned)splits, 1, 256, 1, 1, lds > pk ? lds : pk, &a, sizeof a) ? -3 : 0;
}

typedef struct { tq_g16 t; void *y2; int ldy2, n1, ng, t0, nt; LinGroup g[2]; } G16GArgs;   // G16G

int op_tqd_group16(const uint16_t *x, int ldx, int M, const tqw *w, int n1, void *y, int ldy, void *y2, int ldy2, const LinGroup *g, int ng, void *part,
                   void *cnt, int splits, int max_splits, unsigned ca, unsigned cb) {
  const int cpb = tq_g16_split(M, w->N, w->K, w->k, &splits, max_splits);
  if (cpb < 0) return cpb;
  if ((uintptr_t)x % 8 || ldx % 4 || ng < 0 || ng > 2 || n1 < 0 || n1 > w->N || n1 % 256 || (n1 < w->N && !y2)) return -3;
  G16GArgs a = {{x, ldx, NULL, M, w->words, part, cnt, w->scale, y, ldy, w->K, cpb, ca, cb}, y2, ldy2, n1, ng, 0, 0, {{0}}};
  for (int i = 0; i < ng; i++) {
    if (!g[i].s || g[i].N < 1) return -3;
    a.g[i] = g[i];
    a.nt += (g[i].N + 15) / 16;
    if (!i) a.t0 = a.nt;
  }
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tqd", "g16g", w->k, 0, cache);
  if (!f) return -3;
  return dev_launch(f, (unsigned)(w->N / 256 + a.nt), (unsigned)splits, 1, 256, 1, 1, a.nt ? (unsigned)(w->K / 128) * 256 * 4 : 0, &a, sizeof a) ? -3
                                                                                                                                         : splits;
}

int op_tqd_post(const uint16_t *x, const tqw *w, void *y, uint16_t *st, const uint16_t *inj, void *acc, void *cnt, int splits, unsigned ca, unsigned cb) {
  const int cpb = tq_rx_split(w->K, w->k, &splits);
  if (cpb < 0) return cpb;
  if ((uintptr_t)x % 8 || !st || !inj) return -3;
  RxPArgs a = {{x, NULL, w->words, acc, cnt, w->scale, y, w->K, cpb, ca, cb}, st, inj, w->N};
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tqd", "rxp", w->k, 0, cache);
  if (!f) return -3;
  return dev_launch(f, (unsigned)(w->N / 256), (unsigned)splits, 1, 256, 1, 1, (unsigned)cpb * 4, &a, sizeof a) ? -3 : 0;
}
