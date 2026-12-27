// The vision towers' shared part (vit.h).
#include "vit.h"

#include <math.h>
#include <stdlib.h>

#include "attn.h"
#include "dev.h"

static int rows(const char *kernel, dev_fn **f, int M, const void *args, size_t n) {
  if (M < 0) return -1;
  if (!M) return 0;
  if (!*f && !(*f = dev_kernel("vit", kernel))) return -2;
  return dev_launch(*f, (unsigned)(M + dev_slow_grid(M, 256)), 1, 1, 256, 1, 1, 0, args, n) ? -2 : 0;
}
// the argument structs mirror the kernels'
int op_vis_norm(const uint16_t *x, const uint16_t *w, const uint16_t *b, uint16_t *y, int M, int K, float eps) {
  static dev_fn *f;
  const struct { const uint16_t *x, *w, *b; uint16_t *y; int M, K; float eps; } a = {x, w, b, y, M, K, eps};
  return rows("vis_norm", &f, M, &a, sizeof a);
}
int op_vis_place(const uint16_t *x, uint16_t *y, int M, int K, int hc) {
  static dev_fn *f;
  const struct { const uint16_t *x; uint16_t *y; int M, K, hc; } a = {x, y, M, K, hc};
  return rows("vis_place", &f, M, &a, sizeof a);
}
int op_vis_rot(uint16_t *x, const float *sign, unsigned *amax, int M, int K) {
  static dev_fn *f;
  const struct { uint16_t *x; const float *sign; unsigned *amax; int M, K; } a = {x, sign, amax, M, K};
  return rows("vis_rot", &f, M, &a, sizeof a);
}
int op_vis_rest(uint16_t *x, int M, int K) {
  static dev_fn *f;
  const struct { uint16_t *x; int M, K; } a = {x, M, K};
  return rows("vis_rest", &f, M, &a, sizeof a);
}
int op_vis_add(const uint16_t *x, const uint16_t *b, const uint16_t *r, uint16_t *y, int M, int K, int ldx) {
  static dev_fn *f;
  const struct { const uint16_t *x, *b, *r; uint16_t *y; int M, K, ldx; } a = {x, b, r, y, M, K, ldx};
  return rows("vis_add", &f, M, &a, sizeof a);
}
int op_vis_gelu(uint16_t *x, const uint16_t *b, int M, int K, int exact) {
  static dev_fn *f;
  const struct { uint16_t *x; const uint16_t *b; int M, K, exact; } a = {x, b, M, K, exact};
  return rows("vis_gelu", &f, M, &a, sizeof a);
}
int op_vis_rope(uint16_t *x, const uint16_t *b, const float *cs, unsigned *amax, int M, int half) {
  static dev_fn *f;
  const struct { uint16_t *x; const uint16_t *b; const float *cs; unsigned *amax; int M, half; } a = {x, b, cs, amax, M, half};
  return rows("vis_rope", &f, M, &a, sizeof a);
}

int op_vis_gather(const uint16_t *x, const int *idx, uint16_t *y, int M, int K) {
  static dev_fn *f;
  const struct { const uint16_t *x; const int *idx; uint16_t *y; int M, K; } a = {x, idx, y, M, K};
  return rows("vis_gather", &f, M, &a, sizeof a);
}

int vit_lin(const wt *w, const uint16_t *x, int K, int rows, int M, uint16_t *y) {
  const LinArgs a = {x, w->w, y, K, K, rows, M, rows, K, 1, w->s};
  return op_lin(&a);
}

#define TRY(call) do { if ((rc = (call))) goto done; } while (0)
#define DEV(p, bytes) do { if (!((p) = dev_alloc(bytes))) { rc = -2; goto done; } *total += (size_t)(bytes); } while (0)

int vit_embed(const vit_shape *s, const wt *w, const uint16_t *bias, uint16_t *in, int K, const uint16_t *pos, int N, uint16_t *tmp, uint16_t *out) {
  int rc = 0;
  TRY(op_vis_rot(in, s->sign, NULL, N, K));
  for (int pass = 0; pass < 2; pass++) {
    if (pass) TRY(op_vis_rest(in, N, K));
    for (int m = 0; m < N; m += VIT_CHUNK) {
      const int M = N - m < VIT_CHUNK ? N - m : VIT_CHUNK;
      uint16_t *y = out + (long)m * s->H;
      TRY(vit_lin(w, in + (long)m * K, K, s->rows, M, tmp));
      TRY(pass ? op_vis_add(tmp, NULL, y, y, M, s->H, s->rows) : op_vis_add(tmp, bias, pos + (long)m * s->H, y, M, s->H, s->rows));
    }
  }
done:
  return rc ? -2 : 0;
}

int vit_blocks(const vit_shape *s, const vit_block *b, int depth, uint16_t *x, const float *cs, int N, const int *win, int nwin, const uint8_t *windowed, size_t *total) {
  const int H = s->H, C = N < VIT_CHUNK ? N : VIT_CHUNK, P = (N + 31) & ~31;
  int rc = 0, PW = 0, longest = 0;
  for (int i = 0; i < nwin; i++) longest = win[i] > longest ? win[i] : longest;
  PW = (longest + 31) & ~31;
  const long cache = (long)nwin * PW > P ? (long)nwin * PW : P;   // rows of the fp8 cache: a block of PW a window, or one of P
  uint16_t *xn = NULL, *q = NULL, *k = NULL, *val = NULL, *tmp = NULL, *wide = NULL;
  uint8_t *q8 = NULL, *kv = NULL;
  float *ds = NULL;
  unsigned *amax = NULL;
  int *idx = NULL, *hidx = NULL;
  DEV(xn, (size_t)N * H * 2);
  DEV(q, (size_t)N * VIT_QKV * 2);   // also the attention's output, once q is in fp8
  DEV(k, (size_t)N * VIT_QKV * 2);
  DEV(val, (size_t)N * VIT_QKV * 2);
  DEV(q8, (size_t)N * VIT_QKV);
  DEV(kv, (size_t)cache * 2 * VIT_QKV);
  DEV(tmp, (size_t)C * s->rows * 2);
  DEV(wide, (size_t)C * s->mlp * 2);
  DEV(ds, 3 * sizeof *ds);
  DEV(amax, 3 * sizeof *amax);
  // [0, N], N, block table 0 for all rows; then a window each: cumulative rows, rows, block table
  const int nidx = 4 + 3 * nwin + 1;
  DEV(idx, (size_t)nidx * sizeof *idx);
  if (!(hidx = malloc((size_t)nidx * sizeof *hidx))) { rc = -2; goto done; }
  hidx[0] = 0, hidx[1] = N, hidx[2] = N, hidx[3] = 0;
  int *cu = hidx + 4, *su = cu + nwin + 1, *bt = su + nwin;
  cu[0] = 0;
  for (int i = 0; i < nwin; i++) cu[i + 1] = cu[i] + win[i], su[i] = win[i], bt[i] = i;
  TRY(dev_upload(idx, hidx, (size_t)nidx * sizeof *idx) ? -2 : 0);
  const int *dcu = idx + 4, *dsu = dcu + nwin + 1, *dbt = dsu + nwin;

  for (int l = 0; l < depth; l++) {
    const vit_block *y = &b[l];
    const int w = windowed && windowed[l] && nwin > 0;
    TRY(op_vis_norm(x, y->n1_w, y->n1_b, xn, N, H, s->eps));
    TRY(op_vis_rot(xn, s->sign, NULL, N, H));
    uint16_t *const part[3] = {q, k, val};
    for (int m = 0; m < N; m += C) {
      const int M = N - m < C ? N - m : C;
      LinMultiArgs a = {.x = xn + (long)m * H, .ldx = H, .M = M, .K = H, .n = 3};
      for (int g = 0; g < 3; g++)
        a.g[g] = (LinGroup){.w = (const char *)y->qkv.w + (long)g * VIT_QKV * H, .y = part[g] + (long)m * VIT_QKV, .ldw = H, .ldy = VIT_QKV,
                            .N = VIT_QKV, .ybf16 = 1, .s = y->qkv.s + (long)g * VIT_QKV * (H / 128)};
      TRY(op_lin_multi(&a));
    }
    TRY(dev_memset(amax, 0, 3 * sizeof *amax) ? -2 : 0);
    for (int g = 0; g < 3; g++) TRY(op_vis_rope(part[g], y->qkv_b + g * VIT_QKV, g < 2 ? cs : NULL, amax + g, N, s->hd / 2));
    if (s->rot_qk) {   // the scales are the rotated values'
      TRY(dev_memset(amax, 0, 2 * sizeof *amax) ? -2 : 0);
      for (int g = 0; g < 2; g++) TRY(op_vis_rot(part[g], s->sign, amax + g, N, VIT_QKV));
    }
    // fp8 scales: each tensor's largest value at e4m3's largest
    unsigned am[3];
    float sc[3];
    TRY(dev_download(am, amax, sizeof am) ? -2 : 0);
    for (int g = 0; g < 3; g++) {
      const union { uint32_t u; float f; } u = {am[g]};
      sc[g] = u.f > 0.f ? u.f / 448.f : 1.f;
    }
    TRY(dev_upload(ds, sc, sizeof sc) ? -2 : 0);
    const long skb = (long)(w ? PW : P) * 2 * VIT_QKV;
    for (int i = 0; i < (w ? nwin : 1); i++) {   // a window's keys start their own block of the cache
      const long at = w ? cu[i] : 0;
      const KVStoreArgs st = {.q = q + at * VIT_QKV, .k = k + at * VIT_QKV, .v = val + at * VIT_QKV, .q8 = q8 + at * VIT_QKV, .kv = kv,
                              .bt = w ? dbt : idx + 3, .qs = ds, .ks = ds + 1, .vs = ds + 2, .skb = skb, .skn = 2 * VIT_QKV, .skh = 2 * VIT_HEAD,
                              .M = w ? win[i] : N, .pos0 = w ? i * PW : 0, .page = w ? PW : P, .hq = VIT_HEADS, .hk = VIT_HEADS, .d = VIT_HEAD};
      TRY(op_kv_store(&st));
    }
    const APArgs ap = {.q = q8, .sqt = VIT_QKV, .sqh = VIT_HEAD, .k = kv, .v = kv + VIT_HEAD, .skb = skb, .skn = 2 * VIT_QKV, .skh = 2 * VIT_HEAD,
                       .svb = skb, .svn = 2 * VIT_QKV, .svh = 2 * VIT_HEAD, .o = q, .sot = VIT_QKV, .soh = VIT_HEAD, .cu = w ? dcu : idx,
                       .su = w ? dsu : idx + 2, .bt = w ? dbt : idx + 3, .sbt = 1, .qs = ds, .ks = ds + 1, .vs = ds + 2,
                       .sm_scale = 1.f / sqrtf((float)s->hd), .gqa = 1, .page = w ? PW : P, .ntm = ((w ? longest : N) + 127) / 128, .full = 1};
    TRY(op_attn_prefill(&ap, VIT_HEADS, w ? nwin : 1, 8, 2, VIT_HEAD));
    TRY(op_vis_rot(q, s->sign, NULL, N, VIT_QKV));
    for (int m = 0; m < N; m += C) {
      const int M = N - m < C ? N - m : C;
      TRY(vit_lin(&y->proj, q + (long)m * VIT_QKV, VIT_QKV, s->rows, M, tmp));
      TRY(op_vis_add(tmp, y->proj_b, x + (long)m * H, x + (long)m * H, M, H, s->rows));
    }
    TRY(op_vis_norm(x, y->n2_w, y->n2_b, xn, N, H, s->eps));
    TRY(op_vis_rot(xn, s->sign, NULL, N, H));
    for (int m = 0; m < N; m += C) {
      const int M = N - m < C ? N - m : C;
      TRY(vit_lin(&y->fc1, xn + (long)m * H, H, s->mlp, M, wide));
      TRY(op_vis_gelu(wide, y->fc1_b, M, s->mlp, s->gelu_exact));
      TRY(op_vis_rot(wide, s->sign, NULL, M, s->mlp));
      TRY(vit_lin(&y->fc2, wide, s->mlp, s->rows, M, tmp));
      TRY(op_vis_add(tmp, y->fc2_b, x + (long)m * H, x + (long)m * H, M, H, s->rows));
    }
  }
done:
  if (rc) dev_sync();
  dev_free(xn); dev_free(q); dev_free(k); dev_free(val); dev_free(q8); dev_free(kv); dev_free(tmp); dev_free(wide); dev_free(ds); dev_free(amax); dev_free(idx);
  free(hidx);
  return rc ? -2 : 0;
}
