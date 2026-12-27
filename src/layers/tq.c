// Trellis ("tq") weight launchers (layers/kernels/tq_*.hip, rotq.hip, mm_i8.hip): the embedding lookup, the M = 1 GEMV and M = 2..16 GEMM of decode and
// drafted verification, and the prefill path (the weights decoded to int8 a chunk, the input rotated and quantised, the int8 GEMM). Each checks what its
// kernel cannot take and returns a negative code for it (never a fallback). The argument structs mirror the kernels' by-value arguments, field for field.
#include "tq.h"

#include <stdio.h>
#include <stdlib.h>

#include "dev.h"

typedef struct {
  const long *ids; const int *words; const uint16_t *gs; const float *h; uint16_t *out;
  long V;
  int T, H, NW, k, L;
  unsigned ca, cb;
} TEArgs;   // mirrors the kernel's argument struct (kernels/tq_embed.hip)

int op_tq_embed(const int64_t *ids, const int32_t *words, const uint16_t *gs, const float *h, uint16_t *out, long V, int T,
                int H, int NW, int k, int L, unsigned ca, unsigned cb) {
  if (T < 0 || H % 128 || NW % 8 || k < 1 || L < 1 || L > 16) return -1;
  if (T == 0) return 0;
  DEV_KERNEL(f, "tq_embed", "tq_embed", -2);
  TEArgs a = {(const long *)ids, words, gs, h, out, V, T, H, NW, k, L, ca, cb};
  return dev_launch(f, (unsigned)(T + 15) / 16, (unsigned)H / 128, 1, 128, 1, 1, 0, &a, sizeof a) ? -2 : 0;
}

typedef struct { TEArgs t; long ldo; int hc; } TEHArgs;

int op_tq_embed_hc(const int32_t *ids, const int32_t *words, const uint16_t *gs, const float *h, uint16_t *out, long ldo, int hc, long V, int T,
                   int H, int NW, int k, int L, unsigned ca, unsigned cb) {
  if (T < 0 || H % 128 || NW % 8 || k < 1 || L < 1 || L > 16 || hc < 1 || ldo < (long)hc * H) return -1;
  if (T == 0) return 0;
  DEV_KERNEL(f, "tq_embed", "tq_embed_hc", -2);
  TEHArgs a = {{(const long *)ids, words, gs, h, out, V, T, H, NW, k, L, ca, cb}, ldo, hc};
  return dev_launch(f, (unsigned)(T + 15) / 16, (unsigned)H / 128, 1, 128, 1, 1, 0, &a, sizeof a) ? -2 : 0;
}

typedef struct {
  const int *words;
  int8_t *out;
  long K;
  unsigned ca, cb;
  int nb, k, L, NW;
} TDArgs;

int op_tq_dequant(const int32_t *words, int8_t *out, long K, unsigned ca, unsigned cb, int nb, int k, int L) {
  if (nb <= 0 || K <= 0) return 0;
  if (k < 1 || L < 1 || L > 32) return -1;
  if (K % 128) return -2;
  DEV_KERNEL(f, "tq_dequant", "tq_dequant", -3);
  TDArgs a = {words, out, K, ca, cb, nb, k, L, 8 * k};
  return dev_launch(f, (unsigned)((K + 63) / 64), (unsigned)nb, 1, 256, 1, 1, (unsigned)(16 * 8 * k) * 4, &a, sizeof a)
             ? -3 : 0;
}

typedef struct {
  const int8_t *a, *b;
  const float *sa, *r;
  void *o;
  int M, N, K, ldo;
} MMArgs;

int op_mm_i8(const int8_t *a, const int8_t *b, const float *sa, const float *r, void *o, int M, int N, int K, int ldo) {
  if (K % 128 || N % 256 || ldo % 8) return -1;
  if (M == 0) return 0;
  DEV_KERNEL(f, "mm_i8", "mm_i8", -3);
  MMArgs p = {a, b, sa, r, o, M, N, K, ldo};
  return dev_launch(f, (unsigned)(((M + 127) / 128) * (N / 256)), 1, 1, 256, 1, 1, 0, &p, sizeof p) ? -3 : 0;
}

int op_mm_i8_silu(const int8_t *a, const int8_t *b, const float *sa, const float *r, void *o, int M, int N, int K, int ldo) {
  if (K % 128 || N % 256 || ldo % 8) return -1;
  if (M == 0) return 0;
  DEV_KERNEL(f, "mm_i8", "mm_i8_silu", -3);
  MMArgs p = {a, b, sa, r, o, M, N, K, ldo};
  return dev_launch(f, (unsigned)(((M + 127) / 128) * (N / 256)), 1, 1, 256, 1, 1, 0, &p, sizeof p) ? -3 : 0;
}

typedef struct {
  const uint16_t *x;
  long stride_xm;
  const float *d;
  float hs;
  int8_t *q;
  float *sc;
  int K;
  const uint16_t *z;
  long stride_zm;
  int zgrp, zgst;
  const uint16_t *nw;
  float eps;
  uint16_t *rout, *xno;
} RQArgs;

int op_rotq(const uint16_t *x, long stride_xm, const float *d, float hs, int8_t *q, float *sc, int M, int K, const uint16_t *z,
            long stride_zm, int zgrp, int zgst, int gm, const uint16_t *nw, float eps, uint16_t *rout, uint16_t *xno) {
  if (K % 128 != 0 || M <= 0) return -1;
  if (z && (zgrp % 4 || zgst % 4 || zgrp <= 0 || stride_zm % 4 || (uintptr_t)z % 8)) return -4;
  if (gm == 3 && (!z || !nw || !rout || (uintptr_t)nw % 8 || (uintptr_t)rout % 8 || (uintptr_t)xno % 8)) return -5;
  if (gm == 4 && (!z || !nw || (uintptr_t)nw % 8)) return -5;
  static const int NBW[] = {2, 4, 6, 17, 33};   // the models' K (2048 ... 17408; the drafters' fc 25600, Glimmer's 33280), and the largest
  const int nbw = (K / 128 + 7) / 8;
  int ni = -1;
  for (int i = 0; i < 5; i++)
    if (nbw <= NBW[i]) { ni = i; break; }
  if (ni < 0) return -2;   // K > 33792
  const int mode = !z ? 0 : gm == 5 ? 5 : gm == 4 ? 4 : gm == 3 ? 3 : gm == 2 ? 2 : 1;
  static dev_fn *f[5][6];
  if (!f[ni][mode]) {
    char name[32];
    snprintf(name, sizeof name, "rotq_%d_%d", NBW[ni], mode);
    if (!(f[ni][mode] = dev_kernel("rotq", name))) return -3;
  }
  RQArgs a = {x, stride_xm, d, hs, q, sc, K, z, stride_zm, zgrp, zgst, nw, eps, rout, xno};
  return dev_launch(f[ni][mode], (unsigned)M, 1, 1, 256, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}

// ---- tq_gemv: the M = 1 kernel (rx) and the M = 2..16 kernel (g16)
#define RX_MAXC 4352   // the M = 1 kernel's largest K-slice (its LDS input row)

dev_fn *tq_kernel(const char *module, const char *fam, int kb, int mode, dev_fn *cache[TQ_NKB][6]) {
  dev_fn **f = &cache[kb - TQ_KB0][mode];
  if (!*f) {
    char name[32];
    snprintf(name, sizeof name, "%s_%d_%d", fam, kb, mode);
    *f = dev_kernel(module, name);
  }
  return *f;
}

int tq_rx_split(int K, int kb, int *splits) {
  if (kb < TQ_KB0 || kb >= TQ_KB0 + TQ_NKB) return -1;
  const int nkb = K / 128;
  int bpb = (nkb + *splits - 1) / *splits;   // 128-blocks per workgroup
  while (bpb * 128 > RX_MAXC) --bpb;
  if (bpb < 1 || K % 128) return -2;
  *splits = (nkb + bpb - 1) / bpb;
  if (*splits > 32) return -4;   // the workspace holds 32 slices of partials
  return bpb * 128;
}

int tq_g16_split(int M, int N, int K, int kb, int *splits, int max_splits) {
  if (kb < TQ_KB0 || kb >= TQ_KB0 + TQ_NKB) return -1;
  if (M < 1 || M > 16 || K % 128 || N % 256) return -2;
  const int nkb = K / 128;
  const int bpb = (nkb + *splits - 1) / *splits;   // 128-blocks per workgroup
  *splits = (nkb + bpb - 1) / bpb;
  if (*splits > max_splits) return -4;
  return bpb * 128;
}

int op_tq_gemv(const void *x, const void *dsg, const void *words, const void *scale, void *acc, void *cnt, void *y, int N, int K, int kb,
               int splits, unsigned ca, unsigned cb, int silu) {
  const int cpb = tq_rx_split(K, kb, &splits);
  if (cpb < 0) return cpb;
  const int reg = ((uintptr_t)x % 8 == 0) && ((uintptr_t)dsg % 16 == 0);
  if (silu && !reg) return -3;
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tq_gemv", "rx", kb, silu ? 2 : reg, cache);
  if (!f) return -3;
  tq_rx a = {x, dsg, words, acc, cnt, scale, y, K, cpb, ca, cb};
  return dev_launch(f, (unsigned)(N / 256), (unsigned)splits, 1, 256, 1, 1, (unsigned)cpb * 4, &a, sizeof a) ? -3 : 0;
}

// Two rows in the M = 1 kernel's own loop (rxm2): the weights are decoded once and each row has its own dot products, so a row is the M = 1 kernel's bits. The 2-16 row
// WMMA kernel (g16q) is the same bits but writes every decoded weight to LDS: its cost is flat in the rows, which makes a 2-row step 8 % dearer than this one
// (Muse-Glimmer, 4k, A/B at 210 W: 39.9 against 36.6 ms). At 3 and 4 rows rxm is 3 % and 12 % slower than g16q, so only the verify step's usual 2 rows take it.
// Returns -3 where the kernel cannot take the call (x or the signs not aligned for registers, the inputs not in LDS, the slices' partials not in the workspace):
// g16q then does.
#define RXM_LDS (48 * 1024)
static int gemv_2rows(const tq_work *ws, const void *x, long ldx, const void *dsg, const void *words, const void *scale, void *y, long ldy, int N, int K,
                      int kb, int splits, unsigned ca, unsigned cb) {
  const int M = 2;
  const int cpb = tq_rx_split(K, kb, &splits);
  if (cpb < 0) return cpb;
  if ((uintptr_t)x % 8 || ldx % 4 || (uintptr_t)dsg % 16 || (long)cpb * 4 * M > RXM_LDS || (long)splits * M * N > (long)ws->part_n) return -3;
  static dev_fn *cache[TQ_NKB][6];
  dev_fn *f = tq_kernel("tq_gemv", "rxm2", kb, 1, cache);
  if (!f) return -3;
  tq_rxm a = {{x, dsg, words, ws->part, ws->cnt, scale, y, K, cpb, ca, cb}, (int)ldx, (int)ldy};
  return dev_launch(f, (unsigned)(N / 256), (unsigned)splits, 1, 256, 1, 1, (unsigned)cpb * 4 * M, &a, sizeof a) ? -3 : 0;
}

// sq: the kernel of op_tq_lin (g16q), the M = 1 kernel's arithmetic
static int gemm16(int sq, const void *x, int ldx, const void *dsg, int M, const void *words, const void *scale, void *part, void *cnt, void *y,
                  int ldy, int N, int K, int kb, int splits, int max_splits, unsigned ca, unsigned cb, int silu) {
  const int cpb = tq_g16_split(M, N, K, kb, &splits, max_splits);
  if (cpb < 0) return cpb;
  if ((uintptr_t)x % 8 || ldx % 4 || (uintptr_t)dsg % 16) return -3;
  static dev_fn *cache[2][TQ_NKB][6];
  dev_fn *f = tq_kernel("tq_gemv", sq ? "g16q" : "g16", kb, silu ? 2 : 1, cache[sq]);
  if (!f) return -3;
  tq_g16 a = {x, ldx, dsg, M, words, part, cnt, scale, y, ldy, K, cpb, ca, cb};
  return dev_launch(f, (unsigned)(N / 256), (unsigned)splits, 1, 256, 1, 1, 0, &a, sizeof a) ? -100 : splits;
}

// g16q's rows from an input rotated and quantised once (tq_xq_pre, then g16p): every row block of g16q rotated all the tokens' input again, twice. The same
// bits as gemm16(1, ...). Returns the splits, -3 where it does not apply (nothing launched), -100 on a failed launch.
#define XQ_BLOCKS 48   // 128-column blocks a slice may have: tq_xq_pre keeps 6 a wave
// The pre-kernel is a launch of its own and saves the rotation the row blocks repeat, which grows with their number (N / 256) and the input's 128-column blocks: below this
// product it did not pay (Inkling's 2304-column linears: +0.9 % with it, 0 with the floor; Muse-Glimmer 3-8 rows -3 to -7 %, same at 0 and 300, less at 700)
#define XQ_MIN 300
static int gemm16_pre(const tq_work *ws, const void *x, int ldx, const void *dsg, int M, const void *words, const void *scale, void *y, int ldy, int N, int K, int kb,
                      int splits, unsigned ca, unsigned cb) {
  const int max_splits = (int)(ws->part_n / (16L * N));
  const int cpb = tq_g16_split(M, N, K, kb, &splits, max_splits);
  if (cpb < 0 || cpb > XQ_BLOCKS * 128 || (uintptr_t)x % 8 || ldx % 4 || (uintptr_t)dsg % 16) return -3;
  if ((long)M * K > ws->xq_n || (long)M * splits > ws->sa_n) return -3;
  if ((N / 256) * (K / 128) < XQ_MIN) return -3;
  static dev_fn *pre, *cache[TQ_NKB][6];
  if (!pre) pre = dev_kernel("tq_gemv", "xq_pre");
  dev_fn *f = tq_kernel("tq_gemv", "g16p", kb, 1, cache);
  if (!pre || !f) return -3;
  struct { const void *x; int ldx; const void *dsg; int K, cpb; void *xq; void *xam; } pa = {x, ldx, dsg, K, cpb, ws->xq, ws->sa};
  if (dev_launch(pre, (unsigned)splits, (unsigned)M, 1, 256, 1, 1, 0, &pa, sizeof pa)) return -100;
  struct { tq_g16 g; const void *xq; const void *xam; int nsl; } a = {{x, ldx, dsg, M, words, ws->part, ws->cnt, scale, y, ldy, K, cpb, ca, cb}, ws->xq, ws->sa, splits};
  return dev_launch(f, (unsigned)(N / 256), (unsigned)splits, 1, 256, 1, 1, 0, &a, sizeof a) ? -100 : splits;
}

int op_tq_gemm16(const void *x, int ldx, const void *dsg, int M, const void *words, const void *scale, void *part, void *cnt, void *y,
                 int ldy, int N, int K, int kb, int splits, int max_splits, unsigned ca, unsigned cb, int silu) {
  return gemm16(0, x, ldx, dsg, M, words, scale, part, cnt, y, ldy, N, K, kb, splits, max_splits, ca, cb, silu);
}

// The K-slice counts are the engine's rule for the M = 1 GEMV, by the row blocks and the bits; the 2-16 row kernel takes the same slices, so a row's bits do not
// depend on how many rows come with it (a verify or batched row is its decode step). For 2 rows or more the workspace must hold them (part_n >= 16 N splits), else the call is
// refused, never sliced differently.
int op_tq_lin(const tq_work *ws, const void *x, long ldx, const void *dsg, const void *words, const void *scale, void *y, long ldy, int M, int N, int K, int kb,
              unsigned ca, unsigned cb) {
  const int nb = N / 256;
  if (M <= 16) {
    // one split for every row count: it sets the order the slices are summed in, and a verify row must equal its plain decode step bit for bit. At 4 bits or more a long K takes 6
    // (a narrow N) or 8 and a wide N 4: swept on Muse-Glimmer for the 16-row kernel and the GEMV together (a 4-row step -4.2 %, the 1-row step +1.4 %; 8 for the narrow N gave the
    // rows -4.6 % but the 1-row step -1 %)
    const int sp = nb <= 32 ? (kb >= 4 ? (K > 8192 ? 6 : 4) : 6) : K > 8192 ? (kb >= 4 ? 8 : 12) : kb >= 4 ? (nb <= 64 ? 6 : 4) : 8;
    if (M == 1) return op_tq_gemv(x, dsg, words, scale, ws->part, ws->cnt, y, N, K, kb, sp, ca, cb, 0);
    if (M == 2 && !gemv_2rows(ws, x, ldx, dsg, words, scale, y, ldy, N, K, kb, sp, ca, cb)) return 0;
    int rc = gemm16_pre(ws, x, (int)ldx, dsg, M, words, scale, y, (int)ldy, N, K, kb, sp, ca, cb);
    if (rc == -3) rc = gemm16(1, x, (int)ldx, dsg, M, words, scale, ws->part, ws->cnt, y, (int)ldy, N, K, kb, sp, (int)(ws->part_n / (16L * N)), ca, cb, 0);
    return rc > 0 ? 0 : rc;
  }
  int rc = op_rotq(x, ldx, dsg, 0.08838834764831845f, ws->xq, ws->sa, M, K, NULL, 0, 0, 0, 0, NULL, 0.f, NULL, NULL);
  if (!rc) rc = op_tq_dequant(words, ws->w8, K, ca, cb, nb, kb, 16);
  return rc ? rc : op_mm_i8(ws->xq, ws->w8, ws->sa, scale, y, M, N, K, (int)ldy);
}

// op_tq_lin of M > 16 rows whose input is formed by op_rotq's prologue (gm 1, 2 or 5 with the second input z), so the elementwise kernel and its round trip through memory go
// (prefill only: below that the GEMV kernels take the unformed input, and this returns -2).
int op_tq_lin_z(const tq_work *ws, const void *x, long ldx, const void *z, long ldz, int zgrp, int gm, const void *dsg, const void *words, const void *scale, void *y,
                long ldy, int M, int N, int K, int kb, unsigned ca, unsigned cb) {
  if (M <= 16) return -2;
  int rc = op_rotq(x, ldx, dsg, 0.08838834764831845f, ws->xq, ws->sa, M, K, z, ldz, zgrp, 0, gm, NULL, 0.f, NULL, NULL);
  if (!rc) rc = op_tq_dequant(words, ws->w8, K, ca, cb, N / 256, kb, 16);
  return rc ? rc : op_mm_i8(ws->xq, ws->w8, ws->sa, scale, y, M, N, K, (int)ldy);
}
