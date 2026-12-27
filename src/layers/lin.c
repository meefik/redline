#include "lin.h"

#include "dev.h"

#define LAUNCH(f, gx, gy, gz, b, a) (dev_launch(f, (unsigned)(gx), (unsigned)(gy), (unsigned)(gz), b, 1, 1, 0, a, sizeof *(a)) ? -2 : 0)

#define LIN_BM 128
#define LIN_NT 256
static unsigned blocks(long n, int per) { return (unsigned)((n + per - 1) / per); }

// The 8-bit prefill path (kernels/lin.hip: lin_xq, then lin8_q8). x's codes go to one buffer allocated at the first such call and never moved:
// recorded graphs (a batched serve step past 16 rows) keep its address. Sized for a 2,048-row chunk at K = 10,240 (the widest input, the DFlash2
// drafter's fc); a larger M x K is rejected.
#define LIN8_BM 256   // 16 rows x 2 row tiles x 8 waves
#define LIN8_CUS 64   // the R9700's compute units
#define XQ_CAP (2048L * 10240)
typedef struct {
  const uint16_t *x;
  long ldx;
  int8_t *q;
  float *s;
  int M, K;
} XqArgs;
typedef struct {
  LinMultiArgs a;
  const int8_t *xq;
  const float *xs;
} Lin8Args;
static int8_t *xq_buf;
static float *xs_buf;

int op_lin_xq(int8_t **q, float **s) {
  // each on its own: a retry after the second one failed must not hand out a null scale buffer
  if ((!xq_buf && !(xq_buf = dev_alloc(XQ_CAP))) || (!xs_buf && !(xs_buf = dev_alloc(XQ_CAP / 128 * sizeof(float))))) return -2;
  *q = xq_buf;
  *s = xs_buf;
  return 0;
}

// The column tiles of every group at `width` columns a tile: sets each group's tile0, returns their number
static int lin8_tiles(LinMultiArgs *a, int width) {
  int tiles = 0;
  for (int i = 0; i < a->n; i++) {
    a->g[i].tile0 = tiles;
    tiles += (int)blocks(a->g[i].N, width);
  }
  return tiles;
}

static int lin8(LinMultiArgs *a) {
  if ((long)a->M * a->K > XQ_CAP) return -1;
  int8_t *q;
  float *s;
  if (op_lin_xq(&q, &s)) return -2;
  static dev_fn *fq, *fl[3];
  static const char *const name[3] = {"lin8_q8", "lin8_q8_1", "lin8_q8_s"};
  for (int i = 0; i < 3; i++)
    if (!fl[i] && !(fl[i] = dev_kernel("lin", name[i]))) return -2;
  if (!fq && !(fq = dev_kernel("lin", "lin_xq"))) return -2;
  const XqArgs xa = {a->x, a->ldx, xq_buf, xs_buf, a->M, a->K};
  const unsigned gb = blocks((long)a->M * (a->K / 128), 8);   // a wave a (row, chunk) group
  if (!a->xq_ready && LAUNCH(fq, gb + dev_slow_grid(gb, 256), 1, 1, 256, &xa)) return -2;
  // Too few blocks for the CUs: 128-row blocks, and below that 48-column ones too (kernels/lin.hip); each element's sums stay the same.
  int tiles = lin8_tiles(a, 96), v = 0;
  if ((long)blocks(a->M, LIN8_BM) * tiles < LIN8_CUS) v = 1;
  if ((long)blocks(a->M, LIN8_BM / 2) * tiles < LIN8_CUS) v = 2, tiles = lin8_tiles(a, 48);
  const unsigned rows = blocks(a->M, v ? LIN8_BM / 2 : LIN8_BM);
  tiles += dev_slow_grid((long)rows * tiles, 256);
  const Lin8Args la = {*a, xq_buf, xs_buf};
  return LAUNCH(fl[v], rows, tiles, 1, LIN_NT, &la);
}

int op_lin_multi(const LinMultiArgs *in) {
  if (in->M < 0 || in->K <= 0 || in->K % 64 || in->ldx < in->K || in->n < 1 || in->n > LIN_GROUPS) return -1;
  LinMultiArgs a = *in;
  int t128 = 0;
  const int q8 = a.g[0].s != NULL;
  if (q8 && a.K % 128) return -1;
  for (int i = 0; i < a.n; i++) {
    if (a.g[i].N <= 0 || a.g[i].ldw < a.K || a.g[i].ldy < a.g[i].N || (a.g[i].s != NULL) != q8) return -1;
    t128 += (int)blocks(a.g[i].N, 128);
  }
  if (!a.M) return 0;
  if (q8 && a.M > 16) return lin8(&a);
  const unsigned rows = a.M <= 16 ? 1 : blocks(a.M, LIN_BM);
  // the kernel's column tile: 16 for lin_small; lin_128 while its grid keeps 128 blocks or more (kernels/lin.hip), else lin's 96
  const int width = a.M <= 16 ? 16 : (long)rows * t128 >= 128 ? 128 : 96;
  int tiles = 0;
  for (int i = 0; i < a.n; i++) {
    a.g[i].tile0 = tiles;
    tiles += (int)blocks(a.g[i].N, width);
  }
  tiles += dev_slow_grid((long)rows * tiles, 256);   // a column tile past the last group computes nothing it stores
  static const char *const name[2][3] = {{"lin_small", "lin_128", "lin"}, {"lin_small_q8"}};   // 8-bit past 16 rows: lin8
  static dev_fn *fn[2][3];
  const int v = a.M <= 16 ? 0 : width == 128 ? 1 : 2;
  if (!fn[q8][v] && !(fn[q8][v] = dev_kernel("lin", name[q8][v]))) return -2;
  if (!v)   // decode: the K chunks spread over the 8 waves of a block, their sums meet in LDS
    return dev_launch(fn[q8][v], (unsigned)tiles, 1, 1, 256, 1, 1, (unsigned)blocks(a.K, 128) * 1024, &a, sizeof a) ? -2 : 0;
  return LAUNCH(fn[q8][v], rows, tiles, 1, LIN_NT, &a);
}

int op_lin(const LinArgs *a) {
  if (a->N <= 0 || a->ldw < a->K || a->ldy < a->N || a->M < 0) return -1;
  // the 8-bit path quantises its input in a buffer of XQ_CAP elements: a taller input goes in slices of rows (every row's result is independent of M)
  int mrows = a->M;
  if (a->s && a->K > 0 && (long)a->M * a->K > XQ_CAP) mrows = XQ_CAP / a->K > 0 ? (int)(XQ_CAP / a->K) : 1;
  for (int m0 = 0; m0 < a->M || !m0; m0 += mrows) {
    const int M = a->M - m0 < mrows ? a->M - m0 : mrows;
    const LinMultiArgs m = {a->x + (long)m0 * a->ldx, a->ldx, M, a->K, 1,
                            {{a->w, (char *)a->y + (long)m0 * a->ldy * (a->ybf16 ? 2 : 4), a->ldw, a->ldy, a->N, 0, a->ybf16, a->s}}, 0};
    const int rc = op_lin_multi(&m);
    if (rc) return rc;
    if (!mrows) break;
  }
  return 0;
}
