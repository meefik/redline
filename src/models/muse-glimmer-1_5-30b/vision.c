#include "vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "dev.h"

#define EPS 1e-5f
#define HALF (VIS_HEAD_DIM / 2)   // RoPE rotates column i of a head with i + 48: 24 frequencies of the column, then 24 of the row

float *vis_patches(const uint8_t *rgb, int h, int w) {
  float *p = calloc((size_t)h * w * VIS_PATCH, sizeof *p);
  for (int row = 0; p && row < h; row++)
    for (int col = 0; col < w; col++) {
      float *o = p + ((size_t)row * w + col) * VIS_PATCH;
      for (int f = 0; f < 2; f++)
        for (int c = 0; c < 3; c++)
          for (int y = 0; y < 14; y++)
            for (int x = 0; x < 14; x++)
              *o++ = ((float)rgb[(((size_t)row * 14 + y) * w * 14 + (size_t)col * 14 + x) * 3 + c] / 255.f - 0.5f) / 0.5f;
    }
  return p;
}

int vision_bind(vision *v, const red *r, const weights *w, char *err, size_t errn) {
#define BF(p, n, ...) if (!(v->p = weights_get(w, err, errn, RED_BF16, n, n, __VA_ARGS__))) return -1
#define Q8(t, N, K, ...) if (weights_q8(w, err, errn, &v->t, N, K, __VA_ARGS__)) return -1
  const float *sign = weights_get(w, err, errn, RED_F32, 128, 128, "vision.rot_sign");
  if (!sign) return -1;
  v->shape = (vit_shape){.H = VIS_H, .rows = VIS_H, .mlp = VIS_MLP, .hd = VIS_HEAD_DIM, .gelu_exact = 1, .rot_qk = 1, .eps = EPS, .sign = sign};
  Q8(patch, VIS_H, VIS_PATCH, "vision.patch_embed");
  for (int l = 0; l < VIS_DEPTH; l++) {
    Q8(b[l].qkv, 3 * VIT_QKV, VIS_H, "vision.blocks.%d.attn.qkv", l);
    Q8(b[l].proj, VIS_H, VIT_QKV, "vision.blocks.%d.attn.proj", l);
    Q8(b[l].fc1, VIS_MLP, VIS_H, "vision.blocks.%d.mlp.fc1", l);
    Q8(b[l].fc2, VIS_H, VIS_MLP, "vision.blocks.%d.mlp.fc2", l);
    BF(b[l].qkv_b, 3 * VIT_QKV, "vision.blocks.%d.attn.qkv.bias", l);
    BF(b[l].proj_b, VIS_H, "vision.blocks.%d.attn.proj.bias", l);
    BF(b[l].fc1_b, VIS_MLP, "vision.blocks.%d.mlp.fc1.bias", l);
    BF(b[l].fc2_b, VIS_H, "vision.blocks.%d.mlp.fc2.bias", l);
    BF(b[l].n1_w, VIS_H, "vision.blocks.%d.norm1.weight", l);
    BF(b[l].n1_b, VIS_H, "vision.blocks.%d.norm1.bias", l);
    BF(b[l].n2_w, VIS_H, "vision.blocks.%d.norm2.weight", l);
    BF(b[l].n2_b, VIS_H, "vision.blocks.%d.norm2.bias", l);
  }
  BF(pre_w, VIS_H, "vision.ln_pre.weight");
  BF(pre_b, VIS_H, "vision.ln_pre.bias");
  BF(post_w, VIS_H, "vision.ln_post.weight");
  BF(post_b, VIS_H, "vision.ln_post.bias");
  Q8(a1, VIS_ADAPT, VIS_MERGE, "vision.adapter.fc1");
  Q8(a2, VIS_ADAPT, VIS_ADAPT, "vision.adapter.fc2");
  Q8(out, VIS_OUT, VIS_ADAPT, "vision.projection");
#undef BF
#undef Q8
  const red_ent *e = red_find(r, "vision.pos_embed.weight");
  if (!e || e->dtype != RED_BF16 || red_numel(e) != (uint64_t)VIS_POS * VIS_POS * VIS_H) {
    snprintf(err, errn, "weights: vision.pos_embed.weight is %s", e ? "not of the expected type or shape" : "missing");
    return -1;
  }
  v->pos = red_data(r, e);
  return 0;
}

static float bf_float(uint16_t b) {
  const union { uint32_t u; float f; } x = {(uint32_t)b << 16};
  return x.f;
}
static uint16_t float_bf(float f) {   // round to nearest even
  const union { float f; uint32_t u; } x = {f};
  return (uint16_t)((x.u + 0x7fffu + ((x.u >> 16) & 1u)) >> 16);
}

// One patch's row of the position table: the reference samples the table (grid_sample: bilinear, corners not aligned, zeros outside) for a grid of w rows
// and h columns, not h x w, and gives patch n (raster) its n-th sample.
static void position(const vision *v, long n, int h, int w, uint16_t *pos) {
  const float y = ((float)(n / h) + 0.5f) * VIS_POS / (float)w - 0.5f, x = ((float)(n % h) + 0.5f) * VIS_POS / (float)h - 0.5f;
  const int y0 = (int)floorf(y), x0 = (int)floorf(x);
  float s[VIS_H] = {0};
  for (int j = 0; j < 4; j++) {
    const int r = y0 + j / 2, c = x0 + j % 2;
    if (r < 0 || r >= VIS_POS || c < 0 || c >= VIS_POS) continue;
    const float wt = (j / 2 ? y - (float)y0 : 1.f - (y - (float)y0)) * (j % 2 ? x - (float)x0 : 1.f - (x - (float)x0));
    const uint16_t *t = v->pos + (size_t)(r * VIS_POS + c) * VIS_H;
    for (int i = 0; i < VIS_H; i++) s[i] += bf_float(t[i]) * wt;
  }
  for (int i = 0; i < VIS_H; i++) pos[i] = float_bf(s[i]);
}

// ONCE: freed before the next stage allocates, so not part of the peak that *scratch reports
#define ONCE(p, bytes) do { if (!((p) = dev_alloc(bytes))) { rc = -2; goto done; } } while (0)
#define DEV(p, bytes) do { ONCE(p, bytes); total += (size_t)(bytes); } while (0)
#define TRY(call) do { if ((rc = (call))) goto done; } while (0)

int vision_forward(const vision *v, const float *pixels, int h, int w, uint16_t *out, size_t *scratch) {
  if (h < 2 || w < 2 || h % 2 || w % 2 || (long)h * w > (1 << 14)) return -1;
  const int N = h * w, M = N / 4, C = N < VIT_CHUNK ? N : VIT_CHUNK;
  const int nwy = (h + VIS_WIN - 1) / VIS_WIN, nwx = (w + VIS_WIN - 1) / VIS_WIN, nwin = nwy * nwx;
  int rc = 0;
  size_t total = 0;
  uint16_t *x = NULL, *in = NULL, *tmp = NULL, *dpos = NULL, *y1 = NULL, *y2 = NULL, *y3 = NULL;
  float *dcs = NULL;
  int *didx = NULL;
  uint16_t *hx = malloc((size_t)N * VIS_PATCH * 2), *hpos = malloc((size_t)N * VIS_H * 2);
  float *hcs = malloc((size_t)N * VIS_HEAD_DIM * sizeof *hcs);
  int *win = malloc((size_t)nwin * sizeof *win), *back = malloc((size_t)M * sizeof *back);
  if (!hx || !hpos || !hcs || !win || !back) { rc = -2; goto done; }

  // The patches lie window by window, and in a window as 2 x 2 blocks: the merge is a reshape. Only the windows care about the order; the merged rows go
  // back to raster order at the end (back[raster] = row).
  {
    long n = 0;
    for (int wy = 0; wy < nwy; wy++)
      for (int wx = 0; wx < nwx; wx++) {
        const int top = wy * VIS_WIN, left = wx * VIS_WIN, wh = h - top < VIS_WIN ? h - top : VIS_WIN, ww = w - left < VIS_WIN ? w - left : VIS_WIN;
        win[wy * nwx + wx] = wh * ww;
        for (int by = top; by < top + wh; by += 2)
          for (int bx = left; bx < left + ww; bx += 2) {
            back[(by / 2) * (w / 2) + bx / 2] = (int)(n / 4);
            for (int k = 0; k < 4; k++, n++) {
              const int row = by + k / 2, col = bx + k % 2;
              const long raster = (long)row * w + col;
              for (int c = 0; c < VIS_PATCH; c++) hx[n * VIS_PATCH + c] = float_bf(pixels[raster * VIS_PATCH + c]);
              position(v, raster, h, w, hpos + n * VIS_H);
              for (int i = 0; i < HALF; i++) {   // 2D RoPE, theta 10,000, positions from 1
                const float a = (float)(i < HALF / 2 ? col + 1 : row + 1) * powf(10000.f, -(float)(i % (HALF / 2)) / (HALF / 2));
                hcs[(n * HALF + i) * 2] = cosf(a);
                hcs[(n * HALF + i) * 2 + 1] = sinf(a);
              }
            }
          }
      }
  }

  DEV(x, (size_t)N * VIS_H * 2);
  DEV(dcs, (size_t)N * VIS_HEAD_DIM * sizeof *dcs);
  ONCE(in, (size_t)N * VIS_PATCH * 2);
  ONCE(tmp, (size_t)C * VIS_H * 2);
  ONCE(dpos, (size_t)N * VIS_H * 2);
  TRY(dev_upload(in, hx, (size_t)N * VIS_PATCH * 2) ? -2 : 0);
  TRY(dev_upload(dpos, hpos, (size_t)N * VIS_H * 2) ? -2 : 0);
  TRY(dev_upload(dcs, hcs, (size_t)N * VIS_HEAD_DIM * sizeof *dcs) ? -2 : 0);
  TRY(vit_embed(&v->shape, &v->patch, NULL, in, VIS_PATCH, dpos, N, tmp, x));
  TRY(op_vis_norm(x, v->pre_w, v->pre_b, x, N, VIS_H, EPS));
  TRY(dev_sync() ? -2 : 0);
  dev_free(in); dev_free(tmp); dev_free(dpos);
  in = tmp = dpos = NULL;

  {
    uint8_t windowed[VIS_DEPTH];
    for (int l = 0; l < VIS_DEPTH; l++) windowed[l] = l % 4 != 3 && l != VIS_DEPTH - 1;
    TRY(vit_blocks(&v->shape, v->b, VIS_DEPTH, x, dcs, N, win, nwin, windowed, &total));
  }
  TRY(op_vis_norm(x, v->post_w, v->post_b, x, N, VIS_H, EPS));

  // the merge (a reshape of four rows), the adapter's two linears with their GELUs, the projection and its weightless norm
  ONCE(y1, (size_t)M * VIS_ADAPT * 2);
  ONCE(y2, (size_t)M * VIS_ADAPT * 2);
  ONCE(y3, (size_t)M * VIS_OUT * 2);
  ONCE(didx, (size_t)M * sizeof *didx);
  TRY(dev_upload(didx, back, (size_t)M * sizeof *didx) ? -2 : 0);
  TRY(op_vis_rot(x, v->shape.sign, NULL, M, VIS_MERGE));
  for (int m = 0; m < M; m += VIT_CHUNK) {
    const int n = M - m < VIT_CHUNK ? M - m : VIT_CHUNK;
    uint16_t *a = y1 + (size_t)m * VIS_ADAPT, *b = y2 + (size_t)m * VIS_ADAPT;
    TRY(vit_lin(&v->a1, x + (size_t)m * VIS_MERGE, VIS_MERGE, VIS_ADAPT, n, a));
    TRY(op_vis_gelu(a, NULL, n, VIS_ADAPT, 1));
    TRY(op_vis_rot(a, v->shape.sign, NULL, n, VIS_ADAPT));
    TRY(vit_lin(&v->a2, a, VIS_ADAPT, VIS_ADAPT, n, b));
    TRY(op_vis_gelu(b, NULL, n, VIS_ADAPT, 1));
    TRY(op_vis_rot(b, v->shape.sign, NULL, n, VIS_ADAPT));
    TRY(vit_lin(&v->out, b, VIS_ADAPT, VIS_OUT, n, y3 + (size_t)m * VIS_OUT));
  }
  TRY(op_vis_norm(y3, NULL, NULL, y3, M, VIS_OUT, EPS));
  TRY(op_vis_gather(y3, didx, out, M, VIS_OUT));
  TRY(dev_sync() ? -2 : 0);
done:
  if (rc) dev_sync();
  if (scratch) *scratch = total;
  dev_free(x); dev_free(in); dev_free(tmp); dev_free(dpos); dev_free(dcs); dev_free(y1); dev_free(y2); dev_free(y3); dev_free(didx);
  free(hx); free(hpos); free(hcs); free(win); free(back);
  return rc;
}
