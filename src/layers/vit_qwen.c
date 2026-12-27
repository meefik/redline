#include "vit_qwen.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "dev.h"

#define EPS 1e-6f

float *vis_patches(const uint8_t *rgb, int h, int w) {
  float *p = malloc((size_t)h * w * VIS_PATCH * sizeof *p), *o = p;
  for (int by = 0; p && by < h / 2; by++)
    for (int bx = 0; bx < w / 2; bx++)
      for (int k = 0; k < 4; k++)
        for (int c = 0; c < 3; c++)
          for (int f = 0; f < 2; f++)
            for (int y = 0; y < 16; y++)
              for (int x = 0; x < 16; x++)
                *o++ = ((float)rgb[(((size_t)(2 * by + k / 2) * 16 + y) * w * 16 + (size_t)(2 * bx + k % 2) * 16 + x) * 3 + c] / 255.f - 0.5f) / 0.5f;
  return p;
}
int vis_position(const run_image *img, int n, int p, int thw[3]) {
  int delta = 0;
  for (int i = 0; i < n && p >= img[i].at; i++) {
    const run_image *m = &img[i];
    const int len = m->gh * m->gw, j = p - m->at;
    if (j < len) {
      thw[0] = m->at - delta, thw[1] = thw[0] + j / m->gw, thw[2] = thw[0] + j % m->gw;
      return 1;
    }
    delta += len - (m->gh > m->gw ? m->gh : m->gw);
  }
  thw[0] = thw[1] = thw[2] = p - delta;
  return 0;
}
int vis_rope_rows(uint16_t *rope, int dim, int R0, const run_image *img, int n, int S, int M, int *rp, int *bp) {
  const int B = bp ? S & ~3 : S, len = S + M - B, half = dim / 2;
  int lo = INT32_MAX, hi = 0, thw[3];
  for (int p = B; p < S + M; p++) {
    const int in = vis_position(img, n, p, thw), row = in ? R0 + p - B : thw[0];
    if (p >= S) rp[p - S] = row;
    if (bp && !((p - B) % 4)) bp[(p - B) / 4] = row;
    for (int a = 0; in && a < 3; a++) lo = thw[a] < lo ? thw[a] : lo, hi = thw[a] > hi ? thw[a] : hi;
  }
  if (bp && (S + M) % 4 == 0) bp[len / 4] = 0;   // uploaded, never read
  if (lo > hi) return 0;
  uint16_t *tab = malloc((size_t)(hi - lo + 1) * dim * 2), *mix = calloc((size_t)len * dim, 2);
  int rc = !tab || !mix || dev_download(tab, rope + (size_t)lo * dim, (size_t)(hi - lo + 1) * dim * 2);
  for (int p = B; !rc && p < S + M; p++) {
    if (!vis_position(img, n, p, thw)) continue;
    for (int i = 0; i < half; i++) {
      const int axis = i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0;
      for (int c = i; c < dim; c += half)   // cos, then sin
        mix[(size_t)(p - B) * dim + c] = tab[(size_t)(thw[axis] - lo) * dim + c];
    }
  }
  rc = rc || dev_upload(rope + (size_t)R0 * dim, mix, (size_t)len * dim * 2);
  free(tab);
  free(mix);
  return rc ? -1 : 0;
}

int vision_bind(vision *v, const red *r, const weights *w, int out_width, char *err, size_t errn) {
  v->out = out_width;
#define BF(p, n, ...) if (!(v->p = weights_get(w, err, errn, RED_BF16, n, n, __VA_ARGS__))) return -1
#define Q8(t, N, K, ...) if (weights_q8(w, err, errn, &v->t, N, K, __VA_ARGS__)) return -1
  // an unrotated vision.red has no signs, and is refused here
  if (!(v->sign = weights_get(w, err, errn, RED_F32, 128, 128, "vision.rot_sign"))) return -1;
  Q8(patch, VIS_PROJ_ROWS, VIS_PATCH, "vision.patch_embed.proj");
  BF(patch_b, VIS_PROJ_ROWS, "vision.patch_embed.proj.bias");
  for (int l = 0; l < VIS_DEPTH; l++) {
    Q8(b[l].qkv, 3 * VIS_QKV, VIS_H, "vision.blocks.%d.attn.qkv", l);
    Q8(b[l].proj, VIS_PROJ_ROWS, VIS_QKV, "vision.blocks.%d.attn.proj", l);
    Q8(b[l].fc1, VIS_MLP, VIS_H, "vision.blocks.%d.mlp.linear_fc1", l);
    Q8(b[l].fc2, VIS_PROJ_ROWS, VIS_MLP, "vision.blocks.%d.mlp.linear_fc2", l);
    BF(b[l].qkv_b, 3 * VIS_QKV, "vision.blocks.%d.attn.qkv.bias", l);
    BF(b[l].proj_b, VIS_PROJ_ROWS, "vision.blocks.%d.attn.proj.bias", l);
    BF(b[l].fc1_b, VIS_MLP, "vision.blocks.%d.mlp.linear_fc1.bias", l);
    BF(b[l].fc2_b, VIS_PROJ_ROWS, "vision.blocks.%d.mlp.linear_fc2.bias", l);
    BF(b[l].n1_w, VIS_H, "vision.blocks.%d.norm1.weight", l);
    BF(b[l].n1_b, VIS_H, "vision.blocks.%d.norm1.bias", l);
    BF(b[l].n2_w, VIS_H, "vision.blocks.%d.norm2.weight", l);
    BF(b[l].n2_b, VIS_H, "vision.blocks.%d.norm2.bias", l);
  }
  Q8(m1, VIS_MERGE, VIS_MERGE, "vision.merger.linear_fc1");
  Q8(m2, v->out, VIS_MERGE, "vision.merger.linear_fc2");
  BF(m1_b, VIS_MERGE, "vision.merger.linear_fc1.bias");
  BF(m2_b, v->out, "vision.merger.linear_fc2.bias");
  BF(mn_w, VIS_H, "vision.merger.norm.weight");
  BF(mn_b, VIS_H, "vision.merger.norm.bias");
#undef BF
#undef Q8
  const red_ent *e = red_find(r, "vision.pos_embed.weight");
  if (!e || e->dtype != RED_BF16 || red_numel(e) != (uint64_t)VIS_POS * VIS_POS * VIS_H) {
    snprintf(err, errn, "weights: vision.pos_embed.weight is %s", e ? "not of the expected type or shape" : "missing");
    return -1;
  }
  v->pos = red_data(r, e);
  v->shape = (vit_shape){.H = VIS_H, .rows = VIS_PROJ_ROWS, .mlp = VIS_MLP, .hd = VIS_HEAD_DIM, .gelu_exact = 0, .eps = EPS, .sign = v->sign};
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

// What the host makes of a grid: per patch (in merge-block order) the position table resampled to the grid (bilinear, corners aligned) and the cos / sin
// of its 2D RoPE angles (theta 10,000; 18 frequencies for the row, then 18 for the column).
static void positions(const vision *v, int t, int h, int w, uint16_t *pos, float *cs) {
  long n = 0;
  for (int f = 0; f < t; f++)
    for (int by = 0; by < h / 2; by++)
      for (int bx = 0; bx < w / 2; bx++)
        for (int k = 0; k < 4; k++, n++) {
          const int row = 2 * by + k / 2, col = 2 * bx + k % 2;
          const float y = h > 1 ? (float)row * (VIS_POS - 1) / (float)(h - 1) : 0.f, x = w > 1 ? (float)col * (VIS_POS - 1) / (float)(w - 1) : 0.f;
          const int y0 = (int)y, x0 = (int)x, y1 = y0 + 1 < VIS_POS ? y0 + 1 : y0, x1 = x0 + 1 < VIS_POS ? x0 + 1 : x0;
          const float fy = y - (float)y0, fx = x - (float)x0;
          const float wt4[4] = {(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
          const int at[4] = {y0 * VIS_POS + x0, y0 * VIS_POS + x1, y1 * VIS_POS + x0, y1 * VIS_POS + x1};
          for (int c = 0; c < VIS_H; c++) {
            float s = 0.f;
            for (int j = 0; j < 4; j++) s += bf_float(v->pos[(long)at[j] * VIS_H + c]) * wt4[j];
            pos[n * VIS_H + c] = float_bf(s);
          }
          for (int i = 0; i < 36; i++) {
            const float a = (float)(i < 18 ? row : col) * powf(10000.f, -(float)(i % 18) / 18.f);
            cs[(n * 36 + i) * 2] = cosf(a);
            cs[(n * 36 + i) * 2 + 1] = sinf(a);
          }
        }
}

#define TRY(call) do { if ((rc = (call))) goto done; } while (0)
#define DEV(p, bytes) do { if (!((p) = dev_alloc(bytes))) { rc = -2; goto done; } total += (size_t)(bytes); } while (0)

// ONCE: freed before the next stage allocates, so not part of the peak that *scratch reports
#define ONCE(p, bytes) do { if (!((p) = dev_alloc(bytes))) { rc = -2; goto done; } } while (0)

int vision_forward(const vision *v, const float *pixels, int t, int h, int w, uint16_t *out, size_t *scratch) {
  const long n = (long)t * h * w;
  if (t < 1 || h < 2 || w < 2 || h % 2 || w % 2 || n > (1 << 16)) return -1;
  const int N = (int)n, C = N < VIT_CHUNK ? N : VIT_CHUNK;
  int rc = 0;
  size_t total = 0;
  uint16_t *x = NULL, *in = NULL, *tmp = NULL, *dpos = NULL, *xn = NULL, *y1 = NULL, *y2 = NULL;
  float *dcs = NULL;
  uint16_t *hx = malloc((size_t)N * VIS_PATCH * 2), *hpos = malloc((size_t)N * VIS_H * 2);
  float *hcs = malloc((size_t)N * 72 * sizeof *hcs);
  if (!hx || !hpos || !hcs) { rc = -2; goto done; }
  for (long i = 0; i < (long)N * VIS_PATCH; i++) hx[i] = float_bf(pixels[i]);
  positions(v, t, h, w, hpos, hcs);

  DEV(x, (size_t)N * VIS_H * 2);
  ONCE(in, (size_t)N * VIS_PATCH * 2);
  ONCE(tmp, (size_t)C * VIS_PROJ_ROWS * 2);
  ONCE(dpos, (size_t)N * VIS_H * 2);
  DEV(dcs, (size_t)N * 72 * sizeof *dcs);
  TRY(dev_upload(dpos, hpos, (size_t)N * VIS_H * 2) ? -2 : 0);
  TRY(dev_upload(dcs, hcs, (size_t)N * 72 * sizeof *dcs) ? -2 : 0);
  // a second time on what the codes lost: the pixels' rounding alone moved the tower's output by 2-3 %
  TRY(dev_upload(in, hx, (size_t)N * VIS_PATCH * 2) ? -2 : 0);
  TRY(vit_embed(&v->shape, &v->patch, v->patch_b, in, VIS_PATCH, dpos, N, tmp, x));
  TRY(dev_sync() ? -2 : 0);
  dev_free(in); dev_free(tmp); dev_free(dpos);
  in = tmp = dpos = NULL;

  TRY(vit_blocks(&v->shape, v->b, VIS_DEPTH, x, dcs, N, NULL, 0, NULL, &total));

  // merger: four consecutive patches are a 2 x 2 block, so the concatenation is a reshape
  ONCE(xn, (size_t)N * VIS_H * 2);
  ONCE(y1, (size_t)(N / 4) * VIS_MERGE * 2);
  ONCE(y2, (size_t)(N / 4) * v->out * 2);
  TRY(op_vis_norm(x, v->mn_w, v->mn_b, xn, N, VIS_H, EPS));
  TRY(op_vis_rot(xn, v->shape.sign, NULL, N, VIS_H));
  {
    const int M = N / 4;
    TRY(vit_lin(&v->m1, xn, VIS_MERGE, VIS_MERGE, M, y1));
    TRY(op_vis_gelu(y1, v->m1_b, M, VIS_MERGE, 1));
    TRY(op_vis_rot(y1, v->shape.sign, NULL, M, VIS_MERGE));
    TRY(vit_lin(&v->m2, y1, VIS_MERGE, v->out, M, y2));
    TRY(op_vis_add(y2, v->m2_b, NULL, out, M, v->out, v->out));
  }
  TRY(dev_sync() ? -2 : 0);
done:
  if (rc) dev_sync();
  if (scratch) *scratch = total;
  dev_free(x); dev_free(in); dev_free(tmp); dev_free(dpos); dev_free(dcs); dev_free(xn); dev_free(y1); dev_free(y2);
  free(hx); free(hpos); free(hcs);
  return rc;
}
