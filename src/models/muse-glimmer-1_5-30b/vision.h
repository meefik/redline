// Muse-Glimmer's vision tower: one image's patches to its image features, from vision.red (scripts/quantize.py, glimmer_vision). The blocks are layers/vit.c;
// the reference is transformers' MuseGlimmerVisionModel, adapter and projection.
#ifndef GLIMMER_VISION_H
#define GLIMMER_VISION_H
#include <stddef.h>
#include <stdint.h>

#include "red.h"
#include "vit.h"
#include "weights.h"

#define VIS_DEPTH 50           // blocks: 3 in 4 attend inside windows, the rest and the last to all
#define VIS_H 1536             // width
#define VIS_MLP 8960
#define VIS_HEAD_DIM 96        // a head's columns of the model (VIT_HEAD as stored)
#define VIS_PATCH 1280         // 2 frames x 3 channels x 14 x 14 = 1176, as stored
#define VIS_WIN 32             // a window's side in patches
#define VIS_MERGE (4 * VIS_H)
#define VIS_ADAPT 4096
#define VIS_OUT 6656           // the text model's width
#define VIS_POS 32             // the position table's side

typedef struct {
  vit_shape shape;
  vit_block b[VIS_DEPTH];
  wt patch, a1, a2, out;
  const uint16_t *pre_w, *pre_b, *post_w, *post_b;
  const uint16_t *pos;         // [32 * 32][1536] bf16, host memory
} vision;

// The tower's tensors of a loaded model. 0, or -1 with the reason in err.
int vision_bind(vision *v, const red *r, const weights *w, char *err, size_t errn);
// pixels [h w][VIS_PATCH] in raster order (vis_patches; h and w patches, even) -> out [h w / 4][VIS_OUT] bf16 in raster order, device memory. 0, -1 for a
// grid it cannot take, -2 when the device fails. *scratch (if not NULL): the device bytes it allocated for the call.
int vision_forward(const vision *v, const float *pixels, int h, int w, uint16_t *out, size_t *scratch);

// The processor's pixel_values of a resized image rgb [14h][14w][3], zeros behind its 1176 columns: a patch [2 (the frame twice)][3][14][14],
// (v / 255 - 0.5) / 0.5. malloc'ed [h w][VIS_PATCH], or NULL.
float *vis_patches(const uint8_t *rgb, int h, int w);
#endif
