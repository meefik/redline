// The vision tower of Qwen4 and Qwen3.8 (the same but for the merger's output width): one image's patches to its merged features, from vision.red
// (scripts/quantize.py, qwen_vision), and what an image does to a prompt's positions. The reference is transformers' Qwen3_5VisionModel and
// Qwen4ExpVisionModel, the same code. Host and device layouts follow it; the padding of the files (V_SHAPES) stays inside.
#ifndef VIT_QWEN_H
#define VIT_QWEN_H
#include <stddef.h>
#include <stdint.h>

#include "vit.h"
#include "run.h"
#include "weights.h"

#define VIS_DEPTH 27
#define VIS_H 1152             // width
#define VIS_HEADS VIT_HEADS
#define VIS_HEAD VIT_HEAD      // a head's columns as stored
#define VIS_HEAD_DIM 72        // ... of which the model's
#define VIS_QKV (VIS_HEADS * VIS_HEAD)
#define VIS_PROJ_ROWS 1280     // the rows of a 1152-row matrix as stored
#define VIS_MLP 4352           // 4304 as stored
#define VIS_MERGE (4 * VIS_H)
#define VIS_PATCH 1536         // 3 channels x 2 frames x 16 x 16
#define VIS_POS 48             // the position table's side

typedef struct {
  vit_shape shape;
  vit_block b[VIS_DEPTH];
  wt patch, m1, m2;
  const uint16_t *patch_b, *m1_b, *m2_b, *mn_w, *mn_b;
  const float *sign;           // [128] device: the signs of the rotation the matrices are coded in
  const uint16_t *pos;         // [48 * 48][1152] bf16, host memory
  int out;                     // the merger's output width: the text model's hidden size
} vision;

// The tower's tensors of a loaded model. 0, or -1 with the reason in err (no vision.red among the parts).
int vision_bind(vision *v, const red *r, const weights *w, int out_width, char *err, size_t errn);
// pixels [t h w][1536] in the processor's order (merge blocks of 2 x 2; h and w even) -> out [t h w / 4][v->out] bf16, device memory. 0, -1 for a grid it
// cannot take, -2 when the device fails. *scratch (if not NULL): the device bytes it allocated for the call.
int vision_forward(const vision *v, const float *pixels, int t, int h, int w, uint16_t *out, size_t *scratch);

// The processor's pixel_values of a resized image rgb [16h][16w][3] (h, w: patches, even): merge blocks of 2 x 2 in raster order, a patch [3][2 (the frame twice)][16][16],
// (v / 255 - 0.5) / 0.5. malloc'ed [h w][VIS_PATCH], or NULL.
float *vis_patches(const uint8_t *rgb, int h, int w);

// ---- an image in a prompt (a model's run.c)
// The (t, h, w) position of the token at p among the n images of its prompt (sorted by at): 1 inside an image, else 0 with all three p less the offset the images
// before it leave (an image takes gh gw tokens and max(gh, gw) positions). transformers' get_rope_index.
int vis_position(const run_image *img, int n, int p, int thw[3]);

// The M-RoPE rows of the chunk [S, S + M) of a prompt with n images. rope is the model's table [positions][dim] bf16 (dim = 64: cos, then sin; row p turns by p)
// with room for S + M - B rows from R0 on. rp [M] gets the row of each position: the plain one outside an image, else a mixed row put together behind R0 (interleaved
// M-RoPE: of the 32 frequencies, 1, 4, .. 31 turn by h, 2, 5, .. 29 by w, the rest by t), as row p - B. bp, if not NULL, gets the row of the first position of
// each block of 4 from B = S & ~3 (Qwen4's indexer: the carried tokens of its first block included); without it B = S. -1 when the device fails.
int vis_rope_rows(uint16_t *rope, int dim, int R0, const run_image *img, int n, int S, int M, int *rp, int *bp);

#endif
