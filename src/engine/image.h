// A request's images, model-agnostic: a PNG or JPEG to the RGB the reference processor makes of it, and the resize onto a model's patch grid as its processor does it.
#ifndef IMAGE_H
#define IMAGE_H
#include <stddef.h>
#include <stdint.h>

#include "run.h"

#define IMAGE_MAX_SOURCE (64L << 20)   // pixels of a decoded source: a few bytes of a file can declare gigabytes

typedef struct { uint8_t *rgb; int w, h; } image;   // rgb [h][w][3], malloc'ed

// data: a whole PNG or JPEG file. EXIF orientation applied, transparency composited onto white, as the reference processor. 0, or -1 with a message.
int image_decode(const uint8_t *data, size_t n, image *out, char *err, size_t errn);
// url: "data:<type>;base64,<PNG or JPEG>"; any other URL is refused (the server fetches nothing)
int image_decode_url(const char *url, size_t n, image *out, char *err, size_t errn);
// A model's image processor (MODEL_IMAGE_PROC): how it picks the size and which filter resizes
enum { IMAGE_QWEN,      // smart_resize: the nearest multiples within the area limits; bicubic
       IMAGE_GLIMMER }; // at most max_pixels / factor^2 cells of factor x factor, the aspect closest to the image's; Lanczos
// The size a w x h image is resized to: sides multiples of `factor`, the area within the limits, the aspect kept. -1 for an aspect ratio above 200.
int image_fit(int proc, int w, int h, int factor, long min_pixels, long max_pixels, int *rw, int *rh);
// in resized to w x h: antialiased (the processor's filter) on bytes, horizontal then vertical in fixed point, bit for bit torchvision's on uint8. malloc'ed, or NULL.
uint8_t *image_resize(int proc, const image *in, int w, int h);
// An image of a request for run_set_images: url decoded and resized as the model's processor does (proc, factor, min and max pixels). gh, gw, hash and rgb (malloc'ed, the
// caller's) set; `at` is the caller's. 0, or -1 with a message.
int image_open(const char *url, size_t n, int proc, int factor, long min_pixels, long max_pixels, run_image *out, char *err, size_t errn);
#endif
