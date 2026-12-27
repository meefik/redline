// Weights on the device: every non-tokenizer, non-host tensor of the model's parts uploaded once into one allocation (no repack: the files'
// bytes are what the kernels read). Tensors are looked up by name; pointers are 4 KiB aligned.
#ifndef WEIGHTS_H
#define WEIGHTS_H
#include <stddef.h>

#include "red.h"
#include "lin.h"
#include "tq.h"

typedef struct {
  void *base;                     // device allocation holding the tensor region of every part, one after the other
  size_t first[RED_MAXPART];      // a part's file offset of its first uploaded byte
  size_t at[RED_MAXPART];         // where that byte is in the allocation
  size_t bytes;
  const red *r;
  float *signs[4];                // the signs of the input columns of the signed matrices, by width (weights_tq makes them on first use)
  int signs_k[4];
} weights;

// Uploads the parts' tensor data (not the tokenizer tensors) to the device. Returns 0, or -1 with a message in err.
int weights_load(weights *w, const red *r, char *err, size_t errn);
void weights_free(weights *w);
// Device pointer of tensor `e` (an entry of w->r), or of the named tensor (NULL if absent).
const void *weights_ptr(const weights *w, const red_ent *e);
const void *weights_named(const weights *w, const char *name, const red_ent **ent);
// The tensor named by fmt (printf), checked: its dtype (-1: any), first dimension (0: any) and element count (-1: any). NULL, with the reason in err, when it
// is missing or different.
const void *weights_get(const weights *w, char *err, size_t errn, int dtype, long n0, long numel, const char *fmt, ...)
    __attribute__((format(printf, 7, 8)));
// The trellis matrix `<stem>.tq_words` (int32 [N / 256][K][8 k], k = 3..6) and `<stem>.tq_scale` (f32 [N]) of N rows and K columns. 0, or -1 with the reason in err.
// The signs of the K input columns of the matrices flagged signed (RED_SIGNED), made by weights_load on the device (NULL: no such matrix); weights_tq puts them
// in t->dsg: mt19937 of rot_seed * 1000003 + K, one draw an entry, +1 for an odd one, which is what the quantiser's torch generator
// draws.
const float *weights_signs(const weights *w, int K);
int weights_tq(const weights *w, char *err, size_t errn, tqw *t, long N, long K, const char *fmt, ...) __attribute__((format(printf, 7, 8)));
// The 8-bit matrix `<stem>.q8` (uint8 codes [N][K]) and `<stem>.q8s` (f32 [N][K / 128]). 0, or -1 with the reason in err (t->w NULL).
int weights_q8(const weights *w, char *err, size_t errn, wt *t, long N, long K, const char *fmt, ...) __attribute__((format(printf, 7, 8)));
#endif
