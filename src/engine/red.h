// .red weights container (format version 3: the model's tensors and the tokenizer, written by the packer that builds the published models).
// The header names the model the file holds (MODEL_RED_ID, engine/model_api.h); an engine built for another model refuses it.
// A model is one .red file or a directory of them (its parts: weights, n-gram table, drafter), so variants of the weights share the
// other parts' files (symlinks) and their page cache. Each part is mmap'ed and validated once; tensors are looked up by name across
// the parts (a name in two parts is an error) and used in place.
#ifndef RED_H
#define RED_H
#include <stddef.h>
#include <stdint.h>

enum { RED_U8, RED_BF16, RED_F32, RED_I32, RED_F8E4M3, RED_I64 };
#define RED_SIGNED (1u << 8)   // flags: signed rotation on a `.tq_words` tensor; bits 0-7 are the rank
#define RED_HOST (1u << 9)     // flags: stays in the mapped file, never uploaded (Qwen4's 41 GB n-gram table); stored after every device tensor

typedef struct {
  char name[88];
  uint32_t dtype, flags;
  uint64_t shape[4];
  uint64_t off, nbytes;
} red_ent;

#define RED_MAXPART 8

typedef struct {
  const uint8_t *base;
  int fd;   // kept open for the weights upload's preads
  size_t size;
  uint32_t n;
  const red_ent *ent;
} red_part;

typedef struct {
  red_part part[RED_MAXPART];
  int np;
  uint32_t mad[2];   // the header constants, equal in every part (each is checked against the engine's)
  uint16_t L, T, block, seed, group, model;
} red;

// `path`: a .red file, or a directory whose *.red files are the parts.
int red_open(red *r, const char *path, char *err, size_t errn);
void red_close(red *r);
const red_ent *red_find(const red *r, const char *name);
int red_part_of(const red *r, const red_ent *e);   // the part whose table holds e
static inline const void *red_data(const red *r, const red_ent *e) { return r->part[red_part_of(r, e)].base + e->off; }
static inline uint64_t red_numel(const red_ent *e) {
  uint64_t n = 1;
  for (unsigned i = 0; i < (e->flags & 0xff); i++) n *= e->shape[i];
  return n;
}

#endif
