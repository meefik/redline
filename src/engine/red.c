#define _GNU_SOURCE
#include "red.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "model_api.h"

#define ALIGN 4096u
#define HDR 64u

static int fail(char *err, size_t n, const char *what, const char *path) {
  snprintf(err, n, "%s: %s", path, what);
  return -1;
}

// One part: mapped and checked; its header constants go to r (every part's are checked against the engine's, so they agree).
static int part_open(red *r, const char *path, char *err, size_t errn) {
  if (r->np == RED_MAXPART) return fail(err, errn, "more than 8 parts in the directory", path);
  red_part *q = &r->part[r->np];
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return fail(err, errn, "cannot open weights file", path);
  struct stat st;
  if (fstat(fd, &st) || st.st_size < (off_t)HDR) {
    close(fd);
    return fail(err, errn, "file shorter than the header", path);
  }
  void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) {
    close(fd);
    return fail(err, errn, "mmap failed", path);
  }
  const uint8_t *b = p;
  q->base = b;
  q->fd = fd;
  q->size = (size_t)st.st_size;
  r->np++;   // mapped: red_close unmaps it from here on
  uint32_t ver, n;
  uint64_t toff, doff, size;
  memcpy(&ver, b + 8, 4);
  memcpy(&n, b + 12, 4);
  memcpy(&toff, b + 16, 8);
  memcpy(&doff, b + 24, 8);
  memcpy(&size, b + 32, 8);
  memcpy(r->mad, b + 40, 8);
  memcpy(&r->L, b + 48, 2);
  memcpy(&r->T, b + 50, 2);
  memcpy(&r->block, b + 52, 2);
  memcpy(&r->seed, b + 54, 2);
  uint16_t group;   // 0 in a part without a trellis embedding: r->group is the part that has one's
  memcpy(&group, b + 56, 2);
  if (group) r->group = group;
  memcpy(&r->model, b + 58, 2);
  const char *bad = NULL;
  if (memcmp(b, "REDLINE\0", 8) || ver != 3) bad = "not a version-3 .red file";   // 2 (no drafter) is no longer read
  else if (size != q->size) bad = "file size differs from the header";
  else if (r->model != MODEL_RED_ID) bad = "weights file is for another model than the one this engine was built for";
  else if (toff != HDR || doff % ALIGN || doff > size || toff + (uint64_t)n * sizeof(red_ent) > doff)
    bad = "bad table bounds";
  else if (r->mad[0] != MODEL_MAD0 || r->mad[1] != MODEL_MAD1 || r->L != MODEL_L || r->T != MODEL_T
           || r->block != MODEL_ROT_BLOCK || r->seed != MODEL_ROT_SEED || (group && group != MODEL_EMBED_GROUP))
    bad = "quantizer constants differ from the ones this engine was built for";
  if (bad) return fail(err, errn, bad, path);
  q->n = n;
  q->ent = (const red_ent *)(b + toff);
  uint64_t end = doff;
  for (uint32_t i = 0; i < n; i++) {
    const red_ent *e = &q->ent[i];
    if (memchr(e->name, 0, sizeof e->name) == NULL || e->dtype > RED_I64 || e->off % ALIGN || e->off < end
        || e->off > size || e->nbytes > size - e->off || (e->flags & 0xff) > 4 || (e->flags & ~(0xffu | RED_SIGNED | RED_HOST)))
      return fail(err, errn, "bad table entry", path);
    static const unsigned char ESIZE[] = {[RED_U8] = 1, [RED_BF16] = 2, [RED_F32] = 4, [RED_I32] = 4, [RED_F8E4M3] = 1, [RED_I64] = 8};
    uint64_t bytes = ESIZE[e->dtype];
    for (unsigned d = 0; d < (e->flags & 0xff); d++)
      if (__builtin_mul_overflow(bytes, e->shape[d], &bytes)) bytes = UINT64_MAX;
    if (bytes != e->nbytes) return fail(err, errn, "a tensor's bytes differ from its shape", path);   // a kernel would read past it
    for (int k = 0; k < r->np - 1; k++)
      for (uint32_t j = 0; j < r->part[k].n; j++)
        if (!strcmp(r->part[k].ent[j].name, e->name)) return fail(err, errn, "a tensor of this part is in another part too", path);
    end = e->off + e->nbytes;
  }
  return 0;
}

static int by_name(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

int red_open(red *r, const char *path, char *err, size_t errn) {
  memset(r, 0, sizeof *r);
  struct stat st;
  if (stat(path, &st) || !S_ISDIR(st.st_mode)) return part_open(r, path, err, errn) ? (red_close(r), -1) : 0;
  DIR *d = opendir(path);
  if (!d) return fail(err, errn, "cannot read the directory", path);
  char *names[RED_MAXPART + 1];
  int k = 0;
  for (struct dirent *e; k <= RED_MAXPART && (e = readdir(d));) {
    const size_t l = strlen(e->d_name);
    if (l > 4 && !strcmp(e->d_name + l - 4, ".red") && e->d_name[0] != '.' && (names[k] = strdup(e->d_name))) k++;
  }
  closedir(d);
  qsort(names, (size_t)k, sizeof *names, by_name);   // a fixed order, so a duplicate is reported the same way each time
  int rc = k ? 0 : fail(err, errn, "no .red files in the directory", path);
  char f[4200];
  for (int i = 0; i < k && !rc; i++) {
    snprintf(f, sizeof f, "%s/%s", path, names[i]);
    rc = part_open(r, f, err, errn);
  }
  // a reference part (ref.red) holds the expected numbers of one build of the weights: it names that build's meta.core_id, and another build is refused
  const red_ent *ref = rc ? NULL : red_find(r, "ref.core"), *core = ref ? red_find(r, "meta.core_id") : NULL;
  if (ref && (!core || ref->nbytes != 32 || core->nbytes != 32 || memcmp(red_data(r, ref), red_data(r, core), 32))) {
    for (int i = 0; i < k; i++)
      if (red_part_of(r, ref) == i) snprintf(f, sizeof f, "%s/%s", path, names[i]);
    rc = fail(err, errn, core ? "made for another build of the weights (its ref.core is not the core's meta.core_id)" : "a reference part, but the core has no meta.core_id", f);
  }
  for (int i = 0; i < k; i++) free(names[i]);
  if (rc) red_close(r);
  return rc;
}

void red_close(red *r) {
  for (int i = 0; i < r->np; i++) {
    munmap((void *)r->part[i].base, r->part[i].size);
    close(r->part[i].fd);
  }
  memset(r, 0, sizeof *r);
}

const red_ent *red_find(const red *r, const char *name) {
  // the table is sorted by name for tensors from safetensors, tokenizer tensors follow: a linear scan is fine (1.7k)
  for (int k = 0; k < r->np; k++)
    for (uint32_t i = 0; i < r->part[k].n; i++)
      if (!strcmp(r->part[k].ent[i].name, name)) return &r->part[k].ent[i];
  return NULL;
}

int red_part_of(const red *r, const red_ent *e) {
  for (int k = 0; k < r->np; k++)
    if (e >= r->part[k].ent && e < r->part[k].ent + r->part[k].n) return k;
  return 0;   // not reached for an entry red_find returned
}
