#define _GNU_SOURCE   // madvise
#include "ple.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22   // Linux 5.14
#endif
#define WARM_CHUNK ((size_t)256 << 20)

int ngram_rows(const int32_t *hist, int T, const int64_t mult[3], const int64_t size[NGRAM_HEADS], const int64_t off[NGRAM_HEADS], int32_t eos,
               int64_t *rows) {
  if (T < 0 || (T && (!hist || !rows)) || !mult || !size || !off) return -1;
  for (int j = 0; j < 3; j++)
    if (mult[j] <= 0) return -1;
  for (int h = 0; h < NGRAM_HEADS; h++)
    if (size[h] <= 0) return -1;
  for (int i = 0; i < T; i++) {
    const int64_t s[3] = {hist[2 + i], hist[1 + i], hist[1 + i] == eos ? eos : hist[i]};
    int64_t p[3];
    for (int j = 0; j < 3; j++) {
      if (s[j] < 0 || (s[j] && s[j] > INT64_MAX / mult[j])) return -1;
      p[j] = s[j] * mult[j];
    }
    const int64_t h2 = p[0] ^ p[1], h3 = h2 ^ p[2];
    for (int h = 0; h < NGRAM_HEADS / 2; h++) {
      rows[(int64_t)i * NGRAM_HEADS + h] = h2 % size[h] + off[h];
      rows[(int64_t)i * NGRAM_HEADS + NGRAM_HEADS / 2 + h] = h3 % size[NGRAM_HEADS / 2 + h] + off[NGRAM_HEADS / 2 + h];
    }
  }
  return 0;
}

static size_t row_bytes(const ngram_table *t) { return t->scale ? NGRAM_DIM : NGRAM_DIM * 2; }

// Asks the kernel, asynchronously, for the pages of n rows (and of their scales), so that a gather of many cold rows overlaps its disk reads
static void prefetch(const ngram_table *t, const int64_t *rows, int n) {
  const uintptr_t mask = ~(uintptr_t)((size_t)sysconf(_SC_PAGESIZE) - 1);
  for (int i = 0; i < n; i++) {
    madvise((void *)(((uintptr_t)t->data + (uintptr_t)rows[i] * row_bytes(t)) & mask), 1, MADV_WILLNEED);
    if (t->scale) madvise((void *)((uintptr_t)(t->scale + rows[i]) & mask), 1, MADV_WILLNEED);
  }
}

static void dequant_row(const int8_t *q, float s, uint16_t *out) {
  for (int k = 0; k < NGRAM_DIM; k++) {
    const float f = (float)q[k] * s;
    uint32_t u;
    memcpy(&u, &f, 4);
    out[k] = (uint16_t)((u + 0x7FFFu + (u >> 16 & 1u)) >> 16);   // round to nearest even (the codes and scales are finite)
  }
}

struct gather_job {
  const ngram_table *t;
  const int64_t *rows;
  uint16_t *out;
  int lo, hi, prefetch;
};

static void *gather_main(void *p) {
  const struct gather_job *j = p;
  const ngram_table *t = j->t;
  // each thread asks for its own rows' pages: a syscall a row (~0.7 us when the page is cached), 20-25 ms for a 2,048-token chunk on one thread
  if (j->prefetch) prefetch(t, j->rows + j->lo, j->hi - j->lo);
  for (int i = j->lo; i < j->hi; i++) {
    uint16_t *o = j->out + (size_t)i * NGRAM_DIM;
    if (t->scale) dequant_row((const int8_t *)t->data + (size_t)j->rows[i] * NGRAM_DIM, t->scale[j->rows[i]], o);
    else memcpy(o, (const uint16_t *)t->data + (size_t)j->rows[i] * NGRAM_DIM, NGRAM_DIM * 2);
  }
  return NULL;
}

int ngram_gather(const ngram_table *t, const int64_t *rows, int n, uint16_t *out, int prefetch) {
  if (!t || n < 0 || (n && (!t->data || !rows || !out)) || t->nrows < 0) return -1;
  for (int i = 0; i < n; i++)
    if (rows[i] < 0 || rows[i] >= t->nrows) return -1;
  // random 256-byte reads wait on memory, not on the core: a prefill chunk (32,768 rows) takes a few threads, which hides the gather behind the layer before the n-gram layer
  enum { GATHER_THREADS = 8, GATHER_MIN = 4096 };
  struct gather_job job[GATHER_THREADS];
  pthread_t th[GATHER_THREADS];
  const int nt = n >= GATHER_MIN ? GATHER_THREADS : 1;
  int started = 0;
  for (int k = 0; k < nt; k++) {
    job[k] = (struct gather_job){t, rows, out, (int)((int64_t)n * k / nt), (int)((int64_t)n * (k + 1) / nt), prefetch};
    if (k == nt - 1 || pthread_create(&th[k], NULL, gather_main, &job[k])) gather_main(&job[k]);
    else started |= 1 << k;
  }
  for (int k = 0; k < nt; k++)
    if (started >> k & 1) pthread_join(th[k], NULL);
  return 0;
}

struct ngram_warm {
  const char *base;
  size_t bytes;
  pthread_t thread;
  atomic_int state, stop;
};

int ngram_fits(size_t bytes, size_t mem_total) { return bytes <= mem_total && mem_total - bytes >= ((size_t)12 << 30); }

static void *warm_main(void *arg) {
  ngram_warm *w = arg;
  const size_t page = (size_t)sysconf(_SC_PAGESIZE);
  for (size_t o = 0; o < w->bytes && !atomic_load(&w->stop); o += WARM_CHUNK) {
    const size_t n = w->bytes - o < WARM_CHUNK ? w->bytes - o : WARM_CHUNK;
    if (madvise((void *)(w->base + o), n, MADV_POPULATE_READ)) {   // an older kernel: touch a byte a page, sequentially (readahead does the rest)
      volatile char sink = 0;
      for (size_t k = 0; k < n && !atomic_load(&w->stop); k += page) sink += w->base[o + k];
      (void)sink;
    }
  }
  if (!atomic_load(&w->stop)) {
    madvise((void *)w->base, w->bytes, MADV_RANDOM);   // resident: any later miss is a lone row, not a stream
    atomic_store(&w->state, NGRAM_RESIDENT);
  }
  return NULL;
}

ngram_warm *ngram_warm_start(const void *table, size_t bytes, size_t mem_total) {
  ngram_warm *w = calloc(1, sizeof *w);
  if (!w) return NULL;
  w->base = table;
  w->bytes = bytes;
  if (!ngram_fits(bytes, mem_total)) {
    madvise((void *)table, bytes, MADV_RANDOM);   // not enough RAM to hold it: stay cold, without the readahead a lone row would waste
    atomic_store(&w->state, NGRAM_SKIPPED);
    return w;
  }
  if (pthread_create(&w->thread, NULL, warm_main, w)) {
    free(w);
    return NULL;
  }
  return w;
}

int ngram_warm_state(const ngram_warm *w) { return w ? atomic_load(&w->state) : NGRAM_SKIPPED; }

void ngram_warm_stop(ngram_warm *w) {
  if (!w) return;
  atomic_store(&w->stop, 1);
  if (atomic_load(&w->state) != NGRAM_SKIPPED) pthread_join(w->thread, NULL);
  free(w);
}
