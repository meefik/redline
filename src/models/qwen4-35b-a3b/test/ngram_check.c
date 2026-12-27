// C test of the n-gram table's cold / warm measurements (models/qwen4-35b-a3b/ple.c: the preload thread, the RAM check, the row prefetch).
//   ngram_check unit <scratch dir>        the RAM-fit rule, the preload (every page resident, rows equal to pread's), the skipped and the cancelled preload, the prefetch
//   ngram_check bench <file> <tokens>     microseconds per token (16 random 256-byte rows of the file as a table) cold with the default readahead, cold with the row
//                                         prefetch, cold with random-access advice, and after the preload (which also reports its duration); JSON on stdout
//   ngram_check q8 <dir> <nrows> <n>      int8 rows (ple.h): <dir>/q8.bin (int8 [nrows][128]), scale.bin (f32 [nrows]) and rows.bin (int64 [n]) -> out.bin (bf16 [n][128]);
//                                         exit 3 when the gather refuses; checked against the packer's int8 rows
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "ple.h"

#define OK(c) do { if (!(c)) { fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static const void *map(int fd, size_t bytes) { return mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0); }

static int resident_pages(const void *p, size_t bytes, size_t *total) {
  const size_t page = (size_t)sysconf(_SC_PAGESIZE);
  *total = (bytes + page - 1) / page;
  unsigned char *v = malloc(*total);
  if (mincore((void *)p, bytes, v)) { free(v); return -1; }
  size_t n = 0;
  for (size_t i = 0; i < *total; i++) n += v[i] & 1;
  free(v);
  return (int)(n == *total);
}

static int unit(const char *dir) {
  OK(ngram_fits((size_t)41e9, (size_t)64e9));
  OK(!ngram_fits((size_t)41e9, (size_t)50e9));                 // under 12 GiB left
  OK(!ngram_fits((size_t)41e9, (size_t)41e9) && !ngram_fits(100, 50));
  OK(ngram_fits(0, (size_t)13 << 30) && !ngram_fits(0, (size_t)11 << 30));
  char path[4096];
  snprintf(path, sizeof path, "%s/ngram_check.bin", dir);
  const size_t rows = 262144, bytes = rows * 256;               // 64 MB
  FILE *f = fopen(path, "wb");
  OK(f);
  uint32_t x = 12345;
  for (size_t i = 0; i < bytes / 4; i++) { x = x * 1664525u + 1013904223u; fwrite(&x, 4, 1, f); }
  fclose(f);
  int fd = open(path, O_RDONLY);
  OK(fd >= 0);
  fdatasync(fd);
  posix_fadvise(fd, 0, (off_t)bytes, POSIX_FADV_DONTNEED);
  const uint16_t *table = map(fd, bytes);
  OK(table != MAP_FAILED);
  // the preload makes every page resident, and the rows read through it are the file's
  ngram_warm *w = ngram_warm_start(table, bytes, (size_t)64 << 30);
  OK(w);
  for (int i = 0; i < 400 && ngram_warm_state(w) == NGRAM_LOADING; i++) usleep(50000);
  OK(ngram_warm_state(w) == NGRAM_RESIDENT);
  size_t total;
  OK(resident_pages(table, bytes, &total) == 1);
  int64_t ids[16];
  uint16_t got[16 * NGRAM_DIM], want[NGRAM_DIM];
  for (int i = 0; i < 16; i++) ids[i] = (int64_t)(i * 16381 + 7) % (int64_t)rows;
  const ngram_table tb = {table, NULL, (int64_t)rows};
  OK(ngram_gather(&tb, ids, 16, got, 1) == 0);
  for (int i = 0; i < 16; i++) {
    OK(pread(fd, want, 256, (off_t)ids[i] * 256) == 256);
    OK(!memcmp(want, got + i * NGRAM_DIM, 256));
  }
  ngram_warm_stop(w);
  // a host without the RAM: skipped, no thread, and stopping is fine
  w = ngram_warm_start(table, bytes, (size_t)1 << 30);
  OK(w && ngram_warm_state(w) == NGRAM_SKIPPED);
  ngram_warm_stop(w);
  munmap((void *)table, bytes);
  close(fd);
  unlink(path);
  // a preload that is cancelled returns promptly and does not claim to be resident (4 GB of file holes: ~2 s of work)
  snprintf(path, sizeof path, "%s/ngram_check_sparse.bin", dir);
  fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
  OK(fd >= 0 && ftruncate(fd, (off_t)4 << 30) == 0);
  const void *big = mmap(NULL, (size_t)4 << 30, PROT_READ, MAP_SHARED, fd, 0);
  OK(big != MAP_FAILED);
  w = ngram_warm_start(big, (size_t)4 << 30, (size_t)64 << 30);
  OK(w);
  usleep(30000);
  OK(ngram_warm_state(w) == NGRAM_LOADING);
  const double t = now();
  ngram_warm_stop(w);
  OK(now() - t < 2.0);
  munmap((void *)big, (size_t)4 << 30);
  close(fd);
  unlink(path);
  printf("ok\n");
  return 0;
}

static double gather_tokens(const void *table, int64_t nrows, const int64_t *rows, int tokens, int prefetch) {
  uint16_t out[16 * NGRAM_DIM];
  const ngram_table tb = {table, NULL, nrows};
  const double t = now();
  for (int k = 0; k < tokens; k++) {
    if (ngram_gather(&tb, rows + k * 16, 16, out, prefetch)) return -1;
  }
  return 1e6 * (now() - t) / tokens;
}

static int bench(const char *path, int tokens) {
  int fd = open(path, O_RDONLY);
  OK(fd >= 0);
  struct stat st;
  fstat(fd, &st);
  const size_t bytes = (size_t)st.st_size & ~(size_t)4095;
  const int64_t nrows = (int64_t)(bytes / 256);
  int64_t *rows = malloc((size_t)tokens * 16 * 8);
  uint64_t s = 88172645463325252ull;
  for (int i = 0; i < tokens * 16; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; rows[i] = (int64_t)(s % (uint64_t)nrows); }
  double us[4], preload = 0;
  for (int mode = 0; mode < 4; mode++) {
    posix_fadvise(fd, 0, (off_t)bytes, POSIX_FADV_DONTNEED);
    const void *table = map(fd, bytes);
    OK(table != MAP_FAILED);
    if (mode == 2) madvise((void *)table, bytes, MADV_RANDOM);
    if (mode == 3) {
      const double t = now();
      ngram_warm *w = ngram_warm_start(table, bytes, (size_t)1 << 40);
      while (ngram_warm_state(w) == NGRAM_LOADING) usleep(1000);
      preload = now() - t;
      us[mode] = gather_tokens(table, nrows, rows, tokens, 0);
      ngram_warm_stop(w);
    } else {
      us[mode] = gather_tokens(table, nrows, rows, tokens, mode == 1);
    }
    munmap((void *)table, bytes);
  }
  printf("{\"file_gb\": %.2f, \"tokens\": %d, \"cold_default_us\": %.0f, \"cold_prefetch_us\": %.0f, \"cold_random_us\": %.0f, \"preloaded_us\": %.2f, \"preload_s\": %.1f}\n",
         (double)bytes / 1e9, tokens, us[0], us[1], us[2], us[3], preload);
  return 0;
}

static void *slurp(const char *dir, const char *name, size_t bytes) {
  char path[4096];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "rb");
  void *p = f ? malloc(bytes ? bytes : 1) : NULL;
  if (p && fread(p, 1, bytes, f) != bytes) { free(p); p = NULL; }
  if (f) fclose(f);
  return p;
}

static int q8(const char *dir, int64_t nrows, int n) {
  int8_t *q = slurp(dir, "q8.bin", (size_t)nrows * NGRAM_DIM);
  float *sc = slurp(dir, "scale.bin", (size_t)nrows * 4);
  int64_t *rows = slurp(dir, "rows.bin", (size_t)n * 8);
  uint16_t *out = malloc((size_t)n * NGRAM_DIM * 2 + 1);
  OK(q && sc && rows && out);
  const ngram_table t = {q, sc, nrows};
  if (ngram_gather(&t, rows, n, out, 0)) return 3;
  char path[4096];
  snprintf(path, sizeof path, "%s/out.bin", dir);
  FILE *f = fopen(path, "wb");
  OK(f && fwrite(out, 2, (size_t)n * NGRAM_DIM, f) == (size_t)n * NGRAM_DIM);
  fclose(f);
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 5 && !strcmp(argv[1], "q8")) return q8(argv[2], atoll(argv[3]), atoi(argv[4]));
  if (argc == 3 && !strcmp(argv[1], "unit")) return unit(argv[2]);
  if (argc == 1) return unit(getenv("TEST_TMP") ? getenv("TEST_TMP") : "/tmp");   // tests/run.sh
  if (argc == 4 && !strcmp(argv[1], "bench")) return bench(argv[2], atoi(argv[3]));
  return 2;
}
