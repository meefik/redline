#define _GNU_SOURCE
#include "engines.h"

#include <dirent.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// the first *.red in the directory by name, as red_open orders the parts (any part names the model: the engine checks they agree)
static int first_part(const char *dir, char *out, size_t n) {
  DIR *d = opendir(dir);
  if (!d) return -1;
  char best[256] = "";
  for (struct dirent *e; (e = readdir(d));) {
    const size_t l = strlen(e->d_name);
    if (l > 4 && l < sizeof best && !strcmp(e->d_name + l - 4, ".red") && e->d_name[0] != '.' && (!*best || strcmp(e->d_name, best) < 0)) strcpy(best, e->d_name);
  }
  closedir(d);
  if (!*best) return -1;
  snprintf(out, n, "%s/%s", dir, best);
  return 0;
}

int engine_of(const char *path, char *err, size_t errn) {
  char file[4400];
  struct stat st;
  snprintf(file, sizeof file, "%s", path);
  if (!stat(path, &st) && S_ISDIR(st.st_mode) && first_part(path, file, sizeof file)) return snprintf(err, errn, "%s: no .red files in the directory", path), -1;
  unsigned char h[64];
  const int fd = open(file, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return snprintf(err, errn, "%s: cannot open weights file", file), -1;
  const ssize_t k = read(fd, h, sizeof h);
  close(fd);
  uint32_t ver;
  uint16_t id;
  memcpy(&ver, h + 8, 4);
  memcpy(&id, h + 58, 2);
  if (k != (ssize_t)sizeof h || memcmp(h, "REDLINE\0", 8) || ver != 3) return snprintf(err, errn, "%s: not a version-3 .red file", file), -1;
  for (int e = 0; redline_engines[e].start; e++)
    if (redline_engines[e].red_id == id) return e;
  return snprintf(err, errn, "%s: weights file is for a model (id %u) this redline has no engine for", file, id), -1;
}

int engine_fd(int e, char *err, size_t errn) {
  static int fds[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  if (fds[e] >= 0) return fds[e];
  const engine_blob *b = &redline_engines[e];
  const int fd = memfd_create(b->code, MFD_CLOEXEC | MFD_ALLOW_SEALING);
  size_t n = (size_t)(b->end - b->start), off = 0;
  while (fd >= 0 && off < n) {
    const ssize_t k = write(fd, b->start + off, n - off);
    if (k <= 0) break;
    off += (size_t)k;
  }
  if (fd < 0 || off < n || fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL)) {
    if (fd >= 0) close(fd);
    return snprintf(err, errn, "cannot unpack the %s engine into memory", b->code), -1;
  }
  return fds[e] = fd;
}
