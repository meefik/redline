// C test of the .red weights container (engine/red.c): files the test writes itself, with this model's header constants. A valid file opens and its tensors are found and
// read in place; a file that is not version 3, has the wrong size, names another model or other quantiser constants, or has a bad table or entry is refused with its reason; a
// directory is one model made of its parts (a tensor in two parts, no parts, more than eight are refused); a reference part is accepted only beside the build of the weights it
// was made for (ref.core equal to the core's meta.core_id). Needs no GPU and no model.
#include "model_api.h"
#include "red.h"
#include "test.h"
#include <sys/stat.h>
#include <unistd.h>

#define ALIGN 4096
#define ENTRY sizeof(red_ent)

static char dir[4096];

typedef struct { const char *name; uint32_t dtype, flags; uint64_t shape[4]; uint64_t nbytes; uint8_t fill; } tensor;

static void put16(uint8_t *b, size_t at, uint16_t v) { memcpy(b + at, &v, 2); }
static void put32(uint8_t *b, size_t at, uint32_t v) { memcpy(b + at, &v, 4); }
static void put64(uint8_t *b, size_t at, uint64_t v) { memcpy(b + at, &v, 8); }

// A version-3 file of this model: header, a table of n entries, each tensor's bytes (the tensor's `fill`, 4096-aligned), the header's size the file's. Malloc'ed.
static uint8_t *build(const tensor *t, int n, size_t *size) {
  const size_t doff = ALIGN;
  *size = doff + (size_t)n * ALIGN;
  uint8_t *b = calloc(*size, 1);
  memcpy(b, "REDLINE", 8);
  put32(b, 8, 3);
  put32(b, 12, (uint32_t)n);
  put64(b, 16, 64);
  put64(b, 24, doff);
  put64(b, 32, *size);
  put32(b, 40, MODEL_MAD0);
  put32(b, 44, MODEL_MAD1);
  put16(b, 48, MODEL_L);
  put16(b, 50, MODEL_T);
  put16(b, 52, MODEL_ROT_BLOCK);
  put16(b, 54, MODEL_ROT_SEED);
  put16(b, 56, MODEL_EMBED_GROUP);
  put16(b, 58, MODEL_RED_ID);
  for (int i = 0; i < n; i++) {
    uint8_t *e = b + 64 + (size_t)i * ENTRY;
    strncpy((char *)e, t[i].name, 87);
    put32(e, 88, t[i].dtype);
    put32(e, 92, t[i].flags);
    for (int k = 0; k < 4; k++) put64(e, 96 + 8 * (size_t)k, t[i].shape[k]);
    put64(e, 128, doff + (size_t)i * ALIGN);
    put64(e, 136, t[i].nbytes);
    memset(b + doff + (size_t)i * ALIGN, t[i].fill, t[i].nbytes);
  }
  return b;
}
static char *write_file(const char *name, const uint8_t *b, size_t n) {
  static char path[8][4200];
  static int k;
  char *p = path[k++ % 8];
  snprintf(p, sizeof path[0], "%s/%s", dir, name);
  FILE *f = fopen(p, "wb");
  fwrite(b, 1, n, f);
  fclose(f);
  return p;
}

static const tensor TWO[] = {{"layers.0.w", RED_BF16, 2, {3, 4}, 24, 0x5a}, {"norm.weight", RED_F32, 1, {5}, 20, 0xa5}};

// opening the file after `stmt` changed it (b is its bytes): refused with `want`
#define REFUSED(what, want, stmt)                                                                                                       \
  do {                                                                                                                                  \
    size_t n_;                                                                                                                          \
    uint8_t *b = build(TWO, 2, &n_);                                                                                                    \
    stmt;                                                                                                                               \
    red r_;                                                                                                                             \
    char err_[512] = "";                                                                                                                \
    const int rc_ = red_open(&r_, write_file("bad.red", b, n_), err_, sizeof err_);                                                     \
    CHECK(rc_ == -1 && strstr(err_, want) != NULL, "%s: rc %d, \"%s\", want \"%s\"", what, rc_, err_, want);                              \
    if (!rc_) red_close(&r_);                                                                                                           \
    free(b);                                                                                                                            \
  } while (0)

static void single_file(void) {
  size_t n;
  uint8_t *b = build(TWO, 2, &n);
  red r;
  char err[512];
  const int rc = red_open(&r, write_file("ok.red", b, n), err, sizeof err);
  if (!CHECK(rc == 0, "a valid file opens: %s", err)) return;
  CHECK(r.np == 1 && r.model == MODEL_RED_ID && r.mad[0] == MODEL_MAD0 && r.L == MODEL_L && r.group == MODEL_EMBED_GROUP, "the header constants are read");
  const red_ent *w = red_find(&r, "layers.0.w"), *nw = red_find(&r, "norm.weight");
  CHECK(w && nw && !red_find(&r, "layers.0") && !red_find(&r, "nope"), "tensors are found by their exact name");
  if (w && nw) {
    const uint8_t *d = red_data(&r, w), *e = red_data(&r, nw);
    CHECK(w->dtype == RED_BF16 && red_numel(w) == 12 && w->nbytes == 24 && d[0] == 0x5a && d[23] == 0x5a, "a tensor's shape, size and bytes are read in place");
    CHECK(nw->dtype == RED_F32 && red_numel(nw) == 5 && e[0] == 0xa5 && e == (const uint8_t *)r.part[0].base + nw->off, "the second tensor is where its offset says");
  }
  red_close(&r);
  CHECK(r.np == 0, "red_close forgets the parts");
  free(b);

  char path[4200];
  snprintf(path, sizeof path, "%s/missing.red", dir);
  CHECK(red_open(&r, path, err, sizeof err) == -1 && strstr(err, "cannot open weights file"), "a missing file: %s", err);
  const uint8_t shorter[10] = "REDLINE";
  CHECK(red_open(&r, write_file("short.red", shorter, sizeof shorter), err, sizeof err) == -1 && strstr(err, "file shorter than the header"), "a file shorter than the header: %s", err);

  REFUSED("a wrong magic", "not a version-3 .red file", b[0] = 'X');
  REFUSED("version 2 (no drafter)", "not a version-3 .red file", put32(b, 8, 2));
  REFUSED("a size that differs from the file's", "file size differs from the header", put64(b, 32, 8192));
  REFUSED("another model's file", "another model", put16(b, 58, MODEL_RED_ID + 1));
  REFUSED("other quantiser constants", "quantizer constants differ", put16(b, 56, (uint16_t)(MODEL_EMBED_GROUP + 1)));
  {   // embed group 0: the file has no trellis embedding, which any model may hold
    size_t n0;
    uint8_t *b0 = build(TWO, 2, &n0);
    put16(b0, 56, 0);
    red r0;
    char e0[512] = "";
    CHECK(red_open(&r0, write_file("nogroup.red", b0, n0), e0, sizeof e0) == 0, "a file with embed group 0 opens: %s", e0);
    red_close(&r0);
    free(b0);
  }
  REFUSED("other mad constants", "quantizer constants differ", put32(b, 40, MODEL_MAD0 ^ 1u));
  REFUSED("a table that does not follow the header", "bad table bounds", put64(b, 16, 128));
  REFUSED("a data region that is not aligned", "bad table bounds", put64(b, 24, 4100));
  REFUSED("a table that runs into the data", "bad table bounds", put32(b, 12, 40));
  REFUSED("an entry whose name has no end", "bad table entry", memset(b + 64, 'x', 88));
  REFUSED("an unknown dtype", "bad table entry", put32(b + 64, 88, RED_I64 + 1));
  REFUSED("an unaligned offset", "bad table entry", put64(b + 64, 128, 4096 + 8));
  REFUSED("an entry past the end of the file", "bad table entry", put64(b + 64, 136, 1u << 20));
  REFUSED("an entry that starts inside the previous one", "bad table entry", put64(b + 64 + ENTRY, 128, 4096));
  REFUSED("a shape that does not give the entry's bytes", "bytes differ from its shape", put64(b + 64, 96, 5));
  REFUSED("a shape whose size overflows", "bytes differ from its shape", put64(b + 64, 96, UINT64_MAX / 2));
  REFUSED("a rank above 4", "bad table entry", put32(b + 64, 92, 5));
  REFUSED("unknown flag bits", "bad table entry", put32(b + 64, 92, 1u << 12));
  REFUSED("an offset before the data region", "bad table entry", put64(b + 64, 128, 64));
}

static void parts(void) {
  char d[4200], err[512] = "";
  snprintf(d, sizeof d, "%s/parts", dir);
  mkdir(d, 0755);
  const tensor a[] = {{"a.w", RED_U8, 1, {4}, 4, 1}}, b[] = {{"b.w", RED_U8, 1, {4}, 4, 2}}, dup[] = {{"a.w", RED_U8, 1, {4}, 4, 3}};
  size_t n;
  uint8_t *fa = build(a, 1, &n);
  write_file("parts/a.red", fa, n);
  uint8_t *fb = build(b, 1, &n);
  put16(fb, 56, 0);   // a part without the trellis embedding, after the one with it
  write_file("parts/b.red", fb, n);
  write_file("parts/notes.txt", (const uint8_t *)"not a part", 10);
  write_file("parts/.hidden.red", (const uint8_t *)"junk", 4);   // not a part: hidden files are skipped
  red r;
  CHECK(red_open(&r, d, err, sizeof err) == 0 && r.np == 2, "a directory is one model made of its parts (others are ignored): %s", err);
  const red_ent *ea = red_find(&r, "a.w"), *eb = red_find(&r, "b.w");
  CHECK(ea && eb && red_part_of(&r, ea) == 0 && red_part_of(&r, eb) == 1 && ((const uint8_t *)red_data(&r, ea))[0] == 1 && ((const uint8_t *)red_data(&r, eb))[0] == 2,
        "tensors are found across the parts, in the order of the parts' names");
  CHECK(r.group == MODEL_EMBED_GROUP, "the embed group is the part's that has one, whichever part comes last (%u)", r.group);
  red_close(&r);

  uint8_t *fd = build(dup, 1, &n);
  write_file("parts/c.red", fd, n);   // a.w in two parts
  CHECK(red_open(&r, d, err, sizeof err) == -1 && strstr(err, "in another part too") && r.np == 0, "a tensor in two parts is refused: %s", err);
  unlink(write_file("parts/c.red", fd, n));
  snprintf(d, sizeof d, "%s/empty", dir);
  mkdir(d, 0755);
  CHECK(red_open(&r, d, err, sizeof err) == -1 && strstr(err, "no .red files"), "a directory without parts is refused: %s", err);
  snprintf(d, sizeof d, "%s/many", dir);
  mkdir(d, 0755);
  for (int i = 0; i < 9; i++) {
    char name[64];
    char tn[16];
    snprintf(tn, sizeof tn, "t%d", i);
    tensor u = {tn, RED_U8, 1, {1}, 1, 0};
    uint8_t *f = build(&u, 1, &n);
    snprintf(name, sizeof name, "many/p%d.red", i);
    write_file(name, f, n);
    free(f);
  }
  CHECK(red_open(&r, d, err, sizeof err) == -1 && strstr(err, "more than 8 parts"), "more than eight parts are refused: %s", err);
  free(fa); free(fb); free(fd);
}

// a reference part holds the expected numbers of one build of the weights: it names that build's meta.core_id, and another build is refused
static void reference(void) {
  char d[4200], err[512] = "";
  snprintf(d, sizeof d, "%s/ref", dir);
  mkdir(d, 0755);
  const struct { const char *what, *want; int ref_bytes, core_bytes; uint8_t core_fill, ref_fill; int has_core_id; } cases[] = {
      {"the build the reference was made for", NULL, 32, 32, 7, 7, 1},
      {"another build of the weights", "made for another build of the weights", 32, 32, 7, 8, 1},
      {"a core without a build id", "a reference part, but the core has no meta.core_id", 32, 32, 7, 7, 0},
      {"a build id of the wrong size", "made for another build of the weights", 32, 16, 7, 7, 1},
      {"a reference of the wrong size", "made for another build of the weights", 16, 32, 7, 7, 1},
  };
  for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
    size_t n;
    tensor core[2] = {{"core.w", RED_U8, 1, {4}, 4, 1}, {"meta.core_id", RED_U8, 1, {(uint64_t)cases[i].core_bytes}, (uint64_t)cases[i].core_bytes, cases[i].core_fill}};
    tensor ref[1] = {{"ref.core", RED_U8, 1, {(uint64_t)cases[i].ref_bytes}, (uint64_t)cases[i].ref_bytes, cases[i].ref_fill}};
    uint8_t *c = build(core, cases[i].has_core_id ? 2 : 1, &n);
    write_file("ref/core.red", c, n);
    uint8_t *f = build(ref, 1, &n);
    write_file("ref/ref.red", f, n);
    red r;
    const int rc = red_open(&r, d, err, sizeof err);
    if (cases[i].want) CHECK(rc == -1 && strstr(err, cases[i].want) && strstr(err, "ref.red"), "%s: refused, naming the reference part: %s", cases[i].what, err);
    else CHECK(rc == 0 && red_find(&r, "ref.core"), "%s: accepted: %s", cases[i].what, err);
    if (!rc) red_close(&r);
    free(c);
    free(f);
  }
  // a core alone is no reference: nothing is checked
  size_t n;
  tensor core[1] = {{"core.w", RED_U8, 1, {4}, 4, 1}};
  uint8_t *c = build(core, 1, &n);
  red r;
  CHECK(red_open(&r, write_file("single.red", c, n), err, sizeof err) == 0, "a file without a reference part opens: %s", err);
  red_close(&r);
  free(c);
}

int main(void) {
  const char *t = getenv("TEST_TMP");
  snprintf(dir, sizeof dir, "%s/red_check", t && *t ? t : "/tmp");
  mkdir(dir, 0755);
  single_file();
  parts();
  reference();
  if (!(t && *t)) { char cmd[4200]; snprintf(cmd, sizeof cmd, "rm -r '%s'", dir); if (system(cmd)) return TEST_FAIL; }
  return test_end();
}
