// C test of the weight upload (engine/weights.c): every byte of a part reaches the device, also of a size that does not divide among the parallel readers. The file is the
// test's own: one tensor of 16 pages and a few bytes. Needs a GPU, no model.
#include "red.h"
#include "dev_test.h"
#include "model_api.h"
#include "weights.h"

#define NBYTES (16 * 4096 + 5)

static void put(uint8_t *b, size_t at, uint64_t v, size_t n) { memcpy(b + at, &v, n); }

int main(void) {
  if (dev_init()) return test_skip(dev_error());
  const size_t doff = 4096, size = doff + NBYTES;
  uint8_t *b = calloc(size, 1), *e = b + 64;
  memcpy(b, "REDLINE", 8);
  put(b, 8, 3, 4), put(b, 12, 1, 4), put(b, 16, 64, 8), put(b, 24, doff, 8), put(b, 32, size, 8);
  put(b, 40, MODEL_MAD0, 4), put(b, 44, MODEL_MAD1, 4), put(b, 48, MODEL_L, 2), put(b, 50, MODEL_T, 2);
  put(b, 52, MODEL_ROT_BLOCK, 2), put(b, 54, MODEL_ROT_SEED, 2), put(b, 56, MODEL_EMBED_GROUP, 2), put(b, 58, MODEL_RED_ID, 2);
  memcpy(e, "w", 1);
  put(e, 88, RED_U8, 4), put(e, 92, 1, 4), put(e, 96, NBYTES, 8), put(e, 128, doff, 8), put(e, 136, NBYTES, 8);
  for (size_t i = 0; i < NBYTES; i++) b[doff + i] = (uint8_t)(i * 7 + 1);

  char path[4200], err[512] = "";
  snprintf(path, sizeof path, "%s/upload.red", getenv("TEST_TMP") ? getenv("TEST_TMP") : "/tmp");
  FILE *f = fopen(path, "wb");
  REQUIRE(f && fwrite(b, 1, size, f) == size && !fclose(f), "the file is written");
  red r;
  weights w;
  REQUIRE(!red_open(&r, path, err, sizeof err), "it opens: %s", err);
  REQUIRE(!weights_load(&w, &r, err, sizeof err), "it uploads: %s", err);
  uint8_t *got = dget(malloc(NBYTES), weights_named(&w, "w", NULL), NBYTES);
  test_same("the tensor on the device", b + doff, got, NBYTES);
  free(got);
  weights_free(&w);
  red_close(&r);
  free(b);
  return test_end();
}
