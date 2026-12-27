// The requests with images of a model with a vision tower, for its serve_check wrapper (before it serve_check_test.h): skipped when the folder has no vision.red.
#ifndef SERVE_IMAGES_TEST_H
#define SERVE_IMAGES_TEST_H
#include "serve_check_test.h"

#include <png.h>   // after the shared body, whose feature-test macros come first

static void b64(jbuf *b, const uint8_t *d, size_t n) {
  static const char A[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (size_t i = 0; i < n; i += 3) {
    const unsigned v = (unsigned)d[i] << 16 | (i + 1 < n ? d[i + 1] << 8 : 0) | (i + 2 < n ? d[i + 2] : 0);
    const char c[4] = {A[v >> 18], A[v >> 12 & 63], i + 1 < n ? A[v >> 6 & 63] : '=', i + 2 < n ? A[v & 63] : '='};
    jb_put(b, c, 4);
  }
}

// a PNG of one colour: pictures of the same size, whose prompts are the same tokens
static size_t solid(uint8_t *out, size_t cap, int r, int g, int bl) {
  static uint8_t px[320 * 320 * 3];
  for (size_t i = 0; i < sizeof px; i += 3) px[i] = (uint8_t)r, px[i + 1] = (uint8_t)g, px[i + 2] = (uint8_t)bl;
  png_image im = {.version = PNG_IMAGE_VERSION, .width = 320, .height = 320, .format = PNG_FORMAT_RGB};
  png_alloc_size_t n = cap;
  return png_image_write_to_memory(&im, out, &n, 0, px, 0, NULL) ? n : 0;
}

static size_t corpus(uint8_t *out, size_t cap, const char *name) {
  char path[1024];
  snprintf(path, sizeof path, "%s/../corpus/vision-v1/%s", TEST_GOLDEN, name);
  FILE *f = fopen(path, "rb");
  const size_t n = f ? fread(out, 1, cap, f) : 0;
  if (f) fclose(f);
  return n;
}

// One user turn of an image and a question after `system`, and, for a second turn, the answer it got and a follow-up. The POST's answer.
static jv *ask(const char *system, const uint8_t *img, size_t n, const char *question, const char *answer, int *st) {
  jbuf b = {0};
  jb_puts(&b, "{\"messages\": [{\"role\": \"system\", \"content\": ");
  jb_str(&b, system, strlen(system));
  jb_puts(&b, "}, {\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,");
  b64(&b, img, n);
  jb_puts(&b, "\"}}, {\"type\": \"text\", \"text\": ");
  jb_str(&b, question, strlen(question));
  jb_puts(&b, "}]}");
  if (answer) {
    jb_puts(&b, ", {\"role\": \"assistant\", \"content\": ");
    jb_str(&b, answer, strlen(answer));
    jb_puts(&b, "}, {\"role\": \"user\", \"content\": \"Say that colour once more.\"}");
  }
  jb_puts(&b, "], \"chat_template_kwargs\": {\"enable_thinking\": false}, \"temperature\": 0, \"max_tokens\": 400}");
  jv *r = sv_post(b.p, st);
  jb_free(&b);
  return r;
}

static int says(const jv *r, const char *word) {
  char low[2048];
  snprintf(low, sizeof low, "%s", sv_content(r));
  for (char *p = low; *p; p++) *p = (char)tolower((unsigned char)*p);
  return strstr(low, word) != NULL;
}

// the digits of the answer in order, whatever separates them
static int reads(const jv *r, const char *digits) {
  char d[2048];
  size_t n = 0;
  for (const char *p = sv_content(r); *p && n < sizeof d - 1; p++)
    if (isdigit((unsigned char)*p)) d[n++] = *p;
  d[n] = 0;
  return strstr(d, digits) != NULL;
}

static void sv_images(const char *folder) {
  char path[4400];
  snprintf(path, sizeof path, "%s/%s/vision.red", getenv("MODELS_DIR"), folder);
  if (access(path, R_OK)) { printf("  skipped: image requests (no vision.red)\n"); return; }
  static uint8_t red[1 << 16], blue[1 << 16], file[1 << 22];
  const size_t nr = solid(red, sizeof red, 220, 30, 30), nb = solid(blue, sizeof blue, 30, 60, 220);
  if (!CHECK(nr && nb, "the test's pictures encode")) return;
  jbuf sys = {0};   // past CKPT_MIN tokens, so that a checkpoint sits before the image
  jb_puts(&sys, "You look at pictures and answer briefly.");
  for (int i = 0; i < 80; i++) jb_printf(&sys, " Note %d: answer with what the picture shows.", i);
  const char *q = "What colour is this picture? One word.";

  server srv;
  if (!CHECK(sv_up(&srv, "serve_images", folder, folder, NULL, 0, "    kv: {gpu_tokens: 64k}\n") == 0, "the server comes up")) return;
  int st;
  jv *r = ask(sys.p, red, nr, q, NULL, &st);
  CHECK(st == 200 && says(r, "red"), "a red picture: %d %s", st, st == 200 ? sv_content(r) : hc_str(r, "error.message"));
  const long total = hc_int(r, "usage.prompt_tokens");
  json_free(r);
  r = ask(sys.p, red, nr, q, NULL, &st);
  CHECK(st == 200 && sv_cached(r) > 512, "the same picture again resumes (%ld of %ld tokens cached)", sv_cached(r), total);
  const long same = sv_cached(r);
  json_free(r);
  r = ask(sys.p, blue, nb, q, NULL, &st);
  CHECK(st == 200 && says(r, "blue"), "a blue picture of the same size is not answered from the red one's cache: %s", st == 200 ? sv_content(r) : hc_str(r, "error.message"));
  CHECK(hc_int(r, "usage.prompt_tokens") == total && sv_cached(r) < same, "its prompt is as long, and resumes before the picture (%ld against %ld cached)", sv_cached(r), same);
  json_free(r);
  r = ask(sys.p, blue, nb, q, "Blue.", &st);
  CHECK(st == 200 && says(r, "blue"), "the next turn about it: %s", st == 200 ? sv_content(r) : hc_str(r, "error.message"));
  json_free(r);

  size_t n = corpus(file, sizeof file, "digits.png");
  r = ask("You read pictures.", file, n, "Read the digits.", NULL, &st);
  CHECK(st == 200 && reads(r, "739104"), "digits: %s", st == 200 ? sv_content(r) : hc_str(r, "error.message"));
  json_free(r);
  n = corpus(file, sizeof file, "table.jpg");
  r = ask("You read pictures.", file, n, "What is in the table's header row?", NULL, &st);
  CHECK(st == 200 && *sv_content(r), "a JPEG: %d %s", st, st == 200 ? sv_content(r) : hc_str(r, "error.message"));
  json_free(r);

  r = ask("x", red, nr, q, NULL, &st);
  const long whole = hc_int(r, "usage.prompt_tokens");
  json_free(r);
  r = ask("x", (const uint8_t *)"not an image", 12, q, NULL, &st);
  CHECK(st == 400 && strstr(hc_str(r, "error.message"), "PNG or a JPEG"), "a file that is no image: %d %s", st, hc_str(r, "error.message"));
  json_free(r);
  r = ask("x", red, nr / 2, q, NULL, &st);
  CHECK(st == 400 && strstr(hc_str(r, "error.message"), "PNG"), "a cut file: %d %s", st, hc_str(r, "error.message"));
  json_free(r);
  r = sv_post("{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"http://example.com/a.png\"}}]}]}", &st);
  CHECK(st == 400 && strstr(hc_str(r, "error.message"), "data:"), "the server fetches nothing: %d %s", st, hc_str(r, "error.message"));
  json_free(r);
  srv_stop(&srv);

  // images.max_pixels: a picture above it is scaled down, so it takes fewer tokens
  if (!CHECK(sv_up(&srv, "serve_images_small", folder, folder, NULL, 0, "    kv: {gpu_tokens: 64k}\n    images: {max_pixels: 65536}\n") == 0, "the server with a cap comes up")) return;
  r = ask("x", red, nr, q, NULL, &st);
  CHECK(st == 200 && hc_int(r, "usage.prompt_tokens") <= whole - 30 && says(r, "red"), "a capped picture takes fewer tokens: %d, %ld prompt tokens against %ld", st,
        hc_int(r, "usage.prompt_tokens"), whole);
  json_free(r);
  srv_stop(&srv);
  jb_free(&sys);
}

#endif
