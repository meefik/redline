// Qwen4's run loop on the real model: the paths through the layers must agree, the prefix cache must equal a cold prefill, the verify step must be the decode step, and
// drafted decode must be the plain decoder.
// Paths: a prefill in chunks (the conv and recurrent states and the KV cache carry across chunks) and a shorter prefill plus decode steps (the decode kernels) give the
// logits of one prefill within bf16 noise (KL under 1e-3; 40 layers of bf16 move individual tail logits by a unit but not the distribution), the same argmax unless the top two are within 0.5. The long
// case is past position 2,051, where the attention layers run the indexer's selection and the sparse attention.
// Cache: a prompt that shares its first 128 tokens with the one that left a checkpoint there resumes at 128 with the logits of a cold prefill ended in a chunk at 128, bit
// for bit; a prompt that continues all that was fed (a prompt and five decode steps) resumes after the steps; with the serve loop's landmarks (64, 128, 192) an edited last
// message resumes at 192, bit for bit equal to a cold prefill with the same landmarks (each chunk end rounds the recurrent state to fp16, so the reference needs the
// same chunk ends); a prefill the client leaves after its first chunk returns 1 with that chunk kept, and the same prompt again resumes there.
// Verify (run_verify / run_verify_commit), teacher-forced: M verify rows against M decode steps, a commit of n rows, a second verify on the committed state, a commit of all of
// it and one decode step after. Every verify row must be the decode step's logits bit for bit (each kernel computes a row as the one-token step does), the device argmax must
// be the host's, and the state after the first commit must equal the state after n decode steps exactly: the GDN recurrences and conv windows, the n-gram layer's conv state
// and the indexer's open block of raw keys. Cases: dense attention, a step across position 2,051 (where the indexer's selection starts), sparse attention, 16 rows, commits
// of 1, part and all rows.
// Drafted decode (run_spec_step with the drafter and the n-gram drafts) must give the plain decoder's tokens bit for bit: greedy on a code, a markdown and a prose
// prompt, and drawn (temperature 1, top_k 20, top_p 0.95, one seed: a draw depends on the seed and the position only, and a verify row's logits are the decode step's).
// The drafter must also work: its drafts are accepted often enough that a step yields well over one token (a mis-wired drafter, or taps read at the wrong layers, gives
// about one). On a chat request whose answer re-emits a file of the prompt, the copied text's tail must take over the drafts and give steps of up to 16 tokens (more
// than the drafter's block of 8), greedy and drawn. The least tokens a step were set at about 80 % of what the engine gives on these prompts.
#include <stdlib.h>
#include <string.h>

#include "chat.h"
#include "json.h"
#include "model_test.h"
#include "run_test.h"

#define V MODEL_VOCAB

static const run_cfg cfg = {1, 8192, 0, 0, 0};   // one session, a KV pool of 8,192 tokens (the cases need 5,100)

static void paths(run *r, const int32_t *t, int n, int chunk, const char *tag) {
  float *a = malloc(MODEL_VOCAB * 4), *b = malloc(MODEL_VOCAB * 4), *c = malloc(MODEL_VOCAB * 4);
  RUN_OK(r, run_prefill(r, t, n) || run_logits_last(r, a));
  run_set_chunk(r, chunk);
  RUN_OK(r, run_prefill(r, t, n) || run_logits_last(r, b));
  run_set_chunk(r, 1 << 20);
  RUN_OK(r, run_prefill(r, t, n - 3));
  for (int i = n - 3; i < n; i++) RUN_OK(r, run_step(r, t[i], i, c));
  float top1 = -1e30f, top2 = -1e30f;
  for (int i = 0; i < MODEL_TOK_COUNT; i++) {
    if (a[i] > top1) { top2 = top1; top1 = a[i]; }
    else if (a[i] > top2) top2 = a[i];
  }
  const double kc = kl_div(a, b), ks = kl_div(a, c);
  CHECK(kc < 1e-3, "%s: chunked prefill (chunks of %d): KL %g", tag, chunk, kc);
  CHECK(ks < 1e-3, "%s: 3 decode steps: KL %g", tag, ks);
  const int clear = top1 - top2 > 0.5f;   // a near-tie may go either way
  CHECK(!clear || (argmax_row(a) == argmax_row(b) && argmax_row(a) == argmax_row(c)), "%s: argmax %d / %d / %d with a clear top", tag, argmax_row(a), argmax_row(b), argmax_row(c));
  free(a); free(b); free(c);
}

static int polls;
static int cancel_after_first(void *arg) {
  (void)arg;
  return ++polls >= 1;   // asked between chunks: the first poll is after the first chunk
}

static void cache(run *r, const int32_t *t) {   // t: at least 320 tokens
  float *a = malloc(MODEL_VOCAB * 4), *b = malloc(MODEL_VOCAB * 4);
  int32_t B[320], C[320];
  int reused;
  const int w1[] = {128};
  RUN_OK(r, run_prefill_cached(r, t, 300, w1, 1, &reused));
  CHECK(reused == 0, "a first prompt is cold: reused %d", reused);

  // a landmark: B shares the first 128 tokens
  const int nb = 128 + 100;
  memcpy(B, t, 128 * 4);
  for (int i = 0; i < 100; i++) B[128 + i] = t[250 - i];
  RUN_OK(r, run_prefill_cached(r, B, nb, NULL, 0, &reused) || run_logits_last(r, a));
  CHECK(reused == 128, "landmark: resumes at 128, reused %d", reused);
  run_set_chunk(r, 128);
  RUN_OK(r, run_prefill(r, B, nb) || run_logits_last(r, b));
  run_set_chunk(r, 1 << 20);
  test_same("landmark: logits = a cold prefill ended in a chunk at 128", a, b, MODEL_VOCAB * 4);

  // the live state: B is live; five decode steps, then a prompt that continues all of it
  for (int i = 0; i < 5; i++) RUN_OK(r, run_step(r, t[10 + i], nb + i, NULL));
  memcpy(C, B, (size_t)nb * 4);
  for (int i = 0; i < 5; i++) C[nb + i] = t[10 + i];
  for (int i = 0; i < 30; i++) C[nb + 5 + i] = t[40 + i];
  RUN_OK(r, run_prefill_cached(r, C, nb + 35, NULL, 0, &reused));
  CHECK(reused == nb + 5, "live state: reused %d, want %d", reused, nb + 5);

  // an edited last message: landmarks 64, 128, 192 of a 300-token prompt; the edit changes it after 192
  const int w3[] = {64, 128, 192};
  RUN_OK(r, run_prefill(r, t, 300));
  RUN_OK(r, run_prefill_cached(r, t, 300, w3, 3, &reused));
  memcpy(B, t, 192 * 4);
  for (int i = 0; i < 90; i++) B[192 + i] = t[299 - i];
  RUN_OK(r, run_prefill_cached(r, B, 282, NULL, 0, &reused) || run_logits_last(r, a));
  CHECK(reused == 192, "edit: resumes at 192, reused %d", reused);
  RUN_OK(r, run_prefill(r, t + 11, 300));   // another prompt first, so that no state is a prefix of B
  RUN_OK(r, run_prefill_cached(r, B, 282, w3, 3, &reused) || run_logits_last(r, b));
  CHECK(reused == 0, "edit: the reference is cold, reused %d", reused);
  test_same("edit: logits = a cold prefill with the same landmarks", a, b, MODEL_VOCAB * 4);

  // a cancelled prefill, then the same prompt again (a prompt no state above is a prefix of)
  run_set_chunk(r, 100);
  polls = 0;
  run_set_cancel(r, cancel_after_first, NULL);
  const int rc = run_prefill_cached(r, t + 5, 300, NULL, 0, &reused);
  run_set_cancel(r, NULL, NULL);
  CHECK(rc == 1, "cancel: a prefill the client leaves returns 1, not %d", rc);
  RUN_OK(r, run_prefill_cached(r, t + 5, 300, NULL, 0, &reused) || run_logits_last(r, a));
  CHECK(reused == 100, "cancel: the finished chunk is kept, reused %d", reused);
  RUN_OK(r, run_prefill(r, t + 5, 300) || run_logits_last(r, b));
  test_same("cancel: logits = a cold prefill in the same chunks", a, b, MODEL_VOCAB * 4);
  run_set_chunk(r, 1 << 20);
  free(a); free(b);
}

static void verify_case(run *r, const int32_t *tok, int n0, int M, int cn) {
  char tag[64];
  snprintf(tag, sizeof tag, "verify %d rows at %d, commit %d", M, n0, cn);
  const int ns = cn + M + 1;
  float *ls = malloc((size_t)ns * V * 4), *lv = malloc((size_t)M * V * 4);
  int32_t am[16];
  long sz[4];
  run_state_sizes(r, sz, sz + 1, sz + 2, sz + 3);
  uint16_t *st[2][4];
  for (int i = 0; i < 2; i++)
    for (int k = 0; k < 4; k++) st[i][k] = malloc((size_t)sz[k] * 2);
  RUN_OK(r, run_prefill(r, tok, n0));
  for (int i = 0; i < ns; i++) {
    RUN_OK(r, run_step(r, tok[n0 + i], n0 + i, ls + (size_t)i * V));
    if (i + 1 == cn) RUN_OK(r, run_state_read(r, st[0][0], st[0][1], st[0][2], st[0][3]));
  }
  RUN_OK(r, run_prefill(r, tok, n0));
  RUN_OK(r, run_verify(r, tok + n0, M, n0, lv, am));
  for (int i = 0; i < M; i++) {
    test_same(tag, ls + (size_t)i * V, lv + (size_t)i * V, V * 4);
    CHECK(am[i] == argmax_row(lv + (size_t)i * V), "%s: first verify row %d: device argmax %d, host %d", tag, i, am[i], argmax_row(lv + (size_t)i * V));
  }
  RUN_OK(r, run_verify_commit(r, cn));
  RUN_OK(r, run_state_read(r, st[1][0], st[1][1], st[1][2], st[1][3]));
  static const char *part[4] = {"GDN recurrence", "conv window", "n-gram conv state", "open block's raw keys"};
  for (int k = 0; k < 3; k++) {
    char what[160];
    snprintf(what, sizeof what, "%s: %s after the commit = after %d decode steps", tag, part[k], cn);
    test_same(what, st[0][k], st[1][k], (size_t)sz[k] * 2);
  }
  const long layers = sz[3] / 512, open = (n0 + cn) % 4;   // per attention layer: 4 rows of 128 keys, the first (position % 4) of them hold the open block's
  for (long l = 0; l < layers; l++) {
    char what[160];
    snprintf(what, sizeof what, "%s: %s of layer %ld after the commit = after %d decode steps", tag, part[3], l, cn);
    test_same(what, st[0][3] + l * 512, st[1][3] + l * 512, (size_t)open * 128 * 2);
  }
  RUN_OK(r, run_verify(r, tok + n0 + cn, M, n0 + cn, lv, am));
  for (int i = 0; i < M; i++) {
    test_same(tag, ls + (size_t)(cn + i) * V, lv + (size_t)i * V, V * 4);
    CHECK(am[i] == argmax_row(lv + (size_t)i * V), "%s: second verify row %d: device argmax %d, host %d", tag, i, am[i], argmax_row(lv + (size_t)i * V));
  }
  RUN_OK(r, run_verify_commit(r, M));
  RUN_OK(r, run_step(r, tok[n0 + cn + M], n0 + cn + M, lv));
  test_same(tag, ls + (size_t)(cn + M) * V, lv, V * 4);   // the step after both commits
  for (int i = 0; i < 2; i++)
    for (int k = 0; k < 4; k++) free(st[i][k]);
  free(ls);
  free(lv);
}


static run *r;
static float *lg;

// n tokens after the prompt: once a token at a time, once by drafted steps; both from a cold prefill and the same first token.
static void drafted_case(const char *tag, const int32_t *p, int np, int n, float temp, double min_tps) {
  int32_t *a = malloc((size_t)(n + 16) * 4), *b = malloc((size_t)(n + 16) * 4);
  RUN_OK(r, run_set_sampling(r, temp, 0.95f, 20, 7));
  RUN_OK(r, run_prefill(r, p, np) || run_logits_last(r, lg));
  const int32_t first = first_token(lg, temp, 7);
  a[0] = first;
  RUN_OK(r, run_greedy_begin(r, first, np));
  for (int i = 1; i < n; i++) RUN_OK(r, run_greedy_step(r, &a[i]));
  RUN_OK(r, run_prefill(r, p, np));
  b[0] = first;
  RUN_OK(r, run_spec_begin(r, first));
  int have = 1, steps = 0, drafted = 0;
  while (have < n) {
    int nout = 0, nd = 0;
    RUN_OK(r, run_spec_step(r, b + have, &nout, &nd, NULL));
    have += nout;
    steps++;
    drafted += nd > 0;
  }
  int diff = -1;
  for (int i = 0; i < n && diff < 0; i++)
    if (a[i] != b[i]) diff = i;
  const double tps = (double)(have - 1) / steps;
  CHECK(diff < 0, "%s: drafted tokens differ from the plain decoder's at %d", tag, diff);
  CHECK(drafted == steps, "%s: %d of %d steps had no drafts", tag, steps - drafted, steps);
  CHECK(tps >= min_tps, "%s: %.2f tokens a step, want at least %.2f", tag, tps, min_tps);
  free(a);
  free(b);
}

// The chat prompt (no thinking) of a request that asks the model to re-emit the code with one name changed.
static int32_t *copy_prompt(const tok *t, int *n) {
  jbuf req = {0};
  jb_puts(&req, "[{\"role\": \"user\", \"content\": ");
  jbuf body = {0};
  jb_puts(&body, "```c\n");
  jb_puts(&body, sample_code());
  jb_puts(&body, "```\nRename `ring_push` to `ring_put` everywhere in this file and reply with the complete updated file only.");
  jb_str(&req, body.p, body.n);
  jb_puts(&req, "}]");
  char err[256];
  jv *msgs = json_parse(req.p, req.n, err, sizeof err);
  if (!msgs) { printf("  FAILED: the request does not parse: %s\n", err); exit(TEST_FAIL); }
  const chat_opts o = {0, NULL, -1, NULL, NULL};
  ids out = {0};
  if (chat_encode(t, msgs, NULL, &o, &out, err, sizeof err)) { printf("  FAILED: chat_encode: %s\n", err); exit(TEST_FAIL); }
  int32_t *v = malloc(out.n * 4);
  memcpy(v, out.v, out.n * 4);
  *n = (int)out.n;
  ids_free(&out);
  json_free(msgs);
  jb_free(&req);
  jb_free(&body);
  return v;
}


int main(void) {
  test_model m;
  test_model_open(&m);
  int32_t *t = text_stream(m.tk, 2200);
  run *rn = test_model_run(&m, &cfg);
  paths(rn, t, 300, 128, "300 tokens");
  paths(rn, t, 2200, 700, "2200 tokens");
  run_free(rn);
  rn = test_model_run(&m, &cfg);
  cache(rn, t);
  run_free(rn);
  free(t);

  rn = test_model_run(&m, &cfg);
  int32_t *tok = text_stream(m.tk, 5100);
  static const int cases[][3] = {{1000, 8, 8}, {1000, 8, 3}, {1000, 8, 5}, {2045, 8, 5}, {3001, 16, 16}, {3000, 16, 1}, {5000, 8, 2}};
  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) verify_case(rn, tok, cases[i][0], cases[i][1], cases[i][2]);
  free(tok);

  // drafting sets the sampling of the run: last
  r = rn;
  lg = malloc(MODEL_VOCAB * 4);
  int nc, nm, np, ny;
  int32_t *code = text_ids(m.tk, sample_code(), &nc), *md = text_ids(m.tk, sample_md(), &nm), *prose = text_ids(m.tk, sample_prose(), &np), *copy = copy_prompt(m.tk, &ny);
  // the floors only separate a working drafter from a mis-wired one (about 1 token a step); a numerics change that moves the text moves the rate by a few percent
  drafted_case("code, greedy", code, nc, 120, 0, 2.4);
  drafted_case("markdown, greedy", md, nm, 120, 0, 1.9);   // its answer is a near-tie from re-emitting the prompt, which the copied tail drafts 16 at a time (5.9)
  drafted_case("prose, greedy", prose, np, 120, 0, 1.4);
  drafted_case("code, drawn", code, nc, 120, 1.0f, 2.6);
  drafted_case("copying edit, greedy", copy, ny, 160, 0, 9.0);
  drafted_case("copying edit, drawn", copy, ny, 160, 1.0f, 9.0);
  run_free(rn);
  return test_end();
}
