// The run loop of Inkling-2-Mini on the real model. Paths: the last position's logits are the same bits whatever the path to it, except that a prefill and decode steps agree only within
// the numerics contract (engine/test/contract.h: the prefill and the split-KV kernels sum in another order).
//   (a) one prefill; (b) the same in chunks of 700 (the convolution states and the K / V caches carry across chunks); (c) a prefill and decode steps (the contract);
//   (d) a short prefill resumed by run_prefill_cached; (e) a conversation's next turn: a prompt, a 20-token reply, then a prompt that extends the first one
//   differently, which must resume from the first prompt's end and equal its own cold prefill; (f) drafted decode's verify step: 24 tokens fed as verify
//   chunks of 8 rows with a partial commit give every row's, and every later plain step's, logits of the 24 plain steps.
// The document is longer than the sliding layers' ring of 4,096 rows, so the ring wraps (inside a chunk of (b)).
// Drafted decode of the model (run_spec_step with the model's own drafter) gives the plain decoder's tokens bit for bit: greedy on a code, a markdown and a prose prompt, and
// drawn (temperature 1, top_k 20, top_p 0.95, one seed: a draw depends on the seed and the position only, and the verify rows' logits are the one-token steps'). The drafter
// must also work: the drafts of the code and the prose are accepted often enough that a step yields well over one token (a mis-wired drafter, or taps read at the wrong
// layers, gives about one: it is the only source of drafts).
#include "model_test.h"
#include "sample.h"
#include "spec_gap_test.h"

#define N 4400
#define RESUME (N - 50)

static float *logits(void) { return malloc((size_t)MODEL_VOCAB * 4); }
static int same(const char *what, const float *a, const float *b) { return contract_logits(what, a, b, MODEL_VOCAB); }
static int exact(const char *what, const float *a, const float *b) { return test_same(what, a, b, (size_t)MODEL_VOCAB * 4); }

static void paths(test_model *m, run *r) {
  const int32_t *t = test_prose(m, N, 1);
  float *a = logits(), *b = logits();

  RUN_OK(r, run_prefill(r, t, N) || run_logits_last(r, a));
  run_set_chunk(r, 700);
  RUN_OK(r, run_prefill(r, t, N) || run_logits_last(r, b));
  exact("prefill in chunks of 700", a, b);
  run_set_chunk(r, 1 << 20);

  const int steps = 3;
  RUN_OK(r, run_prefill(r, t, N - steps));
  for (int i = N - steps; i < N; i++) RUN_OK(r, run_step(r, t[i], i, b));
  same("prefill and decode steps", a, b);

  int reused = 0;
  RUN_OK(r, run_prefill(r, t, RESUME) || run_prefill_cached(r, t, N, NULL, 0, &reused) || run_logits_last(r, b));
  exact("prefill resumed by run_prefill_cached", a, b);
  CHECK(reused == RESUME, "the resumed prefill reuses the live state: %d of %d tokens", reused, RESUME);

  // B shares the first RESUME tokens with the prompt and goes on with the tokens from RESUME + 30 on (not the 20 the reply fed)
  int32_t *B = malloc((size_t)N * 4);
  const int nb = N - 30;
  for (int i = 0; i < nb; i++) B[i] = i < RESUME ? t[i] : t[i + 30];
  RUN_OK(r, run_prefill(r, B, nb) || run_logits_last(r, a));
  RUN_OK(r, run_prefill(r, t, RESUME));
  for (int i = RESUME; i < RESUME + 20; i++) RUN_OK(r, run_step(r, t[i], i, NULL));
  RUN_OK(r, run_prefill_cached(r, B, nb, NULL, 0, &reused) || run_logits_last(r, b));
  exact("a conversation's next turn against its cold prefill", a, b);
  CHECK(reused == RESUME, "the next turn resumes from the end of the first prompt: %d of %d tokens", reused, RESUME);

  const int base = N - 24;
  float *plain = malloc((size_t)24 * MODEL_VOCAB * 4), *ver = malloc((size_t)8 * MODEL_VOCAB * 4);
  RUN_OK(r, run_prefill(r, t, base));
  for (int i = 0; i < 24; i++) RUN_OK(r, run_step(r, t[base + i], base + i, plain + (size_t)i * MODEL_VOCAB));
  RUN_OK(r, run_prefill(r, t, base) || run_verify(r, t + base, 8, base, ver, NULL));
  for (int i = 0; i < 8; i++) exact("verify chunk 1 row", plain + (size_t)i * MODEL_VOCAB, ver + (size_t)i * MODEL_VOCAB);
  RUN_OK(r, run_verify_commit(r, 5) || run_verify(r, t + base + 5, 8, base + 5, ver, NULL));
  for (int i = 0; i < 8; i++) exact("verify chunk 2 row (after a partial commit)", plain + (size_t)(5 + i) * MODEL_VOCAB, ver + (size_t)i * MODEL_VOCAB);
  RUN_OK(r, run_verify_commit(r, 8));
  for (int i = 13; i < 24; i++) {
    RUN_OK(r, run_step(r, t[base + i], base + i, b));
    exact("plain step after the verify chunks", plain + (size_t)i * MODEL_VOCAB, b);
  }
}

static const char *const CODE =
  "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n"
  "typedef struct node {\n  char *key;\n  int value;\n  struct node *next;\n} node;\n\n"
  "typedef struct {\n  node **buckets;\n  size_t nbuckets;\n  size_t count;\n} table;\n\n"
  "static size_t hash_key(const char *key) {\n  size_t h = 5381;\n  for (const unsigned char *p = (const unsigned char *)key; *p; p++) h = h * 33 + *p;\n  return h;\n}\n\n"
  "static table *table_new(size_t nbuckets) {\n  table *t = malloc(sizeof *t);\n  t->buckets = calloc(nbuckets, sizeof *t->buckets);\n  t->nbuckets = nbuckets;\n  t->count = 0;\n  return t;\n}\n\n"
  "static node *table_find(const table *t, const char *key) {\n  for (node *n = t->buckets[hash_key(key) % t->nbuckets]; n; n = n->next)\n    if (!strcmp(n->key, key)) return n;\n  return NULL;\n}\n\n"
  "static void table_put(table *t, const char *key, int value) {\n  node *n = table_find(t, key);\n  if (n) {\n    n->value = value;\n    return;\n  }\n  size_t i = hash_key(key) % t->nbuckets;\n"
  "  n = malloc(sizeof *n);\n  n->key = strdup(key);\n  n->value = value;\n  n->next = t->buckets[i];\n  t->buckets[i] = n;\n  t->count++;\n}\n\n"
  "static int table_get(const table *t, const char *key, int fallback) {\n  node *n = table_find(t, key);\n  return n ? n->value : fallback;\n}\n\n"
  "static void table_free(table *t) {\n  for (size_t i = 0; i < t->nbuckets; i++) {\n    node *n = t->buckets[i];\n    while (n) {\n      node *next = n->next;\n      free(n->key);\n      free(n);\n      n = next;\n    }\n  }\n"
  "  free(t->buckets);\n  free(t);\n}\n\n"
  "int main(void) {\n  table *t = table_new(64);\n  table_put(t, \"alpha\", 1);\n  table_put(t, \"beta\", 2);\n  table_put(t, \"gamma\", 3);\n  printf(\"%d\\n\", table_get(t, \"beta\", -1));\n";

static const char *const MARKDOWN =
  "# Installing the toolkit\n\nThis guide describes how to install the toolkit on a fresh machine and how to check that the installation works.\n\n"
  "## Requirements\n\n- A 64-bit Linux system with a recent kernel\n- At least 16 GB of memory\n- A compiler that supports C11\n- About 20 GB of free disk space\n\n"
  "## Steps\n\n1. Download the release archive from the project page.\n2. Unpack the archive into a directory of your choice.\n3. Run the setup script and answer the questions it asks.\n"
  "4. Add the `bin` directory to your `PATH`.\n5. Run `toolkit --version` to check the installation.\n\n"
  "## Configuration\n\nThe toolkit reads its settings from `config.yml` in the current directory. The most important options are:\n\n"
  "| Option | Default | Meaning |\n| --- | --- | --- |\n| `threads` | 4 | Number of worker threads |\n| `cache_dir` | `./cache` | Where downloaded files are kept |\n| `log_level` | `info` | How much is written to the log |\n\n"
  "## Troubleshooting\n\nIf the setup script fails, read the log file in the `logs` directory. The most common problems are a missing compiler and too little free disk space.\n\n"
  "## Frequently asked questions\n\n### How do I update the toolkit?\n\nDownload the newest archive and repeat the steps above.\n\n### How do I remove the toolkit?\n\n";

static const char *const PROSE =
  "The old lighthouse keeper woke before dawn, as he had done every morning for thirty years. The sea was quiet and the sky over the harbor was the color of pale iron. "
  "He lit the stove, put the kettle on, and stood for a while at the window, watching the first boats leave the harbor one by one. "
  "Nobody on the mainland remembered when the light had last been needed. The ships had learned to find their way with instruments, and the little lamp at the top of the tower "
  "turned every night for no one but the gulls. Still, he climbed the one hundred and twelve steps each evening, wiped the glass, and wound the clockwork, because his father "
  "had done it before him, and his grandfather before that. On this particular morning a letter lay on the table. It had come with the supply boat the day before, and he had not "
  "yet had the courage to open it. It was from the office that paid his small salary, and he suspected that it said what he had feared for years. He poured the tea, sat down, "
  "and slowly broke the seal. The letter was short. The lighthouse, it said, would be";

typedef struct { int equal, first_diff, steps; double tps; int32_t *plain, *drafted; } outcome;

// n tokens generated by the plain greedy chain and by drafted steps from the same prefill; temp > 0 draws them (the first on the host, as the server does)
static outcome compare(run *r, const int32_t *p, int np, int n, float temp) {
  float *lg = malloc((size_t)MODEL_VOCAB * 4);
  int32_t *a = malloc((size_t)(n + 16) * 4), *b = malloc((size_t)(n + 16) * 4);
  RUN_OK(r, run_set_sampling(r, temp, 0.95f, 20, 7) || run_prefill(r, p, np) || run_logits_last(r, lg));
  int32_t first = i2m_argmax(lg);
  if (temp > 0) {
    sampler sm;
    sampler_init(&sm, temp, 0.95f, 20, 7);
    first = sampler_pick(&sm, lg, MODEL_VOCAB);
  }
  a[0] = b[0] = first;
  RUN_OK(r, run_greedy_begin(r, first, np));
  for (int i = 1; i < n; i++) RUN_OK(r, run_greedy_step(r, &a[i]));
  RUN_OK(r, run_prefill(r, p, np) || run_spec_begin(r, first));
  int have = 1, steps = 0;
  while (have < n) {
    int nout = 0;
    RUN_OK(r, run_spec_step(r, b + have, &nout, NULL, NULL));
    have += nout;
    steps++;
  }
  outcome o = {1, -1, steps, (double)(have - 1) / steps, a, b};
  for (int i = 0; i < n && o.equal; i++)
    if (a[i] != b[i]) { o.equal = 0; o.first_diff = i; }
  free(lg);
  return o;
}

static void drafted(test_model *m, run *r) {
  const struct { const char *name, *text; float temp, min_tps; } cases[] = {{"code", CODE, 0, 3.5f}, {"markdown", MARKDOWN, 0, 1.6f}, {"prose", PROSE, 0, 1.3f}, {"code, drawn", CODE, 1.0f, 2.5f}};   // a draw of one seed: the drafts it accepts move by a third with any change of the numerics (3.3 to 4.4); the greedy code case holds the drafter to 3.5
  for (int c = 0; c < 4; c++) {
    ids p = i2m_encode(m, cases[c].text);
    const outcome o = compare(r, p.v, (int)p.n, 80, cases[c].temp);
    CHECK(o.equal, "%s: drafted tokens equal the plain decoder's (first difference at %d)", cases[c].name, o.first_diff);
    free(o.plain); free(o.drafted);
    CHECK(o.tps >= cases[c].min_tps, "%s: %.2f tokens per step (at least %.1f)", cases[c].name, o.tps, cases[c].min_tps);
    ids_free(&p);
  }
}

int main(void) {
  test_model m;
  test_model_open(&m);
  run *r = test_model_run(&m, &(run_cfg){.kv_tokens = 8192});
  paths(&m, r);
  spec_gap(r, test_prose(&m, 600, 2), 600);
  drafted(&m, r);   // sets the run's sampling: last
  return test_end();
}
