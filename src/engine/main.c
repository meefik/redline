#define _POSIX_C_SOURCE 200809L
// One model's engine (AGENTS.md, Reference; users: README.md): `score`, `bench` and the `worker` behind `redline serve`. The redline executable (src/cli/) carries each model's
// engine and runs the one a weights file's header names.
// The model: --model DIR (a folder of parts or one .red file, anywhere after the command). The redline executable passes it (from its --models DIR NAME) and
// takes no --model of its own.
//   redline score   KL / top-1 / PPL ratio / bpw on the model's own reference (ref.red), against the numbers expected of these weights (score_ref)
//   redline score <tokens.i32> <ids.i32> <out-prefix> [from]   scorer statistics of a token sequence (writes <prefix>.xlookup, <prefix>.xrows)
//   redline bench [--models DIR] [--ctx N,N,...] [--concurrent N,N,...] [--runs N] [--max-tokens N] [--temperature TEMP] [--top-p TOPP] [--top-k TOPK] [--seed SEED] [--enable-thinking 0|1] [--kv-gpu-tokens N] [--spec-rows W] [--text FILE | --prompt "<text>"|-] [--json]   speed on a fixed text (cmd_bench)
//   redline worker [--model DIR] [options]   one model behind `redline serve` (cmd_worker)
//   redline help (-h, --help)   the usage, on stdout
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <time.h>

#include "chat.h"
#include "json.h"
#include "model_api.h"
#include "sample.h"
#include <math.h>
#include "dev.h"
#include "red.h"
#include "run.h"
#include "serve.h"
#include "tok.h"
#include "weights.h"

static const char *g_model;   // --model, which redline gives from --models DIR NAME
static run_cfg g_cfg;   // run's, score's and bench's (all zero, as run_new, but score's pool and bench's sessions)

static int opt_num(const char *name, const char *v, double lo, double hi, double *out);

// Takes --model DIR out of argv (from index `from`) into g_model; returns the new argc, or -1 on a missing value.
static int take_options(int argc, char **argv, int from) {
  int w = from;
  for (int i = from; i < argc; i++) {
    if (!strcmp(argv[i], "--model")) {
      if (i + 1 >= argc || !argv[i + 1][0]) { fprintf(stderr, "--model needs a folder\n"); return -1; }
      g_model = argv[++i];
    } else argv[w++] = argv[i];
  }
  return w;
}

static int open_model(red *r, char *err, size_t errn) {
  if (!g_model) { snprintf(err, errn, "no --model DIR"); return -1; }
  return red_open(r, g_model, err, errn);
}

static int32_t *read_i32(const char *path, size_t *n) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
  fseek(f, 0, SEEK_END);
  long sz = ftell(f);
  rewind(f);
  int32_t *v = malloc((size_t)sz + 4);
  if (fread(v, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(v); return NULL; }
  fclose(f);
  *n = (size_t)sz / 4;
  return v;
}

static double now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

// all of stdin, in a malloc'd buffer; *len its size
static char *read_stdin(size_t *len) {
  size_t cap = 1 << 20, n = 0, k;
  char *s = malloc(cap);
  while ((k = fread(s + n, 1, cap - n, stdin)) > 0) {
    n += k;
    if (n == cap) s = realloc(s, cap *= 2);
  }
  *len = n;
  return s;
}

// a whole file, in a malloc'd buffer; *len its size (NULL after the message if it cannot be read)
static char *read_file(const char *path, size_t *len) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); return NULL; }
  size_t cap = 1 << 20, n = 0, k;
  char *s = malloc(cap);
  while ((k = fread(s + n, 1, cap - n, f)) > 0) {
    n += k;
    if (n == cap) s = realloc(s, cap *= 2);
  }
  fclose(f);
  *len = n;
  return s;
}

// One document: prefill (always from an empty state, so documents in one process are scored as in separate ones), then the scorer's rows to
// <prefix>.xlookup and <prefix>.xrows
static int score_doc(run *rn, const char *tpath, const char *ipath, const char *prefix, int from) {
  size_t nt, ni;
  int32_t *tokens = read_i32(tpath, &nt), *ids = read_i32(ipath, &ni);
  int rc = 1;
  const int T = (int)nt, rows = T - 1 - from;
  float *xlp = NULL, *xrows = NULL;
  if (!tokens || !ids) goto out;
  if (from < 0 || rows < 1 || ni != (size_t)rows * SCORE_IDS) { fprintf(stderr, "%s: %zu values, expected %d rows x %d\n", ipath, ni, rows, SCORE_IDS); goto out; }
  xlp = malloc((size_t)rows * SCORE_IDS * 4);
  xrows = malloc((size_t)rows * SCORE_XROW * 4);
  if (run_prefill(rn, tokens, T) || run_score(rn, from, ids, xlp, xrows)) { fprintf(stderr, "%s\n", run_error(rn)); goto out; }
  char path[4096];
  snprintf(path, sizeof path, "%s.xlookup", prefix);
  FILE *f = fopen(path, "wb");
  if (!f || fwrite(xlp, 4, (size_t)rows * SCORE_IDS, f) != (size_t)rows * SCORE_IDS || fclose(f)) { fprintf(stderr, "cannot write %s\n", path); goto out; }
  snprintf(path, sizeof path, "%s.xrows", prefix);
  f = fopen(path, "wb");
  if (!f || fwrite(xrows, 4 * SCORE_XROW, (size_t)rows, f) != (size_t)rows || fclose(f)) { fprintf(stderr, "cannot write %s\n", path); goto out; }
  rc = 0;
out:
  free(tokens); free(ids); free(xlp); free(xrows);
  return rc;
}

// IEEE half to float (log-probabilities are at most 0 and above -30 here, so no subnormal or infinity needs care beyond the arithmetic)
static float half_to_float(unsigned h) {
  const int e = h >> 10 & 31;
  const float m = (float)(h & 1023), s = h >> 15 ? -1.f : 1.f;
  return s * (e ? ldexpf(m + 1024.f, e - 25) : ldexpf(m, -24));
}

// Bits per weight of the target model: the bytes of every tensor the engine uploads (scales included) over the number of weights they hold. Not
// counted: host-only tensors, the tokenizer, meta, the drafter, the vision tower (no text weights) and ref.red (the score measures the target). A trellis tensor's last dimension is
// 8 words a 256-row block and column, so it holds 256 weights for each index of the others (3-6 bits a weight, whatever the layout: dense, expert, embedding);
// a scale tensor (`.tq_scale`, `.tq_gscale`, `.q8s`) holds none.
static double model_bpw(const red *r) {
  double bytes = 0, n = 0;
  for (int p = 0; p < r->np; p++)
    for (uint32_t i = 0; i < r->part[p].n; i++) {
      const red_ent *e = &r->part[p].ent[i];
      const size_t L = strlen(e->name);
      if ((e->flags & RED_HOST) || !strncmp(e->name, "tok.", 4) || !strncmp(e->name, "meta.", 5) || !strncmp(e->name, "ref.", 4) || !strncmp(e->name, "drafter.", 8) || !strncmp(e->name, "vision.", 7)) continue;
      bytes += (double)e->nbytes;
      const int tq = L > 9 && !strcmp(e->name + L - 9, ".tq_words");
      if (tq) {
        double rows = 256;
        for (unsigned d = 0; d + 1 < (e->flags & 0xff); d++) rows *= (double)e->shape[d];
        n += rows;
      } else if (!(L > 9 && !strcmp(e->name + L - 9, ".tq_scale")) && !(L > 10 && !strcmp(e->name + L - 10, ".tq_gscale")) && !(L > 4 && !strcmp(e->name + L - 4, ".q8s"))) n += (double)red_numel(e);
    }
  return n ? 8 * bytes / n : 0;
}

// `score` with no files: the model's own reference (ref.red, written by the packer): the bf16 model's 512 best tokens (3-byte ids) and their log-probabilities (halves) on a fixed
// text, and the numbers this build of the weights measured on it. Each document is prefilled from an empty state and scored; per row, the KL of the
// reference's distribution (its 512 best plus the mass outside them) from the model's over the same buckets, whether the model's best token is the
// reference's, and both NLLs of the next token. Prints the means against the expected ones.
static int score_ref(const red *r, run *rn) {
  static const char *const need[] = {"ref.tokens", "ref.docs", "ref.top_ids", "ref.top_logp", "ref.rows"};
  const red_ent *e[5];
  for (int i = 0; i < 5; i++)
    if (!(e[i] = red_find(r, need[i]))) { fprintf(stderr, "ref.red has no %s\n", need[i]); return 1; }
  const int32_t *tokens = red_data(r, e[0]), *docs = red_data(r, e[1]);
  const uint8_t *ids3 = red_data(r, e[2]), *lp2 = red_data(r, e[3]);
  const float *rows = red_data(r, e[4]);
  const long ndocs = (long)e[1]->shape[0], nrows = (long)e[2]->shape[0];
  // The expected numbers are optional, each one: ref.expect holds the first n of KL, top-1, PPL ratio and bpw (an older packer wrote 3), and a row it does not
  // cover shows "-" and cannot differ.
  const red_ent *ee = red_find(r, "ref.expect");
  const int nexpect = ee ? (int)ee->shape[0] : 0;
  if (ee && (ee->dtype != RED_F32 || (ee->flags & 0xff) != 1 || nexpect > 4)) { fprintf(stderr, "ref.red: ref.expect is not up to 4 floats\n"); return 1; }
  const float *expect = ee ? red_data(r, ee) : NULL;
  if (e[2]->dtype != RED_U8 || e[3]->dtype != RED_U8 || (e[2]->flags & 0xff) != 3 || (e[3]->flags & 0xff) != 3 || e[2]->shape[1] != SCORE_IDS || e[2]->shape[2] != 3 ||
      e[3]->shape[0] != (uint64_t)nrows || e[3]->shape[1] != SCORE_IDS || e[3]->shape[2] != 2 || e[4]->shape[0] != (uint64_t)nrows) {
    fprintf(stderr, "ref.red: tables of other shapes than [rows, %d, 3] ids and [rows, %d, 2] log-probabilities\n", SCORE_IDS, SCORE_IDS);
    return 1;
  }
  long maxr = 0;
  for (long d = 0; d < ndocs; d++) maxr = docs[2 * d] - 1 - docs[2 * d + 1] > maxr ? docs[2 * d] - 1 - docs[2 * d + 1] : maxr;
  float *xlp = malloc((size_t)maxr * SCORE_IDS * 4), *xrows = malloc((size_t)maxr * SCORE_XROW * 4);
  int32_t *top_ids = malloc((size_t)maxr * SCORE_IDS * 4);   // one document's rows, unpacked
  float *top_lp = malloc((size_t)maxr * SCORE_IDS * 4);
  double kl = 0, nll_q = 0, nll_p = 0;
  long top1 = 0, row = 0, tok = 0;
  for (long d = 0; d < ndocs; d++) {
    const int T = docs[2 * d], from = docs[2 * d + 1], R = T - 1 - from;
    if (row + R > nrows) { fprintf(stderr, "ref.red: more rows in the documents than in the tables\n"); return 1; }
    for (size_t k = 0; k < (size_t)R * SCORE_IDS; k++) {
      const uint8_t *a = ids3 + ((size_t)row * SCORE_IDS + k) * 3, *b = lp2 + ((size_t)row * SCORE_IDS + k) * 2;
      top_ids[k] = a[0] | a[1] << 8 | a[2] << 16;
      top_lp[k] = half_to_float(b[0] | b[1] << 8);
    }
    if (run_prefill(rn, tokens + tok, T) || run_score(rn, from, top_ids, xlp, xrows)) { fprintf(stderr, "%s\n", run_error(rn)); return 1; }
    // KL(P || Q) over 513 buckets: the reference's 512 head ids plus one tail bucket holding the rest. The head's log-probabilities are recorded in
    // float, so P is renormalised by S = its head mass + tail mass: KL = A / S - log S, A = sum p (log p - log q). The model's tail mass q_T is
    // floored at the smallest normal double: when the head covers all of the model's mass it is 0, and the bucket then costs a large finite number
    // instead of an infinity that would poison the mean.
    for (int i = 0; i < R; i++, row++) {
      const float *lp = top_lp + (size_t)i * SCORE_IDS, *lq = xlp + (size_t)i * SCORE_IDS, *xr = xrows + (size_t)i * SCORE_XROW;
      const double pT = rows[3 * row + 2];
      double S = pT, A = 0;
      for (int j = 0; j < SCORE_IDS; j++) {
        const double p = exp((double)lp[j]);
        S += p;
        A += p * ((double)lp[j] - (double)lq[j]);
      }
      if (pT > 0) A += pT * (log(pT) - log(fmax((double)xr[0], DBL_MIN)));
      kl += A / S - log(S);
      top1 += (int32_t)xr[2] == top_ids[(size_t)i * SCORE_IDS];
      nll_q += xr[1];
      nll_p += rows[3 * row];
    }
    tok += T;
  }
  free(xlp);
  free(xrows);
  free(top_ids);
  free(top_lp);
  const double ratio = exp(nll_q / row) / exp(nll_p / row);
  printf("%s on its reference: %ld documents, %ld positions\n", MODEL_ID, ndocs, row);
  // the weights and the engine are deterministic: any difference at the printed digits is a fault (or other weights than ref.core names)
  const char *const name[4] = {"KL mean", "top-1", "PPL ratio", "bpw"}, *const fmt[4] = {"%.5f", "%.2f%%", "%.4f", "%.3f"};
  const double got[4] = {kl / row, 100.0 * top1 / row, ratio, model_bpw(r)}, want[4] = {nexpect > 0 ? expect[0] : 0, nexpect > 1 ? 100.0 * expect[1] : 0, nexpect > 2 ? expect[2] : 0, nexpect > 3 ? expect[3] : 0};
  int bad = 0;
  printf("%-14s %10s %10s\n", "", "measured", "expected");
  for (int i = 0; i < 4; i++) {
    char g[32], w[32] = "-";
    snprintf(g, sizeof g, fmt[i], got[i]);
    if (i < nexpect) snprintf(w, sizeof w, fmt[i], want[i]);
    const int diff = i < nexpect && strcmp(g, w);
    bad |= diff;
    printf("%-14s %10s %10s%s\n", name[i], g, w, diff ? "  differs" : "");
  }
  if (bad) fprintf(stderr, "score: measured differs from expected\n");
  return bad;
}

// `score - `: one document per stdin line, "<tokens.i32> <ids.i32> <out-prefix> <from>", with one load of the weights (a process for each of 66 documents
// spends most of its time loading); "scored <out-prefix>" goes to stdout after each. The lines are read first: the KV pool is sized to the longest
// document, not to the model's whole context, since scoring keeps every position's final stream resident.
typedef struct { char tp[4096], ip[4096], pre[4096]; int from; } score_job;

static long file_tokens(const char *path) {
  struct stat st;
  return stat(path, &st) ? 0 : st.st_size / 4;
}

static int cmd_score(int argc, char **argv) {
  const int list = argc == 3 && !strcmp(argv[2], "-"), own = argc == 2;
  if (!list && !own && argc < 5) {
    fprintf(stderr, "usage: redline score [--models DIR] NAME\n       redline score [--models DIR] NAME <tokens.i32> <ids.i32> <out-prefix> [from]\n       redline score [--models DIR] NAME -\n");
    return 2;
  }
  score_job *jobs = NULL;
  int nj = 0;
  long longest = !list && !own ? file_tokens(argv[2]) : 0;
  if (list) {
    char line[3 * 4096 + 64], extra[2];
    while (fgets(line, sizeof line, stdin)) {
      if (!(jobs = realloc(jobs, (size_t)(nj + 1) * sizeof *jobs))) return 1;
      score_job *j = &jobs[nj++];
      if (sscanf(line, "%4095s %4095s %4095s %d %1s", j->tp, j->ip, j->pre, &j->from, extra) != 4) { fprintf(stderr, "score -: expected \"<tokens.i32> <ids.i32> <out-prefix> <from>\", got: %s", line); return 2; }
      if (file_tokens(j->tp) > longest) longest = file_tokens(j->tp);
    }
  }
  char err[512];
  red r;
  if (open_model(&r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
  if (own && !red_find(&r, "ref.tokens")) {   // before the weights load: nothing to score
    fprintf(stderr, "the model carries no reference (no ref.red in its folder): score token files instead (redline help)\n");
    return 2;
  }
  if (dev_init()) { fprintf(stderr, "%s\n", dev_error()); return 1; }
  weights w;
  if (weights_load(&w, &r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
  const red_ent *d = own ? red_find(&r, "ref.docs") : NULL;
  for (uint64_t i = 0; d && i < d->shape[0]; i++) {
    const long n = ((const int32_t *)red_data(&r, d))[2 * i];
    if (n > longest) longest = n;
  }
  if (!g_cfg.kv_tokens) g_cfg.kv_tokens = (longest + 1023) / 1024 * 1024;
  run *rn = run_new_cfg(&r, &w, 1, &g_cfg, err, sizeof err);
  if (!rn) { fprintf(stderr, "%s\n", err); return 1; }
  if (own) return score_ref(&r, rn);
  if (!list) return score_doc(rn, argv[2], argv[3], argv[4], argc > 5 ? atoi(argv[5]) : 0);
  for (int i = 0; i < nj; i++) {
    if (score_doc(rn, jobs[i].tp, jobs[i].ip, jobs[i].pre, jobs[i].from)) return 1;
    printf("scored %s\n", jobs[i].pre);
    fflush(stdout);
  }
  printf("bpw %.9g\n", model_bpw(&r));   // for the packer, which records it beside the quality numbers it measures from these documents
  return 0;
}

// `bench`: speed with nothing but the model. The text is the model's own: a built-in request (prose and code, so that expert routing, the indexer and
// drafting see what they see in use) and the model's answer to it (sampled as `serve` samples), generated once before the timed runs, which also loads every kernel. Random
// tokens would mislead: routing, attention selection and drafts all follow the content.
// Fixed text instead (--text FILE, or the two the model's reference part carries as ref.bench.prose and ref.bench.code, each with its own tables): the contexts are
// the text's own tokens, read once, and no answer is made. A repeated answer is copied by the drafts, so it drafts far better than any other text, and the rate
// follows the answer the build happens to give; a text is the same for every build. The drafted run covers four windows (other starting points of the text),
// since the drafts follow the passage; a context longer than the text has no drafted row. Both modes print the tokens a drafted step gave a session.
// Sampling: --temperature, --top-p, --top-k (default serve's for a model without request_defaults) and --seed (default 1), the same draw `serve` makes
// for the seed, so that drafted steps are timed with the acceptance they get in use (greedy drafts accept more). Each run times, on N sessions that hold C tokens of the request and
// answer repeated (session i starts at another point of the text, so that the rows of a batch do not all route alike):
//   prefill        the sessions' prefills one after the other (the prefill and the last position's logits): the tok/s of one
//   decode         steps of all N sessions together (run_greedy_step for N = 1, else run_batch_step) until each has made 64 tokens: all the tokens per second
//   drafted decode the same with drafts (run_spec_step for N = 1, else run_batch_step on sessions that began a drafted loop). A model whose batched step has no
//                  drafts (it gives one token a session a step) shows n/a for N > 1. Drafted text equals the plain one where the verify pass rounds as a single
//                  step does; elsewhere a near-tie can go the other way, and the text departs (the numerics contract, AGENTS.md) (the answer drafted once, untimed: departs_at in --json)
// N > 1 needs a model that batches (run_batch_max) and a KV pool that holds N contexts (the model's kv.gpu_tokens).
// VRAM: the device's used memory, sampled after every phase, minus its use before the weights loaded (other processes' allocations are counted if they change).
static const char BENCH_REQUEST[] =
    "Write a practical guide to building a small key-value store in C for a reader who knows the language but has never written a storage engine. "
    "Start with a few paragraphs on the design: an append-only log on disk, an in-memory hash index from keys to file offsets, and compaction that "
    "rewrites the log without dead entries. Then give the complete code of the store, with a header, the implementation and a short command-line "
    "tool that puts, gets and deletes keys, with comments that explain the choices. End with how you would test it, which failures matter most "
    "(a crash in the middle of a write, a full disk, a corrupted record) and what you would change to make it safe for several threads.";

typedef struct { double v[16]; int n; } bench_stat;   // one metric over the runs
static void stat_add(bench_stat *s, double x) { if (s->n < 16) s->v[s->n++] = x; }
static int cmp_dbl(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void print_json_str(const char *s) {
  jbuf b = {0};
  jb_str(&b, s, strlen(s));
  fputs(b.p, stdout);
  jb_free(&b);
}
static void stat_mmm(bench_stat *s, double out[3]) {   // min, median, max
  qsort(s->v, (size_t)s->n, sizeof s->v[0], cmp_dbl);
  out[0] = s->v[0];
  out[1] = s->n % 2 ? s->v[s->n / 2] : (s->v[s->n / 2 - 1] + s->v[s->n / 2]) / 2;
  out[2] = s->v[s->n - 1];
}

// a table cell: the median, and with more than one run "± N", N the farther of min and max from it, so that the range
// covers every run (half the range would hide a lopsided outlier)
static void bench_cell(char *buf, size_t n, const double m[3], int dec, int runs, double div) {
  const double d = fmax(m[1] - m[0], m[2] - m[1]) / div;
  if (runs > 1) snprintf(buf, n, "%.*f ± %.*f", dec, m[1] / div, dec, d);
  else snprintf(buf, n, "%.*f", dec, m[1] / div);
}

// a table row; with per > 1 also the cell divided by the sessions' number. The cells are padded by hand: "±" is two bytes
static void bench_row(const char *label, bench_stat *s, int dec, int per, int runs) {
  double m[3];
  char a[48], b[48];
  stat_mmm(s, m);
  bench_cell(a, sizeof a, m, dec, runs, 1);
  printf("%-24s %*s", label, runs > 1 ? 19 : 18, a);
  if (per > 1) {
    bench_cell(b, sizeof b, m, dec, runs, per);
    printf(" %*s", runs > 1 ? 21 : 20, b);
  }
  printf("\n");
}

static size_t bench_used, bench_base;
static void bench_mem(void) {
  size_t fr, tot;
  if (!dev_mem_info(&fr, &tot) && tot - fr > bench_used) bench_used = tot - fr;
}

// prefill of tokens[0..n) and the token its logits choose (a draw of sm); *ms the time of both
static int bench_prefill(run *rn, sampler *sm, float *logits, int nvocab, const int32_t *tokens, int n, int32_t *first, double *ms) {
  const double t0 = now_ms();
  if (run_prefill(rn, tokens, n) || run_logits_last(rn, logits)) return -1;
  if (ms) *ms = now_ms() - t0;
  for (int i = nvocab; i < MODEL_VOCAB; i++) logits[i] = -INFINITY;
  *first = sampler_pick(sm, logits, MODEL_VOCAB);
  return 0;
}

typedef struct { const char *name; ids tok; } bench_text;   // a fixed text and its tokens

static int cmd_bench(int argc, char **argv) {
  int ctx[8] = {16384}, nctx = 1, runs = 1, gen = 512, json = 0;
  int conc[8] = {1}, nconc = 1, maxs = 1;   // --concurrent: the numbers of sessions to time
  const char *prompt = BENCH_REQUEST;   // --prompt "<text>" ("-": stdin) instead
  const char *textfile = NULL;          // --text FILE: a fixed text instead of the request and answer repeated
  serve_opts so;                        // --temperature, --top-p, --top-k: serve's defaults for this model
  serve_opts_init(&so);
  int think = so.co.think != 0;         // --enable-thinking 0|1: the model's default, where unset (-1) is the template's: on
  uint64_t seed = 1;
  int spec_rows = 0;                    // --spec-rows W: every drafted step verifies W rows (the calibration of a model's row-cost table)
  int own_prompt = 0;
  size_t plen = sizeof BENCH_REQUEST - 1;
  const int decode_steps = 64;
  for (int i = 2; i < argc; i++) {
    double x;
    if (!strcmp(argv[i], "--json")) json = 1;
    else if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", argv[i]); return 2; }
    else if (!strcmp(argv[i], "--runs")) {
      if (opt_num(argv[i], argv[i + 1], 1, 16, &x)) return 2;
      runs = (int)x, i++;
    } else if (!strcmp(argv[i], "--max-tokens")) {
      if (opt_num(argv[i], argv[i + 1], 16, 8192, &x)) return 2;
      gen = (int)x, i++;
    } else if (!strcmp(argv[i], "--temperature")) {
      if (opt_num(argv[i], argv[i + 1], 0, 2, &so.temp)) return 2;
      i++;
    } else if (!strcmp(argv[i], "--top-p")) {
      if (opt_num(argv[i], argv[i + 1], 1e-6, 1, &so.top_p)) return 2;
      i++;
    } else if (!strcmp(argv[i], "--top-k")) {
      if (opt_num(argv[i], argv[i + 1], -1, 1e9, &x)) return 2;
      so.top_k = x < 1 ? 0 : (int)x, i++;
    } else if (!strcmp(argv[i], "--enable-thinking")) {
      if (opt_num(argv[i], argv[i + 1], 0, 1, &x)) return 2;
      think = (int)x, i++;
    } else if (!strcmp(argv[i], "--kv-gpu-tokens")) {
      if (opt_num(argv[i], argv[i + 1], 1024, 1e8, &x)) return 2;
      g_cfg.kv_tokens = (long)x, i++;
    } else if (!strcmp(argv[i], "--spec-rows")) {
      if (opt_num(argv[i], argv[i + 1], 1, 16, &x)) return 2;
      spec_rows = (int)x, i++;
    } else if (!strcmp(argv[i], "--seed")) {
      if (opt_num(argv[i], argv[i + 1], 0, 9e15, &x)) return 2;
      seed = (uint64_t)x, i++;
    } else if (!strcmp(argv[i], "--prompt")) {
      prompt = argv[i + 1], plen = strlen(prompt), own_prompt = 1, i++;
      if (!strcmp(prompt, "-")) prompt = read_stdin(&plen);
      if (!plen) { fprintf(stderr, "--prompt: empty\n"); return 2; }
    } else if (!strcmp(argv[i], "--text")) {
      textfile = argv[i + 1], i++;
    } else if (!strcmp(argv[i], "--ctx")) {
      nctx = 0;
      for (char *p = argv[++i], *e; *p; p = *e ? e + 1 : e) {
        const long c = strtol(p, &e, 10);
        if (e == p || (*e && *e != ',') || c < 256 || nctx == 8) { fprintf(stderr, "--ctx: up to 8 comma-separated lengths of at least 256, got \"%s\"\n", argv[i]); return 2; }
        ctx[nctx++] = (int)c;
      }
    } else if (!strcmp(argv[i], "--concurrent")) {
      nconc = 0;
      for (char *p = argv[++i], *e; *p; p = *e ? e + 1 : e) {
        const long c = strtol(p, &e, 10);
        if (e == p || (*e && *e != ',') || c < 1 || c > MODEL_MAX_CONCURRENT || c > 16 || nconc == 8) {
          fprintf(stderr, "--concurrent: up to 8 comma-separated counts of 1 to %d, got \"%s\"\n", MODEL_MAX_CONCURRENT < 16 ? MODEL_MAX_CONCURRENT : 16, argv[i]);
          return 2;
        }
        conc[nconc++] = (int)c;
        if (c > maxs) maxs = (int)c;
      }
    } else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
  }
  // the timed steps draw on the device (the host would time a pass that `serve` does not make, and has no drafts)
  if (so.temp > 0 && (so.top_k < 1 || so.top_k > RUN_SAMPLE_KMAX)) { fprintf(stderr, "--top-k: 1 to %d with a temperature above 0 (the device draws the tokens), got %d\n", RUN_SAMPLE_KMAX, so.top_k); return 2; }
  g_cfg.sessions = maxs;
  char err[512];
  red r;
  if (open_model(&r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
  tok *t = tok_load(&r, err, sizeof err);
  if (!t) { fprintf(stderr, "%s\n", err); return 1; }
  ids req = {0};
  // the fixed texts: --text FILE, else the two the model's reference part (ref.red) carries; none (or --prompt): the request and answer repeated
  bench_text bt[2] = {{0}};
  int nt = 0;
  if (textfile) {
    size_t tl = 0;
    char *tb = read_file(textfile, &tl);
    if (!tb) return 1;
    if (!tl || tok_encode_text(t, tb, tl, &bt[0].tok) || !bt[0].tok.n) { fprintf(stderr, "--text %s: empty, or not valid UTF-8\n", textfile); return 1; }
    free(tb);
    bt[nt++].name = textfile;
  } else if (!own_prompt) {
    static const char *const kind[2] = {"prose", "code"};
    for (int x = 0; x < 2; x++) {
      char key[32];
      snprintf(key, sizeof key, "ref.bench.%s", kind[x]);
      const red_ent *e = red_find(&r, key);
      if (!e) continue;
      if (tok_encode_text(t, red_data(&r, e), e->shape[0], &bt[nt].tok) || !bt[nt].tok.n) { fprintf(stderr, "%s: cannot be encoded\n", key); return 1; }
      bt[nt++].name = kind[x];
    }
  }
  if (!nt) {   // the request as `serve` encodes it for a model without request_defaults
    jbuf m = {0};
    jb_puts(&m, "[{\"role\": \"user\", \"content\": ");
    jb_str(&m, prompt, plen);
    jb_puts(&m, "}]");
    jv *messages = json_parse(m.p, m.n, err, sizeof err);
    chat_opts co = so.co;
    co.think = think;
    co.date = "2026-01-01";   // a template that prints the date (Muse-Glimmer) must give the same prompt on every day a build is benched
    if (!messages || chat_encode(t, messages, NULL, &co, &req, err, sizeof err)) { fprintf(stderr, "cannot encode the request: %s\n", err); return 1; }
    json_free(messages);
    jb_free(&m);
  }
  if (dev_init()) { fprintf(stderr, "%s\n", dev_error()); return 1; }
  size_t fr, tot;
  if (dev_mem_info(&fr, &tot)) { fprintf(stderr, "%s\n", dev_error()); return 1; }
  bench_base = bench_used = tot - fr;
  char devname[256] = "unknown";
  dev_name(devname, sizeof devname);
  const double cap_w = dev_power_cap_w();
  weights w;
  if (weights_load(&w, &r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
  run *rn = run_new_cfg(&r, &w, 0, &g_cfg, err, sizeof err);
  if (!rn) { fprintf(stderr, "%s\n", err); return 1; }
  if (maxs > 1 && run_batch_max(rn) < maxs) { fprintf(stderr, "--concurrent %d: this model batches %d at a time\n", maxs, run_batch_max(rn)); return 2; }
  for (int k = 0; k < nctx; k++) {
    if (ctx[k] + decode_steps + 16 > run_max_ctx(rn)) { fprintf(stderr, "--ctx %d: the longest this run takes is %d\n", ctx[k], run_max_ctx(rn) - decode_steps - 16); return 2; }
    for (int c = 0; c < nconc; c++)   // every session keeps its context in the pool at once
      if ((long)conc[c] * ((ctx[k] + decode_steps + 16 + 1023) / 1024 * 1024) > run_kv_pool_tokens(rn)) {
        fprintf(stderr, "--ctx %d with --concurrent %d does not fit the KV pool of %ld tokens (--kv-gpu-tokens)\n", ctx[k], conc[c], run_kv_pool_tokens(rn));
        return 2;
      }
  }
  const int nvocab = tok_count(t), P = (int)req.n;
  if (!nt && P + gen + 16 > run_max_ctx(rn)) { fprintf(stderr, "the prompt is %d tokens: with a %d-token answer it must stay under %d\n", P, gen, run_max_ctx(rn) - 16); return 2; }
  float *logits = malloc((size_t)MODEL_VOCAB * sizeof *logits);
  sampler sm;
  sampler_init(&sm, (float)so.temp, (float)so.top_p, so.top_k, seed);
  if (run_set_sampling(rn, (float)so.temp, (float)so.top_p, so.top_k, seed)) goto fail;
  run_set_spec_rows(rn, spec_rows);
  // the answer, untimed: answer[0] is the prefill's token, then one per step, up to a turn's end
  int32_t *answer = nt ? NULL : malloc((size_t)gen * sizeof *answer);
  int na = nt ? 0 : 1;
  if (!nt) {
    if (bench_prefill(rn, &sm, logits, nvocab, req.v, P, &answer[0], NULL) || run_greedy_begin(rn, answer[0], P)) goto fail;
    while (na < gen && !model_stop(answer[na - 1]))
      if (run_greedy_step(rn, &answer[na++])) goto fail;
    bench_mem();
    if (na < 16) { fprintf(stderr, "the model answered in %d tokens: too few to time\n", na); return 1; }
  }
  // the text of every context: the request and answer one after the other, repeated to the length. Each concurrent session starts at another point of it,
  // so that their rows do not all route alike (session 0 starts at the request: one session reads the text from its start)
  int maxc = 0;
  for (int k = 0; k < nctx; k++) maxc = ctx[k] > maxc ? ctx[k] : maxc;
  int32_t *ans_ra = nt ? NULL : malloc((size_t)(P + na) * sizeof *ans_ra), *cyc = malloc((size_t)maxc * sizeof *cyc);
  for (int i = 0; !nt && i < P + na; i++) ans_ra[i] = i < P ? req.v[i] : answer[i - P];
  // the answer drafted once, untimed: where the drafted text leaves the plain one (0: never), and the tokens a step gives
  int departs = 0;
  double replay_per_step = 0;
  if (!nt) {
    int32_t first;
    sampler_init(&sm, (float)so.temp, (float)so.top_p, so.top_k, seed);   // the host draw of the first token again, so that the replay starts as the answer did
    if (bench_prefill(rn, &sm, logits, nvocab, req.v, P, &first, NULL) || run_spec_begin(rn, first)) goto fail;
    int got = 1, steps = 0;
    while (got < na) {
      int32_t out[16];
      int nout;
      if (run_spec_step(rn, out, &nout, NULL, NULL)) goto fail;
      steps++;
      for (int j = 0; j < nout && got < na; j++, got++)
        if (out[j] != answer[got] && !departs) departs = got;
    }
    replay_per_step = (double)(na - 1) / steps;
    bench_mem();
  }
  // one table per (text, concurrent count, context): prefill of one session; decode and drafted decode of all the sessions together (tokens per second)
  const int nx = nt ? nt : 1;
  static bench_stat pre[2][8][8], dec[2][8][8], ddec[2][8][8], tps[2][8][8];   // tps: the tokens a drafted step gave a session
  static int dna[2][8][8];   // no drafted run: the text is shorter than the context, so the context would repeat it (a repeat is copied, which drafts far better than text)
  int batched_drafts[8] = {0};   // a batched drafted step gave a session more than one token (a model whose batched step has no drafts never does)
  for (int x = 0; x < nx; x++)
    for (int run_i = 0; run_i < runs; run_i++)
      for (int c = 0; c < nconc; c++)
        for (int k = 0; k < nctx; k++) {
          const int ns = conc[c], C = ctx[k];
          const int32_t *ra = nt ? bt[x].tok.v : ans_ra;
          const int cycle = nt ? (int)bt[x].tok.n : P + na;
          // a text is read once: sessions and windows start at other points of it, and the drafted run is over several windows (the drafts follow the
          // text, so one window is one passage's rate); a context longer than the text has to repeat it
          const int wrap = nt && C > cycle;
          const int nw = nt && !wrap && cycle - C >= 4096 ? 4 : 1;
          const int passes = wrap ? 1 : 1 + nw;   // plain decode, then drafted decode on each window
          dna[x][c][k] = passes == 1 && nt;
          long dmade = 0, dsteps = 0;
          double dsec = 0;
          int sid[16], nout[16];
          int32_t out[16 * 16], first, tk;
          for (int pass = 0; pass < passes; pass++) {
            const int dr = pass > 0, w = dr ? pass - 1 : 0;
            double prefill_ms = 0;
            for (int i = 0; i < ns; i++) {
              double ms;
              const long off = !nt || wrap ? (long)i * cycle / ns : (long)(cycle - C) * (w * ns + i) / ((long)ns * nw);
              for (int j = 0; j < C; j++) cyc[j] = ra[(j + off) % cycle];
              sid[i] = i;
              if (run_session_use(rn, i) || bench_prefill(rn, &sm, logits, nvocab, cyc, C, &first, &ms)) goto fail;
              prefill_ms += ms;
              if (dr ? run_spec_begin(rn, first) : run_greedy_begin(rn, first, C)) goto fail;
            }
            if (!dr) stat_add(&pre[x][c][k], (double)ns * C / prefill_ms * 1e3);   // the sessions prefill one after the other: the rate of one
            // steps of all the sessions together until each has made decode_steps tokens (a drafted step may add several)
            long made = 0, steps = 0, each[16] = {0};
            int least = 0;
            const double t0 = now_ms();
            while (least < decode_steps) {
              steps++;
              if (ns == 1) {
                nout[0] = 1;
                if (dr ? run_spec_step(rn, out, &nout[0], NULL, NULL) : run_greedy_step(rn, &tk)) goto fail;
              } else {
                if (run_batch_step(rn, sid, ns, out, nout)) goto fail;
                for (int i = 0; i < ns; i++)
                  if (dr && nout[i] > 1) batched_drafts[c] = 1;
              }
              least = decode_steps;
              for (int i = 0; i < ns; i++) {
                each[i] += nout[i];
                made += nout[i];
                if (each[i] < least) least = (int)each[i];
              }
            }
            const double sec = (now_ms() - t0) / 1e3;
            if (dr) dmade += made, dsteps += steps, dsec += sec;
            else stat_add(&dec[x][c][k], (double)made / sec);
            bench_mem();
          }
          if (passes > 1) {
            stat_add(&ddec[x][c][k], (double)dmade / dsec);
            stat_add(&tps[x][c][k], (double)dmade / ((double)dsteps * ns));
          }
          if (run_session_use(rn, 0)) goto fail;
        }
  double m[3];
  const double gb = 1024.0 * 1024 * 1024;
  if (json) {
    printf("{\"model\": \"%s\", \"version\": \"%s\", \"runs\": %d, \"kv_gpu_tokens\": %ld, ", MODEL_ID, REDLINE_VERSION, runs, run_kv_pool_tokens(rn));
    if (nt) {
      printf("\"texts\": [");
      for (int x = 0; x < nt; x++) {
        printf("%s{\"name\": ", x ? ", " : "");
        print_json_str(bt[x].name);
        printf(", \"tokens\": %d}", (int)bt[x].tok.n);
      }
      printf("], ");
    } else {   // the answer as text (chat template, the thinking asked for): what `serve` must say for the same request, sampling and seed (a stop or special token is not text)
      jbuf text = {0};
      for (int i = 0; i < na; i++) {
        const uint8_t *piece;
        if (model_stop(answer[i])) break;
        const size_t len = tok_piece(t, answer[i], &piece);
        if (!tok_is_special(t, answer[i])) jb_put(&text, (const char *)piece, len);
      }
      printf("\"max_tokens\": %d, \"enable_thinking\": %s, \"request_tokens\": %d, \"answer_tokens\": %d, \"answer\": ", gen, think ? "true" : "false", P, na);
      jbuf q = {0};
      jb_str(&q, text.p ? text.p : "", text.n);
      fputs(q.p, stdout);
      printf(", ");
      jb_free(&text);
      jb_free(&q);
    }
    printf("\"device\": \"%s\", \"power_cap_w\": ", devname);
    if (cap_w >= 0) printf("%.0f", cap_w);
    else printf("null");
    printf(", \"sampling\": {\"temperature\": %g, \"top_p\": %g, \"top_k\": %d, \"seed\": %llu}, \"stat\": [\"min\", \"median\", \"max\"],\n",
           so.temp, so.top_p, so.top_k, (unsigned long long)seed);
    if (!nt) printf("  \"answer_replay\": {\"drafted_tokens_per_step\": %.2f, \"departs_at\": %d},\n", replay_per_step, departs);
    printf("  \"results\": [");
    for (int x = 0; x < nx; x++)
      for (int c = 0; c < nconc; c++)
        for (int k = 0; k < nctx; k++) {
          printf("%s\n    {", x || c || k ? "," : "");
          if (nt) {
            printf("\"text\": ");
            print_json_str(bt[x].name);
            printf(", ");
          }
          printf("\"concurrent\": %d, \"ctx\": %d,", conc[c], ctx[k]);
          stat_mmm(&pre[x][c][k], m);
          printf(" \"prefill_tok_s\": [%.0f, %.0f, %.0f],", m[0], m[1], m[2]);
          stat_mmm(&dec[x][c][k], m);
          printf(" \"decode_tok_s\": [%.2f, %.2f, %.2f], \"drafted_decode_tok_s\": ", m[0], m[1], m[2]);
          if ((conc[c] > 1 && !batched_drafts[c]) || dna[x][c][k]) printf("null}");
          else {
            stat_mmm(&ddec[x][c][k], m);
            printf("[%.2f, %.2f, %.2f], \"drafted_tokens_per_step\": ", m[0], m[1], m[2]);
            stat_mmm(&tps[x][c][k], m);
            printf("[%.2f, %.2f, %.2f]}", m[0], m[1], m[2]);
          }
        }
    printf("\n  ],\n  \"vram_bytes\": {\"peak\": %zu, \"device_total\": %zu}}\n", bench_used - bench_base, tot);
  } else {
    char cap[24] = "";
    if (cap_w >= 0) snprintf(cap, sizeof cap, ", %.0f W cap", cap_w);
    printf("%s, %s%s, VRAM peak %.1f GB of %.1f GB\n", MODEL_ID, devname, cap, (double)(bench_used - bench_base) / gb, (double)tot / gb);
    if (so.temp > 0) printf("sampling: temperature %g, top_p %g, top_k %d, seed %llu\n", so.temp, so.top_p, so.top_k, (unsigned long long)seed);
    else printf("sampling: greedy\n");
    for (int x = 0; x < nx; x++)
      for (int c = 0; c < nconc; c++)
        for (int k = 0; k < nctx; k++) {
          const int ns = conc[c];
          char which[48] = "";
          if (nt) snprintf(which, sizeof which, ", text: %s", bt[x].name);
          if (ns == 1) printf("\n1 session, context %d%s\n", ctx[k], which);
          else printf("\n%d concurrent sessions, context %d%s\n", ns, ctx[k], which);
          if (runs > 1 || ns > 1) printf("%-24s %18s%s\n", "", runs > 1 ? "median" : "", ns > 1 ? "          per session" : "");
          bench_row("prefill, tok/s", &pre[x][c][k], 0, 0, runs);
          bench_row("decode, tok/s", &dec[x][c][k], 1, ns, runs);
          if (ns > 1 && !batched_drafts[c]) printf("%-24s %10s\n", "drafted decode, tok/s", "n/a (no drafts in a batched step of this model)");
          else if (dna[x][c][k]) printf("%-24s %10s\n", "drafted decode, tok/s", "n/a (the text is shorter than the context)");
          else {
            bench_row("drafted decode, tok/s", &ddec[x][c][k], 1, ns, runs);
            bench_row("drafted tokens per step", &tps[x][c][k], 2, 0, runs);
          }
        }
  }
  return 0;
fail:
  fprintf(stderr, "%s\n", run_error(rn));
  return 1;
}

// One numeric option value: the whole string a number in [lo, hi]. Returns 0, or -1 after the message.
static int opt_num(const char *name, const char *v, double lo, double hi, double *out) {
  char *end;
  const double x = strtod(v, &end);
  if (!*v || *end || !(x >= lo && x <= hi)) { fprintf(stderr, "%s must be a number in [%g, %g], got \"%s\"\n", name, lo, hi, v); return -1; }
  *out = x;
  return 0;
}

// `worker`: one model behind `redline serve` (src/cli/super.c starts it with the model's settings from redline.yml as options; it is not meant to be run by hand).
// The control socket is fd 3 (serve.h). Every option is checked, and the defaults tried on a one-message conversation, before the weights load, so a bad
// setting fails the load at once.
static int cmd_worker(int argc, char **argv) {
  run_cfg cfg = {.sessions = 1};
  serve_opts o;
  serve_opts_init(&o);
  for (int i = 2; i < argc; i += 2) {
    const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
    double x;
    if (!v) { fprintf(stderr, "worker: %s needs a value\n", k); return 2; }
    if (!strcmp(k, "--name")) o.name = v;
    else if (!strcmp(k, "--sessions")) {
      if (opt_num(k, v, 1, 16, &x)) return 2;
      cfg.sessions = (int)x < MODEL_MAX_CONCURRENT ? (int)x : MODEL_MAX_CONCURRENT;   // max_sessions is the server's, the cap is the model's
    } else if (!strcmp(k, "--kv-gpu-tokens")) {
      if (opt_num(k, v, 1024, 1e8, &x)) return 2;
      cfg.kv_tokens = (long)x;
    } else if (!strcmp(k, "--draft")) {   // off: plain decode, and the drafter's weights and rings are not loaded
      if (opt_num(k, v, 0, 1, &x)) return 2;
      o.draft = (int)x;
      cfg.no_drafter = !o.draft;
    } else if (!strcmp(k, "--kv-ram-tokens")) {
      if (opt_num(k, v, 0, 1e8, &x)) return 2;
      cfg.host_kv_tokens = (long)x;
    } else if (!strcmp(k, "--temperature")) {
      if (opt_num(k, v, 0, 2, &o.temp)) return 2;
    } else if (!strcmp(k, "--top-p")) {
      if (opt_num(k, v, 1e-6, 1, &o.top_p)) return 2;
    } else if (!strcmp(k, "--top-k")) {
      if (opt_num(k, v, -1, 1e9, &x)) return 2;
      o.top_k = x < 1 ? 0 : (int)x;
    } else if (!strcmp(k, "--max-tokens")) {
      if (opt_num(k, v, 1, 1e9, &x)) return 2;
      o.max_tokens = (long)x;
    } else if (!strcmp(k, "--enable-thinking")) {
      if (opt_num(k, v, 0, 1, &x)) return 2;
      o.co.think = (int)x;
    } else if (!strcmp(k, "--preserve-thinking")) {
      if (opt_num(k, v, 0, 1, &x)) return 2;
      o.co.preserve_thinking = (int)x;
    } else if (!strcmp(k, "--image-max-pixels")) {
      if (opt_num(k, v, 65536, 16777216, &x)) return 2;
      o.image_max_pixels = (long)x;
    } else if (!strcmp(k, "--reasoning-effort")) o.co.effort = v;
    else { fprintf(stderr, "worker: unknown option %s\n", k); return 2; }
  }
  prctl(PR_SET_NAME, "redline");   // exec'd from a memfd its name would be the descriptor's number; `pgrep -x redline` finds the server's every process
  char err[512];
  red r;
  if (open_model(&r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
  tok *t = tok_load(&r, err, sizeof err);
  if (!t) { fprintf(stderr, "%s\n", err); return 1; }
  {   // the defaults on a one-message conversation: an effort the chat template does not know fails here, not on every request
    static const char one[] = "[{\"role\": \"user\", \"content\": \"hi\"}]";
    jv *msgs = json_parse(one, sizeof one - 1, err, sizeof err);
    ids probe = {0};
    const int bad = chat_encode(t, msgs, NULL, &o.co, &probe, err, sizeof err);
    json_free(msgs);
    ids_free(&probe);
    if (bad) { fprintf(stderr, "worker: the model's defaults: %s\n", err); return 2; }
  }
  if (dev_init()) { fprintf(stderr, "%s\n", dev_error()); return 1; }
  weights w;
  if (weights_load(&w, &r, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
  run *rn = run_new_cfg(&r, &w, 0, &cfg, err, sizeof err);
  if (!rn) { fprintf(stderr, "%s\n", err); return 1; }
  return serve_run(&r, t, rn, 3, &o);
}

int main(int argc, char **argv) {
  if (argc >= 2 && (!strcmp(argv[1], "score") || !strcmp(argv[1], "bench") || !strcmp(argv[1], "worker"))) {
    if ((argc = take_options(argc, argv, 2)) < 0) return 2;
  }
  if (argc >= 2 && !strcmp(argv[1], "score")) return cmd_score(argc, argv);
  if (argc >= 2 && !strcmp(argv[1], "bench")) return cmd_bench(argc, argv);
  if (argc >= 2 && !strcmp(argv[1], "worker")) return cmd_worker(argc, argv);
  // an asked-for help goes to stdout with status 0 (pipeable to less); a wrong command line gets the same text on stderr with status 2
  const int asked = argc == 2 && (!strcmp(argv[1], "help") || !strcmp(argv[1], "-h") || !strcmp(argv[1], "--help"));
  fputs("usage: redline score [--models DIR] NAME   (KL / top-1 / PPL ratio / bpw on the model's reference, ref.red)\n"
        "       redline score [--models DIR] NAME <tokens.i32> <ids.i32> <out-prefix> [from]\n"
        "       redline score [--models DIR] NAME -   (stdin: one \"<tokens.i32> <ids.i32> <out-prefix> <from>\" per line, one load)\n"
        "       redline bench [--models DIR] [--ctx N,N,...] [--concurrent N,N,...] [--runs N] [--max-tokens N] [--temperature TEMP] [--top-p TOPP] [--top-k TOPK] [--seed SEED] [--enable-thinking 0|1] [--kv-gpu-tokens N] [--spec-rows W] [--text FILE | --prompt \"<text>\"|-] [--json] NAME\n"
        "       redline worker --model DIR [options]  (one model behind `redline serve`, which starts it)\n"
        "\n"
        "This is the engine of one model; the redline executable carries every model's and serves them (redline serve).\n"
        "environment:\n"
        "  LD_LIBRARY_PATH         where libamdhip64.so is looked for (then /opt/rocm/lib)\n",
        asked ? stdout : stderr);
  return asked ? 0 : 2;
}
