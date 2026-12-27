// What the engine's own code reaches in every model's `struct run`: the first member of each model's struct is a run_base, so run.h's calls that need no model
// knowledge (run_set_cancel) are defined once, here, and the models only poll it.
#ifndef RUN_BASE_H
#define RUN_BASE_H
#include "ckpt.h"
#include "kvpool.h"
#include "rowpick.h"
#include "run.h"

// What every model's session has, which the engine owns and acts on: a model's own session struct begins with it (`esess;`, an anonymous member: -fms-extensions), so
// its code uses these fields as its own. The model's part of a session follows (model_ops.h's msess).
#define SPEC_ROWS_MAX 16   // the most rows a verify step takes
#define WANT_MAX 8   // landmarks one prefill saves a state at
#define TIER_IMG_MAX 64   // conversations the host tier's images can hold

typedef struct esess {
  int32_t *tok;      // the tokens fed, then the ones a step is about to feed (the model allocates max_ctx of them)
  int n;             // tokens fed so far: the state's position
  ckpt ck;           // which positions the model's checkpoint slots hold
  kvsess pages;      // its KV pages; held from run_session_pick to run_session_release
  SampParams sp, *dsp;   // the request's sampling (temp <= 0: greedy), on the host, and on the device (the model allocates it)
  int32_t gnext;     // the decode loop's next input and its position
  int spec_on;       // the drafted loop drafts (else run_spec_step is a plain step)
  int32_t spec_d[SPEC_ROWS_MAX - 1];   // the drafter's drafts for the anchor gnext, when spec_dpos is its position (model.draft makes them; a step that ends with the next block, a fused or batched one, leaves them)
  int spec_dpos;     // the position (n) of the anchor spec_d holds the drafts of; any other n: they are of an older anchor, and the next step drafts again. -1: none (run_spec_begin)
  float spec_p[SPEC_ROWS_MAX - 1];     // the drafter's own probability of draft j among its top candidates, when the model gives it (spec_conf), made with sp, d
  int spec_conf;
  float spec_acc[SPEC_ROWS_MAX - 1];   // how often draft j was accepted when the drafts before it were: a running average over the request's steps (spec.c)
  int gpos, gon;     // gon: the device greedy chain is on (run_greedy_begin)
  int nimg;          // the images of the tokens (rgb NULL): what tells their pads apart, and every later token's position
  run_image img[RUN_IMAGES];
} esess;

// A conversation in the host tier: an idle session's state copied out of its slot, so that the slot can serve another conversation. The
// engine keeps what picks it (the tokens, their count, the checkpoint table, the recency); the model's bytes (its caches, convolution states, drafter rows) are in the pinned arena
// at [off, off + len).
typedef struct {
  int used;
  esess meta;   // tok (its own copy), n, ck, pages.lru
  size_t off, len;
} timg;

// The first member of every model's struct run, anonymous (-fms-extensions): the engine's run.h calls that need no model knowledge are defined once (session.c, run_base.c)
// and act on it, and the model uses its members as its own.
typedef struct {
  int (*cancel)(void *);   // run_set_cancel
  void *cancel_arg;
  char err[512];           // run_error
  int max_ctx, chunk;      // the longest context a session can use; the chunk size of a prefill (run_set_chunk: at most chunk_max)
  int chunk_max;
  float *dbg;              // test hook (run_debug_dump): where a model leaves its per-layer residual stream, when set
  char *sb;                // the sessions, nsess of them, ssz bytes apart (the model's struct, which begins with an esess)
  size_t ssz;
  int nsess;
  esess *s;                // the session the single-session calls act on
  unsigned long lru_ctr;   // request counter of run_session_pick
  int cut_landmarks;       // a prefill chunk ends at each landmark (else the model saves it from inside the chunk: only its chunk ends cost a state_save)
  int want_n, want_pos[WANT_MAX], want_slot[WANT_MAX];   // the landmarks of the prefill in progress (ckpt_plan's): positions and the slots that take their states
  int split[8], nsplit;    // test hook (run_set_split): chunks also end at these positions
  int force_n, force_tok[SPEC_ROWS_MAX - 1];   // test hook (run_spec_force): the next step verifies these drafts instead of the merged ones
  int ck_n;                       // checkpoint slots per session
  int score_block;                // logits rows a scoring pass makes at most (the model sets it when the run is for scoring; 0: not)
  int *sc_hid, *sc_next;          // the scorer's device buffers (run_score allocates them at its first call)
  float *sc_xlp, *sc_xrows;
  int page_tokens, host_tokens;   // the KV pool's page size in tokens and the host tier's budget in tokens (run_kv_pool_tokens, run_host_kv_tokens)
  uint8_t *tier;           // the host tier's pinned arena of tier_bytes, and the images in it (run_base_pool; NULL: no tier)
  size_t tier_bytes;
  timg img[TIER_IMG_MAX];
  int img_keep;            // the image a restore is bringing in (-1: none): no offload evicts it
  int batch_rows;          // the most rows a session has in a batched step (1: its anchor alone)
  int batch_cap;           // the most sessions one batched forward takes (the model's buffers); the engine's limit is the smaller of it and nsess
  int verify_rows, draft_block;   // the rows of the longest verify step (<= SPEC_ROWS_MAX) and of the drafter's block (the anchor and its drafts)
  int spec_width;          // bench --spec-rows: every drafted step verifies this many rows (0: spec.c chooses by row_ms)
  const float *row_ms;     // the cost of a drafted step by its verify rows [1..verify_rows], in any unit (spec.c compares them within a table; NULL: every row is kept), one table for each number of
                           // sessions in the step: table c (verify_rows + 1 entries) is for 2^c sessions, a step of more takes the largest below it (row_ms_n tables; 0: one)
  int row_ms_n;
  int live_resume;         // a session whose live state is a prefix of the prompt is resumed from it (else only from a checkpoint)
  int vision;              // the model's files hold a vision tower (run_has_vision)
  int npimg;               // run_set_images: the next request's images
  run_image pimg[RUN_IMAGES];
  kvpool pool;             // the KV pool (the model's callbacks), pointing at the sessions' pages
} run_base;
static inline esess *run_sess(const run_base *b, int i) { return (esess *)(b->sb + (size_t)i * b->ssz); }

// Where a prompt resumes on session x: the live state when the tokens fed so far are a prefix of it (*slot -1; live_resume), else the checkpoint with the largest position inside
// the prefix they share (the model's ckpt_ok may refuse one); the position, or 0 when nothing resumes (*slot -1).
int run_resume(const run_base *b, const esess *x, const int32_t *tokens, int n, int *slot);

// The drafted loop's row choice and acceptance rates (spec.c), which a batched step uses as well.
int run_spec_rows(const run_base *b, const esess *x, int M, int ns);
void run_spec_judge(esess *x, int M, int n);

// A session loses its contents: its pages go back to the pool, its tokens and checkpoints are forgotten, and the model rewinds what it keeps per position (model_ops rewind).
void run_sess_clear(run_base *b, esess *x);
// A session's host memory: its tokens, the page table (nbmax logical pages) and an empty checkpoint table of ck_slots. 0 or -1 (out of memory).
int run_sess_alloc(run_base *b, esess *x, int nbmax, int ck_slots);
// What a model's run_new_cfg states about its pool, for run_base_size: the sizes it fixes, the defaults a run_cfg leaves open.
typedef struct {
  const char *name;            // for errors
  int page;                    // tokens in a KV page
  long max_ctx;                // MODEL_MAX_CTX
  long ctx_one, ctx_many;      // the pool's default size in tokens with one session, with several (0: max_ctx)
  int max_sessions;
  int ck_one, ck_many;         // the checkpoint slots a session has by default, with one session, with several
  int ck_fixed;                // > 0: the model's own slot count, which run_cfg.ck_slots does not change
} run_geom;
// Checks the run_cfg and sets the run's sizes: nsess, ck_n, the pool's pages, page_tokens, host_tokens and max_ctx (the pool's capacity, or the model's when smaller).
int run_base_size(run_base *b, const run_cfg *cfg, const run_geom *g, char *err, size_t errn);
// After the model has set sb / ssz / s (its sessions): the KV pool over them, and the host tier's pinned arena when the run_cfg asks for one: host_tokens * token_bytes,
// where token_bytes is what one token of the paged KV takes. -1: run_error.
int run_base_pool(run_base *b, size_t token_bytes);
void run_base_free(run_base *b);   // the sessions' engine buffers, the pool, the host arenas and the host tier; the model frees its own, and the array of sessions
void run_tier_clear(run_base *b);   // every image dropped
void run_tier_free(run_base *b);
int run_tier_offload(run_base *b, int v, int keep);   // session v's conversation to the tier (dropping the least recently picked images for room, never `keep`), or dropped when it does not fit
int run_tier_restore(run_base *b, int v, int i);       // image i back into session v (empty); -1: the image is lost
void run_pool_drop(void *m, int i);                    // the KV pool's callback: session i gives up its pages (to the tier when there is one)
void run_sess_free(esess *x);

// A session's image (model_ops image_out / image_in): its device buffers one after another in the host tier's arena at h. up: from the arena to the device, else from the
// device. h NULL: only the size is counted in off. The copies are ordered on the stream, not waited for. Each call returns 0, or -1 when a copy fails (dev_error).
typedef struct { uint8_t *h; size_t off; int up; } image_io;
int image_move(image_io *io, void *dev, size_t bytes);
int image_pages(image_io *io, void *pool, size_t page_bytes, const kvsess *s, int n);   // the session's first n logical pages of a paged buffer, in order
int image_rings(image_io *io, uint8_t *const *ring, int layers, int heads, int pos);   // the drafter's rings [heads][DRF_RING][256] up to position pos

// Asked between the chunks of a prefill. 0: go on. 1: stop (the callback said so: the client left). -1: waiting for the device failed (dev_error). `sync`: chunks are queued
// asynchronously, so wait for the last one first, or the host would poll long before the device gets there (a model that has synced after each chunk passes 0).
// Always 0 when no callback is set, without waiting.
int run_cancel_poll(const run *r, int sync);

// The length of a prefill chunk of at most M tokens at position S: it ends at the first of the n `marks` (the landmarks where a state is saved) inside it.
static inline int run_chunk_cut(int S, int M, const int *marks, int n) {
  for (int i = 0; i < n; i++)
    if (marks[i] > S && marks[i] < S + M) return marks[i] - S;
  return M;
}

// In a model's run code (`r` with an `err` buffer): a call that fails (nonzero) sets r->err to where, what and the device's error (none for -1, a refused
// argument) and returns -1.
#define CK(x)                                                                                                                       \
  do {                                                                                                                              \
    const int rc_ = (x);                                                                                                            \
    if (rc_) {                                                                                                                      \
      snprintf(r->err, sizeof r->err, "%s:%d: %s failed (%d) %s", __FILE__, __LINE__, #x, rc_, rc_ == -1 ? "" : dev_error());      \
      return -1;                                                                                                                    \
    }                                                                                                                               \
  } while (0)
#endif
