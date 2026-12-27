// What the engine asks of a model's compute (AGENTS.md, Development). A model provides these primitives over its own state and kernels; the engine
// builds everything else on them, once: the session table (tokens, checkpoint table, KV pages, LRU and held flags), the prefix cache and its landmark plan, the prefill
// driver (chunks, cancel), sampling parameters, the greedy and drafted loops (copy drafts, acceptance, commit), the batch scheduler, and run.h's API to the server and the CLI.
//
// A session's state is split. The engine's part is what every model has: the tokens fed, their count, the checkpoint table (which positions its slots hold), the KV pages, the
// request's sampling parameters, the decode loop's next input and the drafted loop's anchor and drafts. The model's part is `msess`, opaque to the engine: the recurrent state, the
// checkpoint slots' payload, the drafter's rings, per-session device buffers and recorded graphs. Each session's msess is resident for the life of the run, so switching
// sessions is a pointer change and a batched step reads each session's own.
//
// A row is the input token of a session at a position; its output is the token at position + 1, drawn by the shared device sampler (layers/rowpick.h) from the head's logits.
#ifndef MODEL_OPS_H
#define MODEL_OPS_H
#include <stddef.h>
#include <stdint.h>

#include "rowpick.h"   // SampParams
#include "run.h"
#include "run_base.h"   // SPEC_ROWS_MAX

typedef struct msess msess;   // a model's state of one session

// forward flags
#define MF_STASH 1        // a verify step: the recurrent state stays as it was and the rows' updates are stashed for commit
#define MF_LAST 4         // the last chunk of a prefill (the model may compute what only the prompt's last row needs)
#define MF_CAPTURE 2      // keep the drafter's context of these rows (a prefill, or a step of a drafted request)

typedef struct {
  // ---- compute over a session's rows
  // The rows of tokens tok[0..n) at positions pos0 .. of session s through all layers: the KV of those positions is written (pages are the engine's: the session's table is
  // current), the recurrent state advances (MF_STASH: it does not). The hidden rows stay for head.
  // next: the rows of the chunk that follows (0: none), for a model that prepares it while this one runs.
  int (*forward)(void *m, msess *s, const int32_t *tok, int n, int pos0, int next, unsigned flags);
  // The decode step on the live state: one token at pos (the state is at pos); with logits, the f32 logits [MODEL_VOCAB] of its row. run_step.
  int (*step)(void *m, msess *s, int32_t tok, int pos, float *logits);
  // The greedy chain's step (run_greedy_begin set its input): feeds s->gnext at s->gpos and draws the next token with the session's sampling (*next). The engine moves gnext, gpos.
  int (*greedy_step)(void *m, msess *s, int32_t *next);
  // The verify step: tok[0..M) (an anchor and drafts) at the live position pos0 through all layers, the state not advanced; argmax[i] is the pick (the session's sampling) after
  // row i, logits the f32 rows (either may be NULL). verify_commit(n) then makes the state that after the first n rows.
  int (*verify)(void *m, msess *s, const int32_t *tok, int M, int pos0, float *logits, int32_t *argmax);
  int (*verify_commit)(void *m, msess *s, int n);
  // The f32 logits of the last row of the last prefill.
  int (*logits_last)(void *m, msess *s, float *logits);
  // After steps whose tokens the engine's loop made itself (the server's batched or greedy steps): the model records the k tokens whose KV they wrote. NULL: it records them as it steps.
  int (*append)(void *m, msess *s, const int32_t *tok, int k);
  // The batched step (engine/batch.c): session sid[i] feeds cnt[i] rows rows[i][0..) from position gpos (the session's tokens are the rows, appended after the step); pick[i][j] is the
  // token drawn after row j with the session's sampling. batch_commit: the first acc[i] rows of session i are kept: its state, tokens fed (n) and drafter move on by them. The
  // model's rows of one session are at most batch_rows.
  int (*batch_forward)(void *m, const int *sid, int ns, const int *cnt, int32_t (*rows)[SPEC_ROWS_MAX], int32_t (*pick)[SPEC_ROWS_MAX]);
  int (*batch_commit)(void *m, const int *sid, int ns, const int *acc);

  // ---- the recurrent state and its checkpoints
  int (*state_reset)(void *m, msess *s);                   // from empty (the state at position 0)
  // A prefill of tokens[0, n) that resumes at p (0: from empty) begins, before it touches anything (nonzero refuses it: the model's error set; 1: this prompt alone cannot be run,
  // the model and its sessions are as they were, run_prefill returns RUN_REFUSED; -1: an error as any other), and ends with rc (0, 1: stopped between
  // chunks, -1: the state is unknown); the model prepares and finishes what it keeps for the prompt (drafter capture, hidden rows for the head and the scorer).
  int (*prefill_begin)(void *m, msess *s, const int32_t *tokens, int n, int p);
  int (*prefill_end)(void *m, msess *s, int n, int p, int rc);   // nonzero: the finish failed (the model's error set)
  int (*state_save)(void *m, msess *s, int slot);          // the live state into checkpoint slot `slot`
  int (*state_load)(void *m, msess *s, int slot);          // the live state from slot `slot`
  int (*rewind)(void *m, msess *s, int pos);               // what is kept per position (drafter rings, indexer carries) past pos is forgotten
  // The current session changes from `from` to `to` (before the engine's pointer moves): a model that keeps some of a session's fields in the run (shared device
  // buffers, a working copy of the state) swaps them here; one whose sessions are self-contained has none.
  int (*select)(void *m, msess *from, msess *to);
  // After run_set_sampling changed the session's sp / after run_greedy_begin set its next input: the model's device side (a shared sampling buffer, the decode loop's inputs); the
  // greedy hook validates (token, pos) and returns nonzero to refuse.
  int (*sampling)(void *m, msess *s);
  int (*greedy)(void *m, msess *s, int32_t token, int pos);
  int (*ckpt_ok)(void *m, msess *s, int pos);  // may a checkpoint at pos resume now (Inkling's sliding ring has a reach); NULL: always

  // ---- the drafted loop (engine/spec.c; run_verify and run_verify_commit are run.h's)
  // After run_spec_begin set the anchor: the model readies the drafter (ingests the prompt's captured rows) and sets s->spec_on when the loop drafts; NULL: it is on.
  int (*spec_begin)(void *m, msess *s, int32_t first);
  int (*spec_ok)(void *m, msess *s);                         // this step may draft (else it is a plain step); NULL: always
  int (*draft)(void *m, msess *s, int32_t anchor, int pos);   // the session in use's drafts after the anchor at pos (draft_block - 1 tokens) into its spec_d, and spec_p / spec_conf when it has the drafter's confidence
  // The batched step's drafts for n >= 2 sessions at once (optional: else draft, one session a time): each session's spec_d / spec_p / spec_conf for the anchor gnext at n, at least nd drafts (1 to 7) each.
  int (*draft_batch)(void *m, const int *sid, int n, int nd);
  int (*draft_ingest)(void *m, msess *s, int pos, int n, int M, const int32_t *tok);   // the committed rows [pos, pos + n) (tokens tok) of the verify step of M rows: their taps into the drafter's context
  // The fused fast path of a greedy step: verify rows tok[0..M) at the live position, accept, commit and ingest in one device round trip. 1: not applicable now (the loop's
  // steps follow), 0: done (pick[0..*n) are the tokens, the session's position has advanced), -1: error.
  int (*spec_fused)(void *m, msess *s, const int32_t *tok, int M, int32_t *pick, int *n);

  // ---- optional (NULL: the model has none)
  // The host tier's images (engine/tier.c). image_out copies the session's state at s->n positions, with the checkpoint
  // slots s->ck holds, to h (NULL h: only the size) and returns the bytes, or (size_t)-1; image_in makes the (empty) session, its n and ck the image's, hold that conversation,
  // taking its pages from the pool: 0 or -1. Stream-ordered (run_base.h image_move).
  size_t (*image_out)(void *m, msess *s, uint8_t *h);
  int (*image_in)(void *m, msess *s, const uint8_t *h);
  // The scorer (run_score) of the last prefill; the statistics and the batching of rows are the engine's (api.c). score_rows validates `from` against what the prefill kept and
  // returns how many rows can be scored (the tokens after it). score_logits makes the bf16 logits of rows from .. from + R - 1 (R <= run_base.score_block; row p predicts token p + 1) in a
  // device buffer of the model's: the columns' token ids (NULL: column c is token c) and their number.
  int (*score_rows)(void *m, msess *s, int from);
  int (*score_logits)(void *m, msess *s, int from, int R, const uint16_t **logits, const int **ids, int *vocab);
} model_ops;

// the model's table (defined by the model, one per build)
extern const model_ops model;
#endif
