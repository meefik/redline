// The model run: weights, state and the forward pass.
// Prefill in chunks, plain or drafted decode, and the prefix cache and sessions that keep conversations resident (AGENTS.md, Reference).
#ifndef RUN_H
#define RUN_H
#include <stddef.h>
#include <stdint.h>

#include "red.h"
#include "tok.h"
#include "weights.h"

#define SCORE_IDS 512    // reference head ids per scored row
#define SCORE_XROW 4     // floats of per-row statistics
#define PREFILL_CHUNK 2048   // tokens in one prefill chunk (longer prompts are prefilled in chunks of this size): on Qwen4 at 16k 2,048 prefills as fast as 4,096 and 10-15% faster than 1,024, and a chunk's scratch grows with its size

typedef struct run run;

// Images in a prompt: an image is gh x gw MODEL_IMAGE_PAD tokens from `at` on, its pixels rgb [gh * MODEL_IMAGE_FACTOR][gw * MODEL_IMAGE_FACTOR][3] (the processor's resize), read by the
// next prefill alone. Pads look alike whatever the picture, so `hash` names the pixels for the prefix cache. run_set_images gives the images of the next request, in their order in
// the prompt: call it before run_session_pick and run_prefill_cached (or run_prefill), which consumes it. run_has_vision: the model's files hold a vision tower.
#define RUN_IMAGES 64
typedef struct { int at, gh, gw; uint64_t hash; const uint8_t *rgb; } run_image;
int run_has_vision(const run *r);
int run_set_images(run *r, const run_image *img, int n);

// Allocates every device buffer (the arena: weights are already uploaded; this is state, KV cache and scratch).
// `score` additionally keeps a dequantised copy of the lm_head (1.3 GB) for scoring many rows.
run *run_new(const red *r, const weights *w, int score, char *err, size_t errn);
// Sessions: several conversations resident at once, their requests run one at a time or together (run_batch_step, below). Each session keeps its prefix cache (tokens, checkpoints, KV pages) and the
// drafter's ring; weights, scratch and the live recurrent state are shared. KV pages come from one pool shared by all sessions.
//   sessions   number of sessions (0 = 1)
//   kv_tokens  size of the KV page pool in tokens, rounded up to whole pages of 1,024 (0 = MODEL_MAX_CTX, half of it on Qwen4; one session can use at most MODEL_MAX_CTX)
//   ck_slots   prefix-cache checkpoint slots per session, 1..16 (0 = 16 with one session, else 4)
//   host_kv_tokens  pinned host memory for the conversations that leave their session or the pool, as the KV bytes of this many tokens (0 = none: they are dropped)
//                   (each is a whole session's image: its KV, recurrent states, checkpoints and drafter rows, engine/tier.c)
//   no_drafter  tests only: leave the drafter unloaded (a model that has one): Qwen3.8 and Qwen4 then draft by
//               copying text alone, Inkling and Muse-Glimmer take plain steps
// run_new is run_new_cfg with all zeros: one session, the pool of one full context, 16 checkpoint slots, no host tier, the drafter on.
typedef struct { int sessions; long kv_tokens; int ck_slots; long host_kv_tokens; int no_drafter; } run_cfg;
run *run_new_cfg(const red *r, const weights *w, int score, const run_cfg *cfg, char *err, size_t errn);
// Selects the session for a request (call before run_prefill_cached): the one the prompt continues (it resumes from the session's newest checkpoint), else an empty one,
// else the least recently picked, whose contents the request replaces. Returns its index, or -1 (run_error). With one session it changes nothing.
int run_session_pick(run *r, const int32_t *tokens, int n);
// Concurrent requests: run_session_pick also holds the session it returns, so no other request picks it and its KV pages are never taken, until
// run_session_release. run_session_use(s) makes held session s the one the single-session calls below act on (prefill, steps, the drafted loop, sampling); a session's
// decode loop (run_greedy_begin, run_spec_begin, the sampling) stays its own while others run, and a drafted loop begins right after its prefill (the prefill's context for
// the drafter is lost to the next request's prefill).
// run_batch_step then runs one decode step for each of n held sessions in one forward pass: every session's anchor, and its drafts when its drafted loop is on,
// as rows of their own sequences, so
// the weights are read once for all of them; out [n][16] gets each session's tokens (nout[i] of them, all final), the tokens its own run_spec_step / run_greedy_step would
// give, to the numerics contract (AGENTS.md, Reference, Numerics).
// run_batch_max is how many sessions one step takes.
void run_session_release(run *r, int s);
int run_session_use(run *r, int s);
int run_batch_max(const run *r);
int run_batch_step(run *r, const int *s, int n, int32_t *out, int *nout);
// The longest context a request can use: MODEL_MAX_CTX, or the KV pool when that is smaller (the whole pool, which the sessions share). Prompts and generation are limited to it (it also bounds run_spec_room).
int run_max_ctx(const run *r);
int run_session_count(const run *r);
long run_kv_pool_tokens(const run *r);
long run_host_kv_tokens(const run *r);   // size of the host tier (0: none)
// KV pages are handed out when a prefill or a step needs them; when the pool is empty the least recently picked other session gives up its pages: it is moved
// whole to the host tier, or without one (or when it does not fit there) dropped, and loses its prefix cache. A full tier drops its least recently picked conversation.
// The tier takes a conversation when a session is picked for another one, too, and a request that continues it brings it back into a session.
// A request that cannot get a page even then fails with run_error "KV pool exhausted ..." (prefill, run_step, greedy, verify and spec steps all return -1).
// A caller with several requests in progress asks run_kv_fit first: fits[i] says whether the pool can give held session s[i] the pages for upto[i] tokens, after those of
// s[0 .. i) that fit, from its free pages and the sessions not held. Nothing is taken; a 0 leaves the reason in run_error.
void run_kv_fit(run *r, const int *s, const long *upto, int n, int *fits);
void run_free(run *r);
const char *run_error(const run *r);

// Prefill: embeds `tokens`, runs all layers from an empty state (recurrent states and KV cache are written) in chunks of at most PREFILL_CHUNK tokens
// (the conv / recurrent state and the KV cache carry from chunk to chunk), leaving the final-norm output of the last chunk's positions in the
// run. Returns 0 or -1 (run_error), 1 when the cancel callback (run_set_cancel) stopped it between chunks, or RUN_REFUSED when this prompt alone cannot be run (run_error: an image
// the device has no memory for): nothing has changed, and the run and its sessions serve the next request.
#define RUN_REFUSED 2
int run_prefill(run *r, const int32_t *tokens, int n);

// Prefix cache. The run remembers the tokens whose KV it holds (the last prompt, plus generated tokens appended by run_cache_append: only
// those that were fed to a step) and up to 16 checkpoints along them. run_prefill_cached finds the longest common prefix m (at most n - 1), resumes from the largest
// checkpoint at or below it (*reused tokens are not recomputed; 0 = cold), and computes the rest. `want` are positions (ascending multiples of 64) to save inside the pass;
// those at or below the resume point or at or past n are ignored. A full store evicts the checkpoint whose neighbours are closest, never the lowest nor the newest. A cache hit
// equals a cold prefill split at *reused, to the numerics contract. run_prefill stays cold (and keeps the checkpoints that still describe a prefix of the new prompt).
int run_prefill_cached(run *r, const int32_t *tokens, int n, const int *want, int nwant, int *reused);
int run_cache_append(run *r, const int32_t *tokens, int k);

// Drafted decode, the verify step: tokens[0..M) (M = 1..16) at positions pos0.. through all layers, after a prefill or decode that left positions < pos0 in the KV cache and
// the state at pos0 live. Writes the KV of the M positions; recurrent layers store nothing but a stash. Outputs (either may be NULL): logits [M][MODEL_VOCAB] fp32 in token order (padding ids
// untouched), argmax[M] (lowest id on ties, padding ids excluded). run_verify_commit(n) then makes the state that after the first n tokens (1..M): the recurrence and the conv window are
// replayed from the stash into the live state (the next step starts at position pos0 + n). Rejected KV rows are overwritten by the next step; nothing to undo.
int run_verify(run *r, const int32_t *tokens, int M, int pos0, float *logits, int32_t *argmax);
int run_verify_commit(run *r, int n);

// Drafted decode loop. run_spec_begin(first): after a prefill, `first` is the token the prefill's logits chose (argmax); it is the
// next step's anchor. run_spec_step: one step, out[0 .. *nout) are the tokens produced (1..16, all final); *ndraft drafts were verified, *match_n the n-gram match length that gave them
// (either may be NULL). Updates the prefix cache's token list with the tokens the step fed.
int run_spec_begin(run *r, int32_t first);
int run_spec_step(run *r, int32_t *out, int *nout, int *ndraft, int *match_n);
int run_spec_room(const run *r);   // how many more tokens the loop can feed before the context is full

// Scorer statistics (KL and top-1 against a reference) for positions [from, n - 1) of the last prefill: row p predicts token p + 1. hid: reference head ids [rows, SCORE_IDS]
// (rows = n - 1 - from), xlp [rows, SCORE_IDS] and xrows [rows, SCORE_XROW] out (host). Returns 0 or -1. The widths are the format of `redline score`.
int run_score(run *r, int from, const int32_t *hid, float *xlp, float *xrows);
// After run_prefill: the logits of the last prompt position (host fp32 [MODEL_VOCAB], token order). Decode step: the token at position `pos` (the
// prompt length for the first generated token) through all layers; its logits (token order) in `logits`, which may be NULL.
int run_logits_last(run *r, float *logits);
int run_step(run *r, int32_t token, int pos, float *logits);
// Debug: after every layer of the following run_prefill / run_step, the residual stream of the last position is written to buf (fp32, one residual per layer; the width is the model's, see its run.c).
void run_debug_dump(run *r, float *buf);

// Test hooks and introspection, for any model's harnesses. run_ckpt_request asks the next run_prefill to save the state at the given token counts (ascending multiples of 64, below the
// prompt length) into the given slots, inside the pass: no extra pass. run_ckpt_list gives each slot's position (-1 empty) and returns how many are in use. run_spec_force: the next
// drafted step verifies these drafts instead of the merged ones (0: a plain step). run_set_split: prefills also end chunks at these tokens (ascending, at most 8; n = 0 clears), as
// resuming from a checkpoint there would: the reference a cache hit is held to is a cold prefill split at every resume point in the history of the checkpoint it used.
int run_session_info(run *r, int session, int *tokens, int *pages);   // cached tokens and the KV pages a session holds on the device
int run_ckpt_request(run *r, const int *pos, const int *slot, int n);
int run_ckpt_list(const run *r, int *pos);
void run_spec_force(run *r, const int32_t *drafts, int n);
void run_set_split(run *r, const int *p, int n);
void run_set_spec_rows(run *r, int w);
// Sampling on the device for the greedy chain (run_greedy_*) and the drafted steps (run_spec_*), whose tokens are then drawn from the sampled distribution instead of the argmax.
// temp <= 0: greedy (the default, and what the unmodified kernels do). Otherwise softmax(logits / temp) over the top_k best, nucleus top_p inside them, 1 <= top_k <= RUN_SAMPLE_KMAX
// (else -1: no device path, sample on the host); the draw of a token depends on (seed, its position) only. Call before the first step of a request; it stays until changed.
#define RUN_SAMPLE_KMAX 64
int run_set_sampling(run *r, float temp, float top_p, int top_k, uint64_t seed);
// Greedy decoding without leaving the device: run_greedy_begin sets the first step's input (the token at position pos); every run_greedy_step runs
// one step and returns in `next` the token its logits chose (the lowest id on ties, padding ids excluded), which is already the next step's input.
int run_greedy_begin(run *r, int32_t token, int pos);
int run_greedy_step(run *r, int32_t *next);
// A prefill takes minutes on a long prompt: `fn(arg)` is asked between its chunks (run_prefill and run_prefill_cached) and a nonzero answer stops it, returning 1. A
// stopped prefill keeps the chunks that finished (the next prefill resumes from them). No logits are left. fn NULL clears it.
void run_set_cancel(run *r, int (*fn)(void *), void *arg);
// Chunk size for the following run_prefill calls (default and maximum PREFILL_CHUNK): a test hook for checking that chunking does not change the result.
void run_set_chunk(run *r, int n);   // the prefill's chunk size: n, or the model's largest when n < 1 or above it
// The order the KV pool hands out pages: ascending (seed 0) or a permutation (any other seed): results must not depend on it. Drops every session's contents. 0 or -1.
int run_set_block_shuffle(run *r, unsigned seed);
#endif
