// C test of sessions and the KV page pool on the real model (needs Qwen3.8-27B under $MODELS_DIR and the GPU). Several conversations stay resident in one run, one request at
// a time, with KV pages (1,024 tokens) from a shared pool. A request is a prefill with a checkpoint near its end, then a few device-greedy steps, hashed (the last prompt row's
// logits and the tokens). A first turn of 1,200 tokens spans the page boundary at 1,024 and its checkpoint (1,152) lies in the second page, so a conversation holds 2 pages after either turn.
//  1. Solo reference: a one-session run does A1, A2 (resumes from A1's checkpoint), then A2 cold, B1, B2, C1, C2.
//  2. Two sessions, interleaved A1 B1 A2 B2: every request equals its solo result bit for bit and A2 and B2 resume from their own checkpoints; a third conversation takes the
//     least recently used session, and A1 again runs cold with the solo result.
//  3. A pool of 3 pages for two sessions: B1 takes a page of A's, which drops A whole; A2 then runs cold with the cold result.
//  4. A pool of 2 pages: run_max_ctx is 2,048, a 2,500-token prompt is rejected, a step past the pool fails with "KV pool exhausted", and requests that fit still run.
// The host tier is host_kv_check's.
#include "red.h"
#include "model_test.h"

#define GEN 8
#define T1 1200
#define T2 1500
#define V MODEL_VOCAB

static test_model m;
static float lg[V];
typedef struct { uint64_t hl, hg; int reused, sid; } res;

// one request on the current run: pick a session, prefill with a checkpoint at the last multiple of 64 below the prompt, decode GEN tokens; -1 when the prefill fails
static int request(run *rn, const int32_t *t, int T, res *o, int cold) {
  if (cold) RUN_OK(rn, run_set_block_shuffle(rn, 0));   // drops every session's contents
  o->sid = run_session_pick(rn, t, T);
  o->reused = 0;
  if (run_prefill_cached(rn, t, T, (int[]){(T - 1) / 64 * 64}, 1, &o->reused)) { run_session_release(rn, o->sid); return -1; }
  RUN_OK(rn, run_logits_last(rn, lg));
  o->hl = q38_fnv(Q38_FNV0, lg, sizeof lg);
  int32_t nx = q38_argmax(lg);
  o->hg = Q38_FNV0;
  RUN_OK(rn, run_greedy_begin(rn, nx, T));
  for (int i = 0; i < GEN; i++) {
    RUN_OK(rn, run_greedy_step(rn, &nx));
    o->hg = q38_fnv(o->hg, &nx, 4);
  }
  run_session_release(rn, o->sid);   // the request is over: the session may be picked (and its pages taken) again
  return 0;
}
#define REQ(rn, t, T, o) RUN_OK(rn, request(rn, t, T, o, 0))
#define SAME(what, a, b) CHECK((a)->hl == (b)->hl && (a)->hg == (b)->hg, "%s equals its solo result bit for bit", what)

static run *fresh(run *old, int sessions, long kv_pages) {
  if (old) run_free(old);
  return test_model_run(&m, &(run_cfg){.sessions = sessions, .kv_tokens = kv_pages * 1024});
}
static void held(run *rn, int s, int *tokens, int *pages) { RUN_OK(rn, run_session_info(rn, s, tokens, pages)); }

int main(void) {
  test_model_open(&m);
  const int32_t *A = test_prose(&m, 2600, 0), *B = test_prose(&m, 2600, 1), *C = test_prose(&m, 2600, 2);
  res a1s, a2s, a2c, b1s, b2s, c1s, c2s, r;
  int tk, pg;

  run *rn = fresh(NULL, 1, 8);   // 1. solo
  REQ(rn, A, T1, &a1s);
  REQ(rn, A, T2, &a2s);
  CHECK(a2s.reused == 1152, "solo: A2 resumes from A1's checkpoint (%d)", a2s.reused);
  RUN_OK(rn, request(rn, A, T2, &a2c, 1));
  CHECK(a2c.reused == 0, "solo: a cold request reuses nothing");
  RUN_OK(rn, request(rn, B, T1, &b1s, 1));
  REQ(rn, B, T2, &b2s);
  RUN_OK(rn, request(rn, C, T1, &c1s, 1));
  REQ(rn, C, T2, &c2s);
  CHECK(c2s.reused == 1152, "solo: C2 resumes from C1's checkpoint");

  rn = fresh(rn, 2, 8);   // 2. two sessions
  CHECK(run_kv_pool_tokens(rn) == 8 * 1024 && run_session_count(rn) == 2, "pool and session count");
  REQ(rn, A, T1, &r);
  SAME("A1", &r, &a1s);
  const int sa = r.sid;
  REQ(rn, B, T1, &r);
  SAME("B1", &r, &b1s);
  const int sb = r.sid;
  CHECK(sa != sb && r.reused == 0, "B1 gets its own session and reuses nothing");
  REQ(rn, A, T2, &r);
  SAME("A2 (after B1)", &r, &a2s);
  CHECK(r.sid == sa && r.reused == 1152, "A2 returns to A's session and resumes from its checkpoint (%d)", r.reused);
  REQ(rn, B, T2, &r);
  SAME("B2 (after A2)", &r, &b2s);
  CHECK(r.sid == sb && r.reused == 1152, "B2 returns to B's session and resumes from its checkpoint (%d)", r.reused);
  held(rn, sa, &tk, &pg);
  CHECK(tk == T2 && pg == 2, "A holds %d tokens in %d pages", tk, pg);
  REQ(rn, C, T1, &r);
  SAME("C1 (third conversation)", &r, &c1s);
  CHECK(r.sid == sa && r.reused == 0, "C1 takes the least recently picked session (A's)");
  REQ(rn, A, T1, &r);
  SAME("A1 again (cold, after eviction)", &r, &a1s);

  rn = fresh(rn, 2, 3);   // 3. a pool short of a page
  REQ(rn, A, T1, &r);
  const int pa = r.sid;
  REQ(rn, B, T1, &r);
  SAME("pool 3: B1", &r, &b1s);
  held(rn, pa, &tk, &pg);
  CHECK(tk == 0 && pg == 0, "B1 took a page of A's and dropped A whole (%d tokens, %d pages)", tk, pg);
  REQ(rn, A, T2, &r);
  SAME("pool 3: A2 (cold after eviction)", &r, &a2c);
  CHECK(r.reused == 0, "pool 3: A2 reuses nothing");

  rn = fresh(rn, 1, 2);   // 4. a pool smaller than the context
  CHECK(run_max_ctx(rn) == 2048, "a pool smaller than the context limits it (%d)", run_max_ctx(rn));
  CHECK(request(rn, A, 2500, &r, 0) == -1 && strstr(run_error(rn), "are supported"), "a 2,500-token prompt in a 2-page pool is rejected up front: %s", run_error(rn));
  REQ(rn, A, T1, &r);
  CHECK(run_step(rn, A[T1], 2048, NULL) == -1 && strstr(run_error(rn), "KV pool exhausted"), "a decode step past the pool fails: %s", run_error(rn));
  REQ(rn, A, 2000, &r);   // the pool stays usable: a request that nearly fills it runs

  return test_end();
}
