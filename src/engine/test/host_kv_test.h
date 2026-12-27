// The body of every model's check of the host tier (engine/tier.c, and the model's image_out / image_in), on the real model. Include model_open_test.h (through the model's
// model_test.h) first; a model's host_kv_check calls host_kv with its argmax.
// A request is a prefill with a checkpoint near its end, then a few greedy steps, hashed (the last prompt row's logits and the tokens). Three conversations take a first turn
// and a second one that extends it. Every request must equal its result on a run of one session (bit for bit: the same path) and resume at the same position when
//  - there are more conversations than slots, with two slots and with one: a conversation whose slot is taken goes to the tier and comes back whole;
//  - the pool holds one conversation: a turn takes the pages of the idle one, which goes to the tier the same way.
// A tier too small for an image drops the conversation: its next turn runs cold.
#ifndef HOST_KV_TEST_H
#define HOST_KV_TEST_H

#define HKV_GEN 8
#define HKV_T1 1300
#define HKV_T2 1500
#define HKV_TIER 65536   // tokens of ram_tokens: room for the three images, whose fixed state (recurrent states, checkpoints, drafter rows) counts too

typedef int32_t (*hkv_argmax)(const float *logits);
typedef struct { uint64_t hl, hg; int reused; } hkv_res;

static inline uint64_t hkv_fnv(uint64_t h, const void *p, size_t n) {
  const unsigned char *b = p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

static inline void hkv_request(run *r, const int32_t *t, int T, hkv_argmax argmax, hkv_res *o) {
  static float lg[MODEL_VOCAB];
  const int s = run_session_pick(r, t, T);
  RUN_OK(r, s < 0);
  o->reused = 0;
  RUN_OK(r, run_prefill_cached(r, t, T, (int[]){(T - 1) / 64 * 64}, 1, &o->reused) || run_logits_last(r, lg));
  o->hl = hkv_fnv(14695981039346656037ull, lg, sizeof lg);
  int32_t nx = argmax(lg);
  o->hg = 14695981039346656037ull;
  RUN_OK(r, run_greedy_begin(r, nx, T));
  for (int i = 0; i < HKV_GEN; i++) {
    RUN_OK(r, run_greedy_step(r, &nx));
    o->hg = hkv_fnv(o->hg, &nx, 4);
  }
  run_session_release(r, s);
}

static inline void host_kv(const test_model *m, hkv_argmax argmax) {
  const int32_t *conv[3];
  for (int c = 0; c < 3; c++) conv[c] = test_prose(m, HKV_T2, (unsigned)c + 1);
  hkv_res want[2][3], got;

  run *r = test_model_run(m, &(run_cfg){.sessions = 1, .kv_tokens = 4096});   // solo references: every second turn resumes from its own first one
  for (int c = 0; c < 3; c++) {
    hkv_request(r, conv[c], HKV_T1, argmax, &want[0][c]);
    hkv_request(r, conv[c], HKV_T2, argmax, &want[1][c]);
    CHECK(want[1][c].reused > 0, "solo: conversation %d resumes (%d)", c, want[1][c].reused);
  }
  run_free(r);

  const struct { const char *name; int sessions; long pool; } cases[] = {{"two slots", 2, 8192}, {"one slot", 1, 4096}, {"a pool of one", 2, 2048}};
  for (int k = 0; k < 3; k++) {
    r = test_model_run(m, &(run_cfg){.sessions = cases[k].sessions, .kv_tokens = cases[k].pool, .host_kv_tokens = HKV_TIER});
    CHECK(run_host_kv_tokens(r) == HKV_TIER, "host tier size");
    for (int turn = 0; turn < 2; turn++)
      for (int c = 0; c < 3; c++) {
        hkv_request(r, conv[c], turn ? HKV_T2 : HKV_T1, argmax, &got);
        CHECK(got.hl == want[turn][c].hl && got.hg == want[turn][c].hg, "%s: conversation %d, turn %d equals its solo result bit for bit", cases[k].name, c, turn + 1);
        if (turn) CHECK(got.reused == want[1][c].reused, "%s: conversation %d resumes where the solo run does (%d, solo %d)", cases[k].name, c, got.reused, want[1][c].reused);
      }
    run_free(r);
  }

  // a parked conversation that does not fit beside a request in progress: refused by run_kv_fit, not an error, and it comes back once there is room
  r = test_model_run(m, &(run_cfg){.sessions = 2, .kv_tokens = 3072, .host_kv_tokens = HKV_TIER});
  hkv_request(r, conv[0], HKV_T1, argmax, &got);
  const int held = run_session_pick(r, conv[2], HKV_T2);
  RUN_OK(r, held < 0 || run_prefill_cached(r, conv[2], HKV_T2, NULL, 0, &got.reused));
  const int s = run_session_pick(r, conv[0], HKV_T2);
  CHECK(s >= 0 && s != held, "no room for the parked conversation: another slot (%d), not an error (%s)", s, run_error(r));
  int fits = 1;
  run_kv_fit(r, &s, &(long){HKV_T2}, 1, &fits);
  CHECK(!fits, "and the request does not fit");
  run_session_release(r, s);
  run_session_release(r, held);
  hkv_request(r, conv[0], HKV_T2, argmax, &got);
  CHECK(got.hl == want[1][0].hl && got.hg == want[1][0].hg && got.reused == want[1][0].reused, "with room again it resumes from the tier (%d reused)", got.reused);
  run_free(r);

  r = test_model_run(m, &(run_cfg){.sessions = 1, .kv_tokens = 4096, .host_kv_tokens = 256});
  hkv_request(r, conv[0], HKV_T1, argmax, &got);
  hkv_request(r, conv[1], HKV_T1, argmax, &got);
  hkv_request(r, conv[0], HKV_T2, argmax, &got);
  CHECK(got.reused == 0, "a tier too small: the conversation is dropped and runs cold (%d reused)", got.reused);
  run_free(r);
}
#endif
