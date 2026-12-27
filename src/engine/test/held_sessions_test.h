// The body of every model's check of which session a request picks (run_session_pick, run_session_release: engine/session.c, the same for every model), on the real model with
// three sessions. Include model_open_test.h (through the model's model_test.h) first. A model's batch test calls held_sessions(&m).
//  - a session a request holds is not picked by another, and a request finds every session held when all are: -1 with the error saying so; a released session is picked again;
//  - a conversation returns to its own session and resumes from where it was; another conversation does not take a session that is held;
//  - a new conversation takes the least recently picked idle session, which is not the one with the lowest index.
#ifndef HELD_SESSIONS_TEST_H
#define HELD_SESSIONS_TEST_H

#define HELD_N 200   // tokens of each conversation's first turn
#define HELD_CK 192  // where it asks for a checkpoint (a multiple of 64, which every model takes)

static inline run *held_run(const test_model *m) { return test_model_run(m, &(run_cfg){.sessions = 3, .kv_tokens = 3 * 4096}); }

static inline void held_sessions(const test_model *m) {
  const int32_t *p[5];
  for (int i = 0; i < 5; i++) p[i] = test_prose(m, 300, (unsigned)i);   // five conversations that share nothing
  int s[3], reused;

  run *r = held_run(m);
  for (int i = 0; i < 3; i++) {
    s[i] = run_session_pick(r, p[i], HELD_N);
    CHECK(s[i] >= 0, "pick %d", i);
    RUN_OK(r, run_prefill_cached(r, p[i], HELD_N, NULL, 0, &reused));
  }
  CHECK(s[0] != s[1] && s[1] != s[2] && s[0] != s[2], "three requests get three sessions (%d %d %d)", s[0], s[1], s[2]);
  CHECK(run_session_pick(r, p[3], HELD_N) == -1 && strstr(run_error(r), "held"), "a fourth request finds every session held: %s", run_error(r));
  run_session_release(r, s[1]);
  CHECK(run_session_pick(r, p[3], HELD_N) == s[1], "a released session is picked again");
  run_free(r);

  r = held_run(m);
  for (int i = 0; i < 3; i++) {
    s[i] = run_session_pick(r, p[i], HELD_N);
    RUN_OK(r, run_prefill_cached(r, p[i], HELD_N, (int[]){HELD_CK}, 1, &reused));   // a checkpoint near the end: a recurrent model resumes only from one (the last token is always computed)
    run_session_release(r, s[i]);   // idle, in the order 0 1 2
  }
  const int back = run_session_pick(r, p[0], HELD_N + 100);   // the first conversation's next turn is the newest pick: the order of last picks is now 1 2 0
  RUN_OK(r, run_prefill_cached(r, p[0], HELD_N + 100, NULL, 0, &reused));
  run_session_release(r, back);
  const int again = run_session_pick(r, p[1], HELD_N + 100);   // the second conversation's next turn: its prompt extends the first one's
  CHECK(again == s[1], "a conversation returns to its own session (%d, was %d)", again, s[1]);
  RUN_OK(r, run_prefill_cached(r, p[1], HELD_N + 100, NULL, 0, &reused));
  CHECK(reused >= HELD_CK && reused <= HELD_N, "and resumes from where it was (its checkpoint or its live state): %d tokens reused", reused);
  const int other = run_session_pick(r, p[4], HELD_N);
  CHECK(other != s[1], "another conversation does not take a held session (%d)", other);
  CHECK(back == s[0] && other == s[2], "it takes the least recently picked idle one: session %d, want %d (the order of last picks 2 0 1; not the lowest index)", other, s[2]);
  run_free(r);

  // the same with another order of picks (a model's pool may stamp the sessions itself, so one order does not show a session picked in the wrong order on every model): the
  // conversation of session 1 returns, and the new one takes the older of the other two, session 0
  r = held_run(m);
  for (int i = 0; i < 3; i++) {
    s[i] = run_session_pick(r, p[i], HELD_N);
    RUN_OK(r, run_prefill_cached(r, p[i], HELD_N, (int[]){HELD_CK}, 1, &reused));
    run_session_release(r, s[i]);
  }
  CHECK(run_session_pick(r, p[1], HELD_N + 100) == s[1], "the second conversation returns to its own session");
  RUN_OK(r, run_prefill_cached(r, p[1], HELD_N + 100, NULL, 0, &reused));
  const int old = run_session_pick(r, p[4], HELD_N);
  CHECK(old == s[0], "a new conversation takes the older idle session: %d, want %d", old, s[0]);
  run_free(r);
}
#endif
