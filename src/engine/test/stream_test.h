// Prompts of natural text and the helpers on logits that the Qwen tests share (header-only, so that no test needs a corpus file). Include model.h (through the model's
// headers), sample.h and model_open_test.h first.
#ifndef STREAM_TEST_H
#define STREAM_TEST_H

// Three texts of the kinds drafting meets: code (repetitive), markdown and prose.
static inline const char *sample_code(void) {
  return
    "#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n\n"
    "typedef struct {\n  uint32_t *slot;\n  size_t head, tail, cap;\n} ring;\n\n"
    "static int ring_init(ring *r, size_t cap) {\n  r->slot = calloc(cap, sizeof *r->slot);\n  r->head = r->tail = 0;\n  r->cap = cap;\n  return r->slot ? 0 : -1;\n}\n\n"
    "static int ring_push(ring *r, uint32_t v) {\n  const size_t next = (r->head + 1) % r->cap;\n  if (next == r->tail) return -1;\n  r->slot[r->head] = v;\n  r->head = next;\n  return 0;\n}\n\n"
    "static int ring_pop(ring *r, uint32_t *v) {\n  if (r->head == r->tail) return -1;\n  *v = r->slot[r->tail];\n  r->tail = (r->tail + 1) % r->cap;\n  return 0;\n}\n\n"
    "static size_t ring_len(const ring *r) {\n  return (r->head + r->cap - r->tail) % r->cap;\n}\n\n"
    "int main(void) {\n  ring r;\n  if (ring_init(&r, 8)) return 1;\n  for (uint32_t i = 0; i < 7; i++) ring_push(&r, i * i);\n"
    "  uint32_t v;\n  while (!ring_pop(&r, &v)) printf(\"%u of %zu\\n\", v, ring_len(&r));\n  free(r.slot);\n  return 0;\n}\n";
}
static inline const char *sample_md(void) {
  return
    "# Installing the engine\n\n"
    "The engine builds with a C compiler and the ROCm device compiler. It has no other dependencies.\n\n"
    "## Requirements\n\n- A Linux machine with a supported AMD GPU.\n- At least 32 GB of GPU memory for the 35B model.\n- A fast disk: the weights are read once, at start-up.\n\n"
    "## Build\n\n1. Clone the repository.\n2. Run `make engine` in the top directory.\n3. Run `make check` to test the build.\n\n"
    "## Running\n\nPoint the server at a model folder:\n\n```sh\nredline serve --model models/qwen4-35b-a3b --port 8080\n```\n\n"
    "The server answers OpenAI-style requests on `/v1/chat/completions`. A request that continues an earlier conversation reuses its cache, so only the new tokens are computed.\n\n"
    "## Troubleshooting\n\n- If the build stops at the device compiler, check that the ROCm tree has the HIP headers.\n- If start-up is slow, the weights are being read from a cold disk.\n"
    "- If a request is rejected, the response names the field that was wrong.\n";
}
static inline const char *sample_prose(void) {
  return
    "The harbour town had one street that mattered, and it ran from the fish market down to the lighthouse. In the early morning the boats came in on the tide, "
    "and the men who unloaded them spoke very little, because the work was old and everyone knew his part of it. Gulls followed the nets. A woman in a yellow coat "
    "counted crates on a clipboard, and a boy carried tea from the bakery to the sheds, careful not to spill it on the wet stones. By nine the sun had cleared the hills "
    "and the whole bay turned the colour of pewter, then of brass. Visitors arrived on the ferry and walked up the street looking for somewhere to eat, and the town "
    "let them look. It had learned that people who rush are rarely worth the trouble, and that those who linger tend to come back in the spring.\n";
}

// n token ids of a deterministic prompt: the three texts (about 900 tokens), then again from a shifted start, and so on. Natural, predictable text keeps the logits of a
// correct engine close across the paths a test compares (random ids give a flat distribution, whose logits move by far more under bf16 noise).
static inline int32_t *text_stream(const tok *t, int n) {
  ids a = {0};
  const char *parts[] = {sample_code(), sample_md(), sample_prose()};
  for (int i = 0; i < 3; i++) tok_encode_text(t, parts[i], strlen(parts[i]), &a);
  int32_t *s = malloc((size_t)n * 4 + 16);
  for (int k = 0, shift = 0; k < n; shift += 37)
    for (size_t j = 0; j < a.n && k < n; j++) s[k++] = a.v[(j + (size_t)shift) % a.n];
  ids_free(&a);
  return s;
}

static inline int argmax_row(const float *l) {   // the lowest id on ties, over the tokenizer's ids
  int b = 0;
  for (int i = 1; i < MODEL_TOK_COUNT; i++)
    if (l[i] > l[b]) b = i;
  return b;
}
// KL(softmax p || softmax q) over the tokenizer's ids
static inline double kl_div(const float *p, const float *q) {
  double mp = -1e30, mq = -1e30, sp = 0, sq = 0, k = 0;
  for (int i = 0; i < MODEL_TOK_COUNT; i++) { mp = fmax(mp, p[i]); mq = fmax(mq, q[i]); }
  for (int i = 0; i < MODEL_TOK_COUNT; i++) { sp += exp(p[i] - mp); sq += exp(q[i] - mq); }
  for (int i = 0; i < MODEL_TOK_COUNT; i++) {
    const double lp = p[i] - mp - log(sp), lq = q[i] - mq - log(sq);
    k += exp(lp) * (lp - lq);
  }
  return k;
}
// The first token of a request from the prefill's logits, as the server picks it: the argmax, or a draw with the request's sampling (top_p 0.95, top_k 20).
static inline int32_t first_token(float *logits, float temp, uint64_t seed) {
  if (temp <= 0) return argmax_row(logits);
  sampler sm;
  sampler_init(&sm, temp, 0.95f, 20, seed);
  return sampler_pick(&sm, logits, MODEL_TOK_COUNT);
}
#endif
