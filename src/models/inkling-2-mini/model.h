// Inkling-2-Mini (thinkingmachines/Inkling-2-Mini, inkling2_loop): compile-time shapes, tokens and the .red checks.
// Each model has its own model.h, fixed at build time, never a run-time switch.
#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

#define MODEL_RED_ID 2   // the .red header's model field

// the routed experts are trellis-coded (the Qwen4 code: layers/kernels/tq_gemv.h), the rest as the checkpoint stores it
#define MODEL_MAD0 16078309u
#define MODEL_MAD1 482661503u
#define MODEL_L 16
#define MODEL_T 256
#define MODEL_ROT_BLOCK 128
#define MODEL_ROT_SEED 0
#define MODEL_EMBED_GROUP 128   // the trellis embedding's scales

// text model (config.json, text_config)
#define MODEL_LAYERS 24
#define MODEL_HIDDEN 2304
#define MODEL_VOCAB 200058      // the head's rows (unpadded_vocab_size), = the tokenizer's ids; embed / unembed are padded to 201,024
#define MODEL_MAX_CTX 1048576
#define MODEL_MAX_CONCURRENT 16   // sessions resident at once, each with the KV caches of its share of the pool; max_concurrent (redline.yml) is capped to it
#define MODEL_EPS 1e-6f
// layers 6..17 run three times (loop_config): 6 + 3 x 12 + 6 = 48 layer applications per token, each with its own KV and
// convolution state; a new attention-residual block starts at every sixth layer
#define MODEL_LOOP_START 6
#define MODEL_LOOP_END 18
#define MODEL_PASSES 3
#define MODEL_APPS 48
#define MODEL_BLOCK 6
// attention: 24 query heads, 8 KV heads of 128; layers 5, 11, 17, 23 are global (dynamic K / V convolutions, log scaling),
// the others slide over 1,024 tokens
#define MODEL_Q_HEADS 24
#define MODEL_KV_HEADS 8
#define MODEL_HEAD_DIM 128
#define MODEL_WINDOW 1024
#define MODEL_D_REL 16
#define MODEL_QK_CLIP 22.627416997969522f
#define MODEL_REL_CLIP 8.0f
#define MODEL_LOG_ALPHA 0.1f
#define MODEL_LOG_FLOOR 8192.0f
static inline int model_full_layer(int l) { return l % 6 == 5; }
// MoE: 128 experts of width 1152, 8 per token, weights x 8; trellis-coded at 4 bits in layers 0..19, at 6 in 20..23 (the .red tells; a layer may be 3 to 6)
#define MODEL_EXPERTS 128
#define MODEL_TOPK 8
#define MODEL_INTER 1152
#define MODEL_ROUTE_SCALE 8.0f
#define MODEL_GATE_RANK 64

// special tokens
#define TOK_MESSAGE_USER 200000
#define TOK_MESSAGE_MODEL 200001
#define TOK_MESSAGE_TOOL 200003  // <|message_user|>, <|message_model|>, <|message_system|>, <|message_tool|>: 200000..200003
#define TOK_CONTENT_TEXT 200004
#define TOK_EOS 200006           // <|content_model_end_sampling|>: ends the model's turn (generation_config eos_token_id)
#define TOK_CONTENT_THINKING 200008
#define TOK_END_MESSAGE 200010
#define TOK_INVOKE_TOOL_JSON 200049  // <|content_invoke_tool_json|>: a tool call, as JSON, up to <|end_message|>

// What the shared CLI and server ask of a model's tokens (src/engine/main.c, serve.c).
// DFlash2 drafter (layers/kernels/drafter.hip is built for these): width, query / KV heads of 128, whether a query in the block sees only earlier block rows
#define MODEL_DRAFT_DIM 2304
#define MODEL_DRAFT_Q_HEADS 32
#define MODEL_DRAFT_KV_HEADS 8
#define MODEL_DRAFT_CAUSAL 0
#define MODEL_DRAFT_INTER 6912    // the MLP width
#define MODEL_DRAFT_AUX 9216      // the taps of a position, concatenated: fc's input
#define MODEL_DRAFT_ROPE_THETA 1.0e4f
#define MODEL_DRAFT_VOCAB 201024      // the selector codebooks' rows
#define MODEL_DRAFT_MASK 200056     // the mask token of the block
#define MODEL_ID "inkling-2-mini"
static const int MODEL_STOP[] = {TOK_EOS};
#define MODEL_NSTOP 1
static inline int model_stop(int t) { return t == TOK_EOS; }
static inline int model_turn_start(int t) { return t >= TOK_MESSAGE_USER && t <= TOK_MESSAGE_TOOL; }
// The model writes each part of its turn as a section, <|message_model|> [a name] <|content_...|> ... <|end_message|>:
// <|content_thinking|> opens reasoning, <|content_text|> the answer, <|content_invoke_tool_json|> a tool call (content side).
static inline int model_channel(int t) {
  return t == TOK_CONTENT_THINKING ? 1 : (t == TOK_CONTENT_TEXT || t == TOK_INVOKE_TOOL_JSON) ? 0 : -1;
}
// The text after <|message_model|> up to the section's kind is a header (a name), not content. A tool call is the marker's
// section with its special tokens spelled out, as src/models/inkling-2-mini/chat.c's chat_parse_calls reads it.
#define MODEL_TOOL_MARK "<|content_invoke_tool_json|>"
static inline int model_header(int t) { return t == TOK_MESSAGE_MODEL; }
static inline int model_header_end(int t) { (void)t; return 0; }   // no header names the channel
static inline int model_header_channel(const char *h, size_t n) { (void)h; (void)n; return -1; }
#define MODEL_PROMPT_HEADER 0
static inline int model_tool_start(int t) { return t == TOK_INVOKE_TOOL_JSON; }
static inline int model_tool_text(int t) { return t == TOK_INVOKE_TOOL_JSON || t == TOK_END_MESSAGE || t == TOK_MESSAGE_MODEL; }

// What the server asks of a model's chat options (src/engine/serve.c): the defaults of a request, and whether the prompt leaves the model in its reasoning
#define MODEL_CHAT_OPTS {1, "high", -1, NULL, NULL}
#define MODEL_TOP_K 20   // top_k of a request that names none (its generation_config sets none; drafted decode needs 1-64)
#define MODEL_TOP_P 1.0   // top_p of a request that names none: its model card's official default
static inline int model_reasoning(int think, const char *effort) { (void)effort; return think; }

#endif
