// Qwen3.8-27B: compile-time shapes and the quantizer constants the kernels assume.
// Each model has its own model.h, fixed at build time, never a run-time switch.
#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

#define MODEL_RED_ID 1   // the .red header's model field

// quantizer (checked against the .red header at open; the kernels bake them in)
#define MODEL_MAD0 16078309u
#define MODEL_MAD1 482661503u
#define MODEL_L 16
#define MODEL_T 256
#define MODEL_ROT_BLOCK 128
#define MODEL_ROT_SEED 1
#define MODEL_EMBED_GROUP 128

// text model (config.json, text_config)
#define MODEL_LAYERS 64
#define MODEL_HIDDEN 5120
#define MODEL_INTER 17408
#define MODEL_VOCAB 248320   // padded; the tokenizer has 248,077 ids
#define MODEL_TOK_COUNT 248077
#define MODEL_EPS 1e-6f
#define MODEL_MAX_CTX 262144
#define MODEL_MAX_CONCURRENT 16   // sessions resident at once (up to 16 run in one batched step); max_concurrent (redline.yml) is capped to it

// full attention (every 4th layer: 3, 7, ..., 63)
#define MODEL_Q_HEADS 24
#define MODEL_KV_HEADS 4
#define MODEL_HEAD_DIM 256
#define MODEL_ROPE_DIM 64          // partial_rotary_factor 0.25
#define MODEL_ROPE_THETA 1e7
// gated delta net (the other layers)
#define MODEL_GDN_QK_HEADS 16
#define MODEL_GDN_V_HEADS 48
#define MODEL_GDN_DIM 128
#define MODEL_GDN_CONV 4

// layer-kind table: run.c walks it; a new model adds kinds, not flags
typedef enum { LAYER_GDN, LAYER_ATTN } layer_kind;
static inline layer_kind model_layer_kind(int l) { return (l % 4 == 3) ? LAYER_ATTN : LAYER_GDN; }

// special tokens
#define TOK_EOS 248044        // <|endoftext|>
#define TOK_IM_START 248045
#define TOK_IM_END 248046     // ends an assistant turn
#define TOK_THINK 248068
#define TOK_THINK_END 248069

// What the shared CLI and server ask of a model's tokens (src/engine/main.c, serve.c).
// DFlash2 drafter (layers/kernels/drafter.hip is built for these): width, query / KV heads of 128, whether a query in the block sees only earlier block rows
#define MODEL_DRAFT_DIM 5120
#define MODEL_DRAFT_Q_HEADS 32
#define MODEL_DRAFT_KV_HEADS 8
#define MODEL_DRAFT_CAUSAL 0
#define MODEL_DRAFT_INTER 17408    // the MLP width
#define MODEL_DRAFT_AUX 25600      // the taps of a position, concatenated: fc's input
#define MODEL_DRAFT_ROPE_THETA 1.0e7f
#define MODEL_DRAFT_VOCAB MODEL_VOCAB      // the selector codebooks' rows
#define MODEL_DRAFT_MASK 248070     // the mask token of the block
// images (engine/model_api.h): the pad of <|image_pad|>, 32 x 32 pixels a merged patch, preprocessor_config.json's shortest_edge and longest_edge
#define MODEL_IMAGE_PAD 248056
#define MODEL_IMAGE_FACTOR 32
#define MODEL_IMAGE_MIN_PIXELS 65536
#define MODEL_IMAGE_MAX_PIXELS 16777216
#define MODEL_IMAGE_PROC 0         // image.h: IMAGE_QWEN
#define MODEL_ID "qwen3_8-27b"
static const int MODEL_STOP[] = {TOK_IM_END, TOK_EOS};   // the tokens that end the model's turn
#define MODEL_NSTOP 2
static inline int model_stop(int t) {
  for (int i = 0; i < MODEL_NSTOP; i++)
    if (t == MODEL_STOP[i]) return 1;
  return 0;
}
static inline int model_turn_start(int t) { return t == TOK_IM_START; }           // opens a message (the prefix cache's landmarks)
// The output channel a token switches to (1 reasoning, 0 content), or -1: </think> ends the reasoning.
static inline int model_channel(int t) { return t == TOK_THINK_END ? 0 : -1; }
// Tool calls are text (<tool_call> ... </tool_call>, plain tokens): no section headers, no special tokens in the call's text.
#define MODEL_TOOL_MARK "<tool_call>"
static inline int model_header(int t) { (void)t; return 0; }
static inline int model_header_end(int t) { (void)t; return 0; }   // no header names the channel
static inline int model_header_channel(const char *h, size_t n) { (void)h; (void)n; return -1; }
#define MODEL_PROMPT_HEADER 0
static inline int model_tool_start(int t) { (void)t; return 0; }
static inline int model_tool_text(int t) { (void)t; return 0; }

// What the server asks of a model's chat options (src/engine/serve.c): the defaults of a request, and whether the prompt leaves the model in its reasoning
#define MODEL_CHAT_OPTS {1, "medium", -1, NULL, NULL}
#define MODEL_TOP_K 20   // top_k of a request that names none: the model's generation_config
#define MODEL_TOP_P 0.95   // top_p of a request that names none: the model's generation_config
static inline int model_reasoning(int think, const char *effort) { (void)effort; return think; }

#endif
