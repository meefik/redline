// Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B): compile-time shapes, the quantizer constants the kernels assume, the tokens and the .red's model id.
// Each model has its own model.h, fixed at build time, never a run-time switch.
#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

#define MODEL_RED_ID 3   // the .red header's model field

// the experts are trellis-coded: CODE 1 with our own pair (A, B), 16-bit states, 256-row sequences, 128-wide Hadamard blocks
// without signs; the embedding is trellis-coded too, with a scale per MODEL_EMBED_GROUP columns
#define MODEL_MAD0 16078309u
#define MODEL_MAD1 482661503u
#define MODEL_L 16
#define MODEL_T 256
#define MODEL_ROT_BLOCK 128
#define MODEL_ROT_SEED 0
#define MODEL_EMBED_GROUP 128   // the trellis embedding's scales; a file without one says 0

// text model (config.json, text_config)
#define MODEL_LAYERS 40
#define MODEL_HIDDEN 2048
#define MODEL_HC 4                                   // hyper-connection streams: the residual stream is 4 x 2048 features per token
#define MODEL_STREAM (MODEL_HC * MODEL_HIDDEN)
#define MODEL_HC_RANK 256
#define MODEL_VOCAB 248320                           // lm_head rows (padded); the tokenizer has 248,077 ids
#define MODEL_TOK_COUNT 248077
#define MODEL_EPS 1e-6f
#define MODEL_MAX_CTX 1048576                        // the checkpoint's max_position_embeddings (plain RoPE, no scaling)
#define MODEL_MAX_CONCURRENT 16   // sessions whose requests run at once (batched steps); max_concurrent (redline.yml) is capped to it

// indexed attention (every 4th layer: 3, 7, ..., 39)
#define MODEL_Q_HEADS 16
#define MODEL_KV_HEADS 2
#define MODEL_HEAD_DIM 256
#define MODEL_ROPE_DIM 64
// gated delta net (the other layers)
#define MODEL_GDN_QK_HEADS 16
#define MODEL_GDN_V_HEADS 32
#define MODEL_GDN_DIM 128
#define MODEL_GDN_CONV (2 * MODEL_GDN_QK_HEADS * MODEL_GDN_DIM + MODEL_GDN_V_HEADS * MODEL_GDN_DIM)   // 8192 channels through the width-4 conv
// MoE (every layer): 256 routed experts, 8 per token, and a gated shared expert, both of width 512
#define MODEL_EXPERTS 256
#define MODEL_TOPK 8
#define MODEL_INTER 512

typedef enum { LAYER_GDN, LAYER_ATTN } layer_kind;
static inline layer_kind model_layer_kind(int l) { return (l % 4 == 3) ? LAYER_ATTN : LAYER_GDN; }

// special tokens (tokenizer.json's added tokens)
// images (engine/model_api.h): the pad of <|image_pad|>, 32 x 32 pixels a merged patch, preprocessor_config.json's shortest_edge and longest_edge
#define MODEL_IMAGE_PAD 248056
#define MODEL_IMAGE_FACTOR 32
#define MODEL_IMAGE_MIN_PIXELS 65536
#define MODEL_IMAGE_MAX_PIXELS 16777216
#define MODEL_IMAGE_PROC 0         // image.h: IMAGE_QWEN
#define TOK_EOS 248044        // <|endoftext|>
#define TOK_IM_START 248045
#define TOK_IM_END 248046     // ends an assistant turn
#define TOK_TOOL_CALL 248058     // <tool_call>
#define TOK_TOOL_CALL_END 248059  // </tool_call>
#define TOK_THINK 248068
#define TOK_THINK_END 248069

// What the shared CLI and server ask of a model's tokens (src/engine/main.c, serve.c).
// DFlash2 drafter (layers/kernels/drafter.hip is built for these): width, query / KV heads of 128, whether a query in the block sees only earlier block rows
#define MODEL_DRAFT_DIM 2048
#define MODEL_DRAFT_Q_HEADS 16
#define MODEL_DRAFT_KV_HEADS 2
#define MODEL_DRAFT_CAUSAL 1
#define MODEL_DRAFT_INTER 6144    // the MLP width
#define MODEL_DRAFT_AUX 10240      // the taps of a position, concatenated: fc's input
#define MODEL_DRAFT_ROPE_THETA 1.0e7f
#define MODEL_DRAFT_VOCAB MODEL_VOCAB      // the selector codebooks' rows
#define MODEL_DRAFT_MASK 248077     // the mask token of the block
#define MODEL_ID "qwen4-35b-a3b"
static const int MODEL_STOP[] = {TOK_IM_END, TOK_EOS};   // generation_config's eos_token_id
#define MODEL_NSTOP 2
static inline int model_stop(int t) {
  for (int i = 0; i < MODEL_NSTOP; i++)
    if (t == MODEL_STOP[i]) return 1;
  return 0;
}
static inline int model_turn_start(int t) { return t == TOK_IM_START; }   // opens a message (the prefix cache's landmarks)
// The output channel a token switches to (1 reasoning, 0 content), or -1: </think> ends the reasoning. The prompt already ends in <think>.
static inline int model_channel(int t) { return t == TOK_THINK_END ? 0 : -1; }
// A tool call is <tool_call> and </tool_call>, which are special tokens, around plain text: both are part of the call's text for the server.
#define MODEL_TOOL_MARK "<tool_call>"
static inline int model_header(int t) { (void)t; return 0; }
static inline int model_header_end(int t) { (void)t; return 0; }   // no header names the channel
static inline int model_header_channel(const char *h, size_t n) { (void)h; (void)n; return -1; }
#define MODEL_PROMPT_HEADER 0
static inline int model_tool_start(int t) { return t == TOK_TOOL_CALL; }
static inline int model_tool_text(int t) { return t == TOK_TOOL_CALL || t == TOK_TOOL_CALL_END; }

// What the server asks of a model's chat options (src/engine/serve.c): the defaults of a request (the template's own: effort high, thinking on), and whether the prompt
// leaves the model in its reasoning: the generation prompt ends in <think> unless the effective effort is off (enable_thinking false, or reasoning_effort "off").
#define MODEL_CHAT_OPTS {-1, NULL, -1, NULL, NULL}
#define MODEL_TOP_K 20   // top_k of a request that names none: the model's generation_config
#define MODEL_TOP_P 0.95   // top_p of a request that names none: the model's generation_config
static inline int model_reasoning(int think, const char *effort) { return think != 0 && !(effort && effort[0] == 'o' && effort[1] == 'f' && effort[2] == 'f' && !effort[3]); }

#endif
