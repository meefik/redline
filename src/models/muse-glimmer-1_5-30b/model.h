// Muse-Glimmer-1.5-30B (meta-models/Muse-Glimmer-1.5-30B, muse_glimmer): compile-time shapes, tokens and the .red checks.
// Each model has its own model.h, fixed at build time, never a run-time switch.
#ifndef MODEL_H
#define MODEL_H

#include <stddef.h>

#define MODEL_RED_ID 4   // the .red header's model field

// every large matrix is trellis-coded (the code of layers/kernels/tq_gemv.h); the small tensors are norms, in bf16
#define MODEL_MAD0 16078309u
#define MODEL_MAD1 482661503u
#define MODEL_L 16
#define MODEL_T 256
#define MODEL_ROT_BLOCK 128
#define MODEL_ROT_SEED 1   // the output projections may be coded with random input signs (quantize.py picks by weight error): weights_signs
#define MODEL_EMBED_GROUP 128   // the trellis embedding's scales

// text model (config.json, text_config)
#define MODEL_LAYERS 52
#define MODEL_HIDDEN 6656
#define MODEL_INTER 19968        // the MLP's width (SwiGLU: gate and up are one matrix of 2 x 19968 rows)
#define MODEL_VOCAB 202048       // the head's rows (vocab_size), = the tokenizer's ids; embed and head are padded to 202,240 (a multiple of 256)
#define MODEL_VOCAB_PAD 202240
#define MODEL_MAX_CTX 1048576
#define MODEL_MAX_CONCURRENT 16  // sessions resident at once; max_concurrent (redline.yml) is capped to it
#define MODEL_EPS 1e-5f          // rms_norm_eps: the input norms, the QK norms, the embedding's and the final norm
#define MODEL_POST_EPS 1e-8f     // post_norm_eps: the norms that close the attention and the MLP
// attention: 32 query heads, 2 KV heads of 128. Every fourth layer (3, 7, ..., 51) is global and has no position encoding (layer_rope_theta 0); the others slide over 2,048
// tokens with RoPE (theta 500,000, rotate-half over the 128 dimensions). The queries and keys are normed without a weight, the queries scaled by qk_scale_factor, and
// the output is gated by sigmoid(gate_proj(x)).
#define MODEL_Q_HEADS 32
#define MODEL_KV_HEADS 2
#define MODEL_HEAD_DIM 128
#define MODEL_WINDOW 2048
#define MODEL_ROPE_THETA 500000.0f
#define MODEL_QK_SCALE 3.87f
#define MODEL_OUT_MULT 0.19611613513818404f   // output_multiplier: the head's logits times it, then final_logit_softcapping x tanh(. / it)
#define MODEL_SOFTCAP 20.0f
static inline int model_full_layer(int l) { return l % 4 == 3; }
#define MODEL_GLOBALS 13   // the global layers' KV is the shared pool's; the 39 sliding layers keep a ring each session

// the vision tower (vision.red): an image is gh x gw <|patch|> tokens between <|image_start|> and <|image_end|>, a token 28 x 28 pixels, at most 4,096 an image
#define MODEL_IMAGE_PAD 200092
#define MODEL_IMAGE_FACTOR 28
#define MODEL_IMAGE_MIN_PIXELS 0
#define MODEL_IMAGE_MAX_PIXELS (4096L * 28 * 28)
#define MODEL_IMAGE_PROC 1       // image.h: IMAGE_GLIMMER

// special tokens
#define TOK_BOS 200000
#define TOK_EOS 200001           // <|end_of_text|>, with <|eot|> the generation_config's eos_token_id
#define TOK_EOM 200007           // <|eom|>: the end of a message the turn goes on after
#define TOK_EOT 200008           // <|eot|>: the end of the turn
#define TOK_PAD 200018
#define TOK_START 200022         // <|start|>: opens a message, then its header (assistant to=self)
#define TOK_MESSAGE 200023       // <|message|>: closes the header, the content follows

// the DFlash2 drafter (meta-models/Muse-Glimmer-1.5-30B-assistant, config.json): its widths and the taps it reads (the outputs of layers 1, 13, 25, 37 and 49)
#define MODEL_DRAFT_DIM 6656
#define MODEL_DRAFT_Q_HEADS 32
#define MODEL_DRAFT_KV_HEADS 8
#define MODEL_DRAFT_CAUSAL 0
#define MODEL_DRAFT_INTER 19968   // the MLP width
#define MODEL_DRAFT_AUX 33280     // the taps of a position, concatenated: fc's input
#define MODEL_DRAFT_ROPE_THETA 5.0e5f
#define MODEL_DRAFT_VOCAB MODEL_VOCAB   // the selector codebooks' rows
#define MODEL_DRAFT_MASK 201818   // the mask token of the block
static inline int model_tap(int l) { return l % 12 == 1 && l <= 49 ? l / 12 : -1; }   // the drafter's tap k is the output of layer 12 k + 1

#define MODEL_ID "muse-glimmer-1_5-30b"
static const int MODEL_STOP[] = {TOK_EOS, TOK_EOT};
#define MODEL_NSTOP 2
static inline int model_stop(int t) { return t == TOK_EOS || t == TOK_EOT; }
static inline int model_turn_start(int t) { return t == TOK_START; }
// A message is <|start|>assistant to=<recipient><|message|> content <|eom|> or <|eot|>: the recipient "self" is the reasoning, "user" (and "commentary") the answer, a tool's
// name a call, <atem:function_calls> in the content. The header's text names the channel, so model_channel never does.
static inline int model_channel(int t) { (void)t; return -1; }
static inline int model_header(int t) { return t == TOK_START; }
static inline int model_header_end(int t) { return t == TOK_MESSAGE; }
static inline int model_header_channel(const char *h, size_t n) {   // 1 for "to=self", the whole recipient: a tool may be named self...
  for (size_t i = 0; i + 7 <= n; i++)
    if (h[i] == 't' && h[i + 1] == 'o' && h[i + 2] == '=' && h[i + 3] == 's' && h[i + 4] == 'e' && h[i + 5] == 'l' && h[i + 6] == 'f'
        && (i + 7 == n || h[i + 7] == ' ' || h[i + 7] == '\n' || h[i + 7] == '<')) return 1;
  return 0;
}
#define MODEL_PROMPT_HEADER 1   // the generation prompt is <|start|>assistant: the model writes " to=self<|message|>" itself
// A tool call is plain text in the content (<atem:function_calls> ...); the messages after the first start at <|eom|><|start|>assistant to=<tool>, whose special tokens are the call's text
#define MODEL_TOOL_MARK "<atem:function_calls>"
static inline int model_tool_start(int t) { (void)t; return 0; }
static inline int model_tool_text(int t) { return t == TOK_EOM || t == TOK_START || t == TOK_MESSAGE; }

// What the server asks of a model's chat options (src/engine/serve.c): the defaults of a request (thinking on, the template's own effort), and whether the prompt leaves the
// model in its reasoning (never: the model opens its own message)
#define MODEL_CHAT_OPTS {1, NULL, -1, NULL, NULL}
#define MODEL_TOP_K 64   // top_k of a request that names none: the model's generation_config
#define MODEL_TOP_P 0.95   // top_p of a request that names none: the model's generation_config
static inline int model_reasoning(int think, const char *effort) { (void)think; (void)effort; return 0; }

#endif
