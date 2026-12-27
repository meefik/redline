// What src/engine/ asks of the model it is built for: the only way engine code reaches models/<model>/model.h (the Makefile puts -I<model> on the include path), so this list is
// the whole contract. A model's model.h provides, besides its own shapes:
//   .red identity (red.c)       MODEL_RED_ID, and the quantiser constants the file header must repeat: MODEL_MAD0, MODEL_MAD1, MODEL_L, MODEL_T, MODEL_ROT_BLOCK, MODEL_ROT_SEED,
//                               MODEL_EMBED_GROUP (0 where the model has no such quantiser; a file
//                               whose embedding is not trellis-coded says 0)
//   sizes (main.c, serve.c)     MODEL_VOCAB (logit rows, padding included), MODEL_MAX_CTX, MODEL_MAX_CONCURRENT (the most run_new_cfg takes)
//   naming (serve.c)            MODEL_ID, the id the server reports
//   tokens (main.c, serve.c)    MODEL_STOP[] / MODEL_NSTOP, model_stop(t): the tokens that end a turn
//                               model_turn_start(t): a token that opens a message (the prefix cache's landmarks)
//                               model_channel(t): the channel a token switches to (1 reasoning, 0 content), or -1
//                               model_header(t): the token opens a section header whose text is not content
//                               model_header_end(t), model_header_channel(text, n): a token that ends a header whose text names the channel (Muse-Glimmer's
//                               <|start|>assistant to=self<|message|>), and that channel (1 / 0, -1: none); MODEL_PROMPT_HEADER: 1 when the generation prompt
//                               ends inside a header
//                               MODEL_TOOL_MARK, model_tool_start(t), model_tool_text(t): where a tool call starts and which special tokens belong to its text
//   chat options (serve.c)      MODEL_CHAT_OPTS, a chat_opts initialiser (engine/chat.h): the defaults of a request
//                               MODEL_TOP_K, MODEL_TOP_P: of a request and a redline.yml that name none
//                               model_reasoning(think, effort): whether the generation prompt leaves the model reasoning
//   images (serve.c, optional) MODEL_IMAGE_PAD (the token chat_encode emits once an image; the engine repeats it once a merged patch), MODEL_IMAGE_FACTOR (pixels a side of
//                               one), MODEL_IMAGE_MIN_PIXELS, MODEL_IMAGE_MAX_PIXELS (the processor's limits), MODEL_IMAGE_PROC (image.h: its resize). A model without them takes
//                               no images.
// A model with a different need adds it here first, so that the engine never grows a #if on the model.
#ifndef MODEL_API_H
#define MODEL_API_H
#include "model.h"

#ifndef MODEL_IMAGE_PAD
#define MODEL_IMAGE_PAD (-1)
#define MODEL_IMAGE_FACTOR 32
#define MODEL_IMAGE_MIN_PIXELS 0
#define MODEL_IMAGE_MAX_PIXELS 0
#define MODEL_IMAGE_PROC 0
#endif

#if !defined(MODEL_RED_ID) || !defined(MODEL_MAD0) || !defined(MODEL_MAD1) || !defined(MODEL_L) || !defined(MODEL_T) || !defined(MODEL_ROT_BLOCK) || !defined(MODEL_ROT_SEED) || \
    !defined(MODEL_EMBED_GROUP)
#error "model.h must define the .red identity constants of engine/model_api.h"
#endif
#if !defined(MODEL_VOCAB) || !defined(MODEL_MAX_CTX) || !defined(MODEL_MAX_CONCURRENT) || !defined(MODEL_ID) || !defined(MODEL_NSTOP) || !defined(MODEL_TOOL_MARK) || !defined(MODEL_CHAT_OPTS) || !defined(MODEL_TOP_K) || !defined(MODEL_TOP_P) || !defined(MODEL_PROMPT_HEADER)
#error "model.h must define the sizes, names and chat options of engine/model_api.h"
#endif
#endif
