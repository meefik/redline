// Qwen4-35B-A3B's tokenizer specifics, included by engine/tok.c (one translation unit, so split_at inlines into the encoder): no normalizer (the reference tiktoken
// encoder applies none), the vocabulary's whole-piece shortcut (ignore_merges, as tiktoken's encode does) and the pre-tokenizer's split pattern, which is Qwen3.8's
// (the vocabulary and the merges are byte for byte Qwen3.8's too).
#ifndef TOK_MODEL_H
#define TOK_MODEL_H

#define TOK_NFC 0
#define TOK_IGNORE_MERGES 1

#include "tok_split_qwen.h"

#endif
