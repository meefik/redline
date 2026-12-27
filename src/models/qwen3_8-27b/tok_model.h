// Qwen3.8-27B's tokenizer specifics, included by engine/tok.c (one translation unit, so split_at inlines into the encoder):
// NFC and the pre-tokenizer's split pattern.
#ifndef TOK_MODEL_H
#define TOK_MODEL_H

#define TOK_NFC 1             // the checkpoint's normalizer
#define TOK_IGNORE_MERGES 0

#include "tok_split_qwen.h"

#endif
