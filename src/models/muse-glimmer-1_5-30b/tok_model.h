// Muse-Glimmer-1.5-30B's tokenizer specifics, included by engine/tok.c: no normalizer, BPE with ignore_merges and the o200k-style split pattern (layers/tok_split_o200k.h,
// as Inkling-2-Mini's). The packer refuses a tokenizer.json that differs from this.
#ifndef TOK_MODEL_H
#define TOK_MODEL_H

#define TOK_NFC 0             // tokenizer.json has no normalizer
#define TOK_IGNORE_MERGES 1   // a pre-token that is a whole vocabulary entry is that entry, whatever the merges would give

#include "tok_split_o200k.h"

#endif
