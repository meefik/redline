// Tokenizer: Qwen byte-level BPE with the checkpoint's NFC normalizer and hand-coded pre-tokenizer, all data from the .red
// file. Output is held to be identical to the HF tokenizer's.
#ifndef TOK_H
#define TOK_H
#include <stddef.h>
#include <stdint.h>

#include "red.h"

typedef struct tok tok;

typedef struct {
  int32_t *v;
  size_t n, cap;
} ids;

tok *tok_load(const red *r, char *err, size_t errn);
void tok_free(tok *t);
void ids_free(ids *a);

// Encodes UTF-8 text (added tokens such as <|im_start|> are matched literally, as the HF tokenizer does). Appends to `out`.
// Returns 0, or -1 when the text is not valid UTF-8 (the engine rejects such input; it never guesses).
int tok_encode(const tok *t, const char *text, size_t n, ids *out);
// Plain text: as tok_encode, but added tokens in the text are ordinary text (a chat protocol's data, which must not inject control tokens).
int tok_encode_text(const tok *t, const char *text, size_t n, ids *out);
// The span of s[0..n) left after Python's str.strip() (what the chat template's |trim does).
void tok_trim(const char *s, size_t n, const char **out, size_t *outn);
// Raw bytes of token `id` (empty for an id without a piece); special tokens are the caller's to skip.
size_t tok_piece(const tok *t, int32_t id, const uint8_t **p);
int tok_is_special(const tok *t, int32_t id);
// Number of token ids with a piece (the padded vocabulary of the model is larger; the extra ids are never generated).
int tok_count(const tok *t);

#endif
