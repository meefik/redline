// Qwen4-35B-A3B's hashed n-gram embedding (Qwen4ExpTextNGramEmbedding), host side. The table has 160 M rows of 128 bf16 (41 GB) or int8: it stays in the
// weights file, and a token reads 16 rows of it (8 heads of the 2-gram hash, 8 of the 3-gram hash) that the host gathers into the 2,048-wide row
// the layer's projections take.
#ifndef PLE_H
#define PLE_H
#include <stdint.h>

#define NGRAM_HEADS 16   // (ngram_size - 1) * heads_per_ngram = 2 * 8
#define NGRAM_DIM 128    // a table row: ple_embed_dim 2048 / 16 heads

// The rows token i of a chunk reads. hist [2 + T]: the two tokens before the chunk (the end-of-text id when the sequence starts), then the chunk's.
// mult [3], size [16], off [16] are the layer's checkpoint buffers (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets). The 2-gram hash is
// tok[i] * mult[0] ^ tok[i-1] * mult[1], the 3-gram's adds ^ tok[i-2] * mult[2], head h of the 2-gram takes (hash % size[h]) + off[h], head 8 + h of the
// 3-gram the same with its own sizes. A token that follows an end-of-text id sees none of the tokens before it: tok[i-2] is replaced by eos when
// tok[i-1] is eos (the module's _shift_right_ignore_eos, which this reduces to). rows [T][16]. Returns 0, or -1 for a negative token, a non-positive size
// or multiplier, or a product that overflows int64 (the module's int64 arithmetic).
int ngram_rows(const int32_t *hist, int T, const int64_t mult[3], const int64_t size[NGRAM_HEADS], const int64_t off[NGRAM_HEADS], int32_t eos,
               int64_t *rows);
// The table as the weights file holds it: rows of 128 bf16 (scale NULL; 41 GB), or rows of 128 int8 codes with an f32 scale a row (
// 21.1 GB), element t being the f32 product code[t] * scale rounded to nearest even bf16.
typedef struct {
  const void *data;      // bf16 or int8 [nrows][128]
  const float *scale;    // f32 [nrows]: int8 rows only
  int64_t nrows;
} ngram_table;
// out [n][128] = row rows[i] of the table, as bf16; returns -1 for a row outside [0, nrows). prefetch: first ask the kernel, asynchronously, for the rows' pages (a
// table that is not resident: a gather of many cold rows then overlaps its disk reads).
int ngram_gather(const ngram_table *t, const int64_t *rows, int n, uint16_t *out, int prefetch);

// Keeping the table in RAM. The table is read through the mapped file; a row that is not in the page cache costs a disk read (80-100 us: 1.3 ms a token with the
// default readahead off, 2.5 ms with it, 2.6 s for the 32,768 rows of a 2,048-token prefill chunk), one that is costs a fraction of a microsecond. ngram_warm_start reads the whole
// table into the page cache from a background thread (sequential, ~2 GB/s) and then marks it random-access; the engine runs meanwhile at the cold speed. A host without the RAM
// to hold the table and still run (ngram_fits) is left cold, with the random-access advice only.
#include <stddef.h>
typedef struct ngram_warm ngram_warm;
enum { NGRAM_LOADING, NGRAM_RESIDENT, NGRAM_SKIPPED };
// Whether a table of `bytes` may take the page cache of a host with `mem_total` bytes: it leaves at least 12 GiB for everything else.
int ngram_fits(size_t bytes, size_t mem_total);
// `table` is the mapped table, its rows and scales (page aligned). Returns the handle (NULL on failure).
ngram_warm *ngram_warm_start(const void *table, size_t bytes, size_t mem_total);
int ngram_warm_state(const ngram_warm *w);
void ngram_warm_stop(ngram_warm *w);   // cancels the thread and frees the handle
#endif
