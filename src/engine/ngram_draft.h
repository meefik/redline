// The n-gram (copy) drafts of the drafted loop (engine/spec.c): when the text being written copies earlier text, the tokens that followed the copied text replace the drafter's.
#ifndef NGRAM_DRAFT_H
#define NGRAM_DRAFT_H
#include <stdint.h>
#include <string.h>

#define COPY_MIN 3    // the shortest match used
#define COPY_MAX 8    // matches are compared this far back
#define COPY_LONG 5   // a match this long may take more drafts than the drafter's block

// h[0 .. L) ends with the anchor; a candidate end e <= L - 2 holds the anchor's token, its match length n is how many tokens back h agrees (up to COPY_MAX), and the
// longest n wins, then the latest e. The tail is h[e + 1 ..], up to maxt tokens; returns its length, 0 without a match of COPY_MIN.
static inline int copy_scan(const int32_t *h, int L, int32_t *tail, int *nmatch, int maxt) {
  int bn = 0, be = -1;
  const int32_t last = h[L - 1];
  for (int e = L - 2; e >= 0 && bn < COPY_MAX; e--) {   // from the end: the first match of a length is the latest
    if (h[e] != last) continue;
    int n = 1;
    while (n < COPY_MAX && e - n >= 0 && h[e - n] == h[L - 1 - n]) n++;
    if (n > bn) { bn = n; be = e; }
  }
  *nmatch = bn;
  if (bn < COPY_MIN) return 0;
  int nt = L - 1 - be;
  if (nt > maxt) nt = maxt;
  memcpy(tail, h + be + 1, (size_t)nt * 4);
  return nt;
}

// The drafter's block drafts D (block - 1 of them), replaced by the copy's tail when its first token is D[0], the drafter agreeing (a match of 8 tokens without it
// gave 283 tok/s against 309 on a 20k-token rework of a long conversation: the drafter is right more often than a long match); a match of COPY_LONG+ tokens whose
// tail reaches past the block makes a step of maxd drafts (past the tail: D[block - 2]). Returns the draft count; d gets the drafts.
static inline int copy_merge(const int32_t *D, int block, int maxd, const int32_t *tail, int nt, int n, int32_t *d) {
  int nd = block - 1;
  memcpy(d, D, (size_t)nd * 4);
  if (nt > 0 && tail[0] == D[0]) {
    if (n >= COPY_LONG && nt >= block) {
      nd = maxd;
      for (int k = block - 1; k < nd; k++) d[k] = D[block - 2];
    }
    memcpy(d, tail, (size_t)(nt < nd ? nt : nd) * 4);
  }
  return nd;
}
#endif
