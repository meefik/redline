// The bookkeeping of a prefix cache's checkpoints, shared by the models that keep recurrent state: which positions are saved in which slot, which slot the next save
// takes, which one a request resumes from. What a checkpoint holds and how it is saved or restored is the model's (GDN states, convolution windows, ...): a slot is
// an index into the model's own store.
//   A request passes landmarks (run_prefill_cached's `want`: message boundaries on the 64-token grid); the prefill saves the state at each, in a slot ckpt_plan chose,
//   and a later request resumes from the largest slot inside the prefix it shares with the cached tokens.
#ifndef CKPT_H
#define CKPT_H
#include <stddef.h>

#define CKPT_MAX 16   // slots; also a bitmask in ckpt_alloc

typedef struct {
  int n;                         // slots in use (<= CKPT_MAX)
  int pos[CKPT_MAX];             // tokens each slot holds the state of; -1: empty
  unsigned stamp[CKPT_MAX], ctr; // insertion order, for eviction
} ckpt;

void ckpt_init(ckpt *c, int n);   // n slots, all empty
void ckpt_clear(ckpt *c);         // all empty
void ckpt_drop_above(ckpt *c, int p);   // forget the slots above p (their KV rows are about to be overwritten)
int ckpt_find(const ckpt *c, int lo, int hi);   // the slot holding the largest position in [lo, hi], else -1
int ckpt_newest(const ckpt *c);   // the largest position held, -1 when none
void ckpt_set(ckpt *c, int slot, int pos);   // slot now holds the state at pos, the newest insertion

// A free slot, else the one to evict: never one in the bitmask `keep`, never the lowest position (the end of the first message), never the newest insertion; among the
// rest the one whose neighbours are closest together (so the spacing along the sequence stays even), the lowest position on a tie. -1: none.
int ckpt_alloc(const ckpt *c, unsigned keep);

// Chooses the slots for the landmarks of a prefill that resumes at `resume_pos` from `resume_slot` (-1: from empty) over a prompt of T tokens: the landmarks at or below the
// resume point or at or past T are ignored; the others (ascending) must be multiples of 64 and at most `max` of them. Their slots are emptied (their old contents are about
// to be replaced; the caller calls ckpt_set when a state is saved). pos[k], slot[k] out; returns how many (fewer than asked when the slots run out: the later landmarks are dropped), or -1 with the reason in err.
int ckpt_plan(ckpt *c, int resume_slot, int resume_pos, const int *want, int nwant, int T, int max, int *pos, int *slot, char *err, size_t errn);
#endif
