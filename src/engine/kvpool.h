// The paged KV pool shared by the models that page their KV cache: the free pages of the device pool, the sessions' page tables, and which session gives up its pages when
// the pool runs out: the least recently picked idle one, whole (to the host tier when there is one, engine/tier.c).
#ifndef KVPOOL_H
#define KVPOOL_H

typedef struct {
  int *dev;            // logical page -> device pool page (0 past ndev)
  int ndev;
  unsigned long lru;   // request counter at the last pick: the smallest idle one gives up its pages first
  int held;            // a request in progress owns it: no other request picks it, its pages are never taken
} kvsess;

typedef struct {
  int pages, *free, nfree;     // the device pool's pages; free is a stack: its last entry is the next page handed out
  kvsess **s;                  // the sessions, ns of them (the model points them at its own)
  int ns;
  void *m;                     // the model, for the callbacks
  void (*drop)(void *m, int i);                  // session i loses its contents (its pages go back through kvpool_release)
} kvpool;

int kvpool_init(kvpool *p, int pages, int ns);   // the stack full, ascending; -1 out of memory
void kvpool_free(kvpool *p);
void kvpool_shuffle(kvpool *p, unsigned seed);   // every page free, handed out ascending (seed 0) or in a pseudo-random order; the sessions must hold none
void kvpool_release(kvpool *p, kvsess *s);       // all of s's pages back to the pool
// One free device page, taken from an idle session other than cur when none is free. Returns the page, or -1 when no idle session holds one.
int kvpool_page(kvpool *p, const kvsess *cur);
#endif
