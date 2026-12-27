#include "kvpool.h"

#include <stdint.h>
#include <stdlib.h>

int kvpool_init(kvpool *p, int pages, int ns) {
  p->pages = pages;
  p->ns = ns;
  p->free = malloc((size_t)pages * sizeof(int));
  p->s = calloc((size_t)ns, sizeof *p->s);
  if (!p->free || !p->s) return -1;
  kvpool_shuffle(p, 0);
  return 0;
}

void kvpool_free(kvpool *p) {
  free(p->free);
  free(p->s);
}

void kvpool_shuffle(kvpool *p, unsigned seed) {
  p->nfree = p->pages;
  for (int i = 0; i < p->pages; i++) p->free[i] = p->pages - 1 - i;
  uint64_t x = seed;
  for (int i = p->pages - 1; seed && i > 0; i--) {   // Fisher-Yates with splitmix64
    x += 0x9E3779B97F4A7C15ull;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const int j = (int)(z % (uint64_t)(i + 1)), t = p->free[i];
    p->free[i] = p->free[j];
    p->free[j] = t;
  }
}

// pushed last page first, so the next session gets them back in the same order
void kvpool_release(kvpool *p, kvsess *s) {
  for (int k = s->ndev - 1; k >= 0; k--) {
    p->free[p->nfree++] = s->dev[k];
    s->dev[k] = 0;
  }
  s->ndev = 0;
}

int kvpool_page(kvpool *p, const kvsess *cur) {
  while (!p->nfree) {
    int v = -1;   // the idle session other than cur with the oldest pick that holds pages
    for (int i = 0; i < p->ns; i++) {
      const kvsess *x = p->s[i];
      if (x != cur && !x->held && x->ndev && (v < 0 || x->lru < p->s[v]->lru)) v = i;
    }
    if (v < 0) return -1;
    p->drop(p->m, v);
  }
  return p->free[--p->nfree];
}
