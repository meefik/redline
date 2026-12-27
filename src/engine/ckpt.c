#include "ckpt.h"

#include <stdio.h>

void ckpt_init(ckpt *c, int n) {
  c->n = n;
  c->ctr = 0;
  ckpt_clear(c);
}

void ckpt_clear(ckpt *c) {
  for (int i = 0; i < CKPT_MAX; i++) {
    c->pos[i] = -1;
    c->stamp[i] = 0;
  }
}

void ckpt_drop_above(ckpt *c, int p) {
  for (int s = 0; s < c->n; s++)
    if (c->pos[s] > p) c->pos[s] = -1;
}

int ckpt_find(const ckpt *c, int lo, int hi) {
  int best = -1;
  for (int s = 0; s < c->n; s++)
    if (c->pos[s] >= lo && c->pos[s] <= hi && (best < 0 || c->pos[s] > c->pos[best])) best = s;
  return best;
}

int ckpt_newest(const ckpt *c) {
  int newest = -1;
  for (int s = 0; s < c->n; s++)
    if (c->pos[s] > newest) newest = c->pos[s];
  return newest;
}

void ckpt_set(ckpt *c, int slot, int pos) {
  c->pos[slot] = pos;
  c->stamp[slot] = ++c->ctr;
}

int ckpt_alloc(const ckpt *c, unsigned keep) {
  int pos[CKPT_MAX], idx[CKPT_MAX], n = 0;
  for (int s = 0; s < c->n; s++) {
    if (keep >> s & 1) continue;
    if (c->pos[s] < 0) return s;
  }
  for (int s = 0; s < c->n; s++) {   // used slots sorted by position (insertion sort: 16 entries)
    if (c->pos[s] < 0) continue;
    int i = n++;
    while (i && pos[i - 1] > c->pos[s]) { pos[i] = pos[i - 1]; idx[i] = idx[i - 1]; i--; }
    pos[i] = c->pos[s];
    idx[i] = s;
  }
  unsigned newest = 0;
  for (int i = 0; i < n; i++)
    if (c->stamp[idx[i]] > newest && !(keep >> idx[i] & 1)) newest = c->stamp[idx[i]];
  int best = -1, bgap = 0;
  for (int i = 1; i < n; i++) {
    if ((keep >> idx[i] & 1) || c->stamp[idx[i]] == newest) continue;
    const int gap = (i + 1 < n ? pos[i + 1] : pos[i]) - pos[i - 1];
    if (best < 0 || gap < bgap) { best = idx[i]; bgap = gap; }
  }
  return best;
}

int ckpt_plan(ckpt *c, int resume_slot, int resume_pos, const int *want, int nwant, int T, int max, int *pos, int *slot, char *err, size_t errn) {
  unsigned keep = resume_slot >= 0 ? 1u << resume_slot : 0;
  int last = resume_pos, k = 0;
  for (int i = 0; i < nwant; i++) {
    if (want[i] <= last || want[i] >= T) continue;
    if (want[i] % 64 || k == max) {
      snprintf(err, errn, "checkpoint at %d: not a multiple of 64, or more than %d requested", want[i], max);
      return -1;
    }
    const int s = ckpt_alloc(c, keep);
    if (s < 0) break;   // a checkpoint is an optimisation: with few slots (several sessions) the later landmarks go unsaved rather than the request failing
    c->pos[s] = -1;
    keep |= 1u << s;
    pos[k] = want[i];
    slot[k++] = s;
    last = want[i];
  }
  return k;
}
