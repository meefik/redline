// C test: the checkpoint table (engine/ckpt.c) on cases worked out by hand. Prints "ok" or the failing line.
#include <stdio.h>
#include <string.h>

#include "ckpt.h"

#define OK(c) do { if (!(c)) { printf("FAILED line %d: %s\n", __LINE__, #c); return 1; } } while (0)

static void fill(ckpt *c, const int *pos, int n) {   // slots 0..n-1 saved in this order
  for (int i = 0; i < n; i++) ckpt_set(c, i, pos[i]);
}

int main(void) {
  ckpt c;
  ckpt_init(&c, 4);
  OK(ckpt_alloc(&c, 0) == 0 && ckpt_alloc(&c, 1) == 1 && ckpt_alloc(&c, 3) == 2);   // the first free slot not in keep
  OK(ckpt_newest(&c) == -1 && ckpt_find(&c, 0, 1 << 30) == -1);
  const int a[] = {64, 1024, 2048, 3072};
  fill(&c, a, 4);
  OK(ckpt_newest(&c) == 3072);
  // full: never the lowest (64) nor the newest insertion (3072); of 1024 (neighbours 64 and 2048: gap 1984) and 2048 (1024 and 3072: gap 2048) the closer
  OK(ckpt_alloc(&c, 0) == 1);
  OK(ckpt_alloc(&c, 1u << 1) == 2);          // 1024 kept: 2048 is the only candidate
  OK(ckpt_alloc(&c, (1u << 1) | (1u << 2)) == -1);   // nothing left to take
  // a tie goes to the lowest position
  ckpt_clear(&c);
  const int b[] = {64, 1000, 1500, 2000};
  fill(&c, b, 4);   // 1000: neighbours 64, 1500 (1436); 1500: 1000, 2000 (1000); 2000 is newest
  OK(ckpt_alloc(&c, 0) == 2);
  ckpt_clear(&c);
  const int t[] = {64, 1024, 1536, 3072};   // 1024: 64..1536 = 1472; 1536: 1024..3072 = 2048
  fill(&c, t, 4);
  OK(ckpt_alloc(&c, 0) == 1);
  ckpt_clear(&c);
  const int tie[] = {64, 192, 320, 448};   // 192: 64..320 = 256; 320: 192..448 = 256; the lowest position wins; 448 is the newest
  fill(&c, tie, 4);
  OK(ckpt_alloc(&c, 0) == 1);
  // the newest insertion is protected whatever its position: saved last at 2048, below two others. Sorted: 64, 2048 (newest), 3072, 4096; 3072 has neighbours 2048..4096
  // (gap 2048), 4096 is last (gap 4096 - 3072 = 1024): the closer one goes, and neither is the newest nor the lowest
  ckpt_clear(&c);
  ckpt_set(&c, 0, 64);
  ckpt_set(&c, 1, 4096);
  ckpt_set(&c, 2, 3072);
  ckpt_set(&c, 3, 2048);
  OK(ckpt_alloc(&c, 0) == 1);
  // find and drop
  ckpt_clear(&c);
  const int f[] = {64, 640, 1280, 1920};
  fill(&c, f, 4);
  OK(ckpt_find(&c, 1, 1300) == 2 && ckpt_find(&c, 1, 1920) == 3 && ckpt_find(&c, 1, 63) == -1 && ckpt_find(&c, 700, 1279) == -1 && ckpt_find(&c, 641, 1280) == 2);
  ckpt_drop_above(&c, 1280);
  OK(c.pos[3] == -1 && c.pos[2] == 1280 && ckpt_newest(&c) == 1280);
  // plan: landmarks at or below the resume point and at or past T are ignored; the rest get distinct slots, the resume slot is not taken, planned slots are emptied
  ckpt_init(&c, 6);   // two free slots
  fill(&c, f, 4);
  int pos[8], slot[8];
  char err[256];
  const int w[] = {64, 640, 1920, 2560, 3000, 9999};
  int k = ckpt_plan(&c, 1, 640, w, 6, 3000, 8, pos, slot, err, sizeof err);   // resume at 640 (slot 1): 64 and 640 skipped; 1920, 2560 planned; 3000 and 9999 are not below T... 3000 == T: skipped
  OK(k == 2 && pos[0] == 1920 && pos[1] == 2560);
  OK((slot[0] == 4 || slot[0] == 5) && (slot[1] == 4 || slot[1] == 5) && slot[0] != slot[1] && c.pos[1] == 640 && c.pos[0] == 64);   // the two free slots, nothing evicted
  ckpt_init(&c, 4);
  const int bad[] = {100};
  OK(ckpt_plan(&c, -1, 0, bad, 1, 4096, 8, pos, slot, err, sizeof err) == -1 && strstr(err, "not a multiple of 64"));
  const int many[] = {64, 128, 192};
  OK(ckpt_plan(&c, -1, 0, many, 3, 4096, 2, pos, slot, err, sizeof err) == -1 && strstr(err, "more than 2"));
  ckpt_init(&c, 4);
  fill(&c, f, 4);
  const int none[] = {256};   // all four slots kept (resume slot 0 and ... only one keep): lowest 64 and newest 1920 are protected, 640 / 1280 are takeable
  OK(ckpt_plan(&c, -1, 0, none, 1, 4096, 8, pos, slot, err, sizeof err) == 1 && (slot[0] == 1 || slot[0] == 2));
  ckpt_init(&c, 2);
  ckpt_set(&c, 0, 64);
  ckpt_set(&c, 1, 128);   // two slots: the lowest and the newest are protected, so no landmark has a slot: none is planned, and the request is not an error
  OK(ckpt_plan(&c, -1, 0, many, 3, 4096, 8, pos, slot, err, sizeof err) == 0);
  ckpt_init(&c, 4);   // the state a live server reached: resumed at 768 (slot 1), landmarks 832 and 896, one free slot: 832 is planned, 896 is dropped
  ckpt_set(&c, 0, 512);
  ckpt_set(&c, 1, 768);
  ckpt_set(&c, 3, 704);
  const int two[] = {832, 896};
  OK(ckpt_plan(&c, 1, 768, two, 2, 901, 8, pos, slot, err, sizeof err) == 1 && pos[0] == 832 && slot[0] == 2);
  printf("ok\n");
  return 0;
}
