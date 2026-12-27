#include "attn.h"

#include <stdio.h>

#include "dev.h"

int op_qk_rope_cache(const QKArgs *a, int T) {
  const int hd = a->head_dim;
  if (!(hd == 64 || hd == 128 || hd == 256) || T < 0) return -1;
  if (T == 0) return 0;
  DEV_KERNEL(f, "qk_cache", "qk_rope_cache", -3);
  return dev_launch(f, (unsigned)T, (unsigned)(a->nq + a->nkv), 1, (unsigned)hd / 2, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_attn_prefill(const APArgs *a, int hq, int nseq, int nw, int kt, int d) {
  const int ws = a->sink != NULL;   // sliding window and sink (a->window 0: no window): head size 128 only
  if (d != 256 && d != 128) return -2;
  if (nw != 8 || (kt != 1 && kt != 2)) return -1;   // the instances that exist: 32-key stages, or 16 for odd 16-key page tiles
  if ((ws && (d != 128 || !a->rel || a->nrel < 1)) || (!ws && (a->window || a->ssk || a->rel))) return -1;
  if (a->full && (ws || d != 128 || kt != 2)) return -1;
  static dev_fn *f[2][2][2], *full;
  dev_fn **p = a->full ? &full : &f[ws][d == 256][kt - 1];
  if (!*p) {
    char name[28];
    snprintf(name, sizeof name, "ap_%d_8_%d%s", d, kt, ws ? "_ws" : a->full ? "_full" : "");
    if (!(*p = dev_kernel("attn_prefill", name))) return -3;
  }
  return dev_launch(*p, (unsigned)hq, (unsigned)a->ntm, (unsigned)nseq, 32 * 8, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

#define AV_MAXSEG 32   // layers/kernels/attn_verify.hip
// a->nseg is shared by the sequences, up to AV_MAXSEG workgroups each; how they share a sequence's fixed segments changes no bit of the result
// The attention writes the segments' partials; the merge, a launch of its own, makes the output of them (one wave an item: a row and 8 of its columns)
static int merge_blocks(int rows, int d) { return (rows * (d / 8) + 7) / 8; }
static int seg_ok(const AVArgs *a) { return a->seg >= 16 && (a->seg & (a->seg - 1)) == 0 && a->maxseg >= 1; }

int op_attn_verify(const AVArgs *a, int hk, int nseq, int nw, int d) {
  const int ws = a->sink != NULL;   // sliding window and sink (a->window 0: no window): head size 128 only
  if (nw < 1 || nw > 8 || nseq < 1 || a->nseg < 1 || a->nseg > AV_MAXSEG * nseq || !seg_ok(a)) return -1;
  if (d != 256 && d != 128) return -2;
  if ((ws && (d != 128 || !a->rel || a->nrel < 1)) || (!ws && (a->window || a->ssk || a->rel))) return -1;
  static dev_fn *f[3], *m[3];
  const int i = ws ? 2 : d == 256;
  if (!f[i] && !(f[i] = dev_kernel("attn_verify", ws ? "av_128_ws" : d == 256 ? "av_256" : "av_128"))) return -3;
  if (!m[i] && !(m[i] = dev_kernel("attn_verify", ws ? "avm_128_ws" : d == 256 ? "avm_256" : "avm_128"))) return -3;
  if (dev_launch(f[i], (unsigned)hk, (unsigned)(a->nseg < AV_MAXSEG ? a->nseg : AV_MAXSEG), (unsigned)nseq, 32 * (unsigned)(nw + 1), 1, 1, 0, a, sizeof *a)) return -3;
  return dev_launch(m[i], (unsigned)hk, (unsigned)merge_blocks(16 * nw, d), (unsigned)nseq, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_attn_verify_sel(const AVSelArgs *a, int hk, int nseq) {
  if (nseq < 1 || a->base.nseg < 1 || a->base.nseg > AV_MAXSEG * nseq || a->base.gqa != 8 || a->base.maxr < 16 || !seg_ok(&a->base) || a->base.maxseg < AV_NSEG(4 * 512 + 3, a->base.seg) || a->base.sbt < 0 || !a->sel || a->ksel < 1 || a->ksel > 512 || !a->pos) return -1;
  DEV_KERNEL(f, "attn_verify", "av_sel_256", -3);
  DEV_KERNEL(m, "attn_verify", "avm_sel_256", -3);
  if (dev_launch(f, (unsigned)hk, (unsigned)(a->base.nseg < AV_MAXSEG ? a->base.nseg : AV_MAXSEG), (unsigned)nseq, 64, 1, 1, 0, a, sizeof *a)) return -3;
  if (a->base.seg >= 4 * a->ksel + 3) return 0;   // every query's keys are one segment: written directly, nothing to merge
  return dev_launch(m, (unsigned)hk, (unsigned)merge_blocks(16, 256), (unsigned)nseq, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_kv_store(const KVStoreArgs *a) {
  if (a->M < 0 || a->d < 1 || a->page < 1 || (a->k && (a->hk < 1 || !a->v || !a->kv || !a->bt || !a->ks || !a->vs)) || (a->q && (a->hq < 1 || !a->q8 || !a->qs)) || (!a->q && !a->k)) return -1;
  if (a->M == 0) return 0;
  DEV_KERNEL(f, "kv_store", "kv_store", -3);
  return dev_launch(f, (unsigned)a->M, 1, 1, 256, 1, 1, 0, a, sizeof *a) ? -3 : 0;
}

int op_rope_table(uint16_t *cs, long P, int dim, float base) {
  if (P < 0 || dim < 2 || dim % 2 || !(base > 1.0f)) return -1;
  DEV_KERNEL(f, "rope_table", "rope_table", -3);
  struct { uint16_t *cs; long P; int dim; float base; } a = {cs, P, dim, base};
  return dev_launch(f, (unsigned)((P * (dim / 2) + 255) / 256), 1, 1, 256, 1, 1, 0, &a, sizeof a) ? -3 : 0;
}
