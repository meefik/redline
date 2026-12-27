#include "drafter_bind.h"

#include <stdarg.h>
#include <stdio.h>

#include "model.h"

#define H MODEL_DRAFT_DIM
#define QD (MODEL_DRAFT_Q_HEADS * 128)
#define KVD (MODEL_DRAFT_KV_HEADS * 128)

// `<stem>.tq_words` int32 [N / 256][K][8 bits] and `<stem>.tq_scale` f32 [N]
static int tq(const weights *w, DrfW *t, long N, long K, char *err, size_t errn, const char *fmt, ...) __attribute__((format(printf, 7, 8)));
static int tq(const weights *w, DrfW *t, long N, long K, char *err, size_t errn, const char *fmt, ...) {
  char st[96], n[128];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(st, sizeof st, fmt, ap);
  va_end(ap);
  const red_ent *e;
  snprintf(n, sizeof n, "drafter.%s.tq_words", st);
  const int32_t *words = weights_named(w, n, &e);
  if (!words || e->dtype != RED_I32 || (long)e->shape[0] * 256 != N || (long)e->shape[1] != K || e->shape[2] != 8 * DRF_BITS) {
    snprintf(err, errn, "%s: not a %ld x %ld trellis of %d bits", n, N, K, DRF_BITS);
    return -1;
  }
  const float *scale = weights_get(w, err, errn, RED_F32, N, N, "drafter.%s.tq_scale", st);
  if (!scale) return -1;
  *t = (DrfW){words, scale, (int)N, (int)K};
  return 0;
}

// `<stem>.q8` int8 [N][K] with `<stem>.q8s` f32 [N][K / 128]
static int q8(const weights *w, const void **c, const float **s, long N, long K, char *err, size_t errn, const char *stem) {
  *c = weights_get(w, err, errn, RED_U8, N, N * K, "drafter.%s.q8", stem);
  *s = *c ? weights_get(w, err, errn, RED_F32, N, N * (K / 128), "drafter.%s.q8s", stem) : NULL;
  return *s ? 0 : -1;
}

#define BF(n0, numel, ...) ((const uint16_t *)weights_get(w, err, errn, RED_BF16, n0, numel, __VA_ARGS__))

int drafter_bind(DrfModel *d, const weights *w, unsigned ca, unsigned cb, float eps, char *err, size_t errn) {
  *d = (DrfModel){.ca = ca, .cb = cb, .eps = eps, .vocab = MODEL_DRAFT_VOCAB};
  for (int l = 0; l < DRF_LAYERS; l++) {
    DrfLayer *y = &d->l[l];
    if (tq(w, &y->qkv, QD + 2 * KVD, H, err, errn, "layers.%d.self_attn.qkv_proj", l) || tq(w, &y->o, H, QD, err, errn, "layers.%d.self_attn.o_proj", l) ||
        tq(w, &y->gu, 2 * MODEL_DRAFT_INTER, H, err, errn, "layers.%d.mlp.gate_up_proj", l) ||
        tq(w, &y->down, H, MODEL_DRAFT_INTER, err, errn, "layers.%d.mlp.down_proj", l) ||
        tq(w, &y->ca, (H / 4 + 255) / 256 * 256, H, err, errn, "layers.%d.attention_conv.kernel_projection", l) ||
        tq(w, &y->cm, (H / 4 + 255) / 256 * 256, H, err, errn, "layers.%d.mlp_conv.kernel_projection", l))
      return -1;
    y->kv = y->qkv;   // the k and v row blocks of qkv
    y->kv.words += (size_t)(QD / 256) * y->qkv.K * 8 * DRF_BITS;
    y->kv.scale += QD;
    y->kv.N = 2 * KVD;
    if (!(y->in_ln = BF(H, H, "drafter.layers.%d.input_layernorm.weight", l)) || !(y->post_ln = BF(H, H, "drafter.layers.%d.post_attention_layernorm.weight", l)) ||
        !(y->qn = BF(128, 128, "drafter.layers.%d.self_attn.q_norm.weight", l)) || !(y->kn = BF(128, 128, "drafter.layers.%d.self_attn.k_norm.weight", l)) ||
        !(y->base_a = BF(2, 4 * H, "drafter.layers.%d.attention_conv.base_kernel", l)) || !(y->base_m = BF(2, 4 * H, "drafter.layers.%d.mlp_conv.base_kernel", l)))
      return -1;
  }
  if (tq(w, &d->fc, H, MODEL_DRAFT_AUX, err, errn, "fc") || !(d->hnorm = BF(H, H, "drafter.hidden_norm.weight")) || !(d->norm = BF(H, H, "drafter.norm.weight")) ||
      q8(w, (const void **)&d->hp, &d->hp_s, 256, H, err, errn, "candidate_selector.hidden_projection") ||
      q8(w, (const void **)&d->pcb, &d->pcb_s, MODEL_DRAFT_VOCAB, 256, err, errn, "candidate_selector.predecessor_codebook") ||
      q8(w, (const void **)&d->scb, &d->scb_s, MODEL_DRAFT_VOCAB, 256, err, errn, "candidate_selector.successor_codebook"))
    return -1;
  return 0;
}
