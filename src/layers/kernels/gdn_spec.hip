// Drafted-decode (verify step) kernels for the GDN layers: M tokens (2..16) through the conv and the recurrence from the pre-step state, with nothing
// stored but a stash, and a flush that replays the first n stashed tokens into the live state of all layers in one launch.
// The arithmetic is decode.hip's per token, including the fp16 rounding of the
// state after every token, so the outputs and the flushed state equal M sequential decode steps given the same inputs. Shared by the models with GDN layers:
// conv_spec and conv_flush take the channel count as an argument, gdn_spec the model's value-head count (gdn_row.h: GDN_HV). The batched kernels (batch_*) are the same per
// row with each sequence's rows, conv window and recurrent state its own (device tables of pointers): Qwen4's batched step.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

#include "gdn_row.h"

// Conv + SiLU of channel c for tokens t0 .. t1 - 1: x rows [t][ldx], state [dim][3] untouched, out [t][dim] (the post-conv rows, which are the stash the recurrence
// and the flush read), xin [t][dim] (the pre-conv rows, the stash the conv flush reads). Per token as conv_update.
__device__ __forceinline__ void conv_spec_chan(const uint16_t* x, long ldx, const uint16_t* w, const uint16_t* state, uint16_t* out, uint16_t* xin, int dim, int c, int t0, int t1) {
  uint16_t s0 = state[c * 3], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2];
  w += (long)c * 4;
  const float w0 = d_f32(w[0]), w1 = d_f32(w[1]), w2 = d_f32(w[2]), w3 = d_f32(w[3]);
  for (int t = t0; t < t1; ++t) {
    const uint16_t xv = x[(long)t * ldx + c];
    float acc = 0.f;
    acc += d_trunc(d_f32(s0) * w0);
    acc += d_trunc(d_f32(s1) * w1);
    acc += d_trunc(d_f32(s2) * w2);
    acc += d_trunc(d_f32(xv) * w3);
    acc = acc / (1.f + __expf(-acc));
    out[(long)t * dim + c] = d_bf16(acc);
    xin[(long)t * dim + c] = xv;
    s0 = s1; s1 = s2; s2 = xv;
  }
}
struct CSpArgs {
  const uint16_t* x; long ldx; const uint16_t* w; const uint16_t* state; uint16_t* out; uint16_t* xin; int dim, M;
};
extern "C" __global__ __launch_bounds__(256) void conv_spec(const CSpArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c < a.dim) conv_spec_chan(a.x, a.ldx, a.w, a.state, a.out, a.xin, a.dim, c, 0, a.M);
}

// The gated delta rule over `nt` tokens (conv rows [nt][4096 + HV * 128], ba rows [nt][2 * HV]) from `st` [HV][128 v][128 k] fp16, as gdn_decode per token (K = V = 128,
// HV v heads on 16 q/k heads; the arithmetic is gdn_row.h's, shared with it). Block (hv, 16-row slice of v). The caller names conv, ba, a_log, dt_bias, st, nt, o
// (rows [nt][o_ld], or NULL: no outputs) and store (the final state written back); a.conv_ld, a.ba_ld, a.o_ld are row strides in elements. The body is a macro, not a
// template, so that Qwen3.8's instance keeps the code it had (a templated body is scheduled differently).
#define GDN_SPEC_CORE(HV, RATIO) \
  float h[4][4]; \
_Pragma("unroll") \
  for (int r = 0; r < 4; ++r) { \
    const int i = slice * 16 + wave * 4 + r; \
_Pragma("unroll") \
    for (int j = 0; j < 4; ++j) h[r][j] = __half2float(st[((long)hv * 128 + i) * 128 + lane + 32 * j]); \
  } \
  for (int t = 0; t < nt; ++t) { \
    const uint16_t* cr = conv + (long)t * a.conv_ld; \
    float q[4], k[4], eg, beta; \
    gdn_qk(cr, hv / RATIO, lane, q, k); \
    gdn_gates<HV>(ba + (long)t * a.ba_ld, a_log, dt_bias, hv, &eg, &beta); \
_Pragma("unroll") \
    for (int r = 0; r < 4; ++r) { \
      const int i = slice * 16 + wave * 4 + r; \
      const float out = gdn_row(h[r], q, k, eg, beta, d_f32(cr[4096 + hv * 128 + i])); \
      if (lane == 0 && o) o[(long)t * a.o_ld + hv * 128 + i] = d_bf16(out); \
    } \
  } \
  if (store) { \
_Pragma("unroll") \
    for (int r = 0; r < 4; ++r) { \
      const int i = slice * 16 + wave * 4 + r; \
_Pragma("unroll") \
      for (int j = 0; j < 4; ++j) st[((long)hv * 128 + i) * 128 + lane + 32 * j] = __float2half_rn(h[r][j]); \
    } \
  }

// store == 0: the state is left as it was and o [nt][HV * 128] gets the outputs (the verify forward); store == 1: the final state is written back and o may be NULL (the
// flush). nt comes from *nt_dev when it is not NULL (the accept kernel's n), else from nt_fix.
struct GSpArgs {
  const uint16_t* conv; const uint16_t* ba; const uint16_t* a_log; const uint16_t* dt_bias; uint16_t* state; uint16_t* o;
  const int* nt_dev; int nt_fix, store;
  long conv_ld, ba_ld, o_ld;      // row strides in elements
  long layer_conv, layer_ba, layer_state, layer_alog;   // per-layer strides (flush: grid z = layer), in elements
  const uint16_t* const* tbl_alog; const uint16_t* const* tbl_dtb;   // when not NULL: per-layer a_log / dt_bias pointers (they are not a strided array in the weights)
};
extern "C" __global__ __launch_bounds__(128) void gdn_spec(const GSpArgs a) {
  const int hv = blockIdx.x, slice = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int nt = a.nt_dev ? *a.nt_dev : a.nt_fix;
  const long z = blockIdx.z;
  const uint16_t* conv = a.conv + z * a.layer_conv;
  const uint16_t* ba = a.ba + z * a.layer_ba;
  const uint16_t* a_log = a.tbl_alog ? a.tbl_alog[z] : a.a_log + z * a.layer_alog;
  const uint16_t* dt_bias = a.tbl_dtb ? a.tbl_dtb[z] : a.dt_bias + z * a.layer_alog;
  __half* st = reinterpret_cast<__half*>(a.state + z * a.layer_state);
  uint16_t* o = a.o;
  const bool store = a.store;
  GDN_SPEC_CORE(GDN_HV, GDN_RATIO)
}

// The conv window of one channel after n tokens: the last 3 of [old window (3), x_0 .. x_{n-1}] (x from the pre-conv stash, rows [n][dim]).
__device__ __forceinline__ void conv_keep(uint16_t* st, const uint16_t* xin, int n, int dim, int c) {
  const uint16_t old[3] = {st[0], st[1], st[2]};
  uint16_t nw[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int j = n + k;   // index into [old (3), x_0 ..]
    nw[k] = j < 3 ? old[j] : xin[(long)(j - 3) * dim + c];
  }
  st[0] = nw[0]; st[1] = nw[1]; st[2] = nw[2];
}
struct CFlArgs {
  const uint16_t* xin; uint16_t* state; const int* n_dev; int dim; long layer_x, layer_s;
};
extern "C" __global__ __launch_bounds__(256) void conv_flush(const CFlArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= a.dim) return;
  const long z = blockIdx.y;
  conv_keep(a.state + z * a.layer_s + (long)c * 3, a.xin + z * a.layer_x, *a.n_dev, a.dim, c);
}

// ---- the batched step: the rows of several sequences in one forward, row t of sequence s for cu[s] <= t < cu[s + 1], each sequence's recurrent state in its own
// session (st[s]: that session's arena). Per row the arithmetic of the verify step's conv_spec / gdn_spec and of the flush, so every row equals that sequence's own
// verify row, and the commit its own flush, bit for bit.
struct BConvArgs {
  const uint16_t* x;           // forward: the rows' conv inputs [rows][ldx]
  long ldx;
  const uint16_t* w;           // conv weight [dim][4]
  uint16_t* const* st;         // per sequence: its session's conv arena
  long st_off, layer_st;       // the layer's window (slot 1) in the arena; flush: the stride of the next layer
  uint16_t *out, *xin;         // the stash: post- and pre-conv rows [rows][dim] (flush: xin, layer_x apart)
  long layer_x;
  const int *cu, *n;           // row starts [nseq + 1]; flush: the rows each sequence keeps
  int dim;
};

// grid (dim / 256, nseq): the conv of a sequence's rows from its untouched window
extern "C" __global__ __launch_bounds__(256) void batch_conv_spec(const BConvArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y;
  if (c < a.dim) conv_spec_chan(a.x, a.ldx, a.w, a.st[s] + a.st_off, a.out, a.xin, a.dim, c, a.cu[s], a.cu[s + 1]);
}

// grid (dim / 256, GDN layers, nseq): each sequence's window after its n[s] kept rows
extern "C" __global__ __launch_bounds__(256) void batch_conv_flush(const BConvArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x, g = blockIdx.y, s = blockIdx.z;
  if (c >= a.dim) return;
  conv_keep(a.st[s] + a.st_off + (long)g * a.layer_st + (long)c * 3, a.xin + (long)g * a.layer_x + (long)a.cu[s] * a.dim, a.n[s], a.dim, c);
}

struct BGdnArgs {
  const uint16_t *conv, *ba;   // the rows' post-conv rows and gates (b | a)
  long conv_ld, ba_ld, layer_conv, layer_ba;
  const uint16_t *const *tbl_alog, *const *tbl_dtb;   // per GDN layer
  uint16_t *const *st;         // per sequence: its session's recurrent states [GDN layers][HV][128][128] fp16
  long layer_state;
  const int *cu, *n;           // row starts; n: NULL (the forward: every row, outputs to o, the state untouched) or the rows each sequence commits (into its state)
  uint16_t *o;
  long o_ld;
  int g0, nl;                  // the grid's first GDN layer and layer count (grid z = sequence * nl + layer)
};

// grid (HV v heads, 8 slices of 16 rows, nseq * nl), 128 threads: gdn_spec's body with the sequence's rows and state
extern "C" __global__ __launch_bounds__(128) void batch_gdn(const BGdnArgs a) {
  const int hv = blockIdx.x, slice = blockIdx.y, lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int s = blockIdx.z / a.nl, g = blockIdx.z % a.nl, row0 = a.cu[s], nt = a.n ? a.n[s] : a.cu[s + 1] - row0;
  const uint16_t* conv = a.conv + (long)g * a.layer_conv + (long)row0 * a.conv_ld;
  const uint16_t* ba = a.ba + (long)g * a.layer_ba + (long)row0 * a.ba_ld;
  const uint16_t *a_log = a.tbl_alog[a.g0 + g], *dt_bias = a.tbl_dtb[a.g0 + g];
  __half* st = reinterpret_cast<__half*>(a.st[s] + (long)(a.g0 + g) * a.layer_state);
  uint16_t* o = a.n ? nullptr : a.o + (long)row0 * a.o_ld;
  const bool store = a.n != nullptr;
  GDN_SPEC_CORE(GDN_HV, GDN_RATIO)
}
