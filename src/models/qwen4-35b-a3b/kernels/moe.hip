// Qwen4-35B-A3B's MoE routing and the small ops around the experts (Qwen4ExpTextTopKRouter / SparseMoeBlock).
//   route    : bf16 router logits [M][256] -> the 8 chosen experts and their weights. The module softmaxes over all 256 in f32,
//                 takes the 8 largest, divides them by their sum (f32) and rounds to bf16. It also makes the token's shared-expert activation
//                 y = silu(g) * u, each rounded to bf16 (act_fn(gate) * up; g and u may be the halves of one fused row): both read the one projection
//                 before them, and a decode step's launch of its own cost more than its 512 elements.
//   combine  : the block's output: the routed sum of a token (its 8 experts' outputs times their routing weights, each product rounded to bf16 (the module's
//                 expert_output * weight), summed in f32 and rounded once (the module's index_add_ rounds after every add)) plus the shared expert s scaled by
//                 sigmoid(gate), its per-token gate. One kernel: at decode a launch costs more than the work in it. With st it also makes the
//                 hyper-connection post that follows (hc_post: st += out * inj, each of the 4 streams, in place): a thread owns its feature in every stream.
//                 combine_rms (2 to 16 tokens) also makes the next pre's norm of the updated stream.
#include "hc.h"
#include "moe.h"

#define RT_TOK 8
extern "C" __global__ __launch_bounds__(32 * RT_TOK) void route_w(RouteArgs a) {
  const int lane = threadIdx.x & 31, m = blockIdx.x * RT_TOK + (threadIdx.x >> 5);
  if (m >= a.M) return;
  route_act(a, m, lane, 32);
  route_wave(a, m, lane);
}

extern "C" __global__ __launch_bounds__(256) void route(RouteArgs a) {
  route_act(a, blockIdx.x, threadIdx.x, 256);
  if (threadIdx.x < 32) route_wave(a, blockIdx.x, threadIdx.x);
}

template <int W> __device__ __forceinline__ void combine(const CombineArgs &a) {
  const int hv = a.H / (2 * W);
  const long i = (long)blockIdx.x * 256 + threadIdx.x;
  if (i < (long)a.M * hv) combine_at<W>(a, i / hv, (i % hv) * 2 * W);
}
extern "C" __global__ __launch_bounds__(256) void combine(CombineArgs a) { combine<4>(a); }
extern "C" __global__ __launch_bounds__(256) void combine_1(CombineArgs a) { combine<1>(a); }

// 2 to 16 tokens with the next pre's norm (a verify step): combine_1 and the hc_rms after it in one launch, a block a token. Its 256 threads
// form out for 8 features each into LDS; then wave w updates stream w & 3 over half (w >> 2) of hc_rms's words and the two halves' wave sums meet
// in LDS, so the norm is hc_inv's bits.
extern "C" __global__ __launch_bounds__(256) void combine_rms(CombineArgs a) {
  __shared__ uint4 ob[DN_H / 8];
  __shared__ float red[2][4];
  const int m = blockIdx.x, tid = threadIdx.x, lane = tid & 31, g = (tid >> 5) & 3, h = tid >> 7;
  const long o = m * 4L * DN_H + (long)g * DN_H;
  cin<4> in;
  combine_load(a, m, 8L * tid, in);
  uint4 xq[DN_K / 2], nq[DN_K / 2];
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) {
    const int f = lane * 8 + (h * DN_K / 2 + k) * 256;
    xq[k] = *(const uint4 *)(a.st + o + f);
    nq[k] = *(const uint4 *)(a.nw + (long)g * DN_H + f);
  }
  const float ij = bf2f(a.inj[m * 4 + g]);
  const uint4 ov = __builtin_bit_cast(uint4, combine_out(in));
  *(uint4 *)(a.out + (long)m * DN_H + 8 * tid) = ov;
  ob[tid] = ov;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) {
    const int f = lane * 8 + (h * DN_K / 2 + k) * 256;
    xq[k] = hc_pword(xq[k], ob[f / 8], ij);
    *(uint4 *)(a.st + o + f) = xq[k];
  }
  const float ss = wsum(hc_half(xq));
  if (!lane) red[h][g] = ss;
  __syncthreads();
  const float inv = hc_rsq(red[0][g], red[1][g], a.eps);
#pragma unroll
  for (int k = 0; k < DN_K / 2; k++) *(uint4 *)(a.n + o + lane * 8 + (h * DN_K / 2 + k) * 256) = hc_nword(xq[k], nq[k], inv);
}
