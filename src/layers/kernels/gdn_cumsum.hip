#include <hip/hip_runtime.h>
#include <stdint.h>

// In-place inclusive cumsum of g [T, H] fp32 within 64-token chunks, per head: FLA's chunk_local_cumsum as Triton compiles it for this
// shape (probed against it): a 32-lane Kogge-Stone scan of each half, then the first half's last element is added to
// the second half. One wave per (chunk, head).
extern "C" __global__ __launch_bounds__(32) void gdn_cumsum(float* g, int T, int H) {
  const int lane = threadIdx.x, h = blockIdx.y;
  const long t0 = (long)blockIdx.x * 64;
  float v0 = (t0 + lane < T) ? g[(t0 + lane) * H + h] : 0.f;
  float v1 = (t0 + 32 + lane < T) ? g[(t0 + 32 + lane) * H + h] : 0.f;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float a = __shfl_up(v0, d), b = __shfl_up(v1, d);
    if (lane >= d) { v0 += a; v1 += b; }
  }
  const float carry = __shfl(v0, 31);
  v1 += carry;
  if (t0 + lane < T) g[(t0 + lane) * H + h] = v0;
  if (t0 + 32 + lane < T) g[(t0 + 32 + lane) * H + h] = v1;
}
