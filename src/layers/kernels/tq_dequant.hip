// The launcher (geometry, argument checks) is op_tq_dequant in layers/tq.c; kernels are extern "C" so dev.c can load them by name.
// Trellis int8 dequantisation:
// words int32 [nb, K, NW] (NW = 8k: one 256-row sequence per (row block, column)) -> int8 weights in the WMMA fragment
// order (mm_i8.hip). Row t of a sequence has the L-bit state ending at bit t*k + k of the circular bit stream (the
// tail-biting stream); the value is the computed code of the state (byte sum of (state * ca + cb) & 0x3f3f3f3f, minus 126).
//
// One block (256 threads, thread = row t) per row block and CB columns, 16 columns at a time: the 16 columns' words
// (contiguous in memory) are staged in LDS, each thread builds the 16 values of its row and writes them as one 16-byte
// store (16 columns of a row are one 16-byte fragment piece).
#include <hip/hip_runtime.h>
#include <stdint.h>

struct TDArgs {
  const int* words;         // [nb, K, NW]
  int8_t* out;
  long K;
  unsigned ca, cb;
  int nb, k, L, NW;
};

#define TD_CB 64

__device__ __forceinline__ int td_val(unsigned st, unsigned ca, unsigned cb) {
  const unsigned x = (st * ca + cb) & 0x3F3F3F3Fu;
  return (int)__builtin_amdgcn_sad_u8(x, 0, 0) - 126;
}

__device__ __forceinline__ void tq_dequant_body(const TDArgs& a) {
  extern __shared__ int sm[];
  int* s = sm;                    // [16][NW]
  const int rb = blockIdx.y, t = threadIdx.x;
  const int NW = a.NW, k = a.k, L = a.L, NB = NW * 32;
  const int p = (t * k + k - L + NB) % NB;
  const int wi = p >> 5, wi1 = (wi + 1) % NW;
  const int sh = 64 - (p & 31) - L;
  const unsigned mask = L >= 32 ? 0xFFFFFFFFu : ((1u << L) - 1u);
  const long n = (long)rb * 256 + t;
  for (long c0 = (long)blockIdx.x * TD_CB; c0 < (long)(blockIdx.x + 1) * TD_CB && c0 < a.K; c0 += 16) {
    __syncthreads();
    const int* src = a.words + ((long)rb * a.K + c0) * NW;
    for (int i = t; i < 16 * NW; i += 256) s[i] = src[i];
    __syncthreads();
    unsigned q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const unsigned long long w = ((unsigned long long)(unsigned)s[j * NW + wi] << 32) | (unsigned)s[j * NW + wi1];
      q[j] = (unsigned)td_val((unsigned)(w >> sh) & mask, a.ca, a.cb) & 0xFFu;
    }
    uint4 o;
    o.x = q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24;
    o.y = q[4] | q[5] << 8 | q[6] << 16 | q[7] << 24;
    o.z = q[8] | q[9] << 8 | q[10] << 16 | q[11] << 24;
    o.w = q[12] | q[13] << 8 | q[14] << 16 | q[15] << 24;
    const long off = ((n / 32) * (a.K / 64) + c0 / 64) * 2048 + ((n / 16) % 2) * 1024 + ((c0 / 16) % 2) * 512 +
                     ((c0 / 32) % 2) * 256 + (n % 16) * 16;   // K % 128 == 0 (checked by the launcher)
    *reinterpret_cast<uint4*>(a.out + off) = o;
  }
}

extern "C" __global__ __launch_bounds__(256) void tq_dequant(const TDArgs a) { tq_dequant_body(a); }
