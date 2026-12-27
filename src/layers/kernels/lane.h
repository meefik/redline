// Lane xor shuffle within a wave32 without LDS: xor 1 / 2 / 4 / 8 as DPP row_xmask, 16 as v_permlanex16 (HIP's __shfl_xor is a ds_bpermute
// round trip through LDS, ~100 cycles on the dependency chain of every reduction step); other offsets fall back to __shfl_xor. The offset must fold
// to a constant (unrolled loops) to take the fast path. A lane gets the same partner's value either way, so a reduction keeps its bits.
#pragma once
#include <hip/hip_runtime.h>

__device__ __forceinline__ int lane_xor(int v, int o) {
  switch (o) {
    case 1: return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2: return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4: return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8: return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16: return (int)__builtin_amdgcn_permlanex16((unsigned)v, (unsigned)v, 0x76543210u, 0xfedcba98u, false, false);
    default: return __shfl_xor(v, o);
  }
}
__device__ __forceinline__ float lane_xor(float v, int o) {
  return __builtin_bit_cast(float, lane_xor(__builtin_bit_cast(int, v), o));
}
