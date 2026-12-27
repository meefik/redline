// The number format every Inkling kernel shares beyond layers/kernels/common.h's bf16: fp8 e4m3fn.
#pragma once
#include "common.h"

// fp8 e4m3fn (no infinities; 0x7f / 0xff are NaN and do not occur in the checkpoint): the hardware conversion (OCP format on gfx12)
__device__ __forceinline__ float f8tof(uint8_t b) { return __builtin_amdgcn_cvt_f32_fp8((unsigned)b, 0); }
