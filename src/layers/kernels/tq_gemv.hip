// The launchers are op_tq_gemv and op_tq_gemm16 (layers/tq.c); one extern "C" kernel per instance: rx_<bits>_<in> (M = 1;
// in 0 x through LDS, 1 x in registers, 2 SiluAndMul) and g16_<bits>_<in> (M = 2..16; in 1 plain, 2 SiluAndMul).
// part: fp32 [max_splits * (N / 256) * 4096], cnt: uint32 [N / 256] (zero on entry, left zero).
#include "tq_gemv.h"

#define RX_K(KB, I) extern "C" __global__ __launch_bounds__(256) void rx_##KB##_##I(const TqRxIn<I> a) { tq_gemv_rx_body<KB>(a); }
// g16q: op_tq_lin's rows are the M = 1 kernel's arithmetic (SQ), bit for bit: a verify or batched row is its decode step. g16 (op_tq_gemm16) is the one the models'
// fused instances (a norm, a gate or a quantisation on the load) are held to.
template <int I>
struct TqG16Row : TqG16In<I> {
  static constexpr bool SQ = true;
};
#define G16_K(KB, I)                                                                                                                  \
  extern "C" __global__ __launch_bounds__(256) void g16_##KB##_##I(const TqG16In<I> a) { tq_gemm16_body<KB>(a); }                      \
  extern "C" __global__ __launch_bounds__(256) void g16q_##KB##_##I(const TqG16Row<I> a) { tq_gemm16_body<KB>(a); }
// rxm2: two rows with the M = 1 kernel's arithmetic (op_tq_lin's verify step); more rows are slower than g16q
#define RXM_K(KB, NT) extern "C" __global__ __launch_bounds__(256) void rxm##NT##_##KB##_1(const TqRxM a) { tq_gemv_rx_body<KB, TqRxM, NT>(a); }
// g16p: g16q's rows from an input tq_xq_pre has rotated and quantised once (op_tq_lin), the same bits
#define G16P_K(KB) extern "C" __global__ __launch_bounds__(256) void g16p_##KB##_1(const TqG16Pq a) { tq_gemm16_body<KB>(a); }
extern "C" __global__ __launch_bounds__(256) void xq_pre(const TqXqArgs a) { tq_xq_pre_body(a); }
#define ALL(KB) RX_K(KB, 0) RX_K(KB, 1) RX_K(KB, 2) G16_K(KB, 1) G16_K(KB, 2) G16P_K(KB) RXM_K(KB, 2)
ALL(3) ALL(4) ALL(5) ALL(6)   // layers/tq.h: TQ_KB0, TQ_NKB
