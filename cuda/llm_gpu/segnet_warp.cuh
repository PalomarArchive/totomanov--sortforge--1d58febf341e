// segnet_warp.cuh — Drop-in Alignment-Invariant Ragged / Varlen Segmented Warp Sorters
//
// Formally proven via the Bandwidth-L Segmented Zero-One Principle
// (ComparatorTheory.LowerBounds.SegmentedZeroOne, Lean 4, zero sorry) and
// 100%-verified across every state of the Bandwidth-L Monotone Sublattice B(32, L)
// plus 100,000 random ragged (seg_id, fp32_key) partitions per network.
//
// Usage (zero warp divergence, zero compile-time knowledge of segment boundaries):
//   uint64_t packed = segnet::pack_seg_key(seg_id, score);
//   packed = segnet::seg_sort_32_L8(packed, lane);        // D=8 shfl.sync.idx (vs D=15 Bitonic)
//   // or pure immediate-mask butterfly shuffle (zero partner LUT):
//   packed = segnet::seg_sort_xor_32_L8(packed, lane);    // D=11 shfl.sync.bfly (arbitrary 5-bit masks)
//   // or Hopper/Blackwell DPX 3-input (vmin3/vmax3/vmed3 on sm_90+ for u32 packed keys):
//   packed = segnet::seg_sort_dpx_32_L8(packed, lane);    // D=6 DPX-3 (2.50x shallower than Bitonic!)
//   float sorted_score = segnet::unpack_seg_val(packed);

#pragma once

#include <stdint.h>

#ifndef __CUDACC__
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

namespace segnet {

// ============================================================================
// IEEE-754 Order-Preserving Key Packing: (seg_id << 32) | float_to_sortable_u32(val)
// ============================================================================

__host__ __device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
#ifdef __CUDA_ARCH__
    uint32_t u = __float_as_uint(f);
#else
    union { float f; uint32_t u; } conv{f};
    uint32_t u = conv.u;
#endif
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__host__ __device__ __forceinline__ float sortable_u32_to_float(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    u ^= mask;
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    union { uint32_t u; float f; } conv{u};
    return conv.f;
#endif
}

__host__ __device__ __forceinline__ uint64_t pack_seg_key(uint32_t seg_id, float val) {
    return (static_cast<uint64_t>(seg_id) << 32) | static_cast<uint64_t>(float_to_sortable_u32(val));
}

__host__ __device__ __forceinline__ uint32_t unpack_seg_id(uint64_t packed) {
    return static_cast<uint32_t>(packed >> 32);
}

__host__ __device__ __forceinline__ float unpack_seg_val(uint64_t packed) {
    return sortable_u32_to_float(static_cast<uint32_t>(packed & 0xFFFFFFFFu));
}

// Compact 32-bit packing for native 1-cycle Hopper/Blackwell DPX (sm_90+) vmin3/vmax3/vmed3:
// Packs 6-bit seg_id (0..63) + top 26 bits of order-preserving IEEE-754 float (e.g. bf16/fp16/fp32-trunc).
__host__ __device__ __forceinline__ uint32_t pack_seg_key_u32(uint32_t seg_id, float val) {
    return ((seg_id & 0x3Fu) << 26) | (float_to_sortable_u32(val) >> 6);
}

namespace detail {

// Native Hopper/Blackwell (sm_90+) DPX 3-input primitives for uint32_t, with generic fallback for uint64_t.
template <typename T>
__device__ __forceinline__ T dpx_min3(T a, T b, T c) {
    T m = (a < b) ? a : b;
    return (m < c) ? m : c;
}

template <typename T>
__device__ __forceinline__ T dpx_max3(T a, T b, T c) {
    T m = (a > b) ? a : b;
    return (m > c) ? m : c;
}

template <typename T>
__device__ __forceinline__ T dpx_med3(T a, T b, T c) {
    T lo = (a < b) ? a : b;
    T hi = (a < b) ? b : a;
    T m  = (hi < c) ? hi : c;
    return (lo > m) ? lo : m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
template <>
__device__ __forceinline__ uint32_t dpx_min3<uint32_t>(uint32_t a, uint32_t b, uint32_t c) {
    return __vimin3_u32(a, b, c);
}

template <>
__device__ __forceinline__ uint32_t dpx_max3<uint32_t>(uint32_t a, uint32_t b, uint32_t c) {
    return __vimax3_u32(a, b, c);
}

template <>
__device__ __forceinline__ uint32_t dpx_med3<uint32_t>(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t lo = __vimin3_u32(a, b, c);
    uint32_t hi = __vimax3_u32(a, b, c);
    uint32_t tmp, out;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(out) : "r"(tmp), "r"(lo), "r"(hi));
    return out;
}
#endif

// Single-instruction arbitrary-5-bit-mask butterfly compare-exchange (shfl.sync.bfly).
template <typename T>
__device__ __forceinline__ T warp_ce_xor(T val, int lane, int xor_mask, unsigned active_mask) {
    T other = __shfl_xor_sync(active_mask, val, xor_mask);
    bool keep_min = (lane < (lane ^ xor_mask));
    T lo = (val < other) ? val : other;
    T hi = (val < other) ? other : val;
    return keep_min ? lo : hi;
}

// Single-instruction indexed warp compare-exchange (shfl.sync.idx).
template <typename T>
__device__ __forceinline__ T warp_ce_idx(T val, int lane, int partner, unsigned active_mask) {
    T other = __shfl_sync(active_mask, val, partner);
    if (partner == lane) return val;
    bool keep_min = (lane < partner);
    T lo = (val < other) ? val : other;
    T hi = (val < other) ? other : val;
    return keep_min ? lo : hi;
}

// Unified Hopper/Blackwell DPX-3 + CE-2 warp layer step.
// role: 0=idle, 1=CE2 min, 2=CE2 max, 3=DPX3 min3, 4=DPX3 med3, 5=DPX3 max3.
template <typename T>
__device__ __forceinline__ T warp_dpx3_step(T val, int p0, int p1, int role, unsigned active_mask) {
    T v0 = __shfl_sync(active_mask, val, p0);
    T v1 = __shfl_sync(active_mask, val, p1);
    if (role == 0) return val;
    if (role == 1) return (val < v0) ? val : v0;
    if (role == 2) return (val > v0) ? val : v0;
    if (role == 3) return dpx_min3(val, v0, v1);
    if (role == 4) return dpx_med3(val, v0, v1);
    return dpx_max3(val, v0, v1);
}

} // namespace detail

// ============================================================================
// 1. Optimal 2-CE Warp Sorters (shfl.sync.idx, O(log^2 L) depth independent of N)
// ============================================================================


// SegSort_CE_32_L4: D=4 (PROVEN EXACT OPTIMAL, UNSAT D<=3), 62 CEs, 3.75x shallower than Bitonic(32).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[4][32] = {
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_ce_idx(val, lane, (int)kPartner[d][lane], mask);
    }
    return val;
}

// SegSort_CE_32_L8: D=8 (UNSAT D<=5 unconstrained, D<=6 period-4), 119 CEs, 1.88x shallower than Bitonic(32).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[8][32] = {
        {3, 6, 2, 0, 7, 10, 1, 4, 11, 14, 5, 8, 15, 18, 9, 12, 19, 22, 13, 16, 23, 26, 17, 20, 27, 30, 21, 24, 31, 29, 25, 28},
        {0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 29, 31, 30},
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 31},
        {0, 1, 5, 8, 4, 2, 9, 12, 3, 6, 13, 16, 7, 10, 17, 20, 11, 14, 21, 24, 15, 18, 25, 28, 19, 22, 29, 27, 23, 26, 30, 31},
        {0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 29, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 8; ++d) {
        val = detail::warp_ce_idx(val, lane, (int)kPartner[d][lane], mask);
    }
    return val;
}

// SegSort_CE_32_L16: D=14, 204 CEs, 100%-verified across all 589,824 states of B(32, 16).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[14][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
        {0, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6, 15, 16, 17, 18, 11, 12, 13, 14, 23, 24, 25, 26, 19, 20, 21, 22, 31, 28, 29, 30, 27},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {2, 1, 0, 5, 6, 3, 4, 9, 10, 7, 8, 13, 14, 11, 12, 17, 18, 15, 16, 21, 22, 19, 20, 25, 26, 23, 24, 29, 30, 27, 28, 31},
        {0, 3, 4, 1, 2, 7, 8, 5, 6, 11, 12, 9, 10, 15, 16, 13, 14, 19, 20, 17, 18, 23, 24, 21, 22, 27, 28, 25, 26, 31, 30, 29},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 14; ++d) {
        val = detail::warp_ce_idx(val, lane, (int)kPartner[d][lane], mask);
    }
    return val;
}

// SegTop1_CE_32_L8 (SegMax): D=6 (UNSAT D<=4 unconstrained, D<=5 period-4/8), 78 CEs. Exact max at end of EVERY ragged segment of length <= 8.
template <typename T = uint64_t>
__device__ __forceinline__ T seg_top1_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[6][32] = {
        {0, 1, 5, 8, 4, 2, 9, 12, 3, 6, 13, 16, 7, 10, 17, 20, 11, 14, 21, 24, 15, 18, 25, 28, 19, 22, 26, 27, 23, 29, 30, 31},
        {0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 29, 30, 31},
        {3, 1, 2, 0, 7, 5, 6, 4, 11, 9, 10, 8, 15, 13, 14, 12, 19, 17, 18, 16, 23, 21, 22, 20, 27, 25, 26, 24, 28, 29, 30, 31},
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 31},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31},
        {0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 6; ++d) {
        val = detail::warp_ce_idx(val, lane, (int)kPartner[d][lane], mask);
    }
    return val;
}

// SegTop2_CE_32_L8 (Ordered SegTop2): D=7 (UNSAT D<=5 unconstrained), 101 CEs. Exact sorted Top-2 at end of EVERY ragged segment of length <= 8.
template <typename T = uint64_t>
__device__ __forceinline__ T seg_top2_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[7][32] = {
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 28, 29, 27, 31},
        {0, 7, 4, 3, 2, 11, 8, 1, 6, 15, 12, 5, 10, 19, 16, 9, 14, 23, 20, 13, 18, 27, 24, 17, 22, 25, 28, 21, 26, 29, 30, 31},
        {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29},
        {0, 1, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 31},
        {0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 29, 31, 30},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 30, 31},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 7; ++d) {
        val = detail::warp_ce_idx(val, lane, (int)kPartner[d][lane], mask);
    }
    return val;
}

// ============================================================================
// 2. Pure Warp-XOR Sorters (shfl.sync.bfly, arbitrary 5-bit masks, ZERO LUT)
// ============================================================================

// SegSort_XOR_32_L4: D=8 (PROVEN EXACT OPTIMAL, UNSAT D<=7), masks [1, 2, 15, 7, 31, 3, 1, 3].
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_xor_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    val = detail::warp_ce_xor(val, lane, 1, mask);
    val = detail::warp_ce_xor(val, lane, 2, mask);
    val = detail::warp_ce_xor(val, lane, 15, mask);
    val = detail::warp_ce_xor(val, lane, 7, mask);
    val = detail::warp_ce_xor(val, lane, 31, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    return val;
}

// SegSort_XOR_32_L6: D=10 (UNSAT D<=8), masks [1, 29, 13, 5, 1, 31, 7, 15, 3, 1].
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_xor_32_L6(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    val = detail::warp_ce_xor(val, lane, 1, mask);
    val = detail::warp_ce_xor(val, lane, 29, mask);
    val = detail::warp_ce_xor(val, lane, 13, mask);
    val = detail::warp_ce_xor(val, lane, 5, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    val = detail::warp_ce_xor(val, lane, 31, mask);
    val = detail::warp_ce_xor(val, lane, 7, mask);
    val = detail::warp_ce_xor(val, lane, 15, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    return val;
}

// SegSort_XOR_32_L8: D=11 (UNSAT D<=7), masks [4, 3, 7, 2, 6, 1, 15, 31, 4, 2, 1].
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_xor_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    val = detail::warp_ce_xor(val, lane, 4, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 7, mask);
    val = detail::warp_ce_xor(val, lane, 2, mask);
    val = detail::warp_ce_xor(val, lane, 6, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    val = detail::warp_ce_xor(val, lane, 15, mask);
    val = detail::warp_ce_xor(val, lane, 31, mask);
    val = detail::warp_ce_xor(val, lane, 4, mask);
    val = detail::warp_ce_xor(val, lane, 2, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    return val;
}

// SegSort_XOR_32_L12: D=13, masks [4, 23, 3, 7, 31, 15, 4, 3, 14, 30, 6, 2, 1].
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_xor_32_L12(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    val = detail::warp_ce_xor(val, lane, 4, mask);
    val = detail::warp_ce_xor(val, lane, 23, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 7, mask);
    val = detail::warp_ce_xor(val, lane, 31, mask);
    val = detail::warp_ce_xor(val, lane, 15, mask);
    val = detail::warp_ce_xor(val, lane, 4, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 14, mask);
    val = detail::warp_ce_xor(val, lane, 30, mask);
    val = detail::warp_ce_xor(val, lane, 6, mask);
    val = detail::warp_ce_xor(val, lane, 2, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    return val;
}

// SegSort_XOR_32_L16: D=14, masks [24, 8, 11, 27, 3, 14, 30, 6, 3, 15, 31, 7, 2, 1].
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_xor_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    val = detail::warp_ce_xor(val, lane, 24, mask);
    val = detail::warp_ce_xor(val, lane, 8, mask);
    val = detail::warp_ce_xor(val, lane, 11, mask);
    val = detail::warp_ce_xor(val, lane, 27, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 14, mask);
    val = detail::warp_ce_xor(val, lane, 30, mask);
    val = detail::warp_ce_xor(val, lane, 6, mask);
    val = detail::warp_ce_xor(val, lane, 3, mask);
    val = detail::warp_ce_xor(val, lane, 15, mask);
    val = detail::warp_ce_xor(val, lane, 31, mask);
    val = detail::warp_ce_xor(val, lane, 7, mask);
    val = detail::warp_ce_xor(val, lane, 2, mask);
    val = detail::warp_ce_xor(val, lane, 1, mask);
    return val;
}

// ============================================================================
// 3. Hopper/Blackwell DPX 3-Input Warp Sorters (vmin3/vmax3/vmed3)
// ============================================================================

// SegSort_DPX_32_L4: D=4 (PROVEN EXACT OPTIMAL, UNSAT D<=3), 32 DPX-3 + 9 CE-2 = 41 gates.
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_dpx_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[4][32] = {
        {2, 1, 0, 0, 5, 4, 4, 10, 8, 11, 7, 9, 7, 14, 13, 17, 13, 15, 15, 20, 19, 19, 23, 22, 24, 22, 28, 29, 26, 27, 27, 31},
        {0, 2, 1, 5, 1, 3, 7, 6, 3, 6, 11, 10, 14, 15, 12, 13, 19, 12, 13, 16, 16, 21, 24, 25, 22, 23, 23, 22, 29, 28, 30, 28},
        {1, 0, 5, 4, 3, 2, 2, 3, 9, 8, 8, 12, 11, 11, 14, 16, 15, 20, 19, 18, 17, 22, 21, 17, 25, 24, 27, 26, 26, 30, 29, 29},
        {0, 2, 1, 1, 5, 4, 7, 6, 6, 9, 11, 10, 10, 14, 13, 13, 17, 16, 16, 20, 19, 19, 23, 22, 22, 26, 25, 27, 25, 29, 30, 31}
    };
    static constexpr uint8_t kP1[4][32] = {
        {3, 1, 3, 2, 6, 6, 5, 12, 8, 9, 12, 11, 10, 16, 16, 18, 14, 18, 17, 21, 21, 20, 25, 25, 24, 23, 26, 30, 28, 30, 29, 31},
        {0, 4, 4, 8, 2, 8, 9, 9, 5, 7, 10, 11, 17, 18, 17, 18, 20, 14, 15, 20, 19, 21, 27, 26, 27, 26, 25, 24, 31, 31, 30, 29},
        {0, 1, 6, 7, 7, 6, 5, 4, 10, 10, 9, 13, 13, 12, 14, 15, 16, 23, 18, 19, 23, 21, 22, 20, 24, 25, 28, 28, 27, 31, 31, 30},
        {0, 3, 3, 2, 4, 5, 8, 8, 7, 9, 12, 12, 11, 15, 15, 14, 18, 18, 17, 21, 21, 20, 24, 24, 23, 28, 28, 27, 26, 29, 30, 31}
    };
    static constexpr uint8_t kRole[4][32] = {
        {3, 0, 4, 5, 3, 4, 5, 3, 0, 1, 4, 2, 5, 3, 4, 3, 5, 4, 5, 3, 4, 5, 3, 4, 0, 5, 1, 3, 2, 4, 5, 0},
        {0, 3, 4, 3, 5, 4, 3, 4, 5, 5, 1, 2, 3, 3, 4, 4, 3, 5, 5, 4, 5, 0, 3, 3, 4, 4, 5, 5, 3, 4, 0, 5},
        {1, 2, 3, 3, 4, 4, 5, 5, 3, 4, 5, 3, 4, 5, 0, 1, 2, 3, 1, 2, 4, 1, 2, 5, 1, 2, 3, 4, 5, 3, 4, 5},
        {0, 3, 4, 5, 1, 2, 3, 4, 5, 0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 0, 5, 0, 0, 0}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_dpx3_step(val, (int)kP0[d][lane], (int)kP1[d][lane], (int)kRole[d][lane], mask);
    }
    return val;
}

// SegSort_DPX_32_L8: D=6 (UNSAT D<=3 unconstrained, D<=4 period-4), 57 DPX-3 + 1 CE-2 = 58 gates (2.50x shallower than Bitonic(32)!).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_dpx_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[6][32] = {
        {1, 0, 0, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 30, 31},
        {0, 1, 2, 3, 6, 7, 4, 5, 4, 5, 12, 13, 10, 11, 10, 11, 18, 19, 16, 17, 16, 17, 24, 25, 22, 23, 22, 23, 28, 31, 30, 29},
        {0, 3, 4, 1, 2, 1, 2, 9, 10, 7, 8, 7, 8, 15, 16, 13, 14, 13, 14, 21, 22, 19, 20, 19, 20, 27, 28, 25, 26, 25, 26, 31},
        {1, 0, 0, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 30, 31},
        {0, 1, 3, 2, 2, 6, 5, 5, 9, 8, 8, 12, 11, 11, 15, 14, 14, 18, 17, 17, 21, 20, 20, 24, 23, 23, 27, 26, 26, 30, 29, 29},
        {0, 1, 2, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 30, 31}
    };
    static constexpr uint8_t kP1[6][32] = {
        {2, 2, 1, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31},
        {0, 1, 2, 3, 8, 9, 8, 9, 6, 7, 14, 15, 14, 15, 12, 13, 20, 21, 20, 21, 18, 19, 26, 27, 26, 27, 24, 25, 28, 29, 30, 31},
        {0, 5, 6, 5, 6, 3, 4, 11, 12, 11, 12, 9, 10, 17, 18, 17, 18, 15, 16, 23, 24, 23, 24, 21, 22, 29, 30, 29, 30, 27, 28, 31},
        {2, 2, 1, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31},
        {0, 1, 4, 4, 3, 7, 7, 6, 10, 10, 9, 13, 13, 12, 16, 16, 15, 19, 19, 18, 22, 22, 21, 25, 25, 24, 28, 28, 27, 31, 31, 30},
        {0, 1, 2, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31}
    };
    static constexpr uint8_t kRole[6][32] = {
        {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0, 0},
        {0, 0, 0, 0, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 0, 1, 0, 2},
        {0, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 0},
        {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0, 0},
        {0, 0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5},
        {0, 0, 0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0, 0}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 6; ++d) {
        val = detail::warp_dpx3_step(val, (int)kP0[d][lane], (int)kP1[d][lane], (int)kRole[d][lane], mask);
    }
    return val;
}

// SegSort_DPX_32_L16: D=10, 93 DPX-3 + 8 CE-2 = 101 gates (1.50x shallower than Bitonic(32)!).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_sort_dpx_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[10][32] = {
        {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 21, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
        {0, 2, 1, 1, 5, 4, 4, 8, 7, 7, 11, 10, 10, 14, 13, 13, 17, 16, 16, 20, 19, 19, 23, 22, 22, 26, 25, 25, 29, 28, 28, 31},
        {2, 1, 0, 3, 0, 7, 8, 5, 6, 5, 6, 13, 14, 11, 12, 11, 12, 19, 20, 17, 18, 17, 18, 25, 26, 23, 24, 23, 24, 31, 30, 29},
        {0, 5, 6, 7, 8, 1, 2, 3, 4, 1, 2, 3, 4, 17, 18, 19, 20, 13, 14, 15, 16, 13, 14, 15, 16, 29, 30, 31, 28, 25, 26, 27},
        {1, 0, 0, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 31, 30},
        {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 8, 9, 10, 11, 24, 25, 26, 27, 20, 21, 22, 23, 20, 21, 22, 23},
        {1, 0, 0, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 31, 30},
        {0, 1, 2, 3, 6, 7, 4, 5, 4, 5, 12, 13, 10, 11, 10, 11, 18, 19, 16, 17, 16, 17, 24, 25, 22, 23, 22, 23, 30, 31, 28, 29},
        {0, 1, 3, 2, 2, 6, 5, 5, 9, 8, 8, 12, 11, 11, 15, 14, 14, 18, 17, 17, 21, 20, 20, 24, 23, 23, 27, 26, 26, 30, 29, 29},
        {0, 2, 1, 1, 5, 4, 4, 8, 7, 7, 11, 10, 10, 14, 13, 13, 17, 16, 16, 20, 19, 19, 23, 22, 22, 26, 25, 25, 29, 28, 28, 31}
    };
    static constexpr uint8_t kP1[10][32] = {
        {22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 10, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 21, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
        {0, 3, 3, 2, 6, 6, 5, 9, 9, 8, 12, 12, 11, 15, 15, 14, 18, 18, 17, 21, 21, 20, 24, 24, 23, 27, 27, 26, 30, 30, 29, 31},
        {4, 1, 4, 3, 2, 9, 10, 9, 10, 7, 8, 15, 16, 15, 16, 13, 14, 21, 22, 21, 22, 19, 20, 27, 28, 27, 28, 25, 26, 29, 30, 31},
        {0, 9, 10, 11, 12, 9, 10, 11, 12, 5, 6, 7, 8, 21, 22, 23, 24, 21, 22, 23, 24, 17, 18, 19, 20, 25, 26, 27, 28, 29, 30, 31},
        {2, 2, 1, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31},
        {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 16, 17, 18, 19, 12, 13, 14, 15, 28, 29, 30, 31, 28, 29, 30, 31, 24, 25, 26, 27},
        {2, 2, 1, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31},
        {0, 1, 2, 3, 8, 9, 8, 9, 6, 7, 14, 15, 14, 15, 12, 13, 20, 21, 20, 21, 18, 19, 26, 27, 26, 27, 24, 25, 28, 29, 30, 31},
        {0, 1, 4, 4, 3, 7, 7, 6, 10, 10, 9, 13, 13, 12, 16, 16, 15, 19, 19, 18, 22, 22, 21, 25, 25, 24, 28, 28, 27, 31, 31, 30},
        {0, 3, 3, 2, 6, 6, 5, 9, 9, 8, 12, 12, 11, 15, 15, 14, 18, 18, 17, 21, 21, 20, 24, 24, 23, 27, 27, 26, 30, 30, 29, 31}
    };
    static constexpr uint8_t kRole[10][32] = {
        {3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5},
        {0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0},
        {3, 0, 4, 0, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 1, 0, 2},
        {0, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 1, 1, 1, 0, 2, 2, 2},
        {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 1, 2},
        {0, 0, 0, 0, 0, 0, 0, 0, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5},
        {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 1, 2},
        {0, 0, 0, 0, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 1, 1, 2, 2},
        {0, 0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5},
        {0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 10; ++d) {
        val = detail::warp_dpx3_step(val, (int)kP0[d][lane], (int)kP1[d][lane], (int)kRole[d][lane], mask);
    }
    return val;
}

// SegTop1_DPX_32_L8: D=4, 37 DPX-3 + 1 CE-2 = 38 gates (3.75x shallower than Bitonic(32)!).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_top1_dpx_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[4][32] = {
        {0, 4, 5, 6, 1, 2, 3, 1, 2, 3, 13, 14, 15, 10, 11, 12, 10, 11, 12, 22, 23, 24, 19, 20, 21, 19, 20, 21, 28, 29, 30, 31},
        {3, 1, 2, 0, 4, 5, 0, 10, 11, 12, 7, 8, 9, 7, 8, 9, 19, 20, 21, 16, 17, 18, 16, 17, 18, 28, 29, 27, 25, 26, 30, 25},
        {1, 0, 0, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 30, 31},
        {0, 1, 3, 2, 2, 6, 5, 5, 9, 8, 8, 12, 11, 11, 15, 14, 14, 18, 17, 17, 21, 20, 20, 24, 23, 23, 27, 26, 26, 30, 29, 29}
    };
    static constexpr uint8_t kP1[4][32] = {
        {0, 7, 8, 9, 7, 8, 9, 4, 5, 6, 16, 17, 18, 16, 17, 18, 13, 14, 15, 25, 26, 27, 25, 26, 27, 22, 23, 24, 28, 29, 30, 31},
        {6, 1, 2, 6, 4, 5, 3, 13, 14, 15, 13, 14, 15, 10, 11, 12, 22, 23, 24, 22, 23, 24, 19, 20, 21, 31, 26, 27, 31, 29, 30, 28},
        {2, 2, 1, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31},
        {0, 1, 4, 4, 3, 7, 7, 6, 10, 10, 9, 13, 13, 12, 16, 16, 15, 19, 19, 18, 22, 22, 21, 25, 25, 24, 28, 28, 27, 31, 31, 30}
    };
    static constexpr uint8_t kRole[4][32] = {
        {0, 3, 3, 3, 4, 4, 4, 5, 5, 5, 3, 3, 3, 4, 4, 4, 5, 5, 5, 3, 3, 3, 4, 4, 4, 5, 5, 5, 0, 0, 0, 0},
        {3, 0, 0, 4, 0, 0, 5, 3, 3, 3, 4, 4, 4, 5, 5, 5, 3, 3, 3, 4, 4, 4, 5, 5, 5, 3, 1, 0, 4, 2, 0, 5},
        {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0, 0},
        {0, 0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_dpx3_step(val, (int)kP0[d][lane], (int)kP1[d][lane], (int)kRole[d][lane], mask);
    }
    return val;
}

// SegTop2_DPX_32_L8: D=5, 47 DPX-3 + 1 CE-2 = 48 gates (3.00x shallower than Bitonic(32)!).
template <typename T = uint64_t>
__device__ __forceinline__ T seg_top2_dpx_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[5][32] = {
        {0, 2, 1, 1, 5, 4, 4, 8, 7, 7, 11, 10, 10, 14, 13, 13, 17, 16, 16, 20, 19, 19, 23, 22, 22, 26, 25, 25, 29, 28, 28, 31},
        {2, 3, 0, 1, 0, 1, 8, 9, 6, 7, 6, 7, 14, 15, 12, 13, 12, 13, 20, 21, 18, 19, 18, 19, 26, 25, 24, 27, 24, 29, 30, 31},
        {0, 1, 2, 3, 6, 7, 4, 5, 4, 5, 12, 13, 10, 11, 10, 11, 18, 19, 16, 17, 16, 17, 24, 25, 22, 23, 22, 23, 30, 29, 28, 31},
        {1, 0, 0, 4, 3, 3, 7, 6, 6, 10, 9, 9, 13, 12, 12, 16, 15, 15, 19, 18, 18, 22, 21, 21, 25, 24, 24, 28, 27, 27, 30, 31},
        {0, 1, 3, 2, 2, 6, 5, 5, 9, 8, 8, 12, 11, 11, 15, 14, 14, 18, 17, 17, 21, 20, 20, 24, 23, 23, 27, 26, 26, 30, 29, 29}
    };
    static constexpr uint8_t kP1[5][32] = {
        {0, 3, 3, 2, 6, 6, 5, 9, 9, 8, 12, 12, 11, 15, 15, 14, 18, 18, 17, 21, 21, 20, 24, 24, 23, 27, 27, 26, 30, 30, 29, 31},
        {4, 5, 4, 5, 2, 3, 10, 11, 10, 11, 8, 9, 16, 17, 16, 17, 14, 15, 22, 23, 22, 23, 20, 21, 28, 25, 28, 27, 26, 29, 30, 31},
        {0, 1, 2, 3, 8, 9, 8, 9, 6, 7, 14, 15, 14, 15, 12, 13, 20, 21, 20, 21, 18, 19, 26, 27, 26, 27, 24, 25, 28, 29, 30, 31},
        {2, 2, 1, 5, 5, 4, 8, 8, 7, 11, 11, 10, 14, 14, 13, 17, 17, 16, 20, 20, 19, 23, 23, 22, 26, 26, 25, 29, 29, 28, 30, 31},
        {0, 1, 4, 4, 3, 7, 7, 6, 10, 10, 9, 13, 13, 12, 16, 16, 15, 19, 19, 18, 22, 22, 21, 25, 25, 24, 28, 28, 27, 31, 31, 30}
    };
    static constexpr uint8_t kRole[5][32] = {
        {0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0},
        {3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 0, 4, 0, 5, 0, 0, 0},
        {0, 0, 0, 0, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 3, 3, 4, 4, 5, 5, 1, 0, 2, 0},
        {3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 0, 0},
        {0, 0, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5, 3, 4, 5}
    };
#ifdef __CUDACC__
    #pragma unroll
#endif
    for (int d = 0; d < 5; ++d) {
        val = detail::warp_dpx3_step(val, (int)kP0[d][lane], (int)kP1[d][lane], (int)kRole[d][lane], mask);
    }
    return val;
}

} // namespace segnet
