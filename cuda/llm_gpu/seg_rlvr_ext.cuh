// seg_rlvr_ext.cuh — Sweep Worker F Complete Practical Parameterization Header
//
// Formally verified drop-in CUDA (SM90/SM100 DPX) + AMD CDNA 4 HIP (__builtin_amdgcn_fmed3f)
// + Pure-Float Warp32 shfl.sync.bfly (ZERO float<->int32 bitcast overhead!) header covering:
//   1. SegNet Sub-warp N=16 (SegSort_16_L4, SegSort_16_L8 in CE, Pure-XOR, DPX-3)
//   2. Full Boundary-Oblivious SegTopK(N, L, K) (32_L4 K=1/2, 32_L8 K=4, 32_L16 K=1/2/4, 64_L8 K=2, 64_L16 K=4)
//   3. Tightened SegSort_XOR_32_L8 (if improved over D=11)
//   4. RLVR ThresholdNet(N, K) 10% / 12.5% / 20% / 25% & Non-Power-of-2 & N=128 (Select_2(8), Select_3(12),
//      Select_2(16), Select_5(24), Select_3/4(32), Select_6/8(64), Select_16/26(128))
//   5. GRPO Winsor Primitives (G=8 k=1, G=64 k=2, G=64 k=4)
//   6. Native-Float32 Warp32 Pure-XOR Select_3/4/6/7/8(32) (fminf/fmaxf, zero bitcast overhead!)
//
// Unique namespace: sortforge::seg_rlvr_ext
// All lookup tables are function-local static constexpr arrays.

#pragma once

#include <stdint.h>
#include <math.h>

#if defined(SORTFORGE_SEG_RLVR_HOST_SIM)
  #include <cstring>
  #include <algorithm>
  #define SEG_RLVR_HD inline
#elif defined(__HIP_PLATFORM_AMD__)
  #include <hip/hip_runtime.h>
  #define SEG_RLVR_HD __device__ __forceinline__
#elif defined(__CUDACC__)
  #include <cuda_runtime.h>
  #define SEG_RLVR_HD __device__ __forceinline__
#else
  #include <cstring>
  #include <algorithm>
  #define SEG_RLVR_HD inline
  #ifndef SORTFORGE_SEG_RLVR_HOST_SIM
    #define SORTFORGE_SEG_RLVR_HOST_SIM 1
  #endif
#endif

namespace sortforge {
namespace seg_rlvr_ext {

// ============================================================================
// 1. IEEE-754 Order-Preserving Packing & Dual-Vendor SM90/SM100 DPX + CDNA 4 Primitives
// ============================================================================

inline uint32_t host_float_to_sortable_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ m;
}

SEG_RLVR_HD uint32_t float_to_sortable_u32(float f) {
#if defined(__CUDA_ARCH__) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    uint32_t u = __float_as_uint(f);
#elif defined(__HIP_PLATFORM_AMD__) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    uint32_t u = __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
#endif
    uint32_t m = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ m;
}

SEG_RLVR_HD float sortable_u32_to_float(uint32_t u) {
    uint32_t m = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    u ^= m;
#if (defined(__CUDA_ARCH__) || defined(__HIP_PLATFORM_AMD__)) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

SEG_RLVR_HD uint64_t pack_seg_key(uint32_t seg_id, float val) {
    return (static_cast<uint64_t>(seg_id) << 32) | static_cast<uint64_t>(float_to_sortable_u32(val));
}

SEG_RLVR_HD uint32_t pack_seg_key_u32(uint32_t seg_id, float val) {
    return ((seg_id & 0x3Fu) << 26) | (float_to_sortable_u32(val) >> 6);
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
using KeyT = float;
SEG_RLVR_HD KeyT canonicalize_key(float f) { return (f == 0.0f) ? 0.0f : f; }
SEG_RLVR_HD float key_to_float(KeyT k) { return k; }
SEG_RLVR_HD KeyT dpx_min2(KeyT a, KeyT b) { return fminf(a, b); }
SEG_RLVR_HD KeyT dpx_max2(KeyT a, KeyT b) { return fmaxf(a, b); }
SEG_RLVR_HD void dpx_sort2_desc(KeyT& a, KeyT& b) { KeyT hi = fmaxf(a, b), lo = fminf(a, b); a = hi; b = lo; }
SEG_RLVR_HD KeyT dpx_min3(KeyT a, KeyT b, KeyT c) {
    KeyT r; asm("v_min3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c)); return r;
}
SEG_RLVR_HD KeyT dpx_max3(KeyT a, KeyT b, KeyT c) {
    KeyT r; asm("v_max3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c)); return r;
}
SEG_RLVR_HD KeyT dpx_med3(KeyT a, KeyT b, KeyT c) { return __builtin_amdgcn_fmed3f(a, b, c); }
SEG_RLVR_HD void dpx_sort3_desc(KeyT& a, KeyT& b, KeyT& c) {
    KeyT hi = dpx_max3(a, b, c), md = dpx_med3(a, b, c), lo = dpx_min3(a, b, c); a = hi; b = md; c = lo;
}
SEG_RLVR_HD void dpx_minmax3_desc(KeyT& hi, KeyT& lo, KeyT a, KeyT b, KeyT c) { hi = dpx_max3(a, b, c); lo = dpx_min3(a, b, c); }
SEG_RLVR_HD void dpx_maxmed3_desc(KeyT& hi, KeyT& md, KeyT a, KeyT b, KeyT c) { hi = dpx_max3(a, b, c); md = dpx_med3(a, b, c); }
SEG_RLVR_HD void dpx_medmin3_desc(KeyT& md, KeyT& lo, KeyT a, KeyT b, KeyT c) { md = dpx_med3(a, b, c); lo = dpx_min3(a, b, c); }
#else
using KeyT = int32_t;
SEG_RLVR_HD KeyT canonicalize_key(float f) {
#if defined(__CUDA_ARCH__) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    uint32_t u = __float_as_uint(f);
#else
    uint32_t u = 0; std::memcpy(&u, &f, sizeof(u));
#endif
    if (u == 0x80000000u) u = 0u;
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}
SEG_RLVR_HD float key_to_float(KeyT k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    uint32_t bits = u ^ mask;
#if defined(__CUDA_ARCH__) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    return __uint_as_float(bits);
#else
    float f = 0.0f; std::memcpy(&f, &bits, sizeof(f)); return f;
#endif
}
SEG_RLVR_HD KeyT dpx_min2(KeyT a, KeyT b) { return (a < b) ? a : b; }
SEG_RLVR_HD KeyT dpx_max2(KeyT a, KeyT b) { return (a > b) ? a : b; }
SEG_RLVR_HD void dpx_sort2_desc(KeyT& a, KeyT& b) { KeyT hi = dpx_max2(a, b), lo = dpx_min2(a, b); a = hi; b = lo; }
SEG_RLVR_HD KeyT dpx_min3(KeyT a, KeyT b, KeyT c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    return __vimin3_s32(a, b, c);
#else
    return dpx_min2(dpx_min2(a, b), c);
#endif
}
SEG_RLVR_HD KeyT dpx_max3(KeyT a, KeyT b, KeyT c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    return __vimax3_s32(a, b, c);
#else
    return dpx_max2(dpx_max2(a, b), c);
#endif
}
SEG_RLVR_HD KeyT dpx_med3(KeyT a, KeyT b, KeyT c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t tmp, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
    return mid;
#else
    KeyT lo = dpx_min3(a, b, c), hi = dpx_max3(a, b, c);
    return static_cast<KeyT>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^
                             static_cast<uint32_t>(c) ^ static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
#endif
}
SEG_RLVR_HD void dpx_sort3_desc(KeyT& a, KeyT& b, KeyT& c) {
    KeyT lo = dpx_min3(a, b, c), hi = dpx_max3(a, b, c);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
    int32_t tmp, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
    a = hi; b = mid; c = lo;
#else
    KeyT mid = static_cast<KeyT>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^
                                 static_cast<uint32_t>(c) ^ static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
    a = hi; b = mid; c = lo;
#endif
}
SEG_RLVR_HD void dpx_minmax3_desc(KeyT& hi, KeyT& lo, KeyT a, KeyT b, KeyT c) { hi = dpx_max3(a, b, c); lo = dpx_min3(a, b, c); }
SEG_RLVR_HD void dpx_maxmed3_desc(KeyT& hi, KeyT& md, KeyT a, KeyT b, KeyT c) { KeyT x = a, y = b, z = c; dpx_sort3_desc(x, y, z); hi = x; md = y; }
SEG_RLVR_HD void dpx_medmin3_desc(KeyT& md, KeyT& lo, KeyT a, KeyT b, KeyT c) { KeyT x = a, y = b, z = c; dpx_sort3_desc(x, y, z); md = y; lo = z; }
#endif

namespace detail {

template <typename T>
SEG_RLVR_HD T dpx_min3(T a, T b, T c) { T m = (a < b) ? a : b; return (m < c) ? m : c; }
template <typename T>
SEG_RLVR_HD T dpx_max3(T a, T b, T c) { T m = (a > b) ? a : b; return (m > c) ? m : c; }
template <typename T>
SEG_RLVR_HD T dpx_med3(T a, T b, T c) {
    T lo = (a < b) ? a : b; T hi = (a < b) ? b : a; T m = (hi < c) ? hi : c; return (lo > m) ? lo : m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
template <> SEG_RLVR_HD uint32_t dpx_min3<uint32_t>(uint32_t a, uint32_t b, uint32_t c) { return __vimin3_u32(a, b, c); }
template <> SEG_RLVR_HD uint32_t dpx_max3<uint32_t>(uint32_t a, uint32_t b, uint32_t c) { return __vimax3_u32(a, b, c); }
template <> SEG_RLVR_HD uint32_t dpx_med3<uint32_t>(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t lo = __vimin3_u32(a, b, c), hi = __vimax3_u32(a, b, c), tmp, out;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(out) : "r"(tmp), "r"(lo), "r"(hi));
    return out;
}
template <> SEG_RLVR_HD int32_t dpx_min3<int32_t>(int32_t a, int32_t b, int32_t c) { return __vimin3_s32(a, b, c); }
template <> SEG_RLVR_HD int32_t dpx_max3<int32_t>(int32_t a, int32_t b, int32_t c) { return __vimax3_s32(a, b, c); }
template <> SEG_RLVR_HD int32_t dpx_med3<int32_t>(int32_t a, int32_t b, int32_t c) {
    int32_t lo = __vimin3_s32(a, b, c), hi = __vimax3_s32(a, b, c), tmp, out;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(out) : "r"(tmp), "r"(lo), "r"(hi));
    return out;
}
#endif

#if !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
template <typename T>
SEG_RLVR_HD T warp_ce_xor(T val, int lane, int xor_mask, unsigned active_mask) {
#if defined(__HIP_PLATFORM_AMD__)
    (void)active_mask;
    T other = __shfl_xor(val, xor_mask);
#else
    T other = __shfl_xor_sync(active_mask, val, xor_mask);
#endif
    bool keep_min = (lane < (lane ^ xor_mask));
    T lo = (val < other) ? val : other;
    T hi = (val < other) ? other : val;
    return keep_min ? lo : hi;
}

template <typename T>
SEG_RLVR_HD T warp_ce_idx(T val, int lane, int partner, unsigned active_mask) {
#if defined(__HIP_PLATFORM_AMD__)
    (void)active_mask;
    T other = __shfl(val, partner);
#else
    T other = __shfl_sync(active_mask, val, partner);
#endif
    if (partner == lane) return val;
    bool keep_min = (lane < partner);
    T lo = (val < other) ? val : other;
    T hi = (val < other) ? other : val;
    return keep_min ? lo : hi;
}

template <typename T>
SEG_RLVR_HD T warp_dpx3_step(T val, int p0, int p1, int role, unsigned active_mask) {
#if defined(__HIP_PLATFORM_AMD__)
    (void)active_mask;
    T v0 = __shfl(val, p0);
    T v1 = __shfl(val, p1);
#else
    T v0 = __shfl_sync(active_mask, val, p0);
    T v1 = __shfl_sync(active_mask, val, p1);
#endif
    if (role == 0) return val;
    if (role == 1) return (val < v0) ? val : v0;
    if (role == 2) return (val > v0) ? val : v0;
    if (role == 3) return dpx_min3(val, v0, v1);
    if (role == 4) return dpx_med3(val, v0, v1);
    return dpx_max3(val, v0, v1);
}
#else
template <typename T>
SEG_RLVR_HD T warp_ce_xor(T val, int, int, unsigned) { return val; }
template <typename T>
SEG_RLVR_HD T warp_ce_idx(T val, int, int, unsigned) { return val; }
template <typename T>
SEG_RLVR_HD T warp_dpx3_step(T val, int, int, int, unsigned) { return val; }
#endif

} // namespace detail

// ============================================================================
// 2. SegNet Sub-Warp N=16 & Full Boundary-Oblivious SegTopK(N, L, K) Sweep
// ============================================================================

// SegSort_CE_16_L4: N=16, L=4, D=4, CE2=30
template <typename T = uint64_t>
SEG_RLVR_HD T seg_sort_ce_16_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[4][16] = {
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_sort_ce_16_L4(T v[16]) {
    static constexpr uint8_t kPartner[4][16] = {
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14}
    };
    for (int d = 0; d < 4; ++d) {
        T nxt[16];
        for (int i = 0; i < 16; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
}

// SegSort_XOR_16_L4: Pure-XOR shfl.sync.bfly, N=16, L=4, D=7
template <typename T = uint64_t>
SEG_RLVR_HD T seg_sort_xor_16_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr int kMasks[7] = {5, 13, 1, 15, 3, 7, 1};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 7; ++d) {
        val = detail::warp_ce_xor(val, lane, kMasks[d], mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_sort_xor_16_L4(T v[16]) {
    static constexpr int kMasks[7] = {5, 13, 1, 15, 3, 7, 1};
    for (int d = 0; d < 7; ++d) {
        T nxt[16];
        for (int i = 0; i < 16; ++i) {
            int p = i ^ kMasks[d];
            nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
}

// SegSort_DPX_16_L4: DPX-3, N=16, L=4, D=4 (DPX3=12, CE2=9)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_sort_dpx_16_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[4][16] = {
        {0,3,2,1,1,6,5,9,5,7,7,12,11,11,15,14},
        {1,0,0,4,3,3,7,6,9,8,11,10,14,15,12,13},
        {0,2,1,1,5,4,4,8,7,10,9,13,9,11,11,15},
        {0,1,2,4,3,3,7,6,9,8,11,10,10,13,14,15}
    };
    static constexpr uint8_t kP1[4][16] = {
        {0,4,2,4,3,8,8,10,6,10,9,13,13,12,14,15},
        {2,2,1,5,5,4,6,7,8,9,10,11,12,13,14,15},
        {0,3,3,2,6,6,5,7,8,12,12,14,10,14,13,15},
        {0,1,2,5,5,4,6,7,8,9,12,12,11,13,14,15}
    };
    static constexpr uint8_t kRole[4][16] = {
        {0,3,0,4,5,3,4,3,5,4,5,3,4,5,1,2},
        {3,4,5,3,4,5,1,2,1,2,1,2,1,1,2,2},
        {0,3,4,5,3,4,5,1,2,3,4,3,5,4,5,0},
        {0,0,0,3,4,5,1,2,1,2,3,4,5,0,0,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_sort_dpx_16_L4(T v[16]) {
    static constexpr uint8_t kP0[4][16] = {
        {0,3,2,1,1,6,5,9,5,7,7,12,11,11,15,14},
        {1,0,0,4,3,3,7,6,9,8,11,10,14,15,12,13},
        {0,2,1,1,5,4,4,8,7,10,9,13,9,11,11,15},
        {0,1,2,4,3,3,7,6,9,8,11,10,10,13,14,15}
    };
    static constexpr uint8_t kP1[4][16] = {
        {0,4,2,4,3,8,8,10,6,10,9,13,13,12,14,15},
        {2,2,1,5,5,4,6,7,8,9,10,11,12,13,14,15},
        {0,3,3,2,6,6,5,7,8,12,12,14,10,14,13,15},
        {0,1,2,5,5,4,6,7,8,9,12,12,11,13,14,15}
    };
    static constexpr uint8_t kRole[4][16] = {
        {0,3,0,4,5,3,4,3,5,4,5,3,4,5,1,2},
        {3,4,5,3,4,5,1,2,1,2,1,2,1,1,2,2},
        {0,3,4,5,3,4,5,1,2,3,4,3,5,4,5,0},
        {0,0,0,3,4,5,1,2,1,2,3,4,5,0,0,0}
    };
    for (int d = 0; d < 4; ++d) {
        T nxt[16];
        for (int i = 0; i < 16; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
}

// SegSort_CE_16_L8: N=16, L=8, D=7, CE2=50
template <typename T = uint64_t>
SEG_RLVR_HD T seg_sort_ce_16_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[7][16] = {
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {3, 1, 5, 0, 7, 2, 9, 4, 11, 6, 13, 8, 15, 10, 14, 12},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14},
        {0, 4, 2, 6, 1, 8, 3, 10, 5, 12, 7, 14, 9, 13, 11, 15},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 7; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_sort_ce_16_L8(T v[16]) {
    static constexpr uint8_t kPartner[7][16] = {
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {3, 1, 5, 0, 7, 2, 9, 4, 11, 6, 13, 8, 15, 10, 14, 12},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14},
        {0, 4, 2, 6, 1, 8, 3, 10, 5, 12, 7, 14, 9, 13, 11, 15},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14}
    };
    for (int d = 0; d < 7; ++d) {
        T nxt[16];
        for (int i = 0; i < 16; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
}

// SegSort_XOR_16_L8: Pure-XOR shfl.sync.bfly, N=16, L=8, D=9
template <typename T = uint64_t>
SEG_RLVR_HD T seg_sort_xor_16_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr int kMasks[9] = {10, 2, 11, 3, 1, 7, 15, 2, 1};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 9; ++d) {
        val = detail::warp_ce_xor(val, lane, kMasks[d], mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_sort_xor_16_L8(T v[16]) {
    static constexpr int kMasks[9] = {10, 2, 11, 3, 1, 7, 15, 2, 1};
    for (int d = 0; d < 9; ++d) {
        T nxt[16];
        for (int i = 0; i < 16; ++i) {
            int p = i ^ kMasks[d];
            nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
}

// SegSort_DPX_16_L8: DPX-3, N=16, L=8, D=6 (DPX3=25, CE2=1)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_sort_dpx_16_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[6][16] = {
        {1,0,0,4,3,3,7,6,6,10,9,9,12,13,14,15},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11},
        {0,3,4,1,2,1,2,9,10,7,8,7,8,13,14,15},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,15},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14},
        {0,1,2,4,3,3,7,6,6,10,9,9,13,12,12,15}
    };
    static constexpr uint8_t kP1[6][16] = {
        {2,2,1,5,5,4,8,8,7,11,11,10,12,13,14,15},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13},
        {0,5,6,5,6,3,4,11,12,11,12,9,10,13,14,15},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,15},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,14,15},
        {0,1,2,5,5,4,8,8,7,11,11,10,14,14,13,15}
    };
    static constexpr uint8_t kRole[6][16] = {
        {3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5},
        {0,3,3,4,4,5,5,3,3,4,4,5,5,0,0,0},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 6; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_sort_dpx_16_L8(T v[16]) {
    static constexpr uint8_t kP0[6][16] = {
        {1,0,0,4,3,3,7,6,6,10,9,9,12,13,14,15},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11},
        {0,3,4,1,2,1,2,9,10,7,8,7,8,13,14,15},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,15},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14},
        {0,1,2,4,3,3,7,6,6,10,9,9,13,12,12,15}
    };
    static constexpr uint8_t kP1[6][16] = {
        {2,2,1,5,5,4,8,8,7,11,11,10,12,13,14,15},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13},
        {0,5,6,5,6,3,4,11,12,11,12,9,10,13,14,15},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,15},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,14,15},
        {0,1,2,5,5,4,8,8,7,11,11,10,14,14,13,15}
    };
    static constexpr uint8_t kRole[6][16] = {
        {3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5},
        {0,3,3,4,4,5,5,3,3,4,4,5,5,0,0,0},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
    for (int d = 0; d < 6; ++d) {
        T nxt[16];
        for (int i = 0; i < 16; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 16; ++i) v[i] = nxt[i];
    }
}

// SegTop1_CE_32_L4: N=32, L=4, K=1, D=4, CE2=55
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top1_ce_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[4][32] = {
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 12, 13, 10, 11, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 30, 31},
        {2, 3, 0, 1, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 14, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 29, 28, 27, 30, 31},
        {1, 0, 3, 2, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 28, 30, 29, 31},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 29, 31, 30}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top1_ce_32_L4(T v[32]) {
    static constexpr uint8_t kPartner[4][32] = {
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 12, 13, 10, 11, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 30, 31},
        {2, 3, 0, 1, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 14, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 29, 28, 27, 30, 31},
        {1, 0, 3, 2, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 28, 30, 29, 31},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 29, 31, 30}
    };
    for (int d = 0; d < 4; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop1_DPX_32_L4: DPX-3, N=32, L=4, K=1, D=3 (DPX3=19, CE2=12)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top1_dpx_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[3][32] = {
        {1,0,3,2,5,4,4,9,8,7,12,13,10,11,11,16,15,15,21,20,19,18,23,22,24,22,27,26,26,29,30,31},
        {0,2,1,5,1,3,7,6,9,8,8,12,11,11,16,17,14,15,15,19,21,20,20,23,25,24,24,27,29,28,30,31},
        {0,1,3,2,2,6,5,8,7,7,11,10,10,14,13,13,17,16,19,18,18,21,23,22,22,25,27,26,26,30,29,29}
    };
    static constexpr uint8_t kP1[3][32] = {
        {0,1,2,3,6,6,5,7,8,9,10,14,12,14,13,17,17,16,18,19,20,21,25,25,24,23,28,28,27,29,30,31},
        {0,4,4,3,2,5,6,7,10,10,9,13,13,12,14,18,16,18,17,19,22,22,21,23,26,26,25,27,28,29,30,31},
        {0,1,4,4,3,5,6,9,9,8,12,12,11,15,15,14,16,17,20,20,19,21,24,24,23,25,28,28,27,31,31,30}
    };
    static constexpr uint8_t kRole[3][32] = {
        {1,2,1,2,3,4,5,1,0,2,1,3,2,4,5,3,4,5,1,1,2,2,3,4,0,5,3,4,5,0,0,0},
        {0,3,4,1,5,2,1,2,3,4,5,3,4,5,1,3,2,4,5,0,3,4,5,0,3,4,5,0,1,2,0,0},
        {0,0,3,4,5,1,2,3,4,5,3,4,5,3,4,5,1,2,3,4,5,0,3,4,5,0,3,4,5,3,4,5}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 3; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top1_dpx_32_L4(T v[32]) {
    static constexpr uint8_t kP0[3][32] = {
        {1,0,3,2,5,4,4,9,8,7,12,13,10,11,11,16,15,15,21,20,19,18,23,22,24,22,27,26,26,29,30,31},
        {0,2,1,5,1,3,7,6,9,8,8,12,11,11,16,17,14,15,15,19,21,20,20,23,25,24,24,27,29,28,30,31},
        {0,1,3,2,2,6,5,8,7,7,11,10,10,14,13,13,17,16,19,18,18,21,23,22,22,25,27,26,26,30,29,29}
    };
    static constexpr uint8_t kP1[3][32] = {
        {0,1,2,3,6,6,5,7,8,9,10,14,12,14,13,17,17,16,18,19,20,21,25,25,24,23,28,28,27,29,30,31},
        {0,4,4,3,2,5,6,7,10,10,9,13,13,12,14,18,16,18,17,19,22,22,21,23,26,26,25,27,28,29,30,31},
        {0,1,4,4,3,5,6,9,9,8,12,12,11,15,15,14,16,17,20,20,19,21,24,24,23,25,28,28,27,31,31,30}
    };
    static constexpr uint8_t kRole[3][32] = {
        {1,2,1,2,3,4,5,1,0,2,1,3,2,4,5,3,4,5,1,1,2,2,3,4,0,5,3,4,5,0,0,0},
        {0,3,4,1,5,2,1,2,3,4,5,3,4,5,1,3,2,4,5,0,3,4,5,0,3,4,5,0,1,2,0,0},
        {0,0,3,4,5,1,2,3,4,5,3,4,5,3,4,5,1,2,3,4,5,0,3,4,5,0,3,4,5,3,4,5}
    };
    for (int d = 0; d < 3; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop2_CE_32_L4: N=32, L=4, K=2, D=4, CE2=61
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top2_ce_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[4][32] = {
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 30, 29, 28, 31},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 4; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top2_ce_32_L4(T v[32]) {
    static constexpr uint8_t kPartner[4][32] = {
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 30, 29, 28, 31},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
    for (int d = 0; d < 4; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop2_DPX_32_L4: DPX-3, N=32, L=4, K=2, D=3 (DPX3=23, CE2=9)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top2_dpx_32_L4(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[3][32] = {
        {1,0,0,4,3,7,3,5,5,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {1,0,4,0,2,2,7,6,10,6,8,13,12,11,16,15,14,19,18,17,22,21,20,25,24,23,27,26,26,31,30,29},
        {0,1,3,2,2,6,5,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[3][32] = {
        {2,2,1,6,6,8,4,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {3,3,5,1,5,4,9,9,8,7,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,28,28,27,29,30,31},
        {0,1,4,4,3,5,6,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[3][32] = {
        {3,4,5,3,4,3,5,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {3,4,3,5,4,5,3,4,1,5,2,1,0,2,1,0,2,1,0,2,1,0,2,1,0,2,3,4,5,1,0,2},
        {0,0,3,4,5,1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 3; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top2_dpx_32_L4(T v[32]) {
    static constexpr uint8_t kP0[3][32] = {
        {1,0,0,4,3,7,3,5,5,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {1,0,4,0,2,2,7,6,10,6,8,13,12,11,16,15,14,19,18,17,22,21,20,25,24,23,27,26,26,31,30,29},
        {0,1,3,2,2,6,5,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[3][32] = {
        {2,2,1,6,6,8,4,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {3,3,5,1,5,4,9,9,8,7,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,28,28,27,29,30,31},
        {0,1,4,4,3,5,6,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[3][32] = {
        {3,4,5,3,4,3,5,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {3,4,3,5,4,5,3,4,1,5,2,1,0,2,1,0,2,1,0,2,1,0,2,1,0,2,3,4,5,1,0,2},
        {0,0,3,4,5,1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
    for (int d = 0; d < 3; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop4_CE_32_L8: N=32, L=8, K=4, D=8, CE2=118
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top4_ce_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[8][32] = {
        {0, 1, 5, 8, 4, 2, 9, 12, 3, 6, 13, 16, 7, 10, 17, 20, 11, 14, 21, 24, 15, 18, 25, 28, 19, 22, 29, 27, 23, 26, 30, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 6, 2, 4, 3, 10, 1, 8, 7, 14, 5, 12, 11, 18, 9, 16, 15, 22, 13, 20, 19, 26, 17, 24, 23, 30, 21, 28, 27, 29, 25, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 2, 5, 6, 3, 4, 9, 10, 7, 8, 13, 14, 11, 12, 17, 18, 15, 16, 21, 22, 19, 20, 25, 26, 23, 24, 29, 30, 27, 28, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 3, 4, 1, 2, 7, 8, 5, 6, 11, 12, 9, 10, 15, 16, 13, 14, 19, 20, 17, 18, 23, 24, 21, 22, 27, 28, 25, 26, 31, 30, 29},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 8; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top4_ce_32_L8(T v[32]) {
    static constexpr uint8_t kPartner[8][32] = {
        {0, 1, 5, 8, 4, 2, 9, 12, 3, 6, 13, 16, 7, 10, 17, 20, 11, 14, 21, 24, 15, 18, 25, 28, 19, 22, 29, 27, 23, 26, 30, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 6, 2, 4, 3, 10, 1, 8, 7, 14, 5, 12, 11, 18, 9, 16, 15, 22, 13, 20, 19, 26, 17, 24, 23, 30, 21, 28, 27, 29, 25, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 2, 5, 6, 3, 4, 9, 10, 7, 8, 13, 14, 11, 12, 17, 18, 15, 16, 21, 22, 19, 20, 25, 26, 23, 24, 29, 30, 27, 28, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 3, 4, 1, 2, 7, 8, 5, 6, 11, 12, 9, 10, 15, 16, 13, 14, 19, 20, 17, 18, 23, 24, 21, 22, 27, 28, 25, 26, 31, 30, 29},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30}
    };
    for (int d = 0; d < 8; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop4_DPX_32_L8: DPX-3, N=32, L=8, K=4, D=6 (DPX3=57, CE2=0)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top4_dpx_32_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[6][32] = {
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,30,31},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11,18,19,16,17,16,17,24,25,22,23,22,23,28,29,30,31},
        {0,3,4,1,2,1,2,9,10,7,8,7,8,15,16,13,14,13,14,21,22,19,20,19,20,27,28,25,26,25,26,31},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,30,31},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,1,2,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,30,31}
    };
    static constexpr uint8_t kP1[6][32] = {
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13,20,21,20,21,18,19,26,27,26,27,24,25,28,29,30,31},
        {0,5,6,5,6,3,4,11,12,11,12,9,10,17,18,17,18,15,16,23,24,23,24,21,22,29,30,29,30,27,28,31},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,1,2,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31}
    };
    static constexpr uint8_t kRole[6][32] = {
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0,0,0,0},
        {0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 6; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top4_dpx_32_L8(T v[32]) {
    static constexpr uint8_t kP0[6][32] = {
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,30,31},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11,18,19,16,17,16,17,24,25,22,23,22,23,28,29,30,31},
        {0,3,4,1,2,1,2,9,10,7,8,7,8,15,16,13,14,13,14,21,22,19,20,19,20,27,28,25,26,25,26,31},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,30,31},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,1,2,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,30,31}
    };
    static constexpr uint8_t kP1[6][32] = {
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13,20,21,20,21,18,19,26,27,26,27,24,25,28,29,30,31},
        {0,5,6,5,6,3,4,11,12,11,12,9,10,17,18,17,18,15,16,23,24,23,24,21,22,29,30,29,30,27,28,31},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,1,2,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31}
    };
    static constexpr uint8_t kRole[6][32] = {
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0,0,0,0},
        {0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0}
    };
    for (int d = 0; d < 6; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop1_CE_32_L16: N=32, L=16, K=1, D=9, CE2=133
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top1_ce_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[9][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 9; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top1_ce_32_L16(T v[32]) {
    static constexpr uint8_t kPartner[9][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
    for (int d = 0; d < 9; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop1_DPX_32_L16: DPX-3, N=32, L=16, K=1, D=7 (DPX3=38, CE2=39)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top1_dpx_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[7][32] = {
        {5,1,2,3,4,0,11,12,13,14,15,6,7,8,9,10,21,22,23,24,25,16,17,18,19,20,31,27,28,29,30,26},
        {8,9,10,3,4,5,6,7,0,1,2,19,20,21,22,23,24,25,26,11,12,13,14,15,16,17,18,27,28,29,30,31},
        {0,1,2,7,8,9,10,3,4,5,6,3,4,5,6,19,20,21,22,15,16,17,18,15,16,17,18,31,28,29,30,27},
        {3,4,2,0,1,8,9,10,5,6,7,14,15,16,11,12,13,20,21,22,17,18,19,26,27,28,23,24,25,29,30,31},
        {0,3,4,1,2,1,2,9,10,7,8,7,8,15,16,13,14,13,14,21,22,19,20,19,20,27,28,25,26,25,26,31},
        {1,0,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[7][32] = {
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        {0,1,2,11,12,13,14,11,12,13,14,7,8,9,10,23,24,25,26,23,24,25,26,19,20,21,22,27,28,29,30,31},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        {0,5,6,5,6,3,4,11,12,11,12,9,10,17,18,17,18,15,16,23,24,23,24,21,22,29,30,29,30,27,28,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[7][32] = {
        {1,0,0,0,0,2,1,1,1,1,1,2,2,2,2,2,1,1,1,1,1,2,2,2,2,2,1,0,0,0,0,2},
        {1,1,1,0,0,0,0,0,2,2,2,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,0,0,0,0,0},
        {0,0,0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5,1,0,0,0,2},
        {1,1,0,2,2,1,1,1,2,2,2,1,1,1,2,2,2,1,1,1,2,2,2,1,1,1,2,2,2,0,0,0},
        {0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0},
        {1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 7; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top1_dpx_32_L16(T v[32]) {
    static constexpr uint8_t kP0[7][32] = {
        {5,1,2,3,4,0,11,12,13,14,15,6,7,8,9,10,21,22,23,24,25,16,17,18,19,20,31,27,28,29,30,26},
        {8,9,10,3,4,5,6,7,0,1,2,19,20,21,22,23,24,25,26,11,12,13,14,15,16,17,18,27,28,29,30,31},
        {0,1,2,7,8,9,10,3,4,5,6,3,4,5,6,19,20,21,22,15,16,17,18,15,16,17,18,31,28,29,30,27},
        {3,4,2,0,1,8,9,10,5,6,7,14,15,16,11,12,13,20,21,22,17,18,19,26,27,28,23,24,25,29,30,31},
        {0,3,4,1,2,1,2,9,10,7,8,7,8,15,16,13,14,13,14,21,22,19,20,19,20,27,28,25,26,25,26,31},
        {1,0,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[7][32] = {
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        {0,1,2,11,12,13,14,11,12,13,14,7,8,9,10,23,24,25,26,23,24,25,26,19,20,21,22,27,28,29,30,31},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31},
        {0,5,6,5,6,3,4,11,12,11,12,9,10,17,18,17,18,15,16,23,24,23,24,21,22,29,30,29,30,27,28,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[7][32] = {
        {1,0,0,0,0,2,1,1,1,1,1,2,2,2,2,2,1,1,1,1,1,2,2,2,2,2,1,0,0,0,0,2},
        {1,1,1,0,0,0,0,0,2,2,2,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,0,0,0,0,0},
        {0,0,0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5,1,0,0,0,2},
        {1,1,0,2,2,1,1,1,2,2,2,1,1,1,2,2,2,1,1,1,2,2,2,1,1,1,2,2,2,0,0,0},
        {0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0},
        {1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
    for (int d = 0; d < 7; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop2_CE_32_L16: N=32, L=16, K=2, D=11, CE2=163
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top2_ce_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[11][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {2, 1, 0, 5, 6, 3, 4, 9, 10, 7, 8, 13, 14, 11, 12, 17, 18, 15, 16, 21, 22, 19, 20, 25, 26, 23, 24, 29, 30, 27, 28, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 11; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top2_ce_32_L16(T v[32]) {
    static constexpr uint8_t kPartner[11][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
        {5, 4, 3, 2, 1, 0, 6, 14, 13, 12, 11, 10, 9, 8, 7, 22, 21, 20, 19, 18, 17, 16, 15, 30, 29, 28, 27, 26, 25, 24, 23, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 30, 31},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28},
        {2, 1, 0, 5, 6, 3, 4, 9, 10, 7, 8, 13, 14, 11, 12, 17, 18, 15, 16, 21, 22, 19, 20, 25, 26, 23, 24, 29, 30, 27, 28, 31},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 31}
    };
    for (int d = 0; d < 11; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop2_DPX_32_L16: DPX-3, N=32, L=16, K=2, D=9 (DPX3=85, CE2=6)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top2_dpx_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[9][32] = {
        {11,12,13,14,15,16,17,18,19,20,10,0,1,2,3,4,5,6,7,8,9,21,0,1,2,3,4,5,6,7,8,9},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31},
        {2,1,0,3,0,7,8,5,6,5,6,13,14,11,12,11,12,19,20,17,18,17,18,25,26,23,24,23,24,31,30,29},
        {0,5,6,7,8,1,2,3,4,1,2,3,4,17,18,19,20,13,14,15,16,13,14,15,16,29,30,31,28,25,26,27},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11,8,9,10,11,24,25,26,27,20,21,22,23,20,21,22,23},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[9][32] = {
        {22,23,24,25,26,27,28,29,30,31,10,22,23,24,25,26,27,28,29,30,31,21,11,12,13,14,15,16,17,18,19,20},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31},
        {4,1,4,3,2,9,10,9,10,7,8,15,16,15,16,13,14,21,22,21,22,19,20,27,28,27,28,25,26,29,30,31},
        {0,9,10,11,12,9,10,11,12,5,6,7,8,21,22,23,24,21,22,23,24,17,18,19,20,25,26,27,28,29,30,31},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,2,3,4,5,6,7,16,17,18,19,16,17,18,19,12,13,14,15,28,29,30,31,28,29,30,31,24,25,26,27},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[9][32] = {
        {3,3,3,3,3,3,3,3,3,3,0,4,4,4,4,4,4,4,4,4,4,0,5,5,5,5,5,5,5,5,5,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {3,0,4,0,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,1,0,2},
        {0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5,1,1,1,0,2,2,2},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,0,0,0,0,0,0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 9; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top2_dpx_32_L16(T v[32]) {
    static constexpr uint8_t kP0[9][32] = {
        {11,12,13,14,15,16,17,18,19,20,10,0,1,2,3,4,5,6,7,8,9,21,0,1,2,3,4,5,6,7,8,9},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31},
        {2,1,0,3,0,7,8,5,6,5,6,13,14,11,12,11,12,19,20,17,18,17,18,25,26,23,24,23,24,31,30,29},
        {0,5,6,7,8,1,2,3,4,1,2,3,4,17,18,19,20,13,14,15,16,13,14,15,16,29,30,31,28,25,26,27},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11,8,9,10,11,24,25,26,27,20,21,22,23,20,21,22,23},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[9][32] = {
        {22,23,24,25,26,27,28,29,30,31,10,22,23,24,25,26,27,28,29,30,31,21,11,12,13,14,15,16,17,18,19,20},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31},
        {4,1,4,3,2,9,10,9,10,7,8,15,16,15,16,13,14,21,22,21,22,19,20,27,28,27,28,25,26,29,30,31},
        {0,9,10,11,12,9,10,11,12,5,6,7,8,21,22,23,24,21,22,23,24,17,18,19,20,25,26,27,28,29,30,31},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,2,3,4,5,6,7,16,17,18,19,16,17,18,19,12,13,14,15,28,29,30,31,28,29,30,31,24,25,26,27},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[9][32] = {
        {3,3,3,3,3,3,3,3,3,3,0,4,4,4,4,4,4,4,4,4,4,0,5,5,5,5,5,5,5,5,5,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {3,0,4,0,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,1,0,2},
        {0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5,1,1,1,0,2,2,2},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,0,0,0,0,0,0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
    for (int d = 0; d < 9; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop4_CE_32_L16: N=32, L=16, K=4, D=13, CE2=191
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top4_ce_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[13][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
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
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 13; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top4_ce_32_L16(T v[32]) {
    static constexpr uint8_t kPartner[13][32] = {
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 30, 31},
        {0, 1, 2, 10, 9, 8, 7, 6, 5, 4, 3, 18, 17, 16, 15, 14, 13, 12, 11, 26, 25, 24, 23, 22, 21, 20, 19, 27, 28, 29, 31, 30},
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
    for (int d = 0; d < 13; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop4_DPX_32_L16: DPX-3, N=32, L=16, K=4, D=9 (DPX3=83, CE2=7)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top4_dpx_32_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[9][32] = {
        {11,12,13,14,15,16,17,18,19,20,10,0,1,2,3,4,5,6,7,8,9,21,0,1,2,3,4,5,6,7,8,9},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31},
        {2,1,0,3,0,7,8,5,6,5,6,13,14,11,12,11,12,19,20,17,18,17,18,25,26,23,24,23,24,31,30,29},
        {0,5,6,7,8,1,2,3,4,1,2,3,4,17,18,19,20,13,14,15,16,13,14,15,16,29,30,31,28,25,26,27},
        {0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11,8,9,10,11,24,25,26,27,20,21,22,23,20,21,22,23},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11,18,19,16,17,16,17,24,25,22,23,22,23,30,31,28,29},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[9][32] = {
        {22,23,24,25,26,27,28,29,30,31,10,22,23,24,25,26,27,28,29,30,31,21,11,12,13,14,15,16,17,18,19,20},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31},
        {4,1,4,3,2,9,10,9,10,7,8,15,16,15,16,13,14,21,22,21,22,19,20,27,28,27,28,25,26,29,30,31},
        {0,9,10,11,12,9,10,11,12,5,6,7,8,21,22,23,24,21,22,23,24,17,18,19,20,25,26,27,28,29,30,31},
        {0,1,2,3,4,5,6,7,16,17,18,19,16,17,18,19,12,13,14,15,28,29,30,31,28,29,30,31,24,25,26,27},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13,20,21,20,21,18,19,26,27,26,27,24,25,28,29,30,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[9][32] = {
        {3,3,3,3,3,3,3,3,3,3,0,4,4,4,4,4,4,4,4,4,4,0,5,5,5,5,5,5,5,5,5,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {3,0,4,0,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,1,0,2},
        {0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5,1,1,1,0,2,2,2},
        {0,0,0,0,0,0,0,0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,1,1,2,2},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 9; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top4_dpx_32_L16(T v[32]) {
    static constexpr uint8_t kP0[9][32] = {
        {11,12,13,14,15,16,17,18,19,20,10,0,1,2,3,4,5,6,7,8,9,21,0,1,2,3,4,5,6,7,8,9},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31},
        {2,1,0,3,0,7,8,5,6,5,6,13,14,11,12,11,12,19,20,17,18,17,18,25,26,23,24,23,24,31,30,29},
        {0,5,6,7,8,1,2,3,4,1,2,3,4,17,18,19,20,13,14,15,16,13,14,15,16,29,30,31,28,25,26,27},
        {0,1,2,3,4,5,6,7,12,13,14,15,8,9,10,11,8,9,10,11,24,25,26,27,20,21,22,23,20,21,22,23},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11,18,19,16,17,16,17,24,25,22,23,22,23,30,31,28,29},
        {0,1,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,31}
    };
    static constexpr uint8_t kP1[9][32] = {
        {22,23,24,25,26,27,28,29,30,31,10,22,23,24,25,26,27,28,29,30,31,21,11,12,13,14,15,16,17,18,19,20},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31},
        {4,1,4,3,2,9,10,9,10,7,8,15,16,15,16,13,14,21,22,21,22,19,20,27,28,27,28,25,26,29,30,31},
        {0,9,10,11,12,9,10,11,12,5,6,7,8,21,22,23,24,21,22,23,24,17,18,19,20,25,26,27,28,29,30,31},
        {0,1,2,3,4,5,6,7,16,17,18,19,16,17,18,19,12,13,14,15,28,29,30,31,28,29,30,31,24,25,26,27},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,30,31},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13,20,21,20,21,18,19,26,27,26,27,24,25,28,29,30,31},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,31}
    };
    static constexpr uint8_t kRole[9][32] = {
        {3,3,3,3,3,3,3,3,3,3,0,4,4,4,4,4,4,4,4,4,4,0,5,5,5,5,5,5,5,5,5,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {3,0,4,0,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,1,0,2},
        {0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5,1,1,1,0,2,2,2},
        {0,0,0,0,0,0,0,0,3,3,3,3,4,4,4,4,5,5,5,5,3,3,3,3,4,4,4,4,5,5,5,5},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,1,1,2,2},
        {0,0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0}
    };
    for (int d = 0; d < 9; ++d) {
        T nxt[32];
        for (int i = 0; i < 32; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 32; ++i) v[i] = nxt[i];
    }
}

// SegTop2_CE_64_L8: N=64, L=8, K=2, D=7, CE2=216
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top2_ce_64_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[7][64] = {
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 34, 33, 32, 31, 38, 37, 36, 35, 42, 41, 40, 39, 46, 45, 44, 43, 50, 49, 48, 47, 54, 53, 52, 51, 58, 57, 56, 55, 62, 61, 60, 59, 63},
        {0, 7, 4, 3, 2, 11, 8, 1, 6, 15, 12, 5, 10, 19, 16, 9, 14, 23, 20, 13, 18, 27, 24, 17, 22, 31, 28, 21, 26, 35, 32, 25, 30, 39, 36, 29, 34, 43, 40, 33, 38, 47, 44, 37, 42, 51, 48, 41, 46, 55, 52, 45, 50, 59, 56, 49, 54, 63, 60, 53, 58, 61, 62, 57},
        {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29, 34, 35, 32, 33, 38, 39, 36, 37, 42, 43, 40, 41, 46, 47, 44, 45, 50, 51, 48, 49, 54, 55, 52, 53, 58, 59, 56, 57, 62, 63, 60, 61},
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 34, 33, 32, 31, 38, 37, 36, 35, 42, 41, 40, 39, 46, 45, 44, 43, 50, 49, 48, 47, 54, 53, 52, 51, 58, 57, 56, 55, 62, 61, 60, 59, 63},
        {0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37, 44, 43, 42, 41, 48, 47, 46, 45, 52, 51, 50, 49, 56, 55, 54, 53, 60, 59, 58, 57, 61, 63, 62},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 32, 33, 30, 31, 36, 37, 34, 35, 40, 41, 38, 39, 44, 45, 42, 43, 48, 49, 46, 47, 52, 53, 50, 51, 56, 57, 54, 55, 60, 61, 58, 59, 62, 63},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31, 34, 33, 36, 35, 38, 37, 40, 39, 42, 41, 44, 43, 46, 45, 48, 47, 50, 49, 52, 51, 54, 53, 56, 55, 58, 57, 60, 59, 62, 61, 63}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 7; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top2_ce_64_L8(T v[64]) {
    static constexpr uint8_t kPartner[7][64] = {
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 34, 33, 32, 31, 38, 37, 36, 35, 42, 41, 40, 39, 46, 45, 44, 43, 50, 49, 48, 47, 54, 53, 52, 51, 58, 57, 56, 55, 62, 61, 60, 59, 63},
        {0, 7, 4, 3, 2, 11, 8, 1, 6, 15, 12, 5, 10, 19, 16, 9, 14, 23, 20, 13, 18, 27, 24, 17, 22, 31, 28, 21, 26, 35, 32, 25, 30, 39, 36, 29, 34, 43, 40, 33, 38, 47, 44, 37, 42, 51, 48, 41, 46, 55, 52, 45, 50, 59, 56, 49, 54, 63, 60, 53, 58, 61, 62, 57},
        {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29, 34, 35, 32, 33, 38, 39, 36, 37, 42, 43, 40, 41, 46, 47, 44, 45, 50, 51, 48, 49, 54, 55, 52, 53, 58, 59, 56, 57, 62, 63, 60, 61},
        {1, 0, 2, 6, 5, 4, 3, 10, 9, 8, 7, 14, 13, 12, 11, 18, 17, 16, 15, 22, 21, 20, 19, 26, 25, 24, 23, 30, 29, 28, 27, 34, 33, 32, 31, 38, 37, 36, 35, 42, 41, 40, 39, 46, 45, 44, 43, 50, 49, 48, 47, 54, 53, 52, 51, 58, 57, 56, 55, 62, 61, 60, 59, 63},
        {0, 4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, 16, 15, 14, 13, 20, 19, 18, 17, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37, 44, 43, 42, 41, 48, 47, 46, 45, 52, 51, 50, 49, 56, 55, 54, 53, 60, 59, 58, 57, 61, 63, 62},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 32, 33, 30, 31, 36, 37, 34, 35, 40, 41, 38, 39, 44, 45, 42, 43, 48, 49, 46, 47, 52, 53, 50, 51, 56, 57, 54, 55, 60, 61, 58, 59, 62, 63},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31, 34, 33, 36, 35, 38, 37, 40, 39, 42, 41, 44, 43, 46, 45, 48, 47, 50, 49, 52, 51, 54, 53, 56, 55, 58, 57, 60, 59, 62, 61, 63}
    };
    for (int d = 0; d < 7; ++d) {
        T nxt[64];
        for (int i = 0; i < 64; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 64; ++i) v[i] = nxt[i];
    }
}

// SegTop2_DPX_64_L8: DPX-3, N=64, L=8, K=2, D=6 (DPX3=103, CE2=0)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top2_dpx_64_L8(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[6][64] = {
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,32,31,31,35,34,34,38,37,37,41,40,40,44,43,43,47,46,46,50,49,49,53,52,52,56,55,55,59,58,58,62,61,61},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {2,3,0,1,0,1,8,9,6,7,6,7,14,15,12,13,12,13,20,21,18,19,18,19,26,27,24,25,24,25,32,33,30,31,30,31,38,39,36,37,36,37,44,45,42,43,42,43,50,51,48,49,48,49,56,57,54,55,54,55,60,61,62,63},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11,18,19,16,17,16,17,24,25,22,23,22,23,30,31,28,29,28,29,36,37,34,35,34,35,42,43,40,41,40,41,48,49,46,47,46,47,54,55,52,53,52,53,60,61,58,59,58,59},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30,30,34,33,33,37,36,36,40,39,39,43,42,42,46,45,45,49,48,48,52,51,51,55,54,54,58,57,57,61,60,60,63},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,32,31,31,35,34,34,38,37,37,41,40,40,44,43,43,47,46,46,50,49,49,53,52,52,56,55,55,59,58,58,62,61,61}
    };
    static constexpr uint8_t kP1[6][64] = {
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,33,33,32,36,36,35,39,39,38,42,42,41,45,45,44,48,48,47,51,51,50,54,54,53,57,57,56,60,60,59,63,63,62},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {4,5,4,5,2,3,10,11,10,11,8,9,16,17,16,17,14,15,22,23,22,23,20,21,28,29,28,29,26,27,34,35,34,35,32,33,40,41,40,41,38,39,46,47,46,47,44,45,52,53,52,53,50,51,58,59,58,59,56,57,60,61,62,63},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13,20,21,20,21,18,19,26,27,26,27,24,25,32,33,32,33,30,31,38,39,38,39,36,37,44,45,44,45,42,43,50,51,50,51,48,49,56,57,56,57,54,55,62,63,62,63,60,61},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,32,32,31,35,35,34,38,38,37,41,41,40,44,44,43,47,47,46,50,50,49,53,53,52,56,56,55,59,59,58,62,62,61,63},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,33,33,32,36,36,35,39,39,38,42,42,41,45,45,44,48,48,47,51,51,50,54,54,53,57,57,56,60,60,59,63,63,62}
    };
    static constexpr uint8_t kRole[6][64] = {
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0,0,0,0},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 6; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top2_dpx_64_L8(T v[64]) {
    static constexpr uint8_t kP0[6][64] = {
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,32,31,31,35,34,34,38,37,37,41,40,40,44,43,43,47,46,46,50,49,49,53,52,52,56,55,55,59,58,58,62,61,61},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {2,3,0,1,0,1,8,9,6,7,6,7,14,15,12,13,12,13,20,21,18,19,18,19,26,27,24,25,24,25,32,33,30,31,30,31,38,39,36,37,36,37,44,45,42,43,42,43,50,51,48,49,48,49,56,57,54,55,54,55,60,61,62,63},
        {0,1,2,3,6,7,4,5,4,5,12,13,10,11,10,11,18,19,16,17,16,17,24,25,22,23,22,23,30,31,28,29,28,29,36,37,34,35,34,35,42,43,40,41,40,41,48,49,46,47,46,47,54,55,52,53,52,53,60,61,58,59,58,59},
        {1,0,0,4,3,3,7,6,6,10,9,9,13,12,12,16,15,15,19,18,18,22,21,21,25,24,24,28,27,27,31,30,30,34,33,33,37,36,36,40,39,39,43,42,42,46,45,45,49,48,48,52,51,51,55,54,54,58,57,57,61,60,60,63},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,14,13,13,17,16,16,20,19,19,23,22,22,26,25,25,29,28,28,32,31,31,35,34,34,38,37,37,41,40,40,44,43,43,47,46,46,50,49,49,53,52,52,56,55,55,59,58,58,62,61,61}
    };
    static constexpr uint8_t kP1[6][64] = {
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,33,33,32,36,36,35,39,39,38,42,42,41,45,45,44,48,48,47,51,51,50,54,54,53,57,57,56,60,60,59,63,63,62},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {4,5,4,5,2,3,10,11,10,11,8,9,16,17,16,17,14,15,22,23,22,23,20,21,28,29,28,29,26,27,34,35,34,35,32,33,40,41,40,41,38,39,46,47,46,47,44,45,52,53,52,53,50,51,58,59,58,59,56,57,60,61,62,63},
        {0,1,2,3,8,9,8,9,6,7,14,15,14,15,12,13,20,21,20,21,18,19,26,27,26,27,24,25,32,33,32,33,30,31,38,39,38,39,36,37,44,45,44,45,42,43,50,51,50,51,48,49,56,57,56,57,54,55,62,63,62,63,60,61},
        {2,2,1,5,5,4,8,8,7,11,11,10,14,14,13,17,17,16,20,20,19,23,23,22,26,26,25,29,29,28,32,32,31,35,35,34,38,38,37,41,41,40,44,44,43,47,47,46,50,50,49,53,53,52,56,56,55,59,59,58,62,62,61,63},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,15,15,14,18,18,17,21,21,20,24,24,23,27,27,26,30,30,29,33,33,32,36,36,35,39,39,38,42,42,41,45,45,44,48,48,47,51,51,50,54,54,53,57,57,56,60,60,59,63,63,62}
    };
    static constexpr uint8_t kRole[6][64] = {
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,0,0,0,0},
        {0,0,0,0,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5,3,3,4,4,5,5},
        {3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5}
    };
    for (int d = 0; d < 6; ++d) {
        T nxt[64];
        for (int i = 0; i < 64; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 64; ++i) v[i] = nxt[i];
    }
}

// SegTop4_CE_64_L16: N=64, L=16, K=4, D=13, CE2=393
template <typename T = uint64_t>
SEG_RLVR_HD T seg_top4_ce_64_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kPartner[13][64] = {
        {0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11, 24, 25, 26, 27, 28, 29, 18, 19, 20, 21, 22, 23, 36, 37, 38, 39, 40, 41, 30, 31, 32, 33, 34, 35, 48, 49, 50, 51, 52, 53, 42, 43, 44, 45, 46, 47, 60, 61, 62, 63, 58, 59, 54, 55, 56, 57},
        {0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 21, 6, 7, 8, 9, 10, 11, 12, 13, 30, 31, 32, 33, 34, 35, 36, 37, 22, 23, 24, 25, 26, 27, 28, 29, 46, 47, 48, 49, 50, 51, 52, 53, 38, 39, 40, 41, 42, 43, 44, 45, 62, 63, 56, 57, 58, 59, 60, 61, 54, 55},
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 37, 36, 35, 34, 33, 32, 31, 30, 45, 44, 43, 42, 41, 40, 39, 38, 53, 52, 51, 50, 49, 48, 47, 46, 61, 60, 59, 58, 57, 56, 55, 54, 62, 63},
        {8, 9, 10, 11, 12, 13, 6, 7, 0, 1, 2, 3, 4, 5, 22, 23, 24, 25, 26, 27, 28, 29, 14, 15, 16, 17, 18, 19, 20, 21, 38, 39, 40, 41, 42, 43, 44, 45, 30, 31, 32, 33, 34, 35, 36, 37, 54, 55, 56, 57, 58, 59, 60, 61, 46, 47, 48, 49, 50, 51, 52, 53, 62, 63},
        {0, 1, 9, 8, 7, 6, 5, 4, 3, 2, 17, 16, 15, 14, 13, 12, 11, 10, 25, 24, 23, 22, 21, 20, 19, 18, 33, 32, 31, 30, 29, 28, 27, 26, 41, 40, 39, 38, 37, 36, 35, 34, 49, 48, 47, 46, 45, 44, 43, 42, 57, 56, 55, 54, 53, 52, 51, 50, 58, 59, 63, 62, 61, 60},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 32, 33, 30, 31, 36, 37, 34, 35, 40, 41, 38, 39, 44, 45, 42, 43, 48, 49, 46, 47, 52, 53, 50, 51, 56, 57, 54, 55, 60, 61, 58, 59, 62, 63},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28, 35, 34, 33, 32, 39, 38, 37, 36, 43, 42, 41, 40, 47, 46, 45, 44, 51, 50, 49, 48, 55, 54, 53, 52, 59, 58, 57, 56, 63, 62, 61, 60},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 33, 32, 31, 30, 37, 36, 35, 34, 41, 40, 39, 38, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58, 62, 63},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28, 35, 34, 33, 32, 39, 38, 37, 36, 43, 42, 41, 40, 47, 46, 45, 44, 51, 50, 49, 48, 55, 54, 53, 52, 59, 58, 57, 56, 63, 62, 61, 60},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 32, 33, 30, 31, 36, 37, 34, 35, 40, 41, 38, 39, 44, 45, 42, 43, 48, 49, 46, 47, 52, 53, 50, 51, 56, 57, 54, 55, 60, 61, 58, 59, 62, 63},
        {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29, 34, 35, 32, 33, 38, 39, 36, 37, 42, 43, 40, 41, 46, 47, 44, 45, 50, 51, 48, 49, 54, 55, 52, 53, 58, 59, 56, 57, 62, 63, 60, 61},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30, 33, 32, 35, 34, 37, 36, 39, 38, 41, 40, 43, 42, 45, 44, 47, 46, 49, 48, 51, 50, 53, 52, 55, 54, 57, 56, 59, 58, 61, 60, 63, 62},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31, 34, 33, 36, 35, 38, 37, 40, 39, 42, 41, 44, 43, 46, 45, 48, 47, 50, 49, 52, 51, 54, 53, 56, 55, 58, 57, 60, 59, 62, 61, 63}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 13; ++d) {
        val = detail::warp_ce_idx(val, lane, static_cast<int>(kPartner[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top4_ce_64_L16(T v[64]) {
    static constexpr uint8_t kPartner[13][64] = {
        {0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 6, 7, 8, 9, 10, 11, 24, 25, 26, 27, 28, 29, 18, 19, 20, 21, 22, 23, 36, 37, 38, 39, 40, 41, 30, 31, 32, 33, 34, 35, 48, 49, 50, 51, 52, 53, 42, 43, 44, 45, 46, 47, 60, 61, 62, 63, 58, 59, 54, 55, 56, 57},
        {0, 1, 2, 3, 4, 5, 14, 15, 16, 17, 18, 19, 20, 21, 6, 7, 8, 9, 10, 11, 12, 13, 30, 31, 32, 33, 34, 35, 36, 37, 22, 23, 24, 25, 26, 27, 28, 29, 46, 47, 48, 49, 50, 51, 52, 53, 38, 39, 40, 41, 42, 43, 44, 45, 62, 63, 56, 57, 58, 59, 60, 61, 54, 55},
        {3, 2, 1, 0, 4, 5, 13, 12, 11, 10, 9, 8, 7, 6, 21, 20, 19, 18, 17, 16, 15, 14, 29, 28, 27, 26, 25, 24, 23, 22, 37, 36, 35, 34, 33, 32, 31, 30, 45, 44, 43, 42, 41, 40, 39, 38, 53, 52, 51, 50, 49, 48, 47, 46, 61, 60, 59, 58, 57, 56, 55, 54, 62, 63},
        {8, 9, 10, 11, 12, 13, 6, 7, 0, 1, 2, 3, 4, 5, 22, 23, 24, 25, 26, 27, 28, 29, 14, 15, 16, 17, 18, 19, 20, 21, 38, 39, 40, 41, 42, 43, 44, 45, 30, 31, 32, 33, 34, 35, 36, 37, 54, 55, 56, 57, 58, 59, 60, 61, 46, 47, 48, 49, 50, 51, 52, 53, 62, 63},
        {0, 1, 9, 8, 7, 6, 5, 4, 3, 2, 17, 16, 15, 14, 13, 12, 11, 10, 25, 24, 23, 22, 21, 20, 19, 18, 33, 32, 31, 30, 29, 28, 27, 26, 41, 40, 39, 38, 37, 36, 35, 34, 49, 48, 47, 46, 45, 44, 43, 42, 57, 56, 55, 54, 53, 52, 51, 50, 58, 59, 63, 62, 61, 60},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 32, 33, 30, 31, 36, 37, 34, 35, 40, 41, 38, 39, 44, 45, 42, 43, 48, 49, 46, 47, 52, 53, 50, 51, 56, 57, 54, 55, 60, 61, 58, 59, 62, 63},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28, 35, 34, 33, 32, 39, 38, 37, 36, 43, 42, 41, 40, 47, 46, 45, 44, 51, 50, 49, 48, 55, 54, 53, 52, 59, 58, 57, 56, 63, 62, 61, 60},
        {0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14, 21, 20, 19, 18, 25, 24, 23, 22, 29, 28, 27, 26, 33, 32, 31, 30, 37, 36, 35, 34, 41, 40, 39, 38, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58, 62, 63},
        {3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16, 23, 22, 21, 20, 27, 26, 25, 24, 31, 30, 29, 28, 35, 34, 33, 32, 39, 38, 37, 36, 43, 42, 41, 40, 47, 46, 45, 44, 51, 50, 49, 48, 55, 54, 53, 52, 59, 58, 57, 56, 63, 62, 61, 60},
        {0, 1, 4, 5, 2, 3, 8, 9, 6, 7, 12, 13, 10, 11, 16, 17, 14, 15, 20, 21, 18, 19, 24, 25, 22, 23, 28, 29, 26, 27, 32, 33, 30, 31, 36, 37, 34, 35, 40, 41, 38, 39, 44, 45, 42, 43, 48, 49, 46, 47, 52, 53, 50, 51, 56, 57, 54, 55, 60, 61, 58, 59, 62, 63},
        {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20, 21, 26, 27, 24, 25, 30, 31, 28, 29, 34, 35, 32, 33, 38, 39, 36, 37, 42, 43, 40, 41, 46, 47, 44, 45, 50, 51, 48, 49, 54, 55, 52, 53, 58, 59, 56, 57, 62, 63, 60, 61},
        {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16, 19, 18, 21, 20, 23, 22, 25, 24, 27, 26, 29, 28, 31, 30, 33, 32, 35, 34, 37, 36, 39, 38, 41, 40, 43, 42, 45, 44, 47, 46, 49, 48, 51, 50, 53, 52, 55, 54, 57, 56, 59, 58, 61, 60, 63, 62},
        {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31, 34, 33, 36, 35, 38, 37, 40, 39, 42, 41, 44, 43, 46, 45, 48, 47, 50, 49, 52, 51, 54, 53, 56, 55, 58, 57, 60, 59, 62, 61, 63}
    };
    for (int d = 0; d < 13; ++d) {
        T nxt[64];
        for (int i = 0; i < 64; ++i) {
            int p = static_cast<int>(kPartner[d][i]);
            if (p == i) nxt[i] = v[i];
            else nxt[i] = (i < p) ? ((v[i] < v[p]) ? v[i] : v[p]) : ((v[i] > v[p]) ? v[i] : v[p]);
        }
        for (int i = 0; i < 64; ++i) v[i] = nxt[i];
    }
}

// SegTop4_DPX_64_L16: DPX-3, N=64, L=16, K=4, D=15 (DPX3=154, CE2=102)
template <typename T = uint32_t>
SEG_RLVR_HD T seg_top4_dpx_64_L16(T val, int lane, unsigned mask = 0xFFFFFFFFu) {
    static constexpr uint8_t kP0[15][64] = {
        {1,0,3,2,2,6,5,5,9,8,11,10,10,14,13,13,17,16,19,18,18,22,21,21,25,24,27,26,26,30,29,29,33,32,35,34,34,38,37,37,41,40,43,42,42,46,45,45,49,48,51,50,50,54,53,53,57,56,59,58,58,62,61,61},
        {2,3,0,1,7,0,1,4,10,11,8,9,15,8,9,12,18,19,16,17,23,16,17,20,26,27,24,25,31,24,25,28,34,35,32,33,39,32,33,36,42,43,40,41,47,40,41,44,50,51,48,49,55,48,49,52,58,59,56,57,63,56,57,60},
        {0,1,2,4,3,3,6,7,8,9,10,12,11,11,14,15,16,17,18,20,19,19,22,23,24,25,26,28,27,27,30,31,32,33,34,36,35,35,38,39,40,41,42,44,43,43,46,47,48,49,50,52,51,51,54,55,56,57,58,60,59,59,62,63},
        {0,2,1,1,4,6,5,5,8,10,9,9,12,14,13,13,16,18,17,17,20,22,21,21,24,26,25,25,28,30,29,29,32,34,33,33,36,38,37,37,40,42,41,41,44,46,45,45,48,50,49,49,52,54,53,53,56,58,57,57,60,62,61,61},
        {11,10,9,8,4,15,14,13,3,2,1,0,12,7,6,5,27,26,25,24,20,31,30,29,19,18,17,16,28,23,22,21,43,42,41,40,36,47,46,45,35,34,33,32,44,39,38,37,59,58,57,56,52,63,62,61,51,50,49,48,60,55,54,53},
        {3,1,2,0,7,9,8,4,6,5,4,6,5,14,13,13,19,17,18,16,23,25,24,20,22,21,20,22,21,30,29,29,35,33,34,32,39,41,40,36,38,37,36,38,37,46,45,45,51,49,50,48,55,57,56,52,54,53,52,54,53,62,61,61},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,13,14,15,16,18,17,17,21,20,20,24,23,23,27,26,26,29,30,31,32,34,33,33,37,36,36,40,39,39,43,42,42,45,46,47,48,50,49,49,53,52,52,56,55,55,59,58,58,61,62,63},
        {17,16,18,3,4,5,20,19,21,9,25,11,23,31,24,29,1,0,2,7,6,8,22,12,14,10,26,27,28,15,8,13,49,48,50,35,36,37,52,51,53,41,57,43,55,63,56,61,33,32,34,39,38,40,54,44,46,42,58,59,60,47,40,45},
        {0,1,2,12,13,14,6,7,8,17,16,18,3,4,5,20,10,9,11,28,15,21,4,23,30,25,9,11,19,29,24,31,32,33,34,44,45,46,38,39,40,49,48,50,35,36,37,52,42,41,43,60,47,53,36,55,62,57,41,43,51,61,56,63},
        {0,1,2,6,7,8,3,4,5,3,4,5,15,16,18,12,13,12,14,13,23,14,25,20,27,22,20,24,22,29,30,31,32,33,34,38,39,40,35,36,37,35,36,37,47,48,50,44,45,44,46,45,55,46,57,52,59,54,52,56,54,61,62,63},
        {1,0,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29,33,32,35,34,34,38,37,37,41,40,40,44,43,43,47,46,46,50,49,49,53,52,52,56,55,55,59,58,58,62,61,61},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,33,32,34,19,20,21,36,35,37,25,41,27,39,47,40,45,17,16,18,23,22,24,38,28,30,26,42,43,44,31,24,29,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,28,29,30,22,23,24,33,32,34,19,20,21,36,26,25,27,44,31,37,20,39,46,41,25,27,35,45,40,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,22,23,24,19,20,21,19,20,21,31,32,34,28,29,28,30,29,39,30,41,36,43,38,36,40,38,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,16,19,18,18,22,21,21,25,24,24,28,27,27,31,30,30,34,33,33,37,36,36,40,39,39,43,42,42,46,45,45,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}
    };
    static constexpr uint8_t kP1[15][64] = {
        {0,1,4,4,3,7,7,6,8,9,12,12,11,15,15,14,16,17,20,20,19,23,23,22,24,25,28,28,27,31,31,30,32,33,36,36,35,39,39,38,40,41,44,44,43,47,47,46,48,49,52,52,51,55,55,54,56,57,60,60,59,63,63,62},
        {5,6,5,6,4,2,3,7,13,14,13,14,12,10,11,15,21,22,21,22,20,18,19,23,29,30,29,30,28,26,27,31,37,38,37,38,36,34,35,39,45,46,45,46,44,42,43,47,53,54,53,54,52,50,51,55,61,62,61,62,60,58,59,63},
        {0,1,2,5,5,4,6,7,8,9,10,13,13,12,14,15,16,17,18,21,21,20,22,23,24,25,26,29,29,28,30,31,32,33,34,37,37,36,38,39,40,41,42,45,45,44,46,47,48,49,50,53,53,52,54,55,56,57,58,61,61,60,62,63},
        {0,3,3,2,4,7,7,6,8,11,11,10,12,15,15,14,16,19,19,18,20,23,23,22,24,27,27,26,28,31,31,30,32,35,35,34,36,39,39,38,40,43,43,42,44,47,47,46,48,51,51,50,52,55,55,54,56,59,59,58,60,63,63,62},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,10,12,11,10,11,12,7,8,9,15,15,14,16,17,18,19,26,28,27,26,27,28,23,24,25,31,31,30,32,33,34,35,42,44,43,42,43,44,39,40,41,47,47,46,48,49,50,51,58,60,59,58,59,60,55,56,57,63,63,62},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,13,14,15,16,19,19,18,22,22,21,25,25,24,28,28,27,29,30,31,32,35,35,34,38,38,37,41,41,40,44,44,43,45,46,47,48,51,51,50,54,54,53,57,57,56,60,60,59,61,62,63},
        {0,1,2,3,4,5,6,7,30,9,10,11,12,13,14,15,16,17,18,19,20,30,22,23,24,25,26,27,28,29,21,31,32,33,34,35,36,37,38,39,62,41,42,43,44,45,46,47,48,49,50,51,52,62,54,55,56,57,58,59,60,61,53,63},
        {0,1,2,3,22,5,6,7,8,26,10,27,12,22,14,15,16,26,27,19,20,21,13,23,24,25,17,18,28,29,30,31,32,33,34,35,54,37,38,39,40,58,42,59,44,54,46,47,48,58,59,51,52,53,45,55,56,57,49,50,60,61,62,63},
        {0,1,2,9,10,11,9,10,11,6,7,8,17,19,21,17,19,15,21,16,26,18,28,26,24,28,23,27,25,29,30,31,32,33,34,41,42,43,41,42,43,38,39,40,49,51,53,49,51,47,53,48,58,50,60,58,56,60,55,59,57,61,62,63},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30,32,33,36,36,35,39,39,38,42,42,41,45,45,44,48,48,47,51,51,50,54,54,53,57,57,56,60,60,59,63,63,62},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,46,25,26,27,28,29,30,31,32,33,34,35,36,46,38,39,40,41,42,43,44,45,37,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,38,21,22,23,24,42,26,43,28,38,30,31,32,42,43,35,36,37,29,39,40,41,33,34,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,25,26,27,25,26,27,22,23,24,33,35,37,33,35,31,37,32,42,34,44,42,40,44,39,43,41,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,20,20,19,23,23,22,26,26,25,29,29,28,32,32,31,35,35,34,38,38,37,41,41,40,44,44,43,47,47,46,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}
    };
    static constexpr uint8_t kRole[15][64] = {
        {1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5},
        {3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2},
        {0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0},
        {0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5},
        {1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2,1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2,1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2,1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2},
        {1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5,1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5,1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5,1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0},
        {1,1,1,0,0,0,1,1,3,0,1,0,1,1,1,1,2,2,2,2,2,4,0,2,2,2,0,0,0,2,5,2,1,1,1,0,0,0,1,1,3,0,1,0,1,1,1,1,2,2,2,2,2,4,0,2,2,2,0,0,0,2,5,2},
        {0,0,0,1,3,1,0,0,0,3,1,3,2,4,2,1,2,4,4,1,2,0,5,0,1,0,5,5,2,0,2,0,0,0,0,1,3,1,0,0,0,3,1,3,2,4,2,1,2,4,4,1,2,0,5,0,1,0,5,5,2,0,2,0},
        {0,0,0,3,3,3,4,4,4,5,5,5,3,3,3,4,4,5,4,5,3,5,3,4,1,4,5,2,5,0,0,0,0,0,0,3,3,3,4,4,4,5,5,5,3,3,3,4,4,5,4,5,3,5,3,4,1,4,5,2,5,0,0,0},
        {1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,1,1,3,0,1,0,1,1,1,1,2,2,2,2,2,4,0,2,2,2,0,0,0,2,5,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,3,1,0,0,0,3,1,3,2,4,2,1,2,4,4,1,2,0,5,0,1,0,5,5,2,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,3,3,4,4,4,5,5,5,3,3,3,4,4,5,4,5,3,5,3,4,1,4,5,2,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}
    };
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int d = 0; d < 15; ++d) {
        val = detail::warp_dpx3_step(val, static_cast<int>(kP0[d][lane]), static_cast<int>(kP1[d][lane]), static_cast<int>(kRole[d][lane]), mask);
    }
    return val;
}

template <typename T>
inline void host_sim_seg_top4_dpx_64_L16(T v[64]) {
    static constexpr uint8_t kP0[15][64] = {
        {1,0,3,2,2,6,5,5,9,8,11,10,10,14,13,13,17,16,19,18,18,22,21,21,25,24,27,26,26,30,29,29,33,32,35,34,34,38,37,37,41,40,43,42,42,46,45,45,49,48,51,50,50,54,53,53,57,56,59,58,58,62,61,61},
        {2,3,0,1,7,0,1,4,10,11,8,9,15,8,9,12,18,19,16,17,23,16,17,20,26,27,24,25,31,24,25,28,34,35,32,33,39,32,33,36,42,43,40,41,47,40,41,44,50,51,48,49,55,48,49,52,58,59,56,57,63,56,57,60},
        {0,1,2,4,3,3,6,7,8,9,10,12,11,11,14,15,16,17,18,20,19,19,22,23,24,25,26,28,27,27,30,31,32,33,34,36,35,35,38,39,40,41,42,44,43,43,46,47,48,49,50,52,51,51,54,55,56,57,58,60,59,59,62,63},
        {0,2,1,1,4,6,5,5,8,10,9,9,12,14,13,13,16,18,17,17,20,22,21,21,24,26,25,25,28,30,29,29,32,34,33,33,36,38,37,37,40,42,41,41,44,46,45,45,48,50,49,49,52,54,53,53,56,58,57,57,60,62,61,61},
        {11,10,9,8,4,15,14,13,3,2,1,0,12,7,6,5,27,26,25,24,20,31,30,29,19,18,17,16,28,23,22,21,43,42,41,40,36,47,46,45,35,34,33,32,44,39,38,37,59,58,57,56,52,63,62,61,51,50,49,48,60,55,54,53},
        {3,1,2,0,7,9,8,4,6,5,4,6,5,14,13,13,19,17,18,16,23,25,24,20,22,21,20,22,21,30,29,29,35,33,34,32,39,41,40,36,38,37,36,38,37,46,45,45,51,49,50,48,55,57,56,52,54,53,52,54,53,62,61,61},
        {0,2,1,1,5,4,4,8,7,7,11,10,10,13,14,15,16,18,17,17,21,20,20,24,23,23,27,26,26,29,30,31,32,34,33,33,37,36,36,40,39,39,43,42,42,45,46,47,48,50,49,49,53,52,52,56,55,55,59,58,58,61,62,63},
        {17,16,18,3,4,5,20,19,21,9,25,11,23,31,24,29,1,0,2,7,6,8,22,12,14,10,26,27,28,15,8,13,49,48,50,35,36,37,52,51,53,41,57,43,55,63,56,61,33,32,34,39,38,40,54,44,46,42,58,59,60,47,40,45},
        {0,1,2,12,13,14,6,7,8,17,16,18,3,4,5,20,10,9,11,28,15,21,4,23,30,25,9,11,19,29,24,31,32,33,34,44,45,46,38,39,40,49,48,50,35,36,37,52,42,41,43,60,47,53,36,55,62,57,41,43,51,61,56,63},
        {0,1,2,6,7,8,3,4,5,3,4,5,15,16,18,12,13,12,14,13,23,14,25,20,27,22,20,24,22,29,30,31,32,33,34,38,39,40,35,36,37,35,36,37,47,48,50,44,45,44,46,45,55,46,57,52,59,54,52,56,54,61,62,63},
        {1,0,3,2,2,6,5,5,9,8,8,12,11,11,15,14,14,18,17,17,21,20,20,24,23,23,27,26,26,30,29,29,33,32,35,34,34,38,37,37,41,40,40,44,43,43,47,46,46,50,49,49,53,52,52,56,55,55,59,58,58,62,61,61},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,33,32,34,19,20,21,36,35,37,25,41,27,39,47,40,45,17,16,18,23,22,24,38,28,30,26,42,43,44,31,24,29,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,28,29,30,22,23,24,33,32,34,19,20,21,36,26,25,27,44,31,37,20,39,46,41,25,27,35,45,40,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,22,23,24,19,20,21,19,20,21,31,32,34,28,29,28,30,29,39,30,41,36,43,38,36,40,38,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,17,16,19,18,18,22,21,21,25,24,24,28,27,27,31,30,30,34,33,33,37,36,36,40,39,39,43,42,42,46,45,45,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}
    };
    static constexpr uint8_t kP1[15][64] = {
        {0,1,4,4,3,7,7,6,8,9,12,12,11,15,15,14,16,17,20,20,19,23,23,22,24,25,28,28,27,31,31,30,32,33,36,36,35,39,39,38,40,41,44,44,43,47,47,46,48,49,52,52,51,55,55,54,56,57,60,60,59,63,63,62},
        {5,6,5,6,4,2,3,7,13,14,13,14,12,10,11,15,21,22,21,22,20,18,19,23,29,30,29,30,28,26,27,31,37,38,37,38,36,34,35,39,45,46,45,46,44,42,43,47,53,54,53,54,52,50,51,55,61,62,61,62,60,58,59,63},
        {0,1,2,5,5,4,6,7,8,9,10,13,13,12,14,15,16,17,18,21,21,20,22,23,24,25,26,29,29,28,30,31,32,33,34,37,37,36,38,39,40,41,42,45,45,44,46,47,48,49,50,53,53,52,54,55,56,57,58,61,61,60,62,63},
        {0,3,3,2,4,7,7,6,8,11,11,10,12,15,15,14,16,19,19,18,20,23,23,22,24,27,27,26,28,31,31,30,32,35,35,34,36,39,39,38,40,43,43,42,44,47,47,46,48,51,51,50,52,55,55,54,56,59,59,58,60,63,63,62},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,10,12,11,10,11,12,7,8,9,15,15,14,16,17,18,19,26,28,27,26,27,28,23,24,25,31,31,30,32,33,34,35,42,44,43,42,43,44,39,40,41,47,47,46,48,49,50,51,58,60,59,58,59,60,55,56,57,63,63,62},
        {0,3,3,2,6,6,5,9,9,8,12,12,11,13,14,15,16,19,19,18,22,22,21,25,25,24,28,28,27,29,30,31,32,35,35,34,38,38,37,41,41,40,44,44,43,45,46,47,48,51,51,50,54,54,53,57,57,56,60,60,59,61,62,63},
        {0,1,2,3,4,5,6,7,30,9,10,11,12,13,14,15,16,17,18,19,20,30,22,23,24,25,26,27,28,29,21,31,32,33,34,35,36,37,38,39,62,41,42,43,44,45,46,47,48,49,50,51,52,62,54,55,56,57,58,59,60,61,53,63},
        {0,1,2,3,22,5,6,7,8,26,10,27,12,22,14,15,16,26,27,19,20,21,13,23,24,25,17,18,28,29,30,31,32,33,34,35,54,37,38,39,40,58,42,59,44,54,46,47,48,58,59,51,52,53,45,55,56,57,49,50,60,61,62,63},
        {0,1,2,9,10,11,9,10,11,6,7,8,17,19,21,17,19,15,21,16,26,18,28,26,24,28,23,27,25,29,30,31,32,33,34,41,42,43,41,42,43,38,39,40,49,51,53,49,51,47,53,48,58,50,60,58,56,60,55,59,57,61,62,63},
        {0,1,4,4,3,7,7,6,10,10,9,13,13,12,16,16,15,19,19,18,22,22,21,25,25,24,28,28,27,31,31,30,32,33,36,36,35,39,39,38,42,42,41,45,45,44,48,48,47,51,51,50,54,54,53,57,57,56,60,60,59,63,63,62},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,46,25,26,27,28,29,30,31,32,33,34,35,36,46,38,39,40,41,42,43,44,45,37,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,38,21,22,23,24,42,26,43,28,38,30,31,32,42,43,35,36,37,29,39,40,41,33,34,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,25,26,27,25,26,27,22,23,24,33,35,37,33,35,31,37,32,42,34,44,42,40,44,39,43,41,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63},
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,20,20,19,23,23,22,26,26,25,29,29,28,32,32,31,35,35,34,38,38,37,41,41,40,44,44,43,47,47,46,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63}
    };
    static constexpr uint8_t kRole[15][64] = {
        {1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5,1,2,3,4,5,3,4,5},
        {3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2,3,3,4,4,1,5,5,2},
        {0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0,0,0,0,3,4,5,0,0},
        {0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5,0,3,4,5},
        {1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2,1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2,1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2,1,1,1,1,0,1,1,1,2,2,2,2,0,2,2,2},
        {1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5,1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5,1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5,1,0,0,2,3,3,3,4,4,4,5,5,5,3,4,5},
        {0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0},
        {1,1,1,0,0,0,1,1,3,0,1,0,1,1,1,1,2,2,2,2,2,4,0,2,2,2,0,0,0,2,5,2,1,1,1,0,0,0,1,1,3,0,1,0,1,1,1,1,2,2,2,2,2,4,0,2,2,2,0,0,0,2,5,2},
        {0,0,0,1,3,1,0,0,0,3,1,3,2,4,2,1,2,4,4,1,2,0,5,0,1,0,5,5,2,0,2,0,0,0,0,1,3,1,0,0,0,3,1,3,2,4,2,1,2,4,4,1,2,0,5,0,1,0,5,5,2,0,2,0},
        {0,0,0,3,3,3,4,4,4,5,5,5,3,3,3,4,4,5,4,5,3,5,3,4,1,4,5,2,5,0,0,0,0,0,0,3,3,3,4,4,4,5,5,5,3,3,3,4,4,5,4,5,3,5,3,4,1,4,5,2,5,0,0,0},
        {1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,0,0,0,1,1,3,0,1,0,1,1,1,1,2,2,2,2,2,4,0,2,2,2,0,0,0,2,5,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,3,1,0,0,0,3,1,3,2,4,2,1,2,4,4,1,2,0,5,0,1,0,5,5,2,0,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,3,3,4,4,4,5,5,5,3,3,3,4,4,5,4,5,3,5,3,4,1,4,5,2,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
        {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,3,4,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0}
    };
    for (int d = 0; d < 15; ++d) {
        T nxt[64];
        for (int i = 0; i < 64; ++i) {
            T a = v[i], b = v[kP0[d][i]], c = v[kP1[d][i]];
            int r = static_cast<int>(kRole[d][i]);
            if (r == 0) nxt[i] = a;
            else if (r == 1) nxt[i] = (a < b) ? a : b;
            else if (r == 2) nxt[i] = (a > b) ? a : b;
            else if (r == 3) nxt[i] = detail::dpx_min3(a, b, c);
            else if (r == 4) nxt[i] = detail::dpx_med3(a, b, c);
            else nxt[i] = detail::dpx_max3(a, b, c);
        }
        for (int i = 0; i < 64; ++i) v[i] = nxt[i];
    }
}

// ============================================================================
// 3. RLVR ThresholdNet(N, K) & GRPO Winsor Primitives (DPX-3 / AMD v_med3_f32)
// ============================================================================

// Select_2_of_8 (25.0%, DPX-3 exact depth-optimal D=3)
SEG_RLVR_HD float rlvr_select_2_of_8_dpx3(const float in[8]) {
    KeyT k[8];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 8; ++i) k[i] = canonicalize_key(in[i]);
    dpx_maxmed3_desc(k[3], k[1], k[3], k[1], k[2]); dpx_maxmed3_desc(k[0], k[4], k[0], k[4], k[5]); dpx_sort2_desc(k[6], k[7]);
    k[0] = dpx_med3(k[3], k[0], k[6]); k[1] = dpx_max3(k[1], k[4], k[7]); k[0] = dpx_max2(k[0], k[1]);
    return key_to_float(k[0]);
}

// Select_3_of_12 (25.0%, DPX-3 exact depth-optimal)
SEG_RLVR_HD float rlvr_select_3_of_12_dpx3(const float in[12]) {
    KeyT k[12];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 12; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[10], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort3_desc(k[6], k[7], k[8]); dpx_sort3_desc(k[9], k[0], k[11]);
    dpx_sort3_desc(k[10], k[3], k[6]); dpx_maxmed3_desc(k[1], k[5], k[1], k[5], k[9]);
    k[2] = dpx_max3(k[2], k[4], k[7]); k[0] = dpx_med3(k[10], k[0], k[11]); k[2] = dpx_med3(k[1], k[2], k[3]); k[5] = dpx_max3(k[5], k[6], k[8]);
    k[0] = dpx_max3(k[0], k[2], k[5]);
    return key_to_float(k[0]);
}

// Select_2_of_16 (12.5%, DPX-3 exact depth-optimal D=4)
SEG_RLVR_HD float rlvr_select_2_of_16_dpx3(const float in[16]) {
    KeyT k[16];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 16; ++i) k[i] = canonicalize_key(in[i]);
    dpx_maxmed3_desc(k[9], k[1], k[9], k[1], k[2]); dpx_maxmed3_desc(k[3], k[4], k[3], k[4], k[5]); dpx_maxmed3_desc(k[6], k[7], k[6], k[7], k[8]); dpx_maxmed3_desc(k[0], k[10], k[0], k[10], k[11]);
    dpx_maxmed3_desc(k[12], k[13], k[12], k[13], k[14]); dpx_maxmed3_desc(k[9], k[3], k[9], k[3], k[6]); dpx_maxmed3_desc(k[0], k[12], k[0], k[12], k[15]);
    k[1] = dpx_max3(k[1], k[4], k[7]); k[10] = dpx_max2(k[10], k[13]); k[0] = dpx_min2(k[9], k[0]); k[3] = dpx_max3(k[3], k[12], k[1]);
    k[0] = dpx_max3(k[0], k[3], k[10]);
    return key_to_float(k[0]);
}

// Select_5_of_24 (20.8%, DPX-3, 2^24 UNSAT)
SEG_RLVR_HD float rlvr_select_5_of_24_dpx3(const float in[24]) {
    KeyT k[24];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 24; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[3], k[1], k[2]); dpx_sort3_desc(k[0], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort2_desc(k[3], k[0]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_maxmed3_desc(k[2], k[5], k[2], k[5], k[7]);
    dpx_sort2_desc(k[8], k[11]); dpx_sort3_desc(k[9], k[12], k[14]); dpx_maxmed3_desc(k[10], k[13], k[10], k[13], k[15]); dpx_sort2_desc(k[16], k[19]);
    dpx_sort3_desc(k[17], k[20], k[22]); dpx_maxmed3_desc(k[18], k[21], k[18], k[21], k[23]); dpx_sort3_desc(k[2], k[0], k[4]); dpx_sort3_desc(k[10], k[11], k[12]);
    dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[3], k[1], k[2]);
    k[4] = dpx_max3(k[4], k[5], k[6]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    k[12] = dpx_max3(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    k[20] = dpx_max3(k[20], k[21], k[22]); k[3] = dpx_max3(k[3], k[12], k[20]); k[9] = dpx_med3(k[1], k[9], k[17]);
    dpx_medmin3_desc(k[8], k[16], k[2], k[8], k[16]); dpx_maxmed3_desc(k[0], k[10], k[0], k[10], k[18]);
    k[4] = dpx_max3(k[4], k[11], k[19]); k[4] = dpx_med3(k[3], k[4], k[8]); k[0] = dpx_max3(k[0], k[10], k[16]); k[0] = dpx_med3(k[4], k[0], k[9]);
    return key_to_float(k[0]);
}

// Select_3_of_32 (9.4%, DPX-3, 2^32 UNSAT)
SEG_RLVR_HD float rlvr_select_3_of_32_dpx3(const float in[32]) {
    KeyT k[32];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 32; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[2], k[1], k[0]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort2_desc(k[2], k[3]); dpx_maxmed3_desc(k[1], k[4], k[1], k[4], k[6]);
    k[0] = dpx_max3(k[0], k[5], k[7]);
    dpx_sort2_desc(k[8], k[11]); dpx_maxmed3_desc(k[9], k[12], k[9], k[12], k[14]);
    k[10] = dpx_max3(k[10], k[13], k[15]);
    dpx_sort2_desc(k[16], k[19]); dpx_maxmed3_desc(k[17], k[20], k[17], k[20], k[22]);
    k[18] = dpx_max3(k[18], k[21], k[23]);
    dpx_sort2_desc(k[24], k[27]); dpx_maxmed3_desc(k[25], k[28], k[25], k[28], k[30]);
    k[26] = dpx_max3(k[26], k[29], k[31]); k[0] = dpx_max3(k[0], k[3], k[4]); k[10] = dpx_max3(k[10], k[11], k[12]); k[18] = dpx_max3(k[18], k[19], k[20]);
    k[26] = dpx_max3(k[26], k[27], k[28]);
    dpx_sort3_desc(k[2], k[1], k[0]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[24], k[25], k[26]);
    k[2] = dpx_max2(k[2], k[10]); k[1] = dpx_max2(k[1], k[9]); k[0] = dpx_max2(k[0], k[8]); k[16] = dpx_max2(k[16], k[26]);
    k[17] = dpx_max2(k[17], k[25]); k[18] = dpx_max2(k[18], k[24]);
    dpx_sort3_desc(k[2], k[1], k[0]); dpx_sort3_desc(k[16], k[17], k[18]);
    k[2] = dpx_max2(k[2], k[18]); k[1] = dpx_max2(k[1], k[17]); k[0] = dpx_max2(k[0], k[16]); k[0] = dpx_min3(k[2], k[1], k[0]);
    return key_to_float(k[0]);
}

// Select_4_of_32 (12.5%, DPX-3, 2^32 UNSAT)
SEG_RLVR_HD float rlvr_select_4_of_32_dpx3(const float in[32]) {
    KeyT k[32];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 32; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[3], k[1], k[2]); dpx_sort3_desc(k[0], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort2_desc(k[3], k[0]); dpx_maxmed3_desc(k[1], k[4], k[1], k[4], k[6]);
    k[2] = dpx_max3(k[2], k[5], k[7]);
    dpx_sort2_desc(k[8], k[11]); dpx_maxmed3_desc(k[9], k[12], k[9], k[12], k[14]);
    k[10] = dpx_max3(k[10], k[13], k[15]);
    dpx_sort2_desc(k[16], k[19]); dpx_maxmed3_desc(k[17], k[20], k[17], k[20], k[22]);
    k[18] = dpx_max3(k[18], k[21], k[23]);
    dpx_sort2_desc(k[24], k[27]); dpx_maxmed3_desc(k[25], k[28], k[25], k[28], k[30]);
    k[26] = dpx_max3(k[26], k[29], k[31]);
    dpx_maxmed3_desc(k[2], k[0], k[2], k[0], k[4]); dpx_maxmed3_desc(k[10], k[11], k[10], k[11], k[12]); dpx_maxmed3_desc(k[18], k[19], k[18], k[19], k[20]); dpx_maxmed3_desc(k[26], k[27], k[26], k[27], k[28]);
    dpx_sort3_desc(k[3], k[1], k[2]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[24], k[25], k[26]);
    k[3] = dpx_max2(k[3], k[11]); k[1] = dpx_max2(k[1], k[10]); k[2] = dpx_max2(k[2], k[9]); k[0] = dpx_max2(k[0], k[8]);
    k[16] = dpx_max2(k[16], k[27]); k[17] = dpx_max2(k[17], k[26]); k[18] = dpx_max2(k[18], k[25]); k[19] = dpx_max2(k[19], k[24]);
    dpx_sort2_desc(k[3], k[2]); dpx_sort2_desc(k[1], k[0]); dpx_sort2_desc(k[16], k[18]); dpx_sort2_desc(k[17], k[19]);
    dpx_sort2_desc(k[3], k[1]); dpx_sort2_desc(k[2], k[0]); dpx_sort2_desc(k[16], k[17]); dpx_sort2_desc(k[18], k[19]);
    k[3] = dpx_max2(k[3], k[19]); k[1] = dpx_max2(k[1], k[18]); k[2] = dpx_max2(k[2], k[17]); k[0] = dpx_max2(k[0], k[16]);
    k[2] = dpx_min3(k[3], k[1], k[2]); k[0] = dpx_min2(k[2], k[0]);
    return key_to_float(k[0]);
}

// Select_6_of_64 (9.4%, DPX-3, 2^64 UNSAT)
SEG_RLVR_HD float rlvr_select_6_of_64_dpx3(const float in[64]) {
    KeyT k[64];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 64; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[5], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[0]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort2_desc(k[38], k[39]); dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]); dpx_sort2_desc(k[46], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[59], k[60], k[61]); dpx_sort2_desc(k[62], k[63]);
    dpx_sort2_desc(k[5], k[3]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_maxmed3_desc(k[2], k[0], k[2], k[0], k[7]); dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]); dpx_maxmed3_desc(k[10], k[13], k[10], k[13], k[15]); dpx_sort2_desc(k[16], k[19]); dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_maxmed3_desc(k[18], k[21], k[18], k[21], k[23]); dpx_sort2_desc(k[24], k[27]); dpx_sort3_desc(k[25], k[28], k[30]); dpx_maxmed3_desc(k[26], k[29], k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]); dpx_sort3_desc(k[33], k[36], k[38]); dpx_maxmed3_desc(k[34], k[37], k[34], k[37], k[39]); dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]); dpx_maxmed3_desc(k[42], k[45], k[42], k[45], k[47]); dpx_sort2_desc(k[48], k[51]); dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_maxmed3_desc(k[50], k[53], k[50], k[53], k[55]); dpx_sort2_desc(k[56], k[59]); dpx_sort3_desc(k[57], k[60], k[62]); dpx_maxmed3_desc(k[58], k[61], k[58], k[61], k[63]);
    dpx_sort3_desc(k[2], k[3], k[4]); dpx_sort3_desc(k[10], k[11], k[12]); dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]); dpx_sort3_desc(k[42], k[43], k[44]); dpx_sort3_desc(k[50], k[51], k[52]); dpx_sort3_desc(k[58], k[59], k[60]);
    dpx_sort3_desc(k[5], k[1], k[2]); dpx_maxmed3_desc(k[4], k[0], k[4], k[0], k[6]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_maxmed3_desc(k[12], k[13], k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_maxmed3_desc(k[20], k[21], k[20], k[21], k[22]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_maxmed3_desc(k[28], k[29], k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_maxmed3_desc(k[36], k[37], k[36], k[37], k[38]); dpx_sort3_desc(k[40], k[41], k[42]); dpx_maxmed3_desc(k[44], k[45], k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_maxmed3_desc(k[52], k[53], k[52], k[53], k[54]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_maxmed3_desc(k[60], k[61], k[60], k[61], k[62]);
    k[5] = dpx_max2(k[5], k[13]); k[1] = dpx_max2(k[1], k[12]); k[2] = dpx_max2(k[2], k[11]); k[3] = dpx_max2(k[3], k[10]);
    k[4] = dpx_max2(k[4], k[9]); k[0] = dpx_max2(k[0], k[8]); k[16] = dpx_max2(k[16], k[29]); k[17] = dpx_max2(k[17], k[28]);
    k[18] = dpx_max2(k[18], k[27]); k[19] = dpx_max2(k[19], k[26]); k[20] = dpx_max2(k[20], k[25]); k[21] = dpx_max2(k[21], k[24]);
    k[32] = dpx_max2(k[32], k[45]); k[33] = dpx_max2(k[33], k[44]); k[34] = dpx_max2(k[34], k[43]); k[35] = dpx_max2(k[35], k[42]);
    k[36] = dpx_max2(k[36], k[41]); k[37] = dpx_max2(k[37], k[40]); k[48] = dpx_max2(k[48], k[61]); k[49] = dpx_max2(k[49], k[60]);
    k[50] = dpx_max2(k[50], k[59]); k[51] = dpx_max2(k[51], k[58]); k[52] = dpx_max2(k[52], k[57]); k[53] = dpx_max2(k[53], k[56]);
    dpx_sort2_desc(k[5], k[3]); dpx_sort2_desc(k[1], k[4]); dpx_sort2_desc(k[2], k[0]); dpx_sort2_desc(k[16], k[19]);
    dpx_sort2_desc(k[17], k[20]); dpx_sort2_desc(k[18], k[21]); dpx_sort2_desc(k[32], k[35]); dpx_sort2_desc(k[33], k[36]);
    dpx_sort2_desc(k[34], k[37]); dpx_sort2_desc(k[48], k[51]); dpx_sort2_desc(k[49], k[52]); dpx_sort2_desc(k[50], k[53]);
    dpx_sort3_desc(k[5], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[0]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    k[5] = dpx_max2(k[5], k[21]); k[1] = dpx_max2(k[1], k[20]); k[2] = dpx_max2(k[2], k[19]); k[3] = dpx_max2(k[3], k[18]);
    k[4] = dpx_max2(k[4], k[17]); k[0] = dpx_max2(k[0], k[16]); k[32] = dpx_max2(k[32], k[53]); k[33] = dpx_max2(k[33], k[52]);
    k[34] = dpx_max2(k[34], k[51]); k[35] = dpx_max2(k[35], k[50]); k[36] = dpx_max2(k[36], k[49]); k[37] = dpx_max2(k[37], k[48]);
    dpx_sort2_desc(k[5], k[3]); dpx_sort2_desc(k[1], k[4]); dpx_sort2_desc(k[2], k[0]); dpx_sort2_desc(k[32], k[35]);
    dpx_sort2_desc(k[33], k[36]); dpx_sort2_desc(k[34], k[37]); dpx_sort3_desc(k[5], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[0]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]);
    k[5] = dpx_max2(k[5], k[37]); k[1] = dpx_max2(k[1], k[36]); k[2] = dpx_max2(k[2], k[35]); k[3] = dpx_max2(k[3], k[34]);
    k[4] = dpx_max2(k[4], k[33]); k[0] = dpx_max2(k[0], k[32]); k[2] = dpx_min3(k[5], k[1], k[2]); k[0] = dpx_min3(k[3], k[4], k[0]);
    k[0] = dpx_min2(k[2], k[0]);
    return key_to_float(k[0]);
}

// Select_8_of_64 (12.5%, DPX-3, 2^64 UNSAT)
SEG_RLVR_HD float rlvr_select_8_of_64_dpx3(const float in[64]) {
    KeyT k[64];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 64; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[7], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[0]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort2_desc(k[38], k[39]); dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]); dpx_sort2_desc(k[46], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[59], k[60], k[61]); dpx_sort2_desc(k[62], k[63]);
    dpx_sort2_desc(k[7], k[3]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_sort3_desc(k[2], k[5], k[0]); dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]); dpx_sort3_desc(k[10], k[13], k[15]); dpx_sort2_desc(k[16], k[19]); dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]); dpx_sort2_desc(k[24], k[27]); dpx_sort3_desc(k[25], k[28], k[30]); dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]); dpx_sort3_desc(k[33], k[36], k[38]); dpx_sort3_desc(k[34], k[37], k[39]); dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]); dpx_sort3_desc(k[42], k[45], k[47]); dpx_sort2_desc(k[48], k[51]); dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]); dpx_sort2_desc(k[56], k[59]); dpx_sort3_desc(k[57], k[60], k[62]); dpx_sort3_desc(k[58], k[61], k[63]);
    dpx_sort3_desc(k[2], k[3], k[4]); dpx_sort3_desc(k[10], k[11], k[12]); dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]); dpx_sort3_desc(k[42], k[43], k[44]); dpx_sort3_desc(k[50], k[51], k[52]); dpx_sort3_desc(k[58], k[59], k[60]);
    dpx_sort3_desc(k[7], k[1], k[2]); dpx_sort3_desc(k[4], k[5], k[6]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[20], k[21], k[22]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[36], k[37], k[38]); dpx_sort3_desc(k[40], k[41], k[42]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[52], k[53], k[54]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[60], k[61], k[62]);
    dpx_sort2_desc(k[7], k[10]); dpx_sort2_desc(k[1], k[9]); dpx_sort2_desc(k[2], k[8]);
    k[4] = dpx_max2(k[4], k[15]); k[5] = dpx_max2(k[5], k[14]); k[6] = dpx_max2(k[6], k[13]); k[0] = dpx_max2(k[0], k[12]);
    dpx_sort2_desc(k[16], k[26]); dpx_sort2_desc(k[17], k[25]); dpx_sort2_desc(k[18], k[24]);
    k[20] = dpx_max2(k[20], k[31]); k[21] = dpx_max2(k[21], k[30]); k[22] = dpx_max2(k[22], k[29]); k[23] = dpx_max2(k[23], k[28]);
    dpx_sort2_desc(k[32], k[42]); dpx_sort2_desc(k[33], k[41]); dpx_sort2_desc(k[34], k[40]);
    k[36] = dpx_max2(k[36], k[47]); k[37] = dpx_max2(k[37], k[46]); k[38] = dpx_max2(k[38], k[45]); k[39] = dpx_max2(k[39], k[44]);
    dpx_sort2_desc(k[48], k[58]); dpx_sort2_desc(k[49], k[57]); dpx_sort2_desc(k[50], k[56]);
    k[52] = dpx_max2(k[52], k[63]); k[53] = dpx_max2(k[53], k[62]); k[54] = dpx_max2(k[54], k[61]); k[55] = dpx_max2(k[55], k[60]);
    dpx_sort3_desc(k[7], k[1], k[2]); dpx_maxmed3_desc(k[3], k[6], k[3], k[6], k[10]); dpx_maxmed3_desc(k[4], k[0], k[4], k[0], k[9]); dpx_maxmed3_desc(k[5], k[8], k[5], k[8], k[11]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_maxmed3_desc(k[19], k[22], k[19], k[22], k[26]); dpx_maxmed3_desc(k[20], k[23], k[20], k[23], k[25]); dpx_maxmed3_desc(k[21], k[24], k[21], k[24], k[27]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_maxmed3_desc(k[35], k[38], k[35], k[38], k[42]); dpx_maxmed3_desc(k[36], k[39], k[36], k[39], k[41]); dpx_maxmed3_desc(k[37], k[40], k[37], k[40], k[43]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_maxmed3_desc(k[51], k[54], k[51], k[54], k[58]); dpx_maxmed3_desc(k[52], k[55], k[52], k[55], k[57]); dpx_maxmed3_desc(k[53], k[56], k[53], k[56], k[59]);
    dpx_sort3_desc(k[3], k[4], k[5]); dpx_maxmed3_desc(k[6], k[0], k[6], k[0], k[8]); dpx_sort3_desc(k[19], k[20], k[21]); dpx_maxmed3_desc(k[22], k[23], k[22], k[23], k[24]);
    dpx_sort3_desc(k[35], k[36], k[37]); dpx_maxmed3_desc(k[38], k[39], k[38], k[39], k[40]); dpx_sort3_desc(k[51], k[52], k[53]); dpx_maxmed3_desc(k[54], k[55], k[54], k[55], k[56]);
    k[7] = dpx_max2(k[7], k[23]); k[1] = dpx_max2(k[1], k[22]); k[2] = dpx_max2(k[2], k[21]); k[3] = dpx_max2(k[3], k[20]);
    k[4] = dpx_max2(k[4], k[19]); k[5] = dpx_max2(k[5], k[18]); k[6] = dpx_max2(k[6], k[17]); k[0] = dpx_max2(k[0], k[16]);
    k[32] = dpx_max2(k[32], k[55]); k[33] = dpx_max2(k[33], k[54]); k[34] = dpx_max2(k[34], k[53]); k[35] = dpx_max2(k[35], k[52]);
    k[36] = dpx_max2(k[36], k[51]); k[37] = dpx_max2(k[37], k[50]); k[38] = dpx_max2(k[38], k[49]); k[39] = dpx_max2(k[39], k[48]);
    dpx_sort2_desc(k[7], k[4]); dpx_sort2_desc(k[1], k[5]); dpx_sort2_desc(k[2], k[6]); dpx_sort2_desc(k[3], k[0]);
    dpx_sort2_desc(k[32], k[36]); dpx_sort2_desc(k[33], k[37]); dpx_sort2_desc(k[34], k[38]); dpx_sort2_desc(k[35], k[39]);
    dpx_sort2_desc(k[7], k[2]); dpx_sort2_desc(k[1], k[3]); dpx_sort2_desc(k[4], k[6]); dpx_sort2_desc(k[5], k[0]);
    dpx_sort2_desc(k[32], k[34]); dpx_sort2_desc(k[33], k[35]); dpx_sort2_desc(k[36], k[38]); dpx_sort2_desc(k[37], k[39]);
    dpx_sort2_desc(k[7], k[1]); dpx_sort2_desc(k[2], k[3]); dpx_sort2_desc(k[4], k[5]); dpx_sort2_desc(k[6], k[0]);
    dpx_sort2_desc(k[32], k[33]); dpx_sort2_desc(k[34], k[35]); dpx_sort2_desc(k[36], k[37]); dpx_sort2_desc(k[38], k[39]);
    k[7] = dpx_max2(k[7], k[39]); k[1] = dpx_max2(k[1], k[38]); k[2] = dpx_max2(k[2], k[37]); k[3] = dpx_max2(k[3], k[36]);
    k[4] = dpx_max2(k[4], k[35]); k[5] = dpx_max2(k[5], k[34]); k[6] = dpx_max2(k[6], k[33]); k[0] = dpx_max2(k[0], k[32]);
    k[2] = dpx_min3(k[7], k[1], k[2]); k[5] = dpx_min3(k[3], k[4], k[5]); k[0] = dpx_min2(k[6], k[0]); k[0] = dpx_min3(k[2], k[5], k[0]);
    return key_to_float(k[0]);
}

// Select_16_of_128 (12.5%, DPX-3, 2^128 UNSAT)
SEG_RLVR_HD float rlvr_select_16_of_128_dpx3(const float in[128]) {
    KeyT k[128];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 128; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[0]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort2_desc(k[38], k[39]); dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]); dpx_sort2_desc(k[46], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[59], k[60], k[61]); dpx_sort2_desc(k[62], k[63]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[68], k[69]); dpx_sort2_desc(k[70], k[71]); dpx_sort3_desc(k[72], k[73], k[74]);
    dpx_sort3_desc(k[75], k[76], k[77]); dpx_sort2_desc(k[78], k[79]); dpx_sort3_desc(k[80], k[81], k[82]); dpx_sort3_desc(k[83], k[84], k[85]);
    dpx_sort2_desc(k[86], k[87]); dpx_sort3_desc(k[88], k[89], k[90]); dpx_sort3_desc(k[91], k[92], k[93]); dpx_sort2_desc(k[94], k[95]);
    dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[99], k[100], k[101]); dpx_sort2_desc(k[102], k[103]); dpx_sort3_desc(k[104], k[105], k[106]);
    dpx_sort3_desc(k[107], k[108], k[109]); dpx_sort2_desc(k[110], k[111]); dpx_sort3_desc(k[112], k[113], k[114]); dpx_sort3_desc(k[115], k[116], k[117]);
    dpx_sort2_desc(k[118], k[119]); dpx_sort3_desc(k[120], k[121], k[122]); dpx_sort3_desc(k[123], k[124], k[125]); dpx_sort2_desc(k[126], k[127]);
    dpx_sort2_desc(k[15], k[3]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_sort3_desc(k[2], k[5], k[7]); dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]); dpx_sort3_desc(k[10], k[13], k[0]); dpx_sort2_desc(k[16], k[19]); dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]); dpx_sort2_desc(k[24], k[27]); dpx_sort3_desc(k[25], k[28], k[30]); dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]); dpx_sort3_desc(k[33], k[36], k[38]); dpx_sort3_desc(k[34], k[37], k[39]); dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]); dpx_sort3_desc(k[42], k[45], k[47]); dpx_sort2_desc(k[48], k[51]); dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]); dpx_sort2_desc(k[56], k[59]); dpx_sort3_desc(k[57], k[60], k[62]); dpx_sort3_desc(k[58], k[61], k[63]);
    dpx_sort2_desc(k[64], k[67]); dpx_sort3_desc(k[65], k[68], k[70]); dpx_sort3_desc(k[66], k[69], k[71]); dpx_sort2_desc(k[72], k[75]);
    dpx_sort3_desc(k[73], k[76], k[78]); dpx_sort3_desc(k[74], k[77], k[79]); dpx_sort2_desc(k[80], k[83]); dpx_sort3_desc(k[81], k[84], k[86]);
    dpx_sort3_desc(k[82], k[85], k[87]); dpx_sort2_desc(k[88], k[91]); dpx_sort3_desc(k[89], k[92], k[94]); dpx_sort3_desc(k[90], k[93], k[95]);
    dpx_sort2_desc(k[96], k[99]); dpx_sort3_desc(k[97], k[100], k[102]); dpx_sort3_desc(k[98], k[101], k[103]); dpx_sort2_desc(k[104], k[107]);
    dpx_sort3_desc(k[105], k[108], k[110]); dpx_sort3_desc(k[106], k[109], k[111]); dpx_sort2_desc(k[112], k[115]); dpx_sort3_desc(k[113], k[116], k[118]);
    dpx_sort3_desc(k[114], k[117], k[119]); dpx_sort2_desc(k[120], k[123]); dpx_sort3_desc(k[121], k[124], k[126]); dpx_sort3_desc(k[122], k[125], k[127]);
    dpx_sort3_desc(k[2], k[3], k[4]); dpx_sort3_desc(k[10], k[11], k[12]); dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]); dpx_sort3_desc(k[42], k[43], k[44]); dpx_sort3_desc(k[50], k[51], k[52]); dpx_sort3_desc(k[58], k[59], k[60]);
    dpx_sort3_desc(k[66], k[67], k[68]); dpx_sort3_desc(k[74], k[75], k[76]); dpx_sort3_desc(k[82], k[83], k[84]); dpx_sort3_desc(k[90], k[91], k[92]);
    dpx_sort3_desc(k[98], k[99], k[100]); dpx_sort3_desc(k[106], k[107], k[108]); dpx_sort3_desc(k[114], k[115], k[116]); dpx_sort3_desc(k[122], k[123], k[124]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[4], k[5], k[6]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[20], k[21], k[22]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[36], k[37], k[38]); dpx_sort3_desc(k[40], k[41], k[42]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[52], k[53], k[54]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[60], k[61], k[62]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[68], k[69], k[70]); dpx_sort3_desc(k[72], k[73], k[74]); dpx_sort3_desc(k[76], k[77], k[78]);
    dpx_sort3_desc(k[80], k[81], k[82]); dpx_sort3_desc(k[84], k[85], k[86]); dpx_sort3_desc(k[88], k[89], k[90]); dpx_sort3_desc(k[92], k[93], k[94]);
    dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[100], k[101], k[102]); dpx_sort3_desc(k[104], k[105], k[106]); dpx_sort3_desc(k[108], k[109], k[110]);
    dpx_sort3_desc(k[112], k[113], k[114]); dpx_sort3_desc(k[116], k[117], k[118]); dpx_sort3_desc(k[120], k[121], k[122]); dpx_sort3_desc(k[124], k[125], k[126]);
    dpx_sort2_desc(k[15], k[10]); dpx_sort2_desc(k[1], k[9]); dpx_sort2_desc(k[2], k[8]); dpx_sort2_desc(k[4], k[0]);
    dpx_sort2_desc(k[5], k[14]); dpx_sort2_desc(k[6], k[13]); dpx_sort2_desc(k[7], k[12]); dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]); dpx_sort2_desc(k[18], k[24]); dpx_sort2_desc(k[20], k[31]); dpx_sort2_desc(k[21], k[30]);
    dpx_sort2_desc(k[22], k[29]); dpx_sort2_desc(k[23], k[28]); dpx_sort2_desc(k[32], k[42]); dpx_sort2_desc(k[33], k[41]);
    dpx_sort2_desc(k[34], k[40]); dpx_sort2_desc(k[36], k[47]); dpx_sort2_desc(k[37], k[46]); dpx_sort2_desc(k[38], k[45]);
    dpx_sort2_desc(k[39], k[44]); dpx_sort2_desc(k[48], k[58]); dpx_sort2_desc(k[49], k[57]); dpx_sort2_desc(k[50], k[56]);
    dpx_sort2_desc(k[52], k[63]); dpx_sort2_desc(k[53], k[62]); dpx_sort2_desc(k[54], k[61]); dpx_sort2_desc(k[55], k[60]);
    dpx_sort2_desc(k[64], k[74]); dpx_sort2_desc(k[65], k[73]); dpx_sort2_desc(k[66], k[72]); dpx_sort2_desc(k[68], k[79]);
    dpx_sort2_desc(k[69], k[78]); dpx_sort2_desc(k[70], k[77]); dpx_sort2_desc(k[71], k[76]); dpx_sort2_desc(k[80], k[90]);
    dpx_sort2_desc(k[81], k[89]); dpx_sort2_desc(k[82], k[88]); dpx_sort2_desc(k[84], k[95]); dpx_sort2_desc(k[85], k[94]);
    dpx_sort2_desc(k[86], k[93]); dpx_sort2_desc(k[87], k[92]); dpx_sort2_desc(k[96], k[106]); dpx_sort2_desc(k[97], k[105]);
    dpx_sort2_desc(k[98], k[104]); dpx_sort2_desc(k[100], k[111]); dpx_sort2_desc(k[101], k[110]); dpx_sort2_desc(k[102], k[109]);
    dpx_sort2_desc(k[103], k[108]); dpx_sort2_desc(k[112], k[122]); dpx_sort2_desc(k[113], k[121]); dpx_sort2_desc(k[114], k[120]);
    dpx_sort2_desc(k[116], k[127]); dpx_sort2_desc(k[117], k[126]); dpx_sort2_desc(k[118], k[125]); dpx_sort2_desc(k[119], k[124]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[6], k[10]); dpx_sort3_desc(k[4], k[7], k[9]); dpx_sort3_desc(k[5], k[8], k[11]);
    dpx_sort2_desc(k[12], k[0]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[22], k[26]); dpx_sort3_desc(k[20], k[23], k[25]);
    dpx_sort3_desc(k[21], k[24], k[27]); dpx_sort2_desc(k[28], k[31]); dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[38], k[42]);
    dpx_sort3_desc(k[36], k[39], k[41]); dpx_sort3_desc(k[37], k[40], k[43]); dpx_sort2_desc(k[44], k[47]); dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[51], k[54], k[58]); dpx_sort3_desc(k[52], k[55], k[57]); dpx_sort3_desc(k[53], k[56], k[59]); dpx_sort2_desc(k[60], k[63]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[70], k[74]); dpx_sort3_desc(k[68], k[71], k[73]); dpx_sort3_desc(k[69], k[72], k[75]);
    dpx_sort2_desc(k[76], k[79]); dpx_sort3_desc(k[80], k[81], k[82]); dpx_sort3_desc(k[83], k[86], k[90]); dpx_sort3_desc(k[84], k[87], k[89]);
    dpx_sort3_desc(k[85], k[88], k[91]); dpx_sort2_desc(k[92], k[95]); dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[99], k[102], k[106]);
    dpx_sort3_desc(k[100], k[103], k[105]); dpx_sort3_desc(k[101], k[104], k[107]); dpx_sort2_desc(k[108], k[111]); dpx_sort3_desc(k[112], k[113], k[114]);
    dpx_sort3_desc(k[115], k[118], k[122]); dpx_sort3_desc(k[116], k[119], k[121]); dpx_sort3_desc(k[117], k[120], k[123]); dpx_sort2_desc(k[124], k[127]);
    dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort3_desc(k[6], k[7], k[8]); dpx_sort3_desc(k[9], k[10], k[11]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[19], k[20], k[21]); dpx_sort3_desc(k[22], k[23], k[24]); dpx_sort3_desc(k[25], k[26], k[27]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort3_desc(k[38], k[39], k[40]); dpx_sort3_desc(k[41], k[42], k[43]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[51], k[52], k[53]); dpx_sort3_desc(k[54], k[55], k[56]); dpx_sort3_desc(k[57], k[58], k[59]); dpx_sort3_desc(k[60], k[61], k[62]);
    dpx_sort3_desc(k[67], k[68], k[69]); dpx_sort3_desc(k[70], k[71], k[72]); dpx_sort3_desc(k[73], k[74], k[75]); dpx_sort3_desc(k[76], k[77], k[78]);
    dpx_sort3_desc(k[83], k[84], k[85]); dpx_sort3_desc(k[86], k[87], k[88]); dpx_sort3_desc(k[89], k[90], k[91]); dpx_sort3_desc(k[92], k[93], k[94]);
    dpx_sort3_desc(k[99], k[100], k[101]); dpx_sort3_desc(k[102], k[103], k[104]); dpx_sort3_desc(k[105], k[106], k[107]); dpx_sort3_desc(k[108], k[109], k[110]);
    dpx_sort3_desc(k[115], k[116], k[117]); dpx_sort3_desc(k[118], k[119], k[120]); dpx_sort3_desc(k[121], k[122], k[123]); dpx_sort3_desc(k[124], k[125], k[126]);
    k[0] = dpx_max2(k[0], k[30]); k[12] = dpx_max2(k[12], k[24]);
    dpx_sort2_desc(k[6], k[21]); dpx_sort2_desc(k[15], k[18]); dpx_sort2_desc(k[7], k[17]);
    k[13] = dpx_max2(k[13], k[29]);
    dpx_maxmed3_desc(k[1], k[10], k[1], k[10], k[23]); dpx_sort2_desc(k[2], k[16]); dpx_sort2_desc(k[8], k[19]);
    k[11] = dpx_max2(k[11], k[25]); k[14] = dpx_max2(k[14], k[31]); k[47] = dpx_max2(k[47], k[62]); k[44] = dpx_max2(k[44], k[56]);
    dpx_sort2_desc(k[38], k[53]); dpx_sort2_desc(k[32], k[50]); dpx_sort2_desc(k[39], k[49]);
    k[45] = dpx_max2(k[45], k[61]);
    dpx_maxmed3_desc(k[33], k[42], k[33], k[42], k[55]); dpx_sort2_desc(k[34], k[48]); dpx_sort2_desc(k[40], k[51]);
    k[43] = dpx_max2(k[43], k[57]); k[46] = dpx_max2(k[46], k[63]); k[79] = dpx_max2(k[79], k[94]); k[76] = dpx_max2(k[76], k[88]);
    dpx_sort2_desc(k[70], k[85]); dpx_sort2_desc(k[64], k[82]); dpx_sort2_desc(k[71], k[81]);
    k[77] = dpx_max2(k[77], k[93]);
    dpx_maxmed3_desc(k[65], k[74], k[65], k[74], k[87]); dpx_sort2_desc(k[66], k[80]); dpx_sort2_desc(k[72], k[83]);
    k[75] = dpx_max2(k[75], k[89]); k[78] = dpx_max2(k[78], k[95]); k[111] = dpx_max2(k[111], k[126]); k[108] = dpx_max2(k[108], k[120]);
    dpx_sort2_desc(k[102], k[117]); dpx_sort2_desc(k[96], k[114]); dpx_sort2_desc(k[103], k[113]);
    k[109] = dpx_max2(k[109], k[125]);
    dpx_maxmed3_desc(k[97], k[106], k[97], k[106], k[119]); dpx_sort2_desc(k[98], k[112]); dpx_sort2_desc(k[104], k[115]);
    k[107] = dpx_max2(k[107], k[121]); k[110] = dpx_max2(k[110], k[127]); k[0] = dpx_max2(k[0], k[21]);
    dpx_sort2_desc(k[3], k[12]); dpx_maxmed3_desc(k[9], k[18], k[9], k[18], k[27]); dpx_sort2_desc(k[1], k[7]);
    k[17] = dpx_max2(k[17], k[26]);
    dpx_maxmed3_desc(k[4], k[13], k[4], k[13], k[20]); dpx_sort2_desc(k[11], k[16]);
    k[19] = dpx_max2(k[19], k[28]);
    dpx_maxmed3_desc(k[5], k[14], k[5], k[14], k[22]);
    k[47] = dpx_max2(k[47], k[53]);
    dpx_sort2_desc(k[35], k[44]); dpx_maxmed3_desc(k[41], k[50], k[41], k[50], k[59]); dpx_sort2_desc(k[33], k[39]);
    k[49] = dpx_max2(k[49], k[58]);
    dpx_maxmed3_desc(k[36], k[45], k[36], k[45], k[52]); dpx_sort2_desc(k[43], k[48]);
    k[51] = dpx_max2(k[51], k[60]);
    dpx_maxmed3_desc(k[37], k[46], k[37], k[46], k[54]);
    k[79] = dpx_max2(k[79], k[85]);
    dpx_sort2_desc(k[67], k[76]); dpx_maxmed3_desc(k[73], k[82], k[73], k[82], k[91]); dpx_sort2_desc(k[65], k[71]);
    k[81] = dpx_max2(k[81], k[90]);
    dpx_maxmed3_desc(k[68], k[77], k[68], k[77], k[84]); dpx_sort2_desc(k[75], k[80]);
    k[83] = dpx_max2(k[83], k[92]);
    dpx_maxmed3_desc(k[69], k[78], k[69], k[78], k[86]);
    k[111] = dpx_max2(k[111], k[117]);
    dpx_sort2_desc(k[99], k[108]); dpx_maxmed3_desc(k[105], k[114], k[105], k[114], k[123]); dpx_sort2_desc(k[97], k[103]);
    k[113] = dpx_max2(k[113], k[122]);
    dpx_maxmed3_desc(k[100], k[109], k[100], k[109], k[116]); dpx_sort2_desc(k[107], k[112]);
    k[115] = dpx_max2(k[115], k[124]);
    dpx_maxmed3_desc(k[101], k[110], k[101], k[110], k[118]); dpx_maxmed3_desc(k[12], k[0], k[12], k[0], k[18]); dpx_sort3_desc(k[3], k[6], k[9]); dpx_sort2_desc(k[4], k[7]);
    dpx_sort3_desc(k[10], k[13], k[17]); dpx_sort3_desc(k[5], k[8], k[11]); dpx_maxmed3_desc(k[14], k[16], k[14], k[16], k[19]); dpx_maxmed3_desc(k[44], k[47], k[44], k[47], k[50]);
    dpx_sort3_desc(k[35], k[38], k[41]); dpx_sort2_desc(k[36], k[39]); dpx_sort3_desc(k[42], k[45], k[49]); dpx_sort3_desc(k[37], k[40], k[43]);
    dpx_maxmed3_desc(k[46], k[48], k[46], k[48], k[51]); dpx_maxmed3_desc(k[76], k[79], k[76], k[79], k[82]); dpx_sort3_desc(k[67], k[70], k[73]); dpx_sort2_desc(k[68], k[71]);
    dpx_sort3_desc(k[74], k[77], k[81]); dpx_sort3_desc(k[69], k[72], k[75]); dpx_maxmed3_desc(k[78], k[80], k[78], k[80], k[83]); dpx_maxmed3_desc(k[108], k[111], k[108], k[111], k[114]);
    dpx_sort3_desc(k[99], k[102], k[105]); dpx_sort2_desc(k[100], k[103]); dpx_sort3_desc(k[106], k[109], k[113]); dpx_sort3_desc(k[101], k[104], k[107]);
    dpx_maxmed3_desc(k[110], k[112], k[110], k[112], k[115]); dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]); dpx_sort3_desc(k[12], k[13], k[14]);
    k[0] = dpx_max3(k[0], k[16], k[17]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort3_desc(k[38], k[39], k[40]); dpx_sort3_desc(k[41], k[42], k[43]);
    dpx_sort3_desc(k[44], k[45], k[46]);
    k[47] = dpx_max3(k[47], k[48], k[49]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[68], k[69]); dpx_sort3_desc(k[70], k[71], k[72]); dpx_sort3_desc(k[73], k[74], k[75]);
    dpx_sort3_desc(k[76], k[77], k[78]);
    k[79] = dpx_max3(k[79], k[80], k[81]);
    dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[99], k[100], k[101]); dpx_sort3_desc(k[102], k[103], k[104]); dpx_sort3_desc(k[105], k[106], k[107]);
    dpx_sort3_desc(k[108], k[109], k[110]);
    k[111] = dpx_max3(k[111], k[112], k[113]); k[0] = dpx_max2(k[0], k[46]); k[12] = dpx_max2(k[12], k[40]);
    dpx_sort2_desc(k[6], k[37]); dpx_sort2_desc(k[15], k[34]); dpx_sort2_desc(k[7], k[33]);
    k[13] = dpx_max2(k[13], k[45]);
    dpx_maxmed3_desc(k[1], k[10], k[1], k[10], k[39]); dpx_sort2_desc(k[2], k[32]); dpx_sort2_desc(k[8], k[35]);
    k[11] = dpx_max2(k[11], k[41]); k[14] = dpx_max2(k[14], k[47]); k[79] = dpx_max2(k[79], k[110]); k[76] = dpx_max2(k[76], k[104]);
    dpx_sort2_desc(k[70], k[101]); dpx_sort2_desc(k[64], k[98]); dpx_sort2_desc(k[71], k[97]);
    k[77] = dpx_max2(k[77], k[109]);
    dpx_maxmed3_desc(k[65], k[74], k[65], k[74], k[103]); dpx_sort2_desc(k[66], k[96]); dpx_sort2_desc(k[72], k[99]);
    k[75] = dpx_max2(k[75], k[105]); k[78] = dpx_max2(k[78], k[111]); k[0] = dpx_max2(k[0], k[37]);
    dpx_sort2_desc(k[3], k[12]); dpx_maxmed3_desc(k[9], k[34], k[9], k[34], k[43]); dpx_sort2_desc(k[1], k[7]);
    k[33] = dpx_max2(k[33], k[42]);
    dpx_maxmed3_desc(k[4], k[13], k[4], k[13], k[36]); dpx_sort2_desc(k[11], k[32]);
    k[35] = dpx_max2(k[35], k[44]);
    dpx_maxmed3_desc(k[5], k[14], k[5], k[14], k[38]);
    k[79] = dpx_max2(k[79], k[101]);
    dpx_sort2_desc(k[67], k[76]); dpx_maxmed3_desc(k[73], k[98], k[73], k[98], k[107]); dpx_sort2_desc(k[65], k[71]);
    k[97] = dpx_max2(k[97], k[106]);
    dpx_maxmed3_desc(k[68], k[77], k[68], k[77], k[100]); dpx_sort2_desc(k[75], k[96]);
    k[99] = dpx_max2(k[99], k[108]);
    dpx_maxmed3_desc(k[69], k[78], k[69], k[78], k[102]); dpx_maxmed3_desc(k[12], k[0], k[12], k[0], k[34]); dpx_sort3_desc(k[3], k[6], k[9]); dpx_sort2_desc(k[4], k[7]);
    dpx_sort3_desc(k[10], k[13], k[33]); dpx_sort3_desc(k[5], k[8], k[11]); dpx_maxmed3_desc(k[14], k[32], k[14], k[32], k[35]); dpx_maxmed3_desc(k[76], k[79], k[76], k[79], k[98]);
    dpx_sort3_desc(k[67], k[70], k[73]); dpx_sort2_desc(k[68], k[71]); dpx_sort3_desc(k[74], k[77], k[97]); dpx_sort3_desc(k[69], k[72], k[75]);
    dpx_maxmed3_desc(k[78], k[96], k[78], k[96], k[99]); dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]); dpx_sort3_desc(k[12], k[13], k[14]);
    k[0] = dpx_max3(k[0], k[32], k[33]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[68], k[69]); dpx_sort3_desc(k[70], k[71], k[72]); dpx_sort3_desc(k[73], k[74], k[75]);
    dpx_sort3_desc(k[76], k[77], k[78]);
    k[79] = dpx_max3(k[79], k[96], k[97]); k[15] = dpx_max2(k[15], k[79]); k[1] = dpx_max2(k[1], k[78]); k[2] = dpx_max2(k[2], k[77]);
    k[3] = dpx_max2(k[3], k[76]); k[4] = dpx_max2(k[4], k[75]); k[5] = dpx_max2(k[5], k[74]); k[6] = dpx_max2(k[6], k[73]);
    k[7] = dpx_max2(k[7], k[72]); k[8] = dpx_max2(k[8], k[71]); k[9] = dpx_max2(k[9], k[70]); k[10] = dpx_max2(k[10], k[69]);
    k[11] = dpx_max2(k[11], k[68]); k[12] = dpx_max2(k[12], k[67]); k[13] = dpx_max2(k[13], k[66]); k[14] = dpx_max2(k[14], k[65]);
    k[0] = dpx_max2(k[0], k[64]); k[2] = dpx_min3(k[15], k[1], k[2]); k[5] = dpx_min3(k[3], k[4], k[5]); k[8] = dpx_min3(k[6], k[7], k[8]);
    k[11] = dpx_min3(k[9], k[10], k[11]); k[14] = dpx_min3(k[12], k[13], k[14]); k[8] = dpx_min3(k[2], k[5], k[8]); k[0] = dpx_min3(k[11], k[14], k[0]);
    k[0] = dpx_min2(k[8], k[0]);
    return key_to_float(k[0]);
}

// Select_26_of_128 (20.3% exact 80/20 RLVR, DPX-3, 2^128 UNSAT)
SEG_RLVR_HD float rlvr_select_26_of_128_dpx3(const float in[128]) {
    KeyT k[128];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 128; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[0]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort2_desc(k[38], k[39]); dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]); dpx_sort2_desc(k[46], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[59], k[60], k[61]); dpx_sort2_desc(k[62], k[63]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[68], k[69]); dpx_sort2_desc(k[70], k[71]); dpx_sort3_desc(k[72], k[73], k[74]);
    dpx_sort3_desc(k[75], k[76], k[77]); dpx_sort2_desc(k[78], k[79]); dpx_sort3_desc(k[80], k[81], k[82]); dpx_sort3_desc(k[83], k[84], k[85]);
    dpx_sort2_desc(k[86], k[87]); dpx_sort3_desc(k[88], k[89], k[90]); dpx_sort3_desc(k[91], k[92], k[93]); dpx_sort2_desc(k[94], k[95]);
    dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[99], k[100], k[101]); dpx_sort2_desc(k[102], k[103]); dpx_sort3_desc(k[104], k[105], k[106]);
    dpx_sort3_desc(k[107], k[108], k[109]); dpx_sort2_desc(k[110], k[111]); dpx_sort3_desc(k[112], k[113], k[114]); dpx_sort3_desc(k[115], k[116], k[117]);
    dpx_sort2_desc(k[118], k[119]); dpx_sort3_desc(k[120], k[121], k[122]); dpx_sort3_desc(k[123], k[124], k[125]); dpx_sort2_desc(k[126], k[127]);
    dpx_sort2_desc(k[15], k[3]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_sort3_desc(k[2], k[5], k[7]); dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]); dpx_sort3_desc(k[10], k[13], k[0]); dpx_sort2_desc(k[16], k[19]); dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]); dpx_sort2_desc(k[24], k[27]); dpx_sort3_desc(k[25], k[28], k[30]); dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]); dpx_sort3_desc(k[33], k[36], k[38]); dpx_sort3_desc(k[34], k[37], k[39]); dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]); dpx_sort3_desc(k[42], k[45], k[47]); dpx_sort2_desc(k[48], k[51]); dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]); dpx_sort2_desc(k[56], k[59]); dpx_sort3_desc(k[57], k[60], k[62]); dpx_sort3_desc(k[58], k[61], k[63]);
    dpx_sort2_desc(k[64], k[67]); dpx_sort3_desc(k[65], k[68], k[70]); dpx_sort3_desc(k[66], k[69], k[71]); dpx_sort2_desc(k[72], k[75]);
    dpx_sort3_desc(k[73], k[76], k[78]); dpx_sort3_desc(k[74], k[77], k[79]); dpx_sort2_desc(k[80], k[83]); dpx_sort3_desc(k[81], k[84], k[86]);
    dpx_sort3_desc(k[82], k[85], k[87]); dpx_sort2_desc(k[88], k[91]); dpx_sort3_desc(k[89], k[92], k[94]); dpx_sort3_desc(k[90], k[93], k[95]);
    dpx_sort2_desc(k[96], k[99]); dpx_sort3_desc(k[97], k[100], k[102]); dpx_sort3_desc(k[98], k[101], k[103]); dpx_sort2_desc(k[104], k[107]);
    dpx_sort3_desc(k[105], k[108], k[110]); dpx_sort3_desc(k[106], k[109], k[111]); dpx_sort2_desc(k[112], k[115]); dpx_sort3_desc(k[113], k[116], k[118]);
    dpx_sort3_desc(k[114], k[117], k[119]); dpx_sort2_desc(k[120], k[123]); dpx_sort3_desc(k[121], k[124], k[126]); dpx_sort3_desc(k[122], k[125], k[127]);
    dpx_sort3_desc(k[2], k[3], k[4]); dpx_sort3_desc(k[10], k[11], k[12]); dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]); dpx_sort3_desc(k[42], k[43], k[44]); dpx_sort3_desc(k[50], k[51], k[52]); dpx_sort3_desc(k[58], k[59], k[60]);
    dpx_sort3_desc(k[66], k[67], k[68]); dpx_sort3_desc(k[74], k[75], k[76]); dpx_sort3_desc(k[82], k[83], k[84]); dpx_sort3_desc(k[90], k[91], k[92]);
    dpx_sort3_desc(k[98], k[99], k[100]); dpx_sort3_desc(k[106], k[107], k[108]); dpx_sort3_desc(k[114], k[115], k[116]); dpx_sort3_desc(k[122], k[123], k[124]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[4], k[5], k[6]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[20], k[21], k[22]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[36], k[37], k[38]); dpx_sort3_desc(k[40], k[41], k[42]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[52], k[53], k[54]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[60], k[61], k[62]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[68], k[69], k[70]); dpx_sort3_desc(k[72], k[73], k[74]); dpx_sort3_desc(k[76], k[77], k[78]);
    dpx_sort3_desc(k[80], k[81], k[82]); dpx_sort3_desc(k[84], k[85], k[86]); dpx_sort3_desc(k[88], k[89], k[90]); dpx_sort3_desc(k[92], k[93], k[94]);
    dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[100], k[101], k[102]); dpx_sort3_desc(k[104], k[105], k[106]); dpx_sort3_desc(k[108], k[109], k[110]);
    dpx_sort3_desc(k[112], k[113], k[114]); dpx_sort3_desc(k[116], k[117], k[118]); dpx_sort3_desc(k[120], k[121], k[122]); dpx_sort3_desc(k[124], k[125], k[126]);
    dpx_sort2_desc(k[15], k[10]); dpx_sort2_desc(k[1], k[9]); dpx_sort2_desc(k[2], k[8]); dpx_sort2_desc(k[4], k[0]);
    dpx_sort2_desc(k[5], k[14]); dpx_sort2_desc(k[6], k[13]); dpx_sort2_desc(k[7], k[12]); dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]); dpx_sort2_desc(k[18], k[24]); dpx_sort2_desc(k[20], k[31]); dpx_sort2_desc(k[21], k[30]);
    dpx_sort2_desc(k[22], k[29]); dpx_sort2_desc(k[23], k[28]); dpx_sort2_desc(k[32], k[42]); dpx_sort2_desc(k[33], k[41]);
    dpx_sort2_desc(k[34], k[40]); dpx_sort2_desc(k[36], k[47]); dpx_sort2_desc(k[37], k[46]); dpx_sort2_desc(k[38], k[45]);
    dpx_sort2_desc(k[39], k[44]); dpx_sort2_desc(k[48], k[58]); dpx_sort2_desc(k[49], k[57]); dpx_sort2_desc(k[50], k[56]);
    dpx_sort2_desc(k[52], k[63]); dpx_sort2_desc(k[53], k[62]); dpx_sort2_desc(k[54], k[61]); dpx_sort2_desc(k[55], k[60]);
    dpx_sort2_desc(k[64], k[74]); dpx_sort2_desc(k[65], k[73]); dpx_sort2_desc(k[66], k[72]); dpx_sort2_desc(k[68], k[79]);
    dpx_sort2_desc(k[69], k[78]); dpx_sort2_desc(k[70], k[77]); dpx_sort2_desc(k[71], k[76]); dpx_sort2_desc(k[80], k[90]);
    dpx_sort2_desc(k[81], k[89]); dpx_sort2_desc(k[82], k[88]); dpx_sort2_desc(k[84], k[95]); dpx_sort2_desc(k[85], k[94]);
    dpx_sort2_desc(k[86], k[93]); dpx_sort2_desc(k[87], k[92]); dpx_sort2_desc(k[96], k[106]); dpx_sort2_desc(k[97], k[105]);
    dpx_sort2_desc(k[98], k[104]); dpx_sort2_desc(k[100], k[111]); dpx_sort2_desc(k[101], k[110]); dpx_sort2_desc(k[102], k[109]);
    dpx_sort2_desc(k[103], k[108]); dpx_sort2_desc(k[112], k[122]); dpx_sort2_desc(k[113], k[121]); dpx_sort2_desc(k[114], k[120]);
    dpx_sort2_desc(k[116], k[127]); dpx_sort2_desc(k[117], k[126]); dpx_sort2_desc(k[118], k[125]); dpx_sort2_desc(k[119], k[124]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[6], k[10]); dpx_sort3_desc(k[4], k[7], k[9]); dpx_sort3_desc(k[5], k[8], k[11]);
    dpx_sort2_desc(k[12], k[0]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[22], k[26]); dpx_sort3_desc(k[20], k[23], k[25]);
    dpx_sort3_desc(k[21], k[24], k[27]); dpx_sort2_desc(k[28], k[31]); dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[38], k[42]);
    dpx_sort3_desc(k[36], k[39], k[41]); dpx_sort3_desc(k[37], k[40], k[43]); dpx_sort2_desc(k[44], k[47]); dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[51], k[54], k[58]); dpx_sort3_desc(k[52], k[55], k[57]); dpx_sort3_desc(k[53], k[56], k[59]); dpx_sort2_desc(k[60], k[63]);
    dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[70], k[74]); dpx_sort3_desc(k[68], k[71], k[73]); dpx_sort3_desc(k[69], k[72], k[75]);
    dpx_sort2_desc(k[76], k[79]); dpx_sort3_desc(k[80], k[81], k[82]); dpx_sort3_desc(k[83], k[86], k[90]); dpx_sort3_desc(k[84], k[87], k[89]);
    dpx_sort3_desc(k[85], k[88], k[91]); dpx_sort2_desc(k[92], k[95]); dpx_sort3_desc(k[96], k[97], k[98]); dpx_sort3_desc(k[99], k[102], k[106]);
    dpx_sort3_desc(k[100], k[103], k[105]); dpx_sort3_desc(k[101], k[104], k[107]); dpx_sort2_desc(k[108], k[111]); dpx_sort3_desc(k[112], k[113], k[114]);
    dpx_sort3_desc(k[115], k[118], k[122]); dpx_sort3_desc(k[116], k[119], k[121]); dpx_sort3_desc(k[117], k[120], k[123]); dpx_sort2_desc(k[124], k[127]);
    dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort3_desc(k[6], k[7], k[8]); dpx_sort3_desc(k[9], k[10], k[11]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[19], k[20], k[21]); dpx_sort3_desc(k[22], k[23], k[24]); dpx_sort3_desc(k[25], k[26], k[27]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort3_desc(k[38], k[39], k[40]); dpx_sort3_desc(k[41], k[42], k[43]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[51], k[52], k[53]); dpx_sort3_desc(k[54], k[55], k[56]); dpx_sort3_desc(k[57], k[58], k[59]); dpx_sort3_desc(k[60], k[61], k[62]);
    dpx_sort3_desc(k[67], k[68], k[69]); dpx_sort3_desc(k[70], k[71], k[72]); dpx_sort3_desc(k[73], k[74], k[75]); dpx_sort3_desc(k[76], k[77], k[78]);
    dpx_sort3_desc(k[83], k[84], k[85]); dpx_sort3_desc(k[86], k[87], k[88]); dpx_sort3_desc(k[89], k[90], k[91]); dpx_sort3_desc(k[92], k[93], k[94]);
    dpx_sort3_desc(k[99], k[100], k[101]); dpx_sort3_desc(k[102], k[103], k[104]); dpx_sort3_desc(k[105], k[106], k[107]); dpx_sort3_desc(k[108], k[109], k[110]);
    dpx_sort3_desc(k[115], k[116], k[117]); dpx_sort3_desc(k[118], k[119], k[120]); dpx_sort3_desc(k[121], k[122], k[123]); dpx_sort3_desc(k[124], k[125], k[126]);
    k[0] = dpx_max2(k[0], k[30]);
    dpx_sort2_desc(k[12], k[24]); dpx_sort2_desc(k[6], k[21]); dpx_sort2_desc(k[15], k[18]); dpx_sort2_desc(k[7], k[17]);
    k[13] = dpx_max2(k[13], k[29]);
    dpx_sort3_desc(k[1], k[10], k[23]); dpx_sort2_desc(k[2], k[16]); dpx_sort2_desc(k[8], k[19]); dpx_sort2_desc(k[11], k[25]);
    k[14] = dpx_max2(k[14], k[31]); k[47] = dpx_max2(k[47], k[62]);
    dpx_sort2_desc(k[44], k[56]); dpx_sort2_desc(k[38], k[53]); dpx_sort2_desc(k[32], k[50]); dpx_sort2_desc(k[39], k[49]);
    k[45] = dpx_max2(k[45], k[61]);
    dpx_sort3_desc(k[33], k[42], k[55]); dpx_sort2_desc(k[34], k[48]); dpx_sort2_desc(k[40], k[51]); dpx_sort2_desc(k[43], k[57]);
    k[46] = dpx_max2(k[46], k[63]); k[79] = dpx_max2(k[79], k[94]);
    dpx_sort2_desc(k[76], k[88]); dpx_sort2_desc(k[70], k[85]); dpx_sort2_desc(k[64], k[82]); dpx_sort2_desc(k[71], k[81]);
    k[77] = dpx_max2(k[77], k[93]);
    dpx_sort3_desc(k[65], k[74], k[87]); dpx_sort2_desc(k[66], k[80]); dpx_sort2_desc(k[72], k[83]); dpx_sort2_desc(k[75], k[89]);
    k[78] = dpx_max2(k[78], k[95]); k[111] = dpx_max2(k[111], k[126]);
    dpx_sort2_desc(k[108], k[120]); dpx_sort2_desc(k[102], k[117]); dpx_sort2_desc(k[96], k[114]); dpx_sort2_desc(k[103], k[113]);
    k[109] = dpx_max2(k[109], k[125]);
    dpx_sort3_desc(k[97], k[106], k[119]); dpx_sort2_desc(k[98], k[112]); dpx_sort2_desc(k[104], k[115]); dpx_sort2_desc(k[107], k[121]);
    k[110] = dpx_max2(k[110], k[127]);
    dpx_sort2_desc(k[0], k[21]); dpx_sort2_desc(k[3], k[12]); dpx_sort3_desc(k[9], k[18], k[27]); dpx_sort2_desc(k[1], k[7]);
    dpx_sort2_desc(k[17], k[26]); dpx_sort3_desc(k[4], k[13], k[20]); dpx_sort2_desc(k[11], k[16]); dpx_sort2_desc(k[19], k[28]);
    dpx_sort3_desc(k[5], k[14], k[22]); dpx_sort2_desc(k[47], k[53]); dpx_sort2_desc(k[35], k[44]); dpx_sort3_desc(k[41], k[50], k[59]);
    dpx_sort2_desc(k[33], k[39]); dpx_sort2_desc(k[49], k[58]); dpx_sort3_desc(k[36], k[45], k[52]); dpx_sort2_desc(k[43], k[48]);
    dpx_sort2_desc(k[51], k[60]); dpx_sort3_desc(k[37], k[46], k[54]); dpx_sort2_desc(k[79], k[85]); dpx_sort2_desc(k[67], k[76]);
    dpx_sort3_desc(k[73], k[82], k[91]); dpx_sort2_desc(k[65], k[71]); dpx_sort2_desc(k[81], k[90]); dpx_sort3_desc(k[68], k[77], k[84]);
    dpx_sort2_desc(k[75], k[80]); dpx_sort2_desc(k[83], k[92]); dpx_sort3_desc(k[69], k[78], k[86]); dpx_sort2_desc(k[111], k[117]);
    dpx_sort2_desc(k[99], k[108]); dpx_sort3_desc(k[105], k[114], k[123]); dpx_sort2_desc(k[97], k[103]); dpx_sort2_desc(k[113], k[122]);
    dpx_sort3_desc(k[100], k[109], k[116]); dpx_sort2_desc(k[107], k[112]); dpx_sort2_desc(k[115], k[124]); dpx_sort3_desc(k[101], k[110], k[118]);
    dpx_maxmed3_desc(k[21], k[24], k[21], k[24], k[27]); dpx_sort3_desc(k[12], k[0], k[18]); dpx_sort3_desc(k[3], k[6], k[9]); dpx_sort2_desc(k[4], k[7]);
    dpx_sort3_desc(k[10], k[13], k[17]); dpx_sort3_desc(k[20], k[23], k[26]); dpx_sort3_desc(k[5], k[8], k[11]); dpx_sort3_desc(k[14], k[16], k[19]);
    dpx_maxmed3_desc(k[22], k[25], k[22], k[25], k[28]); dpx_maxmed3_desc(k[53], k[56], k[53], k[56], k[59]); dpx_sort3_desc(k[44], k[47], k[50]); dpx_sort3_desc(k[35], k[38], k[41]);
    dpx_sort2_desc(k[36], k[39]); dpx_sort3_desc(k[42], k[45], k[49]); dpx_sort3_desc(k[52], k[55], k[58]); dpx_sort3_desc(k[37], k[40], k[43]);
    dpx_sort3_desc(k[46], k[48], k[51]); dpx_maxmed3_desc(k[54], k[57], k[54], k[57], k[60]); dpx_maxmed3_desc(k[85], k[88], k[85], k[88], k[91]); dpx_sort3_desc(k[76], k[79], k[82]);
    dpx_sort3_desc(k[67], k[70], k[73]); dpx_sort2_desc(k[68], k[71]); dpx_sort3_desc(k[74], k[77], k[81]); dpx_sort3_desc(k[84], k[87], k[90]);
    dpx_sort3_desc(k[69], k[72], k[75]); dpx_sort3_desc(k[78], k[80], k[83]); dpx_maxmed3_desc(k[86], k[89], k[86], k[89], k[92]); dpx_maxmed3_desc(k[117], k[120], k[117], k[120], k[123]);
    dpx_sort3_desc(k[108], k[111], k[114]); dpx_sort3_desc(k[99], k[102], k[105]); dpx_sort2_desc(k[100], k[103]); dpx_sort3_desc(k[106], k[109], k[113]);
    dpx_sort3_desc(k[116], k[119], k[122]); dpx_sort3_desc(k[101], k[104], k[107]); dpx_sort3_desc(k[110], k[112], k[115]); dpx_maxmed3_desc(k[118], k[121], k[118], k[121], k[124]);
    dpx_sort3_desc(k[15], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort3_desc(k[6], k[7], k[8]); dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]); dpx_sort3_desc(k[0], k[16], k[17]); dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[21], k[22], k[23]);
    dpx_maxmed3_desc(k[24], k[25], k[24], k[25], k[26]); dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort3_desc(k[38], k[39], k[40]);
    dpx_sort3_desc(k[41], k[42], k[43]); dpx_sort3_desc(k[44], k[45], k[46]); dpx_sort3_desc(k[47], k[48], k[49]); dpx_sort3_desc(k[50], k[51], k[52]);
    dpx_sort3_desc(k[53], k[54], k[55]); dpx_maxmed3_desc(k[56], k[57], k[56], k[57], k[58]); dpx_sort3_desc(k[64], k[65], k[66]); dpx_sort3_desc(k[67], k[68], k[69]);
    dpx_sort3_desc(k[70], k[71], k[72]); dpx_sort3_desc(k[73], k[74], k[75]); dpx_sort3_desc(k[76], k[77], k[78]); dpx_sort3_desc(k[79], k[80], k[81]);
    dpx_sort3_desc(k[82], k[83], k[84]); dpx_sort3_desc(k[85], k[86], k[87]); dpx_maxmed3_desc(k[88], k[89], k[88], k[89], k[90]); dpx_sort3_desc(k[96], k[97], k[98]);
    dpx_sort3_desc(k[99], k[100], k[101]); dpx_sort3_desc(k[102], k[103], k[104]); dpx_sort3_desc(k[105], k[106], k[107]); dpx_sort3_desc(k[108], k[109], k[110]);
    dpx_sort3_desc(k[111], k[112], k[113]); dpx_sort3_desc(k[114], k[115], k[116]); dpx_sort3_desc(k[117], k[118], k[119]); dpx_maxmed3_desc(k[120], k[121], k[120], k[121], k[122]);
    k[15] = dpx_max2(k[15], k[57]); k[1] = dpx_max2(k[1], k[56]); k[2] = dpx_max2(k[2], k[55]); k[3] = dpx_max2(k[3], k[54]);
    k[4] = dpx_max2(k[4], k[53]); k[5] = dpx_max2(k[5], k[52]); k[6] = dpx_max2(k[6], k[51]); k[7] = dpx_max2(k[7], k[50]);
    k[8] = dpx_max2(k[8], k[49]); k[9] = dpx_max2(k[9], k[48]); k[10] = dpx_max2(k[10], k[47]); k[11] = dpx_max2(k[11], k[46]);
    k[12] = dpx_max2(k[12], k[45]); k[13] = dpx_max2(k[13], k[44]); k[14] = dpx_max2(k[14], k[43]); k[0] = dpx_max2(k[0], k[42]);
    k[16] = dpx_max2(k[16], k[41]); k[17] = dpx_max2(k[17], k[40]); k[18] = dpx_max2(k[18], k[39]); k[19] = dpx_max2(k[19], k[38]);
    k[20] = dpx_max2(k[20], k[37]); k[21] = dpx_max2(k[21], k[36]); k[22] = dpx_max2(k[22], k[35]); k[23] = dpx_max2(k[23], k[34]);
    k[24] = dpx_max2(k[24], k[33]); k[25] = dpx_max2(k[25], k[32]); k[64] = dpx_max2(k[64], k[121]); k[65] = dpx_max2(k[65], k[120]);
    k[66] = dpx_max2(k[66], k[119]); k[67] = dpx_max2(k[67], k[118]); k[68] = dpx_max2(k[68], k[117]); k[69] = dpx_max2(k[69], k[116]);
    k[70] = dpx_max2(k[70], k[115]); k[71] = dpx_max2(k[71], k[114]); k[72] = dpx_max2(k[72], k[113]); k[73] = dpx_max2(k[73], k[112]);
    k[74] = dpx_max2(k[74], k[111]); k[75] = dpx_max2(k[75], k[110]); k[76] = dpx_max2(k[76], k[109]); k[77] = dpx_max2(k[77], k[108]);
    k[78] = dpx_max2(k[78], k[107]); k[79] = dpx_max2(k[79], k[106]); k[80] = dpx_max2(k[80], k[105]); k[81] = dpx_max2(k[81], k[104]);
    k[82] = dpx_max2(k[82], k[103]); k[83] = dpx_max2(k[83], k[102]); k[84] = dpx_max2(k[84], k[101]); k[85] = dpx_max2(k[85], k[100]);
    k[86] = dpx_max2(k[86], k[99]); k[87] = dpx_max2(k[87], k[98]); k[88] = dpx_max2(k[88], k[97]); k[89] = dpx_max2(k[89], k[96]);
    dpx_sort2_desc(k[15], k[16]); dpx_sort2_desc(k[1], k[17]); dpx_sort2_desc(k[2], k[18]); dpx_sort2_desc(k[3], k[19]);
    dpx_sort2_desc(k[4], k[20]); dpx_sort2_desc(k[5], k[21]); dpx_sort2_desc(k[6], k[22]); dpx_sort2_desc(k[7], k[23]);
    dpx_sort2_desc(k[8], k[24]); dpx_sort2_desc(k[9], k[25]); dpx_sort2_desc(k[64], k[80]); dpx_sort2_desc(k[65], k[81]);
    dpx_sort2_desc(k[66], k[82]); dpx_sort2_desc(k[67], k[83]); dpx_sort2_desc(k[68], k[84]); dpx_sort2_desc(k[69], k[85]);
    dpx_sort2_desc(k[70], k[86]); dpx_sort2_desc(k[71], k[87]); dpx_sort2_desc(k[72], k[88]); dpx_sort2_desc(k[73], k[89]);
    dpx_sort2_desc(k[15], k[8]); dpx_sort2_desc(k[1], k[9]); dpx_sort2_desc(k[16], k[24]); dpx_sort2_desc(k[17], k[25]);
    dpx_sort2_desc(k[18], k[10]); dpx_sort2_desc(k[19], k[11]); dpx_sort2_desc(k[20], k[12]); dpx_sort2_desc(k[21], k[13]);
    dpx_sort2_desc(k[22], k[14]); dpx_sort2_desc(k[23], k[0]); dpx_sort2_desc(k[64], k[72]); dpx_sort2_desc(k[65], k[73]);
    dpx_sort2_desc(k[80], k[88]); dpx_sort2_desc(k[81], k[89]); dpx_sort2_desc(k[82], k[74]); dpx_sort2_desc(k[83], k[75]);
    dpx_sort2_desc(k[84], k[76]); dpx_sort2_desc(k[85], k[77]); dpx_sort2_desc(k[86], k[78]); dpx_sort2_desc(k[87], k[79]);
    dpx_sort2_desc(k[8], k[4]); dpx_sort2_desc(k[9], k[5]); dpx_sort2_desc(k[2], k[6]); dpx_sort2_desc(k[3], k[7]);
    dpx_sort2_desc(k[16], k[20]); dpx_sort2_desc(k[17], k[21]); dpx_sort2_desc(k[18], k[22]); dpx_sort2_desc(k[19], k[23]);
    dpx_sort2_desc(k[24], k[12]); dpx_sort2_desc(k[25], k[13]); dpx_sort2_desc(k[10], k[14]); dpx_sort2_desc(k[11], k[0]);
    dpx_sort2_desc(k[72], k[68]); dpx_sort2_desc(k[73], k[69]); dpx_sort2_desc(k[66], k[70]); dpx_sort2_desc(k[67], k[71]);
    dpx_sort2_desc(k[80], k[84]); dpx_sort2_desc(k[81], k[85]); dpx_sort2_desc(k[82], k[86]); dpx_sort2_desc(k[83], k[87]);
    dpx_sort2_desc(k[88], k[76]); dpx_sort2_desc(k[89], k[77]); dpx_sort2_desc(k[74], k[78]); dpx_sort2_desc(k[75], k[79]);
    dpx_sort2_desc(k[8], k[2]); dpx_sort2_desc(k[9], k[3]); dpx_sort2_desc(k[4], k[6]); dpx_sort2_desc(k[5], k[7]);
    dpx_sort2_desc(k[16], k[18]); dpx_sort2_desc(k[17], k[19]); dpx_sort2_desc(k[20], k[22]); dpx_sort2_desc(k[21], k[23]);
    dpx_sort2_desc(k[24], k[10]); dpx_sort2_desc(k[25], k[11]); dpx_sort2_desc(k[12], k[14]); dpx_sort2_desc(k[13], k[0]);
    dpx_sort2_desc(k[72], k[66]); dpx_sort2_desc(k[73], k[67]); dpx_sort2_desc(k[68], k[70]); dpx_sort2_desc(k[69], k[71]);
    dpx_sort2_desc(k[80], k[82]); dpx_sort2_desc(k[81], k[83]); dpx_sort2_desc(k[84], k[86]); dpx_sort2_desc(k[85], k[87]);
    dpx_sort2_desc(k[88], k[74]); dpx_sort2_desc(k[89], k[75]); dpx_sort2_desc(k[76], k[78]); dpx_sort2_desc(k[77], k[79]);
    dpx_sort2_desc(k[15], k[1]); dpx_sort2_desc(k[8], k[9]); dpx_sort2_desc(k[2], k[3]); dpx_sort2_desc(k[4], k[5]);
    dpx_sort2_desc(k[6], k[7]); dpx_sort2_desc(k[16], k[17]); dpx_sort2_desc(k[18], k[19]); dpx_sort2_desc(k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort2_desc(k[24], k[25]); dpx_sort2_desc(k[10], k[11]); dpx_sort2_desc(k[12], k[13]);
    dpx_sort2_desc(k[14], k[0]); dpx_sort2_desc(k[64], k[65]); dpx_sort2_desc(k[72], k[73]); dpx_sort2_desc(k[66], k[67]);
    dpx_sort2_desc(k[68], k[69]); dpx_sort2_desc(k[70], k[71]); dpx_sort2_desc(k[80], k[81]); dpx_sort2_desc(k[82], k[83]);
    dpx_sort2_desc(k[84], k[85]); dpx_sort2_desc(k[86], k[87]); dpx_sort2_desc(k[88], k[89]); dpx_sort2_desc(k[74], k[75]);
    dpx_sort2_desc(k[76], k[77]); dpx_sort2_desc(k[78], k[79]);
    k[15] = dpx_max2(k[15], k[79]); k[1] = dpx_max2(k[1], k[78]); k[8] = dpx_max2(k[8], k[77]); k[9] = dpx_max2(k[9], k[76]);
    k[2] = dpx_max2(k[2], k[75]); k[3] = dpx_max2(k[3], k[74]); k[4] = dpx_max2(k[4], k[89]); k[5] = dpx_max2(k[5], k[88]);
    k[6] = dpx_max2(k[6], k[87]); k[7] = dpx_max2(k[7], k[86]); k[16] = dpx_max2(k[16], k[85]); k[17] = dpx_max2(k[17], k[84]);
    k[18] = dpx_max2(k[18], k[83]); k[19] = dpx_max2(k[19], k[82]); k[20] = dpx_max2(k[20], k[81]); k[21] = dpx_max2(k[21], k[80]);
    k[22] = dpx_max2(k[22], k[71]); k[23] = dpx_max2(k[23], k[70]); k[24] = dpx_max2(k[24], k[69]); k[25] = dpx_max2(k[25], k[68]);
    k[10] = dpx_max2(k[10], k[67]); k[11] = dpx_max2(k[11], k[66]); k[12] = dpx_max2(k[12], k[73]); k[13] = dpx_max2(k[13], k[72]);
    k[14] = dpx_max2(k[14], k[65]); k[0] = dpx_max2(k[0], k[64]); k[8] = dpx_min3(k[15], k[1], k[8]); k[3] = dpx_min3(k[9], k[2], k[3]);
    k[6] = dpx_min3(k[4], k[5], k[6]); k[17] = dpx_min3(k[7], k[16], k[17]); k[20] = dpx_min3(k[18], k[19], k[20]); k[23] = dpx_min3(k[21], k[22], k[23]);
    k[10] = dpx_min3(k[24], k[25], k[10]); k[13] = dpx_min3(k[11], k[12], k[13]); k[0] = dpx_min2(k[14], k[0]); k[6] = dpx_min3(k[8], k[3], k[6]);
    k[23] = dpx_min3(k[17], k[20], k[23]); k[0] = dpx_min3(k[10], k[13], k[0]); k[0] = dpx_min3(k[6], k[23], k[0]);
    return key_to_float(k[0]);
}

// GRPO_Winsor_8_k1 (G=8, D=3 exact depth-optimal!)
SEG_RLVR_HD void grpo_winsor_8_k1_dpx3(const float in[8], float& out_max, float& out_hi_clip, float& out_lo_clip, float& out_min) {
    KeyT k[8];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 8; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[0], k[3], k[6]);
    dpx_sort2_desc(k[1], k[4]); dpx_sort3_desc(k[2], k[5], k[7]);
    k[3] = dpx_max3(k[3], k[1], k[2]); k[6] = dpx_min3(k[5], k[4], k[6]);
    out_max     = key_to_float(k[0]);
    out_hi_clip = key_to_float(k[3]);
    out_lo_clip = key_to_float(k[6]);
    out_min     = key_to_float(k[7]);
}

// GRPO_Winsor_64_k2 (G=64, k=2, 2^64 UNSAT)
SEG_RLVR_HD void grpo_winsor_64_k2_dpx3(const float in[64], float& out_max, float& out_hi_clip, float& out_lo_clip, float& out_min) {
    KeyT k[64];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 64; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort2_desc(k[38], k[39]); dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]); dpx_sort2_desc(k[46], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[59], k[60], k[61]); dpx_sort2_desc(k[62], k[63]);
    dpx_sort2_desc(k[0], k[3]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_sort3_desc(k[2], k[5], k[7]); dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]); dpx_sort3_desc(k[10], k[13], k[15]); dpx_sort2_desc(k[16], k[19]); dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]); dpx_sort2_desc(k[24], k[27]); dpx_sort3_desc(k[25], k[28], k[30]); dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]); dpx_sort3_desc(k[33], k[36], k[38]); dpx_sort3_desc(k[34], k[37], k[39]); dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]); dpx_sort3_desc(k[42], k[45], k[47]); dpx_sort2_desc(k[48], k[51]); dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]); dpx_sort2_desc(k[56], k[59]); dpx_sort3_desc(k[57], k[60], k[62]); dpx_sort3_desc(k[58], k[61], k[63]);
    dpx_minmax3_desc(k[2], k[4], k[2], k[3], k[4]); dpx_minmax3_desc(k[10], k[12], k[10], k[11], k[12]); dpx_minmax3_desc(k[18], k[20], k[18], k[19], k[20]); dpx_minmax3_desc(k[26], k[28], k[26], k[27], k[28]);
    dpx_minmax3_desc(k[34], k[36], k[34], k[35], k[36]); dpx_minmax3_desc(k[42], k[44], k[42], k[43], k[44]); dpx_minmax3_desc(k[50], k[52], k[50], k[51], k[52]); dpx_minmax3_desc(k[58], k[60], k[58], k[59], k[60]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort3_desc(k[4], k[5], k[6]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[20], k[21], k[22]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[36], k[37], k[38]); dpx_sort3_desc(k[40], k[41], k[42]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[52], k[53], k[54]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[60], k[61], k[62]);
    k[0] = dpx_max2(k[0], k[10]); k[1] = dpx_max2(k[1], k[9]); k[2] = dpx_max2(k[2], k[8]); k[15] = dpx_min2(k[4], k[15]);
    k[14] = dpx_min2(k[5], k[14]); k[13] = dpx_min2(k[6], k[13]); k[12] = dpx_min2(k[7], k[12]); k[16] = dpx_max2(k[16], k[26]);
    k[17] = dpx_max2(k[17], k[25]); k[18] = dpx_max2(k[18], k[24]); k[31] = dpx_min2(k[20], k[31]); k[30] = dpx_min2(k[21], k[30]);
    k[29] = dpx_min2(k[22], k[29]); k[28] = dpx_min2(k[23], k[28]); k[32] = dpx_max2(k[32], k[42]); k[33] = dpx_max2(k[33], k[41]);
    k[34] = dpx_max2(k[34], k[40]); k[47] = dpx_min2(k[36], k[47]); k[46] = dpx_min2(k[37], k[46]); k[45] = dpx_min2(k[38], k[45]);
    k[44] = dpx_min2(k[39], k[44]); k[48] = dpx_max2(k[48], k[58]); k[49] = dpx_max2(k[49], k[57]); k[50] = dpx_max2(k[50], k[56]);
    k[63] = dpx_min2(k[52], k[63]); k[62] = dpx_min2(k[53], k[62]); k[61] = dpx_min2(k[54], k[61]); k[60] = dpx_min2(k[55], k[60]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort2_desc(k[12], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort2_desc(k[28], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort2_desc(k[44], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort2_desc(k[60], k[63]);
    dpx_medmin3_desc(k[13], k[14], k[12], k[13], k[14]); dpx_medmin3_desc(k[29], k[30], k[28], k[29], k[30]); dpx_medmin3_desc(k[45], k[46], k[44], k[45], k[46]); dpx_medmin3_desc(k[61], k[62], k[60], k[61], k[62]);
    k[0] = dpx_max2(k[0], k[18]); k[1] = dpx_max2(k[1], k[17]); k[2] = dpx_max2(k[2], k[16]); k[32] = dpx_max2(k[32], k[50]);
    k[33] = dpx_max2(k[33], k[49]); k[34] = dpx_max2(k[34], k[48]); k[31] = dpx_min2(k[13], k[31]); k[30] = dpx_min2(k[14], k[30]);
    k[29] = dpx_min2(k[15], k[29]); k[63] = dpx_min2(k[45], k[63]); k[62] = dpx_min2(k[46], k[62]); k[61] = dpx_min2(k[47], k[61]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[31], k[30], k[29]); dpx_sort3_desc(k[63], k[62], k[61]);
    dpx_sort2_desc(k[0], k[32]);
    k[1] = dpx_max2(k[1], k[33]); k[2] = dpx_max2(k[2], k[34]);
    dpx_sort2_desc(k[29], k[61]);
    k[62] = dpx_min2(k[30], k[62]); k[63] = dpx_min2(k[31], k[63]); k[1] = dpx_min2(k[32], k[1]); k[62] = dpx_max2(k[62], k[29]);
    k[2] = dpx_max2(k[2], k[1]); k[63] = dpx_min2(k[62], k[63]);
    out_max     = key_to_float(k[0]);
    out_hi_clip = key_to_float(k[2]);
    out_lo_clip = key_to_float(k[63]);
    out_min     = key_to_float(k[61]);
}

// GRPO_Winsor_64_k4 (G=64, k=4, 2^64 UNSAT)
SEG_RLVR_HD void grpo_winsor_64_k4_dpx3(const float in[64], float& out_max, float& out_hi_clip, float& out_lo_clip, float& out_min) {
    KeyT k[64];
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int i = 0; i < 64; ++i) k[i] = canonicalize_key(in[i]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort3_desc(k[3], k[4], k[5]); dpx_sort2_desc(k[6], k[7]); dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]); dpx_sort2_desc(k[14], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[27], k[28], k[29]); dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[35], k[36], k[37]); dpx_sort2_desc(k[38], k[39]); dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]); dpx_sort2_desc(k[46], k[47]); dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[59], k[60], k[61]); dpx_sort2_desc(k[62], k[63]);
    dpx_sort2_desc(k[0], k[3]); dpx_sort3_desc(k[1], k[4], k[6]); dpx_sort3_desc(k[2], k[5], k[7]); dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]); dpx_sort3_desc(k[10], k[13], k[15]); dpx_sort2_desc(k[16], k[19]); dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]); dpx_sort2_desc(k[24], k[27]); dpx_sort3_desc(k[25], k[28], k[30]); dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]); dpx_sort3_desc(k[33], k[36], k[38]); dpx_sort3_desc(k[34], k[37], k[39]); dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]); dpx_sort3_desc(k[42], k[45], k[47]); dpx_sort2_desc(k[48], k[51]); dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]); dpx_sort2_desc(k[56], k[59]); dpx_sort3_desc(k[57], k[60], k[62]); dpx_sort3_desc(k[58], k[61], k[63]);
    dpx_sort3_desc(k[2], k[3], k[4]); dpx_sort3_desc(k[10], k[11], k[12]); dpx_sort3_desc(k[18], k[19], k[20]); dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]); dpx_sort3_desc(k[42], k[43], k[44]); dpx_sort3_desc(k[50], k[51], k[52]); dpx_sort3_desc(k[58], k[59], k[60]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_sort3_desc(k[4], k[5], k[6]); dpx_sort3_desc(k[8], k[9], k[10]); dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]); dpx_sort3_desc(k[20], k[21], k[22]); dpx_sort3_desc(k[24], k[25], k[26]); dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]); dpx_sort3_desc(k[36], k[37], k[38]); dpx_sort3_desc(k[40], k[41], k[42]); dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]); dpx_sort3_desc(k[52], k[53], k[54]); dpx_sort3_desc(k[56], k[57], k[58]); dpx_sort3_desc(k[60], k[61], k[62]);
    dpx_sort2_desc(k[0], k[10]); dpx_sort2_desc(k[1], k[9]); dpx_sort2_desc(k[2], k[8]); dpx_sort2_desc(k[4], k[15]);
    dpx_sort2_desc(k[5], k[14]); dpx_sort2_desc(k[6], k[13]); dpx_sort2_desc(k[7], k[12]); dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]); dpx_sort2_desc(k[18], k[24]); dpx_sort2_desc(k[20], k[31]); dpx_sort2_desc(k[21], k[30]);
    dpx_sort2_desc(k[22], k[29]); dpx_sort2_desc(k[23], k[28]); dpx_sort2_desc(k[32], k[42]); dpx_sort2_desc(k[33], k[41]);
    dpx_sort2_desc(k[34], k[40]); dpx_sort2_desc(k[36], k[47]); dpx_sort2_desc(k[37], k[46]); dpx_sort2_desc(k[38], k[45]);
    dpx_sort2_desc(k[39], k[44]); dpx_sort2_desc(k[48], k[58]); dpx_sort2_desc(k[49], k[57]); dpx_sort2_desc(k[50], k[56]);
    dpx_sort2_desc(k[52], k[63]); dpx_sort2_desc(k[53], k[62]); dpx_sort2_desc(k[54], k[61]); dpx_sort2_desc(k[55], k[60]);
    dpx_sort3_desc(k[0], k[1], k[2]); dpx_minmax3_desc(k[3], k[10], k[3], k[6], k[10]); dpx_minmax3_desc(k[4], k[9], k[4], k[7], k[9]); dpx_minmax3_desc(k[5], k[11], k[5], k[8], k[11]);
    dpx_sort2_desc(k[12], k[15]); dpx_sort3_desc(k[16], k[17], k[18]); dpx_minmax3_desc(k[19], k[26], k[19], k[22], k[26]); dpx_minmax3_desc(k[20], k[25], k[20], k[23], k[25]);
    dpx_minmax3_desc(k[21], k[27], k[21], k[24], k[27]); dpx_sort2_desc(k[28], k[31]); dpx_sort3_desc(k[32], k[33], k[34]); dpx_minmax3_desc(k[35], k[42], k[35], k[38], k[42]);
    dpx_minmax3_desc(k[36], k[41], k[36], k[39], k[41]); dpx_minmax3_desc(k[37], k[43], k[37], k[40], k[43]); dpx_sort2_desc(k[44], k[47]); dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_minmax3_desc(k[51], k[58], k[51], k[54], k[58]); dpx_minmax3_desc(k[52], k[57], k[52], k[55], k[57]); dpx_minmax3_desc(k[53], k[59], k[53], k[56], k[59]); dpx_sort2_desc(k[60], k[63]);
    dpx_maxmed3_desc(k[3], k[4], k[3], k[4], k[5]);
    k[11] = dpx_min3(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]); dpx_maxmed3_desc(k[19], k[20], k[19], k[20], k[21]);
    k[27] = dpx_min3(k[25], k[26], k[27]);
    dpx_sort3_desc(k[28], k[29], k[30]); dpx_maxmed3_desc(k[35], k[36], k[35], k[36], k[37]);
    k[43] = dpx_min3(k[41], k[42], k[43]);
    dpx_sort3_desc(k[44], k[45], k[46]); dpx_maxmed3_desc(k[51], k[52], k[51], k[52], k[53]);
    k[59] = dpx_min3(k[57], k[58], k[59]);
    dpx_sort3_desc(k[60], k[61], k[62]);
    k[0] = dpx_max2(k[0], k[20]); k[1] = dpx_max2(k[1], k[19]); k[2] = dpx_max2(k[2], k[18]); k[3] = dpx_max2(k[3], k[17]);
    k[4] = dpx_max2(k[4], k[16]); k[32] = dpx_max2(k[32], k[52]); k[33] = dpx_max2(k[33], k[51]); k[34] = dpx_max2(k[34], k[50]);
    k[35] = dpx_max2(k[35], k[49]); k[36] = dpx_max2(k[36], k[48]); k[31] = dpx_min2(k[11], k[31]); k[30] = dpx_min2(k[12], k[30]);
    k[29] = dpx_min2(k[13], k[29]); k[28] = dpx_min2(k[14], k[28]); k[27] = dpx_min2(k[15], k[27]); k[63] = dpx_min2(k[43], k[63]);
    k[62] = dpx_min2(k[44], k[62]); k[61] = dpx_min2(k[45], k[61]); k[60] = dpx_min2(k[46], k[60]); k[59] = dpx_min2(k[47], k[59]);
    dpx_sort2_desc(k[0], k[4]); dpx_sort2_desc(k[32], k[36]); dpx_sort2_desc(k[31], k[27]); dpx_sort2_desc(k[63], k[59]);
    dpx_sort2_desc(k[4], k[2]); dpx_sort2_desc(k[1], k[3]); dpx_sort2_desc(k[36], k[34]); dpx_sort2_desc(k[33], k[35]);
    dpx_sort2_desc(k[31], k[29]); dpx_sort2_desc(k[30], k[28]); dpx_sort2_desc(k[63], k[61]); dpx_sort2_desc(k[62], k[60]);
    dpx_sort2_desc(k[4], k[1]); dpx_sort2_desc(k[2], k[3]); dpx_sort2_desc(k[36], k[33]); dpx_sort2_desc(k[34], k[35]);
    dpx_sort2_desc(k[31], k[30]); dpx_sort2_desc(k[29], k[28]); dpx_sort2_desc(k[63], k[62]); dpx_sort2_desc(k[61], k[60]);
    dpx_sort2_desc(k[0], k[32]);
    k[36] = dpx_min2(k[4], k[36]); k[1] = dpx_max2(k[1], k[33]); k[2] = dpx_max2(k[2], k[34]); k[3] = dpx_max2(k[3], k[35]);
    dpx_sort2_desc(k[27], k[59]);
    k[28] = dpx_max2(k[28], k[60]); k[61] = dpx_min2(k[29], k[61]); k[62] = dpx_min2(k[30], k[62]); k[63] = dpx_min2(k[31], k[63]);
    k[2] = dpx_min2(k[32], k[2]); k[1] = dpx_min2(k[36], k[1]); k[27] = dpx_max2(k[27], k[62]); k[28] = dpx_max2(k[28], k[61]);
    k[3] = dpx_max3(k[3], k[2], k[1]); k[63] = dpx_min3(k[27], k[28], k[63]);
    out_max     = key_to_float(k[0]);
    out_hi_clip = key_to_float(k[3]);
    out_lo_clip = key_to_float(k[63]);
    out_min     = key_to_float(k[59]);
}

// ============================================================================
// 4. Pure-Float32 Warp32 Pure-XOR Select_3/4/6/7/8(32) (fminf/fmaxf, ZERO bitcast!)
// ============================================================================

// Native-float32 Warp32 Pure-XOR Select_3(32): 11 shfl.sync.bfly stages, out_lane=16, ZERO float<->int32 bitcast!
#if !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
SEG_RLVR_HD bool warp32_select_3_pure_float_fork_mask(
    float score, int lane, float* out_threshold = nullptr, uint32_t* out_mask = nullptr)
{
    float v = (score == 0.0f) ? 0.0f : score;
    const float v_orig = v;
    static constexpr int kMasks[11] = {1, 2, 4, 8, 16, 7, 8, 6, 11, 4, 13};
    static constexpr uint32_t kDirs[11] = {0x5555aaaau, 0x3333ccccu, 0x0f0ff0f0u, 0x00ffff00u, 0xffff0000u, 0x96960f0fu, 0x4ab500ffu, 0x991b0f0fu, 0xd24b00ffu, 0x3c690f0fu, 0x00ff00ffu};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int s = 0; s < 11; ++s) {
#if defined(__HIP_PLATFORM_AMD__)
        float pv = __shfl_xor(v, kMasks[s], 32);
#else
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v, kMasks[s]);
#endif
        bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
        v = keep_max ? fmaxf(v, pv) : fminf(v, pv);
    }
#if defined(__HIP_PLATFORM_AMD__)
    float t_k = __shfl(v, 16, 32);
#else
    float t_k = __shfl_sync(0xFFFFFFFFu, v, 16);
#endif
    if (out_threshold) *out_threshold = t_k;
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t gt_mask = static_cast<uint32_t>(__ballot(v_orig > t_k));
    uint32_t eq_mask = static_cast<uint32_t>(__ballot(v_orig == t_k));
#else
    uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, v_orig > t_k);
    uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, v_orig == t_k);
#endif
    int rem = 3 - __popc(gt_mask);
    uint32_t below = (1u << lane) - 1u;
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popc(eq_mask & below) < rem));
    if (out_mask) {
#if defined(__HIP_PLATFORM_AMD__)
        *out_mask = static_cast<uint32_t>(__ballot(keep));
#else
        *out_mask = __ballot_sync(0xFFFFFFFFu, keep);
#endif
    }
    return keep;
}
#endif

inline uint32_t host_sim_warp32_select_3_pure_float(const float scores[32], float* out_threshold = nullptr) {
    float v[32], orig[32];
    for (int i = 0; i < 32; ++i) v[i] = orig[i] = (scores[i] == 0.0f) ? 0.0f : scores[i];
    static constexpr int kMasks[11] = {1, 2, 4, 8, 16, 7, 8, 6, 11, 4, 13};
    static constexpr uint32_t kDirs[11] = {0x5555aaaau, 0x3333ccccu, 0x0f0ff0f0u, 0x00ffff00u, 0xffff0000u, 0x96960f0fu, 0x4ab500ffu, 0x991b0f0fu, 0xd24b00ffu, 0x3c690f0fu, 0x00ff00ffu};
    for (int s = 0; s < 11; ++s) {
        float nxt[32];
        for (int lane = 0; lane < 32; ++lane) {
            float pv = v[lane ^ kMasks[s]];
            bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
            nxt[lane] = keep_max ? fmaxf(v[lane], pv) : fminf(v[lane], pv);
        }
        for (int lane = 0; lane < 32; ++lane) v[lane] = nxt[lane];
    }
    float t_k = v[16];
    if (out_threshold) *out_threshold = t_k;
    uint32_t gt_mask = 0u, eq_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1u << lane);
        if (orig[lane] == t_k) eq_mask |= (1u << lane);
    }
    int rem = 3 - __builtin_popcount(gt_mask);
    uint32_t keep_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (__builtin_popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1u << lane);
    }
    return keep_mask;
}

// Native-float32 Warp32 Pure-XOR Select_4(32): 12 shfl.sync.bfly stages, out_lane=3, ZERO float<->int32 bitcast!
#if !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
SEG_RLVR_HD bool warp32_select_4_pure_float_fork_mask(
    float score, int lane, float* out_threshold = nullptr, uint32_t* out_mask = nullptr)
{
    float v = (score == 0.0f) ? 0.0f : score;
    const float v_orig = v;
    static constexpr int kMasks[12] = {1, 2, 1, 4, 2, 1, 8, 2, 1, 16, 2, 1};
    static constexpr uint32_t kDirs[12] = {0x69696969u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x33333333u, 0x55555555u};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int s = 0; s < 12; ++s) {
#if defined(__HIP_PLATFORM_AMD__)
        float pv = __shfl_xor(v, kMasks[s], 32);
#else
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v, kMasks[s]);
#endif
        bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
        v = keep_max ? fmaxf(v, pv) : fminf(v, pv);
    }
#if defined(__HIP_PLATFORM_AMD__)
    float t_k = __shfl(v, 3, 32);
#else
    float t_k = __shfl_sync(0xFFFFFFFFu, v, 3);
#endif
    if (out_threshold) *out_threshold = t_k;
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t gt_mask = static_cast<uint32_t>(__ballot(v_orig > t_k));
    uint32_t eq_mask = static_cast<uint32_t>(__ballot(v_orig == t_k));
#else
    uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, v_orig > t_k);
    uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, v_orig == t_k);
#endif
    int rem = 4 - __popc(gt_mask);
    uint32_t below = (1u << lane) - 1u;
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popc(eq_mask & below) < rem));
    if (out_mask) {
#if defined(__HIP_PLATFORM_AMD__)
        *out_mask = static_cast<uint32_t>(__ballot(keep));
#else
        *out_mask = __ballot_sync(0xFFFFFFFFu, keep);
#endif
    }
    return keep;
}
#endif

inline uint32_t host_sim_warp32_select_4_pure_float(const float scores[32], float* out_threshold = nullptr) {
    float v[32], orig[32];
    for (int i = 0; i < 32; ++i) v[i] = orig[i] = (scores[i] == 0.0f) ? 0.0f : scores[i];
    static constexpr int kMasks[12] = {1, 2, 1, 4, 2, 1, 8, 2, 1, 16, 2, 1};
    static constexpr uint32_t kDirs[12] = {0x69696969u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x33333333u, 0x55555555u};
    for (int s = 0; s < 12; ++s) {
        float nxt[32];
        for (int lane = 0; lane < 32; ++lane) {
            float pv = v[lane ^ kMasks[s]];
            bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
            nxt[lane] = keep_max ? fmaxf(v[lane], pv) : fminf(v[lane], pv);
        }
        for (int lane = 0; lane < 32; ++lane) v[lane] = nxt[lane];
    }
    float t_k = v[3];
    if (out_threshold) *out_threshold = t_k;
    uint32_t gt_mask = 0u, eq_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1u << lane);
        if (orig[lane] == t_k) eq_mask |= (1u << lane);
    }
    int rem = 4 - __builtin_popcount(gt_mask);
    uint32_t keep_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (__builtin_popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1u << lane);
    }
    return keep_mask;
}

// Native-float32 Warp32 Pure-XOR Select_6(32): 13 shfl.sync.bfly stages, out_lane=16, ZERO float<->int32 bitcast!
#if !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
SEG_RLVR_HD bool warp32_select_6_pure_float_fork_mask(
    float score, int lane, float* out_threshold = nullptr, uint32_t* out_mask = nullptr)
{
    float v = (score == 0.0f) ? 0.0f : score;
    const float v_orig = v;
    static constexpr int kMasks[13] = {1, 2, 4, 8, 16, 7, 8, 1, 2, 4, 8, 2, 1};
    static constexpr uint32_t kDirs[13] = {0x5555aaaau, 0x3333ccccu, 0x0f0ff0f0u, 0x00ffff00u, 0xffff0000u, 0x8e8e0f0fu, 0x827d00ffu, 0x65595555u, 0x3c393333u, 0x1e1e0f0fu, 0x0df200ffu, 0x33333333u, 0xaaa95555u};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int s = 0; s < 13; ++s) {
#if defined(__HIP_PLATFORM_AMD__)
        float pv = __shfl_xor(v, kMasks[s], 32);
#else
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v, kMasks[s]);
#endif
        bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
        v = keep_max ? fmaxf(v, pv) : fminf(v, pv);
    }
#if defined(__HIP_PLATFORM_AMD__)
    float t_k = __shfl(v, 16, 32);
#else
    float t_k = __shfl_sync(0xFFFFFFFFu, v, 16);
#endif
    if (out_threshold) *out_threshold = t_k;
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t gt_mask = static_cast<uint32_t>(__ballot(v_orig > t_k));
    uint32_t eq_mask = static_cast<uint32_t>(__ballot(v_orig == t_k));
#else
    uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, v_orig > t_k);
    uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, v_orig == t_k);
#endif
    int rem = 6 - __popc(gt_mask);
    uint32_t below = (1u << lane) - 1u;
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popc(eq_mask & below) < rem));
    if (out_mask) {
#if defined(__HIP_PLATFORM_AMD__)
        *out_mask = static_cast<uint32_t>(__ballot(keep));
#else
        *out_mask = __ballot_sync(0xFFFFFFFFu, keep);
#endif
    }
    return keep;
}
#endif

inline uint32_t host_sim_warp32_select_6_pure_float(const float scores[32], float* out_threshold = nullptr) {
    float v[32], orig[32];
    for (int i = 0; i < 32; ++i) v[i] = orig[i] = (scores[i] == 0.0f) ? 0.0f : scores[i];
    static constexpr int kMasks[13] = {1, 2, 4, 8, 16, 7, 8, 1, 2, 4, 8, 2, 1};
    static constexpr uint32_t kDirs[13] = {0x5555aaaau, 0x3333ccccu, 0x0f0ff0f0u, 0x00ffff00u, 0xffff0000u, 0x8e8e0f0fu, 0x827d00ffu, 0x65595555u, 0x3c393333u, 0x1e1e0f0fu, 0x0df200ffu, 0x33333333u, 0xaaa95555u};
    for (int s = 0; s < 13; ++s) {
        float nxt[32];
        for (int lane = 0; lane < 32; ++lane) {
            float pv = v[lane ^ kMasks[s]];
            bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
            nxt[lane] = keep_max ? fmaxf(v[lane], pv) : fminf(v[lane], pv);
        }
        for (int lane = 0; lane < 32; ++lane) v[lane] = nxt[lane];
    }
    float t_k = v[16];
    if (out_threshold) *out_threshold = t_k;
    uint32_t gt_mask = 0u, eq_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1u << lane);
        if (orig[lane] == t_k) eq_mask |= (1u << lane);
    }
    int rem = 6 - __builtin_popcount(gt_mask);
    uint32_t keep_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (__builtin_popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1u << lane);
    }
    return keep_mask;
}

// Native-float32 Warp32 Pure-XOR Select_7(32): 14 shfl.sync.bfly stages, out_lane=6, ZERO float<->int32 bitcast!
#if !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
SEG_RLVR_HD bool warp32_select_7_pure_float_fork_mask(
    float score, int lane, float* out_threshold = nullptr, uint32_t* out_mask = nullptr)
{
    float v = (score == 0.0f) ? 0.0f : score;
    const float v_orig = v;
    static constexpr int kMasks[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
    static constexpr uint32_t kDirs[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int s = 0; s < 14; ++s) {
#if defined(__HIP_PLATFORM_AMD__)
        float pv = __shfl_xor(v, kMasks[s], 32);
#else
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v, kMasks[s]);
#endif
        bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
        v = keep_max ? fmaxf(v, pv) : fminf(v, pv);
    }
#if defined(__HIP_PLATFORM_AMD__)
    float t_k = __shfl(v, 6, 32);
#else
    float t_k = __shfl_sync(0xFFFFFFFFu, v, 6);
#endif
    if (out_threshold) *out_threshold = t_k;
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t gt_mask = static_cast<uint32_t>(__ballot(v_orig > t_k));
    uint32_t eq_mask = static_cast<uint32_t>(__ballot(v_orig == t_k));
#else
    uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, v_orig > t_k);
    uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, v_orig == t_k);
#endif
    int rem = 7 - __popc(gt_mask);
    uint32_t below = (1u << lane) - 1u;
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popc(eq_mask & below) < rem));
    if (out_mask) {
#if defined(__HIP_PLATFORM_AMD__)
        *out_mask = static_cast<uint32_t>(__ballot(keep));
#else
        *out_mask = __ballot_sync(0xFFFFFFFFu, keep);
#endif
    }
    return keep;
}
#endif

inline uint32_t host_sim_warp32_select_7_pure_float(const float scores[32], float* out_threshold = nullptr) {
    float v[32], orig[32];
    for (int i = 0; i < 32; ++i) v[i] = orig[i] = (scores[i] == 0.0f) ? 0.0f : scores[i];
    static constexpr int kMasks[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
    static constexpr uint32_t kDirs[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    for (int s = 0; s < 14; ++s) {
        float nxt[32];
        for (int lane = 0; lane < 32; ++lane) {
            float pv = v[lane ^ kMasks[s]];
            bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
            nxt[lane] = keep_max ? fmaxf(v[lane], pv) : fminf(v[lane], pv);
        }
        for (int lane = 0; lane < 32; ++lane) v[lane] = nxt[lane];
    }
    float t_k = v[6];
    if (out_threshold) *out_threshold = t_k;
    uint32_t gt_mask = 0u, eq_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1u << lane);
        if (orig[lane] == t_k) eq_mask |= (1u << lane);
    }
    int rem = 7 - __builtin_popcount(gt_mask);
    uint32_t keep_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (__builtin_popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1u << lane);
    }
    return keep_mask;
}

// Native-float32 Warp32 Pure-XOR Select_8(32): 14 shfl.sync.bfly stages, out_lane=7, ZERO float<->int32 bitcast!
#if !defined(SORTFORGE_SEG_RLVR_HOST_SIM)
SEG_RLVR_HD bool warp32_select_8_pure_float_fork_mask(
    float score, int lane, float* out_threshold = nullptr, uint32_t* out_mask = nullptr)
{
    float v = (score == 0.0f) ? 0.0f : score;
    const float v_orig = v;
    static constexpr int kMasks[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
    static constexpr uint32_t kDirs[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
#if defined(__CUDACC__) || defined(__HIPCC__)
    #pragma unroll
#endif
    for (int s = 0; s < 14; ++s) {
#if defined(__HIP_PLATFORM_AMD__)
        float pv = __shfl_xor(v, kMasks[s], 32);
#else
        float pv = __shfl_xor_sync(0xFFFFFFFFu, v, kMasks[s]);
#endif
        bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
        v = keep_max ? fmaxf(v, pv) : fminf(v, pv);
    }
#if defined(__HIP_PLATFORM_AMD__)
    float t_k = __shfl(v, 7, 32);
#else
    float t_k = __shfl_sync(0xFFFFFFFFu, v, 7);
#endif
    if (out_threshold) *out_threshold = t_k;
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t gt_mask = static_cast<uint32_t>(__ballot(v_orig > t_k));
    uint32_t eq_mask = static_cast<uint32_t>(__ballot(v_orig == t_k));
#else
    uint32_t gt_mask = __ballot_sync(0xFFFFFFFFu, v_orig > t_k);
    uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, v_orig == t_k);
#endif
    int rem = 8 - __popc(gt_mask);
    uint32_t below = (1u << lane) - 1u;
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popc(eq_mask & below) < rem));
    if (out_mask) {
#if defined(__HIP_PLATFORM_AMD__)
        *out_mask = static_cast<uint32_t>(__ballot(keep));
#else
        *out_mask = __ballot_sync(0xFFFFFFFFu, keep);
#endif
    }
    return keep;
}
#endif

inline uint32_t host_sim_warp32_select_8_pure_float(const float scores[32], float* out_threshold = nullptr) {
    float v[32], orig[32];
    for (int i = 0; i < 32; ++i) v[i] = orig[i] = (scores[i] == 0.0f) ? 0.0f : scores[i];
    static constexpr int kMasks[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
    static constexpr uint32_t kDirs[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    for (int s = 0; s < 14; ++s) {
        float nxt[32];
        for (int lane = 0; lane < 32; ++lane) {
            float pv = v[lane ^ kMasks[s]];
            bool keep_max = ((kDirs[s] >> lane) & 1u) != 0u;
            nxt[lane] = keep_max ? fmaxf(v[lane], pv) : fminf(v[lane], pv);
        }
        for (int lane = 0; lane < 32; ++lane) v[lane] = nxt[lane];
    }
    float t_k = v[7];
    if (out_threshold) *out_threshold = t_k;
    uint32_t gt_mask = 0u, eq_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1u << lane);
        if (orig[lane] == t_k) eq_mask |= (1u << lane);
    }
    int rem = 8 - __builtin_popcount(gt_mask);
    uint32_t keep_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (__builtin_popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1u << lane);
    }
    return keep_mask;
}

} // namespace seg_rlvr_ext
} // namespace sortforge
