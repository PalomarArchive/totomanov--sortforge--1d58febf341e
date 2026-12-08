// ============================================================================
// MMA-FragNet Extended Hardware-Layout Library (`mma_fragnet_ext.cuh`)
// Targets:
//   - NVIDIA SM90 Hopper / SM100 Blackwell (`mma.m16n8k16` 4x2, `wgmma` 4x16/4x32,
//     `tcgen05` TMEM Pair 2x16/2x32) with DPX `__vimin3`/`__vimax3` + `lop3.b32 0x96`
//   - AMD CDNA 3/4 MI355X (`MFMA` 16x2/16x4 Wave64) with native
//     `__builtin_amdgcn_fmed3f` (`v_med3_f32`) + `__shfl_xor(..., 64)`
//
// Zero Shared Memory / Zero LDS / Zero Barriers / Zero Cross-Row Interference!
// Define `MMA_FRAGNET_EXT_HOST_SIM` before including for exact CPU simulation.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include "dpx_common.cuh"

#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
  #if defined(__HIP_PLATFORM_AMD__)
    #include <hip/hip_runtime.h>
  #else
    #include <cuda_runtime.h>
  #endif
  #define MMA_EXT_HD __device__ __forceinline__
#else
  #include <algorithm>
  #include <cassert>
  #define MMA_EXT_HD inline
#endif

namespace mma_fragnet_ext {

// ============================================================================
// 1. Exact IEEE-754 Order-Preserving Bitcasts & Packed (fp32, uint16_idx) KV
// ============================================================================
MMA_EXT_HD uint32_t float_as_u32(float f) {
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
    return __float_as_uint(f);
#else
    uint32_t u = 0; std::memcpy(&u, &f, sizeof(u)); return u;
#endif
}

MMA_EXT_HD float u32_as_float(uint32_t u) {
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
    return __uint_as_float(u);
#else
    float f = 0.0f; std::memcpy(&f, &u, sizeof(f)); return f;
#endif
}

MMA_EXT_HD int32_t float_to_sortable_i32(float f) { return sortforge::dpx::float_to_sortable_i32(f); }
MMA_EXT_HD float i32_to_float(int32_t k) { return sortforge::dpx::sortable_i32_to_float(k); }

MMA_EXT_HD uint32_t float_to_sortable_u32(float f) {
    uint32_t u = float_as_u32(f);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u;
    return u ^ mask;
}

MMA_EXT_HD float u32_to_float(uint32_t k) {
    uint32_t mask = ((k >> 31) - 1u) | 0x80000000u;
    return u32_as_float(k ^ mask);
}

MMA_EXT_HD uint64_t pack_fp32_u16_desc(float score, uint16_t idx) {
    return (static_cast<uint64_t>(float_to_sortable_u32(score)) << 16) |
           static_cast<uint64_t>(static_cast<uint16_t>(~idx));
}

MMA_EXT_HD float unpack_kv_score(uint64_t kv) {
    return u32_to_float(static_cast<uint32_t>(kv >> 16));
}

MMA_EXT_HD uint16_t unpack_kv_idx_desc(uint64_t kv) {
    return static_cast<uint16_t>(~static_cast<uint16_t>(kv & 0xffffu));
}

// ============================================================================
// 2. Scalar Min/Max, NVIDIA SM90/SM100 DPX Sort3, and AMD CDNA 3/4 v_med3_f32
// ============================================================================
template <typename T>
MMA_EXT_HD T fn_min(T a, T b) { return (a < b) ? a : b; }

template <typename T>
MMA_EXT_HD T fn_max(T a, T b) { return (a > b) ? a : b; }

template <>
MMA_EXT_HD float fn_min<float>(float a, float b) {
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
    return fminf(a, b);
#else
    return (float_to_sortable_i32(a) < float_to_sortable_i32(b)) ? a : b;
#endif
}

template <>
MMA_EXT_HD float fn_max<float>(float a, float b) {
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
    return fmaxf(a, b);
#else
    return (float_to_sortable_i32(a) > float_to_sortable_i32(b)) ? a : b;
#endif
}

template <typename T>
MMA_EXT_HD void ce_desc(T& hi, T& lo) {
    T a = hi, b = lo;
    hi = fn_max(a, b);
    lo = fn_min(a, b);
}

template <typename T>
MMA_EXT_HD void sort3_desc(T& a, T& b, T& c) {
    ce_desc(a, b); ce_desc(b, c); ce_desc(a, b);
}

template <>
MMA_EXT_HD void sort3_desc<float>(float& a, float& b, float& c) {
#if !defined(MMA_FRAGNET_EXT_HOST_SIM) && defined(__HIP_PLATFORM_AMD__)
    float mx = fmaxf(a, fmaxf(b, c));
    float md = __builtin_amdgcn_fmed3f(a, b, c);
    float mn = fminf(a, fminf(b, c));
    a = mx; b = md; c = mn;
#else
    ce_desc(a, b); ce_desc(b, c); ce_desc(a, b);
#endif
}

template <>
MMA_EXT_HD void sort3_desc<int32_t>(int32_t& a, int32_t& b, int32_t& c) { sortforge::dpx::sort3_desc_s32(a, b, c); }

template <>
MMA_EXT_HD void sort3_desc<uint32_t>(uint32_t& a, uint32_t& b, uint32_t& c) { sortforge::dpx::sort3_desc_u32(a, b, c); }

// ============================================================================
// 3. Optimal Zero-Shuffle Intra-Thread Local Register Primitives (Descending)
// ============================================================================
template <typename T>
MMA_EXT_HD void local_sort2_desc(T* r) { ce_desc(r[0], r[1]); }

template <typename T>
MMA_EXT_HD void local_sort4_desc(T* r) {
    ce_desc(r[0], r[1]); ce_desc(r[2], r[3]);
    ce_desc(r[0], r[2]); ce_desc(r[1], r[3]);
    ce_desc(r[1], r[2]);
}

// CDNA 3/4 v_med3_f32-accelerated Sort4 (2 Sort3 + 1 CE = 8 CDNA4 ops vs 10 scalar!)
template <typename T>
MMA_EXT_HD void local_sort4_s3_desc(T* r) {
    sort3_desc(r[0], r[1], r[2]);
    ce_desc(r[0], r[3]);
    sort3_desc(r[1], r[2], r[3]);
}

template <typename T>
MMA_EXT_HD void local_sort5_desc(T* r) {
    sort3_desc(r[0], r[1], r[2]);
    ce_desc(r[3], r[4]); ce_desc(r[0], r[3]); ce_desc(r[2], r[4]);
    sort3_desc(r[1], r[2], r[3]);
}

template <typename T>
MMA_EXT_HD void local_bitonic_merge4_desc(T* r) {
    ce_desc(r[0], r[2]); ce_desc(r[1], r[3]);
    ce_desc(r[0], r[1]); ce_desc(r[2], r[3]);
}

template <typename T>
MMA_EXT_HD void local_sort8_desc(T* r) {
    sort3_desc(r[0], r[1], r[2]); sort3_desc(r[3], r[4], r[5]);
    ce_desc(r[6], r[7]); ce_desc(r[0], r[3]);
    sort3_desc(r[1], r[4], r[6]); sort3_desc(r[2], r[5], r[7]); sort3_desc(r[2], r[3], r[4]); sort3_desc(r[0], r[1], r[2]);
    sort3_desc(r[4], r[5], r[6]);
}

template <typename T>
MMA_EXT_HD void local_fix_1dirty8_desc(T* r) {
    for (int i = 0; i < 7; ++i) ce_desc(r[i], r[i + 1]);
    for (int i = 5; i >= 0; --i) ce_desc(r[i], r[i + 1]);
}

template <typename T>
MMA_EXT_HD void local_bitonic_merge8_desc(T* r) {
    ce_desc(r[0], r[4]); ce_desc(r[1], r[5]); ce_desc(r[2], r[6]); ce_desc(r[3], r[7]);
    local_bitonic_merge4_desc(r);
    local_bitonic_merge4_desc(r + 4);
}

template <typename T>
MMA_EXT_HD void local_sort16_desc(T* r) {
    local_sort8_desc(r); local_sort8_desc(r + 8);
    ce_desc(r[0], r[10]); ce_desc(r[1], r[9]);  ce_desc(r[2], r[8]);
    ce_desc(r[4], r[15]); ce_desc(r[5], r[14]); ce_desc(r[6], r[13]); ce_desc(r[7], r[12]);
    sort3_desc(r[0], r[1], r[2]); sort3_desc(r[3], r[6], r[10]); sort3_desc(r[4], r[7], r[9]); sort3_desc(r[5], r[8], r[11]);
    ce_desc(r[12], r[15]);
    sort3_desc(r[3], r[4], r[5]); sort3_desc(r[6], r[7], r[8]); sort3_desc(r[9], r[10], r[11]); sort3_desc(r[12], r[13], r[14]);
}

template <typename T>
MMA_EXT_HD void local_bitonic_merge16_desc(T* r) {
    for (int i = 0; i < 8; ++i) ce_desc(r[i], r[i + 8]);
    local_bitonic_merge8_desc(r);
    local_bitonic_merge8_desc(r + 8);
}

template <typename T>
MMA_EXT_HD void local_top4_of_16_desc(T* r) {
    local_sort4_desc(r); local_sort4_desc(r + 4); local_sort4_desc(r + 8); local_sort4_desc(r + 12);
    for (int i = 0; i < 4; ++i) r[i] = fn_max(r[i], r[7 - i]);
    local_bitonic_merge4_desc(r);
    for (int i = 0; i < 4; ++i) r[8 + i] = fn_max(r[8 + i], r[15 - i]);
    local_bitonic_merge4_desc(r + 8);
    for (int i = 0; i < 4; ++i) r[i] = fn_max(r[i], r[11 - i]);
    local_bitonic_merge4_desc(r);
}

template <typename T>
MMA_EXT_HD void local_top5_of_16_desc(T* r) {
    local_sort8_desc(r); local_sort8_desc(r + 8);
    for (int i = 0; i < 5; ++i) r[i] = fn_max(r[i], r[12 - i]);
    local_sort5_desc(r);
}

template <typename T>
MMA_EXT_HD void local_top8_of_16_desc(T* r) {
    local_sort8_desc(r); local_sort8_desc(r + 8);
    for (int i = 0; i < 8; ++i) r[i] = fn_max(r[i], r[15 - i]);
    local_bitonic_merge8_desc(r);
}

template <typename T>
MMA_EXT_HD void local_top4_of_32_desc(T* r) {
    local_top4_of_16_desc(r);
    local_top4_of_16_desc(r + 16);
    for (int i = 0; i < 4; ++i) r[i] = fn_max(r[i], r[19 - i]);
    local_bitonic_merge4_desc(r);
}

template <typename T>
MMA_EXT_HD void local_top8_of_32_desc(T* r) {
    local_top8_of_16_desc(r);
    local_top8_of_16_desc(r + 16);
    for (int i = 0; i < 8; ++i) r[i] = fn_max(r[i], r[23 - i]);
    local_bitonic_merge8_desc(r);
}

template <typename T>
MMA_EXT_HD void local_top16_of_32_desc(T* r) {
    local_sort16_desc(r); local_sort16_desc(r + 16);
    for (int i = 0; i < 16; ++i) r[i] = fn_max(r[i], r[31 - i]);
    local_bitonic_merge16_desc(r);
}

template <typename T>
MMA_EXT_HD void local_cascade_shrink(T* r, int m, int active) {
    int keep = active - m;
    for (int i = 0; i < m; ++i) r[i] = fn_max(r[i], r[active - 1 - i]);
    if (keep == m) return;
    if (m == 1) {
        for (int i = 0; i < keep - 1; ++i) ce_desc(r[i], r[i + 1]);
    } else if (m == 2 && keep == 6) {
        ce_desc(r[0], r[1]);
        for (int i = 1; i < 5; ++i) ce_desc(r[i], r[i + 1]);
        for (int i = 0; i < 4; ++i) ce_desc(r[i], r[i + 1]);
    } else if (m == 2 && keep == 4) {
        ce_desc(r[0], r[1]); ce_desc(r[0], r[2]); ce_desc(r[1], r[3]); ce_desc(r[1], r[2]);
    } else if (m == 4 && keep == 12) {
        local_sort4_desc(r);
        for (int st = 3; st >= 0; --st)
            for (int i = st; i < st + 8; ++i) ce_desc(r[i], r[i + 1]);
    } else if (m == 4 && keep == 8) {
        local_sort4_desc(r);
        ce_desc(r[0], r[4]); ce_desc(r[2], r[6]); ce_desc(r[1], r[5]); ce_desc(r[3], r[7]);
        ce_desc(r[2], r[4]); ce_desc(r[3], r[5]);
        ce_desc(r[1], r[2]); ce_desc(r[3], r[4]); ce_desc(r[5], r[6]);
    }
}

template <typename T>
MMA_EXT_HD void local_pair_antipodal_max(T* r, int m) {
    for (int i = 0; i < m; ++i) r[i] = fn_max(r[i], r[2 * m - 1 - i]);
}

// ============================================================================
// 4. Layout-Restricted Butterfly Shuffles (Device CUDA/HIP + Exact Host Sim)
// ============================================================================
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)

template <typename T, int MASK>
__device__ __forceinline__ T pair_shfl_xor(T val) {
    static_assert(MASK == 1, "TMEM Pair-FragNet strictly forbids xor_mask != 1!");
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor(val, MASK, 64);
#else
    return __shfl_xor_sync(0xffffffffu, val, MASK);
#endif
}

template <typename T, int MASK>
__device__ __forceinline__ T quad_shfl_xor(T val) {
    static_assert(MASK == 1 || MASK == 2, "MMA Quad-FragNet strictly forbids xor_mask outside {1, 2}!");
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor(val, MASK, 64);
#else
    return __shfl_xor_sync(0xffffffffu, val, MASK);
#endif
}

template <typename T, int MASK>
__device__ __forceinline__ T mfma_shfl_xor(T val) {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8,
                  "MFMA-FragNet strictly forbids xor_mask outside {1, 2, 4, 8}!");
#if defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor(val, MASK, 64);
#else
    return __shfl_xor_sync(0xffffffffu, val, MASK);
#endif
}

template <typename T, int R>
__device__ __forceinline__ T reg_read_idx(const T (&r)[R], int sl) {
    T v = r[0];
    #pragma unroll
    for (int k = 1; k < R; ++k) {
        if (k == sl) v = r[k];
    }
    return v;
}

template <typename T, int R>
__device__ __forceinline__ void reg_write_idx(T (&r)[R], int sl, T nv) {
    #pragma unroll
    for (int k = 0; k < R; ++k) {
        if (k == sl) r[k] = nv;
    }
}

template <typename T, int R, int S0, int S1, int MD>
__device__ __forceinline__ void pair_step_device(T (&r)[R], int t) {
    int sl = (t & 1) ? S1 : S0;
    T cur = (S0 == S1) ? r[S0] : reg_read_idx<T, R>(r, sl);
    T peer = pair_shfl_xor<T, 1>(cur);
    T nv;
    if constexpr (MD == 0) {
        nv = peer;
    } else {
        bool take_max = (MD == 1) ? ((t & 1) == 0) : ((t & 1) != 0);
        nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
    }
    if constexpr (S0 == S1) r[S0] = nv;
    else reg_write_idx<T, R>(r, sl, nv);
}

template <typename T, int R, int MASK, int S0, int S1, int S2, int S3, int MD0, int MD1>
__device__ __forceinline__ void quad_step_device(T (&r)[R], int t) {
    static_assert(MASK == 1 || MASK == 2, "xor_mask must be 1 or 2!");
    static constexpr int SL[4] = {S0, S1, S2, S3};
    static constexpr int MD[2] = {MD0, MD1};
    int sl = SL[t];
    T cur = (S0 == S1 && S1 == S2 && S2 == S3) ? r[S0] : reg_read_idx<T, R>(r, sl);
    T peer = quad_shfl_xor<T, MASK>(cur);
    int pair_id = (MASK == 1) ? (t >> 1) : (t & 1);
    int is_hi = (t & MASK) ? 1 : 0;
    int md = MD[pair_id];
    T nv;
    if constexpr (MD0 == 0 && MD1 == 0) {
        nv = peer;
    } else if (md == 0) {
        nv = peer;
    } else {
        bool take_max = (md == 1) ? (!is_hi) : (is_hi != 0);
        nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
    }
    if constexpr (S0 == S1 && S1 == S2 && S2 == S3) r[S0] = nv;
    else reg_write_idx<T, R>(r, sl, nv);
}

template <typename T, int R, int MASK>
__device__ __forceinline__ void mfma_step_device(
    T (&r)[R], int t, const int (&sl_tab)[16], const int (&md_tab)[8])
{
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8,
                  "MFMA xor_mask must be in {1, 2, 4, 8}!");
    int sl = sl_tab[t];
    T cur = reg_read_idx<T, R>(r, sl);
    T peer = mfma_shfl_xor<T, MASK>(cur);
    int lo_t = t & ~MASK;
    // Compact pair index in 0..7 for t0 < t1 (t0 has bit MASK == 0)
    int hi_bits = lo_t / (2 * MASK);
    int lo_bits = lo_t & (MASK - 1);
    int pair_id = hi_bits * MASK + lo_bits;
    int is_hi = (t & MASK) ? 1 : 0;
    int md = md_tab[pair_id];
    T nv;
    if (md == 0) {
        nv = peer;
    } else {
        bool take_max = (md == 1) ? (!is_hi) : (is_hi != 0);
        nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
    }
    reg_write_idx<T, R>(r, sl, nv);
}

#else
// Exact Host-Side Multi-Lane & Full-Warp/Wave64 Simulators!
template <typename T, int L, int R>
struct LaneState { T r[L][R]; };

template <typename T, int W, int R>
struct WarpState { T r[W][R]; };

template <typename T, int R, int S0, int S1, int MD>
inline void pair_step_sim(LaneState<T, 2, R>& s) {
    static constexpr int SL[2] = {S0, S1};
    T send[2] = {s.r[0][SL[0]], s.r[1][SL[1]]};
    for (int t = 0; t < 2; ++t) {
        T cur = send[t], peer = send[t ^ 1];
        T nv;
        if constexpr (MD == 0) nv = peer;
        else {
            bool take_max = (MD == 1) ? (t == 0) : (t == 1);
            nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
        }
        s.r[t][SL[t]] = nv;
    }
}

template <typename T, int R, int S0, int S1, int MD>
inline void warp32_pair_step_sim(WarpState<T, 32, R>& w) {
    static constexpr int SL[2] = {S0, S1};
    T send[32];
    for (int lane = 0; lane < 32; ++lane) send[lane] = w.r[lane][SL[lane & 1]];
    for (int lane = 0; lane < 32; ++lane) {
        int t = lane & 1;
        int peer_lane = lane ^ 1;
        assert((peer_lane >> 1) == (lane >> 1)); // ZERO cross-row interference across 16 rows!
        T cur = send[lane], peer = send[peer_lane];
        T nv;
        if constexpr (MD == 0) nv = peer;
        else {
            bool take_max = (MD == 1) ? (t == 0) : (t == 1);
            nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
        }
        w.r[lane][SL[t]] = nv;
    }
}

template <typename T, int R, int MASK, int S0, int S1, int S2, int S3, int MD0, int MD1>
inline void quad_step_sim(LaneState<T, 4, R>& q) {
    static_assert(MASK == 1 || MASK == 2, "Quad xor_mask must be 1 or 2!");
    static constexpr int SL[4] = {S0, S1, S2, S3};
    static constexpr int MD[2] = {MD0, MD1};
    T send[4];
    for (int t = 0; t < 4; ++t) send[t] = q.r[t][SL[t]];
    for (int t = 0; t < 4; ++t) {
        T cur = send[t], peer = send[t ^ MASK];
        int pair_id = (MASK == 1) ? (t >> 1) : (t & 1);
        int is_hi = (t & MASK) ? 1 : 0;
        int md = MD[pair_id];
        T nv = (md == 0) ? peer : (((md == 1) ? (!is_hi) : (is_hi != 0)) ? fn_max(cur, peer) : fn_min(cur, peer));
        q.r[t][SL[t]] = nv;
    }
}

template <typename T, int R, int MASK, int S0, int S1, int S2, int S3, int MD0, int MD1>
inline void warp32_quad_step_sim(WarpState<T, 32, R>& w) {
    static_assert(MASK == 1 || MASK == 2, "Quad xor_mask must be 1 or 2!");
    static constexpr int SL[4] = {S0, S1, S2, S3};
    static constexpr int MD[2] = {MD0, MD1};
    T send[32];
    for (int lane = 0; lane < 32; ++lane) send[lane] = w.r[lane][SL[lane & 3]];
    for (int lane = 0; lane < 32; ++lane) {
        int t = lane & 3;
        int peer_lane = lane ^ MASK;
        assert((peer_lane >> 2) == (lane >> 2)); // ZERO cross-row interference across 8 rows!
        T cur = send[lane], peer = send[peer_lane];
        int pair_id = (MASK == 1) ? (t >> 1) : (t & 1);
        int is_hi = (t & MASK) ? 1 : 0;
        int md = MD[pair_id];
        T nv = (md == 0) ? peer : (((md == 1) ? (!is_hi) : (is_hi != 0)) ? fn_max(cur, peer) : fn_min(cur, peer));
        w.r[lane][SL[t]] = nv;
    }
}

template <typename T, int R, int MASK>
inline void mfma_step_sim(LaneState<T, 16, R>& s, const int (&sl_tab)[16], const int (&md_tab)[8]) {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8, "MFMA xor_mask must be in {1,2,4,8}!");
    T send[16];
    for (int t = 0; t < 16; ++t) send[t] = s.r[t][sl_tab[t]];
    for (int t = 0; t < 16; ++t) {
        T cur = send[t], peer = send[t ^ MASK];
        int lo_t = t & ~MASK;
        int pair_id = (lo_t / (2 * MASK)) * MASK + (lo_t & (MASK - 1));
        int is_hi = (t & MASK) ? 1 : 0;
        int md = md_tab[pair_id];
        T nv = (md == 0) ? peer : (((md == 1) ? (!is_hi) : (is_hi != 0)) ? fn_max(cur, peer) : fn_min(cur, peer));
        s.r[t][sl_tab[t]] = nv;
    }
}

template <typename T, int R, int MASK>
inline void wave64_mfma_step_sim(WarpState<T, 64, R>& w, const int (&sl_tab)[16], const int (&md_tab)[8]) {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8, "MFMA xor_mask must be in {1,2,4,8}!");
    T send[64];
    for (int lane = 0; lane < 64; ++lane) send[lane] = w.r[lane][sl_tab[lane & 15]];
    for (int lane = 0; lane < 64; ++lane) {
        int t = lane & 15;
        int peer_lane = lane ^ MASK;
        assert((peer_lane >> 4) == (lane >> 4)); // ZERO cross-row interference across 4 Wave64 rows!
        T cur = send[lane], peer = send[peer_lane];
        int lo_t = t & ~MASK;
        int pair_id = (lo_t / (2 * MASK)) * MASK + (lo_t & (MASK - 1));
        int is_hi = (t & MASK) ? 1 : 0;
        int md = md_tab[pair_id];
        T nv = (md == 0) ? peer : (((md == 1) ? (!is_hi) : (is_hi != 0)) ? fn_max(cur, peer) : fn_min(cur, peer));
        w.r[lane][sl_tab[t]] = nv;
    }
}
#endif

#define MMA_EXT_DEF_F32_DPX(FN, R) \
    __device__ __forceinline__ void FN##_f32_dpx(float (&rf)[R], int lane_id) { \
        int32_t rk[R]; \
        for (int i = 0; i < R; ++i) rk[i] = float_to_sortable_i32(rf[i]); \
        FN<int32_t>(rk, lane_id); \
        for (int i = 0; i < R; ++i) rf[i] = i32_to_float(rk[i]); \
    }

// ============================================================================
// 5. All 24 Formally Verified Extended MMA-FragNet Kernels
// ============================================================================
// ----------------------------------------------------------------------------
// MMA_4x2_Top2 (4x2=8, S=3, SHFL=3, fminmax=5, DPX3=5, CDNA4=5, 0 B SMEM/LDS)
// Output: Lane 0 r[0..1] (unordered Top-2)
// Proof: 2^8 exact CaDiCaL Tseitin UNSAT + 2^8 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x2_Top2(T (&r)[2], int lane_id) {
    const int t = lane_id & 3;
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 1, 1, 0, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 1, 1, 0, 0, 1, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 0, 1, 1, 1>(r, t);
    local_sort2_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x2_Top2, 2)
#else
template <typename T>
inline void sim_MMA_4x2_Top2(LaneState<T, 4, 2>& s) {
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 1, 1, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 1, 1, 0, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 0, 1, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x2_Top4 (4x2=8, S=3, SHFL=3, fminmax=7, DPX3=7, CDNA4=7, 0 B SMEM/LDS)
// Output: 4-lane r[0] (1 winner/lane)
// Proof: 2^8 exact CaDiCaL Tseitin UNSAT + 2^8 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x2_Top4(T (&r)[2], int lane_id) {
    const int t = lane_id & 3;
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 0, 0, 0, 0, 0, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_sort2_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x2_Top4, 2)
#else
template <typename T>
inline void sim_MMA_4x2_Top4(LaneState<T, 4, 2>& s) {
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 0, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 0, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 0, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x2_SortedTop4 (4x2=8, S=5, SHFL=5, fminmax=14, DPX3=14, CDNA4=14, 0 B SMEM/LDS)
// Output: 4-lane t0[0]>=t1[0]>=t2[0]>=t3[0]
// Proof: 2^8 exact CaDiCaL Tseitin UNSAT + 2^8 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x2_SortedTop4(T (&r)[2], int lane_id) {
    const int t = lane_id & 3;
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 0, 0, 1, 1, 0, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 0, 1, 1, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 1, 1, 2, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 0, 0, 0, 0, 1, 1>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 0, 0, 1, 1, 1, 0>(r, t);
    local_sort2_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x2_SortedTop4, 2)
#else
template <typename T>
inline void sim_MMA_4x2_SortedTop4(LaneState<T, 4, 2>& s) {
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 0, 0, 1, 1, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 0, 1, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 1, 1, 2, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 0, 0, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 0, 0, 1, 1, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x2_Sort8 (4x2=8, S=3, SHFL=6, fminmax=14, DPX3=14, CDNA4=14, 0 B SMEM/LDS)
// Output: 4-lane blocked desc (t0:0..1 .. t3:6..7)
// Proof: 2^8 exact CaDiCaL Tseitin UNSAT + 2^8 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x2_Sort8(T (&r)[2], int lane_id) {
    const int t = lane_id & 3;
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 0, 1, 0, 1, 1, 2>(r, t);
    quad_step_device<T, 2, 1, 1, 0, 1, 0, 1, 2>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 0, 0, 1, 1, 1, 1>(r, t);
    quad_step_device<T, 2, 2, 1, 1, 0, 0, 1, 1>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 0, 1, 0, 1, 1, 1>(r, t);
    quad_step_device<T, 2, 1, 1, 0, 1, 0, 1, 1>(r, t);
    local_sort2_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x2_Sort8, 2)
#else
template <typename T>
inline void sim_MMA_4x2_Sort8(LaneState<T, 4, 2>& s) {
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 0, 1, 0, 1, 1, 2>(s);
    quad_step_sim<T, 2, 1, 1, 0, 1, 0, 1, 2>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 0, 0, 1, 1, 1, 1>(s);
    quad_step_sim<T, 2, 2, 1, 1, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 0, 1, 0, 1, 1, 1>(s);
    quad_step_sim<T, 2, 1, 1, 0, 1, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
}
template <typename T>
inline void sim_warp32_MMA_4x2_Sort8(WarpState<T, 32, 2>& w) {
    for (int lane = 0; lane < 32; ++lane) local_sort2_desc(w.r[lane]);
    warp32_quad_step_sim<T, 2, 1, 0, 1, 0, 1, 1, 2>(w);
    warp32_quad_step_sim<T, 2, 1, 1, 0, 1, 0, 1, 2>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort2_desc(w.r[lane]);
    warp32_quad_step_sim<T, 2, 2, 0, 0, 1, 1, 1, 1>(w);
    warp32_quad_step_sim<T, 2, 2, 1, 1, 0, 0, 1, 1>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort2_desc(w.r[lane]);
    warp32_quad_step_sim<T, 2, 1, 0, 1, 0, 1, 1, 1>(w);
    warp32_quad_step_sim<T, 2, 1, 1, 0, 1, 0, 1, 1>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort2_desc(w.r[lane]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x2_Sort8_MinSHFL (4x2=8, S=5, SHFL=5, fminmax=16, DPX3=16, CDNA4=16, 0 B SMEM/LDS)
// Output: 4-lane blocked desc (t0:0..1 .. t3:6..7)
// Proof: 2^8 exact CaDiCaL Tseitin UNSAT + 2^8 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x2_Sort8_MinSHFL(T (&r)[2], int lane_id) {
    const int t = lane_id & 3;
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 0, 1, 0, 0, 0, 0>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 0, 1, 0, 1>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 0, 0, 2, 2>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 2, 1, 1, 0, 0, 1, 1>(r, t);
    local_sort2_desc(r);
    quad_step_device<T, 2, 1, 1, 0, 1, 0, 1, 1>(r, t);
    local_sort2_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x2_Sort8_MinSHFL, 2)
#else
template <typename T>
inline void sim_MMA_4x2_Sort8_MinSHFL(LaneState<T, 4, 2>& s) {
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 0, 1, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 0, 1, 0, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 0, 0, 2, 2>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 2, 1, 1, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
    quad_step_sim<T, 2, 1, 1, 0, 1, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort2_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_SortedTop8 (4x16=64, S=9, SHFL=9, fminmax=322, DPX3=294, CDNA4=280, 0 B SMEM/LDS)
// Output: Lane 0 r[0]>=...>=r[7] (sorted Top-8)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_SortedTop8(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_top8_of_16_desc(r);
    quad_step_device<T, 16, 2, 3, 3, 1, 4, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 1, 7, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 2, 3, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 1, 4, 0, 3, 0, 1, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 2, 7, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 1, 5, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 2, 7, 0, 0, 0, 1, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 1, 7, 0, 2, 0, 0, 1>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 16, 2, 7, 0, 0, 0, 1, 1>(r, t);
    local_fix_1dirty8_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x16_SortedTop8, 16)
#else
template <typename T>
inline void sim_MMA_4x16_SortedTop8(LaneState<T, 4, 16>& s) {
    for (int t = 0; t < 4; ++t) local_top8_of_16_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 3, 3, 1, 4, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 7, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 3, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 4, 0, 3, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 7, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 5, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 7, 0, 0, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 7, 0, 2, 0, 0, 1>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 7, 0, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_SortedTop16 (4x16=64, S=3, SHFL=24, fminmax=423, DPX3=308, CDNA4=246, 0 B SMEM/LDS)
// Output: Lane 0 r[0]>=...>=r[15] (sorted Top-16)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_SortedTop16(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_sort16_desc(r);
    quad_step_device<T, 16, 2, 15, 0, 0, 0, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 14, 1, 1, 1, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 13, 2, 2, 2, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 12, 3, 3, 3, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 11, 4, 4, 4, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 10, 5, 5, 5, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 9, 6, 6, 6, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 8, 7, 7, 7, 1, 0>(r, t);
    local_sort16_desc(r);
    quad_step_device<T, 16, 1, 15, 0, 15, 0, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 14, 1, 14, 1, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 13, 2, 13, 2, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 12, 3, 12, 3, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 11, 4, 11, 4, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 10, 5, 10, 5, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 9, 6, 9, 6, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 8, 7, 8, 7, 1, 1>(r, t);
    local_sort16_desc(r);
    quad_step_device<T, 16, 2, 15, 0, 0, 0, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 14, 1, 1, 1, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 13, 2, 2, 2, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 12, 3, 3, 3, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 11, 4, 4, 4, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 10, 5, 5, 5, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 9, 6, 6, 6, 1, 0>(r, t);
    quad_step_device<T, 16, 2, 8, 7, 7, 7, 1, 0>(r, t);
    local_sort16_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x16_SortedTop16, 16)
#else
template <typename T>
inline void sim_MMA_4x16_SortedTop16(LaneState<T, 4, 16>& s) {
    for (int t = 0; t < 4; ++t) local_sort16_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 15, 0, 0, 0, 1, 0>(s);
    quad_step_sim<T, 16, 2, 14, 1, 1, 1, 1, 0>(s);
    quad_step_sim<T, 16, 2, 13, 2, 2, 2, 1, 0>(s);
    quad_step_sim<T, 16, 2, 12, 3, 3, 3, 1, 0>(s);
    quad_step_sim<T, 16, 2, 11, 4, 4, 4, 1, 0>(s);
    quad_step_sim<T, 16, 2, 10, 5, 5, 5, 1, 0>(s);
    quad_step_sim<T, 16, 2, 9, 6, 6, 6, 1, 0>(s);
    quad_step_sim<T, 16, 2, 8, 7, 7, 7, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort16_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 15, 0, 15, 0, 1, 1>(s);
    quad_step_sim<T, 16, 1, 14, 1, 14, 1, 1, 1>(s);
    quad_step_sim<T, 16, 1, 13, 2, 13, 2, 1, 1>(s);
    quad_step_sim<T, 16, 1, 12, 3, 12, 3, 1, 1>(s);
    quad_step_sim<T, 16, 1, 11, 4, 11, 4, 1, 1>(s);
    quad_step_sim<T, 16, 1, 10, 5, 10, 5, 1, 1>(s);
    quad_step_sim<T, 16, 1, 9, 6, 9, 6, 1, 1>(s);
    quad_step_sim<T, 16, 1, 8, 7, 8, 7, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort16_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 15, 0, 0, 0, 1, 0>(s);
    quad_step_sim<T, 16, 2, 14, 1, 1, 1, 1, 0>(s);
    quad_step_sim<T, 16, 2, 13, 2, 2, 2, 1, 0>(s);
    quad_step_sim<T, 16, 2, 12, 3, 3, 3, 1, 0>(s);
    quad_step_sim<T, 16, 2, 11, 4, 4, 4, 1, 0>(s);
    quad_step_sim<T, 16, 2, 10, 5, 5, 5, 1, 0>(s);
    quad_step_sim<T, 16, 2, 9, 6, 6, 6, 1, 0>(s);
    quad_step_sim<T, 16, 2, 8, 7, 7, 7, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort16_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_Sort64 (4x16=64, S=3, SHFL=48, fminmax=396, DPX3=352, CDNA4=330, 0 B SMEM/LDS)
// Output: 4-lane blocked desc (t0:0..15 .. t3:48..63)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_Sort64(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_sort16_desc(r);
    quad_step_device<T, 16, 1, 0, 15, 0, 15, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 1, 14, 1, 14, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 2, 13, 2, 13, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 3, 12, 3, 12, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 4, 11, 4, 11, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 5, 10, 5, 10, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 6, 9, 6, 9, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 7, 8, 7, 8, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 8, 7, 8, 7, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 9, 6, 9, 6, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 10, 5, 10, 5, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 11, 4, 11, 4, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 12, 3, 12, 3, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 13, 2, 13, 2, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 14, 1, 14, 1, 1, 2>(r, t);
    quad_step_device<T, 16, 1, 15, 0, 15, 0, 1, 2>(r, t);
    local_bitonic_merge16_desc(r);
    quad_step_device<T, 16, 2, 0, 0, 15, 15, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 1, 1, 14, 14, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 2, 2, 13, 13, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 3, 3, 12, 12, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 4, 4, 11, 11, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 5, 5, 10, 10, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 6, 6, 9, 9, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 7, 7, 8, 8, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 8, 8, 7, 7, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 9, 9, 6, 6, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 10, 10, 5, 5, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 11, 11, 4, 4, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 12, 12, 3, 3, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 13, 13, 2, 2, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 14, 14, 1, 1, 1, 1>(r, t);
    quad_step_device<T, 16, 2, 15, 15, 0, 0, 1, 1>(r, t);
    local_bitonic_merge16_desc(r);
    quad_step_device<T, 16, 1, 0, 15, 0, 15, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 1, 14, 1, 14, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 2, 13, 2, 13, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 3, 12, 3, 12, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 4, 11, 4, 11, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 5, 10, 5, 10, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 6, 9, 6, 9, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 7, 8, 7, 8, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 8, 7, 8, 7, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 9, 6, 9, 6, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 10, 5, 10, 5, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 11, 4, 11, 4, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 12, 3, 12, 3, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 13, 2, 13, 2, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 14, 1, 14, 1, 1, 1>(r, t);
    quad_step_device<T, 16, 1, 15, 0, 15, 0, 1, 1>(r, t);
    local_bitonic_merge16_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x16_Sort64, 16)
#else
template <typename T>
inline void sim_MMA_4x16_Sort64(LaneState<T, 4, 16>& s) {
    for (int t = 0; t < 4; ++t) local_sort16_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 0, 15, 0, 15, 1, 2>(s);
    quad_step_sim<T, 16, 1, 1, 14, 1, 14, 1, 2>(s);
    quad_step_sim<T, 16, 1, 2, 13, 2, 13, 1, 2>(s);
    quad_step_sim<T, 16, 1, 3, 12, 3, 12, 1, 2>(s);
    quad_step_sim<T, 16, 1, 4, 11, 4, 11, 1, 2>(s);
    quad_step_sim<T, 16, 1, 5, 10, 5, 10, 1, 2>(s);
    quad_step_sim<T, 16, 1, 6, 9, 6, 9, 1, 2>(s);
    quad_step_sim<T, 16, 1, 7, 8, 7, 8, 1, 2>(s);
    quad_step_sim<T, 16, 1, 8, 7, 8, 7, 1, 2>(s);
    quad_step_sim<T, 16, 1, 9, 6, 9, 6, 1, 2>(s);
    quad_step_sim<T, 16, 1, 10, 5, 10, 5, 1, 2>(s);
    quad_step_sim<T, 16, 1, 11, 4, 11, 4, 1, 2>(s);
    quad_step_sim<T, 16, 1, 12, 3, 12, 3, 1, 2>(s);
    quad_step_sim<T, 16, 1, 13, 2, 13, 2, 1, 2>(s);
    quad_step_sim<T, 16, 1, 14, 1, 14, 1, 1, 2>(s);
    quad_step_sim<T, 16, 1, 15, 0, 15, 0, 1, 2>(s);
    for (int t = 0; t < 4; ++t) local_bitonic_merge16_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 0, 0, 15, 15, 1, 1>(s);
    quad_step_sim<T, 16, 2, 1, 1, 14, 14, 1, 1>(s);
    quad_step_sim<T, 16, 2, 2, 2, 13, 13, 1, 1>(s);
    quad_step_sim<T, 16, 2, 3, 3, 12, 12, 1, 1>(s);
    quad_step_sim<T, 16, 2, 4, 4, 11, 11, 1, 1>(s);
    quad_step_sim<T, 16, 2, 5, 5, 10, 10, 1, 1>(s);
    quad_step_sim<T, 16, 2, 6, 6, 9, 9, 1, 1>(s);
    quad_step_sim<T, 16, 2, 7, 7, 8, 8, 1, 1>(s);
    quad_step_sim<T, 16, 2, 8, 8, 7, 7, 1, 1>(s);
    quad_step_sim<T, 16, 2, 9, 9, 6, 6, 1, 1>(s);
    quad_step_sim<T, 16, 2, 10, 10, 5, 5, 1, 1>(s);
    quad_step_sim<T, 16, 2, 11, 11, 4, 4, 1, 1>(s);
    quad_step_sim<T, 16, 2, 12, 12, 3, 3, 1, 1>(s);
    quad_step_sim<T, 16, 2, 13, 13, 2, 2, 1, 1>(s);
    quad_step_sim<T, 16, 2, 14, 14, 1, 1, 1, 1>(s);
    quad_step_sim<T, 16, 2, 15, 15, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_bitonic_merge16_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 0, 15, 0, 15, 1, 1>(s);
    quad_step_sim<T, 16, 1, 1, 14, 1, 14, 1, 1>(s);
    quad_step_sim<T, 16, 1, 2, 13, 2, 13, 1, 1>(s);
    quad_step_sim<T, 16, 1, 3, 12, 3, 12, 1, 1>(s);
    quad_step_sim<T, 16, 1, 4, 11, 4, 11, 1, 1>(s);
    quad_step_sim<T, 16, 1, 5, 10, 5, 10, 1, 1>(s);
    quad_step_sim<T, 16, 1, 6, 9, 6, 9, 1, 1>(s);
    quad_step_sim<T, 16, 1, 7, 8, 7, 8, 1, 1>(s);
    quad_step_sim<T, 16, 1, 8, 7, 8, 7, 1, 1>(s);
    quad_step_sim<T, 16, 1, 9, 6, 9, 6, 1, 1>(s);
    quad_step_sim<T, 16, 1, 10, 5, 10, 5, 1, 1>(s);
    quad_step_sim<T, 16, 1, 11, 4, 11, 4, 1, 1>(s);
    quad_step_sim<T, 16, 1, 12, 3, 12, 3, 1, 1>(s);
    quad_step_sim<T, 16, 1, 13, 2, 13, 2, 1, 1>(s);
    quad_step_sim<T, 16, 1, 14, 1, 14, 1, 1, 1>(s);
    quad_step_sim<T, 16, 1, 15, 0, 15, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_bitonic_merge16_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_MXFP4_OutlierScale_Top4_5th (4x16=64, S=6, SHFL=6, fminmax=183, DPX3=138, CDNA4=114, 0 B SMEM/LDS)
// Output: Lane 0 r[0..3]=Top-4 outliers, r[4]=exact 5th-max
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_MXFP4_OutlierScale_Top4_5th(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_top5_of_16_desc(r);
    quad_step_device<T, 16, 1, 4, 0, 1, 4, 1, 0>(r, t);
    local_sort5_desc(r);
    quad_step_device<T, 16, 2, 0, 1, 0, 0, 1, 0>(r, t);
    local_sort5_desc(r);
    quad_step_device<T, 16, 1, 3, 0, 0, 0, 1, 0>(r, t);
    local_sort5_desc(r);
    quad_step_device<T, 16, 2, 4, 0, 0, 0, 0, 0>(r, t);
    local_sort5_desc(r);
    quad_step_device<T, 16, 1, 4, 0, 0, 0, 1, 1>(r, t);
    local_sort5_desc(r);
    quad_step_device<T, 16, 2, 4, 2, 0, 0, 1, 2>(r, t);
    local_sort5_desc(r);
}
MMA_EXT_DEF_F32_DPX(MMA_4x16_MXFP4_OutlierScale_Top4_5th, 16)
#else
template <typename T>
inline void sim_MMA_4x16_MXFP4_OutlierScale_Top4_5th(LaneState<T, 4, 16>& s) {
    for (int t = 0; t < 4; ++t) local_top5_of_16_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 4, 0, 1, 4, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort5_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 0, 1, 0, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort5_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 3, 0, 0, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort5_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 4, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_sort5_desc(s.r[t]);
    quad_step_sim<T, 16, 1, 4, 0, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_sort5_desc(s.r[t]);
    quad_step_sim<T, 16, 2, 4, 2, 0, 0, 1, 2>(s);
    for (int t = 0; t < 4; ++t) local_sort5_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// WGMMA_4x32_Top4 (4x32=128, S=3, SHFL=3, fminmax=173, DPX3=173, CDNA4=173, 0 B SMEM/LDS)
// Output: 4-lane r[0] (1 winner/lane)
// Proof: 2^128 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void WGMMA_4x32_Top4(T (&r)[32], int lane_id) {
    const int t = lane_id & 3;
    local_top4_of_32_desc(r);
    quad_step_device<T, 32, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 4);
    quad_step_device<T, 32, 1, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 3);
    quad_step_device<T, 32, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 2);
}
MMA_EXT_DEF_F32_DPX(WGMMA_4x32_Top4, 32)
#else
template <typename T>
inline void sim_WGMMA_4x32_Top4(LaneState<T, 4, 32>& s) {
    for (int t = 0; t < 4; ++t) local_top4_of_32_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 0, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 1, 4);
    quad_step_sim<T, 32, 1, 0, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 1, 3);
    quad_step_sim<T, 32, 2, 0, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 1, 2);
}
#endif

// ----------------------------------------------------------------------------
// WGMMA_4x32_Top8 (4x32=128, S=3, SHFL=6, fminmax=312, DPX3=256, CDNA4=228, 0 B SMEM/LDS)
// Output: 4-lane r[0..1] (2 winners/lane)
// Proof: 2^128 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void WGMMA_4x32_Top8(T (&r)[32], int lane_id) {
    const int t = lane_id & 3;
    local_top8_of_32_desc(r);
    quad_step_device<T, 32, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 8);
    quad_step_device<T, 32, 1, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 32, 1, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 6);
    quad_step_device<T, 32, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 4);
}
MMA_EXT_DEF_F32_DPX(WGMMA_4x32_Top8, 32)
#else
template <typename T>
inline void sim_WGMMA_4x32_Top8(LaneState<T, 4, 32>& s) {
    for (int t = 0; t < 4; ++t) local_top8_of_32_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 0, 0, 0, 0, 0, 0>(s);
    quad_step_sim<T, 32, 2, 1, 1, 1, 1, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 2, 8);
    quad_step_sim<T, 32, 1, 0, 0, 0, 0, 0, 0>(s);
    quad_step_sim<T, 32, 1, 1, 1, 1, 1, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 2, 6);
    quad_step_sim<T, 32, 2, 0, 0, 0, 0, 0, 0>(s);
    quad_step_sim<T, 32, 2, 1, 1, 1, 1, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 2, 4);
}
#endif

// ----------------------------------------------------------------------------
// WGMMA_4x32_Top16 (4x32=128, S=3, SHFL=12, fminmax=506, DPX3=418, CDNA4=374, 0 B SMEM/LDS)
// Output: 4-lane r[0..3] (4 winners/lane)
// Proof: 2^128 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void WGMMA_4x32_Top16(T (&r)[32], int lane_id) {
    const int t = lane_id & 3;
    local_top16_of_32_desc(r);
    quad_step_device<T, 32, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 1, 1, 1, 1, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 2, 2, 2, 2, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 3, 3, 3, 3, 0, 0>(r, t);
    local_cascade_shrink(r, 4, 16);
    quad_step_device<T, 32, 1, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 32, 1, 1, 1, 1, 1, 0, 0>(r, t);
    quad_step_device<T, 32, 1, 2, 2, 2, 2, 0, 0>(r, t);
    quad_step_device<T, 32, 1, 3, 3, 3, 3, 0, 0>(r, t);
    local_cascade_shrink(r, 4, 12);
    quad_step_device<T, 32, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 1, 1, 1, 1, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 2, 2, 2, 2, 0, 0>(r, t);
    quad_step_device<T, 32, 2, 3, 3, 3, 3, 0, 0>(r, t);
    local_cascade_shrink(r, 4, 8);
}
MMA_EXT_DEF_F32_DPX(WGMMA_4x32_Top16, 32)
#else
template <typename T>
inline void sim_WGMMA_4x32_Top16(LaneState<T, 4, 32>& s) {
    for (int t = 0; t < 4; ++t) local_top16_of_32_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 0, 0, 0, 0, 0, 0>(s);
    quad_step_sim<T, 32, 2, 1, 1, 1, 1, 0, 0>(s);
    quad_step_sim<T, 32, 2, 2, 2, 2, 2, 0, 0>(s);
    quad_step_sim<T, 32, 2, 3, 3, 3, 3, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 4, 16);
    quad_step_sim<T, 32, 1, 0, 0, 0, 0, 0, 0>(s);
    quad_step_sim<T, 32, 1, 1, 1, 1, 1, 0, 0>(s);
    quad_step_sim<T, 32, 1, 2, 2, 2, 2, 0, 0>(s);
    quad_step_sim<T, 32, 1, 3, 3, 3, 3, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 4, 12);
    quad_step_sim<T, 32, 2, 0, 0, 0, 0, 0, 0>(s);
    quad_step_sim<T, 32, 2, 1, 1, 1, 1, 0, 0>(s);
    quad_step_sim<T, 32, 2, 2, 2, 2, 2, 0, 0>(s);
    quad_step_sim<T, 32, 2, 3, 3, 3, 3, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(s.r[t], 4, 8);
}
#endif

// ----------------------------------------------------------------------------
// WGMMA_4x32_SortedTop8 (4x32=128, S=9, SHFL=9, fminmax=478, DPX3=422, CDNA4=394, 0 B SMEM/LDS)
// Output: Lane 0 r[0]>=...>=r[7] (sorted Top-8)
// Proof: 2^128 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void WGMMA_4x32_SortedTop8(T (&r)[32], int lane_id) {
    const int t = lane_id & 3;
    local_top8_of_32_desc(r);
    quad_step_device<T, 32, 2, 3, 3, 1, 4, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 1, 7, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 2, 3, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 1, 4, 0, 3, 0, 1, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 2, 7, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 1, 5, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 2, 7, 0, 0, 0, 1, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 1, 7, 0, 2, 0, 0, 1>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 32, 2, 7, 0, 0, 0, 1, 1>(r, t);
    local_fix_1dirty8_desc(r);
}
MMA_EXT_DEF_F32_DPX(WGMMA_4x32_SortedTop8, 32)
#else
template <typename T>
inline void sim_WGMMA_4x32_SortedTop8(LaneState<T, 4, 32>& s) {
    for (int t = 0; t < 4; ++t) local_top8_of_32_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 3, 3, 1, 4, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 1, 7, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 3, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 1, 4, 0, 3, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 7, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 1, 5, 0, 0, 0, 0, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 7, 0, 0, 0, 1, 0>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 1, 7, 0, 2, 0, 0, 1>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
    quad_step_sim<T, 32, 2, 7, 0, 0, 0, 1, 1>(s);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// TMEM_2x16_Top4 (2x16=32, S=1, SHFL=2, fminmax=78, DPX3=78, CDNA4=78, 0 B SMEM/LDS)
// Output: 2-lane r[0..1] (2 winners/lane)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void TMEM_2x16_Top4(T (&r)[16], int lane_id) {
    const int t = lane_id & 1;
    local_top4_of_16_desc(r);
    pair_step_device<T, 16, 0, 0, 0>(r, t);
    pair_step_device<T, 16, 1, 1, 0>(r, t);
    local_pair_antipodal_max(r, 2);
}
MMA_EXT_DEF_F32_DPX(TMEM_2x16_Top4, 16)
#else
template <typename T>
inline void sim_TMEM_2x16_Top4(LaneState<T, 2, 16>& s) {
    for (int t = 0; t < 2; ++t) local_top4_of_16_desc(s.r[t]);
    pair_step_sim<T, 16, 0, 0, 0>(s);
    pair_step_sim<T, 16, 1, 1, 0>(s);
    for (int t = 0; t < 2; ++t) local_pair_antipodal_max(s.r[t], 2);
}
#endif

// ----------------------------------------------------------------------------
// TMEM_2x16_Top8 (2x16=32, S=1, SHFL=4, fminmax=128, DPX3=100, CDNA4=86, 0 B SMEM/LDS)
// Output: 2-lane r[0..3] (4 winners/lane)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void TMEM_2x16_Top8(T (&r)[16], int lane_id) {
    const int t = lane_id & 1;
    local_top8_of_16_desc(r);
    pair_step_device<T, 16, 0, 0, 0>(r, t);
    pair_step_device<T, 16, 1, 1, 0>(r, t);
    pair_step_device<T, 16, 2, 2, 0>(r, t);
    pair_step_device<T, 16, 3, 3, 0>(r, t);
    local_pair_antipodal_max(r, 4);
}
MMA_EXT_DEF_F32_DPX(TMEM_2x16_Top8, 16)
#else
template <typename T>
inline void sim_TMEM_2x16_Top8(LaneState<T, 2, 16>& s) {
    for (int t = 0; t < 2; ++t) local_top8_of_16_desc(s.r[t]);
    pair_step_sim<T, 16, 0, 0, 0>(s);
    pair_step_sim<T, 16, 1, 1, 0>(s);
    pair_step_sim<T, 16, 2, 2, 0>(s);
    pair_step_sim<T, 16, 3, 3, 0>(s);
    for (int t = 0; t < 2; ++t) local_pair_antipodal_max(s.r[t], 4);
}
#endif

// ----------------------------------------------------------------------------
// TMEM_2x16_SortedTop8 (2x16=32, S=1, SHFL=8, fminmax=140, DPX3=112, CDNA4=98, 0 B SMEM/LDS)
// Output: Lane 0 r[0]>=...>=r[7] (sorted Top-8)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void TMEM_2x16_SortedTop8(T (&r)[16], int lane_id) {
    const int t = lane_id & 1;
    local_top8_of_16_desc(r);
    pair_step_device<T, 16, 7, 0, 1>(r, t);
    pair_step_device<T, 16, 6, 1, 1>(r, t);
    pair_step_device<T, 16, 5, 2, 1>(r, t);
    pair_step_device<T, 16, 4, 3, 1>(r, t);
    pair_step_device<T, 16, 3, 4, 1>(r, t);
    pair_step_device<T, 16, 2, 5, 1>(r, t);
    pair_step_device<T, 16, 1, 6, 1>(r, t);
    pair_step_device<T, 16, 0, 7, 1>(r, t);
    local_bitonic_merge8_desc(r);
}
MMA_EXT_DEF_F32_DPX(TMEM_2x16_SortedTop8, 16)
#else
template <typename T>
inline void sim_TMEM_2x16_SortedTop8(LaneState<T, 2, 16>& s) {
    for (int t = 0; t < 2; ++t) local_top8_of_16_desc(s.r[t]);
    pair_step_sim<T, 16, 7, 0, 1>(s);
    pair_step_sim<T, 16, 6, 1, 1>(s);
    pair_step_sim<T, 16, 5, 2, 1>(s);
    pair_step_sim<T, 16, 4, 3, 1>(s);
    pair_step_sim<T, 16, 3, 4, 1>(s);
    pair_step_sim<T, 16, 2, 5, 1>(s);
    pair_step_sim<T, 16, 1, 6, 1>(s);
    pair_step_sim<T, 16, 0, 7, 1>(s);
    for (int t = 0; t < 2; ++t) local_bitonic_merge8_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// TMEM_2x16_Sort32 (2x16=32, S=1, SHFL=16, fminmax=236, DPX3=192, CDNA4=170, 0 B SMEM/LDS)
// Output: 2-lane blocked desc (t0:0..15 >= t1:16..31)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void TMEM_2x16_Sort32(T (&r)[16], int lane_id) {
    const int t = lane_id & 1;
    local_sort16_desc(r);
    pair_step_device<T, 16, 0, 15, 1>(r, t);
    pair_step_device<T, 16, 1, 14, 1>(r, t);
    pair_step_device<T, 16, 2, 13, 1>(r, t);
    pair_step_device<T, 16, 3, 12, 1>(r, t);
    pair_step_device<T, 16, 4, 11, 1>(r, t);
    pair_step_device<T, 16, 5, 10, 1>(r, t);
    pair_step_device<T, 16, 6, 9, 1>(r, t);
    pair_step_device<T, 16, 7, 8, 1>(r, t);
    pair_step_device<T, 16, 8, 7, 1>(r, t);
    pair_step_device<T, 16, 9, 6, 1>(r, t);
    pair_step_device<T, 16, 10, 5, 1>(r, t);
    pair_step_device<T, 16, 11, 4, 1>(r, t);
    pair_step_device<T, 16, 12, 3, 1>(r, t);
    pair_step_device<T, 16, 13, 2, 1>(r, t);
    pair_step_device<T, 16, 14, 1, 1>(r, t);
    pair_step_device<T, 16, 15, 0, 1>(r, t);
    local_bitonic_merge16_desc(r);
}
MMA_EXT_DEF_F32_DPX(TMEM_2x16_Sort32, 16)
#else
template <typename T>
inline void sim_TMEM_2x16_Sort32(LaneState<T, 2, 16>& s) {
    for (int t = 0; t < 2; ++t) local_sort16_desc(s.r[t]);
    pair_step_sim<T, 16, 0, 15, 1>(s);
    pair_step_sim<T, 16, 1, 14, 1>(s);
    pair_step_sim<T, 16, 2, 13, 1>(s);
    pair_step_sim<T, 16, 3, 12, 1>(s);
    pair_step_sim<T, 16, 4, 11, 1>(s);
    pair_step_sim<T, 16, 5, 10, 1>(s);
    pair_step_sim<T, 16, 6, 9, 1>(s);
    pair_step_sim<T, 16, 7, 8, 1>(s);
    pair_step_sim<T, 16, 8, 7, 1>(s);
    pair_step_sim<T, 16, 9, 6, 1>(s);
    pair_step_sim<T, 16, 10, 5, 1>(s);
    pair_step_sim<T, 16, 11, 4, 1>(s);
    pair_step_sim<T, 16, 12, 3, 1>(s);
    pair_step_sim<T, 16, 13, 2, 1>(s);
    pair_step_sim<T, 16, 14, 1, 1>(s);
    pair_step_sim<T, 16, 15, 0, 1>(s);
    for (int t = 0; t < 2; ++t) local_bitonic_merge16_desc(s.r[t]);
}
template <typename T>
inline void sim_warp32_TMEM_2x16_Sort32(WarpState<T, 32, 16>& w) {
    for (int lane = 0; lane < 32; ++lane) local_sort16_desc(w.r[lane]);
    warp32_pair_step_sim<T, 16, 0, 15, 1>(w);
    warp32_pair_step_sim<T, 16, 1, 14, 1>(w);
    warp32_pair_step_sim<T, 16, 2, 13, 1>(w);
    warp32_pair_step_sim<T, 16, 3, 12, 1>(w);
    warp32_pair_step_sim<T, 16, 4, 11, 1>(w);
    warp32_pair_step_sim<T, 16, 5, 10, 1>(w);
    warp32_pair_step_sim<T, 16, 6, 9, 1>(w);
    warp32_pair_step_sim<T, 16, 7, 8, 1>(w);
    warp32_pair_step_sim<T, 16, 8, 7, 1>(w);
    warp32_pair_step_sim<T, 16, 9, 6, 1>(w);
    warp32_pair_step_sim<T, 16, 10, 5, 1>(w);
    warp32_pair_step_sim<T, 16, 11, 4, 1>(w);
    warp32_pair_step_sim<T, 16, 12, 3, 1>(w);
    warp32_pair_step_sim<T, 16, 13, 2, 1>(w);
    warp32_pair_step_sim<T, 16, 14, 1, 1>(w);
    warp32_pair_step_sim<T, 16, 15, 0, 1>(w);
    for (int lane = 0; lane < 32; ++lane) local_bitonic_merge16_desc(w.r[lane]);
}
#endif

// ----------------------------------------------------------------------------
// TMEM_2x32_Top8 (2x32=64, S=1, SHFL=4, fminmax=284, DPX3=228, CDNA4=200, 0 B SMEM/LDS)
// Output: 2-lane r[0..3] (4 winners/lane)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void TMEM_2x32_Top8(T (&r)[32], int lane_id) {
    const int t = lane_id & 1;
    local_top8_of_32_desc(r);
    pair_step_device<T, 32, 0, 0, 0>(r, t);
    pair_step_device<T, 32, 1, 1, 0>(r, t);
    pair_step_device<T, 32, 2, 2, 0>(r, t);
    pair_step_device<T, 32, 3, 3, 0>(r, t);
    local_pair_antipodal_max(r, 4);
}
MMA_EXT_DEF_F32_DPX(TMEM_2x32_Top8, 32)
#else
template <typename T>
inline void sim_TMEM_2x32_Top8(LaneState<T, 2, 32>& s) {
    for (int t = 0; t < 2; ++t) local_top8_of_32_desc(s.r[t]);
    pair_step_sim<T, 32, 0, 0, 0>(s);
    pair_step_sim<T, 32, 1, 1, 0>(s);
    pair_step_sim<T, 32, 2, 2, 0>(s);
    pair_step_sim<T, 32, 3, 3, 0>(s);
    for (int t = 0; t < 2; ++t) local_pair_antipodal_max(s.r[t], 4);
}
#endif

// ----------------------------------------------------------------------------
// TMEM_2x32_Top16 (2x32=64, S=1, SHFL=8, fminmax=400, DPX3=312, CDNA4=268, 0 B SMEM/LDS)
// Output: 2-lane r[0..7] (8 winners/lane)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void TMEM_2x32_Top16(T (&r)[32], int lane_id) {
    const int t = lane_id & 1;
    local_top16_of_32_desc(r);
    pair_step_device<T, 32, 0, 0, 0>(r, t);
    pair_step_device<T, 32, 1, 1, 0>(r, t);
    pair_step_device<T, 32, 2, 2, 0>(r, t);
    pair_step_device<T, 32, 3, 3, 0>(r, t);
    pair_step_device<T, 32, 4, 4, 0>(r, t);
    pair_step_device<T, 32, 5, 5, 0>(r, t);
    pair_step_device<T, 32, 6, 6, 0>(r, t);
    pair_step_device<T, 32, 7, 7, 0>(r, t);
    local_pair_antipodal_max(r, 8);
}
MMA_EXT_DEF_F32_DPX(TMEM_2x32_Top16, 32)
#else
template <typename T>
inline void sim_TMEM_2x32_Top16(LaneState<T, 2, 32>& s) {
    for (int t = 0; t < 2; ++t) local_top16_of_32_desc(s.r[t]);
    pair_step_sim<T, 32, 0, 0, 0>(s);
    pair_step_sim<T, 32, 1, 1, 0>(s);
    pair_step_sim<T, 32, 2, 2, 0>(s);
    pair_step_sim<T, 32, 3, 3, 0>(s);
    pair_step_sim<T, 32, 4, 4, 0>(s);
    pair_step_sim<T, 32, 5, 5, 0>(s);
    pair_step_sim<T, 32, 6, 6, 0>(s);
    pair_step_sim<T, 32, 7, 7, 0>(s);
    for (int t = 0; t < 2; ++t) local_pair_antipodal_max(s.r[t], 8);
}
#endif

// ----------------------------------------------------------------------------
// MFMA_16x2_Top4 (16x2=32, S=9, SHFL=9, fminmax=16, DPX3=16, CDNA4=16, 0 B SMEM/LDS)
// Output: Quad 0 (t=0..3) r[0] (unordered Top-4)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MFMA_16x2_Top4(T (&r)[2], int lane_id) {
    const int t = lane_id & 15;
    local_sort2_desc(r);
    {
        static constexpr int sl_0[16] = {0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0};
        static constexpr int md_0[8] = {0,0,0,0,0,0,0,0};
        mfma_step_device<T, 2, 2>(r, t, sl_0, md_0);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_1[16] = {1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1};
        static constexpr int md_1[8] = {1,0,0,2,1,0,0,2};
        mfma_step_device<T, 2, 1>(r, t, sl_1, md_1);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_2[16] = {1,0,1,1,1,1,0,1,1,0,1,1,1,1,0,1};
        static constexpr int md_2[8] = {2,0,0,1,2,0,0,1};
        mfma_step_device<T, 2, 1>(r, t, sl_2, md_2);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_3[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_3[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_3, md_3);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_4[16] = {0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0};
        static constexpr int md_4[8] = {1,0,0,2,1,0,0,2};
        mfma_step_device<T, 2, 1>(r, t, sl_4, md_4);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_5[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_5[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 4>(r, t, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_6[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_7[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 8>(r, t, sl_8, md_8);
    }
}
MMA_EXT_DEF_F32_DPX(MFMA_16x2_Top4, 2)
#else
template <typename T>
inline void sim_MFMA_16x2_Top4(LaneState<T, 16, 2>& s) {
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_0[16] = {0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0};
        static constexpr int md_0[8] = {0,0,0,0,0,0,0,0};
        mfma_step_sim<T, 2, 2>(s, sl_0, md_0);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_1[16] = {1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1};
        static constexpr int md_1[8] = {1,0,0,2,1,0,0,2};
        mfma_step_sim<T, 2, 1>(s, sl_1, md_1);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_2[16] = {1,0,1,1,1,1,0,1,1,0,1,1,1,1,0,1};
        static constexpr int md_2[8] = {2,0,0,1,2,0,0,1};
        mfma_step_sim<T, 2, 1>(s, sl_2, md_2);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_3[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_3[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_3, md_3);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_4[16] = {0,0,1,1,1,1,0,0,0,0,1,1,1,1,0,0};
        static constexpr int md_4[8] = {1,0,0,2,1,0,0,2};
        mfma_step_sim<T, 2, 1>(s, sl_4, md_4);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_5[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_5[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 4>(s, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_6[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_7[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 8>(s, sl_8, md_8);
    }
}
#endif

// ----------------------------------------------------------------------------
// MFMA_16x2_Top8 (16x2=32, S=7, SHFL=14, fminmax=19, DPX3=19, CDNA4=19, 0 B SMEM/LDS)
// Output: Quad 0 (t=0..3) r[0..1] (unordered Top-8)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MFMA_16x2_Top8(T (&r)[2], int lane_id) {
    const int t = lane_id & 15;
    local_sort2_desc(r);
    {
        static constexpr int sl_0[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 2, 1>(r, t, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 2, 1>(r, t, sl_1, md_1);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_2[16] = {0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1};
        static constexpr int md_2[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0};
        static constexpr int md_3[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_3, md_3);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_4[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_5, md_5);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_6[16] = {0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1};
        static constexpr int md_6[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 4>(r, t, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0};
        static constexpr int md_7[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 4>(r, t, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_9[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_10[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_11[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_11, md_11);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_12[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 8>(r, t, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 8>(r, t, sl_13, md_13);
    }
}
MMA_EXT_DEF_F32_DPX(MFMA_16x2_Top8, 2)
#else
template <typename T>
inline void sim_MFMA_16x2_Top8(LaneState<T, 16, 2>& s) {
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_0[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 2, 1>(s, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 2, 1>(s, sl_1, md_1);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_2[16] = {0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1};
        static constexpr int md_2[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0};
        static constexpr int md_3[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_3, md_3);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_4[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_5, md_5);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_6[16] = {0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1};
        static constexpr int md_6[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 4>(s, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0};
        static constexpr int md_7[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 4>(s, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_9[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_10[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_11[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_11, md_11);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_12[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 8>(s, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 8>(s, sl_13, md_13);
    }
}
#endif

// ----------------------------------------------------------------------------
// MFMA_16x2_SortedTop8 (16x2=32, S=9, SHFL=18, fminmax=20, DPX3=20, CDNA4=20, 0 B SMEM/LDS)
// Output: Quad 0 (t=0..3) r[0..1] blocked desc
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MFMA_16x2_SortedTop8(T (&r)[2], int lane_id) {
    const int t = lane_id & 15;
    local_sort2_desc(r);
    {
        static constexpr int sl_0[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 2, 1>(r, t, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 2, 1>(r, t, sl_1, md_1);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_2[16] = {0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1};
        static constexpr int md_2[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0};
        static constexpr int md_3[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_3, md_3);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_4[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_5, md_5);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_6[16] = {0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1};
        static constexpr int md_6[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 4>(r, t, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0};
        static constexpr int md_7[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 4>(r, t, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_9[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 2>(r, t, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_10[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_11[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 2, 1>(r, t, sl_11, md_11);
    }
    local_sort2_desc(r);
    {
        static constexpr int sl_12[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 8>(r, t, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 8>(r, t, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 2>(r, t, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 2>(r, t, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 1>(r, t, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 2, 1>(r, t, sl_17, md_17);
    }
    local_sort2_desc(r);
}
MMA_EXT_DEF_F32_DPX(MFMA_16x2_SortedTop8, 2)
#else
template <typename T>
inline void sim_MFMA_16x2_SortedTop8(LaneState<T, 16, 2>& s) {
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_0[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 2, 1>(s, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 2, 1>(s, sl_1, md_1);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_2[16] = {0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1};
        static constexpr int md_2[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0};
        static constexpr int md_3[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_3, md_3);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_4[16] = {0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_5, md_5);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_6[16] = {0,0,0,0,1,1,1,1,0,0,0,0,1,1,1,1};
        static constexpr int md_6[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 4>(s, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,0};
        static constexpr int md_7[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 4>(s, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_9[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 2>(s, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_10[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_11[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 2, 1>(s, sl_11, md_11);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
    {
        static constexpr int sl_12[16] = {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 8>(s, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 8>(s, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 2>(s, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 2>(s, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 1>(s, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 2, 1>(s, sl_17, md_17);
    }
    for (int t = 0; t < 16; ++t) local_sort2_desc(s.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MFMA_16x4_Top8 (16x4=64, S=6, SHFL=24, fminmax=39, DPX3=35, CDNA4=33, 0 B SMEM/LDS)
// Output: Pair 0 (t=0..1) r[0..3] (unordered Top-8)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MFMA_16x4_Top8(T (&r)[4], int lane_id) {
    const int t = lane_id & 15;
    local_sort4_s3_desc(r);
    {
        static constexpr int sl_0[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_1, md_1);
    }
    {
        static constexpr int sl_2[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_2[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_3[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_3, md_3);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_4[16] = {0,0,3,3,0,0,3,3,0,0,3,3,0,0,3,3};
        static constexpr int md_4[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 2>(r, t, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,1,2,2,1,1,2,2,1,1,2,2,1,1,2,2};
        static constexpr int md_5[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 2>(r, t, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {2,2,1,1,2,2,1,1,2,2,1,1,2,2,1,1};
        static constexpr int md_6[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 2>(r, t, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {3,3,0,0,3,3,0,0,3,3,0,0,3,3,0,0};
        static constexpr int md_7[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 2>(r, t, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_9[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_10[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_11[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_11, md_11);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_12[16] = {0,0,0,0,3,3,3,3,0,0,0,0,3,3,3,3};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,2,2,2,2,1,1,1,1,2,2,2,2};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {2,2,2,2,1,1,1,1,2,2,2,2,1,1,1,1};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {3,3,3,3,0,0,0,0,3,3,3,3,0,0,0,0};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_17, md_17);
    }
    {
        static constexpr int sl_18[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_18[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_18, md_18);
    }
    {
        static constexpr int sl_19[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_19[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_19, md_19);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_20[16] = {0,0,0,0,0,0,0,0,3,3,3,3,3,3,3,3};
        static constexpr int md_20[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_20, md_20);
    }
    {
        static constexpr int sl_21[16] = {1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2};
        static constexpr int md_21[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_21, md_21);
    }
    {
        static constexpr int sl_22[16] = {2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1};
        static constexpr int md_22[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_22, md_22);
    }
    {
        static constexpr int sl_23[16] = {3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0};
        static constexpr int md_23[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_23, md_23);
    }
}
MMA_EXT_DEF_F32_DPX(MFMA_16x4_Top8, 4)
#else
template <typename T>
inline void sim_MFMA_16x4_Top8(LaneState<T, 16, 4>& s) {
    for (int t = 0; t < 16; ++t) local_sort4_s3_desc(s.r[t]);
    {
        static constexpr int sl_0[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_1, md_1);
    }
    {
        static constexpr int sl_2[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_2[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_3[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_3, md_3);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_4[16] = {0,0,3,3,0,0,3,3,0,0,3,3,0,0,3,3};
        static constexpr int md_4[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 2>(s, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,1,2,2,1,1,2,2,1,1,2,2,1,1,2,2};
        static constexpr int md_5[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 2>(s, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {2,2,1,1,2,2,1,1,2,2,1,1,2,2,1,1};
        static constexpr int md_6[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 2>(s, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {3,3,0,0,3,3,0,0,3,3,0,0,3,3,0,0};
        static constexpr int md_7[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 2>(s, sl_7, md_7);
    }
    {
        static constexpr int sl_8[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_8[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_9[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_10[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_11[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_11, md_11);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_12[16] = {0,0,0,0,3,3,3,3,0,0,0,0,3,3,3,3};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,2,2,2,2,1,1,1,1,2,2,2,2};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {2,2,2,2,1,1,1,1,2,2,2,2,1,1,1,1};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {3,3,3,3,0,0,0,0,3,3,3,3,0,0,0,0};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_17, md_17);
    }
    {
        static constexpr int sl_18[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_18[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_18, md_18);
    }
    {
        static constexpr int sl_19[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_19[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_19, md_19);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_20[16] = {0,0,0,0,0,0,0,0,3,3,3,3,3,3,3,3};
        static constexpr int md_20[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_20, md_20);
    }
    {
        static constexpr int sl_21[16] = {1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2};
        static constexpr int md_21[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_21, md_21);
    }
    {
        static constexpr int sl_22[16] = {2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1};
        static constexpr int md_22[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_22, md_22);
    }
    {
        static constexpr int sl_23[16] = {3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0};
        static constexpr int md_23[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_23, md_23);
    }
}
#endif

// ----------------------------------------------------------------------------
// MFMA_16x4_Top16 (16x4=64, S=7, SHFL=28, fminmax=61, DPX3=57, CDNA4=55, 0 B SMEM/LDS)
// Output: Quad 0 (t=0..3) r[0..3] (unordered Top-16)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_EXT_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MFMA_16x4_Top16(T (&r)[4], int lane_id) {
    const int t = lane_id & 15;
    local_sort4_s3_desc(r);
    {
        static constexpr int sl_0[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_1, md_1);
    }
    {
        static constexpr int sl_2[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_2[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_3[8] = {1,2,1,2,1,2,1,2};
        mfma_step_device<T, 4, 1>(r, t, sl_3, md_3);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_4[16] = {0,0,3,3,0,0,3,3,0,0,3,3,0,0,3,3};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,1,2,2,1,1,2,2,1,1,2,2,1,1,2,2};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {2,2,1,1,2,2,1,1,2,2,1,1,2,2,1,1};
        static constexpr int md_6[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {3,3,0,0,3,3,0,0,3,3,0,0,3,3,0,0};
        static constexpr int md_7[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_7, md_7);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_8[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_8[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_9[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_10[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_11[8] = {1,1,2,2,1,1,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_11, md_11);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_12[16] = {0,0,0,0,3,3,3,3,0,0,0,0,3,3,3,3};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,2,2,2,2,1,1,1,1,2,2,2,2};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {2,2,2,2,1,1,1,1,2,2,2,2,1,1,1,1};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {3,3,3,3,0,0,0,0,3,3,3,3,0,0,0,0};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 4>(r, t, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_17, md_17);
    }
    {
        static constexpr int sl_18[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_18[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_18, md_18);
    }
    {
        static constexpr int sl_19[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_19[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 2>(r, t, sl_19, md_19);
    }
    {
        static constexpr int sl_20[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_20[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_20, md_20);
    }
    {
        static constexpr int sl_21[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_21[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_21, md_21);
    }
    {
        static constexpr int sl_22[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_22[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_22, md_22);
    }
    {
        static constexpr int sl_23[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_23[8] = {1,1,1,1,2,2,2,2};
        mfma_step_device<T, 4, 1>(r, t, sl_23, md_23);
    }
    local_bitonic_merge4_desc(r);
    {
        static constexpr int sl_24[16] = {0,0,0,0,0,0,0,0,3,3,3,3,3,3,3,3};
        static constexpr int md_24[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_24, md_24);
    }
    {
        static constexpr int sl_25[16] = {1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2};
        static constexpr int md_25[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_25, md_25);
    }
    {
        static constexpr int sl_26[16] = {2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1};
        static constexpr int md_26[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_26, md_26);
    }
    {
        static constexpr int sl_27[16] = {3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0};
        static constexpr int md_27[8] = {1,1,1,1,1,1,1,1};
        mfma_step_device<T, 4, 8>(r, t, sl_27, md_27);
    }
}
MMA_EXT_DEF_F32_DPX(MFMA_16x4_Top16, 4)
#else
template <typename T>
inline void sim_MFMA_16x4_Top16(LaneState<T, 16, 4>& s) {
    for (int t = 0; t < 16; ++t) local_sort4_s3_desc(s.r[t]);
    {
        static constexpr int sl_0[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_1, md_1);
    }
    {
        static constexpr int sl_2[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_2[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_3[8] = {1,2,1,2,1,2,1,2};
        mfma_step_sim<T, 4, 1>(s, sl_3, md_3);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_4[16] = {0,0,3,3,0,0,3,3,0,0,3,3,0,0,3,3};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,1,2,2,1,1,2,2,1,1,2,2,1,1,2,2};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {2,2,1,1,2,2,1,1,2,2,1,1,2,2,1,1};
        static constexpr int md_6[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {3,3,0,0,3,3,0,0,3,3,0,0,3,3,0,0};
        static constexpr int md_7[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_7, md_7);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_8[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_8[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_9[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_10[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_11[8] = {1,1,2,2,1,1,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_11, md_11);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_12[16] = {0,0,0,0,3,3,3,3,0,0,0,0,3,3,3,3};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,2,2,2,2,1,1,1,1,2,2,2,2};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {2,2,2,2,1,1,1,1,2,2,2,2,1,1,1,1};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {3,3,3,3,0,0,0,0,3,3,3,3,0,0,0,0};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 4>(s, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_17, md_17);
    }
    {
        static constexpr int sl_18[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_18[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_18, md_18);
    }
    {
        static constexpr int sl_19[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_19[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 2>(s, sl_19, md_19);
    }
    {
        static constexpr int sl_20[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_20[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_20, md_20);
    }
    {
        static constexpr int sl_21[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_21[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_21, md_21);
    }
    {
        static constexpr int sl_22[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_22[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_22, md_22);
    }
    {
        static constexpr int sl_23[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_23[8] = {1,1,1,1,2,2,2,2};
        mfma_step_sim<T, 4, 1>(s, sl_23, md_23);
    }
    for (int t = 0; t < 16; ++t) local_bitonic_merge4_desc(s.r[t]);
    {
        static constexpr int sl_24[16] = {0,0,0,0,0,0,0,0,3,3,3,3,3,3,3,3};
        static constexpr int md_24[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_24, md_24);
    }
    {
        static constexpr int sl_25[16] = {1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2};
        static constexpr int md_25[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_25, md_25);
    }
    {
        static constexpr int sl_26[16] = {2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1};
        static constexpr int md_26[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_26, md_26);
    }
    {
        static constexpr int sl_27[16] = {3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0};
        static constexpr int md_27[8] = {1,1,1,1,1,1,1,1};
        mfma_step_sim<T, 4, 8>(s, sl_27, md_27);
    }
}
template <typename T>
inline void sim_wave64_MFMA_16x4_Top16(WarpState<T, 64, 4>& w) {
    for (int lane = 0; lane < 64; ++lane) local_sort4_s3_desc(w.r[lane]);
    {
        static constexpr int sl_0[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_0[8] = {1,2,1,2,1,2,1,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_0, md_0);
    }
    {
        static constexpr int sl_1[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_1[8] = {1,2,1,2,1,2,1,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_1, md_1);
    }
    {
        static constexpr int sl_2[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_2[8] = {1,2,1,2,1,2,1,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_2, md_2);
    }
    {
        static constexpr int sl_3[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_3[8] = {1,2,1,2,1,2,1,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_3, md_3);
    }
    for (int lane = 0; lane < 64; ++lane) local_bitonic_merge4_desc(w.r[lane]);
    {
        static constexpr int sl_4[16] = {0,0,3,3,0,0,3,3,0,0,3,3,0,0,3,3};
        static constexpr int md_4[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_4, md_4);
    }
    {
        static constexpr int sl_5[16] = {1,1,2,2,1,1,2,2,1,1,2,2,1,1,2,2};
        static constexpr int md_5[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_5, md_5);
    }
    {
        static constexpr int sl_6[16] = {2,2,1,1,2,2,1,1,2,2,1,1,2,2,1,1};
        static constexpr int md_6[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_6, md_6);
    }
    {
        static constexpr int sl_7[16] = {3,3,0,0,3,3,0,0,3,3,0,0,3,3,0,0};
        static constexpr int md_7[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_7, md_7);
    }
    for (int lane = 0; lane < 64; ++lane) local_bitonic_merge4_desc(w.r[lane]);
    {
        static constexpr int sl_8[16] = {0,3,0,3,0,3,0,3,0,3,0,3,0,3,0,3};
        static constexpr int md_8[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_8, md_8);
    }
    {
        static constexpr int sl_9[16] = {1,2,1,2,1,2,1,2,1,2,1,2,1,2,1,2};
        static constexpr int md_9[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_9, md_9);
    }
    {
        static constexpr int sl_10[16] = {2,1,2,1,2,1,2,1,2,1,2,1,2,1,2,1};
        static constexpr int md_10[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_10, md_10);
    }
    {
        static constexpr int sl_11[16] = {3,0,3,0,3,0,3,0,3,0,3,0,3,0,3,0};
        static constexpr int md_11[8] = {1,1,2,2,1,1,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_11, md_11);
    }
    for (int lane = 0; lane < 64; ++lane) local_bitonic_merge4_desc(w.r[lane]);
    {
        static constexpr int sl_12[16] = {0,0,0,0,3,3,3,3,0,0,0,0,3,3,3,3};
        static constexpr int md_12[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 4>(w, sl_12, md_12);
    }
    {
        static constexpr int sl_13[16] = {1,1,1,1,2,2,2,2,1,1,1,1,2,2,2,2};
        static constexpr int md_13[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 4>(w, sl_13, md_13);
    }
    {
        static constexpr int sl_14[16] = {2,2,2,2,1,1,1,1,2,2,2,2,1,1,1,1};
        static constexpr int md_14[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 4>(w, sl_14, md_14);
    }
    {
        static constexpr int sl_15[16] = {3,3,3,3,0,0,0,0,3,3,3,3,0,0,0,0};
        static constexpr int md_15[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 4>(w, sl_15, md_15);
    }
    {
        static constexpr int sl_16[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_16[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_16, md_16);
    }
    {
        static constexpr int sl_17[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_17[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_17, md_17);
    }
    {
        static constexpr int sl_18[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_18[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_18, md_18);
    }
    {
        static constexpr int sl_19[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_19[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 2>(w, sl_19, md_19);
    }
    {
        static constexpr int sl_20[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        static constexpr int md_20[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_20, md_20);
    }
    {
        static constexpr int sl_21[16] = {1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        static constexpr int md_21[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_21, md_21);
    }
    {
        static constexpr int sl_22[16] = {2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2};
        static constexpr int md_22[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_22, md_22);
    }
    {
        static constexpr int sl_23[16] = {3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3};
        static constexpr int md_23[8] = {1,1,1,1,2,2,2,2};
        wave64_mfma_step_sim<T, 4, 1>(w, sl_23, md_23);
    }
    for (int lane = 0; lane < 64; ++lane) local_bitonic_merge4_desc(w.r[lane]);
    {
        static constexpr int sl_24[16] = {0,0,0,0,0,0,0,0,3,3,3,3,3,3,3,3};
        static constexpr int md_24[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 8>(w, sl_24, md_24);
    }
    {
        static constexpr int sl_25[16] = {1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2};
        static constexpr int md_25[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 8>(w, sl_25, md_25);
    }
    {
        static constexpr int sl_26[16] = {2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1};
        static constexpr int md_26[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 8>(w, sl_26, md_26);
    }
    {
        static constexpr int sl_27[16] = {3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0};
        static constexpr int md_27[8] = {1,1,1,1,1,1,1,1};
        wave64_mfma_step_sim<T, 4, 8>(w, sl_27, md_27);
    }
}
#endif

} // namespace mma_fragnet_ext
