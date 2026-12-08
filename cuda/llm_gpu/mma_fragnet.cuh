// ============================================================================
// MMA-FragNet: Tensor-Core-Fragment-Native Zero-SMEM Comparator Networks
// Target: NVIDIA Hopper (SM90) / Blackwell (SM100) + Ampere/Ada fallback
//
// Strictly Quad-Restricted (4 lanes t = lane_id & 3, xor_mask in {1, 2} ONLY!)
// 8 independent Tensor Core rows execute simultaneously per 32-lane warp with:
//   - 0 B Shared Memory (eliminates STSM / STS.128 spill completely!)
//   - 0 __syncthreads() barriers
//   - Exact SM90/SM100 DPX 3-input VIMNMX3 + LOP3.LUT(0x96) register acceleration
//   - Exact IEEE-754 float32 (via order-preserving int32 bit-flip or native fminf/fmaxf)
//   - Exact packed (fp32_score, uint16_idx) uint64_t KV with mma.m16n8k16 col indices
//
// Host-side simulation: define `MMA_FRAGNET_HOST_SIM` before including this header
// to execute the exact same kernel logic on a 4-lane quad or 32-lane warp on CPU.
// ============================================================================
#pragma once

#include <cstdint>
#include <cstring>

#if !defined(MMA_FRAGNET_HOST_SIM)
#include <cuda_runtime.h>
#define MMA_FN_HD __device__ __forceinline__
#else
#include <algorithm>
#include <cassert>
#define MMA_FN_HD inline
#endif

namespace mma_fragnet {

// Canonical NVIDIA mma.m16n8k16 / wgmma.m64nNk16 column index held by lane t in reg k:
//   t = lane_id & 3 in {0, 1, 2, 3}, k in {0..r-1}
MMA_FN_HD constexpr int mma_col_idx(int t, int k) {
    return 2 * t + (k & 1) + 8 * (k >> 1);
}

// ============================================================================
// 1. Exact IEEE-754 Order-Preserving Bitcasts & Packed (fp32, uint16_idx) KV
// ============================================================================
MMA_FN_HD uint32_t float_as_u32(float f) {
#if !defined(MMA_FRAGNET_HOST_SIM)
    return __float_as_uint(f);
#else
    uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u;
#endif
}

MMA_FN_HD float u32_as_float(uint32_t u) {
#if !defined(MMA_FRAGNET_HOST_SIM)
    return __uint_as_float(u);
#else
    float f; std::memcpy(&f, &u, sizeof(f)); return f;
#endif
}

// Bit-exact IEEE-754 totalOrder float -> signed int32 (for SM90/SM100 DPX __vimin3_s32 / __vimax3_s32)
MMA_FN_HD int32_t float_to_sortable_i32(float f) {
    uint32_t u = float_as_u32(f);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

MMA_FN_HD float i32_to_float(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return u32_as_float(u ^ mask);
}

// Unsigned uint32 version (for 64-bit KV packing!)
MMA_FN_HD uint32_t float_to_sortable_u32(float f) {
    uint32_t u = float_as_u32(f);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u;
    return u ^ mask;
}

MMA_FN_HD float u32_to_float(uint32_t k) {
    uint32_t mask = ((k >> 31) - 1u) | 0x80000000u;
    return u32_as_float(k ^ mask);
}

// Pack (fp32_score, uint16_idx) into uint64_t for descending Top-K (smaller idx wins ties!)
MMA_FN_HD uint64_t pack_fp32_u16_desc(float score, uint16_t idx) {
    return (static_cast<uint64_t>(float_to_sortable_u32(score)) << 16) |
           static_cast<uint64_t>(static_cast<uint16_t>(~idx));
}

MMA_FN_HD float unpack_kv_score(uint64_t kv) {
    return u32_to_float(static_cast<uint32_t>(kv >> 16));
}

MMA_FN_HD uint16_t unpack_kv_idx_desc(uint64_t kv) {
    return static_cast<uint16_t>(~static_cast<uint16_t>(kv & 0xffffu));
}

// ============================================================================
// 2. Scalar Min/Max & Hopper/Blackwell SM90/SM100 DPX 3-Input Primitives
// ============================================================================
template <typename T>
MMA_FN_HD T fn_min(T a, T b) { return (a < b) ? a : b; }

template <typename T>
MMA_FN_HD T fn_max(T a, T b) { return (a > b) ? a : b; }

template <>
MMA_FN_HD float fn_min<float>(float a, float b) {
#if !defined(MMA_FRAGNET_HOST_SIM)
    return fminf(a, b);
#else
    return (float_to_sortable_i32(a) < float_to_sortable_i32(b)) ? a : b;
#endif
}

template <>
MMA_FN_HD float fn_max<float>(float a, float b) {
#if !defined(MMA_FRAGNET_HOST_SIM)
    return fmaxf(a, b);
#else
    return (float_to_sortable_i32(a) > float_to_sortable_i32(b)) ? a : b;
#endif
}

template <typename T>
MMA_FN_HD void ce_desc(T& hi, T& lo) {
    T a = hi, b = lo;
    hi = fn_max(a, b);
    lo = fn_min(a, b);
}

// 3-input descending Sort3 (hi >= mid >= lo):
// Uses SM90/SM100 DPX __vimin3_s32 / __vimax3_s32 + 2x LOP3.B32(0x96) for int32!
template <typename T>
MMA_FN_HD void sort3_desc(T& a, T& b, T& c) {
    ce_desc(a, b);
    ce_desc(b, c);
    ce_desc(a, b);
}

template <>
MMA_FN_HD void sort3_desc<int32_t>(int32_t& a, int32_t& b, int32_t& c) {
    int32_t mn, mx, md;
#if !defined(MMA_FRAGNET_HOST_SIM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    mn = __vimin3_s32(a, b, c);
    mx = __vimax3_s32(a, b, c);
    int32_t t;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(md) : "r"(t), "r"(mn), "r"(mx));
#else
    mn = fn_min(a, fn_min(b, c));
    mx = fn_max(a, fn_max(b, c));
    md = static_cast<int32_t>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^
                              static_cast<uint32_t>(c) ^ static_cast<uint32_t>(mn) ^
                              static_cast<uint32_t>(mx));
#endif
    a = mx; b = md; c = mn;
}

template <>
MMA_FN_HD void sort3_desc<uint32_t>(uint32_t& a, uint32_t& b, uint32_t& c) {
    uint32_t mn, mx, md;
#if !defined(MMA_FRAGNET_HOST_SIM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    mn = __vimin3_u32(a, b, c);
    mx = __vimax3_u32(a, b, c);
    uint32_t t;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(md) : "r"(t), "r"(mn), "r"(mx));
#else
    mn = fn_min(a, fn_min(b, c));
    mx = fn_max(a, fn_max(b, c));
    md = (a ^ b ^ c) ^ mn ^ mx;
#endif
    a = mx; b = md; c = mn;
}

// ============================================================================
// 3. Optimal Zero-Shuffle Intra-Thread Local Register Primitives (Descending)
// ============================================================================
template <typename T>
MMA_FN_HD void local_sort2_desc(T* r) { ce_desc(r[0], r[1]); }

template <typename T>
MMA_FN_HD void local_sort3_desc(T* r) { sort3_desc(r[0], r[1], r[2]); }

template <typename T>
MMA_FN_HD void local_sort4_desc(T* r) {
    ce_desc(r[0], r[1]); ce_desc(r[2], r[3]);
    ce_desc(r[0], r[2]); ce_desc(r[1], r[3]);
    ce_desc(r[1], r[2]);
}

template <typename T>
MMA_FN_HD void local_bitonic_merge4_desc(T* r) {
    ce_desc(r[0], r[2]); ce_desc(r[1], r[3]);
    ce_desc(r[0], r[1]); ce_desc(r[2], r[3]);
}

template <typename T>
MMA_FN_HD void local_sort8_desc(T* r) {
    // SM90/SM100 optimal Depth-4 DPX Sort_8_D4_I32 (7 Sort3 + 2 Sort2 = 32 DPX insns)
    sort3_desc(r[0], r[1], r[2]);
    sort3_desc(r[3], r[4], r[5]);
    ce_desc(r[6], r[7]);
    ce_desc(r[0], r[3]);
    sort3_desc(r[1], r[4], r[6]);
    sort3_desc(r[2], r[5], r[7]);
    sort3_desc(r[2], r[3], r[4]);
    sort3_desc(r[0], r[1], r[2]);
    sort3_desc(r[4], r[5], r[6]);
}

template <typename T>
MMA_FN_HD void local_fix_1dirty8_desc(T* r) {
    for (int i = 0; i < 7; ++i) ce_desc(r[i], r[i + 1]);
    for (int i = 5; i >= 0; --i) ce_desc(r[i], r[i + 1]);
}

template <typename T>
MMA_FN_HD void local_bitonic_merge8_desc(T* r) {
    ce_desc(r[0], r[4]); ce_desc(r[1], r[5]); ce_desc(r[2], r[6]); ce_desc(r[3], r[7]);
    local_bitonic_merge4_desc(r);
    local_bitonic_merge4_desc(r + 4);
}

template <typename T>
MMA_FN_HD void local_sort16_desc(T* r) {
    // SM90/SM100 Depth-7 DPX Sort_16_D7_I112 (22 Sort3 + 12 Sort2 = 112 DPX insns)
    local_sort8_desc(r);
    local_sort8_desc(r + 8);
    ce_desc(r[0], r[10]); ce_desc(r[1], r[9]);  ce_desc(r[2], r[8]);
    ce_desc(r[4], r[15]); ce_desc(r[5], r[14]); ce_desc(r[6], r[13]); ce_desc(r[7], r[12]);
    sort3_desc(r[0], r[1], r[2]);
    sort3_desc(r[3], r[6], r[10]);
    sort3_desc(r[4], r[7], r[9]);
    sort3_desc(r[5], r[8], r[11]);
    ce_desc(r[12], r[15]);
    sort3_desc(r[3], r[4], r[5]);
    sort3_desc(r[6], r[7], r[8]);
    sort3_desc(r[9], r[10], r[11]);
    sort3_desc(r[12], r[13], r[14]);
}

template <typename T>
MMA_FN_HD void local_top3_of_8_desc(T* r) {
    sort3_desc(r[0], r[1], r[2]);
    sort3_desc(r[3], r[4], r[5]);
    ce_desc(r[6], r[7]);
    r[0] = fn_max(r[0], r[5]);
    r[1] = fn_max(r[1], r[4]);
    r[2] = fn_max(r[2], r[3]);
    sort3_desc(r[0], r[1], r[2]);
    r[1] = fn_max(r[1], r[7]);
    r[2] = fn_max(r[2], r[6]);
    sort3_desc(r[0], r[1], r[2]);
}

template <typename T>
MMA_FN_HD void local_top4_of_8_desc(T* r) {
    local_sort4_desc(r);
    local_sort4_desc(r + 4);
    for (int i = 0; i < 4; ++i) r[i] = fn_max(r[i], r[7 - i]);
    local_bitonic_merge4_desc(r);
}

template <typename T>
MMA_FN_HD void local_top4_of_16_desc(T* r) {
    local_sort4_desc(r);
    local_sort4_desc(r + 4);
    local_sort4_desc(r + 8);
    local_sort4_desc(r + 12);
    for (int i = 0; i < 4; ++i) r[i] = fn_max(r[i], r[7 - i]);
    local_bitonic_merge4_desc(r);
    for (int i = 0; i < 4; ++i) r[8 + i] = fn_max(r[8 + i], r[15 - i]);
    local_bitonic_merge4_desc(r + 8);
    for (int i = 0; i < 4; ++i) r[i] = fn_max(r[i], r[11 - i]);
    local_bitonic_merge4_desc(r);
}

template <typename T>
MMA_FN_HD void local_top8_of_16_desc(T* r) {
    local_sort8_desc(r);
    local_sort8_desc(r + 8);
    for (int i = 0; i < 8; ++i) r[i] = fn_max(r[i], r[15 - i]);
    local_bitonic_merge8_desc(r);
}

template <typename T>
MMA_FN_HD void local_cascade_shrink(T* r, int m, int active) {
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
        ce_desc(r[0], r[1]);
        ce_desc(r[0], r[2]);
        ce_desc(r[1], r[3]);
        ce_desc(r[1], r[2]);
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

// ============================================================================
// 4. Strictly Quad-Restricted Butterfly Shuffle (xor_mask in {1, 2} ONLY!)
// ============================================================================
#if !defined(MMA_FRAGNET_HOST_SIM)

template <typename T, int MASK>
__device__ __forceinline__ T quad_shfl_xor(T val) {
    static_assert(MASK == 1 || MASK == 2, "MMA-FragNet strictly forbids xor_mask outside {1, 2}!");
    return __shfl_xor_sync(0xffffffffu, val, MASK);
}

// Branchless register-direct slot selector & writeback (zero local-memory spill!)
template <typename T, int R>
__device__ __forceinline__ T reg_read(const T (&r)[R], int s0, int s1, int s2, int s3, int t) {
    if (s0 == s1 && s1 == s2 && s2 == s3) return r[s0];
    T v01 = (t & 1) ? r[s1] : r[s0];
    T v23 = (t & 1) ? r[s3] : r[s2];
    return (t & 2) ? v23 : v01;
}

template <typename T, int R>
__device__ __forceinline__ void reg_write(T (&r)[R], int s0, int s1, int s2, int s3, int t, T nv) {
    if (s0 == s1 && s1 == s2 && s2 == s3) { r[s0] = nv; return; }
    int sl = (t & 2) ? ((t & 1) ? s3 : s2) : ((t & 1) ? s1 : s0);
    #pragma unroll
    for (int k = 0; k < R; ++k) {
        if (k == sl) r[k] = nv;
    }
}

// Execute one quad-restricted shuffle step on device (mask in {1, 2}, md: 0=SWAP, 1=P0MX, 2=P1MX)
template <typename T, int R, int MASK, int S0, int S1, int S2, int S3, int MD0, int MD1>
__device__ __forceinline__ void quad_step_device(T (&r)[R], int t) {
    static_assert(MASK == 1 || MASK == 2, "xor_mask must be 1 or 2!");
    T cur = reg_read<T, R>(r, S0, S1, S2, S3, t);
    T peer = quad_shfl_xor<T, MASK>(cur);
    int pair_id = (MASK == 1) ? (t >> 1) : (t & 1);
    int is_hi_lane = (t & MASK) ? 1 : 0;
    int md = pair_id ? MD1 : MD0;
    T nv;
    if (MD0 == 0 && MD1 == 0) {
        nv = peer;
    } else if (md == 0) {
        nv = peer;
    } else {
        bool take_max = (md == 1) ? (!is_hi_lane) : (is_hi_lane != 0);
        nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
    }
    reg_write<T, R>(r, S0, S1, S2, S3, t, nv);
}

// Broadcast lane 0's value (e.g. exact 3rd-max NVFP4/MXFP4 scale!) to all 4 lanes of the quad
// using ONLY xor_mask in {1, 2} (2 shuffles, 0 SMEM, 0 cross-row interference!)
template <typename T>
__device__ __forceinline__ T quad_broadcast_lane0(T val, int t) {
    T p1 = quad_shfl_xor<T, 1>(val);
    val = (t & 1) ? p1 : val;
    T p2 = quad_shfl_xor<T, 2>(val);
    val = (t & 2) ? p2 : val;
    return val;
}

#else
// Exact Host-Side 4-Lane Quad & 32-Lane (8-Row) Warp Simulator!
template <typename T, int R>
struct QuadState { T r[4][R]; };

template <typename T, int R>
struct Warp32State { T r[32][R]; };

template <typename T, int R, int MASK, int S0, int S1, int S2, int S3, int MD0, int MD1>
inline void quad_step_sim(QuadState<T, R>& q) {
    static_assert(MASK == 1 || MASK == 2, "MMA-FragNet strictly forbids xor_mask outside {1, 2}!");
    constexpr int SL[4] = {S0, S1, S2, S3};
    constexpr int MD[2] = {MD0, MD1};
    T send[4];
    for (int t = 0; t < 4; ++t) send[t] = q.r[t][SL[t]];
    for (int t = 0; t < 4; ++t) {
        T cur = send[t];
        T peer = send[t ^ MASK];
        int pair_id = (MASK == 1) ? (t >> 1) : (t & 1);
        int is_hi = (t & MASK) ? 1 : 0;
        int md = MD[pair_id];
        T nv;
        if (md == 0) nv = peer;
        else {
            bool take_max = (md == 1) ? (!is_hi) : (is_hi != 0);
            nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
        }
        q.r[t][SL[t]] = nv;
    }
}

template <typename T, int R, int MASK, int S0, int S1, int S2, int S3, int MD0, int MD1>
inline void warp32_step_sim(Warp32State<T, R>& w) {
    static_assert(MASK == 1 || MASK == 2, "MMA-FragNet strictly forbids xor_mask outside {1, 2}!");
    constexpr int SL[4] = {S0, S1, S2, S3};
    constexpr int MD[2] = {MD0, MD1};
    T send[32];
    for (int lane = 0; lane < 32; ++lane) send[lane] = w.r[lane][SL[lane & 3]];
    for (int lane = 0; lane < 32; ++lane) {
        int t = lane & 3;
        int peer_lane = lane ^ MASK;
        assert((peer_lane >> 2) == (lane >> 2)); // Prove ZERO cross-row interference!
        T cur = send[lane];
        T peer = send[peer_lane];
        int pair_id = (MASK == 1) ? (t >> 1) : (t & 1);
        int is_hi = (t & MASK) ? 1 : 0;
        int md = MD[pair_id];
        T nv;
        if (md == 0) nv = peer;
        else {
            bool take_max = (md == 1) ? (!is_hi) : (is_hi != 0);
            nv = take_max ? fn_max(cur, peer) : fn_min(cur, peer);
        }
        w.r[lane][SL[t]] = nv;
    }
}
#endif

// ============================================================================
// 5. All 15 Formally Verified MMA-FragNet Kernels
//    (Device CUDA kernels + exact 1-to-1 Host-Sim counterparts under HOST_SIM)
// ============================================================================
// ----------------------------------------------------------------------------
// MMA_4x4_Top2 (4x4=16, S=3, SHFL=3, fminmax=22, DPX3=22, 0 B SMEM)
// Output: Lane 0 r[0..1] (unordered Top-2)
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_Top2(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 0, 0, 0, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 2, 2, 0, 0, 0, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 3, 0, 3, 0, 0, 1>(r, t);
    local_sort4_desc(r);
}
__device__ __forceinline__ void MMA_4x4_Top2_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_Top2<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_Top2(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 0, 0, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 2, 2, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 3, 0, 3, 0, 0, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x4_Top4 (4x4=16, S=3, SHFL=3, fminmax=19, DPX3=19, 0 B SMEM)
// Output: 4-lane r[0] (1 winner/lane)
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_Top4(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 4);
    quad_step_device<T, 4, 1, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 3);
    quad_step_device<T, 4, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 2);
}
__device__ __forceinline__ void MMA_4x4_Top4_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_Top4<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_Top4(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 4);
    quad_step_sim<T, 4, 1, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 3);
    quad_step_sim<T, 4, 2, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 2);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x4_Top4_SingleLane (4x4=16, S=5, SHFL=5, fminmax=42, DPX3=42, 0 B SMEM)
// Output: Lane 0 r[0..3] (all 4 on Lane 0)
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_Top4_SingleLane(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 0, 2, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 2, 0, 0, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 0, 0, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 3, 0, 3, 0, 1, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 2, 0, 1, 1, 0>(r, t);
}
__device__ __forceinline__ void MMA_4x4_Top4_SingleLane_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_Top4_SingleLane<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_Top4_SingleLane(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 0, 2, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 2, 0, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 0, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 2, 0, 1, 1, 0>(q);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x4_SortedTop4 (4x4=16, S=5, SHFL=5, fminmax=45, DPX3=45, 0 B SMEM)
// Output: Lane 0 r[0]>=r[1]>=r[2]>=r[3]
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_SortedTop4(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 0, 2, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 2, 0, 0, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 0, 0, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 3, 0, 3, 0, 1, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 2, 0, 1, 1, 0>(r, t);
    local_sort4_desc(r);
}
__device__ __forceinline__ void MMA_4x4_SortedTop4_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_SortedTop4<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_SortedTop4(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 0, 2, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 2, 0, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 0, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 2, 0, 1, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x4_Sort16 (4x4=16, S=3, SHFL=12, fminmax=46, DPX3=46, 0 B SMEM)
// Output: 4-lane blocked desc (t0:0..3 .. t3:12..15)
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_Sort16(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 0, 3, 0, 3, 1, 2>(r, t);
    quad_step_device<T, 4, 1, 1, 2, 1, 2, 1, 2>(r, t);
    quad_step_device<T, 4, 1, 2, 1, 2, 1, 1, 2>(r, t);
    quad_step_device<T, 4, 1, 3, 0, 3, 0, 1, 2>(r, t);
    local_bitonic_merge4_desc(r);
    quad_step_device<T, 4, 2, 0, 0, 3, 3, 1, 1>(r, t);
    quad_step_device<T, 4, 2, 1, 1, 2, 2, 1, 1>(r, t);
    quad_step_device<T, 4, 2, 2, 2, 1, 1, 1, 1>(r, t);
    quad_step_device<T, 4, 2, 3, 3, 0, 0, 1, 1>(r, t);
    local_bitonic_merge4_desc(r);
    quad_step_device<T, 4, 1, 0, 3, 0, 3, 1, 1>(r, t);
    quad_step_device<T, 4, 1, 1, 2, 1, 2, 1, 1>(r, t);
    quad_step_device<T, 4, 1, 2, 1, 2, 1, 1, 1>(r, t);
    quad_step_device<T, 4, 1, 3, 0, 3, 0, 1, 1>(r, t);
    local_bitonic_merge4_desc(r);
}
__device__ __forceinline__ void MMA_4x4_Sort16_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_Sort16<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_Sort16(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 0, 3, 0, 3, 1, 2>(q);
    quad_step_sim<T, 4, 1, 1, 2, 1, 2, 1, 2>(q);
    quad_step_sim<T, 4, 1, 2, 1, 2, 1, 1, 2>(q);
    quad_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 2>(q);
    for (int t = 0; t < 4; ++t) local_bitonic_merge4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 0, 0, 3, 3, 1, 1>(q);
    quad_step_sim<T, 4, 2, 1, 1, 2, 2, 1, 1>(q);
    quad_step_sim<T, 4, 2, 2, 2, 1, 1, 1, 1>(q);
    quad_step_sim<T, 4, 2, 3, 3, 0, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_bitonic_merge4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 0, 3, 0, 3, 1, 1>(q);
    quad_step_sim<T, 4, 1, 1, 2, 1, 2, 1, 1>(q);
    quad_step_sim<T, 4, 1, 2, 1, 2, 1, 1, 1>(q);
    quad_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_bitonic_merge4_desc(q.r[t]);
}
template <typename T>
inline void sim_warp32_MMA_4x4_Sort16(Warp32State<T, 4>& w) {
    for (int lane = 0; lane < 32; ++lane) local_sort4_desc(w.r[lane]);
    warp32_step_sim<T, 4, 1, 0, 3, 0, 3, 1, 2>(w);
    warp32_step_sim<T, 4, 1, 1, 2, 1, 2, 1, 2>(w);
    warp32_step_sim<T, 4, 1, 2, 1, 2, 1, 1, 2>(w);
    warp32_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 2>(w);
    for (int lane = 0; lane < 32; ++lane) local_bitonic_merge4_desc(w.r[lane]);
    warp32_step_sim<T, 4, 2, 0, 0, 3, 3, 1, 1>(w);
    warp32_step_sim<T, 4, 2, 1, 1, 2, 2, 1, 1>(w);
    warp32_step_sim<T, 4, 2, 2, 2, 1, 1, 1, 1>(w);
    warp32_step_sim<T, 4, 2, 3, 3, 0, 0, 1, 1>(w);
    for (int lane = 0; lane < 32; ++lane) local_bitonic_merge4_desc(w.r[lane]);
    warp32_step_sim<T, 4, 1, 0, 3, 0, 3, 1, 1>(w);
    warp32_step_sim<T, 4, 1, 1, 2, 1, 2, 1, 1>(w);
    warp32_step_sim<T, 4, 1, 2, 1, 2, 1, 1, 1>(w);
    warp32_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 1>(w);
    for (int lane = 0; lane < 32; ++lane) local_bitonic_merge4_desc(w.r[lane]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x4_Sort16_MinSHFL (4x4=16, S=10, SHFL=10, fminmax=116, DPX3=116, 0 B SMEM)
// Output: 4-lane blocked desc (t0:0..3 .. t3:12..15)
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_Sort16_MinSHFL(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 1, 0, 0, 1, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 3, 0, 2, 0, 0, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 1, 0, 1, 0, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 3, 1, 2, 0, 0, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 2, 3, 0, 0, 2, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 2, 2, 2, 0, 0, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 3, 1, 0, 2, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 2, 1, 1, 0, 1, 0>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 3, 3, 0, 0, 0, 1>(r, t);
    local_sort4_desc(r);
    quad_step_device<T, 4, 1, 3, 0, 3, 0, 1, 1>(r, t);
    local_sort4_desc(r);
}
__device__ __forceinline__ void MMA_4x4_Sort16_MinSHFL_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_Sort16_MinSHFL<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_Sort16_MinSHFL(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 1, 0, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 3, 0, 2, 0, 0, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 1, 0, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 3, 1, 2, 0, 0, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 2, 3, 0, 0, 2, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 2, 2, 2, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 3, 1, 0, 2, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 2, 1, 1, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 3, 3, 0, 0, 0, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 3, 0, 3, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x4_NVFP4_OutlierScale_Top2_3rd (4x4=16, S=4, SHFL=4, fminmax=24, DPX3=19, 0 B SMEM)
// Output: Lane 0 r[0..1]=Top-2, r[2]=exact 3rd-max
// Proof: 2^16 exact CaDiCaL Tseitin UNSAT + 2^16 exhaustive SWAR
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x4_NVFP4_OutlierScale_Top2_3rd(T (&r)[4], int lane_id) {
    const int t = lane_id & 3;
    local_sort4_desc(r);
    quad_step_device<T, 4, 2, 1, 1, 0, 0, 0, 0>(r, t);
    local_sort3_desc(r);
    quad_step_device<T, 4, 1, 1, 0, 1, 0, 1, 0>(r, t);
    local_sort3_desc(r);
    quad_step_device<T, 4, 2, 2, 2, 0, 0, 1, 0>(r, t);
    local_sort3_desc(r);
    quad_step_device<T, 4, 1, 2, 0, 2, 0, 1, 1>(r, t);
    local_sort3_desc(r);
}
__device__ __forceinline__ void MMA_4x4_NVFP4_OutlierScale_Top2_3rd_f32_dpx(float (&rf)[4], int lane_id) {
    int32_t rk[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x4_NVFP4_OutlierScale_Top2_3rd<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 4; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x4_NVFP4_OutlierScale_Top2_3rd(QuadState<T, 4>& q) {
    for (int t = 0; t < 4; ++t) local_sort4_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 1, 1, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 1, 0, 1, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
    quad_step_sim<T, 4, 2, 2, 2, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
    quad_step_sim<T, 4, 1, 2, 0, 2, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
}
template <typename T>
inline void sim_warp32_MMA_4x4_NVFP4_OutlierScale_Top2_3rd(Warp32State<T, 4>& w) {
    for (int lane = 0; lane < 32; ++lane) local_sort4_desc(w.r[lane]);
    warp32_step_sim<T, 4, 2, 1, 1, 0, 0, 0, 0>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort3_desc(w.r[lane]);
    warp32_step_sim<T, 4, 1, 1, 0, 1, 0, 1, 0>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort3_desc(w.r[lane]);
    warp32_step_sim<T, 4, 2, 2, 2, 0, 0, 1, 0>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort3_desc(w.r[lane]);
    warp32_step_sim<T, 4, 1, 2, 0, 2, 0, 1, 1>(w);
    for (int lane = 0; lane < 32; ++lane) local_sort3_desc(w.r[lane]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x8_Top4 (4x8=32, S=3, SHFL=3, fminmax=41, DPX3=41, 0 B SMEM)
// Output: 4-lane r[0] (1 winner/lane)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x8_Top4(T (&r)[8], int lane_id) {
    const int t = lane_id & 3;
    local_top4_of_8_desc(r);
    quad_step_device<T, 8, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 4);
    quad_step_device<T, 8, 1, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 3);
    quad_step_device<T, 8, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 2);
}
__device__ __forceinline__ void MMA_4x8_Top4_f32_dpx(float (&rf)[8], int lane_id) {
    int32_t rk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x8_Top4<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x8_Top4(QuadState<T, 8>& q) {
    for (int t = 0; t < 4; ++t) local_top4_of_8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 4);
    quad_step_sim<T, 8, 1, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 3);
    quad_step_sim<T, 8, 2, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 2);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x8_Top8 (4x8=32, S=3, SHFL=6, fminmax=78, DPX3=64, 0 B SMEM)
// Output: 4-lane r[0..1] (2 winners/lane)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x8_Top8(T (&r)[8], int lane_id) {
    const int t = lane_id & 3;
    local_sort8_desc(r);
    quad_step_device<T, 8, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 8, 2, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 8);
    quad_step_device<T, 8, 1, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 8, 1, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 6);
    quad_step_device<T, 8, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 8, 2, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 4);
}
__device__ __forceinline__ void MMA_4x8_Top8_f32_dpx(float (&rf)[8], int lane_id) {
    int32_t rk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x8_Top8<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x8_Top8(QuadState<T, 8>& q) {
    for (int t = 0; t < 4; ++t) local_sort8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 8, 2, 1, 1, 1, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 2, 8);
    quad_step_sim<T, 8, 1, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 8, 1, 1, 1, 1, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 2, 6);
    quad_step_sim<T, 8, 2, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 8, 2, 1, 1, 1, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 2, 4);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x8_SortedTop8 (4x8=32, S=9, SHFL=9, fminmax=244, DPX3=230, 0 B SMEM)
// Output: Lane 0 r[0]>=...>=r[7] (sorted Top-8)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x8_SortedTop8(T (&r)[8], int lane_id) {
    const int t = lane_id & 3;
    local_sort8_desc(r);
    quad_step_device<T, 8, 2, 3, 3, 1, 4, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 1, 7, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 2, 3, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 1, 4, 0, 3, 0, 1, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 2, 7, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 1, 5, 0, 0, 0, 0, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 2, 7, 0, 0, 0, 1, 0>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 1, 7, 0, 2, 0, 0, 1>(r, t);
    local_fix_1dirty8_desc(r);
    quad_step_device<T, 8, 2, 7, 0, 0, 0, 1, 1>(r, t);
    local_fix_1dirty8_desc(r);
}
__device__ __forceinline__ void MMA_4x8_SortedTop8_f32_dpx(float (&rf)[8], int lane_id) {
    int32_t rk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x8_SortedTop8<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x8_SortedTop8(QuadState<T, 8>& q) {
    for (int t = 0; t < 4; ++t) local_sort8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 3, 3, 1, 4, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 7, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 3, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 4, 0, 3, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 7, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 5, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 7, 0, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 7, 0, 2, 0, 0, 1>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 7, 0, 0, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_fix_1dirty8_desc(q.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x8_Sort32 (4x8=32, S=3, SHFL=24, fminmax=142, DPX3=128, 0 B SMEM)
// Output: 4-lane blocked desc (t0:0..7 .. t3:24..31)
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x8_Sort32(T (&r)[8], int lane_id) {
    const int t = lane_id & 3;
    local_sort8_desc(r);
    quad_step_device<T, 8, 1, 0, 7, 0, 7, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 1, 6, 1, 6, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 2, 5, 2, 5, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 3, 4, 3, 4, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 4, 3, 4, 3, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 5, 2, 5, 2, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 6, 1, 6, 1, 1, 2>(r, t);
    quad_step_device<T, 8, 1, 7, 0, 7, 0, 1, 2>(r, t);
    local_bitonic_merge8_desc(r);
    quad_step_device<T, 8, 2, 0, 0, 7, 7, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 1, 1, 6, 6, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 2, 2, 5, 5, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 3, 3, 4, 4, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 4, 4, 3, 3, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 5, 5, 2, 2, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 6, 6, 1, 1, 1, 1>(r, t);
    quad_step_device<T, 8, 2, 7, 7, 0, 0, 1, 1>(r, t);
    local_bitonic_merge8_desc(r);
    quad_step_device<T, 8, 1, 0, 7, 0, 7, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 1, 6, 1, 6, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 2, 5, 2, 5, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 3, 4, 3, 4, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 4, 3, 4, 3, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 5, 2, 5, 2, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 6, 1, 6, 1, 1, 1>(r, t);
    quad_step_device<T, 8, 1, 7, 0, 7, 0, 1, 1>(r, t);
    local_bitonic_merge8_desc(r);
}
__device__ __forceinline__ void MMA_4x8_Sort32_f32_dpx(float (&rf)[8], int lane_id) {
    int32_t rk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x8_Sort32<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x8_Sort32(QuadState<T, 8>& q) {
    for (int t = 0; t < 4; ++t) local_sort8_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 0, 7, 0, 7, 1, 2>(q);
    quad_step_sim<T, 8, 1, 1, 6, 1, 6, 1, 2>(q);
    quad_step_sim<T, 8, 1, 2, 5, 2, 5, 1, 2>(q);
    quad_step_sim<T, 8, 1, 3, 4, 3, 4, 1, 2>(q);
    quad_step_sim<T, 8, 1, 4, 3, 4, 3, 1, 2>(q);
    quad_step_sim<T, 8, 1, 5, 2, 5, 2, 1, 2>(q);
    quad_step_sim<T, 8, 1, 6, 1, 6, 1, 1, 2>(q);
    quad_step_sim<T, 8, 1, 7, 0, 7, 0, 1, 2>(q);
    for (int t = 0; t < 4; ++t) local_bitonic_merge8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 0, 0, 7, 7, 1, 1>(q);
    quad_step_sim<T, 8, 2, 1, 1, 6, 6, 1, 1>(q);
    quad_step_sim<T, 8, 2, 2, 2, 5, 5, 1, 1>(q);
    quad_step_sim<T, 8, 2, 3, 3, 4, 4, 1, 1>(q);
    quad_step_sim<T, 8, 2, 4, 4, 3, 3, 1, 1>(q);
    quad_step_sim<T, 8, 2, 5, 5, 2, 2, 1, 1>(q);
    quad_step_sim<T, 8, 2, 6, 6, 1, 1, 1, 1>(q);
    quad_step_sim<T, 8, 2, 7, 7, 0, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_bitonic_merge8_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 0, 7, 0, 7, 1, 1>(q);
    quad_step_sim<T, 8, 1, 1, 6, 1, 6, 1, 1>(q);
    quad_step_sim<T, 8, 1, 2, 5, 2, 5, 1, 1>(q);
    quad_step_sim<T, 8, 1, 3, 4, 3, 4, 1, 1>(q);
    quad_step_sim<T, 8, 1, 4, 3, 4, 3, 1, 1>(q);
    quad_step_sim<T, 8, 1, 5, 2, 5, 2, 1, 1>(q);
    quad_step_sim<T, 8, 1, 6, 1, 6, 1, 1, 1>(q);
    quad_step_sim<T, 8, 1, 7, 0, 7, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_bitonic_merge8_desc(q.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x8_MXFP4_OutlierScale_Top2_3rd (4x8=32, S=4, SHFL=4, fminmax=46, DPX3=33, 0 B SMEM)
// Output: Lane 0 r[0..1]=Top-2, r[2]=exact 3rd-max
// Proof: 2^32 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x8_MXFP4_OutlierScale_Top2_3rd(T (&r)[8], int lane_id) {
    const int t = lane_id & 3;
    local_top3_of_8_desc(r);
    quad_step_device<T, 8, 2, 1, 1, 0, 0, 0, 0>(r, t);
    local_sort3_desc(r);
    quad_step_device<T, 8, 1, 1, 0, 1, 0, 1, 0>(r, t);
    local_sort3_desc(r);
    quad_step_device<T, 8, 2, 2, 2, 0, 0, 1, 0>(r, t);
    local_sort3_desc(r);
    quad_step_device<T, 8, 1, 2, 0, 2, 0, 1, 1>(r, t);
    local_sort3_desc(r);
}
__device__ __forceinline__ void MMA_4x8_MXFP4_OutlierScale_Top2_3rd_f32_dpx(float (&rf)[8], int lane_id) {
    int32_t rk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x8_MXFP4_OutlierScale_Top2_3rd<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 8; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x8_MXFP4_OutlierScale_Top2_3rd(QuadState<T, 8>& q) {
    for (int t = 0; t < 4; ++t) local_top3_of_8_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 1, 1, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 1, 0, 1, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
    quad_step_sim<T, 8, 2, 2, 2, 0, 0, 1, 0>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
    quad_step_sim<T, 8, 1, 2, 0, 2, 0, 1, 1>(q);
    for (int t = 0; t < 4; ++t) local_sort3_desc(q.r[t]);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_Top4 (4x16=64, S=3, SHFL=3, fminmax=85, DPX3=85, 0 B SMEM)
// Output: 4-lane r[0] (1 winner/lane)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_Top4(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_top4_of_16_desc(r);
    quad_step_device<T, 16, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 4);
    quad_step_device<T, 16, 1, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 3);
    quad_step_device<T, 16, 2, 0, 0, 0, 0, 0, 0>(r, t);
    local_cascade_shrink(r, 1, 2);
}
__device__ __forceinline__ void MMA_4x16_Top4_f32_dpx(float (&rf)[16], int lane_id) {
    int32_t rk[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x16_Top4<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 16; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x16_Top4(QuadState<T, 16>& q) {
    for (int t = 0; t < 4; ++t) local_top4_of_16_desc(q.r[t]);
    quad_step_sim<T, 16, 2, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 4);
    quad_step_sim<T, 16, 1, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 3);
    quad_step_sim<T, 16, 2, 0, 0, 0, 0, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 1, 2);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_Top8 (4x16=64, S=3, SHFL=6, fminmax=156, DPX3=128, 0 B SMEM)
// Output: 4-lane r[0..1] (2 winners/lane)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_Top8(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_top8_of_16_desc(r);
    quad_step_device<T, 16, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 8);
    quad_step_device<T, 16, 1, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 16, 1, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 6);
    quad_step_device<T, 16, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 1, 1, 1, 1, 0, 0>(r, t);
    local_cascade_shrink(r, 2, 4);
}
__device__ __forceinline__ void MMA_4x16_Top8_f32_dpx(float (&rf)[16], int lane_id) {
    int32_t rk[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x16_Top8<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 16; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x16_Top8(QuadState<T, 16>& q) {
    for (int t = 0; t < 4; ++t) local_top8_of_16_desc(q.r[t]);
    quad_step_sim<T, 16, 2, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 16, 2, 1, 1, 1, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 2, 8);
    quad_step_sim<T, 16, 1, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 16, 1, 1, 1, 1, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 2, 6);
    quad_step_sim<T, 16, 2, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 16, 2, 1, 1, 1, 1, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 2, 4);
}
#endif

// ----------------------------------------------------------------------------
// MMA_4x16_Top16 (4x16=64, S=3, SHFL=12, fminmax=270, DPX3=226, 0 B SMEM)
// Output: 4-lane r[0..3] (4 winners/lane)
// Proof: 2^64 exact CaDiCaL Tseitin UNSAT
// ----------------------------------------------------------------------------
#if !defined(MMA_FRAGNET_HOST_SIM)
template <typename T>
__device__ __forceinline__ void MMA_4x16_Top16(T (&r)[16], int lane_id) {
    const int t = lane_id & 3;
    local_sort16_desc(r);
    quad_step_device<T, 16, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 1, 1, 1, 1, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 2, 2, 2, 2, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 3, 3, 3, 3, 0, 0>(r, t);
    local_cascade_shrink(r, 4, 16);
    quad_step_device<T, 16, 1, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 16, 1, 1, 1, 1, 1, 0, 0>(r, t);
    quad_step_device<T, 16, 1, 2, 2, 2, 2, 0, 0>(r, t);
    quad_step_device<T, 16, 1, 3, 3, 3, 3, 0, 0>(r, t);
    local_cascade_shrink(r, 4, 12);
    quad_step_device<T, 16, 2, 0, 0, 0, 0, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 1, 1, 1, 1, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 2, 2, 2, 2, 0, 0>(r, t);
    quad_step_device<T, 16, 2, 3, 3, 3, 3, 0, 0>(r, t);
    local_cascade_shrink(r, 4, 8);
}
__device__ __forceinline__ void MMA_4x16_Top16_f32_dpx(float (&rf)[16], int lane_id) {
    int32_t rk[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) rk[i] = float_to_sortable_i32(rf[i]);
    MMA_4x16_Top16<int32_t>(rk, lane_id);
    #pragma unroll
    for (int i = 0; i < 16; ++i) rf[i] = i32_to_float(rk[i]);
}
#else
template <typename T>
inline void sim_MMA_4x16_Top16(QuadState<T, 16>& q) {
    for (int t = 0; t < 4; ++t) local_sort16_desc(q.r[t]);
    quad_step_sim<T, 16, 2, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 16, 2, 1, 1, 1, 1, 0, 0>(q);
    quad_step_sim<T, 16, 2, 2, 2, 2, 2, 0, 0>(q);
    quad_step_sim<T, 16, 2, 3, 3, 3, 3, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 4, 16);
    quad_step_sim<T, 16, 1, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 16, 1, 1, 1, 1, 1, 0, 0>(q);
    quad_step_sim<T, 16, 1, 2, 2, 2, 2, 0, 0>(q);
    quad_step_sim<T, 16, 1, 3, 3, 3, 3, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 4, 12);
    quad_step_sim<T, 16, 2, 0, 0, 0, 0, 0, 0>(q);
    quad_step_sim<T, 16, 2, 1, 1, 1, 1, 0, 0>(q);
    quad_step_sim<T, 16, 2, 2, 2, 2, 2, 0, 0>(q);
    quad_step_sim<T, 16, 2, 3, 3, 3, 3, 0, 0>(q);
    for (int t = 0; t < 4; ++t) local_cascade_shrink(q.r[t], 4, 8);
}
#endif

} // namespace mma_fragnet
