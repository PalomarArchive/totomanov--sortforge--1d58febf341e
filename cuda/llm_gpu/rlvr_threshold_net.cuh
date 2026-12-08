// rlvr_threshold_net.cuh — Formally Verified Dual-Vendor 2026 GPU Header for:
//   ThresholdNet(N, K): Single-Wire Exact Order-Statistic Networks (RLVR GRPO/DAPO 80/20 Fork-Token
//   Entropy Masking & Sparse-Attention/DiT Top-20%/25% Token Pruning) + Simultaneous WinsorGRPO.
//
// Supported Targets:
//   1. AMD CDNA 4 (MI355X) Wave64 (#if defined(__HIP_PLATFORM_AMD__)):
//        Native 1-cycle IEEE-754 float32 __builtin_amdgcn_fmed3f + v_min3_f32/v_max3_f32 +
//        fminf/fmaxf + 64-lane __shfl_xor + 64-bit __ballot!
//   2. NVIDIA Hopper / Blackwell (sm_90 / sm_100) (#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900):
//        Native DPX vmin3.s32 / vmax3.s32 / lop3.b32 0x96 (__vimin3_s32 / __vimax3_s32 / __vimed3)
//        on zero-canonicalized order-preserving signed int32 bitcasts + __shfl_xor_sync + __ballot_sync!
//        Also includes 2-reg-per-lane 32-lane Warp Wave64-emulation (14 shfls instead of 20: all 6 mask=1 layers local!).
//   3. Host Verification Mode (#define RLVR_THRESHOLD_HOST_SIM):
//        Header-only CPU simulation for exhaustive 2^16 binary + 100,000+ IEEE-754 float32 verification
//        including exact lane-ID tie-breaking (guaranteeing popcount(keep_mask) == K even on all-equal ties!).
//
// Formal Verification:
//   Every circuit embedded below is auto-generated directly from its formally verified JSON record in
//   records/llm_gpu/rlvr_threshold/*.json (100% exhaustive 2^16 SWAR + exact 2^16/2^32/2^64 CaDiCaL Tseitin UNSAT).

#pragma once

#include <stdint.h>
#include <math.h>

#if defined(RLVR_THRESHOLD_HOST_SIM)
  #include <cstring>
  #include <algorithm>
  #include <bit>
  #define RLVR_HD inline
#elif defined(__HIP_PLATFORM_AMD__)
  #include <hip/hip_runtime.h>
  #define RLVR_HD __device__ __forceinline__
#else
  #include <cuda_runtime.h>
  #define RLVR_HD __device__ __forceinline__
#endif

namespace sortforge {
namespace rlvr {

// ============================================================================
// 1. Dual-Vendor Primitive Layer: AMD CDNA 4 (MI355X) Float32 vs NVIDIA SM90/SM100 DPX
// ============================================================================

#if defined(__HIP_PLATFORM_AMD__) && !defined(RLVR_THRESHOLD_HOST_SIM)
// On AMD CDNA 4 (MI355X / gfx950): native 1-cycle IEEE-754 float32 v_min3/v_med3/v_max3!
using KeyT = float;

RLVR_HD KeyT canonicalize_key(float f) {
    // Canonicalize -0.0f -> +0.0f so == and ordering are 100% consistent
    return (f == 0.0f) ? 0.0f : f;
}
RLVR_HD float key_to_float(KeyT k) { return k; }

RLVR_HD KeyT dpx_min2(KeyT a, KeyT b) { return fminf(a, b); }
RLVR_HD KeyT dpx_max2(KeyT a, KeyT b) { return fmaxf(a, b); }
RLVR_HD void dpx_sort2_desc(KeyT& a, KeyT& b) {
    KeyT hi = fmaxf(a, b);
    KeyT lo = fminf(a, b);
    a = hi; b = lo;
}
RLVR_HD KeyT dpx_min3(KeyT a, KeyT b, KeyT c) {
    KeyT r;
    asm("v_min3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
RLVR_HD KeyT dpx_max3(KeyT a, KeyT b, KeyT c) {
    KeyT r;
    asm("v_max3_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}
RLVR_HD KeyT dpx_med3(KeyT a, KeyT b, KeyT c) {
    return __builtin_amdgcn_fmed3f(a, b, c);
}
RLVR_HD void dpx_sort3_desc(KeyT& a, KeyT& b, KeyT& c) {
    KeyT hi = dpx_max3(a, b, c);
    KeyT md = dpx_med3(a, b, c);
    KeyT lo = dpx_min3(a, b, c);
    a = hi; b = md; c = lo;
}
RLVR_HD void dpx_minmax3_desc(KeyT& out_hi, KeyT& out_lo, KeyT a, KeyT b, KeyT c) {
    KeyT hi = dpx_max3(a, b, c);
    KeyT lo = dpx_min3(a, b, c);
    out_hi = hi; out_lo = lo;
}
RLVR_HD void dpx_maxmed3_desc(KeyT& out_hi, KeyT& out_md, KeyT a, KeyT b, KeyT c) {
    KeyT hi = dpx_max3(a, b, c);
    KeyT md = dpx_med3(a, b, c);
    out_hi = hi; out_md = md;
}
RLVR_HD void dpx_medmin3_desc(KeyT& out_md, KeyT& out_lo, KeyT a, KeyT b, KeyT c) {
    KeyT md = dpx_med3(a, b, c);
    KeyT lo = dpx_min3(a, b, c);
    out_md = md; out_lo = lo;
}

#else
// NVIDIA Hopper / Blackwell (sm_90 / sm_100) DPX-3 & Host Simulation Mode:
// Order-preserving signed int32 bitcast with -0.0f canonicalized to +0.0f.
using KeyT = int32_t;

RLVR_HD KeyT canonicalize_key(float f) {
#if defined(RLVR_THRESHOLD_HOST_SIM)
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
#else
    uint32_t u = __float_as_uint(f);
#endif
    if (u == 0x80000000u) u = 0u; // canonicalize -0.0f -> +0.0f
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

RLVR_HD float key_to_float(KeyT k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    uint32_t bits = u ^ mask;
#if defined(RLVR_THRESHOLD_HOST_SIM)
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#else
    return __uint_as_float(bits);
#endif
}

RLVR_HD KeyT dpx_min2(KeyT a, KeyT b) { return (a < b) ? a : b; }
RLVR_HD KeyT dpx_max2(KeyT a, KeyT b) { return (a > b) ? a : b; }

RLVR_HD void dpx_sort2_desc(KeyT& a, KeyT& b) {
    KeyT hi = dpx_max2(a, b);
    KeyT lo = dpx_min2(a, b);
    a = hi; b = lo;
}

RLVR_HD KeyT dpx_min3(KeyT a, KeyT b, KeyT c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(RLVR_THRESHOLD_HOST_SIM)
    return __vimin3_s32(a, b, c);
#else
    return dpx_min2(dpx_min2(a, b), c);
#endif
}

RLVR_HD KeyT dpx_max3(KeyT a, KeyT b, KeyT c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(RLVR_THRESHOLD_HOST_SIM)
    return __vimax3_s32(a, b, c);
#else
    return dpx_max2(dpx_max2(a, b), c);
#endif
}

// Blackwell SM90/SM100 DPX median-of-3 via __vimin3_s32 + __vimax3_s32 + 2x lop3.b32 0x96 (a^b^c^lo^hi)
RLVR_HD KeyT dpx_med3(KeyT a, KeyT b, KeyT c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(RLVR_THRESHOLD_HOST_SIM)
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t tmp, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
    return mid;
#else
    KeyT lo = dpx_min3(a, b, c);
    KeyT hi = dpx_max3(a, b, c);
    return static_cast<KeyT>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^
                             static_cast<uint32_t>(c) ^ static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
#endif
}

RLVR_HD void dpx_sort3_desc(KeyT& a, KeyT& b, KeyT& c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(RLVR_THRESHOLD_HOST_SIM)
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t tmp, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
    a = hi; b = mid; c = lo;
#else
    KeyT lo = dpx_min3(a, b, c);
    KeyT hi = dpx_max3(a, b, c);
    KeyT mid = static_cast<KeyT>(static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^
                                 static_cast<uint32_t>(c) ^ static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
    a = hi; b = mid; c = lo;
#endif
}

RLVR_HD void dpx_minmax3_desc(KeyT& out_hi, KeyT& out_lo, KeyT a, KeyT b, KeyT c) {
    KeyT hi = dpx_max3(a, b, c);
    KeyT lo = dpx_min3(a, b, c);
    out_hi = hi; out_lo = lo;
}

RLVR_HD void dpx_maxmed3_desc(KeyT& out_hi, KeyT& out_md, KeyT a, KeyT b, KeyT c) {
    KeyT hi = a, md = b, lo = c;
    dpx_sort3_desc(hi, md, lo);
    out_hi = hi; out_md = md;
}

RLVR_HD void dpx_medmin3_desc(KeyT& out_md, KeyT& out_lo, KeyT a, KeyT b, KeyT c) {
    KeyT hi = a, md = b, lo = c;
    dpx_sort3_desc(hi, md, lo);
    out_md = md; out_lo = lo;
}
#endif

// ============================================================================
// 2. Single-Wire Cone-Pruned DPX-3 / AMD v_med3_f32 Order-Statistic Networks
// ============================================================================

// Select_3_of_16 (18.75%): D=5, 46 Blackwell DPX insns / 31 AMD CDNA 4 insns!
// Verified: 2^16 SWAR + 2^16 CaDiCaL Tseitin UNSAT; D=3 PROVED UNSAT (all 4 WLOG L0 profiles).
RLVR_HD float rlvr_select_3_of_16_dpx3(const float in[16]) {
    KeyT k[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[3], k[1], k[2]);
    dpx_sort3_desc(k[0], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    // Layer 1
    dpx_sort3_desc(k[3], k[0], k[6]);
    k[1] = dpx_max3(k[1], k[4], k[7]);
    k[2] = dpx_max3(k[2], k[5], k[8]);
    dpx_sort3_desc(k[9], k[12], k[15]);
    k[10] = dpx_max2(k[10], k[13]);
    k[11] = dpx_max2(k[11], k[14]);
    // Layer 2
    dpx_maxmed3_desc(k[3], k[0], k[3], k[0], k[10]);
    // Layer 3
    k[11] = dpx_max3(k[11], k[1], k[15]);
    k[0] = dpx_med3(k[12], k[0], k[3]);
    k[9] = dpx_max3(k[9], k[2], k[6]);
    // Layer 4
    k[0] = dpx_med3(k[11], k[0], k[9]);
    return key_to_float(k[0]);
}

// Select_4_of_16 (25.0%): D=5, 64 Blackwell DPX insns / 41 AMD CDNA 4 insns!
// Verified: 2^16 SWAR + 2^16 CaDiCaL Tseitin UNSAT; D=3 PROVED UNSAT (all 4 WLOG L0 profiles).
RLVR_HD float rlvr_select_4_of_16_dpx3(const float in[16]) {
    KeyT k[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[14], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[0]);
    // Layer 1
    dpx_sort3_desc(k[14], k[3], k[6]);
    dpx_sort3_desc(k[1], k[4], k[7]);
    dpx_maxmed3_desc(k[2], k[5], k[2], k[5], k[8]);
    dpx_sort3_desc(k[9], k[12], k[15]);
    dpx_sort2_desc(k[10], k[13]);
    dpx_sort2_desc(k[11], k[0]);
    // Layer 2
    k[2] = dpx_max2(k[2], k[13]);
    k[0] = dpx_min2(k[5], k[0]);
    k[1] = dpx_max3(k[1], k[11], k[15]);
    dpx_maxmed3_desc(k[4], k[6], k[4], k[6], k[9]);
    dpx_maxmed3_desc(k[7], k[10], k[7], k[10], k[12]);
    // Layer 3
    k[1] = dpx_med3(k[10], k[1], k[14]);
    k[0] = dpx_max3(k[0], k[6], k[7]);
    k[3] = dpx_med3(k[4], k[3], k[2]);
    // Layer 4
    k[0] = dpx_med3(k[1], k[0], k[3]);
    return key_to_float(k[0]);
}

// Select_6_of_32 (18.75%): D=10, 164 Blackwell DPX insns / 131 AMD CDNA 4 insns!
// Verified: Exact 2^32 CaDiCaL Tseitin UNSAT.
RLVR_HD float rlvr_select_6_of_32_dpx3(const float in[32]) {
    KeyT k[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[5], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[0]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[15], k[16], k[17]);
    dpx_sort3_desc(k[18], k[19], k[20]);
    dpx_sort3_desc(k[21], k[22], k[23]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort2_desc(k[27], k[28]);
    dpx_sort3_desc(k[29], k[30], k[31]);
    // Layer 1
    dpx_sort3_desc(k[5], k[3], k[6]);
    dpx_sort3_desc(k[1], k[4], k[7]);
    dpx_maxmed3_desc(k[2], k[0], k[2], k[0], k[8]);
    dpx_sort3_desc(k[9], k[12], k[15]);
    dpx_sort3_desc(k[10], k[13], k[16]);
    dpx_maxmed3_desc(k[11], k[14], k[11], k[14], k[17]);
    dpx_sort3_desc(k[18], k[21], k[24]);
    dpx_sort3_desc(k[19], k[22], k[25]);
    dpx_maxmed3_desc(k[20], k[23], k[20], k[23], k[26]);
    dpx_sort2_desc(k[27], k[29]);
    dpx_sort2_desc(k[28], k[31]);
    // Layer 2
    dpx_sort3_desc(k[2], k[4], k[6]);
    k[0] = dpx_max2(k[0], k[7]);
    dpx_sort3_desc(k[11], k[13], k[15]);
    k[14] = dpx_max2(k[14], k[16]);
    dpx_sort3_desc(k[20], k[22], k[24]);
    k[23] = dpx_max2(k[23], k[25]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    // Layer 3
    dpx_sort3_desc(k[1], k[2], k[3]);
    k[0] = dpx_max2(k[0], k[6]);
    dpx_sort3_desc(k[10], k[11], k[12]);
    k[14] = dpx_max2(k[14], k[15]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    k[23] = dpx_max2(k[23], k[24]);
    // Layer 4
    k[5] = dpx_max2(k[5], k[14]);
    k[1] = dpx_max2(k[1], k[13]);
    k[2] = dpx_max2(k[2], k[12]);
    k[3] = dpx_max2(k[3], k[11]);
    k[4] = dpx_max2(k[4], k[10]);
    k[0] = dpx_max2(k[0], k[9]);
    k[19] = dpx_max2(k[19], k[31]);
    k[20] = dpx_max2(k[20], k[30]);
    k[21] = dpx_max2(k[21], k[29]);
    k[22] = dpx_max2(k[22], k[28]);
    k[23] = dpx_max2(k[23], k[27]);
    // Layer 5
    dpx_sort2_desc(k[5], k[3]);
    dpx_sort2_desc(k[1], k[4]);
    dpx_sort2_desc(k[2], k[0]);
    dpx_sort2_desc(k[18], k[21]);
    dpx_sort2_desc(k[19], k[22]);
    dpx_sort2_desc(k[20], k[23]);
    // Layer 6
    dpx_sort3_desc(k[5], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[0]);
    dpx_sort3_desc(k[18], k[19], k[20]);
    dpx_sort3_desc(k[21], k[22], k[23]);
    // Layer 7
    k[5] = dpx_max2(k[5], k[23]);
    k[1] = dpx_max2(k[1], k[22]);
    k[2] = dpx_max2(k[2], k[21]);
    k[3] = dpx_max2(k[3], k[20]);
    k[4] = dpx_max2(k[4], k[19]);
    k[0] = dpx_max2(k[0], k[18]);
    // Layer 8
    k[2] = dpx_min3(k[5], k[1], k[2]);
    k[0] = dpx_min3(k[3], k[4], k[0]);
    // Layer 9
    k[0] = dpx_min2(k[2], k[0]);
    return key_to_float(k[0]);
}

// Select_7_of_32 (21.9%): D=10, 200 Blackwell DPX insns / 156 AMD CDNA 4 insns!
// Verified: Exact 2^32 CaDiCaL Tseitin UNSAT.
RLVR_HD float rlvr_select_7_of_32_dpx3(const float in[32]) {
    KeyT k[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[6], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort2_desc(k[0], k[7]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]);
    dpx_sort2_desc(k[14], k[15]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[27], k[28], k[29]);
    dpx_sort2_desc(k[30], k[31]);
    // Layer 1
    dpx_sort2_desc(k[6], k[3]);
    dpx_sort3_desc(k[1], k[4], k[0]);
    dpx_sort3_desc(k[2], k[5], k[7]);
    dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]);
    dpx_sort3_desc(k[10], k[13], k[15]);
    dpx_sort2_desc(k[16], k[19]);
    dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]);
    dpx_sort2_desc(k[24], k[27]);
    dpx_sort3_desc(k[25], k[28], k[30]);
    dpx_sort3_desc(k[26], k[29], k[31]);
    // Layer 2
    dpx_sort3_desc(k[2], k[3], k[4]);
    dpx_sort3_desc(k[10], k[11], k[12]);
    dpx_sort3_desc(k[18], k[19], k[20]);
    dpx_sort3_desc(k[26], k[27], k[28]);
    // Layer 3
    dpx_sort3_desc(k[6], k[1], k[2]);
    dpx_sort3_desc(k[4], k[5], k[0]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[20], k[21], k[22]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    // Layer 4
    dpx_sort2_desc(k[6], k[10]);
    dpx_sort2_desc(k[1], k[9]);
    dpx_sort2_desc(k[2], k[8]);
    k[4] = dpx_max2(k[4], k[15]);
    k[5] = dpx_max2(k[5], k[14]);
    k[0] = dpx_max2(k[0], k[13]);
    k[7] = dpx_max2(k[7], k[12]);
    dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]);
    dpx_sort2_desc(k[18], k[24]);
    k[20] = dpx_max2(k[20], k[31]);
    k[21] = dpx_max2(k[21], k[30]);
    k[22] = dpx_max2(k[22], k[29]);
    k[23] = dpx_max2(k[23], k[28]);
    // Layer 5
    dpx_sort3_desc(k[6], k[1], k[2]);
    dpx_maxmed3_desc(k[3], k[0], k[3], k[0], k[10]);
    dpx_maxmed3_desc(k[4], k[7], k[4], k[7], k[9]);
    dpx_maxmed3_desc(k[5], k[8], k[5], k[8], k[11]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_maxmed3_desc(k[19], k[22], k[19], k[22], k[26]);
    dpx_maxmed3_desc(k[20], k[23], k[20], k[23], k[25]);
    dpx_maxmed3_desc(k[21], k[24], k[21], k[24], k[27]);
    // Layer 6
    dpx_sort3_desc(k[3], k[4], k[5]);
    k[0] = dpx_max3(k[0], k[7], k[8]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    k[22] = dpx_max3(k[22], k[23], k[24]);
    // Layer 7
    k[6] = dpx_max2(k[6], k[22]);
    k[1] = dpx_max2(k[1], k[21]);
    k[2] = dpx_max2(k[2], k[20]);
    k[3] = dpx_max2(k[3], k[19]);
    k[4] = dpx_max2(k[4], k[18]);
    k[5] = dpx_max2(k[5], k[17]);
    k[0] = dpx_max2(k[0], k[16]);
    // Layer 8
    k[2] = dpx_min3(k[6], k[1], k[2]);
    k[5] = dpx_min3(k[3], k[4], k[5]);
    // Layer 9
    k[0] = dpx_min3(k[2], k[5], k[0]);
    return key_to_float(k[0]);
}

// Select_8_of_32 (25.0%): D=10, 208 Blackwell DPX insns / 160 AMD CDNA 4 insns!
// Verified: Exact 2^32 CaDiCaL Tseitin UNSAT.
RLVR_HD float rlvr_select_8_of_32_dpx3(const float in[32]) {
    KeyT k[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[7], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort2_desc(k[6], k[0]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]);
    dpx_sort2_desc(k[14], k[15]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[27], k[28], k[29]);
    dpx_sort2_desc(k[30], k[31]);
    // Layer 1
    dpx_sort2_desc(k[7], k[3]);
    dpx_sort3_desc(k[1], k[4], k[6]);
    dpx_sort3_desc(k[2], k[5], k[0]);
    dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]);
    dpx_sort3_desc(k[10], k[13], k[15]);
    dpx_sort2_desc(k[16], k[19]);
    dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]);
    dpx_sort2_desc(k[24], k[27]);
    dpx_sort3_desc(k[25], k[28], k[30]);
    dpx_sort3_desc(k[26], k[29], k[31]);
    // Layer 2
    dpx_sort3_desc(k[2], k[3], k[4]);
    dpx_sort3_desc(k[10], k[11], k[12]);
    dpx_sort3_desc(k[18], k[19], k[20]);
    dpx_sort3_desc(k[26], k[27], k[28]);
    // Layer 3
    dpx_sort3_desc(k[7], k[1], k[2]);
    dpx_sort3_desc(k[4], k[5], k[6]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[20], k[21], k[22]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    // Layer 4
    dpx_sort2_desc(k[7], k[10]);
    dpx_sort2_desc(k[1], k[9]);
    dpx_sort2_desc(k[2], k[8]);
    k[4] = dpx_max2(k[4], k[15]);
    k[5] = dpx_max2(k[5], k[14]);
    k[6] = dpx_max2(k[6], k[13]);
    k[0] = dpx_max2(k[0], k[12]);
    dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]);
    dpx_sort2_desc(k[18], k[24]);
    k[20] = dpx_max2(k[20], k[31]);
    k[21] = dpx_max2(k[21], k[30]);
    k[22] = dpx_max2(k[22], k[29]);
    k[23] = dpx_max2(k[23], k[28]);
    // Layer 5
    dpx_sort3_desc(k[7], k[1], k[2]);
    dpx_maxmed3_desc(k[3], k[6], k[3], k[6], k[10]);
    dpx_maxmed3_desc(k[4], k[0], k[4], k[0], k[9]);
    dpx_maxmed3_desc(k[5], k[8], k[5], k[8], k[11]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_maxmed3_desc(k[19], k[22], k[19], k[22], k[26]);
    dpx_maxmed3_desc(k[20], k[23], k[20], k[23], k[25]);
    dpx_maxmed3_desc(k[21], k[24], k[21], k[24], k[27]);
    // Layer 6
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_maxmed3_desc(k[6], k[0], k[6], k[0], k[8]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_maxmed3_desc(k[22], k[23], k[22], k[23], k[24]);
    // Layer 7
    k[7] = dpx_max2(k[7], k[23]);
    k[1] = dpx_max2(k[1], k[22]);
    k[2] = dpx_max2(k[2], k[21]);
    k[3] = dpx_max2(k[3], k[20]);
    k[4] = dpx_max2(k[4], k[19]);
    k[5] = dpx_max2(k[5], k[18]);
    k[6] = dpx_max2(k[6], k[17]);
    k[0] = dpx_max2(k[0], k[16]);
    // Layer 8
    k[2] = dpx_min3(k[7], k[1], k[2]);
    k[5] = dpx_min3(k[3], k[4], k[5]);
    k[0] = dpx_min2(k[6], k[0]);
    // Layer 9
    k[0] = dpx_min3(k[2], k[5], k[0]);
    return key_to_float(k[0]);
}

// Select_13_of_64 (20.3%): D=15, 614 Blackwell DPX insns / 494 AMD CDNA 4 insns!
// Verified: Exact 2^64 CaDiCaL Tseitin UNSAT.
RLVR_HD float rlvr_select_13_of_64_dpx3(const float in[64]) {
    KeyT k[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[12], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort2_desc(k[6], k[7]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[0], k[13]);
    dpx_sort2_desc(k[14], k[15]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[27], k[28], k[29]);
    dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[35], k[36], k[37]);
    dpx_sort2_desc(k[38], k[39]);
    dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]);
    dpx_sort2_desc(k[46], k[47]);
    dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]);
    dpx_sort3_desc(k[56], k[57], k[58]);
    dpx_sort3_desc(k[59], k[60], k[61]);
    dpx_sort2_desc(k[62], k[63]);
    // Layer 1
    dpx_sort2_desc(k[12], k[3]);
    dpx_sort3_desc(k[1], k[4], k[6]);
    dpx_sort3_desc(k[2], k[5], k[7]);
    dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[0], k[14]);
    dpx_sort3_desc(k[10], k[13], k[15]);
    dpx_sort2_desc(k[16], k[19]);
    dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]);
    dpx_sort2_desc(k[24], k[27]);
    dpx_sort3_desc(k[25], k[28], k[30]);
    dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]);
    dpx_sort3_desc(k[33], k[36], k[38]);
    dpx_sort3_desc(k[34], k[37], k[39]);
    dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]);
    dpx_sort3_desc(k[42], k[45], k[47]);
    dpx_sort2_desc(k[48], k[51]);
    dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]);
    dpx_sort2_desc(k[56], k[59]);
    dpx_sort3_desc(k[57], k[60], k[62]);
    dpx_sort3_desc(k[58], k[61], k[63]);
    // Layer 2
    dpx_sort3_desc(k[2], k[3], k[4]);
    dpx_sort3_desc(k[10], k[11], k[0]);
    dpx_sort3_desc(k[18], k[19], k[20]);
    dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]);
    dpx_sort3_desc(k[42], k[43], k[44]);
    dpx_sort3_desc(k[50], k[51], k[52]);
    dpx_sort3_desc(k[58], k[59], k[60]);
    // Layer 3
    dpx_sort3_desc(k[12], k[1], k[2]);
    dpx_sort3_desc(k[4], k[5], k[6]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[0], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[20], k[21], k[22]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[36], k[37], k[38]);
    dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[52], k[53], k[54]);
    dpx_sort3_desc(k[56], k[57], k[58]);
    dpx_sort3_desc(k[60], k[61], k[62]);
    // Layer 4
    dpx_sort2_desc(k[12], k[10]);
    dpx_sort2_desc(k[1], k[9]);
    dpx_sort2_desc(k[2], k[8]);
    dpx_sort2_desc(k[4], k[15]);
    dpx_sort2_desc(k[5], k[14]);
    dpx_sort2_desc(k[6], k[13]);
    dpx_sort2_desc(k[7], k[0]);
    dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]);
    dpx_sort2_desc(k[18], k[24]);
    dpx_sort2_desc(k[20], k[31]);
    dpx_sort2_desc(k[21], k[30]);
    dpx_sort2_desc(k[22], k[29]);
    dpx_sort2_desc(k[23], k[28]);
    dpx_sort2_desc(k[32], k[42]);
    dpx_sort2_desc(k[33], k[41]);
    dpx_sort2_desc(k[34], k[40]);
    dpx_sort2_desc(k[36], k[47]);
    dpx_sort2_desc(k[37], k[46]);
    dpx_sort2_desc(k[38], k[45]);
    dpx_sort2_desc(k[39], k[44]);
    dpx_sort2_desc(k[48], k[58]);
    dpx_sort2_desc(k[49], k[57]);
    dpx_sort2_desc(k[50], k[56]);
    dpx_sort2_desc(k[52], k[63]);
    dpx_sort2_desc(k[53], k[62]);
    dpx_sort2_desc(k[54], k[61]);
    dpx_sort2_desc(k[55], k[60]);
    // Layer 5
    dpx_sort3_desc(k[12], k[1], k[2]);
    dpx_sort3_desc(k[3], k[6], k[10]);
    dpx_sort3_desc(k[4], k[7], k[9]);
    dpx_sort3_desc(k[5], k[8], k[11]);
    dpx_sort2_desc(k[0], k[15]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[19], k[22], k[26]);
    dpx_sort3_desc(k[20], k[23], k[25]);
    dpx_sort3_desc(k[21], k[24], k[27]);
    dpx_sort2_desc(k[28], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[35], k[38], k[42]);
    dpx_sort3_desc(k[36], k[39], k[41]);
    dpx_sort3_desc(k[37], k[40], k[43]);
    dpx_sort2_desc(k[44], k[47]);
    dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[51], k[54], k[58]);
    dpx_sort3_desc(k[52], k[55], k[57]);
    dpx_sort3_desc(k[53], k[56], k[59]);
    dpx_sort2_desc(k[60], k[63]);
    // Layer 6
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[0], k[13], k[14]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort3_desc(k[22], k[23], k[24]);
    dpx_sort3_desc(k[25], k[26], k[27]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[35], k[36], k[37]);
    dpx_sort3_desc(k[38], k[39], k[40]);
    dpx_sort3_desc(k[41], k[42], k[43]);
    dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort3_desc(k[54], k[55], k[56]);
    dpx_sort3_desc(k[57], k[58], k[59]);
    dpx_sort3_desc(k[60], k[61], k[62]);
    // Layer 7
    k[15] = dpx_max2(k[15], k[30]);
    k[0] = dpx_max2(k[0], k[24]);
    dpx_sort2_desc(k[6], k[21]);
    dpx_sort2_desc(k[12], k[18]);
    dpx_sort2_desc(k[7], k[17]);
    k[13] = dpx_max2(k[13], k[29]);
    dpx_maxmed3_desc(k[1], k[10], k[1], k[10], k[23]);
    dpx_sort2_desc(k[2], k[16]);
    dpx_sort2_desc(k[8], k[19]);
    k[11] = dpx_max2(k[11], k[25]);
    k[14] = dpx_max2(k[14], k[31]);
    k[47] = dpx_max2(k[47], k[62]);
    k[44] = dpx_max2(k[44], k[56]);
    dpx_sort2_desc(k[38], k[53]);
    dpx_sort2_desc(k[32], k[50]);
    dpx_sort2_desc(k[39], k[49]);
    k[45] = dpx_max2(k[45], k[61]);
    dpx_maxmed3_desc(k[33], k[42], k[33], k[42], k[55]);
    dpx_sort2_desc(k[34], k[48]);
    dpx_sort2_desc(k[40], k[51]);
    k[43] = dpx_max2(k[43], k[57]);
    k[46] = dpx_max2(k[46], k[63]);
    // Layer 8
    k[15] = dpx_max2(k[15], k[21]);
    dpx_sort2_desc(k[3], k[0]);
    dpx_maxmed3_desc(k[9], k[18], k[9], k[18], k[27]);
    dpx_sort2_desc(k[1], k[7]);
    k[17] = dpx_max2(k[17], k[26]);
    dpx_maxmed3_desc(k[4], k[13], k[4], k[13], k[20]);
    dpx_sort2_desc(k[11], k[16]);
    k[19] = dpx_max2(k[19], k[28]);
    dpx_maxmed3_desc(k[5], k[14], k[5], k[14], k[22]);
    k[47] = dpx_max2(k[47], k[53]);
    dpx_sort2_desc(k[35], k[44]);
    dpx_maxmed3_desc(k[41], k[50], k[41], k[50], k[59]);
    dpx_sort2_desc(k[33], k[39]);
    k[49] = dpx_max2(k[49], k[58]);
    dpx_maxmed3_desc(k[36], k[45], k[36], k[45], k[52]);
    dpx_sort2_desc(k[43], k[48]);
    k[51] = dpx_max2(k[51], k[60]);
    dpx_maxmed3_desc(k[37], k[46], k[37], k[46], k[54]);
    // Layer 9
    k[0] = dpx_max3(k[0], k[15], k[18]);
    dpx_sort3_desc(k[3], k[6], k[9]);
    dpx_sort2_desc(k[4], k[7]);
    dpx_maxmed3_desc(k[10], k[13], k[10], k[13], k[17]);
    dpx_sort3_desc(k[5], k[8], k[11]);
    k[14] = dpx_max3(k[14], k[16], k[19]);
    k[44] = dpx_max3(k[44], k[47], k[50]);
    dpx_sort3_desc(k[35], k[38], k[41]);
    dpx_sort2_desc(k[36], k[39]);
    dpx_maxmed3_desc(k[42], k[45], k[42], k[45], k[49]);
    dpx_sort3_desc(k[37], k[40], k[43]);
    k[46] = dpx_max3(k[46], k[48], k[51]);
    // Layer 10
    dpx_sort3_desc(k[12], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    k[0] = dpx_max3(k[0], k[13], k[14]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[35], k[36], k[37]);
    dpx_sort3_desc(k[38], k[39], k[40]);
    dpx_sort3_desc(k[41], k[42], k[43]);
    k[44] = dpx_max3(k[44], k[45], k[46]);
    // Layer 11
    k[12] = dpx_max2(k[12], k[44]);
    k[1] = dpx_max2(k[1], k[43]);
    k[2] = dpx_max2(k[2], k[42]);
    k[3] = dpx_max2(k[3], k[41]);
    k[4] = dpx_max2(k[4], k[40]);
    k[5] = dpx_max2(k[5], k[39]);
    k[6] = dpx_max2(k[6], k[38]);
    k[7] = dpx_max2(k[7], k[37]);
    k[8] = dpx_max2(k[8], k[36]);
    k[9] = dpx_max2(k[9], k[35]);
    k[10] = dpx_max2(k[10], k[34]);
    k[11] = dpx_max2(k[11], k[33]);
    k[0] = dpx_max2(k[0], k[32]);
    // Layer 12
    k[2] = dpx_min3(k[12], k[1], k[2]);
    k[5] = dpx_min3(k[3], k[4], k[5]);
    k[8] = dpx_min3(k[6], k[7], k[8]);
    k[11] = dpx_min3(k[9], k[10], k[11]);
    // Layer 13
    k[8] = dpx_min3(k[2], k[5], k[8]);
    k[0] = dpx_min2(k[11], k[0]);
    // Layer 14
    k[0] = dpx_min2(k[8], k[0]);
    return key_to_float(k[0]);
}

// Select_16_of_64 (25.0%): D=15, 638 Blackwell DPX insns / 510 AMD CDNA 4 insns!
// Verified: Exact 2^64 CaDiCaL Tseitin UNSAT.
RLVR_HD float rlvr_select_16_of_64_dpx3(const float in[64]) {
    KeyT k[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[15], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort2_desc(k[6], k[7]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]);
    dpx_sort2_desc(k[14], k[0]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[22], k[23]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[27], k[28], k[29]);
    dpx_sort2_desc(k[30], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[35], k[36], k[37]);
    dpx_sort2_desc(k[38], k[39]);
    dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[43], k[44], k[45]);
    dpx_sort2_desc(k[46], k[47]);
    dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort2_desc(k[54], k[55]);
    dpx_sort3_desc(k[56], k[57], k[58]);
    dpx_sort3_desc(k[59], k[60], k[61]);
    dpx_sort2_desc(k[62], k[63]);
    // Layer 1
    dpx_sort2_desc(k[15], k[3]);
    dpx_sort3_desc(k[1], k[4], k[6]);
    dpx_sort3_desc(k[2], k[5], k[7]);
    dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[9], k[12], k[14]);
    dpx_sort3_desc(k[10], k[13], k[0]);
    dpx_sort2_desc(k[16], k[19]);
    dpx_sort3_desc(k[17], k[20], k[22]);
    dpx_sort3_desc(k[18], k[21], k[23]);
    dpx_sort2_desc(k[24], k[27]);
    dpx_sort3_desc(k[25], k[28], k[30]);
    dpx_sort3_desc(k[26], k[29], k[31]);
    dpx_sort2_desc(k[32], k[35]);
    dpx_sort3_desc(k[33], k[36], k[38]);
    dpx_sort3_desc(k[34], k[37], k[39]);
    dpx_sort2_desc(k[40], k[43]);
    dpx_sort3_desc(k[41], k[44], k[46]);
    dpx_sort3_desc(k[42], k[45], k[47]);
    dpx_sort2_desc(k[48], k[51]);
    dpx_sort3_desc(k[49], k[52], k[54]);
    dpx_sort3_desc(k[50], k[53], k[55]);
    dpx_sort2_desc(k[56], k[59]);
    dpx_sort3_desc(k[57], k[60], k[62]);
    dpx_sort3_desc(k[58], k[61], k[63]);
    // Layer 2
    dpx_sort3_desc(k[2], k[3], k[4]);
    dpx_sort3_desc(k[10], k[11], k[12]);
    dpx_sort3_desc(k[18], k[19], k[20]);
    dpx_sort3_desc(k[26], k[27], k[28]);
    dpx_sort3_desc(k[34], k[35], k[36]);
    dpx_sort3_desc(k[42], k[43], k[44]);
    dpx_sort3_desc(k[50], k[51], k[52]);
    dpx_sort3_desc(k[58], k[59], k[60]);
    // Layer 3
    dpx_sort3_desc(k[15], k[1], k[2]);
    dpx_sort3_desc(k[4], k[5], k[6]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[20], k[21], k[22]);
    dpx_sort3_desc(k[24], k[25], k[26]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[36], k[37], k[38]);
    dpx_sort3_desc(k[40], k[41], k[42]);
    dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[52], k[53], k[54]);
    dpx_sort3_desc(k[56], k[57], k[58]);
    dpx_sort3_desc(k[60], k[61], k[62]);
    // Layer 4
    dpx_sort2_desc(k[15], k[10]);
    dpx_sort2_desc(k[1], k[9]);
    dpx_sort2_desc(k[2], k[8]);
    dpx_sort2_desc(k[4], k[0]);
    dpx_sort2_desc(k[5], k[14]);
    dpx_sort2_desc(k[6], k[13]);
    dpx_sort2_desc(k[7], k[12]);
    dpx_sort2_desc(k[16], k[26]);
    dpx_sort2_desc(k[17], k[25]);
    dpx_sort2_desc(k[18], k[24]);
    dpx_sort2_desc(k[20], k[31]);
    dpx_sort2_desc(k[21], k[30]);
    dpx_sort2_desc(k[22], k[29]);
    dpx_sort2_desc(k[23], k[28]);
    dpx_sort2_desc(k[32], k[42]);
    dpx_sort2_desc(k[33], k[41]);
    dpx_sort2_desc(k[34], k[40]);
    dpx_sort2_desc(k[36], k[47]);
    dpx_sort2_desc(k[37], k[46]);
    dpx_sort2_desc(k[38], k[45]);
    dpx_sort2_desc(k[39], k[44]);
    dpx_sort2_desc(k[48], k[58]);
    dpx_sort2_desc(k[49], k[57]);
    dpx_sort2_desc(k[50], k[56]);
    dpx_sort2_desc(k[52], k[63]);
    dpx_sort2_desc(k[53], k[62]);
    dpx_sort2_desc(k[54], k[61]);
    dpx_sort2_desc(k[55], k[60]);
    // Layer 5
    dpx_sort3_desc(k[15], k[1], k[2]);
    dpx_sort3_desc(k[3], k[6], k[10]);
    dpx_sort3_desc(k[4], k[7], k[9]);
    dpx_sort3_desc(k[5], k[8], k[11]);
    dpx_sort2_desc(k[12], k[0]);
    dpx_sort3_desc(k[16], k[17], k[18]);
    dpx_sort3_desc(k[19], k[22], k[26]);
    dpx_sort3_desc(k[20], k[23], k[25]);
    dpx_sort3_desc(k[21], k[24], k[27]);
    dpx_sort2_desc(k[28], k[31]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[35], k[38], k[42]);
    dpx_sort3_desc(k[36], k[39], k[41]);
    dpx_sort3_desc(k[37], k[40], k[43]);
    dpx_sort2_desc(k[44], k[47]);
    dpx_sort3_desc(k[48], k[49], k[50]);
    dpx_sort3_desc(k[51], k[54], k[58]);
    dpx_sort3_desc(k[52], k[55], k[57]);
    dpx_sort3_desc(k[53], k[56], k[59]);
    dpx_sort2_desc(k[60], k[63]);
    // Layer 6
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort3_desc(k[22], k[23], k[24]);
    dpx_sort3_desc(k[25], k[26], k[27]);
    dpx_sort3_desc(k[28], k[29], k[30]);
    dpx_sort3_desc(k[35], k[36], k[37]);
    dpx_sort3_desc(k[38], k[39], k[40]);
    dpx_sort3_desc(k[41], k[42], k[43]);
    dpx_sort3_desc(k[44], k[45], k[46]);
    dpx_sort3_desc(k[51], k[52], k[53]);
    dpx_sort3_desc(k[54], k[55], k[56]);
    dpx_sort3_desc(k[57], k[58], k[59]);
    dpx_sort3_desc(k[60], k[61], k[62]);
    // Layer 7
    k[0] = dpx_max2(k[0], k[30]);
    k[12] = dpx_max2(k[12], k[24]);
    dpx_sort2_desc(k[6], k[21]);
    dpx_sort2_desc(k[15], k[18]);
    dpx_sort2_desc(k[7], k[17]);
    k[13] = dpx_max2(k[13], k[29]);
    dpx_maxmed3_desc(k[1], k[10], k[1], k[10], k[23]);
    dpx_sort2_desc(k[2], k[16]);
    dpx_sort2_desc(k[8], k[19]);
    k[11] = dpx_max2(k[11], k[25]);
    k[14] = dpx_max2(k[14], k[31]);
    k[47] = dpx_max2(k[47], k[62]);
    k[44] = dpx_max2(k[44], k[56]);
    dpx_sort2_desc(k[38], k[53]);
    dpx_sort2_desc(k[32], k[50]);
    dpx_sort2_desc(k[39], k[49]);
    k[45] = dpx_max2(k[45], k[61]);
    dpx_maxmed3_desc(k[33], k[42], k[33], k[42], k[55]);
    dpx_sort2_desc(k[34], k[48]);
    dpx_sort2_desc(k[40], k[51]);
    k[43] = dpx_max2(k[43], k[57]);
    k[46] = dpx_max2(k[46], k[63]);
    // Layer 8
    k[0] = dpx_max2(k[0], k[21]);
    dpx_sort2_desc(k[3], k[12]);
    dpx_maxmed3_desc(k[9], k[18], k[9], k[18], k[27]);
    dpx_sort2_desc(k[1], k[7]);
    k[17] = dpx_max2(k[17], k[26]);
    dpx_maxmed3_desc(k[4], k[13], k[4], k[13], k[20]);
    dpx_sort2_desc(k[11], k[16]);
    k[19] = dpx_max2(k[19], k[28]);
    dpx_maxmed3_desc(k[5], k[14], k[5], k[14], k[22]);
    k[47] = dpx_max2(k[47], k[53]);
    dpx_sort2_desc(k[35], k[44]);
    dpx_maxmed3_desc(k[41], k[50], k[41], k[50], k[59]);
    dpx_sort2_desc(k[33], k[39]);
    k[49] = dpx_max2(k[49], k[58]);
    dpx_maxmed3_desc(k[36], k[45], k[36], k[45], k[52]);
    dpx_sort2_desc(k[43], k[48]);
    k[51] = dpx_max2(k[51], k[60]);
    dpx_maxmed3_desc(k[37], k[46], k[37], k[46], k[54]);
    // Layer 9
    dpx_maxmed3_desc(k[12], k[0], k[12], k[0], k[18]);
    dpx_sort3_desc(k[3], k[6], k[9]);
    dpx_sort2_desc(k[4], k[7]);
    dpx_sort3_desc(k[10], k[13], k[17]);
    dpx_sort3_desc(k[5], k[8], k[11]);
    dpx_maxmed3_desc(k[14], k[16], k[14], k[16], k[19]);
    dpx_maxmed3_desc(k[44], k[47], k[44], k[47], k[50]);
    dpx_sort3_desc(k[35], k[38], k[41]);
    dpx_sort2_desc(k[36], k[39]);
    dpx_sort3_desc(k[42], k[45], k[49]);
    dpx_sort3_desc(k[37], k[40], k[43]);
    dpx_maxmed3_desc(k[46], k[48], k[46], k[48], k[51]);
    // Layer 10
    dpx_sort3_desc(k[15], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    k[0] = dpx_max3(k[0], k[16], k[17]);
    dpx_sort3_desc(k[32], k[33], k[34]);
    dpx_sort3_desc(k[35], k[36], k[37]);
    dpx_sort3_desc(k[38], k[39], k[40]);
    dpx_sort3_desc(k[41], k[42], k[43]);
    dpx_sort3_desc(k[44], k[45], k[46]);
    k[47] = dpx_max3(k[47], k[48], k[49]);
    // Layer 11
    k[15] = dpx_max2(k[15], k[47]);
    k[1] = dpx_max2(k[1], k[46]);
    k[2] = dpx_max2(k[2], k[45]);
    k[3] = dpx_max2(k[3], k[44]);
    k[4] = dpx_max2(k[4], k[43]);
    k[5] = dpx_max2(k[5], k[42]);
    k[6] = dpx_max2(k[6], k[41]);
    k[7] = dpx_max2(k[7], k[40]);
    k[8] = dpx_max2(k[8], k[39]);
    k[9] = dpx_max2(k[9], k[38]);
    k[10] = dpx_max2(k[10], k[37]);
    k[11] = dpx_max2(k[11], k[36]);
    k[12] = dpx_max2(k[12], k[35]);
    k[13] = dpx_max2(k[13], k[34]);
    k[14] = dpx_max2(k[14], k[33]);
    k[0] = dpx_max2(k[0], k[32]);
    // Layer 12
    k[2] = dpx_min3(k[15], k[1], k[2]);
    k[5] = dpx_min3(k[3], k[4], k[5]);
    k[8] = dpx_min3(k[6], k[7], k[8]);
    k[11] = dpx_min3(k[9], k[10], k[11]);
    k[14] = dpx_min3(k[12], k[13], k[14]);
    // Layer 13
    k[8] = dpx_min3(k[2], k[5], k[8]);
    k[0] = dpx_min3(k[11], k[14], k[0]);
    // Layer 14
    k[0] = dpx_min2(k[8], k[0]);
    return key_to_float(k[0]);
}

// ============================================================================
// 3. 2026 DAPO Dynamic Sampling & WinsorGRPO Simultaneous Primitives
// ============================================================================

struct WinsorStats {
    float max_val;       // x_(1): largest rollout reward
    float hi_clip;       // x_(1+k): upper Winsor clipping threshold
    float lo_clip;       // x_(G-k): lower Winsor clipping threshold
    float min_val;       // x_(G): smallest rollout reward
    bool  zero_variance; // DAPO dynamic-sampling skip predicate: (max_val == min_val)
};

// GRPO_Winsor_16_k1 (G=16, k=1): D=5 (MAX/MIN ready at D=4!), 56 Blackwell DPX / 46 AMD CDNA 4 insns!
// Outputs: max=k[0], 2nd-max=k[1], 2nd-min=k[14], min=k[15].
// Verified: Exhaustive 2^16 SWAR + 2^16 CaDiCaL Tseitin UNSAT.
RLVR_HD WinsorStats grpo_winsor_16_k1_dpx3(const float in[16]) {
    KeyT k[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[0], k[1], k[2]);
    dpx_sort3_desc(k[3], k[4], k[5]);
    dpx_sort3_desc(k[6], k[7], k[8]);
    dpx_sort3_desc(k[9], k[10], k[11]);
    dpx_sort3_desc(k[12], k[13], k[14]);
    // Layer 1
    dpx_sort2_desc(k[0], k[4]);
    dpx_sort2_desc(k[1], k[3]);
    dpx_sort2_desc(k[2], k[5]);
    dpx_sort2_desc(k[6], k[10]);
    dpx_sort2_desc(k[7], k[9]);
    dpx_sort2_desc(k[8], k[11]);
    dpx_sort3_desc(k[12], k[13], k[15]);
    // Layer 2
    dpx_sort2_desc(k[0], k[1]);
    k[4] = dpx_min3(k[2], k[3], k[4]);
    dpx_sort2_desc(k[6], k[7]);
    k[10] = dpx_min3(k[8], k[9], k[10]);
    dpx_sort2_desc(k[14], k[15]);
    // Layer 3
    dpx_maxmed3_desc(k[0], k[6], k[0], k[6], k[12]);
    k[1] = dpx_max3(k[1], k[7], k[13]);
    dpx_medmin3_desc(k[11], k[15], k[5], k[11], k[15]);
    k[14] = dpx_min3(k[4], k[10], k[14]);
    // Layer 4
    k[1] = dpx_max2(k[1], k[6]);
    k[14] = dpx_min2(k[11], k[14]);
    WinsorStats ws;
    ws.max_val = key_to_float(k[0]);
    ws.hi_clip = key_to_float(k[1]);
    ws.lo_clip = key_to_float(k[14]);
    ws.min_val = key_to_float(k[15]);
    ws.zero_variance = (k[0] == k[15]);
    return ws;
}

// GRPO_Winsor_32_k2 (G=32, k=2): D=8 (MAX/MIN ready at D=6!), 156 Blackwell DPX / 126 AMD CDNA 4 insns!
// Outputs: max=k[0], 3rd-max=k[2], 3rd-min=k[29], min=k[31].
// Verified: Exact 2^32 CaDiCaL Tseitin UNSAT.
RLVR_HD WinsorStats grpo_winsor_32_k2_dpx3(const float in[32]) {
    KeyT k[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) k[i] = canonicalize_key(in[i]);
    // Layer 0
    dpx_sort3_desc(k[0], k[1], k[2]);
    dpx_sort3_desc(k[4], k[5], k[6]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort2_desc(k[3], k[7]);
    dpx_sort3_desc(k[11], k[12], k[13]);
    dpx_sort3_desc(k[15], k[16], k[17]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[14], k[18]);
    dpx_sort3_desc(k[22], k[23], k[24]);
    dpx_sort3_desc(k[25], k[26], k[27]);
    dpx_sort2_desc(k[28], k[29]);
    dpx_sort2_desc(k[30], k[31]);
    // Layer 1
    dpx_sort3_desc(k[0], k[4], k[8]);
    dpx_sort3_desc(k[1], k[5], k[9]);
    dpx_sort3_desc(k[2], k[6], k[10]);
    dpx_sort3_desc(k[11], k[15], k[19]);
    dpx_sort3_desc(k[12], k[16], k[20]);
    dpx_sort3_desc(k[13], k[17], k[21]);
    dpx_sort2_desc(k[25], k[29]);
    dpx_sort3_desc(k[22], k[28], k[31]);
    dpx_sort3_desc(k[23], k[27], k[30]);
    // Layer 2
    dpx_sort3_desc(k[1], k[4], k[7]);
    dpx_minmax3_desc(k[2], k[8], k[2], k[5], k[8]);
    dpx_sort3_desc(k[3], k[6], k[9]);
    dpx_sort3_desc(k[12], k[15], k[18]);
    dpx_minmax3_desc(k[13], k[19], k[13], k[16], k[19]);
    dpx_sort3_desc(k[14], k[17], k[20]);
    dpx_sort3_desc(k[22], k[23], k[25]);
    dpx_sort3_desc(k[24], k[29], k[31]);
    dpx_sort3_desc(k[26], k[27], k[28]);
    // Layer 3
    k[2] = dpx_max3(k[2], k[3], k[4]);
    k[8] = dpx_min3(k[6], k[7], k[8]);
    k[13] = dpx_max3(k[13], k[14], k[15]);
    k[19] = dpx_min3(k[17], k[18], k[19]);
    dpx_sort2_desc(k[23], k[26]);
    dpx_sort2_desc(k[28], k[31]);
    dpx_sort2_desc(k[29], k[30]);
    dpx_sort3_desc(k[24], k[25], k[27]);
    // Layer 4
    dpx_sort3_desc(k[0], k[1], k[2]);
    dpx_sort3_desc(k[8], k[9], k[10]);
    dpx_sort3_desc(k[11], k[12], k[13]);
    dpx_sort3_desc(k[19], k[20], k[21]);
    dpx_sort2_desc(k[30], k[31]);
    k[24] = dpx_max3(k[24], k[25], k[26]);
    k[29] = dpx_min3(k[27], k[28], k[29]);
    // Layer 5
    dpx_sort3_desc(k[0], k[11], k[22]);
    k[1] = dpx_max3(k[1], k[12], k[23]);
    k[2] = dpx_max3(k[2], k[13], k[24]);
    dpx_sort3_desc(k[10], k[21], k[31]);
    k[30] = dpx_min3(k[9], k[20], k[30]);
    k[29] = dpx_min3(k[8], k[19], k[29]);
    // Layer 6
    k[1] = dpx_min2(k[11], k[1]);
    k[30] = dpx_max2(k[30], k[21]);
    // Layer 7
    k[2] = dpx_max3(k[2], k[22], k[1]);
    k[29] = dpx_min3(k[10], k[30], k[29]);
    WinsorStats ws;
    ws.max_val = key_to_float(k[0]);
    ws.hi_clip = key_to_float(k[2]);
    ws.lo_clip = key_to_float(k[29]);
    ws.min_val = key_to_float(k[31]);
    ws.zero_variance = (k[0] == k[31]);
    return ws;
}

// ============================================================================
// 4. Verified Pure Warp-XOR (32-lane) & Wave64 (64-lane) Tables + Tie-Break Masking
// ============================================================================

static constexpr int XOR32_SEL6_STAGES = 14;
static constexpr int XOR32_SEL6_OUT_LANE = 5;
static constexpr int XOR32_SEL6_MASKS[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
static constexpr uint32_t XOR32_SEL6_DIRS[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};

static constexpr int XOR32_SEL7_STAGES = 14;
static constexpr int XOR32_SEL7_OUT_LANE = 6;
static constexpr int XOR32_SEL7_MASKS[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
static constexpr uint32_t XOR32_SEL7_DIRS[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};

static constexpr int XOR32_SEL8_STAGES = 14;
static constexpr int XOR32_SEL8_OUT_LANE = 7;
static constexpr int XOR32_SEL8_MASKS[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
static constexpr uint32_t XOR32_SEL8_DIRS[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};

static constexpr int XOR64_SEL13_STAGES = 20;
static constexpr int XOR64_SEL13_OUT_LANE = 12;
static constexpr int XOR64_SEL13_MASKS[20] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 8, 4, 2, 1, 32, 8, 4, 2, 1};
static constexpr uint64_t XOR64_SEL13_DIRS[20] = {0x6666999966669999ULL, 0x3c3cc3c33c3cc3c3ULL, 0x5a5aa5a55a5aa5a5ULL, 0x0ff0f00f0ff0f00fULL, 0x33cccc3333cccc33ULL, 0x55aaaa5555aaaa55ULL, 0xff0000ffff0000ffULL, 0xf0f00f0ff0f00f0fULL, 0xcccc3333cccc3333ULL, 0xaaaa5555aaaa5555ULL, 0x0000ffff0000ffffULL, 0xff00ff0000ff00ffULL, 0xf0f0f0f00f0f0f0fULL, 0xcccccccc33333333ULL, 0xaaaaaaaa55555555ULL, 0x00000000ffffffffULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};

static constexpr int XOR64_SEL16_STAGES = 20;
static constexpr int XOR64_SEL16_OUT_LANE = 15;
static constexpr int XOR64_SEL16_MASKS[20] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 8, 4, 2, 1, 32, 8, 4, 2, 1};
static constexpr uint64_t XOR64_SEL16_DIRS[20] = {0x6666999966669999ULL, 0x3c3cc3c33c3cc3c3ULL, 0x5a5aa5a55a5aa5a5ULL, 0x0ff0f00f0ff0f00fULL, 0x33cccc3333cccc33ULL, 0x55aaaa5555aaaa55ULL, 0xff0000ffff0000ffULL, 0xf0f00f0ff0f00f0fULL, 0xcccc3333cccc3333ULL, 0xaaaa5555aaaa5555ULL, 0x0000ffff0000ffffULL, 0xff00ff0000ff00ffULL, 0xf0f0f0f00f0f0f0fULL, 0xcccccccc33333333ULL, 0xaaaaaaaa55555555ULL, 0x00000000ffffffffULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};


// Exact O(1)-ballot Lane-ID Tie-Breaking Rule:
//   Given exact K-th largest threshold t_K (from single-wire Select_K(N)) and each lane's score v_i:
//     gt_mask = ballot(v_i > t_K)
//     eq_mask = ballot(v_i == t_K)
//     rem     = K - popcount(gt_mask)   (mathematically guaranteed: 1 <= rem <= popcount(eq_mask))
//     keep_i  = (v_i > t_K) || (v_i == t_K && popcount(eq_mask & ((1ULL << lane) - 1)) < rem)
//   Guarantees popcount(keep_mask) == K on 100% of IEEE-754 inputs (including all-equal & -0/+0 ties)
//   with ZERO key-value packing inside the selection network!

#if !defined(RLVR_THRESHOLD_HOST_SIM)

#if defined(__HIP_PLATFORM_AMD__)
// AMD CDNA 4 Wave64 (__shfl_xor + 64-bit __ballot)
template <int K>
RLVR_HD bool wave64_rlvr_fork_mask(float score, int lane, float* out_threshold = nullptr, uint64_t* out_mask = nullptr) {
    static_assert(K == 13 || K == 16, "Supported Wave64 K: 13 (20.3%), 16 (25.0%)");
    float v = canonicalize_key(score);
    const float v_orig = v;
    static constexpr int masks[20] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 8, 4, 2, 1, 32, 8, 4, 2, 1};
    static constexpr uint64_t dirs[20] = {0x6666999966669999ULL, 0x3c3cc3c33c3cc3c3ULL, 0x5a5aa5a55a5aa5a5ULL, 0x0ff0f00f0ff0f00fULL, 0x33cccc3333cccc33ULL, 0x55aaaa5555aaaa55ULL, 0xff0000ffff0000ffULL, 0xf0f00f0ff0f00f0fULL, 0xcccc3333cccc3333ULL, 0xaaaa5555aaaa5555ULL, 0x0000ffff0000ffffULL, 0xff00ff0000ff00ffULL, 0xf0f0f0f00f0f0f0fULL, 0xcccccccc33333333ULL, 0xaaaaaaaa55555555ULL, 0x00000000ffffffffULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    constexpr int STAGES = 20;
    constexpr int OUT_LANE = K - 1;

    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        float pv = __shfl_xor(v, masks[s], 64);
        bool keep_max = ((dirs[s] >> lane) & 1ULL) != 0ULL;
        v = keep_max ? fmaxf(v, pv) : fminf(v, pv);
    }
    float t_k = __shfl(v, OUT_LANE, 64);
    if (out_threshold) *out_threshold = t_k;

    uint64_t gt_mask = __ballot(v_orig > t_k);
    uint64_t eq_mask = __ballot(v_orig == t_k);
    int c_gt = __popcll(gt_mask);
    int rem  = K - c_gt;
    uint64_t below = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popcll(eq_mask & below) < rem));
    if (out_mask) *out_mask = __ballot(keep);
    return keep;
}
#else
// NVIDIA Hopper / Blackwell 32-lane Warp (__shfl_xor_sync + __ballot_sync)
template <int K>
RLVR_HD bool warp32_rlvr_fork_mask(float score, int lane, float* out_threshold = nullptr, uint32_t* out_mask = nullptr) {
    static_assert(K == 6 || K == 7 || K == 8, "Supported Warp32 K: 6 (18.75%), 7 (21.9%), 8 (25.0%)");
    KeyT v = canonicalize_key(score);
    const KeyT v_orig = v;
    static constexpr int masks[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
    static constexpr uint32_t dirs[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    constexpr int STAGES = 14;
    constexpr int OUT_LANE = K - 1;

    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        KeyT pv = __shfl_xor_sync(0xffffffffu, v, masks[s]);
        bool keep_max = ((dirs[s] >> lane) & 1u) != 0u;
        v = keep_max ? dpx_max2(v, pv) : dpx_min2(v, pv);
    }
    KeyT t_k = __shfl_sync(0xffffffffu, v, OUT_LANE);
    if (out_threshold) *out_threshold = key_to_float(t_k);

    uint32_t gt_mask = __ballot_sync(0xffffffffu, v_orig > t_k);
    uint32_t eq_mask = __ballot_sync(0xffffffffu, v_orig == t_k);
    int c_gt = __popc(gt_mask);
    int rem  = K - c_gt;
    uint32_t below = (1u << lane) - 1u;
    bool keep = (v_orig > t_k) || ((v_orig == t_k) && (__popc(eq_mask & below) < rem));
    if (out_mask) *out_mask = __ballot_sync(0xffffffffu, keep);
    return keep;
}

// NVIDIA 2-Register-Per-Lane Warp (32 lanes x 2 regs = 64 tokens; ONLY 14 warp shfls because all 6 mask=1 layers are register-local!)
template <int K>
RLVR_HD void warp32x2_rlvr_fork_mask(
    float score0, float score1, int lane,
    bool& keep0, bool& keep1,
    float* out_threshold = nullptr, uint64_t* out_mask64 = nullptr)
{
    static_assert(K == 13 || K == 16, "Supported Warp32x2 K: 13 (20.3%), 16 (25.0%)");
    KeyT r0 = canonicalize_key(score0);
    KeyT r1 = canonicalize_key(score1);
    const KeyT orig0 = r0, orig1 = r1;
    static constexpr int masks[20] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 8, 4, 2, 1, 32, 8, 4, 2, 1};
    static constexpr uint64_t dirs[20] = {0x6666999966669999ULL, 0x3c3cc3c33c3cc3c3ULL, 0x5a5aa5a55a5aa5a5ULL, 0x0ff0f00f0ff0f00fULL, 0x33cccc3333cccc33ULL, 0x55aaaa5555aaaa55ULL, 0xff0000ffff0000ffULL, 0xf0f00f0ff0f00f0fULL, 0xcccc3333cccc3333ULL, 0xaaaa5555aaaa5555ULL, 0x0000ffff0000ffffULL, 0xff00ff0000ff00ffULL, 0xf0f0f0f00f0f0f0fULL, 0xcccccccc33333333ULL, 0xaaaaaaaa55555555ULL, 0x00000000ffffffffULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    constexpr int STAGES = 20;
    constexpr int OUT_WIRE = K - 1;

    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        int m = masks[s];
        bool d0 = ((dirs[s] >> (2 * lane)) & 1ULL) != 0ULL;
        bool d1 = ((dirs[s] >> (2 * lane + 1)) & 1ULL) != 0ULL;
        if (m == 1) {
            // ZERO-SHUFFLE register-local compare-exchange!
            KeyT hi = dpx_max2(r0, r1);
            KeyT lo = dpx_min2(r0, r1);
            r0 = d0 ? hi : lo;
            r1 = d1 ? hi : lo;
        } else {
            int lmask = m >> 1;
            KeyT p0 = __shfl_xor_sync(0xffffffffu, r0, lmask);
            KeyT p1 = __shfl_xor_sync(0xffffffffu, r1, lmask);
            r0 = d0 ? dpx_max2(r0, p0) : dpx_min2(r0, p0);
            r1 = d1 ? dpx_max2(r1, p1) : dpx_min2(r1, p1);
        }
    }
    KeyT out_reg = ((OUT_WIRE & 1) == 0) ? r0 : r1;
    KeyT t_k = __shfl_sync(0xffffffffu, out_reg, OUT_WIRE >> 1);
    if (out_threshold) *out_threshold = key_to_float(t_k);

    uint32_t gt0 = __ballot_sync(0xffffffffu, orig0 > t_k);
    uint32_t gt1 = __ballot_sync(0xffffffffu, orig1 > t_k);
    uint32_t eq0 = __ballot_sync(0xffffffffu, orig0 == t_k);
    uint32_t eq1 = __ballot_sync(0xffffffffu, orig1 == t_k);
    int c_gt = __popc(gt0) + __popc(gt1);
    int rem = K - c_gt;
    uint32_t below = (1u << lane) - 1u;
    // Exact interleaved wire order: wire 2*lane precedes 2*lane+1
    int eq_before_0 = __popc(eq0 & below) + __popc(eq1 & below);
    int eq_before_1 = eq_before_0 + ((orig0 == t_k) ? 1 : 0);
    keep0 = (orig0 > t_k) || ((orig0 == t_k) && (eq_before_0 < rem));
    keep1 = (orig1 > t_k) || ((orig1 == t_k) && (eq_before_1 < rem));
    if (out_mask64) {
        uint32_t k0 = __ballot_sync(0xffffffffu, keep0);
        uint32_t k1 = __ballot_sync(0xffffffffu, keep1);
        uint64_t m64 = 0ULL;
        for (int i = 0; i < 32; ++i) {
            if ((k0 >> i) & 1u) m64 |= (1ULL << (2 * i));
            if ((k1 >> i) & 1u) m64 |= (1ULL << (2 * i + 1));
        }
        *out_mask64 = m64;
    }
}
#endif

#else // RLVR_THRESHOLD_HOST_SIM: Exact CPU Warp/Wave64 Cooperative Simulators!

template <int K>
inline uint32_t host_sim_warp32_fork_mask(const float scores[32], float* out_threshold = nullptr) {
    static_assert(K == 6 || K == 7 || K == 8);
    KeyT v[32], orig[32];
    for (int i = 0; i < 32; ++i) v[i] = orig[i] = canonicalize_key(scores[i]);
    static constexpr int masks[14] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 4, 2, 1};
    static constexpr uint32_t dirs[14] = {0x66996699u, 0x3cc33cc3u, 0x5aa55aa5u, 0xf00ff00fu, 0xcc33cc33u, 0xaa55aa55u, 0x00ff00ffu, 0xf0f00f0fu, 0xcccc3333u, 0xaaaa5555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    constexpr int STAGES = 14;
    constexpr int OUT_LANE = K - 1;

    for (int s = 0; s < STAGES; ++s) {
        KeyT next[32];
        for (int lane = 0; lane < 32; ++lane) {
            KeyT pv = v[lane ^ masks[s]];
            bool keep_max = ((dirs[s] >> lane) & 1u) != 0u;
            next[lane] = keep_max ? dpx_max2(v[lane], pv) : dpx_min2(v[lane], pv);
        }
        for (int lane = 0; lane < 32; ++lane) v[lane] = next[lane];
    }
    KeyT t_k = v[OUT_LANE];
    if (out_threshold) *out_threshold = key_to_float(t_k);

    uint32_t gt_mask = 0u, eq_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1u << lane);
        if (orig[lane] == t_k) eq_mask |= (1u << lane);
    }
    int rem = K - std::popcount(gt_mask);
    uint32_t keep_mask = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (std::popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1u << lane);
    }
    return keep_mask;
}

template <int K>
inline uint64_t host_sim_wave64_fork_mask(const float scores[64], float* out_threshold = nullptr) {
    static_assert(K == 13 || K == 16);
    KeyT v[64], orig[64];
    for (int i = 0; i < 64; ++i) v[i] = orig[i] = canonicalize_key(scores[i]);
    static constexpr int masks[20] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 8, 4, 2, 1, 32, 8, 4, 2, 1};
    static constexpr uint64_t dirs[20] = {0x6666999966669999ULL, 0x3c3cc3c33c3cc3c3ULL, 0x5a5aa5a55a5aa5a5ULL, 0x0ff0f00f0ff0f00fULL, 0x33cccc3333cccc33ULL, 0x55aaaa5555aaaa55ULL, 0xff0000ffff0000ffULL, 0xf0f00f0ff0f00f0fULL, 0xcccc3333cccc3333ULL, 0xaaaa5555aaaa5555ULL, 0x0000ffff0000ffffULL, 0xff00ff0000ff00ffULL, 0xf0f0f0f00f0f0f0fULL, 0xcccccccc33333333ULL, 0xaaaaaaaa55555555ULL, 0x00000000ffffffffULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    constexpr int STAGES = 20;
    constexpr int OUT_LANE = K - 1;

    for (int s = 0; s < STAGES; ++s) {
        KeyT next[64];
        for (int lane = 0; lane < 64; ++lane) {
            KeyT pv = v[lane ^ masks[s]];
            bool keep_max = ((dirs[s] >> lane) & 1ULL) != 0ULL;
            next[lane] = keep_max ? dpx_max2(v[lane], pv) : dpx_min2(v[lane], pv);
        }
        for (int lane = 0; lane < 64; ++lane) v[lane] = next[lane];
    }
    KeyT t_k = v[OUT_LANE];
    if (out_threshold) *out_threshold = key_to_float(t_k);

    uint64_t gt_mask = 0ULL, eq_mask = 0ULL;
    for (int lane = 0; lane < 64; ++lane) {
        if (orig[lane] > t_k) gt_mask |= (1ULL << lane);
        if (orig[lane] == t_k) eq_mask |= (1ULL << lane);
    }
    int rem = K - std::popcount(gt_mask);
    uint64_t keep_mask = 0ULL;
    for (int lane = 0; lane < 64; ++lane) {
        uint64_t below = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
        bool keep = (orig[lane] > t_k) || ((orig[lane] == t_k) && (std::popcount(eq_mask & below) < rem));
        if (keep) keep_mask |= (1ULL << lane);
    }
    return keep_mask;
}

template <int K>
inline uint64_t host_sim_warp32x2_fork_mask(const float scores[64], float* out_threshold = nullptr) {
    static_assert(K == 13 || K == 16);
    KeyT r0[32], r1[32], orig0[32], orig1[32];
    for (int lane = 0; lane < 32; ++lane) {
        r0[lane] = orig0[lane] = canonicalize_key(scores[2 * lane]);
        r1[lane] = orig1[lane] = canonicalize_key(scores[2 * lane + 1]);
    }
    static constexpr int masks[20] = {1, 2, 1, 4, 2, 1, 8, 4, 2, 1, 16, 8, 4, 2, 1, 32, 8, 4, 2, 1};
    static constexpr uint64_t dirs[20] = {0x6666999966669999ULL, 0x3c3cc3c33c3cc3c3ULL, 0x5a5aa5a55a5aa5a5ULL, 0x0ff0f00f0ff0f00fULL, 0x33cccc3333cccc33ULL, 0x55aaaa5555aaaa55ULL, 0xff0000ffff0000ffULL, 0xf0f00f0ff0f00f0fULL, 0xcccc3333cccc3333ULL, 0xaaaa5555aaaa5555ULL, 0x0000ffff0000ffffULL, 0xff00ff0000ff00ffULL, 0xf0f0f0f00f0f0f0fULL, 0xcccccccc33333333ULL, 0xaaaaaaaa55555555ULL, 0x00000000ffffffffULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    constexpr int STAGES = 20;
    constexpr int OUT_WIRE = K - 1;

    for (int s = 0; s < STAGES; ++s) {
        int m = masks[s];
        KeyT nr0[32], nr1[32];
        for (int lane = 0; lane < 32; ++lane) {
            bool d0 = ((dirs[s] >> (2 * lane)) & 1ULL) != 0ULL;
            bool d1 = ((dirs[s] >> (2 * lane + 1)) & 1ULL) != 0ULL;
            if (m == 1) {
                KeyT hi = dpx_max2(r0[lane], r1[lane]);
                KeyT lo = dpx_min2(r0[lane], r1[lane]);
                nr0[lane] = d0 ? hi : lo;
                nr1[lane] = d1 ? hi : lo;
            } else {
                int peer = lane ^ (m >> 1);
                nr0[lane] = d0 ? dpx_max2(r0[lane], r0[peer]) : dpx_min2(r0[lane], r0[peer]);
                nr1[lane] = d1 ? dpx_max2(r1[lane], r1[peer]) : dpx_min2(r1[lane], r1[peer]);
            }
        }
        for (int lane = 0; lane < 32; ++lane) { r0[lane] = nr0[lane]; r1[lane] = nr1[lane]; }
    }
    KeyT t_k = ((OUT_WIRE & 1) == 0) ? r0[OUT_WIRE >> 1] : r1[OUT_WIRE >> 1];
    if (out_threshold) *out_threshold = key_to_float(t_k);

    uint32_t gt0 = 0u, gt1 = 0u, eq0 = 0u, eq1 = 0u;
    for (int lane = 0; lane < 32; ++lane) {
        if (orig0[lane] > t_k) gt0 |= (1u << lane);
        if (orig1[lane] > t_k) gt1 |= (1u << lane);
        if (orig0[lane] == t_k) eq0 |= (1u << lane);
        if (orig1[lane] == t_k) eq1 |= (1u << lane);
    }
    int rem = K - (std::popcount(gt0) + std::popcount(gt1));
    uint64_t keep_mask = 0ULL;
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t below = (1u << lane) - 1u;
        int eb0 = std::popcount(eq0 & below) + std::popcount(eq1 & below);
        int eb1 = eb0 + ((orig0[lane] == t_k) ? 1 : 0);
        bool k0 = (orig0[lane] > t_k) || ((orig0[lane] == t_k) && (eb0 < rem));
        bool k1 = (orig1[lane] > t_k) || ((orig1[lane] == t_k) && (eb1 < rem));
        if (k0) keep_mask |= (1ULL << (2 * lane));
        if (k1) keep_mask |= (1ULL << (2 * lane + 1));
    }
    return keep_mask;
}
#endif

} // namespace rlvr
} // namespace sortforge
