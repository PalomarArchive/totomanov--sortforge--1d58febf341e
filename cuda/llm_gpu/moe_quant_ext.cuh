#pragma once
// ============================================================================
// moe_quant_ext.cuh — Sweep Worker D Complete Dual-Vendor CUDA/HIP Header
// ============================================================================
// Formally Verified (100% Exact CaDiCaL Tseitin UNSAT + Exhaustive SWAR)
// Comparator Networks for:
//   1. ROCm/aiter Exact EPT Register Networks (N in {5, 7, 9, 10, 12, 16} +
//      SortedTopK (12,6), (12,8), (16,8), (16,10)) — replacing O(N^2) bubble sort!
//   2. DeepSeek-V2 (160 = 8x20 -> Top-3g -> Top-6) & 128E Grouped (8x16 -> Top-4g -> Top-8)
//   3. 2026 Flagship K=6 (32/64/128/256/384 native 3x128) & 512->8 Routers
//   4. 32-bit Packed (sortable_bf16 << 16) | (0xFFFF - idx) Single-Register DPX-3 Paths
//      for Kimi-K2 3x8->Top8 / SortedTop8, Qwen3 2x10->SortedTop10, DeepSeek-V2, HierMoE, & aiter!
//   5. DeepSeek-V3.2 DSA Larger K=128: Exact Optimal D*=6 Merge2x128_SortedTop128 +
//      Hierarchical DSA_2048_Top128 (D=39) & DSA_4096_Top128 (D=45)
//   6. Missing Quantization Parameterizations:
//      NVFP4_OutlierScale_16_k3/k4, EXACT Optimal D*=5 MXFP4_OutlierScale_32_k1,
//      and 2^64-UNSAT AWQ/GPTQ Group64_OutlierScale_64_k2/k4 (DPX-3, 2-CE, Wave64 XOR)!
//
// Dual-Vendor Targets (H100/Blackwell + AMD CDNA 4 Verified Conventions):
//   - NVIDIA Hopper/Blackwell (SM90+/SM100):
//       Uses __vimin3_s32 / __vimax3_s32 / __vimin3_u32 / __vimax3_u32 + lop3.b32 0x96!
//   - AMD CDNA 4 MI355X (HIP __HIP_PLATFORM_AMD__):
//       Uses native __builtin_amdgcn_fmed3f / __builtin_amdgcn_med3 / Wave64 __shfl_xor!
//   - Portable CPU Self-Test:
//       g++ -O3 -std=c++17 -Wall -Wextra -Werror -DMOE_QUANT_EXT_HOST_SIM ...
//
// Descending convention throughout: wire/lane 0 = largest, wire/lane N-1 = smallest.
// ============================================================================

#include <stdint.h>
#include <math.h>
#include <string.h>
#include "dpx_common.cuh"

#if defined(MOE_QUANT_EXT_HOST_SIM)
  #ifndef MOE_QUANT_EXT_DEV
    #define MOE_QUANT_EXT_DEV inline
  #endif
  #ifndef MOE_QUANT_EXT_HD
    #define MOE_QUANT_EXT_HD inline
  #endif
  #define MOE_QUANT_EXT_UNROLL
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #define MOE_QUANT_EXT_DEV __device__ __forceinline__
  #define MOE_QUANT_EXT_HD  __host__ __device__ __forceinline__
  #define MOE_QUANT_EXT_UNROLL _Pragma("unroll")
#else
  #include <cuda_runtime.h>
  #define MOE_QUANT_EXT_DEV __device__ __forceinline__
  #define MOE_QUANT_EXT_HD  __host__ __device__ __forceinline__
  #define MOE_QUANT_EXT_UNROLL _Pragma("unroll")
#endif

namespace sortforge {
namespace moe_quant_ext {

// ============================================================================
// 1. Key-Value Types, 32-Bit Packed (BF16, idx) DPX-3 Encoding & Dual-Vendor Ops
// ============================================================================

struct KV {
    float val;
    uint32_t idx;
};

MOE_QUANT_EXT_HD int32_t float_to_sortable_i32(float f) { return sortforge::dpx::float_to_sortable_i32(f); }
MOE_QUANT_EXT_HD float sortable_i32_to_float(int32_t k) { return sortforge::dpx::sortable_i32_to_float(k); }

// IEEE-754 float32 -> BF16 round-to-nearest-even (exact bit helper for host & GPU)
MOE_QUANT_EXT_HD uint16_t float_to_bf16_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4);
    // Preserve NaN quietly; round-to-nearest-even for finite/inf
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

MOE_QUANT_EXT_HD float bf16_bits_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

// H100 SILICON-VERIFIED 32-bit Packed Descending BF16 Key-Value:
//   (sortable_bf16 << 16) | (0xFFFF - idx)
// Fits in ONE single int32_t register! Enables true 1-cycle __vimin3_s32 / __vimax3_s32 +
// lop3.b32 0x96 on Hopper/Blackwell (and __builtin_amdgcn_med3 on AMD CDNA 4) with
// 100% bit-exact BF16 ordering + deterministic smaller-index tie-breaking!
MOE_QUANT_EXT_HD int32_t pack_bf16_kv_desc(uint16_t bf16_bits, uint16_t idx) {
    return sortforge::dpx::pack_bf16_kv_desc(bf16_bits, idx);
}

MOE_QUANT_EXT_HD int32_t pack_f32_as_bf16_kv_desc(float f, uint16_t idx) {
    return pack_bf16_kv_desc(float_to_bf16_bits(f), idx);
}

MOE_QUANT_EXT_HD uint16_t unpack_bf16_kv_idx(int32_t kv) {
    return static_cast<uint16_t>(0xffffu - (static_cast<uint32_t>(kv) & 0xffffu));
}

MOE_QUANT_EXT_HD uint16_t unpack_bf16_kv_bits(int32_t kv) {
    uint16_t su = static_cast<uint16_t>(static_cast<uint32_t>(kv) >> 16);
    uint16_t smask = static_cast<uint16_t>(static_cast<int16_t>(su) >> 15) & 0x7fffu;
    return static_cast<uint16_t>(su ^ smask);
}

// ----------------------------------------------------------------------------
// Dual-Vendor Overloaded Descending Sort2 & Sort3 Primitives
// ----------------------------------------------------------------------------

// 1A. int32_t (Single-register packed BF16-KV or sortable float32!)
MOE_QUANT_EXT_DEV void sort2_desc(int32_t& a, int32_t& b) {
    int32_t hi = (a >= b) ? a : b;
    int32_t lo = (a >= b) ? b : a;
    a = hi; b = lo;
}

MOE_QUANT_EXT_DEV void sort3_desc(int32_t& a, int32_t& b, int32_t& c) {
#if !defined(MOE_QUANT_EXT_HOST_SIM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t t, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t)   : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(hi), "r"(lo));
    a = hi; b = mid; c = lo;
#elif !defined(MOE_QUANT_EXT_HOST_SIM) && (defined(__HIP_PLATFORM_AMD__) || defined(__AMDGCN__))
    int32_t hi  = (a >= b) ? ((a >= c) ? a : c) : ((b >= c) ? b : c);
    int32_t lo  = (a <= b) ? ((a <= c) ? a : c) : ((b <= c) ? b : c);
    int32_t mid = __builtin_amdgcn_med3(a, b, c);
    a = hi; b = mid; c = lo;
#else
    int32_t hi = (a >= b) ? ((a >= c) ? a : c) : ((b >= c) ? b : c);
    int32_t lo = (a <= b) ? ((a <= c) ? a : c) : ((b <= c) ? b : c);
    int32_t mid = static_cast<int32_t>(
        (static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^ static_cast<uint32_t>(c)) ^
        static_cast<uint32_t>(hi) ^ static_cast<uint32_t>(lo));
    a = hi; b = mid; c = lo;
#endif
}

// 1B. uint32_t (Unsigned descending / Page-ID sorting)
MOE_QUANT_EXT_DEV void sort2_desc(uint32_t& a, uint32_t& b) {
    uint32_t hi = (a >= b) ? a : b;
    uint32_t lo = (a >= b) ? b : a;
    a = hi; b = lo;
}

MOE_QUANT_EXT_DEV void sort3_desc(uint32_t& a, uint32_t& b, uint32_t& c) {
#if !defined(MOE_QUANT_EXT_HOST_SIM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t hi = __vimax3_u32(a, b, c);
    uint32_t lo = __vimin3_u32(a, b, c);
    uint32_t t, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t)   : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(hi), "r"(lo));
    a = hi; b = mid; c = lo;
#elif !defined(MOE_QUANT_EXT_HOST_SIM) && (defined(__HIP_PLATFORM_AMD__) || defined(__AMDGCN__))
    uint32_t hi  = (a >= b) ? ((a >= c) ? a : c) : ((b >= c) ? b : c);
    uint32_t lo  = (a <= b) ? ((a <= c) ? a : c) : ((b <= c) ? b : c);
    uint32_t mid = __builtin_amdgcn_umed3(a, b, c);
    a = hi; b = mid; c = lo;
#else
    uint32_t hi = (a >= b) ? ((a >= c) ? a : c) : ((b >= c) ? b : c);
    uint32_t lo = (a <= b) ? ((a <= c) ? a : c) : ((b <= c) ? b : c);
    uint32_t mid = (a ^ b ^ c) ^ hi ^ lo;
    a = hi; b = mid; c = lo;
#endif
}

// 1C. float32 scores (SM90+ DPX-3 via sortable int32_t; AMD CDNA 4 native __builtin_amdgcn_fmed3f!)
MOE_QUANT_EXT_DEV void sort2_desc(float& a, float& b) {
#if defined(MOE_QUANT_EXT_HOST_SIM)
    float hi = (a >= b) ? a : b;
    float lo = (a >= b) ? b : a;
    a = hi; b = lo;
#else
    float hi = fmaxf(a, b);
    float lo = fminf(a, b);
    a = hi; b = lo;
#endif
}

MOE_QUANT_EXT_DEV void sort3_desc(float& a, float& b, float& c) {
#if !defined(MOE_QUANT_EXT_HOST_SIM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int32_t ka = float_to_sortable_i32(a);
    int32_t kb = float_to_sortable_i32(b);
    int32_t kc = float_to_sortable_i32(c);
    sort3_desc(ka, kb, kc);
    a = sortable_i32_to_float(ka);
    b = sortable_i32_to_float(kb);
    c = sortable_i32_to_float(kc);
#elif !defined(MOE_QUANT_EXT_HOST_SIM) && (defined(__HIP_PLATFORM_AMD__) || defined(__AMDGCN__))
    float hi  = fmaxf(fmaxf(a, b), c);
    float mid = __builtin_amdgcn_fmed3f(a, b, c);
    float lo  = fminf(fminf(a, b), c);
    a = hi; b = mid; c = lo;
#else
    sort2_desc(a, b); sort2_desc(b, c); sort2_desc(a, b);
#endif
}

// 1D. Full float32+uint32_t KV pairs (exact deterministic smaller-idx tie-break)
MOE_QUANT_EXT_DEV void sort2_desc(KV& a, KV& b) {
    bool a_wins = (a.val > b.val) || (a.val == b.val && a.idx < b.idx);
    KV hi = a_wins ? a : b;
    KV lo = a_wins ? b : a;
    a = hi; b = lo;
}

MOE_QUANT_EXT_DEV void sort3_desc(KV& a, KV& b, KV& c) {
#if !defined(MOE_QUANT_EXT_HOST_SIM) && (defined(__HIP_PLATFORM_AMD__) || defined(__AMDGCN__))
    float s_hi  = fmaxf(fmaxf(a.val, b.val), c.val);
    float s_mid = __builtin_amdgcn_fmed3f(a.val, b.val, c.val);
    float s_lo  = fminf(fminf(a.val, b.val), c.val);
    if (s_hi != s_mid && s_mid != s_lo) {
        uint32_t i_hi  = (a.val == s_hi) ? a.idx : ((b.val == s_hi) ? b.idx : c.idx);
        uint32_t i_lo  = (c.val == s_lo) ? c.idx : ((b.val == s_lo) ? b.idx : a.idx);
        uint32_t i_mid = a.idx ^ b.idx ^ c.idx ^ i_hi ^ i_lo;
        a = {s_hi, i_hi}; b = {s_mid, i_mid}; c = {s_lo, i_lo};
    } else {
        sort2_desc(a, b); sort2_desc(b, c); sort2_desc(a, b);
    }
#else
    sort2_desc(a, b); sort2_desc(b, c); sort2_desc(a, b);
#endif
}

// Dual-Vendor Warp-XOR (width 8/16/32) & AMD Wave64-XOR primitives
#if !defined(MOE_QUANT_EXT_HOST_SIM)
template <int WIDTH>
MOE_QUANT_EXT_DEV void warp_xor_ce(float& val, int lane, int mask, uint32_t dir_mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    float ov = __shfl_xor(val, mask, WIDTH);
#else
    float ov = __shfl_xor_sync(0xffffffffu, val, mask, WIDTH);
#endif
    bool take_max = ((dir_mask >> lane) & 1u) != 0u;
    val = take_max ? fmaxf(val, ov) : fminf(val, ov);
}

template <int WIDTH>
MOE_QUANT_EXT_DEV void warp_xor_ce(int32_t& val, int lane, int mask, uint32_t dir_mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int32_t ov = __shfl_xor(val, mask, WIDTH);
#else
    int32_t ov = __shfl_xor_sync(0xffffffffu, val, mask, WIDTH);
#endif
    bool take_max = ((dir_mask >> lane) & 1u) != 0u;
    val = take_max ? ((ov > val) ? ov : val) : ((ov < val) ? ov : val);
}

template <int WIDTH>
MOE_QUANT_EXT_DEV void warp_xor_ce(KV& kv, int lane, int mask, uint32_t dir_mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    float ov = __shfl_xor(kv.val, mask, WIDTH);
    uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(kv.idx), mask, WIDTH));
#else
    float ov = __shfl_xor_sync(0xffffffffu, kv.val, mask, WIDTH);
    uint32_t oi = __shfl_xor_sync(0xffffffffu, kv.idx, mask, WIDTH);
#endif
    bool take_max = ((dir_mask >> lane) & 1u) != 0u;
    bool o_beats = (ov > kv.val) || (ov == kv.val && oi < kv.idx);
    bool take_o = take_max ? o_beats : !o_beats;
    kv.val = take_o ? ov : kv.val;
    kv.idx = take_o ? oi : kv.idx;
}

MOE_QUANT_EXT_DEV void wave64_xor_ce(float& val, int lane, int mask, uint64_t dir_mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    float ov = __shfl_xor(val, mask, 64);
    bool take_max = ((dir_mask >> lane) & 1ULL) != 0ULL;
    val = take_max ? fmaxf(val, ov) : fminf(val, ov);
#else
    (void)val; (void)lane; (void)mask; (void)dir_mask;
#endif
}

MOE_QUANT_EXT_DEV void wave64_xor_ce(int32_t& val, int lane, int mask, uint64_t dir_mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    int32_t ov = __shfl_xor(val, mask, 64);
    bool take_max = ((dir_mask >> lane) & 1ULL) != 0ULL;
    val = take_max ? ((ov > val) ? ov : val) : ((ov < val) ? ov : val);
#else
    (void)val; (void)lane; (void)mask; (void)dir_mask;
#endif
}

MOE_QUANT_EXT_DEV void wave64_xor_ce(KV& kv, int lane, int mask, uint64_t dir_mask) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    float ov = __shfl_xor(kv.val, mask, 64);
    uint32_t oi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(kv.idx), mask, 64));
    bool take_max = ((dir_mask >> lane) & 1ULL) != 0ULL;
    bool o_beats = (ov > kv.val) || (ov == kv.val && oi < kv.idx);
    bool take_o = take_max ? o_beats : !o_beats;
    kv.val = take_o ? ov : kv.val;
    kv.idx = take_o ? oi : kv.idx;
#else
    (void)kv; (void)lane; (void)mask; (void)dir_mask;
#endif
}
#else
// Host-sim stubs (actual host verification uses *_sim array functions)
template <int WIDTH, typename T>
MOE_QUANT_EXT_DEV void warp_xor_ce(T& val, int lane, int mask, uint32_t dir_mask) {
    (void)val; (void)lane; (void)mask; (void)dir_mask;
}
template <typename T>
MOE_QUANT_EXT_DEV void wave64_xor_ce(T& val, int lane, int mask, uint64_t dir_mask) {
    (void)val; (void)lane; (void)mask; (void)dir_mask;
}
#endif


// ============================================================================
// 2. ROCm/aiter Exact EPT Register Networks (replacing O(N^2) bubble sort!)
// ============================================================================
// Works seamlessly on float, KV, and single-register packed BF16-KV int32_t!

// ROCm/aiter EPT=5 Optimal 2-CE Sort(5)
// Verified record: AiterEPT_Sort5_2ce_D5_C9.json (N=5, D=5, 0 Sort3 + 9 Sort2 = 18 DPX / 18 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort5_2ce(T w[5]) {
    // Layer 0
    sort2_desc(w[0], w[3]); sort2_desc(w[1], w[4]);
    // Layer 1
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[4]);
    // Layer 3
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]);
    // Layer 4
    sort2_desc(w[2], w[3]);
}

// ROCm/aiter EPT=5 DPX-3 / AMD v_med3_f32 Sort(5)
// Verified record: AiterEPT_Sort5_dpx3_D3_I14.json (N=5, D=3, 2 Sort3 + 3 Sort2 = 14 DPX / 12 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort5_dpx3(T w[5]) {
    // Layer 0
    sort2_desc(w[0], w[1]); sort3_desc(w[2], w[3], w[4]);
    // Layer 1
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[4]);
    // Layer 2
    sort3_desc(w[1], w[2], w[3]);
}

// ROCm/aiter EPT=7 Optimal 2-CE Sort(7)
// Verified record: AiterEPT_Sort7_2ce_D6_C16.json (N=7, D=6, 0 Sort3 + 16 Sort2 = 32 DPX / 32 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort7_2ce(T w[7]) {
    // Layer 0
    sort2_desc(w[0], w[6]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]);
    // Layer 1
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[4]); sort2_desc(w[3], w[6]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[5]); sort2_desc(w[3], w[4]);
    // Layer 3
    sort2_desc(w[1], w[2]); sort2_desc(w[4], w[6]);
    // Layer 4
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]);
    // Layer 5
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]);
}

// ROCm/aiter EPT=7 DPX-3 / AMD v_med3_f32 Sort(7)
// Verified record: AiterEPT_Sort7_dpx3_D4_I26.json (N=7, D=4, 5 Sort3 + 3 Sort2 = 26 DPX / 21 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort7_dpx3(T w[7]) {
    // Layer 0
    sort2_desc(w[0], w[1]); sort3_desc(w[2], w[3], w[4]); sort2_desc(w[5], w[6]);
    // Layer 1
    sort3_desc(w[0], w[3], w[5]); sort3_desc(w[1], w[4], w[6]);
    // Layer 2
    sort3_desc(w[1], w[2], w[3]);
    // Layer 3
    sort2_desc(w[0], w[1]); sort3_desc(w[3], w[4], w[5]);
}

// ROCm/aiter EPT=9 Optimal 2-CE Sort(9)
// Verified record: AiterEPT_Sort9_2ce_D7_C25.json (N=9, D=7, 0 Sort3 + 25 Sort2 = 50 DPX / 50 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort9_2ce(T w[9]) {
    // Layer 0
    sort2_desc(w[0], w[3]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[5]); sort2_desc(w[4], w[8]);
    // Layer 1
    sort2_desc(w[0], w[7]); sort2_desc(w[2], w[4]); sort2_desc(w[3], w[8]); sort2_desc(w[5], w[6]);
    // Layer 2
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[7], w[8]);
    // Layer 3
    sort2_desc(w[1], w[4]); sort2_desc(w[3], w[6]); sort2_desc(w[5], w[7]);
    // Layer 4
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[4]); sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]);
    // Layer 5
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[7]);
    // Layer 6
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]);
}

// ROCm/aiter EPT=9 DPX-3 / AMD v_med3_f32 Sort(9)
// Verified record: AiterEPT_Sort9_dpx3_D4_I36.json (N=9, D=4, 8 Sort3 + 2 Sort2 = 36 DPX / 28 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort9_dpx3(T w[9]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]);
    // Layer 1
    sort3_desc(w[0], w[3], w[6]); sort3_desc(w[1], w[4], w[7]); sort3_desc(w[2], w[5], w[8]);
    // Layer 2
    sort3_desc(w[2], w[4], w[6]); sort2_desc(w[5], w[7]);
    // Layer 3
    sort3_desc(w[1], w[2], w[3]); sort2_desc(w[5], w[6]);
}

// ROCm/aiter EPT=10 Optimal 2-CE Sort(10)
// Verified record: AiterEPT_Sort10_2ce_D8_C29.json (N=10, D=8, 0 Sort3 + 29 Sort2 = 58 DPX / 58 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort10_2ce(T w[10]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[1], w[9]); sort2_desc(w[2], w[7]); sort2_desc(w[3], w[5]);
    sort2_desc(w[4], w[6]);
    // Layer 1
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[4]); sort2_desc(w[5], w[8]); sort2_desc(w[7], w[9]);
    // Layer 2
    sort2_desc(w[0], w[3]); sort2_desc(w[2], w[4]); sort2_desc(w[5], w[7]); sort2_desc(w[6], w[9]);
    // Layer 3
    sort2_desc(w[0], w[1]); sort2_desc(w[3], w[6]); sort2_desc(w[8], w[9]);
    // Layer 4
    sort2_desc(w[1], w[5]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[8]); sort2_desc(w[6], w[7]);
    // Layer 5
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[5]); sort2_desc(w[4], w[6]); sort2_desc(w[7], w[8]);
    // Layer 6
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[7]);
    // Layer 7
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]);
}

// ROCm/aiter EPT=10 DPX-3 / AMD v_med3_f32 Sort(10)
// Verified record: AiterEPT_Sort10_dpx3_D5_I54.json (N=10, D=5, 10 Sort3 + 7 Sort2 = 54 DPX / 44 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort10_dpx3(T w[10]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]);
    // Layer 1
    sort2_desc(w[3], w[7]); sort3_desc(w[0], w[6], w[9]); sort3_desc(w[1], w[5], w[8]);
    // Layer 2
    sort3_desc(w[0], w[1], w[3]); sort3_desc(w[2], w[7], w[9]); sort3_desc(w[4], w[5], w[6]);
    // Layer 3
    sort2_desc(w[1], w[4]); sort2_desc(w[6], w[9]); sort2_desc(w[7], w[8]); sort3_desc(w[2], w[3], w[5]);
    // Layer 4
    sort2_desc(w[8], w[9]); sort3_desc(w[2], w[3], w[4]); sort3_desc(w[5], w[6], w[7]);
}

// ROCm/aiter EPT=12 Optimal 2-CE Sort(12)
// Verified record: AiterEPT_Sort12_2ce_D9_C39.json (N=12, D=9, 0 Sort3 + 39 Sort2 = 78 DPX / 78 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort12_2ce(T w[12]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[6]); sort2_desc(w[3], w[11]);
    sort2_desc(w[4], w[10]); sort2_desc(w[5], w[9]);
    // Layer 1
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[5]); sort2_desc(w[3], w[4]); sort2_desc(w[6], w[9]);
    sort2_desc(w[7], w[8]); sort2_desc(w[10], w[11]);
    // Layer 2
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[6]); sort2_desc(w[5], w[10]); sort2_desc(w[9], w[11]);
    // Layer 3
    sort2_desc(w[0], w[3]); sort2_desc(w[1], w[2]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[11]); sort2_desc(w[9], w[10]);
    // Layer 4
    sort2_desc(w[1], w[4]); sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[10]);
    // Layer 5
    sort2_desc(w[1], w[3]); sort2_desc(w[2], w[5]); sort2_desc(w[6], w[9]); sort2_desc(w[8], w[10]);
    // Layer 6
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]);
    // Layer 7
    sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[8]);
}

// ROCm/aiter EPT=12 DPX-3 / AMD v_med3_f32 Sort(12)
// Verified record: AiterEPT_Sort12_dpx3_D5_I70.json (N=12, D=5, 16 Sort3 + 3 Sort2 = 70 DPX / 54 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort12_dpx3(T w[12]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]); sort3_desc(w[9], w[10], w[11]);
    // Layer 1
    sort3_desc(w[0], w[5], w[10]); sort3_desc(w[1], w[6], w[11]); sort3_desc(w[2], w[4], w[8]); sort3_desc(w[3], w[7], w[9]);
    // Layer 2
    sort3_desc(w[0], w[1], w[3]); sort3_desc(w[2], w[6], w[7]); sort3_desc(w[4], w[5], w[9]); sort3_desc(w[8], w[10], w[11]);
    // Layer 3
    sort2_desc(w[1], w[2]); sort3_desc(w[3], w[4], w[6]); sort3_desc(w[5], w[7], w[8]); sort2_desc(w[9], w[10]);
    // Layer 4
    sort3_desc(w[2], w[3], w[4]); sort2_desc(w[5], w[6]); sort3_desc(w[7], w[8], w[9]);
}

// ROCm/aiter EPT=16 Optimal 2-CE Sort(16)
// Verified record: AiterEPT_Sort16_2ce_D10_C60.json (N=16, D=10, 0 Sort3 + 60 Sort2 = 120 DPX / 120 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort16_2ce(T w[16]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[11]); sort2_desc(w[9], w[10]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[9]); sort2_desc(w[3], w[4]);
    sort2_desc(w[6], w[13]); sort2_desc(w[8], w[14]); sort2_desc(w[10], w[15]); sort2_desc(w[11], w[12]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[8]);
    sort2_desc(w[7], w[9]); sort2_desc(w[10], w[11]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 3
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]); sort2_desc(w[12], w[14]); sort2_desc(w[13], w[15]);
    // Layer 4
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[12]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[10]); sort2_desc(w[9], w[11]); sort2_desc(w[13], w[14]);
    // Layer 5
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[6]); sort2_desc(w[5], w[8]); sort2_desc(w[7], w[10]);
    sort2_desc(w[9], w[13]); sort2_desc(w[11], w[14]);
    // Layer 6
    sort2_desc(w[2], w[4]); sort2_desc(w[3], w[6]); sort2_desc(w[9], w[12]); sort2_desc(w[11], w[13]);
    // Layer 7
    sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[9]); sort2_desc(w[10], w[12]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[8]); sort2_desc(w[9], w[10]);
    sort2_desc(w[11], w[12]);
    // Layer 9
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]);
}

// ROCm/aiter EPT=16 DPX-3 / AMD v_med3_f32 Sort(16)
// Verified record: AiterEPT_Sort16_dpx3_D7_I112.json (N=16, D=7, 22 Sort3 + 12 Sort2 = 112 DPX / 90 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sort16_dpx3(T w[16]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[8], w[9], w[10]);
    sort3_desc(w[11], w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort3_desc(w[1], w[4], w[6]); sort3_desc(w[2], w[5], w[7]); sort2_desc(w[8], w[11]);
    sort3_desc(w[9], w[12], w[14]); sort3_desc(w[10], w[13], w[15]);
    // Layer 2
    sort3_desc(w[2], w[3], w[4]); sort3_desc(w[10], w[11], w[12]);
    // Layer 3
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[4], w[5], w[6]); sort3_desc(w[8], w[9], w[10]); sort3_desc(w[12], w[13], w[14]);
    // Layer 4
    sort2_desc(w[0], w[10]); sort2_desc(w[1], w[9]); sort2_desc(w[2], w[8]); sort2_desc(w[4], w[15]);
    sort2_desc(w[5], w[14]); sort2_desc(w[6], w[13]); sort2_desc(w[7], w[12]);
    // Layer 5
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[6], w[10]); sort3_desc(w[4], w[7], w[9]); sort3_desc(w[5], w[8], w[11]);
    sort2_desc(w[12], w[15]);
    // Layer 6
    sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]); sort3_desc(w[9], w[10], w[11]); sort3_desc(w[12], w[13], w[14]);
}

// ROCm/aiter EPT=12 2-CE SortedTop-6
// Verified record: AiterEPT_SortedTop6_12_2ce_D9_C35.json (N=12, D=9, 0 Sort3 + 35 Sort2 = 70 DPX / 70 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top6_12_2ce(T w[12]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[6]); sort2_desc(w[3], w[11]);
    sort2_desc(w[4], w[10]); sort2_desc(w[5], w[9]);
    // Layer 1
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[5]); sort2_desc(w[3], w[4]); sort2_desc(w[6], w[9]);
    sort2_desc(w[7], w[8]); sort2_desc(w[10], w[11]);
    // Layer 2
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[6]); sort2_desc(w[5], w[10]); sort2_desc(w[9], w[11]);
    // Layer 3
    sort2_desc(w[0], w[3]); sort2_desc(w[1], w[2]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[9], w[10]);
    // Layer 4
    sort2_desc(w[1], w[4]); sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[10]);
    // Layer 5
    sort2_desc(w[1], w[3]); sort2_desc(w[2], w[5]); sort2_desc(w[6], w[9]);
    // Layer 6
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[7]);
    // Layer 7
    sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]);
}

// ROCm/aiter EPT=12 DPX-3 / AMD v_med3_f32 SortedTop-6
// Verified record: AiterEPT_SortedTop6_12_dpx3_D5_I64.json (N=12, D=5, 15 Sort3 + 2 Sort2 = 64 DPX / 49 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top6_12_dpx3(T w[12]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]); sort3_desc(w[9], w[10], w[11]);
    // Layer 1
    sort3_desc(w[0], w[5], w[10]); sort3_desc(w[1], w[6], w[11]); sort3_desc(w[2], w[4], w[8]); sort3_desc(w[3], w[7], w[9]);
    // Layer 2
    sort3_desc(w[0], w[1], w[3]); sort3_desc(w[2], w[6], w[7]); sort3_desc(w[4], w[5], w[9]); sort3_desc(w[8], w[10], w[11]);
    // Layer 3
    sort2_desc(w[1], w[2]); sort3_desc(w[3], w[4], w[6]); sort3_desc(w[5], w[7], w[8]);
    // Layer 4
    sort3_desc(w[2], w[3], w[4]); sort2_desc(w[5], w[6]);
}

// ROCm/aiter EPT=12 2-CE SortedTop-8
// Verified record: AiterEPT_SortedTop8_12_2ce_D9_C39.json (N=12, D=9, 0 Sort3 + 39 Sort2 = 78 DPX / 78 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top8_12_2ce(T w[12]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[6]); sort2_desc(w[3], w[11]);
    sort2_desc(w[4], w[10]); sort2_desc(w[5], w[9]);
    // Layer 1
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[5]); sort2_desc(w[3], w[4]); sort2_desc(w[6], w[9]);
    sort2_desc(w[7], w[8]); sort2_desc(w[10], w[11]);
    // Layer 2
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[6]); sort2_desc(w[5], w[10]); sort2_desc(w[9], w[11]);
    // Layer 3
    sort2_desc(w[0], w[3]); sort2_desc(w[1], w[2]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[11]); sort2_desc(w[9], w[10]);
    // Layer 4
    sort2_desc(w[1], w[4]); sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[10]);
    // Layer 5
    sort2_desc(w[1], w[3]); sort2_desc(w[2], w[5]); sort2_desc(w[6], w[9]); sort2_desc(w[8], w[10]);
    // Layer 6
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]);
    // Layer 7
    sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[8]);
}

// ROCm/aiter EPT=12 DPX-3 / AMD v_med3_f32 SortedTop-8
// Verified record: AiterEPT_SortedTop8_12_dpx3_D5_I66.json (N=12, D=5, 15 Sort3 + 3 Sort2 = 66 DPX / 51 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top8_12_dpx3(T w[12]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]); sort3_desc(w[9], w[10], w[11]);
    // Layer 1
    sort3_desc(w[0], w[5], w[10]); sort3_desc(w[1], w[6], w[11]); sort3_desc(w[2], w[4], w[8]); sort3_desc(w[3], w[7], w[9]);
    // Layer 2
    sort3_desc(w[0], w[1], w[3]); sort3_desc(w[2], w[6], w[7]); sort3_desc(w[4], w[5], w[9]); sort3_desc(w[8], w[10], w[11]);
    // Layer 3
    sort2_desc(w[1], w[2]); sort3_desc(w[3], w[4], w[6]); sort3_desc(w[5], w[7], w[8]);
    // Layer 4
    sort3_desc(w[2], w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[9]);
}

// ROCm/aiter EPT=16 2-CE SortedTop-8
// Verified record: AiterEPT_SortedTop8_16_2ce_D10_C54.json (N=16, D=10, 0 Sort3 + 54 Sort2 = 108 DPX / 108 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top8_16_2ce(T w[16]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[11]); sort2_desc(w[9], w[10]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[9]); sort2_desc(w[3], w[4]);
    sort2_desc(w[6], w[13]); sort2_desc(w[8], w[14]); sort2_desc(w[10], w[15]); sort2_desc(w[11], w[12]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[8]);
    sort2_desc(w[7], w[9]); sort2_desc(w[10], w[11]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 3
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]); sort2_desc(w[12], w[14]); sort2_desc(w[13], w[15]);
    // Layer 4
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[12]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[10]); sort2_desc(w[9], w[11]); sort2_desc(w[13], w[14]);
    // Layer 5
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[6]); sort2_desc(w[5], w[8]); sort2_desc(w[7], w[10]);
    sort2_desc(w[9], w[13]);
    // Layer 6
    sort2_desc(w[2], w[4]); sort2_desc(w[3], w[6]); sort2_desc(w[9], w[12]);
    // Layer 7
    sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[9]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[8]);
    // Layer 9
    sort2_desc(w[6], w[7]);
}

// ROCm/aiter EPT=16 DPX-3 / AMD v_med3_f32 SortedTop-8
// Verified record: AiterEPT_SortedTop8_16_dpx3_D7_I100.json (N=16, D=7, 18 Sort3 + 14 Sort2 = 100 DPX / 82 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top8_16_dpx3(T w[16]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[8], w[9], w[10]);
    sort3_desc(w[11], w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort3_desc(w[1], w[4], w[6]); sort3_desc(w[2], w[5], w[7]); sort2_desc(w[8], w[11]);
    sort3_desc(w[9], w[12], w[14]); sort3_desc(w[10], w[13], w[15]);
    // Layer 2
    sort3_desc(w[2], w[3], w[4]); sort3_desc(w[10], w[11], w[12]);
    // Layer 3
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[4], w[5], w[6]); sort3_desc(w[8], w[9], w[10]); sort3_desc(w[12], w[13], w[14]);
    // Layer 4
    sort2_desc(w[2], w[13]); sort2_desc(w[5], w[10]); sort2_desc(w[0], w[15]); sort2_desc(w[3], w[12]);
    sort2_desc(w[6], w[9]); sort2_desc(w[1], w[14]); sort2_desc(w[4], w[11]); sort2_desc(w[7], w[8]);
    // Layer 5
    sort2_desc(w[2], w[5]); sort3_desc(w[0], w[3], w[6]); sort3_desc(w[1], w[4], w[7]);
    // Layer 6
    sort2_desc(w[0], w[1]); sort3_desc(w[2], w[3], w[4]); sort3_desc(w[5], w[6], w[7]);
}

// ROCm/aiter EPT=16 2-CE SortedTop-10
// Verified record: AiterEPT_SortedTop10_16_2ce_D10_C57.json (N=16, D=10, 0 Sort3 + 57 Sort2 = 114 DPX / 114 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top10_16_2ce(T w[16]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[11]); sort2_desc(w[9], w[10]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[9]); sort2_desc(w[3], w[4]);
    sort2_desc(w[6], w[13]); sort2_desc(w[8], w[14]); sort2_desc(w[10], w[15]); sort2_desc(w[11], w[12]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[8]);
    sort2_desc(w[7], w[9]); sort2_desc(w[10], w[11]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 3
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]); sort2_desc(w[12], w[14]); sort2_desc(w[13], w[15]);
    // Layer 4
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[12]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[10]); sort2_desc(w[9], w[11]); sort2_desc(w[13], w[14]);
    // Layer 5
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[6]); sort2_desc(w[5], w[8]); sort2_desc(w[7], w[10]);
    sort2_desc(w[9], w[13]);
    // Layer 6
    sort2_desc(w[2], w[4]); sort2_desc(w[3], w[6]); sort2_desc(w[9], w[12]);
    // Layer 7
    sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[9]); sort2_desc(w[10], w[12]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[8]); sort2_desc(w[9], w[10]);
    // Layer 9
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]);
}

// ROCm/aiter EPT=16 DPX-3 / AMD v_med3_f32 SortedTop-10
// Verified record: AiterEPT_SortedTop10_16_dpx3_D7_I106.json (N=16, D=7, 21 Sort3 + 11 Sort2 = 106 DPX / 85 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void aiter_ept_sorted_top10_16_dpx3(T w[16]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[8], w[9], w[10]);
    sort3_desc(w[11], w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort3_desc(w[1], w[4], w[6]); sort3_desc(w[2], w[5], w[7]); sort2_desc(w[8], w[11]);
    sort3_desc(w[9], w[12], w[14]); sort3_desc(w[10], w[13], w[15]);
    // Layer 2
    sort3_desc(w[2], w[3], w[4]); sort3_desc(w[10], w[11], w[12]);
    // Layer 3
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[4], w[5], w[6]); sort3_desc(w[8], w[9], w[10]); sort3_desc(w[12], w[13], w[14]);
    // Layer 4
    sort2_desc(w[0], w[10]); sort2_desc(w[1], w[9]); sort2_desc(w[2], w[8]); sort2_desc(w[4], w[15]);
    sort2_desc(w[5], w[14]); sort2_desc(w[6], w[13]); sort2_desc(w[7], w[12]);
    // Layer 5
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[6], w[10]); sort3_desc(w[4], w[7], w[9]); sort3_desc(w[5], w[8], w[11]);
    // Layer 6
    sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]); sort3_desc(w[9], w[10], w[11]);
}


// ============================================================================
// 3. 32-Bit Packed (BF16, idx) DPX-3 Kimi-K2 & Qwen3 Primitives (H100 Lesson!)
// ============================================================================
// Pass int32_t w[] packed via pack_bf16_kv_desc() to execute 100% in single-register
// 1-cycle __vimin3_s32/__vimax3_s32 + lop3.b32 0x96 (zero 64-bit KV swap fallback!).

// Kimi-K2 Exact Optimal D*=3 3x8->Top-8 (supports packed int32_t BF16-KV & KV)
// Verified record: KimiK2_Merge3x8_Top8_dpx3_D3.json (N=24, D=3, 13 Sort3 + 1 Sort2 = 54 DPX / 41 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void kimi_k2_merge_3x8_top8_dpx3(T w[24]) {
    // Layer 0
    sort3_desc(w[0], w[15], w[16]); sort3_desc(w[1], w[14], w[17]); sort3_desc(w[2], w[13], w[18]); sort3_desc(w[3], w[12], w[19]);
    sort3_desc(w[4], w[11], w[20]); sort3_desc(w[5], w[10], w[21]); sort3_desc(w[6], w[9], w[22]); sort3_desc(w[7], w[8], w[23]);
    // Layer 1
    sort3_desc(w[1], w[2], w[15]); sort3_desc(w[3], w[6], w[14]); sort3_desc(w[4], w[5], w[7]);
    // Layer 2
    sort2_desc(w[4], w[12]); sort3_desc(w[5], w[14], w[13]); sort3_desc(w[6], w[7], w[15]);
}

// Kimi-K2 Native D=5 3x8->SortedTop-8 (supports packed int32_t BF16-KV & KV)
// Verified record: KimiK2_Merge3x8_SortedTop8_dpx3_D5.json (N=24, D=5, 20 Sort3 + 3 Sort2 = 86 DPX / 66 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void kimi_k2_merge_3x8_sorted_top8_dpx3(T w[24]) {
    // Layer 0
    sort3_desc(w[0], w[15], w[16]); sort3_desc(w[1], w[14], w[17]); sort3_desc(w[2], w[13], w[18]); sort3_desc(w[3], w[12], w[19]);
    sort3_desc(w[4], w[11], w[20]); sort3_desc(w[5], w[10], w[21]); sort3_desc(w[6], w[9], w[22]); sort3_desc(w[7], w[8], w[23]);
    // Layer 1
    sort2_desc(w[1], w[5]); sort3_desc(w[0], w[2], w[7]); sort3_desc(w[3], w[6], w[14]); sort3_desc(w[15], w[13], w[12]);
    // Layer 2
    sort2_desc(w[14], w[13]); sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[5], w[15]); sort3_desc(w[4], w[6], w[7]);
    // Layer 3
    sort3_desc(w[0], w[4], w[5]); sort3_desc(w[1], w[3], w[13]); sort3_desc(w[2], w[6], w[12]); sort3_desc(w[7], w[15], w[14]);
    // Layer 4
    sort2_desc(w[0], w[1]); sort3_desc(w[2], w[3], w[4]); sort3_desc(w[5], w[6], w[7]);
}

// Qwen3-Next Exact Optimal D*=3 2x10->SortedTop-10 (supports packed int32_t BF16-KV & KV)
// Verified record: Qwen3_Merge2x10_SortedTop10_dpx3_D3.json (N=20, D=3, 9 Sort3 + 9 Sort2 = 54 DPX / 45 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void qwen3_merge_2x10_sorted_top10_dpx3(T w[20]) {
    // Layer 0
    sort2_desc(w[7], w[18]); sort2_desc(w[4], w[12]); sort2_desc(w[1], w[15]); sort2_desc(w[8], w[17]);
    sort2_desc(w[5], w[11]); sort2_desc(w[2], w[14]); sort3_desc(w[0], w[9], w[16]); sort3_desc(w[6], w[10], w[19]);
    sort2_desc(w[3], w[13]);
    // Layer 1
    sort2_desc(w[1], w[4]); sort3_desc(w[7], w[12], w[15]); sort2_desc(w[2], w[5]); sort3_desc(w[8], w[11], w[14]);
    sort3_desc(w[0], w[3], w[6]); sort3_desc(w[9], w[10], w[13]);
    // Layer 2
    sort3_desc(w[1], w[2], w[3]); sort3_desc(w[4], w[5], w[6]); sort3_desc(w[7], w[8], w[9]);
}


MOE_QUANT_EXT_DEV void kimi_k2_merge_3x8_top8_packed_bf16_dpx3(int32_t packed_kv[24]) {
    kimi_k2_merge_3x8_top8_dpx3<int32_t>(packed_kv);
}

MOE_QUANT_EXT_DEV void kimi_k2_merge_3x8_sorted_top8_packed_bf16_dpx3(int32_t packed_kv[24]) {
    kimi_k2_merge_3x8_sorted_top8_dpx3<int32_t>(packed_kv);
}

MOE_QUANT_EXT_DEV void qwen3_merge_2x10_sorted_top10_packed_bf16_dpx3(int32_t packed_kv[20]) {
    qwen3_merge_2x10_sorted_top10_dpx3<int32_t>(packed_kv);
}


// ============================================================================
// 4. DeepSeek-V2 (160=8x20), 128E Grouped (8x16), K=6 Flagship & 512->8 MoE
// ============================================================================

// DeepSeek-V2 Fused Top2_and_SortedTop6(20) DPX-3
// Verified record: DeepSeekV2_Top2_and_SortedTop6_20_dpx3_D8_I122.json (N=20, D=8, 22 Sort3 + 17 Sort2 = 122 DPX / 100 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_top2_and_sorted_top6_20_dpx3(T w[20]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[10], w[11], w[12]);
    sort3_desc(w[13], w[14], w[15]); sort2_desc(w[16], w[17]);
    // Layer 1
    sort2_desc(w[3], w[7]); sort3_desc(w[0], w[6], w[9]); sort3_desc(w[1], w[5], w[8]); sort2_desc(w[13], w[17]);
    sort3_desc(w[10], w[16], w[19]); sort3_desc(w[11], w[15], w[18]);
    // Layer 2
    sort3_desc(w[0], w[1], w[3]); sort3_desc(w[2], w[7], w[9]); sort3_desc(w[4], w[5], w[6]); sort3_desc(w[10], w[11], w[13]);
    sort3_desc(w[12], w[17], w[19]); sort3_desc(w[14], w[15], w[16]);
    // Layer 3
    sort2_desc(w[1], w[4]); sort2_desc(w[7], w[8]); sort3_desc(w[2], w[3], w[5]); sort2_desc(w[11], w[14]);
    sort2_desc(w[17], w[18]); sort3_desc(w[12], w[13], w[15]);
    // Layer 4
    sort3_desc(w[2], w[3], w[4]); sort2_desc(w[5], w[7]); sort3_desc(w[12], w[13], w[14]); sort3_desc(w[15], w[16], w[17]);
    // Layer 5
    sort2_desc(w[1], w[15]); sort2_desc(w[4], w[12]); sort2_desc(w[2], w[14]); sort2_desc(w[5], w[11]);
    sort2_desc(w[3], w[13]); sort2_desc(w[6], w[10]);
    // Layer 6
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[5]); sort3_desc(w[0], w[3], w[6]);
    // Layer 7
    sort3_desc(w[1], w[2], w[3]); sort3_desc(w[4], w[5], w[6]);
}

// DeepSeek-V2 Fused Top2_and_SortedTop6(20) 2-CE
// Verified record: DeepSeekV2_Top2_and_SortedTop6_20_2ce_D12_C71.json (N=20, D=12, 0 Sort3 + 71 Sort2 = 142 DPX / 142 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_top2_and_sorted_top6_20_2ce(T w[20]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[1], w[9]); sort2_desc(w[2], w[7]); sort2_desc(w[3], w[5]);
    sort2_desc(w[4], w[6]); sort2_desc(w[10], w[18]); sort2_desc(w[11], w[19]); sort2_desc(w[12], w[17]);
    sort2_desc(w[13], w[15]); sort2_desc(w[14], w[16]);
    // Layer 1
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[4]); sort2_desc(w[5], w[8]); sort2_desc(w[7], w[9]);
    sort2_desc(w[10], w[12]); sort2_desc(w[11], w[14]); sort2_desc(w[15], w[18]); sort2_desc(w[17], w[19]);
    // Layer 2
    sort2_desc(w[0], w[3]); sort2_desc(w[2], w[4]); sort2_desc(w[5], w[7]); sort2_desc(w[6], w[9]);
    sort2_desc(w[10], w[13]); sort2_desc(w[12], w[14]); sort2_desc(w[15], w[17]); sort2_desc(w[16], w[19]);
    // Layer 3
    sort2_desc(w[0], w[1]); sort2_desc(w[3], w[6]); sort2_desc(w[8], w[9]); sort2_desc(w[10], w[11]);
    sort2_desc(w[13], w[16]); sort2_desc(w[18], w[19]);
    // Layer 4
    sort2_desc(w[1], w[5]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[8]); sort2_desc(w[6], w[7]);
    sort2_desc(w[11], w[15]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[18]); sort2_desc(w[16], w[17]);
    // Layer 5
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[5]); sort2_desc(w[4], w[6]); sort2_desc(w[11], w[12]);
    sort2_desc(w[13], w[15]); sort2_desc(w[14], w[16]);
    // Layer 6
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[7]); sort2_desc(w[12], w[13]);
    sort2_desc(w[14], w[15]); sort2_desc(w[16], w[17]);
    // Layer 7
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[13], w[14]); sort2_desc(w[15], w[16]);
    // Layer 8
    sort2_desc(w[0], w[12]); sort2_desc(w[1], w[13]); sort2_desc(w[2], w[14]); sort2_desc(w[3], w[15]);
    // Layer 9
    sort2_desc(w[2], w[10]); sort2_desc(w[3], w[11]); sort2_desc(w[4], w[12]); sort2_desc(w[5], w[13]);
    // Layer 10
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    // Layer 11
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]); sort2_desc(w[5], w[10]);
}

// DeepSeek-V2 Exact Optimal D*=3 Top3(8) DPX-3
// Verified record: DeepSeekV2_Top3_8_dpx3_D3_I26.json (N=8, D=3, 6 Sort3 + 1 Sort2 = 26 DPX / 20 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_top3_8_dpx3(T w[8]) {
    // Layer 0
    sort3_desc(w[0], w[2], w[3]); sort3_desc(w[4], w[5], w[7]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort3_desc(w[1], w[2], w[6]); sort3_desc(w[3], w[4], w[7]);
    // Layer 2
    sort3_desc(w[0], w[2], w[3]); sort3_desc(w[1], w[4], w[5]);
}

// DeepSeek-V2 Exact Optimal D*=4 Top3(8) 2-CE
// Verified record: DeepSeekV2_Top3_8_2ce_D4_C14.json (N=8, D=4, 0 Sort3 + 14 Sort2 = 28 DPX / 28 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_top3_8_2ce(T w[8]) {
    // Layer 0
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[4]); sort2_desc(w[3], w[6]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort2_desc(w[1], w[4]); sort2_desc(w[2], w[7]); sort2_desc(w[5], w[6]);
    // Layer 2
    sort2_desc(w[0], w[7]); sort2_desc(w[1], w[2]); sort2_desc(w[3], w[5]);
    // Layer 3
    sort2_desc(w[0], w[4]); sort2_desc(w[1], w[5]); sort2_desc(w[2], w[3]);
}

// DeepSeek-V2 Exact Optimal D*=3 3x6->Top-6 DPX-3
// Verified record: DeepSeekV2_Merge3x6_Top6_dpx3_D3_I40.json (N=18, D=3, 9 Sort3 + 2 Sort2 = 40 DPX / 31 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_merge_3x6_top6_dpx3(T w[18]) {
    // Layer 0
    sort3_desc(w[0], w[11], w[12]); sort3_desc(w[1], w[10], w[13]); sort3_desc(w[2], w[9], w[14]); sort3_desc(w[3], w[8], w[15]);
    sort3_desc(w[4], w[7], w[16]); sort3_desc(w[5], w[6], w[17]);
    // Layer 1
    sort3_desc(w[2], w[10], w[11]); sort3_desc(w[3], w[4], w[5]);
    // Layer 2
    sort2_desc(w[4], w[11]); sort3_desc(w[1], w[5], w[10]); sort2_desc(w[3], w[9]);
}

// DeepSeek-V2 Exact Optimal D*=4 3x6->Top-6 2-CE
// Verified record: DeepSeekV2_Merge3x6_Top6_2ce_D4_C23.json (N=18, D=4, 0 Sort3 + 23 Sort2 = 46 DPX / 46 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_merge_3x6_top6_2ce(T w[18]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[10]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[17]);
    sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]); sort2_desc(w[8], w[16]); sort2_desc(w[9], w[12]);
    // Layer 1
    sort2_desc(w[1], w[14]); sort2_desc(w[2], w[5]); sort2_desc(w[3], w[4]); sort2_desc(w[8], w[13]);
    // Layer 2
    sort2_desc(w[0], w[11]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[14]); sort2_desc(w[3], w[13]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[9]);
    // Layer 3
    sort2_desc(w[0], w[12]); sort2_desc(w[1], w[13]); sort2_desc(w[3], w[14]); sort2_desc(w[4], w[9]);
    sort2_desc(w[5], w[6]);
}

// DeepSeek-V2 Native D=4 3x6->SortedTop-6 DPX-3
// Verified record: DeepSeekV2_Merge3x6_SortedTop6_dpx3_D4_I52.json (N=18, D=4, 12 Sort3 + 2 Sort2 = 52 DPX / 40 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_merge_3x6_sorted_top6_dpx3(T w[18]) {
    // Layer 0
    sort3_desc(w[0], w[11], w[12]); sort3_desc(w[1], w[10], w[13]); sort3_desc(w[2], w[9], w[14]); sort3_desc(w[3], w[8], w[15]);
    sort3_desc(w[4], w[7], w[16]); sort3_desc(w[5], w[6], w[17]);
    // Layer 1
    sort2_desc(w[3], w[11]); sort3_desc(w[0], w[5], w[10]); sort3_desc(w[1], w[2], w[4]); sort2_desc(w[6], w[9]);
    // Layer 2
    sort3_desc(w[2], w[3], w[5]); sort3_desc(w[6], w[10], w[11]);
    // Layer 3
    sort3_desc(w[1], w[2], w[3]); sort3_desc(w[4], w[5], w[6]);
}

// DeepSeek-V2 3x6->SortedTop-6 2-CE
// Verified record: DeepSeekV2_Merge3x6_SortedTop6_2ce_D6_C31.json (N=18, D=6, 0 Sort3 + 31 Sort2 = 62 DPX / 62 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_merge_3x6_sorted_top6_2ce(T w[18]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[12]); sort2_desc(w[3], w[9]);
    sort2_desc(w[4], w[6]); sort2_desc(w[5], w[14]); sort2_desc(w[8], w[15]); sort2_desc(w[10], w[17]);
    sort2_desc(w[11], w[16]);
    // Layer 1
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[5]); sort2_desc(w[3], w[13]); sort2_desc(w[4], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[12]); sort2_desc(w[9], w[10]);
    // Layer 2
    sort2_desc(w[0], w[9]); sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]);
    sort2_desc(w[11], w[13]);
    // Layer 3
    sort2_desc(w[0], w[3]); sort2_desc(w[2], w[8]); sort2_desc(w[4], w[5]); sort2_desc(w[9], w[11]);
    // Layer 4
    sort2_desc(w[2], w[3]); sort2_desc(w[4], w[8]); sort2_desc(w[5], w[9]);
    // Layer 5
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]); sort2_desc(w[5], w[8]);
}

// 128E Grouped Fused Top2_and_SortedTop8(16) DPX-3
// Verified record: MoE128E_Top2_and_SortedTop8_16_dpx3_D7_I100.json (N=16, D=7, 18 Sort3 + 14 Sort2 = 100 DPX / 82 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe128e_top2_and_sorted_top8_16_dpx3(T w[16]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[8], w[9], w[10]);
    sort3_desc(w[11], w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort3_desc(w[1], w[4], w[6]); sort3_desc(w[2], w[5], w[7]); sort2_desc(w[8], w[11]);
    sort3_desc(w[9], w[12], w[14]); sort3_desc(w[10], w[13], w[15]);
    // Layer 2
    sort3_desc(w[2], w[3], w[4]); sort3_desc(w[10], w[11], w[12]);
    // Layer 3
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[4], w[5], w[6]); sort3_desc(w[8], w[9], w[10]); sort3_desc(w[12], w[13], w[14]);
    // Layer 4
    sort2_desc(w[2], w[13]); sort2_desc(w[5], w[10]); sort2_desc(w[0], w[15]); sort2_desc(w[3], w[12]);
    sort2_desc(w[6], w[9]); sort2_desc(w[1], w[14]); sort2_desc(w[4], w[11]); sort2_desc(w[7], w[8]);
    // Layer 5
    sort2_desc(w[2], w[5]); sort3_desc(w[0], w[3], w[6]); sort3_desc(w[1], w[4], w[7]);
    // Layer 6
    sort2_desc(w[0], w[1]); sort3_desc(w[2], w[3], w[4]); sort3_desc(w[5], w[6], w[7]);
}

// 128E Grouped Fused Top2_and_SortedTop8(16) 2-CE
// Verified record: MoE128E_Top2_and_SortedTop8_16_2ce_D10_C54.json (N=16, D=10, 0 Sort3 + 54 Sort2 = 108 DPX / 108 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe128e_top2_and_sorted_top8_16_2ce(T w[16]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[11]); sort2_desc(w[9], w[10]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[9]); sort2_desc(w[3], w[4]);
    sort2_desc(w[6], w[13]); sort2_desc(w[8], w[14]); sort2_desc(w[10], w[15]); sort2_desc(w[11], w[12]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[8]);
    sort2_desc(w[7], w[9]); sort2_desc(w[10], w[11]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 3
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]); sort2_desc(w[12], w[14]); sort2_desc(w[13], w[15]);
    // Layer 4
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[12]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[10]); sort2_desc(w[9], w[11]); sort2_desc(w[13], w[14]);
    // Layer 5
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[6]); sort2_desc(w[5], w[8]); sort2_desc(w[7], w[10]);
    sort2_desc(w[9], w[13]);
    // Layer 6
    sort2_desc(w[2], w[4]); sort2_desc(w[3], w[6]); sort2_desc(w[9], w[12]);
    // Layer 7
    sort2_desc(w[3], w[5]); sort2_desc(w[6], w[8]); sort2_desc(w[7], w[9]);
    // Layer 8
    sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[8]);
    // Layer 9
    sort2_desc(w[6], w[7]);
}

// MoE K=6 Exact Optimal D*=3 2x6->SortedTop-6 DPX-3
// Verified record: MoE_K6_Merge2x6_SortedTop6_dpx3_D3_I26.json (N=12, D=3, 2 Sort3 + 9 Sort2 = 26 DPX / 24 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_merge_2x6_sorted_top6_dpx3(T w[12]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[3], w[11]); sort2_desc(w[1], w[7]); sort2_desc(w[4], w[10]);
    sort2_desc(w[2], w[6]); sort2_desc(w[5], w[9]);
    // Layer 1
    sort2_desc(w[3], w[8]); sort2_desc(w[4], w[7]); sort2_desc(w[5], w[6]);
    // Layer 2
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]);
}

// MoE K=6 Exact Optimal D*=4 2x6->SortedTop-6 2-CE
// Verified record: MoE_K6_Merge2x6_SortedTop6_2ce_D4_C15.json (N=12, D=4, 0 Sort3 + 15 Sort2 = 30 DPX / 30 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_merge_2x6_sorted_top6_2ce(T w[12]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[1], w[9]); sort2_desc(w[2], w[10]); sort2_desc(w[3], w[11]);
    // Layer 1
    sort2_desc(w[2], w[6]); sort2_desc(w[3], w[7]); sort2_desc(w[4], w[8]); sort2_desc(w[5], w[9]);
    // Layer 2
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    // Layer 3
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[4]); sort2_desc(w[5], w[6]);
}

// MoE K=6 4x6->Top-6 DPX-3
// Verified record: MoE_K6_Merge4x6_Top6_dpx3_D4_I64.json (N=24, D=4, 4 Sort3 + 24 Sort2 = 64 DPX / 60 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_merge_4x6_top6_dpx3(T w[24]) {
    // Layer 0
    sort2_desc(w[0], w[8]); sort2_desc(w[3], w[11]); sort2_desc(w[1], w[7]); sort2_desc(w[4], w[10]);
    sort2_desc(w[2], w[6]); sort2_desc(w[5], w[9]); sort2_desc(w[12], w[20]); sort2_desc(w[15], w[23]);
    sort2_desc(w[13], w[19]); sort2_desc(w[16], w[22]); sort2_desc(w[14], w[18]); sort2_desc(w[17], w[21]);
    // Layer 1
    sort2_desc(w[3], w[8]); sort2_desc(w[4], w[7]); sort2_desc(w[5], w[6]); sort2_desc(w[15], w[20]);
    sort2_desc(w[16], w[19]); sort2_desc(w[17], w[18]);
    // Layer 2
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort3_desc(w[12], w[13], w[14]); sort3_desc(w[15], w[16], w[17]);
    // Layer 3
    sort2_desc(w[0], w[17]); sort2_desc(w[1], w[16]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[13]); sort2_desc(w[5], w[12]);
}

// MoE K=6 4x6->SortedTop-6 DPX-3
// Verified record: MoE_K6_Merge4x6_SortedTop6_dpx3_D6_I78.json (N=24, D=6, 6 Sort3 + 27 Sort2 = 78 DPX / 72 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_merge_4x6_sorted_top6_dpx3(T w[24]) {
    static constexpr uint16_t kGates[33][4] = {
        {2,0,8,0}, {2,3,11,0}, {2,1,7,0}, {2,4,10,0}, {2,2,6,0}, {2,5,9,0},
        {2,12,20,0}, {2,15,23,0}, {2,13,19,0}, {2,16,22,0}, {2,14,18,0}, {2,17,21,0},
        {2,3,8,0}, {2,4,7,0}, {2,5,6,0}, {2,15,20,0}, {2,16,19,0}, {2,17,18,0},
        {3,0,1,2}, {3,3,4,5}, {3,12,13,14}, {3,15,16,17}, {2,0,14,0}, {2,3,17,0},
        {2,1,13,0}, {2,4,16,0}, {2,2,12,0}, {2,5,15,0}, {2,3,14,0}, {2,4,13,0},
        {2,5,12,0}, {3,0,1,2}, {3,3,4,5}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 33; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// DeepSeek-V2 Exact Optimal 4-shfl Warp-XOR Top3(8)
// Verified record: DeepSeekV2_Top3_8_warp_xor_D4.json (N=8, 4 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_top3_8_warp_xor(T& val, int lane) {
    static constexpr int kMasks[4] = {5, 1, 7, 4};
    static constexpr uint32_t kDirs[4] = {0x000000b8u, 0x00000056u, 0x00000071u, 0x0000000fu};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 4; ++s) {
        warp_xor_ce<8>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void deepseek_v2_top3_8_warp_xor_sim(T lanes[8]) {
    static constexpr int kMasks[4] = {5, 1, 7, 4};
    static constexpr uint32_t kDirs[4] = {0x000000b8u, 0x00000056u, 0x00000071u, 0x0000000fu};
    for (int s = 0; s < 4; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 8; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// 128E Grouped 8-shfl Warp-XOR Top2_and_Top8_Unord(16)
// Verified record: MoE128E_Top2_and_Top8_Unord_16_warp_xor_D8.json (N=16, 8 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void moe128e_top2_and_top8_unord_16_warp_xor(T& val, int lane) {
    static constexpr int kMasks[8] = {1, 2, 1, 4, 2, 1, 15, 6};
    static constexpr uint32_t kDirs[8] = {0x00009999u, 0x0000c3c3u, 0x0000a5a5u, 0x00000f0fu, 0x00003333u, 0x00005555u, 0x000000ffu, 0x00000f0fu};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 8; ++s) {
        warp_xor_ce<16>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void moe128e_top2_and_top8_unord_16_warp_xor_sim(T lanes[16]) {
    static constexpr int kMasks[8] = {1, 2, 1, 4, 2, 1, 15, 6};
    static constexpr uint32_t kDirs[8] = {0x00009999u, 0x0000c3c3u, 0x0000a5a5u, 0x00000f0fu, 0x00003333u, 0x00005555u, 0x000000ffu, 0x00000f0fu};
    for (int s = 0; s < 8; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 16; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// MoE K=6 13-shfl Warp-XOR Top6(32)
// Verified record: MoE_K6_Top6_32_warp_xor_D13.json (N=32, 13 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_top6_32_warp_xor(T& val, int lane) {
    static constexpr int kMasks[13] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2};
    static constexpr uint32_t kDirs[13] = {0x99999999u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 13; ++s) {
        warp_xor_ce<32>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_top6_32_warp_xor_sim(T lanes[32]) {
    static constexpr int kMasks[13] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2};
    static constexpr uint32_t kDirs[13] = {0x99999999u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u};
    for (int s = 0; s < 13; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 32; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// MoE K=6 14-shfl Warp-XOR SortedTop6(32)
// Verified record: MoE_K6_SortedTop6_32_warp_xor_D14.json (N=32, 14 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_sorted_top6_32_warp_xor(T& val, int lane) {
    static constexpr int kMasks[14] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1};
    static constexpr uint32_t kDirs[14] = {0x99999999u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 14; ++s) {
        warp_xor_ce<32>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_sorted_top6_32_warp_xor_sim(T lanes[32]) {
    static constexpr int kMasks[14] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1};
    static constexpr uint32_t kDirs[14] = {0x99999999u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u, 0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u};
    for (int s = 0; s < 14; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 32; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// MoE K=6 17-shfl Wave64 XOR Top6(64)
// Verified record: MoE_K6_Top6_64_wave64_D17.json (N=64, 17 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_top6_64_wave64_xor(T& val, int lane) {
    static constexpr int kMasks[17] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1, 39, 4, 2};
    static constexpr uint64_t kDirs[17] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 17; ++s) {
        wave64_xor_ce(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_top6_64_wave64_xor_sim(T lanes[64]) {
    static constexpr int kMasks[17] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1, 39, 4, 2};
    static constexpr uint64_t kDirs[17] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL};
    for (int s = 0; s < 17; ++s) {
        int m = kMasks[s]; uint64_t dm = kDirs[s];
        for (int i = 0; i < 64; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1ULL) sort2_desc(lanes[i], lanes[j]);
                else                  sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// MoE K=6 18-shfl Wave64 XOR SortedTop6(64)
// Verified record: MoE_K6_SortedTop6_64_wave64_D18.json (N=64, 18 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_sorted_top6_64_wave64_xor(T& val, int lane) {
    static constexpr int kMasks[18] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1, 39, 4, 2, 1};
    static constexpr uint64_t kDirs[18] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 18; ++s) {
        wave64_xor_ce(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_sorted_top6_64_wave64_xor_sim(T lanes[64]) {
    static constexpr int kMasks[18] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1, 39, 4, 2, 1};
    static constexpr uint64_t kDirs[18] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    for (int s = 0; s < 18; ++s) {
        int m = kMasks[s]; uint64_t dm = kDirs[s];
        for (int i = 0; i < 64; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1ULL) sort2_desc(lanes[i], lanes[j]);
                else                  sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// MoE K=6 SortedTop6(32) DPX-3
// Verified record: MoE_K6_SortedTop6_32_dpx3_D10_I214.json (N=32, D=10, 40 Sort3 + 27 Sort2 = 214 DPX / 174 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_k6_sorted_top6_32_dpx3(T w[32]) {
    static constexpr uint16_t kGates[67][4] = {
        {3,0,1,2}, {3,3,4,5}, {2,6,7,0}, {3,8,9,10}, {3,11,12,13}, {2,14,15,0},
        {3,16,17,18}, {3,19,20,21}, {2,22,23,0}, {3,24,25,26}, {3,27,28,29}, {2,30,31,0},
        {2,0,3,0}, {3,1,4,6}, {3,2,5,7}, {2,8,11,0}, {3,9,12,14}, {3,10,13,15},
        {2,16,19,0}, {3,17,20,22}, {3,18,21,23}, {2,24,27,0}, {3,25,28,30}, {3,26,29,31},
        {3,2,3,4}, {3,10,11,12}, {3,18,19,20}, {3,26,27,28}, {3,0,1,2}, {3,4,5,6},
        {3,8,9,10}, {3,12,13,14}, {3,16,17,18}, {3,20,21,22}, {3,24,25,26}, {3,28,29,30},
        {2,0,10,0}, {2,1,9,0}, {2,2,8,0}, {2,6,13,0}, {2,7,12,0}, {2,16,26,0},
        {2,17,25,0}, {2,18,24,0}, {2,22,29,0}, {2,23,28,0}, {3,0,1,2}, {3,3,6,10},
        {3,4,7,9}, {3,5,8,11}, {3,16,17,18}, {3,19,22,26}, {3,20,23,25}, {3,21,24,27},
        {3,3,4,5}, {3,19,20,21}, {2,0,18,0}, {2,3,21,0}, {2,1,17,0}, {2,4,20,0},
        {2,2,16,0}, {2,5,19,0}, {2,3,18,0}, {2,4,17,0}, {2,5,16,0}, {3,0,1,2},
        {3,3,4,5}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 67; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}


// ----------------------------------------------------------------------------
// Drop-In End-to-End DeepSeek-V2 (160 = 8x20 -> Top-3g -> Top-6) Router
// ----------------------------------------------------------------------------
// Stage 1: For each of 8 groups (20 experts), run fused Top2_and_SortedTop6(20) (D=8 DPX-3)
//          -> group score = top0 + top1 (or top0 for M=1 mode), survivors = w[0..5]
// Stage 2: Exact-optimal D*=3 Top3(8) selects the 3 winning groups!
// Stage 3: Exact D*=3 (unordered) or D=4 (sorted) Merge3x6 produces global Top-6!
template <bool SORTED_OUTPUT = true>
MOE_QUANT_EXT_DEV void deepseek_v2_route_160_f32(
    const float scores[160],
    uint32_t out_ids[6],
    float out_vals[6]
) {
    KV grp_top6[8][6];
    KV grp_score[8];
    MOE_QUANT_EXT_UNROLL
    for (int g = 0; g < 8; ++g) {
        KV w[20];
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 20; ++i) w[i] = {scores[g * 20 + i], static_cast<uint32_t>(g * 20 + i)};
        deepseek_v2_top2_and_sorted_top6_20_dpx3(w);
        // DeepSeek-V2 group score = sum of top-2 expert affinities in the group
        grp_score[g] = {w[0].val + w[1].val, static_cast<uint32_t>(g)};
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 6; ++i) grp_top6[g][i] = w[i];
    }
    deepseek_v2_top3_8_dpx3(grp_score);
    KV cand[18];
    MOE_QUANT_EXT_UNROLL
    for (int r = 0; r < 3; ++r) {
        uint32_t gid = grp_score[r].idx;
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 6; ++i) cand[r * 6 + i] = grp_top6[gid][i];
    }
    if constexpr (SORTED_OUTPUT) deepseek_v2_merge_3x6_sorted_top6_dpx3(cand);
    else                         deepseek_v2_merge_3x6_top6_dpx3(cand);
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 6; ++i) {
        out_ids[i]  = cand[i].idx;
        out_vals[i] = cand[i].val;
    }
}

// Single-Register Packed 32-bit (BF16, idx) DPX-3 DeepSeek-V2 160-Expert Router!
// Runs Top2_and_SortedTop6(20) and Merge3x6 100% in 1-cycle __vimin3_s32/__vimax3_s32!
template <bool SORTED_OUTPUT = true>
MOE_QUANT_EXT_DEV void deepseek_v2_route_160_packed_bf16_dpx3(
    const uint16_t bf16_scores[160],
    uint16_t out_ids[6],
    uint16_t out_bf16[6]
) {
    int32_t grp_top6[8][6];
    KV grp_score[8];
    MOE_QUANT_EXT_UNROLL
    for (int g = 0; g < 8; ++g) {
        int32_t w[20];
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 20; ++i) {
            w[i] = pack_bf16_kv_desc(bf16_scores[g * 20 + i], static_cast<uint16_t>(g * 20 + i));
        }
        deepseek_v2_top2_and_sorted_top6_20_dpx3<int32_t>(w);
        float s0 = bf16_bits_to_float(unpack_bf16_kv_bits(w[0]));
        float s1 = bf16_bits_to_float(unpack_bf16_kv_bits(w[1]));
        grp_score[g] = {s0 + s1, static_cast<uint32_t>(g)};
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 6; ++i) grp_top6[g][i] = w[i];
    }
    deepseek_v2_top3_8_dpx3(grp_score);
    int32_t cand[18];
    MOE_QUANT_EXT_UNROLL
    for (int r = 0; r < 3; ++r) {
        uint32_t gid = grp_score[r].idx;
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 6; ++i) cand[r * 6 + i] = grp_top6[gid][i];
    }
    if constexpr (SORTED_OUTPUT) deepseek_v2_merge_3x6_sorted_top6_dpx3<int32_t>(cand);
    else                         deepseek_v2_merge_3x6_top6_dpx3<int32_t>(cand);
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 6; ++i) {
        out_ids[i]  = unpack_bf16_kv_idx(cand[i]);
        out_bf16[i] = unpack_bf16_kv_bits(cand[i]);
    }
}

// Native 384 = 3x128 -> Top-6 / SortedTop-6 Router (ZERO padding to 512!)
template <typename T, bool SORTED_OUTPUT = true>
MOE_QUANT_EXT_DEV void moe_k6_route_384_dpx3(const T in[384], T out_top6[6]) {
    T sub3[18];
    MOE_QUANT_EXT_UNROLL
    for (int blk = 0; blk < 3; ++blk) {
        T g4[24];
        MOE_QUANT_EXT_UNROLL
        for (int q = 0; q < 4; ++q) {
            T chunk[32];
            MOE_QUANT_EXT_UNROLL
            for (int i = 0; i < 32; ++i) chunk[i] = in[blk * 128 + q * 32 + i];
            moe_k6_sorted_top6_32_dpx3(chunk);
            MOE_QUANT_EXT_UNROLL
            for (int i = 0; i < 6; ++i) g4[q * 6 + i] = chunk[i];
        }
        moe_k6_merge_4x6_sorted_top6_dpx3(g4);
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 6; ++i) sub3[blk * 6 + i] = g4[i];
    }
    if constexpr (SORTED_OUTPUT) deepseek_v2_merge_3x6_sorted_top6_dpx3(sub3);
    else                         deepseek_v2_merge_3x6_top6_dpx3(sub3);
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 6; ++i) out_top6[i] = sub3[i];
}


// ============================================================================
// 5. DeepSeek-V3.2 DSA Larger K = 128 (Exact Optimal D*=6 Merge2x128 & 2048/4096)
// ============================================================================

// DeepSeek-V3.2 DSA Exact Information-Theoretic Optimal D*=6 2x128->SortedTop-128
// Verified record: DSA_Merge2x128_SortedTop128_dpx3_D6.json (N=256, D=6, 149 Sort3 + 203 Sort2 = 1002 DPX / 853 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void dsa_merge_2x128_sorted_top128_dpx3(T w[256]) {
    static constexpr uint16_t kGates[352][4] = {
        {2,47,208,0}, {2,74,181,0}, {2,20,154,0}, {2,101,235,0}, {2,56,199,0}, {2,2,172,0},
        {2,83,253,0}, {2,29,145,0}, {2,110,226,0}, {2,65,190,0}, {2,11,163,0}, {2,92,244,0},
        {2,38,136,0}, {2,119,217,0}, {2,50,205,0}, {2,77,178,0}, {2,23,151,0}, {2,104,232,0},
        {2,59,196,0}, {2,5,169,0}, {2,86,250,0}, {2,32,142,0}, {2,113,223,0}, {2,68,187,0},
        {2,14,160,0}, {2,95,241,0}, {2,41,133,0}, {2,122,214,0}, {2,53,202,0}, {2,80,175,0},
        {2,26,148,0}, {2,107,229,0}, {2,62,193,0}, {2,8,166,0}, {2,89,247,0}, {2,35,139,0},
        {2,116,220,0}, {2,71,184,0}, {2,17,157,0}, {2,98,238,0}, {2,44,130,0}, {2,125,211,0},
        {2,48,207,0}, {2,75,180,0}, {2,21,153,0}, {2,102,234,0}, {2,57,198,0}, {2,3,171,0},
        {2,84,252,0}, {2,30,144,0}, {2,111,225,0}, {2,66,189,0}, {2,12,162,0}, {2,93,243,0},
        {2,39,135,0}, {2,120,216,0}, {2,51,204,0}, {2,78,177,0}, {2,24,150,0}, {2,105,231,0},
        {2,60,195,0}, {2,6,168,0}, {2,87,249,0}, {2,33,141,0}, {2,114,222,0}, {2,69,186,0},
        {2,15,159,0}, {2,96,240,0}, {2,42,132,0}, {2,123,213,0}, {2,54,201,0}, {2,0,174,0},
        {2,81,255,0}, {2,27,147,0}, {2,108,228,0}, {2,63,192,0}, {2,9,165,0}, {2,90,246,0},
        {2,36,138,0}, {2,117,219,0}, {2,72,183,0}, {2,18,156,0}, {2,99,237,0}, {2,45,129,0},
        {2,126,210,0}, {2,49,206,0}, {2,76,179,0}, {2,22,152,0}, {2,103,233,0}, {2,58,197,0},
        {2,4,170,0}, {2,85,251,0}, {2,31,143,0}, {2,112,224,0}, {2,67,188,0}, {2,13,161,0},
        {2,94,242,0}, {2,40,134,0}, {2,121,215,0}, {2,52,203,0}, {2,79,176,0}, {2,25,149,0},
        {2,106,230,0}, {2,61,194,0}, {2,7,167,0}, {2,88,248,0}, {2,34,140,0}, {2,115,221,0},
        {2,70,185,0}, {2,16,158,0}, {2,97,239,0}, {2,43,131,0}, {2,124,212,0}, {2,55,200,0},
        {2,1,173,0}, {2,82,254,0}, {2,28,146,0}, {2,109,227,0}, {2,64,191,0}, {2,10,164,0},
        {2,91,245,0}, {2,37,137,0}, {2,118,218,0}, {2,73,182,0}, {2,19,155,0}, {2,100,236,0},
        {2,46,128,0}, {2,127,209,0}, {2,101,154,0}, {2,83,172,0}, {2,110,145,0}, {2,92,163,0},
        {2,119,136,0}, {2,104,151,0}, {2,86,169,0}, {2,113,142,0}, {2,95,160,0}, {2,122,133,0},
        {2,107,148,0}, {2,89,166,0}, {2,116,139,0}, {2,98,157,0}, {2,125,130,0}, {2,102,153,0},
        {2,84,171,0}, {2,111,144,0}, {2,93,162,0}, {2,120,135,0}, {2,105,150,0}, {2,87,168,0},
        {2,114,141,0}, {2,96,159,0}, {2,123,132,0}, {2,81,174,0}, {2,108,147,0}, {2,90,165,0},
        {2,117,138,0}, {2,99,156,0}, {2,126,129,0}, {2,103,152,0}, {2,85,170,0}, {2,112,143,0},
        {2,94,161,0}, {2,121,134,0}, {2,106,149,0}, {2,88,167,0}, {2,115,140,0}, {2,97,158,0},
        {2,124,131,0}, {2,82,173,0}, {2,109,146,0}, {2,91,164,0}, {2,118,137,0}, {2,100,155,0},
        {2,127,128,0}, {3,47,74,101}, {2,2,29,0}, {3,56,83,110}, {2,11,38,0}, {3,65,92,119},
        {3,50,77,104}, {2,5,32,0}, {3,59,86,113}, {2,14,41,0}, {3,68,95,122}, {3,53,80,107},
        {2,8,35,0}, {3,62,89,116}, {2,17,44,0}, {3,71,98,125}, {3,48,75,102}, {2,3,30,0},
        {3,57,84,111}, {2,12,39,0}, {3,66,93,120}, {3,51,78,105}, {2,6,33,0}, {3,60,87,114},
        {2,15,42,0}, {3,69,96,123}, {2,0,27,0}, {3,54,81,108}, {2,9,36,0}, {3,63,90,117},
        {2,18,45,0}, {3,72,99,126}, {3,49,76,103}, {2,4,31,0}, {3,58,85,112}, {2,13,40,0},
        {3,67,94,121}, {3,52,79,106}, {2,7,34,0}, {3,61,88,115}, {2,16,43,0}, {3,70,97,124},
        {2,1,28,0}, {3,55,82,109}, {2,10,37,0}, {3,64,91,118}, {2,19,46,0}, {3,73,100,127},
        {2,2,11,0}, {3,20,29,38}, {3,47,56,65}, {3,74,83,92}, {3,101,110,119}, {2,5,14,0},
        {3,23,32,41}, {3,50,59,68}, {3,77,86,95}, {3,104,113,122}, {2,8,17,0}, {3,26,35,44},
        {3,53,62,71}, {3,80,89,98}, {3,107,116,125}, {2,3,12,0}, {3,21,30,39}, {3,48,57,66},
        {3,75,84,93}, {3,102,111,120}, {2,6,15,0}, {3,24,33,42}, {3,51,60,69}, {3,78,87,96},
        {3,105,114,123}, {3,0,9,18}, {3,27,36,45}, {3,54,63,72}, {3,81,90,99}, {3,108,117,126},
        {2,4,13,0}, {3,22,31,40}, {3,49,58,67}, {3,76,85,94}, {3,103,112,121}, {2,7,16,0},
        {3,25,34,43}, {3,52,61,70}, {3,79,88,97}, {3,106,115,124}, {3,1,10,19}, {3,28,37,46},
        {3,55,64,73}, {3,82,91,100}, {3,109,118,127}, {3,2,5,8}, {3,11,14,17}, {3,20,23,26},
        {3,29,32,35}, {3,38,41,44}, {3,47,50,53}, {3,56,59,62}, {3,65,68,71}, {3,74,77,80},
        {3,83,86,89}, {3,92,95,98}, {3,101,104,107}, {3,110,113,116}, {3,119,122,125}, {3,3,6,9},
        {3,12,15,18}, {3,21,24,27}, {3,30,33,36}, {3,39,42,45}, {3,48,51,54}, {3,57,60,63},
        {3,66,69,72}, {3,75,78,81}, {3,84,87,90}, {3,93,96,99}, {3,102,105,108}, {3,111,114,117},
        {3,120,123,126}, {3,4,7,10}, {3,13,16,19}, {3,22,25,28}, {3,31,34,37}, {3,40,43,46},
        {3,49,52,55}, {3,58,61,64}, {3,67,70,73}, {3,76,79,82}, {3,85,88,91}, {3,94,97,100},
        {3,103,106,109}, {3,112,115,118}, {3,121,124,127}, {2,0,1,0}, {3,2,3,4}, {3,5,6,7},
        {3,8,9,10}, {3,11,12,13}, {3,14,15,16}, {3,17,18,19}, {3,20,21,22}, {3,23,24,25},
        {3,26,27,28}, {3,29,30,31}, {3,32,33,34}, {3,35,36,37}, {3,38,39,40}, {3,41,42,43},
        {3,44,45,46}, {3,47,48,49}, {3,50,51,52}, {3,53,54,55}, {3,56,57,58}, {3,59,60,61},
        {3,62,63,64}, {3,65,66,67}, {3,68,69,70}, {3,71,72,73}, {3,74,75,76}, {3,77,78,79},
        {3,80,81,82}, {3,83,84,85}, {3,86,87,88}, {3,89,90,91}, {3,92,93,94}, {3,95,96,97},
        {3,98,99,100}, {3,101,102,103}, {3,104,105,106}, {3,107,108,109}, {3,110,111,112}, {3,113,114,115},
        {3,116,117,118}, {3,119,120,121}, {3,122,123,124}, {3,125,126,127}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 352; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// DeepSeek-V3.2 DSA Leaf & Page-ID Sort(128) DPX-3 (D=20)
// Verified record: Sort_128_D20_I2770.json (N=128, D=20, 553 Sort3 + 279 Sort2 = 2770 DPX / 2217 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void dsa_sort128_dpx3(T w[128]) {
    static constexpr uint16_t kGates[832][4] = {
        {3,0,1,2}, {3,3,4,5}, {2,6,7,0}, {3,8,9,10}, {3,11,12,13}, {2,14,15,0},
        {3,16,17,18}, {3,19,20,21}, {2,22,23,0}, {3,24,25,26}, {3,27,28,29}, {2,30,31,0},
        {3,32,33,34}, {3,35,36,37}, {2,38,39,0}, {3,40,41,42}, {3,43,44,45}, {2,46,47,0},
        {3,48,49,50}, {3,51,52,53}, {2,54,55,0}, {3,56,57,58}, {3,59,60,61}, {2,62,63,0},
        {3,64,65,66}, {3,67,68,69}, {2,70,71,0}, {3,72,73,74}, {3,75,76,77}, {2,78,79,0},
        {3,80,81,82}, {3,83,84,85}, {2,86,87,0}, {3,88,89,90}, {3,91,92,93}, {2,94,95,0},
        {3,96,97,98}, {3,99,100,101}, {2,102,103,0}, {3,104,105,106}, {3,107,108,109}, {2,110,111,0},
        {3,112,113,114}, {3,115,116,117}, {2,118,119,0}, {3,120,121,122}, {3,123,124,125}, {2,126,127,0},
        {2,0,3,0}, {3,1,4,6}, {3,2,5,7}, {2,8,11,0}, {3,9,12,14}, {3,10,13,15},
        {2,16,19,0}, {3,17,20,22}, {3,18,21,23}, {2,24,27,0}, {3,25,28,30}, {3,26,29,31},
        {2,32,35,0}, {3,33,36,38}, {3,34,37,39}, {2,40,43,0}, {3,41,44,46}, {3,42,45,47},
        {2,48,51,0}, {3,49,52,54}, {3,50,53,55}, {2,56,59,0}, {3,57,60,62}, {3,58,61,63},
        {2,64,67,0}, {3,65,68,70}, {3,66,69,71}, {2,72,75,0}, {3,73,76,78}, {3,74,77,79},
        {2,80,83,0}, {3,81,84,86}, {3,82,85,87}, {2,88,91,0}, {3,89,92,94}, {3,90,93,95},
        {2,96,99,0}, {3,97,100,102}, {3,98,101,103}, {2,104,107,0}, {3,105,108,110}, {3,106,109,111},
        {2,112,115,0}, {3,113,116,118}, {3,114,117,119}, {2,120,123,0}, {3,121,124,126}, {3,122,125,127},
        {3,2,3,4}, {3,10,11,12}, {3,18,19,20}, {3,26,27,28}, {3,34,35,36}, {3,42,43,44},
        {3,50,51,52}, {3,58,59,60}, {3,66,67,68}, {3,74,75,76}, {3,82,83,84}, {3,90,91,92},
        {3,98,99,100}, {3,106,107,108}, {3,114,115,116}, {3,122,123,124}, {3,0,1,2}, {3,4,5,6},
        {3,8,9,10}, {3,12,13,14}, {3,16,17,18}, {3,20,21,22}, {3,24,25,26}, {3,28,29,30},
        {3,32,33,34}, {3,36,37,38}, {3,40,41,42}, {3,44,45,46}, {3,48,49,50}, {3,52,53,54},
        {3,56,57,58}, {3,60,61,62}, {3,64,65,66}, {3,68,69,70}, {3,72,73,74}, {3,76,77,78},
        {3,80,81,82}, {3,84,85,86}, {3,88,89,90}, {3,92,93,94}, {3,96,97,98}, {3,100,101,102},
        {3,104,105,106}, {3,108,109,110}, {3,112,113,114}, {3,116,117,118}, {3,120,121,122}, {3,124,125,126},
        {2,0,10,0}, {2,1,9,0}, {2,2,8,0}, {2,4,15,0}, {2,5,14,0}, {2,6,13,0},
        {2,7,12,0}, {2,16,26,0}, {2,17,25,0}, {2,18,24,0}, {2,20,31,0}, {2,21,30,0},
        {2,22,29,0}, {2,23,28,0}, {2,32,42,0}, {2,33,41,0}, {2,34,40,0}, {2,36,47,0},
        {2,37,46,0}, {2,38,45,0}, {2,39,44,0}, {2,48,58,0}, {2,49,57,0}, {2,50,56,0},
        {2,52,63,0}, {2,53,62,0}, {2,54,61,0}, {2,55,60,0}, {2,64,74,0}, {2,65,73,0},
        {2,66,72,0}, {2,68,79,0}, {2,69,78,0}, {2,70,77,0}, {2,71,76,0}, {2,80,90,0},
        {2,81,89,0}, {2,82,88,0}, {2,84,95,0}, {2,85,94,0}, {2,86,93,0}, {2,87,92,0},
        {2,96,106,0}, {2,97,105,0}, {2,98,104,0}, {2,100,111,0}, {2,101,110,0}, {2,102,109,0},
        {2,103,108,0}, {2,112,122,0}, {2,113,121,0}, {2,114,120,0}, {2,116,127,0}, {2,117,126,0},
        {2,118,125,0}, {2,119,124,0}, {3,0,1,2}, {3,3,6,10}, {3,4,7,9}, {3,5,8,11},
        {2,12,15,0}, {3,16,17,18}, {3,19,22,26}, {3,20,23,25}, {3,21,24,27}, {2,28,31,0},
        {3,32,33,34}, {3,35,38,42}, {3,36,39,41}, {3,37,40,43}, {2,44,47,0}, {3,48,49,50},
        {3,51,54,58}, {3,52,55,57}, {3,53,56,59}, {2,60,63,0}, {3,64,65,66}, {3,67,70,74},
        {3,68,71,73}, {3,69,72,75}, {2,76,79,0}, {3,80,81,82}, {3,83,86,90}, {3,84,87,89},
        {3,85,88,91}, {2,92,95,0}, {3,96,97,98}, {3,99,102,106}, {3,100,103,105}, {3,101,104,107},
        {2,108,111,0}, {3,112,113,114}, {3,115,118,122}, {3,116,119,121}, {3,117,120,123}, {2,124,127,0},
        {3,3,4,5}, {3,6,7,8}, {3,9,10,11}, {3,12,13,14}, {3,19,20,21}, {3,22,23,24},
        {3,25,26,27}, {3,28,29,30}, {3,35,36,37}, {3,38,39,40}, {3,41,42,43}, {3,44,45,46},
        {3,51,52,53}, {3,54,55,56}, {3,57,58,59}, {3,60,61,62}, {3,67,68,69}, {3,70,71,72},
        {3,73,74,75}, {3,76,77,78}, {3,83,84,85}, {3,86,87,88}, {3,89,90,91}, {3,92,93,94},
        {3,99,100,101}, {3,102,103,104}, {3,105,106,107}, {3,108,109,110}, {3,115,116,117}, {3,118,119,120},
        {3,121,122,123}, {3,124,125,126}, {2,15,30,0}, {2,12,24,0}, {2,6,21,0}, {2,0,18,0},
        {2,7,17,0}, {2,13,29,0}, {3,1,10,23}, {2,2,16,0}, {2,8,19,0}, {2,11,25,0},
        {2,14,31,0}, {2,47,62,0}, {2,44,56,0}, {2,38,53,0}, {2,32,50,0}, {2,39,49,0},
        {2,45,61,0}, {3,33,42,55}, {2,34,48,0}, {2,40,51,0}, {2,43,57,0}, {2,46,63,0},
        {2,79,94,0}, {2,76,88,0}, {2,70,85,0}, {2,64,82,0}, {2,71,81,0}, {2,77,93,0},
        {3,65,74,87}, {2,66,80,0}, {2,72,83,0}, {2,75,89,0}, {2,78,95,0}, {2,111,126,0},
        {2,108,120,0}, {2,102,117,0}, {2,96,114,0}, {2,103,113,0}, {2,109,125,0}, {3,97,106,119},
        {2,98,112,0}, {2,104,115,0}, {2,107,121,0}, {2,110,127,0}, {2,15,21,0}, {2,3,12,0},
        {3,9,18,27}, {2,1,7,0}, {2,17,26,0}, {3,4,13,20}, {2,11,16,0}, {2,19,28,0},
        {3,5,14,22}, {2,47,53,0}, {2,35,44,0}, {3,41,50,59}, {2,33,39,0}, {2,49,58,0},
        {3,36,45,52}, {2,43,48,0}, {2,51,60,0}, {3,37,46,54}, {2,79,85,0}, {2,67,76,0},
        {3,73,82,91}, {2,65,71,0}, {2,81,90,0}, {3,68,77,84}, {2,75,80,0}, {2,83,92,0},
        {3,69,78,86}, {2,111,117,0}, {2,99,108,0}, {3,105,114,123}, {2,97,103,0}, {2,113,122,0},
        {3,100,109,116}, {2,107,112,0}, {2,115,124,0}, {3,101,110,118}, {3,21,24,27}, {3,12,15,18},
        {3,3,6,9}, {2,4,7,0}, {3,10,13,17}, {3,20,23,26}, {3,5,8,11}, {3,14,16,19},
        {3,22,25,28}, {3,53,56,59}, {3,44,47,50}, {3,35,38,41}, {2,36,39,0}, {3,42,45,49},
        {3,52,55,58}, {3,37,40,43}, {3,46,48,51}, {3,54,57,60}, {3,85,88,91}, {3,76,79,82},
        {3,67,70,73}, {2,68,71,0}, {3,74,77,81}, {3,84,87,90}, {3,69,72,75}, {3,78,80,83},
        {3,86,89,92}, {3,117,120,123}, {3,108,111,114}, {3,99,102,105}, {2,100,103,0}, {3,106,109,113},
        {3,116,119,122}, {3,101,104,107}, {3,110,112,115}, {3,118,121,124}, {3,0,1,2}, {3,3,4,5},
        {3,6,7,8}, {3,9,10,11}, {3,12,13,14}, {3,15,16,17}, {3,18,19,20}, {3,21,22,23},
        {3,24,25,26}, {3,27,28,29}, {2,30,31,0}, {3,32,33,34}, {3,35,36,37}, {3,38,39,40},
        {3,41,42,43}, {3,44,45,46}, {3,47,48,49}, {3,50,51,52}, {3,53,54,55}, {3,56,57,58},
        {3,59,60,61}, {2,62,63,0}, {3,64,65,66}, {3,67,68,69}, {3,70,71,72}, {3,73,74,75},
        {3,76,77,78}, {3,79,80,81}, {3,82,83,84}, {3,85,86,87}, {3,88,89,90}, {3,91,92,93},
        {2,94,95,0}, {3,96,97,98}, {3,99,100,101}, {3,102,103,104}, {3,105,106,107}, {3,108,109,110},
        {3,111,112,113}, {3,114,115,116}, {3,117,118,119}, {3,120,121,122}, {3,123,124,125}, {2,126,127,0},
        {3,0,27,58}, {2,9,49,0}, {2,18,40,0}, {3,3,30,55}, {2,12,46,0}, {2,21,37,0},
        {2,6,52,0}, {2,15,43,0}, {3,24,34,61}, {3,1,28,57}, {2,10,48,0}, {2,19,39,0},
        {3,4,31,54}, {2,13,45,0}, {3,22,36,63}, {2,7,51,0}, {2,16,42,0}, {3,25,33,60},
        {3,2,29,56}, {2,11,47,0}, {2,20,38,0}, {2,5,53,0}, {2,14,44,0}, {3,23,35,62},
        {2,8,50,0}, {2,17,41,0}, {3,26,32,59}, {3,64,91,122}, {2,73,113,0}, {2,82,104,0},
        {3,67,94,119}, {2,76,110,0}, {2,85,101,0}, {2,70,116,0}, {2,79,107,0}, {3,88,98,125},
        {3,65,92,121}, {2,74,112,0}, {2,83,103,0}, {3,68,95,118}, {2,77,109,0}, {3,86,100,127},
        {2,71,115,0}, {2,80,106,0}, {3,89,97,124}, {3,66,93,120}, {2,75,111,0}, {2,84,102,0},
        {2,69,117,0}, {2,78,108,0}, {3,87,99,126}, {2,72,114,0}, {2,81,105,0}, {3,90,96,123},
        {3,0,9,18}, {3,27,40,49}, {3,3,12,21}, {3,30,37,46}, {3,6,15,24}, {3,34,43,52},
        {3,1,10,19}, {3,28,39,48}, {3,4,13,22}, {3,31,36,45}, {2,54,63,0}, {3,7,16,25},
        {3,33,42,51}, {3,2,11,20}, {3,29,38,47}, {3,5,14,23}, {3,35,44,53}, {3,8,17,26},
        {3,32,41,50}, {3,64,73,82}, {3,91,104,113}, {3,67,76,85}, {3,94,101,110}, {3,70,79,88},
        {3,98,107,116}, {3,65,74,83}, {3,92,103,112}, {3,68,77,86}, {3,95,100,109}, {2,118,127,0},
        {3,71,80,89}, {3,97,106,115}, {3,66,75,84}, {3,93,102,111}, {3,69,78,87}, {3,99,108,117},
        {3,72,81,90}, {3,96,105,114}, {3,0,3,6}, {3,9,12,15}, {3,18,21,24}, {3,27,30,34},
        {3,37,40,43}, {3,46,49,52}, {3,55,58,61}, {3,1,4,7}, {3,10,13,16}, {3,19,22,25},
        {3,28,31,33}, {3,36,39,42}, {3,45,48,51}, {3,54,57,60}, {3,2,5,8}, {3,11,14,17},
        {3,20,23,26}, {3,29,32,35}, {3,38,41,44}, {3,47,50,53}, {3,56,59,62}, {3,64,67,70},
        {3,73,76,79}, {3,82,85,88}, {3,91,94,98}, {3,101,104,107}, {3,110,113,116}, {3,119,122,125},
        {3,65,68,71}, {3,74,77,80}, {3,83,86,89}, {3,92,95,97}, {3,100,103,106}, {3,109,112,115},
        {3,118,121,124}, {3,66,69,72}, {3,75,78,81}, {3,84,87,90}, {3,93,96,99}, {3,102,105,108},
        {3,111,114,117}, {3,120,123,126}, {3,0,1,2}, {3,3,4,5}, {3,6,7,8}, {3,9,10,11},
        {3,12,13,14}, {3,15,16,17}, {3,18,19,20}, {3,21,22,23}, {3,24,25,26}, {3,27,28,29},
        {3,30,31,32}, {3,33,34,35}, {3,36,37,38}, {3,39,40,41}, {3,42,43,44}, {3,45,46,47},
        {3,48,49,50}, {3,51,52,53}, {3,54,55,56}, {3,57,58,59}, {3,60,61,62}, {3,64,65,66},
        {3,67,68,69}, {3,70,71,72}, {3,73,74,75}, {3,76,77,78}, {3,79,80,81}, {3,82,83,84},
        {3,85,86,87}, {3,88,89,90}, {3,91,92,93}, {3,94,95,96}, {3,97,98,99}, {3,100,101,102},
        {3,103,104,105}, {3,106,107,108}, {3,109,110,111}, {3,112,113,114}, {3,115,116,117}, {3,118,119,120},
        {3,121,122,123}, {3,124,125,126}, {2,27,117,0}, {2,54,90,0}, {2,36,108,0}, {2,63,81,0},
        {2,18,126,0}, {2,45,99,0}, {2,30,114,0}, {2,57,87,0}, {2,39,105,0}, {2,21,123,0},
        {2,48,96,0}, {2,33,111,0}, {2,60,84,0}, {2,42,102,0}, {2,24,120,0}, {2,51,93,0},
        {2,28,116,0}, {2,55,89,0}, {2,37,107,0}, {2,19,125,0}, {2,46,98,0}, {2,31,113,0},
        {2,58,86,0}, {2,40,104,0}, {2,22,122,0}, {2,49,95,0}, {2,34,110,0}, {2,61,83,0},
        {2,43,101,0}, {2,25,119,0}, {2,52,92,0}, {2,29,115,0}, {2,56,88,0}, {2,38,106,0},
        {2,20,124,0}, {2,47,97,0}, {2,32,112,0}, {2,59,85,0}, {2,41,103,0}, {2,23,121,0},
        {2,50,94,0}, {2,35,109,0}, {2,62,82,0}, {2,17,127,0}, {2,44,100,0}, {2,26,118,0},
        {2,53,91,0}, {3,0,27,54}, {2,90,117,0}, {3,9,36,63}, {2,81,108,0}, {3,18,45,72},
        {2,99,126,0}, {3,3,30,57}, {2,87,114,0}, {3,12,39,78}, {3,21,48,69}, {2,96,123,0},
        {3,6,33,60}, {2,84,111,0}, {3,15,42,75}, {3,24,51,66}, {2,93,120,0}, {3,1,28,55},
        {2,89,116,0}, {3,10,37,80}, {3,19,46,71}, {2,98,125,0}, {3,4,31,58}, {2,86,113,0},
        {3,13,40,77}, {3,22,49,68}, {2,95,122,0}, {3,7,34,61}, {2,83,110,0}, {3,16,43,74},
        {3,25,52,65}, {2,92,119,0}, {3,2,29,56}, {2,88,115,0}, {3,11,38,79}, {3,20,47,70},
        {2,97,124,0}, {3,5,32,59}, {2,85,112,0}, {3,14,41,76}, {3,23,50,67}, {2,94,121,0},
        {3,8,35,62}, {2,82,109,0}, {3,17,44,73}, {2,100,127,0}, {3,26,53,64}, {2,91,118,0},
        {3,0,9,18}, {3,27,36,45}, {3,54,63,72}, {3,81,90,99}, {3,108,117,126}, {3,3,12,21},
        {3,30,39,48}, {3,57,69,78}, {3,87,96,105}, {2,114,123,0}, {3,6,15,24}, {3,33,42,51},
        {3,60,66,75}, {3,84,93,102}, {2,111,120,0}, {3,1,10,19}, {3,28,37,46}, {3,55,71,80},
        {3,89,98,107}, {2,116,125,0}, {3,4,13,22}, {3,31,40,49}, {3,58,68,77}, {3,86,95,104},
        {2,113,122,0}, {3,7,16,25}, {3,34,43,52}, {3,61,65,74}, {3,83,92,101}, {2,110,119,0},
        {3,2,11,20}, {3,29,38,47}, {3,56,70,79}, {3,88,97,106}, {2,115,124,0}, {3,5,14,23},
        {3,32,41,50}, {3,59,67,76}, {3,85,94,103}, {2,112,121,0}, {3,8,17,26}, {3,35,44,53},
        {3,62,64,73}, {3,82,91,100}, {3,109,118,127}, {3,0,3,6}, {3,9,12,15}, {3,18,21,24},
        {3,27,30,33}, {3,36,39,42}, {3,45,48,51}, {3,54,57,60}, {3,63,66,69}, {3,72,75,78},
        {3,81,84,87}, {3,90,93,96}, {3,99,102,105}, {3,108,111,114}, {3,117,120,123}, {3,1,4,7},
        {3,10,13,16}, {3,19,22,25}, {3,28,31,34}, {3,37,40,43}, {3,46,49,52}, {3,55,58,61},
        {3,65,68,71}, {3,74,77,80}, {3,83,86,89}, {3,92,95,98}, {3,101,104,107}, {3,110,113,116},
        {3,119,122,125}, {3,2,5,8}, {3,11,14,17}, {3,20,23,26}, {3,29,32,35}, {3,38,41,44},
        {3,47,50,53}, {3,56,59,62}, {3,64,67,70}, {3,73,76,79}, {3,82,85,88}, {3,91,94,97},
        {3,100,103,106}, {3,109,112,115}, {3,118,121,124}, {3,0,1,2}, {3,3,4,5}, {3,6,7,8},
        {3,9,10,11}, {3,12,13,14}, {3,15,16,17}, {3,18,19,20}, {3,21,22,23}, {3,24,25,26},
        {3,27,28,29}, {3,30,31,32}, {3,33,34,35}, {3,36,37,38}, {3,39,40,41}, {3,42,43,44},
        {3,45,46,47}, {3,48,49,50}, {3,51,52,53}, {3,54,55,56}, {3,57,58,59}, {3,60,61,62},
        {3,63,64,65}, {3,66,67,68}, {3,69,70,71}, {3,72,73,74}, {3,75,76,77}, {3,78,79,80},
        {3,81,82,83}, {3,84,85,86}, {3,87,88,89}, {3,90,91,92}, {3,93,94,95}, {3,96,97,98},
        {3,99,100,101}, {3,102,103,104}, {3,105,106,107}, {3,108,109,110}, {3,111,112,113}, {3,114,115,116},
        {3,117,118,119}, {3,120,121,122}, {3,123,124,125}, {2,126,127,0}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 832; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}


// Exact Optimal D*=1 Antipodal 2x128 -> Unordered Top-128
template <typename T>
MOE_QUANT_EXT_DEV void dsa_merge_2x128_top128(T w[256]) {
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 128; ++i) sort2_desc(w[i], w[255 - i]);
}

// Hierarchical DSA_2048_Top128 (D=39 raw, +20 optional Page-ID sort) & DSA_4096_Top128 (D=45 raw)
template <typename T, int N_PAGES, bool SORTED_OUTPUT = false>
MOE_QUANT_EXT_DEV void dsa_hierarchical_top128_dpx3(const T* __restrict__ in, T out[128]) {
    static_assert(N_PAGES == 2048 || N_PAGES == 4096, "N_PAGES must be 2048 or 4096");
    constexpr int NUM_LEAVES = N_PAGES / 128;
    T buf[NUM_LEAVES][128];
    for (int b = 0; b < NUM_LEAVES; ++b) {
        for (int i = 0; i < 128; ++i) buf[b][i] = in[b * 128 + i];
        dsa_sort128_dpx3(buf[b]);
    }
    int active = NUM_LEAVES;
    while (active > 2) {
        int next_active = active / 2;
        for (int p = 0; p < next_active; ++p) {
            T pair_w[256];
            for (int i = 0; i < 128; ++i) {
                pair_w[i]       = buf[2 * p][i];
                pair_w[128 + i] = buf[2 * p + 1][i];
            }
            dsa_merge_2x128_sorted_top128_dpx3(pair_w);
            for (int i = 0; i < 128; ++i) buf[p][i] = pair_w[i];
        }
        active = next_active;
    }
    T root[256];
    for (int i = 0; i < 128; ++i) {
        root[i]       = buf[0][i];
        root[128 + i] = buf[1][i];
    }
    if constexpr (SORTED_OUTPUT) dsa_merge_2x128_sorted_top128_dpx3(root);
    else                         dsa_merge_2x128_top128(root);
    for (int i = 0; i < 128; ++i) out[i] = root[i];
}


// ============================================================================
// 6. Missing Quantization Parameterizations (NVFP4 k3/k4, MXFP4 k1, Group-64 k2/k4)
// ============================================================================

// NVFP4 (B=16) Top-3 + 4th-max scale (DPX-3 / CDNA4)
// Verified record: NVFP4_OutlierScale_16_k3_dpx3_D6_I70.json (N=16, D=6, 15 Sort3 + 5 Sort2 = 70 DPX / 55 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k3_dpx3(T w[16]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[8], w[9], w[10]);
    sort3_desc(w[11], w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort3_desc(w[1], w[4], w[6]); sort3_desc(w[2], w[5], w[7]); sort2_desc(w[8], w[11]);
    sort3_desc(w[9], w[12], w[14]); sort3_desc(w[10], w[13], w[15]);
    // Layer 2
    sort3_desc(w[2], w[3], w[4]); sort3_desc(w[10], w[11], w[12]);
    // Layer 3
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[8], w[9], w[10]);
    // Layer 4
    sort2_desc(w[2], w[8]); sort3_desc(w[0], w[10], w[11]); sort3_desc(w[1], w[3], w[9]);
    // Layer 5
    sort3_desc(w[3], w[8], w[10]);
}

// NVFP4 (B=16) Top-3 + 4th-max scale (2-CE)
// Verified record: NVFP4_OutlierScale_16_k3_2ce_D8_C42.json (N=16, D=8, 0 Sort3 + 42 Sort2 = 84 DPX / 84 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k3_2ce(T w[16]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[11]); sort2_desc(w[9], w[10]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[9]); sort2_desc(w[3], w[4]);
    sort2_desc(w[6], w[13]); sort2_desc(w[8], w[14]); sort2_desc(w[10], w[15]); sort2_desc(w[11], w[12]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[8]);
    sort2_desc(w[7], w[9]); sort2_desc(w[10], w[11]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 3
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]); sort2_desc(w[12], w[14]);
    // Layer 4
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[12]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[10]);
    // Layer 5
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[6]); sort2_desc(w[5], w[8]);
    // Layer 6
    sort2_desc(w[2], w[4]); sort2_desc(w[3], w[5]);
    // Layer 7
    sort2_desc(w[3], w[4]);
}

// NVFP4 (B=16) Top-4 + 5th-max scale (DPX-3 / CDNA4)
// Verified record: NVFP4_OutlierScale_16_k4_dpx3_D7_I82.json (N=16, D=7, 15 Sort3 + 11 Sort2 = 82 DPX / 67 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k4_dpx3(T w[16]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort2_desc(w[6], w[7]); sort3_desc(w[8], w[9], w[10]);
    sort3_desc(w[11], w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 1
    sort2_desc(w[0], w[3]); sort3_desc(w[1], w[4], w[6]); sort3_desc(w[2], w[5], w[7]); sort2_desc(w[8], w[11]);
    sort3_desc(w[9], w[12], w[14]); sort3_desc(w[10], w[13], w[15]);
    // Layer 2
    sort3_desc(w[2], w[3], w[4]); sort3_desc(w[10], w[11], w[12]);
    // Layer 3
    sort3_desc(w[0], w[1], w[2]); sort2_desc(w[4], w[6]); sort2_desc(w[8], w[9]); sort3_desc(w[12], w[13], w[14]);
    // Layer 4
    sort2_desc(w[0], w[10]); sort2_desc(w[1], w[9]); sort2_desc(w[2], w[8]); sort2_desc(w[7], w[12]);
    // Layer 5
    sort2_desc(w[3], w[10]); sort3_desc(w[4], w[7], w[9]); sort3_desc(w[5], w[8], w[11]);
    // Layer 6
    sort3_desc(w[3], w[4], w[5]);
}

// NVFP4 (B=16) Top-4 + 5th-max scale (2-CE)
// Verified record: NVFP4_OutlierScale_16_k4_2ce_D9_C43.json (N=16, D=9, 0 Sort3 + 43 Sort2 = 86 DPX / 86 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k4_2ce(T w[16]) {
    // Layer 0
    sort2_desc(w[0], w[13]); sort2_desc(w[1], w[12]); sort2_desc(w[2], w[15]); sort2_desc(w[3], w[14]);
    sort2_desc(w[4], w[8]); sort2_desc(w[5], w[6]); sort2_desc(w[7], w[11]); sort2_desc(w[9], w[10]);
    // Layer 1
    sort2_desc(w[0], w[5]); sort2_desc(w[1], w[7]); sort2_desc(w[2], w[9]); sort2_desc(w[3], w[4]);
    sort2_desc(w[6], w[13]); sort2_desc(w[8], w[14]); sort2_desc(w[10], w[15]); sort2_desc(w[11], w[12]);
    // Layer 2
    sort2_desc(w[0], w[1]); sort2_desc(w[2], w[3]); sort2_desc(w[4], w[5]); sort2_desc(w[6], w[8]);
    sort2_desc(w[7], w[9]); sort2_desc(w[10], w[11]); sort2_desc(w[12], w[13]); sort2_desc(w[14], w[15]);
    // Layer 3
    sort2_desc(w[0], w[2]); sort2_desc(w[1], w[3]); sort2_desc(w[4], w[10]); sort2_desc(w[5], w[11]);
    sort2_desc(w[6], w[7]); sort2_desc(w[8], w[9]); sort2_desc(w[12], w[14]);
    // Layer 4
    sort2_desc(w[1], w[2]); sort2_desc(w[3], w[12]); sort2_desc(w[4], w[6]); sort2_desc(w[5], w[7]);
    sort2_desc(w[8], w[10]);
    // Layer 5
    sort2_desc(w[1], w[4]); sort2_desc(w[2], w[6]); sort2_desc(w[5], w[8]);
    // Layer 6
    sort2_desc(w[2], w[4]); sort2_desc(w[3], w[6]);
    // Layer 7
    sort2_desc(w[3], w[5]);
    // Layer 8
    sort2_desc(w[3], w[4]);
}

// MXFP4 (B=32) Exact Depth-Optimal D*=5 Top-1 + 2nd-max scale (DPX-3 / CDNA4)
// Verified record: MXFP4_OutlierScale_32_k1_dpx3_D5_I94.json (N=32, D=5, 21 Sort3 + 5 Sort2 = 94 DPX / 73 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void mxfp4_outlier_scale_32_k1_dpx3(T w[32]) {
    // Layer 0
    sort3_desc(w[0], w[1], w[2]); sort3_desc(w[3], w[4], w[5]); sort3_desc(w[6], w[7], w[8]); sort3_desc(w[9], w[10], w[11]);
    sort3_desc(w[12], w[13], w[14]); sort3_desc(w[15], w[16], w[17]); sort3_desc(w[18], w[19], w[20]); sort3_desc(w[21], w[22], w[23]);
    sort3_desc(w[24], w[25], w[26]); sort3_desc(w[27], w[28], w[29]); sort2_desc(w[30], w[31]);
    // Layer 1
    sort3_desc(w[0], w[3], w[6]); sort3_desc(w[9], w[12], w[15]); sort3_desc(w[18], w[21], w[24]); sort2_desc(w[27], w[30]);
    sort3_desc(w[1], w[4], w[7]); sort3_desc(w[10], w[13], w[16]); sort3_desc(w[19], w[22], w[25]); sort2_desc(w[28], w[31]);
    // Layer 2
    sort3_desc(w[0], w[9], w[18]); sort3_desc(w[3], w[12], w[21]); sort3_desc(w[1], w[10], w[19]); sort2_desc(w[28], w[30]);
    // Layer 3
    sort2_desc(w[0], w[27]); sort3_desc(w[1], w[3], w[9]);
    // Layer 4
    sort3_desc(w[1], w[27], w[28]);
}

// MXFP4 (B=32) Top-1 + 2nd-max scale (2-CE)
// Verified record: MXFP4_OutlierScale_32_k1_2ce_D8_C61.json (N=32, D=8, 0 Sort3 + 61 Sort2 = 122 DPX / 122 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void mxfp4_outlier_scale_32_k1_2ce(T w[32]) {
    static constexpr uint16_t kGates[61][4] = {
        {2,0,1,0}, {2,2,7,0}, {2,3,4,0}, {2,5,8,0}, {2,6,14,0}, {2,9,13,0},
        {2,10,15,0}, {2,11,12,0}, {2,16,17,0}, {2,18,23,0}, {2,19,20,0}, {2,21,24,0},
        {2,22,30,0}, {2,25,29,0}, {2,26,31,0}, {2,27,28,0}, {2,0,9,0}, {2,1,7,0},
        {2,2,11,0}, {2,3,5,0}, {2,4,14,0}, {2,6,10,0}, {2,8,15,0}, {2,12,13,0},
        {2,16,25,0}, {2,17,23,0}, {2,18,27,0}, {2,19,21,0}, {2,20,30,0}, {2,22,26,0},
        {2,24,31,0}, {2,28,29,0}, {2,0,2,0}, {2,1,11,0}, {2,3,6,0}, {2,4,12,0},
        {2,5,8,0}, {2,9,10,0}, {2,16,18,0}, {2,17,27,0}, {2,19,22,0}, {2,20,28,0},
        {2,21,24,0}, {2,25,26,0}, {2,0,3,0}, {2,1,4,0}, {2,2,5,0}, {2,6,9,0},
        {2,16,19,0}, {2,17,20,0}, {2,18,21,0}, {2,22,25,0}, {2,1,2,0}, {2,3,6,0},
        {2,17,18,0}, {2,19,22,0}, {2,1,3,0}, {2,17,19,0}, {2,0,16,0}, {2,1,17,0},
        {2,1,16,0}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 61; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// AWQ/GPTQ Group-64 Top-2 + 3rd-max scale (DPX-3 / CDNA4, 2^64 UNSAT)
// Verified record: Group64_OutlierScale_64_k2_dpx3_D10_I266.json (N=64, D=10, 47 Sort3 + 39 Sort2 = 266 DPX / 219 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k2_dpx3(T w[64]) {
    static constexpr uint16_t kGates[86][4] = {
        {3,12,13,14}, {3,9,10,11}, {3,6,7,8}, {3,3,4,5}, {3,0,1,2}, {3,28,29,30},
        {3,25,26,27}, {3,22,23,24}, {3,19,20,21}, {3,16,17,18}, {3,44,45,46}, {3,41,42,43},
        {3,38,39,40}, {3,35,36,37}, {3,32,33,34}, {3,60,61,62}, {3,57,58,59}, {3,54,55,56},
        {3,51,52,53}, {3,48,49,50}, {3,9,12,15}, {3,0,3,6}, {2,10,13,0}, {3,1,4,7},
        {2,11,14,0}, {3,2,5,8}, {3,25,28,31}, {3,16,19,22}, {2,26,29,0}, {3,17,20,23},
        {2,27,30,0}, {3,18,21,24}, {3,41,44,47}, {3,32,35,38}, {2,42,45,0}, {3,33,36,39},
        {2,43,46,0}, {3,34,37,40}, {3,57,60,63}, {3,48,51,54}, {2,58,61,0}, {3,49,52,55},
        {2,59,62,0}, {3,50,53,56}, {2,0,9,0}, {2,3,12,0}, {2,6,15,0}, {2,1,10,0},
        {2,2,11,0}, {2,16,25,0}, {2,19,28,0}, {2,22,31,0}, {2,17,26,0}, {2,18,27,0},
        {2,32,41,0}, {2,35,44,0}, {2,38,47,0}, {2,33,42,0}, {2,34,43,0}, {2,48,57,0},
        {2,51,60,0}, {2,54,63,0}, {2,49,58,0}, {2,50,59,0}, {3,1,3,9}, {3,17,19,25},
        {3,33,35,41}, {3,49,51,57}, {3,2,3,6}, {3,18,19,22}, {2,1,16,0}, {3,34,35,38},
        {3,50,51,54}, {2,33,48,0}, {3,0,17,18}, {3,32,49,50}, {2,2,17,0}, {2,0,1,0},
        {2,34,49,0}, {2,32,33,0}, {2,2,16,0}, {2,34,48,0}, {2,1,33,0}, {2,0,34,0},
        {2,2,32,0}, {3,0,1,2}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 86; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// AWQ/GPTQ Group-64 Top-2 + 3rd-max scale (2-CE, 2^64 UNSAT)
// Verified record: Group64_OutlierScale_64_k2_2ce_D13_C141.json (N=64, D=13, 0 Sort3 + 141 Sort2 = 282 DPX / 282 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k2_2ce(T w[64]) {
    static constexpr uint16_t kGates[141][4] = {
        {2,0,5,0}, {2,1,4,0}, {2,2,12,0}, {2,3,13,0}, {2,6,7,0}, {2,8,9,0},
        {2,10,15,0}, {2,11,14,0}, {2,16,21,0}, {2,17,20,0}, {2,18,28,0}, {2,19,29,0},
        {2,22,23,0}, {2,24,25,0}, {2,26,31,0}, {2,27,30,0}, {2,32,37,0}, {2,33,36,0},
        {2,34,44,0}, {2,35,45,0}, {2,38,39,0}, {2,40,41,0}, {2,42,47,0}, {2,43,46,0},
        {2,48,53,0}, {2,49,52,0}, {2,50,60,0}, {2,51,61,0}, {2,54,55,0}, {2,56,57,0},
        {2,58,63,0}, {2,59,62,0}, {2,0,2,0}, {2,1,10,0}, {2,3,6,0}, {2,4,7,0},
        {2,5,14,0}, {2,8,11,0}, {2,9,12,0}, {2,13,15,0}, {2,16,18,0}, {2,17,26,0},
        {2,19,22,0}, {2,20,23,0}, {2,21,30,0}, {2,24,27,0}, {2,25,28,0}, {2,29,31,0},
        {2,32,34,0}, {2,33,42,0}, {2,35,38,0}, {2,36,39,0}, {2,37,46,0}, {2,40,43,0},
        {2,41,44,0}, {2,45,47,0}, {2,48,50,0}, {2,49,58,0}, {2,51,54,0}, {2,52,55,0},
        {2,53,62,0}, {2,56,59,0}, {2,57,60,0}, {2,61,63,0}, {2,0,8,0}, {2,1,3,0},
        {2,2,11,0}, {2,4,13,0}, {2,5,9,0}, {2,6,10,0}, {2,16,24,0}, {2,17,19,0},
        {2,18,27,0}, {2,20,29,0}, {2,21,25,0}, {2,22,26,0}, {2,32,40,0}, {2,33,35,0},
        {2,34,43,0}, {2,36,45,0}, {2,37,41,0}, {2,38,42,0}, {2,48,56,0}, {2,49,51,0},
        {2,50,59,0}, {2,52,61,0}, {2,53,57,0}, {2,54,58,0}, {2,0,1,0}, {2,2,4,0},
        {2,3,8,0}, {2,5,6,0}, {2,16,17,0}, {2,18,20,0}, {2,19,24,0}, {2,21,22,0},
        {2,32,33,0}, {2,34,36,0}, {2,35,40,0}, {2,37,38,0}, {2,48,49,0}, {2,50,52,0},
        {2,51,56,0}, {2,53,54,0}, {2,1,3,0}, {2,2,5,0}, {2,17,19,0}, {2,18,21,0},
        {2,33,35,0}, {2,34,37,0}, {2,49,51,0}, {2,50,53,0}, {2,1,2,0}, {2,3,5,0},
        {2,17,18,0}, {2,19,21,0}, {2,33,34,0}, {2,35,37,0}, {2,49,50,0}, {2,51,53,0},
        {2,2,3,0}, {2,18,19,0}, {2,34,35,0}, {2,50,51,0}, {2,0,17,0}, {2,32,49,0},
        {2,2,16,0}, {2,34,48,0}, {2,17,18,0}, {2,49,50,0}, {2,1,2,0}, {2,33,34,0},
        {2,0,1,0}, {2,2,17,0}, {2,32,33,0}, {2,34,49,0}, {2,0,34,0}, {2,1,33,0},
        {2,2,32,0}, {2,0,2,0}, {2,1,2,0}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 141; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// AWQ/GPTQ Group-64 Top-4 + 5th-max scale (DPX-3 / CDNA4, 2^64 UNSAT)
// Verified record: Group64_OutlierScale_64_k4_dpx3_D13_I410.json (N=64, D=13, 71 Sort3 + 63 Sort2 = 410 DPX / 339 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k4_dpx3(T w[64]) {
    static constexpr uint16_t kGates[134][4] = {
        {3,0,1,2}, {3,3,4,5}, {2,6,7,0}, {3,8,9,10}, {3,11,12,13}, {2,14,15,0},
        {3,16,17,18}, {3,19,20,21}, {2,22,23,0}, {3,24,25,26}, {3,27,28,29}, {2,30,31,0},
        {3,32,33,34}, {3,35,36,37}, {2,38,39,0}, {3,40,41,42}, {3,43,44,45}, {2,46,47,0},
        {3,48,49,50}, {3,51,52,53}, {2,54,55,0}, {3,56,57,58}, {3,59,60,61}, {2,62,63,0},
        {2,0,3,0}, {3,1,4,6}, {3,2,5,7}, {2,8,11,0}, {3,9,12,14}, {3,10,13,15},
        {2,16,19,0}, {3,17,20,22}, {3,18,21,23}, {2,24,27,0}, {3,25,28,30}, {3,26,29,31},
        {2,32,35,0}, {3,33,36,38}, {3,34,37,39}, {2,40,43,0}, {3,41,44,46}, {3,42,45,47},
        {2,48,51,0}, {3,49,52,54}, {3,50,53,55}, {2,56,59,0}, {3,57,60,62}, {3,58,61,63},
        {3,2,3,4}, {3,10,11,12}, {3,18,19,20}, {3,26,27,28}, {3,34,35,36}, {3,42,43,44},
        {3,50,51,52}, {3,58,59,60}, {3,0,1,2}, {2,4,6,0}, {3,8,9,10}, {3,12,13,14},
        {3,16,17,18}, {2,20,22,0}, {3,24,25,26}, {3,28,29,30}, {3,32,33,34}, {2,36,38,0},
        {3,40,41,42}, {3,44,45,46}, {3,48,49,50}, {2,52,54,0}, {3,56,57,58}, {3,60,61,62},
        {2,0,10,0}, {2,1,9,0}, {2,2,8,0}, {2,7,12,0}, {2,16,26,0}, {2,17,25,0},
        {2,18,24,0}, {2,23,28,0}, {2,32,42,0}, {2,33,41,0}, {2,34,40,0}, {2,39,44,0},
        {2,48,58,0}, {2,49,57,0}, {2,50,56,0}, {2,55,60,0}, {3,0,1,2}, {2,3,10,0},
        {3,4,7,9}, {3,5,8,11}, {3,16,17,18}, {2,19,26,0}, {3,20,23,25}, {3,21,24,27},
        {3,32,33,34}, {2,35,42,0}, {3,36,39,41}, {3,37,40,43}, {3,48,49,50}, {2,51,58,0},
        {3,52,55,57}, {3,53,56,59}, {3,3,4,5}, {3,19,20,21}, {3,35,36,37}, {3,51,52,53},
        {2,2,18,0}, {2,0,17,0}, {2,1,16,0}, {2,34,50,0}, {2,32,49,0}, {2,33,48,0},
        {2,3,20,0}, {2,4,19,0}, {2,35,52,0}, {2,36,51,0}, {2,0,1,0}, {2,32,33,0},
        {2,3,17,0}, {2,4,16,0}, {2,35,49,0}, {2,36,48,0}, {3,2,3,4}, {3,34,35,36},
        {2,0,36,0}, {2,1,35,0}, {2,2,34,0}, {2,3,33,0}, {2,4,32,0}, {3,0,1,2},
        {2,3,4,0}, {2,2,4,0}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 134; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// AWQ/GPTQ Group-64 Top-4 + 5th-max scale (2-CE, 2^64 UNSAT)
// Verified record: Group64_OutlierScale_64_k4_2ce_D17_C209.json (N=64, D=17, 0 Sort3 + 209 Sort2 = 418 DPX / 418 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k4_2ce(T w[64]) {
    static constexpr uint16_t kGates[209][4] = {
        {2,0,5,0}, {2,1,4,0}, {2,2,12,0}, {2,3,13,0}, {2,6,7,0}, {2,8,9,0},
        {2,10,15,0}, {2,11,14,0}, {2,16,21,0}, {2,17,20,0}, {2,18,28,0}, {2,19,29,0},
        {2,22,23,0}, {2,24,25,0}, {2,26,31,0}, {2,27,30,0}, {2,32,37,0}, {2,33,36,0},
        {2,34,44,0}, {2,35,45,0}, {2,38,39,0}, {2,40,41,0}, {2,42,47,0}, {2,43,46,0},
        {2,48,53,0}, {2,49,52,0}, {2,50,60,0}, {2,51,61,0}, {2,54,55,0}, {2,56,57,0},
        {2,58,63,0}, {2,59,62,0}, {2,0,2,0}, {2,1,10,0}, {2,3,6,0}, {2,4,7,0},
        {2,5,14,0}, {2,8,11,0}, {2,9,12,0}, {2,13,15,0}, {2,16,18,0}, {2,17,26,0},
        {2,19,22,0}, {2,20,23,0}, {2,21,30,0}, {2,24,27,0}, {2,25,28,0}, {2,29,31,0},
        {2,32,34,0}, {2,33,42,0}, {2,35,38,0}, {2,36,39,0}, {2,37,46,0}, {2,40,43,0},
        {2,41,44,0}, {2,45,47,0}, {2,48,50,0}, {2,49,58,0}, {2,51,54,0}, {2,52,55,0},
        {2,53,62,0}, {2,56,59,0}, {2,57,60,0}, {2,61,63,0}, {2,0,8,0}, {2,1,3,0},
        {2,2,11,0}, {2,4,13,0}, {2,5,9,0}, {2,6,10,0}, {2,7,15,0}, {2,12,14,0},
        {2,16,24,0}, {2,17,19,0}, {2,18,27,0}, {2,20,29,0}, {2,21,25,0}, {2,22,26,0},
        {2,23,31,0}, {2,28,30,0}, {2,32,40,0}, {2,33,35,0}, {2,34,43,0}, {2,36,45,0},
        {2,37,41,0}, {2,38,42,0}, {2,39,47,0}, {2,44,46,0}, {2,48,56,0}, {2,49,51,0},
        {2,50,59,0}, {2,52,61,0}, {2,53,57,0}, {2,54,58,0}, {2,55,63,0}, {2,60,62,0},
        {2,0,1,0}, {2,2,4,0}, {2,3,8,0}, {2,5,6,0}, {2,7,12,0}, {2,9,10,0},
        {2,11,13,0}, {2,16,17,0}, {2,18,20,0}, {2,19,24,0}, {2,21,22,0}, {2,23,28,0},
        {2,25,26,0}, {2,27,29,0}, {2,32,33,0}, {2,34,36,0}, {2,35,40,0}, {2,37,38,0},
        {2,39,44,0}, {2,41,42,0}, {2,43,45,0}, {2,48,49,0}, {2,50,52,0}, {2,51,56,0},
        {2,53,54,0}, {2,55,60,0}, {2,57,58,0}, {2,59,61,0}, {2,1,3,0}, {2,2,5,0},
        {2,4,8,0}, {2,6,9,0}, {2,7,11,0}, {2,17,19,0}, {2,18,21,0}, {2,20,24,0},
        {2,22,25,0}, {2,23,27,0}, {2,33,35,0}, {2,34,37,0}, {2,36,40,0}, {2,38,41,0},
        {2,39,43,0}, {2,49,51,0}, {2,50,53,0}, {2,52,56,0}, {2,54,57,0}, {2,55,59,0},
        {2,1,2,0}, {2,3,5,0}, {2,17,18,0}, {2,19,21,0}, {2,33,34,0}, {2,35,37,0},
        {2,49,50,0}, {2,51,53,0}, {2,6,7,0}, {2,22,23,0}, {2,38,39,0}, {2,54,55,0},
        {2,2,3,0}, {2,4,5,0}, {2,18,19,0}, {2,20,21,0}, {2,34,35,0}, {2,36,37,0},
        {2,50,51,0}, {2,52,53,0}, {2,1,16,0}, {2,33,48,0}, {2,4,6,0}, {2,20,22,0},
        {2,36,38,0}, {2,52,54,0}, {2,2,18,0}, {2,34,50,0}, {2,3,4,0}, {2,19,20,0},
        {2,35,36,0}, {2,51,52,0}, {2,0,19,0}, {2,3,20,0}, {2,4,17,0}, {2,32,51,0},
        {2,35,52,0}, {2,36,49,0}, {2,0,1,0}, {2,2,4,0}, {2,3,16,0}, {2,18,19,0},
        {2,32,33,0}, {2,34,36,0}, {2,35,48,0}, {2,50,51,0}, {2,1,2,0}, {2,3,4,0},
        {2,16,18,0}, {2,33,34,0}, {2,35,36,0}, {2,48,50,0}, {2,2,3,0}, {2,4,16,0},
        {2,34,35,0}, {2,36,48,0}, {2,0,36,0}, {2,1,35,0}, {2,2,34,0}, {2,3,33,0},
        {2,4,32,0}, {2,0,2,0}, {2,1,3,0}, {2,2,4,0}, {2,3,4,0}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 209; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// NVFP4 (B=16) 9-shfl Warp-XOR Top-3 + 4th-max scale
// Verified record: NVFP4_OutlierScale_16_k3_warp_xor_D9.json (N=16, 9 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k3_warp_xor(T& val, int lane) {
    static constexpr int kMasks[9] = {1, 2, 1, 4, 2, 1, 11, 2, 1};
    static constexpr uint32_t kDirs[9] = {0x00009999u, 0x0000c3c3u, 0x0000a5a5u, 0x00000f0fu, 0x00003333u, 0x00005555u, 0x000000ffu, 0x00003333u, 0x00005555u};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 9; ++s) {
        warp_xor_ce<16>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k3_warp_xor_sim(T lanes[16]) {
    static constexpr int kMasks[9] = {1, 2, 1, 4, 2, 1, 11, 2, 1};
    static constexpr uint32_t kDirs[9] = {0x00009999u, 0x0000c3c3u, 0x0000a5a5u, 0x00000f0fu, 0x00003333u, 0x00005555u, 0x000000ffu, 0x00003333u, 0x00005555u};
    for (int s = 0; s < 9; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 16; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// NVFP4 (B=16) 10-shfl Warp-XOR Top-4 + 5th-max scale
// Verified record: NVFP4_OutlierScale_16_k4_warp_xor_D10.json (N=16, 10 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k4_warp_xor(T& val, int lane) {
    static constexpr int kMasks[10] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1};
    static constexpr uint32_t kDirs[10] = {0x00009999u, 0x0000c3c3u, 0x0000a5a5u, 0x00000f0fu, 0x00003333u, 0x00005555u, 0x000000ffu, 0x00000f0fu, 0x00003333u, 0x00005555u};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 10; ++s) {
        warp_xor_ce<16>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void nvfp4_outlier_scale_16_k4_warp_xor_sim(T lanes[16]) {
    static constexpr int kMasks[10] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1};
    static constexpr uint32_t kDirs[10] = {0x00009999u, 0x0000c3c3u, 0x0000a5a5u, 0x00000f0fu, 0x00003333u, 0x00005555u, 0x000000ffu, 0x00000f0fu, 0x00003333u, 0x00005555u};
    for (int s = 0; s < 10; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 16; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// MXFP4 (B=32) 9-shfl Warp-XOR Top-1 + 2nd-max scale
// Verified record: MXFP4_OutlierScale_32_k1_warp_xor_D9.json (N=32, 9 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void mxfp4_outlier_scale_32_k1_warp_xor(T& val, int lane) {
    static constexpr int kMasks[9] = {1, 3, 1, 5, 1, 9, 1, 17, 1};
    static constexpr uint32_t kDirs[9] = {0x55555555u, 0x33333333u, 0x55555555u, 0x0f0f0f0fu, 0x55555555u, 0x00ff00ffu, 0x55555555u, 0x0000ffffu, 0x55555555u};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 9; ++s) {
        warp_xor_ce<32>(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void mxfp4_outlier_scale_32_k1_warp_xor_sim(T lanes[32]) {
    static constexpr int kMasks[9] = {1, 3, 1, 5, 1, 9, 1, 17, 1};
    static constexpr uint32_t kDirs[9] = {0x55555555u, 0x33333333u, 0x55555555u, 0x0f0f0f0fu, 0x55555555u, 0x00ff00ffu, 0x55555555u, 0x0000ffffu, 0x55555555u};
    for (int s = 0; s < 9; ++s) {
        int m = kMasks[s]; uint32_t dm = kDirs[s];
        for (int i = 0; i < 32; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1u) sort2_desc(lanes[i], lanes[j]);
                else                sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// AWQ/GPTQ Group-64 15-shfl Wave64 XOR Top-2 + 3rd-max scale
// Verified record: Group64_OutlierScale_64_k2_wave64_xor_D15.json (N=64, 15 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k2_wave64_xor(T& val, int lane) {
    static constexpr int kMasks[15] = {1, 2, 1, 4, 2, 1, 11, 2, 1, 19, 2, 1, 35, 2, 1};
    static constexpr uint64_t kDirs[15] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 15; ++s) {
        wave64_xor_ce(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k2_wave64_xor_sim(T lanes[64]) {
    static constexpr int kMasks[15] = {1, 2, 1, 4, 2, 1, 11, 2, 1, 19, 2, 1, 35, 2, 1};
    static constexpr uint64_t kDirs[15] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    for (int s = 0; s < 15; ++s) {
        int m = kMasks[s]; uint64_t dm = kDirs[s];
        for (int i = 0; i < 64; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1ULL) sort2_desc(lanes[i], lanes[j]);
                else                  sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// AWQ/GPTQ Group-64 18-shfl Wave64 XOR Top-4 + 5th-max scale
// Verified record: Group64_OutlierScale_64_k4_wave64_xor_D18.json (N=64, 18 XOR shfl stages)
template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k4_wave64_xor(T& val, int lane) {
    static constexpr int kMasks[18] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1, 39, 4, 2, 1};
    static constexpr uint64_t kDirs[18] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    MOE_QUANT_EXT_UNROLL
    for (int s = 0; s < 18; ++s) {
        wave64_xor_ce(val, lane, kMasks[s], kDirs[s]);
    }
}

template <typename T>
MOE_QUANT_EXT_DEV void group64_outlier_scale_64_k4_wave64_xor_sim(T lanes[64]) {
    static constexpr int kMasks[18] = {1, 2, 1, 4, 2, 1, 15, 4, 2, 1, 23, 4, 2, 1, 39, 4, 2, 1};
    static constexpr uint64_t kDirs[18] = {0x9999999999999999ULL, 0xc3c3c3c3c3c3c3c3ULL, 0xa5a5a5a5a5a5a5a5ULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00ff00ff00ff00ffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x0000ffff0000ffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL, 0x00000000ffffffffULL, 0x0f0f0f0f0f0f0f0fULL, 0x3333333333333333ULL, 0x5555555555555555ULL};
    for (int s = 0; s < 18; ++s) {
        int m = kMasks[s]; uint64_t dm = kDirs[s];
        for (int i = 0; i < 64; ++i) {
            int j = i ^ m;
            if (i < j) {
                if ((dm >> i) & 1ULL) sort2_desc(lanes[i], lanes[j]);
                else                  sort2_desc(lanes[j], lanes[i]);
            }
        }
    }
}

// Exact Optimal D*=3 Top4(8) Group Selector (DPX-3 / CDNA4)
// Verified record: HierMoE_Top4_8_dpx3_D3_I24.json (N=8, D=3, 5 Sort3 + 2 Sort2 = 24 DPX / 19 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_top4_8_dpx3(T w[8]) {
    // Layer 0
    sort2_desc(w[4], w[7]); sort3_desc(w[0], w[3], w[5]); sort3_desc(w[1], w[2], w[6]);
    // Layer 1
    sort2_desc(w[0], w[1]); sort3_desc(w[2], w[3], w[4]); sort3_desc(w[5], w[6], w[7]);
    // Layer 2
    sort3_desc(w[1], w[3], w[5]);
}

// 4x8 -> Unordered Top-8 DPX-3 Merge (D=4)
// Verified record: HierMoE_Merge4x8_Top8_Unord_dpx3_D4_I96.json (N=32, D=4, 12 Sort3 + 24 Sort2 = 96 DPX / 84 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_merge_4x8_top8_dpx3(T w[32]) {
    static constexpr uint16_t kGates[36][4] = {
        {2,5,15,0}, {2,6,14,0}, {2,7,13,0}, {2,0,11,0}, {2,1,10,0}, {2,2,9,0},
        {2,3,8,0}, {2,21,31,0}, {2,22,30,0}, {2,23,29,0}, {2,16,27,0}, {2,17,26,0},
        {2,18,25,0}, {2,19,24,0}, {3,5,9,12}, {3,6,8,11}, {3,4,7,10}, {2,0,3,0},
        {3,21,25,28}, {3,22,24,27}, {3,20,23,26}, {2,16,19,0}, {3,7,8,9}, {3,4,5,6},
        {3,1,2,3}, {3,23,24,25}, {3,20,21,22}, {3,17,18,19}, {2,0,23,0}, {2,1,22,0},
        {2,2,21,0}, {2,3,20,0}, {2,4,19,0}, {2,5,18,0}, {2,6,17,0}, {2,7,16,0}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 36; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// 4x8 -> SortedTop-8 DPX-3 Merge (D=6)
// Verified record: HierMoE_Merge4x8_SortedTop8_dpx3_D6_I120.json (N=32, D=6, 18 Sort3 + 24 Sort2 = 120 DPX / 102 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_merge_4x8_sorted_top8_dpx3(T w[32]) {
    static constexpr uint16_t kGates[42][4] = {
        {2,5,15,0}, {2,6,14,0}, {2,7,13,0}, {2,0,11,0}, {2,1,10,0}, {2,2,9,0},
        {2,3,8,0}, {2,21,31,0}, {2,22,30,0}, {2,23,29,0}, {2,16,27,0}, {2,17,26,0},
        {2,18,25,0}, {2,19,24,0}, {3,5,9,12}, {3,6,8,11}, {3,4,7,10}, {2,0,3,0},
        {3,21,25,28}, {3,22,24,27}, {3,20,23,26}, {2,16,19,0}, {3,7,8,9}, {3,4,5,6},
        {3,1,2,3}, {3,23,24,25}, {3,20,21,22}, {3,17,18,19}, {2,5,23,0}, {2,6,22,0},
        {2,7,21,0}, {2,0,19,0}, {2,1,18,0}, {2,2,17,0}, {2,3,16,0}, {3,5,17,20},
        {3,6,16,19}, {3,4,7,18}, {2,0,3,0}, {3,7,16,17}, {3,4,5,6}, {3,1,2,3}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 42; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}

// 32 -> SortedTop-8 DPX-3 (D=10)
// Verified record: HierMoE_Top2_and_SortedTop8_32_dpx3_D10_I248.json (N=32, D=10, 46 Sort3 + 32 Sort2 = 248 DPX / 202 AMD VALU)
template <typename T>
MOE_QUANT_EXT_DEV void moe_sorted_top8_32_dpx3(T w[32]) {
    static constexpr uint16_t kGates[78][4] = {
        {3,29,30,31}, {3,26,27,28}, {2,24,25,0}, {3,21,22,23}, {3,18,19,20}, {2,16,17,0},
        {3,13,14,15}, {3,10,11,12}, {2,8,9,0}, {3,5,6,7}, {3,2,3,4}, {2,0,1,0},
        {2,28,31,0}, {3,25,27,30}, {3,24,26,29}, {2,20,23,0}, {3,17,19,22}, {3,16,18,21},
        {2,12,15,0}, {3,9,11,14}, {3,8,10,13}, {2,4,7,0}, {3,1,3,6}, {3,0,2,5},
        {3,27,28,29}, {3,19,20,21}, {3,11,12,13}, {3,3,4,5}, {3,29,30,31}, {3,25,26,27},
        {3,21,22,23}, {3,17,18,19}, {3,13,14,15}, {3,9,10,11}, {3,5,6,7}, {3,1,2,3},
        {2,21,31,0}, {2,22,30,0}, {2,23,29,0}, {2,16,27,0}, {2,17,26,0}, {2,18,25,0},
        {2,19,24,0}, {2,5,15,0}, {2,6,14,0}, {2,7,13,0}, {2,0,11,0}, {2,1,10,0},
        {2,2,9,0}, {2,3,8,0}, {3,21,25,28}, {3,22,24,27}, {3,20,23,26}, {2,16,19,0},
        {3,5,9,12}, {3,6,8,11}, {3,4,7,10}, {2,0,3,0}, {3,23,24,25}, {3,20,21,22},
        {3,17,18,19}, {3,7,8,9}, {3,4,5,6}, {3,1,2,3}, {2,5,23,0}, {2,6,22,0},
        {2,7,21,0}, {2,0,19,0}, {2,1,18,0}, {2,2,17,0}, {2,3,16,0}, {3,5,17,20},
        {3,6,16,19}, {3,4,7,18}, {2,0,3,0}, {3,7,16,17}, {3,4,5,6}, {3,1,2,3}
    };
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 78; ++i) {
        if (kGates[i][0] == 2u) sort2_desc(w[kGates[i][1]], w[kGates[i][2]]);
        else sort3_desc(w[kGates[i][1]], w[kGates[i][2]], w[kGates[i][3]]);
    }
}


// Drop-In 128E Grouped (8x16 -> Top-4g -> Top-8) Router (float32 KV & packed BF16-KV)
template <bool SORTED_OUTPUT = true>
MOE_QUANT_EXT_DEV void moe128e_grouped_route_128_f32(
    const float scores[128],
    uint32_t out_ids[8],
    float out_vals[8]
) {
    KV grp_top8[8][8];
    KV grp_score[8];
    MOE_QUANT_EXT_UNROLL
    for (int g = 0; g < 8; ++g) {
        KV w[16];
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 16; ++i) w[i] = {scores[g * 16 + i], static_cast<uint32_t>(g * 16 + i)};
        moe128e_top2_and_sorted_top8_16_dpx3(w);
        grp_score[g] = {w[0].val + w[1].val, static_cast<uint32_t>(g)};
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 8; ++i) grp_top8[g][i] = w[i];
    }
    moe_top4_8_dpx3(grp_score);
    KV cand[32];
    MOE_QUANT_EXT_UNROLL
    for (int r = 0; r < 4; ++r) {
        uint32_t gid = grp_score[r].idx;
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 8; ++i) cand[r * 8 + i] = grp_top8[gid][i];
    }
    if constexpr (SORTED_OUTPUT) moe_merge_4x8_sorted_top8_dpx3(cand);
    else                         moe_merge_4x8_top8_dpx3(cand);
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 8; ++i) {
        out_ids[i]  = cand[i].idx;
        out_vals[i] = cand[i].val;
    }
}

// Hierarchical 512 -> Top-8 / SortedTop-8 Router (DPX-3, works on float, KV, or packed int32_t BF16-KV!)
template <typename T, bool SORTED_OUTPUT = true>
MOE_QUANT_EXT_DEV void moe_top8_route_512_dpx3(const T in[512], T out_top8[8]) {
    T sub4[32];
    MOE_QUANT_EXT_UNROLL
    for (int blk = 0; blk < 4; ++blk) {
        T g4[32];
        MOE_QUANT_EXT_UNROLL
        for (int q = 0; q < 4; ++q) {
            T chunk[32];
            MOE_QUANT_EXT_UNROLL
            for (int i = 0; i < 32; ++i) chunk[i] = in[blk * 128 + q * 32 + i];
            moe_sorted_top8_32_dpx3(chunk);
            MOE_QUANT_EXT_UNROLL
            for (int i = 0; i < 8; ++i) g4[q * 8 + i] = chunk[i];
        }
        moe_merge_4x8_sorted_top8_dpx3(g4);
        MOE_QUANT_EXT_UNROLL
        for (int i = 0; i < 8; ++i) sub4[blk * 8 + i] = g4[i];
    }
    if constexpr (SORTED_OUTPUT) moe_merge_4x8_sorted_top8_dpx3(sub4);
    else                         moe_merge_4x8_top8_dpx3(sub4);
    MOE_QUANT_EXT_UNROLL
    for (int i = 0; i < 8; ++i) out_top8[i] = sub4[i];
}

} // namespace moe_quant_ext
} // namespace sortforge
