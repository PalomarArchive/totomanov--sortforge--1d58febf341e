#pragma once
// ============================================================================
// SortForge Unified Hopper/Blackwell (SM90/SM100) DPX & AMD CDNA 4 Primitives
// Single source of truth shared across all cuda/llm_gpu/*.cuh headers.
// ============================================================================

#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SF_COMMON_HD __host__ __device__ __forceinline__
#define SF_COMMON_DEV __device__ __forceinline__
#else
#define SF_COMMON_HD static inline
#define SF_COMMON_DEV static inline
#endif

namespace sortforge {
namespace dpx {

// Order-preserving IEEE-754 float <-> signed int32 bijection (monotone on all finite floats)
SF_COMMON_HD int32_t float_to_sortable_i32(float f) {
#if defined(__CUDA_ARCH__)
    uint32_t u = static_cast<uint32_t>(__float_as_int(f));
#else
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
#endif
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

SF_COMMON_HD float sortable_i32_to_float(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    uint32_t bits = u ^ mask;
#if defined(__CUDA_ARCH__)
    return __int_as_float(static_cast<int32_t>(bits));
#else
    float f = 0.0f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// Packed 32-bit Descending BF16 Key-Value: (sortable_bf16 << 16) | (0xFFFF - idx)
SF_COMMON_HD int32_t pack_bf16_kv_desc(uint16_t bf16_bits, uint16_t idx) {
    if (bf16_bits == 0x8000u) bf16_bits = 0x0000u; // normalize -0.0 -> +0.0
    uint16_t smask = static_cast<uint16_t>(static_cast<int16_t>(bf16_bits) >> 15) & 0x7fffu;
    int16_t skey = static_cast<int16_t>(bf16_bits ^ smask);
    uint16_t inv_idx = static_cast<uint16_t>(0xffffu - idx);
    return (static_cast<int32_t>(skey) << 16) | static_cast<int32_t>(inv_idx);
}

SF_COMMON_HD uint16_t unpack_bf16_kv_idx(int32_t kv) {
    return static_cast<uint16_t>(0xffffu - (static_cast<uint32_t>(kv) & 0xffffu));
}

SF_COMMON_HD uint16_t unpack_bf16_kv_bits(int32_t kv) {
    uint16_t su = static_cast<uint16_t>(static_cast<uint32_t>(kv) >> 16);
    uint16_t smask = static_cast<uint16_t>(static_cast<int16_t>(su) >> 15) & 0x7fffu;
    return static_cast<uint16_t>(su ^ smask);
}

SF_COMMON_HD int32_t min3_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vimin3_s32(a, b, c);
#else
    int32_t t = (a < b) ? a : b;
    return (t < c) ? t : c;
#endif
}

SF_COMMON_HD int32_t max3_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vimax3_s32(a, b, c);
#else
    int32_t t = (a > b) ? a : b;
    return (t > c) ? t : c;
#endif
}

SF_COMMON_HD int32_t med3_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int32_t lo = __vimin3_s32(a, b, c), hi = __vimax3_s32(a, b, c), t, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t)   : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(lo), "r"(hi));
    return mid;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_smed3(a, b, c);
#else
    int32_t lo = min3_s32(a, b, c), hi = max3_s32(a, b, c);
    return static_cast<int32_t>(
        static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^ static_cast<uint32_t>(c) ^
        static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
#endif
}

SF_COMMON_HD void sort2_desc_s32(int32_t& a, int32_t& b) {
    int32_t hi = (a >= b) ? a : b;
    int32_t lo = (a >= b) ? b : a;
    a = hi; b = lo;
}

SF_COMMON_HD void sort3_desc_s32(int32_t& a, int32_t& b, int32_t& c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int32_t lo = __vimin3_s32(a, b, c), hi = __vimax3_s32(a, b, c), t, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t)   : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(lo), "r"(hi));
    a = hi; b = mid; c = lo;
#else
    int32_t lo = min3_s32(a, b, c), hi = max3_s32(a, b, c);
    int32_t mid = static_cast<int32_t>(
        static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^ static_cast<uint32_t>(c) ^
        static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
    a = hi; b = mid; c = lo;
#endif
}

SF_COMMON_HD uint32_t min3_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vimin3_u32(a, b, c);
#else
    uint32_t t = (a < b) ? a : b;
    return (t < c) ? t : c;
#endif
}

SF_COMMON_HD uint32_t max3_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vimax3_u32(a, b, c);
#else
    uint32_t t = (a > b) ? a : b;
    return (t > c) ? t : c;
#endif
}

SF_COMMON_HD uint32_t med3_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t lo = __vimin3_u32(a, b, c), hi = __vimax3_u32(a, b, c), t, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t)   : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(lo), "r"(hi));
    return mid;
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_umed3(a, b, c);
#else
    uint32_t lo = min3_u32(a, b, c), hi = max3_u32(a, b, c);
    return a ^ b ^ c ^ lo ^ hi;
#endif
}

SF_COMMON_HD void sort3_asc_u32(uint32_t& a, uint32_t& b, uint32_t& c) {
    uint32_t lo = min3_u32(a, b, c), hi = max3_u32(a, b, c), mid = med3_u32(a, b, c);
    a = lo; b = mid; c = hi;
}

SF_COMMON_HD void sort3_desc_u32(uint32_t& a, uint32_t& b, uint32_t& c) {
    uint32_t lo = min3_u32(a, b, c), hi = max3_u32(a, b, c), mid = med3_u32(a, b, c);
    a = hi; b = mid; c = lo;
}

} // namespace dpx
} // namespace sortforge
