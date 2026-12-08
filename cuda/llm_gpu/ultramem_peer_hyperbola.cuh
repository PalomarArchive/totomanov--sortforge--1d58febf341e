// ultramem_peer_hyperbola.cuh — Formally Verified Dual-Vendor GPU Comparator Networks
// for 2026 Million-Expert PEER / UltraMem / Product-Key Memory Cartesian-Sum Top-K(A ⊕ B).
//
// Mathematical Foundation (formally proved in Lean 4: ComparatorTheory.LowerBounds.DirichletHyperbola):
//   1. Dirichlet Hyperbola Pruning: for antitone A[0..K-1], B[0..K-1] and any coordinatewise-monotone
//      score f(A[i], B[j]) (e.g. A[i] + B[j] or A[i] * B[j]), cell (i, j) can enter Top-K ONLY if
//      (i + 1) * (j + 1) <= K, deleting 50.0% (K=4: 16->8), 68.75% (K=8: 64->20), 80.47% (K=16: 256->50),
//      and 88.38% (K=32: 1024->119) of all K^2 wires BEFORE a single comparator executes.
//   2. Rank #1 = (0, 0) unconditionally with 0 comparators, leaving M = |H(K)| - 1 active wires
//      (M = 7, 19, 49, 118).
//   3. Young-Hyperbola Poset Zero-One Principle: every network below is 100% formally verified via
//      Monolithic CaDiCaL Tseitin UNSAT over all Young-Hyperbola order ideals (records/llm_gpu/ultramem_hyperbola/*.json).
//
// Dual-Vendor Hardware Targets:
//   - NVIDIA Hopper / Blackwell (sm_90 / sm_100):
//       * Packed 32-bit Single-Register BF16/FP16 + packed (i<<4)|j [or (i<<5)|j] index via native
//         PTX DPX-3 (vmax3.s32, vmin3.s32, lop3.b32 0x96).
//       * Lossless 64-bit Packed IEEE-754 FP32 + packed expert index (exact tie-breaking).
//   - AMD CDNA 4 (MI355X / GFX950 HIP):
//       * Native single-cycle FP32 3-input hardware opcodes: v_max3_f32, v_med3_f32 (__builtin_amdgcn_fmed3f),
//         and v_min3_f32 — 3 VALU insns per full Sort3, 2 insns per MaxMed3, 1 insn per Max3!
//   - Portable Host CPU / Fallback C++17/20 (compile with -DSORTFORGE_HOST_TEST for host validation).

#pragma once

#include <stdint.h>
#include <math.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
  #define SF_HD __host__ __device__
  #define SF_DEV __device__
  #define SF_INLINE __forceinline__
#else
  #define SF_HD
  #define SF_DEV
  #define SF_INLINE inline
#endif

namespace sortforge {
namespace ultramem {

// ============================================================================
// 1. Order-Preserving Bitcasts & Packed (Score, (i<<shift)|j) Representations
// ============================================================================

SF_HD SF_INLINE uint32_t f32_to_u32_bits(float f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

SF_HD SF_INLINE float u32_bits_to_f32(uint32_t u) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// Order-preserving IEEE-754 float -> unsigned int32 (monotonic: a < b <=> to_u32(a) < to_u32(b))
SF_HD SF_INLINE uint32_t float_to_sortable_u32(float f) {
    uint32_t u = f32_to_u32_bits(f);
    uint32_t mask = (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31)) | 0x80000000u;
    return u ^ mask;
}

SF_HD SF_INLINE float sortable_u32_to_float(uint32_t k) {
    uint32_t mask = ((k >> 31) - 1u) | 0x80000000u;
    return u32_bits_to_f32(k ^ mask);
}

// Order-preserving IEEE-754 float -> signed int32 (for NVIDIA SM90/SM100 vmin3.s32 / vmax3.s32)
SF_HD SF_INLINE int32_t float_to_sortable_i32(float f) {
    uint32_t u = f32_to_u32_bits(f);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

SF_HD SF_INLINE float sortable_i32_to_float(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return u32_bits_to_f32(u ^ mask);
}

// Pack (FP32 score, packed_ij) -> 64-bit lossless sortable key (descending: larger score wins;
// on exact score tie, smaller packed_ij wins via bitwise inversion in low 32 bits).
SF_HD SF_INLINE uint64_t pack_f32_idx_u64(float score, uint32_t packed_ij) {
    return (static_cast<uint64_t>(float_to_sortable_u32(score)) << 32) |
           static_cast<uint64_t>(~packed_ij & 0xFFFFFFFFu);
}

SF_HD SF_INLINE float unpack_f32_from_u64(uint64_t kv) {
    return sortable_u32_to_float(static_cast<uint32_t>(kv >> 32));
}

SF_HD SF_INLINE uint16_t unpack_idx_from_u64(uint64_t kv) {
    return static_cast<uint16_t>(~static_cast<uint32_t>(kv) & 0xFFFFu);
}

// Pack (BF16-truncated score, packed_ij) -> SINGLE 32-bit signed int for SM90/SM100 DPX-3!
// Top 16 bits: order-preserving sortable BF16 (signed); low 16 bits: 0xFFFF ^ packed_ij.
// Zero extra payload registers — vmin3.s32 / vmax3.s32 / lop3.b32 track expert indices for FREE!
SF_HD SF_INLINE int32_t pack_bf16_idx_i32(float score, uint32_t packed_ij) {
    int32_t s32 = float_to_sortable_i32(score);
    uint32_t top16 = static_cast<uint32_t>(s32) & 0xFFFF0000u;
    uint32_t lo16 = (~packed_ij) & 0xFFFFu;
    return static_cast<int32_t>(top16 | lo16);
}

SF_HD SF_INLINE float unpack_bf16_from_i32(int32_t kv) {
    int32_t s32 = static_cast<int32_t>(static_cast<uint32_t>(kv) & 0xFFFF0000u);
    return sortable_i32_to_float(s32);
}

SF_HD SF_INLINE uint16_t unpack_idx_from_i32(int32_t kv) {
    return static_cast<uint16_t>((~static_cast<uint32_t>(kv)) & 0xFFFFu);
}

// ============================================================================
// 2. Dual-Vendor Gate Policy Functors (SM100 DPX-3, CDNA4 v_med3_f32, Lossless FP32+Idx)
// ============================================================================

// Policy A: Single-Register 32-bit Packed (BF16 + (i<<shift)|j) — Native SM90/SM100 Blackwell DPX-3!
struct OpsBlackwellDPX32 {
    using Elem = int32_t;

    SF_HD SF_INLINE static Elem make(float score, uint32_t packed_ij) {
        return pack_bf16_idx_i32(score, packed_ij);
    }
    SF_HD SF_INLINE static Elem max2(Elem a, Elem b) { return a > b ? a : b; }
    SF_HD SF_INLINE static Elem min2(Elem a, Elem b) { return a < b ? a : b; }
    SF_HD SF_INLINE static void sort2(Elem& a, Elem& b) {
        Elem hi = max2(a, b), lo = min2(a, b);
        a = hi; b = lo;
    }
    SF_HD SF_INLINE static Elem max3(Elem a, Elem b, Elem c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t hi;
        asm("vmax3.s32 %0, %1, %2, %3;" : "=r"(hi) : "r"(a), "r"(b), "r"(c));
        return hi;
#else
        return max2(max2(a, b), c);
#endif
    }
    SF_HD SF_INLINE static Elem min3(Elem a, Elem b, Elem c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t lo;
        asm("vmin3.s32 %0, %1, %2, %3;" : "=r"(lo) : "r"(a), "r"(b), "r"(c));
        return lo;
#else
        return min2(min2(a, b), c);
#endif
    }
    SF_HD SF_INLINE static Elem med3(Elem a, Elem b, Elem c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t hi, lo, tmp, mid;
        asm("vmax3.s32 %0, %1, %2, %3;" : "=r"(hi) : "r"(a), "r"(b), "r"(c));
        asm("vmin3.s32 %0, %1, %2, %3;" : "=r"(lo) : "r"(a), "r"(b), "r"(c));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
        return mid;
#elif defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_smed3(a, b, c);
#else
        Elem t0 = max2(a, b), t1 = min2(a, b);
        return max2(t1, min2(t0, c));
#endif
    }
    // Descending Sort3: a = max, b = med, c = min (4 PTX insns on SM90/SM100; 3 insns on CDNA4)
    SF_HD SF_INLINE static void sort3(Elem& a, Elem& b, Elem& c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t hi, lo, tmp, mid;
        asm("vmax3.s32 %0, %1, %2, %3;" : "=r"(hi) : "r"(a), "r"(b), "r"(c));
        asm("vmin3.s32 %0, %1, %2, %3;" : "=r"(lo) : "r"(a), "r"(b), "r"(c));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
        a = hi; b = mid; c = lo;
#elif defined(__HIP_DEVICE_COMPILE__)
        int32_t hi = max3(a, b, c);
        int32_t mid = __builtin_amdgcn_smed3(a, b, c);
        int32_t lo = min3(a, b, c);
        a = hi; b = mid; c = lo;
#else
        Elem hi = max3(a, b, c);
        Elem lo = min3(a, b, c);
        Elem mid = a ^ b ^ c ^ hi ^ lo;
        a = hi; b = mid; c = lo;
#endif
    }
    SF_HD SF_INLINE static void maxmed3(Elem& a, Elem& b, Elem c) {
        Elem t0 = max2(a, b), t1 = min2(a, b);
        a = max2(t0, c);
        b = max2(t1, min2(t0, c));
    }
    SF_HD SF_INLINE static void maxmin3(Elem& a, Elem b, Elem& c) {
        Elem hi = max3(a, b, c), lo = min3(a, b, c);
        a = hi; c = lo;
    }
    SF_HD SF_INLINE static void medmin3(Elem a, Elem& b, Elem& c) {
        Elem t0 = max2(a, b), t1 = min2(a, b);
        Elem lo = min2(t1, c);
        b = max2(t1, min2(t0, c));
        c = lo;
    }
};

// Policy B: Lossless 64-bit Packed (IEEE-754 FP32 score + (i<<shift)|j expert index)
// Exact bit-for-bit FP32 Top-K on NVIDIA SM80/90/100, AMD CDNA4, and Host CPU!
struct OpsLosslessKV64 {
    using Elem = uint64_t;

    SF_HD SF_INLINE static Elem make(float score, uint32_t packed_ij) {
        return pack_f32_idx_u64(score, packed_ij);
    }
    SF_HD SF_INLINE static Elem max2(Elem a, Elem b) { return a > b ? a : b; }
    SF_HD SF_INLINE static Elem min2(Elem a, Elem b) { return a < b ? a : b; }
    SF_HD SF_INLINE static void sort2(Elem& a, Elem& b) {
        Elem hi = max2(a, b), lo = min2(a, b);
        a = hi; b = lo;
    }
    SF_HD SF_INLINE static Elem max3(Elem a, Elem b, Elem c) { return max2(max2(a, b), c); }
    SF_HD SF_INLINE static Elem min3(Elem a, Elem b, Elem c) { return min2(min2(a, b), c); }
    SF_HD SF_INLINE static Elem med3(Elem a, Elem b, Elem c) {
        Elem t0 = max2(a, b), t1 = min2(a, b);
        return max2(t1, min2(t0, c));
    }
    SF_HD SF_INLINE static void sort3(Elem& a, Elem& b, Elem& c) {
        Elem hi = max3(a, b, c);
        Elem lo = min3(a, b, c);
        Elem mid = a ^ b ^ c ^ hi ^ lo;
        a = hi; b = mid; c = lo;
    }
    SF_HD SF_INLINE static void maxmed3(Elem& a, Elem& b, Elem c) {
        Elem t0 = max2(a, b), t1 = min2(a, b);
        a = max2(t0, c);
        b = max2(t1, min2(t0, c));
    }
    SF_HD SF_INLINE static void maxmin3(Elem& a, Elem b, Elem& c) {
        Elem hi = max3(a, b, c), lo = min3(a, b, c);
        a = hi; c = lo;
    }
    SF_HD SF_INLINE static void medmin3(Elem a, Elem& b, Elem& c) {
        Elem t0 = max2(a, b), t1 = min2(a, b);
        Elem lo = min2(t1, c);
        b = max2(t1, min2(t0, c));
        c = lo;
    }
};

// Policy C: AMD CDNA 4 (MI355X) Native FP32 v_med3_f32 / v_max3_f32 / v_min3_f32 (Score-Only / Fast Track)
// Uses __builtin_amdgcn_fmed3f on ROCm/HIP (3 VALU insns per Sort3, 2 insns per MaxMed3, 1 insn per Max3!)
// and NVIDIA SM90/SM100 float-as-sortable-i32 DPX-3 on CUDA!
struct OpsCDNA4ScoreF32 {
    using Elem = float;

    SF_HD SF_INLINE static Elem make(float score, uint32_t) { return score; }
    SF_HD SF_INLINE static Elem max2(Elem a, Elem b) { return fmaxf(a, b); }
    SF_HD SF_INLINE static Elem min2(Elem a, Elem b) { return fminf(a, b); }
    SF_HD SF_INLINE static void sort2(Elem& a, Elem& b) {
        float hi = fmaxf(a, b), lo = fminf(a, b);
        a = hi; b = lo;
    }
    SF_HD SF_INLINE static Elem max3(Elem a, Elem b, Elem c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t hi;
        int32_t ia = float_to_sortable_i32(a), ib = float_to_sortable_i32(b), ic = float_to_sortable_i32(c);
        asm("vmax3.s32 %0, %1, %2, %3;" : "=r"(hi) : "r"(ia), "r"(ib), "r"(ic));
        return sortable_i32_to_float(hi);
#else
        return fmaxf(fmaxf(a, b), c); // LLVM AMDGPU lowers directly to v_max3_f32
#endif
    }
    SF_HD SF_INLINE static Elem min3(Elem a, Elem b, Elem c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t lo;
        int32_t ia = float_to_sortable_i32(a), ib = float_to_sortable_i32(b), ic = float_to_sortable_i32(c);
        asm("vmin3.s32 %0, %1, %2, %3;" : "=r"(lo) : "r"(ia), "r"(ib), "r"(ic));
        return sortable_i32_to_float(lo);
#else
        return fminf(fminf(a, b), c); // LLVM AMDGPU lowers directly to v_min3_f32
#endif
    }
    SF_HD SF_INLINE static Elem med3(Elem a, Elem b, Elem c) {
#if defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_fmed3f(a, b, c); // Single-cycle CDNA 4 native v_med3_f32!
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t ia = float_to_sortable_i32(a), ib = float_to_sortable_i32(b), ic = float_to_sortable_i32(c);
        int32_t hi, lo, tmp, mid;
        asm("vmax3.s32 %0, %1, %2, %3;" : "=r"(hi) : "r"(ia), "r"(ib), "r"(ic));
        asm("vmin3.s32 %0, %1, %2, %3;" : "=r"(lo) : "r"(ia), "r"(ib), "r"(ic));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(ia), "r"(ib), "r"(ic));
        asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
        return sortable_i32_to_float(mid);
#else
        float t0 = fmaxf(a, b), t1 = fminf(a, b);
        return fmaxf(t1, fminf(t0, c));
#endif
    }
    SF_HD SF_INLINE static void sort3(Elem& a, Elem& b, Elem& c) {
#if defined(__HIP_DEVICE_COMPILE__)
        float hi = fmaxf(fmaxf(a, b), c);
        float mid = __builtin_amdgcn_fmed3f(a, b, c);
        float lo = fminf(fminf(a, b), c);
        a = hi; b = mid; c = lo;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        int32_t ia = float_to_sortable_i32(a), ib = float_to_sortable_i32(b), ic = float_to_sortable_i32(c);
        OpsBlackwellDPX32::sort3(ia, ib, ic);
        a = sortable_i32_to_float(ia);
        b = sortable_i32_to_float(ib);
        c = sortable_i32_to_float(ic);
#else
        float hi = fmaxf(fmaxf(a, b), c);
        float lo = fminf(fminf(a, b), c);
        float mid = med3(a, b, c);
        a = hi; b = mid; c = lo;
#endif
    }
    SF_HD SF_INLINE static void maxmed3(Elem& a, Elem& b, Elem c) {
#if defined(__HIP_DEVICE_COMPILE__)
        float hi = fmaxf(fmaxf(a, b), c);
        float mid = __builtin_amdgcn_fmed3f(a, b, c);
        a = hi; b = mid;
#else
        float t0 = fmaxf(a, b), t1 = fminf(a, b);
        a = fmaxf(t0, c);
        b = fmaxf(t1, fminf(t0, c));
#endif
    }
    SF_HD SF_INLINE static void maxmin3(Elem& a, Elem b, Elem& c) {
        float hi = max3(a, b, c), lo = min3(a, b, c);
        a = hi; c = lo;
    }
    SF_HD SF_INLINE static void medmin3(Elem a, Elem& b, Elem& c) {
#if defined(__HIP_DEVICE_COMPILE__)
        float mid = __builtin_amdgcn_fmed3f(a, b, c);
        float lo = fminf(fminf(a, b), c);
        b = mid; c = lo;
#else
        float t0 = fmaxf(a, b), t1 = fminf(a, b);
        float lo = fminf(t1, c);
        b = fmaxf(t1, fminf(t0, c));
        c = lo;
#endif
    }
};

// ============================================================================
// 3. Formally Verified HyperbolaNet(K) Circuits (K = 4, 8, 16, 32; DPX-3/CDNA4 & 2-CE)
// ============================================================================

// hyperbola_K4_top4_dpx3_D1: K=4, H(K)=8 (7 active wires), D=1, Sort3=1, Sort2=2, SM100_DPX=3, CDNA4_vmed3=3
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.000s, 17v/45c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_4_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[7];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    // Layer 0
    w[2] = Ops::max3(w[2], w[3], w[4]);
    w[1] = Ops::max2(w[1], w[5]);
    w[0] = Ops::max2(w[0], w[6]);
    out_elems[1] = w[0];
    out_elems[2] = w[1];
    out_elems[3] = w[2];
}

// hyperbola_K4_sorted_top4_dpx3_D2: K=4, H(K)=8 (7 active wires), D=2, Sort3=3, Sort2=0, SM100_DPX=7, CDNA4_vmed3=5
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.000s, 21v/67c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_sorted_topk_4_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[7];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    // Layer 0
    w[2] = Ops::max3(w[2], w[3], w[4]);
    Ops::maxmed3(w[0], w[1], w[5]);
    // Layer 1
    Ops::maxmed3(w[1], w[2], w[6]);
    out_elems[1] = w[0];
    out_elems[2] = w[1];
    out_elems[3] = w[2];
}

// hyperbola_K4_top4_ce2_D2: K=4, H(K)=8 (7 active wires), D=2, Sort3=0, Sort2=4, SM100_DPX=4, CDNA4_vmed3=4
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.000s, 18v/43c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_4_ce2_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[7];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    // Layer 0
    w[1] = Ops::max2(w[1], w[5]);
    w[0] = Ops::max2(w[0], w[6]);
    w[3] = Ops::max2(w[3], w[4]);
    // Layer 1
    w[2] = Ops::max2(w[2], w[3]);
    out_elems[1] = w[0];
    out_elems[2] = w[1];
    out_elems[3] = w[2];
}

// hyperbola_K8_top8_dpx3_D3: K=8, H(K)=20 (19 active wires), D=3, Sort3=10, Sort2=1, SM100_DPX=27, CDNA4_vmed3=20
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.000s, 54v/193c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[19];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u);
    w[10] = Ops::make(A[2] + B[1], 33u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u);
    w[16] = Ops::make(A[3] + B[1], 49u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    // Layer 0
    w[13] = Ops::max3(w[13], w[15], w[16]);
    w[9] = Ops::max3(w[9], w[17], w[18]);
    Ops::maxmed3(w[5], w[6], w[11]);
    Ops::sort3(w[3], w[7], w[8]);
    Ops::maxmed3(w[2], w[4], w[12]);
    Ops::sort2(w[0], w[1]);
    // Layer 1
    Ops::maxmed3(w[5], w[6], w[10]);
    Ops::maxmed3(w[4], w[7], w[14]);
    Ops::maxmed3(w[1], w[8], w[9]);
    // Layer 2
    w[6] = Ops::max3(w[6], w[7], w[8]);
    Ops::maxmed3(w[3], w[4], w[13]);
    out_elems[1] = w[0];
    out_elems[2] = w[1];
    out_elems[3] = w[2];
    out_elems[4] = w[3];
    out_elems[5] = w[4];
    out_elems[6] = w[5];
    out_elems[7] = w[6];
}

// hyperbola_K8_sorted_top8_dpx3_D4: K=8, H(K)=20 (19 active wires), D=4, Sort3=13, Sort2=4, SM100_DPX=45, CDNA4_vmed3=35
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.000s, 75v/271c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_sorted_topk_8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[19];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u);
    w[10] = Ops::make(A[2] + B[1], 33u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u);
    w[16] = Ops::make(A[3] + B[1], 49u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    // Layer 0
    w[13] = Ops::max3(w[13], w[15], w[18]);
    Ops::maxmed3(w[11], w[12], w[14]);
    Ops::sort3(w[5], w[8], w[10]);
    Ops::maxmed3(w[3], w[7], w[9]);
    Ops::sort3(w[2], w[4], w[6]);
    w[16] = Ops::max2(w[16], w[17]);
    Ops::sort2(w[0], w[1]);
    // Layer 1
    w[6] = Ops::max3(w[6], w[8], w[16]);
    Ops::sort3(w[3], w[4], w[5]);
    Ops::maxmed3(w[1], w[12], w[13]);
    Ops::sort2(w[7], w[11]);
    // Layer 2
    Ops::maxmed3(w[5], w[6], w[7]);
    Ops::sort3(w[1], w[3], w[4]);
    Ops::sort2(w[10], w[11]);
    // Layer 3
    w[6] = Ops::max3(w[6], w[10], w[12]);
    Ops::maxmed3(w[4], w[5], w[11]);
    Ops::sort3(w[1], w[2], w[3]);
    out_elems[1] = w[0];
    out_elems[2] = w[1];
    out_elems[3] = w[2];
    out_elems[4] = w[3];
    out_elems[5] = w[4];
    out_elems[6] = w[5];
    out_elems[7] = w[6];
}

// hyperbola_K8_top8_ce2_D3: K=8, H(K)=20 (19 active wires), D=3, Sort3=0, Sort2=19, SM100_DPX=26, CDNA4_vmed3=26
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.000s, 60v/161c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_8_ce2_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[19];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u);
    w[10] = Ops::make(A[2] + B[1], 33u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u);
    w[16] = Ops::make(A[3] + B[1], 49u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[18]);
    w[14] = Ops::max2(w[14], w[16]);
    w[1] = Ops::max2(w[1], w[17]);
    w[10] = Ops::max2(w[10], w[12]);
    Ops::sort2(w[6], w[7]);
    Ops::sort2(w[5], w[9]);
    Ops::sort2(w[4], w[8]);
    Ops::sort2(w[3], w[11]);
    // Layer 1
    w[7] = Ops::max2(w[7], w[11]);
    Ops::sort2(w[6], w[9]);
    Ops::sort2(w[5], w[10]);
    w[4] = Ops::max2(w[4], w[13]);
    w[3] = Ops::max2(w[3], w[15]);
    Ops::sort2(w[2], w[8]);
    // Layer 2
    w[6] = Ops::max2(w[6], w[10]);
    w[5] = Ops::max2(w[5], w[8]);
    w[4] = Ops::max2(w[4], w[7]);
    w[3] = Ops::max2(w[3], w[9]);
    w[2] = Ops::max2(w[2], w[14]);
    out_elems[1] = w[0];
    out_elems[2] = w[1];
    out_elems[3] = w[2];
    out_elems[4] = w[3];
    out_elems[5] = w[4];
    out_elems[6] = w[5];
    out_elems[7] = w[6];
}

// hyperbola_K16_top16_dpx3_D5: K=16, H(K)=50 (49 active wires), D=5, Sort3=19, Sort2=32, SM100_DPX=103, CDNA4_vmed3=87
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.002s, 173v/579c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_16_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[49];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u);
    w[10] = Ops::make(A[2] + B[1], 33u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u);
    w[16] = Ops::make(A[3] + B[1], 49u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    w[19] = Ops::make(A[2] + B[2], 34u);
    w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u);
    w[22] = Ops::make(A[1] + B[4], 20u);
    w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u);
    w[25] = Ops::make(A[9] + B[0], 144u);
    w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 160u);
    w[28] = Ops::make(A[2] + B[3], 35u);
    w[29] = Ops::make(A[3] + B[2], 50u);
    w[30] = Ops::make(A[1] + B[5], 21u);
    w[31] = Ops::make(A[5] + B[1], 81u);
    w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 176u);
    w[34] = Ops::make(A[0] + B[12], 12u);
    w[35] = Ops::make(A[12] + B[0], 192u);
    w[36] = Ops::make(A[1] + B[6], 22u);
    w[37] = Ops::make(A[6] + B[1], 97u);
    w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 208u);
    w[40] = Ops::make(A[2] + B[4], 36u);
    w[41] = Ops::make(A[4] + B[2], 66u);
    w[42] = Ops::make(A[0] + B[14], 14u);
    w[43] = Ops::make(A[14] + B[0], 224u);
    w[44] = Ops::make(A[3] + B[3], 51u);
    w[45] = Ops::make(A[1] + B[7], 23u);
    w[46] = Ops::make(A[7] + B[1], 113u);
    w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 240u);
    // Layer 0
    Ops::maxmed3(w[29], w[37], w[40]);
    Ops::maxmin3(w[28], w[31], w[45]);
    Ops::sort3(w[22], w[23], w[30]);
    Ops::maxmed3(w[16], w[19], w[36]);
    w[44] = Ops::max2(w[44], w[46]);
    w[15] = Ops::max2(w[15], w[41]);
    Ops::sort2(w[9], w[10]);
    w[47] = Ops::max2(w[47], w[1]);
    w[42] = Ops::max2(w[42], w[3]);
    w[38] = Ops::max2(w[38], w[6]);
    w[34] = Ops::max2(w[34], w[8]);
    w[32] = Ops::max2(w[32], w[12]);
    w[26] = Ops::max2(w[26], w[14]);
    w[24] = Ops::max2(w[24], w[18]);
    w[20] = Ops::max2(w[20], w[21]);
    w[17] = Ops::max2(w[17], w[25]);
    w[13] = Ops::max2(w[13], w[27]);
    w[11] = Ops::max2(w[11], w[33]);
    w[7] = Ops::max2(w[7], w[35]);
    w[5] = Ops::max2(w[5], w[39]);
    w[2] = Ops::max2(w[2], w[43]);
    w[0] = Ops::max2(w[0], w[48]);
    // Layer 1
    w[37] = Ops::max3(w[37], w[44], w[45]);
    Ops::sort3(w[23], w[28], w[29]);
    Ops::sort3(w[15], w[19], w[22]);
    Ops::sort2(w[13], w[47]);
    Ops::sort2(w[11], w[42]);
    Ops::sort2(w[7], w[38]);
    Ops::sort2(w[5], w[34]);
    Ops::sort2(w[2], w[32]);
    // Layer 2
    Ops::maxmed3(w[22], w[28], w[30]);
    Ops::sort3(w[16], w[19], w[37]);
    Ops::sort3(w[10], w[15], w[23]);
    Ops::sort3(w[24], w[34], w[47]);
    Ops::sort3(w[20], w[32], w[42]);
    Ops::sort3(w[17], w[26], w[38]);
    // Layer 3
    w[28] = Ops::max3(w[28], w[29], w[37]);
    Ops::sort3(w[19], w[22], w[23]);
    Ops::sort3(w[10], w[15], w[16]);
    Ops::sort3(w[38], w[42], w[47]);
    Ops::sort3(w[26], w[32], w[34]);
    Ops::sort3(w[17], w[20], w[24]);
    // Layer 4
    w[47] = Ops::max2(w[47], w[4]);
    w[42] = Ops::max2(w[42], w[9]);
    w[38] = Ops::max2(w[38], w[10]);
    w[34] = Ops::max2(w[34], w[15]);
    w[32] = Ops::max2(w[32], w[16]);
    w[26] = Ops::max2(w[26], w[19]);
    w[24] = Ops::max2(w[24], w[22]);
    w[20] = Ops::max2(w[20], w[23]);
    w[17] = Ops::max2(w[17], w[28]);
    out_elems[1] = w[0];
    out_elems[2] = w[2];
    out_elems[3] = w[5];
    out_elems[4] = w[7];
    out_elems[5] = w[11];
    out_elems[6] = w[13];
    out_elems[7] = w[17];
    out_elems[8] = w[20];
    out_elems[9] = w[24];
    out_elems[10] = w[26];
    out_elems[11] = w[32];
    out_elems[12] = w[34];
    out_elems[13] = w[38];
    out_elems[14] = w[42];
    out_elems[15] = w[47];
}

// hyperbola_K16_sorted_top16_dpx3_D8: K=16, H(K)=50 (49 active wires), D=8, Sort3=28, Sort2=39, SM100_DPX=153, CDNA4_vmed3=128
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.004s, 228v/789c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_sorted_topk_16_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[49];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u);
    w[10] = Ops::make(A[2] + B[1], 33u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u);
    w[16] = Ops::make(A[3] + B[1], 49u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    w[19] = Ops::make(A[2] + B[2], 34u);
    w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u);
    w[22] = Ops::make(A[1] + B[4], 20u);
    w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u);
    w[25] = Ops::make(A[9] + B[0], 144u);
    w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 160u);
    w[28] = Ops::make(A[2] + B[3], 35u);
    w[29] = Ops::make(A[3] + B[2], 50u);
    w[30] = Ops::make(A[1] + B[5], 21u);
    w[31] = Ops::make(A[5] + B[1], 81u);
    w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 176u);
    w[34] = Ops::make(A[0] + B[12], 12u);
    w[35] = Ops::make(A[12] + B[0], 192u);
    w[36] = Ops::make(A[1] + B[6], 22u);
    w[37] = Ops::make(A[6] + B[1], 97u);
    w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 208u);
    w[40] = Ops::make(A[2] + B[4], 36u);
    w[41] = Ops::make(A[4] + B[2], 66u);
    w[42] = Ops::make(A[0] + B[14], 14u);
    w[43] = Ops::make(A[14] + B[0], 224u);
    w[44] = Ops::make(A[3] + B[3], 51u);
    w[45] = Ops::make(A[1] + B[7], 23u);
    w[46] = Ops::make(A[7] + B[1], 113u);
    w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 240u);
    // Layer 0
    Ops::maxmed3(w[29], w[37], w[40]);
    Ops::maxmin3(w[28], w[31], w[45]);
    Ops::sort3(w[22], w[23], w[30]);
    Ops::maxmed3(w[16], w[19], w[36]);
    w[44] = Ops::max2(w[44], w[46]);
    w[15] = Ops::max2(w[15], w[41]);
    Ops::sort2(w[9], w[10]);
    w[47] = Ops::max2(w[47], w[1]);
    w[42] = Ops::max2(w[42], w[3]);
    w[38] = Ops::max2(w[38], w[6]);
    w[34] = Ops::max2(w[34], w[8]);
    w[32] = Ops::max2(w[32], w[12]);
    w[26] = Ops::max2(w[26], w[14]);
    w[24] = Ops::max2(w[24], w[18]);
    w[20] = Ops::max2(w[20], w[21]);
    w[17] = Ops::max2(w[17], w[25]);
    w[13] = Ops::max2(w[13], w[27]);
    w[11] = Ops::max2(w[11], w[33]);
    w[7] = Ops::max2(w[7], w[35]);
    w[5] = Ops::max2(w[5], w[39]);
    w[2] = Ops::max2(w[2], w[43]);
    w[0] = Ops::max2(w[0], w[48]);
    // Layer 1
    w[37] = Ops::max3(w[37], w[44], w[45]);
    Ops::sort3(w[23], w[28], w[29]);
    Ops::sort3(w[15], w[19], w[22]);
    Ops::sort2(w[13], w[47]);
    Ops::sort2(w[11], w[42]);
    Ops::sort2(w[7], w[38]);
    Ops::sort2(w[5], w[34]);
    Ops::sort2(w[2], w[32]);
    Ops::sort2(w[0], w[26]);
    // Layer 2
    Ops::maxmed3(w[22], w[28], w[30]);
    Ops::sort3(w[16], w[19], w[37]);
    Ops::sort3(w[10], w[15], w[23]);
    Ops::sort3(w[24], w[34], w[47]);
    Ops::sort3(w[20], w[32], w[42]);
    Ops::sort3(w[17], w[26], w[38]);
    Ops::sort2(w[5], w[13]);
    Ops::sort2(w[2], w[11]);
    Ops::sort2(w[0], w[7]);
    // Layer 3
    w[28] = Ops::max3(w[28], w[29], w[37]);
    Ops::sort3(w[19], w[22], w[23]);
    Ops::sort3(w[10], w[15], w[16]);
    Ops::sort3(w[38], w[42], w[47]);
    Ops::sort3(w[26], w[32], w[34]);
    Ops::sort3(w[17], w[20], w[24]);
    Ops::sort3(w[7], w[11], w[13]);
    Ops::sort3(w[0], w[2], w[5]);
    // Layer 4
    w[47] = Ops::max2(w[47], w[4]);
    w[42] = Ops::max2(w[42], w[9]);
    w[38] = Ops::max2(w[38], w[10]);
    w[34] = Ops::max2(w[34], w[15]);
    w[32] = Ops::max2(w[32], w[16]);
    w[26] = Ops::max2(w[26], w[19]);
    w[24] = Ops::max2(w[24], w[22]);
    w[20] = Ops::max2(w[20], w[23]);
    w[17] = Ops::max2(w[17], w[28]);
    // Layer 5
    Ops::sort3(w[17], w[26], w[38]);
    Ops::sort2(w[13], w[47]);
    Ops::sort2(w[11], w[42]);
    // Layer 6
    Ops::sort3(w[24], w[34], w[47]);
    Ops::sort3(w[20], w[32], w[42]);
    Ops::sort2(w[5], w[13]);
    // Layer 7
    Ops::sort3(w[38], w[42], w[47]);
    Ops::sort3(w[26], w[32], w[34]);
    Ops::sort3(w[17], w[20], w[24]);
    Ops::sort3(w[7], w[11], w[13]);
    out_elems[1] = w[0];
    out_elems[2] = w[2];
    out_elems[3] = w[5];
    out_elems[4] = w[7];
    out_elems[5] = w[11];
    out_elems[6] = w[13];
    out_elems[7] = w[17];
    out_elems[8] = w[20];
    out_elems[9] = w[24];
    out_elems[10] = w[26];
    out_elems[11] = w[32];
    out_elems[12] = w[34];
    out_elems[13] = w[38];
    out_elems[14] = w[42];
    out_elems[15] = w[47];
}

// hyperbola_K16_top16_ce2_D7: K=16, H(K)=50 (49 active wires), D=7, Sort3=0, Sort2=72, SM100_DPX=110, CDNA4_vmed3=110
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.002s, 196v/553c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_16_ce2_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[49];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 16u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u);
    w[4] = Ops::make(A[1] + B[1], 17u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u);
    w[10] = Ops::make(A[2] + B[1], 33u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u);
    w[16] = Ops::make(A[3] + B[1], 49u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    w[19] = Ops::make(A[2] + B[2], 34u);
    w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u);
    w[22] = Ops::make(A[1] + B[4], 20u);
    w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u);
    w[25] = Ops::make(A[9] + B[0], 144u);
    w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 160u);
    w[28] = Ops::make(A[2] + B[3], 35u);
    w[29] = Ops::make(A[3] + B[2], 50u);
    w[30] = Ops::make(A[1] + B[5], 21u);
    w[31] = Ops::make(A[5] + B[1], 81u);
    w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 176u);
    w[34] = Ops::make(A[0] + B[12], 12u);
    w[35] = Ops::make(A[12] + B[0], 192u);
    w[36] = Ops::make(A[1] + B[6], 22u);
    w[37] = Ops::make(A[6] + B[1], 97u);
    w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 208u);
    w[40] = Ops::make(A[2] + B[4], 36u);
    w[41] = Ops::make(A[4] + B[2], 66u);
    w[42] = Ops::make(A[0] + B[14], 14u);
    w[43] = Ops::make(A[14] + B[0], 224u);
    w[44] = Ops::make(A[3] + B[3], 51u);
    w[45] = Ops::make(A[1] + B[7], 23u);
    w[46] = Ops::make(A[7] + B[1], 113u);
    w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 240u);
    // Layer 0
    w[41] = Ops::max2(w[41], w[44]);
    w[30] = Ops::max2(w[30], w[40]);
    w[29] = Ops::max2(w[29], w[46]);
    w[28] = Ops::max2(w[28], w[37]);
    w[23] = Ops::max2(w[23], w[45]);
    Ops::sort2(w[19], w[22]);
    w[16] = Ops::max2(w[16], w[36]);
    Ops::sort2(w[15], w[31]);
    Ops::sort2(w[9], w[10]);
    w[47] = Ops::max2(w[47], w[1]);
    w[42] = Ops::max2(w[42], w[3]);
    w[38] = Ops::max2(w[38], w[6]);
    w[34] = Ops::max2(w[34], w[8]);
    w[32] = Ops::max2(w[32], w[12]);
    w[26] = Ops::max2(w[26], w[14]);
    w[24] = Ops::max2(w[24], w[18]);
    w[20] = Ops::max2(w[20], w[21]);
    w[17] = Ops::max2(w[17], w[25]);
    w[13] = Ops::max2(w[13], w[27]);
    w[11] = Ops::max2(w[11], w[33]);
    w[7] = Ops::max2(w[7], w[35]);
    w[5] = Ops::max2(w[5], w[39]);
    w[2] = Ops::max2(w[2], w[43]);
    w[0] = Ops::max2(w[0], w[48]);
    // Layer 1
    Ops::sort2(w[28], w[30]);
    w[22] = Ops::max2(w[22], w[41]);
    Ops::sort2(w[19], w[23]);
    Ops::sort2(w[15], w[29]);
    Ops::sort2(w[17], w[47]);
    Ops::sort2(w[13], w[42]);
    Ops::sort2(w[11], w[38]);
    Ops::sort2(w[7], w[34]);
    Ops::sort2(w[5], w[32]);
    Ops::sort2(w[2], w[26]);
    // Layer 2
    Ops::sort2(w[7], w[13]);
    w[29] = Ops::max2(w[29], w[31]);
    Ops::sort2(w[22], w[23]);
    w[16] = Ops::max2(w[16], w[30]);
    Ops::sort2(w[15], w[19]);
    Ops::sort2(w[10], w[28]);
    Ops::sort2(w[32], w[47]);
    Ops::sort2(w[26], w[42]);
    Ops::sort2(w[24], w[38]);
    Ops::sort2(w[20], w[34]);
    // Layer 3
    Ops::sort2(w[13], w[17]);
    w[23] = Ops::max2(w[23], w[29]);
    Ops::sort2(w[22], w[28]);
    Ops::sort2(w[16], w[19]);
    Ops::sort2(w[10], w[15]);
    Ops::sort2(w[38], w[47]);
    Ops::sort2(w[34], w[42]);
    Ops::sort2(w[24], w[32]);
    Ops::sort2(w[20], w[26]);
    // Layer 4
    Ops::sort2(w[23], w[28]);
    Ops::sort2(w[19], w[22]);
    Ops::sort2(w[15], w[16]);
    Ops::sort2(w[42], w[47]);
    Ops::sort2(w[34], w[38]);
    Ops::sort2(w[26], w[32]);
    Ops::sort2(w[20], w[24]);
    // Layer 5
    w[17] = Ops::max2(w[17], w[28]);
    w[47] = Ops::max2(w[47], w[4]);
    w[42] = Ops::max2(w[42], w[9]);
    Ops::sort2(w[22], w[23]);
    Ops::sort2(w[16], w[19]);
    Ops::sort2(w[10], w[15]);
    // Layer 6
    w[38] = Ops::max2(w[38], w[10]);
    w[34] = Ops::max2(w[34], w[15]);
    w[32] = Ops::max2(w[32], w[16]);
    w[26] = Ops::max2(w[26], w[19]);
    w[24] = Ops::max2(w[24], w[22]);
    w[20] = Ops::max2(w[20], w[23]);
    out_elems[1] = w[0];
    out_elems[2] = w[2];
    out_elems[3] = w[5];
    out_elems[4] = w[7];
    out_elems[5] = w[11];
    out_elems[6] = w[13];
    out_elems[7] = w[17];
    out_elems[8] = w[20];
    out_elems[9] = w[24];
    out_elems[10] = w[26];
    out_elems[11] = w[32];
    out_elems[12] = w[34];
    out_elems[13] = w[38];
    out_elems[14] = w[42];
    out_elems[15] = w[47];
}

// hyperbola_K32_top32_dpx3_D11: K=32, H(K)=119 (118 active wires), D=11, Sort3=55, Sort2=134, SM100_DPX=399, CDNA4_vmed3=346
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.056s, 554v/1870c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_32_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[118];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 32u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u);
    w[4] = Ops::make(A[1] + B[1], 33u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u);
    w[10] = Ops::make(A[2] + B[1], 65u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u);
    w[16] = Ops::make(A[3] + B[1], 97u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u);
    w[19] = Ops::make(A[2] + B[2], 66u);
    w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 256u);
    w[22] = Ops::make(A[1] + B[4], 36u);
    w[23] = Ops::make(A[4] + B[1], 129u);
    w[24] = Ops::make(A[0] + B[9], 9u);
    w[25] = Ops::make(A[9] + B[0], 288u);
    w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 320u);
    w[28] = Ops::make(A[2] + B[3], 67u);
    w[29] = Ops::make(A[3] + B[2], 98u);
    w[30] = Ops::make(A[1] + B[5], 37u);
    w[31] = Ops::make(A[5] + B[1], 161u);
    w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 352u);
    w[34] = Ops::make(A[0] + B[12], 12u);
    w[35] = Ops::make(A[12] + B[0], 384u);
    w[36] = Ops::make(A[1] + B[6], 38u);
    w[37] = Ops::make(A[6] + B[1], 193u);
    w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 416u);
    w[40] = Ops::make(A[2] + B[4], 68u);
    w[41] = Ops::make(A[4] + B[2], 130u);
    w[42] = Ops::make(A[0] + B[14], 14u);
    w[43] = Ops::make(A[14] + B[0], 448u);
    w[44] = Ops::make(A[3] + B[3], 99u);
    w[45] = Ops::make(A[1] + B[7], 39u);
    w[46] = Ops::make(A[7] + B[1], 225u);
    w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 480u);
    w[49] = Ops::make(A[0] + B[16], 16u);
    w[50] = Ops::make(A[16] + B[0], 512u);
    w[51] = Ops::make(A[2] + B[5], 69u);
    w[52] = Ops::make(A[5] + B[2], 162u);
    w[53] = Ops::make(A[1] + B[8], 40u);
    w[54] = Ops::make(A[8] + B[1], 257u);
    w[55] = Ops::make(A[0] + B[17], 17u);
    w[56] = Ops::make(A[17] + B[0], 544u);
    w[57] = Ops::make(A[0] + B[18], 18u);
    w[58] = Ops::make(A[18] + B[0], 576u);
    w[59] = Ops::make(A[3] + B[4], 100u);
    w[60] = Ops::make(A[4] + B[3], 131u);
    w[61] = Ops::make(A[1] + B[9], 41u);
    w[62] = Ops::make(A[9] + B[1], 289u);
    w[63] = Ops::make(A[0] + B[19], 19u);
    w[64] = Ops::make(A[19] + B[0], 608u);
    w[65] = Ops::make(A[2] + B[6], 70u);
    w[66] = Ops::make(A[6] + B[2], 194u);
    w[67] = Ops::make(A[0] + B[20], 20u);
    w[68] = Ops::make(A[20] + B[0], 640u);
    w[69] = Ops::make(A[1] + B[10], 42u);
    w[70] = Ops::make(A[10] + B[1], 321u);
    w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 672u);
    w[73] = Ops::make(A[0] + B[22], 22u);
    w[74] = Ops::make(A[22] + B[0], 704u);
    w[75] = Ops::make(A[3] + B[5], 101u);
    w[76] = Ops::make(A[5] + B[3], 163u);
    w[77] = Ops::make(A[2] + B[7], 71u);
    w[78] = Ops::make(A[7] + B[2], 226u);
    w[79] = Ops::make(A[1] + B[11], 43u);
    w[80] = Ops::make(A[11] + B[1], 353u);
    w[81] = Ops::make(A[0] + B[23], 23u);
    w[82] = Ops::make(A[23] + B[0], 736u);
    w[83] = Ops::make(A[4] + B[4], 132u);
    w[84] = Ops::make(A[0] + B[24], 24u);
    w[85] = Ops::make(A[24] + B[0], 768u);
    w[86] = Ops::make(A[1] + B[12], 44u);
    w[87] = Ops::make(A[12] + B[1], 385u);
    w[88] = Ops::make(A[0] + B[25], 25u);
    w[89] = Ops::make(A[25] + B[0], 800u);
    w[90] = Ops::make(A[2] + B[8], 72u);
    w[91] = Ops::make(A[8] + B[2], 258u);
    w[92] = Ops::make(A[0] + B[26], 26u);
    w[93] = Ops::make(A[26] + B[0], 832u);
    w[94] = Ops::make(A[3] + B[6], 102u);
    w[95] = Ops::make(A[6] + B[3], 195u);
    w[96] = Ops::make(A[1] + B[13], 45u);
    w[97] = Ops::make(A[13] + B[1], 417u);
    w[98] = Ops::make(A[0] + B[27], 27u);
    w[99] = Ops::make(A[27] + B[0], 864u);
    w[100] = Ops::make(A[0] + B[28], 28u);
    w[101] = Ops::make(A[28] + B[0], 896u);
    w[102] = Ops::make(A[4] + B[5], 133u);
    w[103] = Ops::make(A[5] + B[4], 164u);
    w[104] = Ops::make(A[2] + B[9], 73u);
    w[105] = Ops::make(A[9] + B[2], 290u);
    w[106] = Ops::make(A[1] + B[14], 46u);
    w[107] = Ops::make(A[14] + B[1], 449u);
    w[108] = Ops::make(A[0] + B[29], 29u);
    w[109] = Ops::make(A[29] + B[0], 928u);
    w[110] = Ops::make(A[0] + B[30], 30u);
    w[111] = Ops::make(A[30] + B[0], 960u);
    w[112] = Ops::make(A[3] + B[7], 103u);
    w[113] = Ops::make(A[7] + B[3], 227u);
    w[114] = Ops::make(A[1] + B[15], 47u);
    w[115] = Ops::make(A[15] + B[1], 481u);
    w[116] = Ops::make(A[0] + B[31], 31u);
    w[117] = Ops::make(A[31] + B[0], 992u);
    // Layer 0
    w[103] = Ops::max2(w[103], w[112]);
    w[95] = Ops::max2(w[95], w[102]);
    Ops::sort2(w[83], w[94]);
    Ops::sort2(w[75], w[76]);
    Ops::sort2(w[59], w[60]);
    Ops::sort2(w[65], w[41]);
    Ops::sort2(w[51], w[52]);
    Ops::sort2(w[40], w[66]);
    w[104] = Ops::max2(w[104], w[78]);
    w[90] = Ops::max2(w[90], w[91]);
    w[77] = Ops::max2(w[77], w[105]);
    Ops::sort2(w[45], w[46]);
    w[114] = Ops::max2(w[114], w[54]);
    w[106] = Ops::max2(w[106], w[62]);
    w[96] = Ops::max2(w[96], w[70]);
    w[86] = Ops::max2(w[86], w[80]);
    w[79] = Ops::max2(w[79], w[87]);
    w[69] = Ops::max2(w[69], w[97]);
    w[61] = Ops::max2(w[61], w[107]);
    w[53] = Ops::max2(w[53], w[115]);
    w[116] = Ops::max2(w[116], w[1]);
    w[110] = Ops::max2(w[110], w[3]);
    w[108] = Ops::max2(w[108], w[6]);
    w[100] = Ops::max2(w[100], w[8]);
    w[98] = Ops::max2(w[98], w[12]);
    w[92] = Ops::max2(w[92], w[14]);
    w[88] = Ops::max2(w[88], w[18]);
    w[84] = Ops::max2(w[84], w[21]);
    w[81] = Ops::max2(w[81], w[25]);
    w[73] = Ops::max2(w[73], w[27]);
    w[71] = Ops::max2(w[71], w[33]);
    w[67] = Ops::max2(w[67], w[35]);
    w[63] = Ops::max2(w[63], w[39]);
    w[57] = Ops::max2(w[57], w[43]);
    w[55] = Ops::max2(w[55], w[48]);
    w[49] = Ops::max2(w[49], w[50]);
    w[47] = Ops::max2(w[47], w[56]);
    w[42] = Ops::max2(w[42], w[58]);
    w[38] = Ops::max2(w[38], w[64]);
    w[34] = Ops::max2(w[34], w[68]);
    w[32] = Ops::max2(w[32], w[72]);
    w[26] = Ops::max2(w[26], w[74]);
    w[24] = Ops::max2(w[24], w[82]);
    w[20] = Ops::max2(w[20], w[85]);
    w[17] = Ops::max2(w[17], w[89]);
    w[13] = Ops::max2(w[13], w[93]);
    w[11] = Ops::max2(w[11], w[99]);
    w[7] = Ops::max2(w[7], w[101]);
    w[5] = Ops::max2(w[5], w[109]);
    w[2] = Ops::max2(w[2], w[111]);
    w[0] = Ops::max2(w[0], w[117]);
    // Layer 1
    Ops::maxmed3(w[76], w[83], w[95]);
    Ops::maxmed3(w[60], w[103], w[113]);
    w[90] = Ops::max2(w[90], w[52]);
    Ops::sort2(w[77], w[29]);
    Ops::sort2(w[28], w[104]);
    Ops::sort3(w[15], w[86], w[10]);
    Ops::sort3(w[9], w[79], w[16]);
    Ops::sort2(w[69], w[23]);
    Ops::sort2(w[61], w[31]);
    Ops::sort2(w[53], w[37]);
    Ops::sort2(w[36], w[114]);
    Ops::sort2(w[30], w[106]);
    Ops::sort2(w[22], w[96]);
    Ops::sort2(w[38], w[116]);
    Ops::sort2(w[34], w[110]);
    Ops::sort2(w[32], w[108]);
    Ops::sort2(w[26], w[100]);
    Ops::sort2(w[24], w[98]);
    Ops::sort2(w[20], w[92]);
    Ops::sort2(w[17], w[88]);
    Ops::sort2(w[13], w[84]);
    Ops::sort2(w[11], w[81]);
    Ops::sort2(w[7], w[73]);
    Ops::sort2(w[5], w[71]);
    Ops::sort2(w[2], w[67]);
    // Layer 2
    Ops::sort3(w[11], w[20], w[32]);
    w[83] = Ops::max3(w[83], w[94], w[103]);
    Ops::sort3(w[60], w[75], w[76]);
    w[66] = Ops::max2(w[66], w[29]);
    w[104] = Ops::max2(w[104], w[41]);
    Ops::sort2(w[40], w[77]);
    Ops::sort2(w[28], w[65]);
    Ops::sort2(w[9], w[15]);
    Ops::sort3(w[114], w[31], w[10]);
    Ops::sort3(w[106], w[37], w[16]);
    Ops::sort3(w[96], w[46], w[23]);
    Ops::sort3(w[36], w[61], w[86]);
    Ops::sort3(w[30], w[53], w[79]);
    Ops::sort3(w[22], w[45], w[69]);
    Ops::sort2(w[73], w[116]);
    Ops::sort2(w[71], w[110]);
    Ops::sort2(w[67], w[108]);
    Ops::sort2(w[63], w[100]);
    Ops::sort2(w[57], w[98]);
    Ops::sort2(w[55], w[92]);
    Ops::sort2(w[49], w[88]);
    Ops::sort2(w[47], w[84]);
    Ops::sort2(w[42], w[81]);
    Ops::sort2(w[7], w[38]);
    Ops::sort2(w[5], w[34]);
    // Layer 3
    w[10] = Ops::max2(w[10], w[19]);
    Ops::maxmed3(w[90], w[104], w[66]);
    Ops::sort3(w[51], w[65], w[77]);
    Ops::sort2(w[28], w[40]);
    Ops::sort3(w[96], w[106], w[114]);
    Ops::sort3(w[69], w[79], w[86]);
    Ops::sort3(w[45], w[53], w[61]);
    Ops::sort3(w[22], w[30], w[36]);
    Ops::sort3(w[88], w[100], w[116]);
    Ops::sort3(w[84], w[98], w[110]);
    Ops::sort3(w[81], w[92], w[108]);
    Ops::sort3(w[49], w[63], w[73]);
    Ops::sort3(w[47], w[57], w[71]);
    Ops::sort3(w[42], w[55], w[67]);
    Ops::sort3(w[17], w[26], w[38]);
    Ops::sort3(w[13], w[24], w[34]);
    // Layer 4
    Ops::sort3(w[15], w[86], w[10]);
    w[16] = Ops::max2(w[16], w[28]);
    w[23] = Ops::max2(w[23], w[40]);
    w[31] = Ops::max2(w[31], w[51]);
    w[37] = Ops::max2(w[37], w[65]);
    w[46] = Ops::max2(w[46], w[77]);
    w[114] = Ops::max2(w[114], w[90]);
    w[106] = Ops::max2(w[106], w[104]);
    Ops::sort3(w[108], w[110], w[116]);
    Ops::sort3(w[92], w[98], w[100]);
    Ops::sort3(w[67], w[71], w[73]);
    Ops::sort3(w[55], w[57], w[63]);
    Ops::sort3(w[42], w[47], w[49]);
    Ops::sort3(w[32], w[34], w[38]);
    // Layer 5
    Ops::sort3(w[9], w[79], w[16]);
    Ops::sort2(w[69], w[23]);
    Ops::sort2(w[61], w[31]);
    Ops::sort2(w[53], w[37]);
    w[116] = Ops::max2(w[116], w[44]);
    w[110] = Ops::max2(w[110], w[59]);
    w[108] = Ops::max2(w[108], w[60]);
    w[100] = Ops::max2(w[100], w[75]);
    w[98] = Ops::max2(w[98], w[76]);
    w[92] = Ops::max2(w[92], w[83]);
    // Layer 6
    Ops::sort2(w[63], w[100]);
    Ops::sort2(w[57], w[98]);
    Ops::sort2(w[55], w[92]);
    Ops::sort3(w[114], w[31], w[10]);
    Ops::sort3(w[106], w[37], w[16]);
    Ops::sort3(w[96], w[46], w[23]);
    Ops::sort3(w[36], w[61], w[86]);
    Ops::sort3(w[30], w[53], w[79]);
    Ops::sort3(w[22], w[45], w[69]);
    Ops::sort2(w[38], w[116]);
    Ops::sort2(w[34], w[110]);
    Ops::sort2(w[32], w[108]);
    // Layer 7
    w[23] = Ops::max3(w[23], w[16], w[10]);
    Ops::sort3(w[46], w[37], w[31]);
    Ops::sort3(w[96], w[106], w[114]);
    Ops::sort3(w[69], w[79], w[86]);
    Ops::sort3(w[45], w[53], w[61]);
    Ops::sort3(w[22], w[30], w[36]);
    Ops::sort2(w[73], w[116]);
    Ops::sort2(w[71], w[110]);
    Ops::sort2(w[67], w[108]);
    // Layer 8
    w[110] = Ops::max2(w[110], w[9]);
    w[108] = Ops::max2(w[108], w[15]);
    w[98] = Ops::max2(w[98], w[30]);
    w[92] = Ops::max2(w[92], w[36]);
    w[38] = Ops::max2(w[38], w[23]);
    Ops::sort3(w[88], w[100], w[116]);
    Ops::sort3(w[49], w[63], w[73]);
    Ops::sort3(w[47], w[57], w[71]);
    Ops::sort3(w[42], w[55], w[67]);
    // Layer 9
    w[116] = Ops::max2(w[116], w[4]);
    w[100] = Ops::max2(w[100], w[22]);
    Ops::sort3(w[81], w[84], w[88]);
    Ops::sort3(w[67], w[71], w[73]);
    Ops::sort3(w[55], w[57], w[63]);
    Ops::sort3(w[42], w[47], w[49]);
    // Layer 10
    w[88] = Ops::max2(w[88], w[45]);
    w[84] = Ops::max2(w[84], w[53]);
    w[81] = Ops::max2(w[81], w[61]);
    w[73] = Ops::max2(w[73], w[69]);
    w[71] = Ops::max2(w[71], w[79]);
    w[67] = Ops::max2(w[67], w[86]);
    w[63] = Ops::max2(w[63], w[96]);
    w[57] = Ops::max2(w[57], w[106]);
    w[55] = Ops::max2(w[55], w[114]);
    w[49] = Ops::max2(w[49], w[46]);
    w[47] = Ops::max2(w[47], w[37]);
    w[42] = Ops::max2(w[42], w[31]);
    out_elems[1] = w[0];
    out_elems[2] = w[2];
    out_elems[3] = w[5];
    out_elems[4] = w[7];
    out_elems[5] = w[11];
    out_elems[6] = w[13];
    out_elems[7] = w[17];
    out_elems[8] = w[20];
    out_elems[9] = w[24];
    out_elems[10] = w[26];
    out_elems[11] = w[32];
    out_elems[12] = w[34];
    out_elems[13] = w[38];
    out_elems[14] = w[42];
    out_elems[15] = w[47];
    out_elems[16] = w[49];
    out_elems[17] = w[55];
    out_elems[18] = w[57];
    out_elems[19] = w[63];
    out_elems[20] = w[67];
    out_elems[21] = w[71];
    out_elems[22] = w[73];
    out_elems[23] = w[81];
    out_elems[24] = w[84];
    out_elems[25] = w[88];
    out_elems[26] = w[92];
    out_elems[27] = w[98];
    out_elems[28] = w[100];
    out_elems[29] = w[108];
    out_elems[30] = w[110];
    out_elems[31] = w[116];
}

// hyperbola_K32_sorted_top32_dpx3_D15: K=32, H(K)=119 (118 active wires), D=15, Sort3=81, Sort2=156, SM100_DPX=547, CDNA4_vmed3=468
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.158s, 706v/2456c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_sorted_topk_32_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[118];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 32u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u);
    w[4] = Ops::make(A[1] + B[1], 33u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u);
    w[10] = Ops::make(A[2] + B[1], 65u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u);
    w[16] = Ops::make(A[3] + B[1], 97u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u);
    w[19] = Ops::make(A[2] + B[2], 66u);
    w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 256u);
    w[22] = Ops::make(A[1] + B[4], 36u);
    w[23] = Ops::make(A[4] + B[1], 129u);
    w[24] = Ops::make(A[0] + B[9], 9u);
    w[25] = Ops::make(A[9] + B[0], 288u);
    w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 320u);
    w[28] = Ops::make(A[2] + B[3], 67u);
    w[29] = Ops::make(A[3] + B[2], 98u);
    w[30] = Ops::make(A[1] + B[5], 37u);
    w[31] = Ops::make(A[5] + B[1], 161u);
    w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 352u);
    w[34] = Ops::make(A[0] + B[12], 12u);
    w[35] = Ops::make(A[12] + B[0], 384u);
    w[36] = Ops::make(A[1] + B[6], 38u);
    w[37] = Ops::make(A[6] + B[1], 193u);
    w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 416u);
    w[40] = Ops::make(A[2] + B[4], 68u);
    w[41] = Ops::make(A[4] + B[2], 130u);
    w[42] = Ops::make(A[0] + B[14], 14u);
    w[43] = Ops::make(A[14] + B[0], 448u);
    w[44] = Ops::make(A[3] + B[3], 99u);
    w[45] = Ops::make(A[1] + B[7], 39u);
    w[46] = Ops::make(A[7] + B[1], 225u);
    w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 480u);
    w[49] = Ops::make(A[0] + B[16], 16u);
    w[50] = Ops::make(A[16] + B[0], 512u);
    w[51] = Ops::make(A[2] + B[5], 69u);
    w[52] = Ops::make(A[5] + B[2], 162u);
    w[53] = Ops::make(A[1] + B[8], 40u);
    w[54] = Ops::make(A[8] + B[1], 257u);
    w[55] = Ops::make(A[0] + B[17], 17u);
    w[56] = Ops::make(A[17] + B[0], 544u);
    w[57] = Ops::make(A[0] + B[18], 18u);
    w[58] = Ops::make(A[18] + B[0], 576u);
    w[59] = Ops::make(A[3] + B[4], 100u);
    w[60] = Ops::make(A[4] + B[3], 131u);
    w[61] = Ops::make(A[1] + B[9], 41u);
    w[62] = Ops::make(A[9] + B[1], 289u);
    w[63] = Ops::make(A[0] + B[19], 19u);
    w[64] = Ops::make(A[19] + B[0], 608u);
    w[65] = Ops::make(A[2] + B[6], 70u);
    w[66] = Ops::make(A[6] + B[2], 194u);
    w[67] = Ops::make(A[0] + B[20], 20u);
    w[68] = Ops::make(A[20] + B[0], 640u);
    w[69] = Ops::make(A[1] + B[10], 42u);
    w[70] = Ops::make(A[10] + B[1], 321u);
    w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 672u);
    w[73] = Ops::make(A[0] + B[22], 22u);
    w[74] = Ops::make(A[22] + B[0], 704u);
    w[75] = Ops::make(A[3] + B[5], 101u);
    w[76] = Ops::make(A[5] + B[3], 163u);
    w[77] = Ops::make(A[2] + B[7], 71u);
    w[78] = Ops::make(A[7] + B[2], 226u);
    w[79] = Ops::make(A[1] + B[11], 43u);
    w[80] = Ops::make(A[11] + B[1], 353u);
    w[81] = Ops::make(A[0] + B[23], 23u);
    w[82] = Ops::make(A[23] + B[0], 736u);
    w[83] = Ops::make(A[4] + B[4], 132u);
    w[84] = Ops::make(A[0] + B[24], 24u);
    w[85] = Ops::make(A[24] + B[0], 768u);
    w[86] = Ops::make(A[1] + B[12], 44u);
    w[87] = Ops::make(A[12] + B[1], 385u);
    w[88] = Ops::make(A[0] + B[25], 25u);
    w[89] = Ops::make(A[25] + B[0], 800u);
    w[90] = Ops::make(A[2] + B[8], 72u);
    w[91] = Ops::make(A[8] + B[2], 258u);
    w[92] = Ops::make(A[0] + B[26], 26u);
    w[93] = Ops::make(A[26] + B[0], 832u);
    w[94] = Ops::make(A[3] + B[6], 102u);
    w[95] = Ops::make(A[6] + B[3], 195u);
    w[96] = Ops::make(A[1] + B[13], 45u);
    w[97] = Ops::make(A[13] + B[1], 417u);
    w[98] = Ops::make(A[0] + B[27], 27u);
    w[99] = Ops::make(A[27] + B[0], 864u);
    w[100] = Ops::make(A[0] + B[28], 28u);
    w[101] = Ops::make(A[28] + B[0], 896u);
    w[102] = Ops::make(A[4] + B[5], 133u);
    w[103] = Ops::make(A[5] + B[4], 164u);
    w[104] = Ops::make(A[2] + B[9], 73u);
    w[105] = Ops::make(A[9] + B[2], 290u);
    w[106] = Ops::make(A[1] + B[14], 46u);
    w[107] = Ops::make(A[14] + B[1], 449u);
    w[108] = Ops::make(A[0] + B[29], 29u);
    w[109] = Ops::make(A[29] + B[0], 928u);
    w[110] = Ops::make(A[0] + B[30], 30u);
    w[111] = Ops::make(A[30] + B[0], 960u);
    w[112] = Ops::make(A[3] + B[7], 103u);
    w[113] = Ops::make(A[7] + B[3], 227u);
    w[114] = Ops::make(A[1] + B[15], 47u);
    w[115] = Ops::make(A[15] + B[1], 481u);
    w[116] = Ops::make(A[0] + B[31], 31u);
    w[117] = Ops::make(A[31] + B[0], 992u);
    // Layer 0
    w[103] = Ops::max2(w[103], w[112]);
    w[95] = Ops::max2(w[95], w[102]);
    Ops::sort2(w[83], w[94]);
    Ops::sort2(w[75], w[76]);
    Ops::sort2(w[59], w[60]);
    Ops::sort2(w[65], w[41]);
    Ops::sort2(w[51], w[52]);
    Ops::sort2(w[40], w[66]);
    w[104] = Ops::max2(w[104], w[78]);
    w[90] = Ops::max2(w[90], w[91]);
    w[77] = Ops::max2(w[77], w[105]);
    Ops::sort2(w[45], w[46]);
    w[114] = Ops::max2(w[114], w[54]);
    w[106] = Ops::max2(w[106], w[62]);
    w[96] = Ops::max2(w[96], w[70]);
    w[86] = Ops::max2(w[86], w[80]);
    w[79] = Ops::max2(w[79], w[87]);
    w[69] = Ops::max2(w[69], w[97]);
    w[61] = Ops::max2(w[61], w[107]);
    w[53] = Ops::max2(w[53], w[115]);
    w[116] = Ops::max2(w[116], w[1]);
    w[110] = Ops::max2(w[110], w[3]);
    w[108] = Ops::max2(w[108], w[6]);
    w[100] = Ops::max2(w[100], w[8]);
    w[98] = Ops::max2(w[98], w[12]);
    w[92] = Ops::max2(w[92], w[14]);
    w[88] = Ops::max2(w[88], w[18]);
    w[84] = Ops::max2(w[84], w[21]);
    w[81] = Ops::max2(w[81], w[25]);
    w[73] = Ops::max2(w[73], w[27]);
    w[71] = Ops::max2(w[71], w[33]);
    w[67] = Ops::max2(w[67], w[35]);
    w[63] = Ops::max2(w[63], w[39]);
    w[57] = Ops::max2(w[57], w[43]);
    w[55] = Ops::max2(w[55], w[48]);
    w[49] = Ops::max2(w[49], w[50]);
    w[47] = Ops::max2(w[47], w[56]);
    w[42] = Ops::max2(w[42], w[58]);
    w[38] = Ops::max2(w[38], w[64]);
    w[34] = Ops::max2(w[34], w[68]);
    w[32] = Ops::max2(w[32], w[72]);
    w[26] = Ops::max2(w[26], w[74]);
    w[24] = Ops::max2(w[24], w[82]);
    w[20] = Ops::max2(w[20], w[85]);
    w[17] = Ops::max2(w[17], w[89]);
    w[13] = Ops::max2(w[13], w[93]);
    w[11] = Ops::max2(w[11], w[99]);
    w[7] = Ops::max2(w[7], w[101]);
    w[5] = Ops::max2(w[5], w[109]);
    w[2] = Ops::max2(w[2], w[111]);
    w[0] = Ops::max2(w[0], w[117]);
    // Layer 1
    Ops::maxmed3(w[76], w[83], w[95]);
    Ops::maxmed3(w[60], w[103], w[113]);
    w[90] = Ops::max2(w[90], w[52]);
    Ops::sort2(w[77], w[29]);
    Ops::sort2(w[28], w[104]);
    Ops::sort3(w[15], w[86], w[10]);
    Ops::sort3(w[9], w[79], w[16]);
    Ops::sort2(w[69], w[23]);
    Ops::sort2(w[61], w[31]);
    Ops::sort2(w[53], w[37]);
    Ops::sort2(w[36], w[114]);
    Ops::sort2(w[30], w[106]);
    Ops::sort2(w[22], w[96]);
    Ops::sort2(w[38], w[116]);
    Ops::sort2(w[34], w[110]);
    Ops::sort2(w[32], w[108]);
    Ops::sort2(w[26], w[100]);
    Ops::sort2(w[24], w[98]);
    Ops::sort2(w[20], w[92]);
    Ops::sort2(w[17], w[88]);
    Ops::sort2(w[13], w[84]);
    Ops::sort2(w[11], w[81]);
    Ops::sort2(w[7], w[73]);
    Ops::sort2(w[5], w[71]);
    Ops::sort2(w[2], w[67]);
    Ops::sort2(w[0], w[63]);
    // Layer 2
    w[83] = Ops::max3(w[83], w[94], w[103]);
    Ops::sort3(w[60], w[75], w[76]);
    w[66] = Ops::max2(w[66], w[29]);
    w[104] = Ops::max2(w[104], w[41]);
    Ops::sort2(w[40], w[77]);
    Ops::sort2(w[28], w[65]);
    Ops::sort2(w[9], w[15]);
    Ops::sort3(w[114], w[31], w[10]);
    Ops::sort3(w[106], w[37], w[16]);
    Ops::sort3(w[96], w[46], w[23]);
    Ops::sort3(w[36], w[61], w[86]);
    Ops::sort3(w[30], w[53], w[79]);
    Ops::sort3(w[22], w[45], w[69]);
    Ops::sort2(w[73], w[116]);
    Ops::sort2(w[71], w[110]);
    Ops::sort2(w[67], w[108]);
    Ops::sort2(w[63], w[100]);
    Ops::sort2(w[57], w[98]);
    Ops::sort2(w[55], w[92]);
    Ops::sort2(w[49], w[88]);
    Ops::sort2(w[47], w[84]);
    Ops::sort2(w[42], w[81]);
    Ops::sort2(w[7], w[38]);
    Ops::sort2(w[5], w[34]);
    Ops::sort2(w[2], w[32]);
    Ops::sort2(w[0], w[26]);
    // Layer 3
    w[10] = Ops::max2(w[10], w[19]);
    Ops::maxmed3(w[90], w[104], w[66]);
    Ops::sort3(w[51], w[65], w[77]);
    Ops::sort2(w[28], w[40]);
    Ops::sort3(w[96], w[106], w[114]);
    Ops::sort3(w[69], w[79], w[86]);
    Ops::sort3(w[45], w[53], w[61]);
    Ops::sort3(w[22], w[30], w[36]);
    Ops::sort3(w[88], w[100], w[116]);
    Ops::sort3(w[84], w[98], w[110]);
    Ops::sort3(w[81], w[92], w[108]);
    Ops::sort3(w[49], w[63], w[73]);
    Ops::sort3(w[47], w[57], w[71]);
    Ops::sort3(w[42], w[55], w[67]);
    Ops::sort3(w[17], w[26], w[38]);
    Ops::sort3(w[13], w[24], w[34]);
    Ops::sort3(w[11], w[20], w[32]);
    Ops::sort2(w[0], w[7]);
    // Layer 4
    Ops::sort3(w[15], w[86], w[10]);
    w[16] = Ops::max2(w[16], w[28]);
    w[23] = Ops::max2(w[23], w[40]);
    w[31] = Ops::max2(w[31], w[51]);
    w[37] = Ops::max2(w[37], w[65]);
    w[46] = Ops::max2(w[46], w[77]);
    w[114] = Ops::max2(w[114], w[90]);
    w[106] = Ops::max2(w[106], w[104]);
    Ops::sort3(w[108], w[110], w[116]);
    Ops::sort3(w[92], w[98], w[100]);
    Ops::sort3(w[67], w[71], w[73]);
    Ops::sort3(w[55], w[57], w[63]);
    Ops::sort3(w[42], w[47], w[49]);
    Ops::sort3(w[32], w[34], w[38]);
    Ops::sort3(w[20], w[24], w[26]);
    Ops::sort3(w[11], w[13], w[17]);
    Ops::sort3(w[2], w[5], w[7]);
    // Layer 5
    Ops::sort3(w[9], w[79], w[16]);
    Ops::sort2(w[69], w[23]);
    Ops::sort2(w[61], w[31]);
    Ops::sort2(w[53], w[37]);
    w[116] = Ops::max2(w[116], w[44]);
    w[110] = Ops::max2(w[110], w[59]);
    w[108] = Ops::max2(w[108], w[60]);
    w[100] = Ops::max2(w[100], w[75]);
    w[98] = Ops::max2(w[98], w[76]);
    w[92] = Ops::max2(w[92], w[83]);
    // Layer 6
    Ops::sort2(w[57], w[98]);
    Ops::sort2(w[55], w[92]);
    Ops::sort3(w[114], w[31], w[10]);
    Ops::sort3(w[106], w[37], w[16]);
    Ops::sort3(w[96], w[46], w[23]);
    Ops::sort3(w[36], w[61], w[86]);
    Ops::sort3(w[30], w[53], w[79]);
    Ops::sort3(w[22], w[45], w[69]);
    Ops::sort2(w[38], w[116]);
    Ops::sort2(w[34], w[110]);
    Ops::sort2(w[32], w[108]);
    Ops::sort2(w[26], w[100]);
    // Layer 7
    Ops::sort3(w[17], w[26], w[38]);
    Ops::sort3(w[13], w[24], w[34]);
    w[23] = Ops::max3(w[23], w[16], w[10]);
    Ops::sort3(w[46], w[37], w[31]);
    Ops::sort3(w[96], w[106], w[114]);
    Ops::sort3(w[69], w[79], w[86]);
    Ops::sort3(w[45], w[53], w[61]);
    Ops::sort3(w[22], w[30], w[36]);
    Ops::sort2(w[73], w[116]);
    Ops::sort2(w[71], w[110]);
    Ops::sort2(w[67], w[108]);
    Ops::sort2(w[63], w[100]);
    // Layer 8
    w[110] = Ops::max2(w[110], w[9]);
    w[108] = Ops::max2(w[108], w[15]);
    w[98] = Ops::max2(w[98], w[30]);
    w[92] = Ops::max2(w[92], w[36]);
    Ops::sort3(w[32], w[34], w[38]);
    Ops::sort3(w[20], w[24], w[26]);
    Ops::sort3(w[88], w[100], w[116]);
    Ops::sort3(w[49], w[63], w[73]);
    Ops::sort3(w[47], w[57], w[71]);
    Ops::sort3(w[42], w[55], w[67]);
    // Layer 9
    Ops::sort2(w[34], w[110]);
    Ops::sort2(w[32], w[108]);
    Ops::sort2(w[24], w[98]);
    Ops::sort2(w[20], w[92]);
    w[116] = Ops::max2(w[116], w[4]);
    w[100] = Ops::max2(w[100], w[22]);
    w[38] = Ops::max2(w[38], w[23]);
    Ops::sort3(w[81], w[84], w[88]);
    Ops::sort3(w[67], w[71], w[73]);
    Ops::sort3(w[55], w[57], w[63]);
    Ops::sort3(w[42], w[47], w[49]);
    // Layer 10
    Ops::sort3(w[13], w[24], w[34]);
    Ops::sort3(w[11], w[20], w[32]);
    Ops::sort2(w[38], w[116]);
    Ops::sort2(w[26], w[100]);
    w[88] = Ops::max2(w[88], w[45]);
    w[84] = Ops::max2(w[84], w[53]);
    w[81] = Ops::max2(w[81], w[61]);
    w[73] = Ops::max2(w[73], w[69]);
    w[71] = Ops::max2(w[71], w[79]);
    w[67] = Ops::max2(w[67], w[86]);
    w[63] = Ops::max2(w[63], w[96]);
    w[57] = Ops::max2(w[57], w[106]);
    w[55] = Ops::max2(w[55], w[114]);
    w[49] = Ops::max2(w[49], w[46]);
    w[47] = Ops::max2(w[47], w[37]);
    w[42] = Ops::max2(w[42], w[31]);
    // Layer 11
    Ops::sort2(w[73], w[116]);
    Ops::sort2(w[71], w[110]);
    Ops::sort2(w[67], w[108]);
    Ops::sort2(w[63], w[100]);
    Ops::sort2(w[57], w[98]);
    Ops::sort2(w[55], w[92]);
    Ops::sort2(w[47], w[84]);
    Ops::sort2(w[42], w[81]);
    Ops::sort2(w[7], w[38]);
    Ops::sort2(w[17], w[88]);
    // Layer 12
    Ops::sort3(w[2], w[5], w[7]);
    Ops::sort3(w[84], w[98], w[110]);
    Ops::sort3(w[81], w[92], w[108]);
    Ops::sort3(w[47], w[57], w[71]);
    Ops::sort3(w[42], w[55], w[67]);
    Ops::sort3(w[17], w[26], w[38]);
    Ops::sort2(w[49], w[88]);
    // Layer 13
    Ops::sort3(w[32], w[34], w[38]);
    Ops::sort3(w[20], w[24], w[26]);
    Ops::sort3(w[11], w[13], w[17]);
    Ops::sort3(w[88], w[100], w[116]);
    Ops::sort3(w[49], w[63], w[73]);
    // Layer 14
    Ops::sort3(w[108], w[110], w[116]);
    Ops::sort3(w[92], w[98], w[100]);
    Ops::sort3(w[81], w[84], w[88]);
    Ops::sort3(w[67], w[71], w[73]);
    Ops::sort3(w[55], w[57], w[63]);
    Ops::sort3(w[42], w[47], w[49]);
    out_elems[1] = w[0];
    out_elems[2] = w[2];
    out_elems[3] = w[5];
    out_elems[4] = w[7];
    out_elems[5] = w[11];
    out_elems[6] = w[13];
    out_elems[7] = w[17];
    out_elems[8] = w[20];
    out_elems[9] = w[24];
    out_elems[10] = w[26];
    out_elems[11] = w[32];
    out_elems[12] = w[34];
    out_elems[13] = w[38];
    out_elems[14] = w[42];
    out_elems[15] = w[47];
    out_elems[16] = w[49];
    out_elems[17] = w[55];
    out_elems[18] = w[57];
    out_elems[19] = w[63];
    out_elems[20] = w[67];
    out_elems[21] = w[71];
    out_elems[22] = w[73];
    out_elems[23] = w[81];
    out_elems[24] = w[84];
    out_elems[25] = w[88];
    out_elems[26] = w[92];
    out_elems[27] = w[98];
    out_elems[28] = w[100];
    out_elems[29] = w[108];
    out_elems[30] = w[110];
    out_elems[31] = w[116];
}

// hyperbola_K32_top32_ce2_D13: K=32, H(K)=119 (118 active wires), D=13, Sort3=0, Sort2=251, SM100_DPX=415, CDNA4_vmed3=415
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.079s, 623v/1802c)
template <typename Ops>
SF_HD SF_INLINE void hyperbola_topk_32_ce2_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    // Rank #1 is unconditionally (0, 0) with 0 comparators!
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[118];
    w[0] = Ops::make(A[0] + B[1], 1u);
    w[1] = Ops::make(A[1] + B[0], 32u);
    w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u);
    w[4] = Ops::make(A[1] + B[1], 33u);
    w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u);
    w[7] = Ops::make(A[0] + B[4], 4u);
    w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u);
    w[10] = Ops::make(A[2] + B[1], 65u);
    w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u);
    w[13] = Ops::make(A[0] + B[6], 6u);
    w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u);
    w[16] = Ops::make(A[3] + B[1], 97u);
    w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u);
    w[19] = Ops::make(A[2] + B[2], 66u);
    w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 256u);
    w[22] = Ops::make(A[1] + B[4], 36u);
    w[23] = Ops::make(A[4] + B[1], 129u);
    w[24] = Ops::make(A[0] + B[9], 9u);
    w[25] = Ops::make(A[9] + B[0], 288u);
    w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 320u);
    w[28] = Ops::make(A[2] + B[3], 67u);
    w[29] = Ops::make(A[3] + B[2], 98u);
    w[30] = Ops::make(A[1] + B[5], 37u);
    w[31] = Ops::make(A[5] + B[1], 161u);
    w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 352u);
    w[34] = Ops::make(A[0] + B[12], 12u);
    w[35] = Ops::make(A[12] + B[0], 384u);
    w[36] = Ops::make(A[1] + B[6], 38u);
    w[37] = Ops::make(A[6] + B[1], 193u);
    w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 416u);
    w[40] = Ops::make(A[2] + B[4], 68u);
    w[41] = Ops::make(A[4] + B[2], 130u);
    w[42] = Ops::make(A[0] + B[14], 14u);
    w[43] = Ops::make(A[14] + B[0], 448u);
    w[44] = Ops::make(A[3] + B[3], 99u);
    w[45] = Ops::make(A[1] + B[7], 39u);
    w[46] = Ops::make(A[7] + B[1], 225u);
    w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 480u);
    w[49] = Ops::make(A[0] + B[16], 16u);
    w[50] = Ops::make(A[16] + B[0], 512u);
    w[51] = Ops::make(A[2] + B[5], 69u);
    w[52] = Ops::make(A[5] + B[2], 162u);
    w[53] = Ops::make(A[1] + B[8], 40u);
    w[54] = Ops::make(A[8] + B[1], 257u);
    w[55] = Ops::make(A[0] + B[17], 17u);
    w[56] = Ops::make(A[17] + B[0], 544u);
    w[57] = Ops::make(A[0] + B[18], 18u);
    w[58] = Ops::make(A[18] + B[0], 576u);
    w[59] = Ops::make(A[3] + B[4], 100u);
    w[60] = Ops::make(A[4] + B[3], 131u);
    w[61] = Ops::make(A[1] + B[9], 41u);
    w[62] = Ops::make(A[9] + B[1], 289u);
    w[63] = Ops::make(A[0] + B[19], 19u);
    w[64] = Ops::make(A[19] + B[0], 608u);
    w[65] = Ops::make(A[2] + B[6], 70u);
    w[66] = Ops::make(A[6] + B[2], 194u);
    w[67] = Ops::make(A[0] + B[20], 20u);
    w[68] = Ops::make(A[20] + B[0], 640u);
    w[69] = Ops::make(A[1] + B[10], 42u);
    w[70] = Ops::make(A[10] + B[1], 321u);
    w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 672u);
    w[73] = Ops::make(A[0] + B[22], 22u);
    w[74] = Ops::make(A[22] + B[0], 704u);
    w[75] = Ops::make(A[3] + B[5], 101u);
    w[76] = Ops::make(A[5] + B[3], 163u);
    w[77] = Ops::make(A[2] + B[7], 71u);
    w[78] = Ops::make(A[7] + B[2], 226u);
    w[79] = Ops::make(A[1] + B[11], 43u);
    w[80] = Ops::make(A[11] + B[1], 353u);
    w[81] = Ops::make(A[0] + B[23], 23u);
    w[82] = Ops::make(A[23] + B[0], 736u);
    w[83] = Ops::make(A[4] + B[4], 132u);
    w[84] = Ops::make(A[0] + B[24], 24u);
    w[85] = Ops::make(A[24] + B[0], 768u);
    w[86] = Ops::make(A[1] + B[12], 44u);
    w[87] = Ops::make(A[12] + B[1], 385u);
    w[88] = Ops::make(A[0] + B[25], 25u);
    w[89] = Ops::make(A[25] + B[0], 800u);
    w[90] = Ops::make(A[2] + B[8], 72u);
    w[91] = Ops::make(A[8] + B[2], 258u);
    w[92] = Ops::make(A[0] + B[26], 26u);
    w[93] = Ops::make(A[26] + B[0], 832u);
    w[94] = Ops::make(A[3] + B[6], 102u);
    w[95] = Ops::make(A[6] + B[3], 195u);
    w[96] = Ops::make(A[1] + B[13], 45u);
    w[97] = Ops::make(A[13] + B[1], 417u);
    w[98] = Ops::make(A[0] + B[27], 27u);
    w[99] = Ops::make(A[27] + B[0], 864u);
    w[100] = Ops::make(A[0] + B[28], 28u);
    w[101] = Ops::make(A[28] + B[0], 896u);
    w[102] = Ops::make(A[4] + B[5], 133u);
    w[103] = Ops::make(A[5] + B[4], 164u);
    w[104] = Ops::make(A[2] + B[9], 73u);
    w[105] = Ops::make(A[9] + B[2], 290u);
    w[106] = Ops::make(A[1] + B[14], 46u);
    w[107] = Ops::make(A[14] + B[1], 449u);
    w[108] = Ops::make(A[0] + B[29], 29u);
    w[109] = Ops::make(A[29] + B[0], 928u);
    w[110] = Ops::make(A[0] + B[30], 30u);
    w[111] = Ops::make(A[30] + B[0], 960u);
    w[112] = Ops::make(A[3] + B[7], 103u);
    w[113] = Ops::make(A[7] + B[3], 227u);
    w[114] = Ops::make(A[1] + B[15], 47u);
    w[115] = Ops::make(A[15] + B[1], 481u);
    w[116] = Ops::make(A[0] + B[31], 31u);
    w[117] = Ops::make(A[31] + B[0], 992u);
    // Layer 0
    w[83] = Ops::max2(w[83], w[94]);
    w[112] = Ops::max2(w[112], w[113]);
    w[102] = Ops::max2(w[102], w[103]);
    Ops::sort2(w[75], w[95]);
    Ops::sort2(w[59], w[60]);
    w[65] = Ops::max2(w[65], w[66]);
    Ops::sort2(w[51], w[29]);
    Ops::sort2(w[40], w[41]);
    Ops::sort2(w[28], w[52]);
    w[104] = Ops::max2(w[104], w[78]);
    w[90] = Ops::max2(w[90], w[91]);
    w[77] = Ops::max2(w[77], w[105]);
    Ops::sort2(w[30], w[10]);
    Ops::sort2(w[22], w[16]);
    Ops::sort2(w[15], w[23]);
    Ops::sort2(w[9], w[31]);
    w[114] = Ops::max2(w[114], w[54]);
    w[106] = Ops::max2(w[106], w[62]);
    w[96] = Ops::max2(w[96], w[70]);
    w[86] = Ops::max2(w[86], w[80]);
    w[79] = Ops::max2(w[79], w[87]);
    w[69] = Ops::max2(w[69], w[97]);
    w[61] = Ops::max2(w[61], w[107]);
    w[53] = Ops::max2(w[53], w[115]);
    w[116] = Ops::max2(w[116], w[1]);
    w[110] = Ops::max2(w[110], w[3]);
    w[108] = Ops::max2(w[108], w[6]);
    w[100] = Ops::max2(w[100], w[8]);
    w[98] = Ops::max2(w[98], w[12]);
    w[92] = Ops::max2(w[92], w[14]);
    w[88] = Ops::max2(w[88], w[18]);
    w[84] = Ops::max2(w[84], w[21]);
    w[81] = Ops::max2(w[81], w[25]);
    w[73] = Ops::max2(w[73], w[27]);
    w[71] = Ops::max2(w[71], w[33]);
    w[67] = Ops::max2(w[67], w[35]);
    w[63] = Ops::max2(w[63], w[39]);
    w[57] = Ops::max2(w[57], w[43]);
    w[55] = Ops::max2(w[55], w[48]);
    w[49] = Ops::max2(w[49], w[50]);
    w[47] = Ops::max2(w[47], w[56]);
    w[42] = Ops::max2(w[42], w[58]);
    w[38] = Ops::max2(w[38], w[64]);
    w[34] = Ops::max2(w[34], w[68]);
    w[32] = Ops::max2(w[32], w[72]);
    w[26] = Ops::max2(w[26], w[74]);
    w[24] = Ops::max2(w[24], w[82]);
    w[20] = Ops::max2(w[20], w[85]);
    w[17] = Ops::max2(w[17], w[89]);
    w[13] = Ops::max2(w[13], w[93]);
    w[11] = Ops::max2(w[11], w[99]);
    w[7] = Ops::max2(w[7], w[101]);
    w[5] = Ops::max2(w[5], w[109]);
    w[2] = Ops::max2(w[2], w[111]);
    w[0] = Ops::max2(w[0], w[117]);
    // Layer 1
    w[95] = Ops::max2(w[95], w[102]);
    Ops::sort2(w[75], w[76]);
    w[60] = Ops::max2(w[60], w[112]);
    Ops::sort2(w[28], w[51]);
    w[104] = Ops::max2(w[104], w[29]);
    w[90] = Ops::max2(w[90], w[41]);
    w[77] = Ops::max2(w[77], w[52]);
    Ops::sort2(w[15], w[30]);
    Ops::sort2(w[9], w[22]);
    Ops::sort2(w[96], w[10]);
    Ops::sort2(w[86], w[16]);
    Ops::sort2(w[79], w[23]);
    Ops::sort2(w[69], w[31]);
    Ops::sort2(w[61], w[37]);
    Ops::sort2(w[53], w[46]);
    Ops::sort2(w[45], w[114]);
    Ops::sort2(w[36], w[106]);
    Ops::sort2(w[47], w[116]);
    Ops::sort2(w[42], w[110]);
    Ops::sort2(w[38], w[108]);
    Ops::sort2(w[34], w[100]);
    Ops::sort2(w[32], w[98]);
    Ops::sort2(w[26], w[92]);
    Ops::sort2(w[24], w[88]);
    Ops::sort2(w[20], w[84]);
    Ops::sort2(w[17], w[81]);
    Ops::sort2(w[13], w[73]);
    Ops::sort2(w[11], w[71]);
    Ops::sort2(w[7], w[67]);
    Ops::sort2(w[5], w[63]);
    Ops::sort2(w[2], w[57]);
    // Layer 2
    Ops::sort2(w[76], w[83]);
    Ops::sort2(w[60], w[75]);
    Ops::sort2(w[40], w[51]);
    Ops::sort2(w[77], w[104]);
    Ops::sort2(w[65], w[90]);
    Ops::sort2(w[22], w[30]);
    Ops::sort2(w[9], w[15]);
    Ops::sort2(w[37], w[10]);
    Ops::sort2(w[46], w[16]);
    Ops::sort2(w[114], w[23]);
    Ops::sort2(w[106], w[31]);
    Ops::sort2(w[61], w[96]);
    Ops::sort2(w[53], w[86]);
    Ops::sort2(w[45], w[79]);
    Ops::sort2(w[36], w[69]);
    Ops::sort2(w[81], w[116]);
    Ops::sort2(w[73], w[110]);
    Ops::sort2(w[71], w[108]);
    Ops::sort2(w[67], w[100]);
    Ops::sort2(w[63], w[98]);
    Ops::sort2(w[57], w[92]);
    Ops::sort2(w[55], w[88]);
    Ops::sort2(w[49], w[84]);
    Ops::sort2(w[17], w[47]);
    Ops::sort2(w[13], w[42]);
    Ops::sort2(w[11], w[38]);
    Ops::sort2(w[7], w[34]);
    Ops::sort2(w[5], w[32]);
    // Layer 3
    w[10] = Ops::max2(w[10], w[19]);
    w[16] = Ops::max2(w[16], w[28]);
    w[23] = Ops::max2(w[23], w[40]);
    w[31] = Ops::max2(w[31], w[51]);
    w[83] = Ops::max2(w[83], w[95]);
    Ops::sort2(w[75], w[76]);
    Ops::sort2(w[90], w[104]);
    Ops::sort2(w[65], w[77]);
    Ops::sort2(w[114], w[37]);
    Ops::sort2(w[106], w[46]);
    Ops::sort2(w[79], w[96]);
    Ops::sort2(w[69], w[86]);
    Ops::sort2(w[45], w[61]);
    Ops::sort2(w[36], w[53]);
    Ops::sort2(w[98], w[116]);
    Ops::sort2(w[92], w[110]);
    Ops::sort2(w[88], w[108]);
    Ops::sort2(w[84], w[100]);
    Ops::sort2(w[63], w[81]);
    Ops::sort2(w[57], w[73]);
    Ops::sort2(w[55], w[71]);
    Ops::sort2(w[49], w[67]);
    Ops::sort2(w[32], w[47]);
    Ops::sort2(w[26], w[42]);
    Ops::sort2(w[24], w[38]);
    Ops::sort2(w[20], w[34]);
    // Layer 4
    Ops::sort2(w[30], w[10]);
    w[37] = Ops::max2(w[37], w[65]);
    w[46] = Ops::max2(w[46], w[77]);
    Ops::sort2(w[106], w[114]);
    Ops::sort2(w[86], w[96]);
    Ops::sort2(w[69], w[79]);
    Ops::sort2(w[53], w[61]);
    Ops::sort2(w[36], w[45]);
    Ops::sort2(w[108], w[116]);
    Ops::sort2(w[100], w[110]);
    Ops::sort2(w[88], w[98]);
    Ops::sort2(w[84], w[92]);
    Ops::sort2(w[71], w[81]);
    Ops::sort2(w[67], w[73]);
    Ops::sort2(w[55], w[63]);
    Ops::sort2(w[49], w[57]);
    Ops::sort2(w[38], w[47]);
    Ops::sort2(w[34], w[42]);
    Ops::sort2(w[24], w[32]);
    Ops::sort2(w[20], w[26]);
    // Layer 5
    Ops::sort2(w[22], w[30]);
    Ops::sort2(w[96], w[10]);
    Ops::sort2(w[86], w[16]);
    Ops::sort2(w[79], w[23]);
    Ops::sort2(w[69], w[31]);
    Ops::sort2(w[61], w[37]);
    w[114] = Ops::max2(w[114], w[90]);
    w[106] = Ops::max2(w[106], w[104]);
    Ops::sort2(w[110], w[116]);
    Ops::sort2(w[100], w[108]);
    Ops::sort2(w[92], w[98]);
    Ops::sort2(w[84], w[88]);
    Ops::sort2(w[73], w[81]);
    Ops::sort2(w[67], w[71]);
    Ops::sort2(w[57], w[63]);
    Ops::sort2(w[49], w[55]);
    Ops::sort2(w[42], w[47]);
    Ops::sort2(w[34], w[38]);
    Ops::sort2(w[26], w[32]);
    // Layer 6
    w[37] = Ops::max2(w[37], w[10]);
    Ops::sort2(w[46], w[16]);
    Ops::sort2(w[114], w[23]);
    Ops::sort2(w[106], w[31]);
    Ops::sort2(w[61], w[96]);
    Ops::sort2(w[53], w[86]);
    Ops::sort2(w[45], w[79]);
    w[116] = Ops::max2(w[116], w[44]);
    w[110] = Ops::max2(w[110], w[59]);
    w[108] = Ops::max2(w[108], w[60]);
    w[100] = Ops::max2(w[100], w[75]);
    w[98] = Ops::max2(w[98], w[76]);
    w[92] = Ops::max2(w[92], w[83]);
    // Layer 7
    w[31] = Ops::max2(w[31], w[16]);
    Ops::sort2(w[114], w[37]);
    Ops::sort2(w[106], w[46]);
    Ops::sort2(w[79], w[96]);
    Ops::sort2(w[69], w[86]);
    Ops::sort2(w[45], w[61]);
    Ops::sort2(w[36], w[53]);
    Ops::sort2(w[57], w[92]);
    Ops::sort2(w[47], w[116]);
    Ops::sort2(w[42], w[110]);
    Ops::sort2(w[38], w[108]);
    Ops::sort2(w[34], w[100]);
    Ops::sort2(w[32], w[98]);
    // Layer 8
    Ops::sort2(w[31], w[23]);
    Ops::sort2(w[46], w[37]);
    Ops::sort2(w[106], w[114]);
    Ops::sort2(w[86], w[96]);
    Ops::sort2(w[69], w[79]);
    Ops::sort2(w[53], w[61]);
    Ops::sort2(w[36], w[45]);
    Ops::sort2(w[38], w[47]);
    Ops::sort2(w[34], w[42]);
    Ops::sort2(w[81], w[116]);
    Ops::sort2(w[73], w[110]);
    Ops::sort2(w[71], w[108]);
    Ops::sort2(w[67], w[100]);
    Ops::sort2(w[63], w[98]);
    // Layer 9
    w[116] = Ops::max2(w[116], w[4]);
    w[110] = Ops::max2(w[110], w[9]);
    w[108] = Ops::max2(w[108], w[15]);
    w[100] = Ops::max2(w[100], w[22]);
    w[98] = Ops::max2(w[98], w[30]);
    w[92] = Ops::max2(w[92], w[36]);
    w[88] = Ops::max2(w[88], w[45]);
    w[84] = Ops::max2(w[84], w[53]);
    w[38] = Ops::max2(w[38], w[23]);
    Ops::sort2(w[42], w[47]);
    Ops::sort2(w[63], w[81]);
    Ops::sort2(w[57], w[73]);
    Ops::sort2(w[55], w[71]);
    Ops::sort2(w[49], w[67]);
    // Layer 10
    w[47] = Ops::max2(w[47], w[37]);
    w[42] = Ops::max2(w[42], w[31]);
    Ops::sort2(w[71], w[81]);
    Ops::sort2(w[67], w[73]);
    Ops::sort2(w[55], w[63]);
    Ops::sort2(w[49], w[57]);
    // Layer 11
    Ops::sort2(w[73], w[81]);
    Ops::sort2(w[67], w[71]);
    Ops::sort2(w[57], w[63]);
    Ops::sort2(w[49], w[55]);
    // Layer 12
    w[81] = Ops::max2(w[81], w[61]);
    w[73] = Ops::max2(w[73], w[69]);
    w[71] = Ops::max2(w[71], w[79]);
    w[67] = Ops::max2(w[67], w[86]);
    w[63] = Ops::max2(w[63], w[96]);
    w[57] = Ops::max2(w[57], w[106]);
    w[55] = Ops::max2(w[55], w[114]);
    w[49] = Ops::max2(w[49], w[46]);
    out_elems[1] = w[0];
    out_elems[2] = w[2];
    out_elems[3] = w[5];
    out_elems[4] = w[7];
    out_elems[5] = w[11];
    out_elems[6] = w[13];
    out_elems[7] = w[17];
    out_elems[8] = w[20];
    out_elems[9] = w[24];
    out_elems[10] = w[26];
    out_elems[11] = w[32];
    out_elems[12] = w[34];
    out_elems[13] = w[38];
    out_elems[14] = w[42];
    out_elems[15] = w[47];
    out_elems[16] = w[49];
    out_elems[17] = w[55];
    out_elems[18] = w[57];
    out_elems[19] = w[63];
    out_elems[20] = w[67];
    out_elems[21] = w[71];
    out_elems[22] = w[73];
    out_elems[23] = w[81];
    out_elems[24] = w[84];
    out_elems[25] = w[88];
    out_elems[26] = w[92];
    out_elems[27] = w[98];
    out_elems[28] = w[100];
    out_elems[29] = w[108];
    out_elems[30] = w[110];
    out_elems[31] = w[116];
}


// ============================================================================
// 4. Clean Drop-In Dispatch API & Batched UltraMem / PEER GPU Routing Kernel
// ============================================================================

template <int K, bool SORTED = false, typename Ops = OpsLosslessKV64>
SF_HD SF_INLINE void hyperbola_route_token(
    const float* __restrict__ A_sorted_desc,
    const float* __restrict__ B_sorted_desc,
    typename Ops::Elem* __restrict__ out_elems)
{
    if constexpr (K == 4 && !SORTED)       hyperbola_topk_4_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 4 && SORTED)   hyperbola_sorted_topk_4_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 8 && !SORTED)  hyperbola_topk_8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 8 && SORTED)   hyperbola_sorted_topk_8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 16 && !SORTED) hyperbola_topk_16_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 16 && SORTED)  hyperbola_sorted_topk_16_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 32 && !SORTED) hyperbola_topk_32_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 32 && SORTED)  hyperbola_sorted_topk_32_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
}

// Convenience wrapper: lossless FP32 scores + packed (i<<4)|j [K<=16] or (i<<5)|j [K=32] expert IDs
template <int K, bool SORTED = false>
SF_HD SF_INLINE void hyperbola_topk_f32_kv(
    const float* __restrict__ A_sorted_desc,
    const float* __restrict__ B_sorted_desc,
    float* __restrict__ out_scores,
    uint16_t* __restrict__ out_packed_ij)
{
    uint64_t elems[K];
    hyperbola_route_token<K, SORTED, OpsLosslessKV64>(A_sorted_desc, B_sorted_desc, elems);
    for (int k = 0; k < K; ++k) {
        out_scores[k] = unpack_f32_from_u64(elems[k]);
        out_packed_ij[k] = unpack_idx_from_u64(elems[k]);
    }
}

// Convenience wrapper: single-register 32-bit Blackwell SM100 DPX (BF16 score + 16-bit packed_ij)
template <int K, bool SORTED = false>
SF_HD SF_INLINE void hyperbola_topk_bf16_dpx32(
    const float* __restrict__ A_sorted_desc,
    const float* __restrict__ B_sorted_desc,
    float* __restrict__ out_scores,
    uint16_t* __restrict__ out_packed_ij)
{
    int32_t elems[K];
    hyperbola_route_token<K, SORTED, OpsBlackwellDPX32>(A_sorted_desc, B_sorted_desc, elems);
    for (int k = 0; k < K; ++k) {
        out_scores[k] = unpack_bf16_from_i32(elems[k]);
        out_packed_ij[k] = unpack_idx_from_i32(elems[k]);
    }
}

#if defined(__CUDACC__) || defined(__HIPCC__)
// One thread per token (32/64 tokens per warp/wavefront in lockstep, ZERO shared memory, ZERO shuffles!)
template <int K, bool SORTED = false, bool USE_BF16_DPX32 = false>
__global__ void ultramem_peer_hyperbola_topk_kernel(
    const float* __restrict__ A_topk,   // [num_tokens, K], sorted descending
    const float* __restrict__ B_topk,   // [num_tokens, K], sorted descending
    float* __restrict__ out_scores,     // [num_tokens, K]
    uint16_t* __restrict__ out_packed_ij, // [num_tokens, K]: (i<<4)|j for K<=16, (i<<5)|j for K=32
    int num_tokens)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tokens) return;

    float a_reg[K], b_reg[K];
    const float* a_ptr = A_topk + tid * K;
    const float* b_ptr = B_topk + tid * K;
    #pragma unroll
    for (int i = 0; i < K; ++i) {
        a_reg[i] = a_ptr[i];
        b_reg[i] = b_ptr[i];
    }

    float s_out[K];
    uint16_t id_out[K];
    if constexpr (USE_BF16_DPX32) {
        hyperbola_topk_bf16_dpx32<K, SORTED>(a_reg, b_reg, s_out, id_out);
    } else {
        hyperbola_topk_f32_kv<K, SORTED>(a_reg, b_reg, s_out, id_out);
    }

    float* so = out_scores + tid * K;
    uint16_t* io = out_packed_ij + tid * K;
    #pragma unroll
    for (int k = 0; k < K; ++k) {
        so[k] = s_out[k];
        io[k] = id_out[k];
    }
}
#endif

} // namespace ultramem
} // namespace sortforge
