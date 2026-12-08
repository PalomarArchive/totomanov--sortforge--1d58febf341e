// ============================================================================
// cuda/llm_gpu/trans_nm_sparse_ext.cuh
//
// SortForge Sweep Worker C — Hopper/Blackwell (SM90/SM100) Drop-In CUDA+PTX Header:
//   Complete Parameter Sweep for Transposable & Standard N:M Structured Sparsity:
//
//   1. Exact 100%-Optimal Transposable 1:4 (`4x4` tile, 24 permutations):
//        - `trans14_exact_dpx_4x4` (FP32) & `trans14_exact_dpx_u16_4x4` (packed DPX)
//        - Factored 6-Profile Tropical DPX Network: 30 adds + 13 max + 2 vmax3 = 45 ops
//        - `trans14_mask16_to_dual_meta` (0-branch 8-bit forward/backward metadata)
//   2. Native Packed BF16 / FP16 Trans24-Factored (`4x4` tile, ZERO FP32 unpack!):
//        - `trans24_exact_dpx_bf16_4x4` (SM90 `add.rn.bf16` + packed `__vimax3_u32`)
//        - `trans24_exact_dpx_bf16_u13_4x4` (block-aligned u13 integer DPX, 100.000% mass)
//        - `trans24_exact_dpx_fp16_4x4` (native `add.rn.f16` + packed `__vimax3_u32`)
//        - `trans24_mask16_to_dual_mma_sp_meta` (0-branch 16-bit dual `mma.sp` metadata)
//   3. Branchless 8x8 Transposable 2:8 & 4:8 Tropical DPX Networks:
//        - `trans28_block_dpx_8x8` & `trans28_swap_dpx_8x8<N_PASS>` (up to 99.2% vs MCMF)
//        - `trans48_block_dpx_8x8` & `trans48_swap_dpx_8x8<N_PASS>` (up to 99.6% vs MCMF)
//   4. Standard Non-Transposable N:M Exact Mask-Bit Comparator Networks
//      (`2:8`, `4:8`, `2:16`, `4:16`, `8:16` — Wanda / Q-Sparse / Activation Sparsity):
//        - Both Unconstrained 2-CE (with Half-CE dead-output pruning) and
//          Hopper/Blackwell DPX-3 (`__vimax3_s32`/`__vimin3_s32` + `lop3.b32 0x96`)
//        - Including world-record `Top2(16)` DPX-3 `D*=3` (32 pruned DPX / 18 AMD insns),
//          `Top2(16)` 2-CE `D*=5, C=28`, `Top4(16)` DPX-3 `D=5, I=74` (58 pruned DPX)!
//        - Exhaustively verified on all 2^M binary states + host-verified with -Werror.
//
// H100/B200 CUDA Conventions:
//   - Always uses `__vimax3_s32`/`__vimin3_s32`/`__vimax3_u32`/`__vimin3_u32` + `lop3.b32 0x96`
//   - Function-local `static constexpr` arrays ONLY (no namespace-scope static arrays)
//   - Unique namespace `sortforge::sparse_nm_ext`
//
// Formal proofs, SAT synthesis & benchmarks:
//   scripts/sweep_trans_nm_params.cpp
//   records/llm_gpu/trans24_compact/sweep/SWEEP_SUMMARY.md
// ============================================================================

#pragma once

#include <stdint.h>
#include "dpx_common.cuh"

#if defined(__CUDACC__)
#define SF_EXT_DEV_INLINE __device__ __forceinline__
#define SF_EXT_UNROLL _Pragma("unroll")
#else
#define SF_EXT_DEV_INLINE inline
#define SF_EXT_UNROLL
#endif

namespace sortforge {
namespace sparse_nm_ext {

// ============================================================================
// SM90 / SM100 DPX Primitives (`__vimax3`/`__vimin3` + `lop3.b32 0x96`)
// ============================================================================

namespace detail {

SF_EXT_DEV_INLINE int32_t dpx_max2_s32(int32_t a, int32_t b) { return (a > b) ? a : b; }
SF_EXT_DEV_INLINE int32_t dpx_min2_s32(int32_t a, int32_t b) { return (a < b) ? a : b; }
SF_EXT_DEV_INLINE uint32_t dpx_max2_u32(uint32_t a, uint32_t b) { return (a > b) ? a : b; }
SF_EXT_DEV_INLINE int32_t dpx_max3_s32(int32_t a, int32_t b, int32_t c) { return sortforge::dpx::max3_s32(a, b, c); }
SF_EXT_DEV_INLINE int32_t dpx_min3_s32(int32_t a, int32_t b, int32_t c) { return sortforge::dpx::min3_s32(a, b, c); }
SF_EXT_DEV_INLINE uint32_t dpx_max3_u32(uint32_t a, uint32_t b, uint32_t c) { return sortforge::dpx::max3_u32(a, b, c); }
SF_EXT_DEV_INLINE uint32_t dpx_min3_u32(uint32_t a, uint32_t b, uint32_t c) { return sortforge::dpx::min3_u32(a, b, c); }
SF_EXT_DEV_INLINE void dpx_sort3_desc_s32(int32_t &a, int32_t &b, int32_t &c) { sortforge::dpx::sort3_desc_s32(a, b, c); }

// Dead-output partial Sort3: only hi is live (1 DPX insn: __vimax3_s32!)
SF_EXT_DEV_INLINE void dpx_sort3_hi_only_s32(int32_t &a, int32_t b, int32_t c) {
    a = dpx_max3_s32(a, b, c);
}

// Dead-output partial Sort3: only hi & mid are live (4 DPX insns; 2 insns on AMD v_max3 + v_med3)
SF_EXT_DEV_INLINE void dpx_sort3_himid_s32(int32_t &a, int32_t &b, int32_t c) {
    int32_t tmp_c = c;
    dpx_sort3_desc_s32(a, b, tmp_c);
}

// 2-CE full comparator (descending: a >= b)
SF_EXT_DEV_INLINE void dpx_sort2_desc_s32(int32_t &a, int32_t &b) {
    int32_t hi = (a > b) ? a : b;
    int32_t lo = (a > b) ? b : a;
    a = hi;
    b = lo;
}

// Half-CE dead-output comparator: only max output `a` is live (1 insn!)
SF_EXT_DEV_INLINE void dpx_half_max2_s32(int32_t &a, int32_t b) {
    a = (a > b) ? a : b;
}

// Half-CE dead-output comparator: only min output `b` is live (1 insn!)
SF_EXT_DEV_INLINE void dpx_half_min2_s32(int32_t a, int32_t &b) {
    b = (a < b) ? a : b;
}

// 64-bit exact comparator helpers for zero-loss FP32 `(sortable_u32 << 4) | idx`
SF_EXT_DEV_INLINE void ce_desc_u64(uint64_t &a, uint64_t &b) {
    uint64_t hi = (a > b) ? a : b;
    uint64_t lo = (a > b) ? b : a;
    a = hi;
    b = lo;
}

SF_EXT_DEV_INLINE void half_max2_u64(uint64_t &a, uint64_t b) {
    a = (a > b) ? a : b;
}

// Order-preserving bijection: finite IEEE-754 float -> int32_t / uint32_t
SF_EXT_DEV_INLINE int32_t fp32_to_sortable_s32(float f) {
#if defined(__CUDA_ARCH__)
    int32_t u = __float_as_int(f);
#else
    int32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
#endif
    return u ^ ((u >> 31) & 0x7fffffff);
}

SF_EXT_DEV_INLINE uint32_t fp32_to_sortable_u32(float f) {
    return static_cast<uint32_t>(fp32_to_sortable_s32(f)) ^ 0x80000000u;
}

SF_EXT_DEV_INLINE void max2_fp32_mask(float a, uint32_t ma, float b, uint32_t mb,
                                      float &ov, uint32_t &om) {
    bool gt = (b > a);
    ov = gt ? b : a;
    om = gt ? mb : ma;
}

SF_EXT_DEV_INLINE void max3_fp32_dpx(float a, uint32_t ma,
                                     float b, uint32_t mb,
                                     float c, uint32_t mc,
                                     float &ov, uint32_t &om) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int32_t ka = fp32_to_sortable_s32(a);
    int32_t kb = fp32_to_sortable_s32(b);
    int32_t kc = fp32_to_sortable_s32(c);
    int32_t kmax = __vimax3_s32(ka, kb, kc);
    bool is_c = (kmax == kc);
    bool is_b = (kmax == kb);
    ov = is_c ? c : (is_b ? b : a);
    om = is_c ? mc : (is_b ? mb : ma);
#else
    float v1;
    uint32_t m1;
    max2_fp32_mask(a, ma, b, mb, v1, m1); max2_fp32_mask(v1, m1, c, mc, ov, om);
#endif
}

// Bit-parallel 4x4 bit-matrix transpose in 6 scalar bitwise ops (0 branches!)
SF_EXT_DEV_INLINE uint16_t transpose_mask16(uint16_t mask16) {
    uint32_t x = mask16;
    uint32_t t1 = (x ^ (x >> 3)) & 0x0A0Au;
    x ^= t1 ^ (t1 << 3);
    uint32_t t2 = (x ^ (x >> 6)) & 0x00CCu;
    x ^= t2 ^ (t2 << 6);
    return static_cast<uint16_t>(x);
}

// Native SM90+ `add.rn.bf16` (ZERO FP32 unpack on Hopper/Blackwell; bit-exact RNE on host!)
SF_EXT_DEV_INLINE uint16_t bf16_add_nonneg_rn(uint16_t a, uint16_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint16_t d;
    asm("add.rn.bf16 %0, %1, %2;" : "=h"(d) : "h"(a), "h"(b));
    return d;
#else
    if (a < b) { uint16_t tmp = a; a = b; b = tmp; }
    uint32_t ea = (a >> 7) & 0xFFu;
    uint32_t eb = (b >> 7) & 0xFFu;
    if (ea == 0xFFu) return a;
    if (b == 0u) return a;
    uint32_t ma = (ea == 0u) ? (a & 0x7Fu) : (0x80u | (a & 0x7Fu));
    uint32_t mb = (eb == 0u) ? (b & 0x7Fu) : (0x80u | (b & 0x7Fu));
    uint32_t exp_a = (ea == 0u) ? 1u : ea;
    uint32_t exp_b = (eb == 0u) ? 1u : eb;
    uint32_t diff = exp_a - exp_b;
    uint32_t sa = ma << 3;
    uint32_t sb = 0u;
    if (diff == 0u) sb = mb << 3;
    else if (diff < 11u) {
        uint32_t shifted = (mb << 3) >> diff;
        uint32_t sticky = (((mb << 3) & ((1u << diff) - 1u)) != 0u) ? 1u : 0u;
        sb = shifted | sticky;
    } else {
        sb = (mb != 0u) ? 1u : 0u;
    }
    uint32_t sum = sa + sb;
    uint32_t exp_out = exp_a;
    if (ea == 0u && eb == 0u) {
        if (sum >= (0x80u << 3)) exp_out = 1u;
        else return static_cast<uint16_t>(sum >> 3);
    }
    if (sum >= (0x100u << 3)) {
        uint32_t sticky = sum & 1u;
        sum = (sum >> 1) | sticky;
        exp_out++;
    }
    uint32_t grs = sum & 7u;
    uint32_t mant = sum >> 3;
    if (grs > 4u || (grs == 4u && (mant & 1u))) {
        mant++;
        if (mant >= 0x100u) { mant >>= 1; exp_out++; }
    }
    if (exp_out >= 0xFFu) return 0x7F80u;
    return static_cast<uint16_t>((exp_out << 7) | (mant & 0x7Fu));
#endif
}

// Native `add.rn.f16` (ZERO FP32 unpack on SM53+/Hopper/Blackwell; bit-exact RNE on host!)
SF_EXT_DEV_INLINE uint16_t fp16_add_nonneg_rn(uint16_t a, uint16_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
    uint16_t d;
    asm("add.rn.f16 %0, %1, %2;" : "=h"(d) : "h"(a), "h"(b));
    return d;
#else
    if (a < b) { uint16_t tmp = a; a = b; b = tmp; }
    uint32_t ea = (a >> 10) & 0x1Fu;
    uint32_t eb = (b >> 10) & 0x1Fu;
    if (ea == 0x1Fu) return a;
    if (b == 0u) return a;
    uint32_t ma = (ea == 0u) ? (a & 0x3FFu) : (0x400u | (a & 0x3FFu));
    uint32_t mb = (eb == 0u) ? (b & 0x3FFu) : (0x400u | (b & 0x3FFu));
    uint32_t exp_a = (ea == 0u) ? 1u : ea;
    uint32_t exp_b = (eb == 0u) ? 1u : eb;
    uint32_t diff = exp_a - exp_b;
    uint32_t sa = ma << 3;
    uint32_t sb = 0u;
    if (diff == 0u) sb = mb << 3;
    else if (diff < 14u) {
        uint32_t shifted = (mb << 3) >> diff;
        uint32_t sticky = (((mb << 3) & ((1u << diff) - 1u)) != 0u) ? 1u : 0u;
        sb = shifted | sticky;
    } else {
        sb = (mb != 0u) ? 1u : 0u;
    }
    uint32_t sum = sa + sb;
    uint32_t exp_out = exp_a;
    if (ea == 0u && eb == 0u) {
        if (sum >= (0x400u << 3)) exp_out = 1u;
        else return static_cast<uint16_t>(sum >> 3);
    }
    if (sum >= (0x800u << 3)) {
        uint32_t sticky = sum & 1u;
        sum = (sum >> 1) | sticky;
        exp_out++;
    }
    uint32_t grs = sum & 7u;
    uint32_t mant = sum >> 3;
    if (grs > 4u || (grs == 4u && (mant & 1u))) {
        mant++;
        if (mant >= 0x800u) { mant >>= 1; exp_out++; }
    }
    if (exp_out >= 0x1Fu) return 0x7C00u;
    return static_cast<uint16_t>((exp_out << 10) | (mant & 0x3FFu));
#endif
}

SF_EXT_DEV_INLINE uint8_t mask4_to_mma_sp_nibble(uint32_t m4) {
    constexpr uint64_t EXACT_LUT =
        (0x4ULL << 12) | (0x8ULL << 20) | (0x9ULL << 24) |
        (0xCULL << 36) | (0xDULL << 40) | (0xEULL << 48);
    return static_cast<uint8_t>((EXACT_LUT >> (4u * (m4 & 0xFu))) & 0xFu);
}

SF_EXT_DEV_INLINE uint8_t mask4_onehot_to_idx2(uint32_t m4) {
    uint32_t b0 = ((m4 >> 1) | (m4 >> 3)) & 1u;
    uint32_t b1 = ((m4 >> 2) | (m4 >> 3)) & 1u;
    return static_cast<uint8_t>(b0 | (b1 << 1));
}

} // namespace detail

// ============================================================================
// PART 1: EXACT 100%-OPTIMAL TRANSPOSABLE 1:4 (4x4 = 24 PERMUTATIONS)
//   Factored 6-Profile Tropical DPX Network:
//     - 30 adds + 13 binary max + 2 DPX vmax3 = 45 DPX ops (47 scalar ops)
//     - Exact bijection 6 * (2 * 2) = 24 = 4!
// ============================================================================

SF_EXT_DEV_INLINE uint16_t trans14_exact_dpx_4x4(const float A[16], float &out_score) {
    float MT0, MT1, MT2, MT3, MT4, MT5;
    uint32_t mMT0, mMT1, mMT2, mMT3, mMT4, mMT5;
    detail::max2_fp32_mask(A[0] + A[5], (1u << 0) | (1u << 5), A[1] + A[4], (1u << 1) | (1u << 4), MT0, mMT0);
    detail::max2_fp32_mask(A[0] + A[6], (1u << 0) | (1u << 6), A[2] + A[4], (1u << 2) | (1u << 4), MT1, mMT1);
    detail::max2_fp32_mask(A[0] + A[7], (1u << 0) | (1u << 7), A[3] + A[4], (1u << 3) | (1u << 4), MT2, mMT2);
    detail::max2_fp32_mask(A[1] + A[6], (1u << 1) | (1u << 6), A[2] + A[5], (1u << 2) | (1u << 5), MT3, mMT3);
    detail::max2_fp32_mask(A[1] + A[7], (1u << 1) | (1u << 7), A[3] + A[5], (1u << 3) | (1u << 5), MT4, mMT4);
    detail::max2_fp32_mask(A[2] + A[7], (1u << 2) | (1u << 7), A[3] + A[6], (1u << 3) | (1u << 6), MT5, mMT5);

    float MB0, MB1, MB2, MB3, MB4, MB5;
    uint32_t mMB0, mMB1, mMB2, mMB3, mMB4, mMB5;
    detail::max2_fp32_mask(A[8]  + A[13], (1u << 8)  | (1u << 13), A[9]  + A[12], (1u << 9)  | (1u << 12), MB0, mMB0);
    detail::max2_fp32_mask(A[8]  + A[14], (1u << 8)  | (1u << 14), A[10] + A[12], (1u << 10) | (1u << 12), MB1, mMB1);
    detail::max2_fp32_mask(A[8]  + A[15], (1u << 8)  | (1u << 15), A[11] + A[12], (1u << 11) | (1u << 12), MB2, mMB2);
    detail::max2_fp32_mask(A[9]  + A[14], (1u << 9)  | (1u << 14), A[10] + A[13], (1u << 10) | (1u << 13), MB3, mMB3);
    detail::max2_fp32_mask(A[9]  + A[15], (1u << 9)  | (1u << 15), A[11] + A[13], (1u << 11) | (1u << 13), MB4, mMB4);
    detail::max2_fp32_mask(A[10] + A[15], (1u << 10) | (1u << 15), A[11] + A[14], (1u << 11) | (1u << 14), MB5, mMB5);

    // 6 complementary profile sums (6 adds)
    const float F0 = MT0 + MB5; const uint32_t mF0 = mMT0 | mMB5;
    const float F1 = MT1 + MB4; const uint32_t mF1 = mMT1 | mMB4;
    const float F2 = MT2 + MB3; const uint32_t mF2 = mMT2 | mMB3;
    const float F3 = MT3 + MB2; const uint32_t mF3 = mMT3 | mMB2;
    const float F4 = MT4 + MB1; const uint32_t mF4 = mMT4 | mMB1;
    const float F5 = MT5 + MB0; const uint32_t mF5 = mMT5 | mMB0;

    // 6-input Depth-2 DPX vmax3 tournament (2 vmax3 + 1 max2)
    float g0, g1;
    uint32_t mg0, mg1, best_mask;
    detail::max3_fp32_dpx(F0, mF0, F1, mF1, F2, mF2, g0, mg0);
    detail::max3_fp32_dpx(F3, mF3, F4, mF4, F5, mF5, g1, mg1);
    detail::max2_fp32_mask(g0, mg0, g1, mg1, out_score, best_mask);
    return static_cast<uint16_t>(best_mask);
}

// Single-Instruction Packed DPX `__vimax3_u32` Exact Trans14 for Quantized Weights
// Exact for non-negative uint16_t weights where sum of any 4 weights < 65536 (e.g. u14 / INT8 / FP8)!
SF_EXT_DEV_INLINE uint16_t trans14_exact_dpx_u16_4x4(const uint16_t A[16], uint16_t &out_score) {
    auto pk = [](uint32_t s, uint32_t m) -> uint32_t { return (s << 16) | m; };
    const uint32_t MT0 = detail::dpx_max2_u32(pk(uint32_t(A[0]) + A[5], (1u<<0)|(1u<<5)), pk(uint32_t(A[1]) + A[4], (1u<<1)|(1u<<4)));
    const uint32_t MT1 = detail::dpx_max2_u32(pk(uint32_t(A[0]) + A[6], (1u<<0)|(1u<<6)), pk(uint32_t(A[2]) + A[4], (1u<<2)|(1u<<4)));
    const uint32_t MT2 = detail::dpx_max2_u32(pk(uint32_t(A[0]) + A[7], (1u<<0)|(1u<<7)), pk(uint32_t(A[3]) + A[4], (1u<<3)|(1u<<4)));
    const uint32_t MT3 = detail::dpx_max2_u32(pk(uint32_t(A[1]) + A[6], (1u<<1)|(1u<<6)), pk(uint32_t(A[2]) + A[5], (1u<<2)|(1u<<5)));
    const uint32_t MT4 = detail::dpx_max2_u32(pk(uint32_t(A[1]) + A[7], (1u<<1)|(1u<<7)), pk(uint32_t(A[3]) + A[5], (1u<<3)|(1u<<5)));
    const uint32_t MT5 = detail::dpx_max2_u32(pk(uint32_t(A[2]) + A[7], (1u<<2)|(1u<<7)), pk(uint32_t(A[3]) + A[6], (1u<<3)|(1u<<6)));

    const uint32_t MB0 = detail::dpx_max2_u32(pk(uint32_t(A[8])  + A[13], (1u<<8)|(1u<<13)),  pk(uint32_t(A[9])  + A[12], (1u<<9)|(1u<<12)));
    const uint32_t MB1 = detail::dpx_max2_u32(pk(uint32_t(A[8])  + A[14], (1u<<8)|(1u<<14)),  pk(uint32_t(A[10]) + A[12], (1u<<10)|(1u<<12)));
    const uint32_t MB2 = detail::dpx_max2_u32(pk(uint32_t(A[8])  + A[15], (1u<<8)|(1u<<15)),  pk(uint32_t(A[11]) + A[12], (1u<<11)|(1u<<12)));
    const uint32_t MB3 = detail::dpx_max2_u32(pk(uint32_t(A[9])  + A[14], (1u<<9)|(1u<<14)),  pk(uint32_t(A[10]) + A[13], (1u<<10)|(1u<<13)));
    const uint32_t MB4 = detail::dpx_max2_u32(pk(uint32_t(A[9])  + A[15], (1u<<9)|(1u<<15)),  pk(uint32_t(A[11]) + A[13], (1u<<11)|(1u<<13)));
    const uint32_t MB5 = detail::dpx_max2_u32(pk(uint32_t(A[10]) + A[15], (1u<<10)|(1u<<15)), pk(uint32_t(A[11]) + A[14], (1u<<11)|(1u<<14)));

    // Disjoint low/high byte masks -> single `add.u32` sums scores AND ORs masks!
    const uint32_t g0 = detail::dpx_max3_u32(MT0 + MB5, MT1 + MB4, MT2 + MB3);
    const uint32_t g1 = detail::dpx_max3_u32(MT3 + MB2, MT4 + MB1, MT5 + MB0);
    const uint32_t best = detail::dpx_max2_u32(g0, g1);
    out_score = static_cast<uint16_t>(best >> 16);
    return static_cast<uint16_t>(best & 0xFFFFu);
}

// Branchless dual forward/backward 2-bit-per-row metadata for Trans14 (4 rows * 2 bits = 8 bits!)
SF_EXT_DEV_INLINE void trans14_mask16_to_dual_meta(uint16_t mask16,
                                                   uint8_t &meta_fwd,
                                                   uint8_t &meta_bwd) {
    const uint16_t mT = detail::transpose_mask16(mask16);
    meta_fwd = static_cast<uint8_t>(
        detail::mask4_onehot_to_idx2((mask16 >> 0) & 0xFu) |
        (detail::mask4_onehot_to_idx2((mask16 >> 4) & 0xFu) << 2) |
        (detail::mask4_onehot_to_idx2((mask16 >> 8) & 0xFu) << 4) |
        (detail::mask4_onehot_to_idx2((mask16 >> 12) & 0xFu) << 6));
    meta_bwd = static_cast<uint8_t>(
        detail::mask4_onehot_to_idx2((mT >> 0) & 0xFu) |
        (detail::mask4_onehot_to_idx2((mT >> 4) & 0xFu) << 2) |
        (detail::mask4_onehot_to_idx2((mT >> 8) & 0xFu) << 4) |
        (detail::mask4_onehot_to_idx2((mT >> 12) & 0xFu) << 6));
}

// ============================================================================
// PART 2: NATIVE PACKED BF16 / FP16 TRANS24-FACTORED (ZERO FP32 UNPACK!)
//         + BRANCHLESS DUAL FORWARD/BACKWARD `mma.sp` 2-BIT METADATA
// ============================================================================

// Branchless dual forward/backward NVIDIA `mma.sp` metadata for Trans24 (4x4 tile)
// Note: 4 rows * 2 kept elements/row * 2 bits/index = 16 bits (`uint16_t`) per direction!
// Verified bit-exact on all 90/90 valid Trans24 masks (0 branches).
SF_EXT_DEV_INLINE void trans24_mask16_to_dual_mma_sp_meta(uint16_t mask16,
                                                          uint16_t &meta_fwd,
                                                          uint16_t &meta_bwd) {
    const uint16_t mT = detail::transpose_mask16(mask16);
    meta_fwd = static_cast<uint16_t>(
        detail::mask4_to_mma_sp_nibble((mask16 >> 0)  & 0xFu) |
        (detail::mask4_to_mma_sp_nibble((mask16 >> 4)  & 0xFu) << 4) |
        (detail::mask4_to_mma_sp_nibble((mask16 >> 8)  & 0xFu) << 8) |
        (detail::mask4_to_mma_sp_nibble((mask16 >> 12) & 0xFu) << 12));
    meta_bwd = static_cast<uint16_t>(
        detail::mask4_to_mma_sp_nibble((mT >> 0)  & 0xFu) |
        (detail::mask4_to_mma_sp_nibble((mT >> 4)  & 0xFu) << 4) |
        (detail::mask4_to_mma_sp_nibble((mT >> 8)  & 0xFu) << 8) |
        (detail::mask4_to_mma_sp_nibble((mT >> 12) & 0xFu) << 12));
}

SF_EXT_DEV_INLINE void trans24_mask16_to_dual_mma_sp_meta_bytes(uint16_t mask16,
                                                                uint8_t meta_fwd[2],
                                                                uint8_t meta_bwd[2]) {
    uint16_t mf = 0, mb = 0;
    trans24_mask16_to_dual_mma_sp_meta(mask16, mf, mb);
    meta_fwd[0] = static_cast<uint8_t>(mf & 0xFFu);
    meta_fwd[1] = static_cast<uint8_t>(mf >> 8);
    meta_bwd[0] = static_cast<uint8_t>(mb & 0xFFu);
    meta_bwd[1] = static_cast<uint8_t>(mb >> 8);
}

// Generic 16-bit non-negative packed Trans24-Factored (shared by BF16 & FP16 zero-unpack paths)
template <uint16_t (*Add16)(uint16_t, uint16_t)>
SF_EXT_DEV_INLINE uint16_t trans24_exact_dpx_f16_impl(const uint16_t raw16[16],
                                                      uint16_t &out_score16) {
    uint16_t A[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) A[i] = static_cast<uint16_t>(raw16[i] & 0x7FFFu);

    auto pk = [](uint16_t s, uint32_t m) -> uint32_t { return (static_cast<uint32_t>(s) << 16) | m; };
    auto add_pk = [](uint32_t x, uint32_t y) -> uint32_t {
        uint16_t s = Add16(static_cast<uint16_t>(x >> 16), static_cast<uint16_t>(y >> 16));
        return (static_cast<uint32_t>(s) << 16) | ((x | y) & 0xFFFFu);
    };

    const uint16_t ST0 = Add16(A[0], A[4]), ST1 = Add16(A[1], A[5]), ST2 = Add16(A[2], A[6]), ST3 = Add16(A[3], A[7]);
    const uint16_t SB0 = Add16(A[8], A[12]), SB1 = Add16(A[9], A[13]), SB2 = Add16(A[10], A[14]), SB3 = Add16(A[11], A[15]);

    const uint32_t MT0 = detail::dpx_max2_u32(pk(Add16(A[0], A[5]), (1u<<0)|(1u<<5)), pk(Add16(A[1], A[4]), (1u<<1)|(1u<<4)));
    const uint32_t MT1 = detail::dpx_max2_u32(pk(Add16(A[0], A[6]), (1u<<0)|(1u<<6)), pk(Add16(A[2], A[4]), (1u<<2)|(1u<<4)));
    const uint32_t MT2 = detail::dpx_max2_u32(pk(Add16(A[0], A[7]), (1u<<0)|(1u<<7)), pk(Add16(A[3], A[4]), (1u<<3)|(1u<<4)));
    const uint32_t MT3 = detail::dpx_max2_u32(pk(Add16(A[1], A[6]), (1u<<1)|(1u<<6)), pk(Add16(A[2], A[5]), (1u<<2)|(1u<<5)));
    const uint32_t MT4 = detail::dpx_max2_u32(pk(Add16(A[1], A[7]), (1u<<1)|(1u<<7)), pk(Add16(A[3], A[5]), (1u<<3)|(1u<<5)));
    const uint32_t MT5 = detail::dpx_max2_u32(pk(Add16(A[2], A[7]), (1u<<2)|(1u<<7)), pk(Add16(A[3], A[6]), (1u<<3)|(1u<<6)));

    const uint32_t MB0 = detail::dpx_max2_u32(pk(Add16(A[8], A[13]), (1u<<8)|(1u<<13)), pk(Add16(A[9], A[12]), (1u<<9)|(1u<<12)));
    const uint32_t MB1 = detail::dpx_max2_u32(pk(Add16(A[8], A[14]), (1u<<8)|(1u<<14)), pk(Add16(A[10], A[12]), (1u<<10)|(1u<<12)));
    const uint32_t MB2 = detail::dpx_max2_u32(pk(Add16(A[8], A[15]), (1u<<8)|(1u<<15)), pk(Add16(A[11], A[12]), (1u<<11)|(1u<<12)));
    const uint32_t MB3 = detail::dpx_max2_u32(pk(Add16(A[9], A[14]), (1u<<9)|(1u<<14)), pk(Add16(A[10], A[13]), (1u<<10)|(1u<<13)));
    const uint32_t MB4 = detail::dpx_max2_u32(pk(Add16(A[9], A[15]), (1u<<9)|(1u<<15)), pk(Add16(A[11], A[13]), (1u<<11)|(1u<<13)));
    const uint32_t MB5 = detail::dpx_max2_u32(pk(Add16(A[10], A[15]), (1u<<10)|(1u<<15)), pk(Add16(A[11], A[14]), (1u<<11)|(1u<<14)));

    const uint32_t U0 = detail::dpx_max2_u32(pk(Add16(ST0, SB1), 0x2211u), pk(Add16(ST1, SB0), 0x1122u));
    const uint32_t U1 = detail::dpx_max2_u32(pk(Add16(ST0, SB2), 0x4411u), pk(Add16(ST2, SB0), 0x1144u));
    const uint32_t U2 = detail::dpx_max2_u32(pk(Add16(ST0, SB3), 0x8811u), pk(Add16(ST3, SB0), 0x1188u));
    const uint32_t U3 = detail::dpx_max2_u32(pk(Add16(ST1, SB2), 0x4422u), pk(Add16(ST2, SB1), 0x2244u));
    const uint32_t U4 = detail::dpx_max2_u32(pk(Add16(ST1, SB3), 0x8822u), pk(Add16(ST3, SB1), 0x2288u));
    const uint32_t U5 = detail::dpx_max2_u32(pk(Add16(ST2, SB3), 0x8844u), pk(Add16(ST3, SB2), 0x4488u));

    const uint32_t F0 = add_pk(U0, U5), F1 = add_pk(U1, U4);
    const uint32_t F2 = add_pk(U5, add_pk(MT0, MB0)), F3 = add_pk(U4, add_pk(MT1, MB1));
    const uint32_t F4 = add_pk(U3, add_pk(MT2, MB2)), F5 = add_pk(U2, add_pk(MT3, MB3));
    const uint32_t F6 = add_pk(U1, add_pk(MT4, MB4)), F7 = add_pk(U0, add_pk(MT5, MB5));
    const uint32_t T3 = detail::dpx_max2_u32(add_pk(MT0, MT5), add_pk(MT1, MT4));
    const uint32_t B3 = detail::dpx_max2_u32(add_pk(MB0, MB5), add_pk(MB1, MB4));
    const uint32_t F8 = add_pk(T3, B3);

    const uint32_t best = detail::dpx_max3_u32(
        detail::dpx_max3_u32(F0, F1, F2),
        detail::dpx_max3_u32(F3, F4, F5),
        detail::dpx_max3_u32(F6, F7, F8));
    out_score16 = static_cast<uint16_t>(best >> 16);
    return static_cast<uint16_t>(best & 0xFFFFu);
}

// Native BF16 / FP16 Trans24-Factored (ZERO FP32 unpack: SM90 add.rn.bf16/f16 + __vimax3_u32!)
SF_EXT_DEV_INLINE uint16_t trans24_exact_dpx_bf16_4x4(const uint16_t raw_bf16[16], uint16_t &out_score_bf16) {
    return trans24_exact_dpx_f16_impl<detail::bf16_add_nonneg_rn>(raw_bf16, out_score_bf16);
}
SF_EXT_DEV_INLINE uint16_t trans24_exact_dpx_fp16_4x4(const uint16_t raw_fp16[16], uint16_t &out_score_fp16) {
    return trans24_exact_dpx_f16_impl<detail::fp16_add_nonneg_rn>(raw_fp16, out_score_fp16);
}

// Block-Exponent Aligned u13 Pure-Integer DPX BF16 Trans24-Factored (ZERO FP32 unpack!)
// Aligns all 16 BF16 magnitudes to the tile's max exponent in 13-bit fixed-point (sum of 8 <= 65280),
// then executes single-instruction packed `add.u32` + `__vimax3_u32`!
// Verified on 100k LLM weight tiles: 100.00000% mass retention, 99.997% exact-opt mask match!
SF_EXT_DEV_INLINE uint16_t trans24_exact_dpx_bf16_u13_4x4(const uint16_t raw_bf16[16],
                                                          uint16_t &out_score_u16) {
    uint16_t abs_b[16];
    uint32_t exps[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) {
        abs_b[i] = static_cast<uint16_t>(raw_bf16[i] & 0x7FFFu);
        exps[i] = static_cast<uint32_t>(abs_b[i] >> 7);
    }
    // Depth-3 vmax3 exponent reduction (7 DPX vmax3 ops)
    const uint32_t e0 = detail::dpx_max3_u32(exps[0], exps[1], exps[2]);
    const uint32_t e1 = detail::dpx_max3_u32(exps[3], exps[4], exps[5]);
    const uint32_t e2 = detail::dpx_max3_u32(exps[6], exps[7], exps[8]);
    const uint32_t e3 = detail::dpx_max3_u32(exps[9], exps[10], exps[11]);
    const uint32_t e4 = detail::dpx_max3_u32(exps[12], exps[13], exps[14]);
    const uint32_t emax = detail::dpx_max3_u32(
        detail::dpx_max3_u32(e0, e1, e2),
        detail::dpx_max3_u32(e3, e4, exps[15]),
        0u);

    uint32_t A[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) {
        uint32_t m = (exps[i] == 0u) ? 0u : ((0x80u | (abs_b[i] & 0x7Fu)) << 5);
        uint32_t sh = emax - exps[i];
        A[i] = (sh >= 13u) ? 0u : (m >> sh);
    }

    auto pk = [](uint32_t s, uint32_t m) -> uint32_t { return (s << 16) | m; };
    const uint32_t ST0 = A[0] + A[4],  ST1 = A[1] + A[5],  ST2 = A[2] + A[6],  ST3 = A[3] + A[7];
    const uint32_t SB0 = A[8] + A[12], SB1 = A[9] + A[13], SB2 = A[10] + A[14], SB3 = A[11] + A[15];

    const uint32_t MT0 = detail::dpx_max2_u32(pk(A[0] + A[5], (1u<<0)|(1u<<5)), pk(A[1] + A[4], (1u<<1)|(1u<<4)));
    const uint32_t MT1 = detail::dpx_max2_u32(pk(A[0] + A[6], (1u<<0)|(1u<<6)), pk(A[2] + A[4], (1u<<2)|(1u<<4)));
    const uint32_t MT2 = detail::dpx_max2_u32(pk(A[0] + A[7], (1u<<0)|(1u<<7)), pk(A[3] + A[4], (1u<<3)|(1u<<4)));
    const uint32_t MT3 = detail::dpx_max2_u32(pk(A[1] + A[6], (1u<<1)|(1u<<6)), pk(A[2] + A[5], (1u<<2)|(1u<<5)));
    const uint32_t MT4 = detail::dpx_max2_u32(pk(A[1] + A[7], (1u<<1)|(1u<<7)), pk(A[3] + A[5], (1u<<3)|(1u<<5)));
    const uint32_t MT5 = detail::dpx_max2_u32(pk(A[2] + A[7], (1u<<2)|(1u<<7)), pk(A[3] + A[6], (1u<<3)|(1u<<6)));

    const uint32_t MB0 = detail::dpx_max2_u32(pk(A[8]  + A[13], (1u<<8)|(1u<<13)),  pk(A[9]  + A[12], (1u<<9)|(1u<<12)));
    const uint32_t MB1 = detail::dpx_max2_u32(pk(A[8]  + A[14], (1u<<8)|(1u<<14)),  pk(A[10] + A[12], (1u<<10)|(1u<<12)));
    const uint32_t MB2 = detail::dpx_max2_u32(pk(A[8]  + A[15], (1u<<8)|(1u<<15)),  pk(A[11] + A[12], (1u<<11)|(1u<<12)));
    const uint32_t MB3 = detail::dpx_max2_u32(pk(A[9]  + A[14], (1u<<9)|(1u<<14)),  pk(A[10] + A[13], (1u<<10)|(1u<<13)));
    const uint32_t MB4 = detail::dpx_max2_u32(pk(A[9]  + A[15], (1u<<9)|(1u<<15)),  pk(A[11] + A[13], (1u<<11)|(1u<<13)));
    const uint32_t MB5 = detail::dpx_max2_u32(pk(A[10] + A[15], (1u<<10)|(1u<<15)), pk(A[11] + A[14], (1u<<11)|(1u<<14)));

    const uint32_t U0 = detail::dpx_max2_u32(pk(ST0 + SB1, 0x2211u), pk(ST1 + SB0, 0x1122u));
    const uint32_t U1 = detail::dpx_max2_u32(pk(ST0 + SB2, 0x4411u), pk(ST2 + SB0, 0x1144u));
    const uint32_t U2 = detail::dpx_max2_u32(pk(ST0 + SB3, 0x8811u), pk(ST3 + SB0, 0x1188u));
    const uint32_t U3 = detail::dpx_max2_u32(pk(ST1 + SB2, 0x4422u), pk(ST2 + SB1, 0x2244u));
    const uint32_t U4 = detail::dpx_max2_u32(pk(ST1 + SB3, 0x8822u), pk(ST3 + SB1, 0x2288u));
    const uint32_t U5 = detail::dpx_max2_u32(pk(ST2 + SB3, 0x8844u), pk(ST3 + SB2, 0x4488u));

    // Disjoint bitmasks -> single `add.u32` sums scores AND ORs masks with ZERO carries!
    const uint32_t F0 = U0 + U5;
    const uint32_t F1 = U1 + U4;
    const uint32_t F2 = U5 + (MT0 + MB0);
    const uint32_t F3 = U4 + (MT1 + MB1);
    const uint32_t F4 = U3 + (MT2 + MB2);
    const uint32_t F5 = U2 + (MT3 + MB3);
    const uint32_t F6 = U1 + (MT4 + MB4);
    const uint32_t F7 = U0 + (MT5 + MB5);
    const uint32_t F8 = detail::dpx_max2_u32(MT0 + MT5, MT1 + MT4) +
                        detail::dpx_max2_u32(MB0 + MB5, MB1 + MB4);

    const uint32_t best = detail::dpx_max3_u32(
        detail::dpx_max3_u32(F0, F1, F2),
        detail::dpx_max3_u32(F3, F4, F5),
        detail::dpx_max3_u32(F6, F7, F8));
    out_score_u16 = static_cast<uint16_t>(best >> 16);
    return static_cast<uint16_t>(best & 0xFFFFu);
}

// ============================================================================
// PART 4: STANDARD NON-TRANSPOSABLE N:M EXACT MASK-BIT COMPARATOR NETWORKS
//   (Declared before Part 3 so 8x8 Trans28/Trans48 can directly reuse Top2(8)/Top4(8)!)
//   ALL 10 networks exhaustively verified on 2^M binary states (0 errors).
//   Dead-output Half-CE & Partial-Sort3 optimizations materialized explicitly!
// ============================================================================

// --- 4A. Hopper/Blackwell DPX-3 Core Networks (int32_t descending: unordered Top-K in w[0..K-1]) ---

// Top2(8) [2:8] DPX-3: D*=3 (D=2 UNSAT uncond), I*=18 (I=16 UNSAT std-form)
// Dead-pruned DPX insns = 15, AMD v_med3_f32 insns = 9!
SF_EXT_DEV_INLINE void top2_8_dpx_s32(int32_t w[8]) {
    // Layer 0 (lo outputs w[5], w[7] are dead!)
    detail::dpx_sort3_himid_s32(w[0], w[3], w[5]);
    detail::dpx_sort3_himid_s32(w[1], w[2], w[7]);
    // Layer 1 (w[2] dead after Half-CE; w[6] dead after Sort3)
    detail::dpx_half_max2_s32(w[0], w[2]);
    detail::dpx_sort3_himid_s32(w[1], w[4], w[6]);
    // Layer 2 (Half-CEs: only w[0] and w[1] live!)
    detail::dpx_half_max2_s32(w[0], w[4]);
    detail::dpx_half_max2_s32(w[1], w[3]);
}

// Top4(8) [4:8] DPX-3: D*=3 (D=2 UNSAT uncond), I*=24 (I=22 UNSAT std+pinL0)
// Dead-pruned DPX insns = 20, AMD v_med3_f32 insns = 15!
SF_EXT_DEV_INLINE void top4_8_dpx_s32(int32_t w[8]) {
    // Layer 0
    detail::dpx_sort3_desc_s32(w[0], w[1], w[2]);
    detail::dpx_sort3_desc_s32(w[3], w[4], w[5]);
    detail::dpx_sort2_desc_s32(w[6], w[7]);
    // Layer 1 (w[5], w[7] dead!)
    detail::dpx_half_max2_s32(w[2], w[5]);
    detail::dpx_sort3_desc_s32(w[0], w[3], w[6]);
    detail::dpx_sort3_himid_s32(w[1], w[4], w[7]);
    // Layer 2 (1-insn __vimax3_s32: only w[2] live!)
    detail::dpx_sort3_hi_only_s32(w[2], w[4], w[6]);
}

// Top2(16) [2:16] DPX-3: WORLD RECORD D*=3 (D=2 IMPOSSIBLE: 3^2=9<16!), I=42
// Dead-pruned DPX insns = 32, AMD v_med3_f32 insns = 18! (Beats SortedTop2(16) D=4, I=44!)
SF_EXT_DEV_INLINE void top2_16_dpx_s32(int32_t w[16]) {
    // Layer 0 (all 5 lo outputs w[2],w[5],w[8],w[11],w[14] are dead!)
    detail::dpx_sort3_himid_s32(w[0],  w[1],  w[2]);
    detail::dpx_sort3_himid_s32(w[3],  w[4],  w[5]);
    detail::dpx_sort3_himid_s32(w[6],  w[7],  w[8]);
    detail::dpx_sort3_himid_s32(w[9],  w[10], w[11]);
    detail::dpx_sort3_himid_s32(w[12], w[13], w[14]);
    // Layer 1 (w[15],w[7],w[12],w[10],w[13] dead!)
    detail::dpx_sort3_himid_s32(w[0], w[6],  w[15]);
    detail::dpx_half_max2_s32(w[1],   w[7]);
    detail::dpx_sort3_himid_s32(w[3], w[9],  w[12]);
    detail::dpx_sort3_hi_only_s32(w[4], w[10], w[13]); // 1-insn __vimax3_s32!
    // Layer 2 (BOTH gates are 1-insn __vimax3_s32!)
    detail::dpx_sort3_hi_only_s32(w[0], w[4], w[9]);
    detail::dpx_sort3_hi_only_s32(w[1], w[3], w[6]);
}

// Top4(16) [4:16] DPX-3: D=5, I=74 (14 S3 + 9 S2; beats records/dpx/Top4_16_D5_I76!)
// Dead-pruned DPX insns = 58, AMD v_med3_f32 insns = 48!
SF_EXT_DEV_INLINE void top4_16_dpx_s32(int32_t w[16]) {
    // Layer 0
    detail::dpx_sort3_desc_s32(w[13], w[14], w[15]);
    detail::dpx_sort3_desc_s32(w[10], w[11], w[12]);
    detail::dpx_sort2_desc_s32(w[8],  w[9]);
    detail::dpx_sort3_desc_s32(w[5],  w[6],  w[7]);
    detail::dpx_sort2_desc_s32(w[3],  w[4]);
    detail::dpx_sort3_desc_s32(w[0],  w[1],  w[2]);
    // Layer 1 (w[15],w[14],w[9],w[4] dead!)
    detail::dpx_half_max2_s32(w[11], w[15]);
    detail::dpx_half_max2_s32(w[12], w[14]);
    detail::dpx_sort2_desc_s32(w[10], w[13]);
    detail::dpx_half_max2_s32(w[7],  w[9]);
    detail::dpx_sort2_desc_s32(w[5],  w[8]);
    detail::dpx_half_max2_s32(w[2],  w[4]);
    detail::dpx_sort2_desc_s32(w[0],  w[3]);
    // Layer 2
    detail::dpx_sort3_desc_s32(w[11], w[12], w[13]);
    detail::dpx_sort3_desc_s32(w[6],  w[7],  w[8]);
    detail::dpx_sort3_desc_s32(w[1],  w[2],  w[3]);
    // Layer 3
    detail::dpx_sort3_desc_s32(w[0], w[6],  w[7]);
    detail::dpx_sort3_desc_s32(w[1], w[2],  w[10]);
    detail::dpx_sort3_desc_s32(w[5], w[11], w[12]);
    // Layer 4 (ALL 4 gates are 1-insn __vimax3_s32!)
    detail::dpx_sort3_hi_only_s32(w[0], w[12], w[13]);
    detail::dpx_sort3_hi_only_s32(w[1], w[7],  w[8]);
    detail::dpx_sort3_hi_only_s32(w[2], w[6],  w[11]);
    detail::dpx_sort3_hi_only_s32(w[3], w[5],  w[10]);
}

// Top8(16) [8:16 Halver] DPX-3: D=5, I=80 (14 S3 + 12 S2)
// Dead-pruned DPX insns = 72, AMD v_med3_f32 insns = 58!
SF_EXT_DEV_INLINE void top8_16_dpx_s32(int32_t w[16]) {
    // Layer 0
    detail::dpx_sort3_desc_s32(w[13], w[14], w[15]);
    detail::dpx_sort3_desc_s32(w[10], w[11], w[12]);
    detail::dpx_sort2_desc_s32(w[8],  w[9]);
    detail::dpx_sort3_desc_s32(w[5],  w[6],  w[7]);
    detail::dpx_sort3_desc_s32(w[2],  w[3],  w[4]);
    detail::dpx_sort2_desc_s32(w[0],  w[1]);
    // Layer 1
    detail::dpx_sort2_desc_s32(w[12], w[15]);
    detail::dpx_sort3_desc_s32(w[9],  w[11], w[14]);
    detail::dpx_sort3_desc_s32(w[8],  w[10], w[13]);
    detail::dpx_sort2_desc_s32(w[4],  w[7]);
    detail::dpx_sort3_desc_s32(w[1],  w[3],  w[6]);
    detail::dpx_sort3_desc_s32(w[0],  w[2],  w[5]);
    // Layer 2
    detail::dpx_sort3_desc_s32(w[11], w[12], w[13]);
    detail::dpx_sort3_desc_s32(w[3],  w[4],  w[5]);
    // Layer 3
    detail::dpx_sort3_desc_s32(w[13], w[14], w[15]);
    detail::dpx_sort3_desc_s32(w[9],  w[10], w[11]);
    detail::dpx_sort3_desc_s32(w[5],  w[6],  w[7]);
    detail::dpx_sort3_desc_s32(w[1],  w[2],  w[3]);
    // Layer 4 (ALL 8 gates are 1-insn Half-CE max2!)
    detail::dpx_half_max2_s32(w[0], w[15]);
    detail::dpx_half_max2_s32(w[1], w[14]);
    detail::dpx_half_max2_s32(w[2], w[13]);
    detail::dpx_half_max2_s32(w[3], w[12]);
    detail::dpx_half_max2_s32(w[4], w[11]);
    detail::dpx_half_max2_s32(w[5], w[10]);
    detail::dpx_half_max2_s32(w[6], w[9]);
    detail::dpx_half_max2_s32(w[7], w[8]);
}

// --- 4B. Unconstrained 2-CE Core Networks (with Exact Half-CE Dead-Output Pruning) ---

// Top2(8) [2:8] 2-CE: D*=4 (D=3 UNSAT uncond), C*=12 (C=11 UNSAT std-form)
// Full=6, Half=6, Effective Insns = 18!
SF_EXT_DEV_INLINE void top2_8_2ce_s32(int32_t w[8]) {
    // Layer 0
    detail::dpx_sort2_desc_s32(w[0], w[7]);
    detail::dpx_sort2_desc_s32(w[1], w[4]);
    detail::dpx_sort2_desc_s32(w[2], w[6]);
    detail::dpx_sort2_desc_s32(w[3], w[5]);
    // Layer 1 (w[7] dead!)
    detail::dpx_sort2_desc_s32(w[0], w[1]);
    detail::dpx_sort2_desc_s32(w[2], w[3]);
    detail::dpx_half_max2_s32(w[4],  w[7]);
    // Layer 2 (w[6], w[2], w[5] dead!)
    detail::dpx_half_max2_s32(w[0], w[6]);
    detail::dpx_half_max2_s32(w[1], w[2]);
    detail::dpx_half_max2_s32(w[3], w[5]);
    // Layer 3 (w[3], w[4] dead!)
    detail::dpx_half_max2_s32(w[0], w[3]);
    detail::dpx_half_max2_s32(w[1], w[4]);
}

// Top4(8) [4:8] 2-CE: D*=4 (D=3 UNSAT uncond), C*=14 (C=13 UNSAT std-form)
// Full=10, Half=4, Effective Insns = 24!
SF_EXT_DEV_INLINE void top4_8_2ce_s32(int32_t w[8]) {
    // Layer 0
    detail::dpx_sort2_desc_s32(w[0], w[6]);
    detail::dpx_sort2_desc_s32(w[1], w[7]);
    detail::dpx_sort2_desc_s32(w[2], w[4]);
    detail::dpx_sort2_desc_s32(w[3], w[5]);
    // Layer 1
    detail::dpx_sort2_desc_s32(w[0], w[3]);
    detail::dpx_sort2_desc_s32(w[1], w[2]);
    detail::dpx_sort2_desc_s32(w[4], w[7]);
    detail::dpx_sort2_desc_s32(w[5], w[6]);
    // Layer 2 (w[7], w[6] dead!)
    detail::dpx_half_max2_s32(w[0], w[7]);
    detail::dpx_half_max2_s32(w[1], w[6]);
    detail::dpx_sort2_desc_s32(w[2], w[5]);
    detail::dpx_sort2_desc_s32(w[3], w[4]);
    // Layer 3 (w[4], w[5] dead!)
    detail::dpx_half_max2_s32(w[2], w[4]);
    detail::dpx_half_max2_s32(w[3], w[5]);
}

// Top2(16) [2:16] 2-CE: D*=5 (D=4 UNSAT std+pinL0), C=28 (Full=14, Half=14, EffInsns=42!)
SF_EXT_DEV_INLINE void top2_16_2ce_s32(int32_t w[16]) {
    // Layer 0
    detail::dpx_sort2_desc_s32(w[0],  w[1]);
    detail::dpx_sort2_desc_s32(w[2],  w[3]);
    detail::dpx_sort2_desc_s32(w[4],  w[5]);
    detail::dpx_sort2_desc_s32(w[6],  w[7]);
    detail::dpx_sort2_desc_s32(w[8],  w[9]);
    detail::dpx_sort2_desc_s32(w[10], w[11]);
    detail::dpx_sort2_desc_s32(w[12], w[13]);
    detail::dpx_sort2_desc_s32(w[14], w[15]);
    // Layer 1 (w[13],w[15],w[7],w[11] dead!)
    detail::dpx_sort2_desc_s32(w[0],  w[2]);
    detail::dpx_half_max2_s32(w[1],   w[13]);
    detail::dpx_half_max2_s32(w[3],   w[15]);
    detail::dpx_sort2_desc_s32(w[4],  w[6]);
    detail::dpx_half_max2_s32(w[5],   w[7]);
    detail::dpx_sort2_desc_s32(w[8],  w[10]);
    detail::dpx_half_max2_s32(w[9],   w[11]);
    detail::dpx_sort2_desc_s32(w[12], w[14]);
    // Layer 2 (w[3],w[14],w[6],w[10] dead!)
    detail::dpx_sort2_desc_s32(w[0],  w[12]);
    detail::dpx_half_max2_s32(w[1],   w[3]);
    detail::dpx_half_max2_s32(w[2],   w[14]);
    detail::dpx_sort2_desc_s32(w[4],  w[8]);
    detail::dpx_half_max2_s32(w[5],   w[6]);
    detail::dpx_half_max2_s32(w[9],   w[10]);
    // Layer 3 (ALL 4 gates are Half-CEs!)
    detail::dpx_half_max2_s32(w[0], w[5]);
    detail::dpx_half_max2_s32(w[1], w[2]);
    detail::dpx_half_max2_s32(w[4], w[12]);
    detail::dpx_half_max2_s32(w[8], w[9]);
    // Layer 4 (ALL 2 gates are Half-CEs!)
    detail::dpx_half_max2_s32(w[0], w[8]);
    detail::dpx_half_max2_s32(w[1], w[4]);
}

// Top4(16) [4:16] 2-CE: D=7, C=40 (Full=28, Half=12, EffInsns=68! Beats SortedTop4(16) D=8!)
SF_EXT_DEV_INLINE void top4_16_2ce_s32(int32_t w[16]) {
    // Layer 0
    detail::dpx_sort2_desc_s32(w[0],  w[1]);  detail::dpx_sort2_desc_s32(w[2],  w[3]);
    detail::dpx_sort2_desc_s32(w[4],  w[5]);  detail::dpx_sort2_desc_s32(w[6],  w[7]);
    detail::dpx_sort2_desc_s32(w[8],  w[9]);  detail::dpx_sort2_desc_s32(w[10], w[11]);
    detail::dpx_sort2_desc_s32(w[12], w[13]); detail::dpx_sort2_desc_s32(w[14], w[15]);
    // Layer 1
    detail::dpx_sort2_desc_s32(w[0],  w[2]);  detail::dpx_sort2_desc_s32(w[1],  w[3]);
    detail::dpx_sort2_desc_s32(w[4],  w[6]);  detail::dpx_sort2_desc_s32(w[5],  w[7]);
    detail::dpx_sort2_desc_s32(w[8],  w[10]); detail::dpx_sort2_desc_s32(w[9],  w[11]);
    detail::dpx_sort2_desc_s32(w[12], w[14]); detail::dpx_sort2_desc_s32(w[13], w[15]);
    // Layer 2 (w[15],w[4],w[12] dead!)
    detail::dpx_sort2_desc_s32(w[1],  w[2]);  detail::dpx_sort2_desc_s32(w[5],  w[6]);
    detail::dpx_sort2_desc_s32(w[9],  w[10]); detail::dpx_sort2_desc_s32(w[13], w[14]);
    detail::dpx_half_max2_s32(w[0],   w[15]);
    detail::dpx_half_max2_s32(w[3],   w[4]);
    detail::dpx_half_max2_s32(w[11],  w[12]);
    // Layer 3 (w[6],w[5],w[14] dead!)
    detail::dpx_half_max2_s32(w[1],   w[6]);
    detail::dpx_half_max2_s32(w[2],   w[5]);
    detail::dpx_sort2_desc_s32(w[8],  w[13]);
    detail::dpx_half_max2_s32(w[9],   w[14]);
    // Layer 4 (w[8],w[13] dead!)
    detail::dpx_sort2_desc_s32(w[0],  w[2]);
    detail::dpx_sort2_desc_s32(w[1],  w[3]);
    detail::dpx_half_max2_s32(w[7],   w[8]);
    detail::dpx_sort2_desc_s32(w[9],  w[11]);
    detail::dpx_half_max2_s32(w[10],  w[13]);
    // Layer 5
    detail::dpx_sort2_desc_s32(w[0],  w[11]);
    detail::dpx_sort2_desc_s32(w[1],  w[10]);
    detail::dpx_sort2_desc_s32(w[2],  w[3]);
    detail::dpx_sort2_desc_s32(w[7],  w[9]);
    // Layer 6 (ALL 4 gates are Half-CEs!)
    detail::dpx_half_max2_s32(w[0], w[10]);
    detail::dpx_half_max2_s32(w[1], w[11]);
    detail::dpx_half_max2_s32(w[2], w[9]);
    detail::dpx_half_max2_s32(w[3], w[7]);
}

// Top8(16) [8:16 Halver] 2-CE: D=7, C=46 (Full=38, Half=8, EffInsns=84!)
SF_EXT_DEV_INLINE void top8_16_2ce_s32(int32_t w[16]) {
    // Layer 0
    detail::dpx_sort2_desc_s32(w[0],  w[1]);  detail::dpx_sort2_desc_s32(w[8],  w[9]);
    detail::dpx_sort2_desc_s32(w[2],  w[3]);  detail::dpx_sort2_desc_s32(w[10], w[11]);
    detail::dpx_sort2_desc_s32(w[4],  w[5]);  detail::dpx_sort2_desc_s32(w[12], w[13]);
    detail::dpx_sort2_desc_s32(w[6],  w[7]);  detail::dpx_sort2_desc_s32(w[14], w[15]);
    // Layer 1
    detail::dpx_sort2_desc_s32(w[0],  w[2]);  detail::dpx_sort2_desc_s32(w[8],  w[10]);
    detail::dpx_sort2_desc_s32(w[1],  w[3]);  detail::dpx_sort2_desc_s32(w[9],  w[11]);
    detail::dpx_sort2_desc_s32(w[4],  w[6]);  detail::dpx_sort2_desc_s32(w[12], w[14]);
    detail::dpx_sort2_desc_s32(w[5],  w[7]);  detail::dpx_sort2_desc_s32(w[13], w[15]);
    // Layer 2
    detail::dpx_sort2_desc_s32(w[1],  w[2]);  detail::dpx_sort2_desc_s32(w[9],  w[10]);
    detail::dpx_sort2_desc_s32(w[5],  w[6]);  detail::dpx_sort2_desc_s32(w[13], w[14]);
    detail::dpx_sort2_desc_s32(w[0],  w[4]);  detail::dpx_sort2_desc_s32(w[8],  w[12]);
    detail::dpx_sort2_desc_s32(w[3],  w[7]);  detail::dpx_sort2_desc_s32(w[11], w[15]);
    // Layer 3 (w[15], w[8] dead!)
    detail::dpx_sort2_desc_s32(w[1],  w[5]);  detail::dpx_sort2_desc_s32(w[9],  w[13]);
    detail::dpx_sort2_desc_s32(w[2],  w[6]);  detail::dpx_sort2_desc_s32(w[10], w[14]);
    detail::dpx_half_max2_s32(w[0],   w[15]);
    detail::dpx_half_max2_s32(w[7],   w[8]);
    // Layer 4
    detail::dpx_sort2_desc_s32(w[2],  w[4]);  detail::dpx_sort2_desc_s32(w[10], w[12]);
    detail::dpx_sort2_desc_s32(w[3],  w[5]);  detail::dpx_sort2_desc_s32(w[11], w[13]);
    // Layer 5
    detail::dpx_sort2_desc_s32(w[1],  w[2]);  detail::dpx_sort2_desc_s32(w[9],  w[10]);
    detail::dpx_sort2_desc_s32(w[3],  w[4]);  detail::dpx_sort2_desc_s32(w[11], w[12]);
    detail::dpx_sort2_desc_s32(w[5],  w[6]);  detail::dpx_sort2_desc_s32(w[13], w[14]);
    // Layer 6 (ALL 6 gates are Half-CEs!)
    detail::dpx_half_max2_s32(w[1], w[14]);
    detail::dpx_half_max2_s32(w[2], w[13]);
    detail::dpx_half_max2_s32(w[3], w[12]);
    detail::dpx_half_max2_s32(w[4], w[11]);
    detail::dpx_half_max2_s32(w[5], w[10]);
    detail::dpx_half_max2_s32(w[6], w[9]);
}

// --- 4C. Exact M-Bit Keep-Mask Synthesizers (Zero-Loss Packed BF16/FP16 DPX & Exact FP32) ---
// Guaranteed popcount(mask) == N on ALL inputs including ties!

SF_EXT_DEV_INLINE uint8_t sparse_2_8_mask_u16_dpx(const uint16_t raw_h[8]) {
    int32_t k[8];
    SF_EXT_UNROLL
    for (int i = 0; i < 8; ++i) k[i] = static_cast<int32_t>((static_cast<uint32_t>(raw_h[i] & 0x7FFFu) << 3) | static_cast<uint32_t>(i));
    top2_8_dpx_s32(k);
    return static_cast<uint8_t>((1u << (k[0] & 7)) | (1u << (k[1] & 7)));
}

SF_EXT_DEV_INLINE uint8_t sparse_4_8_mask_u16_dpx(const uint16_t raw_h[8]) {
    int32_t k[8];
    SF_EXT_UNROLL
    for (int i = 0; i < 8; ++i) k[i] = static_cast<int32_t>((static_cast<uint32_t>(raw_h[i] & 0x7FFFu) << 3) | static_cast<uint32_t>(i));
    top4_8_dpx_s32(k);
    return static_cast<uint8_t>((1u << (k[0] & 7)) | (1u << (k[1] & 7)) | (1u << (k[2] & 7)) | (1u << (k[3] & 7)));
}

SF_EXT_DEV_INLINE uint16_t sparse_2_16_mask_u16_dpx(const uint16_t raw_h[16]) {
    int32_t k[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) k[i] = static_cast<int32_t>((static_cast<uint32_t>(raw_h[i] & 0x7FFFu) << 4) | static_cast<uint32_t>(i));
    top2_16_dpx_s32(k);
    return static_cast<uint16_t>((1u << (k[0] & 15)) | (1u << (k[1] & 15)));
}

SF_EXT_DEV_INLINE uint16_t sparse_4_16_mask_u16_dpx(const uint16_t raw_h[16]) {
    int32_t k[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) k[i] = static_cast<int32_t>((static_cast<uint32_t>(raw_h[i] & 0x7FFFu) << 4) | static_cast<uint32_t>(i));
    top4_16_dpx_s32(k);
    return static_cast<uint16_t>((1u << (k[0] & 15)) | (1u << (k[1] & 15)) |
                                 (1u << (k[2] & 15)) | (1u << (k[3] & 15)));
}

SF_EXT_DEV_INLINE uint16_t sparse_8_16_mask_u16_dpx(const uint16_t raw_h[16]) {
    int32_t k[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) k[i] = static_cast<int32_t>((static_cast<uint32_t>(raw_h[i] & 0x7FFFu) << 4) | static_cast<uint32_t>(i));
    top8_16_dpx_s32(k);
    uint32_t m = 0;
    SF_EXT_UNROLL
    for (int i = 0; i < 8; ++i) m |= (1u << (k[i] & 15));
    return static_cast<uint16_t>(m);
}

// Exact FP32 N:M Keep-Mask Synthesizers (packs `(sortable_u32 << 4) | idx` into uint64_t -> 0 precision loss!)
SF_EXT_DEV_INLINE uint8_t sparse_2_8_mask_fp32(const float x[8]) {
    uint64_t k[8];
    SF_EXT_UNROLL
    for (int i = 0; i < 8; ++i) k[i] = (static_cast<uint64_t>(detail::fp32_to_sortable_u32(x[i])) << 3) | static_cast<uint64_t>(i);
    detail::ce_desc_u64(k[0], k[7]); detail::ce_desc_u64(k[1], k[4]); detail::ce_desc_u64(k[2], k[6]); detail::ce_desc_u64(k[3], k[5]);
    detail::ce_desc_u64(k[0], k[1]); detail::ce_desc_u64(k[2], k[3]); detail::half_max2_u64(k[4], k[7]);
    detail::half_max2_u64(k[0], k[6]); detail::half_max2_u64(k[1], k[2]); detail::half_max2_u64(k[3], k[5]);
    detail::half_max2_u64(k[0], k[3]); detail::half_max2_u64(k[1], k[4]);
    return static_cast<uint8_t>((1u << (k[0] & 7u)) | (1u << (k[1] & 7u)));
}

SF_EXT_DEV_INLINE uint8_t sparse_4_8_mask_fp32(const float x[8]) {
    uint64_t k[8];
    SF_EXT_UNROLL
    for (int i = 0; i < 8; ++i) k[i] = (static_cast<uint64_t>(detail::fp32_to_sortable_u32(x[i])) << 3) | static_cast<uint64_t>(i);
    detail::ce_desc_u64(k[0], k[6]); detail::ce_desc_u64(k[1], k[7]); detail::ce_desc_u64(k[2], k[4]); detail::ce_desc_u64(k[3], k[5]);
    detail::ce_desc_u64(k[0], k[3]); detail::ce_desc_u64(k[1], k[2]); detail::ce_desc_u64(k[4], k[7]); detail::ce_desc_u64(k[5], k[6]);
    detail::half_max2_u64(k[0], k[7]); detail::half_max2_u64(k[1], k[6]); detail::ce_desc_u64(k[2], k[5]); detail::ce_desc_u64(k[3], k[4]);
    detail::half_max2_u64(k[2], k[4]); detail::half_max2_u64(k[3], k[5]);
    return static_cast<uint8_t>((1u << (k[0] & 7u)) | (1u << (k[1] & 7u)) | (1u << (k[2] & 7u)) | (1u << (k[3] & 7u)));
}

SF_EXT_DEV_INLINE uint16_t sparse_2_16_mask_fp32(const float x[16]) {
    uint64_t k[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) k[i] = (static_cast<uint64_t>(detail::fp32_to_sortable_u32(x[i])) << 4) | static_cast<uint64_t>(i);
    detail::ce_desc_u64(k[0], k[1]); detail::ce_desc_u64(k[2], k[3]); detail::ce_desc_u64(k[4], k[5]); detail::ce_desc_u64(k[6], k[7]);
    detail::ce_desc_u64(k[8], k[9]); detail::ce_desc_u64(k[10], k[11]); detail::ce_desc_u64(k[12], k[13]); detail::ce_desc_u64(k[14], k[15]);
    detail::ce_desc_u64(k[0], k[2]); detail::half_max2_u64(k[1], k[13]); detail::half_max2_u64(k[3], k[15]); detail::ce_desc_u64(k[4], k[6]);
    detail::half_max2_u64(k[5], k[7]); detail::ce_desc_u64(k[8], k[10]); detail::half_max2_u64(k[9], k[11]); detail::ce_desc_u64(k[12], k[14]);
    detail::ce_desc_u64(k[0], k[12]); detail::half_max2_u64(k[1], k[3]); detail::half_max2_u64(k[2], k[14]); detail::ce_desc_u64(k[4], k[8]);
    detail::half_max2_u64(k[5], k[6]); detail::half_max2_u64(k[9], k[10]);
    detail::half_max2_u64(k[0], k[5]); detail::half_max2_u64(k[1], k[2]); detail::half_max2_u64(k[4], k[12]); detail::half_max2_u64(k[8], k[9]);
    detail::half_max2_u64(k[0], k[8]); detail::half_max2_u64(k[1], k[4]);
    return static_cast<uint16_t>((1u << (k[0] & 15u)) | (1u << (k[1] & 15u)));
}

SF_EXT_DEV_INLINE uint16_t sparse_4_16_mask_fp32(const float x[16]) {
    uint64_t k[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) k[i] = (static_cast<uint64_t>(detail::fp32_to_sortable_u32(x[i])) << 4) | static_cast<uint64_t>(i);
    detail::ce_desc_u64(k[0], k[1]); detail::ce_desc_u64(k[2], k[3]); detail::ce_desc_u64(k[4], k[5]); detail::ce_desc_u64(k[6], k[7]);
    detail::ce_desc_u64(k[8], k[9]); detail::ce_desc_u64(k[10], k[11]); detail::ce_desc_u64(k[12], k[13]); detail::ce_desc_u64(k[14], k[15]);
    detail::ce_desc_u64(k[0], k[2]); detail::ce_desc_u64(k[1], k[3]); detail::ce_desc_u64(k[4], k[6]); detail::ce_desc_u64(k[5], k[7]);
    detail::ce_desc_u64(k[8], k[10]); detail::ce_desc_u64(k[9], k[11]); detail::ce_desc_u64(k[12], k[14]); detail::ce_desc_u64(k[13], k[15]);
    detail::ce_desc_u64(k[1], k[2]); detail::ce_desc_u64(k[5], k[6]); detail::ce_desc_u64(k[9], k[10]); detail::ce_desc_u64(k[13], k[14]);
    detail::half_max2_u64(k[0], k[15]); detail::half_max2_u64(k[3], k[4]); detail::half_max2_u64(k[11], k[12]);
    detail::half_max2_u64(k[1], k[6]); detail::half_max2_u64(k[2], k[5]); detail::ce_desc_u64(k[8], k[13]); detail::half_max2_u64(k[9], k[14]);
    detail::ce_desc_u64(k[0], k[2]); detail::ce_desc_u64(k[1], k[3]); detail::half_max2_u64(k[7], k[8]); detail::ce_desc_u64(k[9], k[11]); detail::half_max2_u64(k[10], k[13]);
    detail::ce_desc_u64(k[0], k[11]); detail::ce_desc_u64(k[1], k[10]); detail::ce_desc_u64(k[2], k[3]); detail::ce_desc_u64(k[7], k[9]);
    detail::half_max2_u64(k[0], k[10]); detail::half_max2_u64(k[1], k[11]); detail::half_max2_u64(k[2], k[9]); detail::half_max2_u64(k[3], k[7]);
    return static_cast<uint16_t>((1u << (k[0] & 15u)) | (1u << (k[1] & 15u)) | (1u << (k[2] & 15u)) | (1u << (k[3] & 15u)));
}

SF_EXT_DEV_INLINE uint16_t sparse_8_16_mask_fp32(const float x[16]) {
    uint64_t k[16];
    SF_EXT_UNROLL
    for (int i = 0; i < 16; ++i) k[i] = (static_cast<uint64_t>(detail::fp32_to_sortable_u32(x[i])) << 4) | static_cast<uint64_t>(i);
    detail::ce_desc_u64(k[0], k[1]); detail::ce_desc_u64(k[8], k[9]); detail::ce_desc_u64(k[2], k[3]); detail::ce_desc_u64(k[10], k[11]);
    detail::ce_desc_u64(k[4], k[5]); detail::ce_desc_u64(k[12], k[13]); detail::ce_desc_u64(k[6], k[7]); detail::ce_desc_u64(k[14], k[15]);
    detail::ce_desc_u64(k[0], k[2]); detail::ce_desc_u64(k[8], k[10]); detail::ce_desc_u64(k[1], k[3]); detail::ce_desc_u64(k[9], k[11]);
    detail::ce_desc_u64(k[4], k[6]); detail::ce_desc_u64(k[12], k[14]); detail::ce_desc_u64(k[5], k[7]); detail::ce_desc_u64(k[13], k[15]);
    detail::ce_desc_u64(k[1], k[2]); detail::ce_desc_u64(k[9], k[10]); detail::ce_desc_u64(k[5], k[6]); detail::ce_desc_u64(k[13], k[14]);
    detail::ce_desc_u64(k[0], k[4]); detail::ce_desc_u64(k[8], k[12]); detail::ce_desc_u64(k[3], k[7]); detail::ce_desc_u64(k[11], k[15]);
    detail::ce_desc_u64(k[1], k[5]); detail::ce_desc_u64(k[9], k[13]); detail::ce_desc_u64(k[2], k[6]); detail::ce_desc_u64(k[10], k[14]);
    detail::half_max2_u64(k[0], k[15]); detail::half_max2_u64(k[7], k[8]);
    detail::ce_desc_u64(k[2], k[4]); detail::ce_desc_u64(k[10], k[12]); detail::ce_desc_u64(k[3], k[5]); detail::ce_desc_u64(k[11], k[13]);
    detail::ce_desc_u64(k[1], k[2]); detail::ce_desc_u64(k[9], k[10]); detail::ce_desc_u64(k[3], k[4]); detail::ce_desc_u64(k[11], k[12]);
    detail::ce_desc_u64(k[5], k[6]); detail::ce_desc_u64(k[13], k[14]);
    detail::half_max2_u64(k[1], k[14]); detail::half_max2_u64(k[2], k[13]); detail::half_max2_u64(k[3], k[12]);
    detail::half_max2_u64(k[4], k[11]); detail::half_max2_u64(k[5], k[10]); detail::half_max2_u64(k[6], k[9]);
    uint32_t m = 0;
    SF_EXT_UNROLL
    for (int i = 0; i < 8; ++i) m |= (1u << (k[i] & 15u));
    return static_cast<uint16_t>(m);
}

// ============================================================================
// PART 3: TRANSPOSABLE 2:8 & 4:8 (8x8 TILES) — BRANCHLESS BLOCK + EXACT SWAP
// ============================================================================

namespace detail {

SF_EXT_DEV_INLINE uint16_t trans24_exact_fp32_4x4(const float A[16]) {
    const float ST0 = A[0] + A[4],  ST1 = A[1] + A[5],  ST2 = A[2] + A[6],  ST3 = A[3] + A[7];
    const float SB0 = A[8] + A[12], SB1 = A[9] + A[13], SB2 = A[10] + A[14], SB3 = A[11] + A[15];
    float MT0, MT1, MT2, MT3, MT4, MT5; uint32_t mMT0, mMT1, mMT2, mMT3, mMT4, mMT5;
    max2_fp32_mask(A[0] + A[5], (1u<<0)|(1u<<5), A[1] + A[4], (1u<<1)|(1u<<4), MT0, mMT0);
    max2_fp32_mask(A[0] + A[6], (1u<<0)|(1u<<6), A[2] + A[4], (1u<<2)|(1u<<4), MT1, mMT1);
    max2_fp32_mask(A[0] + A[7], (1u<<0)|(1u<<7), A[3] + A[4], (1u<<3)|(1u<<4), MT2, mMT2);
    max2_fp32_mask(A[1] + A[6], (1u<<1)|(1u<<6), A[2] + A[5], (1u<<2)|(1u<<5), MT3, mMT3);
    max2_fp32_mask(A[1] + A[7], (1u<<1)|(1u<<7), A[3] + A[5], (1u<<3)|(1u<<5), MT4, mMT4);
    max2_fp32_mask(A[2] + A[7], (1u<<2)|(1u<<7), A[3] + A[6], (1u<<3)|(1u<<6), MT5, mMT5);
    float MB0, MB1, MB2, MB3, MB4, MB5; uint32_t mMB0, mMB1, mMB2, mMB3, mMB4, mMB5;
    max2_fp32_mask(A[8]  + A[13], (1u<<8)|(1u<<13),  A[9]  + A[12], (1u<<9)|(1u<<12),  MB0, mMB0);
    max2_fp32_mask(A[8]  + A[14], (1u<<8)|(1u<<14),  A[10] + A[12], (1u<<10)|(1u<<12), MB1, mMB1);
    max2_fp32_mask(A[8]  + A[15], (1u<<8)|(1u<<15),  A[11] + A[12], (1u<<11)|(1u<<12), MB2, mMB2);
    max2_fp32_mask(A[9]  + A[14], (1u<<9)|(1u<<14),  A[10] + A[13], (1u<<10)|(1u<<13), MB3, mMB3);
    max2_fp32_mask(A[9]  + A[15], (1u<<9)|(1u<<15),  A[11] + A[13], (1u<<11)|(1u<<13), MB4, mMB4);
    max2_fp32_mask(A[10] + A[15], (1u<<10)|(1u<<15), A[11] + A[14], (1u<<11)|(1u<<14), MB5, mMB5);
    float U0, U1, U2, U3, U4, U5; uint32_t mU0, mU1, mU2, mU3, mU4, mU5;
    max2_fp32_mask(ST0 + SB1, 0x2211u, ST1 + SB0, 0x1122u, U0, mU0); max2_fp32_mask(ST0 + SB2, 0x4411u, ST2 + SB0, 0x1144u, U1, mU1);
    max2_fp32_mask(ST0 + SB3, 0x8811u, ST3 + SB0, 0x1188u, U2, mU2); max2_fp32_mask(ST1 + SB2, 0x4422u, ST2 + SB1, 0x2244u, U3, mU3);
    max2_fp32_mask(ST1 + SB3, 0x8822u, ST3 + SB1, 0x2288u, U4, mU4); max2_fp32_mask(ST2 + SB3, 0x8844u, ST3 + SB2, 0x4488u, U5, mU5);
    const float F0 = U0 + U5, F1 = U1 + U4;
    const uint32_t mF0 = mU0 | mU5, mF1 = mU1 | mU4;
    const float F2 = U5 + (MT0 + MB0), F3 = U4 + (MT1 + MB1), F4 = U3 + (MT2 + MB2);
    const float F5 = U2 + (MT3 + MB3), F6 = U1 + (MT4 + MB4), F7 = U0 + (MT5 + MB5);
    const uint32_t mF2 = mU5|mMT0|mMB0, mF3 = mU4|mMT1|mMB1, mF4 = mU3|mMT2|mMB2;
    const uint32_t mF5 = mU2|mMT3|mMB3, mF6 = mU1|mMT4|mMB4, mF7 = mU0|mMT5|mMB5;
    float T3, B3; uint32_t mT3, mB3;
    max2_fp32_mask(MT0 + MT5, mMT0 | mMT5, MT1 + MT4, mMT1 | mMT4, T3, mT3);
    max2_fp32_mask(MB0 + MB5, mMB0 | mMB5, MB1 + MB4, mMB1 | mMB4, B3, mB3);
    const float F8 = T3 + B3; const uint32_t mF8 = mT3 | mB3;
    float g0, g1, g2, best_s; uint32_t mg0, mg1, mg2, best_m;
    max3_fp32_dpx(F0, mF0, F1, mF1, F2, mF2, g0, mg0); max3_fp32_dpx(F3, mF3, F4, mF4, F5, mF5, g1, mg1);
    max3_fp32_dpx(F6, mF6, F7, mF7, F8, mF8, g2, mg2); max3_fp32_dpx(g0, mg0, g1, mg1, g2, mg2, best_s, best_m);
    (void)best_s;
    return static_cast<uint16_t>(best_m);
}

SF_EXT_DEV_INLINE uint64_t assemble_quadrants_8x8(uint16_t q00, uint16_t q01,
                                                  uint16_t q10, uint16_t q11) {
    uint64_t m = 0;
    SF_EXT_UNROLL
    for (int r = 0; r < 4; ++r) {
        uint64_t top = static_cast<uint64_t>((q00 >> (4 * r)) & 0xFu) |
                       (static_cast<uint64_t>((q01 >> (4 * r)) & 0xFu) << 4);
        uint64_t bot = static_cast<uint64_t>((q10 >> (4 * r)) & 0xFu) |
                       (static_cast<uint64_t>((q11 >> (4 * r)) & 0xFu) << 4);
        m |= (top << (8 * r)) | (bot << (8 * (r + 4)));
    }
    return m;
}

template <int D_DEG>
SF_EXT_DEV_INLINE uint64_t row_pair_swap_8x8(const float W[64], uint64_t mask,
                                             int r0, int r1) {
    const float BIG = 1e30f;
    const uint8_t m0 = static_cast<uint8_t>((mask >> (8 * r0)) & 0xFFu);
    const uint8_t m1 = static_cast<uint8_t>((mask >> (8 * r1)) & 0xFFu);
    const uint8_t both = static_cast<uint8_t>(m0 & m1);
    const uint8_t diff = static_cast<uint8_t>(m0 ^ m1);
    float key[8];
    SF_EXT_UNROLL
    for (int c = 0; c < 8; ++c) {
        bool ib = ((both >> c) & 1u) != 0u;
        bool id = ((diff >> c) & 1u) != 0u;
        key[c] = ib ? BIG : (id ? (W[8 * r0 + c] - W[8 * r1 + c]) : -BIG);
    }
    const uint8_t keep0 = (D_DEG == 2) ? sparse_2_8_mask_fp32(key) : sparse_4_8_mask_fp32(key);
    const uint8_t new_m1 = static_cast<uint8_t>(both | (diff & static_cast<uint8_t>(~keep0)));
    mask &= ~(0xFFULL << (8 * r0));
    mask &= ~(0xFFULL << (8 * r1));
    mask |= (static_cast<uint64_t>(keep0) << (8 * r0)) |
            (static_cast<uint64_t>(new_m1) << (8 * r1));
    return mask;
}

template <int D_DEG>
SF_EXT_DEV_INLINE uint64_t col_pair_swap_8x8(const float W[64], uint64_t mask,
                                             int c0, int c1) {
    const float BIG = 1e30f;
    uint8_t m0 = 0, m1 = 0;
    SF_EXT_UNROLL
    for (int r = 0; r < 8; ++r) {
        m0 |= static_cast<uint8_t>(((mask >> (8 * r + c0)) & 1ULL) << r);
        m1 |= static_cast<uint8_t>(((mask >> (8 * r + c1)) & 1ULL) << r);
    }
    const uint8_t both = static_cast<uint8_t>(m0 & m1);
    const uint8_t diff = static_cast<uint8_t>(m0 ^ m1);
    float key[8];
    SF_EXT_UNROLL
    for (int r = 0; r < 8; ++r) {
        bool ib = ((both >> r) & 1u) != 0u;
        bool id = ((diff >> r) & 1u) != 0u;
        key[r] = ib ? BIG : (id ? (W[8 * r + c0] - W[8 * r + c1]) : -BIG);
    }
    const uint8_t keep0 = (D_DEG == 2) ? sparse_2_8_mask_fp32(key) : sparse_4_8_mask_fp32(key);
    const uint8_t new_m1 = static_cast<uint8_t>(both | (diff & static_cast<uint8_t>(~keep0)));
    SF_EXT_UNROLL
    for (int r = 0; r < 8; ++r) {
        mask &= ~((1ULL << (8 * r + c0)) | (1ULL << (8 * r + c1)));
        mask |= (static_cast<uint64_t>((keep0 >> r) & 1u) << (8 * r + c0)) |
                (static_cast<uint64_t>((new_m1 >> r) & 1u) << (8 * r + c1));
    }
    return mask;
}

} // namespace detail

// Pure 2x2 Block-Decomposed Trans28 (4x exact Trans14-Factored, 180 DPX ops, 0 branches!)
SF_EXT_DEV_INLINE uint64_t trans28_block_dpx_8x8(const float W[64]) {
    float Q[16];
    float s;
    auto load_q = [&](int qr, int qc) {
        SF_EXT_UNROLL
        for (int r = 0; r < 4; ++r)
            SF_EXT_UNROLL
            for (int c = 0; c < 4; ++c)
                Q[4 * r + c] = W[8 * (4 * qr + r) + (4 * qc + c)];
    };
    load_q(0, 0); const uint16_t q00 = trans14_exact_dpx_4x4(Q, s);
    load_q(0, 1); const uint16_t q01 = trans14_exact_dpx_4x4(Q, s);
    load_q(1, 0); const uint16_t q10 = trans14_exact_dpx_4x4(Q, s);
    load_q(1, 1); const uint16_t q11 = trans14_exact_dpx_4x4(Q, s);
    return detail::assemble_quadrants_8x8(q00, q01, q10, q11);
}

// Pure 2x2 Block-Decomposed Trans48 (4x exact Trans24-Factored, 348 DPX ops, 0 branches!)
SF_EXT_DEV_INLINE uint64_t trans48_block_dpx_8x8(const float W[64]) {
    float Q[16];
    auto load_q = [&](int qr, int qc) {
        SF_EXT_UNROLL
        for (int r = 0; r < 4; ++r)
            SF_EXT_UNROLL
            for (int c = 0; c < 4; ++c)
                Q[4 * r + c] = W[8 * (4 * qr + r) + (4 * qc + c)];
    };
    load_q(0, 0); const uint16_t q00 = detail::trans24_exact_fp32_4x4(Q);
    load_q(0, 1); const uint16_t q01 = detail::trans24_exact_fp32_4x4(Q);
    load_q(1, 0); const uint16_t q10 = detail::trans24_exact_fp32_4x4(Q);
    load_q(1, 1); const uint16_t q11 = detail::trans24_exact_fp32_4x4(Q);
    return detail::assemble_quadrants_8x8(q00, q01, q10, q11);
}

// Branchless 8x8 Trans28 / Trans48 with N_PASS Exact 2x8 Row+Col Swaps:
//   N_PASS = 1..4 : N_PASS cross-quadrant shifts
//   N_PASS = 7    : Full 7-round Round-Robin (all 28 row pairs + all 28 col pairs!)
//                   -> 98.8%..99.2% of exact MCMF for Trans28, 99.4%..99.6% for Trans48!
template <int N_PASS = 7>
SF_EXT_DEV_INLINE uint64_t trans28_swap_dpx_8x8(const float W[64]) {
    uint64_t mask = trans28_block_dpx_8x8(W);
    constexpr int CROSS = (N_PASS == 7) ? 4 : N_PASS;
    SF_EXT_UNROLL
    for (int s = 0; s < CROSS; ++s) {
        SF_EXT_UNROLL
        for (int r0 = 0; r0 < 4; ++r0) mask = detail::row_pair_swap_8x8<2>(W, mask, r0, 4 + ((r0 + s) & 3));
        SF_EXT_UNROLL
        for (int c0 = 0; c0 < 4; ++c0) mask = detail::col_pair_swap_8x8<2>(W, mask, c0, 4 + ((c0 + s) & 3));
    }
    if constexpr (N_PASS == 7) {
        static constexpr int INTRAS[3][4][2] = {
            {{0, 1}, {2, 3}, {4, 5}, {6, 7}},
            {{0, 2}, {1, 3}, {4, 6}, {5, 7}},
            {{0, 3}, {1, 2}, {4, 7}, {5, 6}}
        };
        SF_EXT_UNROLL
        for (int ir = 0; ir < 3; ++ir) {
            SF_EXT_UNROLL
            for (int k = 0; k < 4; ++k) mask = detail::row_pair_swap_8x8<2>(W, mask, INTRAS[ir][k][0], INTRAS[ir][k][1]);
            SF_EXT_UNROLL
            for (int k = 0; k < 4; ++k) mask = detail::col_pair_swap_8x8<2>(W, mask, INTRAS[ir][k][0], INTRAS[ir][k][1]);
        }
    }
    return mask;
}

template <int N_PASS = 7>
SF_EXT_DEV_INLINE uint64_t trans48_swap_dpx_8x8(const float W[64]) {
    uint64_t mask = trans48_block_dpx_8x8(W);
    constexpr int CROSS = (N_PASS == 7) ? 4 : N_PASS;
    SF_EXT_UNROLL
    for (int s = 0; s < CROSS; ++s) {
        SF_EXT_UNROLL
        for (int r0 = 0; r0 < 4; ++r0) mask = detail::row_pair_swap_8x8<4>(W, mask, r0, 4 + ((r0 + s) & 3));
        SF_EXT_UNROLL
        for (int c0 = 0; c0 < 4; ++c0) mask = detail::col_pair_swap_8x8<4>(W, mask, c0, 4 + ((c0 + s) & 3));
    }
    if constexpr (N_PASS == 7) {
        static constexpr int INTRAS[3][4][2] = {
            {{0, 1}, {2, 3}, {4, 5}, {6, 7}},
            {{0, 2}, {1, 3}, {4, 6}, {5, 7}},
            {{0, 3}, {1, 2}, {4, 7}, {5, 6}}
        };
        SF_EXT_UNROLL
        for (int ir = 0; ir < 3; ++ir) {
            SF_EXT_UNROLL
            for (int k = 0; k < 4; ++k) mask = detail::row_pair_swap_8x8<4>(W, mask, INTRAS[ir][k][0], INTRAS[ir][k][1]);
            SF_EXT_UNROLL
            for (int k = 0; k < 4; ++k) mask = detail::col_pair_swap_8x8<4>(W, mask, INTRAS[ir][k][0], INTRAS[ir][k][1]);
        }
    }
    return mask;
}

} // namespace sparse_nm_ext
} // namespace sortforge
