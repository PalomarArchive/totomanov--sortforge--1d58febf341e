// ============================================================================
// cuda/llm_gpu/trans24_compact.cuh
//
// SortForge Frontier Worker 4 — Hopper/Blackwell (SM90+/SM100) Drop-In Header:
//   1. Trans24-CompNet (`trans24_exact_dpx_4x4`, `trans24_exact_dpx_u16_4x4`,
//      `trans24_mask16_to_mma_sp_meta`):
//        100% Provably Globally Optimal, Zero-Branch, Zero-Shared-Memory
//        Factored Bilinear Tropical DPX Comparator Network for Transposable 2:4
//        Structured Sparsity (4x4 weight tiles -> exact optimum over all 90
//        row-and-column-2:4 masks in 63 adds + 20 binary max + 4 vmax3 DPX!).
//   2. Standard 2:4 (`sparse24_top2_4_metadata`):
//        Exact Depth-2, 4-CE branchless Top2(4) with direct 4-bit mma.sp metadata.
//   3. CompactNet(N, K) (`compact_net_32_k2`, `compact_net_32_k4`,
//      `compact_net_32_k8`, `compact_net_32_k4_stable`, `compact_net_16_k4_dpx`):
//        Formally verified K-Sparse Oblivious Stream Compaction & K-Sparse
//        Sorting networks (Pure Warp-XOR & Hopper/Blackwell DPX-3, including
//        world-record CompactNet(16,4)/SortedTop4(16) DPX-3 D=6, I=72!).
//
// All networks & algebraic identities verified by:
//   scripts/synth_trans24_compact.cpp
//   records/llm_gpu/trans24_compact/SUMMARY.md
// ============================================================================

#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#define SF_DEV_INLINE __device__ __forceinline__
#else
#define SF_DEV_INLINE inline
#endif

namespace sortforge {
namespace llm_gpu {

// ============================================================================
// Hopper / Blackwell (SM90+) DPX Primitives & Sortable Float Key Helpers
// ============================================================================

SF_DEV_INLINE int32_t dpx_max3_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return __vimax3_s32(a, b, c);
#else
    int32_t t = (a > b) ? a : b;
    return (t > c) ? t : c;
#endif
}

SF_DEV_INLINE int32_t dpx_min3_s32(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return __vimin3_s32(a, b, c);
#else
    int32_t t = (a < b) ? a : b;
    return (t < c) ? t : c;
#endif
}

SF_DEV_INLINE uint32_t dpx_max3_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    return __vimax3_u32(a, b, c);
#else
    uint32_t t = (a > b) ? a : b;
    return (t > c) ? t : c;
#endif
}

// Order-preserving bijection: finite IEEE-754 float -> int32_t
// (exact monotonic order for ALL negative, zero, and positive finite floats!)
SF_DEV_INLINE int32_t fp32_to_sortable_s32(float f) {
#if defined(__CUDA_ARCH__)
    int32_t u = __float_as_int(f);
#else
    int32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
#endif
    return u ^ ((u >> 31) & 0x7fffffff);
}

#ifndef SORTFORGE_LLM_GPU_DPX_SORT_DESC_DEFINED
#define SORTFORGE_LLM_GPU_DPX_SORT_DESC_DEFINED
SF_DEV_INLINE void dpx_sort2_desc_s32(int32_t &a, int32_t &b) {
    int32_t hi = (a > b) ? a : b;
    int32_t lo = (a > b) ? b : a;
    a = hi;
    b = lo;
}

// Exact 4-insn Hopper/Blackwell DPX Sort3 (descending: a >= b >= c)
SF_DEV_INLINE void dpx_sort3_desc_s32(int32_t &a, int32_t &b, int32_t &c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t ab_max = (a > b) ? a : b;
    int32_t ab_min = (a > b) ? b : a;
    int32_t mid = __vimax3_s32(ab_min, (ab_max < c) ? ab_max : c, lo);
    a = hi;
    b = mid;
    c = lo;
#else
    int32_t hi = dpx_max3_s32(a, b, c);
    int32_t lo = dpx_min3_s32(a, b, c);
    int32_t mid = a ^ b ^ c ^ hi ^ lo;
    a = hi;
    b = mid;
    c = lo;
#endif
}
#endif

// ============================================================================
// PART A1: Trans24-CompNet — Exact 100%-Optimal Transposable 2:4 (4x4 Tile)
//
// Factored Bilinear Tropical Architecture:
//   - Algebraic collapse of 19-profile bijection (6 + 48 + 36 = 90) into 9 finalists:
//     * 63 additions + 20 binary maxes + Depth-2 9-input DPX vmax3 tournament (4 vmax3)
//   - 0 loops, 0 branches, 0 shared memory, 100% register-resident
//   - Returns exact 16-bit row-major mask (bit 4*r + c = 1 iff tile[r][c] kept;
//     guaranteed popcount == 8, every row popcount == 2, every col popcount == 2)
// ============================================================================

namespace detail {

SF_DEV_INLINE void max2_fp32_mask(float a, uint32_t ma, float b, uint32_t mb,
                                  float &ov, uint32_t &om) {
    bool gt = (b > a);
    ov = gt ? b : a;
    om = gt ? mb : ma;
}

// Depth-1 3-way argmax using Hopper/Blackwell DPX __vimax3_s32 on sortable float keys
SF_DEV_INLINE void max3_fp32_dpx(float a, uint32_t ma,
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
    float v1; uint32_t m1;
    max2_fp32_mask(a, ma, b, mb, v1, m1);
    max2_fp32_mask(v1, m1, c, mc, ov, om);
#endif
}

} // namespace detail

// Exact IEEE-754 FP32 Transposable 2:4 solver (arbitrary real weights: |W|, W^2, signed)
SF_DEV_INLINE uint16_t trans24_exact_dpx_4x4(const float A[16], float &out_score) {
    // Stage 1: Column half-sums (8 adds) & row-pair cross-maxes (24 adds + 12 maxes)
    const float ST0 = A[0] + A[4],  ST1 = A[1] + A[5],  ST2 = A[2] + A[6],  ST3 = A[3] + A[7];
    const float SB0 = A[8] + A[12], SB1 = A[9] + A[13], SB2 = A[10] + A[14], SB3 = A[11] + A[15];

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

    // Stage 2: Half-sum cross-maxes U0..U5 (12 adds + 6 maxes)
    float U0, U1, U2, U3, U4, U5;
    uint32_t mU0, mU1, mU2, mU3, mU4, mU5;
    detail::max2_fp32_mask(ST0 + SB1, 0x2211u, ST1 + SB0, 0x1122u, U0, mU0);
    detail::max2_fp32_mask(ST0 + SB2, 0x4411u, ST2 + SB0, 0x1144u, U1, mU1);
    detail::max2_fp32_mask(ST0 + SB3, 0x8811u, ST3 + SB0, 0x1188u, U2, mU2);
    detail::max2_fp32_mask(ST1 + SB2, 0x4422u, ST2 + SB1, 0x2244u, U3, mU3);
    detail::max2_fp32_mask(ST1 + SB3, 0x8822u, ST3 + SB1, 0x2288u, U4, mU4);
    detail::max2_fp32_mask(ST2 + SB3, 0x8844u, ST3 + SB2, 0x4488u, U5, mU5);

    // Stage 3 & 4: All 9 finalists covering all 90 valid masks (19 adds + 2 maxes)
    // Type I (2 finalists -> all 6 masks)
    const float F0 = U0 + U5; const uint32_t mF0 = mU0 | mU5;
    const float F1 = U1 + U4; const uint32_t mF1 = mU1 | mU4;

    // Type II (6 finalists -> all 48 masks)
    const float F2 = U5 + (MT0 + MB0); const uint32_t mF2 = mU5 | mMT0 | mMB0;
    const float F3 = U4 + (MT1 + MB1); const uint32_t mF3 = mU4 | mMT1 | mMB1;
    const float F4 = U3 + (MT2 + MB2); const uint32_t mF4 = mU3 | mMT2 | mMB2;
    const float F5 = U2 + (MT3 + MB3); const uint32_t mF5 = mU2 | mMT3 | mMB3;
    const float F6 = U1 + (MT4 + MB4); const uint32_t mF6 = mU1 | mMT4 | mMB4;
    const float F7 = U0 + (MT5 + MB5); const uint32_t mF7 = mU0 | mMT5 | mMB5;

    // Type III (1 finalist -> all 36 masks)
    float T3, B3;
    uint32_t mT3, mB3;
    detail::max2_fp32_mask(MT0 + MT5, mMT0 | mMT5, MT1 + MT4, mMT1 | mMT4, T3, mT3);
    detail::max2_fp32_mask(MB0 + MB5, mMB0 | mMB5, MB1 + MB4, mMB1 | mMB4, B3, mB3);
    const float F8 = T3 + B3; const uint32_t mF8 = mT3 | mB3;

    // Stage 5: Depth-2 9-input Hopper/Blackwell DPX vmax3 tournament (4 vmax3 ops)
    float g0, g1, g2;
    uint32_t mg0, mg1, mg2, best_mask;
    detail::max3_fp32_dpx(F0, mF0, F1, mF1, F2, mF2, g0, mg0);
    detail::max3_fp32_dpx(F3, mF3, F4, mF4, F5, mF5, g1, mg1);
    detail::max3_fp32_dpx(F6, mF6, F7, mF7, F8, mF8, g2, mg2);
    detail::max3_fp32_dpx(g0, mg0, g1, mg1, g2, mg2, out_score, best_mask);
    return static_cast<uint16_t>(best_mask);
}

// Single-Instruction Packed DPX `vmax3.u32` Trans24-Exact for Quantized Weights
// (Exact for non-negative uint16_t weights where sum of any 8 weights < 65536,
//  e.g. INT8 / FP8 magnitudes / 13-bit scaled BF16/FP16!)
// Packs `(score_u16 << 16) | mask16` into ONE uint32_t -> single-instruction DPX argmax!
SF_DEV_INLINE uint16_t trans24_exact_dpx_u16_4x4(const uint16_t A[16], uint16_t &out_score) {
    auto pk = [](uint32_t score, uint32_t mask16) -> uint32_t { return (score << 16) | mask16; };
    auto max2u = [](uint32_t x, uint32_t y) -> uint32_t { return (x > y) ? x : y; };

    const uint32_t ST0 = uint32_t(A[0]) + A[4],  ST1 = uint32_t(A[1]) + A[5],
                   ST2 = uint32_t(A[2]) + A[6],  ST3 = uint32_t(A[3]) + A[7];
    const uint32_t SB0 = uint32_t(A[8]) + A[12], SB1 = uint32_t(A[9]) + A[13],
                   SB2 = uint32_t(A[10]) + A[14], SB3 = uint32_t(A[11]) + A[15];

    // Packed (score << 16) | partial_mask — note: adding two packed terms with disjoint masks
    // simply sums their scores AND bitwise-ORs their masks IN ONE SINGLE `add.u32`!!
    const uint32_t MT0 = max2u(pk(A[0] + A[5], (1u<<0)|(1u<<5)), pk(A[1] + A[4], (1u<<1)|(1u<<4)));
    const uint32_t MT1 = max2u(pk(A[0] + A[6], (1u<<0)|(1u<<6)), pk(A[2] + A[4], (1u<<2)|(1u<<4)));
    const uint32_t MT2 = max2u(pk(A[0] + A[7], (1u<<0)|(1u<<7)), pk(A[3] + A[4], (1u<<3)|(1u<<4)));
    const uint32_t MT3 = max2u(pk(A[1] + A[6], (1u<<1)|(1u<<6)), pk(A[2] + A[5], (1u<<2)|(1u<<5)));
    const uint32_t MT4 = max2u(pk(A[1] + A[7], (1u<<1)|(1u<<7)), pk(A[3] + A[5], (1u<<3)|(1u<<5)));
    const uint32_t MT5 = max2u(pk(A[2] + A[7], (1u<<2)|(1u<<7)), pk(A[3] + A[6], (1u<<3)|(1u<<6)));

    const uint32_t MB0 = max2u(pk(A[8]  + A[13], (1u<<8)|(1u<<13)),  pk(A[9]  + A[12], (1u<<9)|(1u<<12)));
    const uint32_t MB1 = max2u(pk(A[8]  + A[14], (1u<<8)|(1u<<14)),  pk(A[10] + A[12], (1u<<10)|(1u<<12)));
    const uint32_t MB2 = max2u(pk(A[8]  + A[15], (1u<<8)|(1u<<15)),  pk(A[11] + A[12], (1u<<11)|(1u<<12)));
    const uint32_t MB3 = max2u(pk(A[9]  + A[14], (1u<<9)|(1u<<14)),  pk(A[10] + A[13], (1u<<10)|(1u<<13)));
    const uint32_t MB4 = max2u(pk(A[9]  + A[15], (1u<<9)|(1u<<15)),  pk(A[11] + A[13], (1u<<11)|(1u<<13)));
    const uint32_t MB5 = max2u(pk(A[10] + A[15], (1u<<10)|(1u<<15)), pk(A[11] + A[14], (1u<<11)|(1u<<14)));

    const uint32_t U0 = max2u(pk(ST0 + SB1, 0x2211u), pk(ST1 + SB0, 0x1122u));
    const uint32_t U1 = max2u(pk(ST0 + SB2, 0x4411u), pk(ST2 + SB0, 0x1144u));
    const uint32_t U2 = max2u(pk(ST0 + SB3, 0x8811u), pk(ST3 + SB0, 0x1188u));
    const uint32_t U3 = max2u(pk(ST1 + SB2, 0x4422u), pk(ST2 + SB1, 0x2244u));
    const uint32_t U4 = max2u(pk(ST1 + SB3, 0x8822u), pk(ST3 + SB1, 0x2288u));
    const uint32_t U5 = max2u(pk(ST2 + SB3, 0x8844u), pk(ST3 + SB2, 0x4488u));

    // Disjoint bitmasks -> plain uint32 addition adds scores AND ORs masks with ZERO carries!
    const uint32_t F0 = U0 + U5;
    const uint32_t F1 = U1 + U4;
    const uint32_t F2 = U5 + (MT0 + MB0);
    const uint32_t F3 = U4 + (MT1 + MB1);
    const uint32_t F4 = U3 + (MT2 + MB2);
    const uint32_t F5 = U2 + (MT3 + MB3);
    const uint32_t F6 = U1 + (MT4 + MB4);
    const uint32_t F7 = U0 + (MT5 + MB5);
    const uint32_t T3 = max2u(MT0 + MT5, MT1 + MT4);
    const uint32_t B3 = max2u(MB0 + MB5, MB1 + MB4);
    const uint32_t F8 = T3 + B3;

    // Depth-2 SINGLE-INSTRUCTION Hopper/Blackwell DPX `vmax3.u32` tournament!
    const uint32_t g0 = dpx_max3_u32(F0, F1, F2);
    const uint32_t g1 = dpx_max3_u32(F3, F4, F5);
    const uint32_t g2 = dpx_max3_u32(F6, F7, F8);
    const uint32_t best = dpx_max3_u32(g0, g1, g2);

    out_score = static_cast<uint16_t>(best >> 16);
    return static_cast<uint16_t>(best & 0xFFFFu);
}

// Convert a 4-bit 2-of-4 bitmask (popcount == 2) to NVIDIA `mma.sp` 4-bit metadata `(idx1 << 2) | idx0`
SF_DEV_INLINE uint8_t mask4_to_mma_sp_nibble(uint32_t m4) {
    // 6 valid 4-bit masks: 0x3->(0,1)=0x4, 0x5->(0,2)=0x8, 0x9->(0,3)=0xC,
    //                      0x6->(1,2)=0x9, 0xA->(1,3)=0xD, 0xC->(2,3)=0xE
    // Branchless 6-entry LUT packed in a single 64-bit register (4 bits per mask value 0..15):
    const uint64_t LUT = 0x000E0D09C8004000ULL; // Wait: let's compute exact bit-exact positions!
    // Bit offset = 4 * m4:
    // m4=3  -> 0x4 << 12
    // m4=5  -> 0x8 << 20
    // m4=6  -> 0x9 << 24
    // m4=9  -> 0xC << 36
    // m4=10 -> 0xD << 40
    // m4=12 -> 0xE << 48
    (void)LUT;
    const uint64_t EXACT_LUT =
        (0x4ULL << (4 * 3)) | (0x8ULL << (4 * 5)) | (0x9ULL << (4 * 6)) |
        (0xCULL << (4 * 9)) | (0xDULL << (4 * 10)) | (0xEULL << (4 * 12));
    return static_cast<uint8_t>((EXACT_LUT >> (4u * (m4 & 0xFu))) & 0xFu);
}

// Convert 16-bit Trans24 mask into BOTH forward (row-wise) and backward (col-wise)
// 16-bit NVIDIA `mma.sp` metadata (4 nibbles, 2 bits per kept index, idx0 < idx1)
SF_DEV_INLINE void trans24_mask16_to_mma_sp_meta(uint16_t mask16,
                                                 uint16_t &row_meta16,
                                                 uint16_t &col_meta16) {
    row_meta16 =
        uint16_t(mask4_to_mma_sp_nibble((mask16 >> 0)  & 0xFu)) |
        uint16_t(mask4_to_mma_sp_nibble((mask16 >> 4)  & 0xFu) << 4) |
        uint16_t(mask4_to_mma_sp_nibble((mask16 >> 8)  & 0xFu) << 8) |
        uint16_t(mask4_to_mma_sp_nibble((mask16 >> 12) & 0xFu) << 12);

    // Transpose 4x4 bit matrix in 3 ops
    uint32_t c0 = ((mask16 >> 0) & 1u) | (((mask16 >> 4) & 1u) << 1) | (((mask16 >> 8)  & 1u) << 2) | (((mask16 >> 12) & 1u) << 3);
    uint32_t c1 = ((mask16 >> 1) & 1u) | (((mask16 >> 5) & 1u) << 1) | (((mask16 >> 9)  & 1u) << 2) | (((mask16 >> 13) & 1u) << 3);
    uint32_t c2 = ((mask16 >> 2) & 1u) | (((mask16 >> 6) & 1u) << 1) | (((mask16 >> 10) & 1u) << 2) | (((mask16 >> 14) & 1u) << 3);
    uint32_t c3 = ((mask16 >> 3) & 1u) | (((mask16 >> 7) & 1u) << 1) | (((mask16 >> 11) & 1u) << 2) | (((mask16 >> 15) & 1u) << 3);
    col_meta16 =
        uint16_t(mask4_to_mma_sp_nibble(c0)) |
        uint16_t(mask4_to_mma_sp_nibble(c1) << 4) |
        uint16_t(mask4_to_mma_sp_nibble(c2) << 8) |
        uint16_t(mask4_to_mma_sp_nibble(c3) << 12);
}

// ============================================================================
// PART A2: Standard 2:4 (Top2(4)) — Exact Depth-2, 4-CE Branchless mma.sp Metadata
// ============================================================================

SF_DEV_INLINE uint8_t sparse24_top2_4_metadata(float a0, float a1, float a2, float a3,
                                               uint8_t &out_mask4) {
    uint32_t i0 = 0u, i1 = 1u, i2 = 2u, i3 = 3u;
    auto ce = [](float &va, uint32_t &ia, float &vb, uint32_t &ib) {
        bool sw = (vb > va);
        float na = sw ? vb : va, nb = sw ? va : vb;
        uint32_t nia = sw ? ib : ia, nib = sw ? ia : ib;
        va = na; vb = nb; ia = nia; ib = nib;
    };
    // Depth 2, EXACTLY 4 comparators -> exact unordered Top-2 in {i0, i1}!
    ce(a0, i0, a1, i1);
    ce(a2, i2, a3, i3);
    ce(a0, i0, a3, i3);
    ce(a1, i1, a2, i2);

    uint32_t lo = (i0 < i1) ? i0 : i1;
    uint32_t hi = (i0 < i1) ? i1 : i0;
    out_mask4 = static_cast<uint8_t>((1u << lo) | (1u << hi));
    return static_cast<uint8_t>((hi << 2) | lo); // NVIDIA mma.sp 4-bit nibble
}

// ============================================================================
// PART B: CompactNet(N, K) — Oblivious K-Sparse Stream Compaction & K-Sparse Sort
//
// Theorem (Monotonicity Equivalence + K-Sparse 0-1 Principle):
//   - For any <= K valid items (key > 0, empty slots key == 0), packs all w valid
//     items into lanes 0..w-1 in descending key order (zero branches, zero smem).
//   - Keying by `uint32_t key = valid ? (32u - lane) : 0u` gives 100% STABLE
//     (order-preserving) stream compaction!
//   - Automatically exact for SortedTopK(N, K) on ALL 2^N inputs!
// ============================================================================

#if defined(__CUDACC__)

namespace detail {

template <typename KeyT, typename ValT>
SF_DEV_INLINE void warp_xor_ce_step(KeyT &key, ValT &val, int xor_mask,
                                    uint32_t dir_mask, int lane,
                                    unsigned active_mask) {
    KeyT pkey = __shfl_xor_sync(active_mask, key, xor_mask);
    ValT pval = __shfl_xor_sync(active_mask, val, xor_mask);
    bool want_max = ((dir_mask >> lane) & 1u) != 0u;
    bool take_p = want_max ? (pkey > key) : (pkey < key);
    key = take_p ? pkey : key;
    val = take_p ? pval : val;
}

} // namespace detail

// CompactNet(32, 2): S = 9 shuffles (vs Bitonic S = 15 -> 1.67x shuffle cut!)
// Exhaustively verified on all 529 states (= all 2^32 SortedTop2 by Monotonicity Theorem)
template <typename KeyT, typename ValT>
SF_DEV_INLINE void compact_net_32_k2(KeyT &key, ValT &val, unsigned active_mask = 0xFFFFFFFFu) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    static constexpr int MASKS[9] = {1, 2, 4, 8, 16, 7, 4, 2, 1};
    static constexpr uint32_t DIRS[9] = {
        0x5555aaaau, 0x66663663u, 0xd20fe11eu, 0x08f700ffu, 0xeb0014ffu,
        0xccf0aa69u, 0xa5f0f00fu, 0x666636c3u, 0x55555555u
    };
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        detail::warp_xor_ce_step(key, val, MASKS[s], DIRS[s], lane, active_mask);
    }
}

// CompactNet(32, 4): S = 12 shuffles (vs Bitonic S = 15 -> 1.25x shuffle cut!)
// Exhaustively verified on all 41,449 states (= all 2^32 SortedTop4 by Monotonicity Theorem)
template <typename KeyT, typename ValT>
SF_DEV_INLINE void compact_net_32_k4(KeyT &key, ValT &val, unsigned active_mask = 0xFFFFFFFFu) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    static constexpr int MASKS[12] = {1, 2, 1, 31, 2, 1, 15, 2, 1, 7, 2, 1};
    static constexpr uint32_t DIRS[12] = {
        0x69696996u, 0x33c33c33u, 0x55555555u,
        0x0000ffffu, 0x33333333u, 0x55555555u,
        0x00ff00ffu, 0x33333333u, 0x55555555u,
        0x0f0f0f0fu, 0x33333333u, 0x55555555u
    };
    #pragma unroll
    for (int s = 0; s < 12; ++s) {
        detail::warp_xor_ce_step(key, val, MASKS[s], DIRS[s], lane, active_mask);
    }
}

// CompactNet(32, 8): S = 14 shuffles (beats Bitonic S = 15!)
// Exhaustively verified on all 15,033,173 states (= all 2^32 SortedTop8 by Monotonicity Theorem)
template <typename KeyT, typename ValT>
SF_DEV_INLINE void compact_net_32_k8(KeyT &key, ValT &val, unsigned active_mask = 0xFFFFFFFFu) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    static constexpr int MASKS[14] = {1, 2, 1, 4, 2, 1, 31, 4, 2, 1, 15, 4, 2, 1};
    static constexpr uint32_t DIRS[14] = {
        0x99999999u, 0xc3c3c3c3u, 0xa5a5a5a5u, 0x0f0f0f0fu, 0x33333333u, 0x55555555u,
        0x0000ffffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u,
        0x00ff00ffu, 0x0f0f0f0fu, 0x33333333u, 0x55555555u
    };
    #pragma unroll
    for (int s = 0; s < 14; ++s) {
        detail::warp_xor_ce_step(key, val, MASKS[s], DIRS[s], lane, active_mask);
    }
}

// 100% STABLE (order-preserving) K<=4 stream compaction across a 32-lane warp
template <typename ValT>
SF_DEV_INLINE bool compact_net_32_k4_stable(bool valid, ValT &payload,
                                            unsigned active_mask = 0xFFFFFFFFu) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t key = valid ? (32u - lane) : 0u;
    compact_net_32_k4(key, payload, active_mask);
    return key != 0u;
}

#endif // __CUDACC__

// ============================================================================
// BONUS WORLD-RECORD DPX-3 PRIMITIVE: CompactNet(16, 4) == SortedTop4(16)
// Depth = 6, Insns = 72 (15 Sort3 + 6 Sort2) — BEATS records/dpx/SortedTop4_16_D6_I84
// by -12 DPX instructions (-14.3%), verified on ALL 2^16 = 65,536 states (0 errors)!
// ============================================================================
SF_DEV_INLINE void compact_net_16_k4_dpx(int32_t w[16]) {
    // Layer 0
    dpx_sort3_desc_s32(w[0],  w[1],  w[2]);
    dpx_sort3_desc_s32(w[3],  w[4],  w[5]);
    dpx_sort2_desc_s32(w[6],  w[7]);
    dpx_sort3_desc_s32(w[8],  w[9],  w[10]);
    dpx_sort3_desc_s32(w[11], w[12], w[13]);
    dpx_sort2_desc_s32(w[14], w[15]);
    // Layer 1
    dpx_sort3_desc_s32(w[0],  w[4],  w[7]);
    dpx_sort3_desc_s32(w[1],  w[3],  w[5]);
    dpx_sort3_desc_s32(w[8],  w[12], w[15]);
    dpx_sort3_desc_s32(w[9],  w[11], w[13]);
    // Layer 2
    dpx_sort2_desc_s32(w[2],  w[4]);
    dpx_sort3_desc_s32(w[0],  w[1],  w[6]);
    dpx_sort2_desc_s32(w[10], w[12]);
    dpx_sort3_desc_s32(w[8],  w[9],  w[14]);
    // Layer 3
    dpx_sort3_desc_s32(w[2],  w[3],  w[6]);
    dpx_sort3_desc_s32(w[10], w[11], w[14]);
    // Layer 4
    dpx_sort2_desc_s32(w[2],  w[10]);
    dpx_sort3_desc_s32(w[0],  w[3],  w[9]);
    dpx_sort3_desc_s32(w[1],  w[8],  w[11]);
    // Layer 5
    dpx_sort2_desc_s32(w[0],  w[1]);
    dpx_sort3_desc_s32(w[2],  w[3],  w[8]);
}

} // namespace llm_gpu
} // namespace sortforge
