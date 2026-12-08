// ultramem_peer_hyperbola_ext.cuh — Extended Formally Verified Dual-Vendor GPU Comparator Networks
// for HyperbolaNet(K): 2D Practical Sweep (K=6,10,12,24,64), 3D Tensor Hyperbola Top-K(A⊕B⊕C)
// (K=4,8,16), Rectangular Top-K(A_M⊕B_N) (4x16->8, 8x16->8, 8x32->16), and Zero-SMEM
// Warp-Distributed Multi-Lane Kernels (4-lane K=32 & 8-lane K=64 via __shfl_xor_sync).
//
// Mathematical & Formal Verification Foundations:
//   - Lean 4: ComparatorTheory.LowerBounds.DirichletHyperbola (2D) &
//             ComparatorTheory.LowerBounds.DirichletHyperbola3D (3D, 0 sorry, standard axioms).
//   - SAT Proof: 100% Monolithic CaDiCaL Tseitin UNSAT over all Young-Hyperbola order ideals
//                (records/llm_gpu/ultramem_hyperbola/sweep/*.json).
//
// H100 / Blackwell SM90 / SM100 & CDNA4 Conventions:
//   - Uses __vimin3_s32 / __vimax3_s32 / __vimin3_u32 / __vimax3_u32 and lop3.b32 0x96 (NO invalid inline vmin3 asm).
//   - All lookup arrays are function-local static constexpr (ZERO namespace-scope device arrays).
//   - Clean unique namespace sortforge::ultramem_ext (zero symbol collisions with ultramem_peer_hyperbola.cuh).

#pragma once

#include <stdint.h>
#include <math.h>
#include <string.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
  #define SF_EXT_HD __host__ __device__
  #define SF_EXT_DEV __device__
  #define SF_EXT_INLINE __forceinline__
#else
  #define SF_EXT_HD
  #define SF_EXT_DEV
  #define SF_EXT_INLINE inline
#endif

#include "ultramem_peer_hyperbola.cuh"

namespace sortforge {
namespace ultramem_ext {
using sortforge::ultramem::f32_to_u32_bits;
using sortforge::ultramem::u32_bits_to_f32;
using sortforge::ultramem::float_to_sortable_u32;
using sortforge::ultramem::sortable_u32_to_float;
using sortforge::ultramem::float_to_sortable_i32;
using sortforge::ultramem::sortable_i32_to_float;
using sortforge::ultramem::pack_f32_idx_u64;
using sortforge::ultramem::unpack_f32_from_u64;
using sortforge::ultramem::unpack_idx_from_u64;
using sortforge::ultramem::pack_bf16_idx_i32;
using sortforge::ultramem::unpack_bf16_from_i32;
using sortforge::ultramem::unpack_idx_from_i32;
using sortforge::ultramem::OpsBlackwellDPX32;
using sortforge::ultramem::OpsLosslessKV64;
using sortforge::ultramem::OpsCDNA4ScoreF32;

// ============================================================================
// 3. Formally Verified 2D Missing Practical K Circuits (K = 6, 10, 12, 24, 64)
//    Index packing: (i << 4)|j for K<=16, (i << 5)|j for K=24, (i << 6)|j for K=64
// ============================================================================

// hyperbola_K6_top6_dpx3_D2: HyperbolaTopK(6), H=14 (13 active wires), D=2, Sort3=6, Sort2=0, SM100_DPX=13, CDNA4_vmed3=10
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0002s, 34v/117c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_topk_6_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[13];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    // Layer 0
    Ops::sort3(w[0], w[11], w[12]); Ops::maxmed3(w[2], w[6], w[10]); Ops::maxmed3(w[4], w[5], w[9]);
    // Layer 1
    w[1] = Ops::max3(w[1], w[11], w[12]); w[3] = Ops::max3(w[3], w[5], w[7]); w[4] = Ops::max3(w[4], w[6], w[8]); out_elems[1] = w[0];
    out_elems[2] = w[1]; out_elems[3] = w[2]; out_elems[4] = w[3]; out_elems[5] = w[4];
}

// hyperbola_K6_sorted_top6_dpx3_D3: HyperbolaSortedTopK(6), H=14 (13 active wires), D=3, Sort3=7, Sort2=0, SM100_DPX=18, CDNA4_vmed3=13
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0002s, 41v/143c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_sorted_topk_6_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[13];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u);
    // Layer 0
    Ops::maxmed3(w[0], w[1], w[12]); Ops::maxmed3(w[2], w[4], w[6]); Ops::maxmed3(w[3], w[5], w[11]);
    w[7] = Ops::max3(w[7], w[8], w[9]);
    // Layer 1
    Ops::sort3(w[1], w[2], w[3]); w[4] = Ops::max3(w[4], w[5], w[10]);
    // Layer 2
    Ops::maxmed3(w[3], w[4], w[7]); out_elems[1] = w[0]; out_elems[2] = w[1]; out_elems[3] = w[2];
    out_elems[4] = w[3]; out_elems[5] = w[4];
}

// hyperbola_K10_top10_dpx3_D4: HyperbolaTopK(10), H=27 (26 active wires), D=4, Sort3=7, Sort2=15, SM100_DPX=40, CDNA4_vmed3=34
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0003s, 80v/252c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_topk_10_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[26];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u); w[16] = Ops::make(A[3] + B[1], 49u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u); w[19] = Ops::make(A[2] + B[2], 34u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u); w[22] = Ops::make(A[1] + B[4], 20u); w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 144u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[25]); w[2] = Ops::max2(w[2], w[21]); w[5] = Ops::max2(w[5], w[18]); w[7] = Ops::max2(w[7], w[14]);
    w[11] = Ops::max2(w[11], w[12]); w[13] = Ops::max2(w[13], w[8]); w[17] = Ops::max2(w[17], w[6]); w[20] = Ops::max2(w[20], w[3]);
    w[24] = Ops::max2(w[24], w[1]); Ops::sort2(w[9], w[10]); w[15] = Ops::max2(w[15], w[16]); w[19] = Ops::max3(w[19], w[22], w[23]);
    // Layer 1
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]); Ops::maxmed3(w[10], w[15], w[19]);
    // Layer 2
    Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]);
    // Layer 3
    w[13] = Ops::max2(w[13], w[15]); w[17] = Ops::max2(w[17], w[10]); w[20] = Ops::max2(w[20], w[9]); w[24] = Ops::max2(w[24], w[4]);
    out_elems[1] = w[0]; out_elems[2] = w[2]; out_elems[3] = w[5]; out_elems[4] = w[7];
    out_elems[5] = w[11]; out_elems[6] = w[13]; out_elems[7] = w[17]; out_elems[8] = w[20];
    out_elems[9] = w[24];
}

// hyperbola_K10_sorted_top10_dpx3_D6: HyperbolaSortedTopK(10), H=27 (26 active wires), D=6, Sort3=12, Sort2=15, SM100_DPX=60, CDNA4_vmed3=49
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0007s, 103v/346c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_sorted_topk_10_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[26];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u); w[16] = Ops::make(A[3] + B[1], 49u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u); w[19] = Ops::make(A[2] + B[2], 34u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u); w[22] = Ops::make(A[1] + B[4], 20u); w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 144u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[25]); w[2] = Ops::max2(w[2], w[21]); w[5] = Ops::max2(w[5], w[18]); w[7] = Ops::max2(w[7], w[14]);
    w[11] = Ops::max2(w[11], w[12]); w[13] = Ops::max2(w[13], w[8]); w[17] = Ops::max2(w[17], w[6]); w[20] = Ops::max2(w[20], w[3]);
    w[24] = Ops::max2(w[24], w[1]); Ops::sort2(w[9], w[10]); w[15] = Ops::max2(w[15], w[16]); w[19] = Ops::max3(w[19], w[22], w[23]);
    // Layer 1
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]); Ops::maxmed3(w[10], w[15], w[19]);
    // Layer 2
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]);
    // Layer 3
    w[13] = Ops::max2(w[13], w[15]); w[17] = Ops::max2(w[17], w[10]); w[20] = Ops::max2(w[20], w[9]); w[24] = Ops::max2(w[24], w[4]);
    // Layer 4
    Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]);
    // Layer 5
    Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]); out_elems[1] = w[0]; out_elems[2] = w[2];
    out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11]; out_elems[6] = w[13];
    out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24];
}

// hyperbola_K12_top12_dpx3_D5: HyperbolaTopK(12), H=35 (34 active wires), D=5, Sort3=6, Sort2=29, SM100_DPX=58, CDNA4_vmed3=53
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0007s, 113v/342c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_topk_12_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[34];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u); w[16] = Ops::make(A[3] + B[1], 49u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u); w[19] = Ops::make(A[2] + B[2], 34u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u); w[22] = Ops::make(A[1] + B[4], 20u); w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 144u); w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 160u); w[28] = Ops::make(A[2] + B[3], 35u); w[29] = Ops::make(A[3] + B[2], 50u);
    w[30] = Ops::make(A[1] + B[5], 21u); w[31] = Ops::make(A[5] + B[1], 81u); w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 176u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[33]); w[2] = Ops::max2(w[2], w[27]); w[5] = Ops::max2(w[5], w[25]); w[7] = Ops::max2(w[7], w[21]);
    w[11] = Ops::max2(w[11], w[18]); w[13] = Ops::max2(w[13], w[14]); w[17] = Ops::max2(w[17], w[12]); w[20] = Ops::max2(w[20], w[8]);
    w[24] = Ops::max2(w[24], w[6]); w[26] = Ops::max2(w[26], w[3]); w[32] = Ops::max2(w[32], w[1]); Ops::sort2(w[9], w[10]);
    Ops::sort2(w[15], w[16]); Ops::sort2(w[19], w[22]); w[23] = Ops::max2(w[23], w[28]); w[29] = Ops::max2(w[29], w[30]);
    // Layer 1
    Ops::sort2(w[2], w[20]); Ops::sort2(w[5], w[24]); Ops::sort2(w[7], w[26]); Ops::sort2(w[11], w[32]);
    Ops::maxmed3(w[10], w[29], w[31]); Ops::maxmed3(w[16], w[19], w[23]);
    // Layer 2
    Ops::sort2(w[13], w[24]); Ops::sort2(w[17], w[26]); Ops::sort2(w[20], w[32]); Ops::sort3(w[10], w[15], w[16]);
    w[19] = Ops::max3(w[19], w[22], w[29]);
    // Layer 3
    Ops::sort3(w[13], w[17], w[20]); Ops::sort3(w[24], w[26], w[32]);
    // Layer 4
    w[13] = Ops::max2(w[13], w[19]); w[17] = Ops::max2(w[17], w[16]); w[20] = Ops::max2(w[20], w[15]);
    w[24] = Ops::max2(w[24], w[10]); w[26] = Ops::max2(w[26], w[9]); w[32] = Ops::max2(w[32], w[4]); out_elems[1] = w[0];
    out_elems[2] = w[2]; out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11];
    out_elems[6] = w[13]; out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24];
    out_elems[10] = w[26]; out_elems[11] = w[32];
}

// hyperbola_K12_sorted_top12_dpx3_D8: HyperbolaSortedTopK(12), H=35 (34 active wires), D=8, Sort3=10, Sort2=38, SM100_DPX=92, CDNA4_vmed3=83
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0013s, 153v/482c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_sorted_topk_12_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[34];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u); w[16] = Ops::make(A[3] + B[1], 49u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u); w[19] = Ops::make(A[2] + B[2], 34u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 128u); w[22] = Ops::make(A[1] + B[4], 20u); w[23] = Ops::make(A[4] + B[1], 65u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 144u); w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 160u); w[28] = Ops::make(A[2] + B[3], 35u); w[29] = Ops::make(A[3] + B[2], 50u);
    w[30] = Ops::make(A[1] + B[5], 21u); w[31] = Ops::make(A[5] + B[1], 81u); w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 176u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[33]); w[2] = Ops::max2(w[2], w[27]); w[5] = Ops::max2(w[5], w[25]); w[7] = Ops::max2(w[7], w[21]);
    w[11] = Ops::max2(w[11], w[18]); w[13] = Ops::max2(w[13], w[14]); w[17] = Ops::max2(w[17], w[12]); w[20] = Ops::max2(w[20], w[8]);
    w[24] = Ops::max2(w[24], w[6]); w[26] = Ops::max2(w[26], w[3]); w[32] = Ops::max2(w[32], w[1]); Ops::sort2(w[9], w[10]);
    Ops::sort2(w[15], w[16]); Ops::sort2(w[19], w[22]); w[23] = Ops::max2(w[23], w[28]); w[29] = Ops::max2(w[29], w[30]);
    // Layer 1
    Ops::sort2(w[0], w[17]); Ops::sort2(w[2], w[20]); Ops::sort2(w[5], w[24]); Ops::sort2(w[7], w[26]);
    Ops::sort2(w[11], w[32]); Ops::maxmed3(w[10], w[29], w[31]); Ops::maxmed3(w[16], w[19], w[23]);
    // Layer 2
    Ops::sort2(w[0], w[7]); Ops::sort2(w[2], w[11]); Ops::sort2(w[13], w[24]); Ops::sort2(w[17], w[26]);
    Ops::sort2(w[20], w[32]); Ops::sort3(w[10], w[15], w[16]); w[19] = Ops::max3(w[19], w[22], w[29]);
    // Layer 3
    Ops::sort2(w[0], w[2]); Ops::sort3(w[5], w[7], w[11]); Ops::sort3(w[13], w[17], w[20]); Ops::sort3(w[24], w[26], w[32]);
    // Layer 4
    w[13] = Ops::max2(w[13], w[19]); w[17] = Ops::max2(w[17], w[16]); w[20] = Ops::max2(w[20], w[15]);
    w[24] = Ops::max2(w[24], w[10]); w[26] = Ops::max2(w[26], w[9]); w[32] = Ops::max2(w[32], w[4]);
    // Layer 5
    Ops::sort2(w[7], w[26]); Ops::sort2(w[11], w[32]); Ops::sort2(w[13], w[24]);
    // Layer 6
    Ops::sort2(w[17], w[26]); Ops::sort2(w[20], w[32]); Ops::sort3(w[5], w[7], w[11]);
    // Layer 7
    Ops::sort3(w[13], w[17], w[20]); Ops::sort3(w[24], w[26], w[32]); out_elems[1] = w[0]; out_elems[2] = w[2];
    out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11]; out_elems[6] = w[13];
    out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24]; out_elems[10] = w[26];
    out_elems[11] = w[32];
}

// hyperbola_K24_top24_dpx3_D9: HyperbolaTopK(24), H=84 (83 active wires), D=9, Sort3=42, Sort2=63, SM100_DPX=232, CDNA4_vmed3=192
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0229s, 338v/1173c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_topk_24_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[83];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 32u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u); w[4] = Ops::make(A[1] + B[1], 33u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u); w[10] = Ops::make(A[2] + B[1], 65u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u); w[16] = Ops::make(A[3] + B[1], 97u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u); w[19] = Ops::make(A[2] + B[2], 66u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 256u); w[22] = Ops::make(A[1] + B[4], 36u); w[23] = Ops::make(A[4] + B[1], 129u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 288u); w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 320u); w[28] = Ops::make(A[2] + B[3], 67u); w[29] = Ops::make(A[3] + B[2], 98u);
    w[30] = Ops::make(A[1] + B[5], 37u); w[31] = Ops::make(A[5] + B[1], 161u); w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 352u); w[34] = Ops::make(A[0] + B[12], 12u); w[35] = Ops::make(A[12] + B[0], 384u);
    w[36] = Ops::make(A[1] + B[6], 38u); w[37] = Ops::make(A[6] + B[1], 193u); w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 416u); w[40] = Ops::make(A[2] + B[4], 68u); w[41] = Ops::make(A[4] + B[2], 130u);
    w[42] = Ops::make(A[0] + B[14], 14u); w[43] = Ops::make(A[14] + B[0], 448u); w[44] = Ops::make(A[3] + B[3], 99u);
    w[45] = Ops::make(A[1] + B[7], 39u); w[46] = Ops::make(A[7] + B[1], 225u); w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 480u); w[49] = Ops::make(A[0] + B[16], 16u); w[50] = Ops::make(A[16] + B[0], 512u);
    w[51] = Ops::make(A[2] + B[5], 69u); w[52] = Ops::make(A[5] + B[2], 162u); w[53] = Ops::make(A[1] + B[8], 40u);
    w[54] = Ops::make(A[8] + B[1], 257u); w[55] = Ops::make(A[0] + B[17], 17u); w[56] = Ops::make(A[17] + B[0], 544u);
    w[57] = Ops::make(A[0] + B[18], 18u); w[58] = Ops::make(A[18] + B[0], 576u); w[59] = Ops::make(A[3] + B[4], 100u);
    w[60] = Ops::make(A[4] + B[3], 131u); w[61] = Ops::make(A[1] + B[9], 41u); w[62] = Ops::make(A[9] + B[1], 289u);
    w[63] = Ops::make(A[0] + B[19], 19u); w[64] = Ops::make(A[19] + B[0], 608u); w[65] = Ops::make(A[2] + B[6], 70u);
    w[66] = Ops::make(A[6] + B[2], 194u); w[67] = Ops::make(A[0] + B[20], 20u); w[68] = Ops::make(A[20] + B[0], 640u);
    w[69] = Ops::make(A[1] + B[10], 42u); w[70] = Ops::make(A[10] + B[1], 321u); w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 672u); w[73] = Ops::make(A[0] + B[22], 22u); w[74] = Ops::make(A[22] + B[0], 704u);
    w[75] = Ops::make(A[3] + B[5], 101u); w[76] = Ops::make(A[5] + B[3], 163u); w[77] = Ops::make(A[2] + B[7], 71u);
    w[78] = Ops::make(A[7] + B[2], 226u); w[79] = Ops::make(A[1] + B[11], 43u); w[80] = Ops::make(A[11] + B[1], 353u);
    w[81] = Ops::make(A[0] + B[23], 23u); w[82] = Ops::make(A[23] + B[0], 736u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[82]); w[2] = Ops::max2(w[2], w[74]); w[5] = Ops::max2(w[5], w[72]); w[7] = Ops::max2(w[7], w[68]);
    w[11] = Ops::max2(w[11], w[64]); w[13] = Ops::max2(w[13], w[58]); w[17] = Ops::max2(w[17], w[56]); w[20] = Ops::max2(w[20], w[50]);
    w[24] = Ops::max2(w[24], w[48]); w[26] = Ops::max2(w[26], w[43]); w[32] = Ops::max2(w[32], w[39]); w[34] = Ops::max2(w[34], w[35]);
    w[38] = Ops::max2(w[38], w[33]); w[42] = Ops::max2(w[42], w[27]); w[47] = Ops::max2(w[47], w[25]); w[49] = Ops::max2(w[49], w[21]);
    w[55] = Ops::max2(w[55], w[18]); w[57] = Ops::max2(w[57], w[14]); w[63] = Ops::max2(w[63], w[12]); w[67] = Ops::max2(w[67], w[8]);
    w[71] = Ops::max2(w[71], w[6]); w[73] = Ops::max2(w[73], w[3]); w[81] = Ops::max2(w[81], w[1]); w[36] = Ops::max2(w[36], w[80]);
    w[45] = Ops::max2(w[45], w[70]); w[53] = Ops::max2(w[53], w[62]); w[61] = Ops::max2(w[61], w[54]); w[69] = Ops::max2(w[69], w[46]);
    w[79] = Ops::max2(w[79], w[37]); Ops::sort2(w[15], w[31]); Ops::sort2(w[22], w[23]); Ops::sort2(w[30], w[16]);
    Ops::sort2(w[28], w[29]); Ops::sort3(w[40], w[44], w[52]); Ops::sort3(w[41], w[51], w[65]); Ops::maxmed3(w[59], w[60], w[66]);
    w[75] = Ops::max3(w[75], w[77], w[78]);
    // Layer 1
    Ops::sort2(w[13], w[47]); Ops::sort2(w[17], w[49]); Ops::sort2(w[20], w[55]); Ops::sort2(w[24], w[57]);
    Ops::sort3(w[0], w[26], w[63]); Ops::sort3(w[2], w[32], w[67]); Ops::sort3(w[5], w[34], w[71]); Ops::sort3(w[7], w[38], w[73]);
    Ops::sort3(w[11], w[42], w[81]); Ops::sort2(w[9], w[79]); Ops::sort2(w[36], w[10]); Ops::maxmed3(w[45], w[69], w[23]);
    w[60] = Ops::max2(w[60], w[76]); Ops::sort3(w[29], w[40], w[41]); Ops::maxmed3(w[44], w[65], w[75]);
    Ops::maxmed3(w[51], w[52], w[59]);
    // Layer 2
    Ops::sort3(w[13], w[24], w[34]); Ops::sort3(w[17], w[26], w[38]); Ops::sort3(w[20], w[32], w[42]);
    Ops::sort3(w[47], w[57], w[71]); Ops::sort3(w[49], w[63], w[73]); Ops::sort3(w[55], w[67], w[81]); Ops::sort2(w[9], w[30]);
    Ops::sort2(w[15], w[36]); Ops::maxmed3(w[53], w[79], w[16]); Ops::maxmed3(w[61], w[31], w[10]); Ops::sort3(w[41], w[44], w[51]);
    w[52] = Ops::max3(w[52], w[60], w[65]);
    // Layer 3
    Ops::sort3(w[24], w[26], w[32]); Ops::sort3(w[34], w[38], w[42]); Ops::sort3(w[47], w[49], w[55]);
    Ops::sort3(w[57], w[63], w[67]); Ops::sort3(w[71], w[73], w[81]); Ops::sort2(w[9], w[15]); Ops::sort3(w[22], w[30], w[36]);
    Ops::sort3(w[45], w[53], w[61]); Ops::maxmed3(w[69], w[79], w[31]);
    // Layer 4
    w[49] = Ops::max2(w[49], w[52]); w[55] = Ops::max2(w[55], w[51]); w[57] = Ops::max2(w[57], w[44]);
    w[63] = Ops::max2(w[63], w[41]); w[67] = Ops::max2(w[67], w[40]); w[71] = Ops::max2(w[71], w[29]); w[73] = Ops::max2(w[73], w[28]);
    w[81] = Ops::max2(w[81], w[19]);
    // Layer 5
    Ops::sort2(w[24], w[57]); Ops::sort3(w[0], w[26], w[63]); Ops::sort3(w[2], w[32], w[67]); Ops::sort3(w[5], w[34], w[71]);
    Ops::sort3(w[7], w[38], w[73]); Ops::sort3(w[11], w[42], w[81]);
    // Layer 6
    Ops::sort3(w[47], w[57], w[71]); Ops::sort3(w[49], w[63], w[73]); Ops::sort3(w[55], w[67], w[81]);
    Ops::sort3(w[34], w[38], w[42]);
    // Layer 7
    Ops::sort3(w[47], w[49], w[55]); Ops::sort3(w[57], w[63], w[67]); w[38] = Ops::max2(w[38], w[79]);
    w[42] = Ops::max2(w[42], w[69]); w[71] = Ops::max2(w[71], w[15]); w[73] = Ops::max2(w[73], w[9]); w[81] = Ops::max2(w[81], w[4]);
    // Layer 8
    w[47] = Ops::max2(w[47], w[61]); w[49] = Ops::max2(w[49], w[53]); w[55] = Ops::max2(w[55], w[45]);
    w[57] = Ops::max2(w[57], w[36]); w[63] = Ops::max2(w[63], w[30]); w[67] = Ops::max2(w[67], w[22]); out_elems[1] = w[0];
    out_elems[2] = w[2]; out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11];
    out_elems[6] = w[13]; out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24];
    out_elems[10] = w[26]; out_elems[11] = w[32]; out_elems[12] = w[34]; out_elems[13] = w[38];
    out_elems[14] = w[42]; out_elems[15] = w[47]; out_elems[16] = w[49]; out_elems[17] = w[55];
    out_elems[18] = w[57]; out_elems[19] = w[63]; out_elems[20] = w[67]; out_elems[21] = w[71];
    out_elems[22] = w[73]; out_elems[23] = w[81];
}

// hyperbola_K24_sorted_top24_dpx3_D12: HyperbolaSortedTopK(24), H=84 (83 active wires), D=12, Sort3=67, Sort2=67, SM100_DPX=340, CDNA4_vmed3=275
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0339s, 443v/1613c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_sorted_topk_24_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[83];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 32u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u); w[4] = Ops::make(A[1] + B[1], 33u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u); w[10] = Ops::make(A[2] + B[1], 65u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u); w[16] = Ops::make(A[3] + B[1], 97u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u); w[19] = Ops::make(A[2] + B[2], 66u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 256u); w[22] = Ops::make(A[1] + B[4], 36u); w[23] = Ops::make(A[4] + B[1], 129u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 288u); w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 320u); w[28] = Ops::make(A[2] + B[3], 67u); w[29] = Ops::make(A[3] + B[2], 98u);
    w[30] = Ops::make(A[1] + B[5], 37u); w[31] = Ops::make(A[5] + B[1], 161u); w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 352u); w[34] = Ops::make(A[0] + B[12], 12u); w[35] = Ops::make(A[12] + B[0], 384u);
    w[36] = Ops::make(A[1] + B[6], 38u); w[37] = Ops::make(A[6] + B[1], 193u); w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 416u); w[40] = Ops::make(A[2] + B[4], 68u); w[41] = Ops::make(A[4] + B[2], 130u);
    w[42] = Ops::make(A[0] + B[14], 14u); w[43] = Ops::make(A[14] + B[0], 448u); w[44] = Ops::make(A[3] + B[3], 99u);
    w[45] = Ops::make(A[1] + B[7], 39u); w[46] = Ops::make(A[7] + B[1], 225u); w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 480u); w[49] = Ops::make(A[0] + B[16], 16u); w[50] = Ops::make(A[16] + B[0], 512u);
    w[51] = Ops::make(A[2] + B[5], 69u); w[52] = Ops::make(A[5] + B[2], 162u); w[53] = Ops::make(A[1] + B[8], 40u);
    w[54] = Ops::make(A[8] + B[1], 257u); w[55] = Ops::make(A[0] + B[17], 17u); w[56] = Ops::make(A[17] + B[0], 544u);
    w[57] = Ops::make(A[0] + B[18], 18u); w[58] = Ops::make(A[18] + B[0], 576u); w[59] = Ops::make(A[3] + B[4], 100u);
    w[60] = Ops::make(A[4] + B[3], 131u); w[61] = Ops::make(A[1] + B[9], 41u); w[62] = Ops::make(A[9] + B[1], 289u);
    w[63] = Ops::make(A[0] + B[19], 19u); w[64] = Ops::make(A[19] + B[0], 608u); w[65] = Ops::make(A[2] + B[6], 70u);
    w[66] = Ops::make(A[6] + B[2], 194u); w[67] = Ops::make(A[0] + B[20], 20u); w[68] = Ops::make(A[20] + B[0], 640u);
    w[69] = Ops::make(A[1] + B[10], 42u); w[70] = Ops::make(A[10] + B[1], 321u); w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 672u); w[73] = Ops::make(A[0] + B[22], 22u); w[74] = Ops::make(A[22] + B[0], 704u);
    w[75] = Ops::make(A[3] + B[5], 101u); w[76] = Ops::make(A[5] + B[3], 163u); w[77] = Ops::make(A[2] + B[7], 71u);
    w[78] = Ops::make(A[7] + B[2], 226u); w[79] = Ops::make(A[1] + B[11], 43u); w[80] = Ops::make(A[11] + B[1], 353u);
    w[81] = Ops::make(A[0] + B[23], 23u); w[82] = Ops::make(A[23] + B[0], 736u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[82]); w[2] = Ops::max2(w[2], w[74]); w[5] = Ops::max2(w[5], w[72]); w[7] = Ops::max2(w[7], w[68]);
    w[11] = Ops::max2(w[11], w[64]); w[13] = Ops::max2(w[13], w[58]); w[17] = Ops::max2(w[17], w[56]); w[20] = Ops::max2(w[20], w[50]);
    w[24] = Ops::max2(w[24], w[48]); w[26] = Ops::max2(w[26], w[43]); w[32] = Ops::max2(w[32], w[39]); w[34] = Ops::max2(w[34], w[35]);
    w[38] = Ops::max2(w[38], w[33]); w[42] = Ops::max2(w[42], w[27]); w[47] = Ops::max2(w[47], w[25]); w[49] = Ops::max2(w[49], w[21]);
    w[55] = Ops::max2(w[55], w[18]); w[57] = Ops::max2(w[57], w[14]); w[63] = Ops::max2(w[63], w[12]); w[67] = Ops::max2(w[67], w[8]);
    w[71] = Ops::max2(w[71], w[6]); w[73] = Ops::max2(w[73], w[3]); w[81] = Ops::max2(w[81], w[1]); w[36] = Ops::max2(w[36], w[80]);
    w[45] = Ops::max2(w[45], w[70]); w[53] = Ops::max2(w[53], w[62]); w[61] = Ops::max2(w[61], w[54]); w[69] = Ops::max2(w[69], w[46]);
    w[79] = Ops::max2(w[79], w[37]); Ops::sort2(w[15], w[31]); Ops::sort2(w[22], w[23]); Ops::sort2(w[30], w[16]);
    Ops::sort2(w[28], w[29]); Ops::sort3(w[40], w[44], w[52]); Ops::sort3(w[41], w[51], w[65]); Ops::maxmed3(w[59], w[60], w[66]);
    w[75] = Ops::max3(w[75], w[77], w[78]);
    // Layer 1
    Ops::sort2(w[13], w[47]); Ops::sort2(w[17], w[49]); Ops::sort2(w[20], w[55]); Ops::sort2(w[24], w[57]);
    Ops::sort3(w[0], w[26], w[63]); Ops::sort3(w[2], w[32], w[67]); Ops::sort3(w[5], w[34], w[71]); Ops::sort3(w[7], w[38], w[73]);
    Ops::sort3(w[11], w[42], w[81]); Ops::sort2(w[9], w[79]); Ops::sort2(w[36], w[10]); Ops::maxmed3(w[45], w[69], w[23]);
    w[60] = Ops::max2(w[60], w[76]); Ops::sort3(w[29], w[40], w[41]); Ops::maxmed3(w[44], w[65], w[75]);
    Ops::maxmed3(w[51], w[52], w[59]);
    // Layer 2
    Ops::sort2(w[0], w[7]); Ops::sort2(w[2], w[11]); Ops::sort3(w[13], w[24], w[34]); Ops::sort3(w[17], w[26], w[38]);
    Ops::sort3(w[20], w[32], w[42]); Ops::sort3(w[47], w[57], w[71]); Ops::sort3(w[49], w[63], w[73]); Ops::sort3(w[55], w[67], w[81]);
    Ops::sort2(w[9], w[30]); Ops::sort2(w[15], w[36]); Ops::maxmed3(w[53], w[79], w[16]); Ops::maxmed3(w[61], w[31], w[10]);
    Ops::sort3(w[41], w[44], w[51]); w[52] = Ops::max3(w[52], w[60], w[65]);
    // Layer 3
    Ops::sort2(w[0], w[2]); Ops::sort3(w[5], w[7], w[11]); Ops::sort3(w[13], w[17], w[20]); Ops::sort3(w[24], w[26], w[32]);
    Ops::sort3(w[34], w[38], w[42]); Ops::sort3(w[47], w[49], w[55]); Ops::sort3(w[57], w[63], w[67]); Ops::sort3(w[71], w[73], w[81]);
    Ops::sort2(w[9], w[15]); Ops::sort3(w[22], w[30], w[36]); Ops::sort3(w[45], w[53], w[61]); Ops::maxmed3(w[69], w[79], w[31]);
    // Layer 4
    w[49] = Ops::max2(w[49], w[52]); w[55] = Ops::max2(w[55], w[51]); w[57] = Ops::max2(w[57], w[44]);
    w[63] = Ops::max2(w[63], w[41]); w[67] = Ops::max2(w[67], w[40]); w[71] = Ops::max2(w[71], w[29]); w[73] = Ops::max2(w[73], w[28]);
    w[81] = Ops::max2(w[81], w[19]);
    // Layer 5
    Ops::sort2(w[24], w[57]); Ops::sort3(w[0], w[26], w[63]); Ops::sort3(w[2], w[32], w[67]); Ops::sort3(w[5], w[34], w[71]);
    Ops::sort3(w[7], w[38], w[73]); Ops::sort3(w[11], w[42], w[81]);
    // Layer 6
    Ops::sort3(w[13], w[24], w[34]); Ops::sort3(w[17], w[26], w[38]); Ops::sort3(w[20], w[32], w[42]);
    Ops::sort3(w[47], w[57], w[71]); Ops::sort3(w[49], w[63], w[73]); Ops::sort3(w[55], w[67], w[81]);
    // Layer 7
    Ops::sort3(w[13], w[17], w[20]); Ops::sort3(w[24], w[26], w[32]); Ops::sort3(w[34], w[38], w[42]);
    Ops::sort3(w[47], w[49], w[55]); Ops::sort3(w[57], w[63], w[67]); w[71] = Ops::max2(w[71], w[15]); w[73] = Ops::max2(w[73], w[9]);
    w[81] = Ops::max2(w[81], w[4]);
    // Layer 8
    w[38] = Ops::max2(w[38], w[79]); w[42] = Ops::max2(w[42], w[69]); w[47] = Ops::max2(w[47], w[61]);
    w[49] = Ops::max2(w[49], w[53]); w[55] = Ops::max2(w[55], w[45]); w[57] = Ops::max2(w[57], w[36]); w[63] = Ops::max2(w[63], w[30]);
    w[67] = Ops::max2(w[67], w[22]); Ops::sort3(w[5], w[34], w[71]);
    // Layer 9
    Ops::sort2(w[24], w[57]); Ops::sort3(w[0], w[26], w[63]); Ops::sort3(w[2], w[32], w[67]); Ops::sort3(w[7], w[38], w[73]);
    Ops::sort3(w[11], w[42], w[81]);
    // Layer 10
    Ops::sort3(w[13], w[24], w[34]); Ops::sort3(w[17], w[26], w[38]); Ops::sort3(w[20], w[32], w[42]);
    Ops::sort3(w[47], w[57], w[71]); Ops::sort3(w[49], w[63], w[73]); Ops::sort3(w[55], w[67], w[81]); Ops::sort3(w[5], w[7], w[11]);
    // Layer 11
    Ops::sort3(w[13], w[17], w[20]); Ops::sort3(w[24], w[26], w[32]); Ops::sort3(w[34], w[38], w[42]);
    Ops::sort3(w[47], w[49], w[55]); Ops::sort3(w[57], w[63], w[67]); Ops::sort3(w[71], w[73], w[81]); out_elems[1] = w[0];
    out_elems[2] = w[2]; out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11];
    out_elems[6] = w[13]; out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24];
    out_elems[10] = w[26]; out_elems[11] = w[32]; out_elems[12] = w[34]; out_elems[13] = w[38];
    out_elems[14] = w[42]; out_elems[15] = w[47]; out_elems[16] = w[49]; out_elems[17] = w[55];
    out_elems[18] = w[57]; out_elems[19] = w[63]; out_elems[20] = w[67]; out_elems[21] = w[71];
    out_elems[22] = w[73]; out_elems[23] = w[81];
}

// hyperbola_K64_top64_dpx3_D22: HyperbolaTopK(64), H=280 (279 active wires), D=22, Sort3=315, Sort2=375, SM100_DPX=1794, CDNA4_vmed3=1479
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (2.4972s, 1977v/7375c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_topk_64_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[279];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 64u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 128u); w[4] = Ops::make(A[1] + B[1], 65u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 192u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 256u);
    w[9] = Ops::make(A[1] + B[2], 66u); w[10] = Ops::make(A[2] + B[1], 129u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 320u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 384u);
    w[15] = Ops::make(A[1] + B[3], 67u); w[16] = Ops::make(A[3] + B[1], 193u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 448u); w[19] = Ops::make(A[2] + B[2], 130u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 512u); w[22] = Ops::make(A[1] + B[4], 68u); w[23] = Ops::make(A[4] + B[1], 257u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 576u); w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 640u); w[28] = Ops::make(A[2] + B[3], 131u); w[29] = Ops::make(A[3] + B[2], 194u);
    w[30] = Ops::make(A[1] + B[5], 69u); w[31] = Ops::make(A[5] + B[1], 321u); w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 704u); w[34] = Ops::make(A[0] + B[12], 12u); w[35] = Ops::make(A[12] + B[0], 768u);
    w[36] = Ops::make(A[1] + B[6], 70u); w[37] = Ops::make(A[6] + B[1], 385u); w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 832u); w[40] = Ops::make(A[2] + B[4], 132u); w[41] = Ops::make(A[4] + B[2], 258u);
    w[42] = Ops::make(A[0] + B[14], 14u); w[43] = Ops::make(A[14] + B[0], 896u); w[44] = Ops::make(A[3] + B[3], 195u);
    w[45] = Ops::make(A[1] + B[7], 71u); w[46] = Ops::make(A[7] + B[1], 449u); w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 960u); w[49] = Ops::make(A[0] + B[16], 16u); w[50] = Ops::make(A[16] + B[0], 1024u);
    w[51] = Ops::make(A[2] + B[5], 133u); w[52] = Ops::make(A[5] + B[2], 322u); w[53] = Ops::make(A[1] + B[8], 72u);
    w[54] = Ops::make(A[8] + B[1], 513u); w[55] = Ops::make(A[0] + B[17], 17u); w[56] = Ops::make(A[17] + B[0], 1088u);
    w[57] = Ops::make(A[0] + B[18], 18u); w[58] = Ops::make(A[18] + B[0], 1152u); w[59] = Ops::make(A[3] + B[4], 196u);
    w[60] = Ops::make(A[4] + B[3], 259u); w[61] = Ops::make(A[1] + B[9], 73u); w[62] = Ops::make(A[9] + B[1], 577u);
    w[63] = Ops::make(A[0] + B[19], 19u); w[64] = Ops::make(A[19] + B[0], 1216u); w[65] = Ops::make(A[2] + B[6], 134u);
    w[66] = Ops::make(A[6] + B[2], 386u); w[67] = Ops::make(A[0] + B[20], 20u); w[68] = Ops::make(A[20] + B[0], 1280u);
    w[69] = Ops::make(A[1] + B[10], 74u); w[70] = Ops::make(A[10] + B[1], 641u); w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 1344u); w[73] = Ops::make(A[0] + B[22], 22u); w[74] = Ops::make(A[22] + B[0], 1408u);
    w[75] = Ops::make(A[3] + B[5], 197u); w[76] = Ops::make(A[5] + B[3], 323u); w[77] = Ops::make(A[2] + B[7], 135u);
    w[78] = Ops::make(A[7] + B[2], 450u); w[79] = Ops::make(A[1] + B[11], 75u); w[80] = Ops::make(A[11] + B[1], 705u);
    w[81] = Ops::make(A[0] + B[23], 23u); w[82] = Ops::make(A[23] + B[0], 1472u); w[83] = Ops::make(A[4] + B[4], 260u);
    w[84] = Ops::make(A[0] + B[24], 24u); w[85] = Ops::make(A[24] + B[0], 1536u); w[86] = Ops::make(A[1] + B[12], 76u);
    w[87] = Ops::make(A[12] + B[1], 769u); w[88] = Ops::make(A[0] + B[25], 25u); w[89] = Ops::make(A[25] + B[0], 1600u);
    w[90] = Ops::make(A[2] + B[8], 136u); w[91] = Ops::make(A[8] + B[2], 514u); w[92] = Ops::make(A[0] + B[26], 26u);
    w[93] = Ops::make(A[26] + B[0], 1664u); w[94] = Ops::make(A[3] + B[6], 198u); w[95] = Ops::make(A[6] + B[3], 387u);
    w[96] = Ops::make(A[1] + B[13], 77u); w[97] = Ops::make(A[13] + B[1], 833u); w[98] = Ops::make(A[0] + B[27], 27u);
    w[99] = Ops::make(A[27] + B[0], 1728u); w[100] = Ops::make(A[0] + B[28], 28u); w[101] = Ops::make(A[28] + B[0], 1792u);
    w[102] = Ops::make(A[4] + B[5], 261u); w[103] = Ops::make(A[5] + B[4], 324u); w[104] = Ops::make(A[2] + B[9], 137u);
    w[105] = Ops::make(A[9] + B[2], 578u); w[106] = Ops::make(A[1] + B[14], 78u); w[107] = Ops::make(A[14] + B[1], 897u);
    w[108] = Ops::make(A[0] + B[29], 29u); w[109] = Ops::make(A[29] + B[0], 1856u); w[110] = Ops::make(A[0] + B[30], 30u);
    w[111] = Ops::make(A[30] + B[0], 1920u); w[112] = Ops::make(A[3] + B[7], 199u); w[113] = Ops::make(A[7] + B[3], 451u);
    w[114] = Ops::make(A[1] + B[15], 79u); w[115] = Ops::make(A[15] + B[1], 961u); w[116] = Ops::make(A[0] + B[31], 31u);
    w[117] = Ops::make(A[31] + B[0], 1984u); w[118] = Ops::make(A[2] + B[10], 138u); w[119] = Ops::make(A[10] + B[2], 642u);
    w[120] = Ops::make(A[0] + B[32], 32u); w[121] = Ops::make(A[32] + B[0], 2048u); w[122] = Ops::make(A[1] + B[16], 80u);
    w[123] = Ops::make(A[16] + B[1], 1025u); w[124] = Ops::make(A[0] + B[33], 33u); w[125] = Ops::make(A[33] + B[0], 2112u);
    w[126] = Ops::make(A[4] + B[6], 262u); w[127] = Ops::make(A[6] + B[4], 388u); w[128] = Ops::make(A[0] + B[34], 34u);
    w[129] = Ops::make(A[34] + B[0], 2176u); w[130] = Ops::make(A[5] + B[5], 325u); w[131] = Ops::make(A[3] + B[8], 200u);
    w[132] = Ops::make(A[8] + B[3], 515u); w[133] = Ops::make(A[2] + B[11], 139u); w[134] = Ops::make(A[11] + B[2], 706u);
    w[135] = Ops::make(A[1] + B[17], 81u); w[136] = Ops::make(A[17] + B[1], 1089u); w[137] = Ops::make(A[0] + B[35], 35u);
    w[138] = Ops::make(A[35] + B[0], 2240u); w[139] = Ops::make(A[0] + B[36], 36u); w[140] = Ops::make(A[36] + B[0], 2304u);
    w[141] = Ops::make(A[1] + B[18], 82u); w[142] = Ops::make(A[18] + B[1], 1153u); w[143] = Ops::make(A[0] + B[37], 37u);
    w[144] = Ops::make(A[37] + B[0], 2368u); w[145] = Ops::make(A[2] + B[12], 140u); w[146] = Ops::make(A[12] + B[2], 770u);
    w[147] = Ops::make(A[0] + B[38], 38u); w[148] = Ops::make(A[38] + B[0], 2432u); w[149] = Ops::make(A[4] + B[7], 263u);
    w[150] = Ops::make(A[7] + B[4], 452u); w[151] = Ops::make(A[3] + B[9], 201u); w[152] = Ops::make(A[9] + B[3], 579u);
    w[153] = Ops::make(A[1] + B[19], 83u); w[154] = Ops::make(A[19] + B[1], 1217u); w[155] = Ops::make(A[0] + B[39], 39u);
    w[156] = Ops::make(A[39] + B[0], 2496u); w[157] = Ops::make(A[0] + B[40], 40u); w[158] = Ops::make(A[40] + B[0], 2560u);
    w[159] = Ops::make(A[5] + B[6], 326u); w[160] = Ops::make(A[6] + B[5], 389u); w[161] = Ops::make(A[2] + B[13], 141u);
    w[162] = Ops::make(A[13] + B[2], 834u); w[163] = Ops::make(A[1] + B[20], 84u); w[164] = Ops::make(A[20] + B[1], 1281u);
    w[165] = Ops::make(A[0] + B[41], 41u); w[166] = Ops::make(A[41] + B[0], 2624u); w[167] = Ops::make(A[0] + B[42], 42u);
    w[168] = Ops::make(A[42] + B[0], 2688u); w[169] = Ops::make(A[3] + B[10], 202u); w[170] = Ops::make(A[10] + B[3], 643u);
    w[171] = Ops::make(A[1] + B[21], 85u); w[172] = Ops::make(A[21] + B[1], 1345u); w[173] = Ops::make(A[0] + B[43], 43u);
    w[174] = Ops::make(A[43] + B[0], 2752u); w[175] = Ops::make(A[4] + B[8], 264u); w[176] = Ops::make(A[8] + B[4], 516u);
    w[177] = Ops::make(A[2] + B[14], 142u); w[178] = Ops::make(A[14] + B[2], 898u); w[179] = Ops::make(A[0] + B[44], 44u);
    w[180] = Ops::make(A[44] + B[0], 2816u); w[181] = Ops::make(A[1] + B[22], 86u); w[182] = Ops::make(A[22] + B[1], 1409u);
    w[183] = Ops::make(A[0] + B[45], 45u); w[184] = Ops::make(A[45] + B[0], 2880u); w[185] = Ops::make(A[0] + B[46], 46u);
    w[186] = Ops::make(A[46] + B[0], 2944u); w[187] = Ops::make(A[5] + B[7], 327u); w[188] = Ops::make(A[7] + B[5], 453u);
    w[189] = Ops::make(A[3] + B[11], 203u); w[190] = Ops::make(A[11] + B[3], 707u); w[191] = Ops::make(A[2] + B[15], 143u);
    w[192] = Ops::make(A[15] + B[2], 962u); w[193] = Ops::make(A[1] + B[23], 87u); w[194] = Ops::make(A[23] + B[1], 1473u);
    w[195] = Ops::make(A[0] + B[47], 47u); w[196] = Ops::make(A[47] + B[0], 3008u); w[197] = Ops::make(A[6] + B[6], 390u);
    w[198] = Ops::make(A[0] + B[48], 48u); w[199] = Ops::make(A[48] + B[0], 3072u); w[200] = Ops::make(A[4] + B[9], 265u);
    w[201] = Ops::make(A[9] + B[4], 580u); w[202] = Ops::make(A[1] + B[24], 88u); w[203] = Ops::make(A[24] + B[1], 1537u);
    w[204] = Ops::make(A[0] + B[49], 49u); w[205] = Ops::make(A[49] + B[0], 3136u); w[206] = Ops::make(A[2] + B[16], 144u);
    w[207] = Ops::make(A[16] + B[2], 1026u); w[208] = Ops::make(A[0] + B[50], 50u); w[209] = Ops::make(A[50] + B[0], 3200u);
    w[210] = Ops::make(A[3] + B[12], 204u); w[211] = Ops::make(A[12] + B[3], 771u); w[212] = Ops::make(A[1] + B[25], 89u);
    w[213] = Ops::make(A[25] + B[1], 1601u); w[214] = Ops::make(A[0] + B[51], 51u); w[215] = Ops::make(A[51] + B[0], 3264u);
    w[216] = Ops::make(A[0] + B[52], 52u); w[217] = Ops::make(A[52] + B[0], 3328u); w[218] = Ops::make(A[5] + B[8], 328u);
    w[219] = Ops::make(A[8] + B[5], 517u); w[220] = Ops::make(A[2] + B[17], 145u); w[221] = Ops::make(A[17] + B[2], 1090u);
    w[222] = Ops::make(A[1] + B[26], 90u); w[223] = Ops::make(A[26] + B[1], 1665u); w[224] = Ops::make(A[0] + B[53], 53u);
    w[225] = Ops::make(A[53] + B[0], 3392u); w[226] = Ops::make(A[4] + B[10], 266u); w[227] = Ops::make(A[10] + B[4], 644u);
    w[228] = Ops::make(A[0] + B[54], 54u); w[229] = Ops::make(A[54] + B[0], 3456u); w[230] = Ops::make(A[6] + B[7], 391u);
    w[231] = Ops::make(A[7] + B[6], 454u); w[232] = Ops::make(A[3] + B[13], 205u); w[233] = Ops::make(A[13] + B[3], 835u);
    w[234] = Ops::make(A[1] + B[27], 91u); w[235] = Ops::make(A[27] + B[1], 1729u); w[236] = Ops::make(A[0] + B[55], 55u);
    w[237] = Ops::make(A[55] + B[0], 3520u); w[238] = Ops::make(A[2] + B[18], 146u); w[239] = Ops::make(A[18] + B[2], 1154u);
    w[240] = Ops::make(A[0] + B[56], 56u); w[241] = Ops::make(A[56] + B[0], 3584u); w[242] = Ops::make(A[1] + B[28], 92u);
    w[243] = Ops::make(A[28] + B[1], 1793u); w[244] = Ops::make(A[0] + B[57], 57u); w[245] = Ops::make(A[57] + B[0], 3648u);
    w[246] = Ops::make(A[0] + B[58], 58u); w[247] = Ops::make(A[58] + B[0], 3712u); w[248] = Ops::make(A[5] + B[9], 329u);
    w[249] = Ops::make(A[9] + B[5], 581u); w[250] = Ops::make(A[4] + B[11], 267u); w[251] = Ops::make(A[11] + B[4], 708u);
    w[252] = Ops::make(A[3] + B[14], 206u); w[253] = Ops::make(A[14] + B[3], 899u); w[254] = Ops::make(A[2] + B[19], 147u);
    w[255] = Ops::make(A[19] + B[2], 1218u); w[256] = Ops::make(A[1] + B[29], 93u); w[257] = Ops::make(A[29] + B[1], 1857u);
    w[258] = Ops::make(A[0] + B[59], 59u); w[259] = Ops::make(A[59] + B[0], 3776u); w[260] = Ops::make(A[0] + B[60], 60u);
    w[261] = Ops::make(A[60] + B[0], 3840u); w[262] = Ops::make(A[1] + B[30], 94u); w[263] = Ops::make(A[30] + B[1], 1921u);
    w[264] = Ops::make(A[0] + B[61], 61u); w[265] = Ops::make(A[61] + B[0], 3904u); w[266] = Ops::make(A[6] + B[8], 392u);
    w[267] = Ops::make(A[8] + B[6], 518u); w[268] = Ops::make(A[2] + B[20], 148u); w[269] = Ops::make(A[20] + B[2], 1282u);
    w[270] = Ops::make(A[0] + B[62], 62u); w[271] = Ops::make(A[62] + B[0], 3968u); w[272] = Ops::make(A[7] + B[7], 455u);
    w[273] = Ops::make(A[3] + B[15], 207u); w[274] = Ops::make(A[15] + B[3], 963u); w[275] = Ops::make(A[1] + B[31], 95u);
    w[276] = Ops::make(A[31] + B[1], 1985u); w[277] = Ops::make(A[0] + B[63], 63u); w[278] = Ops::make(A[63] + B[0], 4032u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[278]); w[2] = Ops::max2(w[2], w[271]); w[5] = Ops::max2(w[5], w[265]); w[7] = Ops::max2(w[7], w[261]);
    w[11] = Ops::max2(w[11], w[259]); w[13] = Ops::max2(w[13], w[247]); w[17] = Ops::max2(w[17], w[245]);
    w[20] = Ops::max2(w[20], w[241]); w[24] = Ops::max2(w[24], w[237]); w[26] = Ops::max2(w[26], w[229]);
    w[32] = Ops::max2(w[32], w[225]); w[34] = Ops::max2(w[34], w[217]); w[38] = Ops::max2(w[38], w[215]);
    w[42] = Ops::max2(w[42], w[209]); w[47] = Ops::max2(w[47], w[205]); w[49] = Ops::max2(w[49], w[199]);
    w[55] = Ops::max2(w[55], w[196]); w[57] = Ops::max2(w[57], w[186]); w[63] = Ops::max2(w[63], w[184]);
    w[67] = Ops::max2(w[67], w[180]); w[71] = Ops::max2(w[71], w[174]); w[73] = Ops::max2(w[73], w[168]);
    w[81] = Ops::max2(w[81], w[166]); w[84] = Ops::max2(w[84], w[158]); w[88] = Ops::max2(w[88], w[156]);
    w[92] = Ops::max2(w[92], w[148]); w[98] = Ops::max2(w[98], w[144]); w[100] = Ops::max2(w[100], w[140]);
    w[108] = Ops::max2(w[108], w[138]); w[110] = Ops::max2(w[110], w[129]); w[116] = Ops::max2(w[116], w[125]);
    w[120] = Ops::max2(w[120], w[121]); w[124] = Ops::max2(w[124], w[117]); w[128] = Ops::max2(w[128], w[111]);
    w[137] = Ops::max2(w[137], w[109]); w[139] = Ops::max2(w[139], w[101]); w[143] = Ops::max2(w[143], w[99]);
    w[147] = Ops::max2(w[147], w[93]); w[155] = Ops::max2(w[155], w[89]); w[157] = Ops::max2(w[157], w[85]);
    w[165] = Ops::max2(w[165], w[82]); w[167] = Ops::max2(w[167], w[74]); w[173] = Ops::max2(w[173], w[72]);
    w[179] = Ops::max2(w[179], w[68]); w[183] = Ops::max2(w[183], w[64]); w[185] = Ops::max2(w[185], w[58]);
    w[195] = Ops::max2(w[195], w[56]); w[198] = Ops::max2(w[198], w[50]); w[204] = Ops::max2(w[204], w[48]);
    w[208] = Ops::max2(w[208], w[43]); w[214] = Ops::max2(w[214], w[39]); w[216] = Ops::max2(w[216], w[35]);
    w[224] = Ops::max2(w[224], w[33]); w[228] = Ops::max2(w[228], w[27]); w[236] = Ops::max2(w[236], w[25]);
    w[240] = Ops::max2(w[240], w[21]); w[244] = Ops::max2(w[244], w[18]); w[246] = Ops::max2(w[246], w[14]);
    w[258] = Ops::max2(w[258], w[12]); w[260] = Ops::max2(w[260], w[8]); w[264] = Ops::max2(w[264], w[6]);
    w[270] = Ops::max2(w[270], w[3]); w[277] = Ops::max2(w[277], w[1]); w[163] = Ops::max2(w[163], w[276]);
    w[171] = Ops::max2(w[171], w[263]); w[181] = Ops::max2(w[181], w[257]); w[193] = Ops::max2(w[193], w[243]);
    w[202] = Ops::max2(w[202], w[235]); w[212] = Ops::max2(w[212], w[223]); w[222] = Ops::max2(w[222], w[213]);
    w[234] = Ops::max2(w[234], w[203]); w[242] = Ops::max2(w[242], w[194]); w[256] = Ops::max2(w[256], w[182]);
    w[262] = Ops::max2(w[262], w[172]); w[275] = Ops::max2(w[275], w[164]); Ops::sort2(w[30], w[154]); Ops::sort2(w[36], w[142]);
    Ops::sort2(w[45], w[136]); Ops::sort2(w[53], w[123]); Ops::sort2(w[61], w[115]); Ops::sort2(w[69], w[107]);
    Ops::sort2(w[79], w[97]); Ops::sort2(w[86], w[87]); Ops::sort2(w[96], w[80]); Ops::sort2(w[106], w[70]);
    Ops::sort2(w[114], w[62]); Ops::sort2(w[122], w[54]); Ops::sort2(w[135], w[46]); Ops::sort2(w[141], w[37]);
    Ops::sort2(w[153], w[31]); w[268] = Ops::max2(w[268], w[269]); Ops::sort2(w[28], w[255]); Ops::sort2(w[40], w[239]);
    Ops::sort2(w[51], w[221]); Ops::sort2(w[65], w[207]); Ops::sort2(w[77], w[192]); Ops::sort2(w[90], w[178]);
    Ops::sort2(w[104], w[162]); Ops::sort2(w[118], w[146]); Ops::sort2(w[133], w[134]); Ops::sort2(w[145], w[119]);
    Ops::sort2(w[161], w[105]); Ops::sort2(w[177], w[91]); Ops::sort2(w[191], w[78]); Ops::sort2(w[206], w[66]);
    Ops::sort2(w[220], w[52]); Ops::sort2(w[238], w[41]); Ops::sort2(w[254], w[29]); Ops::sort2(w[169], w[211]);
    Ops::sort2(w[189], w[190]); Ops::sort2(w[210], w[170]); Ops::sort3(w[59], w[232], w[152]); Ops::sort3(w[75], w[252], w[132]);
    Ops::sort3(w[94], w[273], w[113]); Ops::sort3(w[112], w[274], w[95]); Ops::sort3(w[131], w[253], w[76]);
    Ops::sort3(w[151], w[233], w[60]); Ops::sort2(w[102], w[201]); Ops::sort2(w[126], w[176]); Ops::sort2(w[149], w[150]);
    Ops::sort2(w[175], w[127]); Ops::sort2(w[200], w[103]); Ops::sort2(w[218], w[219]); Ops::sort3(w[159], w[248], w[188]);
    Ops::sort3(w[187], w[249], w[160]); w[266] = Ops::max2(w[266], w[267]);
    // Layer 1
    Ops::sort2(w[26], w[143]); Ops::sort2(w[32], w[147]); Ops::sort2(w[34], w[155]); Ops::sort2(w[38], w[157]);
    Ops::sort2(w[42], w[165]); Ops::sort2(w[47], w[167]); Ops::sort2(w[49], w[173]); Ops::sort2(w[55], w[179]);
    Ops::sort2(w[57], w[183]); Ops::sort2(w[63], w[185]); Ops::sort2(w[67], w[195]); Ops::sort2(w[71], w[198]);
    Ops::sort2(w[73], w[204]); Ops::sort2(w[81], w[208]); Ops::sort2(w[84], w[214]); Ops::sort2(w[88], w[216]);
    Ops::sort2(w[92], w[224]); Ops::sort2(w[98], w[228]); Ops::sort3(w[0], w[100], w[236]); Ops::sort3(w[2], w[108], w[240]);
    Ops::sort3(w[5], w[110], w[244]); Ops::sort3(w[7], w[116], w[246]); Ops::sort3(w[11], w[120], w[258]);
    Ops::sort3(w[13], w[124], w[260]); Ops::sort3(w[17], w[128], w[264]); Ops::sort3(w[20], w[137], w[270]);
    Ops::sort3(w[24], w[139], w[277]); Ops::sort2(w[9], w[256]); Ops::sort2(w[15], w[262]); Ops::sort2(w[22], w[275]);
    Ops::sort2(w[163], w[23]); Ops::sort2(w[171], w[16]); Ops::sort2(w[181], w[10]); Ops::sort2(w[30], w[106]);
    Ops::sort2(w[36], w[114]); Ops::sort2(w[45], w[122]); Ops::sort2(w[53], w[135]); Ops::sort2(w[61], w[141]);
    Ops::sort2(w[69], w[153]); Ops::sort3(w[193], w[154], w[70]); Ops::sort3(w[202], w[142], w[62]); Ops::sort3(w[212], w[136], w[54]);
    Ops::sort3(w[222], w[123], w[46]); Ops::sort3(w[234], w[115], w[37]); Ops::sort3(w[242], w[107], w[31]); Ops::sort2(w[28], w[145]);
    Ops::sort2(w[40], w[161]); Ops::sort2(w[51], w[177]); Ops::sort2(w[65], w[191]); Ops::sort2(w[77], w[206]);
    Ops::sort2(w[90], w[220]); Ops::sort2(w[104], w[238]); Ops::sort2(w[118], w[254]); Ops::sort2(w[268], w[134]);
    Ops::sort2(w[255], w[119]); Ops::sort2(w[239], w[105]); Ops::sort2(w[221], w[91]); Ops::sort2(w[207], w[78]);
    Ops::sort2(w[192], w[66]); Ops::sort2(w[178], w[52]); Ops::sort2(w[162], w[41]); Ops::sort2(w[146], w[29]);
    Ops::sort2(w[59], w[112]); Ops::sort2(w[75], w[131]); Ops::sort2(w[94], w[151]); Ops::sort3(w[169], w[232], w[274]);
    Ops::sort3(w[189], w[252], w[253]); Ops::sort3(w[210], w[273], w[233]); Ops::sort3(w[211], w[152], w[95]);
    Ops::sort3(w[190], w[132], w[76]); Ops::sort3(w[170], w[113], w[60]); Ops::sort2(w[102], w[175]); Ops::sort2(w[126], w[200]);
    Ops::sort3(w[226], w[227], w[150]); Ops::sort3(w[250], w[201], w[127]); Ops::sort3(w[251], w[176], w[103]);
    Ops::sort2(w[159], w[187]); Ops::sort3(w[218], w[248], w[249]); Ops::sort3(w[219], w[188], w[160]);
    Ops::sort3(w[230], w[266], w[231]);
    // Layer 2
    Ops::sort3(w[26], w[63], w[100]); Ops::sort3(w[32], w[67], w[108]); Ops::sort3(w[34], w[71], w[110]);
    Ops::sort3(w[38], w[73], w[116]); Ops::sort3(w[42], w[81], w[120]); Ops::sort3(w[47], w[84], w[124]);
    Ops::sort3(w[49], w[88], w[128]); Ops::sort3(w[55], w[92], w[137]); Ops::sort3(w[57], w[98], w[139]);
    Ops::sort3(w[143], w[185], w[236]); Ops::sort3(w[147], w[195], w[240]); Ops::sort3(w[155], w[198], w[244]);
    Ops::sort3(w[157], w[204], w[246]); Ops::sort3(w[165], w[208], w[258]); Ops::sort3(w[167], w[214], w[260]);
    Ops::sort3(w[173], w[216], w[264]); Ops::sort3(w[179], w[224], w[270]); Ops::sort3(w[183], w[228], w[277]);
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]); Ops::sort3(w[9], w[79], w[163]);
    Ops::sort3(w[15], w[86], w[171]); Ops::sort3(w[22], w[96], w[181]); Ops::sort3(w[256], w[97], w[23]);
    Ops::sort3(w[262], w[87], w[16]); Ops::sort3(w[275], w[80], w[10]); Ops::sort2(w[51], w[90]); Ops::sort3(w[28], w[65], w[104]);
    Ops::sort3(w[40], w[77], w[118]); Ops::sort3(w[133], w[177], w[220]); Ops::sort3(w[145], w[191], w[238]);
    Ops::sort3(w[161], w[206], w[254]); Ops::sort3(w[268], w[221], w[178]); Ops::sort3(w[255], w[207], w[162]);
    Ops::sort3(w[239], w[192], w[146]); Ops::sort3(w[134], w[91], w[52]); Ops::sort3(w[119], w[78], w[41]);
    Ops::sort3(w[105], w[66], w[29]); Ops::sort3(w[59], w[75], w[94]); Ops::sort3(w[112], w[131], w[151]);
    Ops::sort3(w[169], w[189], w[210]); Ops::sort3(w[232], w[252], w[273]); Ops::sort3(w[274], w[253], w[233]);
    Ops::sort3(w[211], w[190], w[170]); Ops::sort3(w[152], w[132], w[113]); Ops::sort3(w[95], w[76], w[60]);
    Ops::sort2(w[102], w[126]); Ops::sort3(w[149], w[175], w[200]); Ops::sort3(w[226], w[250], w[251]);
    Ops::sort3(w[227], w[201], w[176]); Ops::sort3(w[150], w[127], w[103]); w[231] = Ops::max2(w[231], w[272]);
    Ops::sort2(w[197], w[266]);
    // Layer 3
    Ops::sort3(w[26], w[38], w[49]); Ops::sort3(w[32], w[42], w[55]); Ops::sort3(w[34], w[47], w[57]);
    Ops::sort3(w[63], w[73], w[88]); Ops::sort3(w[67], w[81], w[92]); Ops::sort3(w[71], w[84], w[98]);
    Ops::sort3(w[100], w[116], w[128]); Ops::sort3(w[108], w[120], w[137]); Ops::sort3(w[110], w[124], w[139]);
    Ops::sort3(w[143], w[157], w[173]); Ops::sort3(w[147], w[165], w[179]); Ops::sort3(w[155], w[167], w[183]);
    Ops::sort3(w[185], w[204], w[216]); Ops::sort3(w[195], w[208], w[224]); Ops::sort3(w[198], w[214], w[228]);
    Ops::sort3(w[236], w[246], w[264]); Ops::sort3(w[240], w[258], w[270]); Ops::sort3(w[244], w[260], w[277]);
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]); Ops::sort3(w[30], w[53], w[79]);
    Ops::sort3(w[36], w[61], w[86]); Ops::sort3(w[45], w[69], w[96]); Ops::sort3(w[106], w[135], w[163]);
    Ops::sort3(w[114], w[141], w[171]); Ops::sort3(w[122], w[153], w[181]); Ops::sort3(w[193], w[222], w[256]);
    Ops::sort3(w[202], w[234], w[262]); Ops::sort3(w[212], w[242], w[275]); Ops::sort3(w[154], w[123], w[97]);
    Ops::sort3(w[142], w[115], w[87]); Ops::sort3(w[136], w[107], w[80]); Ops::sort3(w[70], w[46], w[23]);
    Ops::sort3(w[62], w[37], w[16]); Ops::sort3(w[54], w[31], w[10]); Ops::sort3(w[9], w[15], w[22]); Ops::sort2(w[28], w[40]);
    Ops::sort3(w[51], w[65], w[77]); Ops::sort3(w[90], w[104], w[118]); Ops::sort3(w[133], w[145], w[161]);
    Ops::sort3(w[177], w[191], w[206]); Ops::sort3(w[220], w[238], w[254]); Ops::sort3(w[268], w[255], w[239]);
    Ops::sort3(w[221], w[207], w[192]); Ops::sort3(w[178], w[162], w[146]); Ops::sort3(w[134], w[119], w[105]);
    Ops::sort3(w[91], w[78], w[66]); Ops::sort3(w[52], w[41], w[29]); Ops::sort2(w[230], w[231]);
    // Layer 4
    Ops::sort3(w[26], w[32], w[34]); Ops::sort3(w[38], w[42], w[47]); Ops::sort3(w[49], w[55], w[57]);
    Ops::sort3(w[63], w[67], w[71]); Ops::sort3(w[73], w[81], w[84]); Ops::sort3(w[88], w[92], w[98]);
    Ops::sort3(w[100], w[108], w[110]); Ops::sort3(w[116], w[120], w[124]); Ops::sort3(w[128], w[137], w[139]);
    Ops::sort3(w[143], w[147], w[155]); Ops::sort3(w[157], w[165], w[167]); Ops::sort3(w[173], w[179], w[183]);
    Ops::sort3(w[185], w[195], w[198]); Ops::sort3(w[204], w[208], w[214]); Ops::sort3(w[216], w[224], w[228]);
    Ops::sort3(w[236], w[240], w[244]); Ops::sort3(w[246], w[258], w[260]); Ops::sort3(w[264], w[270], w[277]);
    Ops::sort3(w[30], w[36], w[45]); Ops::sort3(w[53], w[61], w[69]); Ops::sort3(w[79], w[86], w[96]);
    Ops::sort3(w[106], w[114], w[122]); Ops::sort3(w[135], w[141], w[153]); Ops::sort3(w[163], w[171], w[181]);
    Ops::sort3(w[193], w[202], w[212]); Ops::sort3(w[222], w[234], w[242]); Ops::sort3(w[256], w[262], w[275]);
    Ops::sort3(w[154], w[142], w[136]); Ops::sort3(w[123], w[115], w[107]); Ops::sort3(w[97], w[87], w[80]);
    Ops::sort3(w[70], w[62], w[54]); Ops::sort3(w[46], w[37], w[31]); Ops::sort3(w[23], w[16], w[10]); Ops::sort2(w[197], w[230]);
    Ops::sort2(w[266], w[231]);
    // Layer 5
    w[249] = Ops::max2(w[249], w[231]); w[219] = Ops::max2(w[219], w[266]); w[188] = Ops::max2(w[188], w[230]);
    w[160] = Ops::max2(w[160], w[197]); Ops::sort2(w[26], w[143]); Ops::sort2(w[32], w[147]); w[106] = Ops::max2(w[106], w[29]);
    w[114] = Ops::max2(w[114], w[41]); w[122] = Ops::max2(w[122], w[52]); w[135] = Ops::max2(w[135], w[66]);
    w[141] = Ops::max2(w[141], w[78]); w[153] = Ops::max2(w[153], w[91]); w[163] = Ops::max2(w[163], w[105]);
    w[171] = Ops::max2(w[171], w[119]); w[181] = Ops::max2(w[181], w[134]); w[193] = Ops::max2(w[193], w[146]);
    w[202] = Ops::max2(w[202], w[162]); w[212] = Ops::max2(w[212], w[178]); w[222] = Ops::max2(w[222], w[192]);
    w[234] = Ops::max2(w[234], w[207]); w[242] = Ops::max2(w[242], w[221]); w[256] = Ops::max2(w[256], w[239]);
    w[262] = Ops::max2(w[262], w[255]); w[275] = Ops::max2(w[275], w[268]); w[154] = Ops::max2(w[154], w[254]);
    w[142] = Ops::max2(w[142], w[238]); w[136] = Ops::max2(w[136], w[220]); w[123] = Ops::max2(w[123], w[206]);
    w[115] = Ops::max2(w[115], w[191]); w[107] = Ops::max2(w[107], w[177]); w[97] = Ops::max2(w[97], w[161]);
    w[87] = Ops::max2(w[87], w[145]); w[80] = Ops::max2(w[80], w[133]); w[70] = Ops::max2(w[70], w[118]);
    w[62] = Ops::max2(w[62], w[104]); w[54] = Ops::max2(w[54], w[90]); w[46] = Ops::max2(w[46], w[77]);
    w[37] = Ops::max2(w[37], w[65]); w[31] = Ops::max2(w[31], w[51]); w[23] = Ops::max2(w[23], w[40]); w[16] = Ops::max2(w[16], w[28]);
    w[10] = Ops::max2(w[10], w[19]);
    // Layer 6
    Ops::sort3(w[130], w[218], w[219]); Ops::sort3(w[159], w[248], w[188]); Ops::sort3(w[187], w[249], w[160]);
    Ops::sort2(w[9], w[256]); Ops::sort2(w[15], w[262]); Ops::sort2(w[22], w[275]); Ops::sort2(w[30], w[154]);
    Ops::sort2(w[36], w[142]); Ops::sort2(w[45], w[136]); Ops::sort2(w[53], w[123]); Ops::sort2(w[61], w[115]);
    Ops::sort2(w[69], w[107]); Ops::sort2(w[79], w[97]); Ops::sort2(w[86], w[87]); Ops::sort2(w[96], w[80]);
    Ops::sort2(w[106], w[70]); Ops::sort2(w[114], w[62]); Ops::sort2(w[122], w[54]); Ops::sort2(w[135], w[46]);
    Ops::sort2(w[141], w[37]); Ops::sort2(w[153], w[31]); Ops::sort2(w[163], w[23]); Ops::sort2(w[171], w[16]);
    Ops::sort2(w[181], w[10]);
    // Layer 7
    Ops::sort3(w[130], w[159], w[187]); Ops::sort3(w[218], w[248], w[249]); Ops::sort3(w[219], w[188], w[160]);
    Ops::sort2(w[30], w[106]); Ops::sort2(w[36], w[114]); Ops::sort2(w[45], w[122]); Ops::sort2(w[53], w[135]);
    Ops::sort2(w[61], w[141]); Ops::sort2(w[69], w[153]); Ops::sort3(w[9], w[79], w[163]); Ops::sort3(w[15], w[86], w[171]);
    Ops::sort3(w[22], w[96], w[181]); Ops::sort3(w[193], w[154], w[70]); Ops::sort3(w[202], w[142], w[62]);
    Ops::sort3(w[212], w[136], w[54]); Ops::sort3(w[222], w[123], w[46]); Ops::sort3(w[234], w[115], w[37]);
    Ops::sort3(w[242], w[107], w[31]); Ops::sort3(w[256], w[97], w[23]); Ops::sort3(w[262], w[87], w[16]);
    Ops::sort3(w[275], w[80], w[10]);
    // Layer 8
    w[250] = Ops::max2(w[250], w[160]); w[251] = Ops::max2(w[251], w[188]); w[227] = Ops::max2(w[227], w[219]);
    w[201] = Ops::max2(w[201], w[249]); w[176] = Ops::max2(w[176], w[248]); w[150] = Ops::max2(w[150], w[218]);
    w[127] = Ops::max2(w[127], w[187]); w[103] = Ops::max2(w[103], w[159]); Ops::sort2(w[226], w[130]);
    Ops::sort3(w[30], w[53], w[79]); Ops::sort3(w[36], w[61], w[86]); Ops::sort3(w[45], w[69], w[96]);
    Ops::sort3(w[106], w[135], w[163]); Ops::sort3(w[114], w[141], w[171]); Ops::sort3(w[122], w[153], w[181]);
    Ops::sort3(w[193], w[222], w[256]); Ops::sort3(w[202], w[234], w[262]); Ops::sort3(w[212], w[242], w[275]);
    Ops::sort3(w[154], w[123], w[97]); Ops::sort3(w[142], w[115], w[87]); Ops::sort3(w[136], w[107], w[80]);
    Ops::sort3(w[70], w[46], w[23]); Ops::sort3(w[62], w[37], w[16]); Ops::sort3(w[54], w[31], w[10]); Ops::sort3(w[9], w[15], w[22]);
    // Layer 9
    Ops::sort2(w[83], w[227]); Ops::sort2(w[102], w[201]); Ops::sort2(w[126], w[176]); Ops::sort2(w[149], w[150]);
    Ops::sort2(w[175], w[127]); Ops::sort2(w[200], w[103]); Ops::sort3(w[30], w[36], w[45]); Ops::sort3(w[53], w[61], w[69]);
    Ops::sort3(w[79], w[86], w[96]); Ops::sort3(w[106], w[114], w[122]); Ops::sort3(w[135], w[141], w[153]);
    Ops::sort3(w[163], w[171], w[181]); Ops::sort3(w[193], w[202], w[212]); Ops::sort3(w[222], w[234], w[242]);
    Ops::sort3(w[256], w[262], w[275]); Ops::sort3(w[154], w[142], w[136]); Ops::sort3(w[123], w[115], w[107]);
    Ops::sort3(w[97], w[87], w[80]); Ops::sort3(w[70], w[62], w[54]); Ops::sort3(w[46], w[37], w[31]); Ops::sort3(w[23], w[16], w[10]);
    // Layer 10
    Ops::sort2(w[102], w[175]); Ops::sort2(w[126], w[200]); Ops::sort3(w[83], w[149], w[226]); Ops::sort3(w[250], w[201], w[127]);
    Ops::sort3(w[251], w[176], w[103]); Ops::sort3(w[227], w[150], w[130]);
    // Layer 11
    Ops::sort3(w[102], w[126], w[149]); Ops::sort3(w[175], w[200], w[226]); Ops::sort3(w[250], w[251], w[227]);
    Ops::sort3(w[201], w[176], w[150]); Ops::sort3(w[127], w[103], w[130]); w[60] = Ops::max2(w[60], w[83]);
    // Layer 12
    w[210] = Ops::max2(w[210], w[130]); w[232] = Ops::max2(w[232], w[103]); w[252] = Ops::max2(w[252], w[127]);
    w[273] = Ops::max2(w[273], w[150]); w[274] = Ops::max2(w[274], w[176]); w[253] = Ops::max2(w[253], w[201]);
    w[233] = Ops::max2(w[233], w[227]); w[211] = Ops::max2(w[211], w[251]); w[190] = Ops::max2(w[190], w[250]);
    w[170] = Ops::max2(w[170], w[226]); w[152] = Ops::max2(w[152], w[200]); w[132] = Ops::max2(w[132], w[175]);
    w[113] = Ops::max2(w[113], w[149]); w[95] = Ops::max2(w[95], w[126]); w[76] = Ops::max2(w[76], w[102]);
    // Layer 13
    Ops::sort2(w[169], w[211]); Ops::sort2(w[189], w[190]); Ops::sort3(w[44], w[210], w[170]); Ops::sort3(w[59], w[232], w[152]);
    Ops::sort3(w[75], w[252], w[132]); Ops::sort3(w[94], w[273], w[113]); Ops::sort3(w[112], w[274], w[95]);
    Ops::sort3(w[131], w[253], w[76]); Ops::sort3(w[151], w[233], w[60]);
    // Layer 14
    Ops::sort2(w[59], w[112]); Ops::sort2(w[75], w[131]); Ops::sort3(w[44], w[94], w[151]); Ops::sort3(w[169], w[232], w[274]);
    Ops::sort3(w[189], w[252], w[253]); Ops::sort3(w[210], w[273], w[233]); Ops::sort3(w[211], w[152], w[95]);
    Ops::sort3(w[190], w[132], w[76]); Ops::sort3(w[170], w[113], w[60]);
    // Layer 15
    Ops::sort3(w[59], w[75], w[94]); Ops::sort3(w[112], w[131], w[151]); Ops::sort3(w[169], w[189], w[210]);
    Ops::sort3(w[232], w[252], w[273]); Ops::sort3(w[274], w[253], w[233]); Ops::sort3(w[211], w[190], w[170]);
    Ops::sort3(w[152], w[132], w[113]); Ops::sort3(w[95], w[76], w[60]); w[277] = Ops::max2(w[277], w[44]);
    // Layer 16
    w[155] = Ops::max2(w[155], w[60]); w[157] = Ops::max2(w[157], w[76]); w[165] = Ops::max2(w[165], w[95]);
    w[167] = Ops::max2(w[167], w[113]); w[173] = Ops::max2(w[173], w[132]); w[179] = Ops::max2(w[179], w[152]);
    w[183] = Ops::max2(w[183], w[170]); w[185] = Ops::max2(w[185], w[190]); w[195] = Ops::max2(w[195], w[211]);
    w[198] = Ops::max2(w[198], w[233]); w[204] = Ops::max2(w[204], w[253]); w[208] = Ops::max2(w[208], w[274]);
    w[214] = Ops::max2(w[214], w[273]); w[216] = Ops::max2(w[216], w[252]); w[224] = Ops::max2(w[224], w[232]);
    w[228] = Ops::max2(w[228], w[210]); w[236] = Ops::max2(w[236], w[189]); w[240] = Ops::max2(w[240], w[169]);
    w[244] = Ops::max2(w[244], w[151]); w[246] = Ops::max2(w[246], w[131]); w[258] = Ops::max2(w[258], w[112]);
    w[260] = Ops::max2(w[260], w[94]); w[264] = Ops::max2(w[264], w[75]); w[270] = Ops::max2(w[270], w[59]);
    Ops::sort3(w[24], w[139], w[277]);
    // Layer 17
    Ops::sort2(w[34], w[155]); Ops::sort2(w[38], w[157]); Ops::sort2(w[42], w[165]); Ops::sort2(w[47], w[167]);
    Ops::sort2(w[49], w[173]); Ops::sort2(w[55], w[179]); Ops::sort2(w[57], w[183]); Ops::sort2(w[63], w[185]);
    Ops::sort2(w[67], w[195]); Ops::sort2(w[71], w[198]); Ops::sort2(w[73], w[204]); Ops::sort2(w[81], w[208]);
    Ops::sort2(w[84], w[214]); Ops::sort2(w[88], w[216]); Ops::sort2(w[92], w[224]); Ops::sort2(w[98], w[228]);
    Ops::sort3(w[0], w[100], w[236]); Ops::sort3(w[2], w[108], w[240]); Ops::sort3(w[5], w[110], w[244]);
    Ops::sort3(w[7], w[116], w[246]); Ops::sort3(w[11], w[120], w[258]); Ops::sort3(w[13], w[124], w[260]);
    Ops::sort3(w[17], w[128], w[264]); Ops::sort3(w[20], w[137], w[270]);
    // Layer 18
    Ops::sort3(w[26], w[63], w[100]); Ops::sort3(w[32], w[67], w[108]); Ops::sort3(w[34], w[71], w[110]);
    Ops::sort3(w[38], w[73], w[116]); Ops::sort3(w[42], w[81], w[120]); Ops::sort3(w[47], w[84], w[124]);
    Ops::sort3(w[49], w[88], w[128]); Ops::sort3(w[55], w[92], w[137]); Ops::sort3(w[57], w[98], w[139]);
    Ops::sort3(w[143], w[185], w[236]); Ops::sort3(w[147], w[195], w[240]); Ops::sort3(w[155], w[198], w[244]);
    Ops::sort3(w[157], w[204], w[246]); Ops::sort3(w[165], w[208], w[258]); Ops::sort3(w[167], w[214], w[260]);
    Ops::sort3(w[173], w[216], w[264]); Ops::sort3(w[179], w[224], w[270]); Ops::sort3(w[183], w[228], w[277]);
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]);
    // Layer 19
    Ops::sort3(w[26], w[38], w[49]); Ops::sort3(w[32], w[42], w[55]); Ops::sort3(w[34], w[47], w[57]);
    Ops::sort3(w[63], w[73], w[88]); Ops::sort3(w[67], w[81], w[92]); Ops::sort3(w[71], w[84], w[98]);
    Ops::sort3(w[100], w[116], w[128]); Ops::sort3(w[108], w[120], w[137]); Ops::sort3(w[110], w[124], w[139]);
    Ops::sort3(w[143], w[157], w[173]); Ops::sort3(w[147], w[165], w[179]); Ops::sort3(w[155], w[167], w[183]);
    Ops::sort3(w[185], w[204], w[216]); Ops::sort3(w[195], w[208], w[224]); Ops::sort3(w[198], w[214], w[228]);
    Ops::sort3(w[236], w[246], w[264]); Ops::sort3(w[240], w[258], w[270]); Ops::sort3(w[244], w[260], w[277]);
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]);
    // Layer 20
    Ops::sort3(w[26], w[32], w[34]); Ops::sort3(w[38], w[42], w[47]); Ops::sort3(w[49], w[55], w[57]);
    Ops::sort3(w[63], w[67], w[71]); Ops::sort3(w[73], w[81], w[84]); Ops::sort3(w[88], w[92], w[98]);
    Ops::sort3(w[100], w[108], w[110]); Ops::sort3(w[116], w[120], w[124]); Ops::sort3(w[128], w[137], w[139]);
    Ops::sort3(w[143], w[147], w[155]); Ops::sort3(w[157], w[165], w[167]); Ops::sort3(w[173], w[179], w[183]);
    Ops::sort3(w[185], w[195], w[198]); Ops::sort3(w[204], w[208], w[214]); Ops::sort3(w[216], w[224], w[228]);
    Ops::sort3(w[236], w[240], w[244]); Ops::sort3(w[246], w[258], w[260]); Ops::sort3(w[264], w[270], w[277]);
    // Layer 21
    w[47] = Ops::max2(w[47], w[10]); w[49] = Ops::max2(w[49], w[16]); w[55] = Ops::max2(w[55], w[23]);
    w[57] = Ops::max2(w[57], w[31]); w[63] = Ops::max2(w[63], w[37]); w[67] = Ops::max2(w[67], w[46]); w[71] = Ops::max2(w[71], w[54]);
    w[73] = Ops::max2(w[73], w[62]); w[81] = Ops::max2(w[81], w[70]); w[84] = Ops::max2(w[84], w[80]); w[88] = Ops::max2(w[88], w[87]);
    w[92] = Ops::max2(w[92], w[97]); w[98] = Ops::max2(w[98], w[107]); w[100] = Ops::max2(w[100], w[115]);
    w[108] = Ops::max2(w[108], w[123]); w[110] = Ops::max2(w[110], w[136]); w[116] = Ops::max2(w[116], w[142]);
    w[120] = Ops::max2(w[120], w[154]); w[124] = Ops::max2(w[124], w[275]); w[128] = Ops::max2(w[128], w[262]);
    w[137] = Ops::max2(w[137], w[256]); w[139] = Ops::max2(w[139], w[242]); w[143] = Ops::max2(w[143], w[234]);
    w[147] = Ops::max2(w[147], w[222]); w[155] = Ops::max2(w[155], w[212]); w[157] = Ops::max2(w[157], w[202]);
    w[165] = Ops::max2(w[165], w[193]); w[167] = Ops::max2(w[167], w[181]); w[173] = Ops::max2(w[173], w[171]);
    w[179] = Ops::max2(w[179], w[163]); w[183] = Ops::max2(w[183], w[153]); w[185] = Ops::max2(w[185], w[141]);
    w[195] = Ops::max2(w[195], w[135]); w[198] = Ops::max2(w[198], w[122]); w[204] = Ops::max2(w[204], w[114]);
    w[208] = Ops::max2(w[208], w[106]); w[214] = Ops::max2(w[214], w[96]); w[216] = Ops::max2(w[216], w[86]);
    w[224] = Ops::max2(w[224], w[79]); w[228] = Ops::max2(w[228], w[69]); w[236] = Ops::max2(w[236], w[61]);
    w[240] = Ops::max2(w[240], w[53]); w[244] = Ops::max2(w[244], w[45]); w[246] = Ops::max2(w[246], w[36]);
    w[258] = Ops::max2(w[258], w[30]); w[260] = Ops::max2(w[260], w[22]); w[264] = Ops::max2(w[264], w[15]);
    w[270] = Ops::max2(w[270], w[9]); w[277] = Ops::max2(w[277], w[4]); out_elems[1] = w[0]; out_elems[2] = w[2];
    out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11]; out_elems[6] = w[13];
    out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24]; out_elems[10] = w[26];
    out_elems[11] = w[32]; out_elems[12] = w[34]; out_elems[13] = w[38]; out_elems[14] = w[42];
    out_elems[15] = w[47]; out_elems[16] = w[49]; out_elems[17] = w[55]; out_elems[18] = w[57];
    out_elems[19] = w[63]; out_elems[20] = w[67]; out_elems[21] = w[71]; out_elems[22] = w[73];
    out_elems[23] = w[81]; out_elems[24] = w[84]; out_elems[25] = w[88]; out_elems[26] = w[92];
    out_elems[27] = w[98]; out_elems[28] = w[100]; out_elems[29] = w[108]; out_elems[30] = w[110];
    out_elems[31] = w[116]; out_elems[32] = w[120]; out_elems[33] = w[124]; out_elems[34] = w[128];
    out_elems[35] = w[137]; out_elems[36] = w[139]; out_elems[37] = w[143]; out_elems[38] = w[147];
    out_elems[39] = w[155]; out_elems[40] = w[157]; out_elems[41] = w[165]; out_elems[42] = w[167];
    out_elems[43] = w[173]; out_elems[44] = w[179]; out_elems[45] = w[183]; out_elems[46] = w[185];
    out_elems[47] = w[195]; out_elems[48] = w[198]; out_elems[49] = w[204]; out_elems[50] = w[208];
    out_elems[51] = w[214]; out_elems[52] = w[216]; out_elems[53] = w[224]; out_elems[54] = w[228];
    out_elems[55] = w[236]; out_elems[56] = w[240]; out_elems[57] = w[244]; out_elems[58] = w[246];
    out_elems[59] = w[258]; out_elems[60] = w[260]; out_elems[61] = w[264]; out_elems[62] = w[270];
    out_elems[63] = w[277];
}

// hyperbola_K64_sorted_top64_dpx3_D26: HyperbolaSortedTopK(64), H=280 (279 active wires), D=26, Sort3=384, Sort2=393, SM100_DPX=2106, CDNA4_vmed3=1722
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (5.1122s, 2282v/8635c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_sorted_topk_64_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[279];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 64u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 128u); w[4] = Ops::make(A[1] + B[1], 65u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 192u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 256u);
    w[9] = Ops::make(A[1] + B[2], 66u); w[10] = Ops::make(A[2] + B[1], 129u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 320u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 384u);
    w[15] = Ops::make(A[1] + B[3], 67u); w[16] = Ops::make(A[3] + B[1], 193u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 448u); w[19] = Ops::make(A[2] + B[2], 130u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[8] + B[0], 512u); w[22] = Ops::make(A[1] + B[4], 68u); w[23] = Ops::make(A[4] + B[1], 257u);
    w[24] = Ops::make(A[0] + B[9], 9u); w[25] = Ops::make(A[9] + B[0], 576u); w[26] = Ops::make(A[0] + B[10], 10u);
    w[27] = Ops::make(A[10] + B[0], 640u); w[28] = Ops::make(A[2] + B[3], 131u); w[29] = Ops::make(A[3] + B[2], 194u);
    w[30] = Ops::make(A[1] + B[5], 69u); w[31] = Ops::make(A[5] + B[1], 321u); w[32] = Ops::make(A[0] + B[11], 11u);
    w[33] = Ops::make(A[11] + B[0], 704u); w[34] = Ops::make(A[0] + B[12], 12u); w[35] = Ops::make(A[12] + B[0], 768u);
    w[36] = Ops::make(A[1] + B[6], 70u); w[37] = Ops::make(A[6] + B[1], 385u); w[38] = Ops::make(A[0] + B[13], 13u);
    w[39] = Ops::make(A[13] + B[0], 832u); w[40] = Ops::make(A[2] + B[4], 132u); w[41] = Ops::make(A[4] + B[2], 258u);
    w[42] = Ops::make(A[0] + B[14], 14u); w[43] = Ops::make(A[14] + B[0], 896u); w[44] = Ops::make(A[3] + B[3], 195u);
    w[45] = Ops::make(A[1] + B[7], 71u); w[46] = Ops::make(A[7] + B[1], 449u); w[47] = Ops::make(A[0] + B[15], 15u);
    w[48] = Ops::make(A[15] + B[0], 960u); w[49] = Ops::make(A[0] + B[16], 16u); w[50] = Ops::make(A[16] + B[0], 1024u);
    w[51] = Ops::make(A[2] + B[5], 133u); w[52] = Ops::make(A[5] + B[2], 322u); w[53] = Ops::make(A[1] + B[8], 72u);
    w[54] = Ops::make(A[8] + B[1], 513u); w[55] = Ops::make(A[0] + B[17], 17u); w[56] = Ops::make(A[17] + B[0], 1088u);
    w[57] = Ops::make(A[0] + B[18], 18u); w[58] = Ops::make(A[18] + B[0], 1152u); w[59] = Ops::make(A[3] + B[4], 196u);
    w[60] = Ops::make(A[4] + B[3], 259u); w[61] = Ops::make(A[1] + B[9], 73u); w[62] = Ops::make(A[9] + B[1], 577u);
    w[63] = Ops::make(A[0] + B[19], 19u); w[64] = Ops::make(A[19] + B[0], 1216u); w[65] = Ops::make(A[2] + B[6], 134u);
    w[66] = Ops::make(A[6] + B[2], 386u); w[67] = Ops::make(A[0] + B[20], 20u); w[68] = Ops::make(A[20] + B[0], 1280u);
    w[69] = Ops::make(A[1] + B[10], 74u); w[70] = Ops::make(A[10] + B[1], 641u); w[71] = Ops::make(A[0] + B[21], 21u);
    w[72] = Ops::make(A[21] + B[0], 1344u); w[73] = Ops::make(A[0] + B[22], 22u); w[74] = Ops::make(A[22] + B[0], 1408u);
    w[75] = Ops::make(A[3] + B[5], 197u); w[76] = Ops::make(A[5] + B[3], 323u); w[77] = Ops::make(A[2] + B[7], 135u);
    w[78] = Ops::make(A[7] + B[2], 450u); w[79] = Ops::make(A[1] + B[11], 75u); w[80] = Ops::make(A[11] + B[1], 705u);
    w[81] = Ops::make(A[0] + B[23], 23u); w[82] = Ops::make(A[23] + B[0], 1472u); w[83] = Ops::make(A[4] + B[4], 260u);
    w[84] = Ops::make(A[0] + B[24], 24u); w[85] = Ops::make(A[24] + B[0], 1536u); w[86] = Ops::make(A[1] + B[12], 76u);
    w[87] = Ops::make(A[12] + B[1], 769u); w[88] = Ops::make(A[0] + B[25], 25u); w[89] = Ops::make(A[25] + B[0], 1600u);
    w[90] = Ops::make(A[2] + B[8], 136u); w[91] = Ops::make(A[8] + B[2], 514u); w[92] = Ops::make(A[0] + B[26], 26u);
    w[93] = Ops::make(A[26] + B[0], 1664u); w[94] = Ops::make(A[3] + B[6], 198u); w[95] = Ops::make(A[6] + B[3], 387u);
    w[96] = Ops::make(A[1] + B[13], 77u); w[97] = Ops::make(A[13] + B[1], 833u); w[98] = Ops::make(A[0] + B[27], 27u);
    w[99] = Ops::make(A[27] + B[0], 1728u); w[100] = Ops::make(A[0] + B[28], 28u); w[101] = Ops::make(A[28] + B[0], 1792u);
    w[102] = Ops::make(A[4] + B[5], 261u); w[103] = Ops::make(A[5] + B[4], 324u); w[104] = Ops::make(A[2] + B[9], 137u);
    w[105] = Ops::make(A[9] + B[2], 578u); w[106] = Ops::make(A[1] + B[14], 78u); w[107] = Ops::make(A[14] + B[1], 897u);
    w[108] = Ops::make(A[0] + B[29], 29u); w[109] = Ops::make(A[29] + B[0], 1856u); w[110] = Ops::make(A[0] + B[30], 30u);
    w[111] = Ops::make(A[30] + B[0], 1920u); w[112] = Ops::make(A[3] + B[7], 199u); w[113] = Ops::make(A[7] + B[3], 451u);
    w[114] = Ops::make(A[1] + B[15], 79u); w[115] = Ops::make(A[15] + B[1], 961u); w[116] = Ops::make(A[0] + B[31], 31u);
    w[117] = Ops::make(A[31] + B[0], 1984u); w[118] = Ops::make(A[2] + B[10], 138u); w[119] = Ops::make(A[10] + B[2], 642u);
    w[120] = Ops::make(A[0] + B[32], 32u); w[121] = Ops::make(A[32] + B[0], 2048u); w[122] = Ops::make(A[1] + B[16], 80u);
    w[123] = Ops::make(A[16] + B[1], 1025u); w[124] = Ops::make(A[0] + B[33], 33u); w[125] = Ops::make(A[33] + B[0], 2112u);
    w[126] = Ops::make(A[4] + B[6], 262u); w[127] = Ops::make(A[6] + B[4], 388u); w[128] = Ops::make(A[0] + B[34], 34u);
    w[129] = Ops::make(A[34] + B[0], 2176u); w[130] = Ops::make(A[5] + B[5], 325u); w[131] = Ops::make(A[3] + B[8], 200u);
    w[132] = Ops::make(A[8] + B[3], 515u); w[133] = Ops::make(A[2] + B[11], 139u); w[134] = Ops::make(A[11] + B[2], 706u);
    w[135] = Ops::make(A[1] + B[17], 81u); w[136] = Ops::make(A[17] + B[1], 1089u); w[137] = Ops::make(A[0] + B[35], 35u);
    w[138] = Ops::make(A[35] + B[0], 2240u); w[139] = Ops::make(A[0] + B[36], 36u); w[140] = Ops::make(A[36] + B[0], 2304u);
    w[141] = Ops::make(A[1] + B[18], 82u); w[142] = Ops::make(A[18] + B[1], 1153u); w[143] = Ops::make(A[0] + B[37], 37u);
    w[144] = Ops::make(A[37] + B[0], 2368u); w[145] = Ops::make(A[2] + B[12], 140u); w[146] = Ops::make(A[12] + B[2], 770u);
    w[147] = Ops::make(A[0] + B[38], 38u); w[148] = Ops::make(A[38] + B[0], 2432u); w[149] = Ops::make(A[4] + B[7], 263u);
    w[150] = Ops::make(A[7] + B[4], 452u); w[151] = Ops::make(A[3] + B[9], 201u); w[152] = Ops::make(A[9] + B[3], 579u);
    w[153] = Ops::make(A[1] + B[19], 83u); w[154] = Ops::make(A[19] + B[1], 1217u); w[155] = Ops::make(A[0] + B[39], 39u);
    w[156] = Ops::make(A[39] + B[0], 2496u); w[157] = Ops::make(A[0] + B[40], 40u); w[158] = Ops::make(A[40] + B[0], 2560u);
    w[159] = Ops::make(A[5] + B[6], 326u); w[160] = Ops::make(A[6] + B[5], 389u); w[161] = Ops::make(A[2] + B[13], 141u);
    w[162] = Ops::make(A[13] + B[2], 834u); w[163] = Ops::make(A[1] + B[20], 84u); w[164] = Ops::make(A[20] + B[1], 1281u);
    w[165] = Ops::make(A[0] + B[41], 41u); w[166] = Ops::make(A[41] + B[0], 2624u); w[167] = Ops::make(A[0] + B[42], 42u);
    w[168] = Ops::make(A[42] + B[0], 2688u); w[169] = Ops::make(A[3] + B[10], 202u); w[170] = Ops::make(A[10] + B[3], 643u);
    w[171] = Ops::make(A[1] + B[21], 85u); w[172] = Ops::make(A[21] + B[1], 1345u); w[173] = Ops::make(A[0] + B[43], 43u);
    w[174] = Ops::make(A[43] + B[0], 2752u); w[175] = Ops::make(A[4] + B[8], 264u); w[176] = Ops::make(A[8] + B[4], 516u);
    w[177] = Ops::make(A[2] + B[14], 142u); w[178] = Ops::make(A[14] + B[2], 898u); w[179] = Ops::make(A[0] + B[44], 44u);
    w[180] = Ops::make(A[44] + B[0], 2816u); w[181] = Ops::make(A[1] + B[22], 86u); w[182] = Ops::make(A[22] + B[1], 1409u);
    w[183] = Ops::make(A[0] + B[45], 45u); w[184] = Ops::make(A[45] + B[0], 2880u); w[185] = Ops::make(A[0] + B[46], 46u);
    w[186] = Ops::make(A[46] + B[0], 2944u); w[187] = Ops::make(A[5] + B[7], 327u); w[188] = Ops::make(A[7] + B[5], 453u);
    w[189] = Ops::make(A[3] + B[11], 203u); w[190] = Ops::make(A[11] + B[3], 707u); w[191] = Ops::make(A[2] + B[15], 143u);
    w[192] = Ops::make(A[15] + B[2], 962u); w[193] = Ops::make(A[1] + B[23], 87u); w[194] = Ops::make(A[23] + B[1], 1473u);
    w[195] = Ops::make(A[0] + B[47], 47u); w[196] = Ops::make(A[47] + B[0], 3008u); w[197] = Ops::make(A[6] + B[6], 390u);
    w[198] = Ops::make(A[0] + B[48], 48u); w[199] = Ops::make(A[48] + B[0], 3072u); w[200] = Ops::make(A[4] + B[9], 265u);
    w[201] = Ops::make(A[9] + B[4], 580u); w[202] = Ops::make(A[1] + B[24], 88u); w[203] = Ops::make(A[24] + B[1], 1537u);
    w[204] = Ops::make(A[0] + B[49], 49u); w[205] = Ops::make(A[49] + B[0], 3136u); w[206] = Ops::make(A[2] + B[16], 144u);
    w[207] = Ops::make(A[16] + B[2], 1026u); w[208] = Ops::make(A[0] + B[50], 50u); w[209] = Ops::make(A[50] + B[0], 3200u);
    w[210] = Ops::make(A[3] + B[12], 204u); w[211] = Ops::make(A[12] + B[3], 771u); w[212] = Ops::make(A[1] + B[25], 89u);
    w[213] = Ops::make(A[25] + B[1], 1601u); w[214] = Ops::make(A[0] + B[51], 51u); w[215] = Ops::make(A[51] + B[0], 3264u);
    w[216] = Ops::make(A[0] + B[52], 52u); w[217] = Ops::make(A[52] + B[0], 3328u); w[218] = Ops::make(A[5] + B[8], 328u);
    w[219] = Ops::make(A[8] + B[5], 517u); w[220] = Ops::make(A[2] + B[17], 145u); w[221] = Ops::make(A[17] + B[2], 1090u);
    w[222] = Ops::make(A[1] + B[26], 90u); w[223] = Ops::make(A[26] + B[1], 1665u); w[224] = Ops::make(A[0] + B[53], 53u);
    w[225] = Ops::make(A[53] + B[0], 3392u); w[226] = Ops::make(A[4] + B[10], 266u); w[227] = Ops::make(A[10] + B[4], 644u);
    w[228] = Ops::make(A[0] + B[54], 54u); w[229] = Ops::make(A[54] + B[0], 3456u); w[230] = Ops::make(A[6] + B[7], 391u);
    w[231] = Ops::make(A[7] + B[6], 454u); w[232] = Ops::make(A[3] + B[13], 205u); w[233] = Ops::make(A[13] + B[3], 835u);
    w[234] = Ops::make(A[1] + B[27], 91u); w[235] = Ops::make(A[27] + B[1], 1729u); w[236] = Ops::make(A[0] + B[55], 55u);
    w[237] = Ops::make(A[55] + B[0], 3520u); w[238] = Ops::make(A[2] + B[18], 146u); w[239] = Ops::make(A[18] + B[2], 1154u);
    w[240] = Ops::make(A[0] + B[56], 56u); w[241] = Ops::make(A[56] + B[0], 3584u); w[242] = Ops::make(A[1] + B[28], 92u);
    w[243] = Ops::make(A[28] + B[1], 1793u); w[244] = Ops::make(A[0] + B[57], 57u); w[245] = Ops::make(A[57] + B[0], 3648u);
    w[246] = Ops::make(A[0] + B[58], 58u); w[247] = Ops::make(A[58] + B[0], 3712u); w[248] = Ops::make(A[5] + B[9], 329u);
    w[249] = Ops::make(A[9] + B[5], 581u); w[250] = Ops::make(A[4] + B[11], 267u); w[251] = Ops::make(A[11] + B[4], 708u);
    w[252] = Ops::make(A[3] + B[14], 206u); w[253] = Ops::make(A[14] + B[3], 899u); w[254] = Ops::make(A[2] + B[19], 147u);
    w[255] = Ops::make(A[19] + B[2], 1218u); w[256] = Ops::make(A[1] + B[29], 93u); w[257] = Ops::make(A[29] + B[1], 1857u);
    w[258] = Ops::make(A[0] + B[59], 59u); w[259] = Ops::make(A[59] + B[0], 3776u); w[260] = Ops::make(A[0] + B[60], 60u);
    w[261] = Ops::make(A[60] + B[0], 3840u); w[262] = Ops::make(A[1] + B[30], 94u); w[263] = Ops::make(A[30] + B[1], 1921u);
    w[264] = Ops::make(A[0] + B[61], 61u); w[265] = Ops::make(A[61] + B[0], 3904u); w[266] = Ops::make(A[6] + B[8], 392u);
    w[267] = Ops::make(A[8] + B[6], 518u); w[268] = Ops::make(A[2] + B[20], 148u); w[269] = Ops::make(A[20] + B[2], 1282u);
    w[270] = Ops::make(A[0] + B[62], 62u); w[271] = Ops::make(A[62] + B[0], 3968u); w[272] = Ops::make(A[7] + B[7], 455u);
    w[273] = Ops::make(A[3] + B[15], 207u); w[274] = Ops::make(A[15] + B[3], 963u); w[275] = Ops::make(A[1] + B[31], 95u);
    w[276] = Ops::make(A[31] + B[1], 1985u); w[277] = Ops::make(A[0] + B[63], 63u); w[278] = Ops::make(A[63] + B[0], 4032u);
    // Layer 0
    w[0] = Ops::max2(w[0], w[278]); w[2] = Ops::max2(w[2], w[271]); w[5] = Ops::max2(w[5], w[265]); w[7] = Ops::max2(w[7], w[261]);
    w[11] = Ops::max2(w[11], w[259]); w[13] = Ops::max2(w[13], w[247]); w[17] = Ops::max2(w[17], w[245]);
    w[20] = Ops::max2(w[20], w[241]); w[24] = Ops::max2(w[24], w[237]); w[26] = Ops::max2(w[26], w[229]);
    w[32] = Ops::max2(w[32], w[225]); w[34] = Ops::max2(w[34], w[217]); w[38] = Ops::max2(w[38], w[215]);
    w[42] = Ops::max2(w[42], w[209]); w[47] = Ops::max2(w[47], w[205]); w[49] = Ops::max2(w[49], w[199]);
    w[55] = Ops::max2(w[55], w[196]); w[57] = Ops::max2(w[57], w[186]); w[63] = Ops::max2(w[63], w[184]);
    w[67] = Ops::max2(w[67], w[180]); w[71] = Ops::max2(w[71], w[174]); w[73] = Ops::max2(w[73], w[168]);
    w[81] = Ops::max2(w[81], w[166]); w[84] = Ops::max2(w[84], w[158]); w[88] = Ops::max2(w[88], w[156]);
    w[92] = Ops::max2(w[92], w[148]); w[98] = Ops::max2(w[98], w[144]); w[100] = Ops::max2(w[100], w[140]);
    w[108] = Ops::max2(w[108], w[138]); w[110] = Ops::max2(w[110], w[129]); w[116] = Ops::max2(w[116], w[125]);
    w[120] = Ops::max2(w[120], w[121]); w[124] = Ops::max2(w[124], w[117]); w[128] = Ops::max2(w[128], w[111]);
    w[137] = Ops::max2(w[137], w[109]); w[139] = Ops::max2(w[139], w[101]); w[143] = Ops::max2(w[143], w[99]);
    w[147] = Ops::max2(w[147], w[93]); w[155] = Ops::max2(w[155], w[89]); w[157] = Ops::max2(w[157], w[85]);
    w[165] = Ops::max2(w[165], w[82]); w[167] = Ops::max2(w[167], w[74]); w[173] = Ops::max2(w[173], w[72]);
    w[179] = Ops::max2(w[179], w[68]); w[183] = Ops::max2(w[183], w[64]); w[185] = Ops::max2(w[185], w[58]);
    w[195] = Ops::max2(w[195], w[56]); w[198] = Ops::max2(w[198], w[50]); w[204] = Ops::max2(w[204], w[48]);
    w[208] = Ops::max2(w[208], w[43]); w[214] = Ops::max2(w[214], w[39]); w[216] = Ops::max2(w[216], w[35]);
    w[224] = Ops::max2(w[224], w[33]); w[228] = Ops::max2(w[228], w[27]); w[236] = Ops::max2(w[236], w[25]);
    w[240] = Ops::max2(w[240], w[21]); w[244] = Ops::max2(w[244], w[18]); w[246] = Ops::max2(w[246], w[14]);
    w[258] = Ops::max2(w[258], w[12]); w[260] = Ops::max2(w[260], w[8]); w[264] = Ops::max2(w[264], w[6]);
    w[270] = Ops::max2(w[270], w[3]); w[277] = Ops::max2(w[277], w[1]); w[163] = Ops::max2(w[163], w[276]);
    w[171] = Ops::max2(w[171], w[263]); w[181] = Ops::max2(w[181], w[257]); w[193] = Ops::max2(w[193], w[243]);
    w[202] = Ops::max2(w[202], w[235]); w[212] = Ops::max2(w[212], w[223]); w[222] = Ops::max2(w[222], w[213]);
    w[234] = Ops::max2(w[234], w[203]); w[242] = Ops::max2(w[242], w[194]); w[256] = Ops::max2(w[256], w[182]);
    w[262] = Ops::max2(w[262], w[172]); w[275] = Ops::max2(w[275], w[164]); Ops::sort2(w[30], w[154]); Ops::sort2(w[36], w[142]);
    Ops::sort2(w[45], w[136]); Ops::sort2(w[53], w[123]); Ops::sort2(w[61], w[115]); Ops::sort2(w[69], w[107]);
    Ops::sort2(w[79], w[97]); Ops::sort2(w[86], w[87]); Ops::sort2(w[96], w[80]); Ops::sort2(w[106], w[70]);
    Ops::sort2(w[114], w[62]); Ops::sort2(w[122], w[54]); Ops::sort2(w[135], w[46]); Ops::sort2(w[141], w[37]);
    Ops::sort2(w[153], w[31]); w[268] = Ops::max2(w[268], w[269]); Ops::sort2(w[28], w[255]); Ops::sort2(w[40], w[239]);
    Ops::sort2(w[51], w[221]); Ops::sort2(w[65], w[207]); Ops::sort2(w[77], w[192]); Ops::sort2(w[90], w[178]);
    Ops::sort2(w[104], w[162]); Ops::sort2(w[118], w[146]); Ops::sort2(w[133], w[134]); Ops::sort2(w[145], w[119]);
    Ops::sort2(w[161], w[105]); Ops::sort2(w[177], w[91]); Ops::sort2(w[191], w[78]); Ops::sort2(w[206], w[66]);
    Ops::sort2(w[220], w[52]); Ops::sort2(w[238], w[41]); Ops::sort2(w[254], w[29]); Ops::sort2(w[169], w[211]);
    Ops::sort2(w[189], w[190]); Ops::sort2(w[210], w[170]); Ops::sort3(w[59], w[232], w[152]); Ops::sort3(w[75], w[252], w[132]);
    Ops::sort3(w[94], w[273], w[113]); Ops::sort3(w[112], w[274], w[95]); Ops::sort3(w[131], w[253], w[76]);
    Ops::sort3(w[151], w[233], w[60]); Ops::sort2(w[102], w[201]); Ops::sort2(w[126], w[176]); Ops::sort2(w[149], w[150]);
    Ops::sort2(w[175], w[127]); Ops::sort2(w[200], w[103]); Ops::sort2(w[218], w[219]); Ops::sort3(w[159], w[248], w[188]);
    Ops::sort3(w[187], w[249], w[160]); w[266] = Ops::max2(w[266], w[267]);
    // Layer 1
    Ops::sort2(w[26], w[143]); Ops::sort2(w[32], w[147]); Ops::sort2(w[34], w[155]); Ops::sort2(w[38], w[157]);
    Ops::sort2(w[42], w[165]); Ops::sort2(w[47], w[167]); Ops::sort2(w[49], w[173]); Ops::sort2(w[55], w[179]);
    Ops::sort2(w[57], w[183]); Ops::sort2(w[63], w[185]); Ops::sort2(w[67], w[195]); Ops::sort2(w[71], w[198]);
    Ops::sort2(w[73], w[204]); Ops::sort2(w[81], w[208]); Ops::sort2(w[84], w[214]); Ops::sort2(w[88], w[216]);
    Ops::sort2(w[92], w[224]); Ops::sort2(w[98], w[228]); Ops::sort3(w[0], w[100], w[236]); Ops::sort3(w[2], w[108], w[240]);
    Ops::sort3(w[5], w[110], w[244]); Ops::sort3(w[7], w[116], w[246]); Ops::sort3(w[11], w[120], w[258]);
    Ops::sort3(w[13], w[124], w[260]); Ops::sort3(w[17], w[128], w[264]); Ops::sort3(w[20], w[137], w[270]);
    Ops::sort3(w[24], w[139], w[277]); Ops::sort2(w[9], w[256]); Ops::sort2(w[15], w[262]); Ops::sort2(w[22], w[275]);
    Ops::sort2(w[163], w[23]); Ops::sort2(w[171], w[16]); Ops::sort2(w[181], w[10]); Ops::sort2(w[30], w[106]);
    Ops::sort2(w[36], w[114]); Ops::sort2(w[45], w[122]); Ops::sort2(w[53], w[135]); Ops::sort2(w[61], w[141]);
    Ops::sort2(w[69], w[153]); Ops::sort3(w[193], w[154], w[70]); Ops::sort3(w[202], w[142], w[62]); Ops::sort3(w[212], w[136], w[54]);
    Ops::sort3(w[222], w[123], w[46]); Ops::sort3(w[234], w[115], w[37]); Ops::sort3(w[242], w[107], w[31]); Ops::sort2(w[28], w[145]);
    Ops::sort2(w[40], w[161]); Ops::sort2(w[51], w[177]); Ops::sort2(w[65], w[191]); Ops::sort2(w[77], w[206]);
    Ops::sort2(w[90], w[220]); Ops::sort2(w[104], w[238]); Ops::sort2(w[118], w[254]); Ops::sort2(w[268], w[134]);
    Ops::sort2(w[255], w[119]); Ops::sort2(w[239], w[105]); Ops::sort2(w[221], w[91]); Ops::sort2(w[207], w[78]);
    Ops::sort2(w[192], w[66]); Ops::sort2(w[178], w[52]); Ops::sort2(w[162], w[41]); Ops::sort2(w[146], w[29]);
    Ops::sort2(w[59], w[112]); Ops::sort2(w[75], w[131]); Ops::sort2(w[94], w[151]); Ops::sort3(w[169], w[232], w[274]);
    Ops::sort3(w[189], w[252], w[253]); Ops::sort3(w[210], w[273], w[233]); Ops::sort3(w[211], w[152], w[95]);
    Ops::sort3(w[190], w[132], w[76]); Ops::sort3(w[170], w[113], w[60]); Ops::sort2(w[102], w[175]); Ops::sort2(w[126], w[200]);
    Ops::sort3(w[226], w[227], w[150]); Ops::sort3(w[250], w[201], w[127]); Ops::sort3(w[251], w[176], w[103]);
    Ops::sort2(w[159], w[187]); Ops::sort3(w[218], w[248], w[249]); Ops::sort3(w[219], w[188], w[160]);
    Ops::sort3(w[230], w[266], w[231]);
    // Layer 2
    Ops::sort3(w[26], w[63], w[100]); Ops::sort3(w[32], w[67], w[108]); Ops::sort3(w[34], w[71], w[110]);
    Ops::sort3(w[38], w[73], w[116]); Ops::sort3(w[42], w[81], w[120]); Ops::sort3(w[47], w[84], w[124]);
    Ops::sort3(w[49], w[88], w[128]); Ops::sort3(w[55], w[92], w[137]); Ops::sort3(w[57], w[98], w[139]);
    Ops::sort3(w[143], w[185], w[236]); Ops::sort3(w[147], w[195], w[240]); Ops::sort3(w[155], w[198], w[244]);
    Ops::sort3(w[157], w[204], w[246]); Ops::sort3(w[165], w[208], w[258]); Ops::sort3(w[167], w[214], w[260]);
    Ops::sort3(w[173], w[216], w[264]); Ops::sort3(w[179], w[224], w[270]); Ops::sort3(w[183], w[228], w[277]);
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]); Ops::sort3(w[9], w[79], w[163]);
    Ops::sort3(w[15], w[86], w[171]); Ops::sort3(w[22], w[96], w[181]); Ops::sort3(w[256], w[97], w[23]);
    Ops::sort3(w[262], w[87], w[16]); Ops::sort3(w[275], w[80], w[10]); Ops::sort2(w[51], w[90]); Ops::sort3(w[28], w[65], w[104]);
    Ops::sort3(w[40], w[77], w[118]); Ops::sort3(w[133], w[177], w[220]); Ops::sort3(w[145], w[191], w[238]);
    Ops::sort3(w[161], w[206], w[254]); Ops::sort3(w[268], w[221], w[178]); Ops::sort3(w[255], w[207], w[162]);
    Ops::sort3(w[239], w[192], w[146]); Ops::sort3(w[134], w[91], w[52]); Ops::sort3(w[119], w[78], w[41]);
    Ops::sort3(w[105], w[66], w[29]); Ops::sort3(w[59], w[75], w[94]); Ops::sort3(w[112], w[131], w[151]);
    Ops::sort3(w[169], w[189], w[210]); Ops::sort3(w[232], w[252], w[273]); Ops::sort3(w[274], w[253], w[233]);
    Ops::sort3(w[211], w[190], w[170]); Ops::sort3(w[152], w[132], w[113]); Ops::sort3(w[95], w[76], w[60]);
    Ops::sort2(w[102], w[126]); Ops::sort3(w[149], w[175], w[200]); Ops::sort3(w[226], w[250], w[251]);
    Ops::sort3(w[227], w[201], w[176]); Ops::sort3(w[150], w[127], w[103]); w[231] = Ops::max2(w[231], w[272]);
    Ops::sort2(w[197], w[266]);
    // Layer 3
    Ops::sort3(w[26], w[38], w[49]); Ops::sort3(w[32], w[42], w[55]); Ops::sort3(w[34], w[47], w[57]);
    Ops::sort3(w[63], w[73], w[88]); Ops::sort3(w[67], w[81], w[92]); Ops::sort3(w[71], w[84], w[98]);
    Ops::sort3(w[100], w[116], w[128]); Ops::sort3(w[108], w[120], w[137]); Ops::sort3(w[110], w[124], w[139]);
    Ops::sort3(w[143], w[157], w[173]); Ops::sort3(w[147], w[165], w[179]); Ops::sort3(w[155], w[167], w[183]);
    Ops::sort3(w[185], w[204], w[216]); Ops::sort3(w[195], w[208], w[224]); Ops::sort3(w[198], w[214], w[228]);
    Ops::sort3(w[236], w[246], w[264]); Ops::sort3(w[240], w[258], w[270]); Ops::sort3(w[244], w[260], w[277]);
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]); Ops::sort3(w[30], w[53], w[79]);
    Ops::sort3(w[36], w[61], w[86]); Ops::sort3(w[45], w[69], w[96]); Ops::sort3(w[106], w[135], w[163]);
    Ops::sort3(w[114], w[141], w[171]); Ops::sort3(w[122], w[153], w[181]); Ops::sort3(w[193], w[222], w[256]);
    Ops::sort3(w[202], w[234], w[262]); Ops::sort3(w[212], w[242], w[275]); Ops::sort3(w[154], w[123], w[97]);
    Ops::sort3(w[142], w[115], w[87]); Ops::sort3(w[136], w[107], w[80]); Ops::sort3(w[70], w[46], w[23]);
    Ops::sort3(w[62], w[37], w[16]); Ops::sort3(w[54], w[31], w[10]); Ops::sort3(w[9], w[15], w[22]); Ops::sort2(w[28], w[40]);
    Ops::sort3(w[51], w[65], w[77]); Ops::sort3(w[90], w[104], w[118]); Ops::sort3(w[133], w[145], w[161]);
    Ops::sort3(w[177], w[191], w[206]); Ops::sort3(w[220], w[238], w[254]); Ops::sort3(w[268], w[255], w[239]);
    Ops::sort3(w[221], w[207], w[192]); Ops::sort3(w[178], w[162], w[146]); Ops::sort3(w[134], w[119], w[105]);
    Ops::sort3(w[91], w[78], w[66]); Ops::sort3(w[52], w[41], w[29]); Ops::sort2(w[230], w[231]);
    // Layer 4
    Ops::sort3(w[26], w[32], w[34]); Ops::sort3(w[38], w[42], w[47]); Ops::sort3(w[49], w[55], w[57]);
    Ops::sort3(w[63], w[67], w[71]); Ops::sort3(w[73], w[81], w[84]); Ops::sort3(w[88], w[92], w[98]);
    Ops::sort3(w[100], w[108], w[110]); Ops::sort3(w[116], w[120], w[124]); Ops::sort3(w[128], w[137], w[139]);
    Ops::sort3(w[143], w[147], w[155]); Ops::sort3(w[157], w[165], w[167]); Ops::sort3(w[173], w[179], w[183]);
    Ops::sort3(w[185], w[195], w[198]); Ops::sort3(w[204], w[208], w[214]); Ops::sort3(w[216], w[224], w[228]);
    Ops::sort3(w[236], w[240], w[244]); Ops::sort3(w[246], w[258], w[260]); Ops::sort3(w[264], w[270], w[277]);
    Ops::sort3(w[30], w[36], w[45]); Ops::sort3(w[53], w[61], w[69]); Ops::sort3(w[79], w[86], w[96]);
    Ops::sort3(w[106], w[114], w[122]); Ops::sort3(w[135], w[141], w[153]); Ops::sort3(w[163], w[171], w[181]);
    Ops::sort3(w[193], w[202], w[212]); Ops::sort3(w[222], w[234], w[242]); Ops::sort3(w[256], w[262], w[275]);
    Ops::sort3(w[154], w[142], w[136]); Ops::sort3(w[123], w[115], w[107]); Ops::sort3(w[97], w[87], w[80]);
    Ops::sort3(w[70], w[62], w[54]); Ops::sort3(w[46], w[37], w[31]); Ops::sort3(w[23], w[16], w[10]); Ops::sort2(w[197], w[230]);
    Ops::sort2(w[266], w[231]);
    // Layer 5
    w[249] = Ops::max2(w[249], w[231]); w[219] = Ops::max2(w[219], w[266]); w[188] = Ops::max2(w[188], w[230]);
    w[160] = Ops::max2(w[160], w[197]); Ops::sort2(w[26], w[143]); Ops::sort2(w[32], w[147]); w[106] = Ops::max2(w[106], w[29]);
    w[114] = Ops::max2(w[114], w[41]); w[122] = Ops::max2(w[122], w[52]); w[135] = Ops::max2(w[135], w[66]);
    w[141] = Ops::max2(w[141], w[78]); w[153] = Ops::max2(w[153], w[91]); w[163] = Ops::max2(w[163], w[105]);
    w[171] = Ops::max2(w[171], w[119]); w[181] = Ops::max2(w[181], w[134]); w[193] = Ops::max2(w[193], w[146]);
    w[202] = Ops::max2(w[202], w[162]); w[212] = Ops::max2(w[212], w[178]); w[222] = Ops::max2(w[222], w[192]);
    w[234] = Ops::max2(w[234], w[207]); w[242] = Ops::max2(w[242], w[221]); w[256] = Ops::max2(w[256], w[239]);
    w[262] = Ops::max2(w[262], w[255]); w[275] = Ops::max2(w[275], w[268]); w[154] = Ops::max2(w[154], w[254]);
    w[142] = Ops::max2(w[142], w[238]); w[136] = Ops::max2(w[136], w[220]); w[123] = Ops::max2(w[123], w[206]);
    w[115] = Ops::max2(w[115], w[191]); w[107] = Ops::max2(w[107], w[177]); w[97] = Ops::max2(w[97], w[161]);
    w[87] = Ops::max2(w[87], w[145]); w[80] = Ops::max2(w[80], w[133]); w[70] = Ops::max2(w[70], w[118]);
    w[62] = Ops::max2(w[62], w[104]); w[54] = Ops::max2(w[54], w[90]); w[46] = Ops::max2(w[46], w[77]);
    w[37] = Ops::max2(w[37], w[65]); w[31] = Ops::max2(w[31], w[51]); w[23] = Ops::max2(w[23], w[40]); w[16] = Ops::max2(w[16], w[28]);
    w[10] = Ops::max2(w[10], w[19]);
    // Layer 6
    Ops::sort3(w[130], w[218], w[219]); Ops::sort3(w[159], w[248], w[188]); Ops::sort3(w[187], w[249], w[160]);
    Ops::sort2(w[9], w[256]); Ops::sort2(w[15], w[262]); Ops::sort2(w[22], w[275]); Ops::sort2(w[30], w[154]);
    Ops::sort2(w[36], w[142]); Ops::sort2(w[45], w[136]); Ops::sort2(w[53], w[123]); Ops::sort2(w[61], w[115]);
    Ops::sort2(w[69], w[107]); Ops::sort2(w[79], w[97]); Ops::sort2(w[86], w[87]); Ops::sort2(w[96], w[80]);
    Ops::sort2(w[106], w[70]); Ops::sort2(w[114], w[62]); Ops::sort2(w[122], w[54]); Ops::sort2(w[135], w[46]);
    Ops::sort2(w[141], w[37]); Ops::sort2(w[153], w[31]); Ops::sort2(w[163], w[23]); Ops::sort2(w[171], w[16]);
    Ops::sort2(w[181], w[10]);
    // Layer 7
    Ops::sort3(w[130], w[159], w[187]); Ops::sort3(w[218], w[248], w[249]); Ops::sort3(w[219], w[188], w[160]);
    Ops::sort2(w[30], w[106]); Ops::sort2(w[36], w[114]); Ops::sort2(w[45], w[122]); Ops::sort2(w[53], w[135]);
    Ops::sort2(w[61], w[141]); Ops::sort2(w[69], w[153]); Ops::sort3(w[9], w[79], w[163]); Ops::sort3(w[15], w[86], w[171]);
    Ops::sort3(w[22], w[96], w[181]); Ops::sort3(w[193], w[154], w[70]); Ops::sort3(w[202], w[142], w[62]);
    Ops::sort3(w[212], w[136], w[54]); Ops::sort3(w[222], w[123], w[46]); Ops::sort3(w[234], w[115], w[37]);
    Ops::sort3(w[242], w[107], w[31]); Ops::sort3(w[256], w[97], w[23]); Ops::sort3(w[262], w[87], w[16]);
    Ops::sort3(w[275], w[80], w[10]);
    // Layer 8
    w[250] = Ops::max2(w[250], w[160]); w[251] = Ops::max2(w[251], w[188]); w[227] = Ops::max2(w[227], w[219]);
    w[201] = Ops::max2(w[201], w[249]); w[176] = Ops::max2(w[176], w[248]); w[150] = Ops::max2(w[150], w[218]);
    w[127] = Ops::max2(w[127], w[187]); w[103] = Ops::max2(w[103], w[159]); Ops::sort2(w[226], w[130]);
    Ops::sort3(w[30], w[53], w[79]); Ops::sort3(w[36], w[61], w[86]); Ops::sort3(w[45], w[69], w[96]);
    Ops::sort3(w[106], w[135], w[163]); Ops::sort3(w[114], w[141], w[171]); Ops::sort3(w[122], w[153], w[181]);
    Ops::sort3(w[193], w[222], w[256]); Ops::sort3(w[202], w[234], w[262]); Ops::sort3(w[212], w[242], w[275]);
    Ops::sort3(w[154], w[123], w[97]); Ops::sort3(w[142], w[115], w[87]); Ops::sort3(w[136], w[107], w[80]);
    Ops::sort3(w[70], w[46], w[23]); Ops::sort3(w[62], w[37], w[16]); Ops::sort3(w[54], w[31], w[10]); Ops::sort3(w[9], w[15], w[22]);
    // Layer 9
    Ops::sort2(w[83], w[227]); Ops::sort2(w[102], w[201]); Ops::sort2(w[126], w[176]); Ops::sort2(w[149], w[150]);
    Ops::sort2(w[175], w[127]); Ops::sort2(w[200], w[103]); Ops::sort3(w[30], w[36], w[45]); Ops::sort3(w[53], w[61], w[69]);
    Ops::sort3(w[79], w[86], w[96]); Ops::sort3(w[106], w[114], w[122]); Ops::sort3(w[135], w[141], w[153]);
    Ops::sort3(w[163], w[171], w[181]); Ops::sort3(w[193], w[202], w[212]); Ops::sort3(w[222], w[234], w[242]);
    Ops::sort3(w[256], w[262], w[275]); Ops::sort3(w[154], w[142], w[136]); Ops::sort3(w[123], w[115], w[107]);
    Ops::sort3(w[97], w[87], w[80]); Ops::sort3(w[70], w[62], w[54]); Ops::sort3(w[46], w[37], w[31]); Ops::sort3(w[23], w[16], w[10]);
    // Layer 10
    Ops::sort2(w[102], w[175]); Ops::sort2(w[126], w[200]); Ops::sort3(w[83], w[149], w[226]); Ops::sort3(w[250], w[201], w[127]);
    Ops::sort3(w[251], w[176], w[103]); Ops::sort3(w[227], w[150], w[130]);
    // Layer 11
    Ops::sort3(w[102], w[126], w[149]); Ops::sort3(w[175], w[200], w[226]); Ops::sort3(w[250], w[251], w[227]);
    Ops::sort3(w[201], w[176], w[150]); Ops::sort3(w[127], w[103], w[130]); w[60] = Ops::max2(w[60], w[83]);
    // Layer 12
    w[210] = Ops::max2(w[210], w[130]); w[232] = Ops::max2(w[232], w[103]); w[252] = Ops::max2(w[252], w[127]);
    w[273] = Ops::max2(w[273], w[150]); w[274] = Ops::max2(w[274], w[176]); w[253] = Ops::max2(w[253], w[201]);
    w[233] = Ops::max2(w[233], w[227]); w[211] = Ops::max2(w[211], w[251]); w[190] = Ops::max2(w[190], w[250]);
    w[170] = Ops::max2(w[170], w[226]); w[152] = Ops::max2(w[152], w[200]); w[132] = Ops::max2(w[132], w[175]);
    w[113] = Ops::max2(w[113], w[149]); w[95] = Ops::max2(w[95], w[126]); w[76] = Ops::max2(w[76], w[102]);
    // Layer 13
    Ops::sort2(w[169], w[211]); Ops::sort2(w[189], w[190]); Ops::sort3(w[44], w[210], w[170]); Ops::sort3(w[59], w[232], w[152]);
    Ops::sort3(w[75], w[252], w[132]); Ops::sort3(w[94], w[273], w[113]); Ops::sort3(w[112], w[274], w[95]);
    Ops::sort3(w[131], w[253], w[76]); Ops::sort3(w[151], w[233], w[60]);
    // Layer 14
    Ops::sort2(w[59], w[112]); Ops::sort2(w[75], w[131]); Ops::sort3(w[44], w[94], w[151]); Ops::sort3(w[169], w[232], w[274]);
    Ops::sort3(w[189], w[252], w[253]); Ops::sort3(w[210], w[273], w[233]); Ops::sort3(w[211], w[152], w[95]);
    Ops::sort3(w[190], w[132], w[76]); Ops::sort3(w[170], w[113], w[60]);
    // Layer 15
    Ops::sort3(w[59], w[75], w[94]); Ops::sort3(w[112], w[131], w[151]); Ops::sort3(w[169], w[189], w[210]);
    Ops::sort3(w[232], w[252], w[273]); Ops::sort3(w[274], w[253], w[233]); Ops::sort3(w[211], w[190], w[170]);
    Ops::sort3(w[152], w[132], w[113]); Ops::sort3(w[95], w[76], w[60]); w[277] = Ops::max2(w[277], w[44]);
    // Layer 16
    w[155] = Ops::max2(w[155], w[60]); w[157] = Ops::max2(w[157], w[76]); w[165] = Ops::max2(w[165], w[95]);
    w[167] = Ops::max2(w[167], w[113]); w[173] = Ops::max2(w[173], w[132]); w[179] = Ops::max2(w[179], w[152]);
    w[183] = Ops::max2(w[183], w[170]); w[185] = Ops::max2(w[185], w[190]); w[195] = Ops::max2(w[195], w[211]);
    w[198] = Ops::max2(w[198], w[233]); w[204] = Ops::max2(w[204], w[253]); w[208] = Ops::max2(w[208], w[274]);
    w[214] = Ops::max2(w[214], w[273]); w[216] = Ops::max2(w[216], w[252]); w[224] = Ops::max2(w[224], w[232]);
    w[228] = Ops::max2(w[228], w[210]); w[236] = Ops::max2(w[236], w[189]); w[240] = Ops::max2(w[240], w[169]);
    w[244] = Ops::max2(w[244], w[151]); w[246] = Ops::max2(w[246], w[131]); w[258] = Ops::max2(w[258], w[112]);
    w[260] = Ops::max2(w[260], w[94]); w[264] = Ops::max2(w[264], w[75]); w[270] = Ops::max2(w[270], w[59]);
    Ops::sort3(w[24], w[139], w[277]);
    // Layer 17
    Ops::sort2(w[34], w[155]); Ops::sort2(w[38], w[157]); Ops::sort2(w[42], w[165]); Ops::sort2(w[47], w[167]);
    Ops::sort2(w[49], w[173]); Ops::sort2(w[55], w[179]); Ops::sort2(w[57], w[183]); Ops::sort2(w[63], w[185]);
    Ops::sort2(w[67], w[195]); Ops::sort2(w[71], w[198]); Ops::sort2(w[73], w[204]); Ops::sort2(w[81], w[208]);
    Ops::sort2(w[84], w[214]); Ops::sort2(w[88], w[216]); Ops::sort2(w[92], w[224]); Ops::sort2(w[98], w[228]);
    Ops::sort3(w[0], w[100], w[236]); Ops::sort3(w[2], w[108], w[240]); Ops::sort3(w[5], w[110], w[244]);
    Ops::sort3(w[7], w[116], w[246]); Ops::sort3(w[11], w[120], w[258]); Ops::sort3(w[13], w[124], w[260]);
    Ops::sort3(w[17], w[128], w[264]); Ops::sort3(w[20], w[137], w[270]);
    // Layer 18
    Ops::sort3(w[26], w[63], w[100]); Ops::sort3(w[32], w[67], w[108]); Ops::sort3(w[34], w[71], w[110]);
    Ops::sort3(w[38], w[73], w[116]); Ops::sort3(w[42], w[81], w[120]); Ops::sort3(w[47], w[84], w[124]);
    Ops::sort3(w[49], w[88], w[128]); Ops::sort3(w[55], w[92], w[137]); Ops::sort3(w[57], w[98], w[139]);
    Ops::sort3(w[143], w[185], w[236]); Ops::sort3(w[147], w[195], w[240]); Ops::sort3(w[155], w[198], w[244]);
    Ops::sort3(w[157], w[204], w[246]); Ops::sort3(w[165], w[208], w[258]); Ops::sort3(w[167], w[214], w[260]);
    Ops::sort3(w[173], w[216], w[264]); Ops::sort3(w[179], w[224], w[270]); Ops::sort3(w[183], w[228], w[277]);
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]);
    // Layer 19
    Ops::sort3(w[26], w[38], w[49]); Ops::sort3(w[32], w[42], w[55]); Ops::sort3(w[34], w[47], w[57]);
    Ops::sort3(w[63], w[73], w[88]); Ops::sort3(w[67], w[81], w[92]); Ops::sort3(w[71], w[84], w[98]);
    Ops::sort3(w[100], w[116], w[128]); Ops::sort3(w[108], w[120], w[137]); Ops::sort3(w[110], w[124], w[139]);
    Ops::sort3(w[143], w[157], w[173]); Ops::sort3(w[147], w[165], w[179]); Ops::sort3(w[155], w[167], w[183]);
    Ops::sort3(w[185], w[204], w[216]); Ops::sort3(w[195], w[208], w[224]); Ops::sort3(w[198], w[214], w[228]);
    Ops::sort3(w[236], w[246], w[264]); Ops::sort3(w[240], w[258], w[270]); Ops::sort3(w[244], w[260], w[277]);
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]);
    // Layer 20
    Ops::sort3(w[26], w[32], w[34]); Ops::sort3(w[38], w[42], w[47]); Ops::sort3(w[49], w[55], w[57]);
    Ops::sort3(w[63], w[67], w[71]); Ops::sort3(w[73], w[81], w[84]); Ops::sort3(w[88], w[92], w[98]);
    Ops::sort3(w[100], w[108], w[110]); Ops::sort3(w[116], w[120], w[124]); Ops::sort3(w[128], w[137], w[139]);
    Ops::sort3(w[143], w[147], w[155]); Ops::sort3(w[157], w[165], w[167]); Ops::sort3(w[173], w[179], w[183]);
    Ops::sort3(w[185], w[195], w[198]); Ops::sort3(w[204], w[208], w[214]); Ops::sort3(w[216], w[224], w[228]);
    Ops::sort3(w[236], w[240], w[244]); Ops::sort3(w[246], w[258], w[260]); Ops::sort3(w[264], w[270], w[277]);
    // Layer 21
    w[47] = Ops::max2(w[47], w[10]); w[49] = Ops::max2(w[49], w[16]); w[55] = Ops::max2(w[55], w[23]);
    w[57] = Ops::max2(w[57], w[31]); w[63] = Ops::max2(w[63], w[37]); w[67] = Ops::max2(w[67], w[46]); w[71] = Ops::max2(w[71], w[54]);
    w[73] = Ops::max2(w[73], w[62]); w[81] = Ops::max2(w[81], w[70]); w[84] = Ops::max2(w[84], w[80]); w[88] = Ops::max2(w[88], w[87]);
    w[92] = Ops::max2(w[92], w[97]); w[98] = Ops::max2(w[98], w[107]); w[100] = Ops::max2(w[100], w[115]);
    w[108] = Ops::max2(w[108], w[123]); w[110] = Ops::max2(w[110], w[136]); w[116] = Ops::max2(w[116], w[142]);
    w[120] = Ops::max2(w[120], w[154]); w[124] = Ops::max2(w[124], w[275]); w[128] = Ops::max2(w[128], w[262]);
    w[137] = Ops::max2(w[137], w[256]); w[139] = Ops::max2(w[139], w[242]); w[143] = Ops::max2(w[143], w[234]);
    w[147] = Ops::max2(w[147], w[222]); w[155] = Ops::max2(w[155], w[212]); w[157] = Ops::max2(w[157], w[202]);
    w[165] = Ops::max2(w[165], w[193]); w[167] = Ops::max2(w[167], w[181]); w[173] = Ops::max2(w[173], w[171]);
    w[179] = Ops::max2(w[179], w[163]); w[183] = Ops::max2(w[183], w[153]); w[185] = Ops::max2(w[185], w[141]);
    w[195] = Ops::max2(w[195], w[135]); w[198] = Ops::max2(w[198], w[122]); w[204] = Ops::max2(w[204], w[114]);
    w[208] = Ops::max2(w[208], w[106]); w[214] = Ops::max2(w[214], w[96]); w[216] = Ops::max2(w[216], w[86]);
    w[224] = Ops::max2(w[224], w[79]); w[228] = Ops::max2(w[228], w[69]); w[236] = Ops::max2(w[236], w[61]);
    w[240] = Ops::max2(w[240], w[53]); w[244] = Ops::max2(w[244], w[45]); w[246] = Ops::max2(w[246], w[36]);
    w[258] = Ops::max2(w[258], w[30]); w[260] = Ops::max2(w[260], w[22]); w[264] = Ops::max2(w[264], w[15]);
    w[270] = Ops::max2(w[270], w[9]); w[277] = Ops::max2(w[277], w[4]);
    // Layer 22
    Ops::sort2(w[26], w[143]); Ops::sort2(w[32], w[147]); Ops::sort2(w[34], w[155]); Ops::sort2(w[38], w[157]);
    Ops::sort2(w[42], w[165]); Ops::sort2(w[47], w[167]); Ops::sort2(w[49], w[173]); Ops::sort2(w[55], w[179]);
    Ops::sort2(w[57], w[183]); Ops::sort2(w[63], w[185]); Ops::sort2(w[67], w[195]); Ops::sort2(w[71], w[198]);
    Ops::sort2(w[73], w[204]); Ops::sort2(w[81], w[208]); Ops::sort2(w[84], w[214]); Ops::sort2(w[88], w[216]);
    Ops::sort2(w[92], w[224]); Ops::sort2(w[98], w[228]); Ops::sort3(w[0], w[100], w[236]); Ops::sort3(w[2], w[108], w[240]);
    Ops::sort3(w[5], w[110], w[244]); Ops::sort3(w[7], w[116], w[246]); Ops::sort3(w[11], w[120], w[258]);
    Ops::sort3(w[13], w[124], w[260]); Ops::sort3(w[17], w[128], w[264]); Ops::sort3(w[20], w[137], w[270]);
    Ops::sort3(w[24], w[139], w[277]);
    // Layer 23
    Ops::sort3(w[26], w[63], w[100]); Ops::sort3(w[32], w[67], w[108]); Ops::sort3(w[34], w[71], w[110]);
    Ops::sort3(w[38], w[73], w[116]); Ops::sort3(w[42], w[81], w[120]); Ops::sort3(w[47], w[84], w[124]);
    Ops::sort3(w[49], w[88], w[128]); Ops::sort3(w[55], w[92], w[137]); Ops::sort3(w[57], w[98], w[139]);
    Ops::sort3(w[143], w[185], w[236]); Ops::sort3(w[147], w[195], w[240]); Ops::sort3(w[155], w[198], w[244]);
    Ops::sort3(w[157], w[204], w[246]); Ops::sort3(w[165], w[208], w[258]); Ops::sort3(w[167], w[214], w[260]);
    Ops::sort3(w[173], w[216], w[264]); Ops::sort3(w[179], w[224], w[270]); Ops::sort3(w[183], w[228], w[277]);
    Ops::sort3(w[0], w[7], w[17]); Ops::sort3(w[2], w[11], w[20]); Ops::sort3(w[5], w[13], w[24]);
    // Layer 24
    Ops::sort3(w[26], w[38], w[49]); Ops::sort3(w[32], w[42], w[55]); Ops::sort3(w[34], w[47], w[57]);
    Ops::sort3(w[63], w[73], w[88]); Ops::sort3(w[67], w[81], w[92]); Ops::sort3(w[71], w[84], w[98]);
    Ops::sort3(w[100], w[116], w[128]); Ops::sort3(w[108], w[120], w[137]); Ops::sort3(w[110], w[124], w[139]);
    Ops::sort3(w[143], w[157], w[173]); Ops::sort3(w[147], w[165], w[179]); Ops::sort3(w[155], w[167], w[183]);
    Ops::sort3(w[185], w[204], w[216]); Ops::sort3(w[195], w[208], w[224]); Ops::sort3(w[198], w[214], w[228]);
    Ops::sort3(w[236], w[246], w[264]); Ops::sort3(w[240], w[258], w[270]); Ops::sort3(w[244], w[260], w[277]);
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[24]);
    // Layer 25
    Ops::sort3(w[26], w[32], w[34]); Ops::sort3(w[38], w[42], w[47]); Ops::sort3(w[49], w[55], w[57]);
    Ops::sort3(w[63], w[67], w[71]); Ops::sort3(w[73], w[81], w[84]); Ops::sort3(w[88], w[92], w[98]);
    Ops::sort3(w[100], w[108], w[110]); Ops::sort3(w[116], w[120], w[124]); Ops::sort3(w[128], w[137], w[139]);
    Ops::sort3(w[143], w[147], w[155]); Ops::sort3(w[157], w[165], w[167]); Ops::sort3(w[173], w[179], w[183]);
    Ops::sort3(w[185], w[195], w[198]); Ops::sort3(w[204], w[208], w[214]); Ops::sort3(w[216], w[224], w[228]);
    Ops::sort3(w[236], w[240], w[244]); Ops::sort3(w[246], w[258], w[260]); Ops::sort3(w[264], w[270], w[277]); out_elems[1] = w[0];
    out_elems[2] = w[2]; out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11];
    out_elems[6] = w[13]; out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[24];
    out_elems[10] = w[26]; out_elems[11] = w[32]; out_elems[12] = w[34]; out_elems[13] = w[38];
    out_elems[14] = w[42]; out_elems[15] = w[47]; out_elems[16] = w[49]; out_elems[17] = w[55];
    out_elems[18] = w[57]; out_elems[19] = w[63]; out_elems[20] = w[67]; out_elems[21] = w[71];
    out_elems[22] = w[73]; out_elems[23] = w[81]; out_elems[24] = w[84]; out_elems[25] = w[88];
    out_elems[26] = w[92]; out_elems[27] = w[98]; out_elems[28] = w[100]; out_elems[29] = w[108];
    out_elems[30] = w[110]; out_elems[31] = w[116]; out_elems[32] = w[120]; out_elems[33] = w[124];
    out_elems[34] = w[128]; out_elems[35] = w[137]; out_elems[36] = w[139]; out_elems[37] = w[143];
    out_elems[38] = w[147]; out_elems[39] = w[155]; out_elems[40] = w[157]; out_elems[41] = w[165];
    out_elems[42] = w[167]; out_elems[43] = w[173]; out_elems[44] = w[179]; out_elems[45] = w[183];
    out_elems[46] = w[185]; out_elems[47] = w[195]; out_elems[48] = w[198]; out_elems[49] = w[204];
    out_elems[50] = w[208]; out_elems[51] = w[214]; out_elems[52] = w[216]; out_elems[53] = w[224];
    out_elems[54] = w[228]; out_elems[55] = w[236]; out_elems[56] = w[240]; out_elems[57] = w[244];
    out_elems[58] = w[246]; out_elems[59] = w[258]; out_elems[60] = w[260]; out_elems[61] = w[264];
    out_elems[62] = w[270]; out_elems[63] = w[277];
}

// ============================================================================
// 4. Formally Verified 3D Tensor Hyperbola Top-K(A ⊕ B ⊕ C) (K = 4, 8, 16)
//    Index packing: (i << (2*shift)) | (j << shift) | k  [shift=2 for K=4, 3 for K=8, 4 for K=16]
// ============================================================================

// hyperbola3d_K4_top4_dpx3_D2: Hyperbola3D_TopK(4), H_3=13 (12 active wires), D=2, Sort3=6, Sort2=0, SM100_DPX=11, CDNA4_vmed3=9
// Verified: EXACT Monolithic 3D Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0002s, 33v/114c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola3d_topk_4_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0] + C[0], 0u);
    E w[12];
    w[0] = Ops::make(A[0] + B[1] + C[0], 4u); w[1] = Ops::make(A[1] + B[0] + C[0], 16u); w[2] = Ops::make(A[0] + B[0] + C[1], 1u);
    w[3] = Ops::make(A[0] + B[2] + C[0], 8u); w[4] = Ops::make(A[2] + B[0] + C[0], 32u); w[5] = Ops::make(A[0] + B[0] + C[2], 2u);
    w[6] = Ops::make(A[1] + B[1] + C[0], 20u); w[7] = Ops::make(A[0] + B[1] + C[1], 5u); w[8] = Ops::make(A[1] + B[0] + C[1], 17u);
    w[9] = Ops::make(A[0] + B[3] + C[0], 12u); w[10] = Ops::make(A[3] + B[0] + C[0], 48u); w[11] = Ops::make(A[0] + B[0] + C[3], 3u);
    // Layer 0
    Ops::sort3(w[0], w[1], w[2]); w[3] = Ops::max3(w[3], w[6], w[7]); w[4] = Ops::max3(w[4], w[5], w[8]);
    w[9] = Ops::max3(w[9], w[10], w[11]);
    // Layer 1
    Ops::maxmed3(w[0], w[1], w[9]); w[2] = Ops::max3(w[2], w[3], w[4]); out_elems[1] = w[0]; out_elems[2] = w[1];
    out_elems[3] = w[2];
}

// hyperbola3d_K4_sorted_top4_dpx3_D3: Hyperbola3D_SortedTopK(4), H_3=13 (12 active wires), D=3, Sort3=6, Sort2=0, SM100_DPX=12, CDNA4_vmed3=9
// Verified: EXACT Monolithic 3D Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0002s, 35v/120c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola3d_sorted_topk_4_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0] + C[0], 0u);
    E w[12];
    w[0] = Ops::make(A[0] + B[1] + C[0], 4u); w[1] = Ops::make(A[1] + B[0] + C[0], 16u); w[2] = Ops::make(A[0] + B[0] + C[1], 1u);
    w[3] = Ops::make(A[0] + B[2] + C[0], 8u); w[4] = Ops::make(A[2] + B[0] + C[0], 32u); w[5] = Ops::make(A[0] + B[0] + C[2], 2u);
    w[6] = Ops::make(A[1] + B[1] + C[0], 20u); w[7] = Ops::make(A[0] + B[1] + C[1], 5u); w[8] = Ops::make(A[1] + B[0] + C[1], 17u);
    w[9] = Ops::make(A[0] + B[3] + C[0], 12u); w[10] = Ops::make(A[3] + B[0] + C[0], 48u); w[11] = Ops::make(A[0] + B[0] + C[3], 3u);
    // Layer 0
    Ops::maxmed3(w[1], w[2], w[3]); w[7] = Ops::max3(w[7], w[8], w[9]);
    // Layer 1
    Ops::maxmed3(w[0], w[1], w[10]); w[2] = Ops::max3(w[2], w[6], w[11]); w[4] = Ops::max3(w[4], w[5], w[7]);
    // Layer 2
    Ops::maxmed3(w[1], w[2], w[4]); out_elems[1] = w[0]; out_elems[2] = w[1]; out_elems[3] = w[2];
}

// hyperbola3d_K8_top8_dpx3_D8: Hyperbola3D_TopK(8), H_3=38 (37 active wires), D=8, Sort3=10, Sort2=39, SM100_DPX=88, CDNA4_vmed3=78
// Verified: EXACT Monolithic 3D Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0011s, 148v/468c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola3d_topk_8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0] + C[0], 0u);
    E w[37];
    w[0] = Ops::make(A[0] + B[1] + C[0], 8u); w[1] = Ops::make(A[1] + B[0] + C[0], 64u); w[2] = Ops::make(A[0] + B[0] + C[1], 1u);
    w[3] = Ops::make(A[0] + B[2] + C[0], 16u); w[4] = Ops::make(A[2] + B[0] + C[0], 128u); w[5] = Ops::make(A[0] + B[0] + C[2], 2u);
    w[6] = Ops::make(A[1] + B[1] + C[0], 72u); w[7] = Ops::make(A[0] + B[1] + C[1], 9u); w[8] = Ops::make(A[1] + B[0] + C[1], 65u);
    w[9] = Ops::make(A[0] + B[3] + C[0], 24u); w[10] = Ops::make(A[3] + B[0] + C[0], 192u); w[11] = Ops::make(A[0] + B[0] + C[3], 3u);
    w[12] = Ops::make(A[0] + B[4] + C[0], 32u); w[13] = Ops::make(A[4] + B[0] + C[0], 256u); w[14] = Ops::make(A[0] + B[0] + C[4], 4u);
    w[15] = Ops::make(A[1] + B[2] + C[0], 80u); w[16] = Ops::make(A[2] + B[1] + C[0], 136u);
    w[17] = Ops::make(A[0] + B[2] + C[1], 17u); w[18] = Ops::make(A[2] + B[0] + C[1], 129u);
    w[19] = Ops::make(A[0] + B[1] + C[2], 10u); w[20] = Ops::make(A[1] + B[0] + C[2], 66u); w[21] = Ops::make(A[0] + B[5] + C[0], 40u);
    w[22] = Ops::make(A[5] + B[0] + C[0], 320u); w[23] = Ops::make(A[0] + B[0] + C[5], 5u); w[24] = Ops::make(A[0] + B[6] + C[0], 48u);
    w[25] = Ops::make(A[6] + B[0] + C[0], 384u); w[26] = Ops::make(A[0] + B[0] + C[6], 6u); w[27] = Ops::make(A[1] + B[1] + C[1], 73u);
    w[28] = Ops::make(A[1] + B[3] + C[0], 88u); w[29] = Ops::make(A[3] + B[1] + C[0], 200u);
    w[30] = Ops::make(A[0] + B[3] + C[1], 25u); w[31] = Ops::make(A[3] + B[0] + C[1], 193u);
    w[32] = Ops::make(A[0] + B[1] + C[3], 11u); w[33] = Ops::make(A[1] + B[0] + C[3], 67u); w[34] = Ops::make(A[0] + B[7] + C[0], 56u);
    w[35] = Ops::make(A[7] + B[0] + C[0], 448u); w[36] = Ops::make(A[0] + B[0] + C[7], 7u);
    // Layer 0
    w[15] = Ops::max2(w[15], w[29]); w[28] = Ops::max2(w[28], w[16]); w[20] = Ops::max2(w[20], w[31]);
    w[33] = Ops::max2(w[33], w[18]); w[19] = Ops::max2(w[19], w[30]); w[32] = Ops::max2(w[32], w[17]); w[1] = Ops::max2(w[1], w[34]);
    w[4] = Ops::max2(w[4], w[24]); w[10] = Ops::max2(w[10], w[21]); w[13] = Ops::max2(w[13], w[12]); w[22] = Ops::max2(w[22], w[9]);
    w[25] = Ops::max2(w[25], w[3]); w[35] = Ops::max2(w[35], w[0]); w[36] = Ops::max2(w[36], w[6]);
    // Layer 1
    Ops::sort2(w[15], w[28]); Ops::sort2(w[20], w[33]); Ops::sort2(w[19], w[32]); Ops::sort2(w[4], w[22]);
    Ops::sort2(w[10], w[25]); Ops::sort3(w[1], w[13], w[35]); Ops::sort3(w[2], w[14], w[36]);
    // Layer 2
    w[15] = Ops::max2(w[15], w[27]); Ops::sort3(w[4], w[10], w[13]); Ops::sort3(w[22], w[25], w[35]); w[8] = Ops::max2(w[8], w[32]);
    w[20] = Ops::max2(w[20], w[19]); w[33] = Ops::max2(w[33], w[7]); w[23] = Ops::max2(w[23], w[28]);
    // Layer 3
    Ops::sort3(w[8], w[20], w[33]); w[26] = Ops::max2(w[26], w[15]); Ops::sort2(w[5], w[23]);
    // Layer 4
    w[22] = Ops::max2(w[22], w[33]); w[25] = Ops::max2(w[25], w[20]); w[35] = Ops::max2(w[35], w[8]); Ops::sort2(w[11], w[26]);
    // Layer 5
    Ops::sort2(w[4], w[22]); Ops::sort2(w[10], w[25]); Ops::sort3(w[1], w[13], w[35]); Ops::sort3(w[5], w[11], w[14]);
    Ops::sort3(w[23], w[26], w[36]);
    // Layer 6
    Ops::sort3(w[4], w[10], w[13]); Ops::sort3(w[22], w[25], w[35]); w[1] = Ops::max2(w[1], w[36]);
    // Layer 7
    w[4] = Ops::max2(w[4], w[26]); w[10] = Ops::max2(w[10], w[23]); w[13] = Ops::max2(w[13], w[14]); w[22] = Ops::max2(w[22], w[11]);
    w[25] = Ops::max2(w[25], w[5]); w[35] = Ops::max2(w[35], w[2]); out_elems[1] = w[1]; out_elems[2] = w[4];
    out_elems[3] = w[10]; out_elems[4] = w[13]; out_elems[5] = w[22]; out_elems[6] = w[25];
    out_elems[7] = w[35];
}

// hyperbola3d_K8_sorted_top8_dpx3_D10: Hyperbola3D_SortedTopK(8), H_3=38 (37 active wires), D=10, Sort3=13, Sort2=41, SM100_DPX=104, CDNA4_vmed3=91
// Verified: EXACT Monolithic 3D Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0012s, 167v/540c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola3d_sorted_topk_8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0] + C[0], 0u);
    E w[37];
    w[0] = Ops::make(A[0] + B[1] + C[0], 8u); w[1] = Ops::make(A[1] + B[0] + C[0], 64u); w[2] = Ops::make(A[0] + B[0] + C[1], 1u);
    w[3] = Ops::make(A[0] + B[2] + C[0], 16u); w[4] = Ops::make(A[2] + B[0] + C[0], 128u); w[5] = Ops::make(A[0] + B[0] + C[2], 2u);
    w[6] = Ops::make(A[1] + B[1] + C[0], 72u); w[7] = Ops::make(A[0] + B[1] + C[1], 9u); w[8] = Ops::make(A[1] + B[0] + C[1], 65u);
    w[9] = Ops::make(A[0] + B[3] + C[0], 24u); w[10] = Ops::make(A[3] + B[0] + C[0], 192u); w[11] = Ops::make(A[0] + B[0] + C[3], 3u);
    w[12] = Ops::make(A[0] + B[4] + C[0], 32u); w[13] = Ops::make(A[4] + B[0] + C[0], 256u); w[14] = Ops::make(A[0] + B[0] + C[4], 4u);
    w[15] = Ops::make(A[1] + B[2] + C[0], 80u); w[16] = Ops::make(A[2] + B[1] + C[0], 136u);
    w[17] = Ops::make(A[0] + B[2] + C[1], 17u); w[18] = Ops::make(A[2] + B[0] + C[1], 129u);
    w[19] = Ops::make(A[0] + B[1] + C[2], 10u); w[20] = Ops::make(A[1] + B[0] + C[2], 66u); w[21] = Ops::make(A[0] + B[5] + C[0], 40u);
    w[22] = Ops::make(A[5] + B[0] + C[0], 320u); w[23] = Ops::make(A[0] + B[0] + C[5], 5u); w[24] = Ops::make(A[0] + B[6] + C[0], 48u);
    w[25] = Ops::make(A[6] + B[0] + C[0], 384u); w[26] = Ops::make(A[0] + B[0] + C[6], 6u); w[27] = Ops::make(A[1] + B[1] + C[1], 73u);
    w[28] = Ops::make(A[1] + B[3] + C[0], 88u); w[29] = Ops::make(A[3] + B[1] + C[0], 200u);
    w[30] = Ops::make(A[0] + B[3] + C[1], 25u); w[31] = Ops::make(A[3] + B[0] + C[1], 193u);
    w[32] = Ops::make(A[0] + B[1] + C[3], 11u); w[33] = Ops::make(A[1] + B[0] + C[3], 67u); w[34] = Ops::make(A[0] + B[7] + C[0], 56u);
    w[35] = Ops::make(A[7] + B[0] + C[0], 448u); w[36] = Ops::make(A[0] + B[0] + C[7], 7u);
    // Layer 0
    w[15] = Ops::max2(w[15], w[29]); w[28] = Ops::max2(w[28], w[16]); w[20] = Ops::max2(w[20], w[31]);
    w[33] = Ops::max2(w[33], w[18]); w[19] = Ops::max2(w[19], w[30]); w[32] = Ops::max2(w[32], w[17]); w[1] = Ops::max2(w[1], w[34]);
    w[4] = Ops::max2(w[4], w[24]); w[10] = Ops::max2(w[10], w[21]); w[13] = Ops::max2(w[13], w[12]); w[22] = Ops::max2(w[22], w[9]);
    w[25] = Ops::max2(w[25], w[3]); w[35] = Ops::max2(w[35], w[0]); w[36] = Ops::max2(w[36], w[6]);
    // Layer 1
    Ops::sort2(w[15], w[28]); Ops::sort2(w[20], w[33]); Ops::sort2(w[19], w[32]); Ops::sort2(w[4], w[22]);
    Ops::sort2(w[10], w[25]); Ops::sort3(w[1], w[13], w[35]); Ops::sort3(w[2], w[14], w[36]);
    // Layer 2
    w[15] = Ops::max2(w[15], w[27]); Ops::sort3(w[4], w[10], w[13]); Ops::sort3(w[22], w[25], w[35]); w[8] = Ops::max2(w[8], w[32]);
    w[20] = Ops::max2(w[20], w[19]); w[33] = Ops::max2(w[33], w[7]); w[23] = Ops::max2(w[23], w[28]);
    // Layer 3
    Ops::sort3(w[8], w[20], w[33]); w[26] = Ops::max2(w[26], w[15]); Ops::sort2(w[5], w[23]);
    // Layer 4
    w[22] = Ops::max2(w[22], w[33]); w[25] = Ops::max2(w[25], w[20]); w[35] = Ops::max2(w[35], w[8]); Ops::sort2(w[11], w[26]);
    // Layer 5
    Ops::sort2(w[4], w[22]); Ops::sort2(w[10], w[25]); Ops::sort3(w[1], w[13], w[35]); Ops::sort3(w[5], w[11], w[14]);
    Ops::sort3(w[23], w[26], w[36]);
    // Layer 6
    Ops::sort3(w[4], w[10], w[13]); Ops::sort3(w[22], w[25], w[35]); w[1] = Ops::max2(w[1], w[36]);
    // Layer 7
    w[4] = Ops::max2(w[4], w[26]); w[10] = Ops::max2(w[10], w[23]); w[13] = Ops::max2(w[13], w[14]); w[22] = Ops::max2(w[22], w[11]);
    w[25] = Ops::max2(w[25], w[5]); w[35] = Ops::max2(w[35], w[2]);
    // Layer 8
    Ops::sort2(w[4], w[22]); Ops::sort2(w[10], w[25]); Ops::sort3(w[1], w[13], w[35]);
    // Layer 9
    Ops::sort3(w[4], w[10], w[13]); Ops::sort3(w[22], w[25], w[35]); out_elems[1] = w[1]; out_elems[2] = w[4];
    out_elems[3] = w[10]; out_elems[4] = w[13]; out_elems[5] = w[22]; out_elems[6] = w[25];
    out_elems[7] = w[35];
}

// hyperbola3d_K16_top16_dpx3_D12: Hyperbola3D_TopK(16), H_3=110 (109 active wires), D=12, Sort3=78, Sort2=102, SM100_DPX=409, CDNA4_vmed3=344
// Verified: EXACT Monolithic 3D Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0419s, 550v/1996c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola3d_topk_16_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0] + C[0], 0u);
    E w[109];
    w[0] = Ops::make(A[0] + B[1] + C[0], 16u); w[1] = Ops::make(A[1] + B[0] + C[0], 256u); w[2] = Ops::make(A[0] + B[0] + C[1], 1u);
    w[3] = Ops::make(A[0] + B[2] + C[0], 32u); w[4] = Ops::make(A[2] + B[0] + C[0], 512u); w[5] = Ops::make(A[0] + B[0] + C[2], 2u);
    w[6] = Ops::make(A[1] + B[1] + C[0], 272u); w[7] = Ops::make(A[0] + B[1] + C[1], 17u); w[8] = Ops::make(A[1] + B[0] + C[1], 257u);
    w[9] = Ops::make(A[0] + B[3] + C[0], 48u); w[10] = Ops::make(A[3] + B[0] + C[0], 768u); w[11] = Ops::make(A[0] + B[0] + C[3], 3u);
    w[12] = Ops::make(A[0] + B[4] + C[0], 64u); w[13] = Ops::make(A[4] + B[0] + C[0], 1024u);
    w[14] = Ops::make(A[0] + B[0] + C[4], 4u); w[15] = Ops::make(A[1] + B[2] + C[0], 288u);
    w[16] = Ops::make(A[2] + B[1] + C[0], 528u); w[17] = Ops::make(A[0] + B[2] + C[1], 33u);
    w[18] = Ops::make(A[2] + B[0] + C[1], 513u); w[19] = Ops::make(A[0] + B[1] + C[2], 18u);
    w[20] = Ops::make(A[1] + B[0] + C[2], 258u); w[21] = Ops::make(A[0] + B[5] + C[0], 80u);
    w[22] = Ops::make(A[5] + B[0] + C[0], 1280u); w[23] = Ops::make(A[0] + B[0] + C[5], 5u);
    w[24] = Ops::make(A[0] + B[6] + C[0], 96u); w[25] = Ops::make(A[6] + B[0] + C[0], 1536u);
    w[26] = Ops::make(A[0] + B[0] + C[6], 6u); w[27] = Ops::make(A[1] + B[1] + C[1], 273u);
    w[28] = Ops::make(A[1] + B[3] + C[0], 304u); w[29] = Ops::make(A[3] + B[1] + C[0], 784u);
    w[30] = Ops::make(A[0] + B[3] + C[1], 49u); w[31] = Ops::make(A[3] + B[0] + C[1], 769u);
    w[32] = Ops::make(A[0] + B[1] + C[3], 19u); w[33] = Ops::make(A[1] + B[0] + C[3], 259u);
    w[34] = Ops::make(A[0] + B[7] + C[0], 112u); w[35] = Ops::make(A[7] + B[0] + C[0], 1792u);
    w[36] = Ops::make(A[0] + B[0] + C[7], 7u); w[37] = Ops::make(A[2] + B[2] + C[0], 544u); w[38] = Ops::make(A[0] + B[2] + C[2], 34u);
    w[39] = Ops::make(A[2] + B[0] + C[2], 514u); w[40] = Ops::make(A[0] + B[8] + C[0], 128u);
    w[41] = Ops::make(A[8] + B[0] + C[0], 2048u); w[42] = Ops::make(A[0] + B[0] + C[8], 8u);
    w[43] = Ops::make(A[1] + B[4] + C[0], 320u); w[44] = Ops::make(A[4] + B[1] + C[0], 1040u);
    w[45] = Ops::make(A[0] + B[4] + C[1], 65u); w[46] = Ops::make(A[4] + B[0] + C[1], 1025u);
    w[47] = Ops::make(A[0] + B[1] + C[4], 20u); w[48] = Ops::make(A[1] + B[0] + C[4], 260u);
    w[49] = Ops::make(A[0] + B[9] + C[0], 144u); w[50] = Ops::make(A[9] + B[0] + C[0], 2304u);
    w[51] = Ops::make(A[0] + B[0] + C[9], 9u); w[52] = Ops::make(A[0] + B[10] + C[0], 160u);
    w[53] = Ops::make(A[10] + B[0] + C[0], 2560u); w[54] = Ops::make(A[0] + B[0] + C[10], 10u);
    w[55] = Ops::make(A[1] + B[2] + C[1], 289u); w[56] = Ops::make(A[2] + B[1] + C[1], 529u);
    w[57] = Ops::make(A[1] + B[1] + C[2], 274u); w[58] = Ops::make(A[2] + B[3] + C[0], 560u);
    w[59] = Ops::make(A[3] + B[2] + C[0], 800u); w[60] = Ops::make(A[0] + B[3] + C[2], 50u);
    w[61] = Ops::make(A[3] + B[0] + C[2], 770u); w[62] = Ops::make(A[0] + B[2] + C[3], 35u);
    w[63] = Ops::make(A[2] + B[0] + C[3], 515u); w[64] = Ops::make(A[1] + B[5] + C[0], 336u);
    w[65] = Ops::make(A[5] + B[1] + C[0], 1296u); w[66] = Ops::make(A[0] + B[5] + C[1], 81u);
    w[67] = Ops::make(A[5] + B[0] + C[1], 1281u); w[68] = Ops::make(A[0] + B[1] + C[5], 21u);
    w[69] = Ops::make(A[1] + B[0] + C[5], 261u); w[70] = Ops::make(A[0] + B[11] + C[0], 176u);
    w[71] = Ops::make(A[11] + B[0] + C[0], 2816u); w[72] = Ops::make(A[0] + B[0] + C[11], 11u);
    w[73] = Ops::make(A[0] + B[12] + C[0], 192u); w[74] = Ops::make(A[12] + B[0] + C[0], 3072u);
    w[75] = Ops::make(A[0] + B[0] + C[12], 12u); w[76] = Ops::make(A[1] + B[6] + C[0], 352u);
    w[77] = Ops::make(A[6] + B[1] + C[0], 1552u); w[78] = Ops::make(A[0] + B[6] + C[1], 97u);
    w[79] = Ops::make(A[6] + B[0] + C[1], 1537u); w[80] = Ops::make(A[0] + B[1] + C[6], 22u);
    w[81] = Ops::make(A[1] + B[0] + C[6], 262u); w[82] = Ops::make(A[0] + B[13] + C[0], 208u);
    w[83] = Ops::make(A[13] + B[0] + C[0], 3328u); w[84] = Ops::make(A[0] + B[0] + C[13], 13u);
    w[85] = Ops::make(A[2] + B[4] + C[0], 576u); w[86] = Ops::make(A[4] + B[2] + C[0], 1056u);
    w[87] = Ops::make(A[0] + B[4] + C[2], 66u); w[88] = Ops::make(A[4] + B[0] + C[2], 1026u);
    w[89] = Ops::make(A[0] + B[2] + C[4], 36u); w[90] = Ops::make(A[2] + B[0] + C[4], 516u);
    w[91] = Ops::make(A[0] + B[14] + C[0], 224u); w[92] = Ops::make(A[14] + B[0] + C[0], 3584u);
    w[93] = Ops::make(A[0] + B[0] + C[14], 14u); w[94] = Ops::make(A[1] + B[3] + C[1], 305u);
    w[95] = Ops::make(A[3] + B[1] + C[1], 785u); w[96] = Ops::make(A[1] + B[1] + C[3], 275u);
    w[97] = Ops::make(A[3] + B[3] + C[0], 816u); w[98] = Ops::make(A[0] + B[3] + C[3], 51u);
    w[99] = Ops::make(A[3] + B[0] + C[3], 771u); w[100] = Ops::make(A[1] + B[7] + C[0], 368u);
    w[101] = Ops::make(A[7] + B[1] + C[0], 1808u); w[102] = Ops::make(A[0] + B[7] + C[1], 113u);
    w[103] = Ops::make(A[7] + B[0] + C[1], 1793u); w[104] = Ops::make(A[0] + B[1] + C[7], 23u);
    w[105] = Ops::make(A[1] + B[0] + C[7], 263u); w[106] = Ops::make(A[0] + B[15] + C[0], 240u);
    w[107] = Ops::make(A[15] + B[0] + C[0], 3840u); w[108] = Ops::make(A[0] + B[0] + C[15], 15u);
    // Layer 0
    Ops::sort2(w[15], w[16]); w[28] = Ops::max2(w[28], w[86]); w[97] = Ops::max2(w[97], w[101]); Ops::maxmed3(w[29], w[37], w[76]);
    Ops::sort3(w[43], w[44], w[64]); Ops::maxmin3(w[58], w[65], w[100]); Ops::maxmed3(w[59], w[77], w[85]); Ops::sort2(w[20], w[18]);
    w[33] = Ops::max2(w[33], w[88]); w[99] = Ops::max2(w[99], w[103]); Ops::maxmed3(w[31], w[39], w[81]);
    Ops::sort3(w[48], w[46], w[69]); Ops::maxmin3(w[63], w[67], w[105]); Ops::maxmed3(w[61], w[79], w[90]); Ops::sort2(w[19], w[17]);
    w[32] = Ops::max2(w[32], w[87]); w[98] = Ops::max2(w[98], w[102]); Ops::maxmed3(w[30], w[38], w[80]);
    Ops::sort3(w[47], w[45], w[68]); Ops::maxmin3(w[62], w[66], w[104]); Ops::maxmed3(w[60], w[78], w[89]);
    Ops::maxmed3(w[55], w[57], w[95]); w[56] = Ops::max3(w[56], w[94], w[96]); w[1] = Ops::max2(w[1], w[106]);
    w[4] = Ops::max2(w[4], w[91]); w[10] = Ops::max2(w[10], w[82]); w[13] = Ops::max2(w[13], w[73]); w[22] = Ops::max2(w[22], w[70]);
    w[25] = Ops::max2(w[25], w[52]); w[35] = Ops::max2(w[35], w[49]); w[41] = Ops::max2(w[41], w[40]); w[50] = Ops::max2(w[50], w[34]);
    w[53] = Ops::max2(w[53], w[24]); w[71] = Ops::max2(w[71], w[21]); w[74] = Ops::max2(w[74], w[12]); w[83] = Ops::max2(w[83], w[9]);
    w[92] = Ops::max2(w[92], w[3]); w[107] = Ops::max2(w[107], w[0]); w[108] = Ops::max2(w[108], w[27]);
    // Layer 1
    Ops::sort3(w[28], w[37], w[43]); Ops::sort3(w[44], w[58], w[59]); w[77] = Ops::max3(w[77], w[97], w[100]);
    Ops::sort3(w[33], w[39], w[48]); Ops::sort3(w[46], w[63], w[61]); w[79] = Ops::max3(w[79], w[99], w[105]);
    Ops::sort3(w[32], w[38], w[47]); Ops::sort3(w[45], w[62], w[60]); w[78] = Ops::max3(w[78], w[98], w[104]);
    Ops::maxmed3(w[55], w[56], w[57]); Ops::sort2(w[1], w[53]); Ops::sort2(w[4], w[71]); Ops::sort2(w[10], w[74]);
    Ops::sort2(w[13], w[83]); Ops::sort2(w[22], w[92]); Ops::sort2(w[25], w[107]); Ops::sort2(w[26], w[108]);
    // Layer 2
    Ops::sort3(w[16], w[28], w[44]); Ops::sort3(w[29], w[37], w[77]); Ops::maxmed3(w[43], w[58], w[64]);
    Ops::sort3(w[18], w[33], w[46]); Ops::sort3(w[31], w[39], w[79]); Ops::maxmed3(w[48], w[63], w[69]);
    Ops::sort3(w[17], w[32], w[45]); Ops::sort3(w[30], w[38], w[78]); Ops::maxmed3(w[47], w[62], w[68]); Ops::sort2(w[1], w[13]);
    Ops::sort2(w[4], w[22]); Ops::sort2(w[10], w[25]); Ops::sort3(w[35], w[53], w[83]); Ops::sort3(w[41], w[71], w[92]);
    Ops::sort3(w[50], w[74], w[107]); w[84] = Ops::max2(w[84], w[56]); w[93] = Ops::max2(w[93], w[55]); Ops::sort2(w[11], w[26]);
    Ops::sort3(w[51], w[75], w[108]);
    // Layer 3
    Ops::sort3(w[16], w[28], w[29]); Ops::sort3(w[37], w[43], w[44]); w[58] = Ops::max3(w[58], w[59], w[77]);
    Ops::sort3(w[18], w[33], w[31]); Ops::sort3(w[39], w[48], w[46]); w[63] = Ops::max3(w[63], w[61], w[79]);
    Ops::sort3(w[17], w[32], w[30]); Ops::sort3(w[38], w[47], w[45]); w[62] = Ops::max3(w[62], w[60], w[78]);
    Ops::sort3(w[1], w[4], w[10]); Ops::sort3(w[13], w[22], w[25]); Ops::sort3(w[35], w[41], w[50]); Ops::sort3(w[53], w[71], w[74]);
    Ops::sort3(w[83], w[92], w[107]); Ops::sort2(w[14], w[84]); Ops::sort2(w[23], w[93]);
    // Layer 4
    w[43] = Ops::max2(w[43], w[63]); w[44] = Ops::max2(w[44], w[46]); w[58] = Ops::max2(w[58], w[48]); Ops::sort2(w[6], w[39]);
    Ops::sort2(w[15], w[31]); Ops::sort2(w[16], w[33]); Ops::sort2(w[28], w[18]); Ops::sort2(w[29], w[20]);
    Ops::sort2(w[37], w[8]); w[35] = Ops::max2(w[35], w[62]); w[41] = Ops::max2(w[41], w[45]); w[50] = Ops::max2(w[50], w[47]);
    w[53] = Ops::max2(w[53], w[38]); w[71] = Ops::max2(w[71], w[30]); w[74] = Ops::max2(w[74], w[32]); w[83] = Ops::max2(w[83], w[17]);
    w[92] = Ops::max2(w[92], w[19]); w[107] = Ops::max2(w[107], w[7]); Ops::sort2(w[5], w[23]); Ops::sort3(w[42], w[72], w[93]);
    // Layer 5
    Ops::sort2(w[6], w[28]); Ops::sort2(w[15], w[29]); Ops::sort2(w[16], w[37]); w[43] = Ops::max3(w[43], w[39], w[18]);
    w[44] = Ops::max3(w[44], w[31], w[20]); w[58] = Ops::max3(w[58], w[33], w[8]); Ops::sort2(w[4], w[71]); Ops::sort2(w[10], w[74]);
    Ops::sort2(w[13], w[83]); Ops::sort2(w[22], w[92]); Ops::sort2(w[25], w[107]); Ops::sort3(w[2], w[5], w[11]);
    Ops::sort3(w[14], w[23], w[26]); Ops::sort3(w[36], w[42], w[51]); Ops::sort3(w[54], w[72], w[75]);
    // Layer 6
    Ops::sort3(w[6], w[15], w[16]); Ops::sort3(w[28], w[29], w[37]); Ops::sort3(w[43], w[44], w[58]); Ops::sort2(w[4], w[22]);
    Ops::sort2(w[10], w[25]); Ops::sort3(w[35], w[53], w[83]); Ops::sort3(w[41], w[71], w[92]); Ops::sort3(w[50], w[74], w[107]);
    // Layer 7
    Ops::sort3(w[1], w[4], w[10]); Ops::sort3(w[13], w[22], w[25]); Ops::sort3(w[35], w[41], w[50]); Ops::sort3(w[53], w[71], w[74]);
    Ops::sort3(w[83], w[92], w[107]); w[36] = Ops::max2(w[36], w[58]); w[42] = Ops::max2(w[42], w[44]);
    w[51] = Ops::max2(w[51], w[43]); w[54] = Ops::max2(w[54], w[37]); w[72] = Ops::max2(w[72], w[29]); w[75] = Ops::max2(w[75], w[28]);
    w[84] = Ops::max2(w[84], w[16]); w[93] = Ops::max2(w[93], w[15]); w[108] = Ops::max2(w[108], w[6]);
    // Layer 8
    Ops::sort2(w[2], w[54]); Ops::sort2(w[5], w[72]); Ops::sort2(w[11], w[75]); Ops::sort2(w[14], w[84]);
    Ops::sort2(w[23], w[93]); Ops::sort2(w[26], w[108]);
    // Layer 9
    Ops::sort2(w[2], w[14]); Ops::sort2(w[5], w[23]); Ops::sort2(w[11], w[26]); Ops::sort3(w[36], w[54], w[84]);
    Ops::sort3(w[42], w[72], w[93]); Ops::sort3(w[51], w[75], w[108]);
    // Layer 10
    Ops::sort3(w[2], w[5], w[11]); Ops::sort3(w[14], w[23], w[26]); Ops::sort3(w[36], w[42], w[51]); Ops::sort3(w[54], w[72], w[75]);
    Ops::sort3(w[84], w[93], w[108]);
    // Layer 11
    w[1] = Ops::max2(w[1], w[108]); w[4] = Ops::max2(w[4], w[93]); w[10] = Ops::max2(w[10], w[84]); w[13] = Ops::max2(w[13], w[75]);
    w[22] = Ops::max2(w[22], w[72]); w[25] = Ops::max2(w[25], w[54]); w[35] = Ops::max2(w[35], w[51]); w[41] = Ops::max2(w[41], w[42]);
    w[50] = Ops::max2(w[50], w[36]); w[53] = Ops::max2(w[53], w[26]); w[71] = Ops::max2(w[71], w[23]); w[74] = Ops::max2(w[74], w[14]);
    w[83] = Ops::max2(w[83], w[11]); w[92] = Ops::max2(w[92], w[5]); w[107] = Ops::max2(w[107], w[2]); out_elems[1] = w[1];
    out_elems[2] = w[4]; out_elems[3] = w[10]; out_elems[4] = w[13]; out_elems[5] = w[22];
    out_elems[6] = w[25]; out_elems[7] = w[35]; out_elems[8] = w[41]; out_elems[9] = w[50];
    out_elems[10] = w[53]; out_elems[11] = w[71]; out_elems[12] = w[74]; out_elems[13] = w[83];
    out_elems[14] = w[92]; out_elems[15] = w[107];
}

// hyperbola3d_K16_sorted_top16_dpx3_D15: Hyperbola3D_SortedTopK(16), H_3=110 (109 active wires), D=15, Sort3=86, Sort2=111, SM100_DPX=459, CDNA4_vmed3=386
// Verified: EXACT Monolithic 3D Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0512s, 606v/2204c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola3d_sorted_topk_16_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B, const float* __restrict__ C,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0] + C[0], 0u);
    E w[109];
    w[0] = Ops::make(A[0] + B[1] + C[0], 16u); w[1] = Ops::make(A[1] + B[0] + C[0], 256u); w[2] = Ops::make(A[0] + B[0] + C[1], 1u);
    w[3] = Ops::make(A[0] + B[2] + C[0], 32u); w[4] = Ops::make(A[2] + B[0] + C[0], 512u); w[5] = Ops::make(A[0] + B[0] + C[2], 2u);
    w[6] = Ops::make(A[1] + B[1] + C[0], 272u); w[7] = Ops::make(A[0] + B[1] + C[1], 17u); w[8] = Ops::make(A[1] + B[0] + C[1], 257u);
    w[9] = Ops::make(A[0] + B[3] + C[0], 48u); w[10] = Ops::make(A[3] + B[0] + C[0], 768u); w[11] = Ops::make(A[0] + B[0] + C[3], 3u);
    w[12] = Ops::make(A[0] + B[4] + C[0], 64u); w[13] = Ops::make(A[4] + B[0] + C[0], 1024u);
    w[14] = Ops::make(A[0] + B[0] + C[4], 4u); w[15] = Ops::make(A[1] + B[2] + C[0], 288u);
    w[16] = Ops::make(A[2] + B[1] + C[0], 528u); w[17] = Ops::make(A[0] + B[2] + C[1], 33u);
    w[18] = Ops::make(A[2] + B[0] + C[1], 513u); w[19] = Ops::make(A[0] + B[1] + C[2], 18u);
    w[20] = Ops::make(A[1] + B[0] + C[2], 258u); w[21] = Ops::make(A[0] + B[5] + C[0], 80u);
    w[22] = Ops::make(A[5] + B[0] + C[0], 1280u); w[23] = Ops::make(A[0] + B[0] + C[5], 5u);
    w[24] = Ops::make(A[0] + B[6] + C[0], 96u); w[25] = Ops::make(A[6] + B[0] + C[0], 1536u);
    w[26] = Ops::make(A[0] + B[0] + C[6], 6u); w[27] = Ops::make(A[1] + B[1] + C[1], 273u);
    w[28] = Ops::make(A[1] + B[3] + C[0], 304u); w[29] = Ops::make(A[3] + B[1] + C[0], 784u);
    w[30] = Ops::make(A[0] + B[3] + C[1], 49u); w[31] = Ops::make(A[3] + B[0] + C[1], 769u);
    w[32] = Ops::make(A[0] + B[1] + C[3], 19u); w[33] = Ops::make(A[1] + B[0] + C[3], 259u);
    w[34] = Ops::make(A[0] + B[7] + C[0], 112u); w[35] = Ops::make(A[7] + B[0] + C[0], 1792u);
    w[36] = Ops::make(A[0] + B[0] + C[7], 7u); w[37] = Ops::make(A[2] + B[2] + C[0], 544u); w[38] = Ops::make(A[0] + B[2] + C[2], 34u);
    w[39] = Ops::make(A[2] + B[0] + C[2], 514u); w[40] = Ops::make(A[0] + B[8] + C[0], 128u);
    w[41] = Ops::make(A[8] + B[0] + C[0], 2048u); w[42] = Ops::make(A[0] + B[0] + C[8], 8u);
    w[43] = Ops::make(A[1] + B[4] + C[0], 320u); w[44] = Ops::make(A[4] + B[1] + C[0], 1040u);
    w[45] = Ops::make(A[0] + B[4] + C[1], 65u); w[46] = Ops::make(A[4] + B[0] + C[1], 1025u);
    w[47] = Ops::make(A[0] + B[1] + C[4], 20u); w[48] = Ops::make(A[1] + B[0] + C[4], 260u);
    w[49] = Ops::make(A[0] + B[9] + C[0], 144u); w[50] = Ops::make(A[9] + B[0] + C[0], 2304u);
    w[51] = Ops::make(A[0] + B[0] + C[9], 9u); w[52] = Ops::make(A[0] + B[10] + C[0], 160u);
    w[53] = Ops::make(A[10] + B[0] + C[0], 2560u); w[54] = Ops::make(A[0] + B[0] + C[10], 10u);
    w[55] = Ops::make(A[1] + B[2] + C[1], 289u); w[56] = Ops::make(A[2] + B[1] + C[1], 529u);
    w[57] = Ops::make(A[1] + B[1] + C[2], 274u); w[58] = Ops::make(A[2] + B[3] + C[0], 560u);
    w[59] = Ops::make(A[3] + B[2] + C[0], 800u); w[60] = Ops::make(A[0] + B[3] + C[2], 50u);
    w[61] = Ops::make(A[3] + B[0] + C[2], 770u); w[62] = Ops::make(A[0] + B[2] + C[3], 35u);
    w[63] = Ops::make(A[2] + B[0] + C[3], 515u); w[64] = Ops::make(A[1] + B[5] + C[0], 336u);
    w[65] = Ops::make(A[5] + B[1] + C[0], 1296u); w[66] = Ops::make(A[0] + B[5] + C[1], 81u);
    w[67] = Ops::make(A[5] + B[0] + C[1], 1281u); w[68] = Ops::make(A[0] + B[1] + C[5], 21u);
    w[69] = Ops::make(A[1] + B[0] + C[5], 261u); w[70] = Ops::make(A[0] + B[11] + C[0], 176u);
    w[71] = Ops::make(A[11] + B[0] + C[0], 2816u); w[72] = Ops::make(A[0] + B[0] + C[11], 11u);
    w[73] = Ops::make(A[0] + B[12] + C[0], 192u); w[74] = Ops::make(A[12] + B[0] + C[0], 3072u);
    w[75] = Ops::make(A[0] + B[0] + C[12], 12u); w[76] = Ops::make(A[1] + B[6] + C[0], 352u);
    w[77] = Ops::make(A[6] + B[1] + C[0], 1552u); w[78] = Ops::make(A[0] + B[6] + C[1], 97u);
    w[79] = Ops::make(A[6] + B[0] + C[1], 1537u); w[80] = Ops::make(A[0] + B[1] + C[6], 22u);
    w[81] = Ops::make(A[1] + B[0] + C[6], 262u); w[82] = Ops::make(A[0] + B[13] + C[0], 208u);
    w[83] = Ops::make(A[13] + B[0] + C[0], 3328u); w[84] = Ops::make(A[0] + B[0] + C[13], 13u);
    w[85] = Ops::make(A[2] + B[4] + C[0], 576u); w[86] = Ops::make(A[4] + B[2] + C[0], 1056u);
    w[87] = Ops::make(A[0] + B[4] + C[2], 66u); w[88] = Ops::make(A[4] + B[0] + C[2], 1026u);
    w[89] = Ops::make(A[0] + B[2] + C[4], 36u); w[90] = Ops::make(A[2] + B[0] + C[4], 516u);
    w[91] = Ops::make(A[0] + B[14] + C[0], 224u); w[92] = Ops::make(A[14] + B[0] + C[0], 3584u);
    w[93] = Ops::make(A[0] + B[0] + C[14], 14u); w[94] = Ops::make(A[1] + B[3] + C[1], 305u);
    w[95] = Ops::make(A[3] + B[1] + C[1], 785u); w[96] = Ops::make(A[1] + B[1] + C[3], 275u);
    w[97] = Ops::make(A[3] + B[3] + C[0], 816u); w[98] = Ops::make(A[0] + B[3] + C[3], 51u);
    w[99] = Ops::make(A[3] + B[0] + C[3], 771u); w[100] = Ops::make(A[1] + B[7] + C[0], 368u);
    w[101] = Ops::make(A[7] + B[1] + C[0], 1808u); w[102] = Ops::make(A[0] + B[7] + C[1], 113u);
    w[103] = Ops::make(A[7] + B[0] + C[1], 1793u); w[104] = Ops::make(A[0] + B[1] + C[7], 23u);
    w[105] = Ops::make(A[1] + B[0] + C[7], 263u); w[106] = Ops::make(A[0] + B[15] + C[0], 240u);
    w[107] = Ops::make(A[15] + B[0] + C[0], 3840u); w[108] = Ops::make(A[0] + B[0] + C[15], 15u);
    // Layer 0
    Ops::sort2(w[15], w[16]); w[28] = Ops::max2(w[28], w[86]); w[97] = Ops::max2(w[97], w[101]); Ops::maxmed3(w[29], w[37], w[76]);
    Ops::sort3(w[43], w[44], w[64]); Ops::maxmin3(w[58], w[65], w[100]); Ops::maxmed3(w[59], w[77], w[85]); Ops::sort2(w[20], w[18]);
    w[33] = Ops::max2(w[33], w[88]); w[99] = Ops::max2(w[99], w[103]); Ops::maxmed3(w[31], w[39], w[81]);
    Ops::sort3(w[48], w[46], w[69]); Ops::maxmin3(w[63], w[67], w[105]); Ops::maxmed3(w[61], w[79], w[90]); Ops::sort2(w[19], w[17]);
    w[32] = Ops::max2(w[32], w[87]); w[98] = Ops::max2(w[98], w[102]); Ops::maxmed3(w[30], w[38], w[80]);
    Ops::sort3(w[47], w[45], w[68]); Ops::maxmin3(w[62], w[66], w[104]); Ops::maxmed3(w[60], w[78], w[89]);
    Ops::maxmed3(w[55], w[57], w[95]); w[56] = Ops::max3(w[56], w[94], w[96]); w[1] = Ops::max2(w[1], w[106]);
    w[4] = Ops::max2(w[4], w[91]); w[10] = Ops::max2(w[10], w[82]); w[13] = Ops::max2(w[13], w[73]); w[22] = Ops::max2(w[22], w[70]);
    w[25] = Ops::max2(w[25], w[52]); w[35] = Ops::max2(w[35], w[49]); w[41] = Ops::max2(w[41], w[40]); w[50] = Ops::max2(w[50], w[34]);
    w[53] = Ops::max2(w[53], w[24]); w[71] = Ops::max2(w[71], w[21]); w[74] = Ops::max2(w[74], w[12]); w[83] = Ops::max2(w[83], w[9]);
    w[92] = Ops::max2(w[92], w[3]); w[107] = Ops::max2(w[107], w[0]); w[108] = Ops::max2(w[108], w[27]);
    // Layer 1
    Ops::sort3(w[28], w[37], w[43]); Ops::sort3(w[44], w[58], w[59]); w[77] = Ops::max3(w[77], w[97], w[100]);
    Ops::sort3(w[33], w[39], w[48]); Ops::sort3(w[46], w[63], w[61]); w[79] = Ops::max3(w[79], w[99], w[105]);
    Ops::sort3(w[32], w[38], w[47]); Ops::sort3(w[45], w[62], w[60]); w[78] = Ops::max3(w[78], w[98], w[104]);
    Ops::maxmed3(w[55], w[56], w[57]); Ops::sort2(w[1], w[53]); Ops::sort2(w[4], w[71]); Ops::sort2(w[10], w[74]);
    Ops::sort2(w[13], w[83]); Ops::sort2(w[22], w[92]); Ops::sort2(w[25], w[107]); Ops::sort2(w[26], w[108]);
    // Layer 2
    Ops::sort3(w[16], w[28], w[44]); Ops::sort3(w[29], w[37], w[77]); Ops::maxmed3(w[43], w[58], w[64]);
    Ops::sort3(w[18], w[33], w[46]); Ops::sort3(w[31], w[39], w[79]); Ops::maxmed3(w[48], w[63], w[69]);
    Ops::sort3(w[17], w[32], w[45]); Ops::sort3(w[30], w[38], w[78]); Ops::maxmed3(w[47], w[62], w[68]); Ops::sort2(w[1], w[13]);
    Ops::sort2(w[4], w[22]); Ops::sort2(w[10], w[25]); Ops::sort3(w[35], w[53], w[83]); Ops::sort3(w[41], w[71], w[92]);
    Ops::sort3(w[50], w[74], w[107]); w[84] = Ops::max2(w[84], w[56]); w[93] = Ops::max2(w[93], w[55]); Ops::sort2(w[11], w[26]);
    Ops::sort3(w[51], w[75], w[108]);
    // Layer 3
    Ops::sort3(w[16], w[28], w[29]); Ops::sort3(w[37], w[43], w[44]); w[58] = Ops::max3(w[58], w[59], w[77]);
    Ops::sort3(w[18], w[33], w[31]); Ops::sort3(w[39], w[48], w[46]); w[63] = Ops::max3(w[63], w[61], w[79]);
    Ops::sort3(w[17], w[32], w[30]); Ops::sort3(w[38], w[47], w[45]); w[62] = Ops::max3(w[62], w[60], w[78]);
    Ops::sort3(w[1], w[4], w[10]); Ops::sort3(w[13], w[22], w[25]); Ops::sort3(w[35], w[41], w[50]); Ops::sort3(w[53], w[71], w[74]);
    Ops::sort3(w[83], w[92], w[107]); Ops::sort2(w[14], w[84]); Ops::sort2(w[23], w[93]);
    // Layer 4
    w[43] = Ops::max2(w[43], w[63]); w[44] = Ops::max2(w[44], w[46]); w[58] = Ops::max2(w[58], w[48]); Ops::sort2(w[6], w[39]);
    Ops::sort2(w[15], w[31]); Ops::sort2(w[16], w[33]); Ops::sort2(w[28], w[18]); Ops::sort2(w[29], w[20]);
    Ops::sort2(w[37], w[8]); w[35] = Ops::max2(w[35], w[62]); w[41] = Ops::max2(w[41], w[45]); w[50] = Ops::max2(w[50], w[47]);
    w[53] = Ops::max2(w[53], w[38]); w[71] = Ops::max2(w[71], w[30]); w[74] = Ops::max2(w[74], w[32]); w[83] = Ops::max2(w[83], w[17]);
    w[92] = Ops::max2(w[92], w[19]); w[107] = Ops::max2(w[107], w[7]); Ops::sort2(w[5], w[23]); Ops::sort3(w[42], w[72], w[93]);
    // Layer 5
    Ops::sort2(w[6], w[28]); Ops::sort2(w[15], w[29]); Ops::sort2(w[16], w[37]); w[43] = Ops::max3(w[43], w[39], w[18]);
    w[44] = Ops::max3(w[44], w[31], w[20]); w[58] = Ops::max3(w[58], w[33], w[8]); Ops::sort2(w[4], w[71]); Ops::sort2(w[10], w[74]);
    Ops::sort2(w[13], w[83]); Ops::sort2(w[22], w[92]); Ops::sort2(w[25], w[107]); Ops::sort3(w[2], w[5], w[11]);
    Ops::sort3(w[14], w[23], w[26]); Ops::sort3(w[36], w[42], w[51]); Ops::sort3(w[54], w[72], w[75]);
    // Layer 6
    Ops::sort3(w[6], w[15], w[16]); Ops::sort3(w[28], w[29], w[37]); Ops::sort3(w[43], w[44], w[58]); Ops::sort2(w[4], w[22]);
    Ops::sort2(w[10], w[25]); Ops::sort3(w[35], w[53], w[83]); Ops::sort3(w[41], w[71], w[92]); Ops::sort3(w[50], w[74], w[107]);
    // Layer 7
    Ops::sort3(w[1], w[4], w[10]); Ops::sort3(w[13], w[22], w[25]); Ops::sort3(w[35], w[41], w[50]); Ops::sort3(w[53], w[71], w[74]);
    Ops::sort3(w[83], w[92], w[107]); w[36] = Ops::max2(w[36], w[58]); w[42] = Ops::max2(w[42], w[44]);
    w[51] = Ops::max2(w[51], w[43]); w[54] = Ops::max2(w[54], w[37]); w[72] = Ops::max2(w[72], w[29]); w[75] = Ops::max2(w[75], w[28]);
    w[84] = Ops::max2(w[84], w[16]); w[93] = Ops::max2(w[93], w[15]); w[108] = Ops::max2(w[108], w[6]);
    // Layer 8
    Ops::sort2(w[2], w[54]); Ops::sort2(w[5], w[72]); Ops::sort2(w[11], w[75]); Ops::sort2(w[14], w[84]);
    Ops::sort2(w[23], w[93]); Ops::sort2(w[26], w[108]);
    // Layer 9
    Ops::sort2(w[2], w[14]); Ops::sort2(w[5], w[23]); Ops::sort2(w[11], w[26]); Ops::sort3(w[36], w[54], w[84]);
    Ops::sort3(w[42], w[72], w[93]); Ops::sort3(w[51], w[75], w[108]);
    // Layer 10
    Ops::sort3(w[2], w[5], w[11]); Ops::sort3(w[14], w[23], w[26]); Ops::sort3(w[36], w[42], w[51]); Ops::sort3(w[54], w[72], w[75]);
    Ops::sort3(w[84], w[93], w[108]);
    // Layer 11
    w[1] = Ops::max2(w[1], w[108]); w[4] = Ops::max2(w[4], w[93]); w[10] = Ops::max2(w[10], w[84]); w[13] = Ops::max2(w[13], w[75]);
    w[22] = Ops::max2(w[22], w[72]); w[25] = Ops::max2(w[25], w[54]); w[35] = Ops::max2(w[35], w[51]); w[41] = Ops::max2(w[41], w[42]);
    w[50] = Ops::max2(w[50], w[36]); w[53] = Ops::max2(w[53], w[26]); w[71] = Ops::max2(w[71], w[23]); w[74] = Ops::max2(w[74], w[14]);
    w[83] = Ops::max2(w[83], w[11]); w[92] = Ops::max2(w[92], w[5]); w[107] = Ops::max2(w[107], w[2]);
    // Layer 12
    Ops::sort2(w[1], w[53]); Ops::sort2(w[4], w[71]); Ops::sort2(w[10], w[74]); Ops::sort2(w[13], w[83]);
    Ops::sort2(w[22], w[92]); Ops::sort2(w[25], w[107]);
    // Layer 13
    Ops::sort2(w[1], w[13]); Ops::sort2(w[4], w[22]); Ops::sort2(w[10], w[25]); Ops::sort3(w[35], w[53], w[83]);
    Ops::sort3(w[41], w[71], w[92]); Ops::sort3(w[50], w[74], w[107]);
    // Layer 14
    Ops::sort3(w[1], w[4], w[10]); Ops::sort3(w[13], w[22], w[25]); Ops::sort3(w[35], w[41], w[50]); Ops::sort3(w[53], w[71], w[74]);
    Ops::sort3(w[83], w[92], w[107]); out_elems[1] = w[1]; out_elems[2] = w[4]; out_elems[3] = w[10];
    out_elems[4] = w[13]; out_elems[5] = w[22]; out_elems[6] = w[25]; out_elems[7] = w[35];
    out_elems[8] = w[41]; out_elems[9] = w[50]; out_elems[10] = w[53]; out_elems[11] = w[71];
    out_elems[12] = w[74]; out_elems[13] = w[83]; out_elems[14] = w[92]; out_elems[15] = w[107];
}

// ============================================================================
// 5. Formally Verified Rectangular Top-K(A_M ⊕ B_N) (4x16->8, 8x16->8, 8x32->16)
//    Index packing: (i << 4)|j for N<=16, (i << 5)|j for N=32
// ============================================================================

// rect_4x16_top8_dpx3_D2: Rect_4x16_Top8, H=16 (15 active wires), D=2, Sort3=7, Sort2=0, SM100_DPX=17, CDNA4_vmed3=13
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0001s, 39v/137c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_rect_4x16_top8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[15];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[1] + B[2], 18u);
    w[9] = Ops::make(A[2] + B[1], 33u); w[10] = Ops::make(A[0] + B[5], 5u); w[11] = Ops::make(A[0] + B[6], 6u);
    w[12] = Ops::make(A[1] + B[3], 19u); w[13] = Ops::make(A[3] + B[1], 49u); w[14] = Ops::make(A[0] + B[7], 7u);
    // Layer 0
    Ops::sort3(w[0], w[1], w[2]); Ops::maxmed3(w[3], w[10], w[11]); Ops::sort3(w[4], w[7], w[8]); Ops::maxmed3(w[5], w[6], w[9]);
    // Layer 1
    w[2] = Ops::max3(w[2], w[13], w[14]); w[3] = Ops::max3(w[3], w[8], w[12]); w[6] = Ops::max3(w[6], w[7], w[10]);
    out_elems[1] = w[0]; out_elems[2] = w[1]; out_elems[3] = w[2]; out_elems[4] = w[3];
    out_elems[5] = w[4]; out_elems[6] = w[5]; out_elems[7] = w[6];
}

// rect_4x16_sorted_top8_dpx3_D3: Rect_4x16_SortedTop8, H=16 (15 active wires), D=3, Sort3=11, Sort2=1, SM100_DPX=37, CDNA4_vmed3=27
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0003s, 59v/217c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_rect_4x16_sorted_top8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[15];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[1] + B[2], 18u);
    w[9] = Ops::make(A[2] + B[1], 33u); w[10] = Ops::make(A[0] + B[5], 5u); w[11] = Ops::make(A[0] + B[6], 6u);
    w[12] = Ops::make(A[1] + B[3], 19u); w[13] = Ops::make(A[3] + B[1], 49u); w[14] = Ops::make(A[0] + B[7], 7u);
    // Layer 0
    Ops::sort2(w[11], w[13]); Ops::sort3(w[1], w[10], w[14]); Ops::maxmed3(w[2], w[9], w[12]); Ops::sort3(w[3], w[5], w[8]);
    Ops::maxmed3(w[4], w[6], w[7]);
    // Layer 1
    Ops::maxmed3(w[0], w[3], w[13]); Ops::sort3(w[1], w[2], w[6]); Ops::maxmed3(w[4], w[5], w[11]);
    w[8] = Ops::max3(w[8], w[9], w[10]);
    // Layer 2
    Ops::maxmed3(w[0], w[1], w[14]); Ops::sort3(w[2], w[3], w[4]); Ops::maxmed3(w[5], w[6], w[8]); out_elems[1] = w[0];
    out_elems[2] = w[1]; out_elems[3] = w[2]; out_elems[4] = w[3]; out_elems[5] = w[4];
    out_elems[6] = w[5]; out_elems[7] = w[6];
}

// rect_8x16_top8_dpx3_D3: Rect_8x16_Top8, H=20 (19 active wires), D=3, Sort3=10, Sort2=3, SM100_DPX=30, CDNA4_vmed3=24
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0002s, 58v/205c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_rect_8x16_top8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[19];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u); w[16] = Ops::make(A[3] + B[1], 49u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    // Layer 0
    Ops::sort2(w[2], w[6]); Ops::sort2(w[7], w[8]); w[9] = Ops::max2(w[9], w[12]); Ops::maxmed3(w[1], w[15], w[17]);
    Ops::sort3(w[3], w[5], w[16]); Ops::maxmed3(w[10], w[11], w[18]); Ops::maxmed3(w[0], w[13], w[14]);
    // Layer 1
    Ops::sort3(w[4], w[5], w[6]); Ops::sort3(w[7], w[9], w[10]); w[11] = Ops::max3(w[11], w[15], w[16]);
    // Layer 2
    w[4] = Ops::max3(w[4], w[10], w[13]); w[5] = Ops::max3(w[5], w[9], w[11]); w[6] = Ops::max3(w[6], w[7], w[8]);
    out_elems[1] = w[0]; out_elems[2] = w[1]; out_elems[3] = w[2]; out_elems[4] = w[3];
    out_elems[5] = w[4]; out_elems[6] = w[5]; out_elems[7] = w[6];
}

// rect_8x16_sorted_top8_dpx3_D4: Rect_8x16_SortedTop8, H=20 (19 active wires), D=4, Sort3=13, Sort2=4, SM100_DPX=45, CDNA4_vmed3=35
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0004s, 75v/271c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_rect_8x16_sorted_top8_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[19];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 16u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 32u); w[4] = Ops::make(A[1] + B[1], 17u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 48u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 64u);
    w[9] = Ops::make(A[1] + B[2], 18u); w[10] = Ops::make(A[2] + B[1], 33u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 80u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 96u);
    w[15] = Ops::make(A[1] + B[3], 19u); w[16] = Ops::make(A[3] + B[1], 49u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 112u);
    // Layer 0
    Ops::sort2(w[0], w[1]); w[16] = Ops::max2(w[16], w[17]); Ops::sort3(w[2], w[4], w[6]); Ops::maxmed3(w[3], w[7], w[9]);
    Ops::sort3(w[5], w[8], w[10]); Ops::maxmed3(w[11], w[12], w[14]); w[13] = Ops::max3(w[13], w[15], w[18]);
    // Layer 1
    Ops::sort2(w[7], w[11]); Ops::maxmed3(w[1], w[12], w[13]); Ops::sort3(w[3], w[4], w[5]); w[6] = Ops::max3(w[6], w[8], w[16]);
    // Layer 2
    Ops::sort2(w[10], w[11]); Ops::sort3(w[1], w[3], w[4]); Ops::maxmed3(w[5], w[6], w[7]);
    // Layer 3
    Ops::sort3(w[1], w[2], w[3]); Ops::maxmed3(w[4], w[5], w[11]); w[6] = Ops::max3(w[6], w[10], w[12]); out_elems[1] = w[0];
    out_elems[2] = w[1]; out_elems[3] = w[2]; out_elems[4] = w[3]; out_elems[5] = w[4];
    out_elems[6] = w[5]; out_elems[7] = w[6];
}

// rect_8x32_top16_dpx3_D5: Rect_8x32_Top16, H=42 (41 active wires), D=5, Sort3=19, Sort2=24, SM100_DPX=95, CDNA4_vmed3=79
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0015s, 149v/515c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_rect_8x32_top16_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[41];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 32u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u); w[4] = Ops::make(A[1] + B[1], 33u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u); w[10] = Ops::make(A[2] + B[1], 65u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u); w[16] = Ops::make(A[3] + B[1], 97u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u); w[19] = Ops::make(A[2] + B[2], 66u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[1] + B[4], 36u); w[22] = Ops::make(A[4] + B[1], 129u); w[23] = Ops::make(A[0] + B[9], 9u);
    w[24] = Ops::make(A[0] + B[10], 10u); w[25] = Ops::make(A[2] + B[3], 67u); w[26] = Ops::make(A[3] + B[2], 98u);
    w[27] = Ops::make(A[1] + B[5], 37u); w[28] = Ops::make(A[5] + B[1], 161u); w[29] = Ops::make(A[0] + B[11], 11u);
    w[30] = Ops::make(A[0] + B[12], 12u); w[31] = Ops::make(A[1] + B[6], 38u); w[32] = Ops::make(A[6] + B[1], 193u);
    w[33] = Ops::make(A[0] + B[13], 13u); w[34] = Ops::make(A[2] + B[4], 68u); w[35] = Ops::make(A[4] + B[2], 130u);
    w[36] = Ops::make(A[0] + B[14], 14u); w[37] = Ops::make(A[3] + B[3], 99u); w[38] = Ops::make(A[1] + B[7], 39u);
    w[39] = Ops::make(A[7] + B[1], 225u); w[40] = Ops::make(A[0] + B[15], 15u);
    // Layer 0
    w[23] = Ops::max2(w[23], w[18]); w[24] = Ops::max2(w[24], w[14]); w[29] = Ops::max2(w[29], w[12]); w[30] = Ops::max2(w[30], w[8]);
    w[33] = Ops::max2(w[33], w[6]); w[36] = Ops::max2(w[36], w[3]); w[40] = Ops::max2(w[40], w[1]); Ops::sort2(w[9], w[10]);
    w[15] = Ops::max2(w[15], w[35]); w[37] = Ops::max2(w[37], w[39]); Ops::maxmed3(w[16], w[19], w[31]);
    Ops::sort3(w[21], w[22], w[27]); Ops::maxmin3(w[25], w[28], w[38]); Ops::maxmed3(w[26], w[32], w[34]);
    // Layer 1
    Ops::sort2(w[2], w[29]); Ops::sort2(w[5], w[30]); Ops::sort2(w[7], w[33]); Ops::sort2(w[11], w[36]);
    Ops::sort2(w[13], w[40]); Ops::sort3(w[15], w[19], w[21]); Ops::sort3(w[22], w[25], w[26]); w[32] = Ops::max3(w[32], w[37], w[38]);
    // Layer 2
    Ops::sort3(w[17], w[24], w[33]); Ops::sort3(w[20], w[29], w[36]); Ops::sort3(w[23], w[30], w[40]);
    Ops::sort3(w[10], w[15], w[22]); Ops::sort3(w[16], w[19], w[32]); Ops::maxmed3(w[21], w[25], w[27]);
    // Layer 3
    Ops::sort3(w[17], w[20], w[23]); Ops::sort3(w[24], w[29], w[30]); Ops::sort3(w[33], w[36], w[40]);
    Ops::sort3(w[10], w[15], w[16]); Ops::sort3(w[19], w[21], w[22]); w[25] = Ops::max3(w[25], w[26], w[32]);
    // Layer 4
    w[17] = Ops::max2(w[17], w[25]); w[20] = Ops::max2(w[20], w[22]); w[23] = Ops::max2(w[23], w[21]);
    w[24] = Ops::max2(w[24], w[19]); w[29] = Ops::max2(w[29], w[16]); w[30] = Ops::max2(w[30], w[15]); w[33] = Ops::max2(w[33], w[10]);
    w[36] = Ops::max2(w[36], w[9]); w[40] = Ops::max2(w[40], w[4]); out_elems[1] = w[0]; out_elems[2] = w[2];
    out_elems[3] = w[5]; out_elems[4] = w[7]; out_elems[5] = w[11]; out_elems[6] = w[13];
    out_elems[7] = w[17]; out_elems[8] = w[20]; out_elems[9] = w[23]; out_elems[10] = w[24];
    out_elems[11] = w[29]; out_elems[12] = w[30]; out_elems[13] = w[33]; out_elems[14] = w[36];
    out_elems[15] = w[40];
}

// rect_8x32_sorted_top16_dpx3_D8: Rect_8x32_SortedTop16, H=42 (41 active wires), D=8, Sort3=28, Sort2=31, SM100_DPX=145, CDNA4_vmed3=120
// Verified: EXACT Monolithic Young-Hyperbola CaDiCaL Tseitin UNSAT (0.0033s, 204v/725c)
template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void hyperbola_rect_8x32_sorted_top16_dpx3_generic(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    E w[41];
    w[0] = Ops::make(A[0] + B[1], 1u); w[1] = Ops::make(A[1] + B[0], 32u); w[2] = Ops::make(A[0] + B[2], 2u);
    w[3] = Ops::make(A[2] + B[0], 64u); w[4] = Ops::make(A[1] + B[1], 33u); w[5] = Ops::make(A[0] + B[3], 3u);
    w[6] = Ops::make(A[3] + B[0], 96u); w[7] = Ops::make(A[0] + B[4], 4u); w[8] = Ops::make(A[4] + B[0], 128u);
    w[9] = Ops::make(A[1] + B[2], 34u); w[10] = Ops::make(A[2] + B[1], 65u); w[11] = Ops::make(A[0] + B[5], 5u);
    w[12] = Ops::make(A[5] + B[0], 160u); w[13] = Ops::make(A[0] + B[6], 6u); w[14] = Ops::make(A[6] + B[0], 192u);
    w[15] = Ops::make(A[1] + B[3], 35u); w[16] = Ops::make(A[3] + B[1], 97u); w[17] = Ops::make(A[0] + B[7], 7u);
    w[18] = Ops::make(A[7] + B[0], 224u); w[19] = Ops::make(A[2] + B[2], 66u); w[20] = Ops::make(A[0] + B[8], 8u);
    w[21] = Ops::make(A[1] + B[4], 36u); w[22] = Ops::make(A[4] + B[1], 129u); w[23] = Ops::make(A[0] + B[9], 9u);
    w[24] = Ops::make(A[0] + B[10], 10u); w[25] = Ops::make(A[2] + B[3], 67u); w[26] = Ops::make(A[3] + B[2], 98u);
    w[27] = Ops::make(A[1] + B[5], 37u); w[28] = Ops::make(A[5] + B[1], 161u); w[29] = Ops::make(A[0] + B[11], 11u);
    w[30] = Ops::make(A[0] + B[12], 12u); w[31] = Ops::make(A[1] + B[6], 38u); w[32] = Ops::make(A[6] + B[1], 193u);
    w[33] = Ops::make(A[0] + B[13], 13u); w[34] = Ops::make(A[2] + B[4], 68u); w[35] = Ops::make(A[4] + B[2], 130u);
    w[36] = Ops::make(A[0] + B[14], 14u); w[37] = Ops::make(A[3] + B[3], 99u); w[38] = Ops::make(A[1] + B[7], 39u);
    w[39] = Ops::make(A[7] + B[1], 225u); w[40] = Ops::make(A[0] + B[15], 15u);
    // Layer 0
    w[23] = Ops::max2(w[23], w[18]); w[24] = Ops::max2(w[24], w[14]); w[29] = Ops::max2(w[29], w[12]); w[30] = Ops::max2(w[30], w[8]);
    w[33] = Ops::max2(w[33], w[6]); w[36] = Ops::max2(w[36], w[3]); w[40] = Ops::max2(w[40], w[1]); Ops::sort2(w[9], w[10]);
    w[15] = Ops::max2(w[15], w[35]); w[37] = Ops::max2(w[37], w[39]); Ops::maxmed3(w[16], w[19], w[31]);
    Ops::sort3(w[21], w[22], w[27]); Ops::maxmin3(w[25], w[28], w[38]); Ops::maxmed3(w[26], w[32], w[34]);
    // Layer 1
    Ops::sort2(w[0], w[24]); Ops::sort2(w[2], w[29]); Ops::sort2(w[5], w[30]); Ops::sort2(w[7], w[33]);
    Ops::sort2(w[11], w[36]); Ops::sort2(w[13], w[40]); Ops::sort3(w[15], w[19], w[21]); Ops::sort3(w[22], w[25], w[26]);
    w[32] = Ops::max3(w[32], w[37], w[38]);
    // Layer 2
    Ops::sort2(w[0], w[7]); Ops::sort2(w[2], w[11]); Ops::sort2(w[5], w[13]); Ops::sort3(w[17], w[24], w[33]);
    Ops::sort3(w[20], w[29], w[36]); Ops::sort3(w[23], w[30], w[40]); Ops::sort3(w[10], w[15], w[22]); Ops::sort3(w[16], w[19], w[32]);
    Ops::maxmed3(w[21], w[25], w[27]);
    // Layer 3
    Ops::sort3(w[0], w[2], w[5]); Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[23]); Ops::sort3(w[24], w[29], w[30]);
    Ops::sort3(w[33], w[36], w[40]); Ops::sort3(w[10], w[15], w[16]); Ops::sort3(w[19], w[21], w[22]);
    w[25] = Ops::max3(w[25], w[26], w[32]);
    // Layer 4
    w[17] = Ops::max2(w[17], w[25]); w[20] = Ops::max2(w[20], w[22]); w[23] = Ops::max2(w[23], w[21]);
    w[24] = Ops::max2(w[24], w[19]); w[29] = Ops::max2(w[29], w[16]); w[30] = Ops::max2(w[30], w[15]); w[33] = Ops::max2(w[33], w[10]);
    w[36] = Ops::max2(w[36], w[9]); w[40] = Ops::max2(w[40], w[4]);
    // Layer 5
    Ops::sort2(w[11], w[36]); Ops::sort2(w[13], w[40]); Ops::sort3(w[17], w[24], w[33]);
    // Layer 6
    Ops::sort2(w[5], w[13]); Ops::sort3(w[20], w[29], w[36]); Ops::sort3(w[23], w[30], w[40]);
    // Layer 7
    Ops::sort3(w[7], w[11], w[13]); Ops::sort3(w[17], w[20], w[23]); Ops::sort3(w[24], w[29], w[30]); Ops::sort3(w[33], w[36], w[40]);
    out_elems[1] = w[0]; out_elems[2] = w[2]; out_elems[3] = w[5]; out_elems[4] = w[7];
    out_elems[5] = w[11]; out_elems[6] = w[13]; out_elems[7] = w[17]; out_elems[8] = w[20];
    out_elems[9] = w[23]; out_elems[10] = w[24]; out_elems[11] = w[29]; out_elems[12] = w[30];
    out_elems[13] = w[33]; out_elems[14] = w[36]; out_elems[15] = w[40];
}

// ============================================================================
// 6. Zero-SMEM Warp-Distributed Multi-Lane HyperbolaNet (K=32 4-Lane & K=64 8-Lane)
//    Uses ONLY __shfl_xor_sync on CUDA/HIP (and deterministic lane-array emulation on Host)
//    Peak live elements per lane: <= 31 (K=32, 4 lanes) and <= 36 (K=64, 8 lanes)!
// ============================================================================

template <typename Ops, int N>
SF_EXT_HD SF_EXT_INLINE void bitonic_merge_101_inplace(typename Ops::Elem* seq) {
    int P = 1;
    while (P < N) P <<= 1;
    int pad = P - N;
    for (int block = P; block >= 2; block >>= 1) {
        int stride = block >> 1;
        for (int base = 0; base < P; base += block) {
            for (int off = 0; off < stride; ++off) {
                int i0 = base + off - pad;
                int i1 = base + stride + off - pad;
                if (i0 >= 0 && i1 >= 0) {
                    Ops::sort2(seq[i0], seq[i1]);
                }
            }
        }
    }
}

template <typename Ops>
SF_EXT_HD SF_EXT_INLINE void bitonic_merge_101_dyn(typename Ops::Elem* seq, int n) {
    if (n <= 1) return;
    int P = 1;
    while (P < n) P <<= 1;
    int pad = P - n;
    for (int block = P; block >= 2; block >>= 1) {
        int stride = block >> 1;
        for (int base = 0; base < P; base += block) {
            for (int off = 0; off < stride; ++off) {
                int i0 = base + off - pad;
                int i1 = base + stride + off - pad;
                if (i0 >= 0 && i1 >= 0) {
                    Ops::sort2(seq[i0], seq[i1]);
                }
            }
        }
    }
}

template <typename Ops>
SF_EXT_HD SF_EXT_INLINE int merge_top_r_local(
    const typename Ops::Elem* A, int a_in,
    const typename Ops::Elem* B, int b_in,
    int R, bool sort_out, typename Ops::Elem* out)
{
    int a = a_in < R ? a_in : R;
    int b = b_in < R ? b_in : R;
    int out_len = (a + b < R) ? (a + b) : R;
    int q = a + b - out_len;
    int pa = a - q;
    int pb = b - q;
    int pos = 0;
    for (int i = 0; i < pa; ++i) out[pos++] = A[i];
    for (int k = 0; k < q; ++k) out[pos++] = Ops::max2(A[pa + k], B[b - 1 - k]);
    for (int i = pb - 1; i >= 0; --i) out[pos++] = B[i];
    if (sort_out) bitonic_merge_101_dyn<Ops>(out, out_len);
    return out_len;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

template <typename T>
SF_EXT_DEV SF_EXT_INLINE T shfl_xor_elem(unsigned mask, T val, int lane_mask) {
#if defined(__CUDACC__)
    return __shfl_xor_sync(mask, val, lane_mask);
#else
    return __shfl_xor(val, lane_mask);
#endif
}

template <typename T>
SF_EXT_DEV SF_EXT_INLINE T shfl_idx_elem(unsigned mask, T val, int src_lane, int width) {
#if defined(__CUDACC__)
    return __shfl_sync(mask, val, src_lane, width);
#else
    return __shfl(val, src_lane, width);
#endif
}

// 2-lane distributed bitonic merge of n <= 64 bitonic elements across pair (lane_a, lane_b = lane_a ^ 1).
// Virtual +inf padding occupies slots [0 .. pad-1] where pad = 64 - n;
// lane_a holds slots [0..31] (real elements at [pad..31]), lane_b holds slots [32..63] (all 32 real).
template <typename Ops>
SF_EXT_DEV SF_EXT_INLINE void subwarp_2lane_bitonic_merge64(
    unsigned mask, int pair_bit, typename Ops::Elem reg[32], int n)
{
    using E = typename Ops::Elem;
    int pad = 64 - n;
    // Top stride-32 stage via 32 __shfl_xor_sync(mask, ., 1) exchanges
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        E peer = shfl_xor_elem(mask, reg[i], 1);
        if (i >= pad) {
            reg[i] = (pair_bit == 0) ? Ops::max2(reg[i], peer) : Ops::min2(reg[i], peer);
        }
    }
    // Local 32-element bitonic merge in each lane (0 shuffles, <= 32 regs!)
    if (pair_bit == 0) {
        bitonic_merge_101_dyn<Ops>(reg + pad, 32 - pad);
    } else {
        bitonic_merge_101_inplace<Ops, 32>(reg);
    }
}

// 4-Lane Quad Warp-Distributed HyperbolaNet(32): 8 tokens per 32-thread warp!
// Zero shared memory, <= 31 live element registers/lane, Monolithic CaDiCaL UNSAT verified.
template <bool SORTED = false, typename Ops = OpsBlackwellDPX32>
SF_EXT_DEV SF_EXT_INLINE void hyperbola_k32_warp4_device(
    unsigned active_mask,
    const float* __restrict__ A,
    const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    const int lane = static_cast<int>(threadIdx.x & 3);
    E reg[31];

    if (lane == 0) {
        // Lane 0: row0 = (0, 1..31) [31 sorted elements]
        #pragma unroll
        for (int j = 0; j < 31; ++j) reg[j] = Ops::make(A[0] + B[j + 1], static_cast<uint32_t>(j + 1));
    } else if (lane == 1) {
        // Lane 1: col0 = (1..31, 0) [31 sorted elements]
        #pragma unroll
        for (int i = 0; i < 31; ++i) reg[i] = Ops::make(A[i + 1] + B[0], static_cast<uint32_t>((i + 1) << 5));
    } else if (lane == 2) {
        // Lane 2: sh1 = (1,1) + row1(14) + col1(14) -> SortedTop-21 [peak 29 regs]
        E r1[14], c1[14];
        #pragma unroll
        for (int k = 0; k < 14; ++k) {
            r1[k] = Ops::make(A[1] + B[k + 2], static_cast<uint32_t>((1u << 5) | (k + 2)));
            c1[k] = Ops::make(A[k + 2] + B[1], static_cast<uint32_t>(((k + 2) << 5) | 1u));
        }
        reg[0] = Ops::make(A[1] + B[1], (1u << 5) | 1u);
        merge_top_r_local<Ops>(r1, 14, c1, 14, 20, true, reg + 1);
    } else {
        // Lane 3: sh2 + sh3 + sh4 (27 wires) -> SortedTop-12 [peak 27 regs]
        E r2[7], c2[7], sh2_sub[11];
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            r2[k] = Ops::make(A[2] + B[k + 3], static_cast<uint32_t>((2u << 5) | (k + 3)));
            c2[k] = Ops::make(A[k + 3] + B[2], static_cast<uint32_t>(((k + 3) << 5) | 2u));
        }
        merge_top_r_local<Ops>(r2, 7, c2, 7, 11, true, sh2_sub);
        E r3[4], c3[4], sh3_sub[5];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            r3[k] = Ops::make(A[3] + B[k + 4], static_cast<uint32_t>((3u << 5) | (k + 4)));
            c3[k] = Ops::make(A[k + 4] + B[3], static_cast<uint32_t>(((k + 4) << 5) | 3u));
        }
        merge_top_r_local<Ops>(r3, 4, c3, 4, 5, true, sh3_sub);
        E sh4[2];
        sh4[0] = Ops::make(A[4] + B[4], (4u << 5) | 4u);
        sh4[1] = Ops::max2(Ops::make(A[4] + B[5], (4u << 5) | 5u),
                           Ops::make(A[5] + B[4], (5u << 5) | 4u));
        E sh3[6];
        sh3[0] = Ops::make(A[3] + B[3], (3u << 5) | 3u);
        merge_top_r_local<Ops>(sh3_sub, 5, sh4, 2, 5, true, sh3 + 1);
        reg[0] = Ops::make(A[2] + B[2], (2u << 5) | 2u);
        merge_top_r_local<Ops>(sh2_sub, 11, sh3, 6, 11, true, reg + 1);
    }

    // Round 1 (xor 1): Lane 0 <-> Lane 1 (31 shuffles), Lane 2 <-> Lane 3 (12 shuffles)
    #pragma unroll
    for (int k = 0; k < 31; ++k) {
        E send_v = (lane == 1) ? reg[30 - k] : ((lane == 3 && k < 12) ? reg[11 - k] : reg[k]);
        E peer_v = shfl_xor_elem(active_mask, send_v, 1);
        if (lane == 0) reg[k] = Ops::max2(reg[k], peer_v);
        else if (lane == 2 && k < 12) reg[9 + k] = Ops::max2(reg[9 + k], peer_v);
    }
    if (lane == 0) bitonic_merge_101_inplace<Ops, 31>(reg);
    if (lane == 2) bitonic_merge_101_inplace<Ops, 21>(reg);

    // Round 2 (xor 2): Lane 0 <-> Lane 2 (21 shuffles)
    #pragma unroll
    for (int k = 0; k < 21; ++k) {
        E send_v = (lane == 2) ? reg[20 - k] : reg[10 + k];
        E peer_v = shfl_xor_elem(active_mask, send_v, 2);
        if (lane == 0) reg[10 + k] = Ops::max2(reg[10 + k], peer_v);
    }
    if constexpr (SORTED) {
        if (lane == 0) bitonic_merge_101_inplace<Ops, 31>(reg);
    }

    // Lane 0 writes rank #1 = (0,0) and all 31 active outputs (or scatter via shfl_idx)
    if (lane == 0) {
        out_elems[0] = Ops::make(A[0] + B[0], 0u);
        #pragma unroll
        for (int k = 0; k < 31; ++k) out_elems[k + 1] = reg[k];
    }
}

// 8-Lane Subwarp Warp-Distributed HyperbolaNet(64): 4 tokens per 32-thread warp!
// Zero shared memory, <= 36 live element registers/lane, Monolithic CaDiCaL UNSAT verified.
template <bool SORTED = false, typename Ops = OpsBlackwellDPX32>
SF_EXT_DEV SF_EXT_INLINE void hyperbola_k64_warp8_device(
    unsigned active_mask,
    const float* __restrict__ A,
    const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    const int lane = static_cast<int>(threadIdx.x & 7);
    E reg[36];

    // Load & local shell reduction (<= 36 live regs/lane)
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) reg[k] = Ops::make(A[0] + B[k + 1], static_cast<uint32_t>(k + 1));
    } else if (lane == 1) {
        #pragma unroll
        for (int k = 0; k < 31; ++k) reg[k] = Ops::make(A[0] + B[k + 33], static_cast<uint32_t>(k + 33));
        reg[31] = Ops::neg_inf();
    } else if (lane == 2) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) reg[k] = Ops::make(A[k + 1] + B[0], static_cast<uint32_t>((k + 1) << 6));
    } else if (lane == 3) {
        #pragma unroll
        for (int k = 0; k < 31; ++k) reg[k] = Ops::make(A[k + 33] + B[0], static_cast<uint32_t>((k + 33) << 6));
        reg[31] = Ops::neg_inf();
    } else if (lane == 4) {
        // row1_sub = (1, 2..31) [30 sorted elements]
        #pragma unroll
        for (int k = 0; k < 30; ++k) reg[k] = Ops::make(A[1] + B[k + 2], static_cast<uint32_t>((1u << 6) | (k + 2)));
    } else if (lane == 5) {
        // col1_sub = (2..31, 1) [30 sorted elements]
        #pragma unroll
        for (int k = 0; k < 30; ++k) reg[k] = Ops::make(A[k + 2] + B[1], static_cast<uint32_t>(((k + 2) << 6) | 1u));
    } else if (lane == 6) {
        // sh2 = (2,2) + row2(18) + col2(18) -> SortedTop-36 (peak 36 regs)
        E r2[18], c2[18];
        #pragma unroll
        for (int k = 0; k < 18; ++k) {
            r2[k] = Ops::make(A[2] + B[k + 3], static_cast<uint32_t>((2u << 6) | (k + 3)));
            c2[k] = Ops::make(A[k + 3] + B[2], static_cast<uint32_t>(((k + 3) << 6) | 2u));
        }
        reg[0] = Ops::make(A[2] + B[2], (2u << 6) | 2u);
        merge_top_r_local<Ops>(r2, 18, c2, 18, 35, true, reg + 1);
    } else {
        // Lane 7: staged reduction of sh5..7 (15->9), sh4 (15->16), sh3 (25->25) [peak 36 regs]
        E r6[2], c6[2], sh6[4], m67[4];
        for (int k = 0; k < 2; ++k) {
            r6[k] = Ops::make(A[6] + B[k + 7], static_cast<uint32_t>((6u << 6) | (k + 7)));
            c6[k] = Ops::make(A[k + 7] + B[6], static_cast<uint32_t>(((k + 7) << 6) | 6u));
        }
        sh6[0] = Ops::make(A[6] + B[6], (6u << 6) | 6u);
        merge_top_r_local<Ops>(r6, 2, c6, 2, 3, true, sh6 + 1);
        E s7 = Ops::make(A[7] + B[7], (7u << 6) | 7u);
        merge_top_r_local<Ops>(sh6, 4, &s7, 1, 4, true, m67);

        E r5[4], c5[4], sh5_sub[8], m567[9];
        for (int k = 0; k < 4; ++k) {
            r5[k] = Ops::make(A[5] + B[k + 6], static_cast<uint32_t>((5u << 6) | (k + 6)));
            c5[k] = Ops::make(A[k + 6] + B[5], static_cast<uint32_t>(((k + 6) << 6) | 5u));
        }
        merge_top_r_local<Ops>(r5, 4, c5, 4, 8, true, sh5_sub);
        m567[0] = Ops::make(A[5] + B[5], (5u << 6) | 5u);
        merge_top_r_local<Ops>(sh5_sub, 8, m67, 4, 8, true, m567 + 1);

        E r4[7], c4[7], sh4_sub[14], m47[16];
        for (int k = 0; k < 7; ++k) {
            r4[k] = Ops::make(A[4] + B[k + 5], static_cast<uint32_t>((4u << 6) | (k + 5)));
            c4[k] = Ops::make(A[k + 5] + B[4], static_cast<uint32_t>(((k + 5) << 6) | 4u));
        }
        merge_top_r_local<Ops>(r4, 7, c4, 7, 14, true, sh4_sub);
        m47[0] = Ops::make(A[4] + B[4], (4u << 6) | 4u);
        merge_top_r_local<Ops>(sh4_sub, 14, m567, 9, 15, true, m47 + 1);

        E r3[12], tmp24[24];
        for (int k = 0; k < 12; ++k) r3[k] = Ops::make(A[3] + B[k + 4], static_cast<uint32_t>((3u << 6) | (k + 4)));
        merge_top_r_local<Ops>(r3, 12, m47, 16, 24, true, tmp24);
        E c3[12];
        for (int k = 0; k < 12; ++k) c3[k] = Ops::make(A[k + 4] + B[3], static_cast<uint32_t>(((k + 4) << 6) | 3u));
        reg[0] = Ops::make(A[3] + B[3], (3u << 6) | 3u);
        merge_top_r_local<Ops>(tmp24, 24, c3, 12, 24, true, reg + 1);
    }

    // Stage 1A: Lanes 0..3 antidiagonal row0 U col0 -> 63 bitonic elements in (Lane 0[1..31], Lane 1[0..31])
    //   row0[0..30] (Lane 0) vs col0[62..32] (Lane 3, reversed) via xor 3
    //   row0[31] (Lane 0) vs col0[31] (Lane 2) via xor 2
    //   row0[32..62] (Lane 1) vs col0[30..0] (Lane 2, reversed) via xor 3
    {
        E r31_peer = shfl_xor_elem(active_mask, reg[31], 2);
        #pragma unroll
        for (int k = 0; k < 31; ++k) {
            E sv = (lane == 2 || lane == 3) ? reg[30 - k] : reg[k];
            E pv = shfl_xor_elem(active_mask, sv, 3);
            if (lane == 0) reg[k] = Ops::max2(reg[k], pv);
            else if (lane == 1) reg[k] = Ops::max2(reg[k], pv);
        }
        if (lane == 0) {
            E m31 = Ops::max2(reg[31], r31_peer);
            // Shift to pad=1 layout: Lane 0 holds [pad, 0..30], Lane 1 holds [m31, 32..62]
            E spill = m31;
            for (int k = 31; k >= 1; --k) reg[k] = reg[k - 1];
            reg[0] = Ops::neg_inf();
            // Send m31 to Lane 1 slot 0 via xor 1 below
            E to_l1 = spill;
            (void)shfl_xor_elem(active_mask, to_l1, 1);
        } else if (lane == 1) {
            E from_l0 = shfl_xor_elem(active_mask, reg[0], 1);
            for (int k = 31; k >= 1; --k) reg[k] = reg[k - 1];
            reg[0] = from_l0;
        } else {
            (void)shfl_xor_elem(active_mask, reg[0], 1);
        }
    }

    // Stage 1B: Lanes 4..5 antidiagonal Top-48(row1_sub(30) U col1_sub(30)) + prefix (1,1) -> 49 in (Lane 4, Lane 5)
    //   q = 12, pa = 18, pb = 18: seq = [(1,1), row1[0..17], max(row1[18..29], col1[29..18]), col1[17..0]]
    //   Put pad = 15 in Lane 4[0..14], seq[0..16] in Lane 4[15..31], seq[17..48] in Lane 5[0..31]!
    {
        E c_rev12[12];
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            E sv = (lane == 5) ? reg[29 - k] : reg[18 + k];
            c_rev12[k] = shfl_xor_elem(active_mask, sv, 1);
        }
        // Also Lane 4 needs to send (row1[16], row1[17], max12[0..11]) -> 14 elems to Lane 5[0..13], while Lane 5 keeps col1[17..0] in [14..31]
        E m12[12];
        if (lane == 4) {
            for (int k = 0; k < 12; ++k) m12[k] = Ops::max2(reg[18 + k], c_rev12[k]);
        }
        // Transfer 14 elements from Lane 4 -> Lane 5 via xor 1
        E l5_head[14];
        #pragma unroll
        for (int k = 0; k < 14; ++k) {
            E sv = (lane == 4) ? (k < 2 ? reg[16 + k] : m12[k - 2]) : reg[0];
            l5_head[k] = shfl_xor_elem(active_mask, sv, 1);
        }
        if (lane == 4) {
            // Lane 4[15..31] = [(1,1), row1[0..15]]
            for (int k = 15; k >= 0; --k) reg[16 + k] = reg[k];
            reg[15] = Ops::make(A[1] + B[1], (1u << 6) | 1u);
            for (int k = 0; k < 15; ++k) reg[k] = Ops::neg_inf();
        } else if (lane == 5) {
            // Lane 5[0..13] = l5_head[0..13], Lane 5[14..31] = col1[17..0]
            E rev18[18];
            for (int k = 0; k < 18; ++k) rev18[k] = reg[17 - k];
            for (int k = 0; k < 14; ++k) reg[k] = l5_head[k];
            for (int k = 0; k < 18; ++k) reg[14 + k] = rev18[k];
        }
    }

    // Stage 1C: Lanes 6..7 antidiagonal Top-36(sh2(36) U m37(25)) -> Lane 6 (36 regs!)
    #pragma unroll
    for (int k = 0; k < 25; ++k) {
        E sv = (lane == 7) ? reg[24 - k] : reg[11 + k];
        E pv = shfl_xor_elem(active_mask, sv, 1);
        if (lane == 6) reg[11 + k] = Ops::max2(reg[11 + k], pv);
    }
    if (lane == 6) bitonic_merge_101_inplace<Ops, 36>(reg);

    // Distributed 2-lane bitonic merges on (Lane 0,1) [n=63] and (Lane 4,5) [n=49]!
    if (lane == 0 || lane == 1) subwarp_2lane_bitonic_merge64<Ops>(active_mask, lane & 1, reg, 63);
    else if (lane == 4 || lane == 5) subwarp_2lane_bitonic_merge64<Ops>(active_mask, lane & 1, reg, 49);
    else {
        // Keep warp converged for __shfl_xor_sync in subwarp_2lane_bitonic_merge64
        #pragma unroll
        for (int i = 0; i < 32; ++i) (void)shfl_xor_elem(active_mask, reg[i], 1);
    }

    // Stage 2: Merge (Lane 4[15..31], Lane 5[0..31]) [len 49] with Lane 6[0..35] [len 36] -> SortedTop-49 in (Lane 4,5)
    //   q = 36, pa = 13: seq = [int[0..12], max(int[13..48], m27[35..0])]
    //   int[13..16] live in Lane 4[28..31] (4 elems) vs m27[35..32] (Lane 6)
    //   int[17..48] live in Lane 5[0..31] (32 elems) vs m27[31..0] (Lane 6)
    {
        // First 4 elems: Lane 4 <-> Lane 6 via xor 2
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            E sv = (lane == 6) ? reg[35 - k] : reg[28 + k];
            E pv = shfl_xor_elem(active_mask, sv, 2);
            if (lane == 4) reg[28 + k] = Ops::max2(reg[28 + k], pv);
        }
        // Next 32 elems: Lane 5 <-> Lane 6 via xor 3
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            E sv = (lane == 6) ? reg[31 - k] : reg[k];
            E pv = shfl_xor_elem(active_mask, sv, 3);
            if (lane == 5) reg[k] = Ops::max2(reg[k], pv);
        }
        if (lane == 4 || lane == 5) subwarp_2lane_bitonic_merge64<Ops>(active_mask, lane & 1, reg, 49);
        else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) (void)shfl_xor_elem(active_mask, reg[i], 1);
        }
    }

    // Stage 3: Final Merge (Lane 0[1..31], Lane 1[0..31]) [len 63] with (Lane 4[15..31], Lane 5[0..31]) [len 49]
    //   q = 49, pa = 14: sh0[14..62] vs interior[48..0]
    //   sh0[14..30] = Lane 0[15..31] (17 elems) vs interior[48..32] = Lane 5[31..15] (17 elems) -> xor 5!
    //   sh0[31..45] = Lane 1[0..14]  (15 elems) vs interior[31..17] = Lane 5[14..0]  (15 elems) -> xor 4!
    //   sh0[46..62] = Lane 1[15..31] (17 elems) vs interior[16..0]  = Lane 4[31..15] (17 elems) -> xor 5!
    {
        #pragma unroll
        for (int k = 0; k < 17; ++k) {
            E sv = (lane == 5) ? reg[31 - k] : ((lane == 4) ? reg[31 - k] : reg[15 + k]);
            E pv = shfl_xor_elem(active_mask, sv, 5);
            if (lane == 0 || lane == 1) reg[15 + k] = Ops::max2(reg[15 + k], pv);
        }
        #pragma unroll
        for (int k = 0; k < 15; ++k) {
            E sv = (lane == 5) ? reg[14 - k] : reg[k];
            E pv = shfl_xor_elem(active_mask, sv, 4);
            if (lane == 1) reg[k] = Ops::max2(reg[k], pv);
        }
        if constexpr (SORTED) {
            if (lane == 0 || lane == 1) subwarp_2lane_bitonic_merge64<Ops>(active_mask, lane & 1, reg, 63);
            else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) (void)shfl_xor_elem(active_mask, reg[i], 1);
            }
        }
    }

    // Write out exact Top-64 (or SortedTop-64): Lane 0 writes [0..31], Lane 1 writes [32..63]!
    if (lane == 0) {
        out_elems[0] = Ops::make(A[0] + B[0], 0u);
        #pragma unroll
        for (int k = 1; k < 32; ++k) out_elems[k] = reg[k];
    } else if (lane == 1) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) out_elems[32 + k] = reg[k];
    }
}

template <bool SORTED = false, bool USE_BF16_DPX32 = false>
__global__ void ultramem_hyperbola_k32_warp4_kernel(
    const float* __restrict__ A_topk,
    const float* __restrict__ B_topk,
    float* __restrict__ out_scores,
    uint16_t* __restrict__ out_packed_ij,
    int num_tokens)
{
    int tok = (blockIdx.x * blockDim.x + threadIdx.x) >> 2;
    if (tok >= num_tokens) return;
    unsigned mask = __activemask();
    if constexpr (USE_BF16_DPX32) {
        int32_t out_e[32];
        hyperbola_k32_warp4_device<SORTED, OpsBlackwellDPX32>(mask, A_topk + tok * 32, B_topk + tok * 32, out_e);
        if ((threadIdx.x & 3) == 0) {
            for (int k = 0; k < 32; ++k) {
                out_scores[tok * 32 + k] = unpack_bf16_from_i32(out_e[k]);
                out_packed_ij[tok * 32 + k] = unpack_idx_from_i32(out_e[k]);
            }
        }
    } else {
        uint64_t out_e[32];
        hyperbola_k32_warp4_device<SORTED, OpsLosslessKV64>(mask, A_topk + tok * 32, B_topk + tok * 32, out_e);
        if ((threadIdx.x & 3) == 0) {
            for (int k = 0; k < 32; ++k) {
                out_scores[tok * 32 + k] = unpack_f32_from_u64(out_e[k]);
                out_packed_ij[tok * 32 + k] = unpack_idx_from_u64(out_e[k]);
            }
        }
    }
}

template <bool SORTED = false, bool USE_BF16_DPX32 = false>
__global__ void ultramem_hyperbola_k64_warp8_kernel(
    const float* __restrict__ A_topk,
    const float* __restrict__ B_topk,
    float* __restrict__ out_scores,
    uint16_t* __restrict__ out_packed_ij,
    int num_tokens)
{
    int tok = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    if (tok >= num_tokens) return;
    unsigned mask = __activemask();
    int lane = static_cast<int>(threadIdx.x & 7);
    if constexpr (USE_BF16_DPX32) {
        int32_t out_e[64];
        hyperbola_k64_warp8_device<SORTED, OpsBlackwellDPX32>(mask, A_topk + tok * 64, B_topk + tok * 64, out_e);
        if (lane == 0) {
            for (int k = 0; k < 32; ++k) {
                out_scores[tok * 64 + k] = unpack_bf16_from_i32(out_e[k]);
                out_packed_ij[tok * 64 + k] = unpack_idx_from_i32(out_e[k]);
            }
        } else if (lane == 1) {
            for (int k = 32; k < 64; ++k) {
                out_scores[tok * 64 + k] = unpack_bf16_from_i32(out_e[k]);
                out_packed_ij[tok * 64 + k] = unpack_idx_from_i32(out_e[k]);
            }
        }
    } else {
        uint64_t out_e[64];
        hyperbola_k64_warp8_device<SORTED, OpsLosslessKV64>(mask, A_topk + tok * 64, B_topk + tok * 64, out_e);
        if (lane == 0) {
            for (int k = 0; k < 32; ++k) {
                out_scores[tok * 64 + k] = unpack_f32_from_u64(out_e[k]);
                out_packed_ij[tok * 64 + k] = unpack_idx_from_u64(out_e[k]);
            }
        } else if (lane == 1) {
            for (int k = 32; k < 64; ++k) {
                out_scores[tok * 64 + k] = unpack_f32_from_u64(out_e[k]);
                out_packed_ij[tok * 64 + k] = unpack_idx_from_u64(out_e[k]);
            }
        }
    }
}

#else

// Exact lockstep host simulation of the 4-lane K=32 and 8-lane K=64 subwarp kernels!
template <typename Ops>
SF_EXT_INLINE void host_2lane_bitonic_merge64(
    typename Ops::Elem lane_a[32], typename Ops::Elem lane_b[32], int n)
{
    int pad = 64 - n;
    for (int i = pad; i < 32; ++i) Ops::sort2(lane_a[i], lane_b[i]);
    bitonic_merge_101_dyn<Ops>(lane_a + pad, 32 - pad);
    bitonic_merge_101_inplace<Ops, 32>(lane_b);
}

template <bool SORTED = false, typename Ops = OpsLosslessKV64>
SF_EXT_INLINE void hyperbola_k32_warp4_host_emu(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    E reg[4][31];
    // Lane 0 & 1
    for (int j = 0; j < 31; ++j) reg[0][j] = Ops::make(A[0] + B[j + 1], static_cast<uint32_t>(j + 1));
    for (int i = 0; i < 31; ++i) reg[1][i] = Ops::make(A[i + 1] + B[0], static_cast<uint32_t>((i + 1) << 5));
    // Lane 2
    {
        E r1[14], c1[14];
        for (int k = 0; k < 14; ++k) {
            r1[k] = Ops::make(A[1] + B[k + 2], static_cast<uint32_t>((1u << 5) | (k + 2)));
            c1[k] = Ops::make(A[k + 2] + B[1], static_cast<uint32_t>(((k + 2) << 5) | 1u));
        }
        reg[2][0] = Ops::make(A[1] + B[1], (1u << 5) | 1u);
        merge_top_r_local<Ops>(r1, 14, c1, 14, 20, true, reg[2] + 1);
    }
    // Lane 3
    {
        E r2[7], c2[7], sh2_sub[11];
        for (int k = 0; k < 7; ++k) {
            r2[k] = Ops::make(A[2] + B[k + 3], static_cast<uint32_t>((2u << 5) | (k + 3)));
            c2[k] = Ops::make(A[k + 3] + B[2], static_cast<uint32_t>(((k + 3) << 5) | 2u));
        }
        merge_top_r_local<Ops>(r2, 7, c2, 7, 11, true, sh2_sub);
        E r3[4], c3[4], sh3_sub[5];
        for (int k = 0; k < 4; ++k) {
            r3[k] = Ops::make(A[3] + B[k + 4], static_cast<uint32_t>((3u << 5) | (k + 4)));
            c3[k] = Ops::make(A[k + 4] + B[3], static_cast<uint32_t>(((k + 4) << 5) | 3u));
        }
        merge_top_r_local<Ops>(r3, 4, c3, 4, 5, true, sh3_sub);
        E sh4[2];
        sh4[0] = Ops::make(A[4] + B[4], (4u << 5) | 4u);
        sh4[1] = Ops::max2(Ops::make(A[4] + B[5], (4u << 5) | 5u), Ops::make(A[5] + B[4], (5u << 5) | 4u));
        E sh3[6];
        sh3[0] = Ops::make(A[3] + B[3], (3u << 5) | 3u);
        merge_top_r_local<Ops>(sh3_sub, 5, sh4, 2, 5, true, sh3 + 1);
        reg[3][0] = Ops::make(A[2] + B[2], (2u << 5) | 2u);
        merge_top_r_local<Ops>(sh2_sub, 11, sh3, 6, 11, true, reg[3] + 1);
    }
    // Round 1 (xor 1)
    for (int k = 0; k < 31; ++k) reg[0][k] = Ops::max2(reg[0][k], reg[1][30 - k]);
    for (int k = 0; k < 12; ++k) reg[2][9 + k] = Ops::max2(reg[2][9 + k], reg[3][11 - k]);
    bitonic_merge_101_inplace<Ops, 31>(reg[0]);
    bitonic_merge_101_inplace<Ops, 21>(reg[2]);
    // Round 2 (xor 2)
    for (int k = 0; k < 21; ++k) reg[0][10 + k] = Ops::max2(reg[0][10 + k], reg[2][20 - k]);
    if constexpr (SORTED) bitonic_merge_101_inplace<Ops, 31>(reg[0]);
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    for (int k = 0; k < 31; ++k) out_elems[k + 1] = reg[0][k];
}

template <bool SORTED = false, typename Ops = OpsLosslessKV64>
SF_EXT_INLINE void hyperbola_k64_warp8_host_emu(
    const float* __restrict__ A, const float* __restrict__ B,
    typename Ops::Elem* __restrict__ out_elems)
{
    using E = typename Ops::Elem;
    E reg[8][36];
    for (int k = 0; k < 32; ++k) reg[0][k] = Ops::make(A[0] + B[k + 1], static_cast<uint32_t>(k + 1));
    for (int k = 0; k < 31; ++k) reg[1][k] = Ops::make(A[0] + B[k + 33], static_cast<uint32_t>(k + 33));
    reg[1][31] = Ops::neg_inf();
    for (int k = 0; k < 32; ++k) reg[2][k] = Ops::make(A[k + 1] + B[0], static_cast<uint32_t>((k + 1) << 6));
    for (int k = 0; k < 31; ++k) reg[3][k] = Ops::make(A[k + 33] + B[0], static_cast<uint32_t>((k + 33) << 6));
    reg[3][31] = Ops::neg_inf();
    for (int k = 0; k < 30; ++k) reg[4][k] = Ops::make(A[1] + B[k + 2], static_cast<uint32_t>((1u << 6) | (k + 2)));
    for (int k = 0; k < 30; ++k) reg[5][k] = Ops::make(A[k + 2] + B[1], static_cast<uint32_t>(((k + 2) << 6) | 1u));
    // Lane 6
    {
        E r2[18], c2[18];
        for (int k = 0; k < 18; ++k) {
            r2[k] = Ops::make(A[2] + B[k + 3], static_cast<uint32_t>((2u << 6) | (k + 3)));
            c2[k] = Ops::make(A[k + 3] + B[2], static_cast<uint32_t>(((k + 3) << 6) | 2u));
        }
        reg[6][0] = Ops::make(A[2] + B[2], (2u << 6) | 2u);
        merge_top_r_local<Ops>(r2, 18, c2, 18, 35, true, reg[6] + 1);
    }
    // Lane 7
    {
        E r6[2], c6[2], sh6[4], m67[4];
        for (int k = 0; k < 2; ++k) {
            r6[k] = Ops::make(A[6] + B[k + 7], static_cast<uint32_t>((6u << 6) | (k + 7)));
            c6[k] = Ops::make(A[k + 7] + B[6], static_cast<uint32_t>(((k + 7) << 6) | 6u));
        }
        sh6[0] = Ops::make(A[6] + B[6], (6u << 6) | 6u);
        merge_top_r_local<Ops>(r6, 2, c6, 2, 3, true, sh6 + 1);
        E s7 = Ops::make(A[7] + B[7], (7u << 6) | 7u);
        merge_top_r_local<Ops>(sh6, 4, &s7, 1, 4, true, m67);

        E r5[4], c5[4], sh5_sub[8], m567[9];
        for (int k = 0; k < 4; ++k) {
            r5[k] = Ops::make(A[5] + B[k + 6], static_cast<uint32_t>((5u << 6) | (k + 6)));
            c5[k] = Ops::make(A[k + 6] + B[5], static_cast<uint32_t>(((k + 6) << 6) | 5u));
        }
        merge_top_r_local<Ops>(r5, 4, c5, 4, 8, true, sh5_sub);
        m567[0] = Ops::make(A[5] + B[5], (5u << 6) | 5u);
        merge_top_r_local<Ops>(sh5_sub, 8, m67, 4, 8, true, m567 + 1);

        E r4[7], c4[7], sh4_sub[14], m47[16];
        for (int k = 0; k < 7; ++k) {
            r4[k] = Ops::make(A[4] + B[k + 5], static_cast<uint32_t>((4u << 6) | (k + 5)));
            c4[k] = Ops::make(A[k + 5] + B[4], static_cast<uint32_t>(((k + 5) << 6) | 4u));
        }
        merge_top_r_local<Ops>(r4, 7, c4, 7, 14, true, sh4_sub);
        m47[0] = Ops::make(A[4] + B[4], (4u << 6) | 4u);
        merge_top_r_local<Ops>(sh4_sub, 14, m567, 9, 15, true, m47 + 1);

        E r3[12], tmp24[24];
        for (int k = 0; k < 12; ++k) r3[k] = Ops::make(A[3] + B[k + 4], static_cast<uint32_t>((3u << 6) | (k + 4)));
        merge_top_r_local<Ops>(r3, 12, m47, 16, 24, true, tmp24);
        E c3[12];
        for (int k = 0; k < 12; ++k) c3[k] = Ops::make(A[k + 4] + B[3], static_cast<uint32_t>(((k + 4) << 6) | 3u));
        reg[7][0] = Ops::make(A[3] + B[3], (3u << 6) | 3u);
        merge_top_r_local<Ops>(tmp24, 24, c3, 12, 24, true, reg[7] + 1);
    }
    // Stage 1A: Lanes 0..3
    {
        E m31 = Ops::max2(reg[0][31], reg[2][31]);
        for (int k = 0; k < 31; ++k) {
            reg[0][k] = Ops::max2(reg[0][k], reg[3][30 - k]);
            reg[1][k] = Ops::max2(reg[1][k], reg[2][30 - k]);
        }
        for (int k = 31; k >= 1; --k) reg[0][k] = reg[0][k - 1];
        reg[0][0] = Ops::neg_inf();
        for (int k = 31; k >= 1; --k) reg[1][k] = reg[1][k - 1];
        reg[1][0] = m31;
    }
    // Stage 1B: Lanes 4..5
    {
        E l5_head[14];
        l5_head[0] = reg[4][16];
        l5_head[1] = reg[4][17];
        for (int k = 0; k < 12; ++k) l5_head[2 + k] = Ops::max2(reg[4][18 + k], reg[5][29 - k]);
        for (int k = 15; k >= 0; --k) reg[4][16 + k] = reg[4][k];
        reg[4][15] = Ops::make(A[1] + B[1], (1u << 6) | 1u);
        for (int k = 0; k < 15; ++k) reg[4][k] = Ops::neg_inf();
        E rev18[18];
        for (int k = 0; k < 18; ++k) rev18[k] = reg[5][17 - k];
        for (int k = 0; k < 14; ++k) reg[5][k] = l5_head[k];
        for (int k = 0; k < 18; ++k) reg[5][14 + k] = rev18[k];
    }
    // Stage 1C: Lanes 6..7
    for (int k = 0; k < 25; ++k) reg[6][11 + k] = Ops::max2(reg[6][11 + k], reg[7][24 - k]);
    bitonic_merge_101_inplace<Ops, 36>(reg[6]);
    // 2-lane distributed bitonic merges
    host_2lane_bitonic_merge64<Ops>(reg[0], reg[1], 63);
    host_2lane_bitonic_merge64<Ops>(reg[4], reg[5], 49);
    // Stage 2: (Lane 4,5) <-> Lane 6
    for (int k = 0; k < 4; ++k) reg[4][28 + k] = Ops::max2(reg[4][28 + k], reg[6][35 - k]);
    for (int k = 0; k < 32; ++k) reg[5][k] = Ops::max2(reg[5][k], reg[6][31 - k]);
    host_2lane_bitonic_merge64<Ops>(reg[4], reg[5], 49);
    // Stage 3: (Lane 0,1) <-> (Lane 4,5)
    for (int k = 0; k < 17; ++k) reg[0][15 + k] = Ops::max2(reg[0][15 + k], reg[5][31 - k]);
    for (int k = 0; k < 15; ++k) reg[1][k] = Ops::max2(reg[1][k], reg[5][14 - k]);
    for (int k = 0; k < 17; ++k) reg[1][15 + k] = Ops::max2(reg[1][15 + k], reg[4][31 - k]);
    if constexpr (SORTED) host_2lane_bitonic_merge64<Ops>(reg[0], reg[1], 63);
    out_elems[0] = Ops::make(A[0] + B[0], 0u);
    for (int k = 1; k < 32; ++k) out_elems[k] = reg[0][k];
    for (int k = 0; k < 32; ++k) out_elems[32 + k] = reg[1][k];
}
#endif

// ============================================================================
// 7. Clean Drop-In Dispatch APIs (2D Extended, 3D Tensor, Rectangular)
// ============================================================================

template <int K, bool SORTED = false, typename Ops = OpsLosslessKV64>
SF_EXT_HD SF_EXT_INLINE void hyperbola_route_ext_2d(
    const float* __restrict__ A_sorted_desc,
    const float* __restrict__ B_sorted_desc,
    typename Ops::Elem* __restrict__ out_elems)
{
    if constexpr (K == 6 && !SORTED)       hyperbola_topk_6_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 6 && SORTED)   hyperbola_sorted_topk_6_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 10 && !SORTED) hyperbola_topk_10_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 10 && SORTED)  hyperbola_sorted_topk_10_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 12 && !SORTED) hyperbola_topk_12_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 12 && SORTED)  hyperbola_sorted_topk_12_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 24 && !SORTED) hyperbola_topk_24_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 24 && SORTED)  hyperbola_sorted_topk_24_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 64 && !SORTED) hyperbola_topk_64_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (K == 64 && SORTED)  hyperbola_sorted_topk_64_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
}

template <int K, bool SORTED = false, typename Ops = OpsLosslessKV64>
SF_EXT_HD SF_EXT_INLINE void hyperbola_route_3d(
    const float* __restrict__ A_sorted_desc,
    const float* __restrict__ B_sorted_desc,
    const float* __restrict__ C_sorted_desc,
    typename Ops::Elem* __restrict__ out_elems)
{
    if constexpr (K == 4 && !SORTED)       hyperbola3d_topk_4_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, C_sorted_desc, out_elems);
    else if constexpr (K == 4 && SORTED)   hyperbola3d_sorted_topk_4_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, C_sorted_desc, out_elems);
    else if constexpr (K == 8 && !SORTED)  hyperbola3d_topk_8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, C_sorted_desc, out_elems);
    else if constexpr (K == 8 && SORTED)   hyperbola3d_sorted_topk_8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, C_sorted_desc, out_elems);
    else if constexpr (K == 16 && !SORTED) hyperbola3d_topk_16_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, C_sorted_desc, out_elems);
    else if constexpr (K == 16 && SORTED)  hyperbola3d_sorted_topk_16_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, C_sorted_desc, out_elems);
}

template <int M_ROWS, int N_COLS, int K, bool SORTED = false, typename Ops = OpsLosslessKV64>
SF_EXT_HD SF_EXT_INLINE void hyperbola_route_rect(
    const float* __restrict__ A_sorted_desc,
    const float* __restrict__ B_sorted_desc,
    typename Ops::Elem* __restrict__ out_elems)
{
    if constexpr (M_ROWS == 4 && N_COLS == 16 && K == 8 && !SORTED)
        hyperbola_rect_4x16_top8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (M_ROWS == 4 && N_COLS == 16 && K == 8 && SORTED)
        hyperbola_rect_4x16_sorted_top8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (M_ROWS == 8 && N_COLS == 16 && K == 8 && !SORTED)
        hyperbola_rect_8x16_top8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (M_ROWS == 8 && N_COLS == 16 && K == 8 && SORTED)
        hyperbola_rect_8x16_sorted_top8_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (M_ROWS == 8 && N_COLS == 32 && K == 16 && !SORTED)
        hyperbola_rect_8x32_top16_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
    else if constexpr (M_ROWS == 8 && N_COLS == 32 && K == 16 && SORTED)
        hyperbola_rect_8x32_sorted_top16_dpx3_generic<Ops>(A_sorted_desc, B_sorted_desc, out_elems);
}

} // namespace ultramem_ext
} // namespace sortforge
