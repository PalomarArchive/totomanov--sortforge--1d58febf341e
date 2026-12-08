#pragma once
// ============================================================================
// hier_moe_quant.cuh — Formally Verified Hopper/Blackwell (SM90+/SM100) CUDA+PTX
//                      HierMoE-Net & TieredQuant-Net Primitives
// ============================================================================
// Generated directly from CaDiCaL Tseitin UNSAT & exhaustive SWAR verified
// circuits in records/llm_gpu/hier_moe_quant/*.json.
//
// Family 1 — HierMoE-Net (DeepSeek-V3 / R1 256 = 8x32 -> Top-4g -> Top-8):
//   * Fused Dual-Output Top2_and_Top8(32):
//       Warp-XOR: 12 shfls (Unord) / 14 shfls (SortedTop8) [vs 23 separate, 15 Bitonic]
//       DPX-3:    D=9 I=228 (Unord) / D=10 I=248 (SortedTop8) [vs 318 separate, 348 DPX Sort32]
//   * Top4(8) Group Selector:
//       Warp-XOR: 4 shfls (EXACT OPTIMAL, D=3 UNSAT)
//       DPX-3:    D=3 I=24 (EXACT DEPTH OPTIMAL, D=2 UNSAT)
//   * 4x8 -> Top-8 Multi-Way Merge (exploiting 4 sorted 8-element winning groups):
//       Warp-XOR: 5 shfls (Unord) / 8 shfls (Sorted) [vs 15 Bitonic]
//       DPX-3:    D=4 I=96 (Unord) / D=6 I=120 (Sorted)
//
// Family 2 — TieredQuant-Net (NVFP4 B=16, MXFP4 B=32, BipolarTrim, IQR):
//   * NVFP4_OutlierScale_16_k1: Warp-XOR 7 shfls | DPX-3 D=4 I=44 (EXACT DEPTH OPTIMAL)
//   * NVFP4_OutlierScale_16_k2: Warp-XOR 9 shfls | DPX-3 D=5 I=58
//   * MXFP4_OutlierScale_32_k2: Warp-XOR 12 shfls | DPX-3 D=8 I=126
//   * MXFP4_OutlierScale_32_k4: Warp-XOR 14 shfls | DPX-3 D=11 I=182
//   * BipolarTrim_16_k1/k2, BipolarTrim_32_k2, IQR_16, IQR_32 (Warp-XOR + DPX-3)
//
// Descending convention throughout: wire/lane 0 = largest, wire/lane N-1 = smallest.
// ============================================================================

#include <cstdint>
#include <cmath>

#ifndef __CUDACC__
  #ifndef __device__
    #define __device__
  #endif
  #ifndef __host__
    #define __host__
  #endif
  #ifndef __forceinline__
    #define __forceinline__ inline
  #endif
#endif

namespace sortforge {
namespace llm_gpu {

// ============================================================================
// 1. Low-Level PTX / DPX / IEEE-754 Order-Preserving Bitcast Primitives
// ============================================================================

#ifndef SORTFORGE_LLM_GPU_SORTABLE_F32_DEFINED
#define SORTFORGE_LLM_GPU_SORTABLE_F32_DEFINED
__host__ __device__ __forceinline__ int32_t float_to_sortable_i32(float f) {
#if defined(__CUDA_ARCH__)
    uint32_t u = static_cast<uint32_t>(__float_as_int(f));
#else
    uint32_t u = 0;
    __builtin_memcpy(&u, &f, sizeof(u));
#endif
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

__host__ __device__ __forceinline__ float sortable_i32_to_float(int32_t k) {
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
#endif

// Packed 32-bit Descending BF16 Key-Value: (sortable_bf16 << 16) | (0xFFFF - idx)
// Guarantees 100% bit-exact BF16 ordering + deterministic smaller-ID tie-breaking in ONE DPX register!
__host__ __device__ __forceinline__ int32_t pack_bf16_kv_desc(uint16_t bf16_bits, uint16_t idx) {
    uint16_t smask = static_cast<uint16_t>(static_cast<int16_t>(bf16_bits) >> 15) & 0x7fffu;
    int16_t skey = static_cast<int16_t>(bf16_bits ^ smask);
    uint16_t inv_idx = static_cast<uint16_t>(0xffffu - idx);
    return (static_cast<int32_t>(skey) << 16) | static_cast<int32_t>(inv_idx);
}

__host__ __device__ __forceinline__ uint16_t unpack_bf16_kv_idx(int32_t kv) {
    return static_cast<uint16_t>(0xffffu - (static_cast<uint32_t>(kv) & 0xffffu));
}

__host__ __device__ __forceinline__ uint16_t unpack_bf16_kv_bits(int32_t kv) {
    uint16_t su = static_cast<uint16_t>(static_cast<uint32_t>(kv) >> 16);
    uint16_t smask = static_cast<uint16_t>(static_cast<int16_t>(su) >> 15) & 0x7fffu;
    return static_cast<uint16_t>(su ^ smask);
}

#ifndef SORTFORGE_LLM_GPU_DPX_SORT_DESC_DEFINED
#define SORTFORGE_LLM_GPU_DPX_SORT_DESC_DEFINED
// Hopper/Blackwell (SM90+) 2-instruction Sort2 descending: (a, b) -> (max, min)
__device__ __forceinline__ void dpx_sort2_desc_s32(int32_t& a, int32_t& b) {
#if defined(__CUDA_ARCH__)
    int32_t hi = max(a, b);
    int32_t lo = min(a, b);
#else
    int32_t hi = (a >= b) ? a : b;
    int32_t lo = (a >= b) ? b : a;
#endif
    a = hi;
    b = lo;
}

// Hopper/Blackwell (SM90+) 4-instruction DPX Sort3 descending: (a, b, c) -> (max, mid, min)
// Compiles to: VIMNMX3 (min3 + max3) + 2x LOP3.B32 0x96 (3-input XOR: mid = a^b^c^lo^hi)!
__device__ __forceinline__ void dpx_sort3_desc_s32(int32_t& a, int32_t& b, int32_t& c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t t, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(t)   : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(t), "r"(lo), "r"(hi));
    a = hi; b = mid; c = lo;
#else
    int32_t lo = (a < b) ? ((a < c) ? a : c) : ((b < c) ? b : c);
    int32_t hi = (a > b) ? ((a > c) ? a : c) : ((b > c) ? b : c);
    int32_t mid = static_cast<int32_t>((static_cast<uint32_t>(a) ^ static_cast<uint32_t>(b) ^ static_cast<uint32_t>(c)) ^
                                       static_cast<uint32_t>(lo) ^ static_cast<uint32_t>(hi));
    a = hi; b = mid; c = lo;
#endif
}
#endif

// Pure Warp-XOR compare-exchange primitive (float-only)
template <int MASK, uint32_t DIR_MASK, int WIDTH = 32>
__device__ __forceinline__ void warp_xor_ce_f32(float& val, int lane) {
    float other = __shfl_xor_sync(0xffffffffu, val, MASK, WIDTH);
    bool take_max = ((DIR_MASK >> lane) & 1u) != 0u;
    val = take_max ? ((other > val) ? other : val) : ((other < val) ? other : val);
}

// Pure Warp-XOR compare-exchange primitive (KV with exact smaller-ID tie-break!)
template <int MASK, uint32_t DIR_MASK, int WIDTH = 32>
__device__ __forceinline__ void warp_xor_ce_kv(float& val, int& id, int lane) {
    float ov = __shfl_xor_sync(0xffffffffu, val, MASK, WIDTH);
    int   oi = __shfl_xor_sync(0xffffffffu, id,  MASK, WIDTH);
    bool take_max = ((DIR_MASK >> lane) & 1u) != 0u;
    bool other_beats = (ov > val) || (ov == val && oi < id);
    bool take_other = take_max ? other_beats : !other_beats;
    val = take_other ? ov : val;
    id  = take_other ? oi : id;
}

// Exact IEEE/OCP E2M1 FP4 encoder (4-bit sign + 3-bit magnitude index in [0..7])
// Representable magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
__host__ __device__ __forceinline__ uint8_t quantize_e2m1_code(float x, float inv_scale) {
    uint8_t sign_bit = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x) * inv_scale;
    uint8_t mag = 0u;
    if (a >= 2.5f) {
        mag = (a >= 5.0f) ? 7u : ((a >= 3.5f) ? 6u : 5u);
    } else {
        if (a >= 1.25f) mag = (a >= 1.75f) ? 4u : 3u;
        else mag = (a >= 0.75f) ? 2u : ((a >= 0.25f) ? 1u : 0u);
    }
    return static_cast<uint8_t>(sign_bit | mag);
}

// ============================================================================
// 2. PART A — HierMoE-Net (DeepSeek-V3 / R1 256-Expert Fused Warp & DPX Kernels)
// ============================================================================

// A1. Warp-XOR Fused Dual-Output Top2_and_Top8_Unord(32): 12 shfls (2^32 CaDiCaL UNSAT)
__device__ __forceinline__ void hier_moe_top2_and_top8_unord_32_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<1, 0x99999999u, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0xc3c3c3c3u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0xa5a5a5a5u, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<15, 0x00ff00ffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<23, 0x0000ffffu, 32>(val, id, lane);
    warp_xor_ce_kv<6, 0x0f0f0f0fu, 32>(val, id, lane);
}

// A2. Warp-XOR Fused Dual-Output Top2_and_SortedTop8(32): 14 shfls (2^32 CaDiCaL UNSAT)
__device__ __forceinline__ void hier_moe_top2_and_sorted_top8_32_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<1, 0x99999999u, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0xc3c3c3c3u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0xa5a5a5a5u, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<15, 0x00ff00ffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<23, 0x0000ffffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
}

// A3. Warp-XOR Top4(8) Group Selector: 4 shfls (EXACT OPTIMAL, D=3 UNSAT)
__device__ __forceinline__ void hier_moe_top4_8_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<1, 0x00000055u, 8>(val, id, lane);
    warp_xor_ce_kv<2, 0x00000033u, 8>(val, id, lane);
    warp_xor_ce_kv<3, 0x00000033u, 8>(val, id, lane);
    warp_xor_ce_kv<7, 0x0000000fu, 8>(val, id, lane);
}

// A4. Warp-XOR 4x8 -> Unordered Top-8 Multi-Way Merge: 5 shfls (9^4 CaDiCaL UNSAT)
__device__ __forceinline__ void hier_moe_merge4x8_unord_top8_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<15, 0x00ff00ffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<23, 0x0000ffffu, 32>(val, id, lane);
}

// A5. Warp-XOR 4x8 -> Sorted Top-8 Multi-Way Merge: 8 shfls (9^4 CaDiCaL UNSAT)
__device__ __forceinline__ void hier_moe_merge4x8_sorted_top8_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<15, 0x00ff00ffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<23, 0x0000ffffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
}

// ----------------------------------------------------------------------------
// Drop-In Full DeepSeek-V3 256-Expert Fused Warp-Register Router (ZERO Shared Memory!)
// ----------------------------------------------------------------------------
// Each warp routes 1 token across all 256 experts (8 groups x 32 experts):
//   1. For each group g in 0..7: run 14-shfl fused Top2_and_SortedTop8(32) in registers
//      -> extracts group score s_{g,1} + s_{g,2} AND shrinks 32 -> 8 sorted survivors!
//   2. Run exact-optimal 4-shfl Top4(8) on lanes 0..7 -> selects Top-4 winning groups!
//   3. Assemble winning 4x8 = 32 sorted candidates across the warp via pure register shuffles!
//   4. Run 8-shfl (sorted) or 5-shfl (unordered) Merge4x8 -> global Top-8 on lanes 0..7!
//
// Outputs (valid on lanes 0..7, or written to out_expert_ids[0..7] / out_weights[0..7]):
template <bool SORTED_OUTPUT = true>
__device__ __forceinline__ void deepseek_v3_hier_moe_route_256(
    const float* __restrict__ selection_scores, // [256]: sigmoid(logit) + routing_bias
    const float* __restrict__ raw_affinities,   // [256]: sigmoid(logit) (pass nullptr to skip weight norm)
    int* __restrict__ out_expert_ids,           // [8]: winning global expert IDs
    float* __restrict__ out_weights,            // [8]: normalized gating weights (or selection scores if raw_affinities==nullptr)
    float routed_scaling_factor = 2.5f
) {
    const int lane = static_cast<int>(threadIdx.x & 31u);

    // Per-lane register cache of each group's sorted Top-8 (valid on lanes 0..7; ZERO shared memory!)
    float grp_top8_val[8];
    int   grp_top8_id[8];

    float my_grp_score = -3.402823466e+38f;
    int   my_grp_id    = lane;

#if defined(__CUDACC__)
    #pragma unroll
#endif
    for (int g = 0; g < 8; ++g) {
        int eid = (g << 5) | lane;
        float v = selection_scores[eid];
        hier_moe_top2_and_sorted_top8_32_warp(v, eid, lane);

        // Broadcast group Top-2 scores s_{g,1}, s_{g,2} to lane g
        float s1 = __shfl_sync(0xffffffffu, v, 0);
        float s2 = __shfl_sync(0xffffffffu, v, 1);
        if (lane == g) {
            my_grp_score = s1 + s2;
            my_grp_id    = g;
        }
        // Lanes 0..7 hold the exact sorted Top-8 of group g!
        grp_top8_val[g] = v;
        grp_top8_id[g]  = eid;
    }

    // Stage 2: Exact-optimal 4-shfl Top4(8) group selection on lanes 0..7
    hier_moe_top4_8_warp(my_grp_score, my_grp_id, lane & 7);

    // Broadcast the 4 winning group IDs to all 32 lanes
    int win_g0 = __shfl_sync(0xffffffffu, my_grp_id, 0);
    int win_g1 = __shfl_sync(0xffffffffu, my_grp_id, 1);
    int win_g2 = __shfl_sync(0xffffffffu, my_grp_id, 2);
    int win_g3 = __shfl_sync(0xffffffffu, my_grp_id, 3);

    // Stage 3: Pure-register gather of 4 winning groups x 8 sorted survivors = 32 lanes!
    const int slot = lane >> 3;  // 0..3 (which winning group)
    const int rank = lane & 7;   // 0..7 (which survivor inside that group)
    int target_g = (slot == 0) ? win_g0 : ((slot == 1) ? win_g1 : ((slot == 2) ? win_g2 : win_g3));

    // Each lane 0..7 selects the register for the group requested by lanes with matching `rank`
    // Using 4 broadcast shuffles (zero shared memory, zero dynamic register indexing spills!)
    float cand_v = 0.0f;
    int   cand_id = 0;
#if defined(__CUDACC__)
    #pragma unroll
#endif
    for (int g = 0; g < 8; ++g) {
        float gv = __shfl_sync(0xffffffffu, grp_top8_val[g], rank);
        int   gi = __shfl_sync(0xffffffffu, grp_top8_id[g],  rank);
        if (target_g == g) {
            cand_v  = gv;
            cand_id = gi;
        }
    }

    // Stage 4: Multi-way 4x8 -> Top-8 merge (8 shfls sorted OR 5 shfls unordered!)
    if constexpr (SORTED_OUTPUT) {
        hier_moe_merge4x8_sorted_top8_warp(cand_v, cand_id, lane);
    } else {
        hier_moe_merge4x8_unord_top8_warp(cand_v, cand_id, lane);
    }

    // Final write-out + DeepSeek-V3 normalized gating weights on lanes 0..7
    float w_raw = (lane < 8) ? ((raw_affinities != nullptr) ? raw_affinities[cand_id] : cand_v) : 0.0f;
    // Sub-warp 8-lane reduction sum for DeepSeek-V3 weight normalization
    float w_sum = w_raw;
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 4, 8);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 2, 8);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 1, 8);

    if (lane < 8) {
        out_expert_ids[lane] = cand_id;
        out_weights[lane] = (raw_affinities != nullptr)
            ? (w_raw / (w_sum + 1e-20f)) * routed_scaling_factor
            : cand_v;
    }
}

// Hopper/Blackwell DPX-3 Building Blocks for HierMoE-Net (in-thread / register-file BF16-KV or s32)
// HierMoE_Top4_8 DPX-3: D=3, I=24 (Sort3=5, Sort2=2), EXACT_CADICAL_TSEITIN_2^8_UNSAT + EXHAUSTIVE_SWAR_2^8
__device__ __forceinline__ void hier_moe_top4_8_dpx3(int32_t w[8]) {
    // Layer 0
    dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[0], w[3], w[5]); dpx_sort3_desc_s32(w[1], w[2], w[6]);
    // Layer 1
    dpx_sort2_desc_s32(w[0], w[1]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort3_desc_s32(w[5], w[6], w[7]);
    // Layer 2
    dpx_sort3_desc_s32(w[1], w[3], w[5]);
}

// HierMoE_Top2_and_Top8_Unord_32 DPX-3: D=9, I=228 (Sort3=40, Sort2=34), EXACT_CADICAL_TSEITIN_2^32_UNSAT
__device__ __forceinline__ void hier_moe_top2_and_top8_unord_32_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[26], w[27], w[28]); dpx_sort2_desc_s32(w[24], w[25]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[18], w[19], w[20]); dpx_sort2_desc_s32(w[16], w[17]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort2_desc_s32(w[0], w[1]);
    // Layer 1
    dpx_sort2_desc_s32(w[28], w[31]); dpx_sort3_desc_s32(w[25], w[27], w[30]); dpx_sort3_desc_s32(w[24], w[26], w[29]); dpx_sort2_desc_s32(w[20], w[23]); dpx_sort3_desc_s32(w[17], w[19], w[22]); dpx_sort3_desc_s32(w[16], w[18], w[21]); dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]); dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]);
    // Layer 2
    dpx_sort3_desc_s32(w[27], w[28], w[29]); dpx_sort3_desc_s32(w[19], w[20], w[21]); dpx_sort3_desc_s32(w[11], w[12], w[13]); dpx_sort3_desc_s32(w[3], w[4], w[5]);
    // Layer 3
    dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[25], w[26], w[27]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[17], w[18], w[19]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[1], w[2], w[3]);
    // Layer 4
    dpx_sort2_desc_s32(w[21], w[31]); dpx_sort2_desc_s32(w[22], w[30]); dpx_sort2_desc_s32(w[23], w[29]); dpx_sort2_desc_s32(w[16], w[27]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[25]); dpx_sort2_desc_s32(w[19], w[24]); dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]); dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]);
    // Layer 5
    dpx_sort3_desc_s32(w[21], w[25], w[28]); dpx_sort3_desc_s32(w[22], w[24], w[27]); dpx_sort3_desc_s32(w[20], w[23], w[26]); dpx_sort2_desc_s32(w[16], w[19]); dpx_sort3_desc_s32(w[5], w[9], w[12]); dpx_sort3_desc_s32(w[6], w[8], w[11]); dpx_sort3_desc_s32(w[4], w[7], w[10]); dpx_sort2_desc_s32(w[0], w[3]);
    // Layer 6
    dpx_sort3_desc_s32(w[23], w[24], w[25]); dpx_sort3_desc_s32(w[20], w[21], w[22]); dpx_sort3_desc_s32(w[17], w[18], w[19]); dpx_sort3_desc_s32(w[7], w[8], w[9]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]);
    // Layer 7
    dpx_sort2_desc_s32(w[0], w[23]); dpx_sort2_desc_s32(w[1], w[22]); dpx_sort2_desc_s32(w[2], w[21]); dpx_sort2_desc_s32(w[3], w[20]); dpx_sort2_desc_s32(w[4], w[19]); dpx_sort2_desc_s32(w[5], w[18]); dpx_sort2_desc_s32(w[6], w[17]); dpx_sort2_desc_s32(w[7], w[16]);
    // Layer 8
    dpx_sort2_desc_s32(w[0], w[6]); dpx_sort2_desc_s32(w[1], w[7]);
}

// HierMoE_Top2_and_SortedTop8_32 DPX-3: D=10, I=248 (Sort3=46, Sort2=32), EXACT_CADICAL_TSEITIN_2^32_UNSAT
__device__ __forceinline__ void hier_moe_top2_and_sorted_top8_32_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[26], w[27], w[28]); dpx_sort2_desc_s32(w[24], w[25]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[18], w[19], w[20]); dpx_sort2_desc_s32(w[16], w[17]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort2_desc_s32(w[0], w[1]);
    // Layer 1
    dpx_sort2_desc_s32(w[28], w[31]); dpx_sort3_desc_s32(w[25], w[27], w[30]); dpx_sort3_desc_s32(w[24], w[26], w[29]); dpx_sort2_desc_s32(w[20], w[23]); dpx_sort3_desc_s32(w[17], w[19], w[22]); dpx_sort3_desc_s32(w[16], w[18], w[21]); dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]); dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]);
    // Layer 2
    dpx_sort3_desc_s32(w[27], w[28], w[29]); dpx_sort3_desc_s32(w[19], w[20], w[21]); dpx_sort3_desc_s32(w[11], w[12], w[13]); dpx_sort3_desc_s32(w[3], w[4], w[5]);
    // Layer 3
    dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[25], w[26], w[27]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[17], w[18], w[19]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[1], w[2], w[3]);
    // Layer 4
    dpx_sort2_desc_s32(w[21], w[31]); dpx_sort2_desc_s32(w[22], w[30]); dpx_sort2_desc_s32(w[23], w[29]); dpx_sort2_desc_s32(w[16], w[27]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[25]); dpx_sort2_desc_s32(w[19], w[24]); dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]); dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]);
    // Layer 5
    dpx_sort3_desc_s32(w[21], w[25], w[28]); dpx_sort3_desc_s32(w[22], w[24], w[27]); dpx_sort3_desc_s32(w[20], w[23], w[26]); dpx_sort2_desc_s32(w[16], w[19]); dpx_sort3_desc_s32(w[5], w[9], w[12]); dpx_sort3_desc_s32(w[6], w[8], w[11]); dpx_sort3_desc_s32(w[4], w[7], w[10]); dpx_sort2_desc_s32(w[0], w[3]);
    // Layer 6
    dpx_sort3_desc_s32(w[23], w[24], w[25]); dpx_sort3_desc_s32(w[20], w[21], w[22]); dpx_sort3_desc_s32(w[17], w[18], w[19]); dpx_sort3_desc_s32(w[7], w[8], w[9]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]);
    // Layer 7
    dpx_sort2_desc_s32(w[5], w[23]); dpx_sort2_desc_s32(w[6], w[22]); dpx_sort2_desc_s32(w[7], w[21]); dpx_sort2_desc_s32(w[0], w[19]); dpx_sort2_desc_s32(w[1], w[18]); dpx_sort2_desc_s32(w[2], w[17]); dpx_sort2_desc_s32(w[3], w[16]);
    // Layer 8
    dpx_sort3_desc_s32(w[5], w[17], w[20]); dpx_sort3_desc_s32(w[6], w[16], w[19]); dpx_sort3_desc_s32(w[4], w[7], w[18]); dpx_sort2_desc_s32(w[0], w[3]);
    // Layer 9
    dpx_sort3_desc_s32(w[7], w[16], w[17]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]);
}

// HierMoE_Merge4x8_Top8_Unord DPX-3: D=4, I=96 (Sort3=12, Sort2=24), EXACT_CADICAL_TSEITIN_9^4_UNSAT + EXHAUSTIVE_SWAR_9^4
__device__ __forceinline__ void hier_moe_merge4x8_unord_top8_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]); dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]); dpx_sort2_desc_s32(w[21], w[31]); dpx_sort2_desc_s32(w[22], w[30]); dpx_sort2_desc_s32(w[23], w[29]); dpx_sort2_desc_s32(w[16], w[27]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[25]); dpx_sort2_desc_s32(w[19], w[24]);
    // Layer 1
    dpx_sort3_desc_s32(w[5], w[9], w[12]); dpx_sort3_desc_s32(w[6], w[8], w[11]); dpx_sort3_desc_s32(w[4], w[7], w[10]); dpx_sort2_desc_s32(w[0], w[3]); dpx_sort3_desc_s32(w[21], w[25], w[28]); dpx_sort3_desc_s32(w[22], w[24], w[27]); dpx_sort3_desc_s32(w[20], w[23], w[26]); dpx_sort2_desc_s32(w[16], w[19]);
    // Layer 2
    dpx_sort3_desc_s32(w[7], w[8], w[9]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[23], w[24], w[25]); dpx_sort3_desc_s32(w[20], w[21], w[22]); dpx_sort3_desc_s32(w[17], w[18], w[19]);
    // Layer 3
    dpx_sort2_desc_s32(w[0], w[23]); dpx_sort2_desc_s32(w[1], w[22]); dpx_sort2_desc_s32(w[2], w[21]); dpx_sort2_desc_s32(w[3], w[20]); dpx_sort2_desc_s32(w[4], w[19]); dpx_sort2_desc_s32(w[5], w[18]); dpx_sort2_desc_s32(w[6], w[17]); dpx_sort2_desc_s32(w[7], w[16]);
}

// HierMoE_Merge4x8_SortedTop8 DPX-3: D=6, I=120 (Sort3=18, Sort2=24), EXACT_CADICAL_TSEITIN_9^4_UNSAT + EXHAUSTIVE_SWAR_9^4
__device__ __forceinline__ void hier_moe_merge4x8_sorted_top8_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]); dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]); dpx_sort2_desc_s32(w[21], w[31]); dpx_sort2_desc_s32(w[22], w[30]); dpx_sort2_desc_s32(w[23], w[29]); dpx_sort2_desc_s32(w[16], w[27]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[25]); dpx_sort2_desc_s32(w[19], w[24]);
    // Layer 1
    dpx_sort3_desc_s32(w[5], w[9], w[12]); dpx_sort3_desc_s32(w[6], w[8], w[11]); dpx_sort3_desc_s32(w[4], w[7], w[10]); dpx_sort2_desc_s32(w[0], w[3]); dpx_sort3_desc_s32(w[21], w[25], w[28]); dpx_sort3_desc_s32(w[22], w[24], w[27]); dpx_sort3_desc_s32(w[20], w[23], w[26]); dpx_sort2_desc_s32(w[16], w[19]);
    // Layer 2
    dpx_sort3_desc_s32(w[7], w[8], w[9]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[23], w[24], w[25]); dpx_sort3_desc_s32(w[20], w[21], w[22]); dpx_sort3_desc_s32(w[17], w[18], w[19]);
    // Layer 3
    dpx_sort2_desc_s32(w[5], w[23]); dpx_sort2_desc_s32(w[6], w[22]); dpx_sort2_desc_s32(w[7], w[21]); dpx_sort2_desc_s32(w[0], w[19]); dpx_sort2_desc_s32(w[1], w[18]); dpx_sort2_desc_s32(w[2], w[17]); dpx_sort2_desc_s32(w[3], w[16]);
    // Layer 4
    dpx_sort3_desc_s32(w[5], w[17], w[20]); dpx_sort3_desc_s32(w[6], w[16], w[19]); dpx_sort3_desc_s32(w[4], w[7], w[18]); dpx_sort2_desc_s32(w[0], w[3]);
    // Layer 5
    dpx_sort3_desc_s32(w[7], w[16], w[17]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]);
}

// ============================================================================
// 3. PART B — TieredQuant-Net: Blackwell NVFP4 (B=16) & OCP MXFP4 (B=32)
//             + Bipolar Winsorization + Simultaneous IQR (Warp-XOR & DPX-3)
// ============================================================================

// B1. NVFP4 (B=16) OutlierScale k=1 (7 shfls) & k=2 (9 shfls) Warp-XOR
__device__ __forceinline__ void nvfp4_outlier_scale_16_k1_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<8, 0x000000ffu, 16>(val, id, lane);
    warp_xor_ce_kv<2, 0x0000c3c3u, 16>(val, id, lane);
    warp_xor_ce_kv<1, 0x00006565u, 16>(val, id, lane);
    warp_xor_ce_kv<7, 0x0000330fu, 16>(val, id, lane);
    warp_xor_ce_kv<9, 0x00009c93u, 16>(val, id, lane);
    warp_xor_ce_kv<1, 0x000056a5u, 16>(val, id, lane);
    warp_xor_ce_kv<11, 0x0000629bu, 16>(val, id, lane);
}

__device__ __forceinline__ void nvfp4_outlier_scale_16_k2_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<1, 0x00005696u, 16>(val, id, lane);
    warp_xor_ce_kv<2, 0x0000c33cu, 16>(val, id, lane);
    warp_xor_ce_kv<1, 0x00006595u, 16>(val, id, lane);
    warp_xor_ce_kv<4, 0x00000f0fu, 16>(val, id, lane);
    warp_xor_ce_kv<2, 0x00009666u, 16>(val, id, lane);
    warp_xor_ce_kv<1, 0x0000a699u, 16>(val, id, lane);
    warp_xor_ce_kv<8, 0x0000f00fu, 16>(val, id, lane);
    warp_xor_ce_kv<2, 0x0000c993u, 16>(val, id, lane);
    warp_xor_ce_kv<1, 0x00009665u, 16>(val, id, lane);
}

// B2. MXFP4 (B=32) OutlierScale k=2 (12 shfls) & k=4 (14 shfls) Warp-XOR
__device__ __forceinline__ void mxfp4_outlier_scale_32_k2_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<1, 0x56965696u, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0xc33cc33cu, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x65956595u, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x96669666u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0xa699a699u, 32>(val, id, lane);
    warp_xor_ce_kv<8, 0xf00ff00fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0xc993c993u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x96659665u, 32>(val, id, lane);
    warp_xor_ce_kv<19, 0x0000ffffu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
}

__device__ __forceinline__ void mxfp4_outlier_scale_32_k4_warp(float& val, int& id, int lane) {
    warp_xor_ce_kv<1, 0x99999999u, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0xc3c3c3c3u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0xa5a5a5a5u, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0xf00ff00fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0xcc33cc33u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0xaa55aa55u, 32>(val, id, lane);
    warp_xor_ce_kv<8, 0x00ff00ffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
    warp_xor_ce_kv<23, 0x0000ffffu, 32>(val, id, lane);
    warp_xor_ce_kv<4, 0x0f0f0f0fu, 32>(val, id, lane);
    warp_xor_ce_kv<2, 0x33333333u, 32>(val, id, lane);
    warp_xor_ce_kv<1, 0x55555555u, 32>(val, id, lane);
}

// B3. Bipolar Winsorization & Simultaneous IQR Warp-XOR
__device__ __forceinline__ void bipolar_trim_16_k1_warp(float& val, int lane) {
    warp_xor_ce_f32<4, 0x00000f0fu, 16>(val, lane);
    warp_xor_ce_f32<1, 0x00005a5au, 16>(val, lane);
    warp_xor_ce_f32<10, 0x0000aa55u, 16>(val, lane);
    warp_xor_ce_f32<2, 0x00009c36u, 16>(val, lane);
    warp_xor_ce_f32<13, 0x0000a99au, 16>(val, lane);
    warp_xor_ce_f32<5, 0x00001d47u, 16>(val, lane);
    warp_xor_ce_f32<11, 0x000000ffu, 16>(val, lane);
}

__device__ __forceinline__ void bipolar_trim_16_k2_warp(float& val, int lane) {
    warp_xor_ce_f32<1, 0x00009699u, 16>(val, lane);
    warp_xor_ce_f32<2, 0x00003c3cu, 16>(val, lane);
    warp_xor_ce_f32<1, 0x0000659au, 16>(val, lane);
    warp_xor_ce_f32<4, 0x00000f0fu, 16>(val, lane);
    warp_xor_ce_f32<2, 0x00009c63u, 16>(val, lane);
    warp_xor_ce_f32<1, 0x00006a99u, 16>(val, lane);
    warp_xor_ce_f32<8, 0x000000ffu, 16>(val, lane);
    warp_xor_ce_f32<2, 0x00003c93u, 16>(val, lane);
    warp_xor_ce_f32<1, 0x00005955u, 16>(val, lane);
}

__device__ __forceinline__ void bipolar_trim_32_k2_warp(float& val, int lane) {
    warp_xor_ce_f32<1, 0x96999699u, 32>(val, lane);
    warp_xor_ce_f32<2, 0x3c3c3c3cu, 32>(val, lane);
    warp_xor_ce_f32<1, 0x659a659au, 32>(val, lane);
    warp_xor_ce_f32<4, 0x0f0f0f0fu, 32>(val, lane);
    warp_xor_ce_f32<2, 0x9c639c63u, 32>(val, lane);
    warp_xor_ce_f32<1, 0x6a996a99u, 32>(val, lane);
    warp_xor_ce_f32<8, 0x00ff00ffu, 32>(val, lane);
    warp_xor_ce_f32<2, 0x3c933c93u, 32>(val, lane);
    warp_xor_ce_f32<1, 0x59555955u, 32>(val, lane);
    warp_xor_ce_f32<18, 0x0800fdffu, 32>(val, lane);
    warp_xor_ce_f32<1, 0x9aa5aaa9u, 32>(val, lane);
    warp_xor_ce_f32<2, 0x3ccc6cc3u, 32>(val, lane);
    warp_xor_ce_f32<1, 0x9aa6aaa6u, 32>(val, lane);
}

__device__ __forceinline__ void iqr_16_warp(float& val, int lane) {
    warp_xor_ce_f32<1, 0x000066a5u, 16>(val, lane);
    warp_xor_ce_f32<2, 0x00003c96u, 16>(val, lane);
    warp_xor_ce_f32<1, 0x0000a569u, 16>(val, lane);
    warp_xor_ce_f32<4, 0x00000f0fu, 16>(val, lane);
    warp_xor_ce_f32<2, 0x0000c333u, 16>(val, lane);
    warp_xor_ce_f32<1, 0x00006a95u, 16>(val, lane);
    warp_xor_ce_f32<8, 0x000003fcu, 16>(val, lane);
    warp_xor_ce_f32<2, 0x0000333cu, 16>(val, lane);
    warp_xor_ce_f32<1, 0x00005555u, 16>(val, lane);
}

__device__ __forceinline__ void iqr_32_warp(float& val, int lane) {
    warp_xor_ce_f32<1, 0x99999999u, 32>(val, lane);
    warp_xor_ce_f32<2, 0xc3c3c3c3u, 32>(val, lane);
    warp_xor_ce_f32<1, 0xa5a5a5a5u, 32>(val, lane);
    warp_xor_ce_f32<4, 0xf00ff00fu, 32>(val, lane);
    warp_xor_ce_f32<2, 0xcc33cc33u, 32>(val, lane);
    warp_xor_ce_f32<1, 0xaa55aa55u, 32>(val, lane);
    warp_xor_ce_f32<8, 0x00ff00ffu, 32>(val, lane);
    warp_xor_ce_f32<4, 0x0f0f0f0fu, 32>(val, lane);
    warp_xor_ce_f32<2, 0x33333333u, 32>(val, lane);
    warp_xor_ce_f32<1, 0x55555555u, 32>(val, lane);
    warp_xor_ce_f32<23, 0x0000ffffu, 32>(val, lane);
    warp_xor_ce_f32<4, 0x0f0f0f0fu, 32>(val, lane);
    warp_xor_ce_f32<2, 0x33333333u, 32>(val, lane);
    warp_xor_ce_f32<1, 0x55555555u, 32>(val, lane);
}

// ----------------------------------------------------------------------------
// Drop-In Blackwell NVFP4 (B=16, E2M1) Outlier-Clipped Block Quantizer (Half-Warp!)
// ----------------------------------------------------------------------------
// 16 lanes cooperatively quantize one 16-element NVFP4 microblock:
//   * Extracts exact Top-K (K=1 or K=2) largest-|x| outliers into sparse FP16/FP32 channel
//   * Computes exact (K+1)-th largest |x| -> FP4 E2M1 block scale = x_{(K+1)} / 6.0f
//   * Quantizes all non-outlier elements into packed 4-bit E2M1 codes (uint64_t = 16x4 bits!)
template <int K_OUTLIERS = 2>
__device__ __forceinline__ void nvfp4_outlier_quant_16(
    const float* __restrict__ block_in,     // [16] activations for this microblock
    uint8_t* __restrict__ out_fp4_packed,   // [8] bytes (16 packed E2M1 nibbles)
    float* __restrict__ out_block_scale,    // [1] exact (K+1)-th |x| / 6.0f
    uint8_t* __restrict__ out_outlier_idx,  // [K] outlier positions in [0..15]
    float* __restrict__ out_outlier_val     // [K] exact outlier values (for sparse FP16 channel)
) {
    static_assert(K_OUTLIERS == 1 || K_OUTLIERS == 2, "NVFP4 supports K_OUTLIERS = 1 or 2");
    const int lane16 = static_cast<int>(threadIdx.x & 15u);
    const float x = block_in[lane16];
    float mag = fabsf(x);
    int   idx = lane16;

    if constexpr (K_OUTLIERS == 1) {
        nvfp4_outlier_scale_16_k1_warp(mag, idx, lane16);
    } else {
        nvfp4_outlier_scale_16_k2_warp(mag, idx, lane16);
    }

    // Lane K_OUTLIERS holds the exact (K+1)-th largest |x|!
    float clip_max = __shfl_sync(0xffffffffu, mag, K_OUTLIERS, 16);
    float scale = clip_max * (1.0f / 6.0f);
    float inv_scale = (scale > 1e-30f) ? (1.0f / scale) : 0.0f;

    // Broadcast outlier indices to detect whether my lane is extracted into sparse channel
    int out_i0 = __shfl_sync(0xffffffffu, idx, 0, 16);
    int out_i1 = (K_OUTLIERS == 2) ? __shfl_sync(0xffffffffu, idx, 1, 16) : -1;
    bool is_outlier = (lane16 == out_i0) || (K_OUTLIERS == 2 && lane16 == out_i1);

    // Outlier lanes store 0 in FP4 channel (reconstructed from sparse FP16 channel); others quantize!
    uint8_t q4 = is_outlier ? 0u : quantize_e2m1_code(x, inv_scale);
    // Pack adjacent pairs (lane 2t, 2t+1) via 1-cycle XOR shuffle!
    uint8_t partner_q4 = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<int>(q4), 1, 16));
    if ((lane16 & 1) == 0) {
        out_fp4_packed[lane16 >> 1] = static_cast<uint8_t>((q4 & 0x0fu) | ((partner_q4 & 0x0fu) << 4));
    }
    if (lane16 == 0) {
        *out_block_scale = scale;
    }
    if (lane16 < K_OUTLIERS) {
        out_outlier_idx[lane16] = static_cast<uint8_t>(idx);
        out_outlier_val[lane16] = block_in[idx];
    }
}

// ----------------------------------------------------------------------------
// Drop-In OCP MXFP4 (B=32, E2M1) Outlier-Clipped Block Quantizer (Full Warp!)
// ----------------------------------------------------------------------------
// 32 lanes cooperatively quantize one 32-element MXFP4 microblock:
//   * K_OUTLIERS = 2: 12-shfl TieredSelect(32; [2, 3])
//   * K_OUTLIERS = 4: 14-shfl TieredSelect(32; [4, 5])
template <int K_OUTLIERS = 2>
__device__ __forceinline__ void mxfp4_outlier_quant_32(
    const float* __restrict__ block_in,     // [32] activations for this microblock
    uint8_t* __restrict__ out_fp4_packed,   // [16] bytes (32 packed E2M1 nibbles)
    float* __restrict__ out_block_scale,    // [1] exact (K+1)-th |x| / 6.0f
    uint8_t* __restrict__ out_outlier_idx,  // [K] outlier positions in [0..31]
    float* __restrict__ out_outlier_val     // [K] exact outlier values
) {
    static_assert(K_OUTLIERS == 2 || K_OUTLIERS == 4, "MXFP4 supports K_OUTLIERS = 2 or 4");
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const float x = block_in[lane];
    float mag = fabsf(x);
    int   idx = lane;

    if constexpr (K_OUTLIERS == 2) {
        mxfp4_outlier_scale_32_k2_warp(mag, idx, lane);
    } else {
        mxfp4_outlier_scale_32_k4_warp(mag, idx, lane);
    }

    float clip_max = __shfl_sync(0xffffffffu, mag, K_OUTLIERS);
    float scale = clip_max * (1.0f / 6.0f);
    float inv_scale = (scale > 1e-30f) ? (1.0f / scale) : 0.0f;

    bool is_outlier = false;
#if defined(__CUDACC__)
    #pragma unroll
#endif
    for (int k = 0; k < K_OUTLIERS; ++k) {
        int oi = __shfl_sync(0xffffffffu, idx, k);
        if (lane == oi) is_outlier = true;
    }

    uint8_t q4 = is_outlier ? 0u : quantize_e2m1_code(x, inv_scale);
    uint8_t partner_q4 = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<int>(q4), 1));
    if ((lane & 1) == 0) {
        out_fp4_packed[lane >> 1] = static_cast<uint8_t>((q4 & 0x0fu) | ((partner_q4 & 0x0fu) << 4));
    }
    if (lane == 0) {
        *out_block_scale = scale;
    }
    if (lane < K_OUTLIERS) {
        out_outlier_idx[lane] = static_cast<uint8_t>(idx);
        out_outlier_val[lane] = block_in[idx];
    }
}

// Hopper/Blackwell DPX-3 TieredQuant-Net Primitives (In-Thread Register File)
// NVFP4_OutlierScale_16_k1 DPX-3: D=4, I=44 (Sort3=9, Sort2=4), EXACT_CADICAL_TSEITIN_2^16_UNSAT + EXHAUSTIVE_SWAR_2^16
__device__ __forceinline__ void nvfp4_outlier_scale_16_k1_dpx3(int32_t w[16]) {
    // Layer 0
    dpx_sort3_desc_s32(w[12], w[13], w[14]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[6], w[7], w[8]); dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[0], w[1], w[2]);
    // Layer 1
    dpx_sort3_desc_s32(w[9], w[12], w[15]); dpx_sort3_desc_s32(w[0], w[3], w[6]); dpx_sort2_desc_s32(w[10], w[13]); dpx_sort3_desc_s32(w[1], w[4], w[7]);
    // Layer 2
    dpx_sort2_desc_s32(w[0], w[9]); dpx_sort2_desc_s32(w[3], w[12]); dpx_sort2_desc_s32(w[1], w[10]);
    // Layer 3
    dpx_sort3_desc_s32(w[1], w[3], w[9]);
}

// NVFP4_OutlierScale_16_k2 DPX-3: D=5, I=58 (Sort3=11, Sort2=7), EXACT_CADICAL_TSEITIN_2^16_UNSAT + EXHAUSTIVE_SWAR_2^16
__device__ __forceinline__ void nvfp4_outlier_scale_16_k2_dpx3(int32_t w[16]) {
    // Layer 0
    dpx_sort3_desc_s32(w[12], w[13], w[14]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[6], w[7], w[8]); dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[0], w[1], w[2]);
    // Layer 1
    dpx_sort3_desc_s32(w[9], w[12], w[15]); dpx_sort3_desc_s32(w[0], w[3], w[6]); dpx_sort2_desc_s32(w[10], w[13]); dpx_sort3_desc_s32(w[1], w[4], w[7]); dpx_sort2_desc_s32(w[11], w[14]); dpx_sort3_desc_s32(w[2], w[5], w[8]);
    // Layer 2
    dpx_sort2_desc_s32(w[0], w[9]); dpx_sort2_desc_s32(w[3], w[12]); dpx_sort2_desc_s32(w[6], w[15]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[11]);
    // Layer 3
    dpx_sort3_desc_s32(w[1], w[3], w[9]);
    // Layer 4
    dpx_sort3_desc_s32(w[2], w[3], w[6]);
}

// MXFP4_OutlierScale_32_k2 DPX-3: D=8, I=126 (Sort3=23, Sort2=17), EXACT_CADICAL_TSEITIN_2^32_UNSAT
__device__ __forceinline__ void mxfp4_outlier_scale_32_k2_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort3_desc_s32(w[12], w[13], w[14]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[6], w[7], w[8]); dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[0], w[1], w[2]); dpx_sort3_desc_s32(w[28], w[29], w[30]); dpx_sort3_desc_s32(w[25], w[26], w[27]); dpx_sort3_desc_s32(w[22], w[23], w[24]); dpx_sort3_desc_s32(w[19], w[20], w[21]); dpx_sort3_desc_s32(w[16], w[17], w[18]);
    // Layer 1
    dpx_sort3_desc_s32(w[9], w[12], w[15]); dpx_sort3_desc_s32(w[0], w[3], w[6]); dpx_sort2_desc_s32(w[10], w[13]); dpx_sort3_desc_s32(w[1], w[4], w[7]); dpx_sort2_desc_s32(w[11], w[14]); dpx_sort3_desc_s32(w[2], w[5], w[8]); dpx_sort3_desc_s32(w[25], w[28], w[31]); dpx_sort3_desc_s32(w[16], w[19], w[22]); dpx_sort2_desc_s32(w[26], w[29]); dpx_sort3_desc_s32(w[17], w[20], w[23]); dpx_sort2_desc_s32(w[27], w[30]); dpx_sort3_desc_s32(w[18], w[21], w[24]);
    // Layer 2
    dpx_sort2_desc_s32(w[0], w[9]); dpx_sort2_desc_s32(w[3], w[12]); dpx_sort2_desc_s32(w[6], w[15]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[11]); dpx_sort2_desc_s32(w[16], w[25]); dpx_sort2_desc_s32(w[19], w[28]); dpx_sort2_desc_s32(w[22], w[31]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[27]);
    // Layer 3
    dpx_sort3_desc_s32(w[1], w[3], w[9]); dpx_sort3_desc_s32(w[17], w[19], w[25]);
    // Layer 4
    dpx_sort3_desc_s32(w[2], w[3], w[6]); dpx_sort3_desc_s32(w[18], w[19], w[22]);
    // Layer 5
    dpx_sort3_desc_s32(w[0], w[17], w[18]); dpx_sort2_desc_s32(w[1], w[16]);
    // Layer 6
    dpx_sort2_desc_s32(w[2], w[17]);
    // Layer 7
    dpx_sort2_desc_s32(w[2], w[16]);
}

// MXFP4_OutlierScale_32_k4 DPX-3: D=11, I=182 (Sort3=36, Sort2=19), EXACT_CADICAL_TSEITIN_2^32_UNSAT
__device__ __forceinline__ void mxfp4_outlier_scale_32_k4_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[26], w[27], w[28]); dpx_sort2_desc_s32(w[24], w[25]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[18], w[19], w[20]);
    // Layer 1
    dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]); dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]); dpx_sort2_desc_s32(w[28], w[31]); dpx_sort3_desc_s32(w[25], w[27], w[30]); dpx_sort3_desc_s32(w[24], w[26], w[29]); dpx_sort2_desc_s32(w[20], w[23]); dpx_sort3_desc_s32(w[17], w[19], w[22]); dpx_sort3_desc_s32(w[16], w[18], w[21]);
    // Layer 2
    dpx_sort3_desc_s32(w[11], w[12], w[13]); dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[27], w[28], w[29]); dpx_sort2_desc_s32(w[19], w[20]);
    // Layer 3
    dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort2_desc_s32(w[25], w[26]); dpx_sort3_desc_s32(w[17], w[18], w[19]);
    // Layer 4
    dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]); dpx_sort2_desc_s32(w[16], w[27]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[25]); dpx_sort2_desc_s32(w[19], w[24]);
    // Layer 5
    dpx_sort3_desc_s32(w[5], w[9], w[12]); dpx_sort3_desc_s32(w[6], w[8], w[11]); dpx_sort2_desc_s32(w[4], w[10]); dpx_sort3_desc_s32(w[21], w[25], w[28]); dpx_sort3_desc_s32(w[22], w[24], w[27]); dpx_sort2_desc_s32(w[20], w[26]);
    // Layer 6
    dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[20], w[21], w[22]);
    // Layer 7
    dpx_sort3_desc_s32(w[0], w[16], w[19]); dpx_sort2_desc_s32(w[1], w[2]); dpx_sort3_desc_s32(w[3], w[17], w[18]);
    // Layer 8
    dpx_sort3_desc_s32(w[0], w[2], w[17]); dpx_sort3_desc_s32(w[1], w[3], w[20]); dpx_sort3_desc_s32(w[16], w[18], w[19]);
    // Layer 9
    dpx_sort3_desc_s32(w[3], w[4], w[16]); dpx_sort3_desc_s32(w[17], w[18], w[20]);
    // Layer 10
    dpx_sort3_desc_s32(w[2], w[4], w[17]);
}

// BipolarTrim_16_k1 DPX-3: D=5, I=64 (Sort3=15, Sort2=2), EXACT_CADICAL_TSEITIN_2^16_UNSAT + EXHAUSTIVE_SWAR_2^16
__device__ __forceinline__ void bipolar_trim_16_k1_dpx3(int32_t w[16]) {
    // Layer 0
    dpx_sort3_desc_s32(w[0], w[7], w[15]); dpx_sort3_desc_s32(w[1], w[3], w[5]); dpx_sort3_desc_s32(w[2], w[4], w[6]); dpx_sort3_desc_s32(w[8], w[12], w[13]); dpx_sort3_desc_s32(w[9], w[10], w[11]);
    // Layer 1
    dpx_sort2_desc_s32(w[12], w[14]); dpx_sort3_desc_s32(w[0], w[3], w[13]); dpx_sort3_desc_s32(w[1], w[4], w[10]); dpx_sort3_desc_s32(w[2], w[6], w[7]); dpx_sort3_desc_s32(w[5], w[11], w[15]);
    // Layer 2
    dpx_sort3_desc_s32(w[0], w[1], w[2]); dpx_sort3_desc_s32(w[7], w[13], w[15]); dpx_sort3_desc_s32(w[8], w[9], w[12]); dpx_sort3_desc_s32(w[10], w[11], w[14]);
    // Layer 3
    dpx_sort2_desc_s32(w[0], w[8]);
    // Layer 4
    dpx_sort3_desc_s32(w[1], w[8], w[9]); dpx_sort3_desc_s32(w[13], w[14], w[15]);
}

// BipolarTrim_16_k2 DPX-3: D=6, I=84 (Sort3=16, Sort2=10), EXACT_CADICAL_TSEITIN_2^16_UNSAT + EXHAUSTIVE_SWAR_2^16
__device__ __forceinline__ void bipolar_trim_16_k2_dpx3(int32_t w[16]) {
    // Layer 0
    dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort2_desc_s32(w[0], w[1]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]);
    // Layer 1
    dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]); dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]);
    // Layer 2
    dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[11], w[12], w[13]);
    // Layer 3
    dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[9], w[10], w[11]);
    // Layer 4
    dpx_sort2_desc_s32(w[0], w[10]); dpx_sort2_desc_s32(w[1], w[9]); dpx_sort2_desc_s32(w[2], w[8]); dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]);
    // Layer 5
    dpx_sort3_desc_s32(w[0], w[1], w[2]); dpx_sort3_desc_s32(w[13], w[14], w[15]);
}

// BipolarTrim_32_k2 DPX-3: D=9, I=182 (Sort3=33, Sort2=25), EXACT_CADICAL_TSEITIN_2^32_UNSAT
__device__ __forceinline__ void bipolar_trim_32_k2_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort2_desc_s32(w[0], w[1]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[18], w[19], w[20]); dpx_sort2_desc_s32(w[16], w[17]); dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[26], w[27], w[28]); dpx_sort2_desc_s32(w[24], w[25]);
    // Layer 1
    dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]); dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]); dpx_sort2_desc_s32(w[20], w[23]); dpx_sort3_desc_s32(w[17], w[19], w[22]); dpx_sort3_desc_s32(w[16], w[18], w[21]); dpx_sort2_desc_s32(w[28], w[31]); dpx_sort3_desc_s32(w[25], w[27], w[30]); dpx_sort3_desc_s32(w[24], w[26], w[29]);
    // Layer 2
    dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[11], w[12], w[13]); dpx_sort3_desc_s32(w[19], w[20], w[21]); dpx_sort3_desc_s32(w[27], w[28], w[29]);
    // Layer 3
    dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[17], w[18], w[19]); dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[25], w[26], w[27]);
    // Layer 4
    dpx_sort2_desc_s32(w[0], w[10]); dpx_sort2_desc_s32(w[1], w[9]); dpx_sort2_desc_s32(w[2], w[8]); dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]); dpx_sort2_desc_s32(w[16], w[26]); dpx_sort2_desc_s32(w[17], w[25]); dpx_sort2_desc_s32(w[18], w[24]); dpx_sort2_desc_s32(w[21], w[31]); dpx_sort2_desc_s32(w[22], w[30]); dpx_sort2_desc_s32(w[23], w[29]);
    // Layer 5
    dpx_sort2_desc_s32(w[13], w[15]); dpx_sort2_desc_s32(w[16], w[17]); dpx_sort2_desc_s32(w[29], w[31]);
    // Layer 6
    dpx_sort3_desc_s32(w[0], w[17], w[18]); dpx_sort2_desc_s32(w[1], w[16]); dpx_sort2_desc_s32(w[14], w[29]);
    // Layer 7
    dpx_sort3_desc_s32(w[1], w[2], w[17]); dpx_sort3_desc_s32(w[13], w[29], w[31]);
    // Layer 8
    dpx_sort3_desc_s32(w[0], w[2], w[16]); dpx_sort3_desc_s32(w[15], w[29], w[30]);
}

// IQR_16 DPX-3: D=7, I=92 (Sort3=16, Sort2=14), EXACT_CADICAL_TSEITIN_2^16_UNSAT + EXHAUSTIVE_SWAR_2^16
__device__ __forceinline__ void iqr_16_dpx3(int32_t w[16]) {
    // Layer 0
    dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort2_desc_s32(w[0], w[1]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]);
    // Layer 1
    dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]); dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]);
    // Layer 2
    dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[11], w[12], w[13]);
    // Layer 3
    dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[9], w[10], w[11]);
    // Layer 4
    dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]); dpx_sort2_desc_s32(w[4], w[15]); dpx_sort2_desc_s32(w[5], w[14]); dpx_sort2_desc_s32(w[6], w[13]); dpx_sort2_desc_s32(w[7], w[12]);
    // Layer 5
    dpx_sort3_desc_s32(w[0], w[1], w[2]); dpx_sort3_desc_s32(w[13], w[14], w[15]);
    // Layer 6
    dpx_sort2_desc_s32(w[2], w[3]); dpx_sort2_desc_s32(w[12], w[13]);
}

// IQR_32 DPX-3: D=10, I=284 (Sort3=50, Sort2=42), EXACT_CADICAL_TSEITIN_2^32_UNSAT
__device__ __forceinline__ void iqr_32_dpx3(int32_t w[32]) {
    // Layer 0
    dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort2_desc_s32(w[8], w[9]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[2], w[3], w[4]); dpx_sort2_desc_s32(w[0], w[1]); dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[26], w[27], w[28]); dpx_sort2_desc_s32(w[24], w[25]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[18], w[19], w[20]); dpx_sort2_desc_s32(w[16], w[17]);
    // Layer 1
    dpx_sort2_desc_s32(w[12], w[15]); dpx_sort3_desc_s32(w[9], w[11], w[14]); dpx_sort3_desc_s32(w[8], w[10], w[13]); dpx_sort2_desc_s32(w[4], w[7]); dpx_sort3_desc_s32(w[1], w[3], w[6]); dpx_sort3_desc_s32(w[0], w[2], w[5]); dpx_sort2_desc_s32(w[28], w[31]); dpx_sort3_desc_s32(w[25], w[27], w[30]); dpx_sort3_desc_s32(w[24], w[26], w[29]); dpx_sort2_desc_s32(w[20], w[23]); dpx_sort3_desc_s32(w[17], w[19], w[22]); dpx_sort3_desc_s32(w[16], w[18], w[21]);
    // Layer 2
    dpx_sort3_desc_s32(w[11], w[12], w[13]); dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort3_desc_s32(w[27], w[28], w[29]); dpx_sort3_desc_s32(w[19], w[20], w[21]);
    // Layer 3
    dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[9], w[10], w[11]); dpx_sort3_desc_s32(w[5], w[6], w[7]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[25], w[26], w[27]); dpx_sort3_desc_s32(w[21], w[22], w[23]); dpx_sort3_desc_s32(w[17], w[18], w[19]);
    // Layer 4
    dpx_sort2_desc_s32(w[5], w[15]); dpx_sort2_desc_s32(w[6], w[14]); dpx_sort2_desc_s32(w[7], w[13]); dpx_sort2_desc_s32(w[0], w[11]); dpx_sort2_desc_s32(w[1], w[10]); dpx_sort2_desc_s32(w[2], w[9]); dpx_sort2_desc_s32(w[3], w[8]); dpx_sort2_desc_s32(w[21], w[31]); dpx_sort2_desc_s32(w[22], w[30]); dpx_sort2_desc_s32(w[23], w[29]); dpx_sort2_desc_s32(w[16], w[27]); dpx_sort2_desc_s32(w[17], w[26]); dpx_sort2_desc_s32(w[18], w[25]); dpx_sort2_desc_s32(w[19], w[24]);
    // Layer 5
    dpx_sort3_desc_s32(w[13], w[14], w[15]); dpx_sort3_desc_s32(w[5], w[9], w[12]); dpx_sort3_desc_s32(w[6], w[8], w[11]); dpx_sort3_desc_s32(w[4], w[7], w[10]); dpx_sort2_desc_s32(w[0], w[3]); dpx_sort3_desc_s32(w[29], w[30], w[31]); dpx_sort3_desc_s32(w[21], w[25], w[28]); dpx_sort3_desc_s32(w[22], w[24], w[27]); dpx_sort3_desc_s32(w[20], w[23], w[26]); dpx_sort2_desc_s32(w[16], w[19]);
    // Layer 6
    dpx_sort3_desc_s32(w[10], w[11], w[12]); dpx_sort3_desc_s32(w[7], w[8], w[9]); dpx_sort3_desc_s32(w[4], w[5], w[6]); dpx_sort3_desc_s32(w[1], w[2], w[3]); dpx_sort3_desc_s32(w[26], w[27], w[28]); dpx_sort3_desc_s32(w[23], w[24], w[25]); dpx_sort3_desc_s32(w[20], w[21], w[22]); dpx_sort3_desc_s32(w[17], w[18], w[19]);
    // Layer 7
    dpx_sort2_desc_s32(w[0], w[23]); dpx_sort2_desc_s32(w[1], w[22]); dpx_sort2_desc_s32(w[2], w[21]); dpx_sort2_desc_s32(w[3], w[20]); dpx_sort2_desc_s32(w[4], w[19]); dpx_sort2_desc_s32(w[5], w[18]); dpx_sort2_desc_s32(w[6], w[17]); dpx_sort2_desc_s32(w[7], w[16]); dpx_sort2_desc_s32(w[8], w[31]); dpx_sort2_desc_s32(w[9], w[30]); dpx_sort2_desc_s32(w[10], w[29]); dpx_sort2_desc_s32(w[11], w[28]); dpx_sort2_desc_s32(w[12], w[27]); dpx_sort2_desc_s32(w[13], w[26]); dpx_sort2_desc_s32(w[14], w[25]); dpx_sort2_desc_s32(w[15], w[24]);
    // Layer 8
    dpx_sort3_desc_s32(w[0], w[1], w[2]); dpx_sort3_desc_s32(w[3], w[4], w[5]); dpx_sort2_desc_s32(w[6], w[7]); dpx_sort3_desc_s32(w[24], w[25], w[26]); dpx_sort3_desc_s32(w[27], w[28], w[29]); dpx_sort2_desc_s32(w[30], w[31]);
    // Layer 9
    dpx_sort3_desc_s32(w[2], w[5], w[7]); dpx_sort3_desc_s32(w[24], w[27], w[30]);
}

} // namespace llm_gpu
} // namespace sortforge
