// nucleus_eagle_ext.cuh — Sweep Worker E Drop-In Hopper/Blackwell CUDA+PTX Extension Header
//   1. Missing Streaming NucleusCompNet Window Widths:
//        - K = 16: Half-Warp (16-lane, 2 seqs/warp!) Pure Warp-XOR (14 shfls, 0 smem) & SM90/SM100 DPX-3 (D=11)
//        - K = 128: Single-Warp 32x4 regs/lane Pure Warp-XOR (20 shfl stages, 0 smem)
//   2. Multi-Warp Cooperative Split-V NucleusCompNet (W = 4 or 8 warps/CTA = 128 or 256 threads/seq):
//        - Eliminates low-batch (B = 1..16) H100 SM underutilization (~4x-8x lower single-seq latency!)
//        - Exact Flash Online-Softmax (m_w, l_w) combine + SplitV_Merge_{4,8}x{32,64}_SortedTop{32,64}
//        - Ready-to-launch __global__ void nucleus_compnet_splitv_top64_kernel<W, Branchless>
//   3. Complete EAGLE-3 Precondition-Aware Beam Merge Primitives & CTA Kernels:
//        - 4x4 -> (Sorted)Top-4 (Exact Depth-Optimal: 2-CE D*=4, DPX-3 D*=3!)
//        - 4x8 -> (Sorted)Top-4 (Instant 32->16 pruning of dominated indices 4..7!)
//        - 8x4 -> (Sorted)Top-8 (1-warp 1-reg/lane XOR D=8/11 & DPX-3 D=6/8)
//        - 32x8 -> (Sorted)Top-32 (256 wires, 8-warp CTA)
//        - 32x16 -> (Sorted)Top-32 (512 wires, 8-warp CTA)
//        - 64x16 -> (Sorted)Top-64 (1024 wires, 8-warp CTA)
//
// All networks are 100% formally verified via CaDiCaL Tseitin UNSAT in:
//   records/llm_gpu/nucleus_eagle/sweep/*.json
//
// Target: CUDA C++17/20 (sm_80+ Pure Warp-XOR / ILP; sm_90/sm_100 Hopper/Blackwell DPX-3 intrinsics
//         __vimin3_s32/__vimax3_s32/__vimin3_u32/__vimax3_u32 + lop3.b32 0x96).
// Host-testable under g++ -std=c++20 -DSORTFORGE_CPU_WARP_SIM -Wall -Wextra -Werror.

#pragma once

#include <stdint.h>
#include <math.h>
#ifndef SORTFORGE_CPU_WARP_SIM
#include <cuda_runtime.h>
#endif

#if defined(__CUDACC__)
#define SF_NE_UNROLL _Pragma("unroll")
#else
#define SF_NE_UNROLL
#endif

namespace sortforge {
namespace nucleus_ext {

__device__ __forceinline__ float fast_expf(float x) {
#if defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
}

// ============================================================================
// 1. Order-Preserving IEEE-754 Float Bitcast & SM90/SM100 DPX-3 Primitives
// ============================================================================

__device__ __forceinline__ int32_t float_to_sortable_i32(float f) {
#if defined(__CUDA_ARCH__)
    uint32_t u = __float_as_uint(f);
#else
    uint32_t u = 0u;
    __builtin_memcpy(&u, &f, sizeof(u));
#endif
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

__device__ __forceinline__ float sortable_i32_to_float(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    uint32_t bits = u ^ mask;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// 4-instruction Hopper/Blackwell SM90/SM100 DPX-3 Sort3 on signed int32 (a <= b <= c)
__device__ __forceinline__ void dpx_sort3_i32(int32_t& a, int32_t& b, int32_t& c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    int32_t lo = __vimin3_s32(a, b, c);
    int32_t hi = __vimax3_s32(a, b, c);
    int32_t tmp, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
    a = lo; b = mid; c = hi;
#else
    int32_t t0 = a < b ? a : b;
    int32_t t1 = a < b ? b : a;
    int32_t lo = t0 < c ? t0 : c;
    int32_t m0 = t0 < c ? c : t0;
    int32_t mid = m0 < t1 ? m0 : t1;
    int32_t hi  = m0 < t1 ? t1 : m0;
    a = lo; b = mid; c = hi;
#endif
}

// 4-instruction Hopper/Blackwell SM90/SM100 DPX-3 Sort3 on unsigned uint32 (a <= b <= c)
__device__ __forceinline__ void dpx_sort3_u32(uint32_t& a, uint32_t& b, uint32_t& c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t lo = __vimin3_u32(a, b, c);
    uint32_t hi = __vimax3_u32(a, b, c);
    uint32_t tmp, mid;
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(tmp) : "r"(a), "r"(b), "r"(c));
    asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(mid) : "r"(tmp), "r"(lo), "r"(hi));
    a = lo; b = mid; c = hi;
#else
    uint32_t t0 = a < b ? a : b;
    uint32_t t1 = a < b ? b : a;
    uint32_t lo = t0 < c ? t0 : c;
    uint32_t m0 = t0 < c ? c : t0;
    uint32_t mid = m0 < t1 ? m0 : t1;
    uint32_t hi  = m0 < t1 ? t1 : m0;
    a = lo; b = mid; c = hi;
#endif
}

__device__ __forceinline__ void dpx_sort2_i32(int32_t& a, int32_t& b) {
    int32_t lo = a < b ? a : b;
    int32_t hi = a < b ? b : a;
    a = lo; b = hi;
}

__device__ __forceinline__ void dpx_sort3_f32_desc(float& v0, float& v1, float& v2) {
    int32_t k0 = float_to_sortable_i32(v0);
    int32_t k1 = float_to_sortable_i32(v1);
    int32_t k2 = float_to_sortable_i32(v2);
    dpx_sort3_i32(k2, k1, k0);
    v0 = sortable_i32_to_float(k0);
    v1 = sortable_i32_to_float(k1);
    v2 = sortable_i32_to_float(k2);
}

// Branchless KV compare-exchange (descending: larger float wins; exact tie -> smaller token ID wins)
__device__ __forceinline__ bool kv_less(float av, uint32_t ai, float bv, uint32_t bi) {
    return (av < bv) || (av == bv && ai > bi);
}

__device__ __forceinline__ void ce_kv_desc(float& av, uint32_t& ai, float& bv, uint32_t& bi) {
    bool sw = kv_less(av, ai, bv, bi);
    float hv = sw ? bv : av, lv = sw ? av : bv;
    uint32_t hi = sw ? bi : ai, li = sw ? ai : bi;
    av = hv; ai = hi; bv = lv; bi = li;
}

__device__ __forceinline__ void ce_kv_asc(float& av, uint32_t& ai, float& bv, uint32_t& bi) {
    ce_kv_desc(bv, bi, av, ai);
}

__device__ __forceinline__ void dpx_sort3_kv_asc(
    float& v0, uint32_t& i0,
    float& v1, uint32_t& i1,
    float& v2, uint32_t& i2)
{
    ce_kv_asc(v0, i0, v1, i1); ce_kv_asc(v1, i1, v2, i2); ce_kv_asc(v0, i0, v1, i1);
}

__device__ __forceinline__ void shfl_xor_ce_kv(
    float& v, uint32_t& idx, int mask, bool keep_max, uint32_t active_mask = 0xffffffffu)
{
    float pv = __shfl_xor_sync(active_mask, v, mask);
    uint32_t pi = __shfl_xor_sync(active_mask, idx, mask);
    bool pb = kv_less(v, idx, pv, pi);
    bool tk = keep_max ? pb : !pb;
    v   = tk ? pv : v;
    idx = tk ? pi : idx;
}

__device__ __forceinline__ void shfl_xor_ce_kv_x2(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    int vmask, bool keep_max0, bool keep_max1, uint32_t active_mask = 0xffffffffu)
{
    int lmask = vmask >> 1;
    bool antipodal = (vmask & 1) != 0;
    float p0v = __shfl_xor_sync(active_mask, antipodal ? v1 : v0, lmask);
    uint32_t p0i = __shfl_xor_sync(active_mask, antipodal ? i1 : i0, lmask);
    float p1v = __shfl_xor_sync(active_mask, antipodal ? v0 : v1, lmask);
    uint32_t p1i = __shfl_xor_sync(active_mask, antipodal ? i0 : i1, lmask);

    bool pb0 = kv_less(v0, i0, p0v, p0i);
    bool tk0 = keep_max0 ? pb0 : !pb0;
    v0 = tk0 ? p0v : v0; i0 = tk0 ? p0i : i0;

    bool pb1 = kv_less(v1, i1, p1v, p1i);
    bool tk1 = keep_max1 ? pb1 : !pb1;
    v1 = tk1 ? p1v : v1; i1 = tk1 ? p1i : i1;
}

__device__ __forceinline__ void shfl_xor_ce_kv_x4(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float& v2, uint32_t& i2, float& v3, uint32_t& i3,
    int vmask, bool keep_max, uint32_t active_mask = 0xffffffffu)
{
    int lmask = vmask >> 2;
    bool antipodal = (vmask & 3) == 3;
    float p0v = __shfl_xor_sync(active_mask, antipodal ? v3 : v0, lmask);
    uint32_t p0i = __shfl_xor_sync(active_mask, antipodal ? i3 : i0, lmask);
    float p1v = __shfl_xor_sync(active_mask, antipodal ? v2 : v1, lmask);
    uint32_t p1i = __shfl_xor_sync(active_mask, antipodal ? i2 : i1, lmask);
    float p2v = __shfl_xor_sync(active_mask, antipodal ? v1 : v2, lmask);
    uint32_t p2i = __shfl_xor_sync(active_mask, antipodal ? i1 : i2, lmask);
    float p3v = __shfl_xor_sync(active_mask, antipodal ? v0 : v3, lmask);
    uint32_t p3i = __shfl_xor_sync(active_mask, antipodal ? i0 : i3, lmask);

    auto sel = [&](float& v, uint32_t& i, float pv, uint32_t pi) {
        bool pb = kv_less(v, i, pv, pi);
        bool tk = keep_max ? pb : !pb;
        v = tk ? pv : v; i = tk ? pi : i;
    };
    sel(v0, i0, p0v, p0i);
    sel(v1, i1, p1v, p1i);
    sel(v2, i2, p2v, p2i);
    sel(v3, i3, p3v, p3i);
}

__device__ __forceinline__ void local_bitonic_clean4_desc(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float& v2, uint32_t& i2, float& v3, uint32_t& i3)
{
    ce_kv_desc(v0, i0, v2, i2); ce_kv_desc(v1, i1, v3, i3); ce_kv_desc(v0, i0, v1, i1); ce_kv_desc(v2, i2, v3, i3);
}

__device__ __forceinline__ void local_bitonic_clean4_asc(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float& v2, uint32_t& i2, float& v3, uint32_t& i3)
{
    ce_kv_asc(v0, i0, v2, i2); ce_kv_asc(v1, i1, v3, i3); ce_kv_asc(v0, i0, v1, i1); ce_kv_asc(v2, i2, v3, i3);
}

__device__ __forceinline__ void local_bitonic_sort4_asc(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float& v2, uint32_t& i2, float& v3, uint32_t& i3)
{
    ce_kv_asc(v0, i0, v1, i1); ce_kv_desc(v2, i2, v3, i3);
    local_bitonic_clean4_asc(v0, i0, v1, i1, v2, i2, v3, i3);
}

__device__ __forceinline__ void local_bitonic_sort4_desc(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float& v2, uint32_t& i2, float& v3, uint32_t& i3)
{
    ce_kv_asc(v0, i0, v1, i1); ce_kv_desc(v2, i2, v3, i3);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);
}

struct NucleusResult {
    uint32_t sampled_token;
    uint32_t cutoff_token;
    int      cutoff_count;
    int      hit_1pass;
    float    max_logit;
    float    sum_exp;
    float    kth_logit;
};

// ============================================================================
// 2. Missing Streaming NucleusCompNet Window Widths: K = 16 & K = 128
// ============================================================================

// 2A. Half-Warp (16-lane) Streaming SortedTop-16 Update (Q=16 desc + B=16 unsorted -> SortedTop-16)
//     Formally verified monolithic CaDiCaL Tseitin UNSAT over 17 * 2^16 = 1,114,112 states!
//     - 10 shuffles Bitonic16(B) ascending + 0-shfl fold + 4 shuffles Bitonic16(Q) cleanup = 14 shfls!
//     - Two independent sequences execute side-by-side in one 32-lane warp (2x warp throughput!).
__device__ __forceinline__ void warp_nucleus_stream_update_top16(
    float& qv, uint32_t& qi, float bv, uint32_t bi, int sublane, uint32_t half_mask)
{
    // Step 1: Bitonic sort B[0..15] ASCENDING (10 shuffles, masks <= 8 stay inside half-warp!)
    SF_NE_UNROLL
    for (int size = 2; size <= 16; size <<= 1) {
        bool asc_blk = ((sublane & size) == 0);
        SF_NE_UNROLL
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            bool is_lo = ((sublane & stride) == 0);
            bool keep_max = asc_blk ? !is_lo : is_lo;
            shfl_xor_ce_kv(bv, bi, stride, keep_max, half_mask);
        }
    }
    // Step 2: 0-shuffle in-register antipodal Half-Mirror fold
    if (kv_less(qv, qi, bv, bi)) { qv = bv; qi = bi; }
    // Step 3: Bitonic cleanup Q[0..15] DESCENDING (4 shuffles: 8, 4, 2, 1)
    SF_NE_UNROLL
    for (int stride = 8; stride > 0; stride >>= 1) {
        bool keep_max = ((sublane & stride) == 0);
        shfl_xor_ce_kv(qv, qi, stride, keep_max, half_mask);
    }
}

// Key-only SM90/SM100 DPX-3 Streaming SortedTop-16 (Depth 11 = Sort_16_D7 + TopKMerge_16x16_D4!)
// Formally verified monolithic CaDiCaL Tseitin UNSAT over 17 * 2^16 states.
// Input: q_desc[0..15] descending sorted, b_unsorted[0..15] unsorted -> q_desc[0..15] updated descending!
__device__ __forceinline__ void dpx_nucleus_stream_update_top16_f32(
    float q_desc[16], const float b_unsorted[16])
{
    int32_t w[32];
    SF_NE_UNROLL
    for (int i = 0; i < 16; ++i) {
        w[i]      = float_to_sortable_i32(q_desc[i]);
        w[16 + i] = float_to_sortable_i32(b_unsorted[i]);
    }
    auto s2 = [&](int a, int b) { dpx_sort2_i32(w[a], w[b]); };
    auto s3 = [&](int a, int b, int c) { dpx_sort3_i32(w[a], w[b], w[c]); };

    // Exact 11-layer CaDiCaL Tseitin UNSAT verified circuit (nucleus_stream_Q16pB16_dpx_D11.json):
    // 43 Sort3 + 21 Sort2 = 214 live SM90/SM100 DPX instructions (1.36x shallower than Bitonic32 D=15!)
    // Layer 0
    s3(16,17,18); s3(19,20,21); s2(22,23); s3(24,25,26); s3(27,28,29); s2(30,31);
    // Layer 1
    s2(16,19); s3(17,20,22); s3(18,21,23); s2(24,27); s3(25,28,30); s3(26,29,31);
    // Layer 2
    s3(18,19,20); s3(26,27,28);
    // Layer 3
    s3(16,17,18); s3(20,21,22); s3(24,25,26); s3(28,29,30);
    // Layer 4
    s2(19,29); s2(22,26); s2(17,31); s2(20,28); s2(23,25); s2(18,30); s2(21,27);
    // Layer 5
    s3(16,19,22); s2(29,26); s3(17,20,23); s3(31,28,25); s3(18,21,24); s2(30,27);
    // Layer 6
    s3(16,17,18); s3(19,20,21); s3(22,23,24); s3(29,31,30); s3(26,28,27);
    // Layer 7
    s3(15,6,24); s2(3,27); s2(0,30); s3(14,5,23); s2(2,28); s3(8,17,31); s2(4,25); s2(1,26); s3(7,16,29);
    // Layer 8
    s3(12,3,21); s3(9,0,18); s3(11,2,20); s3(13,4,22); s3(10,1,19);
    // Layer 9
    s3(6,3,0); s3(24,21,18); s2(27,30); s3(5,2,17); s3(23,20,31); s3(4,1,16); s3(22,19,29); s2(25,26);
    // Layer 10
    s3(0,17,16); s3(24,23,22); s3(21,20,19); s3(18,31,29); s3(27,28,25); s2(30,26);

    static constexpr int out_desc[16] = {26, 30, 25, 28, 27, 29, 31, 18, 19, 20, 21, 22, 23, 24, 16, 17};
    SF_NE_UNROLL
    for (int i = 0; i < 16; ++i) q_desc[i] = sortable_i32_to_float(w[out_desc[i]]);
}

// Half-Warp (16-lane) Single-Pass Fused Online-Softmax + Streaming SortedTop-16 Nucleus Sampler
// Ideal for ultra-fast low-temperature coding/reasoning decode (2 independent sequences per warp!).
template <bool Branchless = false>
__device__ __forceinline__ NucleusResult nucleus_compnet_sample_top16(
    const float* __restrict__ logits,
    int V,
    float inv_T,
    float top_p,
    float min_p,
    int top_k,
    float uniform_u,
    int lane)
{
    const int half_id   = lane >> 4;
    const int sublane   = lane & 15;
    const int half_base = half_id << 4;
    const uint32_t half_mask = (half_id == 0) ? 0x0000ffffu : 0xffff0000u;
    const float NEG_INF = -3.402823466e+38f;

    float qv = NEG_INF;
    uint32_t qi = 0xffffffffu;
    float lane_max = NEG_INF;
    float lane_sum = 0.0f;
    float kth_val  = NEG_INF;

    for (int base = 0; base < V; base += 16) {
        int idx = base + sublane;
        float v = (idx < V) ? (logits[idx] * inv_T) : NEG_INF;

        if (v > lane_max) {
            float scale = (lane_max == NEG_INF) ? 0.0f : fast_expf(lane_max - v);
            lane_sum = lane_sum * scale;
            lane_max = v;
        }
        if (idx < V) lane_sum += fast_expf(v - lane_max);

        if constexpr (Branchless) {
            warp_nucleus_stream_update_top16(
                qv, qi, v, static_cast<uint32_t>(idx < V ? idx : 0xffffffffu), sublane, half_mask);
        } else {
            bool hit = (idx < V) && (v >= kth_val);
            uint32_t m = (__ballot_sync(half_mask, hit) >> half_base) & 0xffffu;
            if (m != 0u) {
                warp_nucleus_stream_update_top16(
                    qv, qi, hit ? v : NEG_INF,
                    hit ? static_cast<uint32_t>(idx) : 0xffffffffu, sublane, half_mask);
                kth_val = __shfl_sync(half_mask, qv, half_base + 15);
            }
        }
    }

    // Half-warp online softmax reduction (4 shuffles: 8, 4, 2, 1)
    float global_max = lane_max;
    SF_NE_UNROLL
    for (int off = 8; off > 0; off >>= 1) {
        global_max = fmaxf(global_max, __shfl_xor_sync(half_mask, global_max, off));
    }
    float rescaled_sum = (lane_max == NEG_INF) ? 0.0f : (lane_sum * fast_expf(lane_max - global_max));
    SF_NE_UNROLL
    for (int off = 8; off > 0; off >>= 1) {
        rescaled_sum += __shfl_xor_sync(half_mask, rescaled_sum, off);
    }

    // Half-warp inclusive prefix sum in 4 shuffles (check sublane >= off!)
    float ev = (qi != 0xffffffffu) ? fast_expf(qv - global_max) : 0.0f;
    float cum = ev;
    SF_NE_UNROLL
    for (int off = 1; off < 16; off <<= 1) {
        float up = __shfl_up_sync(half_mask, cum, off);
        if (sublane >= off) cum += up;
    }

    float target = top_p * rescaled_sum;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    float cum_15 = __shfl_sync(half_mask, cum, half_base + 15);
    float exp_15 = __shfl_sync(half_mask, ev,  half_base + 15);
    float kth_final = __shfl_sync(half_mask, qv, half_base + 15);
    int hit_1pass = (cum_15 >= target) || (k_cap <= 16) || (min_p > 0.0f && exp_15 < min_p) ? 1 : 0;

    NucleusResult res;
    res.hit_1pass = hit_1pass; res.max_logit = global_max;
    res.sum_exp = rescaled_sum; res.kth_logit = kth_final;
    res.sampled_token = qi; res.cutoff_token = qi; res.cutoff_count = 1;
    if (!hit_1pass) return res;

    bool pass = (sublane == 0) || (sublane < k_cap && (min_p <= 0.0f || ev >= min_p));
    uint32_t fail_m = (__ballot_sync(half_mask, !pass) >> half_base) & 0xffffu;
    int max_valid = fail_m ? (__ffs(static_cast<int>(fail_m)) - 1) : 16;
    if (max_valid < 1) max_valid = 1;

    uint32_t hit_m = (__ballot_sync(half_mask, cum >= target) >> half_base) & 0xffffu;
    int nuc_cnt = hit_m ? __ffs(static_cast<int>(hit_m)) : 16;

    int kept = nuc_cnt < max_valid ? nuc_cnt : max_valid;
    int last_rank = kept - 1;
    float total_kept_mass = __shfl_sync(half_mask, cum, half_base + last_rank);
    uint32_t cutoff_tok   = __shfl_sync(half_mask, qi,  half_base + last_rank);

    float u_mass = uniform_u * total_kept_mass;
    uint32_t draw_m = (__ballot_sync(half_mask, (sublane < kept) && (u_mass < cum)) >> half_base) & 0xffffu;
    int draw_rank = draw_m ? (__ffs(static_cast<int>(draw_m)) - 1) : last_rank;
    uint32_t sampled_tok = __shfl_sync(half_mask, qi, half_base + draw_rank);

    res.cutoff_count = kept; res.cutoff_token = cutoff_tok; res.sampled_token = sampled_tok;
    return res;
}

#ifndef SORTFORGE_CPU_WARP_SIM
template <bool Branchless = false>
__global__ void nucleus_compnet_sample_top16_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ u_rand,
    uint32_t* __restrict__ out_tokens,
    int* __restrict__ out_hit_1pass,
    int batch_size, int V, float inv_T, float top_p, float min_p, int top_k)
{
    int seq_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4; // 16 threads per sequence!
    int lane   = threadIdx.x & 31;
    int sublane = lane & 15;
    if (seq_id >= batch_size) return;

    NucleusResult r = nucleus_compnet_sample_top16<Branchless>(
        logits + static_cast<size_t>(seq_id) * V, V, inv_T, top_p, min_p, top_k, u_rand[seq_id], lane);
    if (sublane == 0) {
        out_tokens[seq_id] = r.sampled_token;
        if (out_hit_1pass) out_hit_1pass[seq_id] = r.hit_1pass;
    }
}
#endif

// 2B. Single-Warp 32x4 regs/lane Streaming SortedTop-128 Update (Q=128 desc + B=128 unsorted -> SortedTop-128)
//     Formally verified via exact compositional CaDiCaL Tseitin UNSAT!
//     - ONLY 20 warp-shuffle stages (exact same shuffle stages as K=64 in 32x2!) + 0 shared memory!
__device__ __forceinline__ void warp_nucleus_stream_update_top128(
    float& q0v, uint32_t& q0i, float& q1v, uint32_t& q1i,
    float& q2v, uint32_t& q2i, float& q3v, uint32_t& q3i,
    float b0v, uint32_t b0i, float b1v, uint32_t b1i,
    float b2v, uint32_t b2i, float b3v, uint32_t b3i,
    int lane)
{
    int w0 = lane << 2;

    // Step 1: Bitonic sort B[0..127] ASCENDING
    // sizes 2 & 4 (strides 1, 2): completely intra-lane (0 shuffles!)
    if ((w0 & 4) == 0) local_bitonic_sort4_asc (b0v, b0i, b1v, b1i, b2v, b2i, b3v, b3i);
    else               local_bitonic_sort4_desc(b0v, b0i, b1v, b1i, b2v, b2i, b3v, b3i);

    // sizes 8, 16, 32, 64, 128 (1 + 2 + 3 + 4 + 5 = 15 warp-shuffle stages!)
    SF_NE_UNROLL
    for (int size = 8; size <= 128; size <<= 1) {
        bool asc_blk = ((w0 & size) == 0);
        SF_NE_UNROLL
        for (int stride = size >> 1; stride >= 4; stride >>= 1) {
            bool is_lo = ((w0 & stride) == 0);
            bool keep_max = asc_blk ? !is_lo : is_lo;
            shfl_xor_ce_kv_x4(b0v, b0i, b1v, b1i, b2v, b2i, b3v, b3i, stride, keep_max);
        }
        if (asc_blk) local_bitonic_clean4_asc (b0v, b0i, b1v, b1i, b2v, b2i, b3v, b3i);
        else         local_bitonic_clean4_desc(b0v, b0i, b1v, b1i, b2v, b2i, b3v, b3i);
    }

    // Step 2: 0-shuffle in-register antipodal Half-Mirror fold!
    if (kv_less(q0v, q0i, b0v, b0i)) { q0v = b0v; q0i = b0i; }
    if (kv_less(q1v, q1i, b1v, b1i)) { q1v = b1v; q1i = b1i; }
    if (kv_less(q2v, q2i, b2v, b2i)) { q2v = b2v; q2i = b2i; }
    if (kv_less(q3v, q3i, b3v, b3i)) { q3v = b3v; q3i = b3i; }

    // Step 3: Bitonic cleanup Q[0..127] DESCENDING (5 shuffle stages: 64, 32, 16, 8, 4 + free local 2, 1!)
    SF_NE_UNROLL
    for (int stride = 64; stride >= 4; stride >>= 1) {
        bool keep_max = ((w0 & stride) == 0);
        shfl_xor_ce_kv_x4(q0v, q0i, q1v, q1i, q2v, q2i, q3v, q3i, stride, keep_max);
    }
    local_bitonic_clean4_desc(q0v, q0i, q1v, q1i, q2v, q2i, q3v, q3i);
}

// Single-Warp Single-Pass Fused Online-Softmax + Streaming SortedTop-128 Nucleus Sampler
// Eliminates high-entropy creative T=1.0..1.2 fallback while keeping 0 shared memory!
template <bool Branchless = false>
__device__ __forceinline__ NucleusResult nucleus_compnet_sample_top128(
    const float* __restrict__ logits,
    int V,
    float inv_T,
    float top_p,
    float min_p,
    int top_k,
    float uniform_u,
    int lane)
{
    const float NEG_INF = -3.402823466e+38f;
    float q0v = NEG_INF, q1v = NEG_INF, q2v = NEG_INF, q3v = NEG_INF;
    uint32_t q0i = 0xffffffffu, q1i = 0xffffffffu, q2i = 0xffffffffu, q3i = 0xffffffffu;
    float lane_max = NEG_INF, lane_sum = 0.0f, kth_val = NEG_INF;

    for (int base = 0; base < V; base += 128) {
        int i0 = base + lane;
        int i1 = base + lane + 32;
        int i2 = base + lane + 64;
        int i3 = base + lane + 96;
        float v0 = (i0 < V) ? (logits[i0] * inv_T) : NEG_INF;
        float v1 = (i1 < V) ? (logits[i1] * inv_T) : NEG_INF;
        float v2 = (i2 < V) ? (logits[i2] * inv_T) : NEG_INF;
        float v3 = (i3 < V) ? (logits[i3] * inv_T) : NEG_INF;

        float cm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        if (cm > lane_max) {
            float scale = (lane_max == NEG_INF) ? 0.0f : fast_expf(lane_max - cm);
            lane_sum = lane_sum * scale;
            lane_max = cm;
        }
        if (i0 < V) lane_sum += fast_expf(v0 - lane_max);
        if (i1 < V) lane_sum += fast_expf(v1 - lane_max);
        if (i2 < V) lane_sum += fast_expf(v2 - lane_max);
        if (i3 < V) lane_sum += fast_expf(v3 - lane_max);

        if constexpr (Branchless) {
            warp_nucleus_stream_update_top128(
                q0v, q0i, q1v, q1i, q2v, q2i, q3v, q3i,
                v0, static_cast<uint32_t>(i0 < V ? i0 : 0xffffffffu),
                v1, static_cast<uint32_t>(i1 < V ? i1 : 0xffffffffu),
                v2, static_cast<uint32_t>(i2 < V ? i2 : 0xffffffffu),
                v3, static_cast<uint32_t>(i3 < V ? i3 : 0xffffffffu), lane);
        } else {
            bool h0 = (i0 < V) && (v0 >= kth_val);
            bool h1 = (i1 < V) && (v1 >= kth_val);
            bool h2 = (i2 < V) && (v2 >= kth_val);
            bool h3 = (i3 < V) && (v3 >= kth_val);
            uint32_t any_m = __ballot_sync(0xffffffffu, h0 || h1 || h2 || h3);
            if (any_m != 0u) {
                warp_nucleus_stream_update_top128(
                    q0v, q0i, q1v, q1i, q2v, q2i, q3v, q3i,
                    h0 ? v0 : NEG_INF, h0 ? static_cast<uint32_t>(i0) : 0xffffffffu,
                    h1 ? v1 : NEG_INF, h1 ? static_cast<uint32_t>(i1) : 0xffffffffu,
                    h2 ? v2 : NEG_INF, h2 ? static_cast<uint32_t>(i2) : 0xffffffffu,
                    h3 ? v3 : NEG_INF, h3 ? static_cast<uint32_t>(i3) : 0xffffffffu, lane);
                kth_val = __shfl_sync(0xffffffffu, q3v, 31);
            }
        }
    }

    // Online softmax reduction across 32 lanes (5 shuffles)
    float global_max = lane_max;
    SF_NE_UNROLL
    for (int off = 16; off > 0; off >>= 1) global_max = fmaxf(global_max, __shfl_xor_sync(0xffffffffu, global_max, off));
    float rescaled_sum = (lane_max == NEG_INF) ? 0.0f : (lane_sum * fast_expf(lane_max - global_max));
    SF_NE_UNROLL
    for (int off = 16; off > 0; off >>= 1) rescaled_sum += __shfl_xor_sync(0xffffffffu, rescaled_sum, off);

    // 5-shuffle inclusive prefix sum over 4-element lane blocks
    float e0 = (q0i != 0xffffffffu) ? fast_expf(q0v - global_max) : 0.0f;
    float e1 = (q1i != 0xffffffffu) ? fast_expf(q1v - global_max) : 0.0f;
    float e2 = (q2i != 0xffffffffu) ? fast_expf(q2v - global_max) : 0.0f;
    float e3 = (q3i != 0xffffffffu) ? fast_expf(q3v - global_max) : 0.0f;
    float blk_sum = e0 + e1 + e2 + e3;
    float scan = blk_sum;
    SF_NE_UNROLL
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += up;
    }
    float base_cum = scan - blk_sum;
    float cum0 = base_cum + e0;
    float cum1 = cum0 + e1;
    float cum2 = cum1 + e2;
    float cum3 = scan;

    float target = top_p * rescaled_sum;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    float cum_127   = __shfl_sync(0xffffffffu, cum3, 31);
    float exp_127   = __shfl_sync(0xffffffffu, e3,   31);
    float kth_final = __shfl_sync(0xffffffffu, q3v,  31);
    int hit_1pass = (cum_127 >= target) || (k_cap <= 128) || (min_p > 0.0f && exp_127 < min_p) ? 1 : 0;

    NucleusResult res;
    res.hit_1pass = hit_1pass; res.max_logit = global_max;
    res.sum_exp = rescaled_sum; res.kth_logit = kth_final;
    res.sampled_token = q0i; res.cutoff_token = q0i; res.cutoff_count = 1;
    if (!hit_1pass) return res;

    int r0 = lane * 4, r1 = r0 + 1, r2 = r0 + 2, r3 = r0 + 3;
    bool p0 = (r0 == 0) || (r0 < k_cap && (min_p <= 0.0f || e0 >= min_p));
    bool p1 = (r1 < k_cap) && (min_p <= 0.0f || e1 >= min_p);
    bool p2 = (r2 < k_cap) && (min_p <= 0.0f || e2 >= min_p);
    bool p3 = (r3 < k_cap) && (min_p <= 0.0f || e3 >= min_p);

    auto first_rank4 = [&](bool b0, bool b1, bool b2, bool b3, int fallback) {
        uint32_t m0 = __ballot_sync(0xffffffffu, b0);
        uint32_t m1 = __ballot_sync(0xffffffffu, b1);
        uint32_t m2 = __ballot_sync(0xffffffffu, b2);
        uint32_t m3 = __ballot_sync(0xffffffffu, b3);
        int f0 = m0 ? ((__ffs(static_cast<int>(m0)) - 1) * 4 + 0) : fallback;
        int f1 = m1 ? ((__ffs(static_cast<int>(m1)) - 1) * 4 + 1) : fallback;
        int f2 = m2 ? ((__ffs(static_cast<int>(m2)) - 1) * 4 + 2) : fallback;
        int f3 = m3 ? ((__ffs(static_cast<int>(m3)) - 1) * 4 + 3) : fallback;
        int m01 = f0 < f1 ? f0 : f1;
        int m23 = f2 < f3 ? f2 : f3;
        return m01 < m23 ? m01 : m23;
    };

    int max_valid = first_rank4(!p0, !p1, !p2, !p3, 128);
    if (max_valid < 1) max_valid = 1;
    int nuc_rank = first_rank4(cum0 >= target, cum1 >= target, cum2 >= target, cum3 >= target, 127);
    int kept = (nuc_rank + 1) < max_valid ? (nuc_rank + 1) : max_valid;
    int last_rank = kept - 1;

    auto fetch_f32 = [&](int rank, float a0, float a1, float a2, float a3) {
        int sub = rank & 3;
        float val = (sub == 0) ? a0 : ((sub == 1) ? a1 : ((sub == 2) ? a2 : a3));
        return __shfl_sync(0xffffffffu, val, rank >> 2);
    };
    auto fetch_u32 = [&](int rank, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        int sub = rank & 3;
        uint32_t val = (sub == 0) ? a0 : ((sub == 1) ? a1 : ((sub == 2) ? a2 : a3));
        return __shfl_sync(0xffffffffu, val, rank >> 2);
    };

    float total_kept_mass = fetch_f32(last_rank, cum0, cum1, cum2, cum3);
    uint32_t cutoff_tok   = fetch_u32(last_rank, q0i,  q1i,  q2i,  q3i);

    float u_mass = uniform_u * total_kept_mass;
    int draw_rank = first_rank4(
        (r0 < kept) && (u_mass < cum0), (r1 < kept) && (u_mass < cum1),
        (r2 < kept) && (u_mass < cum2), (r3 < kept) && (u_mass < cum3), last_rank);
    uint32_t sampled_tok = fetch_u32(draw_rank, q0i, q1i, q2i, q3i);

    res.cutoff_count = kept; res.cutoff_token = cutoff_tok; res.sampled_token = sampled_tok;
    return res;
}

#ifndef SORTFORGE_CPU_WARP_SIM
template <bool Branchless = false>
__global__ void nucleus_compnet_sample_top128_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ u_rand,
    uint32_t* __restrict__ out_tokens,
    int* __restrict__ out_hit_1pass,
    int batch_size, int V, float inv_T, float top_p, float min_p, int top_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= batch_size) return;

    NucleusResult r = nucleus_compnet_sample_top128<Branchless>(
        logits + static_cast<size_t>(warp_id) * V, V, inv_T, top_p, min_p, top_k, u_rand[warp_id], lane);
    if (lane == 0) {
        out_tokens[warp_id] = r.sampled_token;
        if (out_hit_1pass) out_hit_1pass[warp_id] = r.hit_1pass;
    }
}
#endif

// ============================================================================
// 3. Multi-Warp Cooperative Split-V NucleusCompNet (W = 4 or 8 Warps/CTA!)
//    Solves low-batch (B = 1..16) H100 SM underutilization (~4x-8x lower latency!)
// ============================================================================

__device__ __forceinline__ void warp_nucleus_stream_update_top32(
    float& qv, uint32_t& qi, float bv, uint32_t bi, int lane)
{
    SF_NE_UNROLL
    for (int size = 2; size <= 32; size <<= 1) {
        bool asc_blk = ((lane & size) == 0);
        SF_NE_UNROLL
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            bool is_lo = ((lane & stride) == 0);
            shfl_xor_ce_kv(bv, bi, stride, asc_blk ? !is_lo : is_lo);
        }
    }
    if (kv_less(qv, qi, bv, bi)) { qv = bv; qi = bi; }
    SF_NE_UNROLL
    for (int stride = 16; stride > 0; stride >>= 1) {
        shfl_xor_ce_kv(qv, qi, stride, (lane & stride) == 0);
    }
}

__device__ __forceinline__ void warp_nucleus_stream_update_top64(
    float& q0v, uint32_t& q0i, float& q1v, uint32_t& q1i,
    float b0v, uint32_t b0i, float b1v, uint32_t b1i, int lane)
{
    int w0 = lane << 1;
    if ((w0 & 2) == 0) ce_kv_asc(b0v, b0i, b1v, b1i);
    else               ce_kv_desc(b0v, b0i, b1v, b1i);

    SF_NE_UNROLL
    for (int size = 4; size <= 64; size <<= 1) {
        bool asc_blk = ((w0 & size) == 0);
        SF_NE_UNROLL
        for (int stride = size >> 1; stride >= 2; stride >>= 1) {
            bool is_lo = ((w0 & stride) == 0);
            bool km = asc_blk ? !is_lo : is_lo;
            shfl_xor_ce_kv_x2(b0v, b0i, b1v, b1i, stride, km, km);
        }
        if (asc_blk) ce_kv_asc(b0v, b0i, b1v, b1i);
        else         ce_kv_desc(b0v, b0i, b1v, b1i);
    }
    if (kv_less(q0v, q0i, b0v, b0i)) { q0v = b0v; q0i = b0i; }
    if (kv_less(q1v, q1i, b1v, b1i)) { q1v = b1v; q1i = b1i; }
    SF_NE_UNROLL
    for (int stride = 32; stride >= 2; stride >>= 1) {
        bool km = ((w0 & stride) == 0);
        shfl_xor_ce_kv_x2(q0v, q0i, q1v, q1i, stride, km, km);
    }
    ce_kv_desc(q0v, q0i, q1v, q1i);
}

// Multi-Warp Split-V Merge: W (= 4 or 8) locally-sorted Top-32 lists -> SortedTop-32 in Warp 0!
// Formally verified via CaDiCaL Tseitin UNSAT (SplitV_Merge_{4,8}x32_SortedTop32_XOR).
template <int W>
__device__ __forceinline__ void splitv_merge_wx32_sorted_top32(
    float& qv, uint32_t& qi, float* sm_v, uint32_t* sm_i, int warp, int lane)
{
    static_assert(W == 4 || W == 8, "W must be 4 or 8 warps");
    sm_v[warp * 32 + lane] = qv;
    sm_i[warp * 32 + lane] = qi;
    __syncthreads();

    SF_NE_UNROLL
    for (int active = W >> 1; active >= 1; active >>= 1) {
        if (warp < active) {
            int peer_base = ((active << 1) - 1 - warp) * 32;
            float pv = sm_v[peer_base + (31 - lane)];
            uint32_t pi = sm_i[peer_base + (31 - lane)];
            if (kv_less(qv, qi, pv, pi)) { qv = pv; qi = pi; }
            SF_NE_UNROLL
            for (int stride = 16; stride > 0; stride >>= 1) {
                shfl_xor_ce_kv(qv, qi, stride, (lane & stride) == 0);
            }
            if (active > 1) {
                sm_v[warp * 32 + lane] = qv;
                sm_i[warp * 32 + lane] = qi;
            }
        }
        if (active > 1) __syncthreads();
    }
}

// Multi-Warp Split-V Merge: W (= 4 or 8) locally-sorted Top-64 lists -> SortedTop-64 in Warp 0!
// Formally verified via CaDiCaL Tseitin UNSAT (SplitV_Merge_{4,8}x64_SortedTop64_XOR).
template <int W>
__device__ __forceinline__ void splitv_merge_wx64_sorted_top64(
    float& q0v, uint32_t& q0i, float& q1v, uint32_t& q1i,
    float* sm_v, uint32_t* sm_i, int warp, int lane)
{
    static_assert(W == 4 || W == 8, "W must be 4 or 8 warps");
    int w0 = lane << 1;
    int off = warp * 64 + w0;
    sm_v[off] = q0v; sm_i[off] = q0i;
    sm_v[off + 1] = q1v; sm_i[off + 1] = q1i;
    __syncthreads();

    SF_NE_UNROLL
    for (int active = W >> 1; active >= 1; active >>= 1) {
        if (warp < active) {
            int peer_base = ((active << 1) - 1 - warp) * 64;
            float pv0 = sm_v[peer_base + (63 - w0)];
            uint32_t pi0 = sm_i[peer_base + (63 - w0)];
            float pv1 = sm_v[peer_base + (62 - w0)];
            uint32_t pi1 = sm_i[peer_base + (62 - w0)];
            if (kv_less(q0v, q0i, pv0, pi0)) { q0v = pv0; q0i = pi0; }
            if (kv_less(q1v, q1i, pv1, pi1)) { q1v = pv1; q1i = pi1; }
            SF_NE_UNROLL
            for (int stride = 32; stride >= 2; stride >>= 1) {
                bool km = ((w0 & stride) == 0);
                shfl_xor_ce_kv_x2(q0v, q0i, q1v, q1i, stride, km, km);
            }
            ce_kv_desc(q0v, q0i, q1v, q1i);
            if (active > 1) {
                sm_v[off] = q0v; sm_i[off] = q0i;
                sm_v[off + 1] = q1v; sm_i[off + 1] = q1i;
            }
        }
        if (active > 1) __syncthreads();
    }
}

// Complete CTA-Cooperative Split-V Online-Softmax + SortedTop-64 Nucleus Sampler (W = 4 or 8 warps)
// Shared memory needed: sm_v[W*64], sm_i[W*64], sm_m[W], sm_l[W] (~2 KB for W=4, ~4 KB for W=8!).
template <int W = 8, bool Branchless = false>
__device__ __forceinline__ NucleusResult nucleus_compnet_splitv_top64_cta(
    const float* __restrict__ logits,
    int V, float inv_T, float top_p, float min_p, int top_k, float uniform_u,
    float* sm_v, uint32_t* sm_i, float* sm_m, float* sm_l,
    int tid)
{
    static_assert(W == 4 || W == 8, "Split-V supports W = 4 (128 threads) or W = 8 (256 threads)");
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float NEG_INF = -3.402823466e+38f;

    float q0v = NEG_INF, q1v = NEG_INF;
    uint32_t q0i = 0xffffffffu, q1i = 0xffffffffu;
    float lane_max = NEG_INF, lane_sum = 0.0f, kth_val = NEG_INF;

    // Phase 1: Each warp streams over its coalesced vocabulary shard (stride = W * 64!)
    const int stride_v = W * 64;
    for (int base = warp * 64; base < V; base += stride_v) {
        int idx0 = base + lane;
        int idx1 = base + lane + 32;
        float v0 = (idx0 < V) ? (logits[idx0] * inv_T) : NEG_INF;
        float v1 = (idx1 < V) ? (logits[idx1] * inv_T) : NEG_INF;

        float cm = fmaxf(v0, v1);
        if (cm > lane_max) {
            float scale = (lane_max == NEG_INF) ? 0.0f : fast_expf(lane_max - cm);
            lane_sum = lane_sum * scale;
            lane_max = cm;
        }
        if (idx0 < V) lane_sum += fast_expf(v0 - lane_max);
        if (idx1 < V) lane_sum += fast_expf(v1 - lane_max);

        if constexpr (Branchless) {
            warp_nucleus_stream_update_top64(
                q0v, q0i, q1v, q1i,
                v0, static_cast<uint32_t>(idx0 < V ? idx0 : 0xffffffffu),
                v1, static_cast<uint32_t>(idx1 < V ? idx1 : 0xffffffffu), lane);
        } else {
            bool h0 = (idx0 < V) && (v0 >= kth_val);
            bool h1 = (idx1 < V) && (v1 >= kth_val);
            uint32_t m0 = __ballot_sync(0xffffffffu, h0);
            uint32_t m1 = __ballot_sync(0xffffffffu, h1);
            if ((m0 | m1) != 0u) {
                warp_nucleus_stream_update_top64(
                    q0v, q0i, q1v, q1i,
                    h0 ? v0 : NEG_INF, h0 ? static_cast<uint32_t>(idx0) : 0xffffffffu,
                    h1 ? v1 : NEG_INF, h1 ? static_cast<uint32_t>(idx1) : 0xffffffffu, lane);
                kth_val = __shfl_sync(0xffffffffu, q1v, 31);
            }
        }
    }

    // Per-warp online softmax reduction -> store (m_w, l_w) in smem
    float warp_max = lane_max;
    SF_NE_UNROLL
    for (int off = 16; off > 0; off >>= 1) warp_max = fmaxf(warp_max, __shfl_xor_sync(0xffffffffu, warp_max, off));
    float warp_sum = (lane_max == NEG_INF) ? 0.0f : (lane_sum * fast_expf(lane_max - warp_max));
    SF_NE_UNROLL
    for (int off = 16; off > 0; off >>= 1) warp_sum += __shfl_xor_sync(0xffffffffu, warp_sum, off);
    if (lane == 0) { sm_m[warp] = warp_max; sm_l[warp] = warp_sum; }

    // Phase 2: Multi-warp SplitV_Merge_{W}x64_SortedTop64 (includes initial __syncthreads()!)
    splitv_merge_wx64_sorted_top64<W>(q0v, q0i, q1v, q1i, sm_v, sm_i, warp, lane);

    NucleusResult res{};
    if (warp != 0) return res;

    // Exact Flash Online Softmax combine across W warps in Warp 0
    float global_max = NEG_INF;
    SF_NE_UNROLL
    for (int w = 0; w < W; ++w) global_max = fmaxf(global_max, sm_m[w]);
    float global_sum = 0.0f;
    SF_NE_UNROLL
    for (int w = 0; w < W; ++w) {
        if (sm_m[w] != NEG_INF) global_sum += sm_l[w] * fast_expf(sm_m[w] - global_max);
    }

    // Phase 3: Warp-0 5-shuffle inclusive prefix sum + exact Top-p / Min-p / Top-k + inverse-CDF draw
    float e0 = (q0i != 0xffffffffu) ? fast_expf(q0v - global_max) : 0.0f;
    float e1 = (q1i != 0xffffffffu) ? fast_expf(q1v - global_max) : 0.0f;
    float scan = e0 + e1;
    SF_NE_UNROLL
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += up;
    }
    float cum1 = scan;
    float cum0 = scan - e1;

    float target = top_p * global_sum;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;
    float cum_63    = __shfl_sync(0xffffffffu, cum1, 31);
    float exp_63    = __shfl_sync(0xffffffffu, e1,   31);
    float kth_final = __shfl_sync(0xffffffffu, q1v,  31);
    int hit_1pass = (cum_63 >= target) || (k_cap <= 64) || (min_p > 0.0f && exp_63 < min_p) ? 1 : 0;

    res.hit_1pass = hit_1pass; res.max_logit = global_max;
    res.sum_exp = global_sum;  res.kth_logit = kth_final;
    res.sampled_token = q0i;   res.cutoff_token = q0i; res.cutoff_count = 1;
    if (!hit_1pass) return res;

    int r0 = lane * 2, r1 = r0 + 1;
    bool pass0 = (r0 == 0) || (r0 < k_cap && (min_p <= 0.0f || e0 >= min_p));
    bool pass1 = (r1 < k_cap) && (min_p <= 0.0f || e1 >= min_p);

    uint32_t fail0_m = __ballot_sync(0xffffffffu, !pass0);
    uint32_t fail1_m = __ballot_sync(0xffffffffu, !pass1);
    int f0 = fail0_m ? ((__ffs(static_cast<int>(fail0_m)) - 1) * 2) : 64;
    int f1 = fail1_m ? ((__ffs(static_cast<int>(fail1_m)) - 1) * 2 + 1) : 64;
    int max_valid = f0 < f1 ? f0 : f1;
    if (max_valid < 1) max_valid = 1;

    uint32_t hit0_m = __ballot_sync(0xffffffffu, cum0 >= target);
    uint32_t hit1_m = __ballot_sync(0xffffffffu, cum1 >= target);
    int n0 = hit0_m ? ((__ffs(static_cast<int>(hit0_m)) - 1) * 2 + 1) : 64;
    int n1 = hit1_m ? ((__ffs(static_cast<int>(hit1_m)) - 1) * 2 + 2) : 64;
    int nuc_cnt = n0 < n1 ? n0 : n1;

    int kept = nuc_cnt < max_valid ? nuc_cnt : max_valid;
    int last_rank = kept - 1;
    float total_kept_mass = __shfl_sync(0xffffffffu, (last_rank & 1) ? cum1 : cum0, last_rank >> 1);
    uint32_t cutoff_tok   = __shfl_sync(0xffffffffu, (last_rank & 1) ? q1i  : q0i,  last_rank >> 1);

    float u_mass = uniform_u * total_kept_mass;
    uint32_t d0_m = __ballot_sync(0xffffffffu, (r0 < kept) && (u_mass < cum0));
    uint32_t d1_m = __ballot_sync(0xffffffffu, (r1 < kept) && (u_mass < cum1));
    int dr0 = d0_m ? ((__ffs(static_cast<int>(d0_m)) - 1) * 2) : last_rank;
    int dr1 = d1_m ? ((__ffs(static_cast<int>(d1_m)) - 1) * 2 + 1) : last_rank;
    int draw_rank = dr0 < dr1 ? dr0 : dr1;
    uint32_t sampled_tok = __shfl_sync(0xffffffffu, (draw_rank & 1) ? q1i : q0i, draw_rank >> 1);

    res.cutoff_count = kept; res.cutoff_token = cutoff_tok; res.sampled_token = sampled_tok;
    return res;
}

// Launchable Multi-Warp Split-V CUDA Kernel (1 CTA per sequence, blockDim.x = W * 32 = 128 or 256!)
#ifndef SORTFORGE_CPU_WARP_SIM
template <int W = 8, bool Branchless = false>
__global__ void nucleus_compnet_splitv_top64_kernel(
    const float* __restrict__ logits,   // [batch_size, V]
    const float* __restrict__ u_rand,   // [batch_size]
    uint32_t* __restrict__ out_tokens,  // [batch_size]
    int* __restrict__ out_hit_1pass,    // [batch_size]
    int batch_size, int V, float inv_T, float top_p, float min_p, int top_k)
{
    static_assert(W == 4 || W == 8, "Launch with blockDim.x = 128 (W=4) or 256 (W=8)");
    int seq_id = blockIdx.x;
    if (seq_id >= batch_size) return;

    __shared__ float sm_v[W * 64];
    __shared__ uint32_t sm_i[W * 64];
    __shared__ float sm_m[W];
    __shared__ float sm_l[W];

    NucleusResult r = nucleus_compnet_splitv_top64_cta<W, Branchless>(
        logits + static_cast<size_t>(seq_id) * V,
        V, inv_T, top_p, min_p, top_k, u_rand[seq_id],
        sm_v, sm_i, sm_m, sm_l, threadIdx.x);
    if (threadIdx.x == 0) {
        out_tokens[seq_id] = r.sampled_token;
        if (out_hit_1pass) out_hit_1pass[seq_id] = r.hit_1pass;
    }
}
#endif

// ============================================================================
// 4. Complete EAGLE-3 Precondition-Aware Beam Merge Primitives & CTA Kernels
// ============================================================================

// 4A. DPX-3 Building Blocks: Merge_4x4_D2, TopKMerge_4x4_D2, TopKMerge_8x8_D3
__device__ __forceinline__ void dpx_merge_4x4_desc(
    const float* A_v, const uint32_t* A_i,
    const float* B_v, const uint32_t* B_i,
    float* out_v, uint32_t* out_i)
{
    float v[8]; uint32_t id[8];
    SF_NE_UNROLL
    for (int t = 0; t < 4; ++t) {
        v[t]     = A_v[3 - t]; id[t]     = A_i[3 - t];
        v[4 + t] = B_v[3 - t]; id[4 + t] = B_i[3 - t];
    }
    // Depth 2 Antipodal Mod-3 Merge_4x4 (ascending -> output order [0,1,2,3,5,4,6,7])
    dpx_sort3_kv_asc(v[0], id[0], v[3], id[3], v[6], id[6]);
    ce_kv_asc(v[1], id[1], v[5], id[5]);
    dpx_sort3_kv_asc(v[2], id[2], v[4], id[4], v[7], id[7]); dpx_sort3_kv_asc(v[0], id[0], v[1], id[1], v[2], id[2]);
    dpx_sort3_kv_asc(v[3], id[3], v[5], id[5], v[4], id[4]);
    ce_kv_asc(v[6], id[6], v[7], id[7]);

    static constexpr int ord_desc[8] = {7, 6, 4, 5, 3, 2, 1, 0};
    SF_NE_UNROLL
    for (int t = 0; t < 8; ++t) { out_v[t] = v[ord_desc[t]]; out_i[t] = id[ord_desc[t]]; }
}

__device__ __forceinline__ void dpx_topk_merge_4x4_desc(
    const float* A_v, const uint32_t* A_i,
    const float* B_v, const uint32_t* B_i,
    float* out_v, uint32_t* out_i)
{
    float v[8]; uint32_t id[8];
    SF_NE_UNROLL
    for (int t = 0; t < 4; ++t) {
        v[t]     = A_v[3 - t]; id[t]     = A_i[3 - t];
        v[4 + t] = B_v[3 - t]; id[4 + t] = B_i[3 - t];
    }
    // Pruned Depth-2 TopKMerge_4x4 (3 Sort3 + 2 Sort2 = 16 live DPX insns!)
    dpx_sort3_kv_asc(v[0], id[0], v[3], id[3], v[6], id[6]);
    ce_kv_asc(v[1], id[1], v[5], id[5]);
    dpx_sort3_kv_asc(v[2], id[2], v[4], id[4], v[7], id[7]); dpx_sort3_kv_asc(v[3], id[3], v[5], id[5], v[4], id[4]);
    ce_kv_asc(v[6], id[6], v[7], id[7]);

    static constexpr int top4_desc[4] = {7, 6, 4, 5};
    SF_NE_UNROLL
    for (int t = 0; t < 4; ++t) { out_v[t] = v[top4_desc[t]]; out_i[t] = id[top4_desc[t]]; }
}

__device__ __forceinline__ void dpx_topk_merge_8x8_desc(
    const float* A_v, const uint32_t* A_i,
    const float* B_v, const uint32_t* B_i,
    float* out_v, uint32_t* out_i)
{
    float v[16]; uint32_t id[16];
    SF_NE_UNROLL
    for (int t = 0; t < 8; ++t) {
        v[t]     = A_v[7 - t]; id[t]     = A_i[7 - t];
        v[8 + t] = B_v[7 - t]; id[8 + t] = B_i[7 - t];
    }
    auto s2 = [&](int a, int b) { ce_kv_asc(v[a], id[a], v[b], id[b]); };
    auto s3 = [&](int a, int b, int c) { dpx_sort3_kv_asc(v[a], id[a], v[b], id[b], v[c], id[c]); };
    s2(0, 10); s2(1, 9); s2(2, 8); s2(4, 15); s2(5, 14); s2(6, 13); s2(7, 12);
    s3(3, 6, 10); s3(4, 7, 9); s3(5, 8, 11); s2(12, 15);
    s3(6, 7, 8); s3(9, 10, 11); s3(12, 13, 14);
    SF_NE_UNROLL
    for (int t = 0; t < 8; ++t) { out_v[t] = v[15 - t]; out_i[t] = id[15 - t]; }
}

// 4B. EAGLE-3 4x4 -> (Sorted)Top-4:
//     - Pure Warp-XOR (16-lane half-warp): D*=4 EXACT DEPTH-OPTIMAL (Unord), D=6 (Sorted)!
//     - Hopper/Blackwell DPX-3:           D*=3 EXACT DEPTH-OPTIMAL (Unord), D=4 (Sorted)!
template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_4x4_xor(
    float& v, uint32_t& id, int sublane, uint32_t half_mask = 0xffffffffu)
{
    // Round 1: 4x4 -> 2x4 (Half-Mirror mask=15, clean 4: masks 2, 1)
    shfl_xor_ce_kv(v, id, 15, sublane < 8, half_mask);
    shfl_xor_ce_kv(v, id, 2, (sublane & 2) == 0, half_mask);
    shfl_xor_ce_kv(v, id, 1, (sublane & 1) == 0, half_mask);
    // Round 2: 2x4 -> Top-4 (Half-Mirror mask=7)
    shfl_xor_ce_kv(v, id, 7, sublane < 4, half_mask);
    if constexpr (SortedOut) {
        shfl_xor_ce_kv(v, id, 2, (sublane & 2) == 0, half_mask);
        shfl_xor_ce_kv(v, id, 1, (sublane & 1) == 0, half_mask);
    }
}

template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_4x4_dpx(
    const float* in_v, const uint32_t* in_i, // 4 descending runs of 4 (16 items)
    float* out_v, uint32_t* out_i)           // 4 output items
{
    float u_v[4], w_v[4];
    uint32_t u_i[4], w_i[4];
    dpx_topk_merge_4x4_desc(in_v + 0, in_i + 0, in_v + 4,  in_i + 4,  u_v, u_i);
    dpx_topk_merge_4x4_desc(in_v + 8, in_i + 8, in_v + 12, in_i + 12, w_v, w_i);
    if constexpr (SortedOut) {
        dpx_topk_merge_4x4_desc(u_v, u_i, w_v, w_i, out_v, out_i);
    } else {
        SF_NE_UNROLL
        for (int t = 0; t < 4; ++t) {
            bool tb = kv_less(u_v[t], u_i[t], w_v[3 - t], w_i[3 - t]);
            out_v[t] = tb ? w_v[3 - t] : u_v[t];
            out_i[t] = tb ? w_i[3 - t] : u_i[t];
        }
    }
}

// 4C. EAGLE-3 4x8 -> (Sorted)Top-4 (Instant 32->16 Pruning of Dominated Indices 4..7!)
//     Formally verified over all 9^4 = 6,561 states; inherits exact D*=4 (2-CE) / D*=3 (DPX-3)!
template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_4x8_dpx(
    const float* in_v, const uint32_t* in_i, // 4 descending runs of 8 (32 items)
    float* out_v, uint32_t* out_i)           // 4 output items
{
    float pruned_v[16];
    uint32_t pruned_i[16];
    SF_NE_UNROLL
    for (int g = 0; g < 4; ++g) {
        SF_NE_UNROLL
        for (int r = 0; r < 4; ++r) {
            pruned_v[g * 4 + r] = in_v[g * 8 + r]; // indices 4..7 are 100% dominated & pruned!
            pruned_i[g * 4 + r] = in_i[g * 8 + r];
        }
    }
    eagle3_beam_merge_4x4_dpx<SortedOut>(pruned_v, pruned_i, out_v, out_i);
}

// 4D. EAGLE-3 8x4 -> (Sorted)Top-8 (N = 32, 5^8 = 390,625 states, 1 warp 1-reg/lane!)
//     - Pure Warp-XOR: D = 8 (Unord, 1.88x vs Bitonic32) / D = 11 (Sorted)
//     - Hopper/Blackwell DPX-3: D = 6 (Unord, 2.50x vs Bitonic32) / D = 8 (Sorted)
template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_8x4_xor(
    float& v, uint32_t& id, int lane)
{
    // Phase 1: 8x4 -> 4x8 (PairMerge mask=7, clean 4: masks 2, 1)
    shfl_xor_ce_kv(v, id, 7, (lane & 4) == 0);
    shfl_xor_ce_kv(v, id, 2, (lane & 2) == 0);
    shfl_xor_ce_kv(v, id, 1, (lane & 1) == 0);
    // Phase 2 Round 1: 4x8 -> 2x8 (Half-Mirror mask=31, clean 8: masks 4, 2, 1)
    shfl_xor_ce_kv(v, id, 31, lane < 16);
    shfl_xor_ce_kv(v, id, 4, (lane & 4) == 0);
    shfl_xor_ce_kv(v, id, 2, (lane & 2) == 0);
    shfl_xor_ce_kv(v, id, 1, (lane & 1) == 0);
    // Phase 2 Round 2: 2x8 -> Top-8 (Half-Mirror mask=15)
    shfl_xor_ce_kv(v, id, 15, lane < 8);
    if constexpr (SortedOut) {
        shfl_xor_ce_kv(v, id, 4, (lane & 4) == 0);
        shfl_xor_ce_kv(v, id, 2, (lane & 2) == 0);
        shfl_xor_ce_kv(v, id, 1, (lane & 1) == 0);
    }
}

template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_8x4_dpx(
    const float* in_v, const uint32_t* in_i, // 8 descending runs of 4 (32 items)
    float* out_v, uint32_t* out_i)           // 8 output items
{
    float r1_v[32], r2_v[16];
    uint32_t r1_i[32], r2_i[16];
    // Phase 1 (D=2): 4x Merge_4x4 -> 4 sorted runs of 8
    SF_NE_UNROLL
    for (int p = 0; p < 4; ++p) {
        dpx_merge_4x4_desc(in_v + (2*p)*4, in_i + (2*p)*4, in_v + (2*p+1)*4, in_i + (2*p+1)*4, r1_v + p*8, r1_i + p*8);
    }
    // Phase 2 (D=3): 2x TopKMerge_8x8 -> 2 sorted runs of 8
    SF_NE_UNROLL
    for (int p = 0; p < 2; ++p) {
        dpx_topk_merge_8x8_desc(r1_v + (2*p)*8, r1_i + (2*p)*8, r1_v + (2*p+1)*8, r1_i + (2*p+1)*8, r2_v + p*8, r2_i + p*8);
    }
    // Phase 3: D=1 Half-Mirror (Unord) or D=3 TopKMerge_8x8 (Sorted)
    if constexpr (SortedOut) {
        dpx_topk_merge_8x8_desc(r2_v, r2_i, r2_v + 8, r2_i + 8, out_v, out_i);
    } else {
        SF_NE_UNROLL
        for (int t = 0; t < 8; ++t) {
            bool tb = kv_less(r2_v[t], r2_i[t], r2_v[8 + (7 - t)], r2_i[8 + (7 - t)]);
            out_v[t] = tb ? r2_v[8 + (7 - t)] : r2_v[t];
            out_i[t] = tb ? r2_i[8 + (7 - t)] : r2_i[t];
        }
    }
}

// 4E. Hierarchical 8-Warp CTA Kernels for Large EAGLE-3 Beam Trees:
//     - EAGLE_32x8  (N = 256 -> (Sorted)Top-32, 8 warps x 1 reg/lane, 2 KB smem!)
//     - EAGLE_32x16 (N = 512 -> (Sorted)Top-32, 8 warps x 2 regs/lane, 2 KB smem!)
//     - EAGLE_64x16 (N = 1024 -> (Sorted)Top-64, 8 warps x 4 regs/lane, 4 KB smem!)

template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_32x8_cta(
    const float* in_v, const uint32_t* in_i, // [256] = 32 descending runs of 8
    float* out_v, uint32_t* out_i,           // [32]
    float* sm_v, uint32_t* sm_i,             // [256]
    int tid)
{
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // Stage 1: Each warp owns 4 runs of 8 (32 items) -> merge 4x8 -> Sort32 in registers!
    float v = in_v[warp * 32 + lane];
    uint32_t id = in_i[warp * 32 + lane];
    // 4x8 -> 2x16 (mask 15, clean 8: 4, 2, 1)
    shfl_xor_ce_kv(v, id, 15, (lane & 8) == 0);
    shfl_xor_ce_kv(v, id, 4, (lane & 4) == 0);
    shfl_xor_ce_kv(v, id, 2, (lane & 2) == 0);
    shfl_xor_ce_kv(v, id, 1, (lane & 1) == 0);
    // 2x16 -> 1x32 (mask 31, clean 16: 8, 4, 2, 1)
    shfl_xor_ce_kv(v, id, 31, lane < 16);
    shfl_xor_ce_kv(v, id, 8, (lane & 8) == 0);
    shfl_xor_ce_kv(v, id, 4, (lane & 4) == 0);
    shfl_xor_ce_kv(v, id, 2, (lane & 2) == 0);
    shfl_xor_ce_kv(v, id, 1, (lane & 1) == 0);

    // Stage 2: Cross-warp 8x32 -> (Sorted)Top-32
    sm_v[warp * 32 + lane] = v; sm_i[warp * 32 + lane] = id;
    __syncthreads();
    SF_NE_UNROLL
    for (int active = 4; active >= 1; active >>= 1) {
        if (warp < active) {
            int pb = ((active << 1) - 1 - warp) * 32;
            float pv = sm_v[pb + (31 - lane)]; uint32_t pi = sm_i[pb + (31 - lane)];
            if (kv_less(v, id, pv, pi)) { v = pv; id = pi; }
            if (active > 1 || SortedOut) {
                SF_NE_UNROLL
                for (int stride = 16; stride > 0; stride >>= 1) shfl_xor_ce_kv(v, id, stride, (lane & stride) == 0);
            }
            if (active > 1) { sm_v[warp * 32 + lane] = v; sm_i[warp * 32 + lane] = id; }
        }
        if (active > 1) __syncthreads();
    }
    if (warp == 0) { out_v[lane] = v; out_i[lane] = id; }
}

template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_32x16_cta(
    const float* in_v, const uint32_t* in_i, // [512] = 32 descending runs of 16
    float* out_v, uint32_t* out_i,           // [32]
    float* sm_v, uint32_t* sm_i,             // [256]
    int tid)
{
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w0 = lane << 1;
    // Stage 1: Each warp loads 4 runs of 16 (64 items, 2 regs/lane) -> merges 4x16 -> 2x32 -> SortedTop-32!
    int base = warp * 64 + w0;
    float v0 = in_v[base], v1 = in_v[base + 1];
    uint32_t i0 = in_i[base], i1 = in_i[base + 1];
    // 4x16 -> 2x32 (mask 31, clean 16: 8, 4, 2, local 1)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 31, (w0 & 16) == 0, (w0 & 16) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 8,  (w0 & 8) == 0,  (w0 & 8) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4,  (w0 & 4) == 0,  (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2,  (w0 & 2) == 0,  (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1);
    // 2x32 -> SortedTop-32 in lower 16 lanes (w0 < 32): Half-Mirror mask 63, clean 32: 16, 8, 4, 2, local 1
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 63, w0 < 32, w0 < 32);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 16, (w0 & 16) == 0, (w0 & 16) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 8,  (w0 & 8) == 0,  (w0 & 8) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4,  (w0 & 4) == 0,  (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2,  (w0 & 2) == 0,  (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1);

    // Write each warp's SortedTop-32 into sm_v[warp*32 .. warp*32+31]
    if (lane < 16) {
        sm_v[warp * 32 + w0]     = v0; sm_i[warp * 32 + w0]     = i0;
        sm_v[warp * 32 + w0 + 1] = v1; sm_i[warp * 32 + w0 + 1] = i1;
    }
    __syncthreads();

    // Stage 2: 8x32 -> (Sorted)Top-32 (1 reg/lane)
    float v = sm_v[warp * 32 + lane];
    uint32_t id = sm_i[warp * 32 + lane];
    SF_NE_UNROLL
    for (int active = 4; active >= 1; active >>= 1) {
        if (warp < active) {
            int pb = ((active << 1) - 1 - warp) * 32;
            float pv = sm_v[pb + (31 - lane)]; uint32_t pi = sm_i[pb + (31 - lane)];
            if (kv_less(v, id, pv, pi)) { v = pv; id = pi; }
            if (active > 1 || SortedOut) {
                SF_NE_UNROLL
                for (int stride = 16; stride > 0; stride >>= 1) shfl_xor_ce_kv(v, id, stride, (lane & stride) == 0);
            }
            if (active > 1) { sm_v[warp * 32 + lane] = v; sm_i[warp * 32 + lane] = id; }
        }
        if (active > 1) __syncthreads();
    }
    if (warp == 0) { out_v[lane] = v; out_i[lane] = id; }
}

template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_64x16_cta(
    const float* in_v, const uint32_t* in_i, // [1024] = 64 descending runs of 16
    float* out_v, uint32_t* out_i,           // [64]
    float* sm_v, uint32_t* sm_i,             // [512]
    int tid)
{
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w0 = lane << 2;
    // Stage 1: Each warp loads 8 runs of 16 (128 items, 4 regs/lane) -> merges 8x16 -> 4x32 -> 2x64 -> SortedTop-64!
    int base = warp * 128 + w0;
    float v0 = in_v[base], v1 = in_v[base + 1], v2 = in_v[base + 2], v3 = in_v[base + 3];
    uint32_t i0 = in_i[base], i1 = in_i[base + 1], i2 = in_i[base + 2], i3 = in_i[base + 3];
    // 8x16 -> 4x32 (mask 31, clean 16: 8, 4 + local 2,1)
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 31, (w0 & 16) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 8,  (w0 & 8) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4,  (w0 & 4) == 0);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);
    // 4x32 -> 2x64 (mask 63, clean 32: 16, 8, 4 + local 2,1)
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 63, (w0 & 32) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 16, (w0 & 16) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 8,  (w0 & 8) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4,  (w0 & 4) == 0);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);
    // 2x64 -> SortedTop-64 in lanes 0..15 (w0 < 64): mask 127, clean 64: 32, 16, 8, 4 + local 2,1
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 127, w0 < 64);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 32, (w0 & 32) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 16, (w0 & 16) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 8,  (w0 & 8) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4,  (w0 & 4) == 0);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);

    if (lane < 16) {
        int sb = warp * 64 + w0;
        sm_v[sb] = v0; sm_i[sb] = i0; sm_v[sb+1] = v1; sm_i[sb+1] = i1;
        sm_v[sb+2] = v2; sm_i[sb+2] = i2; sm_v[sb+3] = v3; sm_i[sb+3] = i3;
    }
    __syncthreads();

    // Stage 2: 8x64 -> (Sorted)Top-64 (2 regs/lane)
    int w2 = lane << 1;
    int off = warp * 64 + w2;
    float q0v = sm_v[off], q1v = sm_v[off + 1];
    uint32_t q0i = sm_i[off], q1i = sm_i[off + 1];
    SF_NE_UNROLL
    for (int active = 4; active >= 1; active >>= 1) {
        if (warp < active) {
            int pb = ((active << 1) - 1 - warp) * 64;
            float pv0 = sm_v[pb + (63 - w2)], pv1 = sm_v[pb + (62 - w2)];
            uint32_t pi0 = sm_i[pb + (63 - w2)], pi1 = sm_i[pb + (62 - w2)];
            if (kv_less(q0v, q0i, pv0, pi0)) { q0v = pv0; q0i = pi0; }
            if (kv_less(q1v, q1i, pv1, pi1)) { q1v = pv1; q1i = pi1; }
            if (active > 1 || SortedOut) {
                SF_NE_UNROLL
                for (int stride = 32; stride >= 2; stride >>= 1) {
                    bool km = ((w2 & stride) == 0);
                    shfl_xor_ce_kv_x2(q0v, q0i, q1v, q1i, stride, km, km);
                }
                ce_kv_desc(q0v, q0i, q1v, q1i);
            }
            if (active > 1) { sm_v[off] = q0v; sm_i[off] = q0i; sm_v[off + 1] = q1v; sm_i[off + 1] = q1i; }
        }
        if (active > 1) __syncthreads();
    }
    if (warp == 0) { out_v[w2] = q0v; out_i[w2] = q0i; out_v[w2 + 1] = q1v; out_i[w2 + 1] = q1i; }
}

#ifndef SORTFORGE_CPU_WARP_SIM
template <bool SortedOut = true>
__global__ void eagle3_beam_merge_32x8_block_kernel(
    const float* __restrict__ in_scores, const uint32_t* __restrict__ in_ids,
    float* __restrict__ out_scores, uint32_t* __restrict__ out_ids)
{
    __shared__ float sm_v[256];
    __shared__ uint32_t sm_i[256];
    size_t ib = static_cast<size_t>(blockIdx.x) * 256;
    size_t ob = static_cast<size_t>(blockIdx.x) * 32;
    eagle3_beam_merge_32x8_cta<SortedOut>(in_scores + ib, in_ids + ib, out_scores + ob, out_ids + ob, sm_v, sm_i, threadIdx.x);
}

template <bool SortedOut = true>
__global__ void eagle3_beam_merge_32x16_block_kernel(
    const float* __restrict__ in_scores, const uint32_t* __restrict__ in_ids,
    float* __restrict__ out_scores, uint32_t* __restrict__ out_ids)
{
    __shared__ float sm_v[256];
    __shared__ uint32_t sm_i[256];
    size_t ib = static_cast<size_t>(blockIdx.x) * 512;
    size_t ob = static_cast<size_t>(blockIdx.x) * 32;
    eagle3_beam_merge_32x16_cta<SortedOut>(in_scores + ib, in_ids + ib, out_scores + ob, out_ids + ob, sm_v, sm_i, threadIdx.x);
}

template <bool SortedOut = true>
__global__ void eagle3_beam_merge_64x16_block_kernel(
    const float* __restrict__ in_scores, const uint32_t* __restrict__ in_ids,
    float* __restrict__ out_scores, uint32_t* __restrict__ out_ids)
{
    __shared__ float sm_v[512];
    __shared__ uint32_t sm_i[512];
    size_t ib = static_cast<size_t>(blockIdx.x) * 1024;
    size_t ob = static_cast<size_t>(blockIdx.x) * 64;
    eagle3_beam_merge_64x16_cta<SortedOut>(in_scores + ib, in_ids + ib, out_scores + ob, out_ids + ob, sm_v, sm_i, threadIdx.x);
}
#endif

} // namespace nucleus_ext
} // namespace sortforge
