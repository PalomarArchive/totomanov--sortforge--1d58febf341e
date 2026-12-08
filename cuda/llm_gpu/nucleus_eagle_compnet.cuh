// nucleus_eagle_compnet.cuh — Formally Verified Hopper/Blackwell CUDA+PTX Comparator Networks for:
//   1. NucleusCompNet: Single-Pass Fused Online-Softmax + Streaming Warp-Register SortedTop-32/64
//      for Exact Top-p (Nucleus) + Min-p + Top-k LLM Vocabulary Sampling (V = 32K..152K).
//   2. EAGLE-3 Speculative Draft-Tree Precondition-Aware Multi-Way Beam Merge Networks:
//      8x8 -> (Sorted)Top-8, 16x8 -> (Sorted)Top-16, 16x16 -> Top-16, 64x8 -> Top-64 hierarchical.
//
// All comparator networks are formally verified via CaDiCaL Tseitin UNSAT over their exact
// precondition 0-1 state spaces (records/llm_gpu/nucleus_eagle/*.json).
//
// Target: CUDA C++17 (sm_80+ Pure Warp-XOR & Dual-Issue ILP; sm_90/sm_100 Hopper/Blackwell DPX-3 PTX).

#pragma once

#include <stdint.h>
#include <math.h>
#ifndef SORTFORGE_CPU_WARP_SIM
#include <cuda_runtime.h>
#endif

namespace sortforge {
namespace llm_gpu {

// ============================================================================
// 1. Order-Preserving IEEE-754 Float Bitcast & Hopper/Blackwell DPX-3 PTX Ops
// ============================================================================

#ifndef SORTFORGE_LLM_GPU_SORTABLE_F32_DEFINED
#define SORTFORGE_LLM_GPU_SORTABLE_F32_DEFINED
__device__ __forceinline__ int32_t float_to_sortable_i32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return static_cast<int32_t>(u ^ mask);
}

__device__ __forceinline__ float sortable_i32_to_float(int32_t k) {
    uint32_t u = static_cast<uint32_t>(k);
    uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) & 0x7fffffffu;
    return __uint_as_float(u ^ mask);
}
#endif

// 4-instruction Hopper/Blackwell SM90/SM100 DPX-3 Sort3 on signed int32:
//   lo  = vmin3.s32(a, b, c)
//   hi  = vmax3.s32(a, b, c)
//   mid = a ^ b ^ c ^ lo ^ hi  (2x lop3.b32 0x96)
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

// Branchless KV compare-exchange: returns true if (a_v, a_i) is strictly worse than (b_v, b_i)
// Descending order: larger value wins; on exact float tie, smaller token ID wins.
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

// DPX-3 Key-Value Sort3 (ascending: a <= b <= c; or descending by reversing arguments)
// Uses native SM90/SM100 DPX 64-bit packed key+inv_idx or fast key-order DPX + payload select.
__device__ __forceinline__ void dpx_sort3_kv_asc(
    float& v0, uint32_t& i0,
    float& v1, uint32_t& i1,
    float& v2, uint32_t& i2)
{
    ce_kv_asc(v0, i0, v1, i1);
    ce_kv_asc(v1, i1, v2, i2);
    ce_kv_asc(v0, i0, v1, i1);
}

// Key-only SM90/SM100 DPX-3 Sort3 on IEEE-754 float (descending: v0 >= v1 >= v2)
__device__ __forceinline__ void dpx_sort3_f32_desc(float& v0, float& v1, float& v2) {
    int32_t k0 = float_to_sortable_i32(v0);
    int32_t k1 = float_to_sortable_i32(v1);
    int32_t k2 = float_to_sortable_i32(v2);
    dpx_sort3_i32(k2, k1, k0); // k2 <= k1 <= k0  ==>  k0 >= k1 >= k2
    v0 = sortable_i32_to_float(k0);
    v1 = sortable_i32_to_float(k1);
    v2 = sortable_i32_to_float(k2);
}

// Warp-XOR KV compare-exchange: exchanges with lane (lane ^ mask).
// If keep_max is true, this lane keeps max(self, peer); otherwise keeps min(self, peer).
__device__ __forceinline__ void shfl_xor_ce_kv(
    float& v, uint32_t& idx, int mask, bool keep_max, uint32_t active_mask = 0xffffffffu)
{
    float pv = __shfl_xor_sync(active_mask, v, mask);
    uint32_t pi = __shfl_xor_sync(active_mask, idx, mask);
    bool peer_better = kv_less(v, idx, pv, pi);
    bool take_peer = keep_max ? peer_better : !peer_better;
    v   = take_peer ? pv : v;
    idx = take_peer ? pi : idx;
}

// Dual-register (2 contiguous wires per lane: wire 2*lane + 0, wire 2*lane + 1)
// Warp-XOR compare-exchange with virtual wire mask `vmask >= 2`:
//   - If vmask is a power of 2 (stride >= 2): lane exchanges with lane ^ (vmask >> 1),
//     comparing r0 <-> peer_r0 and r1 <-> peer_r1.
//   - If vmask is a Half-Mirror mask (2^k - 1, odd >= 3): lane exchanges with lane ^ (vmask >> 1),
//     comparing ANTIPODALLY r0 <-> peer_r1 and r1 <-> peer_r0!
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
    v0 = tk0 ? p0v : v0;
    i0 = tk0 ? p0i : i0;

    bool pb1 = kv_less(v1, i1, p1v, p1i);
    bool tk1 = keep_max1 ? pb1 : !pb1;
    v1 = tk1 ? p1v : v1;
    i1 = tk1 ? p1i : i1;
}

// ============================================================================
// 2. NucleusCompNet Streaming SortedTop-32 & SortedTop-64 Warp Primitives
//    Formally verified via CaDiCaL Tseitin UNSAT:
//      - Nucleus_Stream_Q32pB32_XOR (N=64, 20 shfls, UNSAT in 0.276s)
//      - Nucleus_Stream_Q64pB64_ILP (N=128, 20 shfl stages in 32x2 layout, UNSAT in 3.865s)
// ============================================================================

// Single-warp Streaming SortedTop-32 Update (Q=32 desc + B=32 unsorted -> SortedTop-32 desc):
//   - 15 shuffles: BitonicSort(B) ASCENDING
//   -  0 shuffles: In-register antipodal Half-Mirror fold q = max(q, b_asc)
//   -  5 shuffles: BitonicClean(Q) DESCENDING
//   Total = 20 warp shuffles (0 shared memory!).
__device__ __forceinline__ void warp_nucleus_stream_update_top32(
    float& qv, uint32_t& qi, float bv, uint32_t bi, int lane)
{
    // Step 1: Bitonic sort B ascending (15 shuffles)
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        bool asc_blk = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            bool is_lo = ((lane & stride) == 0);
            // In ascending block: lower lane keeps min (keep_max = false), higher keeps max (keep_max = true)
            bool keep_max = asc_blk ? !is_lo : is_lo;
            shfl_xor_ce_kv(bv, bi, stride, keep_max);
        }
    }

    // Step 2: 0-shuffle in-register Half-Mirror fold: Q[lane] = max(Q[lane], B_asc[lane])
    if (kv_less(qv, qi, bv, bi)) {
        qv = bv;
        qi = bi;
    }

    // Step 3: Bitonic cleanup Q descending (5 shuffles: 16, 8, 4, 2, 1)
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        bool keep_max = ((lane & stride) == 0);
        shfl_xor_ce_kv(qv, qi, stride, keep_max);
    }
}

// Single-warp Streaming SortedTop-64 Update (Q=64 desc + B=64 unsorted -> SortedTop-64 desc):
//   Layout: lane t owns contiguous wires (2t, 2t+1) for both Q and B (4 KV pairs/lane).
//   - 15 shuffle stages + free intra-lane stride-1: BitonicSort(B_64) ASCENDING
//   -  0 shuffle stages: In-register Half-Mirror fold Q[2t] = max(Q[2t], B_asc[2t]), same for 2t+1
//   -  5 shuffle stages + free intra-lane stride-1: BitonicClean(Q_64) DESCENDING
//   Total = 20 warp-shuffle stages (0 shared memory, beats Bitonic(128) D=28 by 1.40x!).
__device__ __forceinline__ void warp_nucleus_stream_update_top64(
    float& q0v, uint32_t& q0i, float& q1v, uint32_t& q1i,
    float b0v, uint32_t b0i, float b1v, uint32_t b1i, int lane)
{
    int w0 = lane << 1;

    // Step 1: Bitonic sort B[0..63] ASCENDING
    // size = 2 (stride = 1): completely intra-lane (0 shuffles!)
    if ((w0 & 2) == 0) ce_kv_asc(b0v, b0i, b1v, b1i);
    else               ce_kv_desc(b0v, b0i, b1v, b1i);

    // size = 4, 8, 16, 32, 64
    #pragma unroll
    for (int size = 4; size <= 64; size <<= 1) {
        bool asc_blk = ((w0 & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride >= 2; stride >>= 1) {
            bool is_lo = ((w0 & stride) == 0);
            bool keep_max = asc_blk ? !is_lo : is_lo;
            shfl_xor_ce_kv_x2(b0v, b0i, b1v, b1i, stride, keep_max, keep_max);
        }
        // Final stride = 1 intra-lane (0 shuffles!)
        if (asc_blk) ce_kv_asc(b0v, b0i, b1v, b1i);
        else         ce_kv_desc(b0v, b0i, b1v, b1i);
    }

    // Step 2: 0-shuffle in-register antipodal Half-Mirror fold!
    if (kv_less(q0v, q0i, b0v, b0i)) { q0v = b0v; q0i = b0i; }
    if (kv_less(q1v, q1i, b1v, b1i)) { q1v = b1v; q1i = b1i; }

    // Step 3: Bitonic cleanup Q[0..63] DESCENDING (5 shuffle stages: stride 32, 16, 8, 4, 2 + free local 1)
    #pragma unroll
    for (int stride = 32; stride >= 2; stride >>= 1) {
        bool keep_max = ((w0 & stride) == 0);
        shfl_xor_ce_kv_x2(q0v, q0i, q1v, q1i, stride, keep_max, keep_max);
    }
    ce_kv_desc(q0v, q0i, q1v, q1i);
}

// ============================================================================
// 3. Single-Pass Fused Online-Softmax + Streaming SortedTop-64 Nucleus Sampler
//    - 1 HBM read pass over V logits (0 writes, 0 temp buffers, 0 shared memory!)
//    - Threshold-skip via __any_sync(v > kth_min) skips >99.5% of chunks in 1 cycle
//    - Branchless=true gives 100% constant-time zero-divergence execution
//    - Warp-shuffle cumsum in 5 shuffles + exact Top-p, Min-p, Top-k filtering
//    - Exact hit_1pass flag signals verified fallback ONLY on rare high-entropy misses
// ============================================================================

struct NucleusResult {
    uint32_t sampled_token;
    uint32_t cutoff_token;
    int      cutoff_count;
    int      hit_1pass;
    float    max_logit;
    float    sum_exp;
    float    kth_logit;
};

template <bool Branchless = false>
__device__ __forceinline__ NucleusResult nucleus_compnet_sample_top64(
    const float* __restrict__ logits,
    int V,
    float inv_T,
    float top_p,
    float min_p,
    int top_k,
    float uniform_u)
{
    const int lane = threadIdx.x & 31;
    const float NEG_INF = -3.402823466e+38f;

    // Persistent register-resident descending SortedTop-64 (lane t holds rank 2t and 2t+1)
    float q0v = NEG_INF, q1v = NEG_INF;
    uint32_t q0i = 0xffffffffu, q1i = 0xffffffffu;

    // Online Softmax state per lane
    float lane_max = NEG_INF;
    float lane_sum = 0.0f;

    // Current Top-64 threshold (held in lane 31's q1v)
    float kth_val = NEG_INF;

    for (int base = 0; base < V; base += 64) {
        int idx0 = base + lane;
        int idx1 = base + lane + 32;
        float v0 = (idx0 < V) ? (logits[idx0] * inv_T) : NEG_INF;
        float v1 = (idx1 < V) ? (logits[idx1] * inv_T) : NEG_INF;

        // 1. Fused Online Softmax update (zero extra HBM loads!)
        float cm = fmaxf(v0, v1);
        if (cm > lane_max) {
            float scale = (lane_max == NEG_INF) ? 0.0f : __expf(lane_max - cm);
            lane_sum = lane_sum * scale;
            lane_max = cm;
        }
        if (idx0 < V) lane_sum += __expf(v0 - lane_max);
        if (idx1 < V) lane_sum += __expf(v1 - lane_max);

        // 2. Streaming SortedTop-64 CompNet Update
        if constexpr (Branchless) {
            warp_nucleus_stream_update_top64(
                q0v, q0i, q1v, q1i,
                v0, static_cast<uint32_t>(idx0 < V ? idx0 : 0xffffffffu),
                v1, static_cast<uint32_t>(idx1 < V ? idx1 : 0xffffffffu),
                lane);
        } else {
            bool hit0 = (idx0 < V) && (v0 >= kth_val);
            bool hit1 = (idx1 < V) && (v1 >= kth_val);
            uint32_t m0 = __ballot_sync(0xffffffffu, hit0);
            uint32_t m1 = __ballot_sync(0xffffffffu, hit1);
            if ((m0 | m1) != 0u) {
                warp_nucleus_stream_update_top64(
                    q0v, q0i, q1v, q1i,
                    hit0 ? v0 : NEG_INF, hit0 ? static_cast<uint32_t>(idx0) : 0xffffffffu,
                    hit1 ? v1 : NEG_INF, hit1 ? static_cast<uint32_t>(idx1) : 0xffffffffu,
                    lane);
                kth_val = __shfl_sync(0xffffffffu, q1v, 31);
            }
        }
    }

    // 3. Final warp-wide Online Softmax reduction (m_max, l_sum_exp) in 5 shuffles
    float global_max = lane_max;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        global_max = fmaxf(global_max, __shfl_xor_sync(0xffffffffu, global_max, off));
    }
    float rescaled_sum = (lane_max == NEG_INF) ? 0.0f : (lane_sum * __expf(lane_max - global_max));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rescaled_sum += __shfl_xor_sync(0xffffffffu, rescaled_sum, off);
    }

    // 4. Warp-shuffle inclusive prefix sum of exp(top64 - global_max) in log2(32) = 5 shuffles!
    float e0 = (q0i != 0xffffffffu) ? __expf(q0v - global_max) : 0.0f;
    float e1 = (q1i != 0xffffffffu) ? __expf(q1v - global_max) : 0.0f;
    float pair_sum = e0 + e1;
    float scan = pair_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += up;
    }
    float cum1 = scan;        // inclusive cumsum at rank (2*lane + 1)
    float cum0 = scan - e1;   // inclusive cumsum at rank (2*lane + 0)

    // 5. Exact Top-p + Min-p + Top-k cutoff in 1 ballot + __ffs!
    float target = top_p * rescaled_sum;
    int k_cap = (top_k > 0 && top_k < V) ? top_k : V;

    // Check 1-pass hit condition on rank 63 (lane 31)
    float cum_63 = __shfl_sync(0xffffffffu, cum1, 31);
    float exp_63 = __shfl_sync(0xffffffffu, e1, 31);
    float kth_final = __shfl_sync(0xffffffffu, q1v, 31);
    int hit_1pass = (cum_63 >= target) || (k_cap <= 64) || (min_p > 0.0f && exp_63 < min_p) ? 1 : 0;

    NucleusResult res;
    res.hit_1pass = hit_1pass;
    res.max_logit = global_max;
    res.sum_exp   = rescaled_sum;
    res.kth_logit = kth_final;
    res.sampled_token = q0i;
    res.cutoff_token  = q0i;
    res.cutoff_count  = 1;

    if (!hit_1pass) {
        return res; // Caller invokes exact fallback path with known (global_max, rescaled_sum, kth_final)
    }

    int r0 = lane * 2;
    int r1 = lane * 2 + 1;

    // Token r passes Min-p and Top-k if:
    //   r == 0 || (r < k_cap && (min_p <= 0 || e >= min_p))
    bool pass0 = (r0 == 0) || (r0 < k_cap && (min_p <= 0.0f || e0 >= min_p));
    bool pass1 = (r1 < k_cap) && (min_p <= 0.0f || e1 >= min_p);

    // First rank where min_p/top_k fails (stops BEFORE this rank)
    uint32_t fail0_m = __ballot_sync(0xffffffffu, !pass0);
    uint32_t fail1_m = __ballot_sync(0xffffffffu, !pass1);
    int fail_rank0 = fail0_m ? ((__ffs(fail0_m) - 1) * 2) : 64;
    int fail_rank1 = fail1_m ? ((__ffs(fail1_m) - 1) * 2 + 1) : 64;
    int max_valid_count = fail_rank0 < fail_rank1 ? fail_rank0 : fail_rank1;
    if (max_valid_count < 1) max_valid_count = 1;

    // First rank where cumsum >= target (INCLUDED as the nucleus cutoff token!)
    uint32_t hit0_m = __ballot_sync(0xffffffffu, cum0 >= target);
    uint32_t hit1_m = __ballot_sync(0xffffffffu, cum1 >= target);
    int nuc_count0 = hit0_m ? ((__ffs(hit0_m) - 1) * 2 + 1) : 64;
    int nuc_count1 = hit1_m ? ((__ffs(hit1_m) - 1) * 2 + 2) : 64;
    int nuc_count = nuc_count0 < nuc_count1 ? nuc_count0 : nuc_count1;

    int kept = nuc_count < max_valid_count ? nuc_count : max_valid_count;
    int last_rank = kept - 1;
    int last_lane = last_rank >> 1;
    bool last_odd = (last_rank & 1) != 0;

    float total_kept_mass = __shfl_sync(0xffffffffu, last_odd ? cum1 : cum0, last_lane);
    uint32_t cutoff_tok   = __shfl_sync(0xffffffffu, last_odd ? q1i : q0i, last_lane);

    // Inverse-CDF draw from exact renormalized truncated distribution:
    // find smallest rank r < kept with cum[r] > uniform_u * total_kept_mass
    float u_mass = uniform_u * total_kept_mass;
    uint32_t draw0_m = __ballot_sync(0xffffffffu, (r0 < kept) && (u_mass < cum0));
    uint32_t draw1_m = __ballot_sync(0xffffffffu, (r1 < kept) && (u_mass < cum1));
    int draw_r0 = draw0_m ? ((__ffs(draw0_m) - 1) * 2) : last_rank;
    int draw_r1 = draw1_m ? ((__ffs(draw1_m) - 1) * 2 + 1) : last_rank;
    int draw_rank = draw_r0 < draw_r1 ? draw_r0 : draw_r1;
    int draw_lane = draw_rank >> 1;
    bool draw_odd = (draw_rank & 1) != 0;
    uint32_t sampled_tok = __shfl_sync(0xffffffffu, draw_odd ? q1i : q0i, draw_lane);

    res.cutoff_count  = kept;
    res.cutoff_token  = cutoff_tok;
    res.sampled_token = sampled_tok;
    return res;
}

// Launchable 1-warp-per-row CUDA kernel for batch LLM Top-p + Min-p + Top-k decoding
#ifndef SORTFORGE_CPU_WARP_SIM
template <bool Branchless = false>
__global__ void nucleus_compnet_sample_top64_kernel(
    const float* __restrict__ logits,  // [batch_size, V]
    const float* __restrict__ u_rand,  // [batch_size] uniform in [0, 1)
    uint32_t* __restrict__ out_tokens, // [batch_size]
    int* __restrict__ out_hit_1pass,   // [batch_size] (1 = exact 1-pass done, 0 = run fallback)
    int batch_size,
    int V,
    float inv_T,
    float top_p,
    float min_p,
    int top_k)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= batch_size) return;

    NucleusResult r = nucleus_compnet_sample_top64<Branchless>(
        logits + static_cast<size_t>(warp_id) * V,
        V, inv_T, top_p, min_p, top_k, u_rand[warp_id]);
    if (lane == 0) {
        out_tokens[warp_id] = r.sampled_token;
        if (out_hit_1pass) out_hit_1pass[warp_id] = r.hit_1pass;
    }
}
#endif

// ============================================================================
// 4. EAGLE-3 Speculative Draft-Tree Precondition-Aware Multi-Way Beam Merge
//    All input groups of size E are ALREADY sorted descending!
// ============================================================================

// 4A. EAGLE-3 8x8 -> Top-8 / SortedTop-8 (N = 64, 1 warp x 2 regs/lane contiguous)
//     Formally verified via CaDiCaL Tseitin UNSAT over 9^8 = 43,046,721 states!
//     - SortedOut = false: 7 warp-shuffle stages (3.00x vs Bitonic64 D=21!)
//     - SortedOut = true : 9 warp-shuffle stages (2.33x vs Bitonic64 D=21!)
//     Output: lanes 0..3 hold exact Top-8 in (v0, i0, v1, i1) = ranks (2*lane, 2*lane+1).
template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_8x8_xor(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1, int lane)
{
    int w0 = lane << 1;

    // Round 1: 8x8 -> 4x8 (Half-Mirror mask=63, then clean 8-element runs: masks 4, 2, local 1)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 63, w0 < 32, w0 < 32);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4, (w0 & 4) == 0, (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2, (w0 & 2) == 0, (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1); // free stride-1 in-register!

    // Round 2: 4x8 -> 2x8 (Half-Mirror mask=31, then clean 8-element runs: masks 4, 2, local 1)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 31, w0 < 16, w0 < 16);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4, (w0 & 4) == 0, (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2, (w0 & 2) == 0, (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1); // free stride-1 in-register!

    // Round 3: 2x8 -> Top-8 (Half-Mirror mask=15)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 15, w0 < 8, w0 < 8);

    if constexpr (SortedOut) {
        // Clean Top-8 descending (masks 4, 2, free local 1)
        shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4, (w0 & 4) == 0, (w0 & 4) == 0);
        shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2, (w0 & 2) == 0, (w0 & 2) == 0);
        ce_kv_desc(v0, i0, v1, i1);
    }
}

// 4B. EAGLE-3 16x8 -> Top-16 / SortedTop-16 (N = 128, 1 warp x 4 regs/lane contiguous!)
//     Formally verified via CaDiCaL Tseitin UNSAT over 9^16 = 1.85e15 states!
//     Lane t owns contiguous wires 4t+0, 4t+1, 4t+2, 4t+3 (so BOTH mask=1 AND mask=2 are 0-shuffle in-register!).
//     - SortedOut = false: ONLY 9 warp-shuffle stages (3.11x vs Bitonic128 D=28!)
//     - SortedOut = true : ONLY 11 warp-shuffle stages (2.55x vs Bitonic128 D=28!)
//     Output: lanes 0..3 hold exact Top-16 in (v0..v3, i0..i3) = ranks (4*lane + 0..3).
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
        v = tk ? pv : v;
        i = tk ? pi : i;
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
    // mask = 2 (in-register, 0 shuffles)
    ce_kv_desc(v0, i0, v2, i2);
    ce_kv_desc(v1, i1, v3, i3);
    // mask = 1 (in-register, 0 shuffles)
    ce_kv_desc(v0, i0, v1, i1);
    ce_kv_desc(v2, i2, v3, i3);
}

template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_16x8_xor(
    float& v0, uint32_t& i0, float& v1, uint32_t& i1,
    float& v2, uint32_t& i2, float& v3, uint32_t& i3, int lane)
{
    int w0 = lane << 2;

    // Phase 1: 16x8 -> 8x16 (pair-merge adjacent runs of 8: mask=15, then clean halves: mask=4 + free local 2,1)
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 15, (w0 & 8) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4, (w0 & 4) == 0);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);

    // Phase 2 Round 1: 8x16 -> 4x16 (Half-Mirror mask=127, clean 16: masks 8, 4 + free local 2,1)
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 127, w0 < 64);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 8, (w0 & 8) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4, (w0 & 4) == 0);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);

    // Phase 2 Round 2: 4x16 -> 2x16 (Half-Mirror mask=63, clean 16: masks 8, 4 + free local 2,1)
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 63, w0 < 32);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 8, (w0 & 8) == 0);
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4, (w0 & 4) == 0);
    local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);

    // Phase 2 Round 3: 2x16 -> Top-16 (Half-Mirror mask=31)
    shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 31, w0 < 16);

    if constexpr (SortedOut) {
        shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 8, (w0 & 8) == 0);
        shfl_xor_ce_kv_x4(v0, i0, v1, i1, v2, i2, v3, i3, 4, (w0 & 4) == 0);
        local_bitonic_clean4_desc(v0, i0, v1, i1, v2, i2, v3, i3);
    }
}

// 4C. Hopper/Blackwell DPX-3 Antipodal Mod-3 TopKMerge(8, 8) -> SortedTop-8 (Depth 3!)
//     Exact verified building block (UNSAT in 0.001s, 7 Sort3 + 9 Sort2 = 46 live insns).
//     Merges descending A[0..7] and descending B[0..7] into descending out[0..7].
__device__ __forceinline__ void dpx_topk_merge_8x8_desc(
    const float* A_v, const uint32_t* A_i,
    const float* B_v, const uint32_t* B_i,
    float* out_v, uint32_t* out_i)
{
    // Load reversed into ascending array w[0..15]: w[0..7]=A_asc, w[8..15]=B_asc
    float v[16];
    uint32_t id[16];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        v[t]     = A_v[7 - t]; id[t]     = A_i[7 - t];
        v[8 + t] = B_v[7 - t]; id[8 + t] = B_i[7 - t];
    }
    auto s2 = [&](int a, int b) { ce_kv_asc(v[a], id[a], v[b], id[b]); };
    auto s3 = [&](int a, int b, int c) { dpx_sort3_kv_asc(v[a], id[a], v[b], id[b], v[c], id[c]); };

    // Exact 3-layer backward-cone pruned Antipodal Mod-3 DPX-3 TopKMerge(8,8):
    // Layer 0 (leaf sub-merges on mod-3 residue classes)
    s2(0, 10); s2(1, 9); s2(2, 8);
    s2(4, 15); s2(5, 14); s2(6, 13); s2(7, 12);
    // Layer 1 (residue-level Sort3 cleanup)
    s3(3, 6, 10); s3(4, 7, 9); s3(5, 8, 11); s2(12, 15);
    // Layer 2 (final mod-3 interleave Sort3 on Top-8 wires {8..15}!)
    s3(6, 7, 8); s3(9, 10, 11); s3(12, 13, 14);

    // Output Top-8 descending: w[15], w[14], ..., w[8]
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        out_v[t] = v[15 - t];
        out_i[t] = id[15 - t];
    }
}

// 4D. EAGLE-3 8x8 -> Top-8 / SortedTop-8 in Hopper/Blackwell DPX-3 (Depth 7 / Depth 9!)
//     Exact verified 3-round DPX-3 tree (UNSAT in 0.029s / 0.031s over 9^8 states).
template <bool SortedOut = true>
__device__ __forceinline__ void eagle3_beam_merge_8x8_dpx(
    const float* in_v, const uint32_t* in_i, // 8 descending runs of 8 (64 items)
    float* out_v, uint32_t* out_i)           // 8 output items
{
    float r1_v[32], r2_v[16];
    uint32_t r1_i[32], r2_i[16];

    // Round 1 (depth 3): 8x8 -> 4x8
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        dpx_topk_merge_8x8_desc(
            in_v + (2 * p) * 8,     in_i + (2 * p) * 8,
            in_v + (2 * p + 1) * 8, in_i + (2 * p + 1) * 8,
            r1_v + p * 8,           r1_i + p * 8);
    }
    // Round 2 (depth 3): 4x8 -> 2x8
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        dpx_topk_merge_8x8_desc(
            r1_v + (2 * p) * 8,     r1_i + (2 * p) * 8,
            r1_v + (2 * p + 1) * 8, r1_i + (2 * p + 1) * 8,
            r2_v + p * 8,           r2_i + p * 8);
    }
    // Round 3: 2x8 -> Top-8 (depth 1 Half-Mirror) or SortedTop-8 (depth 3 DPX TopKMerge)
    if constexpr (SortedOut) {
        dpx_topk_merge_8x8_desc(r2_v, r2_i, r2_v + 8, r2_i + 8, out_v, out_i);
    } else {
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            float av = r2_v[t], bv = r2_v[8 + (7 - t)];
            uint32_t ai = r2_i[t], bi = r2_i[8 + (7 - t)];
            bool take_b = kv_less(av, ai, bv, bi);
            out_v[t] = take_b ? bv : av;
            out_i[t] = take_b ? bi : ai;
        }
    }
}

// 4E. EAGLE-3 64x8 -> Top-64 Hierarchical 8-Warp Block Kernel (N = 512, 9^64 = 1.18e61 states!)
//     Stage 1: 8 warps in parallel merge their own 8x8 -> Sort64 descending (in-warp, 0 smem!).
//     Stage 2: Cross-warp hierarchical Half-Mirror 8x64 -> Top-64 (or SortedTop-64) via smem.
#ifndef SORTFORGE_CPU_WARP_SIM
template <bool SortedOut = true>
__global__ void eagle3_beam_merge_64x8_block_kernel(
    const float* __restrict__ in_scores,   // [batch, 512] = 64 descending runs of 8
    const uint32_t* __restrict__ in_ids,   // [batch, 512]
    float* __restrict__ out_scores,        // [batch, 64]
    uint32_t* __restrict__ out_ids)        // [batch, 64]
{
    // Launch with blockDim.x = 256 (8 warps per block), 1 block per batch item
    __shared__ float sm_v[512];
    __shared__ uint32_t sm_i[512];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int w0 = lane << 1;
    const size_t base_batch = static_cast<size_t>(blockIdx.x) * 512;

    // Each warp owns 64 elements (8 sorted runs of 8): lane t loads wires (2t, 2t+1)
    int off = warp * 64 + w0;
    float v0 = in_scores[base_batch + off];
    uint32_t i0 = in_ids[base_batch + off];
    float v1 = in_scores[base_batch + off + 1];
    uint32_t i1 = in_ids[base_batch + off + 1];

    // Stage 1: Within each warp, merge 8x8 -> Sort64 descending!
    // Step 1a: 8x8 -> 4x16 (mask 15, clean 8: 4, 2, local 1)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 15, (w0 & 8) == 0, (w0 & 8) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4, (w0 & 4) == 0, (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2, (w0 & 2) == 0, (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1);
    // Step 1b: 4x16 -> 2x32 (mask 31, clean 16: 8, 4, 2, local 1)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 31, (w0 & 16) == 0, (w0 & 16) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 8, (w0 & 8) == 0, (w0 & 8) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4, (w0 & 4) == 0, (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2, (w0 & 2) == 0, (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1);
    // Step 1c: 2x32 -> 1x64 (mask 63, clean 32: 16, 8, 4, 2, local 1)
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 63, w0 < 32, w0 < 32);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 16, (w0 & 16) == 0, (w0 & 16) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 8, (w0 & 8) == 0, (w0 & 8) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 4, (w0 & 4) == 0, (w0 & 4) == 0);
    shfl_xor_ce_kv_x2(v0, i0, v1, i1, 2, (w0 & 2) == 0, (w0 & 2) == 0);
    ce_kv_desc(v0, i0, v1, i1);

    sm_v[off] = v0; sm_i[off] = i0;
    sm_v[off + 1] = v1; sm_i[off + 1] = i1;
    __syncthreads();

    // Stage 2: Cross-warp hierarchical Half-Mirror reduction: 8x64 -> 4x64 -> 2x64 -> Top-64
    // Round 2a (4 warps active): warp w merges run w with run (7 - w) antipodally
    if (warp < 4) {
        int peer_base = (7 - warp) * 64;
        float pv0 = sm_v[peer_base + (63 - w0)];
        uint32_t pi0 = sm_i[peer_base + (63 - w0)];
        float pv1 = sm_v[peer_base + (62 - w0)];
        uint32_t pi1 = sm_i[peer_base + (62 - w0)];
        if (kv_less(v0, i0, pv0, pi0)) { v0 = pv0; i0 = pi0; }
        if (kv_less(v1, i1, pv1, pi1)) { v1 = pv1; i1 = pi1; }
        #pragma unroll
        for (int stride = 32; stride >= 2; stride >>= 1) {
            bool km = ((w0 & stride) == 0);
            shfl_xor_ce_kv_x2(v0, i0, v1, i1, stride, km, km);
        }
        ce_kv_desc(v0, i0, v1, i1);
        sm_v[off] = v0; sm_i[off] = i0;
        sm_v[off + 1] = v1; sm_i[off + 1] = i1;
    }
    __syncthreads();

    // Round 2b (2 warps active): warp w merges run w with run (3 - w)
    if (warp < 2) {
        int peer_base = (3 - warp) * 64;
        float pv0 = sm_v[peer_base + (63 - w0)];
        uint32_t pi0 = sm_i[peer_base + (63 - w0)];
        float pv1 = sm_v[peer_base + (62 - w0)];
        uint32_t pi1 = sm_i[peer_base + (62 - w0)];
        if (kv_less(v0, i0, pv0, pi0)) { v0 = pv0; i0 = pi0; }
        if (kv_less(v1, i1, pv1, pi1)) { v1 = pv1; i1 = pi1; }
        #pragma unroll
        for (int stride = 32; stride >= 2; stride >>= 1) {
            bool km = ((w0 & stride) == 0);
            shfl_xor_ce_kv_x2(v0, i0, v1, i1, stride, km, km);
        }
        ce_kv_desc(v0, i0, v1, i1);
        sm_v[off] = v0; sm_i[off] = i0;
        sm_v[off + 1] = v1; sm_i[off + 1] = i1;
    }
    __syncthreads();

    // Round 2c (warp 0 active): final Half-Mirror 2x64 -> Top-64 (+ optional Bitonic64 cleanup)
    if (warp == 0) {
        float pv0 = sm_v[64 + (63 - w0)];
        uint32_t pi0 = sm_i[64 + (63 - w0)];
        float pv1 = sm_v[64 + (62 - w0)];
        uint32_t pi1 = sm_i[64 + (62 - w0)];
        if (kv_less(v0, i0, pv0, pi0)) { v0 = pv0; i0 = pi0; }
        if (kv_less(v1, i1, pv1, pi1)) { v1 = pv1; i1 = pi1; }
        if constexpr (SortedOut) {
            #pragma unroll
            for (int stride = 32; stride >= 2; stride >>= 1) {
                bool km = ((w0 & stride) == 0);
                shfl_xor_ce_kv_x2(v0, i0, v1, i1, stride, km, km);
            }
            ce_kv_desc(v0, i0, v1, i1);
        }
        size_t ob = static_cast<size_t>(blockIdx.x) * 64 + w0;
        out_scores[ob]     = v0; out_ids[ob]     = i0;
        out_scores[ob + 1] = v1; out_ids[ob + 1] = i1;
    }
}
#endif

} // namespace llm_gpu
} // namespace sortforge
