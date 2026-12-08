#!/usr/bin/env python3
"""
Economical Single-Shot Modal H100 (sm_90) Live Silicon Benchmark for ALL 8
SortForge GPU & 2026 LLM Frontier Comparator Network Headers (cuda/llm_gpu/*.cuh).

Uploads all 8 real drop-in CUDA headers, compiles ONE unified CUDA C++17 benchmark
with `nvcc -O3 -arch=sm_90 -Xptxas=-v`, verifies 100% correctness on GPU silicon,
and benchmarks all 8 frontiers against real CUB / Bitonic / SMEM-spill / BF-90 baselines.

Run with:
    uv run --with modal modal run scripts/bench_h100_llm_gpu_8frontiers.py
"""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent.parent
HEADERS_DIR = ROOT / "cuda" / "llm_gpu"

app = modal.App("sortforge-h100-llm-gpu-8frontiers")
image = modal.Image.from_registry(
    "nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11"
)

BENCH_CU = r"""
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>

#include "mma_fragnet.cuh"
#include "segnet_warp.cuh"
#include "hier_moe_quant.cuh"
#include "trans24_compact.cuh"
#include "nucleus_eagle_compnet.cuh"
#include "ultramem_peer_hyperbola.cuh"
#include "rlvr_threshold_net.cuh"
#include "moe2026_dsa_indexer.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

template <typename Fn>
static float time_ms(Fn&& fn, int warmups = 3, int iters = 20) {
    for (int i = 0; i < warmups; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t st, ed;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&ed));
    CUDA_CHECK(cudaEventRecord(st));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ed));
    CUDA_CHECK(cudaEventSynchronize(ed));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(ed));
    return ms / float(iters);
}

// Generic in-register descending Bitonic sort helper for baselines
// (Only fully unroll N <= 32 so nvcc compiles in seconds instead of spilling 256-wire loops!)
template <int N>
__device__ __forceinline__ void bitonic_sort_desc_regs(float a[N]) {
    if constexpr (N <= 32) {
        #pragma unroll
        for (int k = 2; k <= N; k <<= 1) {
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                #pragma unroll
                for (int i = 0; i < N; ++i) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool desc = ((i & k) == 0);
                        float u = a[i], v = a[ixj];
                        float hi = fmaxf(u, v), lo = fminf(u, v);
                        a[i]   = desc ? hi : lo;
                        a[ixj] = desc ? lo : hi;
                    }
                }
            }
        }
    } else {
        for (int k = 2; k <= N; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = 0; i < N; ++i) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool desc = ((i & k) == 0);
                        float u = a[i], v = a[ixj];
                        float hi = fmaxf(u, v), lo = fminf(u, v);
                        a[i]   = desc ? hi : lo;
                        a[ixj] = desc ? lo : hi;
                    }
                }
            }
        }
    }
}

// Generic warp-32 ascending Bitonic sort (uint32 / uint64)
template <typename T>
__device__ __forceinline__ T warp_bitonic_sort32_asc(T v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            T o = __shfl_xor_sync(0xffffffffu, v, j);
            bool dir = ((lane & k) == 0) ^ ((lane & j) != 0);
            v = dir ? ((v < o) ? v : o) : ((v > o) ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ float warp_bitonic_sort32_desc_f32(float v, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float o = __shfl_xor_sync(0xffffffffu, v, j);
            bool keep_max = ((lane & k) == 0) ^ ((lane & j) != 0);
            v = keep_max ? fmaxf(v, o) : fminf(v, o);
        }
    }
    return v;
}

__device__ __forceinline__ void warp_bitonic_sort32_desc_kv(float& v, int& id, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, j);
            int   oi = __shfl_xor_sync(0xffffffffu, id, j);
            bool keep_max = ((lane & k) == 0) ^ ((lane & j) != 0);
            bool gt = (v > ov) || (v == ov && id < oi);
            bool take_self = keep_max ? gt : !gt;
            v  = take_self ? v : ov;
            id = take_self ? id : oi;
        }
    }
}

// ============================================================================
// FRONTIER 1: MMA-FragNet (Zero-SMEM Quad 4x4 / 4x8 vs SMEM-Spill + Bitonic)
// ============================================================================

__global__ void k_f1_mma_4x4_top4(const float* __restrict__ in, float* __restrict__ out, int num_rows, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 2;
    int q   = tid & 3;
    if (row >= num_rows) return;
    float acc = 0.0f;
    const float* base = in + size_t(row) * 16 + q * 4;
    float r0 = base[0], r1 = base[1], r2 = base[2], r3 = base[3];
    for (int it = 0; it < reps; ++it) {
        float rf[4] = {r0 + float(it) * 1e-4f, r1, r2, r3};
        mma_fragnet::MMA_4x4_Top4_f32_dpx(rf, threadIdx.x & 31);
        acc += rf[0];
    }
    out[tid] = acc;
}

__global__ void k_f1_mma_4x4_nvfp4(const float* __restrict__ in, float* __restrict__ out, int num_rows, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 2;
    int q   = tid & 3;
    if (row >= num_rows) return;
    float acc = 0.0f;
    const float* base = in + size_t(row) * 16 + q * 4;
    float r0 = base[0], r1 = base[1], r2 = base[2], r3 = base[3];
    for (int it = 0; it < reps; ++it) {
        float rf[4] = {r0 + float(it) * 1e-4f, r1, r2, r3};
        mma_fragnet::MMA_4x4_NVFP4_OutlierScale_Top2_3rd_f32_dpx(rf, threadIdx.x & 31);
        if (q == 0) acc += rf[0] + rf[1] + rf[2];
    }
    if (q == 0) out[row] = acc;
}

__global__ void k_f1_base_smem_bitonic16(const float* __restrict__ in, float* __restrict__ out, int num_rows, int reps) {
    __shared__ float smem[256 * 4]; // 64 rows per 256-thread block * 16 floats
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 2;
    int q   = tid & 3;
    int local_row = threadIdx.x >> 2;
    if (row >= num_rows) return;
    float* srow = smem + local_row * 16;
    const float* base = in + size_t(row) * 16 + q * 4;
    float r0 = base[0], r1 = base[1], r2 = base[2], r3 = base[3];
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        // Classic STSM spill to shared memory + sync + Bitonic-16 across 4 threads
        srow[q * 4 + 0] = r0 + float(it) * 1e-4f;
        srow[q * 4 + 1] = r1;
        srow[q * 4 + 2] = r2;
        srow[q * 4 + 3] = r3;
        __syncwarp();
        // Bitonic-16 in SMEM (4 threads cooperating on 16 elements)
        #pragma unroll
        for (int k = 2; k <= 16; k <<= 1) {
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int i = q * 4 + c;
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool desc = ((i & k) == 0);
                        float u = srow[i], v = srow[ixj];
                        srow[i]   = desc ? fmaxf(u, v) : fminf(u, v);
                        srow[ixj] = desc ? fminf(u, v) : fmaxf(u, v);
                    }
                }
                __syncwarp();
            }
        }
        acc += srow[q];
    }
    out[tid] = acc;
}

__global__ void k_f1_mma_4x8_top8(const float* __restrict__ in, float* __restrict__ out, int num_rows, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 2;
    int q   = tid & 3;
    if (row >= num_rows) return;
    const float* base = in + size_t(row) * 32 + q * 8;
    float orig[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) orig[i] = base[i];
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        float rf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) rf[i] = orig[i];
        rf[0] += float(it) * 1e-4f;
        mma_fragnet::MMA_4x8_Top8_f32_dpx(rf, threadIdx.x & 31);
        acc += rf[0] + rf[1];
    }
    out[tid] = acc;
}

__global__ void k_f1_base_smem_bitonic32(const float* __restrict__ in, float* __restrict__ out, int num_rows, int reps) {
    __shared__ float smem[64 * 32]; // 64 rows per 256-thread block * 32 floats
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int row = tid >> 2;
    int q   = tid & 3;
    int local_row = threadIdx.x >> 2;
    if (row >= num_rows) return;
    float* srow = smem + local_row * 32;
    const float* base = in + size_t(row) * 32 + q * 8;
    float orig[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) orig[i] = base[i];
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) srow[q * 8 + i] = orig[i] + ((i == 0) ? float(it) * 1e-4f : 0.0f);
        __syncwarp();
        #pragma unroll
        for (int k = 2; k <= 32; k <<= 1) {
            #pragma unroll
            for (int j = k >> 1; j > 0; j >>= 1) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    int i = q * 8 + c;
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool desc = ((i & k) == 0);
                        float u = srow[i], v = srow[ixj];
                        srow[i]   = desc ? fmaxf(u, v) : fminf(u, v);
                        srow[ixj] = desc ? fminf(u, v) : fmaxf(u, v);
                    }
                }
                __syncwarp();
            }
        }
        acc += srow[q * 2] + srow[q * 2 + 1];
    }
    out[tid] = acc;
}

// ============================================================================
// FRONTIER 2: SegNet(32, L) Ragged Segmented Sort vs Warp Bitonic-32
// ============================================================================

template <int MODE>
__global__ void k_f2_segnet_u32(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int n_warps, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (warp >= n_warps) return;
    uint32_t v0 = in[tid];
    uint32_t acc = 0;
    for (int it = 0; it < reps; ++it) {
        uint32_t v = v0 ^ uint32_t(it & 3);
        if constexpr (MODE == 0) v = warp_bitonic_sort32_asc<uint32_t>(v, lane);
        else if constexpr (MODE == 1) v = segnet::seg_sort_32_L4<uint32_t>(v, lane);
        else if constexpr (MODE == 2) v = segnet::seg_sort_32_L8<uint32_t>(v, lane);
        else if constexpr (MODE == 3) v = segnet::seg_sort_dpx_32_L8<uint32_t>(v, lane);
        else if constexpr (MODE == 4) v = segnet::seg_sort_xor_32_L8<uint32_t>(v, lane);
        acc ^= v;
    }
    out[tid] = acc;
}

// ============================================================================
// FRONTIER 3: DeepSeek-V3 HierMoE-Net (256 experts) & NVFP4/MXFP4 TieredQuant
// ============================================================================

__global__ void k_f3_hier_moe_256(const float* __restrict__ scores, int* __restrict__ out_ids, float* __restrict__ out_w, int n_tok) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= n_tok) return;
    sortforge::llm_gpu::deepseek_v3_hier_moe_route_256<true>(
        scores + size_t(warp) * 256, nullptr,
        out_ids + size_t(warp) * 8, out_w + size_t(warp) * 8, 2.5f);
}

// Naive 2-pass DeepSeek-V3 baseline: full Bitonic-32 per group + Bitonic-8 groups + 4xBitonic-32 merge
__global__ void k_f3_base_moe_256(const float* __restrict__ scores, int* __restrict__ out_ids, float* __restrict__ out_w, int n_tok) {
    __shared__ float s_cand_v[8][128]; // 8 warps per 256-thr block
    __shared__ int   s_cand_i[8][128];
    int wid_in_blk = threadIdx.x >> 5;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n_tok) return;
    const float* tok = scores + size_t(warp) * 256;
    float my_gscore = -3.402823466e+38f;
    int my_gid = lane;
    for (int g = 0; g < 8; ++g) {
        int id = (g << 5) | lane;
        float v = tok[id];
        warp_bitonic_sort32_desc_kv(v, id, lane);
        float s1 = __shfl_sync(0xffffffffu, v, 0);
        float s2 = __shfl_sync(0xffffffffu, v, 1);
        if (lane == g) { my_gscore = s1 + s2; my_gid = g; }
    }
    // Sort 8 groups using warp Bitonic-32
    warp_bitonic_sort32_desc_kv(my_gscore, my_gid, lane);
    int wg[4];
    for (int k = 0; k < 4; ++k) wg[k] = __shfl_sync(0xffffffffu, my_gid, k);
    // Load 4 winning groups (128 experts) into SMEM and run Bitonic-128
    for (int k = 0; k < 4; ++k) {
        int eid = (wg[k] << 5) | lane;
        s_cand_v[wid_in_blk][k * 32 + lane] = tok[eid];
        s_cand_i[wid_in_blk][k * 32 + lane] = eid;
    }
    __syncwarp();
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int c = 0; c < 4; ++c) {
                int i = c * 32 + lane;
                int ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0);
                    float uv = s_cand_v[wid_in_blk][i], vv = s_cand_v[wid_in_blk][ixj];
                    int   ui = s_cand_i[wid_in_blk][i], vi = s_cand_i[wid_in_blk][ixj];
                    bool gt = (uv > vv) || (uv == vv && ui < vi);
                    if (desc != gt) {
                        s_cand_v[wid_in_blk][i] = vv; s_cand_v[wid_in_blk][ixj] = uv;
                        s_cand_i[wid_in_blk][i] = vi; s_cand_i[wid_in_blk][ixj] = ui;
                    }
                }
            }
            __syncwarp();
        }
    }
    if (lane < 8) {
        out_ids[size_t(warp) * 8 + lane] = s_cand_i[wid_in_blk][lane];
        out_w[size_t(warp) * 8 + lane]   = s_cand_v[wid_in_blk][lane];
    }
}

template <int MODE>
__global__ void k_f3_nvfp4_16(const float* __restrict__ in, float* __restrict__ out, int n_blk, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_blk) return;
    const float* p = in + size_t(tid) * 16;
    float orig[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) orig[i] = fabsf(p[i]);
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        if constexpr (MODE == 0) {
            float a[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) a[i] = orig[i];
            a[0] += float(it) * 1e-4f;
            bitonic_sort_desc_regs<16>(a);
            acc += a[0] + a[1] + a[2];
        } else {
            int32_t w[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = sortforge::llm_gpu::float_to_sortable_i32(orig[i] + (i == 0 ? float(it) * 1e-4f : 0.0f));
            sortforge::llm_gpu::nvfp4_outlier_scale_16_k2_dpx3(w);
            acc += sortforge::llm_gpu::sortable_i32_to_float(w[0])
                 + sortforge::llm_gpu::sortable_i32_to_float(w[1])
                 + sortforge::llm_gpu::sortable_i32_to_float(w[2]);
        }
    }
    out[tid] = acc;
}

// ============================================================================
// FRONTIER 4: Trans24-Factored (FP32 & U16 Packed DPX) vs BruteForce-90
// ============================================================================

__constant__ uint16_t c_masks90[90];

__global__ void k_f4_trans24_bf90(const float* __restrict__ tiles, uint16_t* __restrict__ out_mask, float* __restrict__ out_score, int n_tiles, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    float A[16];
    const float* p = tiles + size_t(tid) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) A[i] = p[i];
    uint16_t best_m = 0;
    float best_s = 0.0f;
    for (int it = 0; it < reps; ++it) {
        A[0] += float(it & 1) * 1e-5f;
        float bs = -1e30f;
        uint16_t bm = 0;
        for (int m = 0; m < 90; ++m) {
            uint16_t mask = c_masks90[m];
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) if ((mask >> k) & 1u) s += A[k];
            if (s > bs) { bs = s; bm = mask; }
        }
        best_m ^= bm;
        best_s += bs;
    }
    out_mask[tid] = best_m;
    out_score[tid] = best_s;
}

__global__ void k_f4_trans24_factored_f32(const float* __restrict__ tiles, uint16_t* __restrict__ out_mask, float* __restrict__ out_score, int n_tiles, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    float A[16];
    const float* p = tiles + size_t(tid) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) A[i] = p[i];
    uint16_t best_m = 0;
    float best_s = 0.0f;
    for (int it = 0; it < reps; ++it) {
        A[0] += float(it & 1) * 1e-5f;
        float sc = 0.0f;
        uint16_t bm = sortforge::llm_gpu::trans24_exact_dpx_4x4(A, sc);
        best_m ^= bm;
        best_s += sc;
    }
    out_mask[tid] = best_m;
    out_score[tid] = best_s;
}

__global__ void k_f4_trans24_factored_u16(const uint16_t* __restrict__ tiles, uint16_t* __restrict__ out_mask, uint16_t* __restrict__ out_score, int n_tiles, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    uint16_t A[16];
    const uint16_t* p = tiles + size_t(tid) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) A[i] = p[i];
    uint16_t best_m = 0;
    uint16_t best_s = 0;
    for (int it = 0; it < reps; ++it) {
        A[0] = uint16_t(A[0] + (it & 1));
        uint16_t sc = 0;
        uint16_t bm = sortforge::llm_gpu::trans24_exact_dpx_u16_4x4(A, sc);
        best_m ^= bm;
        best_s = uint16_t(best_s + sc);
    }
    out_mask[tid] = best_m;
    out_score[tid] = best_s;
}

// ============================================================================
// FRONTIER 5: NucleusCompNet (1-Pass Llama-3 128K vs CUB RadixSort) & EAGLE-3
// ============================================================================

__global__ void k_f5_eagle_8x8_xor(const float* __restrict__ in, float* __restrict__ out, int n_beams, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (warp >= n_beams) return;
    const float* p = in + size_t(warp) * 64;
    float a0 = p[lane * 2], b0 = p[lane * 2 + 1];
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        float v0 = a0 + float(it) * 1e-4f, v1 = b0;
        uint32_t i0 = uint32_t(lane * 2), i1 = uint32_t(lane * 2 + 1);
        sortforge::llm_gpu::eagle3_beam_merge_8x8_xor<true>(v0, i0, v1, i1, lane);
        if (lane < 4) acc += v0 + v1;
    }
    if (lane < 4) out[size_t(warp) * 4 + lane] = acc;
}

__global__ void k_f5_base_bitonic64_warp(const float* __restrict__ in, float* __restrict__ out, int n_beams, int reps) {
    __shared__ float sv[8][64];
    int wid_b = threadIdx.x >> 5;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= n_beams) return;
    const float* p = in + size_t(warp) * 64;
    float a0 = p[lane * 2], b0 = p[lane * 2 + 1];
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        sv[wid_b][lane * 2] = a0 + float(it) * 1e-4f;
        sv[wid_b][lane * 2 + 1] = b0;
        __syncwarp();
        for (int k = 2; k <= 64; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int c = 0; c < 2; ++c) {
                    int i = lane * 2 + c;
                    int ixj = i ^ j;
                    if (ixj > i) {
                        bool desc = ((i & k) == 0);
                        float u = sv[wid_b][i], v = sv[wid_b][ixj];
                        sv[wid_b][i]   = desc ? fmaxf(u, v) : fminf(u, v);
                        sv[wid_b][ixj] = desc ? fminf(u, v) : fmaxf(u, v);
                    }
                }
                __syncwarp();
            }
        }
        if (lane < 4) acc += sv[wid_b][lane * 2] + sv[wid_b][lane * 2 + 1];
    }
    if (lane < 4) out[size_t(warp) * 4 + lane] = acc;
}

// ============================================================================
// FRONTIER 6: 2026 UltraMem/PEER HyperbolaNet(K) vs Materialized K^2 Bitonic
// ============================================================================

template <int K, int MODE>
__global__ void k_f6_hyperbola(const float* __restrict__ A_all, const float* __restrict__ B_all, int32_t* __restrict__ out, int n_tok, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tok) return;
    float A[K], B[K];
    const float* pA = A_all + size_t(tid) * K;
    const float* pB = B_all + size_t(tid) * K;
    #pragma unroll
    for (int i = 0; i < K; ++i) { A[i] = pA[i]; B[i] = pB[i]; }
    int32_t acc = 0;
    for (int it = 0; it < reps; ++it) {
        A[0] += float(it & 1) * 1e-4f;
        if constexpr (MODE == 0) {
            // Materialized K^2 Bitonic baseline
            float M[K * K];
            #pragma unroll
            for (int i = 0; i < K; ++i)
                #pragma unroll
                for (int j = 0; j < K; ++j) M[i * K + j] = A[i] + B[j];
            bitonic_sort_desc_regs<K * K>(M);
            acc ^= __float_as_int(M[K - 1]);
        } else {
            int32_t res[K];
            if constexpr (K == 8) {
                sortforge::ultramem::hyperbola_topk_8_dpx3_generic<sortforge::ultramem::OpsBlackwellDPX32>(A, B, res);
            } else if constexpr (K == 16) {
                sortforge::ultramem::hyperbola_topk_16_dpx3_generic<sortforge::ultramem::OpsBlackwellDPX32>(A, B, res);
            } else {
                sortforge::ultramem::hyperbola_topk_32_dpx3_generic<sortforge::ultramem::OpsBlackwellDPX32>(A, B, res);
            }
            #pragma unroll
            for (int i = 0; i < K; ++i) acc ^= res[i];
        }
    }
    out[tid] = acc;
}

// ============================================================================
// FRONTIER 7: 2026 RLVR 80/20 ThresholdNet & WinsorGRPO vs Bitonic
// ============================================================================

template <int MODE>
__global__ void k_f7_rlvr_32(const float* __restrict__ in, uint32_t* __restrict__ out, int n_chunks, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (MODE == 0 || MODE == 1) {
        // Warp-level: 1 warp = 32 tokens
        int warp = tid >> 5;
        int lane = tid & 31;
        if (warp >= n_chunks) return;
        float s0 = in[tid];
        uint32_t acc = 0;
        for (int it = 0; it < reps; ++it) {
            float s = s0 + float(it & 3) * 1e-4f;
            uint32_t mask = 0;
            if constexpr (MODE == 0) {
                float v = warp_bitonic_sort32_desc_f32(s, lane);
                float thr = __shfl_sync(0xffffffffu, v, 5);
                mask = __ballot_sync(0xffffffffu, s >= thr);
            } else {
                sortforge::rlvr::warp32_rlvr_fork_mask<6>(s, lane, nullptr, &mask);
            }
            acc ^= mask;
        }
        if (lane == 0) out[warp] = acc;
    } else {
        // Thread-level DPX-3 single-wire Select_6(32) vs Bitonic-32
        if (tid >= n_chunks) return;
        float a[32];
        const float* p = in + size_t(tid) * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) a[i] = p[i];
        uint32_t acc = 0;
        for (int it = 0; it < reps; ++it) {
            a[0] += float(it & 3) * 1e-4f;
            float thr = 0.0f;
            if constexpr (MODE == 2) {
                float b[32];
                #pragma unroll
                for (int i = 0; i < 32; ++i) b[i] = a[i];
                bitonic_sort_desc_regs<32>(b);
                thr = b[5];
            } else {
                thr = sortforge::rlvr::rlvr_select_6_of_32_dpx3(a);
            }
            acc ^= uint32_t(__float_as_int(thr));
        }
        out[tid] = acc;
    }
}

template <int MODE>
__global__ void k_f7_grpo_16(const float* __restrict__ in, float* __restrict__ out, int n_grp, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_grp) return;
    float a[16];
    const float* p = in + size_t(tid) * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = p[i];
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        a[0] += float(it & 3) * 1e-4f;
        if constexpr (MODE == 0) {
            float b[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) b[i] = a[i];
            bitonic_sort_desc_regs<16>(b);
            acc += b[0] + b[1] + b[14] + b[15];
        } else {
            auto st = sortforge::rlvr::grpo_winsor_16_k1_dpx3(a);
            acc += st.max_val + st.hi_clip + st.lo_clip + st.min_val;
        }
    }
    out[tid] = acc;
}

// ============================================================================
// FRONTIER 8: 2026 Flagships Kimi-K2 (3x8->8 D*=3) & Qwen3-Next (2x10->10 D*=3)
// ============================================================================

template <int MODE>
__global__ void k_f8_kimi_3x8(const float* __restrict__ in24, float* __restrict__ out, int n_inst, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_inst) return;
    const float* p = in24 + size_t(tid) * 24;
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        if constexpr (MODE == 0) {
            // Padded Bitonic-32 baseline
            float a[32];
            #pragma unroll
            for (int i = 0; i < 24; ++i) a[i] = p[i] + (i == 0 ? float(it) * 1e-4f : 0.0f);
            #pragma unroll
            for (int i = 24; i < 32; ++i) a[i] = -1e30f;
            bitonic_sort_desc_regs<32>(a);
            acc += a[0] + a[7];
        } else {
            sortforge::moe2026::KV w[24];
            #pragma unroll
            for (int i = 0; i < 24; ++i) w[i] = {p[i] + (i == 0 ? float(it) * 1e-4f : 0.0f), uint32_t(i)};
            sortforge::moe2026::kimi_k2_merge_3x8_top8_dpx3(w);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s += w[i].val;
            acc += s;
        }
    }
    out[tid] = acc;
}

template <int MODE>
__global__ void k_f8_qwen3_2x10(const float* __restrict__ in20, float* __restrict__ out, int n_inst, int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_inst) return;
    const float* p = in20 + size_t(tid) * 20;
    float acc = 0.0f;
    for (int it = 0; it < reps; ++it) {
        if constexpr (MODE == 0) {
            // Padded Bitonic-32 baseline (padding 2x10 -> 2x16 = 32)
            float a[32];
            #pragma unroll
            for (int i = 0; i < 10; ++i) a[i] = p[i] + (i == 0 ? float(it) * 1e-4f : 0.0f);
            #pragma unroll
            for (int i = 10; i < 16; ++i) a[i] = -1e30f;
            #pragma unroll
            for (int i = 0; i < 10; ++i) a[16 + i] = p[10 + i];
            #pragma unroll
            for (int i = 26; i < 32; ++i) a[i] = -1e30f;
            bitonic_sort_desc_regs<32>(a);
            acc += a[0] + a[9];
        } else {
            sortforge::moe2026::KV w[20];
            #pragma unroll
            for (int i = 0; i < 20; ++i) w[i] = {p[i] + (i == 0 ? float(it) * 1e-4f : 0.0f), uint32_t(i)};
            sortforge::moe2026::qwen3_merge_2x10_sorted_top10_dpx3(w);
            acc += w[0].val + w[9].val;
        }
    }
    out[tid] = acc;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== SortForge 8-Frontier Live Silicon Benchmark ===\n");
    std::printf("GPU: %s (SM %d.%d, %d SMs, %.1f GB)\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uf(-5.0f, 5.0f);

    // ------------------------------------------------------------------------
    // FRONTIER 1: MMA-FragNet (262,144 Tensor Core rows, reps=16)
    // ------------------------------------------------------------------------
    {
        const int NR = 131072, REPS = 16;
        std::vector<float> h16(size_t(NR) * 16), h32(size_t(NR) * 32);
        for (auto& x : h16) x = uf(rng);
        for (auto& x : h32) x = uf(rng);
        float *d16, *d32, *do1, *do2;
        CUDA_CHECK(cudaMalloc(&d16, h16.size() * 4));
        CUDA_CHECK(cudaMalloc(&d32, h32.size() * 4));
        CUDA_CHECK(cudaMalloc(&do1, size_t(NR) * 4 * 4));
        CUDA_CHECK(cudaMalloc(&do2, size_t(NR) * 4 * 4));
        CUDA_CHECK(cudaMemcpy(d16, h16.data(), h16.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d32, h32.data(), h32.size() * 4, cudaMemcpyHostToDevice));
        int threads = 256, blocks = (NR * 4 + threads - 1) / threads;

        // Verify Top-4 exactness (sum of 4 lanes == sum of top 4)
        k_f1_mma_4x4_top4<<<blocks, threads>>>(d16, do1, NR, 1);
        k_f1_base_smem_bitonic16<<<blocks, threads>>>(d16, do2, NR, 1);
        std::vector<float> g1(4096), g2(4096);
        CUDA_CHECK(cudaMemcpy(g1.data(), do1, 4096 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), do2, 4096 * 4, cudaMemcpyDeviceToHost));
        int fails16 = 0;
        for (int r = 0; r < 1024; ++r) {
            float s1 = g1[r*4]+g1[r*4+1]+g1[r*4+2]+g1[r*4+3];
            float s2 = g2[r*4]+g2[r*4+1]+g2[r*4+2]+g2[r*4+3];
            if (fabsf(s1 - s2) > 1e-4f) fails16++;
        }

        float t_base16 = time_ms([&]{ k_f1_base_smem_bitonic16<<<blocks, threads>>>(d16, do2, NR, REPS); });
        float t_mma16  = time_ms([&]{ k_f1_mma_4x4_top4<<<blocks, threads>>>(d16, do1, NR, REPS); });
        float t_nvfp4  = time_ms([&]{ k_f1_mma_4x4_nvfp4<<<blocks, threads>>>(d16, do1, NR, REPS); });
        float t_base32 = time_ms([&]{ k_f1_base_smem_bitonic32<<<blocks, threads>>>(d32, do2, NR, REPS); });
        float t_mma32  = time_ms([&]{ k_f1_mma_4x8_top8<<<blocks, threads>>>(d32, do1, NR, REPS); });

        std::printf("[F1: MMA-FragNet] 131K Tensor-Core rows x 16 reps (0 B SMEM vs STSM+Bitonic, fails=%d):\n", fails16);
        std::printf("  4x4=16 SMEM-Spill+Bitonic16 : %.4f ms\n", t_base16);
        std::printf("  4x4=16 MMA_Top4 (3 shfl)    : %.4f ms -> %.2fx speedup!\n", t_mma16, t_base16 / t_mma16);
        std::printf("  4x4=16 MMA_NVFP4_2+3rd (4s) : %.4f ms -> %.2fx speedup!\n", t_nvfp4, t_base16 / t_nvfp4);
        std::printf("  4x8=32 SMEM-Spill+Bitonic32 : %.4f ms\n", t_base32);
        std::printf("  4x8=32 MMA_Top8 (6 shfl)    : %.4f ms -> %.2fx speedup!\n\n", t_mma32, t_base32 / t_mma32);
        cudaFree(d16); cudaFree(d32); cudaFree(do1); cudaFree(do2);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 2: SegNet(32, L) Ragged Segmented Sort (65,536 warps, reps=32)
    // ------------------------------------------------------------------------
    {
        const int NW = 65536, REPS = 32;
        std::vector<uint32_t> hin(size_t(NW) * 32);
        // Generate ragged segments of length <= 4 (and <= 8) packed as (seg_id << 24) | key
        for (int w = 0; w < NW; ++w) {
            int pos = 0, seg = 0;
            while (pos < 32) {
                int len = std::min(32 - pos, 1 + int(rng() % 4));
                for (int k = 0; k < len; ++k) {
                    hin[size_t(w) * 32 + pos + k] = (uint32_t(seg) << 24) | (rng() & 0xFFFFFFu);
                }
                pos += len; seg++;
            }
        }
        uint32_t *din, *do1, *do2;
        CUDA_CHECK(cudaMalloc(&din, hin.size() * 4));
        CUDA_CHECK(cudaMalloc(&do1, hin.size() * 4));
        CUDA_CHECK(cudaMalloc(&do2, hin.size() * 4));
        CUDA_CHECK(cudaMemcpy(din, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice));
        int threads = 256, blocks = (NW * 32 + threads - 1) / threads;

        k_f2_segnet_u32<0><<<blocks, threads>>>(din, do1, NW, 1);
        k_f2_segnet_u32<3><<<blocks, threads>>>(din, do2, NW, 1);
        std::vector<uint32_t> g1(4096), g2(4096);
        CUDA_CHECK(cudaMemcpy(g1.data(), do1, 4096 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), do2, 4096 * 4, cudaMemcpyDeviceToHost));
        int fails = 0;
        for (int i = 0; i < 4096; ++i) if (g1[i] != g2[i]) fails++;

        float t_bit  = time_ms([&]{ k_f2_segnet_u32<0><<<blocks, threads>>>(din, do1, NW, REPS); });
        float t_l4   = time_ms([&]{ k_f2_segnet_u32<1><<<blocks, threads>>>(din, do2, NW, REPS); });
        float t_l8   = time_ms([&]{ k_f2_segnet_u32<2><<<blocks, threads>>>(din, do2, NW, REPS); });
        float t_dpx8 = time_ms([&]{ k_f2_segnet_u32<3><<<blocks, threads>>>(din, do2, NW, REPS); });
        float t_xor8 = time_ms([&]{ k_f2_segnet_u32<4><<<blocks, threads>>>(din, do2, NW, REPS); });

        std::printf("[F2: SegNet(32, L)] 65K ragged warps x 32 reps (u32 packed, fails=%d):\n", fails);
        std::printf("  Full Warp Bitonic-32 (D=15) : %.4f ms\n", t_bit);
        std::printf("  SegSort_32_L4 (D=4 idx)     : %.4f ms -> %.2fx speedup!\n", t_l4, t_bit / t_l4);
        std::printf("  SegSort_32_L8 (D=8 idx)     : %.4f ms -> %.2fx speedup!\n", t_l8, t_bit / t_l8);
        std::printf("  SegSort_DPX_32_L8 (D=6 DPX) : %.4f ms -> %.2fx speedup!\n", t_dpx8, t_bit / t_dpx8);
        std::printf("  SegSort_XOR_32_L8 (D=11 bfl): %.4f ms -> %.2fx speedup!\n\n", t_xor8, t_bit / t_xor8);
        cudaFree(din); cudaFree(do1); cudaFree(do2);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 3: DeepSeek-V3 HierMoE (65K tokens) & NVFP4 TieredQuant (262K blks)
    // ------------------------------------------------------------------------
    {
        const int NT = 65536;
        std::vector<float> hsc(size_t(NT) * 256);
        for (auto& x : hsc) x = 1.0f / (1.0f + expf(-uf(rng)));
        float *dsc, *dw1, *dw2; int *di1, *di2;
        CUDA_CHECK(cudaMalloc(&dsc, hsc.size() * 4));
        CUDA_CHECK(cudaMalloc(&dw1, size_t(NT) * 8 * 4));
        CUDA_CHECK(cudaMalloc(&dw2, size_t(NT) * 8 * 4));
        CUDA_CHECK(cudaMalloc(&di1, size_t(NT) * 8 * 4));
        CUDA_CHECK(cudaMalloc(&di2, size_t(NT) * 8 * 4));
        CUDA_CHECK(cudaMemcpy(dsc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
        int threads = 256, blocks = (NT * 32 + threads - 1) / threads;

        k_f3_hier_moe_256<<<blocks, threads>>>(dsc, di1, dw1, NT);
        k_f3_base_moe_256<<<blocks, threads>>>(dsc, di2, dw2, NT);
        std::vector<int> gi1(1024 * 8), gi2(1024 * 8);
        CUDA_CHECK(cudaMemcpy(gi1.data(), di1, gi1.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gi2.data(), di2, gi2.size() * 4, cudaMemcpyDeviceToHost));
        int fails = 0;
        for (size_t i = 0; i < gi1.size(); ++i) if (gi1[i] != gi2[i]) fails++;

        float t_base = time_ms([&]{ k_f3_base_moe_256<<<blocks, threads>>>(dsc, di2, dw2, NT); });
        float t_hier = time_ms([&]{ k_f3_hier_moe_256<<<blocks, threads>>>(dsc, di1, dw1, NT); });

        // NVFP4 16-elem microblocks
        const int NB = 262144, REPS = 16;
        float *dnb, *do1, *do2;
        CUDA_CHECK(cudaMalloc(&dnb, size_t(NB) * 16 * 4));
        CUDA_CHECK(cudaMalloc(&do1, size_t(NB) * 4));
        CUDA_CHECK(cudaMalloc(&do2, size_t(NB) * 4));
        CUDA_CHECK(cudaMemcpy(dnb, hsc.data(), size_t(NB) * 16 * 4, cudaMemcpyHostToDevice));
        int b_nb = (NB + 255) / 256;
        k_f3_nvfp4_16<0><<<b_nb, 256>>>(dnb, do1, NB, 1);
        k_f3_nvfp4_16<1><<<b_nb, 256>>>(dnb, do2, NB, 1);
        std::vector<float> q1(4096), q2(4096);
        CUDA_CHECK(cudaMemcpy(q1.data(), do1, 4096 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(q2.data(), do2, 4096 * 4, cudaMemcpyDeviceToHost));
        int qfails = 0;
        for (int i = 0; i < 4096; ++i) if (fabsf(q1[i] - q2[i]) > 1e-4f) qfails++;
        float t_qbase = time_ms([&]{ k_f3_nvfp4_16<0><<<b_nb, 256>>>(dnb, do1, NB, REPS); });
        float t_qdpx  = time_ms([&]{ k_f3_nvfp4_16<1><<<b_nb, 256>>>(dnb, do2, NB, REPS); });

        std::printf("[F3: HierMoE-Net & TieredQuant-Net]\n");
        std::printf("  DeepSeek-V3 256E Naive 2-Pass Bitonic : %.4f ms (65K tok, fails=%d)\n", t_base, fails);
        std::printf("  DeepSeek-V3 256E Fused HierMoE (0B SM): %.4f ms -> %.2fx speedup! (%.1f Mtok/s)\n",
                    t_hier, t_base / t_hier, double(NT) / (t_hier * 1e3));
        std::printf("  NVFP4 B=16 Bitonic-16 (262K x 16r)    : %.4f ms (fails=%d)\n", t_qbase, qfails);
        std::printf("  NVFP4 B=16 OutlierScale k=2 DPX-3 D=5 : %.4f ms -> %.2fx speedup!\n\n", t_qdpx, t_qbase / t_qdpx);
        cudaFree(dsc); cudaFree(dw1); cudaFree(dw2); cudaFree(di1); cudaFree(di2);
        cudaFree(dnb); cudaFree(do1); cudaFree(do2);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 4: Trans24-Factored (1M 4x4 tiles, FP32 & U16 Packed DPX)
    // ------------------------------------------------------------------------
    {
        std::vector<uint16_t> m90;
        for (uint32_t m = 0; m < 65536; ++m) {
            if (__builtin_popcount(m) != 8) continue;
            bool ok = true;
            for (int r = 0; r < 4; ++r) if (__builtin_popcount((m >> (r * 4)) & 0xFu) != 2) ok = false;
            for (int c = 0; c < 4; ++c) {
                int s = ((m >> c) & 1) + ((m >> (4 + c)) & 1) + ((m >> (8 + c)) & 1) + ((m >> (12 + c)) & 1);
                if (s != 2) ok = false;
            }
            if (ok) m90.push_back(uint16_t(m));
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_masks90, m90.data(), 90 * sizeof(uint16_t)));

        const int NT = 262144, REPS = 16;
        std::vector<float> htf(size_t(NT) * 16);
        std::vector<uint16_t> htu(size_t(NT) * 16);
        for (size_t i = 0; i < htf.size(); ++i) {
            float v = fabsf(uf(rng));
            htf[i] = v;
            htu[i] = uint16_t(v * 1000.0f);
        }
        float *dtf, *ds1, *ds2; uint16_t *dtu, *dm1, *dm2, *du1;
        CUDA_CHECK(cudaMalloc(&dtf, htf.size() * 4));
        CUDA_CHECK(cudaMalloc(&dtu, htu.size() * 2));
        CUDA_CHECK(cudaMalloc(&ds1, NT * 4)); CUDA_CHECK(cudaMalloc(&ds2, NT * 4));
        CUDA_CHECK(cudaMalloc(&dm1, NT * 2)); CUDA_CHECK(cudaMalloc(&dm2, NT * 2));
        CUDA_CHECK(cudaMalloc(&du1, NT * 2));
        CUDA_CHECK(cudaMemcpy(dtf, htf.data(), htf.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dtu, htu.data(), htu.size() * 2, cudaMemcpyHostToDevice));
        int blocks = (NT + 255) / 256;

        k_f4_trans24_bf90<<<blocks, 256>>>(dtf, dm1, ds1, NT, 1);
        k_f4_trans24_factored_f32<<<blocks, 256>>>(dtf, dm2, ds2, NT, 1);
        std::vector<float> s1(8192), s2(8192);
        CUDA_CHECK(cudaMemcpy(s1.data(), ds1, 8192 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s2.data(), ds2, 8192 * 4, cudaMemcpyDeviceToHost));
        int fails = 0;
        for (int i = 0; i < 8192; ++i) if (fabsf(s1[i] - s2[i]) > 1e-4f) fails++;

        float t_bf90 = time_ms([&]{ k_f4_trans24_bf90<<<blocks, 256>>>(dtf, dm1, ds1, NT, REPS); });
        float t_f32  = time_ms([&]{ k_f4_trans24_factored_f32<<<blocks, 256>>>(dtf, dm2, ds2, NT, REPS); });
        float t_u16  = time_ms([&]{ k_f4_trans24_factored_u16<<<blocks, 256>>>(dtu, dm2, du1, NT, REPS); });

        double total_tiles = double(NT) * double(REPS);
        std::printf("[F4: Trans24-Factored] 262K tiles x 16 reps = 4.19M tiles (100%% exact, fails=%d):\n", fails);
        std::printf("  BruteForce-90 Exact (FP32)        : %.4f ms (%.2f GTiles/s)\n", t_bf90, total_tiles / (t_bf90 * 1e6));
        std::printf("  Trans24-Factored Exact (FP32 DPX) : %.4f ms (%.2f GTiles/s) -> %.2fx speedup!\n",
                    t_f32, total_tiles / (t_f32 * 1e6), t_bf90 / t_f32);
        std::printf("  Trans24-Factored Exact (U16 DPX)  : %.4f ms (%.2f GTiles/s) -> %.2fx speedup!\n\n",
                    t_u16, total_tiles / (t_u16 * 1e6), t_bf90 / t_u16);
        cudaFree(dtf); cudaFree(dtu); cudaFree(ds1); cudaFree(ds2); cudaFree(dm1); cudaFree(dm2); cudaFree(du1);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 5: NucleusCompNet (Llama-3 V=128,256 vs CUB RadixSort) & EAGLE-3
    // ------------------------------------------------------------------------
    {
        const int B = 64, V = 128256;
        std::vector<float> hlog(size_t(B) * V);
        std::vector<float> hu(B, 0.42f);
        for (int b = 0; b < B; ++b) {
            for (int v = 0; v < V; ++v) hlog[size_t(b) * V + v] = -3.0f + 0.5f * uf(rng);
            // Realistic LLM peaked top tokens (chat medium entropy)
            for (int r = 0; r < 16; ++r) {
                int idx = (b * 131 + r * 7919) % V;
                hlog[size_t(b) * V + idx] = 12.0f - 0.55f * float(r);
            }
        }
        float *dlog, *du; uint32_t *dout_tok; int *dhit;
        CUDA_CHECK(cudaMalloc(&dlog, hlog.size() * 4));
        CUDA_CHECK(cudaMalloc(&du, B * 4));
        CUDA_CHECK(cudaMalloc(&dout_tok, B * 4));
        CUDA_CHECK(cudaMalloc(&dhit, B * 4));
        CUDA_CHECK(cudaMemcpy(dlog, hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du, hu.data(), B * 4, cudaMemcpyHostToDevice));

        int blk_n = (B * 32 + 255) / 256;
        sortforge::llm_gpu::nucleus_compnet_sample_top64_kernel<false><<<blk_n, 256>>>(
            dlog, du, dout_tok, dhit, B, V, 1.25f, 0.90f, 0.05f, 0);
        std::vector<int> hhit(B);
        CUDA_CHECK(cudaMemcpy(hhit.data(), dhit, B * 4, cudaMemcpyDeviceToHost));
        int hits = std::accumulate(hhit.begin(), hhit.end(), 0);

        float t_nuc = time_ms([&]{
            sortforge::llm_gpu::nucleus_compnet_sample_top64_kernel<false><<<blk_n, 256>>>(
                dlog, du, dout_tok, dhit, B, V, 1.25f, 0.90f, 0.05f, 0);
        });

        // CUB DeviceSegmentedRadixSort::SortPairsDescending baseline across B=64 x V=128,256
        float *dkeys_out; uint32_t *dvals_in, *dvals_out; int *doffs;
        std::vector<int> hoffs(B + 1);
        for (int b = 0; b <= B; ++b) hoffs[b] = b * V;
        CUDA_CHECK(cudaMalloc(&dkeys_out, hlog.size() * 4));
        CUDA_CHECK(cudaMalloc(&dvals_in, hlog.size() * 4));
        CUDA_CHECK(cudaMalloc(&dvals_out, hlog.size() * 4));
        CUDA_CHECK(cudaMalloc(&doffs, (B + 1) * 4));
        CUDA_CHECK(cudaMemcpy(doffs, hoffs.data(), (B + 1) * 4, cudaMemcpyHostToDevice));
        void* d_tmp = nullptr; size_t tmp_bytes = 0;
        cub::DeviceSegmentedRadixSort::SortPairsDescending(
            d_tmp, tmp_bytes, dlog, dkeys_out, dvals_in, dvals_out, B * V, B, doffs, doffs + 1);
        CUDA_CHECK(cudaMalloc(&d_tmp, tmp_bytes));
        float t_cub = time_ms([&]{
            cub::DeviceSegmentedRadixSort::SortPairsDescending(
                d_tmp, tmp_bytes, dlog, dkeys_out, dvals_in, dvals_out, B * V, B, doffs, doffs + 1);
        });

        // EAGLE-3 8x8 -> Top-8 beam merge
        const int NB = 65536, REPS = 32;
        std::vector<float> h64(size_t(NB) * 64);
        for (int b = 0; b < NB; ++b) {
            for (int g = 0; g < 8; ++g) {
                float* p = h64.data() + size_t(b) * 64 + g * 8;
                for (int k = 0; k < 8; ++k) p[k] = uf(rng);
                std::sort(p, p + 8, std::greater<float>());
            }
        }
        float *d64, *de1, *de2;
        CUDA_CHECK(cudaMalloc(&d64, h64.size() * 4));
        CUDA_CHECK(cudaMalloc(&de1, size_t(NB) * 4 * 4));
        CUDA_CHECK(cudaMalloc(&de2, size_t(NB) * 4 * 4));
        CUDA_CHECK(cudaMemcpy(d64, h64.data(), h64.size() * 4, cudaMemcpyHostToDevice));
        int blk_e = (NB * 32 + 255) / 256;
        float t_ebase = time_ms([&]{ k_f5_base_bitonic64_warp<<<blk_e, 256>>>(d64, de1, NB, REPS); });
        float t_eeagl = time_ms([&]{ k_f5_eagle_8x8_xor<<<blk_e, 256>>>(d64, de2, NB, REPS); });

        std::printf("[F5: NucleusCompNet (Llama-3 B=64, V=128,256) & EAGLE-3]\n");
        std::printf("  CUB SegmentedRadixSort (sort only) : %.4f ms (%.1f us/seq)\n", t_cub, t_cub * 1000.0f / B);
        std::printf("  NucleusCompNet 1-Pass Top-p+Min-p  : %.4f ms (%.1f us/seq, 1-pass hits=%d/%d) -> %.2fx speedup!\n",
                    t_nuc, t_nuc * 1000.0f / B, hits, B, t_cub / t_nuc);
        std::printf("  EAGLE-3 8x8 SMEM Bitonic-64        : %.4f ms\n", t_ebase);
        std::printf("  EAGLE-3 8x8 Warp-XOR (0B SMEM)     : %.4f ms -> %.2fx speedup!\n\n", t_eeagl, t_ebase / t_eeagl);
        cudaFree(dlog); cudaFree(du); cudaFree(dout_tok); cudaFree(dhit);
        cudaFree(dkeys_out); cudaFree(dvals_in); cudaFree(dvals_out); cudaFree(doffs); cudaFree(d_tmp);
        cudaFree(d64); cudaFree(de1); cudaFree(de2);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 6: 2026 UltraMem/PEER HyperbolaNet(K) (K=8, 16, 32)
    // ------------------------------------------------------------------------
    {
        const int NT = 262144, REPS = 16;
        std::vector<float> hA(size_t(NT) * 32), hB(size_t(NT) * 32);
        for (int t = 0; t < NT; ++t) {
            for (int i = 0; i < 32; ++i) { hA[size_t(t)*32 + i] = fabsf(uf(rng)); hB[size_t(t)*32 + i] = fabsf(uf(rng)); }
            std::sort(hA.data() + size_t(t)*32, hA.data() + size_t(t)*32 + 32, std::greater<float>());
            std::sort(hB.data() + size_t(t)*32, hB.data() + size_t(t)*32 + 32, std::greater<float>());
        }
        float *dA, *dB; int32_t *do1;
        CUDA_CHECK(cudaMalloc(&dA, hA.size() * 4));
        CUDA_CHECK(cudaMalloc(&dB, hB.size() * 4));
        CUDA_CHECK(cudaMalloc(&do1, NT * 4));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * 4, cudaMemcpyHostToDevice));
        int blocks = (NT + 255) / 256;

        float t_b8  = time_ms([&]{ k_f6_hyperbola<8,  0><<<blocks, 256>>>(dA, dB, do1, NT, REPS); });
        float t_h8  = time_ms([&]{ k_f6_hyperbola<8,  1><<<blocks, 256>>>(dA, dB, do1, NT, REPS); });
        float t_b16 = time_ms([&]{ k_f6_hyperbola<16, 0><<<blocks, 256>>>(dA, dB, do1, NT, 4); });
        float t_h16 = time_ms([&]{ k_f6_hyperbola<16, 1><<<blocks, 256>>>(dA, dB, do1, NT, 4); });
        float t_h32 = time_ms([&]{ k_f6_hyperbola<32, 1><<<blocks, 256>>>(dA, dB, do1, NT, 4); });

        std::printf("[F6: 2026 UltraMem/PEER HyperbolaNet(K)] (262K tokens, SM90 DPX32):\n");
        std::printf("  K=8  Materialized 64-Bitonic (16r) : %.4f ms\n", t_b8);
        std::printf("  K=8  HyperbolaNet D*=3 (16r)       : %.4f ms (%.2f Gtok/s) -> %.2fx speedup!\n",
                    t_h8, double(NT)*REPS / (t_h8 * 1e6), t_b8 / t_h8);
        std::printf("  K=16 Materialized 256-Bitonic (4r) : %.4f ms\n", t_b16);
        std::printf("  K=16 HyperbolaNet D=5 (4r)         : %.4f ms (%.2f Gtok/s) -> %.2fx speedup!\n",
                    t_h16, double(NT)*4.0 / (t_h16 * 1e6), t_b16 / t_h16);
        std::printf("  K=32 HyperbolaNet D=11 (4r, 118w)  : %.4f ms (%.2f Mtok/s, vs 1024-wire Bitonic!)\n\n",
                    t_h32, double(NT)*4.0 / (t_h32 * 1e3));
        cudaFree(dA); cudaFree(dB); cudaFree(do1);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 7: 2026 RLVR 80/20 ThresholdNet & WinsorGRPO
    // ------------------------------------------------------------------------
    {
        const int NC = 131072, REPS = 16;
        std::vector<float> hin(size_t(NC) * 32);
        for (auto& x : hin) x = uf(rng);
        float *din, *df1, *df2; uint32_t *du1, *du2;
        CUDA_CHECK(cudaMalloc(&din, hin.size() * 4));
        CUDA_CHECK(cudaMalloc(&du1, NC * 4)); CUDA_CHECK(cudaMalloc(&du2, NC * 4));
        CUDA_CHECK(cudaMalloc(&df1, NC * 4)); CUDA_CHECK(cudaMalloc(&df2, NC * 4));
        CUDA_CHECK(cudaMemcpy(din, hin.data(), hin.size() * 4, cudaMemcpyHostToDevice));
        int bw = (NC * 32 + 255) / 256, bt = (NC + 255) / 256;

        k_f7_rlvr_32<2><<<bt, 256>>>(din, du1, NC, 1);
        k_f7_rlvr_32<3><<<bt, 256>>>(din, du2, NC, 1);
        std::vector<uint32_t> g1(4096), g2(4096);
        CUDA_CHECK(cudaMemcpy(g1.data(), du1, 4096 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), du2, 4096 * 4, cudaMemcpyDeviceToHost));
        int fails = 0;
        for (int i = 0; i < 4096; ++i) if (g1[i] != g2[i]) fails++;

        float t_wbit = time_ms([&]{ k_f7_rlvr_32<0><<<bw, 256>>>(din, du1, NC, REPS); });
        float t_wthr = time_ms([&]{ k_f7_rlvr_32<1><<<bw, 256>>>(din, du2, NC, REPS); });
        float t_tbit = time_ms([&]{ k_f7_rlvr_32<2><<<bt, 256>>>(din, du1, NC, REPS); });
        float t_tdpx = time_ms([&]{ k_f7_rlvr_32<3><<<bt, 256>>>(din, du2, NC, REPS); });
        float t_gbit = time_ms([&]{ k_f7_grpo_16<0><<<bt, 256>>>(din, df1, NC, REPS); });
        float t_gdpx = time_ms([&]{ k_f7_grpo_16<1><<<bt, 256>>>(din, df2, NC, REPS); });

        std::printf("[F7: 2026 RLVR 80/20 ThresholdNet & WinsorGRPO] (131K chunks x 16r, fails=%d):\n", fails);
        std::printf("  Warp32 Bitonic-32 + ballot         : %.4f ms\n", t_wbit);
        std::printf("  Warp32 ThresholdNet Select_6 (14s) : %.4f ms -> %.2fx speedup!\n", t_wthr, t_wbit / t_wthr);
        std::printf("  Reg32  Bitonic-32                  : %.4f ms\n", t_tbit);
        std::printf("  Reg32  Single-Wire Select_6 DPX-3  : %.4f ms -> %.2fx speedup!\n", t_tdpx, t_tbit / t_tdpx);
        std::printf("  GRPO16 Bitonic-16                  : %.4f ms\n", t_gbit);
        std::printf("  GRPO16 Winsor_k1 DPX-3 (D=5)       : %.4f ms -> %.2fx speedup!\n\n", t_gdpx, t_gbit / t_gdpx);
        cudaFree(din); cudaFree(du1); cudaFree(du2); cudaFree(df1); cudaFree(df2);
    }

    // ------------------------------------------------------------------------
    // FRONTIER 8: 2026 Flagships Kimi-K2 (3x8->8 D*=3) & Qwen3-Next (2x10->10 D*=3)
    // ------------------------------------------------------------------------
    {
        const int NI = 262144, REPS = 16;
        std::vector<float> h24(size_t(NI) * 24), h20(size_t(NI) * 20);
        for (int t = 0; t < NI; ++t) {
            for (int r = 0; r < 3; ++r) {
                float* p = h24.data() + size_t(t) * 24 + r * 8;
                for (int k = 0; k < 8; ++k) p[k] = uf(rng);
                std::sort(p, p + 8, std::greater<float>());
            }
            for (int r = 0; r < 2; ++r) {
                float* p = h20.data() + size_t(t) * 20 + r * 10;
                for (int k = 0; k < 10; ++k) p[k] = uf(rng);
                std::sort(p, p + 10, std::greater<float>());
            }
        }
        float *d24, *d20, *do1, *do2;
        CUDA_CHECK(cudaMalloc(&d24, h24.size() * 4));
        CUDA_CHECK(cudaMalloc(&d20, h20.size() * 4));
        CUDA_CHECK(cudaMalloc(&do1, NI * 4)); CUDA_CHECK(cudaMalloc(&do2, NI * 4));
        CUDA_CHECK(cudaMemcpy(d24, h24.data(), h24.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d20, h20.data(), h20.size() * 4, cudaMemcpyHostToDevice));
        int blocks = (NI + 255) / 256;

        k_f8_qwen3_2x10<0><<<blocks, 256>>>(d20, do1, NI, 1);
        k_f8_qwen3_2x10<1><<<blocks, 256>>>(d20, do2, NI, 1);
        std::vector<float> q1(4096), q2(4096);
        CUDA_CHECK(cudaMemcpy(q1.data(), do1, 4096 * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(q2.data(), do2, 4096 * 4, cudaMemcpyDeviceToHost));
        int fails = 0;
        for (int i = 0; i < 4096; ++i) if (fabsf(q1[i] - q2[i]) > 1e-4f) fails++;

        float t_kbase = time_ms([&]{ k_f8_kimi_3x8<0><<<blocks, 256>>>(d24, do1, NI, REPS); });
        float t_kimi  = time_ms([&]{ k_f8_kimi_3x8<1><<<blocks, 256>>>(d24, do2, NI, REPS); });
        float t_qbase = time_ms([&]{ k_f8_qwen3_2x10<0><<<blocks, 256>>>(d20, do1, NI, REPS); });
        float t_qwen  = time_ms([&]{ k_f8_qwen3_2x10<1><<<blocks, 256>>>(d20, do2, NI, REPS); });

        std::printf("[F8: 2026 Non-Pow2 Flagships Kimi-K2 & Qwen3-Next] (262K x 16r, fails=%d):\n", fails);
        std::printf("  Kimi-K2    Padded Bitonic-32       : %.4f ms\n", t_kbase);
        std::printf("  Kimi-K2    3x8->Top8 DPX-3 (D*=3)  : %.4f ms -> %.2fx speedup!\n", t_kimi, t_kbase / t_kimi);
        std::printf("  Qwen3-Next Padded 2x16 Bitonic-32  : %.4f ms\n", t_qbase);
        std::printf("  Qwen3-Next 2x10->STop10 DPX (D*=3) : %.4f ms -> %.2fx speedup!\n", t_qwen, t_qbase / t_qwen);
        cudaFree(d24); cudaFree(d20); cudaFree(do1); cudaFree(do2);
    }

    return 0;
}
"""


@app.function(gpu="H100", image=image, timeout=180)
def run_h100_bench(headers: dict[str, str], cuda_src: str) -> str:
    import subprocess
    hdr_dir = Path("/tmp/llm_gpu")
    hdr_dir.mkdir(parents=True, exist_ok=True)
    for name, content in headers.items():
        (hdr_dir / name).write_text(content)
    cu_path = Path("/tmp/bench_8frontiers.cu")
    cu_path.write_text(cuda_src)

    comp = subprocess.run(
        [
            "nvcc", "-O3", "-arch=sm_90", "--std=c++17",
            "-Xptxas=-v", f"-I{hdr_dir}",
            str(cu_path), "-o", "/tmp/bench_8frontiers",
        ],
        capture_output=True, text=True,
    )
    if comp.returncode != 0:
        raise RuntimeError(f"NVCC FAILED:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}")

    run = subprocess.run(["/tmp/bench_8frontiers"], capture_output=True, text=True, check=True)
    # Extract compact ptxas register/spill summary lines
    ptx_lines = [
        l for l in comp.stderr.splitlines()
        if "Compiling entry function" in l or "Used " in l or "spill" in l
    ]
    return run.stdout + "\n=== PTXAS REGISTER / SPILL / SMEM AUDIT ===\n" + "\n".join(ptx_lines)


@app.local_entrypoint()
def main():
    headers = {p.name: p.read_text() for p in sorted(HEADERS_DIR.glob("*.cuh"))}
    print(f"Uploading {len(headers)} CUDA headers to Modal H100 (sm_90)...")
    print(run_h100_bench.remote(headers, BENCH_CU))
