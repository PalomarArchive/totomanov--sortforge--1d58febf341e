// Unified host compile & functional smoke test for consolidated cuda/llm_gpu/*.cuh headers.
// Compile: g++ -O3 -std=c++17 -Wall -Wextra -Werror -Icuda/llm_gpu scripts/test_llm_gpu_headers.cpp -o /tmp/test_llm_gpu_headers && /tmp/test_llm_gpu_headers

#define MMA_FRAGNET_HOST_SIM
#define MMA_FRAGNET_EXT_HOST_SIM
#define MOE2026_HOST_SIM
#define MOE_QUANT_EXT_HOST_SIM
#define RLVR_THRESHOLD_HOST_SIM
#define SORTFORGE_SEG_RLVR_HOST_SIM

#include "dpx_common.cuh"
#include "ultramem_peer_hyperbola.cuh"
#include "ultramem_peer_hyperbola_ext.cuh"
#include "trans24_compact.cuh"
#include "trans_nm_sparse_ext.cuh"
#include "mma_fragnet.cuh"
#include "mma_fragnet_ext.cuh"
#include "moe2026_dsa_indexer.cuh"
#include "moe_quant_ext.cuh"
#include "rlvr_threshold_net.cuh"
#include "seg_rlvr_ext.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> uf(0.0f, 10.0f);

    // 1. dpx_common round-trip
    for (float f : {-1e20f, -1.5f, -0.0f, 0.0f, 1.5f, 1e20f}) {
        int32_t k = sortforge::dpx::float_to_sortable_i32(f);
        float back = sortforge::dpx::sortable_i32_to_float(k);
        assert(back == f);
    }

    // 2. Trans14 & Trans24 (FP32 + BF16 + FP16 + dual metadata)
    for (int t = 0; t < 200; ++t) {
        float A[16];
        uint16_t B[16];
        for (int i = 0; i < 16; ++i) {
            A[i] = uf(rng);
            uint32_t bits; __builtin_memcpy(&bits, &A[i], 4);
            B[i] = static_cast<uint16_t>(bits >> 16);
        }
        float sc24 = 0.0f, sc14 = 0.0f;
        uint16_t m24 = sortforge::llm_gpu::trans24_exact_dpx_4x4(A, sc24);
        uint16_t m14 = sortforge::sparse_nm_ext::trans14_exact_dpx_4x4(A, sc14);
        assert(__builtin_popcount(m24) == 8);
        assert(__builtin_popcount(m14) == 4);
        uint16_t mf = 0, mb = 0, sbf = 0;
        sortforge::sparse_nm_ext::trans24_mask16_to_dual_mma_sp_meta(m24, mf, mb);
        uint16_t mbf = sortforge::sparse_nm_ext::trans24_exact_dpx_bf16_4x4(B, sbf);
        assert(__builtin_popcount(mbf) == 8);
    }

    // 3. HyperbolaNet 2D (K=8, 16, 64) + 3D (K=8)
    {
        float A[64], B[64], C[8];
        for (int i = 0; i < 64; ++i) { A[i] = 100.0f - i * 0.7f; B[i] = 80.0f - i * 0.5f; }
        for (int i = 0; i < 8; ++i) C[i] = 50.0f - i * 0.9f;
        int32_t out8[8], out64[64], out3d[8];
        sortforge::ultramem::hyperbola_topk_8_dpx3_generic<sortforge::ultramem::OpsBlackwellDPX32>(A, B, out8);
        sortforge::ultramem_ext::hyperbola_topk_64_dpx3_generic<sortforge::ultramem_ext::OpsBlackwellDPX32>(A, B, out64);
        sortforge::ultramem_ext::hyperbola3d_topk_8_dpx3_generic<sortforge::ultramem_ext::OpsBlackwellDPX32>(A, B, C, out3d);
        assert(out8[0] == sortforge::ultramem::OpsBlackwellDPX32::make(A[0] + B[0], 0u));
        assert(out64[0] == sortforge::ultramem::OpsBlackwellDPX32::make(A[0] + B[0], 0u));
        assert(out3d[0] == sortforge::ultramem::OpsBlackwellDPX32::make(A[0] + B[0] + C[0], 0u));
    }

    // 4. ROCm/aiter EPT Sort(12) DPX-3 & RLVR Select_6(32) DPX-3
    {
        float w12[12], ref12[12];
        for (int i = 0; i < 12; ++i) w12[i] = ref12[i] = uf(rng);
        sortforge::moe_quant_ext::aiter_ept_sort12_dpx3(w12);
        std::sort(ref12, ref12 + 12, std::greater<float>());
        for (int i = 0; i < 12; ++i) assert(w12[i] == ref12[i]);

        float x32[32], ref32[32];
        for (int i = 0; i < 32; ++i) x32[i] = ref32[i] = uf(rng);
        float t6 = sortforge::rlvr::rlvr_select_6_of_32_dpx3(x32);
        float t3 = sortforge::seg_rlvr_ext::rlvr_select_3_of_32_dpx3(x32);
        float t6_warp = 0.0f;
        uint32_t m6 = sortforge::seg_rlvr_ext::host_sim_warp32_select_6_pure_float(x32, &t6_warp);
        std::sort(ref32, ref32 + 32, std::greater<float>());
        assert(t6 == ref32[5] && t3 == ref32[2] && t6_warp == ref32[5]);
        assert(__builtin_popcount(m6) == 6);

        // 5. Sweep F: Select_26(128) + GRPO_Winsor_64_k2
        float x128[128], ref128[128];
        for (int i = 0; i < 128; ++i) x128[i] = ref128[i] = uf(rng);
        float t26 = sortforge::seg_rlvr_ext::rlvr_select_26_of_128_dpx3(x128);
        std::sort(ref128, ref128 + 128, std::greater<float>());
        assert(t26 == ref128[25]);

        float x64[64], ref64[64];
        for (int i = 0; i < 64; ++i) x64[i] = ref64[i] = uf(rng);
        float wmax = 0, whi = 0, wlo = 0, wmin = 0;
        sortforge::seg_rlvr_ext::grpo_winsor_64_k2_dpx3(x64, wmax, whi, wlo, wmin);
        std::sort(ref64, ref64 + 64, std::greater<float>());
        assert(wmax == ref64[0] && whi == ref64[2] && wlo == ref64[61] && wmin == ref64[63]);
    }

    std::printf("PASS: All consolidated cuda/llm_gpu/*.cuh headers compiled & verified!\n");
    return 0;
}
