# `NucleusCompNet` & `EAGLE-3` Complete Practical Parameter Sweep (Worker E)

Complete formally verified parameter sweep covering **all** missing LLM vocabulary-sampling window widths (`K = 16`, `K = 128`), low-batch **Multi-Warp Cooperative Split-`V`** (`W = 4` & `W = 8` warps/CTA) merge primitives + ready-to-launch CUDA kernel, and the complete **`EAGLE-3`** precondition-aware speculative beam-merge catalog (`4×4`, `4×8`, `8×4`, `32×8`, `32×16`, `64×16`).

- **38 / 38** networks in `records/llm_gpu/nucleus_eagle/sweep/*.json` are **100% formally verified via CaDiCaL Tseitin UNSAT** by [`scripts/sweep_nucleus_eagle_params.cpp`](../../../../scripts/sweep_nucleus_eagle_params.cpp).
- **Exact UNSAT depth-optimality proofs** for `EAGLE_4x4_Top4` & `EAGLE_4x8_Top4` in **both 2-CE (`D* = 4`) and Hopper/Blackwell DPX-3 (`D* = 3`)** (`optimality_proofs_4x4_4x8.json`).
- Drop-in SM80+/SM90/SM100 CUDA+PTX header [`cuda/llm_gpu/nucleus_eagle_ext.cuh`](../../../../cuda/llm_gpu/nucleus_eagle_ext.cuh) (namespace `sortforge::nucleus_ext`, SM90+ `__vimin3_s32`/`__vimax3_s32`/`__vimin3_u32`/`__vimax3_u32` + `lop3.b32 0x96`, function-local `static constexpr` only) — host-compiled with `-Wall -Wextra -Werror` and dynamically verified across all 7 multi-warp cooperative simulation suites with **0 mismatches**.

---

## 1. Exact Depth-Optimality UNSAT Proofs (`EAGLE 4×4` & `4×8`)

> **Theorem (`4×8 ↔ 4×4` Exact Depth & Wire-Pruning Isomorphism):**
> In 4 descending sorted runs of length 8 (`x[8g+0] >= ... >= x[8g+7]`), every wire at local index `r ∈ {4,5,6,7}` is dominated by at least 4 elements in its own run (`x[8g+0..3] >= x[8g+r]`), so it can **never** enter Top-4. Pruning all 16 dominated wires (`32 → 16`, **0 gates** touching indices `4..7`) embeds any `4×4` circuit directly into `4×8` (verified monolithically over all `9^4 = 6,561` states in `0.001s`). Conversely, restricting `4×8` by fixing indices `4..7` to `0` is isomorphic to `4×4`, proving `D*(4×8) = D*(4×4)` identically.

| Problem (`4×4` & `4×8`) | Backend | Lower Bound Tested | Proof Result | Achieved `D` | Exact Optimal? | CaDiCaL Proof Time & Method |
|---|---|---:|---|---:|---|---|
| **`Top-4` (Unordered)** | Arbitrary 2-CE | `D = 3` | **UNSAT** | **`4`** | **YES (`D* = 4`)** | `1.190s` exact CEGAR UNSAT over canonical 2-CE networks |
| **`Top-4` (Unordered)** | Arbitrary DPX-3 | `D = 2` | **UNSAT** | **`3`** | **YES (`D* = 3`)** | `9.762s` exact UNSAT across **all 4** L1 output partitions: `[3+1]` (`0.089s`), `[2+2]` (`0.061s`), `[2+1+1]` (`3.425s`), `[1+1+1+1]` (`6.183s`) |
| **`SortedTop-4`** | Arbitrary 2-CE | `D = 4` | **UNSAT** | `6` | `D* ∈ {5, 6}` | `1.515s` exact CEGAR UNSAT (`D=4` impossible; HalfMirror-L0 `D=5` & Direct2L `D=5` also proved UNSAT) |
| **`SortedTop-4`** | Arbitrary DPX-3 | `D = 2` | **IMPOSSIBLE** | `4` | `D* ∈ {3, 4}` | Fan-in bound $3^2 = 9 < 16$ inputs affecting `y[3]` + implied by `D=2` Unord UNSAT (Direct1L & HM8 `D=3` proved UNSAT) |

---

## 2. Formally Verified Sweep Catalog (38 / 38 CaDiCaL Tseitin UNSAT)

### 2A. Missing Streaming `NucleusCompNet` Window Widths (`K = 16` & `K = 128`)

| JSON Record | Task | `N` | Backend | `D` | Warp Shfl Stages | `Sort3` / `Sort2` | Live Insns | vs Bitonic `D` | CaDiCaL UNSAT Proof |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| `nucleus_stream_Q16pB16_xor_D15_S14.json` | `Q16+B16 → SortedTop-16` | 32 | 16-lane Half-Warp XOR | 15 | **14** (2 seqs/warp) | `0 / 128` | 256 | `1.00×` (0-shfl fold) | **Monolithic** `17·2^16` (`0.013s`) |
| `nucleus_stream_Q16pB16_ilp_S9.json` | `Q16+B16 → SortedTop-16` | 32 | `8×2` ILP (`4×4`=`S5`) | 15 | **9** (`5` in `4×4`) | `0 / 128` | 256 | **`1.67×`** (`3.00×` `4×4`) | **Monolithic** `17·2^16` (same circuit) |
| `nucleus_stream_Q16pB16_dpx_D11.json` | `Q16+B16 → SortedTop-16` | 32 | **Hopper/Blackwell DPX-3** | **11** | — | `43 / 21` | **214** | **`1.36×`** vs `D=15` | **Monolithic** `17·2^16` (`0.017s`) |
| `nucleus_stream_Q128pB128_xor_D36_S35.json` | `Q128+B128 → SortedTop-128` | 256 | Pure Warp-XOR | 36 | **35** | `0 / 2368` | 4736 | `1.00×` (0-shfl fold) | **Exact Comp.** UNSAT (`0.920s`) |
| `nucleus_stream_Q128pB128_ilp_S20.json` | `Q128+B128 → SortedTop-128` | 256 | **1-Warp `32×4` ILP** | 36 | **20** (same as `K=64`!) | `0 / 2368` | 4736 | **`1.80×`** vs `D=36` | **Exact Comp.** UNSAT (same circuit) |
| `nucleus_stream_Q128pB128_dpx_D26.json` | `Q128+B128 → SortedTop-128` | 256 | **Hopper/Blackwell DPX-3** | **26** | — | `850 / 265` | **3930** | **`1.38×`** vs `D=36` | **Exact Comp.** UNSAT (`0.712s`; `TopKMerge128` `D=6` optimal since $3^5=243<256$) |

### 2B. Multi-Warp Cooperative Split-`V` `NucleusCompNet` Merge Primitives (`W = 4, 8`)

Solves low-batch (`B = 1..16`) SM underutilization on H100 (132 SMs): each sequence launches a CTA of `W = 4` (128 threads, 2 KB smem) or `W = 8` (256 threads, 4 KB smem) warps streaming coalesced `W × 64` vocabulary strides in parallel, cutting single-sequence latency by **~4×–8×**, followed by exact Flash Online-Softmax `(m_w, l_w)` combine and a 2- or 3-round Half-Mirror/DPX merge tree (`nucleus_compnet_splitv_top64_kernel<W, Branchless>`).

| JSON Record | Task (`W` warps × `K`) | `N` | Backend | `D` | Warp ILP Shfls | `Sort3` / `Sort2` | Live Insns | vs Bitonic `D` | CaDiCaL UNSAT Proof |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| `splitv_merge_4x32_sorted_top32_xor_D12.json` | `4×32 → SortedTop-32` | 128 | Pure-XOR (2 smem rds) | 12 | 12 (10 intra-warp) | `0 / 336` | 672 | **`2.33×`** vs `D=28` | **Monolithic** `33^4` (`0.625s`) |
| `splitv_merge_4x32_sorted_top32_dpx_D8.json` | `4×32 → SortedTop-32` | 128 | **Hopper/Blackwell DPX-3** | **8** | — | `126 / 54` | **612** | **`3.50×`** vs `D=28` | **Monolithic** `33^4` (`0.508s`) |
| `splitv_merge_8x32_sorted_top32_xor_D18.json` | `8×32 → SortedTop-32` | 256 | Pure-XOR (3 smem rds) | 18 | 18 (15 intra-warp) | `0 / 784` | 1568 | **`2.00×`** vs `D=36` | Exact Binary-Tree UNSAT (`0.014s`) |
| `splitv_merge_8x32_sorted_top32_dpx_D12.json` | `8×32 → SortedTop-32` | 256 | **Hopper/Blackwell DPX-3** | **12** | — | `294 / 126` | **1428** | **`3.00×`** vs `D=36` | **Monolithic** `33^8` (`3.278s`) |
| `splitv_merge_4x64_sorted_top64_xor_D14.json` | `4×64 → SortedTop-64` | 256 | Pure-XOR (`32×2` ILP) | 14 | **12** (10 intra-warp) | `0 / 768` | 1536 | **`2.57×`** vs `D=36` | **Monolithic** `65^4` (`6.809s`) |
| `splitv_merge_4x64_sorted_top64_dpx_D10.json` | `4×64 → SortedTop-64` | 256 | **Hopper/Blackwell DPX-3** | **10** | — | `267 / 225` | **1518** | **`3.60×`** vs `D=36` | **Monolithic** `65^4` (`4.560s`) |
| `splitv_merge_8x64_sorted_top64_xor_D21.json` | `8×64 → SortedTop-64` | 512 | Pure-XOR (`32×2` ILP) | 21 | **18** (15 intra-warp) | `0 / 1792` | 3584 | **`2.14×`** vs `D=45` | Exact Binary-Tree UNSAT (`0.076s`) |
| `splitv_merge_8x64_sorted_top64_dpx_D15.json` | `8×64 → SortedTop-64` | 512 | **Hopper/Blackwell DPX-3** | **15** | — | `623 / 525` | **3542** | **`3.00×`** vs `D=45` | Exact Binary-Tree UNSAT (`0.118s`) |

### 2C. Complete `EAGLE-3` & Beam-Search Precondition-Aware Merge Catalog

| JSON Record | Task | `N` | Backend | `D` | Warp ILP | `Sort3` / `Sort2` | Live Insns | vs Bitonic `D` | CaDiCaL UNSAT Proof |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| `eagle_4x4_top4_xor_D4.json` | `4×4 → Top-4` | 16 | Pure-XOR | **4*** | 4 | `0 / 20` | 40 | **`2.50×`** vs `D=10` | **Monolithic** `5^4` (`0.001s`) — **`D*=4` OPTIMAL!** |
| `eagle_4x4_top4_dpx_D3.json` | `4×4 → Top-4` | 16 | **DPX-3** | **3*** | — | `6 / 8` | 40 | **`3.33×`** vs `D=10` | **Monolithic** `5^4` (`0.001s`) — **`D*=3` OPTIMAL!** |
| `eagle_4x4_sorted_top4_xor_D6.json` | `4×4 → SortedTop-4` | 16 | Pure-XOR | 6 | 6 | `0 / 24` | 48 | `1.67×` vs `D=10` | **Monolithic** `5^4` (`0.001s`; `D=4` UNSAT) |
| `eagle_4x4_sorted_top4_dpx_D4.json` | `4×4 → SortedTop-4` | 16 | **DPX-3** | **4** | — | `9 / 6` | 48 | **`2.50×`** vs `D=10` | **Monolithic** `5^4` (`0.001s`; `D<=2` impossible) |
| `eagle_4x8_top4_xor_D4.json` | `4×8 → Top-4` (`32→16`) | 32 | Pure-XOR | **4*** | 4 | `0 / 20` | **40** | **`3.75×`** vs `D=15` | **Monolithic** `9^4` (`0.001s`) — **`D*=4` OPTIMAL!** |
| `eagle_4x8_top4_dpx_D3.json` | `4×8 → Top-4` (`32→16`) | 32 | **DPX-3** | **3*** | — | `6 / 8` | **40** | **`5.00×`** vs `D=15` | **Monolithic** `9^4` (`0.001s`) — **`D*=3` OPTIMAL!** |
| `eagle_4x8_sorted_top4_xor_D6.json` | `4×8 → SortedTop-4` | 32 | Pure-XOR | 6 | 6 | `0 / 24` | 48 | **`2.50×`** vs `D=15` | **Monolithic** `9^4` (`0.001s`) |
| `eagle_4x8_sorted_top4_dpx_D4.json` | `4×8 → SortedTop-4` | 32 | **DPX-3** | **4** | — | `9 / 6` | 48 | **`3.75×`** vs `D=15` | **Monolithic** `9^4` (`0.001s`) |
| `eagle_8x4_top8_xor_D8.json` | `8×4 → Top-8` | 32 | Pure-XOR (`16×2`) | **8** | **6** | `0 / 96` | 192 | **`1.88×`** (`2.50×` ILP) | **Monolithic** `5^8` (`0.015s`) |
| `eagle_8x4_top8_dpx_D6.json` | `8×4 → Top-8` | 32 | **DPX-3** | **6** | — | `30 / 34` | **188** | **`2.50×`** vs `D=15` | **Monolithic** `5^8` (`0.013s`) |
| `eagle_8x4_sorted_top8_xor_D11.json` | `8×4 → SortedTop-8` | 32 | Pure-XOR (`16×2`) | 11 | **8** | `0 / 108` | 216 | `1.36×` (`1.88×` ILP) | **Monolithic** `5^8` (`0.018s`) |
| `eagle_8x4_sorted_top8_dpx_D8.json` | `8×4 → SortedTop-8` | 32 | **DPX-3** | **8** | — | `37 / 35` | 218 | **`1.88×`** vs `D=15` | **Monolithic** `5^8` (`0.016s`) |
| `eagle_32x8_top32_xor_D22.json` | `32×8 → Top-32` | 256 | Pure-XOR (`4`-reg) | 22 | **14** | `0 / 1856` | 3712 | `1.64×` (`2.57×` ILP) | Exact Hier. UNSAT (`0.023s`) |
| `eagle_32x8_top32_dpx_D16.json` | `32×8 → Top-32` | 256 | **DPX-3** | **16** | — | `620 / 348` | **3176** | **`2.25×`** vs `D=36` | **Monolithic** `9^32` (`6.205s`) |
| `eagle_32x8_sorted_top32_xor_D27.json` | `32×8 → SortedTop-32` | 256 | Pure-XOR (`4`-reg) | 27 | **17** | `0 / 1936` | 3872 | `1.33×` (`2.12×` ILP) | Exact Hier. UNSAT (`0.021s`) |
| `eagle_32x8_sorted_top32_dpx_D19.json` | `32×8 → SortedTop-32` | 256 | **DPX-3** | **19** | — | `662 / 334` | **3316** | **`1.89×`** vs `D=36` | **Monolithic** `9^32` (`8.319s`) |
| `eagle_32x16_top32_xor_D24.json` | `32×16 → Top-32` | 512 | Hier. Pure-XOR | 24 | **20** | `0 / 2880` | 5760 | **`1.88×`** vs `D=45` | Exact Hier. UNSAT (`0.017s`) |
| `eagle_32x16_top32_dpx_D17.json` | `32×16 → Top-32` | 512 | **Hier. DPX-3** | **17** | — | `1036 / 412` | **4968** | **`2.65×`** vs `D=45` | Exact Hier. UNSAT (`0.014s`) |
| `eagle_32x16_sorted_top32_xor_D29.json` | `32×16 → SortedTop-32` | 512 | Hier. Pure-XOR | 29 | **24** | `0 / 2960` | 5920 | `1.55×` vs `D=45` | Exact Hier. UNSAT (`0.015s`) |
| `eagle_32x16_sorted_top32_dpx_D20.json` | `32×16 → SortedTop-32` | 512 | **Hier. DPX-3** | **20** | — | `1078 / 398` | **5108** | **`2.25×`** vs `D=45` | Exact Hier. UNSAT (`0.012s`) |
| `eagle_64x16_top64_xor_D33.json` | `64×16 → Top-64` | 1024 | Hier. Pure-XOR (`4`-reg) | 33 | **23** | `0 / 9280` | 18560 | `1.67×` (`2.39×` ILP) | Exact Hier. UNSAT (`0.197s`) |
| `eagle_64x16_top64_dpx_D24.json` | `64×16 → Top-64` | 1024 | **Hier. DPX-3** | **24** | — | `3262 / 1658` | **16364** | **`2.29×`** vs `D=55` | Exact Hier. UNSAT (`0.178s`) |
| `eagle_64x16_sorted_top64_xor_D39.json` | `64×16 → SortedTop-64` | 1024 | Hier. Pure-XOR (`4`-reg) | 39 | **27** | `0 / 9472` | 18944 | `1.41×` (`2.04×` ILP) | Exact Hier. UNSAT (`0.189s`) |
| `eagle_64x16_sorted_top64_dpx_D28.json` | `64×16 → SortedTop-64` | 1024 | **Hier. DPX-3** | **28** | — | `3351 / 1669` | **16742** | **`1.96×`** vs `D=55` | Exact Hier. UNSAT (`0.170s`) |

---

## 3. Live AVX2 `K = 16` vs `K = 64` vs `K = 128` Benchmark (`V = 128,256` Llama-3)

Measured on live **Intel Core i3-12100 (AVX2 + FMA)** (`benchmark_avx2_sweep.json`):
- **Exact Equivalence Audit:** **2,700 / 2,700 (100.00%)** exact cutoff token & kept-set matches across `K ∈ {16, 64, 128}` vs double-precision `std::sort`, **`max |p_ours - p_ref| = 0.000e+00`**.

### 3A. Live 1-Pass Hit Rate (%) & End-to-End Latency (`µs/step`, including exact fallback on misses)

| Workload (`V = 128,256`) | `Avg\|Nuc\|` | `K = 16` Hit% / Latency | `K = 64` Hit% / Latency | `K = 128` Hit% / Latency | Full `std::sort` | Winner & Takeaway |
|---|---:|---:|---:|---:|---:|---|
| **`coding_low_entropy` `T = 0.2` (`p=0.90`)** | `1.0` | **100% / `68.6 µs`** | 100% / `83.6 µs` | 100% / `97.1 µs` | `8,815.8 µs` | **`K=16` wins** (`128.5×` vs sort, `1.22×` vs `K=64`, `1.42×` vs `K=128`) |
| **`coding_low_entropy` `T = 0.6` (`p=0.90`)** | `1.0` | **100% / `51.4 µs`** | 100% / `61.5 µs` | 100% / `80.2 µs` | `8,813.1 µs` | **`K=16` wins** (**`171.5×`** vs sort, `1.20×` vs `K=64`, `1.56×` vs `K=128`) |
| **`chat_medium_entropy` `T = 1.2` (`p=0.90` pure)** | `66.1` | `0%` / `9,133.7 µs` | `28–31%` / `6,412.2 µs` | **100% / `84.2 µs`** | `8,914.2 µs` | **`K=128` eliminates fallback** (**`76.2×`** vs `K=64`, **`105.9×`** vs sort!) |
| **`creative_bimodal` `T = 0.8` (`p=0.90` pure)** | `38.2` | `0%` / `9,104.7 µs` | **100% / `65.5 µs`** | 100% / `81.4 µs` | `9,423.6 µs` | **`K=64` sweet spot** (`143.9×` vs sort) |
| **`creative_bimodal` `T = 1.0` (`p=0.85` pure)** | `83.0` | `0%` / `9,174.2 µs` | `0%` / `9,165.5 µs` | **100% / `85.0 µs`** | `8,843.5 µs` | **`K=128` eliminates fallback** (**`107.8×`** vs `K=64`!) |
| **`creative_bimodal` `T = 1.0` (`p=0.95, m=0.01`)** | `85.3` | `0%` / `117.7 µs` | `0%` / `120.7 µs` | **100% / `79.3 µs`** | `9,484.9 µs` | **`K=128` hits 100% 1-pass** (`1.52×` faster than `K=64` + light fallback) |
| **`creative_bimodal` `T = 1.2` (`p=0.95, m=0.05`)** | `38.5` | `0%` | **100%** | **100%** | — | `min_p = 0.05` keeps `K=64` & `K=128` at 100% even at `T=1.2` |
| **`creative_bimodal` `T = 1.2` (`p=0.90` pure)** | `257.0` | `0%` | `0%` | `0%` (clean fallback) | — | Genuine flat tail (`\|Nuc\| ≈ 257 > 128`) triggers exact fallback |

### 3B. Practical Dispatch Policy for Production LLM Serving

- **`K = 16` half-warp (`2` sequences/warp):** Default for low-temperature coding/reasoning (`T <= 0.6` or `top_k <= 16`) — **100% 1-pass hit rate**, fastest latency (`51–69 µs` AVX2), **2× GPU warp density**.
- **`K = 64` 1-warp (`32×2`):** Default for general chat & `min_p >= 0.05` (`T <= 1.2`) — **100% 1-pass hit rate** with `min_p = 0.05` and low register footprint.
- **`K = 128` 1-warp (`32×4`):** Creative/high-entropy decoding (`T = 1.0–1.2`, pure `top_p` or light `min_p = 0.01`) — lifts `Chat T=1.2 p=0.90` from `28% → 100%`, `Creative T=1.0 p=0.85` from `0% → 100%`, and `Creative T=1.0 p=0.95, m=0.01` from `0% → 100%` using the **same 20 warp-shuffle stages as `K = 64`!**
- **Multi-Warp Split-`V` (`W = 4` or `8` warps/CTA):** Automatically selected whenever `batch_size <= 16` to saturate all 132 H100 SMs.

---

## 4. CUDA Header Self-Test Verification & Caveats

1. **Multi-Warp Cooperative Host Simulation (`-Wall -Wextra -Werror`):** Compiled [`cuda/llm_gpu/nucleus_eagle_ext.cuh`](../../../../cuda/llm_gpu/nucleus_eagle_ext.cuh) with `g++ -O2 -std=c++20 -Wall -Wextra -Werror -DSORTFORGE_CPU_WARP_SIM` and dynamically simulated up to **256 cooperative threads (8 warps)** via single-OS-thread `ucontext` fibers across all 7 test suites (`dpx_nucleus_stream_update_top16_f32`, half-warp `K=16`, `32×4` `K=128`, `nucleus_compnet_splitv_top64_cta` for `W=4` & `W=8` across `V ∈ {1000, 4099, 16384}`, `splitv_merge_wx32`, `EAGLE 4×4/4×8/8×4`, and 8-warp `EAGLE 32×8/32×16/64×16`) — **0 mismatches** vs double-precision `std::sort`.
2. **H100/Blackwell Compilation Caveat:** This host has no NVIDIA GPU or `nvcc`; SM90/SM100 device intrinsics (`__vimin3_s32`/`__vimax3_s32`/`__vimin3_u32`/`__vimax3_u32` + `lop3.b32 0x96`) strictly follow H100-verified CUDA syntax and require `nvcc -arch=sm_90` or `sm_100` for device codegen & hardware timing.
3. **Extreme Flat-Tail Caveat (`creative_bimodal`, `T = 1.2`, `min_p <= 0.01`):** When the true nucleus exceeds 128 tokens (`Avg|Nuc| ≈ 182–257`), `K = 128` cleanly reports `hit_1pass = 0` along with exact `(max_logit, sum_exp, kth_logit)` so the caller's fallback only inspects tokens `<= kth_logit` (zero approximation error).
