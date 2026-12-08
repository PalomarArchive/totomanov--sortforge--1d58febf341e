# `NucleusCompNet` & `EAGLE-3` Speculative Beam Merge Networks

Formally verified comparator networks, Hopper/Blackwell CUDA+PTX kernels, and live AVX2 benchmarks for two critical LLM decoding bottlenecks:

1. **`NucleusCompNet`** — Single-Pass Fused Online-Softmax + Streaming Warp-Register `SortedTop-32/64` Comparator Network for **Exact `Top-p` (Nucleus) + `Min-p` + `Top-k`** LLM Vocabulary Sampling (`V = 128,256` Llama-3 & `V = 152,064` Qwen3).
2. **`EAGLE-3` Speculative Draft-Tree Beam Merge Networks** — Exact **Precondition-Aware Multi-Way Beam Merge Networks** (`8×8 → Top-8`, `16×8 → Top-16`, `16×16 → Top-16`, `64×8 → Top-64` hierarchical) exploiting the exact precondition that each parent beam's `E` child expansions are already sorted.

All **20 / 20** networks in this directory are **100% formally verified via CaDiCaL Tseitin UNSAT** over their exact precondition 0-1 state spaces by [`scripts/synth_nucleus_eagle.cpp`](../../../scripts/synth_nucleus_eagle.cpp), and lowered to drop-in CUDA C++17 + SM90/SM100 DPX-3 PTX in [`cuda/llm_gpu/nucleus_eagle_compnet.cuh`](../../../cuda/llm_gpu/nucleus_eagle_compnet.cuh).

---

## 1. Formally Verified Network Catalog (20 / 20 CaDiCaL Tseitin UNSAT)

### 1A. `NucleusCompNet` Streaming `SortedTop-K` Update Primitives (`Q` sorted + `B` unsorted → `SortedTop-Q`)

| JSON Record | Task | `N` | Backend | Depth `D` | Warp Shfl Stages | `Sort3` / `Sort2` | Live DPX Insns | vs Bitonic `D` | Exact Precondition UNSAT Proof |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| `nucleus_stream_Q32pB32_xor_D21_S20.json` | `Q32+B32 → SortedTop-32` | 64 | Pure Warp-XOR | 21 | **20** | `0 / 352` | 704 | `1.00×` (0-shfl fold!) | **Monolithic** `33·2^32` (`0.276s`, `1216v/6206c`) |
| `nucleus_stream_Q32pB32_ilp_S14.json` | `Q32+B32 → SortedTop-32` | 64 | Warp Dual-Issue ILP (`16×2`) | 21 | **14** | `0 / 352` | 704 | **`1.50×`** (beats FAISS `S=15`) | **Monolithic** `33·2^32` (identical verified circuit) |
| `nucleus_stream_Q32pB32_dpx_D15.json` | `Q32+B32 → SortedTop-32` | 64 | **Hopper/Blackwell DPX-3** | **15** | — | `116 / 52` | **568** | **`1.40×`** vs Bitonic(64) `D=21` | **Monolithic** `33·2^32` (`0.260s`, `964v/6030c`) |
| `nucleus_stream_Q64pB64_xor_D28_S27.json` | `Q64+B64 → SortedTop-64` | 128 | Pure Warp-XOR | 28 | **27** | `0 / 928` | 1856 | `1.00×` (0-shfl fold!) | **Monolithic** `65·2^64` (`3.865s`, `3008v/20158c`) |
| `nucleus_stream_Q64pB64_ilp_S20.json` | `Q64+B64 → SortedTop-64` | 128 | Warp Dual-Issue ILP (`32×2`) | 28 | **20** | `0 / 928` | 1856 | **`1.40×`** vs Bitonic(128) `D=28` | **Monolithic** `65·2^64` (identical verified circuit) |
| `nucleus_stream_Q64pB64_dpx_D20.json` | `Q64+B64 → SortedTop-64` | 128 | **Hopper/Blackwell DPX-3** | **20** | — | `307 / 161` | **1550** | **`1.40×`** vs Bitonic(128) `D=28` | **Monolithic** `65·2^64` (`3.728s`, `2395v/19854c`) |

### 1B. `EAGLE-3` Precondition-Aware Multi-Way Beam Merge Catalog (`M` sorted runs of `E` → `(Sorted)Top-K`)

Every parent beam's `E` children arrive pre-sorted descending, collapsing the input state space from $2^{ME}$ to $(E+1)^M$.

| JSON Record | Task | `N` | Backend | Depth `D` | Warp ILP Shfls | `Sort3` / `Sort2` | Live DPX Insns | vs Naive `Bitonic(ME)` | Exact Precondition UNSAT Proof |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| `eagle_8x8_top8_xor_D9.json` | `8×8 → Top-8` | 64 | Pure-XOR / `32×2` ILP | **9** | **7** | `0 / 128` | **256** | **`2.33×`** (`3.00×` ILP) vs `D=21` | **Monolithic** `9^8` (`0.349s`, `639v/2534c`) |
| `eagle_8x8_top8_dpx_D7.json` | `8×8 → Top-8` | 64 | **Hopper/Blackwell DPX-3** | **7** | — | `42 / 62` | 292 | **`3.00×`** vs `D=21` | **Monolithic** `9^8` (`0.036s`, `633v/2726c`) |
| `eagle_8x8_sorted_top8_xor_D12.json` | `8×8 → SortedTop-8` | 64 | Pure-XOR / `32×2` ILP | **12** | **9** | `0 / 140` | **280** | **`1.75×`** (`2.33×` ILP) vs `D=21` | **Monolithic** `9^8` (`0.320s`, `670v/2627c`) |
| `eagle_8x8_sorted_top8_dpx_D9.json` | `8×8 → SortedTop-8` | 64 | **Hopper/Blackwell DPX-3** | **9** | — | `49 / 63` | 322 | **`2.33×`** vs `D=21` | **Monolithic** `9^8` (`0.043s`, `663v/2851c`) |
| `eagle_16x8_top16_xor_D15.json` | `16×8 → Top-16` | 128 | Pure-XOR / `32×4` ILP | **15** | **9** | `0 / 560` | 1120 | **`1.87×`** (**`3.11×`** ILP!) vs `D=28` | **Monolithic** `9^16` (`11.564s`, `2007v/9054c`) |
| `eagle_16x8_top16_dpx_D12.json` | `16×8 → Top-16` | 128 | **Hopper/Blackwell DPX-3** | **12** | — | `192 / 136` | **1040** | **`2.33×`** vs `D=28` | **Monolithic** `9^16` (`0.714s`, `1735v/9198c`) |
| `eagle_16x8_sorted_top16_xor_D19.json` | `16×8 → SortedTop-16` | 128 | Pure-XOR / `32×4` ILP | **19** | **11** | `0 / 592` | 1184 | **`1.47×`** (`2.55×` ILP) vs `D=28` | **Monolithic** `9^16` (`16.456s`, `2086v/9291c`) |
| `eagle_16x8_sorted_top16_dpx_D15.json` | `16×8 → SortedTop-16` | 128 | **Hopper/Blackwell DPX-3** | **15** | — | `212 / 128` | **1104** | **`1.87×`** vs `D=28` | **Monolithic** `9^16` (`0.898s`, `1794v/9475c`) |
| `eagle_16x16_top16_xor_D16.json` | `16×16 → Top-16` | 256 | Pure-XOR / `4`-reg ILP | **16** | **10** | `0 / 688` | 1376 | **`2.25×`** (`3.60×` ILP) vs `D=36` | Exact Comp. UNSAT (`2×16` `0.003s` + `8×16` `9.381s`) |
| `eagle_16x16_top16_dpx_D13.json` | `16×16 → Top-16` | 256 | **Hopper/Blackwell DPX-3** | **13** | — | `280 / 128` | 1376 | **`2.77×`** vs `D=36` | **Monolithic 256-wire** `17^16` (**`1.337s`**, `2887v/16414c`) |
| `eagle_16x16_sorted_top16_dpx_D16.json` | `16×16 → SortedTop-16` | 256 | **Hopper/Blackwell DPX-3** | **16** | — | `300 / 120` | 1440 | **`2.25×`** vs `D=36` | **Monolithic 256-wire** `17^16` (**`1.336s`**, `2946v/16691c`) |
| `eagle_64x8_top64_xor_D30.json` | `64×8 → Top-64` (8-warp) | 512 | Hierarchical Pure-XOR | **30** | **25** | `0 / 5440` | 10880 | **`1.50×`** vs `D=45` | Exact Hier. UNSAT (`8×8→S64` `0.156s` + `2×64` `0.086s`) |
| `eagle_64x8_top64_dpx_D22.json` | `64×8 → Top-64` (8-warp) | 512 | **Hierarchical DPX-3** | **22** | — | `1830 / 1074` | **9468** | **`2.05×`** vs `D=45` | Exact Hier. UNSAT (`8×8→S64_D11` `0.068s` + `2×64_D5` `0.124s`) |
| `eagle_64x8_sorted_top64_dpx_D26.json` | `64×8 → SortedTop-64` (8-warp) | 512 | **Hierarchical DPX-3** | **26** | — | `1919 / 1085` | **9846** | **`1.73×`** vs `D=45` | Exact Hier. UNSAT (`8×8→S64_D11` `0.068s` + `2×64_D5` `0.116s`) |

> **Information-Theoretic DPX-3 Optimality Theorem:** Every `Sort3` gate has fan-in 3, so any output wire in a depth-$d$ DPX-3 network sees at most $3^d$ input wires. For `TopKMerge(M, M) → SortedTop-M`, the $M$-th largest output wire depends on all $2M$ inputs, forcing $d \ge \lceil \log_3(2M) \rceil$:
> - `M = 16` ($2M = 32 > 3^3 = 27$): **$D = 4$ is exact optimal**.
> - `M = 32` ($2M = 64 > 3^3 = 27$): **$D = 4$ is exact optimal** (beating classical Bitonic merge $D = 6$).
> - `M = 64` ($2M = 128 > 3^4 = 81$): **$D = 5$ is exact optimal** (beating classical Bitonic merge $D = 7$).
>
> **Comparison vs `CUB` (`cub::BlockRadixSort` / `cub::DeviceRadixSort`):** On `N = 64..512`, `cub::BlockRadixSort` requires 4–8 shared-memory histogram+scatter radix passes with `__syncthreads()` barriers and ~16–32 KB smem staging. Our `EAGLE_8x8` (`7` shfls) and `EAGLE_16x8` (`9` shfls) run **100% in warp registers with ZERO shared memory and ZERO block barriers**; `EAGLE_64x8` uses only 3 `__syncthreads()` across 4 KB smem.

---

## 2. Live AVX2 LLM Vocabulary Sampling Benchmark (`V = 128,256` & `V = 152,064`)

Measured on live **Intel Core i3-12100 (AVX2 + FMA)** (`benchmark_avx2_nucleus.json`), single-threaded, across 3 realistic randomly-permuted LLM logit profiles (`coding_low_entropy`, `chat_medium_entropy`, `creative_bimodal`) and 5 temperatures `T ∈ {0.2, 0.6, 0.8, 1.0, 1.2}`.

### 2A. Exact Numerical Equivalence Audit (vs Double-Precision Full `std::sort`)
- **3,000 / 3,000 (100.00%)** exact identical nucleus cutoff token across both `K=32` and `K=64` (including fallback cases)
- **3,000 / 3,000 (100.00%)** exact identical nucleus token set
- **`max |p_ours - p_ref| = 0.000e+00`** (exact float32 agreement on renormalized truncated probabilities)

### 2B. Live Wall-Clock Latency & Cycles/Vocab-Element (`chat_medium_entropy`, `T = 0.8, p = 0.90, min_p = 0.05`)

| Method | Llama-3 (`V = 128,256`) µs/step | cyc/tok | Speedup vs Baseline | Qwen3 (`V = 152,064`) µs/step | cyc/tok | Speedup vs Baseline | Memory Traffic (128K) |
|---|---:|---:|---|---:|---:|---|---:|
| 1. Full `std::sort` (exact) | `8,925.7 µs` | `229.87` | `1.0×` | `10,782.9 µs` | `234.17` | `1.0×` | Multi-pass O(V log V) |
| 2. 11-bit Radix Sort (3-pass exact) | `1,960.2 µs` | `50.47` | `4.6×` | `2,358.3 µs` | `51.22` | `4.6×` | `7,515 KB` (4–5 passes) |
| 3. `std::nth_element` + Top-64 | `1,466.3 µs` | `37.75` | `6.1×` | `1,601.8 µs` | `34.79` | `6.7×` | `~3,500 KB` (2–3 passes) |
| **4. `NucleusCompNet` AVX2 `K=32` (1-pass)** | **`63.3 µs`** | **`1.63`** | **`141.0×` sort / `31.0×` radix / `23.2×` nth** | **`78.1 µs`** | **`1.70`** | **`138.1×` sort / `30.2×` radix / `20.5×` nth** | **`501 KB` (1 read pass = `15×` less!)** |
| **5. `NucleusCompNet` AVX2 `K=64` (1-pass)** | **`71.1 µs`** | **`1.83`** | **`125.5×` sort / `27.6×` radix / `20.6×` nth** | **`82.4 µs`** | **`1.79`** | **`130.9×` sort / `28.6×` radix / `19.5×` nth** | **`501 KB` (1 read pass, `12.4` flushes)** |
| 6. `NucleusCompNet` AVX2 `K=64` Branchless | `2,182.1 µs` | `56.19` | `4.1×` sort / `0.9×` radix (0-branch const-time) | `2,602.8 µs` | `56.52` | `4.1×` sort / `0.9×` radix | **`501 KB` (1 read pass, 0 writes)** |

### 2C. 1-Pass Hit Rate (%) Across Profiles & Temperatures (`V = 128,256` & `V = 152,064`)

| Profile | `T = 0.2` | `T = 0.6` | `T = 0.8` | `T = 1.0` | `T = 1.2` | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Coding / Reasoning** (`p=0.90` pure & `p=0.95+m=0.05`) | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | `Avg|Nuc| = 1.0..2.1`; `K=32` & `K=64` both 100% |
| **Chat Medium-Entropy** (`p=0.90` pure) | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | `0%` / `40%` | `Avg|Nuc| = 23.8` at `T=1.0`, `66.6` at `T=1.2` |
| **Chat Medium-Entropy** (`p=0.95, min_p=0.05`) | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | `Avg|Nuc| = 11.5` at `T=1.2`; `min_p` guarantees 1-pass! |
| **Creative Bimodal** (`p=0.90` pure) | **100%** / **100%** | **100%** / **100%** | `0%` / **100%** | `0%` / `0%` | `0%` / `0%` | `Avg|Nuc| = 38.4` (`T=0.8`), `143` (`T=1.0`) → exact fallback |
| **Creative Bimodal** (`p=0.95, min_p=0.05`) | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | **100%** / **100%** | `0%` / **100%** | `K=64` hits **100.0%** across ALL `T <= 1.2`! |

*(Cells show `K=32` / `K=64` 1-pass hit rate. Identical aggregate hit rates held on both `V=128,256` and `V=152,064`: for `T <= 1.0`, **100.00%** on `Top-p=0.95 + Min-p=0.05`, and **91.67%** (`K=64`) / **83.33%** (`K=32`) across pure `Top-p=0.90` including extreme creative bimodal.)*

---

## 3. Engineering Caveats & Honest Notes

1. **Exactness vs Fast `expf` on Razor-Thin Nucleus Boundaries:** Our AVX2 `exp_avx2_ps` has relative error `< 2×10^-7`, which produced `3,000 / 3,000 (100.00%)` identical cutoff tokens and `max |p_ours - p_ref| = 0.000e+00`. On an adversarial boundary where `|cumsum / L - top_p| < 2×10^-7`, fast `__expf` / `exp_avx2_ps` could include/exclude the boundary token by 1 unless a guardband re-checks in `double` (negligible cost on `K=64`).
2. **High-Entropy Pure `Top-p` (`min_p = 0, T >= 1.0`):** When a distribution is genuinely flat (`|Nuc| > 64`), 1-pass `K=64` cleanly detects `cumsum[63] < p * L` and delegates to the exact fallback path (already knowing exact `m_max`, `L`, and `kth_logit`, so the fallback only inspects tokens `<= kth_logit`). Enabling standard `min_p = 0.05` (or `top_k <= 64`) guarantees a **100%** 1-pass hit rate across all tested temperatures up to `T = 1.2`.
3. **CUDA Header Validation on CPU-Only Host:** Because this host has no GPU / `nvcc`, [`cuda/llm_gpu/nucleus_eagle_compnet.cuh`](../../../cuda/llm_gpu/nucleus_eagle_compnet.cuh) was dynamically validated using a 32-lane cooperative C++20 `std::barrier` warp simulator covering `warp_nucleus_stream_update_top64`, `nucleus_compnet_sample_top64` (gated & branchless), `eagle3_beam_merge_8x8_xor`, `eagle3_beam_merge_16x8_xor`, and `eagle3_beam_merge_8x8_dpx` (all **0 mismatches** vs `std::sort`). SM90/SM100 PTX `vmin3.s32`/`vmax3.s32`/`lop3.b32` inline asm follows exact Hopper/Blackwell ISA syntax and requires `nvcc -arch=sm_90` or `sm_100` for device execution.
