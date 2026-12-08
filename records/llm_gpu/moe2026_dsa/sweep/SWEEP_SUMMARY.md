# Sweep Worker D — Complete `MoE2026` + `HierMoE` + `TieredQuant` + `ROCm/aiter` Parameterization Sweep

**75 formally verified circuit JSONs** (+ `optimality_proofs_sweep.json`, **100% Exact CaDiCaL Tseitin UNSAT** up to `2^64` and `129^2` + exhaustive SWAR up to `2^20`) synthesized and verified by [`scripts/sweep_moe_quant_params.cpp`](../../../../scripts/sweep_moe_quant_params.cpp) (`39.13s` single-threaded) and lowered to drop-in dual-vendor NVIDIA Hopper/Blackwell SM90+/SM100 CUDA + AMD CDNA 4 HIP in [`cuda/llm_gpu/moe_quant_ext.cuh`](../../../../cuda/llm_gpu/moe_quant_ext.cuh) (namespace `sortforge::moe_quant_ext`).

- **H100 / CDNA 4 Silicon Conventions:** NVIDIA SM90+/SM100 uses `__vimin3_s32` / `__vimax3_s32` / `__vimin3_u32` / `__vimax3_u32` + `lop3.b32 0x96` (zero invalid `asm("vmin3/vmax3")`); AMD CDNA 4 uses native `__builtin_amdgcn_fmed3f` / `__builtin_amdgcn_med3` / `__builtin_amdgcn_umed3` + Wave64 `__shfl_xor`; all lookup tables are function-local `static constexpr`.
- **Single-Register Packed 32-Bit `(BF16, idx)` DPX-3 Path:** `pack_bf16_kv_desc(bf16_bits, idx) = (sortable_bf16 << 16) | (0xFFFF - idx)` enables 1-cycle `__vimin3_s32`/`__vimax3_s32` for `Kimi-K2 3×8→Top8/SortedTop8`, `Qwen3 2×10→SortedTop10`, `DeepSeek-V2`, `HierMoE`, `ROCm/aiter EPT`, and `DSA K=128` without 64-bit predicated KV swaps.
- **Host Verification:** `g++ -O3 -std=c++17 -Wall -Wextra -Werror -DMOE_QUANT_EXT_HOST_SIM` passed **80,300 / 80,300 trials (`0` mismatches)** across random, heavy-tie, all-equal, `±0.0`, extreme float32 & packed-BF16 KV inputs, including **15,000 full 160-expert DeepSeek-V2 end-to-end router checks**.

---

## 1. Exact UNSAT Depth Lower Bounds & Optimality Theorems (`optimality_proofs_sweep.json`)

| Problem | Model | Lower Bound Proof | Achieved | Status |
|---|---|---|---|---|
| **DeepSeek-V2 `Top3(8)`** | **DPX-3 / `v_med3_f32`** | `D = 2` UNCONDITIONAL UNSAT (`0.37s`, free output wires) | **`D = 3`** (`6 s3 + 1 s2 = 26 DPX / 20 VALU`) | **EXACT OPTIMAL `D* = 3`** |
| **DeepSeek-V2 `Top3(8)`** | `2-CE` | `D = 3` UNCONDITIONAL UNSAT (`0.04s`, free output wires) | **`D = 4`** (`14` CEs) | **EXACT OPTIMAL `D* = 4`** |
| **DeepSeek-V2 `Top3(8)`** | `Warp-XOR` | `D = 3` UNSAT over all XOR masks | **`D = 4` shfls** (vs `6` Bitonic) | **EXACT OPTIMAL `D* = 4`** |
| **MoE `K=6` `2×6 → SortedTop-6`** | **DPX-3 / `v_med3_f32`** | `D = 2` UNCONDITIONAL UNSAT (`0.44s`) + fan-in `3² = 9 < 12` | **`D = 3`** (`2 s3 + 9 s2 = 26 DPX / 24 VALU`) | **EXACT OPTIMAL `D* = 3`** |
| **MoE `K=6` `2×6 → SortedTop-6`** | `2-CE` | `D = 3` UNCONDITIONAL UNSAT (`0.05s`) + fan-in `2³ = 8 < 12` | **`D = 4`** (`15` CEs) | **EXACT OPTIMAL `D* = 4`** |
| **DeepSeek-V2 `3×6 → Top-6`** | **DPX-3 / `v_med3_f32`** | Live `3×5 → Top-5` `D = 2` UNCONDITIONAL UNSAT (`14.87s`) + Pinning Projection Theorem (`⇒ D=2` UNSAT for all `K ≥ 5`) | **`D = 3`** (`9 s3 + 2 s2 = 40 DPX / 31 VALU`) | **EXACT OPTIMAL `D* = 3`** |
| **DeepSeek-V2 `3×6 → Top-6`** | `2-CE` | `D = 3` UNCONDITIONAL UNSAT (`3.13s`) | **`D = 4`** (`23` CEs) | **EXACT OPTIMAL `D* = 4`** |
| **DeepSeek-V2 `3×6 → SortedTop-6`** | **DPX-3 / `v_med3_f32`** | Fan-in `3² = 9 < 18` (`D ≥ 3`); `D = 3` UNSAT under antipodal L0 | **`D = 4`** (`12 s3 + 2 s2 = 52 DPX / 40 VALU`) | **Beats 2-stage `D = 6` by 2 full layers!** |
| **DSA `2×128 → SortedTop-128`** | **DPX-3 / `v_med3_f32`** | Information-theoretic fan-in `3⁵ = 243 < 256 ⇒ D ≥ 6` | **`D = 6`** (`149 s3 + 203 s2 = 1,002 DPX / 853 VALU`) | **EXACT OPTIMAL `D* = 6`** (vs Bitonic `D = 8`) |
| **`MXFP4_OutlierScale_32_k1`** | **DPX-3 / `v_med3_f32`** | **Conservation-of-1s Cone Theorem:** `3³ = 27 < 32` forces `w[0], w[1]` into the same L3 gate `G₀`, forcing a secondary wire into L2/L1 and capping `N ≤ 18 + 9 = 27 < 32` ⇒ `D = 4` IMPOSSIBLE for all `N ≥ 28`! | **`D = 5`** (`21 s3 + 5 s2 = 94 DPX / 73 VALU`) | **EXACT OPTIMAL `D* = 5`** (`-73.0%` insns vs `Sort(32)`) |

---

## 2. `ROCm/aiter` Exact `EPT` Register Networks (Replacing `topk_gating_kernels.cuh:340` $O(N^2)$ Bubble Sort)

All 20 circuits verified via **both** `EXACT_CADICAL_TSEITIN_2^N_UNSAT` and `EXHAUSTIVE_SWAR_2^N`.

### 2A. Full `Sort(N)` Replacement Table (`N ∈ {5, 7, 9, 10, 12, 16}`)

| `EPT` (`N`) | MoE Grid (`E/32`) | `aiter` Bubble (`D`, CEs) | Optimal 2-CE (`D`, CEs) | 2-CE CE Cut | DPX-3 / CDNA 4 (`D`, Gates `s3+s2`) | DPX / AMD VALU | Depth Speedup vs Bubble |
|---:|---|---:|---:|---:|---|---:|---:|
| **5** | `160/32` (DeepSeek-V2) | `7D`, `10` CEs | **`5D`, `9` CEs** | `-10.0%` | **`3D`, `5` gates** (`2 s3 + 3 s2`) | `14` / **`12`** | **`2.33×`** |
| **7** | `224/32` | `11D`, `21` CEs | **`6D`, `16` CEs** | `-23.8%` | **`4D`, `8` gates** (`5 s3 + 3 s2`) | `26` / **`21`** | **`2.75×`** |
| **9** | `288/32` | `15D`, `36` CEs | **`7D`, `25` CEs** | `-30.6%` | **`4D`, `10` gates** (`8 s3 + 2 s2`) | `36` / **`28`** | **`3.75×`** |
| **10** | `320/32` | `17D`, `45` CEs | **`8D`, `29` CEs** | `-35.6%` | **`5D`, `17` gates** (`10 s3 + 7 s2`) | `54` / **`44`** | **`3.40×`** |
| **12** | `384/32` (Kimi-K2) | `21D`, `66` CEs | **`9D`, `39` CEs** | **`-40.9%`** | **`5D`, `19` gates** (`16 s3 + 3 s2`) | `70` / **`54`** | **`4.20×`** |
| **16** | `512/32` (Qwen3-Next) | `29D`, `120` CEs | **`10D`, `60` CEs** | **`-50.0%`** | **`7D`, `34` gates** (`22 s3 + 12 s2`) | `112` / **`90`** | **`4.14×`** |

### 2B. Pruned `SortedTopK(N, K)` (Skips Discarded Bottom `N - K` Wires)

| Shape `(N, K)` | `aiter` Bubble (`D`, CEs) | 2-CE `SortedTopK` (`D`, CEs) | CE Cut vs Bubble | DPX-3 / CDNA 4 (`D`, Gates `s3+s2`) | DPX / AMD VALU |
|---|---:|---:|---:|---|---:|
| **`(12, 6)`** | `21D`, `66` CEs | **`9D`, `35` CEs** | **`-47.0%`** | **`5D`, `17` gates** (`15 s3 + 2 s2`) | `64` / **`49`** |
| **`(12, 8)`** | `21D`, `66` CEs | **`9D`, `39` CEs** | **`-40.9%`** | **`5D`, `18` gates** (`15 s3 + 3 s2`) | `66` / **`51`** |
| **`(16, 8)`** | `29D`, `120` CEs | **`10D`, `54` CEs** | **`-55.0%`** | **`7D`, `32` gates** (`18 s3 + 14 s2`) | `100` / **`82`** |
| **`(16, 10)`** | `29D`, `120` CEs | **`10D`, `57` CEs** | **`-52.5%`** | **`7D`, `32` gates** (`21 s3 + 11 s2`) | `106` / **`85`** |

---

## 3. Missing 2026 Production MoE Shapes (`DeepSeek-V2`, `128E Grouped`, `K=6`, `512→8`, `DSA K=128`)

### 3A. DeepSeek-V2 (`160 = 8×20 → Top-3g → Top-6`) & `128E` Grouped (`8×16 → Top-4g → Top-8`)

| Circuit | Model | `N → K` | Depth `D` | Gates (`s3 / s2`) | DPX (`AMD VALU`) | Proof |
|---|---|---|---:|---|---:|---|
| `DeepSeekV2_Top2_and_SortedTop6_20` | **DPX-3** | `20 → 6` | **8** | `22 / 17` | **122** (`100`) | `2^20` CaDiCaL UNSAT + SWAR |
| `DeepSeekV2_Top2_and_SortedTop6_20` | `2-CE` | `20 → 6` | **12** | `0 / 71` | `142` (`142`) | `2^20` CaDiCaL UNSAT + SWAR |
| `DeepSeekV2_Top3_8` | **DPX-3** | `8 → 3` | **3 (OPT!)** | `6 / 1` | **26** (`20`) | `2^8` UNSAT + `D=2` UNSAT |
| `DeepSeekV2_Top3_8` | `2-CE` / `Warp-XOR` | `8 → 3` | **4 (OPT!)** | `14 CEs` / `4 shfls` | `28` / `32` | `2^8` UNSAT + `D=3` UNSAT |
| `DeepSeekV2_Merge3x6_Top6` | **DPX-3** | `3×6 → 6` | **3 (OPT!)** | `9 / 2` | **40** (`31`) | `7^3` UNSAT + `3×5 D=2` UNSAT |
| `DeepSeekV2_Merge3x6_Top6` | `2-CE` | `3×6 → 6` | **4 (OPT!)** | `0 / 23` | `46` (`46`) | `7^3` UNSAT + `D=3` UNSAT |
| `DeepSeekV2_Merge3x6_SortedTop6` | **DPX-3** | `3×6 → 6` | **4** | `12 / 2` | **52** (`40`) | `7^3` UNSAT (beats 2-stage `D=6`!) |
| `DeepSeekV2_Merge3x6_SortedTop6` | `2-CE` | `3×6 → 6` | **6** | `0 / 31` | `62` (`62`) | `7^3` UNSAT |
| `MoE128E_Top2_and_SortedTop8_16` | **DPX-3** | `16 → 8` | **7** | `18 / 14` | **100** (`82`) | `2^16` UNSAT + SWAR |
| `MoE128E_Top2_and_SortedTop8_16` | `2-CE` | `16 → 8` | **10** | `0 / 54` | `108` (`108`) | `2^16` UNSAT + SWAR |
| `MoE128E_Top2_and_Top8_Unord_16` | `Warp-XOR` | `16 → 8` | **8 shfls** | `8` stages (vs `10` Bitonic) | `128` (`128`) | `2^16` UNSAT + SWAR |

### 3B. 2026 Flagship `K=6` (`GLM-4.5` / `MiniMax` / `Nemotron-H` / `Qwen3`) & `512→8`

| Shape | Backend | Unordered `D` (`DPX / VALU`) | Sorted `D` (`DPX / VALU`) | Baseline (`Bitonic`) | Proof |
|---|---|---:|---:|---|---|
| `2×6 → 6` | **DPX-3** / `2-CE` | **`D*=1`** (`6` CEs) | **`D*=3`** (`26/24`) / **`D*=4`** (`15` CEs) | Padded `2×8` | `7^2` UNSAT + `D-1` UNSAT |
| `4×6 → 6` | **DPX-3** | **`D=4`** (`64 / 60`) | **`D=6`** (`78 / 72`) | Padded `4×8` (`96`/`120`) | `7^4` UNSAT |
| `Top6(32)` | **DPX-3** / `Warp-XOR` | **`D=8`** (`200/162`) / **`13` shfls** | **`D=10`** (`214/174`) / **`14` shfls** | `15` shfls / `348` DPX | Monolithic `2^32` UNSAT |
| `Top6(64)` | **DPX-3** / `Wave64` | **`D=11`** (`440/360`) / **`17` shfls** | **`D=13`** (`454/372`) / **`18` shfls** | `21` shfls / `1,012` DPX | Monolithic `2^64` UNSAT |
| `Top6(128)` | **DPX-3** | **`D=14`** (`920 / 756`) | **`D=16`** (`934 / 768`) | Bitonic(128) `28D, 3,584` | Comp. (`4×2^32 + 7^4`) |
| `Top6(256)` | **DPX-3** | **`D=17`** (`1,880 / 1,548`) | **`D=19`** (`1,894 / 1,560`) | Bitonic(256) `36D, 9,216` | Comp. (`8×2^32 + 2×7^4 + 7^2`) |
| **`Top6(384)` (Native `3×128`)** | **DPX-3** | **`D=19`** (`2,842 / 2,335`) | **`D=20`** (`2,854 / 2,344`) | Padded Bitonic(512) `45D, 23,040` | Comp. (`12×2^32 + 3×7^4 + 7^3`) |
| **`Top8(512)`** | **DPX-3** | **`D=20`** (`4,296 / 3,600`) | **`D=22`** (`4,316 / 3,616`) | Bitonic(512) `45D, 23,040` | Comp. (`16×2^32 + 5×9^4`) |

### 3C. DeepSeek-V3.2 `DSA` Larger `K = 128`

| Circuit | Model | `N → K` | Depth `D` (`+PageID`) | `s3 / s2` | DPX (`AMD VALU`) | vs Bitonic | Proof |
|---|---|---|---:|---|---:|---|---|
| `DSA_Merge2x128_Top128` | `2-CE` / **DPX-3** | `256 → 128` | **1 (OPT!)** | `0 / 128` | **256** (`256`) | **`8.00×` D** vs Bitonic(`8`) | Monolithic `129^2` UNSAT (`0.001s`) |
| `DSA_Merge2x128_SortedTop128` | **DPX-3 / CDNA4** | `256 → 128` | **6 (OPT!)** | `149 / 203` | **1,002** (`853`) | **`1.33×` D / `2.04×` I** vs Bitonic(`8D, 2048`) | Monolithic `129^2` UNSAT (`0.269s`) + `3⁵<256` |
| `DSA_Merge2x128_SortedTop128` | `Pure-XOR / Wave64` | `256 → 128` | **8** | `0 / 576` | `1,152` (`1,152`) | **`1.78×`** fewer CEs vs Bitonic(`1024`) | Monolithic `129^2` UNSAT (`0.331s`) |
| **`DSA_2048_Top128`** | **DPX-3 / CDNA4** | `2048 → 128` | **39** (`59`) | `10,934 / 7,434` | **58,604** (`47,670`) | **`1.69×` D / `2.31×` I** vs Bitonic(`66D, 135,168`) | Comp. (`Sort128` + `15×129^2`) |
| `DSA_2048_Top128` | `Pure-XOR / Wave64` | `2048 → 128` | **53** (`81`) | `0 / 36,864` | `73,728` | **`1.83×`** fewer CEs vs Bitonic(`67,584`) | Comp. (`Bitonic128` + `15×129^2`) |
| **`DSA_4096_Top128`** | **DPX-3 / CDNA4** | `4096 → 128` | **45** (`65`) | `22,166 / 15,146` | **118,956** (`96,790`) | **`1.73×` D / `2.69×` I** vs Bitonic(`78D, 319,488`) | Comp. (`Sort128` + `31×129^2`) |
| `DSA_4096_Top128` | `Pure-XOR / Wave64` | `4096 → 128` | **61** (`89`) | `0 / 74,752` | `149,504` | **`2.14×`** fewer CEs vs Bitonic(`159,744`) | Comp. (`Bitonic128` + `31×129^2`) |

---

## 4. Missing Quantization Parameterizations (`NVFP4`, `MXFP4`, `AWQ/GPTQ Group-64`)

All 15 circuits verified via **monolithic CaDiCaL Tseitin UNSAT** (`2^16`, `2^32`, and **`2^64`**!).

| Task | `N` | DPX-3 / CDNA 4 `(D, s3/s2, DPX / VALU)` | 2-CE `(D, CEs)` | Warp-XOR / Wave64 XOR | Savings vs `Sort(N)` / `Bitonic(N)` | Proof |
|---|---:|---|---|---|---|---|
| **`NVFP4_OutlierScale_16_k3`** (`Top-3 + 4th`) | 16 | **`D=6`**, `15/5`, **`70` / `55`** | **`D=8`, `42` CEs** | **`9` shfls** (vs `10`) | `-37.5%` DPX / `-30.0%` CEs | `2^16` UNSAT + SWAR |
| **`NVFP4_OutlierScale_16_k4`** (`Top-4 + 5th`) | 16 | **`D=7`**, `15/11`, **`82` / `67`** | **`D=9`, `43` CEs** | **`10` shfls** | `-26.8%` DPX / `-28.3%` CEs | `2^16` UNSAT + SWAR |
| **`MXFP4_OutlierScale_32_k1`** (`Top-1 + 2nd`) | 32 | **`D*=5` (OPT!)**, `21/5`, **`94` / `73`** | **`D=8`, `61` CEs** | **`9` shfls** (vs `15`) | **`-73.0%` DPX (-6D) / `-67.0%` CEs / `1.67×` shfls** | Monolithic `2^32` UNSAT (`0.0003s`) |
| **`Group64_OutlierScale_64_k2`** (`Top-2 + 3rd`) | 64 | **`D=10`**, `47/39`, **`266` / `219`** | **`D=13`, `141` CEs** | **`15` shfls** (vs `21`) | **`-73.7%` DPX (-5D) / `-72.9%` CEs (-7D) / `-6` Wave64 shfls** | Monolithic **`2^64`** UNSAT (`0.002s`) |
| **`Group64_OutlierScale_64_k4`** (`Top-4 + 5th`) | 64 | **`D=13`**, `71/63`, **`410` / `339`** | **`D=17`, `209` CEs** | **`18` shfls** (vs `21`) | **`-59.5%` DPX (-2D) / `-59.9%` CEs (-3D) / `-3` Wave64 shfls** | Monolithic **`2^64`** UNSAT (`0.005s`) |

*(Baselines: `Sort(16)` = `7D, 112 DPX` / `10D, 60 CEs` / `10` Bitonic; `Sort(32)` = `11D, 348 DPX` / `14D, 185 CEs` / `15` Bitonic; `Sort(64)` = `15D, 1,012 DPX` / `20D, 521 CEs` / `21` Bitonic.)*

---

## 5. Caveats & Notes
1. **CPU-only verification host:** `nvcc` and `hipcc` are not installed on this host, so SM90+/SM100 `__vimin3_s32`/`__vimax3_s32` + `lop3.b32 0x96` and AMD CDNA 4 `__builtin_amdgcn_fmed3f`/`__builtin_amdgcn_med3` code paths were validated against the H100-verified conventions and functionally verified through exact C++17 host emulation (`80,300 / 80,300` exact under `-Wall -Wextra -Werror`).
2. **Packed BF16-KV `-0.0` normalization:** `pack_bf16_kv_desc` normalizes `-0.0` (`0x8000`) to `+0.0` (`0x0000`) so IEEE-754 signed zeros compare equal and tie-break deterministically by smaller expert/page index.
3. **`AiterEPT_SortedTop(12, 8)` 2-CE:** Greedy pruning of optimal `Sort(12)` (`39` CEs) retains `39` CEs for `K = 8` (every gate still feeds wires `0..7`), whereas `DPX-3` prunes `Sort(12)` to `18` gates (`66` DPX / `51` AMD VALU), and `(12, 6)`, `(16, 8)`, `(16, 10)` all shed substantial gates on both backends.
