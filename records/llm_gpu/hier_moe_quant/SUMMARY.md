# HierMoE-Net & TieredQuant-Net — Verified Records & Benchmark Summary

**38 formally verified comparator networks** (100% `CaDiCaL` Tseitin UNSAT up to `2^32`, cross-checked by exhaustive `2^8` / `2^16` / `9^4` bit-parallel SWAR) across **Unconstrained 2-CE**, **Pure Warp-XOR (`__shfl_xor_sync`)**, and **Hopper/Blackwell DPX 3-Input (`vmin3`/`vmax3` + `2× lop3.b32 0x96`)**, lowered to drop-in CUDA C++17/PTX in [`cuda/llm_gpu/hier_moe_quant.cuh`](../../../cuda/llm_gpu/hier_moe_quant.cuh) and benchmarked live on AVX2 (`Intel Core i3-12100`, single-threaded).

All networks use **descending wire convention** (`wire 0 = max`, `wire N-1 = min`).

---

## Part A — `HierMoE-Net`: DeepSeek-V3 / R1 Fused Group-Limited MoE Routing (`256 = 8×32 → Top-4g → Top-8`)

**Mathematical Sufficiency Theorem:** No expert ranked `>= 9` inside its 32-expert group can ever enter the global Top-8 across the 4 winning groups. Running a single fused dual-output `Top2_and_Top8(32)` network per group extracts `s_{g,1} + s_{g,2}` AND compresses `256 → 8×8 = 64` in one register-resident pass; `Top4(8)` selects the 4 winning groups (`4×8 = 32` — one warp); and a `4×8 → Top-8` multi-way merge finishes global Top-8 with **zero redundant group scans and zero shared-memory sorting**.

### Verified `HierMoE-Net` Catalog (11 Circuits)

| Stage / Circuit | Model | `N` | Depth `D` | Cost (`shfl` / `CE` / `DPX I`) | Baseline Comparison | Proof / Optimality |
|---|---|---:|---:|---|---|---|
| `HierMoE_Top2_and_Top8_Unord_32` | Warp-XOR | 32 | **12** | **12 shfls** | vs **23** separate `Top2+Top8` (`1.92×`), **15** `Bitonic(32)` | `2^32` CaDiCaL UNSAT (`5.1 ms`) |
| `HierMoE_Top2_and_Top8_Unord_32` | DPX-3 | 32 | **9** | **I=228** (`40 s3, 34 s2`) | Only **+4 insns** over `Top8(32)` (`224`); vs **318** separate `Top2+Top8`, **348** `Sort(32)` | `2^32` CaDiCaL UNSAT (`3.4 ms`) |
| `HierMoE_Top2_and_SortedTop8_32` | Warp-XOR | 32 | **14** | **14 shfls** | vs **23** separate (`1.64×`), **15** `Bitonic(32)` | `2^32` CaDiCaL UNSAT (`4.3 ms`) |
| `HierMoE_Top2_and_SortedTop8_32` | DPX-3 | 32 | **10** | **I=248** (`46 s3, 32 s2`) | vs **348** `DPX Sort(32)` (`-100 insns`) | `2^32` CaDiCaL UNSAT (`2.0 ms`) |
| `HierMoE_Top4_8` | Warp-XOR | 8 | **4** | **4 shfls** | vs **6** `Bitonic(8)` (`1.50×`) | **`D=3` UNSAT → `D=4` EXACT OPTIMAL** (`2^8`) |
| `HierMoE_Top4_8` | 2-CE | 8 | **4** | **14 CEs** | vs **19** `Sort(8)` (`-2D`) | **`D=3` UNSAT → `D=4` EXACT OPTIMAL** (`2^8`) |
| `HierMoE_Top4_8` | DPX-3 | 8 | **3** | **I=24** (`5 s3, 2 s2`) | vs **32** `DPX Sort(8)` (`-1D`) | **`D=2` UNSAT → `D=3` EXACT DEPTH OPTIMAL** (`2^8`) |
| `HierMoE_Merge4x8_Top8_Unord` | Warp-XOR | 32 | **5** | **5 shfls** (`[15,4,2,1,23]`) | vs **15** `Bitonic(32)` (**`3.00×`**) | `9^4` CaDiCaL UNSAT + SWAR |
| `HierMoE_Merge4x8_Top8_Unord` | DPX-3 | 32 | **4** | **I=96** (`12 s3, 24 s2`) | vs **224** `DPX Top8(32)` (**`2.33×`**, `-4D`) | `9^4` CaDiCaL UNSAT + SWAR |
| `HierMoE_Merge4x8_SortedTop8` | Warp-XOR | 32 | **8** | **8 shfls** (`[15,4,2,1,23,4,2,1]`) | vs **15** `Bitonic(32)` (`1.88×`), **14** `SortedTop8(32)` | `9^4` CaDiCaL UNSAT + SWAR |
| `HierMoE_Merge4x8_SortedTop8` | DPX-3 | 32 | **6** | **I=120** (`18 s3, 24 s2`) | vs **248** `DPX SortedTop8(32)` (**`2.07×`**, `-4D`) | `9^4` CaDiCaL UNSAT + SWAR |

* **Key Fusion Trick (`mask = 6` / `+2 Sort2`):** Merging two sorted 8-element halves antipodally (`mask = 23` in Warp-XOR or 8 `Sort2` in DPX) leaves the global Top-2 trapped inside `{0, 1, 6, 7}`. Pairing `(0, 6)` and `(1, 7)` shares the exact XOR mask `6` (`0^6=6, 1^7=6`), upgrading `Top8(32)` into fused `Top2_and_Top8_Unord(32)` in **1 shuffle** (Warp-XOR) or **+4 instructions** (DPX-3)!
* **End-to-End 100,000-Trial DeepSeek-V3 `256`-Expert Verification:** **0 / 100,000 mismatches** across 60k sigmoid logits, 20k heavy quantized ties (2–8 levels), 10k all-equal + sparse spikes / tied group sums, and 10k extreme / `-0.0` / `+0.0` / subnormal vectors (verified for Warp-XOR Sorted, DPX-3 Sorted, and Warp-XOR Unordered-Merge pipelines).

---

## Part B — `TieredQuant-Net`: Blackwell `NVFP4` (`B=16`), OCP `MXFP4` (`B=32`), Bipolar Winsorization & Simultaneous IQR

**Standard-Form WLOG & Universal DPX-3 Depth-3 Impossibility Theorems:**
1. Every tiered partition (`OutlierScale_k`, `BipolarTrim_k`, `Top2_and_Top8`) and exact order-statistic predicate (`IQR`) is 100% WLOG in standard form (`a < b` for `Sort2`, `a < b < c` for `Sort3`) via wire-relabeling against sorted Boolean inputs `1^c 0^{N-c}`.
2. For all `N = 16 > 9` and any exact `(p+1)`-th order statistic with `p ∈ {1, 2, 3}`, an adversary cone argument over Layer-1 fan-in `≤ 9` proves **`D_DPX >= 4` (`D = 3` UNSAT)** for **all five** `N = 16` tasks.

### Verified `TieredQuant-Net` Catalog — `N = 16` (15 Circuits + Exact UNSAT Bounds)

| Task (`N=16`) | Unconstrained 2-CE `(D, C)` | 2-CE Lower Bound | Warp-XOR `D` (`shfls`) | Warp-XOR LB | DPX-3 `(D, I, s3/s2)` | DPX-3 Lower Bound |
|---|---|---|---|---|---|---|
| `NVFP4_OutlierScale_16_k1` (`w0 >= w1 >= rest`) | **(6, 29)** `[-51.7% CEs]` | `D=4` CaDiCaL UNSAT (`1.7s`) | **7** `[vs 10]` | `D=4` CaDiCaL UNSAT (`6.5s`) | **(4, 44)** `9 s3, 4 s2` `[-60.7% I]` | **`D=3` UNSAT → `D=4` EXACT DEPTH OPTIMAL** |
| `NVFP4_OutlierScale_16_k2` (`{0,1} >= w2 >= rest`) | **(7, 31)** `[-48.3% CEs]` | **`D=5` CaDiCaL UNSAT (`32.0s`)** | **9** `[vs 10]` | `D=4` CaDiCaL UNSAT (`15.7s`) | **(5, 58)** `11 s3, 7 s2` `[-48.2% I]` | `D=3` UNSAT (`D >= 4`) |
| `BipolarTrim_16_k1` (`w0>=w1>=mid>=w14>=w15`) | **(6, 38)** `[-36.7% CEs]` | `D=4` CaDiCaL UNSAT (`2.0s`) | **7** `[vs 10]` | `D=4` CaDiCaL UNSAT (`5.2s`) | **(5, 64)** `15 s3, 2 s2` `[-42.9% I]` | `D=3` UNSAT (`D >= 4`) |
| `BipolarTrim_16_k2` (`{0,1}>=2>=mid>=13>={14,15}`) | **(7, 42)** `[-30.0% CEs]` | `D=5` UNSAT by monotonicity (`k2`) | **9** `[vs 10]` | `D=4` UNSAT by monotonicity (`k2`) | **(6, 84)** `16 s3, 10 s2` `[-25.0% I]` | `D=3` UNSAT (`D >= 4`) |
| `IQR_16` (`w[3]=4th-max, w[12]=13th-max`) | **(9, 51)** `[-15.0% CEs]` | `D=4` CaDiCaL UNSAT (`3.1s`) | **9** `[vs 10]` | `D=3` Fan-in UNSAT (`D >= 4`) | **(7, 92)** `16 s3, 14 s2` `[-17.9% I]` | `D=3` UNSAT (`D >= 4`) |

*(Baselines for `N=16`: Optimal `Sort(16)` = `D=9, C=61` / `D=10, C=60`; `Bitonic(16)` = `10 shfls`; `DPX Sort(16)` = `D=7, I=112`. All 15 `N=16` circuits verified by BOTH `EXACT_CADICAL_TSEITIN_2^16_UNSAT` AND `EXHAUSTIVE_SWAR_2^16`.)*

### Verified `TieredQuant-Net` Catalog — `N = 32` (12 Circuits, All `2^32` CaDiCaL Tseitin UNSAT)

| Task (`N=32`) | Unconstrained 2-CE `(D, C)` | Warp-XOR `D` (`shfls`) | DPX-3 `(D, I, s3/s2)` | Key Structural Insight |
|---|---|---|---|---|
| `MXFP4_OutlierScale_32_k2` (`{0,1}>=2>=rest`) | **(11, 67)** `[-63.8% CEs]` | **12** `[vs 15]` | **(8, 126)** `23 s3, 17 s2` `[-63.8% I, -3D]` | 2× `NVFP4_k2` + 6-wire tiered merge |
| `MXFP4_OutlierScale_32_k4` (`{0..3}>=4>=rest`) | **(15, 96)** `[-48.1% CEs]` | **14** `[vs 15]` | **(11, 182)** `36 s3, 19 s2` `[-47.7% I]` | 2× `TieredSelect(16;[4,5])` + 10-wire merge |
| `BipolarTrim_32_k2` (`{0,1}>=2>=mid>=29>={30,31}`) | **(12, 93)** `[-49.7% CEs]` | **13** `[vs 15]` | **(9, 182)** `33 s3, 25 s2` `[-47.7% I, -2D]` | Simultaneous antipodal **`mask=18`**: `{0,1,2}^18={18,17,16}` AND `{13,14,15}^18={31,30,29}`! |
| `IQR_32` (`w[7]=8th-max, w[24]=25th-max`) | **(13, 152)** `[-17.8% CEs, -1D]` | **14** `[vs 15]` | **(10, 284)** `50 s3, 42 s2` `[-18.4% I, -1D]` | Single **`mask=23`** does antipodal Top-8 & Bot-8 in parallel, then 3-ary/binary min+max tree |

*(Baselines for `N=32`: `Sort(32)` = `D=14, C=185`; `Bitonic(32)` = `15 shfls`; `DPX Sort(32)` = `D=11, I=348`.)*

---

## Part C — Live AVX2 Quantization SQNR, Throughput & Routing Benchmarks

Measured on **Intel Core i3-12100** (single-threaded AVX2 + F16C, `rdtscp` + `steady_clock`). Full JSON: [`benchmark_results.json`](benchmark_results.json).

### 1. NVFP4 (`E2M1, B=16`) & MXFP4 (`E2M1, B=32`) Quantization SQNR (dB) on Heavy-Tailed LLM Activations (`1,048,576` elements/dist)

| Activation Distribution | NVFP4 `absmax` | NVFP4 `k=1` | NVFP4 `k=2` (**Gain**) | MXFP4 `absmax` | MXFP4 `k=2` | MXFP4 `k=4` (**Gain**) |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian + 1% 15× Pareto Outliers | 22.46 dB | 30.50 dB | **32.82 dB (+10.36 dB)** | 19.84 dB | 30.78 dB | **32.46 dB (+12.63 dB)** |
| Llama-3-like (1.5% 25× Pareto) | 24.23 dB | 33.62 dB | **38.61 dB (+14.37 dB)** | 21.55 dB | 35.02 dB | **38.67 dB (+17.12 dB)** |
| Qwen3-like (2% 40× Pareto) | 25.93 dB | 34.85 dB | **41.94 dB (+16.01 dB)** | 23.36 dB | 36.47 dB | **43.38 dB (+20.02 dB)** |
| Pure Heavy-Tail Student-t (`df=2.5`) | 21.49 dB | 25.50 dB | **27.41 dB (+5.92 dB)** | 19.65 dB | 25.04 dB | **26.99 dB (+7.34 dB)** |

### 2. Live AVX2 `TieredQuant-Net` Throughput (Single Core, 8-Block SoA Vectorized)

| Kernel | Throughput | Cycles / Block | Speedup vs AVX2 `Bitonic` | Speedup vs Scalar `std::sort` |
|---|---:|---:|---:|---:|
| `NVFP4_OutlierScale_16_k1` (`29 CEs`) | **304.9 Mblk/s** | **10.83** | **2.42×** | **13.14×** |
| `NVFP4_OutlierScale_16_k2` (`31 CEs`) | **291.2 Mblk/s** | **11.34** | **2.31×** (`7.57×` vs `nth_element`) | **12.53×** |
| `BipolarTrim_16_k2` (`42 CEs`) | **224.1 Mblk/s** | **14.73** | **1.78×** | **9.66×** |
| `IQR_16` (`51 CEs`) | **192.2 Mblk/s** | **17.18** | **1.52×** | **8.28×** |
| `AVX2 Bitonic(16)` baseline (`80 CEs`) | 126.2 Mblk/s | 26.17 | 1.00× | 5.44× |
| `MXFP4_OutlierScale_32_k2` (`67 CEs`) | **126.2 Mblk/s** | **26.17** | **3.09×** | **13.43×** |
| `MXFP4_OutlierScale_32_k4` (`96 CEs`) | **94.6 Mblk/s** | **34.90** | **2.32×** | **10.06×** |
| `BipolarTrim_32_k2` (`93 CEs`) | **98.1 Mblk/s** | **33.65** | **2.40×** | **10.44×** |
| `IQR_32` (`152 CEs`) | **64.9 Mblk/s** | **50.92** | **1.59×** | **6.90×** |
| `AVX2 Bitonic(32)` baseline (`240 CEs`) | 40.8 Mblk/s | 80.89 | 1.00× | 4.34× |

### 3. Live DeepSeek-V3 `256`-Expert Fused `HierMoE-Net` Routing Throughput (Single Core AVX2)

| Router Implementation | Total CEs / Token | Throughput | Cycles / Token | Speedup |
|---|---:|---:|---:|---:|
| **Fused `HierMoE-Net` (Pruned 2-CE AVX2)** | **1,361** (`8×159 + 14 + 75`) | **2,411.8 Ktok/s** | **1,369** | **2.90× vs Bitonic / 2.79× vs `partial_sort`** |
| **Fused `HierMoE-Net` (Warp-XOR AVX2)** | 1,936 | **1,983.3 Ktok/s** | **1,665** | **2.38× vs Bitonic / 2.29× vs `partial_sort`** |
| Naive 2-Pass `std::partial_sort` (CPU) | — | 864.4 Ktok/s | 3,820 | 1.04× |
| Naive 2-Pass `Bitonic(32→8→128)` (AVX2) | 3,736 | 831.9 Ktok/s | 3,969 | 1.00× |

---

## CUDA / PTX Verification & Caveats

* **Header Verification:** [`cuda/llm_gpu/hier_moe_quant.cuh`](../../../cuda/llm_gpu/hier_moe_quant.cuh) was compile-tested under strict `g++ -std=c++17 -O2 -Wall -Wextra -Werror` and functionally verified via a 32-lane lockstep `ucontext` warp simulator:
  * `deepseek_v3_hier_moe_route_256<true/false>`: **200 / 200 live warp trials (0 mismatches)** on normal + heavy-tie inputs.
  * `nvfp4_outlier_quant_16<1,2>` & `mxfp4_outlier_quant_32<2,4>`: **200 / 200 live warp trials (0 mismatches)**.
  * All 14 Hopper/Blackwell DPX-3 primitives + `float_to_sortable_i32`: **2,000 / 2,000 live trials (0 mismatches)**.
* **Caveats:**
  1. `nvcc` is not installed on this CPU-only Linux host, so SM90/SM100 PTX assembly (`vmin3.s32` / `vmax3.s32` / `lop3.b32 0x96`) is verified syntactically and functionally via exact C++17 emulation, not compiled through `ptxas`.
  2. Exact depth optimality (`D-1` UNSAT proved) holds for `HierMoE_Top4_8` (all 3 models) and `NVFP4_OutlierScale_16_k1` DPX-3 (`D=4`). For other `N=16` tasks, exact UNSAT lower bounds leave a narrow 1–2 layer gap (`2-CE`: `D=4/5` UNSAT vs `D=6/7` circuits; `DPX-3`: `D=3` UNSAT vs `D=5/6/7` circuits) where closing `D-1` UNSAT requires longer SAT runs.
