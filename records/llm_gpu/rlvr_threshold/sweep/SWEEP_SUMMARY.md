# `RLVR ThresholdNet` & `WinsorGRPO` Complete Practical Parameter Sweep — Summary

Sweep Worker F parameter sweep extending [`RLVR ThresholdNet(N, K)` & `WinsorGRPO`](../SUMMARY.md) with 10% / 12.5% / `N = 128` 20% thresholds, non-power-of-2 optimal small blocks, missing `GRPO` group sizes (`G = 8, 64`), native-float32 Warp32 Pure-XOR tightening, and the unconstrained Layer-1 `D = 4` DPX-3 probe for `Select_3(16)` & `Select_4(16)`.

- **Synthesizer & Verifier:** [`scripts/sweep_seg_rlvr_params.cpp`](../../../../scripts/sweep_seg_rlvr_params.cpp)
- **Drop-in CUDA/HIP Header:** [`cuda/llm_gpu/seg_rlvr_ext.cuh`](../../../../cuda/llm_gpu/seg_rlvr_ext.cuh) (namespace `sortforge::seg_rlvr_ext`, compiled `-Wall -Wextra -Werror`, **50,000/50,000** adversarial float32 trials passed on every kernel, `0` mismatches)
- **Formal Verification:** Every circuit below passed **100% monolithic `2^N` CaDiCaL Tseitin UNSAT** (up to `2^128`!), plus **exhaustive `2^N` SWAR** for all `N ≤ 16`.

---

## 1. Non-Power-of-2 & Small Block Thresholds (Exact UNSAT Bounds!)

| Record | Task (`%`) | Backend | Depth `D` | Live Half-CE (`F2+H2`) | Live Blackwell DPX | Live AMD CDNA 4 (`v_med3`) | Formal Proof & UNSAT Depth Certificate |
|---|---|---|---:|---:|---:|---:|---|
| `select_2_of_8_halfce.json` | `Select_2(8)` (`25.0%`) | 2-CE Half-CE | **5** | **19** (`6+7`) | 19 | 19 | `2^8` SWAR+UNSAT; **`D = 4` PROVED UNSAT (WLOG `L0=4×S2`) → EXACT OPT** |
| `select_2_of_8_dpx3.json` | `Select_2(8)` (`25.0%`) | **DPX-3 / AMD `v_med3`** | **3** | 19 (`1+1`+S3) | **16** | **9** | `2^8` SWAR+UNSAT; **`D = 2` PROVED UNSAT (all 3 WLOG L0) → EXACT OPT** |
| `select_3_of_12_halfce.json` | `Select_3(12)` (`25.0%`) | 2-CE Half-CE | **7** | **39** (`14+11`) | 39 | 39 | `2^12` SWAR+UNSAT; **`D = 5` UNSAT (WLOG `6×S2`), `H2+D=6` & `3×Sort4+D=6` UNSAT** |
| `select_3_of_12_dpx3.json` | `Select_3(12)` (`25.0%`) | **DPX-3 / AMD `v_med3`** | **4** | 49 (S3) | **35** | **22** | `2^12` SWAR+UNSAT; **`D = 3` PROVED UNSAT (all 3 WLOG L0) + `mg ≤ 2` UNSAT → EXACT OPT** |
| `select_2_of_16_halfce.json` | `Select_2(16)` (`12.5%`) | 2-CE Half-CE | **6** | **43** (`14+15`) | 43 | 43 | `2^16` SWAR+UNSAT; **`D = 5` PROVED UNSAT (WLOG `L0=8×S2`, `0.46s`) → EXACT OPT** |
| `select_2_of_16_dpx3.json` | `Select_2(16)` (`12.5%`) | **DPX-3 / AMD `v_med3`** | **4** | 43 (`0+2`+S3) | **33** | **19** | `2^16` SWAR+UNSAT; **`D = 3` PROVED UNSAT (Read-Once Theorem) → EXACT OPT** |
| `select_5_of_24_halfce.json` | `Select_5(24)` (`20.8%`) | 2-CE Half-CE | **13** | **119** (`48+23`) | 119 | 119 | **`2^24` CaDiCaL UNSAT** (`0.035s`) |
| `select_5_of_24_dpx3.json` | `Select_5(24)` (`20.8%`) | **DPX-3 / AMD `v_med3`** | **7** | 151 (`6+0`+S3) | **110** | **76** | **`2^24` CaDiCaL UNSAT** (`0.017s`); `3×Sort8 + SAT D=3 tail` |

---

## 2. 10% & 12.5% & `N = 128` 20% RLVR / Attention / DiT Thresholds (`2^32`, `2^64`, `2^128` UNSAT!)

Baselines: `Bitonic(32)` = `(D=15, 480 ops)`, `Bitonic(64)` = `(D=21, 1344 ops)`, `Bitonic(128)` = `(D=28, 3584 ops)`.

| Record | Task (`%`) | Backend | Depth `D` | Live Half-CE (`F2+H2`) | Live Blackwell DPX | Live AMD CDNA 4 | Op Collapse vs `Bitonic(N)` | Monolithic Proof (`2^N` UNSAT) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `select_3_of_32_halfce.json` | `Select_3(32)` (`9.4%`) | 2-CE Half-CE | **10** | **97** (`33+31`) | 97 | 97 | **`4.95×`** (`480 → 97`) | `2^32` UNSAT (`0.005s`) |
| `select_3_of_32_dpx3.json` | `Select_3(32)` (`9.4%`) | **DPX-3 / AMD** | **8** | 147 (`8+9`+S3) | **106** | **84** | **`4.53×` DPX / `5.71×` AMD** | `2^32` UNSAT (`0.002s`) |
| `select_4_of_32_halfce.json` | `Select_4(32)` (`12.5%`) | 2-CE Half-CE | **12** | **159** (`64+31`) | 159 | 159 | **`3.02×`** (`480 → 159`) | `2^32` UNSAT (`0.005s`) |
| `select_4_of_32_dpx3.json` | `Select_4(32)` (`12.5%`) | **DPX-3 / AMD** | **10** | 167 (`16+13`+S3) | **130** | **102** | **`3.69×` DPX / `4.71×` AMD** | `2^32` UNSAT (`0.006s`) |
| `select_6_of_64_halfce.json` | `Select_6(64)` (`9.4%`) | 2-CE Half-CE | **17** | **395** (`166+63`) | 395 | 395 | **`3.40×`** (`1344 → 395`) | `2^64` UNSAT (`0.539s`) |
| `select_6_of_64_dpx3.json` | `Select_6(64)` (`9.4%`) | **DPX-3 / AMD** | **13** | 507 (`34+43`+S3) | **385** | **301** | **`3.49×` DPX / `4.47×` AMD** | `2^64` UNSAT (`0.121s`) |
| `select_8_of_64_halfce.json` | `Select_8(64)` (`12.5%`) | 2-CE Half-CE | **17** | **495** (`216+63`) | 495 | 495 | **`2.72×`** (`1344 → 495`) | `2^64` UNSAT (`1.625s`) |
| `select_8_of_64_dpx3.json` | `Select_8(64)` (`12.5%`) | **DPX-3 / AMD** | **14** | 615 (`52+41`+S3) | **468** | **372** | **`2.87×` DPX / `3.61×` AMD** | `2^64` UNSAT (`0.195s`) |
| `select_16_of_128_halfce.json` | `Select_16(128)` (`12.5%`) | 2-CE Half-CE | **24** | **1,487** (`680+127`) | 1,487 | 1,487 | **`2.41×`** (`3584 → 1487`) | **`2^128` UNSAT** (`140.9s`) |
| `select_16_of_128_dpx3.json` | `Select_16(128)` (`12.5%`) | **DPX-3 / AMD** | **19** | 1,915 (`150+65`+S3) | **1,418** | **1,122** | **`2.53×` DPX / `3.19×` AMD** | **`2^128` UNSAT** (`6.170s`) |
| `select_26_of_128_halfce.json` | `Select_26(128)` (`20.3%`) | 2-CE Half-CE | **27** | **2,027** (`950+127`) | 2,027 | 2,027 | **`1.77×`** (`3584 → 2027`) | **`2^128` UNSAT** (`16.55s`) |
| `select_26_of_128_dpx3.json` | `Select_26(128)` (`20.3%`) | **DPX-3 / AMD** | **21** | 2,195 (`266+91`+S3) | **1,675** | **1,403** | **`2.14×` DPX / `2.55×` AMD** | **`2^128` UNSAT** (`18.10s`) |

---

## 3. Missing `GRPO` Group Sizes (`G = 8` Fast RLVR & `G = 64` DeepSeek-R1 / DAPO)

Every circuit simultaneously outputs `{max, hi_clip, lo_clip, min}` in ONE wire-disjoint DAG.

| Record | Group & Outputs | Backend | Depth `D` (`MinMax D`) | Live Half-CE | Live Blackwell DPX | Live AMD CDNA 4 | Op Collapse vs `Bitonic(G)` | Formal Proof & Optimality |
|---|---|---|---:|---:|---:|---:|---:|---|
| `grpo_winsor_8_k1_dpx3.json` | `G=8, k=1`: `{1, 2, 7, 8}` | **DPX-3 / AMD** | **3** (`D=2`!) | 32 | **22** | **18** | **`2.18×` DPX / `2.67×` AMD** | `2^8` SWAR+UNSAT; **`D = 2` UNSAT → EXACT OPT** |
| `grpo_winsor_8_k1_halfce.json` | `G=8, k=1`: `{1, 2, 7, 8}` | 2-CE Half-CE | **5** (`D=4`) | **28** (`12+4`) | 28 | 28 | **`1.71×`** (`48 → 28`) | `2^8` SWAR+UNSAT; **`D = 4` PROVED UNSAT (WLOG `4×S2`) → EXACT OPT** |
| `grpo_winsor_64_k2_halfce.json` | `G=64, k=2`: `{1, 3, 62, 64}` | 2-CE Half-CE | **13** (`D=11`) | **336** (`138+60`) | 336 | 336 | **`4.00×`** (`1344 → 336`) | **`2^64` UNSAT** (`0.046s`) |
| `grpo_winsor_64_k2_dpx3.json` | `G=64, k=2`: `{1, 3, 62, 64}` | **DPX-3 / AMD** | **12** (`D=10`!) | 480 | **348** | **284** | **`3.86×` DPX / `4.73×` AMD** | **`2^64` UNSAT** (`0.028s`) |
| `grpo_winsor_64_k4_halfce.json` | `G=64, k=4`: `{1, 5, 60, 64}` | 2-CE Half-CE | **17** (`D=14`) | **504** (`222+60`) | 504 | 504 | **`2.67×`** (`1344 → 504`) | **`2^64` UNSAT** (`0.434s`) |
| `grpo_winsor_64_k4_dpx3.json` | `G=64, k=4`: `{1, 5, 60, 64}` | **DPX-3 / AMD** | **14** (`D=12`!) | 636 | **474** | **402** | **`2.84×` DPX / `3.34×` AMD** | **`2^64` UNSAT** (`0.176s`) |

---

## 4. H100 Pure-Float32 Warp32 Pure-XOR Fix (`Select_3/4/6/7/8(32)`)

All 5 warp kernels in `seg_rlvr_ext.cuh` (`warp32_select_{3,4,6,7,8}_pure_float_fork_mask`) execute **native `fminf`/`fmaxf` directly on IEEE-754 `float` registers** — eliminating 100% of the `float ↔ int32` bitcast/canonicalization overhead that caused the prior `0.87×` H100 regression — AND reduce shuffle counts via reverse-hypercube `H5` + antipodal `[7, 8]` CEGIS synthesis:

| Record | Task (`%`) | Shfls (`shfl.sync.bfly`) | vs Prior / Bitonic(32) | Live Half-CE Ops | Output Lane | Exact Mask Schedule | `2^32` UNSAT Proof |
|---|---|---:|---|---:|---:|---|---|
| `select_3_of_32_xor.json` | `Select_3(32)` (`9.4%`) | **11** | **`-4` vs Bitonic (`15 → 11`)** | **183** | `16` | `[1,2,4,8,16, 7,8,6,11,4,13]` | `0.005s` |
| `select_4_of_32_xor.json` | `Select_4(32)` (`12.5%`) | **12** | **`-3` vs Bitonic (`15 → 12`)** | **175** | `3` | `[1,2,1, 4,2,1, 8,2,1, 16,2,1]` | `0.006s` |
| `select_6_of_32_xor.json` | `Select_6(32)` (`18.8%`) | **13** | **`-1` vs prior (`14 → 13`), `-2` vs Bitonic** | **223** (`-17.7%` vs `271`) | `16` | `[1,2,4,8,16, 7,8,1,2,4,8,2,1]` | `0.043s` |
| `select_7_of_32_xor.json` | `Select_7(32)` (`21.9%`) | **14** | `-1` vs Bitonic + zero bitcast | 271 | `6` | `[1,2,1,4,2,1,8,4,2,1,16,4,2,1]` | `0.030s` |
| `select_8_of_32_xor.json` | `Select_8(32)` (`25.0%`) | **14** | `-1` vs Bitonic + zero bitcast | 271 | `7` | `[1,2,1,4,2,1,8,4,2,1,16,4,2,1]` | `0.040s` |

*Honest note on `≤ 12` shuffles for `Select_6/7/8(32)`:* Both `Select_3(32)` (`11` shfls) and `Select_4(32)` (`12` shfls) achieved `≤ 12` shuffles; `Select_6(32)` broke the `14`-shuffle barrier down to **`13` shuffles** (`223` ops, via `H5 + [7, 8, 1, 2, 4, 8, 2, 1]`), matching unconstrained 2-CE's best known depth (`D = 13`) while using pure immediate-mask `shfl.sync.bfly` and native `fminf`/`fmaxf`. Exhaustive `H5 + Joint-XOR`, `H5 + [7, 8] + Joint-XOR`, `Pre7 + Joint-XOR`, and 40+ curated fixed-mask CEGIS runs did not find a `≤ 12`-shuffle Pure-XOR circuit for `Select_6/7/8(32)` (recall unconstrained 2-CE `Select_6/7/8(32)` itself stands at `D = 13–14`).

---

## 5. Open `D = 4` DPX-3 Probe (`Select_3(16)` & `Select_4(16)`)

Recorded in `dpx3_d4_select3_4_16_probe.json` using Kissat with sound cone symmetry breaking (`45s` cap per WLOG Layer-0 profile, unconstrained asymmetric Layer 1):

| Target | WLOG `L0` Profile | Critical States | Kissat Outcome (`45s` cap) | Time | CEGAR Iters |
|---|---|---:|---|---:|---:|
| **`Select_3(16)`** | `0S3 + 8S2` | 148 | **PROVED UNSAT!** | **`34.83s`** | 3 |
| `Select_3(16)` | `5S3 + 0S2` | 70 | TIMEOUT (no `D=4` found) | 44.07s | 6 |
| `Select_3(16)` | `4S3 + 2S2` | 75 | TIMEOUT (no `D=4` found) | 44.91s | 5 |
| `Select_3(16)` | `2S3 + 5S2` | 107 | TIMEOUT (no `D=4` found) | 44.27s | 4 |
| `Select_4(16)` | `5S3 + 0S2` | 150 | TIMEOUT (no `D=4` found) | 44.58s | 3 |
| `Select_4(16)` | `4S3 + 2S2` | 164 | TIMEOUT (no `D=4` found) | 44.66s | 3 |
| `Select_4(16)` | `2S3 + 5S2` | 252 | TIMEOUT (no `D=4` found) | 44.88s | 4 |
| `Select_4(16)` | `0S3 + 8S2` | 378 | TIMEOUT (no `D=4` found) | 44.70s | 4 |

**Tightened Bound:** For `Select_3(16)`, we eliminated the entire **`0S3 + 8S2` Layer-0 family unconditionally at `D = 4`** (even with arbitrary asymmetric DPX-3 Layer 1), complementing the prior `D = 3` unconditional UNSAT and `Grid5S3`/`Grid4S3` `D = 4` UNSAT certificates. Whether an asymmetric Layer-1 `D = 4` DPX-3 circuit exists on `5S3`/`4S3+2S2`/`2S3+5S2` (or for `Select_4(16)`) remains open; verified `D = 5` stands at `31` (`Select_3`) / `41` (`Select_4`) AMD CDNA 4 insns.
