# `ThresholdNet(N, K)` & `WinsorGRPO` — 2026 RLVR Fork-Token Entropy Masking & Single-Wire Exact Order-Statistic Networks

Formally verified single-wire exact order-statistic networks (`Select_K(N)`), simultaneous `DAPO`/`WinsorGRPO` rollout-clipping DAGs, exact SAT UNSAT lower-bound certificates, dual-vendor **NVIDIA Blackwell `sm_100` DPX + AMD CDNA 4 `MI355X` Wave64 (`v_med3_f32`)** header, and live AVX2 8-way SIMD benchmarks for 2026 reasoning-RL (`GRPO`/`DAPO`/`GSPO` "80/20 Fork-Token Entropy Masking") and sparse-attention / DiT token pruning.

- **Synthesis, UNSAT Prover, Formal Verifier & AVX2 Benchmark:** [`scripts/synth_rlvr_threshold.cpp`](../../../scripts/synth_rlvr_threshold.cpp)
- **Dual-Vendor GPU Header (AMD CDNA 4 + NVIDIA SM90/SM100 DPX + Host-Sim):** [`cuda/llm_gpu/rlvr_threshold_net.cuh`](../../../cuda/llm_gpu/rlvr_threshold_net.cuh)
- **Verified JSON Catalog (24 circuits + AVX2 benchmark JSON):** [`records/llm_gpu/rlvr_threshold/`](./)

---

## 1. Key Architectural Insight: Single-Wire Half-CE & `v_med3_f32` Collapse

In 2026 RLVR gradient masking (keep top ~20% high-entropy fork tokens) and sparse-attention/DiT token pruning (keep top 20%–25%), **you do not need to permute or gather the top-$K$ elements into slots `0..K-1`**:
1. Computing only the **single scalar threshold $t_K = x_{(K)}$ (`wire 0`)** kills every comparator outside `wire 0`'s backward light-cone and turns partially live comparators into **1-op Half-CEs (`min` or `max`)** and **1-op 3-input DPX / AMD gates (`vmin3`, `vmax3`, and 1-cycle AMD float32 `v_med3_f32`)**.
2. Once $t_K$ is broadcast (`__shfl_sync` / `__shfl`), every lane computes an **exact tie-broken `K`-bit mask** with zero key-value packing inside the selection network:
   ```cpp
   gt_mask = ballot(v_i > t_K);
   eq_mask = ballot(v_i == t_K);
   rem     = K - popcount(gt_mask); // mathematically guaranteed: 1 <= rem <= popcount(eq_mask)
   keep_i  = (v_i > t_K) || (v_i == t_K && popcount(eq_mask & ((1ULL << lane) - 1)) < rem);
   ```
   This guarantees `popcount(keep_mask) == K` across **100% of IEEE-754 float32 inputs** (including all-equal ties, `-0.0f`/`+0.0f` mixes, subnormals, and `±inf`) while letting the selection network run on pure 32-bit floats (`v_med3_f32`) or canonicalized sortable `int32_t` (Blackwell DPX).

---

## 2. Exact UNSAT Depth & Op Lower Bounds (`N = 16`: `Select_3_of_16` & `Select_4_of_16`)

### Information-Theoretic Read-Once Fan-Out Theorem (`DPX-3` / `v_med3_f32`)
> **Theorem:** For every $K \in \{2, 3, \dots, 15\}$, no depth-3 circuit of 3-input order-statistic gates (`min3`, `med3`, `max3`, `min`, `max`), **even with arbitrary register fan-out**, can compute `Select_K(16)`.
> *Proof:* A depth-3 fan-in-3 tree has at most $3^3 = 27$ leaf occurrences over 16 variables, so at least $16 - (27 - 16) = 5$ variables appear **at most once** (and must appear exactly once). Fixing the other 11 inputs to $\max(0, K-3)$ ones and the rest zeros reduces the 5 read-once variables to a symmetric threshold $T_r^5$ with $r \in \{2, 3, 4\}$. No read-once formula of `{AND, OR, MAJ3}` on $m \ge 4$ variables computes any non-extremal symmetric threshold $T_r^m$ ($2 \le r \le m-1$). Thus **$D_{\text{DPX}}(\text{Select}_K(16)) \ge 4$**. $\square$

### Exact CaDiCaL SAT UNSAT Certificates (`Select_3_of_16` & `Select_4_of_16`)

| Target | Model | Proved UNSAT Certificate | Solver Time | Best Verified Upper Bound |
|---|---|---|---:|---|
| **`Select_3_of_16`** | 2-CE Comparator | **`D = 5` UNSAT** (ALL networks, WLOG `L0 = 8×Sort2`, 148 crit. states) | `2.957s` | **`D = 7`, `47` Half-CE ops** (`16` Full-CE + `15` Half-CE) |
| **`Select_3_of_16`** | 2-CE Comparator | **`H2 + D = 6` UNSAT** (`3.481s`), **`H3 + D = 6` UNSAT** (`0.090s`), **`4×Sort4 + D = 7` UNSAT** (`0.554s`) | `4.125s` | — |
| **`Select_3_of_16`** | 2-CE Op Bound (`H3, D=7`) | **`mid_gates <= 5` UNSAT** (`<=1..5`: `0.08s..1.57s`), **`mid_gates = 6` SAT** (`0.841s`) | `1.572s` | **Exact min-op on `H3 D=7` (`47` ops)** |
| **`Select_3_of_16`** | DPX-3 (`Sort3`/`Sort2`) | **`D = 3` UNSAT across ALL 4 WLOG Layer-0 profiles** (`5S3+0S2`, `4S3+2S2`, `2S3+5S2`, `0S3+8S2`) | `0.391s` total | **`D = 5`, `46` Blackwell DPX / `31` AMD CDNA 4 insns** |
| **`Select_3_of_16`** | DPX-3 (`Grid5S3`/`Grid4S3`) | **`D = 4` UNSAT** (BOTH wire-disjoint & arbitrary fan-out!) + **`D = 5, mid_gates = 1` SAT** (`0.043s`) | `0.052–0.073s` | **Exact min-op `mid_gates = 1` on `Grid5S3 D=5` (`31` AMD insns!)** |
| **`Select_4_of_16`** | 2-CE Comparator | **`D = 5` UNSAT** (ALL networks, WLOG `L0 = 8×Sort2`, 378 crit. states) | `28.740s` | **`D = 8`, `73` Half-CE ops** (`D = 9, 71` ops Antipodal) |
| **`Select_4_of_16`** | 2-CE Comparator | **`H2 + D = 6` UNSAT** (`2.252s`), **`H3 + D = 7` UNSAT** (`1.025s`), **`4×Sort4 + D = 7` UNSAT** (`1.598s`) | `4.875s` | — |
| **`Select_4_of_16`** | 2-CE Op Bound (`H3, D=8`) | **`mid_gates <= 4` UNSAT** (`0.21s..5.33s`) | `5.325s` | **`D = 8`, `73` Half-CE ops** |
| **`Select_4_of_16`** | DPX-3 (`Sort3`/`Sort2`) | **`D = 3` UNSAT across ALL 4 WLOG Layer-0 profiles** + **`Grid5S3/Grid4S3 D=4` UNSAT** (disjoint & fan-out) + **`2×Sort6+Sort4 D=5` UNSAT** (`0.049s`) | `0.614s` (`D=3`) | **`D = 5`, `64` Blackwell DPX / `41` AMD CDNA 4 insns** (`D=7, 56 DPX / 42 AMD` Antipodal) |

---

## 3. Complete Formally Verified Network Catalog (24 / 24 Verified)

Every `N = 16` circuit is verified by **both** exhaustive `2^16` bit-parallel SWAR and exact `2^16` CaDiCaL Tseitin UNSAT; every `N = 32` and `N = 64` circuit is verified **monolithically** by exact `2^32` / `2^64` CaDiCaL Tseitin UNSAT.

### 3A. 2026 80/20 RLVR Fork-Token Entropy Masking (`N = 16, 32, 64`)

| JSON Record | Task (`%`) | Backend | Depth `D` | Shfls | Live Half-CE (Full2+H2) | Live Blackwell DPX | Live AMD CDNA 4 (`v_med3`) | Op Collapse vs `Bitonic(N)` | Formal Proof (`2^N` UNSAT) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `select_3_of_16_halfce.json` | `Select_3(16)` (`18.8%`) | 2-CE Half-CE | **7** | — | **47** (`16+15`) | 47 | 47 | **`3.40×`** (`160 → 47`) | `2^16` SWAR + CaDiCaL (`0.002s`) |
| `select_3_of_16_dpx3.json` | `Select_3(16)` (`18.8%`) | **DPX-3 / AMD `v_med3`** | **5** | — | 65 (`0+2` + S3) | **46** | **31** | **`3.48×` DPX / `5.16×` AMD** | `2^16` SWAR + CaDiCaL (`0.003s`) |
| `select_4_of_16_halfce.json` | `Select_4(16)` (`25.0%`) | 2-CE Half-CE | **8** | — | **73** (`29+15`) | 73 | 73 | **`2.19×`** (`160 → 73`) | `2^16` SWAR + CaDiCaL (`0.005s`) |
| `select_4_of_16_dpx3.json` | `Select_4(16)` (`25.0%`) | **DPX-3 / AMD `v_med3`** | **5** | — | 85 (`2+2` + S3) | **64** | **41** | **`2.50×` DPX / `3.90×` AMD** | `2^16` SWAR + CaDiCaL (`0.005s`) |
| `select_6_of_32_halfce.json` | `Select_6(32)` (`18.8%`) | 2-CE Half-CE | **13** | — | **169** (`69+31`) | 169 | 169 | **`2.84×`** (`480 → 169`) | **`2^32` UNSAT** (`0.183s`) |
| `select_6_of_32_dpx3.json` | `Select_6(32)` (`18.8%`) | **DPX-3 / AMD `v_med3`** | **10** | — | 223 (`9+24` + S3) | **164** | **131** | **`2.93×` DPX / `3.66×` AMD** | **`2^32` UNSAT** (`0.020s`) |
| `select_6_of_32_xor.json` | `Select_6(32)` (`18.8%`) | Pure Warp-XOR | **14** | **14** | 271 (`120+31`) | 271 | 271 | `1.07×` shfl (`15 → 14`) / `1.77×` cone | **`2^32` UNSAT** (`0.033s`) |
| `select_7_of_32_halfce.json` | `Select_7(32)` (`21.9%`) | 2-CE Half-CE | **13** | — | **171** (`70+31`) | 171 | 171 | **`2.81×`** (`480 → 171`) | **`2^32` UNSAT** (`0.409s`) |
| `select_7_of_32_dpx3.json` | `Select_7(32)` (`21.9%`) | **DPX-3 / AMD `v_med3`** | **10** | — | 275 (`14+15` + S3) | **200** | **156** | **`2.40×` DPX / `3.08×` AMD** | **`2^32` UNSAT** (`0.035s`) |
| `select_7_of_32_xor.json` | `Select_7(32)` (`21.9%`) | Pure Warp-XOR | **14** | **14** | 271 (`120+31`) | 271 | 271 | `1.07×` shfl (`15 → 14`) / `1.77×` cone | **`2^32` UNSAT** (`0.032s`) |
| `select_8_of_32_halfce.json` | `Select_8(32)` (`25.0%`) | 2-CE Half-CE | **14** | — | **219** (`94+31`) | 219 | 219 | **`2.19×`** (`480 → 219`) | **`2^32` UNSAT** (`1.207s`) |
| `select_8_of_32_dpx3.json` | `Select_8(32)` (`25.0%`) | **DPX-3 / AMD `v_med3`** | **10** | — | 283 (`14+17` + S3) | **208** | **160** | **`2.31×` DPX / `3.00×` AMD** | **`2^32` UNSAT** (`0.044s`) |
| `select_8_of_32_xor.json` | `Select_8(32)` (`25.0%`) | Pure Warp-XOR | **14** | **14** | 271 (`120+31`) | 271 | 271 | `1.07×` shfl (`15 → 14`) / `1.77×` cone | **`2^32` UNSAT** (`0.052s`) |
| `select_13_of_64_halfce.json` | `Select_13(64)` (`20.3%`) | 2-CE Half-CE | **19** | — | **663** (`300+63`) | 663 | 663 | **`2.03×`** (`1344 → 663`) | **`2^64` UNSAT** (`9.085s`) |
| `select_13_of_64_dpx3.json` | `Select_13(64)` (`20.3%`) | **DPX-3 / AMD `v_med3`** | **15** | — | 835 (`66+31` + S3) | **614** | **494** | **`2.19×` DPX / `2.72×` AMD** | **`2^64` UNSAT** (`0.646s`) |
| `select_13_of_64_wave64_xor.json` | `Select_13(64)` (`20.3%`) | Wave64 XOR / `32×2` Warp | **20** | **20** (`14` on `32×2`!) | 831 (`384+63`) | 831 | 831 | `1.05×` Wave64 / **`1.50×` `32×2` shfls** | **`2^64` UNSAT** (`0.496s`) |
| `select_16_of_64_halfce.json` | `Select_16(64)` (`25.0%`) | 2-CE Half-CE | **19** | — | **679** (`308+63`) | 679 | 679 | **`1.98×`** (`1344 → 679`) | **`2^64` UNSAT** (`17.174s`) |
| `select_16_of_64_dpx3.json` | `Select_16(64)` (`25.0%`) | **DPX-3 / AMD `v_med3`** | **15** | — | 867 (`66+33` + S3) | **638** | **510** | **`2.11×` DPX / `2.64×` AMD** | **`2^64` UNSAT** (`1.050s`) |
| `select_16_of_64_dpx3_minop.json` | `Select_16(64)` (`25.0%`) | DPX-3 (Min-Op) | 16 | — | 815 (`112+49` + S3) | **632** | 544 | **`2.13×` DPX** | **`2^64` UNSAT** (`1.021s`) |
| `select_16_of_64_wave64_xor.json` | `Select_16(64)` (`25.0%`) | Wave64 XOR / `32×2` Warp | **20** | **20** (`14` on `32×2`!) | 831 (`384+63`) | 831 | 831 | `1.05×` Wave64 / **`1.50×` `32×2` shfls** | **`2^64` UNSAT** (`0.787s`) |

*Note on `Select_7_of_32` DPX-3 Pareto trade-off:* `Pair-Collapse DPX-3` achieves even lower op counts (**`176` DPX / `144` AMD** at `D = 11`), while `Antipodal2Way DPX-3` achieves minimum depth **`D = 10`** (`200` DPX / `156` AMD). On `Select_6_of_32`, our `3×Sort9+Sort5 + Depth-2 DPX Bitonic-6` wins on **both** depth (`D = 10`) and ops (**`164` DPX / `131` AMD**).

### 3B. 2026 `DAPO` Dynamic Sampling & `WinsorGRPO` Simultaneous Primitives (`G = 16, 32`)

Every circuit computes **all 4 values simultaneously** (`max`, `hi_clip`, `lo_clip`, `min`) in ONE wire-disjoint DAG, providing both the DAPO zero-variance prompt skip (`max == min`) and Winsorized clipping `[x_(G-k), x_(1+k)]`:

| JSON Record | Rollouts & Outputs | Backend | Depth `D` (`MinMax D`) | Live Half-CE | Live Blackwell DPX | Live AMD CDNA 4 | Op Collapse vs `Bitonic(G)` / `DPX Sort(G)` | Formal Proof (`2^G` UNSAT) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`grpo_winsor_16_k1_dpx3.json`** | `G=16, k=1`: `{x_(1), x_(2), x_(15), x_(16)}` | **DPX-3 / AMD `v_med3`** | **5** (`D=4`!) | 74 | **56** | **46** | **`2.86×` DPX / `3.48×` AMD** vs Bitonic (`2.00×` vs `DPX Sort_16`) | `2^16` SWAR + CaDiCaL (`0.003s`) |
| `grpo_winsor_16_k1_halfce.json` | `G=16, k=1`: `{x_(1), x_(2), x_(15), x_(16)}` | 2-CE Half-CE | **8** (`D=7`) | **72** (`30+12`) | 72 | 72 | **`2.22×`** vs Bitonic (`160 → 72`) | `2^16` SWAR + CaDiCaL (`0.003s`) |
| **`grpo_winsor_32_k2_dpx3.json`** | `G=32, k=2`: `{x_(1), x_(3), x_(30), x_(32)}` | **DPX-3 / AMD `v_med3`** | **8** (`D=6`!) | 232 | **156** | **126** | **`3.08×` DPX / `3.81×` AMD** vs Bitonic (`2.24×` vs `DPX Sort_32`) | **`2^32` UNSAT** (`0.010s`) |
| `grpo_winsor_32_k2_halfce.json` | `G=32, k=2`: `{x_(1), x_(3), x_(30), x_(32)}` | 2-CE Half-CE | **10** (`D=9`) | **160** (`66+28`) | 160 | 160 | **`3.00×`** vs Bitonic (`480 → 160`) | **`2^32` UNSAT** (`0.017s`) |

### 3C. Single-Wire Half-CE & `v_med3_f32` Collapse vs `TopK(N, K)` & `Bitonic(N)`

| Workload | `Bitonic(N)` (`D`, Ops) | `TopK(N, K)` (`D`, Ops) | `ThresholdNet` Half-CE (`D`, Ops) | `ThresholdNet` Blackwell DPX (`D`, Insns) | `ThresholdNet` AMD CDNA 4 (`D`, Insns) |
|---|---:|---:|---:|---:|---:|
| `Select_3(16)` (`18.8%`) | `(10, 160)` | `(5, 66)` (`SortedTop3_16` DPX) | **`(7, 47)`** (`-70.6%`) | **`(5, 46)`** (`-30.3%` vs `Top3`) | **`(5, 31)`** (**`-53.0%` vs `Top3`, `-80.6%` vs Bitonic!**) |
| `Select_6(32)` (`18.8%`) | `(15, 480)` | `(14, 288)` (unrolled `TopK(32,8)`) | **`(13, 169)`** (`-41.3%` vs `TopK`) | **`(10, 164)`** (`-65.8%` vs Bitonic) | **`(10, 131)`** (**`-72.7%` vs Bitonic!**) |
| `Select_13(64)` (`20.3%`) | `(21, 1344)` | `(20, 880)` (unrolled `TopK(64,16)`) | **`(19, 663)`** (`-24.7%` vs `TopK`) | **`(15, 614)`** (`-54.3%` vs Bitonic) | **`(15, 494)`** (**`-63.2%` vs Bitonic!**) |
| `WinsorGRPO(16, k=1)` | `(10, 160)` | `(7, 112)` (`DPX Sort_16`) | **`(8, 72)`** (`-55.0%`) | **`(5, 56)`** (`-65.0%`) | **`(5, 46)`** (**`-71.3%` vs Bitonic!**) |
| `WinsorGRPO(32, k=2)` | `(15, 480)` | `(11, 350)` (`DPX Sort_32`) | **`(10, 160)`** (`-66.7%`) | **`(8, 156)`** (`-67.5%`) | **`(8, 126)`** (**`-73.8%` vs Bitonic!**) |

---

## 4. Dual-Vendor Header Verification (`cuda/llm_gpu/rlvr_threshold_net.cuh`)

Compiled and dynamically verified with `-DRLVR_THRESHOLD_HOST_SIM` across **all 14 exported kernel functions** (`rlvr_select_{3,4}_of_16_dpx3`, `rlvr_select_{6,7,8}_of_32_dpx3`, `rlvr_select_{13,16}_of_64_dpx3`, `grpo_winsor_16_k1_dpx3`, `grpo_winsor_32_k2_dpx3`, `host_sim_warp32_fork_mask<{6,7,8}>`, `host_sim_wave64_fork_mask<{13,16}>`, and 2-reg NVIDIA `host_sim_warp32x2_fork_mask<{13,16}>`):
- **Exhaustive `2^16 = 65,536` binary inputs** on all `N = 16` functions: **65,536 / 65,536 (100.00%, 0 mismatches)**.
- **100,000 adversarial IEEE-754 float32 trials** (uniform continuous, heavy discrete ties, `-0.0f`/`+0.0f` all-equal mixes, subnormals, `±FLT_MIN`, `±FLT_MAX`, `±INFINITY`, and heavy-tailed 80/20 RLVR entropy spikes): **1,600,000 / 1,600,000 assertions passed (0 mismatches)**, with **`popcount(keep_mask) == K` on 100.00% of trials** and exact lower-lane-ID tie-breaking.

---

## 5. Live AVX2 8-Way SIMD Benchmark (`benchmark_avx2_rlvr.json`)

Measured on live **12th Gen Intel Core i3-12100 (AVX2 + FMA, Golden Cove)**, single-threaded, median of 7 timed passes over **32,768 chunks/pass** (`4,096 × 8` SoA groups) on realistic 80/20 RLVR fork-token entropy distributions with exact ties and 10% DAPO zero-variance prompts. **All SIMD baselines (`Bitonic`, `TopK`, and ours) are 100% constant-index unrolled for strictly apples-to-apples register allocation**, with **0 / 131,072 mismatches** verified against `std::nth_element`.

| Workload | Method | SIMD Ops | `ns / chunk` | `cyc / chunk` | Speedup vs `std::nth_element` | Speedup vs `AVX2 Bitonic` | Speedup vs `AVX2 TopK` |
|---|---|---:|---:|---:|---:|---:|---:|
| **RLVR 80/20 (`32 → 6`)** | `std::nth_element` (scalar + mask) | — | `288.80` | `953.66` | `1.00×` | — | — |
| | `AVX2 Bitonic(32)` (unrolled) | 480 | `10.55` | `34.81` | `27.4×` | `1.00×` | — |
| | `AVX2 TopK(32, 8→6)` (unrolled) | 288 | `7.70` | `25.35` | `37.6×` | `1.37×` | `1.00×` |
| | **`AVX2 ThresholdNet(32, 6)` (net-only)** | **169** | **`5.16`** | **`17.04`** | **`56.0×`** | **`2.04×`** | **`1.49×`** |
| | `AVX2 ThresholdNet(32, 6)` (+ scalar 32b mask scatter) | 169 | `29.26` | `96.61` | `9.87×` | — | — |
| **RLVR 80/20 (`64 → 13`)** | `std::nth_element` (scalar) | — | `524.15` | `1730.80` | `1.00×` | — | — |
| | `AVX2 Bitonic(64)` (unrolled) | 1344 | `35.31` | `116.55` | `14.9×` | `1.00×` | — |
| | `AVX2 TopK(64, 16→13)` (unrolled) | 880 | `20.71` | `68.34` | `25.3×` | `1.71×` | `1.00×` |
| | **`AVX2 ThresholdNet(64, 13)` (OURS)** | **663** | **`19.22`** | **`63.43`** | **`27.3×`** | **`1.84×`** | **`1.08×`** |
| **WinsorGRPO (`G=16, k=1`)** | `std::nth_element` (scalar, 2-call) | — | `210.15` | `693.96` | `1.00×` | — | — |
| | `AVX2 Bitonic(16)` (unrolled) | 160 | `2.38` | `7.85` | `88.4×` | `1.00×` | — |
| | **`AVX2 WinsorGRPO(16, k=1)` (OURS)** | **72** | **`1.51`** | **`4.97`** | **`139.6×`** | **`1.58×`** | — |
| **WinsorGRPO (`G=32, k=2`)** | `std::nth_element` (scalar, 2-call) | — | `412.02` | `1360.58` | `1.00×` | — | — |
| | `AVX2 Bitonic(32)` (unrolled) | 480 | `11.41` | `37.65` | `36.1×` | `1.00×` | — |
| | **`AVX2 WinsorGRPO(32, k=2)` (OURS)** | **160** | **`6.83`** | **`22.51`** | **`60.4×`** | **`1.67×`** | — |

---

## 6. Honest Engineering Caveats

1. **No GPU / `nvcc` / `hipcc` on Host:** Device PTX (`vmin3.s32`/`vmax3.s32`/`lop3.b32 0x96`) and AMD GCN (`__builtin_amdgcn_fmed3f`, `v_min3_f32`/`v_max3_f32`) paths follow exact SM90/SM100 PTX and CDNA 4 ISA syntax and were exhaustively validated through `RLVR_THRESHOLD_HOST_SIM` (`1.6M` float32 + `65,536` binary checks), but require `nvcc -arch=sm_90`/`sm_100` or `hipcc --offload-arch=gfx950` for live GPU execution.
2. **x86 AVX2 16-YMM Register Pressure at `N = 64`:** With only 16 architectural YMM registers, `N = 64` spills heavily to L1 stack on all three SIMD kernels, compressing the `880 → 663` (`1.33×`) op cut to `1.08×` wall-clock on x86 AVX2. On GPUs (64–255 VGPRs/registers per thread) or AVX-512 (32 ZMM registers), the register-spill penalty disappears and the full `2.19×–2.72×` DPX/AMD op cut translates directly.
3. **CPU Scalar Bit-Mask Transpose vs GPU 1-Cycle Ballot:** On CPU SoA, scattering 32×8 lanes into 8 scalar `uint32_t` bitmasks adds `~79.6 cyc/chunk` (`17.04 → 96.61 cyc/chunk`); in real AVX2 RLVR gradient masking, applying `_mm256_cmp_ps` + `_mm256_and_ps` directly in SoA avoids any bitmask scatter, and on GPUs `__ballot_sync` / `__ballot` executes in 1 warp/wavefront cycle.
4. **NaN Handling:** Order-preserving bitcasts and `v_min3_f32`/`v_med3_f32`/`v_max3_f32` assume non-NaN IEEE-754 inputs (including `±inf`, subnormals, and `-0.0f`/`+0.0f`, all verified); upstream entropy/reward reductions should sanitize NaNs if unguarded.
5. **Unrestricted `D = 4` DPX-3 for `Select_3(16)` / `Select_4(16)`:** We proved `D = 3` UNSAT unconditionally across all 4 WLOG Layer-0 profiles AND across arbitrary fan-out circuits (read-once theorem), and proved `D = 4` UNSAT on both symmetric grids (`Grid5S3` & `Grid4S3`, wire-disjoint and fan-out); whether an asymmetric non-grid Layer-1 `D = 4` DPX-3 circuit exists for `Select_3(16)` or `Select_4(16)` remains open (`D = 4` timed out at 30s on unconstrained Layer 1), while `D = 5` is formally verified at just `31` (`Select_3`) / `41` (`Select_4`) AMD CDNA 4 insns.
