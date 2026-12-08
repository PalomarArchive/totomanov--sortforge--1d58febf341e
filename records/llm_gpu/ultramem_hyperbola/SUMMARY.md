# `HyperbolaNet(K)` — Dirichlet-Hyperbola Young-Poset Comparator Networks for `UltraMem` / `PEER` / Product-Key Memory

Formally proved in Lean 4, exact SAT/DPX-3 synthesized, monolithically CaDiCaL Tseitin UNSAT verified, AVX2 benchmarked, and lowered to dual-vendor NVIDIA Blackwell (`sm_100` DPX-3) + AMD CDNA 4 (`MI355X` native `v_med3_f32`) GPU kernels for computing exact **`Top-K(A ⊕ B)`** and **`SortedTop-K(A ⊕ B)`** of the `K × K` Cartesian-sum matrix $S_{i,j} = a_i + b_j$ (and any coordinatewise-monotone score $f(a_i, b_j)$ including multiplicative $a_i \cdot b_j$).

---

## 1. Lean 4 Formal Foundations (`ComparatorTheory.LowerBounds.DirichletHyperbola`)

File: [`comparator-theory/ComparatorTheory/LowerBounds/DirichletHyperbola.lean`](../../../../comparator-theory/ComparatorTheory/LowerBounds/DirichletHyperbola.lean)  
Build: `lake build ComparatorTheory.LowerBounds.DirichletHyperbola` (**0 `sorry`, 0 warnings, 18/18 theorems verified, standard axioms `[propext, Classical.choice, Quot.sound]` ONLY**).

| Formal Theorem | Statement |
|---|---|
| `dirichlet_hyperbola_pruning` (`_add`, `_mul`) | For any antitone `a, b : Fin K → α` and coordinatewise-monotone `f` (specialized to `a i + b j` and non-negative `a i * b j`), if `(i + 1)(j + 1) > K`, then `S = (rectFinset i j).erase (i, j)` has `|S| ≥ K` distinct cells dominating `(i, j)`. |
| `card_ge_in_hyperbola_min_eq` | **Tie-safe exact multiset sufficiency:** for every threshold `t`, `min K |{p ∈ Fin K × Fin K | t ≤ S p}| = min K |{p ∈ H(K) | t ≤ S p}|`, proving the Top-K multiset of `H(K)` equals the Top-K multiset of the full `K × K` matrix even under arbitrary ties. |
| `hyperbola_sharp` | **Exact minimality:** every `(i, j) ∈ H(K)` is forced into Top-K by an explicit antitone additive instance `a, b : Fin K → ℤ`; no wire of `H(K)` can be pruned. |
| `card_hyperbolaSet` (`_4`, `_8`, `_16`, `_32`) | Exact Dirichlet divisor summation `|H(K)| = ∑_{d=1}^K ⌊K/d⌋`: **`|H(4)| = 8`**, **`|H(8)| = 20`**, **`|H(16)| = 50`**, **`|H(32)| = 119`** *(note: `D(32) = 32+16+10+8+6+5+4+4+3+3+2×6+1×16 = 119`, correcting the off-by-2 estimate `117`; wire deletions are `50.00%`, `68.75%`, `80.47%`, `88.38%`)*. |
| `top1_is_origin`, `top2_is_max_adj` | `(0, 0)` is always `#1` (`0` CEs); `max(S_{0,1}, S_{1,0})` is always `#2` (`1` CE). |
| `young_hyperbola_zero_one_topK` / `_sortedTopK` | **Young-Hyperbola Poset Zero-One Principle:** a comparator network on `H(K)` extracts exact `(Sorted)Top-K` on every coordinatewise-antitone matrix over any `LinearOrder` **iff** it does so on every Boolean order ideal `b : H(K) → Bool`. |
| `active_wire_reduction_topK` / `_sortedTopK` | Fixing `(0, 0)` untouched (`0` CEs) reduces exact `(Sorted)Top-K` on `H(K)` to `(Sorted)Top-(K - 1)` on the `M = |H(K)| - 1` active wires (`7, 19, 49, 118`). |

---

## 2. Formally Verified Network Catalog (16 / 16 Monolithic CaDiCaL Tseitin UNSAT)

All 16 networks are synthesized by [`scripts/synth_ultramem_hyperbola.cpp`](../../../scripts/synth_ultramem_hyperbola.cpp), redundant-gate pruned, and verified via **Monolithic CaDiCaL Tseitin UNSAT** over the exact Young-Hyperbola poset clauses `x_{i,j} >= x_{i+1,j}` & `x_{i,j} >= x_{i,j+1}` (with zero probabilistic shortcuts; `K = 4, 8, 16` are additionally cross-checked exhaustively across all `25`, `388`, and `44,277` order ideals).

### 2A. Wire Deletion & Exact Shell Capacities

| `K` | Full `K²` | `H(K)` | Active `M = H(K)-1` | Wires Deleted | Order Ideals of `H*(K)` | Exact Interior Shell Capacities |
|---:|---:|---:|---:|---:|---:|---|
| **4** | 16 | **8** | **7** | **50.00%** | 25 | `cap(i,j≥1) = 1` |
| **8** | 64 | **20** | **19** | **68.75%** | 388 | `cap(i,j≥1) = 3` |
| **16** | 256 | **50** | **49** | **80.47%** | 44,277 | `cap(i,j≥1) = 9`, `cap(i,j≥2) = 4`, `cap(i,j≥3) = 1` |
| **32** | 1,024 | **119** | **118** | **88.38%** | 57,950,312 | `cap(i,j≥1) = 21`, `cap(i,j≥2) = 12`, `cap(i,j≥3) = 6`, `cap(i,j≥4) = 2` |

### 2B. Complete Circuit Catalog & Collapses vs `Bitonic(K²)` and `SortedTopK(K², K)`

*(Stars `*` denote representation-independent **UNSAT-proven global optimality** over all arbitrary directed comparator networks and arbitrary output-wire selections.)*

| JSON Record | Task | Backend | Depth `D` | `Sort3 / Sort2` | Live SM100 DPX | Live CDNA4 `v_med3` | vs `Bitonic(K²)` (`D` / Ops) | vs `SortedTopK(K²,K)` (`D` / Ops) | Formal UNSAT Proof |
|---|---|---|---:|---|---:|---:|---|---|---|
| `hyperbola_K4_top4_ce2_D2.json` | `TopK(4)` | 2-CE | **`2*`** | `0 / 4*` | **4** | **4** | **`5.00×` / `40.0×`** (`10 / 160`) | **`4.50×` / `21.0×`** (`9 / 84`) | UNSAT (`0.000s`, `25` ideals) |
| `hyperbola_K4_top4_dpx3_D1.json` | `TopK(4)` | DPX-3 / CDNA4 | **`1*`** | `1 / 2` (`3*`) | **3** | **3** | **`10.0×` / `53.3×`** | **`9.00×` / `28.0×`** | UNSAT (`0.000s`, `25` ideals) |
| `hyperbola_K4_sorted_top4_ce2_D3.json` | `SortedTopK(4)` | 2-CE | **`3*`** | `0 / 6*` | **8** | **8** | **`3.33×` / `20.0×`** | **`3.00×` / `10.5×`** | UNSAT (`0.000s`, `25` ideals) |
| `hyperbola_K4_sorted_top4_dpx3_D2.json` | `SortedTopK(4)` | DPX-3 / CDNA4 | **`2*`** | `3 / 0` (`3*`) | **7** | **5** | **`5.00×` / `32.0×`** | **`4.50×` / `16.8×`** | UNSAT (`0.000s`, `25` ideals) |
| `hyperbola_K8_top8_ce2_D3.json` | `TopK(8)` | 2-CE | **`3*`** | `0 / 19*` | **26** | **26** | **`7.00×` / `51.7×`** (`21 / 1,344`) | **`6.00×` / `23.4×`** (`18 / 608`) | UNSAT (`0.000s`, `388` ideals) |
| `hyperbola_K8_top8_dpx3_D3.json` | `TopK(8)` | DPX-3 / CDNA4 | **`3*`** | `10 / 1` | **27** | **20** | **`7.00×` / `67.2×`** | **`6.00×` / `30.4×`** | UNSAT (`0.001s`, `388` ideals) |
| `hyperbola_K8_sorted_top8_ce2_D6.json` | `SortedTopK(8)` | 2-CE | **`6*`** | `0 / 29` | **46** | **46** | **`3.50×` / `29.2×`** | **`3.00×` / `13.2×`** | UNSAT (`0.001s`, `388` ideals) |
| `hyperbola_K8_sorted_top8_dpx3_D4.json` | `SortedTopK(8)` | DPX-3 / CDNA4 | **`4`** | `13 / 4` | **45** | **35** | **`5.25×` / `38.4×`** | **`4.50×` / `17.4×`** | UNSAT (`0.001s`, `388` ideals) |
| `hyperbola_K16_top16_ce2_D7.json` | `TopK(16)` | 2-CE | **`7`** | `0 / 72` | **110** | **110** | **`5.14×` / `83.8×`** (`36 / 9,216`) | **`4.29×` / `34.2×`** (`30 / 3,760`) | UNSAT (`0.002s`, `44,277` ideals) |
| `hyperbola_K16_top16_dpx3_D5.json` | `TopK(16)` | DPX-3 / CDNA4 | **`5`** | `19 / 32` | **103** | **87** | **`7.20×` / `105.9×`** | **`6.00×` / `43.2×`** | UNSAT (`0.002s`, `44,277` ideals) |
| `hyperbola_K16_sorted_top16_ce2_D11.json` | `SortedTopK(16)` | 2-CE | **`11`** | `0 / 100` | **166** | **166** | **`3.27×` / `55.5×`** | **`2.73×` / `22.7×`** | UNSAT (`0.004s`, `44,277` ideals) |
| `hyperbola_K16_sorted_top16_dpx3_D8.json` | `SortedTopK(16)` | DPX-3 / CDNA4 | **`8`** | `28 / 39` | **153** | **128** | **`4.50×` / `72.0×`** | **`3.75×` / `29.4×`** | UNSAT (`0.004s`, `44,277` ideals) |
| `hyperbola_K32_top32_ce2_D13.json` | `TopK(32)` | 2-CE | **`13`** | `0 / 251` | **415** | **415** | **`4.23×` / `135.7×`** (`55 / 56,320`) | **`3.46×` / `51.4×`** (`45 / 21,312`) | UNSAT (`0.079s`, `623v/1802c`, `57.95M`) |
| `hyperbola_K32_top32_dpx3_D11.json` | `TopK(32)` | DPX-3 / CDNA4 | **`11`** | `55 / 134` | **399** | **346** | **`5.00×` / `162.8×`** | **`4.09×` / `61.6×`** | UNSAT (`0.056s`, `554v/1870c`, `57.95M`) |
| `hyperbola_K32_sorted_top32_ce2_D18.json` | `SortedTopK(32)` | 2-CE | **`18`** | `0 / 334` | **581** | **581** | **`3.06×` / `96.9×`** | **`2.50×` / `36.7×`** | UNSAT (`0.164s`, `819v/2390c`, `57.95M`) |
| `hyperbola_K32_sorted_top32_dpx3_D15.json` | `SortedTopK(32)` | DPX-3 / CDNA4 | **`15`** | `81 / 156` | **547** | **468** | **`3.67×` / `120.3×`** | **`3.00×` / `45.5×`** | UNSAT (`0.158s`, `706v/2456c`, `57.95M`) |

*(Op-collapse ratios in the table use CDNA4 `v_med3_f32` live insns for DPX-3 rows and live 2-CE ops for 2-CE rows; SM100 DPX op collapses are also recorded verbatim in each JSON file.)*

---

## 3. Exact UNSAT Optimality Lower-Bound Certificates (`unsat_lower_bounds.json`)

Every UNSAT lower bound below is **100% representation-independent** — quantified over all arbitrary directed comparator orientations (via Knuth's forward-conjugation standard-form equivalence) and all arbitrary output-wire subsets/permutations:

| Target | Backend | Proven UNSAT Depth | Depth UNSAT Time | Achieved Depth `D` | Proven UNSAT Gate Count at `D` | Gate UNSAT Time | Achieved Gates | Optimality Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `HyperbolaTopK(4)` | 2-CE | `D = 1` | `0.001s` | **`2`** | `L ≤ 3` | `0.004s` | **`4`** | **PROVEN OPTIMAL (`D*`, `L*`)** |
| `HyperbolaTopK(4)` | DPX-3 | `D = 0` | trivial | **`1`** | `L ≤ 2` | `0.002s` | **`3`** (`1×S3+2×S2`) | **PROVEN OPTIMAL (`D*`, `L*`)** |
| `HyperbolaSortedTopK(4)` | 2-CE | `D = 2` | `0.003s` | **`3`** | `L ≤ 5` | `0.032s` | **`6`** | **PROVEN OPTIMAL (`D*`, `L*`)** |
| `HyperbolaSortedTopK(4)` | DPX-3 | `D = 1` | `0.003s` | **`2`** | `L ≤ 2` | `0.027s` | **`3`** (`3×S3`) | **PROVEN OPTIMAL (`D*`, `L*`)** |
| `HyperbolaTopK(8)` | 2-CE | `D = 2` | `0.303s` | **`3`** | `L ≤ 18` | `3.225s` | **`19`** | **PROVEN OPTIMAL (`D*`, `L*`)** |
| `HyperbolaTopK(8)` | DPX-3 | `D = 2` | `56.961s` | **`3`** | — | — | **`11`** (`10×S3+1×S2`) | **PROVEN DEPTH-OPTIMAL (`D*`)** |
| `HyperbolaSortedTopK(8)` | 2-CE | `D = 5` | `29.407s` | **`6`** | — | — | **`29`** | **PROVEN DEPTH-OPTIMAL (`D*`)** |
| `HyperbolaSortedTopK(8)` | DPX-3 | `D = 2` | `22.463s` | **`4`** | — | — | **`17`** (`13×S3+4×S2`) | `D = 2` UNSAT (`D = 3` open/timeout) |

---

## 4. Live 8-Wide AVX2 SIMD Benchmarks (`benchmark_avx2_hyperbola.json`)

Measured end-to-end on Intel Core i3-12100 (AVX2, 8 independent `UltraMem`/`PEER` tokens processed in SIMD parallel), including `a_i + b_j` materialization and packed `(i<<4)|j` / `(i<<5)|j` expert-index tracking, validated across **100,000 random + heavy-tie + extreme-skew matrices per `K`** (**`0 / 400,000` mismatches**):

| `K` | `HyperbolaTopK` FP32+idx (`ns` / `cyc`) | `HyperbolaSorted` FP32+idx (`ns` / `cyc`) | `HyperbolaTopK` Pack32 (`ns` / `cyc`) | `Bitonic(K²)` FP32+idx (`ns`) | Frontier `priority_queue` (`ns`) | Full `K²` `priority_queue` (`ns`) | Speedup vs `Bitonic(K²)` (FP32 / Pack32) | Speedup vs Frontier PQ (FP32 / Pack32) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | **1.55 ns** (`5.1 cyc`) | 1.91 ns (`6.3 cyc`) | **1.30 ns** (`4.3 cyc`) | 19.74 ns | 80.99 ns | 92.40 ns | **`12.77×` / `15.03×`** | **`52.40×` / `62.52×`** |
| **8** | **4.71 ns** (`15.6 cyc`) | 6.41 ns (`21.2 cyc`) | **3.31 ns** (`10.9 cyc`) | 154.23 ns | 165.08 ns | 231.67 ns | **`32.76×` / `42.68×`** | **`35.06×` / `49.94×`** |
| **16** | **16.87 ns** (`55.9 cyc`) | 19.69 ns (`65.0 cyc`) | **10.10 ns** (`33.4 cyc`) | 1,045.45 ns | 392.46 ns | 740.63 ns | **`61.99×` / `88.18×`** | **`23.27×` / `38.88×`** |
| **32** | **51.55 ns** (`170.6 cyc`) | 60.43 ns (`199.6 cyc`) | **30.37 ns** (`100.3 cyc`) | 7,152.05 ns | 942.95 ns | 2,643.35 ns | **`138.74×` / `164.94×`** | **`18.29×` / `31.05×`** |

---

## 5. Dual-Vendor GPU Header & Honest Engineering Caveats

Header: [`cuda/llm_gpu/ultramem_peer_hyperbola.cuh`](../../../cuda/llm_gpu/ultramem_peer_hyperbola.cuh)  
Host-verified under `g++ -O3 -Wall -Wextra -std=c++20` (**0 warnings, 0 mismatches across 338,000 circuit evaluations** covering all 12 unrolled circuit templates and all 3 hardware policies: `OpsLosslessKV64`, `OpsBlackwellDPX32`, `OpsCDNA4ScoreF32`).

1. **Exact `|H(32)| = 119` (Not `117`):** Formal Lean 4 verification (`card_hyperbolaSet_32`) proved that the Dirichlet divisor sum `D(32) = ∑_{d=1}^{32} ⌊32/d⌋ = 119` (`118` active wires, `88.38%` deletion), correcting the off-by-2 estimate `117` (likely from counting `d ∈ [11..16]` as 5 terms instead of 6).
2. **CPU-Only Host Validation of GPU PTX / HIP Intrinsics:** Because this host has no CUDA/HIP GPU compiler (`nvcc`/`hipcc`), all 12 circuits and all 3 policy functors were dynamically host-verified via standard C++20 compilation, while the `#if __CUDA_ARCH__ >= 900` PTX (`vmax3.s32`/`vmin3.s32`/`lop3.b32 0x96`) and `#if __HIP_DEVICE_COMPILE__` (`__builtin_amdgcn_fmed3f`, `__builtin_amdgcn_smed3`) paths follow exact SM90/SM100 and GFX950 ISA syntax and require device compilation on target GPUs.
3. **Register Footprint at `K = 32`:** `HyperbolaNet(32)` holds `118` active wires (`118` 32-bit regs in `OpsBlackwellDPX32` single-register BF16+idx mode, well within the `255`-register-per-thread limit on Blackwell/CDNA4 with zero shared memory and zero warp shuffles; in 64-bit `OpsLosslessKV64`, `118 × 2 = 236` 32-bit regs approaches the per-thread limit and benefits from either `OpsBlackwellDPX32` or a 2-thread-per-token split for maximum occupancy).
4. **Open Lower Bound on `K = 8 SortedTopK DPX-3`:** `D = 2` is proven UNSAT (`22.46s`) and `D = 4` is SAT-synthesized; whether `D = 3` admits a `SortedTopK(8)` DPX-3 circuit remains open (timed out at 30s due to `969` triples/layer).
