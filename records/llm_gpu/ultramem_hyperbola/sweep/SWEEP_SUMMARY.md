# HyperbolaNet Complete Practical Parameter Sweep — Formal Verification Summary

**Sweep Worker A** synthesized, formally verified (**100% Monolithic CaDiCaL Tseitin UNSAT** across all **48** circuits + **Lean 4** 3D Dirichlet Hyperbola theory), and emitted drop-in CUDA/HIP kernels in `cuda/llm_gpu/ultramem_peer_hyperbola_ext.cuh` (`namespace sortforge::ultramem_ext`) covering:

1. **2D Missing Practical `K ∈ {6, 10, 12, 24, 64}`** (2-CE & DPX-3/CDNA4, `TopK` & `SortedTopK`), plus **CaDiCaL UNSAT depth & gate optimality proofs for `K = 6`**.
2. **3D Tensor Hyperbola `Top-K(A ⊕ B ⊕ C)` for `K ∈ {4, 8, 16}`** (3-subquantizer FAISS IVF-PQ / 3-factor Product Memory), with a **Lean 4 formalization** (`ComparatorTheory.LowerBounds.DirichletHyperbola3D`, 0 `sorry`, 0 warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only) and **CaDiCaL UNSAT depth & gate optimality proofs for 3D `K = 4`**.
3. **Rectangular `Top-K(A_M ⊕ B_N)`** (`4×16 → Top-8`, `8×16 → Top-8`, `8×32 → Top-16`, 2-CE & DPX-3/CDNA4, `TopK` & `SortedTopK`).
4. **Zero-SMEM Warp-Distributed Multi-Lane `HyperbolaNet`** using `__shfl_xor_sync` only:
   - `K = 32` (**4-lane quad**, 8 tokens/warp, `≤ 31` live element regs/lane, 64 cross-lane shuffles).
   - `K = 64` (**8-lane subwarp**, 4 tokens/warp, `≤ 36` live element regs/lane, 2-lane distributed bitonic merges).
   Both flattened and **100% Monolithic CaDiCaL Tseitin UNSAT verified**.
5. **Closed Open SAT Gap (`HyperbolaSortedTopK(8)` DPX-3 at `D = 3`):** **PROVEN UNSAT** in `56.822s` (`15,257` vars, `2,077,907` clauses, Round 9 on 55 ideals) via incremental `libcadical` with lossless canonical reductions — proving **`D* = 4` is depth-optimal** over all canonical directed (`a < b < c`) DPX-3 networks.
6. **Host Verification (`g++ -O3 -Wall -Wextra -std=c++17`):** **`0 / 61,000` mismatches** across random, heavy-tie, and extreme-skew 2D, 3D, Rectangular, and Warp-emulated tensors, compiled alongside `ultramem_peer_hyperbola.cuh` with zero warnings and zero symbol collisions.

---

## Exact Dirichlet Hyperbola Cardinalities

> **Exact Divisor-Sum Note:** `|H(24)| = ∑_{d=1}^{24} ⌊24/d⌋ = 84` (`M = 83` active wires, `85.42%` deletion) and `|H(64)| = ∑_{d=1}^{64} ⌊64/d⌋ = 280` (`M = 279` active wires, `93.16%` deletion). Exact 2D shell capacities for `K = 64` satisfy `cap(64, s) = (8 - s)² = [49, 36, 25, 16, 9, 4, 1]`.

| Family | Shape / `K` | Full Wires | `|H|` | Active `M = |H|-1` | Wire Deletion | Fixed `#1` |
|---|---|---:|---:|---:|---:|---|
| 2D `H(6)` | `6×6`, `K=6` | 36 | 14 | 13 | 61.11% | `(0,0)` |
| 2D `H(10)` | `10×10`, `K=10` | 100 | 27 | 26 | 73.00% | `(0,0)` |
| 2D `H(12)` | `12×12`, `K=12` | 144 | 35 | 34 | 75.69% | `(0,0)` |
| 2D `H(24)` | `24×24`, `K=24` | 576 | 84 | 83 | 85.42% | `(0,0)` |
| 2D `H(64)` | `64×64`, `K=64` | 4,096 | 280 | 279 | 93.16% | `(0,0)` |
| 3D `H_3(4)` | `4³`, `K=4` | 64 | **13** | 12 | **79.69%** | `(0,0,0)` |
| 3D `H_3(8)` | `8³`, `K=8` | 512 | **38** | 37 | **92.58%** | `(0,0,0)` |
| 3D `H_3(16)` | `16³`, `K=16` | 4,096 | **110** | 109 | **97.31%** | `(0,0,0)` |
| Rect `4×16 → 8` | `4×16`, `K=8` | 64 | 16 | 15 | 75.00% | `(0,0)` |
| Rect `8×16 → 8` | `8×16`, `K=8` | 128 | 20 | 19 | 84.38% | `(0,0)` |
| Rect `8×32 → 16` | `8×32`, `K=16` | 256 | 42 | 41 | 83.59% | `(0,0)` |

---

## 1. 2D Practical Sweep (`K = 6, 10, 12, 24, 64`)

All 20 circuits are 100% Monolithic CaDiCaL Tseitin UNSAT verified (`Bitonic` baseline pads `K²` to `next_pow2(K²)`).

| Task | Backend | `|H|/K²` (Del%) | Depth `D` | `Sort3/Sort2` | SM100 DPX | CDNA4 `v_med3` | Bitonic Baseline | Depth / Op Collapse (SM100 / CDNA4) | UNSAT Proof |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `HyperbolaTopK(6)` | `unconstrained_ce2` | 14/36 (-61.11%) | **3\*** | 0/10 | 12 | 12 | D=21, 1,344 ops | 7.00× / 112.0× (112.0×) | 0.000s |
| `HyperbolaTopK(6)` | `dpx3_and_cdna4_vmed3` | 14/36 (-61.11%) | **2\*** | 6/0 | 13 | 10 | D=21, 1,344 ops | 10.50× / 103.4× (134.4×) | 0.000s |
| `HyperbolaSortedTopK(6)` | `unconstrained_ce2` | 14/36 (-61.11%) | **5\*** | 0/14 | 20 | 20 | D=21, 1,344 ops | 4.20× / 67.2× (67.2×) | 0.000s |
| `HyperbolaSortedTopK(6)` | `dpx3_and_cdna4_vmed3` | 14/36 (-61.11%) | **3\*** | 7/0 | 18 | 13 | D=21, 1,344 ops | 7.00× / 74.7× (103.4×) | 0.000s |
| `HyperbolaTopK(10)` | `unconstrained_ce2` | 27/100 (-73.00%) | 5 | 0/27 | 37 | 37 | D=28, 3,584 ops | 5.60× / 96.9× (96.9×) | 0.000s |
| `HyperbolaTopK(10)` | `dpx3_and_cdna4_vmed3` | 27/100 (-73.00%) | 4 | 7/15 | 40 | 34 | D=28, 3,584 ops | 7.00× / 89.6× (105.4×) | 0.000s |
| `HyperbolaSortedTopK(10)` | `unconstrained_ce2` | 27/100 (-73.00%) | 9 | 0/40 | 63 | 63 | D=28, 3,584 ops | 3.11× / 56.9× (56.9×) | 0.001s |
| `HyperbolaSortedTopK(10)` | `dpx3_and_cdna4_vmed3` | 27/100 (-73.00%) | 6 | 12/15 | 60 | 49 | D=28, 3,584 ops | 4.67× / 59.7× (73.1×) | 0.001s |
| `HyperbolaTopK(12)` | `unconstrained_ce2` | 35/144 (-75.69%) | 6 | 0/42 | 61 | 61 | D=36, 9,216 ops | 6.00× / 151.1× (151.1×) | 0.000s |
| `HyperbolaTopK(12)` | `dpx3_and_cdna4_vmed3` | 35/144 (-75.69%) | 5 | 6/29 | 58 | 53 | D=36, 9,216 ops | 7.20× / 158.9× (173.9×) | 0.001s |
| `HyperbolaSortedTopK(12)` | `unconstrained_ce2` | 35/144 (-75.69%) | 10 | 0/58 | 93 | 93 | D=36, 9,216 ops | 3.60× / 99.1× (99.1×) | 0.001s |
| `HyperbolaSortedTopK(12)` | `dpx3_and_cdna4_vmed3` | 35/144 (-75.69%) | 8 | 10/38 | 92 | 83 | D=36, 9,216 ops | 4.50× / 100.2× (111.0×) | 0.001s |
| `HyperbolaTopK(24)` | `unconstrained_ce2` | 84/576 (-85.42%) | 12 | 0/149 | 238 | 238 | D=55, 56,320 ops | 4.58× / 236.6× (236.6×) | 0.022s |
| `HyperbolaTopK(24)` | `dpx3_and_cdna4_vmed3` | 84/576 (-85.42%) | 9 | 42/63 | 232 | 192 | D=55, 56,320 ops | 6.11× / 242.8× (293.3×) | 0.023s |
| `HyperbolaSortedTopK(24)` | `unconstrained_ce2` | 84/576 (-85.42%) | 18 | 0/209 | 358 | 358 | D=55, 56,320 ops | 3.06× / 157.3× (157.3×) | 0.032s |
| `HyperbolaSortedTopK(24)` | `dpx3_and_cdna4_vmed3` | 84/576 (-85.42%) | 12 | 67/67 | 340 | 275 | D=55, 56,320 ops | 4.58× / 165.6× (204.8×) | 0.034s |
| `HyperbolaTopK(64)` | `unconstrained_ce2` | 280/4096 (-93.16%) | 29 | 0/1123 | 2,030 | 2,030 | D=78, 319,488 ops | 2.69× / 157.4× (157.4×) | 2.721s |
| `HyperbolaTopK(64)` | `dpx3_and_cdna4_vmed3` | 280/4096 (-93.16%) | 22 | 315/375 | 1,794 | 1,479 | D=78, 319,488 ops | 3.55× / 178.1× (216.0×) | 2.497s |
| `HyperbolaSortedTopK(64)` | `unconstrained_ce2` | 280/4096 (-93.16%) | 35 | 0/1309 | 2,402 | 2,402 | D=78, 319,488 ops | 2.23× / 133.0× (133.0×) | 4.328s |
| `HyperbolaSortedTopK(64)` | `dpx3_and_cdna4_vmed3` | 280/4096 (-93.16%) | 26 | 384/393 | 2,106 | 1,722 | D=78, 319,488 ops | 3.00× / 151.7× (185.5×) | 5.112s |

*\* Proven depth-optimal via CaDiCaL UNSAT (`unsat_optimality_certs.json`).*

---

## 2. 3D Tensor Hyperbola `Top-K(A ⊕ B ⊕ C)` (`K = 4, 8, 16`) & Lean 4 Formalization

### Lean 4 Proof (`ComparatorTheory.LowerBounds.DirichletHyperbola3D`)
- **Build:** `lake build ComparatorTheory.LowerBounds.DirichletHyperbola3D` — **0 errors, 0 warnings, 0 `sorry`**.
- **Axioms (`#print axioms`):** `[propext, Classical.choice, Quot.sound]` ONLY across all 12 core theorems:
  - `dirichlet_hyperbola3D_pruning`, `dirichlet_hyperbola3D_pruning_add`, `dirichlet_hyperbola3D_pruning_mul`, `mem_hyperbola3DSet_of_lt_K_dominators`
  - `card_boxFinset_inter_hyperbola3DSet_ge`, `card_ge_in_hyperbola3D_min_eq` (tie-safe exact 3D multiset sufficiency)
  - `hyperbola3D_sharp` (exact necessity of every `(i, j, k) ∈ H_3(K)`)
  - `card_hyperbola3DSet`, `card_hyperbola3DSet_4` (`= 13`), `card_hyperbola3DSet_8` (`= 38`), `card_hyperbola3DSet_16` (`= 110`)
  - `top1_3D_is_origin`, `top2_3D_is_max_adj`
  - `young_hyperbola3D_zero_one_topK`, `young_hyperbola3D_zero_one_sortedTopK`, `extractsTopK3D_of_orderIdeals`, `extractsSortedTopK3D_of_orderIdeals`
  - `active_wire_reduction_3D_topK`, `active_wire_reduction_3D_sortedTopK`

### Verified 3D Circuits vs `Bitonic(K³)`

| Task | Backend | `|H_3|/K³` (Del%) | Depth `D` | `Sort3/Sort2` | SM100 DPX | CDNA4 `v_med3` | `Bitonic(K³)` | Depth / Op Collapse (SM100 / CDNA4) | UNSAT Proof |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `Hyperbola3D_TopK(4)` | `unconstrained_ce2` | 13/64 (-79.69%) | **3\*** | 0/11 | 13 | 13 | D=21, 1,344 ops | 7.00× / 103.4× (103.4×) | 0.000s |
| `Hyperbola3D_TopK(4)` | `dpx3_and_cdna4_vmed3` | 13/64 (-79.69%) | **2\*** | 6/0 | 11 | 9 | D=21, 1,344 ops | 10.50× / 122.2× (149.3×) | 0.000s |
| `Hyperbola3D_SortedTopK(4)` | `unconstrained_ce2` | 13/64 (-79.69%) | **5\*** | 0/13 | 17 | 17 | D=21, 1,344 ops | 4.20× / 79.1× (79.1×) | 0.000s |
| `Hyperbola3D_SortedTopK(4)` | `dpx3_and_cdna4_vmed3` | 13/64 (-79.69%) | **3\*** | 6/0 | 12 | 9 | D=21, 1,344 ops | 7.00× / 112.0× (149.3×) | 0.000s |
| `Hyperbola3D_TopK(8)` | `unconstrained_ce2` | 38/512 (-92.58%) | 9 | 0/59 | 88 | 88 | D=45, 23,040 ops | 5.00× / 261.8× (261.8×) | 0.001s |
| `Hyperbola3D_TopK(8)` | `dpx3_and_cdna4_vmed3` | 38/512 (-92.58%) | 8 | 10/39 | 88 | 78 | D=45, 23,040 ops | 5.62× / 261.8× (295.4×) | 0.001s |
| `Hyperbola3D_SortedTopK(8)` | `unconstrained_ce2` | 38/512 (-92.58%) | 12 | 0/68 | 106 | 106 | D=45, 23,040 ops | 3.75× / 217.4× (217.4×) | 0.001s |
| `Hyperbola3D_SortedTopK(8)` | `dpx3_and_cdna4_vmed3` | 38/512 (-92.58%) | 10 | 13/41 | 104 | 91 | D=45, 23,040 ops | 4.50× / 221.5× (253.2×) | 0.001s |
| `Hyperbola3D_TopK(16)` | `unconstrained_ce2` | 110/4096 (-97.31%) | 17 | 0/262 | 430 | 430 | D=78, 319,488 ops | 4.59× / 743.0× (743.0×) | 0.047s |
| `Hyperbola3D_TopK(16)` | `dpx3_and_cdna4_vmed3` | 110/4096 (-97.31%) | 12 | 78/102 | 409 | 344 | D=78, 319,488 ops | 6.50× / 781.1× (**928.7×**) | 0.042s |
| `Hyperbola3D_SortedTopK(16)` | `unconstrained_ce2` | 110/4096 (-97.31%) | 21 | 0/290 | 486 | 486 | D=78, 319,488 ops | 3.71× / 657.4× (657.4×) | 0.053s |
| `Hyperbola3D_SortedTopK(16)` | `dpx3_and_cdna4_vmed3` | 110/4096 (-97.31%) | 15 | 86/111 | 459 | 386 | D=78, 319,488 ops | 5.20× / 696.1× (**827.7×**) | 0.051s |

---

## 3. Rectangular `Top-K(A_M ⊕ B_N)` (`4×16 → 8`, `8×16 → 8`, `8×32 → 16`)

| Task | Backend | `|H|/(MN)` (Del%) | Depth `D` | `Sort3/Sort2` | SM100 DPX | CDNA4 `v_med3` | Bitonic Baseline | Depth / Op Collapse (SM100 / CDNA4) | UNSAT Proof |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `Rect_4x16_Top8` | `unconstrained_ce2` | 16/64 (-75.00%) | 3 | 0/13 | 18 | 18 | D=21, 1,344 ops | 7.00× / 74.7× (74.7×) | 0.000s |
| `Rect_4x16_Top8` | `dpx3_and_cdna4_vmed3` | 16/64 (-75.00%) | 2 | 7/0 | 17 | 13 | D=21, 1,344 ops | 10.50× / 79.1× (103.4×) | 0.000s |
| `Rect_4x16_SortedTop8` | `unconstrained_ce2` | 16/64 (-75.00%) | 5 | 0/22 | 36 | 36 | D=21, 1,344 ops | 4.20× / 37.3× (37.3×) | 0.000s |
| `Rect_4x16_SortedTop8` | `dpx3_and_cdna4_vmed3` | 16/64 (-75.00%) | 3 | 11/1 | 37 | 27 | D=21, 1,344 ops | 7.00× / 36.3× (49.8×) | 0.000s |
| `Rect_8x16_Top8` | `unconstrained_ce2` | 20/128 (-84.38%) | 3 | 0/21 | 30 | 30 | D=28, 3,584 ops | 9.33× / 119.5× (119.5×) | 0.000s |
| `Rect_8x16_Top8` | `dpx3_and_cdna4_vmed3` | 20/128 (-84.38%) | 3 | 10/3 | 30 | 24 | D=28, 3,584 ops | 9.33× / 119.5× (149.3×) | 0.000s |
| `Rect_8x16_SortedTop8` | `unconstrained_ce2` | 20/128 (-84.38%) | 6 | 0/30 | 48 | 48 | D=28, 3,584 ops | 4.67× / 74.7× (74.7×) | 0.000s |
| `Rect_8x16_SortedTop8` | `dpx3_and_cdna4_vmed3` | 20/128 (-84.38%) | 4 | 13/4 | 45 | 35 | D=28, 3,584 ops | 7.00× / 79.6× (102.4×) | 0.000s |
| `Rect_8x32_Top16` | `unconstrained_ce2` | 42/256 (-83.59%) | 7 | 0/64 | 102 | 102 | D=36, 9,216 ops | 5.14× / 90.4× (90.4×) | 0.002s |
| `Rect_8x32_Top16` | `dpx3_and_cdna4_vmed3` | 42/256 (-83.59%) | 5 | 19/24 | 95 | 79 | D=36, 9,216 ops | 7.20× / 97.0× (116.7×) | 0.002s |
| `Rect_8x32_SortedTop16` | `unconstrained_ce2` | 42/256 (-83.59%) | 11 | 0/92 | 158 | 158 | D=36, 9,216 ops | 3.27× / 58.3× (58.3×) | 0.005s |
| `Rect_8x32_SortedTop16` | `dpx3_and_cdna4_vmed3` | 42/256 (-83.59%) | 8 | 28/31 | 145 | 120 | D=36, 9,216 ops | 4.50× / 63.6× (76.8×) | 0.003s |

---

## 4. Zero-SMEM Warp-Distributed Multi-Lane `HyperbolaNet` (`K = 32` & `K = 64`)

Eliminates single-thread register spilling (`118` and `279` live wires) using pure `__shfl_xor_sync` butterfly merges with **0 bytes of shared memory**:

| Task | Lanes / Tok-per-Warp | Peak Element Regs/Lane | Flattened Depth `D` | Total 2-CEs | Live Ops | Cross-Lane `shfl_xor` | UNSAT Proof |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Warp4_HyperbolaTopK(32)` | 4 / 8 | **≤ 31** (3.8× cut) | 19 | 288 | 489 | 64 | 0.130s (697v/2024c) |
| `Warp4_HyperbolaSortedTopK(32)` | 4 / 8 | **≤ 31** (3.8× cut) | 24 | 363 | 639 | 64 | 0.155s (877v/2564c) |
| `Warp8_HyperbolaTopK(64)` | 8 / 4 | **≤ 36** (7.8× cut) | 39 | 1,020 | 1,824 | 269 | 2.448s (2322v/6835c) |
| `Warp8_HyperbolaSortedTopK(64)` | 8 / 4 | **≤ 36** (7.8× cut) | 45 | 1,206 | 2,196 | 301 | 3.971s (2756v/8137c) |

---

## 5. Exact UNSAT Optimality Certificates & `K = 8, D = 3` Gap Closure

### `K = 6` (2D) & `K = 4` (3D) Representation-Independent UNSAT Certificates

| Target | Backend | Proven UNSAT `D` | `D` UNSAT Time | Optimal `D*` | Proven UNSAT Gates at `D*` | Achieved Gates |
|---|---|---:|---:|---:|---:|---:|
| `HyperbolaTopK(6)` | CE2 | `D = 2` | 0.020s | **3** | `L ≤ 9` (1.257s) | **10\*** |
| `HyperbolaSortedTopK(6)` | CE2 | `D = 4` | 0.506s | **5** | — | 14 |
| `HyperbolaTopK(6)` | DPX3 | `D = 1` | 0.018s | **2** | `L ≤ 5` (17.718s) | **6\*** |
| `HyperbolaSortedTopK(6)` | DPX3 | `D = 2` | 2.596s | **3** | — | 7 |
| `Hyperbola3D_TopK(4)` | CE2 | `D = 2` | 0.029s | **3** | `L ≤ 10` (0.575s) | **11\*** |
| `Hyperbola3D_SortedTopK(4)` | CE2 | `D = 4` | 0.707s | **5** | — | 13 |
| `Hyperbola3D_TopK(4)` | DPX3 | `D = 1` | 0.010s | **2** | `L ≤ 5` (2.252s) | **6\*** |
| `Hyperbola3D_SortedTopK(4)` | DPX3 | `D = 2` | 1.335s | **3** | `L ≤ 5` (17.361s) | **6\*** |

### Closed Open SAT Gap: `HyperbolaSortedTopK(8)` DPX-3 at `D = 3`

- **Verdict:** **`PROVEN UNSAT`** in **`56.822s`** (`15,257` vars, `2,077,907` clauses, Round 9 on 55 order ideals) via incremental `libcadical` (`k8_sorted_dpx3_D3_gap_test.json`).
- **Conclusion:** **`D* = 4` is PROVEN DEPTH-OPTIMAL** over all canonical directed (`a < b < c`, `Sort2`/`Sort3`) DPX-3 networks on `H*(8)`.
- **Lossless Reductions Used:**
  1. Because `H*(8)` is ordered topologically, every prefix `{0..r}` for `r ∈ {0..6}` is a valid order ideal; under canonical `a < b < c` gates, no `1` can move to an index `> r`, mathematically forcing `out_rank[r] == wire r` losslessly.
  2. Layer-0 poset no-op / degenerate gate deletion (`Sort2(a,b)` with `a ≤ b`, `Sort3(a,b,c)` with `a ≤ b ∧ a ≤ c` or `a ≤ c ∧ b ≤ c`).
  3. Layer-2 dead-gate deletion (`a ≥ 7`).
- **Scope Caveat:** Matches the canonical directed (`a < b < c`) comparator-network model of `synth_ultramem_hyperbola.cpp`; arbitrary non-canonical reverse-directed routing (`b → a` for `a < b`) was not separately searched.
