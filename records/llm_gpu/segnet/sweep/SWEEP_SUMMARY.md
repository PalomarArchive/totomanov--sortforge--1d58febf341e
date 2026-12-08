# `SegNet` Complete Practical Parameter Sweep — Summary

Sweep Worker F parameter sweep extending [`SegNet(N, L)`](../SUMMARY.md) with sub-warp `N = 16`, full boundary-oblivious `SegTopK(N, L, K)` across `N = 32, 64` and `L = 4, 8, 16`, and tightened `SegSort_XOR_32_L8` UNSAT bounds.

- **Synthesizer & Verifier:** [`scripts/sweep_seg_rlvr_params.cpp`](../../../../scripts/sweep_seg_rlvr_params.cpp)
- **Drop-in CUDA/HIP Header:** [`cuda/llm_gpu/seg_rlvr_ext.cuh`](../../../../cuda/llm_gpu/seg_rlvr_ext.cuh) (namespace `sortforge::seg_rlvr_ext`, compiled `-Wall -Wextra -Werror`, **50,000/50,000** ragged + tied trials passed on every kernel, `0` mismatches)
- **Formal Verification:** Every network below passed **100% exhaustive bit-exact verification across all `|B(N, L)|` states** (`fails = 0`) **AND** **50,000–100,000 random ragged `(seg_id, fp32_key)` partitions**.

---

## 1. Sub-Warp `N = 16` (`SegSort_16_L4` & `SegSort_16_L8`)

Baselines: Full `Bitonic(16)` has depth `D = 10`.

| Record | `N` | `L` | Backend | Depth `D` | vs Bitonic(16) | Gates (`DPX3` / `CE2`) | `|B(16, L)|` | UNSAT Lower Bound / Optimality | Exact XOR Masks |
|---|---:|---:|---|---:|---:|---|---:|---|---|
| `SegSort_CE_16_L4.json` | 16 | 4 | 2-CE (`shfl.sync.idx`) | **4** | `2.50×` | 30 (0 / 30) | 112 | **UNSAT `D ≤ 3` (EXACT OPT)** | — |
| `SegSort_XOR_16_L4.json` | 16 | 4 | Pure-XOR (`shfl.sync.bfly`) | **7** | `1.43×` | 56 (0 / 56) | 112 | **UNSAT `D ≤ 6` (EXACT OPT)** | `[5, 13, 1, 15, 3, 7, 1]` |
| `SegSort_DPX_16_L4.json` | 16 | 4 | DPX-3 (`__vimin3`/`__vimax3`) | **4** | `2.50×` | **21** (12 / 9) | 112 | **UNSAT `D ≤ 3` (EXACT OPT)** | — |
| `SegSort_CE_16_L8.json` | 16 | 8 | 2-CE (`shfl.sync.idx`) | **7** | `1.43×` | 50 (0 / 50) | 1,280 | UNSAT `D ≤ 5` (unconstrained) | — |
| `SegSort_XOR_16_L8.json` | 16 | 8 | Pure-XOR (`shfl.sync.bfly`) | **9** | `1.11×` | 72 (0 / 72) | 1,280 | UNSAT `D ≤ 7` (unconstrained pure-XOR) | `[10, 2, 11, 3, 1, 7, 15, 2, 1]` |
| `SegSort_DPX_16_L8.json` | 16 | 8 | DPX-3 (`__vimin3`/`__vimax3`) | **6** | `1.67×` | **26** (25 / 1) | 1,280 | UNSAT `D ≤ 4` (period-4), `D ≤ 5` (period-4, span≤6) | — |

**Exact Pure-XOR `L = 4` Law:** Combining `SegSort_XOR_16_L4` (`D = 7`, exact opt), `SegSort_XOR_32_L4` (`D = 8`, exact opt), and `SegSort_XOR_64_L4` (`D = 9`, exact opt) establishes **`D_XOR(N, L=4) = log₂(N) + 3`** across `N ∈ {16, 32, 64}`!

---

## 2. Full Boundary-Oblivious `SegTopK(N, L, K)` Sweep (`16` Verified Networks)

Exact `B(N, L)` ordered `SegTopK` criterion: every arbitrary contiguous ragged segment `S` (`|S| ≤ L`) finishes with its exact sorted Top-`min(K, |S|)` at the end of `S`, with zero compile-time knowledge of segment boundaries.

| Record | `N` | `L` | `K` | Backend | Depth `D` | vs Bitonic(`N`) | Gates (`DPX3` / `CE2`) | `|B(N, L)|` | UNSAT Lower Bound / Notes |
|---|---:|---:|---:|---|---:|---:|---|---:|---|
| `SegTop1_CE_32_L4.json` | 32 | 4 | 1 | 2-CE | **4** | `3.75×` | 55 (0 / 55) | 240 | **UNSAT `D ≤ 3` (EXACT OPT)** |
| `SegTop1_DPX_32_L4.json` | 32 | 4 | 1 | **DPX-3** | **3** | **`5.00×`** | **31** (19 / 12) | 240 | **UNSAT `D ≤ 2` (EXACT OPT)** |
| `SegTop2_CE_32_L4.json` | 32 | 4 | 2 | 2-CE | **4** | `3.75×` | 61 (0 / 61) | 240 | **UNSAT `D ≤ 3` (EXACT OPT)** |
| `SegTop2_DPX_32_L4.json` | 32 | 4 | 2 | **DPX-3** | **3** | **`5.00×`** | **32** (23 / 9) | 240 | **UNSAT `D ≤ 2` (EXACT OPT)** |
| `SegTop4_CE_32_L8.json` | 32 | 8 | 4 | 2-CE | **8** | `1.88×` | 118 (0 / 118) | 3,328 | Verified 100% on `B(32, 8)` |
| `SegTop4_DPX_32_L8.json` | 32 | 8 | 4 | **DPX-3** | **6** | **`2.50×`** | **57** (57 / 0) | 3,328 | UNSAT `D ≤ 4` (period-4) |
| `SegTop1_CE_32_L16.json` | 32 | 16 | 1 | 2-CE | **9** | `1.67×` | 133 (0 / 133) | 589,824 | Layer-pruned, verified 100% on `B(32, 16)` |
| `SegTop1_DPX_32_L16.json` | 32 | 16 | 1 | **DPX-3** | **7** | **`2.14×`** | **77** (38 / 39) | 589,824 | Uniform-stride Shell CEGAR (`3.4s`) |
| `SegTop2_CE_32_L16.json` | 32 | 16 | 2 | 2-CE | **11** | `1.36×` | 163 (0 / 163) | 589,824 | Verified 100% on `B(32, 16)` |
| `SegTop2_DPX_32_L16.json` | 32 | 16 | 2 | **DPX-3** | **9** | **`1.67×`** | **91** (85 / 6) | 589,824 | Verified 100% on `B(32, 16)` |
| `SegTop4_CE_32_L16.json` | 32 | 16 | 4 | 2-CE | **13** | `1.15×` | 191 (0 / 191) | 589,824 | Verified 100% on `B(32, 16)` |
| `SegTop4_DPX_32_L16.json` | 32 | 16 | 4 | **DPX-3** | **9** | **`1.67×`** | **90** (83 / 7) | 589,824 | Verified 100% on `B(32, 16)` |
| `SegTop2_CE_64_L8.json` | 64 | 8 | 2 | 2-CE | **7** | `3.00×` | 216 (0 / 216) | 7,424 | Period-4 tiled, verified 100% on `B(64, 8)` |
| `SegTop2_DPX_64_L8.json` | 64 | 8 | 2 | **DPX-3** | **6** | **`3.50×`** | **103** (103 / 0) | 7,424 | Uniform-stride Shell CEGAR (`12.0s`) |
| `SegTop4_CE_64_L16.json` | 64 | 16 | 4 | 2-CE | **13** | `1.62×` | 393 (0 / 393) | 1,638,400 | Verified 100% on `B(64, 16)` |
| `SegTop4_DPX_64_L16.json` | 64 | 16 | 4 | **DPX-3** | **15** | `1.40×` | 256 (154 / 102) | 1,638,400 | `4×DPX_SORT16 + 3×DPX_MERGE16x16` verified 100% on `B(64, 16)` |

---

## 3. `SegSort_XOR_32_L8` Tightening (`SegSort_XOR_32_L8_bound.json`)

- **Sound Commutation Symmetry Breaking:** On `B(32, 8)`, only 21 of 31 non-zero masks have active span `< 8`, and any two masks whose span-`< 8` active wire sets are disjoint (for example, `m = 15` on `{4..11, 20..27}` and `m = 31` on `{12..19}`) commute identically across all `3,328` states of `B(32, 8)`. Enforcing canonical adjacency order `m₁ < m₂` for commuting pairs is 100% sound for UNSAT proofs.
- **New UNSAT Lower Bound:** **Raised from `D ≤ 7` to `D ≤ 8`** — CaDiCaL proved `D = 8` **UNSAT in `8.358s`** (`3` CEGAR iterations, `57` counterexamples)!
- **`D = 9` & `D = 10` Search:**
  - `D = 9` CaDiCaL + Commutation SB timed out at `60.0s` (`5` iters, `81` CEs).
  - `D = 10` CaDiCaL (`55s`), Kissat (`36s`), Turbo Bit-Sliced SA (`25s`, 807 restarts), and Warm-Start SA seeded from `SegSort_XOR_16_L8 + {31}` and `SegSort_XOR_32_L8` (`35s`) all hit minimum `144` failing states without finding a `D = 10` witness.
- **Status:** Best verified upper bound remains **`D = 11`** (`[4, 3, 7, 2, 6, 1, 15, 31, 4, 2, 1]`), now tightly bracketed by **proven UNSAT `D ≤ 8`** (gap narrowed to `{9, 10, 11}`).
