# `SegNet(N, L)` — Alignment-Invariant Ragged / Varlen Segmented Comparator Networks

Zero-divergence warp (`N=32`) and Wave64 (`N=64`) comparator networks that simultaneously sort (or extract exact ordered Top-K from) **every arbitrary contiguous ragged segment of length `≤ L` at arbitrary unaligned offsets**, with zero compile-time knowledge of segment boundaries.

---

## 1. Lean 4 Formal Verification (`ComparatorTheory.LowerBounds.SegmentedZeroOne`)

- **File:** `comparator-theory/ComparatorTheory/LowerBounds/SegmentedZeroOne.lean`
- **Build:** `lake build ComparatorTheory.LowerBounds.SegmentedZeroOne` — **0 errors, 0 warnings, 0 `sorry`**
- **Axioms (`#print axioms`):** `[propext, Classical.choice, Quot.sound]` only across all 11 theorems:
  1. `isSegmentedMaxLen_iff_fiber_card`: Monotone `seg` with index gap `< L` iff every segment fiber has cardinality `≤ L`.
  2. `isBandwidthL_iff_inversion_span`: Window form `0^a · w · 1^b` (`|w| ≤ L`) iff every inversion `(i ≤ j, b i = true, b j = false)` satisfies `j - i < L`.
  3. `segmented_zero_one_principle`: **Bandwidth-`L` Segmented Zero-One Principle** — `SortsSegmented L N ↔ N.SortsOn (BandwidthLSet n L)`.
  4. `apply_eq_self_of_bandwidthL_of_ge`: Every standard-form comparator with span `≥ L` is a no-op on `B(n, L)`.
  5. `sortsOn_bandwidthL_needs_adj`: For `L ≥ 2`, every `SegNet(n, L)` must contain all `n - 1` adjacent comparators `(k, k + 1)`.
  6. `sortsOn_bandwidthL_needs_mersenne_xor`: Every standard-form pure single-mask XOR network (`shfl.sync.bfly`) sorting `B(n, L)` (`L ≥ 2`) must use every Mersenne mask `2^r - 1` (`1, 3, 7, 15, 31, 63, ...`) with `2^r ≤ n`, proving an unavoidable `Ω(log₂ N)` depth floor for pure `shfl.sync.bfly` (which `shfl.sync.idx` eliminates!).
  7. `card_bandwidthL_exact`: Exact closed-form state count `|B(n, L)| = (n - L + 2) * 2^(L - 1)` for `1 ≤ L ≤ n`.
  8. `card_bandwidthL_le`: Polynomial-in-`n` bound `|B(n, L)| ≤ (n - L + 1) * 2^L`.
  9. `tiledOverlapNet_sorts_bandwidthL` & `tiledOverlapNet_sorts_segmented`: Two overlapping passes of `Sort(≤ 2L)` sort every ragged segmented input of max segment length `≤ L`.
  10. `tiledOverlapNet_depth_le`: Guaranteed `O(log² L)` depth upper bound `depth(tiledOverlapNet) ≤ 2 * D(2L)` independent of `n`.

---

## 2. Synthesized & 100%-Verified Records (21 Networks)

Every record below passed **100% exhaustive bit-exact verification across all `|B(N, L)|` states** (`fails = 0`) **AND** **100,000 independent random ragged `(seg_id, fp32_key)` partitions** (`rand_ok = 1`).

### A. Pure Warp-XOR (`shfl.sync.bfly`, arbitrary 5-bit/6-bit masks `1..N-1`, zero LUT)

| Record | `N` | `L` | Depth `D` | vs Full Bitonic | Gates | `|B(N, L)|` | UNSAT Lower Bound | Exact XOR Mask Sequence |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `SegSort_XOR_32_L4` | 32 | 4 | **8** | 15 (**1.88×**) | 128 | 240 | **UNSAT `D ≤ 7` (EXACT OPT)** | `[1, 2, 15, 7, 31, 3, 1, 3]` |
| `SegSort_XOR_32_L6` | 32 | 6 | **10** | 15 (**1.50×**) | 160 | 896 | UNSAT `D ≤ 8` | `[1, 29, 13, 5, 1, 31, 7, 15, 3, 1]` |
| `SegSort_XOR_32_L8` | 32 | 8 | **11** | 15 (**1.36×**) | 176 | 3,328 | UNSAT `D ≤ 7` | `[4, 3, 7, 2, 6, 1, 15, 31, 4, 2, 1]` |
| `SegSort_XOR_32_L12` | 32 | 12 | **13** | 15 (**1.15×**) | 208 | 45,056 | `D ≥ 5` (Mersenne) | `[4, 23, 3, 7, 31, 15, 4, 3, 14, 30, 6, 2, 1]` |
| `SegSort_XOR_32_L16` | 32 | 16 | **14** | 15 (**1.07×**) | 224 | 589,824 | `D ≥ 5` (Mersenne) | `[24, 8, 11, 27, 3, 14, 30, 6, 3, 15, 31, 7, 2, 1]` |
| `SegSort_XOR_64_L4` | 64 | 4 | **9** | 21 (**2.33×**) | 288 | 496 | **UNSAT `D ≤ 8` (EXACT OPT)** | `[1, 2, 15, 31, 63, 7, 3, 1, 3]` |
| `SegSort_XOR_64_L8` | 64 | 8 | **12** | 21 (**1.75×**) | 384 | 7,424 | `D ≥ 6` (Mersenne) | `[7, 2, 7, 6, 3, 1, 15, 31, 63, 4, 2, 1]` |
| `SegSort_XOR_64_L16` | 64 | 16 | **19** | 21 (**1.11×**) | 608 | 1,638,400 | `D ≥ 6` (Mersenne) | `[11, 5, 17, 31, 14, 62, 5, 14, 60, 29, 12, 7, 2, 15, 30, 63, 6, 3, 1]` |

### B. Standard 2-CE (`shfl.sync.idx`, true `O(log² L)` depth independent of `N`)

| Record | `N` | `L` | Depth `D` | vs Full Bitonic | vs Tile-Overlap `2·D(2L)` | Gates | `|B(N, L)|` | UNSAT Lower Bound |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SegSort_CE_32_L4` | 32 | 4 | **4** | 15 (**3.75×**) | 12 (**3.00×**) | 62 | 240 | **UNSAT `D ≤ 3` (EXACT OPT)** |
| `SegSort_CE_32_L8` | 32 | 8 | **8** | 15 (**1.88×**) | 18 (**2.25×**) | 119 | 3,328 | UNSAT `D ≤ 5` (unconstrained), `D ≤ 6` (period 4) |
| `SegSort_CE_32_L16` | 32 | 16 | **14** | 15 (**1.07×**) | 28 (**2.00×**) | 204 | 589,824 | `D ≥ D(16) = 9` |
| `SegSort_CE_64_L4` | 64 | 4 | **4** | 21 (**5.25×**) | 12 (**3.00×**) | 126 | 496 | **UNSAT `D ≤ 3` (EXACT OPT)** |
| `SegSort_CE_64_L8` | 64 | 8 | **8** | 21 (**2.63×**) | 18 (**2.25×**) | 226 | 7,424 | UNSAT `D ≤ 5` (unconstrained) |
| `SegSort_CE_64_L16` | 64 | 16 | **14** | 21 (**1.50×**) | 28 (**2.00×**) | 423 | 1,638,400 | `D ≥ D(16) = 9` |

### C. Hopper / Blackwell DPX 3-Input (`vmin3`/`vmax3`/`vmed3` + 2-CE)

| Record | `N` | `L` | Depth `D` | vs Full Bitonic | DPX-3 Gates | CE-2 Gates | Total Gates | UNSAT Lower Bound |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `SegSort_DPX_32_L4` | 32 | 4 | **4** | 15 (**3.75×**) | 32 | 9 | **41** | **UNSAT `D ≤ 3` (EXACT OPT)** |
| `SegSort_DPX_32_L8` | 32 | 8 | **6** | 15 (**2.50×**) | 57 | 1 | **58** | UNSAT `D ≤ 3` (unconstrained), `D ≤ 4` (period 4) |
| `SegSort_DPX_32_L16` | 32 | 16 | **10** | 15 (**1.50×**) | 93 | 8 | **101** | — |

### D. Bonus: Exact Alignment-Invariant Ordered `SegTopK(32, L=8, K)`

Zero-One characterization (exact, boundary-oblivious): for every unsorted `b ∈ B(N, L)` with first `1` at `a`, last `0` at `c - 1`, and `w_core = popcount(b[a..c-1])`, a standard-form network outputs the exact sorted Top-`min(K, |S|)` at the end of **every** arbitrary ragged segment `S` (`|S| ≤ L`) iff `y[c - min(K, w_core) .. c - 1] = 1^{min(K, w_core)}`.

| Record | Task | Depth `D` | vs Full Bitonic | Gates (DPX3 / CE2) | UNSAT Lower Bound |
|---|---|---:|---:|---|---|
| `SegTop1_CE_32_L8` | Exact `SegMax` (K=1) | **6** | 15 (**2.50×**) | 78 (0 / 78) | UNSAT `D ≤ 4` (unconstrained), `D ≤ 5` (period 4 & 8) |
| `SegTop2_CE_32_L8` | Exact Ordered `SegTop2` (K=2) | **7** | 15 (**2.14×**) | 101 (0 / 101) | UNSAT `D ≤ 5` (unconstrained) |
| `SegTop1_DPX_32_L8` | Exact `SegMax` DPX-3 (K=1) | **4** | 15 (**3.75×**) | **38** (37 / 1) | — |
| `SegTop2_DPX_32_L8` | Exact Ordered `SegTop2` DPX-3 (K=2) | **5** | 15 (**3.00×**) | **48** (47 / 1) | — |

---

## 3. Live AVX2 Ragged-Batch Benchmark (Intel Core i3-12100, 4096 Ragged Warps)

Benchmarked with SoA AVX2 vectorization (4 warps/reg for 64-bit `(seg_id << 32) | sortable_fp32`, 8 warps/reg for 32-bit `(seg_id << 26) | key26`), cross-verified bit-for-bit against per-segment `std::sort`. Baselines: Batcher Odd-Even Mergesort (`N=32`: D=15, 191 CEs; `N=64`: D=21, 543 CEs) and branchy per-segment `std::sort`.

| Network | `N` | `L` | `D` | Gates | 64b cyc/el | vs Full64 | vs `std::sort` 64b | 32b cyc/el | vs Full32 | vs `std::sort` 32b |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SegSort_CE_32_L4` | 32 | 4 | 4 | 62 | 3.10 | **1.69×** | **7.00×** | 0.67 | **2.96×** | **33.44×** |
| `SegSort_DPX_32_L4` | 32 | 4 | 4 | 41 | 2.59 | **2.02×** | **8.41×** | 0.66 | **3.10×** | **33.44×** |
| `SegSort_XOR_32_L4` | 32 | 4 | 8 | 128 | 3.75 | **1.41×** | **5.80×** | 1.42 | **1.46×** | **15.51×** |
| `SegSort_XOR_32_L6` | 32 | 6 | 10 | 160 | 4.46 | **1.19×** | **5.13×** | 1.84 | **1.11×** | **12.50×** |
| `SegSort_CE_32_L8` | 32 | 8 | 8 | 119 | 3.42 | **1.54×** | **6.89×** | 1.28 | **1.57×** | **18.61×** |
| `SegSort_DPX_32_L8` | 32 | 8 | 6 | 58 | 4.14 | **1.27×** | **5.66×** | 1.00 | **2.06×** | **23.56×** |
| `SegSort_XOR_32_L8` | 32 | 8 | 11 | 176 | 4.99 | **1.06×** | **4.74×** | 2.08 | 0.98× | **11.43×** |
| `SegSort_CE_32_L16` | 32 | 16 | 14 | 204 | 5.65 | 0.93× | **4.48×** | 2.32 | 0.85× | **11.19×** |
| `SegSort_DPX_32_L16` | 32 | 16 | 10 | 101 | 6.92 | 0.77× | **3.68×** | 1.67 | **1.23×** | **15.54×** |
| `SegSort_CE_64_L4` | 64 | 4 | 4 | 126 | **1.83** | **4.23×** | **11.74×** | **0.69** | **4.47×** | **31.80×** |
| `SegSort_XOR_64_L4` | 64 | 4 | 9 | 288 | 4.12 | **1.84×** | **5.25×** | 1.69 | **1.81×** | **13.02×** |
| `SegSort_CE_64_L8` | 64 | 8 | 8 | 226 | **3.35** | **2.24×** | **6.94×** | **1.35** | **2.20×** | **17.25×** |
| `SegSort_XOR_64_L8` | 64 | 8 | 12 | 384 | 5.41 | **1.37×** | **4.24×** | 2.15 | **1.41×** | **10.92×** |
| `SegSort_CE_64_L16` | 64 | 16 | 14 | 423 | **5.99** | **1.28×** | **4.20×** | **2.36** | **1.29×** | **10.84×** |
| `SegSort_XOR_64_L16` | 64 | 16 | 19 | 608 | 8.65 | 0.88× | **2.90×** | 3.49 | 0.91× | **7.28×** |

*Note on AVX2 vs GPU latency:* On scalar/SIMD CPUs, runtime tracks total gate count (so `L=16` on `N=32` has 204 CEs vs Batcher OE's 191 CEs, while on `N=64` `SegSort_CE_64_L16` drops from 543 to 423 CEs → **1.29× faster**). On GPU warps, all 32/64 lanes execute in lockstep, so warp latency tracks **parallel depth `D`** (`D=4, 6, 10` for Hopper/Blackwell DPX-3 vs `D=15` Bitonic; `D=4, 8, 14` for `shfl.sync.idx` vs `D=21` Wave64 Bitonic).
