# Trans24-CompNet & CompactNet(N, K) — Formal Proofs, Verified Records & Live AVX2 Benchmarks

Generated and formally verified by [`scripts/synth_trans24_compact.cpp`](../../../scripts/synth_trans24_compact.cpp). Drop-in Hopper/Blackwell CUDA+PTX header: [`cuda/llm_gpu/trans24_compact.cuh`](../../../cuda/llm_gpu/trans24_compact.cuh).

---

## Part A — `Trans24-CompNet`: Exact 100%-Optimal Transposable 2:4 Structured Sparsity (`4×4` Tile)

In 2:4 sparse LLM training (Hubara et al., NeurIPS 2021; NVIDIA TransformerEngine `mma.sp`), the forward pass requires row-wise 2:4 sparsity and the backward pass requires column-wise 2:4 sparsity. A valid transposable 2:4 mask $M \in \{0,1\}^{4\times 4}$ has exact row sums $= 2$ and exact column sums $= 2$; there are exactly **90** such masks out of $2^{16} = 65,536$.

### 1. Exact Combinatorial Proof of the 19-Profile Tropical Bijection (`6 + 48 + 36 = 90`)

Split rows $\{0,1,2,3\}$ into Top $T = \{0,1\}$ and Bottom $B = \{2,3\}$. Each row selects one of $\binom{4}{2} = 6$ column pairs $p \in \{\{0,1\},\{0,2\},\{0,3\},\{1,2\},\{1,3\},\{2,3\}\}$. For the Top half $(r_0, r_1)$, its column-count profile $c = \mathbf{1}_{r_0} + \mathbf{1}_{r_1} \in \{0,1,2\}^4$ ($\sum_j c_j = 4$) takes **exactly 19 values**:

| Profile Type | Shape Permutations | # Profiles | Ways per Half $m(c)$ | Complementary Bottom Profile $\mathbf{2}-c$ | Masks per Profile $m(c)\cdot m(\mathbf{2}-c)$ | Total Masks |
|---|---:|---:|---:|---|---:|---:|
| **Type I** | `(2, 2, 0, 0)` | **6** | 1 | `(0, 0, 2, 2)` | $1 \times 1 = 1$ | **6** |
| **Type II** | `(2, 1, 1, 0)` | **12** | 2 | `(0, 1, 1, 2)` | $2 \times 2 = 4$ | **48** |
| **Type III** | `(1, 1, 1, 1)` | **1** | 6 | `(1, 1, 1, 1)` | $6 \times 6 = 36$ | **36** |
| **Total** | | **19** | | Exact involution | | **$6 + 48 + 36 = 90$** |

Because $(\mathbb{R} \cup \{-\infty\}, \max, +)$ is a tropical semiring (addition distributes over $\max$), $\max_{M \in \mathcal{M}_{90}} \sum M_{ij} A_{ij} = \max_{c \in \mathcal{P}_{19}} (T(c) + B(\mathbf{2}-c))$ is **100% algebraically exact** for all $A \in \mathbb{R}^{4\times 4}$.

### 2. Beyond 19-Profile: Our Factored Bilinear Tropical Discovery (`Trans24-Factored`, 91 Ops / 87 DPX Ops!)

Factoring out column half-sums $S^T_j = A_{0j} + A_{1j}$, $S^B_j = A_{2j} + A_{3j}$ (`8` adds) and the 6 pairwise cross-maxes per half $M^T_{bc} = \max(A_{0b}+A_{1c}, A_{0c}+A_{1b})$, $M^B_{bc} = \max(A_{2b}+A_{3c}, A_{2c}+A_{3b})$ (`24` adds + `12` maxes), and defining $U_{ad} = \max(S^T_a + S^B_d, S^T_d + S^B_a)$ (`12` adds + `6` maxes), **all 19 profiles collapse algebraically to just 9 finalists**:

- **All 6 Type-I masks (2 finalists):** $F_0 = U_{01} + U_{23}$, $F_1 = U_{02} + U_{13}$ (union of $4 + 4$ terms = all 6 Type-I masks).
- **All 48 Type-II masks (6 finalists):** $F_{2+p} = U_{\overline{bc}} + (M^T_{bc} + M^B_{bc})$ for all 6 unordered pairs $\{b, c\}$ (each covers $2^3 = 8$ disjoint Type-II masks; $6 \times 8 = 48$).
- **All 36 Type-III masks (1 finalist):** $F_8 = \max(M^T_{01}+M^T_{23},\; M^T_{02}+M^T_{13}) + \max(M^B_{01}+M^B_{23},\; M^B_{02}+M^B_{13})$ (union of $4 + 4$ half-terms = all 6 `(1,1,1,1)` halves per side; $6 \times 6 = 36$).
- **Final Tournament:** 9-input **Depth-2** `vmax3` DPX tournament (`3 + 1 = 4` `vmax3` ops, or 8 binary maxes)!

| Exact Architecture | Adds | Binary Maxes | DPX `vmax3` | Total Ops | Tournament Depth | Algebraic Exactness |
|---|---:|---:|---:|---:|---:|---|
| Brute-Force 90-Mask | 720 | 89 | 0 | 809 | 89 (or 7 tree) | 90/90 exact |
| **`Trans24-19Profile`** | 115 | 24 (52 scalar) | 15 | 154 DPX (167 scalar) | **3** | **90/90 exact bijection** |
| **`Trans24-Factored` (NEW)** | **63** | **20 (28 scalar)** | **4** | **87 DPX (91 scalar)** | **2** | **90/90 exact, 0 invalid** |
| Standard 2:4 `Top2(4)` | 0 | 4 CEs | 0 | 4 CEs (D=2) | 2 | 24/24 perms + 100k random exact |

### 3. Exhaustive Verification & Weight-Mass Retention

- **500,000 exact `int64` tiles** (250k small tie-laden `[-3,3]` + 250k wide `[-10^6, 10^6]`): **`0` errors** for both `Trans24-19Profile` and `Trans24-Factored`.
- **1,000,000 FP32 tiles** (250k `|N(0,1)|`, 250k signed `N(0,1)`, 250k heavy-tailed Cauchy, 250k discrete ties): **`0` invalid masks**, **`0` optimality gaps (`> 1e-5`)**; max relative discrepancy vs brute-force is pure IEEE-754 1-ULP addition non-associativity (`8.00e-8` for `19P`, `1.27e-7` for `Factored`).
- **65,536 AVX2 8-tile SIMD tiles**: **`0` errors** across `Trans24-Factored`, `Trans24-19Profile`, and `BruteForce-90`.
- **Weight-Mass Retention (50,000 tiles/distribution):**

| Weight Distribution | `Trans24-Exact` vs Row-only 2:4 | Feasible Greedy Retention (Exact-Opt Match %) | `Trans24-Lite` Row-Greedy Retention (Exact-Opt Match %) |
|---|---:|---:|---:|
| `|N(0,1)|` (L1 LLM weights) | 94.348% | 98.475% (**-1.525% loss**, 55.35% opt) | 92.507% (**-7.493% loss**, 24.82% opt) |
| `N(0,1)^2` (L2 energy) | 94.788% | 99.397% (**-0.603% loss**, 73.74% opt) | 88.169% (**-11.831% loss**, 24.98% opt) |
| `|Student-t(3)|` (heavy-tail) | 94.946% | 98.984% (**-1.016% loss**, 60.87% opt) | 90.486% (**-9.514% loss**, 24.50% opt) |
| `Uniform[0,1]` | 94.571% | 97.451% (**-2.549% loss**, 44.22% opt) | 94.028% (**-5.972% loss**, 24.69% opt) |

### 4. Live AVX2 8-Tile SIMD Benchmark (Intel Core i3-12100, 1 Core, 65,536 Tiles, 3.302 GHz TSC)

| Kernel | Exact Optimal? | Cycles / Tile | ns / Tile | Throughput | Speedup vs BF-90 (AVX2 / Scalar) |
|---|---|---:|---:|---:|---:|
| **`AVX2-8Tile Trans24-Factored`** | **100.000% Exact** | **12.01** | **3.64** | **274.86 MTiles/s (`0.2749 GTiles/s`)** | **`9.36×` / `50.68×`** (`3.26×` vs 19P AVX2) |
| **`AVX2-8Tile Trans24-19Profile`** | **100.000% Exact** | **39.17** | **11.87** | **84.27 MTiles/s (`0.0843 GTiles/s`)** | **`2.87×` / `15.54×`** |
| `AVX2-8Tile BruteForce-90` | 100.000% Exact | 112.47 | 34.07 | 29.35 MTiles/s | `1.00×` / `5.41×` |
| `Scalar Trans24-Factored` | 100.000% Exact | 164.04 | 49.68 | 20.13 MTiles/s | `0.69×` / `3.71×` |
| `Scalar Trans24-Lite` | Subopt (-6..12%) | 110.93 | 33.60 | 29.76 MTiles/s | `9.24×` slower than AVX2-Factored! |
| `Scalar Trans24-19Profile` | 100.000% Exact | 568.24 | 172.10 | 5.81 MTiles/s | `1.07×` |
| `Scalar BruteForce-90` | 100.000% Exact | 608.65 | 184.33 | 5.43 MTiles/s | `1.00×` |
| `Scalar Feasible-Greedy` | Subopt (-0.6..2.5%) | 5,321.75 | 1,611.55 | 0.62 MTiles/s | `443.1×` slower than AVX2-Factored! |

---

## Part B — `CompactNet(N, K)`: Exact Theorems, UNSAT Lower Bounds & 20 Verified Records

### 1. Three Exact Mathematical Theorems Proved

1. **Theorem 1 — Monotonicity Equivalence (`CompactNet(N, K) ≡ SortedTopK(N, K)` on Comparator Networks):**
   Let $C$ be any comparator network on $N$ wires. Then $C$ satisfies `CompactNet(N, K)` ($\forall x \in \{0,1\}^N$ with $|x|_1 \le K$, $C(x) = 1^{|x|_1} 0^{N-|x|_1}$) **if and only if** $C$ satisfies `SortedTopK(N, K)` on **all $2^N$ binary inputs**.
   *Proof:* ($\Leftarrow$) Immediate, since weight conservation forces wires $w..N-1$ to be $0$ whenever $w \le K$ and wires $0..w-1$ are $1$. ($\Rightarrow$) For any $z \in \{0,1\}^N$ with $|z|_1 > K$, choose $x \le z$ componentwise with $|x|_1 = K$. Because every comparator network is componentwise monotone, $1 = C(x)_i \le C(z)_i$ for all $i \in \{0,\dots,K-1\}$, forcing $C(z)_{0..K-1} = 1^K$. $\square$
   - **Consequence:** Among monotone oblivious comparator networks, `CompactNet(N, K)` has the **exact same** minimum depth, comparator count, DPX instruction count, and XOR shuffle count as `SortedTopK(N, K)` — strictly beating `Sort(N)` by up to **`-6D` and `3.70×` fewer instructions**, while proving that strictly separating `CompactNet` from `SortedTopK` requires either **non-monotone gates** (e.g. `__ballot_sync` + `__popc` prefix sums) or **bounded-slack compaction** (`TopK_in_M` where $M > K$, e.g. `N32_Top8_in_16` in 6 shuffles).

2. **Theorem 2 — Exact $K$-Sparse Verification Reduction ($2^N \to \sum_{w=1}^K \binom{N}{w}$):**
   By Theorem 1, verifying any `SortedTopK(N, K)` / `CompactNet(N, K)` comparator network over only the $\sum_{w=1}^K \binom{N}{w}$ inputs of weight $\le K$ is **100% necessary and sufficient** to formally certify all $2^N$ inputs (e.g., checking just `679,121` states in `11 ms` formally proves all $2^{64} = 1.84 \times 10^{19}$ inputs!).
   - **Immediate Breakthrough:** Exploiting this reduction let our SAT synthesizer discover **`CompactNet(16, 4)` DPX-3 at `D=6, I=72`** (`15 S3 + 6 S2`), which we independently verified on all **$2^{16} = 65,536$** states (`0` errors) — **shattering `records/dpx/SortedTop4_16_D6_I84.json` by `-12` DPX instructions (`-14.3%`)!**

3. **Theorem 3 — $K$-Sparse 0-1 Principle (Exact $K$-Sparse Sorting & Stable Compaction):**
   Any `CompactNet(N, K)` automatically sorts any vector $a \in (\mathbb{R} \cup \{-\infty\})^N$ having at most $K$ finite entries into descending order in lanes `0..w-1` (since every threshold $\tau > -\infty$ yields a binary input of weight $\le K$). Keying `(valid, payload)` by `key = valid ? (N - lane_id) : 0` therefore gives **100% stable (order-preserving), zero-branch stream compaction**.

### 2. Exact UNSAT Lower Bounds & Kraft-1.0 Optimality (`N = 16`)

- **`CompactNet(16, 2)` 2-CE:** `D = 4` UNSAT (`0.03s`, also unconditional via $2^4 = 16$ fan-in), `D = 5` UNSAT (`0.92s` pinL0; Kraft sum $= 8/16 + 4/8 + 2/4 + 1/2 = 2.0 > 1$); achieved **`D* = 6, C = 29`** (`2N - 3`, Kraft sum $= 1.000$ exact!).
- **`CompactNet(16, 2)` Warp-XOR:** `S = 4` UNSAT (`0.2s`), `S = 5` UNSAT (`3.2s`); achieved **`S = 7`** (`[1,2,4,8,3,2,1]`, vs Bitonic `10`).
- **`CompactNet(16, 4)` Warp-XOR:** `S = 5` UNSAT (`2.8s`); achieved **`S = 9`** (`[1,2,1,15,2,1,7,2,1]`, vs Bitonic `10`).
- **`CompactNet(16, 2)` DPX-3:** `D = 3` UNSAT (`0.56s` pinL0); achieved **`D* = 4, I = 44`** (matching `SortedTop2_16_D4_I44`).

### 3. Complete Catalog of All 20 Exhaustively Verified `CompactNet(N, K)` Records

| Record File | `N, K` | Architecture | Depth / Shfls | Cost (CEs / Shfls / DPX Insns) | Verified States (≡ $2^N$) | vs `SortedTopK` Baseline | vs `Sort(N)` Baseline |
|---|---|---|---:|---:|---:|---|---|
| `CompactNet_16_K2_2CE_D6_C29.json` | 16, 2 | 2-CE | **6\*** | **29 CEs** | 137 | Matches (`D=6, C=29`) | **`-3D, -51.7% CEs`** (`D=9, C=60/61`) |
| `CompactNet_16_K4_2CE_D8_C42.json` | 16, 4 | 2-CE | **8** | **42 CEs** | 2,517 | Matches (`D=8, C=42`) | **`-1D, -30.0% CEs`** (`D=9, C=60/61`) |
| `CompactNet_16_K6_2CE_D9_C45.json` | 16, 6 | 2-CE | **9** | **45 CEs** | 14,893 | **`-3 CEs`** vs D9 prune (`C=48`) | **`-25.0% CEs`** (`D=9, C=60/61`) |
| `CompactNet_16_K2_WarpXOR_S7.json` | 16, 2 | Warp-XOR | **7** | **7 shfls** | 137 | Matches (`S=7`) | **`-30.0% shfls`** (Bitonic `10`) |
| `CompactNet_16_K4_WarpXOR_S9.json` | 16, 4 | Warp-XOR | **9** | **9 shfls** | 2,517 | Matches (`S=9`) | **`-10.0% shfls`** (Bitonic `10`) |
| `CompactNet_16_K6_WarpXOR_S10.json` | 16, 6 | Warp-XOR | **10** | **10 shfls** | 14,893 | Matches (`S=10`) | Matches Bitonic (`10`) |
| `CompactNet_16_K2_DPX_D4_I44.json` | 16, 2 | DPX-3 | **4\*** | **44 insns** (`9S3+4S2`) | 137 | Matches `SortedTop2_16` (`D=4, I=44`) | **`-3D, -60.7% insns`** (`D=7, I=112`) |
| **`CompactNet_16_K4_DPX_D6_I72.json`** | 16, 4 | DPX-3 | **6** | **72 insns** (`15S3+6S2`) | 2,517 (**+ 65,536**) | **NEW RECORD: `-12 insns (-14.3%)`** vs `I=84`! | **`-1D, -35.7% insns`** (`D=7, I=112`) |
| `CompactNet_16_K6_DPX_D7_I92.json` | 16, 6 | DPX-3 | **7** | **92 insns** (`18S3+10S2`) | 14,893 | New (`I=92`) | **`-17.9% insns`** (`D=7, I=112`) |
| `CompactNet_32_K2_2CE_D8_C61.json` | 32, 2 | 2-CE | **8** | **61 CEs** (`2N-3`) | 529 | Matches | **`-6D, -67.0% CEs` (`3.03×`)** (`D=14, C=185`) |
| `CompactNet_32_K4_2CE_D12_C96.json` | 32, 4 | 2-CE | **12** | **96 CEs** | 41,449 | Matches | **`-2D, -48.1% CEs`** (`D=14, C=185`) |
| `CompactNet_32_K8_2CE_D14_C136.json` | 32, 8 | 2-CE | **14** | **136 CEs** | 15,033,173 | Matches | **`-26.5% CEs`** (`D=14, C=185`) |
| `CompactNet_32_K2_WarpXOR_S9.json` | 32, 2 | Warp-XOR | **9** | **9 shfls** | 529 | Matches (`S=9`) | **`-40.0% shfls` (`1.67×`)** (Bitonic `15`) |
| `CompactNet_32_K4_WarpXOR_S12.json` | 32, 4 | Warp-XOR | **12** | **12 shfls** | 41,449 | Matches (`S=12`) | **`-20.0% shfls` (`1.25×`)** (Bitonic `15`) |
| `CompactNet_32_K8_WarpXOR_S14.json` | 32, 8 | Warp-XOR | **14** | **14 shfls** | 15,033,173 | Matches (`S=14`) | **`-6.7% shfls`** (Bitonic `15`) |
| `CompactNet_32_K2_DPX_D5_I94.json` | 32, 2 | DPX-3 | **5** | **94 insns** (`21S3+5S2`) | 529 | Matches `SortedTop2_32` (`D=5, I=94`) | **`-6D, -73.0% insns` (`3.70×`)** (`D=11, I=348`) |
| `CompactNet_32_K4_DPX_D8_I160.json` | 32, 4 | DPX-3 | **8** | **160 insns** (`33S3+14S2`) | 41,449 | New (`D=8, I=160`) | **`-3D, -54.0% insns` (`2.18×`)** (`D=11, I=348`) |
| `CompactNet_32_K8_DPX_D10_I248.json` | 32, 8 | DPX-3 | **10** | **248 insns** (`46S3+32S2`) | 15,033,173 | Matches `SortedTop8_32` (`D=10, I=248`) | **`-1D, -28.7% insns`** (`D=11, I=348`) |
| `CompactNet_64_K4_Wave64XOR_S15.json` | 64, 4 | Wave64-XOR | **15** | **15 shfls** | 679,121 | Matches `W64_SortedTopK4` (`S=15`) | **`-28.6% shfls` (`1.40×`)** (Bitonic `21`) |
| `CompactNet_64_K4_DPX_D10_I336.json` | 64, 4 | DPX-3 | **10** | **336 insns** (`69S3+30S2`) | 679,121 | New (`D=10, I=336`) | **`-5D, -66.8% insns` (`3.01×`)** (`D=15, I=1012`) |

---

## Caveats & Engineering Notes

1. **FP32 Addition Non-Associativity:** `Trans24-Factored` and `Trans24-19Profile` are 100% algebraically exact over $\mathbb{R}$ and exact integers (`0` errors / 500k `int64` tiles). In IEEE-754 FP32, different addition parenthesizations of 8 floats can differ by 1–2 ULPs ($\le 1.27 \times 10^{-7}$ relative) on exact ties; the returned mask is always a valid transposable 2:4 mask with zero practical weight-mass loss.
2. **DPX `vmax3.u32` Packed Mode vs FP32 Mode:** In `trans24_compact.cuh`, `trans24_exact_dpx_u16_4x4` packs `(score_u16 << 16) | mask16` into one `uint32_t` so Hopper/Blackwell `vmax3.u32` computes both 3-way max and argmax mask in a single DPX instruction (exact for any non-negative `uint16_t` weights whose 8-element sum $< 65536$, e.g. quantized INT8/FP8/13-bit fixed-point). For full-dynamic-range IEEE-754 FP32 weights, `trans24_exact_dpx_4x4` uses exact FP32 arithmetic + `__CUDA_ARCH__ >= 900` bit-exact sortable-int32 `vmax3.s32` / branchless `selp` with zero quantization error.
3. **Host-Only CUDA Validation:** `nvcc` is not installed on this CPU-only build host (`tower` Core i3-12100); all algorithms, exact constants, and `(mask, dir_mask)` tables inside `cuda/llm_gpu/trans24_compact.cuh` are bit-for-bit verified by host C++ unit tests against brute-force 90-mask and exhaustive SWAR evaluators.
