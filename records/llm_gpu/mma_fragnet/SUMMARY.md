# MMA-FragNet: Tensor-Core-Fragment-Native Zero-SMEM Comparator Networks

All circuits operate strictly inside a **4-thread Tensor Core quad (`lanes 4q..4q+3`, `xor_mask ∈ {1, 2}` ONLY)** matching NVIDIA `mma.m16n8k16` / `wgmma.m64nNk16` register layouts (`col(t, k) = 2*t + (k&1) + 8*(k>>1)`), executing **8 independent rows per 32-lane warp simultaneously** with **0 B Shared Memory** and **0 `__syncthreads()`**.

## Two Universal Exact-Optimal Families Discovered

1. **Quad-Cascade (`S = 3`, `SHFL = 3m` — Exact Information-Theoretic Optimum for Distributed 4-Lane `Top-(4m)`):**
   - Pure zero-branch, zero-`selp`, uniform `shfl.sync.bfly(r[i], mask)` with `mask = 2, 1, 2` and a shrinking active-register ladder `4m -> 3m -> 2m -> m`.
   - Lower bound: `(4m, 0, 0, 0)` must move `>= 3m` winners off Lane 0 at `<= 1` per shuffle -> `SHFL >= 3m` (exact!).
   - Achieves `MMA_4x4/4x8/4x16_Top4` in **`SHFL = 3`**, `MMA_4x8/4x16_Top8` in **`SHFL = 6`**, and `MMA_4x16_Top16` in **`SHFL = 12`** (`2.67x` fewer shuffles than naive `2k` quad-merge!).

2. **Pipelined Quad-Routing (`SHFL = k + 1` — Exact Information-Theoretic Optimum for Single-Lane `Top-k`, `SortedTop-k`, and `OutlierScale_Top2_3rd`):**
   - Splits a distant lane's winners across the orthogonal butterfly link first, crossing the cut in parallel on both quad pairs simultaneously.
   - Lower bound: `(0, 0, 0, k)` cannot reach Lane 0 in shuffle 0 (`3 ^ 0 = 3 not in {1, 2}`), and Lane 0 receives `<= 1` item per subsequent shuffle -> `SHFL >= k + 1` (exact!).
   - Achieves `Top2` in **`SHFL = 3`** (`SHFL=2` UNSAT across ALL placements!), `NVFP4/MXFP4 OutlierScale_Top2_3rd` in **`SHFL = 4`** (`SHFL=3` UNSAT across 1/2/3-lane placements!), `SortedTop4` in **`SHFL = 5`** (`SHFL=4` UNSAT!), and `SortedTop8` in **`SHFL = 9`** (`1.78x` fewer shuffles than naive 16!).

## Formally Verified Catalog & Honest Hardware Comparison

| Circuit | Layout (`4×r=N`) | Output Placement | `S` | `SHFL`/thr | `fmin/fmax` ops/thr | DPX3 ops/thr | SMEM (Ours vs STSM) | `__syncthreads` | Speedup vs Naive Quad / Bitonic `S` | Formal Proof |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`MMA_4x4_Top2`** | `4×4=16` | Lane 0 r[0..1] (unordered Top-2) | **3** | **3** | 22 | 22 | **0 B** vs 512 B | **0** vs 2 | **1.33×** SHFL / **3.33×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.001s`) |
| **`MMA_4x4_Top4`** | `4×4=16` | 4-lane r[0] (1 winner/lane) | **3** | **3** | 19 | 19 | **0 B** vs 512 B | **0** vs 2 | **2.67×** SHFL / **3.33×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.002s`) |
| **`MMA_4x4_Top4_SingleLane`** | `4×4=16` | Lane 0 r[0..3] (all 4 on Lane 0) | **5** | **5** | 42 | 42 | **0 B** vs 512 B | **0** vs 2 | **1.60×** SHFL / **2.00×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.002s`) |
| **`MMA_4x4_SortedTop4`** | `4×4=16` | Lane 0 r[0]>=r[1]>=r[2]>=r[3] | **5** | **5** | 45 | 45 | **0 B** vs 512 B | **0** vs 2 | **1.60×** SHFL / **2.00×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.002s`) |
| **`MMA_4x4_Sort16`** | `4×4=16` | 4-lane blocked desc (t0:0..3 .. t3:12..15) | **3** | **12** | 46 | 46 | **0 B** vs 512 B | **0** vs 2 | **1.00×** SHFL / **3.33×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.001s`) |
| **`MMA_4x4_Sort16_MinSHFL`** | `4×4=16` | 4-lane blocked desc (t0:0..3 .. t3:12..15) | **10** | **10** | 116 | 116 | **0 B** vs 512 B | **0** vs 2 | **1.20×** SHFL / **1.00×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.002s`) |
| **`MMA_4x4_NVFP4_OutlierScale_Top2_3rd`** | `4×4=16` | Lane 0 r[0..1]=Top-2, r[2]=exact 3rd-max | **4** | **4** | 24 | 19 | **0 B** vs 512 B | **0** vs 2 | **1.50×** SHFL / **2.50×** `S` | `2^16` SWAR + `2^16` CaDiCaL UNSAT (`0.001s`) |
| **`MMA_4x8_Top4`** | `4×8=32` | 4-lane r[0] (1 winner/lane) | **3** | **3** | 41 | 41 | **0 B** vs 1024 B | **0** vs 2 | **2.67×** SHFL / **5.00×** `S` | `2^32` CaDiCaL UNSAT (`0.004s`) |
| **`MMA_4x8_Top8`** | `4×8=32` | 4-lane r[0..1] (2 winners/lane) | **3** | **6** | 78 | 64 | **0 B** vs 1024 B | **0** vs 2 | **2.67×** SHFL / **5.00×** `S` | `2^32` CaDiCaL UNSAT (`0.019s`) |
| **`MMA_4x8_SortedTop8`** | `4×8=32` | Lane 0 r[0]>=...>=r[7] (sorted Top-8) | **9** | **9** | 244 | 230 | **0 B** vs 1024 B | **0** vs 2 | **1.78×** SHFL / **1.67×** `S` | `2^32` CaDiCaL UNSAT (`0.045s`) |
| **`MMA_4x8_Sort32`** | `4×8=32` | 4-lane blocked desc (t0:0..7 .. t3:24..31) | **3** | **24** | 142 | 128 | **0 B** vs 1024 B | **0** vs 2 | **1.00×** SHFL / **5.00×** `S` | `2^32` CaDiCaL UNSAT (`0.016s`) |
| **`MMA_4x8_MXFP4_OutlierScale_Top2_3rd`** | `4×8=32` | Lane 0 r[0..1]=Top-2, r[2]=exact 3rd-max | **4** | **4** | 46 | 33 | **0 B** vs 1024 B | **0** vs 2 | **1.50×** SHFL / **3.75×** `S` | `2^32` CaDiCaL UNSAT (`0.004s`) |
| **`MMA_4x16_Top4`** | `4×16=64` | 4-lane r[0] (1 winner/lane) | **3** | **3** | 85 | 85 | **0 B** vs 2048 B | **0** vs 2 | **2.67×** SHFL / **7.00×** `S` | `2^64` CaDiCaL UNSAT (`0.019s`) |
| **`MMA_4x16_Top8`** | `4×16=64` | 4-lane r[0..1] (2 winners/lane) | **3** | **6** | 156 | 128 | **0 B** vs 2048 B | **0** vs 2 | **2.67×** SHFL / **7.00×** `S` | `2^64` CaDiCaL UNSAT (`0.092s`) |
| **`MMA_4x16_Top16`** | `4×16=64` | 4-lane r[0..3] (4 winners/lane) | **3** | **12** | 270 | 226 | **0 B** vs 2048 B | **0** vs 2 | **2.67×** SHFL / **7.00×** `S` | `2^64` CaDiCaL UNSAT (`0.277s`) |

## Exact CaDiCaL UNSAT Lower-Bound Proofs

| Target | Lower Bound Proven | Method | Time (s) | Vars | Clauses | Generality Model |
|---|---|---|---:|---:|---:|---|
| `Top2_single(2,0,0,0)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.008 | 4895 | 22657 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Top2_adj(1,0,1,0)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.031 | 4895 | 22665 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Top2_diag(1,0,0,1)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.060 | 4895 | 22665 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Top4_4lane(1,1,1,1)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.005 | 4895 | 22681 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Top4_single(4,0,0,0)_SHFL4` | **`SHFL = 4` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.045 | 11117 | 54395 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Top4_single(4,0,0,0)_SHFL4` | **`SHFL = 4` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.045 | 11117 | 54395 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Sort16_S2_UNSAT` | **`S = 2` UNSAT** | CaDiCaL-UNSAT | 0.016 | 7715 | 36795 | `2-parallel-stages-full-4shfl-per-stage+Sort4+xor-in-{1,2}` |
| `Sort16_HopCut_SHFL7` | **`SHFL = 7` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `hamming-hop-cut-32-hops/4-per-shfl` |
| `NVFP4_single(2+1@t0)_SHFL3` | **`SHFL = 3` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.015 | 8006 | 38535 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `NVFP4_2lane(2@t0,3rd@t2)_SHFL3` | **`SHFL = 3` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.278 | 10822 | 52383 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `NVFP4_2lane(1+1@t0,1@t2)_SHFL3` | **`SHFL = 3` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.383 | 10822 | 52393 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `NVFP4_3lane(1@t0,1@t1,3rd@t2)_SHFL3` | **`SHFL = 3` UNSAT** | CaDiCaL-CEGAR-UNSAT | 0.875 | 10822 | 52409 | `arbitrary-3layer-local-ops+arbitrary-slot-and-mode+xor-in-{1,2}` |
| `Top4_4x8_4lane_SHFL2` | **`SHFL = 2` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(4,0,0,0)-needs-3-exits` |
| `Top8_4x8_4lane_SHFL5` | **`SHFL = 5` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(8,0,0,0)-needs-6-exits-from-t0` |
| `SortedTop8_single_SHFL8` | **`SHFL = 8` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(0,0,0,8)-dist2-needs-k+1=9` |
| `Sort32_S2_UNSAT` | **`S = 2` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `stage-cut-symmetric-to-Sort16-S2-UNSAT` |
| `MXFP4_Top2_3rd_SHFL3` | **`SHFL = 3` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `inherits-NVFP4-SHFL3-UNSAT-all-placements` |
| `Top4_4x16_4lane_SHFL2` | **`SHFL = 2` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(4,0,0,0)-needs-3-exits` |
| `Top8_4x16_4lane_SHFL5` | **`SHFL = 5` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(8,0,0,0)-needs-6-exits` |
| `Top16_4x16_4lane_SHFL11` | **`SHFL = 11` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(16,0,0,0)-needs-12-exits` |

## Emitted CUDA Header & Bit-Exact Verification

- Drop-in header: [`cuda/llm_gpu/mma_fragnet.cuh`](../../../cuda/llm_gpu/mma_fragnet.cuh)
- Verified directly via `#define MMA_FRAGNET_HOST_SIM` against:
  - Exhaustive `2^16 = 65,536` binary inputs for all 7 `4×4` kernels.
  - Simultaneous 32-lane (8 independent Tensor Core rows) warp test confirming **0 cross-row interference**.
  - **100,000 adversarial IEEE-754 `float32` trials** (both SM90+ DPX `int32` bit-flip path AND native `fminf`/`fmaxf` path; includes `-0.0`, `+0.0`, subnormals `±FLT_TRUE_MIN`, `±FLT_MIN`, `±FLT_MAX`, `±inf`, ties, adjacent ULPs).
  - **100,000 adversarial packed `(fp32_score, uint16_idx)` `uint64_t` KV trials** with exact `mma.m16n8k16` column indices (`col(t, k) = 2*t + (k&1) + 8*(k>>1)`).
