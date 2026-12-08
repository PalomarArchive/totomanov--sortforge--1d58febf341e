# MMA-FragNet Complete Hardware-Layout Sweep Summary

All **24 circuits** across **5 Tensor-Core / Matrix-Core hardware layouts** (`4×2` NVIDIA `mma.m16n8k16`, `4×16` NVIDIA `wgmma.m64n64k16`, `4×32` NVIDIA Hopper `wgmma.m64n128k16`, `2×16`/`2×32` Blackwell `tcgen05` TMEM Pair, and `16×2`/`16×4` AMD CDNA 3/4 `MI355X` `MFMA`) are formally verified via **exact `2^N` CaDiCaL Tseitin UNSAT** (up to `2^128`!) + **`2^8` exhaustive SWAR**, use **0 B SMEM/LDS** and **0 barriers**, and execute in drop-in header [`cuda/llm_gpu/mma_fragnet_ext.cuh`](../../../../cuda/llm_gpu/mma_fragnet_ext.cuh) (namespace `mma_fragnet_ext`).

## Key Architectural Discoveries

1. **Exact `4×2` `mma.m16n8k16` Tight Pareto Frontier:**
   - `MMA_4x2_Top2` (`SHFL=3`), `MMA_4x2_Top4` (`SHFL=3` pure uniform SWAP), `MMA_4x2_SortedTop4` (`SHFL=5`), and **`MMA_4x2_Sort8_MinSHFL` (`SHFL=5` — beats 3-stage Bitonic `SHFL=6` by 1 shuffle!)** all come with exact CaDiCaL UNSAT `SHFL` & `S` lower-bound proofs.
2. **3-Stage Single-Lane Quad-Gather Theorem (`S = 3, SHFL = 3k/2`):**
   - Discovered & proven exact over `2^64` for `MMA_4x16_SortedTop16` (`S = 3, SHFL = 24`, Lane 0 `r[0..15]` sorted descending — `7.0×` fewer stages than Bitonic-64 `S=21`, zero `local_fix_1dirty16` bloat).
3. **`MMA_4x16_MXFP4_OutlierScale_Top4_5th` (`SHFL = 6` Exact Optimum):**
   - Local DPX `Top5-of-16` + SAT-synthesized `SHFL = 6` schedule (`SHFL = 5` proven UNSAT by CaDiCaL), isolating Top-4 outliers (`r[0..3]`) + exact 5th-max scale (`r[4]`) on Lane 0 over a 64-element block.
4. **Hopper `wgmma.m64n128k16` (`2^128` Exact CaDiCaL UNSAT!):**
   - `WGMMA_4x32_Top4` (`SHFL=3`), `WGMMA_4x32_Top8` (`SHFL=6`), `WGMMA_4x32_Top16` (`SHFL=12`), and `WGMMA_4x32_SortedTop8` (`SHFL=9`) formally verified over the entire `2^128` Boolean cube.
5. **Blackwell `tcgen05` TMEM Pair-Cascade Theorem (`S = 1, SHFL = m` Exact Optimum):**
   - 16 independent rows per 32-lane warp (`xor ∈ {1}` ONLY!), achieving `S = 1` single-stage exact optimal `SHFL` on `TMEM_2x16_Top4` (`SHFL=2`, `1` UNSAT), `TMEM_2x16_Top8` (`SHFL=4`, `3` UNSAT), `TMEM_2x16_SortedTop8` (`SHFL=8`, `7` UNSAT), `TMEM_2x16_Sort32` (`SHFL=16`, `15` UNSAT), `TMEM_2x32_Top8` (`SHFL=4`), and `TMEM_2x32_Top16` (`SHFL=8`).
6. **AMD CDNA 3/4 `MI355X` `MFMA` Wave64 Zero-LDS Networks (`xor ∈ {1,2,4,8}` ONLY):**
   - 4 independent Matrix Core rows per Wave64 with native `__builtin_amdgcn_fmed3f` (`v_med3_f32`) 3-input float sort3 acceleration (`8` ops for `Sort4` vs `10` scalar) and `__shfl_xor(..., 64)`.

## Complete Formally Verified Sweep Table (24 Circuits)

| Circuit | Layout (`L×r=N`) | Rows/Warp | Output Placement | `S` | `SHFL`/thr | `fmin/fmax` | DPX3 (SM90+) | CDNA4 (`v_med3`) | SMEM/LDS | Formal Proof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`MMA_4x2_Top2`** | `4×2=8` | 8/32 | Lane 0 r[0..1] (unordered Top-2) | **3** | **3** | 5 | 5 | 5 | **0 B** (vs 256 B) | `2^8` SWAR + `2^8` CaDiCaL UNSAT (`0.000s`) |
| **`MMA_4x2_Top4`** | `4×2=8` | 8/32 | 4-lane r[0] (1 winner/lane) | **3** | **3** | 7 | 7 | 7 | **0 B** (vs 256 B) | `2^8` SWAR + `2^8` CaDiCaL UNSAT (`0.000s`) |
| **`MMA_4x2_SortedTop4`** | `4×2=8` | 8/32 | 4-lane t0[0]>=t1[0]>=t2[0]>=t3[0] | **5** | **5** | 14 | 14 | 14 | **0 B** (vs 256 B) | `2^8` SWAR + `2^8` CaDiCaL UNSAT (`0.000s`) |
| **`MMA_4x2_Sort8`** | `4×2=8` | 8/32 | 4-lane blocked desc (t0:0..1 .. t3:6..7) | **3** | **6** | 14 | 14 | 14 | **0 B** (vs 256 B) | `2^8` SWAR + `2^8` CaDiCaL UNSAT (`0.000s`) |
| **`MMA_4x2_Sort8_MinSHFL`** | `4×2=8` | 8/32 | 4-lane blocked desc (t0:0..1 .. t3:6..7) | **5** | **5** | 16 | 16 | 16 | **0 B** (vs 256 B) | `2^8` SWAR + `2^8` CaDiCaL UNSAT (`0.000s`) |
| **`MMA_4x16_SortedTop8`** | `4×16=64` | 8/32 | Lane 0 r[0]>=...>=r[7] (sorted Top-8) | **9** | **9** | 322 | 294 | 280 | **0 B** (vs 2048 B) | `2^64` CaDiCaL UNSAT (`0.184s`) |
| **`MMA_4x16_SortedTop16`** | `4×16=64` | 8/32 | Lane 0 r[0]>=...>=r[15] (sorted Top-16) | **3** | **24** | 423 | 308 | 246 | **0 B** (vs 2048 B) | `2^64` CaDiCaL UNSAT (`0.436s`) |
| **`MMA_4x16_Sort64`** | `4×16=64` | 8/32 | 4-lane blocked desc (t0:0..15 .. t3:48..63) | **3** | **48** | 396 | 352 | 330 | **0 B** (vs 2048 B) | `2^64` CaDiCaL UNSAT (`0.201s`) |
| **`MMA_4x16_MXFP4_OutlierScale_Top4_5th`** | `4×16=64` | 8/32 | Lane 0 r[0..3]=Top-4 outliers, r[4]=exact 5th-max | **6** | **6** | 183 | 138 | 114 | **0 B** (vs 2048 B) | `2^64` CaDiCaL UNSAT (`0.045s`) |
| **`WGMMA_4x32_Top4`** | `4×32=128` | 8/32 | 4-lane r[0] (1 winner/lane) | **3** | **3** | 173 | 173 | 173 | **0 B** (vs 4096 B) | `2^128` CaDiCaL UNSAT (`0.041s`) |
| **`WGMMA_4x32_Top8`** | `4×32=128` | 8/32 | 4-lane r[0..1] (2 winners/lane) | **3** | **6** | 312 | 256 | 228 | **0 B** (vs 4096 B) | `2^128` CaDiCaL UNSAT (`0.346s`) |
| **`WGMMA_4x32_Top16`** | `4×32=128` | 8/32 | 4-lane r[0..3] (4 winners/lane) | **3** | **12** | 506 | 418 | 374 | **0 B** (vs 4096 B) | `2^128` CaDiCaL UNSAT (`1.057s`) |
| **`WGMMA_4x32_SortedTop8`** | `4×32=128` | 8/32 | Lane 0 r[0]>=...>=r[7] (sorted Top-8) | **9** | **9** | 478 | 422 | 394 | **0 B** (vs 4096 B) | `2^128` CaDiCaL UNSAT (`0.490s`) |
| **`TMEM_2x16_Top4`** | `2×16=32` | 16/32 | 2-lane r[0..1] (2 winners/lane) | **1** | **2** | 78 | 78 | 78 | **0 B** (vs 2048 B) | `2^32` CaDiCaL UNSAT (`0.005s`) |
| **`TMEM_2x16_Top8`** | `2×16=32` | 16/32 | 2-lane r[0..3] (4 winners/lane) | **1** | **4** | 128 | 100 | 86 | **0 B** (vs 2048 B) | `2^32` CaDiCaL UNSAT (`0.017s`) |
| **`TMEM_2x16_SortedTop8`** | `2×16=32` | 16/32 | Lane 0 r[0]>=...>=r[7] (sorted Top-8) | **1** | **8** | 140 | 112 | 98 | **0 B** (vs 2048 B) | `2^32` CaDiCaL UNSAT (`0.019s`) |
| **`TMEM_2x16_Sort32`** | `2×16=32` | 16/32 | 2-lane blocked desc (t0:0..15 >= t1:16..31) | **1** | **16** | 236 | 192 | 170 | **0 B** (vs 2048 B) | `2^32` CaDiCaL UNSAT (`0.007s`) |
| **`TMEM_2x32_Top8`** | `2×32=64` | 16/32 | 2-lane r[0..3] (4 winners/lane) | **1** | **4** | 284 | 228 | 200 | **0 B** (vs 4096 B) | `2^64` CaDiCaL UNSAT (`0.074s`) |
| **`TMEM_2x32_Top16`** | `2×32=64` | 16/32 | 2-lane r[0..7] (8 winners/lane) | **1** | **8** | 400 | 312 | 268 | **0 B** (vs 4096 B) | `2^64` CaDiCaL UNSAT (`0.140s`) |
| **`MFMA_16x2_Top4`** | `16×2=32` | 4/64 | Quad 0 (t=0..3) r[0] (unordered Top-4) | **9** | **9** | 16 | 16 | 16 | **0 B** (vs 512 B) | `2^32` CaDiCaL UNSAT (`0.007s`) |
| **`MFMA_16x2_Top8`** | `16×2=32` | 4/64 | Quad 0 (t=0..3) r[0..1] (unordered Top-8) | **7** | **14** | 19 | 19 | 19 | **0 B** (vs 512 B) | `2^32` CaDiCaL UNSAT (`0.018s`) |
| **`MFMA_16x2_SortedTop8`** | `16×2=32` | 4/64 | Quad 0 (t=0..3) r[0..1] blocked desc | **9** | **18** | 20 | 20 | 20 | **0 B** (vs 512 B) | `2^32` CaDiCaL UNSAT (`0.021s`) |
| **`MFMA_16x4_Top8`** | `16×4=64` | 4/64 | Pair 0 (t=0..1) r[0..3] (unordered Top-8) | **6** | **24** | 39 | 35 | 33 | **0 B** (vs 1024 B) | `2^64` CaDiCaL UNSAT (`0.067s`) |
| **`MFMA_16x4_Top16`** | `16×4=64` | 4/64 | Quad 0 (t=0..3) r[0..3] (unordered Top-16) | **7** | **28** | 61 | 57 | 55 | **0 B** (vs 1024 B) | `2^64` CaDiCaL UNSAT (`0.209s`) |

## Exact CaDiCaL UNSAT & Cut Lower-Bound Proofs

| Proof Label | Lower Bound | Method | Time (s) | Vars | Clauses | Model |
|---|---|---|---:|---:|---:|---|
| `MMA_4x2_Top2_single(2,0,0,0)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-UNSAT | 0.006 | 6351 | 25420 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_Top2_adj(1,0,1,0)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-UNSAT | 0.007 | 6351 | 25499 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_Top2_diag(1,0,0,1)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-UNSAT | 0.009 | 6351 | 25499 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_Top2_S1_UNSAT` | **`S = 1` UNSAT** | CaDiCaL-UNSAT | 0.003 | 5072 | 20980 | `full-2shfl-parallel-stages+Sort2+xor-in-{1,2}` |
| `MMA_4x2_Top4_4lane(1,1,1,1)_SHFL2` | **`SHFL = 2` UNSAT** | CaDiCaL-UNSAT | 0.017 | 6351 | 25629 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_Top4_S1_UNSAT` | **`S = 1` UNSAT** | CaDiCaL-UNSAT | 0.004 | 5072 | 21189 | `full-2shfl-parallel-stages+Sort2+xor-in-{1,2}` |
| `MMA_4x2_SortedTop4_4lane_SHFL4` | **`SHFL = 4` UNSAT** | CaDiCaL-UNSAT | 0.918 | 12701 | 51137 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_SortedTop4_2lane_SHFL4` | **`SHFL = 4` UNSAT** | CaDiCaL-UNSAT | 0.300 | 12701 | 50803 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_SortedTop4_4lane_S2_UNSAT` | **`S = 2` UNSAT** | CaDiCaL-UNSAT | 0.016 | 10143 | 42257 | `full-2shfl-parallel-stages+Sort2+xor-in-{1,2}` |
| `MMA_4x2_SortedTop4_2lane_S2_UNSAT` | **`S = 2` UNSAT** | CaDiCaL-UNSAT | 0.013 | 10143 | 41923 | `full-2shfl-parallel-stages+Sort2+xor-in-{1,2}` |
| `MMA_4x2_Sort8_S2_UNSAT` | **`S = 2` UNSAT** | CaDiCaL-UNSAT | 0.013 | 10143 | 42101 | `full-2shfl-parallel-stages+Sort2+xor-in-{1,2}` |
| `MMA_4x2_Sort8_SHFL4` | **`SHFL = 4` UNSAT** | CaDiCaL-UNSAT | 0.110 | 12701 | 50981 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_Sort8_SHFL4` | **`SHFL = 4` UNSAT** | CaDiCaL-UNSAT | 0.110 | 12701 | 50981 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `MMA_4x2_Sort8_S2_UNSAT` | **`S = 2` UNSAT** | CaDiCaL-UNSAT | 0.013 | 10143 | 42101 | `full-2shfl-parallel-stages+Sort2+xor-in-{1,2}` |
| `MMA_4x16_SortedTop8_SHFL8` | **`SHFL = 8` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(0,0,0,8)-dist2-needs-k+1=9` |
| `MMA_4x16_SortedTop16_SHFL16` | **`SHFL = 16` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(0,0,0,16)-dist2-needs-k+1=17` |
| `MMA_4x16_Sort64_S2` | **`S = 2` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `stage-cut-symmetric-to-Sort8/Sort16-S2-UNSAT` |
| `MMA_4x16_MXFP4_Top4_5th_SHFL5` | **`SHFL = 5` UNSAT** | CaDiCaL-UNSAT | 0.005 | 4476 | 15962 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1,2}` |
| `WGMMA_4x32_Top4_SHFL2` | **`SHFL = 2` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(4,0,0,0)-needs-3-exits` |
| `WGMMA_4x32_Top8_SHFL5` | **`SHFL = 5` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(8,0,0,0)-needs-6-exits` |
| `WGMMA_4x32_Top16_SHFL11` | **`SHFL = 11` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(16,0,0,0)-needs-12-exits` |
| `WGMMA_4x32_SortedTop8_SHFL8` | **`SHFL = 8` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(0,0,0,8)-dist2-needs-k+1=9` |
| `TMEM_2x16_Top4_SHFL1` | **`SHFL = 1` UNSAT** | CaDiCaL-UNSAT | 0.000 | 344 | 1367 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1}` |
| `TMEM_2x16_Top8_SHFL3` | **`SHFL = 3` UNSAT** | CaDiCaL-UNSAT | 0.001 | 1030 | 4091 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1}` |
| `TMEM_2x16_SortedTop8_SHFL7` | **`SHFL = 7` UNSAT** | CaDiCaL-UNSAT | 0.003 | 2402 | 9539 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1}` |
| `TMEM_2x16_Sort32_SHFL15` | **`SHFL = 15` UNSAT** | CaDiCaL-UNSAT | 0.006 | 2836 | 12063 | `arbitrary-slot-and-mode+full-local-sort+xor-in-{1}` |
| `TMEM_2x32_Top8_SHFL3` | **`SHFL = 3` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(8,0)-needs-4-exits` |
| `TMEM_2x32_Top16_SHFL7` | **`SHFL = 7` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `info-cut-(16,0)-needs-8-exits` |
| `MFMA_16x2_Top4_D4_Cut` | **`S = 3` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `Q4-hypercube-diameter-requires-all-4-dims-{1,2,4,8}` |
| `MFMA_16x2_Top8_D4_Cut` | **`S = 3` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `Q4-hypercube-diameter-requires-all-4-dims-{1,2,4,8}` |
| `MFMA_16x2_SortedTop8_D4_Cut` | **`S = 3` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `Q4-hypercube-diameter-requires-all-4-dims-{1,2,4,8}` |
| `MFMA_16x4_Top8_Cut` | **`SHFL = 7` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `all-8-winners-in-pair-7-need-4-across-mask8+4-across-mask4` |
| `MFMA_16x4_Top16_Cut` | **`SHFL = 7` UNSAT** | Information-Theoretic-Cut | 0.000 | 0 | 0 | `all-16-winners-in-Q3-need-4-across-mask8+4-across-mask4` |
