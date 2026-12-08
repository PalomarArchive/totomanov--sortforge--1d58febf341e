# SortForge Research Papers (`papers/`)

**9 publication-ready pdfLaTeX manuscripts (100 compiled pages total, 10–13 pages each at standard `11pt` with `1.25in` margins)** by **Anton Totomanov** (ORCID `0009-0006-9055-602X`), backed by **10 pure-core Lean 4.35.0 proof modules** (`proofs/*.lean`, zero external dependencies, zero `sorry`, standard axioms only), machine-checked SAT/UNSAT certificates, and 680+ formally verified circuits in `records/`.

**Zenodo Archive (`v0.1.0`):** [`10.5281/zenodo.24969641`](https://doi.org/10.5281/zenodo.24969641) · **Concept DOI (all versions):** [`10.5281/zenodo.24969640`](https://doi.org/10.5281/zenodo.24969640)

Every paper directory contains:
- `main.tex`: pure pdfLaTeX source (standard TeX Live packages only, Hexagon Math & IACR ePrint ready)
- `main.pdf`: 2-pass compiled PDF (`0` errors, `0` undefined references/citations, `0` overfull hboxes)
- `submission_meta.json`: structured metadata (title, concise abstract, subjects, ORCID, `HEX 1.0`, AI provenance disclosure, target peer-reviewed venue)

Clean source-only upload archives (ready for direct upload to Hexagon Math or IACR ePrint) are packaged in `papers/dist/<slug>.zip`.

## Paper Portfolio & 7-Day Drop Order

| Drop Day | Paper | Pages | Preprint Venue | Target Peer-Reviewed Venue | Pure-Core Lean 4 Proof | Upload Bundle |
|---:|---|---:|---|---|---|---|
| **Day 1** | **02.** [Three-Element Pruning Lower Bounds for Sorting Networks](02_triple_kraft_lower_bounds/main.pdf) | 11 | Hexagon Math (`math.CO`, `cs.CC`, `cs.LO`) + Zenodo | JAR / AFM / E-JC | [`TripleKraft.lean`](../proofs/TripleKraft.lean) | [`02_triple_kraft_lower_bounds.zip`](dist/02_triple_kraft_lower_bounds.zip) |
| **Day 1** | **08.** [Zero-Conflict Column-Major Periodic Sorting for Post-Quantum Cryptography](08_pqc_constant_time_sorting/main.pdf) | 10 | IACR ePrint + Zenodo | TCHES / PQCrypto | [`ZeroConflictPeriodic.lean`](../proofs/ZeroConflictPeriodic.lean) | [`08_pqc_constant_time_sorting.zip`](dist/08_pqc_constant_time_sorting.zip) |
| **Day 1** | **09.** [Rotation-Minimal CKKS Selection, Singer Halvers, and Half-Gate Oblivious Sorting](09_fhe_ckks_singer_tfhe_selection/main.pdf) | 13 | IACR ePrint + Zenodo | TCHES / PETS / CCS | [`CkksSingerMapB.lean`](../proofs/CkksSingerMapB.lean) | [`09_fhe_ckks_singer_tfhe_selection.zip`](dist/09_fhe_ckks_singer_tfhe_selection.zip) |
| **Day 2** | **01.** [Improved Constructive Sorting Networks via Periodic Merging and Young Quarter-Splits](01_van_voorhis_periodic_sorting/main.pdf) | 12 | Hexagon Math (`math.CO`, `cs.DS`) + Zenodo | E-JC / Combinatorica / SODA | [`PeriodicMerge.lean`](../proofs/PeriodicMerge.lean) | [`01_van_voorhis_periodic_sorting.zip`](dist/01_van_voorhis_periodic_sorting.zip) |
| **Day 3** | **04.** [Depth-Optimal $k$-ary Merging and Constant-Depth Byzantine Trimming](04_antipodal_modk_dpx_byztrim/main.pdf) | 10 | Hexagon Math (`cs.DS`, `math.CO`, `cs.DC`) + Zenodo | SODA / SPAA / ICALP / AFM | [`AntipodalModK.lean`](../proofs/AntipodalModK.lean) + [`DpxOptimality.lean`](../proofs/DpxOptimality.lean) | [`04_antipodal_modk_dpx_byztrim.zip`](dist/04_antipodal_modk_dpx_byztrim.zip) |
| **Day 4** | **03.** [Optimal Depth of Median Selection Networks for up to 16 Inputs](03_median_depth_optimality/main.pdf) | 11 | Hexagon Math (`cs.LO`, `math.CO`, `cs.DM`) + Zenodo | SAT / JAR / Exp. Math. | [`MedianOptimality.lean`](../proofs/MedianOptimality.lean) | [`03_median_depth_optimality.zip`](dist/03_median_depth_optimality.zip) |
| **Day 5** | **05.** [Exact Optimality and Shared-Core DAGs for Sliding-Window Median Filters](05_sliding_window_forked_dag_medians/main.pdf) | 12 | Hexagon Math (`cs.DS`, `cs.CG`) + Zenodo | SPAA / ALENEX / ACM TOMS | [`WindowOptimality.lean`](../proofs/WindowOptimality.lean) | [`05_sliding_window_forked_dag_medians.zip`](dist/05_sliding_window_forked_dag_medians.zip) |
| **Day 6** | **06.** [Zero-Blend Cyclic Schedules for Vectorized Top-$L$ Selection](06_cayley_simd_crossbar_selection/main.pdf) | 10 | Hexagon Math (`cs.DS`, `cs.DM`) + Zenodo | SPAA / PPoPP / VLDB | [`CayleyTopL.lean`](../proofs/CayleyTopL.lean) | [`06_cayley_simd_crossbar_selection.zip`](dist/06_cayley_simd_crossbar_selection.zip) |
| **Day 7** | **07.** [Pure-XOR Half-Mirror Merging and Warp-Level Top-$K$ Selection Networks](07_gpu_pure_xor_half_mirror_topk/main.pdf) | 11 | Hexagon Math (`cs.DS`, `cs.DM`) + Zenodo | PPoPP / SC / MLSys | [`HalfMirrorMerge.lean`](../proofs/HalfMirrorMerge.lean) | [`07_gpu_pure_xor_half_mirror_topk.zip`](dist/07_gpu_pure_xor_half_mirror_topk.zip) |

## Rebuilding All PDFs & Verifying All Lean Proofs

```bash
# Verify all 10 pure-core Lean 4.35.0 proof modules (both standalone and via Lake)
lake build
for f in proofs/*.lean; do lean "$f"; done

# Rebuild any paper PDF
(cd papers/02_triple_kraft_lower_bounds && pdflatex main.tex && pdflatex main.tex)
```
