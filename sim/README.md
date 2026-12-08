# `sfsim` — GPU-less CUDA SASS Performance Simulator

Fast, zero-GPU performance simulator for predicting relative speedups of CUDA sorting, top-k, reduction, and MoE routing kernels across five NVIDIA architectures (**RTX A6000 `sm_86`**, **H100 `sm_90a`**, **B200 `sm_100a`**, **B300 `sm_103a`**, and **RTX PRO 6000 `sm_120`**).

## How it works

1. **Real compilation & disassembly (no GPU needed):** compiles `.cu` files to target `.cubin`s with `nvcc` (either local CUDA Toolkit or free PyPI `nvidia-cuda-nvcc-cu13` / `nvidia-cu13` wheels), reads exact register/spill/SMEM occupancy from `ptxas -v`, and parses `nvdisasm -hex -c` SASS + 128-bit control words (`stall`, `wr_bar`, `rd_bar`, `wait_mask`).
2. **Concrete scalar & 32-lane SMEM analysis:** solves static loop trip counts directly from SASS (`LOP3`/`PLOP3`, `R`/`UR`, `BRA.U`, `UISETP`, predicated exits) and computes hardware 32-bank SMEM wavefront cycles per `LDS`/`STS`.
3. **Compiled-C 4-subcore SM engine (`sfsim_core.c`):** auto-compiles once into `~/.cache/sfsim/lib/` with `gcc -O3 -march=native -fopenmp` and simulates all 4 sub-cores simultaneously (private `FMA`/`IMAD`/`ALU`/`DPX`/`FP64`/`SFU`/`UDP`/`CTRL` queues, SM-wide shared SMEM/MIO/GMEM crossbars, `SB0..SB5` scoreboards, cross-subcore CTA `BAR.SYNC`, and Little's Law HBM roofline).

## Validation against live GPU silicon (142 pairs, 5 GPUs)

| Suite | GPU(s) | Pairs | Direction | <10% Err | MAPE |
|---|---|---:|---:|---:|---:|
| CCCL Block/WarpMergeSort & TopK | H100 `sm_90a` | 25 | 25/25 (100%) | 14/25 | 9.9% |
| CCCL Block/WarpMergeSort & TopK | B200 `sm_100a` | 25 | 25/25 (100%) | 16/25 | 8.4% |
| CCCL `WarpBitonicSort` + `SEL f32` | H100 `sm_90a` | 20 | 20/20 (100%) | 20/20 | 3.7% |
| CCCL `WarpBitonicSort` + `SEL f32` | B200 `sm_100a` | 20 | 20/20 (100%) | 18/20 | 4.7% |
| CCCL `WarpBitonicSort` + `SEL f32` | RTX PRO 6000 `sm_120` | 18 | 16/18 (89%) | 17/18 | 5.3% |
| SGLang MoE `route_warp` | H100 `sm_90a` | 8 | 8/8 (100%) | 6/8 | 6.2% |
| SGLang MoE `route_warp` | B200 `sm_100a` | 8 | 8/8 (100%) | 8/8 | 2.5% |
| Out-of-sample `NVIDIA/cccl` CI PRs (`#11974`, `#11878`, `#11060`) | A6000, B200, B300 | 18 | 18/18 (100%) | 12/18 | 11.0% |
| **Total** | **5 NVIDIA GPUs** | **142** | **140/142 (98.6%)** | **111/142 (78.2%)** | **7.0%** |

Warm simulation runtime for all 142 pairs is **~0.39 s** (**~2.6 ms/pair**) on an 8-core CPU.

## Usage

```bash
# Verify C engine, OpenMP batching, loop solver, and SMEM bank analyzer (no CUDA required)
python3 sim/sfsim.py selftest
python3 -m unittest sim/test_sfsim.py

# Compare a baseline vs optimized CUDA kernel across H100 and B200
python3 sim/sfsim.py compare \
  --base base.cu --opt opt.cu \
  --arch sm_90a,sm_100a \
  --kernel k_my_sort \
  --grid 16384 --block 256 --hbm-bytes 134217728 \
  -I cuda/

# Profile every kernel in a .cu file on B200
python3 sim/sfsim.py profile kernel.cu --arch sm_100a --grid 16384 --block 256
```

### Toolchain lookup

`sfsim.py` locates `nvcc` and `nvdisasm` automatically from `SFSIM_CUDA_BIN`, `SFSIM_CUDA_ROOT`, `CUDA_HOME`, `$PATH`, active Python PyPI `nvidia-cu13` / `nvidia-cuda-nvcc-cu13` wheels, or `/usr/local/cuda/bin`. Cache location defaults to `~/.cache/sfsim` (override via `SFSIM_CACHE_DIR`).
