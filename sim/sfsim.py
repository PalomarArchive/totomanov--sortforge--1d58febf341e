#!/usr/bin/env python3
"""
sfsim — Fast Compiled-C 4-Subcore GPU-less CUDA SASS Performance Simulator
        for NVIDIA Ampere (sm_86), Hopper (sm_90a), Blackwell (sm_100a / sm_103a),
        and RTX Blackwell (sm_120).

Zero GPU required. Uses only nvcc + ptxas + nvdisasm (from CUDA Toolkit or free PyPI
`nvidia-cuda-nvcc-cu13` / `nvidia-cu13` wheels) and a local C compiler (gcc -O3 -fopenmp).

Pipeline:
  1. Compiles CUDA C++ kernels to target .cubin binaries (cached on disk).
  2. Extracts exact register count, spills, and shared memory from `ptxas -v` -> occupancy.
  3. Parses `nvdisasm -hex -c` SASS + 128-bit control words (stall, wr_bar, rd_bar, wait_mask).
  4. Runs a concrete scalar SASS propagator (LOP3/PLOP3 truth tables, R/UR, BRA.U, UISETP,
     predicated loop exits) to solve exact static loop trip counts automatically.
  5. Runs a 32-lane vector SASS address propagator (SR_TID.X = [0..31], exact LOP3 XOR-swizzle)
     to compute hardware 32-bank SMEM wavefront cycles per LDS/STS instruction.
  6. Packs decoded dynamic traces into 16-byte C structs (cached on disk) and runs a compiled-C
     (-O3 -march=native -fopenmp) full 4-subcore SM discrete-event simulator (`sfsim_core.c`)
     with private per-subcore pipes, SM-wide shared SMEM/MIO/GMEM crossbars, exact SB0..SB5
     read/write scoreboards, cross-subcore CTA BAR.SYNC, and Little's Law HBM roofline.

CLI examples:
  python3 sim/sfsim.py selftest
  python3 sim/sfsim.py profile kernel.cu --arch sm_100a --grid 16384 --block 256
  python3 sim/sfsim.py compare --base base.cu --opt opt.cu --arch sm_90a,sm_100a \\
      --kernel k_sort --grid 16384 --block 256 --hbm-bytes 134217728 -I include/
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import pickle
import re
import shutil
import site
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE_ROOT = Path(os.environ.get("SFSIM_CACHE_DIR", Path.home() / ".cache" / "sfsim"))
CUBIN_CACHE_DIR = CACHE_ROOT / "cubin_v1"
TRACE_CACHE_DIR = CACHE_ROOT / "trace_v5_6"
LIB_CACHE_DIR = CACHE_ROOT / "lib"

# Pre-compiled regexes for fast cold SASS analysis
_RE_REG = re.compile(r"^U?R\d+$")
_RE_PRED = re.compile(r"^U?P\d+$")
_RE_ANY_PRED = re.compile(r"^!?U?P(?:\d+|T)$")
_RE_REG_OR_PRED = re.compile(r"^U?[RP]\d+$")
_RE_PRED_PFX = re.compile(r"^@!?U?P\w+\s+")
_RE_MEM = re.compile(r"\[(U?R\d+|RZ|URZ)(?:\s*\+\s*(0x[0-9a-fA-F]+|\d+))?\]")
_RE_ISETP_CMP = re.compile(r"ISETP\.(EQ|NE|LT|LE|GT|GE)")
_RE_BRAU = re.compile(r"BRA\.U\s+(!?U?P\d+)\s*,")


# ============================================================================
# 1. Toolchain Discovery & Compiled-C 4-Subcore Engine Bindings
# ============================================================================
def find_cuda_toolchain() -> tuple[str, str, list[str], str]:
    """Locate (nvcc, nvdisasm, extra_include_flags, env_path) with zero hardcoded paths."""
    candidates: list[Path] = []
    if env_bin := os.environ.get("SFSIM_CUDA_BIN"):
        candidates.append(Path(env_bin))
    if env_root := os.environ.get("SFSIM_CUDA_ROOT"):
        candidates.append(Path(env_root) / "bin")
    if cuda_home := os.environ.get("CUDA_HOME"):
        candidates.append(Path(cuda_home) / "bin")

    # Search active Python environment for PyPI NVIDIA CUDA wheels (cu13 / cuda_nvcc)
    search_roots = list(site.getsitepackages()) if hasattr(site, "getsitepackages") else []
    if hasattr(site, "getusersitepackages"):
        search_roots.append(site.getusersitepackages())
    for sp in search_roots:
        p = Path(sp) / "nvidia"
        for sub in ("cu13/bin", "cuda_nvcc/bin", "cu12/bin"):
            if (p / sub).is_dir():
                candidates.append(p / sub)

    for std in (Path("/usr/local/cuda/bin"),):
        if std.is_dir():
            candidates.append(std)

    nvcc = shutil.which("nvcc")
    nvdisasm = shutil.which("nvdisasm")
    chosen_bin: Path | None = None

    for bdir in candidates:
        c_nvcc = bdir / "nvcc"
        c_dis = bdir / "nvdisasm"
        if c_nvcc.is_file() and c_dis.is_file():
            nvcc = str(c_nvcc)
            nvdisasm = str(c_dis)
            chosen_bin = bdir
            break

    if not nvcc or not nvdisasm:
        raise RuntimeError(
            "Could not locate `nvcc` and `nvdisasm`. Install CUDA Toolkit or the free PyPI "
            "wheel (`pip install nvidia-cuda-nvcc-cu13` / `nvidia-cu13`), or set SFSIM_CUDA_BIN."
        )

    extra_inc: list[str] = []
    path_parts: list[str] = []
    if chosen_bin is not None:
        root = chosen_bin.parent
        path_parts.append(str(chosen_bin))
        if (root / "nvvm/bin").is_dir():
            path_parts.append(str(root / "nvvm/bin"))
        if (root / "include").is_dir():
            extra_inc.append(f"-I{root / 'include'}")
    else:
        bdir = Path(nvcc).resolve().parent
        path_parts.append(str(bdir))
        if (bdir.parent / "nvvm/bin").is_dir():
            path_parts.append(str(bdir.parent / "nvvm/bin"))

    path_parts.append(os.environ.get("PATH", "/usr/bin:/bin"))
    return nvcc, nvdisasm, extra_inc, ":".join(path_parts)


PIPE_FMA      = 0
PIPE_IMAD     = 1
PIPE_ALU      = 2
PIPE_DPX      = 3
PIPE_FP64     = 4
PIPE_UDP      = 5
PIPE_SHFL     = 6
PIPE_VOTE     = 7
PIPE_REDUX_I  = 8
PIPE_REDUX_F  = 9
PIPE_MIO_MISC = 10
PIPE_SFU      = 11
PIPE_SMEM     = 12
PIPE_GMEM     = 13
PIPE_ATOM     = 14
PIPE_BAR      = 15
PIPE_CTRL     = 16

_SIM_INST_STRUCT = struct.Struct("<BBBBBBHf")


class CArchParams(ctypes.Structure):
    _fields_ = [
        ("tp_fma", ctypes.c_float),
        ("tp_imad", ctypes.c_float),
        ("tp_alu", ctypes.c_float),
        ("tp_dpx", ctypes.c_float),
        ("tp_fp64", ctypes.c_float),
        ("tp_udp", ctypes.c_float),
        ("tp_shfl_sm", ctypes.c_float),
        ("tp_vote_sm", ctypes.c_float),
        ("tp_redux_i_sm", ctypes.c_float),
        ("tp_redux_f_sm", ctypes.c_float),
        ("tp_mio_misc", ctypes.c_float),
        ("tp_sfu", ctypes.c_float),
        ("tp_gmem_sm", ctypes.c_float),
        ("tp_atom_sm", ctypes.c_float),
        ("lat_shfl", ctypes.c_float),
        ("lat_vote", ctypes.c_float),
        ("lat_redux_i", ctypes.c_float),
        ("lat_redux_f", ctypes.c_float),
        ("lat_sfu", ctypes.c_float),
        ("lat_lds", ctypes.c_float),
        ("lat_ldg", ctypes.c_float),
        ("lat_atom", ctypes.c_float),
        ("lat_bar", ctypes.c_float),
        ("lat_fp64", ctypes.c_float),
        ("fp64_shares_alu", ctypes.c_int),
        ("imad_shares_alu", ctypes.c_int),
    ]


class CSimJob(ctypes.Structure):
    _fields_ = [
        ("trace", ctypes.c_char_p),
        ("n_inst", ctypes.c_int),
        ("ap", ctypes.POINTER(CArchParams)),
        ("warps_per_sm", ctypes.c_int),
        ("warps_per_cta", ctypes.c_int),
    ]


_C_CORE = None


def get_c_core():
    """Compile (once into CACHE_ROOT/lib) and load sfsim_core.so."""
    global _C_CORE
    if _C_CORE is not None:
        return _C_CORE

    c_path = HERE / "sfsim_core.c"
    if not c_path.exists():
        raise FileNotFoundError(f"Missing C engine source: {c_path}")

    LIB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(c_path.read_bytes()).hexdigest()[:16]
    so_path = LIB_CACHE_DIR / f"sfsim_core_{src_hash}.so"

    if not so_path.exists():
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("Need `gcc` or `clang` to build sfsim_core.so.")
        tmp_so = LIB_CACHE_DIR / f".sfsim_core_{src_hash}_{os.getpid()}.so"
        # Try with OpenMP first, fall back cleanly to single-threaded C if libgomp is absent.
        cmd_omp = [cc, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", str(tmp_so), str(c_path)]
        res = subprocess.run(cmd_omp, capture_output=True, text=True)
        if res.returncode != 0:
            cmd_st = [cc, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(tmp_so), str(c_path)]
            subprocess.run(cmd_st, check=True)
        tmp_so.replace(so_path)

    lib = ctypes.CDLL(str(so_path))
    lib.simulate_sm_cycles.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(CArchParams), ctypes.c_int, ctypes.c_int
    ]
    lib.simulate_sm_cycles.restype = ctypes.c_double
    lib.simulate_sm_batch.argtypes = [
        ctypes.POINTER(CSimJob), ctypes.c_int, ctypes.POINTER(ctypes.c_double)
    ]
    lib.simulate_sm_batch.restype = None
    _C_CORE = lib
    return lib


# ============================================================================
# 2. Published NVIDIA GPU Architecture Specifications
# ============================================================================
@dataclass(frozen=True)
class ArchSpec:
    name: str
    arch: str
    sms: int
    clock_ghz: float
    hbm_bw_gbs: float
    tp_fma: float
    tp_imad: float
    tp_alu: float
    tp_dpx: float
    tp_fp64: float
    tp_udp: float
    tp_shfl_sm: float
    tp_vote_sm: float
    tp_redux_i_sm: float
    tp_redux_f_sm: float
    tp_mio_misc: float
    tp_sfu: float
    tp_gmem_sm: float
    tp_atom_sm: float
    lat_shfl: float
    lat_vote: float
    lat_redux_i: float
    lat_redux_f: float
    lat_sfu: float
    lat_lds: float
    lat_ldg: float
    lat_atom: float
    lat_bar: float
    lat_fp64: float = 8.0
    fp64_shares_alu: int = 0
    imad_shares_alu: int = 0
    max_warps_per_sm: int = 64
    max_blocks_per_sm: int = 32
    regs_per_sm: int = 65536
    max_smem_per_sm: int = 228 * 1024
    subcores_per_sm: int = 4
    hbm_eff: float = 0.84
    launch_us_graph: float = 1.25
    launch_us_std: float = 2.0

    def to_c(self) -> CArchParams:
        return CArchParams(
            self.tp_fma, self.tp_imad, self.tp_alu, self.tp_dpx, self.tp_fp64, self.tp_udp,
            self.tp_shfl_sm, self.tp_vote_sm, self.tp_redux_i_sm, self.tp_redux_f_sm,
            self.tp_mio_misc, self.tp_sfu, self.tp_gmem_sm, self.tp_atom_sm,
            self.lat_shfl, self.lat_vote, self.lat_redux_i, self.lat_redux_f,
            self.lat_sfu, self.lat_lds, self.lat_ldg, self.lat_atom, self.lat_bar,
            self.lat_fp64, self.fp64_shares_alu, self.imad_shares_alu,
        )


A6000 = ArchSpec(
    name="RTX A6000 (sm_86)", arch="sm_86", sms=84, clock_ghz=1.80, hbm_bw_gbs=768.0,
    tp_fma=1.0, tp_imad=2.0, tp_alu=2.0, tp_dpx=2.0, tp_fp64=64.0, tp_udp=1.0,
    tp_shfl_sm=2.0, tp_vote_sm=1.0, tp_redux_i_sm=2.0, tp_redux_f_sm=2.0,
    tp_mio_misc=1.0, tp_sfu=8.0, tp_gmem_sm=0.5, tp_atom_sm=3.5,
    lat_shfl=22, lat_vote=10, lat_redux_i=24, lat_redux_f=24,
    lat_sfu=20, lat_lds=26, lat_ldg=240, lat_atom=40, lat_bar=24, lat_fp64=32.0,
    fp64_shares_alu=0, imad_shares_alu=1, max_warps_per_sm=48, max_smem_per_sm=100 * 1024,
)

H100 = ArchSpec(
    name="H100 (sm_90a)", arch="sm_90a", sms=132, clock_ghz=1.98, hbm_bw_gbs=3350.0,
    tp_fma=1.0, tp_imad=2.0, tp_alu=2.0, tp_dpx=2.0, tp_fp64=2.0, tp_udp=1.0,
    tp_shfl_sm=1.0, tp_vote_sm=0.5, tp_redux_i_sm=1.0, tp_redux_f_sm=1.0,
    tp_mio_misc=0.5, tp_sfu=8.0, tp_gmem_sm=0.5, tp_atom_sm=3.5,
    lat_shfl=22, lat_vote=10, lat_redux_i=24, lat_redux_f=24,
    lat_sfu=20, lat_lds=26, lat_ldg=240, lat_atom=40, lat_bar=24, lat_fp64=8.0,
)

B200 = ArchSpec(
    name="B200 (sm_100a)", arch="sm_100a", sms=148, clock_ghz=1.96, hbm_bw_gbs=7700.0,
    tp_fma=1.0, tp_imad=2.0, tp_alu=2.0, tp_dpx=2.0, tp_fp64=4.0, tp_udp=1.0,
    tp_shfl_sm=1.0, tp_vote_sm=0.5, tp_redux_i_sm=1.0, tp_redux_f_sm=6.0,
    tp_mio_misc=0.5, tp_sfu=8.0, tp_gmem_sm=0.5, tp_atom_sm=3.0,
    lat_shfl=20, lat_vote=10, lat_redux_i=22, lat_redux_f=42,
    lat_sfu=18, lat_lds=24, lat_ldg=220, lat_atom=36, lat_bar=20, lat_fp64=12.0,
)

B300 = ArchSpec(
    name="B300 (sm_103a)", arch="sm_100a", sms=160, clock_ghz=2.00, hbm_bw_gbs=8000.0,
    tp_fma=1.0, tp_imad=1.0, tp_alu=1.0, tp_dpx=2.0, tp_fp64=64.0, tp_udp=1.0,
    tp_shfl_sm=1.0, tp_vote_sm=0.5, tp_redux_i_sm=1.0, tp_redux_f_sm=6.0,
    tp_mio_misc=0.5, tp_sfu=8.0, tp_gmem_sm=0.5, tp_atom_sm=3.0,
    lat_shfl=20, lat_vote=10, lat_redux_i=22, lat_redux_f=42,
    lat_sfu=18, lat_lds=24, lat_ldg=220, lat_atom=36, lat_bar=20, lat_fp64=32.0,
    launch_us_std=0.6,
)

SM120 = ArchSpec(
    name="RTX PRO 6000 (sm_120)", arch="sm_120", sms=188, clock_ghz=2.55, hbm_bw_gbs=1792.0,
    tp_fma=1.0, tp_imad=1.0, tp_alu=1.0, tp_dpx=2.0, tp_fp64=64.0, tp_udp=1.0,
    tp_shfl_sm=2.0, tp_vote_sm=1.0, tp_redux_i_sm=2.0, tp_redux_f_sm=6.0,
    tp_mio_misc=0.5, tp_sfu=8.0, tp_gmem_sm=0.5, tp_atom_sm=3.5,
    lat_shfl=22, lat_vote=10, lat_redux_i=24, lat_redux_f=36,
    lat_sfu=20, lat_lds=26, lat_ldg=240, lat_atom=40, lat_bar=24, lat_fp64=32.0,
    max_warps_per_sm=48, max_smem_per_sm=100 * 1024,
)

ARCHS: dict[str, ArchSpec] = {
    "a6000": A6000, "sm_86": A6000,
    "h100": H100,   "sm_90a": H100, "sm_90": H100,
    "b200": B200,   "sm_100a": B200, "sm_100": B200,
    "b300": B300,   "sm_103a": B300,
    "sm120": SM120, "sm_120": SM120, "rtxpro6000": SM120,
}

_C_ARCH_CACHE: dict[str, CArchParams] = {}


def get_c_arch(spec: ArchSpec) -> CArchParams:
    c = _C_ARCH_CACHE.get(spec.name)
    if c is None:
        c = spec.to_c()
        _C_ARCH_CACHE[spec.name] = c
    return c


def compute_occupancy(spec: ArchSpec, threads_per_block: int, regs_per_thread: int, smem_bytes: int) -> tuple[int, int]:
    warps_per_block = (threads_per_block + 31) // 32
    b_warps = spec.max_warps_per_sm // warps_per_block
    if regs_per_thread == 0:
        b_regs = spec.max_blocks_per_sm
    else:
        regs_per_warp = ((regs_per_thread * 32 + 255) // 256) * 256
        warps_per_subcore = (spec.regs_per_sm // spec.subcores_per_sm) // regs_per_warp
        b_regs = (warps_per_subcore * spec.subcores_per_sm) // warps_per_block
    if smem_bytes == 0:
        b_smem = spec.max_blocks_per_sm
    else:
        alloc_smem = ((smem_bytes + 1023) // 1024) * 1024
        b_smem = spec.max_smem_per_sm // alloc_smem
    blocks = max(1, min(spec.max_blocks_per_sm, b_warps, b_regs, b_smem))
    return blocks, blocks * warps_per_block


# ============================================================================
# 3. SASS Representation, Compilation & Binary Trace Cache
# ============================================================================
@dataclass
class Inst:
    pc: int
    op: str
    pred: str
    text: str
    stall: int = 1
    wr_bar: int = 7
    rd_bar: int = 7
    wait_mask: int = 0
    target_idx: int | None = None
    pipe: str = "ALU"
    mem_tx: float = 1.0


@dataclass
class KernelBin:
    name: str
    regs: int = 0
    smem: int = 0
    spill_stores: int = 0
    spill_loads: int = 0
    insts: list[Inst] = field(default_factory=list)
    exit_idx: int = 0
    loops: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class PackedKernel:
    """Pre-analyzed binary representation for instant C simulation."""
    name: str
    regs: int
    smem: int
    spill_stores: int
    spill_loads: int
    has_runtime_loop: bool
    loop_desc: str
    trace_bytes: bytes
    trace_len: int
    tr1_bytes: bytes = b""
    tr1_len: int = 0
    tr3_bytes: bytes = b""
    tr3_len: int = 0
    exact_trips: int = 0


def classify_inst_code(op: str) -> tuple[int, float]:
    tx = 1.0
    if ".128" in op:
        tx = 4.0
    elif ".64" in op:
        tx = 2.0
    elif ".U16" in op or ".S16" in op or ".U8" in op or ".S8" in op:
        tx = 0.5

    if op.startswith(("DADD", "DMUL", "DFMA", "DMNMX", "DSETP")):
        return PIPE_FP64, 1.0
    if op.startswith(("VIMNMX3", "VIMNMX")):
        return PIPE_DPX, 1.0
    if op.startswith(("FADD", "FMUL", "FFMA", "HADD2", "HMUL2", "HFMA2", "HFMA")):
        return PIPE_FMA, 1.0
    if op.startswith("IMAD"):
        return (PIPE_FMA, 1.0) if ".MOV" in op else (PIPE_IMAD, 1.0)
    if op.startswith(("UMOV", "UIADD", "UIMAD", "UISETP", "USHF", "ULEA", "ULOP", "ULDC", "LDCU", "UPOPC", "UFLO", "UBREV", "USEL", "UPLOP", "BRA.U", "S2UR")):
        return PIPE_UDP, 1.0
    if op.startswith("SHFL"):
        return PIPE_SHFL, 1.0
    if op.startswith(("VOTE", "MATCH", "WARPSYNC")):
        return PIPE_VOTE, 1.0
    if op.startswith(("REDUX", "CREDUX")):
        if ".F32" in op or ".F16" in op or ".BF16" in op:
            return PIPE_REDUX_F, 1.0
        return PIPE_REDUX_I, 1.0
    if op.startswith("MUFU"):
        return PIPE_SFU, 1.0
    if op.startswith(("LDS", "STS")):
        return PIPE_SMEM, tx
    if op.startswith(("LDG", "STG", "LDL", "STL")):
        return PIPE_GMEM, tx
    if op.startswith("ATOM"):
        return PIPE_ATOM, 1.0
    if op.startswith("BAR"):
        return PIPE_BAR, 1.0
    if op.startswith(("F2FP", "F2F")):
        return PIPE_MIO_MISC, 2.0
    if op.startswith(("S2R", "CS2R", "LDC")):
        return PIPE_MIO_MISC, 1.0
    if op.startswith(("PLOP3", "P2R", "R2P", "BRA", "BSSY", "BSYNC", "EXIT", "NOP", "RET", "CALL")):
        return PIPE_CTRL, 1.0
    return PIPE_ALU, 1.0


def fix_cfg(kb: KernelBin):
    insts = kb.insts
    kb.exit_idx = next((i for i, ins in enumerate(insts) if ins.op == "EXIT" and not ins.pred), len(insts))
    hdr_max_end: dict[int, int] = {}
    for idx in range(kb.exit_idx):
        tgt = insts[idx].target_idx
        if tgt is not None and tgt < idx:
            hdr_max_end[tgt] = max(hdr_max_end.get(tgt, idx), idx)
    kb.loops = sorted(hdr_max_end.items(), key=lambda x: (x[0], -x[1]))


def parse_nvdisasm_text(disasm_stdout: str, bins: dict[str, KernelBin]) -> dict[str, KernelBin]:
    """Parse `nvdisasm -hex -c` output into KernelBin instruction lists & control words."""
    cur_fn = None
    labels: dict[str, dict[str, int]] = {}
    raw_targets: dict[str, list[tuple[int, str]]] = {}
    pending: Inst | None = None

    for line in disasm_stdout.splitlines():
        m_sec = re.match(r"^\s*\.section\s+\.text\.([^,]+),", line)
        if m_sec:
            fn = m_sec.group(1)
            cur_fn = fn if fn in bins else None
            if cur_fn:
                labels[cur_fn] = {}
                raw_targets[cur_fn] = []
            pending = None
            continue
        if not cur_fn:
            continue

        m_lbl = re.match(r"^\s*(\.L_[\w]+):\s*$", line)
        if m_lbl:
            labels[cur_fn][m_lbl.group(1)] = len(bins[cur_fn].insts)
            continue

        m_inst = re.match(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.+?)\s*;\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/", line)
        if m_inst:
            pc = int(m_inst.group(1), 16)
            body = m_inst.group(2).strip()
            m_pred = re.match(r"^(@!?U?P\w+)\s+(.+)$", body)
            pred = m_pred.group(1) if m_pred else ""
            body_nopred = m_pred.group(2) if m_pred else body
            op = body_nopred.split()[0] if body_nopred else "NOP"
            ins = Inst(pc=pc, op=op, pred=pred, text=body)
            m_tgt = re.search(r"`\((\.L_[\w]+)\)", body)
            if m_tgt:
                raw_targets[cur_fn].append((len(bins[cur_fn].insts), m_tgt.group(1)))
            bins[cur_fn].insts.append(ins)
            pending = ins
            continue

        m_hi = re.match(r"^\s*/\*\s*0x([0-9a-fA-F]{16})\s*\*/\s*$", line)
        if m_hi and pending is not None:
            hi64 = int(m_hi.group(1), 16)
            pending.stall = max(1, (hi64 >> 41) & 0xF)
            pending.wr_bar = (hi64 >> 46) & 0x7
            pending.rd_bar = (hi64 >> 49) & 0x7
            pending.wait_mask = (hi64 >> 52) & 0x3F
            pending = None

    for fn, kb in bins.items():
        lbl_map = labels.get(fn, {})
        for idx, tgt_lbl in raw_targets.get(fn, []):
            if tgt_lbl in lbl_map:
                kb.insts[idx].target_idx = lbl_map[tgt_lbl]
        fix_cfg(kb)
    return bins


def compile_cubin_raw(cu_path: Path, arch: str, extra_flags: list[str] | None = None, cache_key: str = "k") -> dict[str, KernelBin]:
    extra_flags = extra_flags or []
    CUBIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((cu_path.read_text() + arch + " ".join(extra_flags) + cache_key).encode()).hexdigest()[:16]
    pkl = CUBIN_CACHE_DIR / f"{cache_key}_{arch}_{h}.pkl"
    if pkl.exists():
        bins = pickle.loads(pkl.read_bytes())
        for kb in bins.values():
            fix_cfg(kb)
        return bins

    nvcc, nvdisasm, extra_inc, env_path = find_cuda_toolchain()
    cubin = CUBIN_CACHE_DIR / f"{cache_key}_{arch}_{h}.cubin"
    cmd = [
        nvcc,
        "-std=c++20", "-O3", "--expt-relaxed-constexpr",
        "-cubin", f"-arch={arch}",
        *extra_inc,
        *extra_flags,
        "-Xptxas=-v",
        str(cu_path), "-o", str(cubin),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PATH": env_path})
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed ({cache_key}, {arch}):\n{r.stderr[:2500]}")

    bins: dict[str, KernelBin] = {}
    cur_name = None
    for line in r.stderr.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur_name = m.group(1)
            bins[cur_name] = KernelBin(name=cur_name)
        elif cur_name:
            m2 = re.search(r"Used (\d+) registers(?:.*?(\d+) bytes smem)?", line)
            if m2:
                bins[cur_name].regs = int(m2.group(1))
                bins[cur_name].smem = int(m2.group(2)) if m2.group(2) else 0
            m3 = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
            if m3:
                bins[cur_name].spill_stores = int(m3.group(1))
                bins[cur_name].spill_loads = int(m3.group(2))

    d = subprocess.run([nvdisasm, "-hex", "-c", str(cubin)],
                       capture_output=True, text=True, env={**os.environ, "PATH": env_path})
    if d.returncode != 0:
        raise RuntimeError(f"nvdisasm failed ({cache_key}, {arch}):\n{d.stderr[:2000]}")

    parse_nvdisasm_text(d.stdout, bins)
    pkl.write_bytes(pickle.dumps(bins))
    return bins


# ============================================================================
# 4. Concrete Scalar + 32-Lane Vector SASS Analyzer
# ============================================================================
def parse_imm32(tok: str) -> int | None:
    tok = tok.strip().rstrip(";").strip()
    if tok in ("RZ", "URZ"):
        return 0
    neg = False
    if tok.startswith("-"):
        neg = True
        tok = tok[1:].strip()
    try:
        v = int(tok, 16) if tok.startswith("0x") else int(tok)
        return (-v if neg else v) & 0xFFFFFFFF
    except ValueError:
        return None


def to_s32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v >= 0x80000000 else v


def eval_lop3_32(a: int, b: int, c: int, imm8: int) -> int:
    res = 0
    if imm8 & 0x01: res |= (~a & ~b & ~c)
    if imm8 & 0x02: res |= (~a & ~b &  c)
    if imm8 & 0x04: res |= (~a &  b & ~c)
    if imm8 & 0x08: res |= (~a &  b &  c)
    if imm8 & 0x10: res |= ( a & ~b & ~c)
    if imm8 & 0x20: res |= ( a & ~b &  c)
    if imm8 & 0x40: res |= ( a &  b & ~c)
    if imm8 & 0x80: res |= ( a &  b &  c)
    return res & 0xFFFFFFFF


def eval_pred_tok(tok: str, preds: dict[str, bool | None]) -> bool | None:
    t = tok.strip()
    if t in ("PT", "UPT"): return True
    if t in ("!PT", "!UPT"): return False
    neg = t.startswith("!")
    raw = preds.get(t[1:] if neg else t, None)
    if raw is None: return None
    return (not raw) if neg else raw


def eval_operand(tok: str, regs: dict[str, int | None]) -> int | None:
    tok = tok.strip().rstrip(";").strip().replace(".reuse", "")
    if tok in ("RZ", "URZ"):
        return 0
    neg = False
    if tok.startswith("-"):
        neg = True
        tok = tok[1:].strip()
    if tok in ("RZ", "URZ"):
        return 0
    if _RE_REG.match(tok):
        v = regs.get(tok, None)
        if v is None:
            return None
        return (-v if neg else v) & 0xFFFFFFFF
    return parse_imm32(("-" if neg else "") + tok)


def get_written_reg(ins: Inst) -> str | None:
    body = _RE_PRED_PFX.sub("", ins.text).strip() if ins.pred else ins.text
    parts = body.split(None, 1)
    if len(parts) < 2:
        return None
    d = parts[1].split(",", 1)[0].strip().replace(".reuse", "")
    return d if _RE_REG_OR_PRED.match(d) else None


def step_scalar_inst(ins: Inst, regs: dict[str, int | None], preds: dict[str, bool | None]):
    if ins.pred:
        neg = ins.pred.startswith("@!")
        pn = ins.pred[2:] if neg else ins.pred[1:]
        pv = preds.get(pn, None)
        if pv is None:
            r = get_written_reg(ins)
            if r:
                if r.startswith(("P", "UP")): preds[r] = None
                else: regs[r] = None
            return
        if (not pv) if not neg else pv:
            return

    op = ins.op
    body = _RE_PRED_PFX.sub("", ins.text).strip() if ins.pred else ins.text
    parts = body.split(None, 1)
    if len(parts) < 2:
        return
    ops = [a.strip() for a in parts[1].split(",")]

    if op in ("MOV", "UMOV") and len(ops) >= 2:
        regs[ops[0]] = eval_operand(ops[1], regs)
        return

    if op.startswith(("IMAD", "UIMAD")) and len(ops) >= 4:
        dst = ops[0]
        if ".WIDE" in op:
            regs[dst] = None
            return
        a, b, c = eval_operand(ops[1], regs), eval_operand(ops[2], regs), eval_operand(ops[3], regs)
        if ".MOV" in op:
            regs[dst] = c
        elif ".IADD" in op:
            regs[dst] = (a + c) & 0xFFFFFFFF if (a is not None and c is not None) else None
        elif a is not None and b is not None and c is not None:
            regs[dst] = (a * b + c) & 0xFFFFFFFF
        else:
            regs[dst] = None
        return

    if op.startswith(("IADD3", "UIADD3", "VIADD")) and not op.startswith("VIADDMNMX"):
        dst = ops[0]
        arg_ops = [x for x in ops[1:] if not _RE_ANY_PRED.match(x)]
        if len(arg_ops) >= 2:
            vals = [eval_operand(x, regs) for x in arg_ops[:3]]
            regs[dst] = (sum(vals) & 0xFFFFFFFF) if all(v is not None for v in vals) else None
        return

    if op.startswith(("SHF", "USHF")) and len(ops) >= 4:
        dst = ops[0]
        lo, sh, hi = eval_operand(ops[1], regs), eval_operand(ops[2], regs), eval_operand(ops[3], regs)
        if ".L" in op and lo is not None and sh is not None:
            regs[dst] = (lo << (sh & 31)) & 0xFFFFFFFF
        elif ".R" in op and sh is not None:
            src = hi if ".HI" in op else lo
            regs[dst] = ((src >> (sh & 31)) & 0xFFFFFFFF) if src is not None else None
        else:
            regs[dst] = None
        return

    if op.startswith(("LEA", "ULEA")) and len(ops) >= 4:
        dst = ops[0]
        arg_ops = [x for x in ops[1:] if not _RE_ANY_PRED.match(x)]
        if len(arg_ops) >= 3:
            a, b, sh = eval_operand(arg_ops[0], regs), eval_operand(arg_ops[1], regs), eval_operand(arg_ops[2], regs)
            if a is not None and b is not None and sh is not None:
                regs[dst] = (((a << (sh & 31)) if ".HI" not in op else (a >> (32 - (sh & 31)))) + b) & 0xFFFFFFFF
                return
        regs[dst] = None
        return

    if op.startswith(("LOP3", "ULOP3")) and len(ops) >= 5:
        idx0 = 1 if _RE_ANY_PRED.match(ops[0]) else 0
        pdst = ops[0] if idx0 == 1 else None
        if len(ops) >= idx0 + 5:
            dst = ops[idx0]
            va, vb, vc = eval_operand(ops[idx0+1], regs), eval_operand(ops[idx0+2], regs), eval_operand(ops[idx0+3], regs)
            imm8 = parse_imm32(ops[idx0+4])
            if va is not None and vb is not None and vc is not None and imm8 is not None:
                res = eval_lop3_32(va, vb, vc, imm8)
                if _RE_REG.match(dst): regs[dst] = res
                if pdst and _RE_PRED.match(pdst): preds[pdst] = (res != 0)
            else:
                if _RE_REG.match(dst): regs[dst] = None
                if pdst and _RE_PRED.match(pdst): preds[pdst] = None
        return

    if op.startswith(("PLOP3", "UPLOP3")) and len(ops) >= 6:
        pdst = ops[0]
        pa, pb, pc_ = eval_pred_tok(ops[2], preds), eval_pred_tok(ops[3], preds), eval_pred_tok(ops[4], preds)
        imm8 = parse_imm32(ops[5])
        if pa is not None and pb is not None and pc_ is not None and imm8 is not None:
            bit = ((1 if pa else 0) << 2) | ((1 if pb else 0) << 1) | (1 if pc_ else 0)
            preds[pdst] = bool((imm8 >> bit) & 1)
        else:
            preds[pdst] = None
        return

    if op.startswith(("SEL", "USEL")) and len(ops) >= 4:
        dst = ops[0]
        va, vb = eval_operand(ops[1], regs), eval_operand(ops[2], regs)
        pv = eval_pred_tok(ops[3], preds)
        regs[dst] = (va if pv else vb) if pv is not None else None
        return

    if op.startswith(("ISETP", "UISETP")) and len(ops) >= 5:
        pdst = ops[0]
        va, vb = eval_operand(ops[2], regs), eval_operand(ops[3], regs)
        pin_v = eval_pred_tok(ops[4], preds)
        if va is None or vb is None or pin_v is None:
            preds[pdst] = None
            return
        unsigned = ".U32" in op
        a_cmp = va if unsigned else to_s32(va)
        b_cmp = vb if unsigned else to_s32(vb)
        m_c = _RE_ISETP_CMP.search(op)
        if not m_c:
            preds[pdst] = None
            return
        c = m_c.group(1)
        res = (a_cmp == b_cmp) if c == "EQ" else (a_cmp != b_cmp) if c == "NE" else \
              (a_cmp < b_cmp) if c == "LT" else (a_cmp <= b_cmp) if c == "LE" else \
              (a_cmp > b_cmp) if c == "GT" else (a_cmp >= b_cmp)
        if ".OR" in op: preds[pdst] = res or pin_v
        elif ".XOR" in op: preds[pdst] = res ^ pin_v
        else: preds[pdst] = res and pin_v
        return

    d = ops[0].replace(".reuse", "")
    if _RE_REG.match(d): regs[d] = None
    elif _RE_PRED.match(d): preds[d] = None


def solve_loop_trips_concrete(kb: KernelBin, start: int, end: int, all_loops: list[tuple[int, int]]) -> tuple[int, str]:
    insts = kb.insts
    br = insts[end]
    pred_raw = br.pred
    invert_exit = False
    if not pred_raw:
        m_bu = _RE_BRAU.search(br.text)
        if m_bu:
            pred_raw = "@" + m_bu.group(1)
        elif end - 1 >= start and insts[end - 1].pred and insts[end - 1].op.startswith(("BRA", "CALL", "EXIT", "RET")):
            pred_raw = insts[end - 1].pred
            invert_exit = True

    if pred_raw:
        negated = pred_raw.startswith("@!")
        pred_name = pred_raw[2:] if negated else pred_raw[1:]
        regs: dict[str, int | None] = {}
        preds: dict[str, bool | None] = {}

        earlier_loop_indices = set()
        for ls, le in all_loops:
            if le < start:
                earlier_loop_indices.update(range(ls, le + 1))

        for i in range(0, start):
            if i in earlier_loop_indices:
                r = get_written_reg(insts[i])
                if r:
                    if r.startswith(("P", "UP")): preds[r] = None
                    else: regs[r] = None
                continue
            step_scalar_inst(insts[i], regs, preds)

        inner_skip = set()
        for is_, ie_ in all_loops:
            if is_ > start and ie_ < end:
                inner_skip.update(range(is_, ie_ + 1))

        for trip in range(1, 513):
            for i in range(start, end):
                if i in inner_skip:
                    continue
                step_scalar_inst(insts[i], regs, preds)
            pv = preds.get(pred_name, None)
            if pv is None:
                break
            taken = (not pv) if negated else pv
            cont = (not taken) if invert_exit else taken
            if not cont:
                return trip, f"exact({trip})"

    body_ops = [insts[i].op for i in range(start, end + 1)]
    has_flo = any(ins.op.startswith(("FLO", "UFLO")) for ins in insts[:end + 1])
    has_ballot = any(op.startswith(("VOTE", "POPC")) for op in body_ops)
    if has_flo and has_ballot:
        return 11, "bitscan(11)"
    if any(op.startswith("LDS") for op in body_ops) and any(op.startswith("SEL") for op in body_ops):
        return 6, "bsearch(6)"
    if not any(op.startswith(("LDS", "STS", "SHFL", "VOTE", "LDG", "REDUX", "ATOM")) for op in body_ops):
        return 1, "rare(1)"
    return 4, "runtime_or_generic"


def compute_hw_bank_cycles(addrs: list[int], mem_tx: float) -> float:
    if mem_tx <= 1.0:
        groups, words_per_lane = (range(0, 32),), 1
    elif mem_tx <= 2.0:
        groups, words_per_lane = (range(0, 16), range(16, 32)), 2
    else:
        groups, words_per_lane = (range(0, 8), range(8, 16), range(16, 24), range(24, 32)), 4

    total_cyc = 0
    for grp in groups:
        bank_words: dict[int, set[int]] = {}
        for l in grp:
            base_w = addrs[l] >> 2
            for w in range(words_per_lane):
                wa = base_w + w
                b = wa & 31
                s = bank_words.get(b)
                if s is None: bank_words[b] = {wa}
                else: s.add(wa)
        total_cyc += max((len(s) for s in bank_words.values()), default=1)
    return float(total_cyc)


def analyze_smem_bank_conflicts(kb: KernelBin) -> dict[int, float]:
    insts = kb.insts[:kb.exit_idx]
    vregs: dict[str, list[int] | None] = {}
    bank_cyc: dict[int, float] = {}

    def eval_vec(tok: str) -> list[int] | None:
        tok = tok.strip().rstrip(";").strip().replace(".reuse", "")
        if tok in ("RZ", "URZ"):
            return [0] * 32
        neg = False
        if tok.startswith("-"):
            neg = True
            tok = tok[1:].strip()
        if _RE_REG.match(tok):
            v = vregs.get(tok, None)
            if v is None:
                return [0] * 32 if tok.startswith("UR") else None
            return [(-x) & 0xFFFFFFFF for x in v] if neg else v
        imm = parse_imm32(("-" if neg else "") + tok)
        return [imm] * 32 if imm is not None else None

    for idx, ins in enumerate(insts):
        op = ins.op
        pcode, mem_tx = classify_inst_code(op)
        body = _RE_PRED_PFX.sub("", ins.text).strip() if ins.pred else ins.text
        parts = body.split(None, 1)
        if len(parts) < 2:
            continue
        ops = [a.strip() for a in parts[1].split(",")]

        if op == "S2R" and len(ops) >= 2:
            vregs[ops[0]] = list(range(32)) if ("SR_TID.X" in ops[1] or "SR_LANEID" in ops[1]) else [0] * 32
            continue
        if op in ("LDC", "ULDC", "LDCU", "S2UR") and len(ops) >= 1:
            if _RE_REG.match(ops[0]): vregs[ops[0]] = [0] * 32
            continue

        if pcode == PIPE_SMEM:
            m_mem = _RE_MEM.search(ins.text)
            bc = None
            if m_mem:
                base_v = eval_vec(m_mem.group(1))
                off = int(m_mem.group(2), 0) if m_mem.group(2) else 0
                if base_v is not None:
                    addrs = [(a + off) & 0xFFFFFFFF for a in base_v]
                    bc = compute_hw_bank_cycles(addrs, mem_tx)
            if bc is None:
                w = 0.75 if mem_tx < 1.0 else mem_tx
                bc = 3.2 * w
            bank_cyc[idx] = bc
            if op.startswith("LDS") and _RE_REG.match(ops[0]):
                vregs[ops[0]] = None
            continue

        if ins.pred:
            continue

        if op in ("MOV", "UMOV") and len(ops) >= 2:
            vregs[ops[0]] = eval_vec(ops[1])
        elif op.startswith(("IMAD", "UIMAD")) and len(ops) >= 4:
            dst = ops[0]
            if ".WIDE" in op: vregs[dst] = None
            elif ".MOV" in op: vregs[dst] = eval_vec(ops[3])
            elif ".IADD" in op:
                a, c = eval_vec(ops[1]), eval_vec(ops[3])
                vregs[dst] = [(a[l] + c[l]) & 0xFFFFFFFF for l in range(32)] if (a and c) else None
            else:
                a, b, c = eval_vec(ops[1]), eval_vec(ops[2]), eval_vec(ops[3])
                vregs[dst] = [(a[l] * b[l] + c[l]) & 0xFFFFFFFF for l in range(32)] if (a and b and c) else None
        elif op.startswith(("IADD3", "UIADD3", "VIADD")) and not op.startswith("VIADDMNMX"):
            dst = ops[0]
            arg_ops = [x for x in ops[1:] if not _RE_ANY_PRED.match(x)]
            if len(arg_ops) >= 2:
                vs = [eval_vec(x) for x in arg_ops[:3]]
                vregs[dst] = [sum(v[l] for v in vs) & 0xFFFFFFFF for l in range(32)] if all(v is not None for v in vs) else None
        elif op.startswith(("SHF", "USHF")) and len(ops) >= 4:
            dst = ops[0]
            lo, sh, hi = eval_vec(ops[1]), eval_vec(ops[2]), eval_vec(ops[3])
            if ".L" in op and lo and sh:
                vregs[dst] = [(lo[l] << (sh[l] & 31)) & 0xFFFFFFFF for l in range(32)]
            elif ".R" in op and sh:
                src = hi if ".HI" in op else lo
                vregs[dst] = [(src[l] >> (sh[l] & 31)) & 0xFFFFFFFF for l in range(32)] if src else None
            else:
                vregs[dst] = None
        elif op.startswith(("LEA", "ULEA")) and len(ops) >= 4:
            dst = ops[0]
            arg_ops = [x for x in ops[1:] if not _RE_ANY_PRED.match(x)]
            if len(arg_ops) >= 3:
                a, b, sh = eval_vec(arg_ops[0]), eval_vec(arg_ops[1]), eval_vec(arg_ops[2])
                if a and b and sh:
                    if ".HI" not in op:
                        vregs[dst] = [((a[l] << (sh[l] & 31)) + b[l]) & 0xFFFFFFFF for l in range(32)]
                    else:
                        vregs[dst] = [((a[l] >> (32 - (sh[l] & 31))) + b[l]) & 0xFFFFFFFF for l in range(32)]
                else:
                    vregs[dst] = None
        elif op.startswith(("LOP3", "ULOP3")) and len(ops) >= 5:
            idx0 = 1 if _RE_ANY_PRED.match(ops[0]) else 0
            if len(ops) >= idx0 + 5:
                dst = ops[idx0]
                va, vb, vc = eval_vec(ops[idx0+1]), eval_vec(ops[idx0+2]), eval_vec(ops[idx0+3])
                imm8 = parse_imm32(ops[idx0+4])
                if _RE_REG.match(dst):
                    vregs[dst] = [eval_lop3_32(va[l], vb[l], vc[l], imm8) for l in range(32)] if (va and vb and vc and imm8 is not None) else None
        else:
            d = ops[0].replace(".reuse", "")
            if _RE_REG.match(d): vregs[d] = None

    return bank_cyc


def find_dead_unrolled_tiers(kb: KernelBin) -> dict[int, int]:
    insts = kb.insts
    exit_idx = kb.exit_idx
    skips: dict[int, int] = {}
    for i in range(exit_idx):
        ins = insts[i]
        if not ins.op.startswith("BRA") or "BRA.U" in ins.op:
            continue
        tgt = ins.target_idx
        if tgt is None or tgt <= i + 15 or tgt > exit_idx:
            continue
        if not ins.pred:
            skips[i] = tgt
            continue
        if tgt - i >= 200 and any(insts[k].op.startswith("SHFL") for k in range(i + 1, min(i + 40, tgt))):
            if any(insts[k].op.startswith("VOTE") for k in range(max(0, i - 15), i)):
                skips[i] = tgt
    return skips


def pack_kernel_bin(kb: KernelBin) -> PackedKernel:
    """Analyze a KernelBin once and pack its dynamic trace(s) into compact C SimInst buffers."""
    insts = kb.insts
    exit_idx = kb.exit_idx
    bank_cyc_map = analyze_smem_bank_conflicts(kb)
    fwd_skips = find_dead_unrolled_tiers(kb)

    packed_static: list[bytes] = []
    for i in range(exit_idx):
        ins = insts[i]
        pcode, mem_tx = classify_inst_code(ins.op)
        flags = 0
        if pcode == PIPE_BAR and ins.pred:
            flags |= 1
        if pcode == PIPE_SMEM and ins.op.startswith("STS"):
            flags |= 4
        aux = bank_cyc_map.get(i, 1.0) if pcode == PIPE_SMEM else mem_tx
        packed_static.append(_SIM_INST_STRUCT.pack(
            pcode, min(255, ins.stall), ins.wr_bar, ins.rd_bar, ins.wait_mask, flags, 0, aux
        ))

    loop_trips: dict[tuple[int, int], tuple[int, str]] = {}
    descs: list[str] = []
    for s, e in kb.loops:
        trips, desc = solve_loop_trips_concrete(kb, s, e, kb.loops)
        loop_trips[(s, e)] = (trips, desc)
        descs.append(desc)

    has_rt = bool(kb.loops and not loop_trips[kb.loops[0]][1].startswith(("exact", "bitscan", "bsearch", "rare")))
    exact_large_trips = 0
    if kb.loops and not has_rt:
        top_t, top_d = loop_trips[kb.loops[0]]
        if top_d.startswith("exact") and top_t >= 16:
            exact_large_trips = top_t

    def build_bytes(override_top: int | None) -> tuple[bytes, int]:
        lt = dict(loop_trips)
        if override_top is not None and kb.loops:
            lt[kb.loops[0]] = (override_top, f"runtime({override_top})")

        chunks: list[bytes] = []

        def expand(lo: int, hi: int, cur_loop: tuple[int, int] | None = None, outer_k: int | None = None, outer_T: int | None = None):
            i = lo
            local_loops = []
            for s, e in kb.loops:
                if (s, e) == cur_loop: continue
                if s >= lo and e < hi:
                    if not any(ls <= s and e <= le for ls, le in local_loops):
                        local_loops.append((s, e))
            local_loops.sort()
            lp_idx = 0
            while i < hi:
                while lp_idx < len(local_loops) and local_loops[lp_idx][0] < i:
                    lp_idx += 1
                if i in fwd_skips and fwd_skips[i] <= hi:
                    chunks.append(packed_static[i])
                    i = fwd_skips[i]
                    continue
                if lp_idx < len(local_loops) and i == local_loops[lp_idx][0]:
                    s, e = local_loops[lp_idx]
                    lp_idx += 1
                    trips, desc = lt[(s, e)]
                    if desc.startswith("bsearch") and outer_k is not None and outer_T is not None:
                        if outer_T == 8: trips = 3 + outer_k
                        elif outer_T == 3: trips = 8 + outer_k
                        elif outer_T == 5: trips = 3 + outer_k
                    is_ex = desc.startswith("exact")
                    for k in range(trips):
                        expand(s, e + 1, (s, e), k if is_ex else outer_k, trips if is_ex else outer_T)
                    i = e + 1
                else:
                    chunks.append(packed_static[i])
                    i += 1

        expand(0, exit_idx)
        return b"".join(chunks), len(chunks)

    if has_rt or exact_large_trips > 0:
        b1, n1 = build_bytes(1)
        b3, n3 = build_bytes(3)
        return PackedKernel(
            kb.name, kb.regs, kb.smem, kb.spill_stores, kb.spill_loads,
            True, ",".join(descs), b1, n1, b1, n1, b3, n3, exact_large_trips,
        )
    else:
        b0, n0 = build_bytes(None)
        return PackedKernel(
            kb.name, kb.regs, kb.smem, kb.spill_stores, kb.spill_loads,
            False, ",".join(descs) if descs else "unrolled", b0, n0,
        )


def load_packed_suite(cu_path: Path, arch: str, extra_flags: list[str] | None = None, cache_key: str = "k") -> dict[str, PackedKernel]:
    extra_flags = extra_flags or []
    TRACE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256((cu_path.read_text() + arch + " ".join(extra_flags) + cache_key + "v5.6").encode()).hexdigest()[:16]
    tpkl = TRACE_CACHE_DIR / f"{cache_key}_{arch}_{h}.tpkl"
    if tpkl.exists():
        return pickle.loads(tpkl.read_bytes())
    raw = compile_cubin_raw(cu_path, arch, extra_flags, cache_key)
    packed = {k: pack_kernel_bin(kb) for k, kb in raw.items()}
    tpkl.write_bytes(pickle.dumps(packed))
    return packed


# ============================================================================
# 5. Ultra-Fast C-Backed Kernel Prediction & Parallel OpenMP Batching
# ============================================================================
def _compute_wave_cfg(pk: PackedKernel, spec: ArchSpec, grid_blocks: int, threads_per_block: int):
    blocks_per_sm, warps_per_sm = compute_occupancy(spec, threads_per_block, pk.regs, pk.smem)
    warps_per_block = (threads_per_block + 31) // 32
    if grid_blocks == 1 and warps_per_block == 1:
        w_sm, w_cta, waves = 1, 1, 1.0
    elif grid_blocks <= spec.sms:
        w_sm, w_cta, waves = warps_per_block, warps_per_block, 1.0
    else:
        w_sm, w_cta = warps_per_sm, warps_per_block
        full_blocks_per_wave = spec.sms * blocks_per_sm
        n_full_waves = grid_blocks // full_blocks_per_wave
        rem_blocks = grid_blocks % full_blocks_per_wave
        tail_frac = 0.0 if rem_blocks == 0 else max(1.0 / blocks_per_sm, rem_blocks / float(full_blocks_per_wave))
        waves = n_full_waves + tail_frac
    return blocks_per_sm, warps_per_sm, w_sm, w_cta, waves


class SimBatch:
    """Deduplicating OpenMP C batch executor for simulate_sm_cycles."""
    def __init__(self):
        self._jobs: dict[tuple[int, str, int, int], tuple[bytes, int, ArchSpec, int, int]] = {}
        self.results: dict[tuple[int, str, int, int], float] = {}

    def queue_kernel(self, pk: PackedKernel, spec: ArchSpec, grid_blocks: int, threads_per_block: int, runtime_iters: int | None = None):
        _, _, w_sm, w_cta, _ = _compute_wave_cfg(pk, spec, grid_blocks, threads_per_block)
        n_iters = pk.exact_trips if pk.exact_trips > 0 else runtime_iters
        if pk.has_runtime_loop and n_iters is not None and n_iters >= 2:
            self._add(pk.tr1_bytes, pk.tr1_len, spec, w_sm, w_cta)
            self._add(pk.tr3_bytes, pk.tr3_len, spec, w_sm, w_cta)
        else:
            self._add(pk.trace_bytes, pk.trace_len, spec, w_sm, w_cta)

    def _add(self, buf: bytes, length: int, spec: ArchSpec, w_sm: int, w_cta: int):
        key = (id(buf), spec.name, w_sm, w_cta)
        if key not in self._jobs and key not in self.results:
            self._jobs[key] = (buf, length, spec, w_sm, w_cta)

    def run(self):
        if not self._jobs:
            return
        core = get_c_core()
        keys = sorted(self._jobs.keys(), key=lambda k: self._jobs[k][1] * self._jobs[k][3], reverse=True)
        n = len(keys)
        c_jobs = (CSimJob * n)()
        keepalive = []
        for idx, k in enumerate(keys):
            buf, length, spec, w_sm, w_cta = self._jobs[k]
            c_arch = get_c_arch(spec)
            keepalive.append((buf, c_arch))
            c_jobs[idx] = CSimJob(buf, length, ctypes.pointer(c_arch), w_sm, w_cta)
        out = (ctypes.c_double * n)()
        core.simulate_sm_batch(c_jobs, n, out)
        for idx, k in enumerate(keys):
            self.results[k] = out[idx]
        self._jobs.clear()

    def get(self, buf: bytes, length: int, spec: ArchSpec, w_sm: int, w_cta: int) -> float:
        key = (id(buf), spec.name, w_sm, w_cta)
        v = self.results.get(key)
        if v is not None:
            return v
        core = get_c_core()
        c_arch = get_c_arch(spec)
        v = core.simulate_sm_cycles(buf, length, ctypes.byref(c_arch), w_sm, w_cta)
        self.results[key] = v
        return v


def predict_kernel_us(
    pk: PackedKernel,
    spec: ArchSpec,
    grid_blocks: int,
    threads_per_block: int,
    hbm_bytes: float = 0.0,
    runtime_iters: int | None = None,
    use_graph_launch: bool = False,
    gpu_only_timer: bool = False,
    batch: SimBatch | None = None,
) -> dict:
    blocks_per_sm, warps_per_sm, w_sm, w_cta, waves = _compute_wave_cfg(pk, spec, grid_blocks, threads_per_block)

    n_iters = pk.exact_trips if pk.exact_trips > 0 else runtime_iters
    if batch is not None:
        if pk.has_runtime_loop and n_iters is not None and n_iters >= 2:
            c1 = batch.get(pk.tr1_bytes, pk.tr1_len, spec, w_sm, w_cta)
            c3 = batch.get(pk.tr3_bytes, pk.tr3_len, spec, w_sm, w_cta)
            wave_cycles = c1 + (n_iters - 1) * (c3 - c1) * 0.5
        else:
            wave_cycles = batch.get(pk.trace_bytes, pk.trace_len, spec, w_sm, w_cta)
    else:
        core = get_c_core()
        c_arch_ptr = ctypes.byref(get_c_arch(spec))
        if pk.has_runtime_loop and n_iters is not None and n_iters >= 2:
            c1 = core.simulate_sm_cycles(pk.tr1_bytes, pk.tr1_len, c_arch_ptr, w_sm, w_cta)
            c3 = core.simulate_sm_cycles(pk.tr3_bytes, pk.tr3_len, c_arch_ptr, w_sm, w_cta)
            wave_cycles = c1 + (n_iters - 1) * (c3 - c1) * 0.5
        else:
            wave_cycles = core.simulate_sm_cycles(pk.trace_bytes, pk.trace_len, c_arch_ptr, w_sm, w_cta)

    if pk.spill_stores or pk.spill_loads:
        wave_cycles += (pk.spill_stores + pk.spill_loads) * 15.0 * (runtime_iters or 1)

    t_sm_us = (wave_cycles * waves) / (spec.clock_ghz * 1e3)
    warps_needed_for_hbm = (spec.hbm_bw_gbs / spec.sms) * 0.62
    occ_hbm_sat = min(1.0, warps_per_sm / max(1.0, warps_needed_for_hbm))
    eff_hbm_bw = spec.hbm_eff * occ_hbm_sat * spec.hbm_bw_gbs
    t_hbm_us = (hbm_bytes / (eff_hbm_bw * 1e9)) * 1e6 if hbm_bytes > 0 else 0.0

    t_exec_us = max(t_sm_us, t_hbm_us) + (0.08 * min(t_sm_us, t_hbm_us) if t_hbm_us > 0 else 0.0)
    launch_us = 0.0 if gpu_only_timer else (spec.launch_us_graph if use_graph_launch else (0.0 if t_exec_us > 50.0 else spec.launch_us_std))
    t_total_us = t_exec_us + launch_us

    return {
        "us": t_total_us,
        "cycles": wave_cycles,
        "t_sm_us": t_sm_us,
        "t_hbm_us": t_hbm_us,
        "regs": pk.regs,
        "smem": pk.smem,
        "occ_w": warps_per_sm,
        "occ_b": blocks_per_sm,
        "waves": waves,
        "loops": pk.loop_desc,
    }


def find_kernel(bins: dict[str, PackedKernel], substrings: list[str] | None = None) -> PackedKernel:
    if not substrings:
        if len(bins) == 1:
            return next(iter(bins.values()))
        raise KeyError(f"Multiple kernels found ({len(bins)}); pass --kernel to select one: {list(bins)[:8]}")
    for name, pk in bins.items():
        if all(s in name for s in substrings):
            return pk
    raise KeyError(f"Kernel matching {substrings} not found. Available: {list(bins)[:12]}")


def resolve_arch(name: str) -> ArchSpec:
    key = name.strip().lower()
    if key not in ARCHS:
        raise ValueError(f"Unknown arch '{name}'. Supported: {', '.join(sorted(ARCHS))}")
    return ARCHS[key]


def compare_kernels(
    base_cu: Path,
    opt_cu: Path,
    archs: list[str],
    kernel_filter: list[str] | None = None,
    opt_kernel_filter: list[str] | None = None,
    grid: int = 16384,
    block: int = 256,
    hbm_bytes: float = 0.0,
    runtime_iters: int | None = None,
    base_flags: list[str] | None = None,
    opt_flags: list[str] | None = None,
    use_graph_launch: bool = False,
) -> list[dict]:
    """Compile and compare base vs opt kernels across one or more target GPU architectures."""
    batch = SimBatch()
    pairs = []
    for a in archs:
        spec = resolve_arch(a)
        b_bins = load_packed_suite(base_cu, spec.arch, base_flags or [], f"base_{base_cu.stem}")
        o_bins = load_packed_suite(opt_cu, spec.arch, opt_flags or [], f"opt_{opt_cu.stem}")
        pb = find_kernel(b_bins, kernel_filter)
        po = find_kernel(o_bins, opt_kernel_filter or kernel_filter)
        batch.queue_kernel(pb, spec, grid, block, runtime_iters)
        batch.queue_kernel(po, spec, grid, block, runtime_iters)
        pairs.append((spec, pb, po))

    batch.run()
    results = []
    for spec, pb, po in pairs:
        eb = predict_kernel_us(pb, spec, grid, block, hbm_bytes, runtime_iters, use_graph_launch, batch=batch)
        eo = predict_kernel_us(po, spec, grid, block, hbm_bytes, runtime_iters, use_graph_launch, batch=batch)
        results.append({
            "arch": spec.name,
            "speedup": eb["us"] / eo["us"],
            "base": eb,
            "opt": eo,
            "base_kernel": pb.name,
            "opt_kernel": po.name,
        })
    return results


# ============================================================================
# 6. Built-in Self-Test & CLI Entrypoint
# ============================================================================
def run_selftest() -> int:
    """Verify compiled C engine, OpenMP batching, scalar loop solver, and 32-bank SMEM model."""
    t0 = time.perf_counter()
    core = get_c_core()

    # 1. Verify C engine + OpenMP batching on synthetic SHFL vs REDUX traces
    shfl_inst = _SIM_INST_STRUCT.pack(PIPE_SHFL, 2, 0, 7, 0x01, 0, 0, 1.0)
    alu_inst = _SIM_INST_STRUCT.pack(PIPE_ALU, 2, 7, 7, 0x00, 0, 0, 1.0)
    redux_inst = _SIM_INST_STRUCT.pack(PIPE_REDUX_I, 2, 0, 7, 0x01, 0, 0, 1.0)
    base_buf = (shfl_inst + alu_inst) * 5 * 32
    opt_buf = (redux_inst + alu_inst) * 32

    pk_b = PackedKernel("syn_shfl", 16, 0, 0, 0, False, "unrolled", base_buf, 320)
    pk_o = PackedKernel("syn_redux", 16, 0, 0, 0, False, "unrolled", opt_buf, 64)
    batch = SimBatch()
    for spec in (A6000, H100, B200, B300, SM120):
        batch.queue_kernel(pk_b, spec, spec.sms * 8, 256)
        batch.queue_kernel(pk_o, spec, spec.sms * 8, 256)
    batch.run()
    for spec in (A6000, H100, B200, B300, SM120):
        eb = predict_kernel_us(pk_b, spec, spec.sms * 8, 256, gpu_only_timer=True, batch=batch)
        eo = predict_kernel_us(pk_o, spec, spec.sms * 8, 256, gpu_only_timer=True, batch=batch)
        ratio = eb["cycles"] / eo["cycles"]
        assert 3.5 < ratio < 6.0, f"Unexpected SHFL/REDUX ratio on {spec.name}: {ratio:.2f}x"

    # 2. Verify concrete scalar loop trip solver (including predicated exit + back-edge)
    kb = KernelBin(name="syn_loop", insts=[
        Inst(0x00, "IMAD.MOV.U32", "", "IMAD.MOV.U32 R0, RZ, RZ, RZ"),
        Inst(0x10, "IADD3", "", "IADD3 R0, R0, 0x4, RZ"),
        Inst(0x20, "ISETP.NE.AND", "", "ISETP.NE.AND P1, PT, R0, 0x80, PT"),
        Inst(0x30, "CALL.REL.NOINC", "@!P1", "@!P1 CALL.REL.NOINC `(.L_exit)"),
        Inst(0x40, "BRA", "", "BRA `(.L_head)", target_idx=1),
        Inst(0x50, "EXIT", "", "EXIT"),
    ])
    fix_cfg(kb)
    trips, desc = solve_loop_trips_concrete(kb, kb.loops[0][0], kb.loops[0][1], kb.loops)
    assert trips == 32 and desc == "exact(32)", f"Expected exact(32), got {desc}"

    # 3. Verify 32-bank SMEM hardware bank-conflict analyzer (stride-1 = 1 cyc, stride-4 = 4 cyc, XOR-swizzle = 1 cyc)
    assert compute_hw_bank_cycles([i * 4 for i in range(32)], 1.0) == 1.0
    assert compute_hw_bank_cycles([i * 16 for i in range(32)], 1.0) == 4.0
    assert compute_hw_bank_cycles([((i ^ (i >> 2)) * 4) for i in range(32)], 1.0) == 1.0

    # 4. Verify Ampere GA102 shared IMAD+ALU pipe vs Hopper split pipe
    mix_buf = (_SIM_INST_STRUCT.pack(PIPE_IMAD, 1, 7, 7, 0, 0, 0, 1.0) +
               _SIM_INST_STRUCT.pack(PIPE_ALU, 1, 7, 7, 0, 0, 0, 1.0)) * 200
    c_a6 = core.simulate_sm_cycles(mix_buf, 400, ctypes.byref(get_c_arch(A6000)), 32, 8)
    c_h1 = core.simulate_sm_cycles(mix_buf, 400, ctypes.byref(get_c_arch(H100)), 32, 8)
    assert c_a6 > c_h1 * 1.4, f"GA102 shared INT32 pipe should serialize IMAD+ALU: A6000={c_a6} vs H100={c_h1}"

    dt_ms = (time.perf_counter() - t0) * 1e3
    print(f"sfsim selftest OK ({dt_ms:.1f} ms) — C-OMP engine, scalar loop solver, 32-bank SMEM, and 5-GPU specs verified.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sfsim", description="GPU-less CUDA SASS performance simulator")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Run built-in C engine and SASS analyzer self-tests (no GPU or nvcc needed)")

    p_prof = sub.add_parser("profile", help="Compile and simulate all kernels in a .cu file")
    p_prof.add_argument("cu", type=Path, help="Path to .cu source file")
    p_prof.add_argument("--arch", default="sm_100a", help="Comma-separated target archs (sm_86,sm_90a,sm_100a,sm_103a,sm_120)")
    p_prof.add_argument("--kernel", action="append", default=[], help="Kernel name substring filter (repeatable)")
    p_prof.add_argument("--grid", type=int, default=16384, help="Grid size in CTAs")
    p_prof.add_argument("--block", type=int, default=256, help="Threads per CTA")
    p_prof.add_argument("--hbm-bytes", type=float, default=0.0, help="Total HBM bytes read+written")
    p_prof.add_argument("--iters", type=int, default=None, help="Runtime loop trip count for unsolvable loops")
    p_prof.add_argument("-I", dest="includes", action="append", default=[], help="Extra nvcc include directories")
    p_prof.add_argument("-D", dest="defines", action="append", default=[], help="Extra nvcc preprocessor defines")

    p_cmp = sub.add_parser("compare", help="Compare baseline vs optimized .cu kernels across GPU architectures")
    p_cmp.add_argument("--base", type=Path, required=True, help="Baseline .cu file")
    p_cmp.add_argument("--opt", type=Path, required=True, help="Optimized .cu file (can be same as --base)")
    p_cmp.add_argument("--arch", default="sm_90a,sm_100a", help="Comma-separated target archs")
    p_cmp.add_argument("--kernel", action="append", default=[], help="Baseline kernel substring filter (repeatable)")
    p_cmp.add_argument("--opt-kernel", action="append", default=[], help="Optimized kernel substring filter (defaults to --kernel)")
    p_cmp.add_argument("--grid", type=int, default=16384, help="Grid size in CTAs")
    p_cmp.add_argument("--block", type=int, default=256, help="Threads per CTA")
    p_cmp.add_argument("--hbm-bytes", type=float, default=0.0, help="Total HBM bytes read+written")
    p_cmp.add_argument("--iters", type=int, default=None, help="Runtime loop trip count")
    p_cmp.add_argument("-I", dest="includes", action="append", default=[], help="Shared nvcc include dirs")
    p_cmp.add_argument("--base-I", dest="base_inc", action="append", default=[], help="Baseline-only include dirs")
    p_cmp.add_argument("--opt-I", dest="opt_inc", action="append", default=[], help="Optimized-only include dirs")
    p_cmp.add_argument("-D", dest="defines", action="append", default=[], help="Extra nvcc preprocessor defines")
    p_cmp.add_argument("--graph", action="store_true", help="Use CUDA Graph launch overhead")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "selftest":
        return run_selftest()

    archs = [a.strip() for a in args.arch.split(",") if a.strip()]
    shared_flags = [f"-I{d}" for d in args.includes] + [f"-D{d}" for d in args.defines]

    if args.cmd == "profile":
        for a in archs:
            spec = resolve_arch(a)
            bins = load_packed_suite(args.cu, spec.arch, shared_flags, f"prof_{args.cu.stem}")
            matched = [pk for name, pk in bins.items() if all(s in name for s in args.kernel)]
            batch = SimBatch()
            for pk in matched:
                batch.queue_kernel(pk, spec, args.grid, args.block, args.iters)
            batch.run()
            print(f"\n=== {spec.name} ({args.cu.name}) ===")
            for pk in matched:
                r = predict_kernel_us(pk, spec, args.grid, args.block, args.hbm_bytes, args.iters, batch=batch)
                print(
                    f"  {pk.name[:56]:56s} | {r['us']:8.2f} us | {r['cycles']:8.0f} cyc | "
                    f"regs={r['regs']:3d} smem={r['smem']:5d} occ={r['occ_w']:2d}w | {r['loops']}"
                )
        return 0

    if args.cmd == "compare":
        b_flags = [f"-I{d}" for d in args.base_inc] + shared_flags
        o_flags = [f"-I{d}" for d in args.opt_inc] + shared_flags
        t0 = time.perf_counter()
        rows = compare_kernels(
            args.base, args.opt, archs,
            kernel_filter=args.kernel or None,
            opt_kernel_filter=args.opt_kernel or None,
            grid=args.grid, block=args.block, hbm_bytes=args.hbm_bytes,
            runtime_iters=args.iters, base_flags=b_flags, opt_flags=o_flags,
            use_graph_launch=args.graph,
        )
        dt_ms = (time.perf_counter() - t0) * 1e3
        print(f"{'Architecture':24s} | {'Base (us)':>10s} | {'Opt (us)':>10s} | {'Speedup':>8s} | {'Regs':>7s} | Loops")
        print("-" * 96)
        for r in rows:
            b, o = r["base"], r["opt"]
            print(
                f"{r['arch']:24s} | {b['us']:10.2f} | {o['us']:10.2f} | {r['speedup']:7.2f}x | "
                f"{b['regs']:3d}->{o['regs']:<3d} | {b['loops']} -> {o['loops']}"
            )
        print(f"(simulated in {dt_ms:.1f} ms)")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
