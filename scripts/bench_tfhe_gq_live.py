#!/usr/bin/env python3
"""
Live 128-Bit Encrypted TFHE-rs v1.8.2 Ciphertext Benchmark Harness
for Symplectic GQ(q, q) Halvers & Half-CE Wire-Conserved Private-AI Top-K.

Generates and executes a real encrypted Rust/TFHE-rs v1.8.2 (`FheUint8` + `rayon`)
benchmark binary inside `/tmp/tfhe_gq_bench/` using the pre-compiled cached crates
from `wr_hunt/tfhe_bench/target` (copied once into `/tmp/tfhe_gq_bench/target` so
neither `wr_hunt/tfhe_bench/` nor `sortforge/` is ever modified or polluted).

Workloads benchmarked on 100% real 128-bit encrypted `FheUint8` ciphertexts:
  1. Symplectic W(2) = GQ(2,2) 0-Stray Top-3 Halver (N=30, D=3, L=45, loaded from
     `records/ckks/GQHalver_W2_N30_D3.json`) vs Bitonic Sort(32, slice Top-3) vs
     Bitonic Top-3 Pruned(32->3) — both Full-CE and Half-CE Wire-Conserved (H=N_used-K).
  2. Symplectic W(3) = GQ(3,3) 0-Stray Top-4 Halver (N=80, D=4, L=160, loaded from
     `records/ckks/GQHalver_W3_N80_D4.json`) vs Bitonic Sort(80, slice Top-4) vs
     Bitonic Top-4 Pruned(80->4) — both Full-CE and Half-CE Wire-Conserved.
  3. Private-AI MoE Routing N=32->4 and N=64->8 (plus exact gate/wire-conservation
     analysis for N=128->8, or live execution with `--include-128`):
       (a) Standard Full-CE Bitonic Sort + Top-K slice
       (b) Half-CE Wire-Conserved Pruned Bitonic Top-K (H = N - K)
       (c) Half-CE Wire-Conserved PG(2,q) & GQ(q,q) Cascaded Top-K
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
SORTFORGE_ROOT = SCRIPT_DIR.parent
RECORDS_CKKS_DIR = SORTFORGE_ROOT / "records" / "ckks"
WR_TFHE_DIR = SORTFORGE_ROOT.parent / "wr_hunt" / "tfhe_bench"
TMP_BUILD_DIR = Path("/tmp/tfhe_gq_bench")

sys.path.insert(0, str(SCRIPT_DIR))
import bench_fhe_gq_topk as gq_mod  # noqa: E402


# =============================================================================
# 1. Circuit Representation, Backward Liveness & Wire-Conservation Verification
# =============================================================================

Gate = Tuple[int, int, bool, bool]  # (min_dst, max_dst, keep_min, keep_max)


@dataclass
class CompiledCircuit:
    workload: str
    circuit_id: str
    label: str
    N: int
    K: int
    mode: str                     # "halver_topk" or "exact_topk"
    output_wires: List[int]       # wires checked on decryption
    stages: List[List[Gate]]
    depth: int
    L_total: int
    L_dead: int
    F_full: int
    H_half: int
    pbs_count: int
    cmux_count: int
    N_used: int
    num_encrypted_vectors: int    # how many real encrypted vectors to verify
    is_baseline: bool = False


def build_bitonic_sort_arbitrary(N: int) -> Tuple[List[List[Tuple[int, int]]], List[int]]:
    """
    Exact Bitonic Sort on arbitrary N wires using compile-time -inf constant
    propagation from P = next_pow2(N). Returns (layers, sorted_ascending_wires).
    """
    P = 1
    while P < N:
        P *= 2
    vmap: List[int | None] = [i if i < N else None for i in range(P)]
    layers: List[List[Tuple[int, int]]] = []
    k = 2
    while k <= P:
        j = k // 2
        while j > 0:
            real_layer: List[Tuple[int, int]] = []
            for i in range(P):
                ixj = i ^ j
                if ixj > i:
                    u, v = (i, ixj) if (i & k) == 0 else (ixj, i)
                    wu, wv = vmap[u], vmap[v]
                    if wu is None and wv is None:
                        continue
                    elif wu is None:
                        continue
                    elif wv is None:
                        vmap[u], vmap[v] = None, wu
                    else:
                        real_layer.append((wu, wv))
            if real_layer:
                layers.append(real_layer)
            j //= 2
        k *= 2
    outs = [vmap[P - N + i] for i in range(N)]
    assert all(w is not None for w in outs), "Unexpected -inf in BitonicSort output"
    return layers, [int(w) for w in outs]  # type: ignore[arg-type]


def compile_circuit(
    workload: str,
    circuit_id: str,
    label: str,
    N: int,
    K: int,
    raw_layers: Sequence[Sequence[Tuple[int, int]]],
    output_wires: List[int],
    mode: str,
    use_half_ce: bool,
    num_encrypted_vectors: int = 1,
    is_baseline: bool = False,
) -> CompiledCircuit:
    """
    Convert comparator layers into Full-CE or Half-CE Wire-Conserved Gate stages,
    strictly asserting Lean-4-proved `wire_conservation_law` when `use_half_ce=True`:
      H == N_used - len(output_wires)
      F == L_live - H
      CMUX == 2*F + H == 2*L_live - (N_used - len(output_wires))
      PBS == L_live
    """
    L_total = sum(len(ly) for ly in raw_layers)
    if not use_half_ce:
        stages: List[List[Gate]] = [
            [(u, v, True, True) for (u, v) in ly] for ly in raw_layers if ly
        ]
        return CompiledCircuit(
            workload=workload,
            circuit_id=circuit_id,
            label=label,
            N=N,
            K=K,
            mode=mode,
            output_wires=list(output_wires),
            stages=stages,
            depth=len(stages),
            L_total=L_total,
            L_dead=0,
            F_full=L_total,
            H_half=0,
            pbs_count=L_total,
            cmux_count=2 * L_total,
            N_used=N,
            num_encrypted_vectors=num_encrypted_vectors,
            is_baseline=is_baseline,
        )

    live = [False] * N
    for w in output_wires:
        live[w] = True
    K_out = sum(live)
    assert K_out == len(output_wires)

    out_stages: List[List[Gate]] = []
    F_full = 0
    H_half = 0
    L_dead = 0

    for ly in reversed(raw_layers):
        # Verify layer wires are disjoint
        seen = set()
        for u, v in ly:
            assert u != v and u not in seen and v not in seen, f"Non-disjoint layer in {label}"
            seen.add(u)
            seen.add(v)
        g_stage: List[Gate] = []
        prev = live[:]
        for u, v in ly:
            lu, lv = live[u], live[v]
            if not lu and not lv:
                L_dead += 1
            elif lu and lv:
                F_full += 1
                g_stage.append((u, v, True, True))
                prev[u] = True
                prev[v] = True
            else:
                H_half += 1
                g_stage.append((u, v, lu, lv))
                prev[u] = True
                prev[v] = True
        live = prev
        if g_stage:
            out_stages.append(g_stage)

    out_stages.reverse()
    N_used = sum(live)
    L_live = F_full + H_half
    cmux = 2 * F_full + H_half

    # Strict Lean 4 `wire_conservation_law` assertions
    assert L_live + L_dead == L_total
    assert H_half == N_used - K_out, (
        f"wire_conservation_law violated for {label}: H={H_half} != N_used-K_out={N_used - K_out}"
    )
    assert F_full == L_live - H_half
    assert cmux == 2 * L_live - (N_used - K_out)

    return CompiledCircuit(
        workload=workload,
        circuit_id=circuit_id,
        label=label,
        N=N,
        K=K,
        mode=mode,
        output_wires=list(output_wires),
        stages=out_stages,
        depth=len(out_stages),
        L_total=L_total,
        L_dead=L_dead,
        F_full=F_full,
        H_half=H_half,
        pbs_count=L_live,
        cmux_count=cmux,
        N_used=N_used,
        num_encrypted_vectors=num_encrypted_vectors,
        is_baseline=is_baseline,
    )


def eval_compiled_plain(c: CompiledCircuit, vec: Sequence[int]) -> List[int]:
    """Exact plaintext semantics matching Rust `run_encrypted_network` gate-for-gate."""
    v = list(vec)
    for st in c.stages:
        updates: List[Tuple[int, int, int | None, int | None]] = []
        for mn, mx, kmin, kmax in st:
            a, b = v[mn], v[mx]
            lo = a if a <= b else b
            hi = a if a >= b else b
            updates.append((mn, mx, lo if kmin else None, hi if kmax else None))
        for mn, mx, lo, hi in updates:
            if lo is not None:
                v[mn] = lo
            if hi is not None:
                v[mx] = hi
    return v


def verify_compiled_plain(c: CompiledCircuit, n_trials: int = 40, seed: int = 2026) -> None:
    """Pre-flight verification on random + adversarial u8 vectors before TFHE-rs execution."""
    rng = random.Random(seed)
    N, K = c.N, c.K

    # Build adversarial + random uint8 test vectors
    vectors: List[List[int]] = [
        # 1. Adversarial: Top-K packed into front wires 0..K-1
        [255 - i if i < K else (i * 3) % 200 for i in range(N)],
        # 2. Adversarial: Strictly descending
        [255 - i for i in range(N)],
        # 3. Adversarial: Heavy ties + boundary 0/255
        [255 if i < K else (255 if i == N // 2 else (0 if i % 2 == 0 else 128)) for i in range(N)],
        # 4. Adversarial: Binary 0/1 with K ones on left half
        [1 if i < K else 0 for i in range(N)],
    ]
    for _ in range(n_trials):
        vectors.append([rng.randint(0, 255) for _ in range(N)])

    for vec in vectors:
        expected_topk = sorted(vec, reverse=True)[:K]
        out = eval_compiled_plain(c, vec)
        if c.mode == "halver_topk":
            # 0-stray Top-K halver invariant: global Top-K must ALL reside in output_wires (right half)!
            got_topk = sorted((out[w] for w in c.output_wires), reverse=True)[:K]
            assert got_topk == expected_topk, (
                f"Plaintext 0-stray halver FAILED for {c.label}: got {got_topk}, exp {expected_topk}"
            )
        elif c.mode == "exact_topk":
            assert len(c.output_wires) == K
            got_topk = sorted((out[w] for w in c.output_wires), reverse=True)
            assert got_topk == expected_topk, (
                f"Plaintext exact Top-K FAILED for {c.label}: got {got_topk}, exp {expected_topk}"
            )
        else:
            raise ValueError(f"Unknown mode {c.mode}")


def load_gq_json(filename: str) -> Tuple[int, int, int, List[List[Tuple[int, int]]]]:
    path = RECORDS_CKKS_DIR / filename
    assert path.exists(), f"Missing GQ record: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    N = int(data["N"])
    D = int(data["D"])
    K0 = int(data["zero_stray_topk"])
    layers = [[(int(u), int(v)) for u, v in ly] for ly in data["layers"]]
    assert len(layers) == D
    assert sum(len(ly) for ly in layers) == int(data["L"])
    return N, D, K0, layers


# =============================================================================
# 2. Construct All 3 Benchmark Workloads
# =============================================================================

def build_all_workloads(fast_mode: bool = False, include_128: bool = False) -> Tuple[List[CompiledCircuit], List[CompiledCircuit]]:
    """
    Build all circuits for Workloads 1, 2, 3.
    Returns (live_circuits, analytical_only_128_circuits).
    """
    live: List[CompiledCircuit] = []

    # -------------------------------------------------------------------------
    # WORKLOAD 1: Symplectic W(2) = GQ(2,2) 0-Stray Top-3 Halver (N=30, D=3, L=45)
    #             vs Bitonic Sort(32, slice Top-3) vs Bitonic Top-3 Pruned(32->3)
    # -------------------------------------------------------------------------
    w2_N, w2_D, w2_K, w2_layers = load_gq_json("GQHalver_W2_N30_D3.json")
    assert (w2_N, w2_D, w2_K) == (30, 3, 3)

    bs32 = gq_mod.build_bitonic_sort(32, 3)
    bt32_4 = gq_mod.build_bitonic_topk(32, 4)  # output_wires sorted ascending -> [1:4] is Top-3!
    w2_clean_layers, w2_clean_outs, _ = gq_mod.build_bitonic_topk_arbitrary(list(range(15, 30)), 4, 30)

    w1_circuits = [
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_bs32_full",
            "Bitonic Sort(32) [Full-CE, slice Top-3]",
            32, 3, bs32.layers, bs32.output_wires,
            mode="exact_topk", use_half_ce=False, num_encrypted_vectors=1, is_baseline=True,
        ),
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_bs32_half",
            "Bitonic Sort(32->3) [Half-CE, H=29]",
            32, 3, bs32.layers, bs32.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
        ),
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_bt32_full",
            "Bitonic Top-3 Pruned(32->3) [Full-CE]",
            32, 3, bt32_4.layers, bt32_4.output_wires[1:4],
            mode="exact_topk", use_half_ce=False, num_encrypted_vectors=1,
        ),
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_bt32_half",
            "Bitonic Top-3 Pruned(32->3) [Half-CE, H=29]",
            32, 3, bt32_4.layers, bt32_4.output_wires[1:4],
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=3,
        ),
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_gq2_clean_half",
            "GQ(2,2) W(2)+Clean Top-3(30->3) [Half-CE, H=27]",
            30, 3, w2_layers + w2_clean_layers, w2_clean_outs[1:4],
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=3,
        ),
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_gq2_halver_full",
            "GQ(2,2) W(2) 0-Stray Top-3 Halver [Full-CE]",
            30, 3, w2_layers, list(range(15, 30)),
            mode="halver_topk", use_half_ce=False, num_encrypted_vectors=3,
        ),
        compile_circuit(
            "W1_GQ_W2_Top3", "w1_gq2_halver_half",
            "GQ(2,2) W(2) 0-Stray Top-3 Halver [Half-CE, H=15]",
            30, 3, w2_layers, list(range(15, 30)),
            mode="halver_topk", use_half_ce=True, num_encrypted_vectors=3,
        ),
    ]
    live.extend(w1_circuits)

    # -------------------------------------------------------------------------
    # WORKLOAD 2: Symplectic W(3) = GQ(3,3) 0-Stray Top-4 Halver (N=80, D=4, L=160)
    #             vs Bitonic Sort(80, slice Top-4) vs Bitonic Top-4 Pruned(80->4)
    # -------------------------------------------------------------------------
    w3_N, w3_D, w3_K, w3_layers = load_gq_json("GQHalver_W3_N80_D4.json")
    assert (w3_N, w3_D, w3_K) == (80, 4, 4)

    bs80_layers, bs80_outs = build_bitonic_sort_arbitrary(80)
    bt80_layers, bt80_outs, _ = gq_mod.build_bitonic_topk_arbitrary(list(range(80)), 4, 80)
    w3_clean_layers, w3_clean_outs, _ = gq_mod.build_bitonic_topk_arbitrary(list(range(40, 80)), 4, 80)

    w2_circuits = []
    if not fast_mode:
        w2_circuits.append(
            compile_circuit(
                "W2_GQ_W3_Top4", "w2_bs80_full",
                "Bitonic Sort(80) [Full-CE, slice Top-4]",
                80, 4, bs80_layers, bs80_outs[-4:],
                mode="exact_topk", use_half_ce=False, num_encrypted_vectors=1, is_baseline=True,
            )
        )
    w2_circuits.extend([
        compile_circuit(
            "W2_GQ_W3_Top4", "w2_bt80_half",
            "Bitonic Top-4 Pruned(80->4) [Half-CE, H=76]",
            80, 4, bt80_layers, bt80_outs,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
            is_baseline=fast_mode,
        ),
        compile_circuit(
            "W2_GQ_W3_Top4", "w2_gq3_clean_half",
            "GQ(3,3) W(3)+Clean Top-4(80->4) [Half-CE, H=76]",
            80, 4, w3_layers + w3_clean_layers, w3_clean_outs,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
        ),
        compile_circuit(
            "W2_GQ_W3_Top4", "w2_gq3_halver_full",
            "GQ(3,3) W(3) 0-Stray Top-4 Halver [Full-CE]",
            80, 4, w3_layers, list(range(40, 80)),
            mode="halver_topk", use_half_ce=False, num_encrypted_vectors=2,
        ),
        compile_circuit(
            "W2_GQ_W3_Top4", "w2_gq3_halver_half",
            "GQ(3,3) W(3) 0-Stray Top-4 Halver [Half-CE, H=40]",
            80, 4, w3_layers, list(range(40, 80)),
            mode="halver_topk", use_half_ce=True, num_encrypted_vectors=3,
        ),
    ])
    live.extend(w2_circuits)

    # -------------------------------------------------------------------------
    # WORKLOAD 3A: Private-AI MoE Routing N=32->4
    # -------------------------------------------------------------------------
    pg3 = gq_mod.build_singer_pg2(3)
    gq3 = gq_mod.build_symplectic_gq(3)

    bs32_4 = gq_mod.build_bitonic_sort(32, 4)
    bt32_4_moe = gq_mod.build_bitonic_topk(32, 4)
    casc_gq3_32 = gq_mod.build_cascaded_topk("GQ(3,3)+Clean", 32, 4, [gq3])
    casc_pg3_32 = gq_mod.build_cascaded_topk("PG(2,3)+Clean", 32, 4, [pg3])

    w3a_circuits = [
        compile_circuit(
            "W3A_MoE_32_to_4", "w3a_bs32_full",
            "1. Bitonic Sort(32) [Full-CE, slice Top-4]",
            32, 4, bs32_4.layers, bs32_4.output_wires,
            mode="exact_topk", use_half_ce=False, num_encrypted_vectors=1, is_baseline=True,
        ),
        compile_circuit(
            "W3A_MoE_32_to_4", "w3a_bt32_half",
            "2. Bitonic Top-4 Pruned(32->4) [Half-CE, H=28]",
            32, 4, bt32_4_moe.layers, bt32_4_moe.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=3,
        ),
        compile_circuit(
            "W3A_MoE_32_to_4", "w3a_gq3_half",
            "3a. GQ(3,3) W(3)+Clean(32->4) [Half-CE, H=28]",
            32, 4, casc_gq3_32.layers, casc_gq3_32.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=3,
        ),
        compile_circuit(
            "W3A_MoE_32_to_4", "w3a_pg3_half",
            "3b. PG(2,3)+Clean(32->4) [Half-CE, H=28]",
            32, 4, casc_pg3_32.layers, casc_pg3_32.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=2,
        ),
    ]
    live.extend(w3a_circuits)

    # -------------------------------------------------------------------------
    # WORKLOAD 3B: Private-AI MoE Routing N=64->8
    # -------------------------------------------------------------------------
    pg7 = gq_mod.build_singer_pg2(7)
    gq7 = gq_mod.build_symplectic_gq(7)

    bs64_8 = gq_mod.build_bitonic_sort(64, 8)
    bt64_8 = gq_mod.build_bitonic_topk(64, 8)
    casc_gq7_64 = gq_mod.build_cascaded_topk("GQ(7,7)+Clean", 64, 8, [gq7])
    casc_pg7_64 = gq_mod.build_cascaded_topk("PG(2,7)+Clean", 64, 8, [pg7])

    w3b_circuits = []
    if not fast_mode:
        w3b_circuits.append(
            compile_circuit(
                "W3B_MoE_64_to_8", "w3b_bs64_full",
                "1. Bitonic Sort(64) [Full-CE, slice Top-8]",
                64, 8, bs64_8.layers, bs64_8.output_wires,
                mode="exact_topk", use_half_ce=False, num_encrypted_vectors=1, is_baseline=True,
            )
        )
    w3b_circuits.extend([
        compile_circuit(
            "W3B_MoE_64_to_8", "w3b_bt64_half",
            "2. Bitonic Top-8 Pruned(64->8) [Half-CE, H=56]",
            64, 8, bt64_8.layers, bt64_8.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=2,
            is_baseline=fast_mode,
        ),
        compile_circuit(
            "W3B_MoE_64_to_8", "w3b_gq7_half",
            "3a. GQ(7,7) W(7)+Clean(64->8) [Half-CE, H=56]",
            64, 8, casc_gq7_64.layers, casc_gq7_64.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
        ),
        compile_circuit(
            "W3B_MoE_64_to_8", "w3b_pg7_half",
            "3b. PG(2,7)+Clean(64->8) [Half-CE, H=56]",
            64, 8, casc_pg7_64.layers, casc_pg7_64.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
        ),
    ])
    live.extend(w3b_circuits)

    # -------------------------------------------------------------------------
    # WORKLOAD 3C: Private-AI MoE Routing N=128->8 (analytical unless --include-128)
    # -------------------------------------------------------------------------
    pg8 = gq_mod.build_singer_pg2(8)
    bs128_8 = gq_mod.build_bitonic_sort(128, 8)
    bt128_8 = gq_mod.build_bitonic_topk(128, 8)
    casc_pg8_128 = gq_mod.build_cascaded_topk("PG(2,8)+Clean", 128, 8, [pg8])

    w3c_circuits = [
        compile_circuit(
            "W3C_MoE_128_to_8", "w3c_bs128_full",
            "1. Bitonic Sort(128) [Full-CE, slice Top-8]",
            128, 8, bs128_8.layers, bs128_8.output_wires,
            mode="exact_topk", use_half_ce=False, num_encrypted_vectors=1, is_baseline=True,
        ),
        compile_circuit(
            "W3C_MoE_128_to_8", "w3c_bt128_half",
            "2. Bitonic Top-8 Pruned(128->8) [Half-CE, H=120]",
            128, 8, bt128_8.layers, bt128_8.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
        ),
        compile_circuit(
            "W3C_MoE_128_to_8", "w3c_pg8_half",
            "3. PG(2,8)+Clean(128->8) [Half-CE, H=120]",
            128, 8, casc_pg8_128.layers, casc_pg8_128.output_wires,
            mode="exact_topk", use_half_ce=True, num_encrypted_vectors=1,
        ),
    ]

    if include_128:
        live.extend(w3c_circuits)
        analytical_128: List[CompiledCircuit] = []
    else:
        analytical_128 = w3c_circuits

    # Pre-flight plaintext + wire-conservation verification on ALL circuits
    for c in live + analytical_128:
        verify_compiled_plain(c, n_trials=40, seed=2026 + c.N + c.K)

    return live, analytical_128


# =============================================================================
# 3. Rust TFHE-rs v1.8.2 Code Generator
# =============================================================================

def fmt_stages_rust(stages: Sequence[Sequence[Gate]]) -> str:
    lines = ["vec!["]
    for st in stages:
        items = ", ".join(
            f"({mn},{mx},{'true' if kmin else 'false'},{'true' if kmax else 'false'})"
            for mn, mx, kmin, kmax in st
        )
        lines.append(f"        vec![{items}],")
    lines.append("    ]")
    return "\n".join(lines)


def generate_test_vectors(N: int, K: int, count: int, seed: int) -> List[Tuple[str, List[int]]]:
    """Generate deterministic diverse u8 test vectors (random + adversarial)."""
    rng = random.Random(seed)
    all_vecs: List[Tuple[str, List[int]]] = []
    # Vector 0: Random distinct (or dense u8) values
    if N <= 200:
        pool = list(range(1, 255))
        rng.shuffle(pool)
        all_vecs.append(("random_distinct", pool[:N]))
    else:
        all_vecs.append(("random_u8", [rng.randint(0, 255) for _ in range(N)]))
    # Vector 1: Adversarial front-packed Top-K in wires 0..K-1 (worst case for halvers!)
    adv_front = [255 - i if i < K else ((i * 19 + 7) % 210) for i in range(N)]
    all_vecs.append(("adv_front_topk", adv_front))
    # Vector 2: Adversarial reverse-sorted with ties & boundary values 0/255
    adv_rev_ties = [
        255 if i == 0 else (254 - (i // 2) if i < 2 * K else (0 if i % 3 == 0 else (200 - i) % 199))
        for i in range(N)
    ]
    all_vecs.append(("adv_rev_ties", adv_rev_ties))
    return all_vecs[:count]


def generate_rust_source(circuits: Sequence[CompiledCircuit]) -> str:
    fn_defs: List[str] = []
    bench_entries: List[str] = []

    for idx, c in enumerate(circuits):
        fn_name = f"net_{c.circuit_id}"
        fn_defs.append(f"fn {fn_name}() -> Vec<Vec<Gate>> {{\n    {fmt_stages_rust(c.stages)}\n}}\n")

        vecs = generate_test_vectors(c.N, c.K, c.num_encrypted_vectors, seed=7000 + idx * 37)
        vecs_rust_parts = []
        for vname, vdata in vecs:
            arr = ", ".join(str(x) for x in vdata)
            vecs_rust_parts.append(f'("{vname}", vec![{arr}])')
        vecs_rust = "vec![" + ", ".join(vecs_rust_parts) + "]"
        outs_rust = "vec![" + ", ".join(str(w) for w in c.output_wires) + "]"

        bench_entries.append(
            f'        BenchSpec {{\n'
            f'            workload: "{c.workload}",\n'
            f'            circuit_id: "{c.circuit_id}",\n'
            f'            label: "{c.label}",\n'
            f'            n: {c.N},\n'
            f'            k: {c.K},\n'
            f'            mode: "{c.mode}",\n'
            f'            output_wires: {outs_rust},\n'
            f'            stages: {fn_name}(),\n'
            f'            l_total: {c.L_total},\n'
            f'            l_dead: {c.L_dead},\n'
            f'            n_used: {c.N_used},\n'
            f'            is_baseline: {"true" if c.is_baseline else "false"},\n'
            f'            vectors: {vecs_rust},\n'
            f'        }},'
        )

    rust_code = f'''//! Live 128-bit Encrypted TFHE-rs v1.8.2 Benchmark (`FheUint8` + `rayon`)
//! Auto-generated by `sortforge/scripts/bench_tfhe_gq_live.py`.

use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{{self, Write}};
use std::time::Instant;
use tfhe::prelude::*;
use tfhe::{{generate_keys, set_server_key, ConfigBuilder, FheUint8}};

type Gate = (usize, usize, bool, bool); // (min_dst, max_dst, keep_min, keep_max)

struct BenchSpec {{
    workload: &'static str,
    circuit_id: &'static str,
    label: &'static str,
    n: usize,
    k: usize,
    mode: &'static str,
    output_wires: Vec<usize>,
    stages: Vec<Vec<Gate>>,
    l_total: usize,
    l_dead: usize,
    n_used: usize,
    is_baseline: bool,
    vectors: Vec<(&'static str, Vec<u8>)>,
}}

{chr(10).join(fn_defs)}

fn run_encrypted_network(
    init: &[FheUint8],
    stages: &[Vec<Gate>],
) -> (Vec<FheUint8>, f64, usize, usize) {{
    let mut v = init.to_vec();
    let mut full = 0usize;
    let mut half = 0usize;
    for st in stages {{
        for &(_, _, kmin, kmax) in st {{
            if kmin && kmax {{
                full += 1;
            }} else {{
                half += 1;
            }}
        }}
    }}
    let t0 = Instant::now();
    for st in stages {{
        if st.is_empty() {{
            continue;
        }}
        let res: Vec<(usize, usize, Option<FheUint8>, Option<FheUint8>)> = st
            .par_iter()
            .map(|&(mn, mx, kmin, kmax)| match (kmin, kmax) {{
                (true, true) => {{
                    // Full-CE: 1 PBS (gt) + 2 CMUX (if_then_else)
                    let gt = v[mn].gt(&v[mx]);
                    let (lo, hi) = rayon::join(
                        || gt.if_then_else(&v[mx], &v[mn]),
                        || gt.if_then_else(&v[mn], &v[mx]),
                    );
                    (mn, mx, Some(lo), Some(hi))
                }}
                // Half-CE: 1 PBS + 1 CMUX (fused min / max in TFHE-rs v1.8.2)
                (true, false) => (mn, mx, Some(v[mn].min(&v[mx])), None),
                (false, true) => (mn, mx, None, Some(v[mn].max(&v[mx]))),
                _ => unreachable!(),
            }})
            .collect();
        for (mn, mx, lo, hi) in res {{
            if let Some(x) = lo {{
                v[mn] = x;
            }}
            if let Some(x) = hi {{
                v[mx] = x;
            }}
        }}
    }}
    (v, t0.elapsed().as_secs_f64(), full, half)
}}

fn main() {{
    let config = ConfigBuilder::default().build();
    let t_key = Instant::now();
    let (client_key, server_key) = generate_keys(config);
    set_server_key(server_key.clone());
    rayon::broadcast(|_| set_server_key(server_key.clone()));
    let keygen_sec = t_key.elapsed().as_secs_f64();
    let threads = rayon::current_num_threads();
    println!(
        "TFHE-rs v1.8.2 128-bit FheUint8 keygen done in {{:.2}}s (threads={{}})",
        keygen_sec, threads
    );
    let _ = io::stdout().flush();

    let benches: Vec<BenchSpec> = vec![
{chr(10).join(bench_entries)}
    ];

    let mut base_sec_by_workload: HashMap<&'static str, f64> = HashMap::new();
    let mut current_workload = "";
    let mut json_rows: Vec<String> = Vec::new();

    for spec in benches {{
        if spec.workload != current_workload {{
            current_workload = spec.workload;
            println!("\\n================================================================================================================================");
            println!("WORKLOAD: {{}}", current_workload);
            println!("================================================================================================================================");
            println!(
                "{{:<49}} | {{:>3}} | {{:>9}} | {{:>5}} | {{:>5}} | {{:>9}} | {{:>7}} | {{}}",
                "Encrypted FheUint8 Circuit (128-bit TFHE-rs)",
                "D", "Full+Half", "PBS", "CMUX", "Wall Time", "Speedup", "Decrypted Check"
            );
            println!("{{}}", "-".repeat(128));
            let _ = io::stdout().flush();
        }}

        let mut total_sec = 0.0f64;
        let mut full_cnt = 0usize;
        let mut half_cnt = 0usize;
        let mut passed_vecs = 0usize;
        let total_vecs = spec.vectors.len();
        let mut vec_times: Vec<f64> = Vec::new();

        for (vname, plain) in &spec.vectors {{
            assert_eq!(plain.len(), spec.n);
            let mut expected_topk = plain.clone();
            expected_topk.sort_unstable_by(|a, b| b.cmp(a));
            expected_topk.truncate(spec.k);

            // Real 128-bit encryption of every input wire
            let enc: Vec<FheUint8> = plain
                .par_iter()
                .map(|&x| FheUint8::encrypt(x, &client_key))
                .collect();

            // Real parallel-layer encrypted evaluation
            let (out_enc, sec, full, half) = run_encrypted_network(&enc, &spec.stages);
            full_cnt = full;
            half_cnt = half;
            total_sec += sec;
            vec_times.push(sec);

            // Real decryption of output wires + exact verification
            let mut dec_outs: Vec<u8> = spec
                .output_wires
                .iter()
                .map(|&w| out_enc[w].decrypt(&client_key))
                .collect();
            dec_outs.sort_unstable_by(|a, b| b.cmp(a));

            let ok = match spec.mode {{
                "halver_topk" => {{
                    // 0-stray Top-K halver: ALL global Top-K values must land in right half!
                    dec_outs.truncate(spec.k);
                    dec_outs == expected_topk
                }}
                "exact_topk" => {{
                    assert_eq!(dec_outs.len(), spec.k);
                    dec_outs == expected_topk
                }}
                _ => false,
            }};

            assert!(
                ok,
                "DECRYPTED VERIFICATION FAILED for {{}} on vector {{}}: got {{:?}}, expected {{:?}}",
                spec.label, vname, dec_outs, expected_topk
            );
            passed_vecs += 1;
        }}

        let mean_sec = total_sec / (total_vecs as f64);
        if spec.is_baseline {{
            base_sec_by_workload.insert(spec.workload, mean_sec);
        }}
        let base_sec = *base_sec_by_workload.get(spec.workload).unwrap_or(&mean_sec);
        let speedup = base_sec / mean_sec;
        let pbs = full_cnt + half_cnt;
        let cmux = 2 * full_cnt + half_cnt;

        println!(
            "{{:<49}} | {{:>3}} | {{:>4}}+{{:<4}} | {{:>5}} | {{:>5}} | {{:>8.3}}s | {{:>6.2}}x | PASS ({{}}/{{}} vecs)",
            spec.label,
            spec.stages.len(),
            full_cnt,
            half_cnt,
            pbs,
            cmux,
            mean_sec,
            speedup,
            passed_vecs,
            total_vecs,
        );
        let _ = io::stdout().flush();

        let vec_times_str: Vec<String> = vec_times.iter().map(|t| format!("{{:.4}}", t)).collect();
        json_rows.push(format!(
            r#"{{{{"workload":"{{}}","circuit_id":"{{}}","label":"{{}}","N":{{}},"K":{{}},"depth":{{}},"L_total":{{}},"L_dead":{{}},"N_used":{{}},"full":{{}},"half":{{}},"pbs":{{}},"cmux":{{}},"mean_sec":{{:.4}},"speedup":{{:.4}},"passed_vecs":{{}},"total_vecs":{{}},"vec_secs":[{{}}]}}}}"#,
            spec.workload,
            spec.circuit_id,
            spec.label,
            spec.n,
            spec.k,
            spec.stages.len(),
            spec.l_total,
            spec.l_dead,
            spec.n_used,
            full_cnt,
            half_cnt,
            pbs,
            cmux,
            mean_sec,
            speedup,
            passed_vecs,
            total_vecs,
            vec_times_str.join(","),
        ));
    }}

    println!("\\nJSON_RESULTS_BEGIN");
    println!(
        r#"{{{{"keygen_sec":{{:.4}},"threads":{{}},"results":[{{}}]}}}}"#,
        keygen_sec,
        threads,
        json_rows.join(",")
    );
    println!("JSON_RESULTS_END");
}}
'''
    return rust_code


# =============================================================================
# 4. Isolated Build & Execution Driver
# =============================================================================

def prepare_tmp_cargo_project() -> None:
    """
    Set up `/tmp/tfhe_gq_bench/` using Cargo.toml, Cargo.lock, and pre-compiled
    `target/` copied from `wr_hunt/tfhe_bench/` so compilation takes ~1.5s offline
    and NEVER modifies or pollutes `wr_hunt/tfhe_bench/` or `sortforge/`.
    """
    assert WR_TFHE_DIR.exists(), f"Missing pre-built TFHE-rs reference project: {WR_TFHE_DIR}"
    (TMP_BUILD_DIR / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy2(WR_TFHE_DIR / "Cargo.toml", TMP_BUILD_DIR / "Cargo.toml")
    shutil.copy2(WR_TFHE_DIR / "Cargo.lock", TMP_BUILD_DIR / "Cargo.lock")

    tmp_target = TMP_BUILD_DIR / "target"
    if not tmp_target.exists():
        print(f"Copying pre-built TFHE-rs v1.8.2 deps -> {tmp_target} (one-time, leaves wr_hunt untouched)...")
        subprocess.run(
            ["cp", "-a", str(WR_TFHE_DIR / "target"), str(tmp_target)],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 128-bit TFHE-rs v1.8.2 GQ/Half-CE Top-K Benchmark")
    parser.add_argument("--fast", action="store_true", help="Skip BitonicSort(80) and BitonicSort(64) Full-CE baselines")
    parser.add_argument("--include-128", action="store_true", help="Also execute MoE N=128->8 live (~6 min extra)")
    parser.add_argument("--clean-tmp", action="store_true", help="Remove /tmp/tfhe_gq_bench after benchmark finishes")
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("Building & pre-flight verifying all circuits (plaintext + Lean 4 wire_conservation_law)...")
    live_circuits, analytical_128 = build_all_workloads(fast_mode=args.fast, include_128=args.include_128)
    print(f"Pre-flight verification PASSED for {len(live_circuits)} live circuits (+ {len(analytical_128)} N=128->8 circuits)!")

    prepare_tmp_cargo_project()
    rust_src = generate_rust_source(live_circuits)
    src_path = TMP_BUILD_DIR / "src" / "main.rs"
    src_path.write_text(rust_src, encoding="utf-8")

    print(f"Compiling {src_path} with cargo --release --offline ...")
    t_build = time.perf_counter()
    subprocess.run(
        ["cargo", "build", "--release", "--offline"],
        cwd=str(TMP_BUILD_DIR),
        check=True,
    )
    print(f"Compiled in {time.perf_counter() - t_build:.2f}s!\n")

    bin_path = TMP_BUILD_DIR / "target" / "release" / "tfhe_bench"
    proc = subprocess.run([str(bin_path)], check=True)
    assert proc.returncode == 0

    if analytical_128:
        print("\n================================================================================================================================")
        print("WORKLOAD 3C (Analytical Gate-Exact Summary): MoE N=128->8 (skipped live because FheUint8 runtime > 30s; pass --include-128)")
        print("================================================================================================================================")
        print(f"{'MoE 128->8 Circuit (wire_conservation_law verified)':<52} | {'D':>3} | {'Full+Half':>9} | {'PBS':>5} | {'CMUX':>5} | {'PBS Sav':>7} | {'CMUX Sav':>8}")
        print("-" * 105)
        base_pbs = analytical_128[0].pbs_count
        base_cmux = analytical_128[0].cmux_count
        for c in analytical_128:
            pbs_sav = 100.0 * (1.0 - c.pbs_count / base_pbs)
            cmux_sav = 100.0 * (1.0 - c.cmux_count / base_cmux)
            print(
                f"{c.label:<52} | {c.depth:>3} | {c.F_full:>4}+{c.H_half:<4} | {c.pbs_count:>5} | {c.cmux_count:>5} | {pbs_sav:>6.1f}% | {cmux_sav:>7.1f}%"
            )

    if args.clean_tmp and TMP_BUILD_DIR.exists():
        shutil.rmtree(TMP_BUILD_DIR)
        print(f"\nCleaned up temporary build directory {TMP_BUILD_DIR}.")

    print(f"\nTotal end-to-end benchmark wall time: {time.perf_counter() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
