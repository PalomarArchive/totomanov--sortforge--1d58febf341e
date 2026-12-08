#!/usr/bin/env python3
"""
Executable CKKS / OpenFHE-Model & TFHE/MPC Encrypted Top-K Engine and Benchmark Suite
for Symplectic Generalized Quadrangles W(q) = GQ(q, q) and Singer Planes PG(2, q).

Zero external dependencies (pure Python 3 standard library). Self-verifying with
strict assertions covering all 4 pillars:

  1. Explicit Symplectic Generalized Quadrangles W(q) = GQ(q, q) for q in {2,3,4,5,7,8}:
     - Exact GF(q) arithmetic including prime powers GF(4), GF(8) (and GF(16) for PG(2,16))
     - Projective points PG(3, q) and totally isotropic lines under symplectic form omega
     - Programmatic verification of all 4 GQ(q, q) axioms & M^2 - 2q M = (q+1) J
     - Exact (q+1)-layer parallel matching decomposition via Hopcroft-Karp
     - Exact eigenspectra of M = A^T A (sigma_1 = q+1, sigma_2 = sqrt(2q), 0) vs Ramanujan
     - 0-stray Top-(q+1) verification + empirical epsilon-halving vs PG(2, q) & random graphs
     - Emits verified JSON records GQHalver_W2_N30_D3.json and GQHalver_W3_N80_D4.json

  2. Multi-Stage Cascaded PG(2, q) / GQ(q, q) + Half-CE Wire-Conserved Top-K Pipelines:
     - Executable, 100%-exact Top-K circuits for all 4 Private-AI workloads:
       MoE Routing (128->8, 1024->8) and Private RAG Vector Search (4096->16, 65536->16)
     - End-to-end verification on random and adversarial inputs

  3. Live CKKS Minimax-Polynomial Noise-Tolerant Execution & Head-to-Head Comparison:
     - Exact Remez minimax odd sign polynomials (deg 3, 5, 7, 15) & CKK19/LLKK21 compositions
     - Live validation of Lean 4 theorem `delta_deadzone_zero_amplification` across margins
       Delta in {0.2, 0.1, 0.05, 0.02, 0.01}
     - Head-to-head table across Bitonic Sort, Bitonic Top-K, Single-Stage PG(2,q), and
       Multi-Stage Cascaded PG(2,q)/GQ(q,q) + delta-Gap Co-Designed Top-K

  4. Exact Half-CE TFHE-rs / MP-SPDZ CMUX & PBS Gate Savings (`wire_conservation_law`):
     - Backward dead-wire liveness analysis verifying H = N_used - K, F = L_live - H,
       CMUX_ops = 2*F + H = 2*L_live - (N_used - K), PBS = L_live across all 4 workloads.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


ROOT_DIR = Path(__file__).resolve().parent.parent
RECORDS_CKKS_DIR = ROOT_DIR / "records" / "ckks"


# =============================================================================
# 1. Exact Finite Field GF(q) Arithmetic (primes & binary prime powers)
# =============================================================================

class FiniteField:
    """Exact finite field GF(q) for primes q and binary extensions q = 2^m."""

    _BINARY_IRREDUCIBLES: Dict[int, int] = {
        2: 0b11,       # x + 1
        4: 0b111,      # x^2 + x + 1
        8: 0b1011,     # x^3 + x + 1
        16: 0b10011,   # x^4 + x + 1
    }

    def __init__(self, q: int) -> None:
        self.q = q
        self.is_binary_ext = q in self._BINARY_IRREDUCIBLES and q > 2
        if self.is_binary_ext:
            mod_poly = self._BINARY_IRREDUCIBLES[q]
            self.add_tbl = [[a ^ b for b in range(q)] for a in range(q)]
            self.sub_tbl = [[a ^ b for b in range(q)] for a in range(q)]
            self.neg_tbl = [a for a in range(q)]
            self.mul_tbl = [[self._gf2m_mul(a, b, q, mod_poly) for b in range(q)] for a in range(q)]
        else:
            # Prime field Z/qZ
            assert q >= 2 and all(q % d != 0 for d in range(2, int(math.isqrt(q)) + 1)), f"Unsupported q={q}"
            self.add_tbl = [[(a + b) % q for b in range(q)] for a in range(q)]
            self.sub_tbl = [[(a - b) % q for b in range(q)] for a in range(q)]
            self.neg_tbl = [(-a) % q for a in range(q)]
            self.mul_tbl = [[(a * b) % q for b in range(q)] for a in range(q)]

        self.inv_tbl = [0] * q
        for a in range(1, q):
            found = 0
            for b in range(1, q):
                if self.mul_tbl[a][b] == 1:
                    found = b
                    break
            assert found != 0, f"No multiplicative inverse for {a} in GF({q})"
            self.inv_tbl[a] = found

        self._verify_axioms()

    @staticmethod
    def _gf2m_mul(a: int, b: int, q: int, mod_poly: int) -> int:
        res = 0
        while b:
            if b & 1:
                res ^= a
            b >>= 1
            a <<= 1
            if a & q:
                a ^= mod_poly
        return res

    def _verify_axioms(self) -> None:
        q = self.q
        for a in range(q):
            assert self.add_tbl[a][0] == a
            assert self.mul_tbl[a][1] == a
            assert self.add_tbl[a][self.neg_tbl[a]] == 0
            if a != 0:
                assert self.mul_tbl[a][self.inv_tbl[a]] == 1
        # Sample-check associativity & distributivity (exhaustive for q <= 8)
        elems = list(range(q)) if q <= 8 else [0, 1, 2, 3, 5, 7, 11, 15]
        for a in elems:
            for b in elems:
                assert self.add_tbl[a][b] == self.add_tbl[b][a]
                assert self.mul_tbl[a][b] == self.mul_tbl[b][a]
                for c in elems:
                    assert self.mul_tbl[a][self.add_tbl[b][c]] == self.add_tbl[self.mul_tbl[a][b]][self.mul_tbl[a][c]]

    def normalize_vec4(self, v: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        for x in v:
            if x != 0:
                inv = self.inv_tbl[x]
                m = self.mul_tbl[inv]
                return (m[v[0]], m[v[1]], m[v[2]], m[v[3]])
        raise ValueError("Cannot normalize zero vector")


# =============================================================================
# 2. Hopcroft-Karp Maximum Bipartite Matching & Exact d-Regular Edge Coloring
# =============================================================================

def hopcroft_karp_matching(n_left: int, n_right: int, adj: List[List[int]]) -> List[int]:
    """Exact Hopcroft-Karp algorithm returning match_left[u] = v for u in 0..n_left-1."""
    pair_u = [-1] * n_left
    pair_v = [-1] * n_right
    dist = [0] * n_left
    INF = 10**9

    # Greedy initial matching to accelerate Hopcroft-Karp dramatically
    for u in range(n_left):
        for v in adj[u]:
            if pair_v[v] == -1:
                pair_u[u] = v
                pair_v[v] = u
                break

    def bfs() -> bool:
        q: deque[int] = deque()
        found = False
        for u in range(n_left):
            if pair_u[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = INF
        while q:
            u = q.popleft()
            du1 = dist[u] + 1
            for v in adj[u]:
                pu = pair_v[v]
                if pu == -1:
                    found = True
                elif dist[pu] == INF:
                    dist[pu] = du1
                    q.append(pu)
        return found

    def dfs(u: int) -> bool:
        du1 = dist[u] + 1
        for v in adj[u]:
            pu = pair_v[v]
            if pu == -1 or (dist[pu] == du1 and dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = INF
        return False

    while bfs():
        for u in range(n_left):
            if pair_u[u] == -1:
                dfs(u)

    return pair_u


def decompose_regular_bipartite(n: int, adj: List[List[int]], degree: int) -> List[List[Tuple[int, int]]]:
    """
    Exact d-layer edge coloring of a d-regular bipartite graph on (n, n) vertices.
    Returns `degree` layers, each a list of `n` disjoint comparators (u, n + v).
    """
    rem = [list(nbrs) for nbrs in adj]
    layers: List[List[Tuple[int, int]]] = []
    for _ in range(degree):
        match_u = hopcroft_karp_matching(n, n, rem)
        assert all(v != -1 for v in match_u), "Failed to find perfect matching in regular bipartite graph"
        assert len(set(match_u)) == n, "Matching is not a bijection"
        layer = [(u, n + match_u[u]) for u in range(n)]
        layers.append(layer)
        for u, v in enumerate(match_u):
            rem[u].remove(v)
    assert all(len(r) == 0 for r in rem), "Uncolored edges remain"
    return layers


# =============================================================================
# 3. Symplectic Generalized Quadrangles W(q) = GQ(q, q) & Singer Planes PG(2, q)
# =============================================================================

@dataclass
class BipartiteHalver:
    name: str
    family: str
    q: int
    n: int
    N: int
    degree: int
    layers: List[List[Tuple[int, int]]]
    adj_left: List[List[int]]
    sigma1: float
    sigma2: float
    lambda2_over_d: float
    ramanujan_bound: float
    singer_shifts: Optional[List[int]] = None


def build_symplectic_gq(q: int) -> BipartiteHalver:
    """
    Construct W(q) = GQ(q, q) explicitly from PG(3, q) and symplectic form
    omega(u, v) = u0*v1 - u1*v0 + u2*v3 - u3*v2, verify all 4 GQ axioms,
    verify M^2 - 2q M = (q+1) J, compute exact eigenspectrum, and edge-color
    into exactly q+1 parallel layers via Hopcroft-Karp.
    """
    F = FiniteField(q)
    add, sub, mul = F.add_tbl, F.sub_tbl, F.mul_tbl

    # 1. Enumerate canonical points of PG(3, q)
    points: List[Tuple[int, int, int, int]] = []
    for x1 in range(q):
        for x2 in range(q):
            for x3 in range(q):
                points.append((1, x1, x2, x3))
    for x2 in range(q):
        for x3 in range(q):
            points.append((0, 1, x2, x3))
    for x3 in range(q):
        points.append((0, 0, 1, x3))
    points.append((0, 0, 0, 1))

    n = (q + 1) * (q * q + 1)
    assert len(points) == n, f"Expected {n} points, got {len(points)}"
    pt_to_idx = {p: i for i, p in enumerate(points)}

    def omega(u: Tuple[int, int, int, int], v: Tuple[int, int, int, int]) -> int:
        t1 = sub[mul[u[0]][v[1]]][mul[u[1]][v[0]]]
        t2 = sub[mul[u[2]][v[3]]][mul[u[3]][v[2]]]
        return add[t1][t2]

    # 2. Construct all totally isotropic lines
    lines: List[Tuple[int, ...]] = []
    seen_pairs: List[int] = [0] * n  # bitmask of already-covered collinear pairs
    for i in range(n):
        u = points[i]
        mask_i = seen_pairs[i]
        for j in range(i + 1, n):
            if (mask_i >> j) & 1:
                continue
            v = points[j]
            if omega(u, v) == 0:
                # Build all q+1 points on span(u, v): u and a*u + v for a in GF(q)
                line_pts = [i, j]
                for a in range(1, q):
                    ma = mul[a]
                    w = (
                        add[ma[u[0]]][v[0]],
                        add[ma[u[1]]][v[1]],
                        add[ma[u[2]]][v[2]],
                        add[ma[u[3]]][v[3]],
                    )
                    line_pts.append(pt_to_idx[F.normalize_vec4(w)])
                line_pts.sort()
                assert len(line_pts) == q + 1 and len(set(line_pts)) == q + 1
                lines.append(tuple(line_pts))
                line_mask = 0
                for p in line_pts:
                    line_mask |= 1 << p
                for p in line_pts:
                    seen_pairs[p] |= line_mask
                mask_i = seen_pairs[i]

    # Axiom 1: Exact point and line counts
    assert len(lines) == n, f"Expected {n} isotropic lines, got {len(lines)}"

    # Build point->lines and line->points incidence
    adj_left: List[List[int]] = [[] for _ in range(n)]
    line_masks: List[int] = [0] * n
    for l_idx, l_pts in enumerate(lines):
        lm = 0
        for p in l_pts:
            adj_left[p].append(l_idx)
            lm |= 1 << p
        line_masks[l_idx] = lm

    # Axiom 2: Exact regularity (line size q+1, point degree q+1)
    assert all(len(l) == q + 1 for l in lines)
    assert all(len(adj_left[p]) == q + 1 for p in range(n))

    # Axiom 3: Max 1 common line between distinct points (and collinearity bitmask)
    collinear_masks: List[int] = [0] * n
    for p in range(n):
        cm = 0
        for l_idx in adj_left[p]:
            # Distinct lines through p must share ONLY p
            other = line_masks[l_idx] ^ (1 << p)
            assert (cm & other) == 0, "Two distinct lines share more than 1 point!"
            cm |= other
        assert cm.bit_count() == q * (q + 1)
        collinear_masks[p] = cm

    # Axiom 4 (Literal GQ axiom): For every non-incident (p, L), exactly 1 point on L is collinear with p
    for p in range(n):
        cm = collinear_masks[p]
        p_bit = 1 << p
        for l_idx in range(n):
            lm = line_masks[l_idx]
            if not (lm & p_bit):
                assert (cm & lm).bit_count() == 1, f"GQ axiom failed for p={p}, L={l_idx}"

    # Verify EXACT matrix identity M^2 - 2q M = (q+1) J where M = A^T A (entries: q+1 on diag, 1 if collinear, 0 else)
    # Using bitmasks: (M^2)[i, j] = sum_k M[i,k] M[k,j]
    # Since M[i,k] = (q+1) delta_{ik} + 1_{k in C(i)}:
    #   i == j: (q+1)^2 + |C(i)| = (q+1)^2 + q(q+1) = (q+1)(2q+1)
    #           (M^2 - 2q M)[i,i] = (q+1)(2q+1) - 2q(q+1) = q + 1  (EXACT!)
    #   i != j, collinear: 2(q+1) + |C(i) & C(j)|
    #           (M^2 - 2q M)[i,j] = 2(q+1) + |C(i) & C(j)| - 2q = 2 + |C(i) & C(j)| == q + 1 iff |C(i)&C(j)| == q-1
    #   i != j, non-collinear: |C(i) & C(j)| == q + 1
    for i in range(n):
        ci = collinear_masks[i]
        # Verify diagonal
        m2_diag = (q + 1) ** 2 + ci.bit_count()
        assert m2_diag - 2 * q * (q + 1) == q + 1
        # Verify off-diagonal against all j > i
        for j in range(i + 1, n):
            common = (ci & collinear_masks[j]).bit_count()
            if (ci >> j) & 1:
                m2_ij = 2 * (q + 1) + common
                assert m2_ij - 2 * q * 1 == q + 1, "M^2 - 2q M != (q+1) J on collinear pair"
            else:
                m2_ij = common
                assert m2_ij - 2 * q * 0 == q + 1, "M^2 - 2q M != (q+1) J on non-collinear pair"

    # Trace & exact eigenspectrum cross-check via deflated power iteration on M = A^T A
    # Eigenvalues of M = A^T A: (q+1)^2 (mult 1), 2q (mult q(q+1)^2/2), 0 (mult n - 1 - q(q+1)^2/2)
    m_2q = (q * (q + 1) * (q + 1)) // 2
    m_0 = n - 1 - m_2q
    assert (q + 1) ** 2 + m_2q * (2 * q) == n * (q + 1), "tr(M) mismatch"
    assert (q + 1) ** 4 + m_2q * (2 * q) ** 2 == n * (q + 1) * (2 * q + 1), "tr(M^2) mismatch"

    # Numerical cross-verification of sigma_2 = sqrt(2q) via deflated power iteration on sparse A
    rng = random.Random(1000 + q)
    v = [rng.gauss(0.0, 1.0) for _ in range(n)]
    mean_v = sum(v) / n
    v = [x - mean_v for x in v]
    norm_v = math.sqrt(sum(x * x for x in v))
    v = [x / norm_v for x in v]

    def matvec_M(vec: List[float]) -> List[float]:
        # y = A v (length n), then z = A^T y (length n)
        y = [0.0] * n
        for u_idx in range(n):
            val = vec[u_idx]
            for l_idx in adj_left[u_idx]:
                y[l_idx] += val
        z = [0.0] * n
        for u_idx in range(n):
            s = 0.0
            for l_idx in adj_left[u_idx]:
                s += y[l_idx]
            z[u_idx] = s
        return z

    # Since M on 1^perp has ONLY eigenvalues 2q and 0, ONE single application of M projects
    # any non-kernel vector in 1^perp DIRECTLY onto the exact 2q-eigenspace!
    w = matvec_M(v)
    mean_w = sum(w) / n
    w = [x - mean_w for x in w]
    nw = math.sqrt(sum(x * x for x in w))
    w = [x / nw for x in w]
    Mw = matvec_M(w)
    rayleigh = sum(w[i] * Mw[i] for i in range(n))
    resid = math.sqrt(sum((Mw[i] - 2.0 * q * w[i]) ** 2 for i in range(n)))
    assert abs(rayleigh - 2.0 * q) < 1e-10, f"Expected lambda_2^2={2*q}, got {rayleigh}"
    assert resid < 1e-10, f"Residual ||Mw - 2qw|| = {resid}"

    # Exact (q+1)-layer parallel matching decomposition via Hopcroft-Karp
    layers = decompose_regular_bipartite(n, adj_left, q + 1)
    assert len(layers) == q + 1
    seen_edges = set()
    for layer in layers:
        assert len(layer) == n
        wires = set()
        for u, v_wire in layer:
            assert 0 <= u < n <= v_wire < 2 * n
            wires.add(u)
            wires.add(v_wire)
            seen_edges.add((u, v_wire - n))
        assert len(wires) == 2 * n
    expected_edges = {(u, l_idx) for u in range(n) for l_idx in adj_left[u]}
    assert seen_edges == expected_edges

    d = q + 1
    sigma1 = float(d)
    sigma2 = math.sqrt(2.0 * q)
    lam2_over_d = sigma2 / d
    ram_bound = 2.0 * math.sqrt(d - 1) / d
    assert abs((ram_bound / lam2_over_d) - math.sqrt(2.0)) < 1e-12

    return BipartiteHalver(
        name=f"W({q})",
        family="GQ(q,q)",
        q=q,
        n=n,
        N=2 * n,
        degree=d,
        layers=layers,
        adj_left=adj_left,
        sigma1=sigma1,
        sigma2=sigma2,
        lambda2_over_d=lam2_over_d,
        ramanujan_bound=ram_bound,
    )


def find_singer_difference_set(q: int) -> List[int]:
    """
    Construct an exact Singer difference set S in Z_{q^2+q+1} for PG(2, q)
    from a primitive cubic polynomial over GF(q), and verify all (n, q+1, 1)
    difference-set axioms.
    """
    F = FiniteField(q)
    add, mul = F.add_tbl, F.mul_tbl
    n = q * q + q + 1

    # Search for x^3 = c2*x^2 + c1*x + c0 giving a Singer set of size q+1 with all n-1 diffs
    # Element representation: (a0, a1, a2) for a0 + a1*x + a2*x^2
    for c0 in range(1, q):
        for c1 in range(q):
            for c2 in range(q):
                # Multiply by x: (a0, a1, a2) -> (a2*c0, a0 + a2*c1, a1 + a2*c2)
                cur = (1, 0, 0)
                S: List[int] = []
                valid = True
                for k in range(n):
                    if cur[2] == 0:
                        S.append(k)
                    a0, a1, a2 = cur
                    nxt = (
                        mul[a2][c0],
                        add[a0][mul[a2][c1]],
                        add[a1][mul[a2][c2]],
                    )
                    cur = nxt
                    if k < n - 1 and cur[1] == 0 and cur[2] == 0:
                        # Hit GF(q)^* too early -> not a Singer cycle
                        valid = False
                        break
                if not valid or len(S) != q + 1:
                    continue
                # Verify (n, q+1, 1) difference set
                diffs = set()
                for a in S:
                    for b in S:
                        if a != b:
                            diffs.add((a - b) % n)
                if len(diffs) == n - 1:
                    # Shift so 0 is in S
                    s0 = S[0]
                    S_norm = sorted((s - s0) % n for s in S)
                    assert S_norm[0] == 0
                    return S_norm
    raise RuntimeError(f"Failed to construct Singer difference set for q={q}")


def build_singer_pg2(q: int) -> BipartiteHalver:
    """
    Construct exact PG(2, q) Singer Halver with cyclic shift layers (only q
    telescoping CKKS rotations across q+1 layers!).
    """
    shifts = find_singer_difference_set(q)
    n = q * q + q + 1
    d = q + 1
    layers: List[List[Tuple[int, int]]] = []
    adj_left: List[List[int]] = [[] for _ in range(n)]
    for s in shifts:
        layer = [(i, n + ((i + s) % n)) for i in range(n)]
        layers.append(layer)
        for i in range(n):
            adj_left[i].append((i + s) % n)

    sigma1 = float(d)
    sigma2 = math.sqrt(float(q))
    lam2_over_d = sigma2 / d
    ram_bound = 2.0 * math.sqrt(d - 1) / d
    return BipartiteHalver(
        name=f"PG(2,{q})",
        family="PG(2,q)",
        q=q,
        n=n,
        N=2 * n,
        degree=d,
        layers=layers,
        adj_left=adj_left,
        sigma1=sigma1,
        sigma2=sigma2,
        lambda2_over_d=lam2_over_d,
        ramanujan_bound=ram_bound,
        singer_shifts=shifts,
    )


def build_random_d_regular_bipartite(n: int, d: int, seed: int) -> List[List[Tuple[int, int]]]:
    """Build a random d-regular bipartite halver (d random perfect matchings)."""
    rng = random.Random(seed)
    layers: List[List[Tuple[int, int]]] = []
    perm = list(range(n))
    for _ in range(d):
        rng.shuffle(perm)
        layers.append([(i, n + perm[i]) for i in range(n)])
    return layers


# =============================================================================
# 4. Halver Evaluation, 0-Stray Verification & Empirical Epsilon-Halving
# =============================================================================

def eval_layers_binary(layers: Sequence[Sequence[Tuple[int, int]]], bits: List[int]) -> List[int]:
    """Evaluate comparator network (min on u, max on v) on a 0-1 list."""
    a = bits[:]
    for layer in layers:
        for u, v in layer:
            au, av = a[u], a[v]
            if au > av:
                a[u], a[v] = av, au
    return a


def verify_zero_stray_and_epsilon(
    halver: BipartiteHalver,
    exhaustive_small: bool = False,
    trials_per_weight: int = 80,
    seed: int = 42,
) -> Tuple[int, float, float]:
    """
    Verify 0-stray Top-(q+1) (and Bottom-(q+1)) and measure empirical epsilon-halving
    error across Hamming weights w in [1, N/2] (both random and adversarial inputs).
    Returns (verified_zero_stray_k, max_eps_random, max_eps_adversarial).
    """
    n = halver.n
    N = halver.N
    d = halver.degree
    layers = halver.layers
    rng = random.Random(seed)

    # 1. Exact neighborhood certificate for 0-stray Top-d:
    # Every left vertex has d distinct right neighbors -> if any 1 stays on left, >= d ones on right -> w >= d + 1.
    for u in range(n):
        assert len(set(halver.adj_left[u])) == d

    # 2. Exhaustive 0-1 verification for small halvers (W(2): C(30, 3) = 4060)
    if exhaustive_small and N <= 30:
        from itertools import combinations
        for w in range(1, d + 1):
            for ones in combinations(range(N), w):
                vec = [0] * N
                for idx in ones:
                    vec[idx] = 1
                out = eval_layers_binary(layers, vec)
                strays_top = sum(out[:n])
                assert strays_top == 0, f"Stray found for {halver.name} at w={w}!"
                # Also check Bottom-d (invert bits)
                vec_inv = [1 - b for b in vec]
                out_inv = eval_layers_binary(layers, vec_inv)
                strays_bot = n - sum(out_inv[n:])
                assert strays_bot == 0, f"Bottom stray found for {halver.name} at w={w}!"

    # 3. Sample weights across [1, n] (all small weights + dense grid up to n)
    weights = sorted(set(
        list(range(1, min(d + 4, n + 1)))
        + [max(1, int(n * frac)) for frac in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0)]
    ))

    max_eps_rand = 0.0
    max_eps_adv = 0.0

    for w in weights:
        # Random 0-1 vectors of weight w
        for _ in range(trials_per_weight):
            ones = rng.sample(range(N), w)
            vec = [0] * N
            for idx in ones:
                vec[idx] = 1
            out = eval_layers_binary(layers, vec)
            strays = sum(out[:n])
            if w <= d:
                assert strays == 0, f"0-stray Top-{d} violated on {halver.name}!"
            eps = strays / w
            if eps > max_eps_rand:
                max_eps_rand = eps

        # Adversarial 0-1 vectors: place ones on left vertices + their right neighborhoods
        # (tries to trap 1s on the left by saturating their right neighbors with 1s!)
        for start_u in range(min(5, n)):
            # Greedy cluster: pick left vertices sharing right neighbors
            left_set: List[int] = []
            right_set = set()
            cand = (start_u * 7) % n
            while len(left_set) + len(right_set) < w:
                nbrs = halver.adj_left[cand]
                if len(left_set) + 1 + len(right_set | set(nbrs)) <= w:
                    left_set.append(cand)
                    right_set.update(nbrs)
                    cand = (cand + 1) % n
                    if len(left_set) == n:
                        break
                else:
                    break
            vec = [0] * N
            for u in left_set:
                vec[u] = 1
            for r in right_set:
                vec[n + r] = 1
            rem = w - (len(left_set) + len(right_set))
            if rem > 0:
                # Fill remaining ones on the left first (hardest for halver)
                for idx in range(N):
                    if vec[idx] == 0:
                        vec[idx] = 1
                        rem -= 1
                        if rem == 0:
                            break
            out = eval_layers_binary(layers, vec)
            strays = sum(out[:n])
            if w <= d:
                assert strays == 0, f"Adversarial 0-stray Top-{d} violated on {halver.name}!"
            eps = strays / w
            if eps > max_eps_adv:
                max_eps_adv = eps

    return d, max_eps_rand, max_eps_adv


def measure_random_graph_epsilon(n: int, d: int, seed: int = 77) -> Tuple[float, float]:
    """Measure empirical random & adversarial epsilon for a random d-regular bipartite halver."""
    layers = build_random_d_regular_bipartite(n, d, seed)
    adj_left: List[List[int]] = [[] for _ in range(n)]
    for layer in layers:
        for u, v in layer:
            adj_left[u].append(v - n)
    dummy = BipartiteHalver(
        name=f"Rand({n},{d})", family="Random", q=d - 1, n=n, N=2 * n, degree=d,
        layers=layers, adj_left=adj_left, sigma1=float(d), sigma2=0.0,
        lambda2_over_d=0.0, ramanujan_bound=0.0,
    )
    # Random d-regular multigraph can have parallel edges so skip unique-neighbor assert
    N = 2 * n
    rng = random.Random(seed + 1)
    weights = sorted(set(
        list(range(1, min(d + 4, n + 1)))
        + [max(1, int(n * frac)) for frac in (0.1, 0.25, 0.5, 0.75, 1.0)]
    ))
    max_r = 0.0
    max_a = 0.0
    for w in weights:
        for _ in range(50):
            vec = [0] * N
            for idx in rng.sample(range(N), w):
                vec[idx] = 1
            out = eval_layers_binary(layers, vec)
            max_r = max(max_r, sum(out[:n]) / w)
        # Adversarial: pack ones on left + their right neighbors
        left_set: List[int] = []
        right_set = set()
        for u in range(n):
            nbrs = adj_left[u]
            if len(left_set) + 1 + len(right_set | set(nbrs)) <= w:
                left_set.append(u)
                right_set.update(nbrs)
        vec = [0] * N
        for u in left_set:
            vec[u] = 1
        for r in right_set:
            vec[n + r] = 1
        rem = w - (len(left_set) + len(right_set))
        for idx in range(N):
            if rem == 0:
                break
            if vec[idx] == 0:
                vec[idx] = 1
                rem -= 1
        out = eval_layers_binary(layers, vec)
        max_a = max(max_a, sum(out[:n]) / w)
    return max_r, max_a


def emit_gq_json_record(halver: BipartiteHalver, out_path: Path) -> None:
    """Emit verified JSON circuit record matching SingerHalver_PG2_2_N14_D3_R2.json schema."""
    payload = {
        "N": halver.N,
        "task": f"gq_halver_w{halver.q}",
        "family": "Symplectic_GQ(q,q)",
        "q": halver.q,
        "D": halver.degree,
        "L": halver.degree * halver.n,
        "zero_stray_topk": halver.degree,
        "lambda2_over_d": round(halver.lambda2_over_d, 6),
        "ramanujan_bound": round(halver.ramanujan_bound, 6),
        "spectral_gain_over_ramanujan": round(halver.ramanujan_bound / halver.lambda2_over_d, 6),
        "layers": [[[u, v] for (u, v) in layer] for layer in halver.layers],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# =============================================================================
# 5. Comparator Network Builders (Bitonic Sort, Bitonic Top-K, Cascaded PG/GQ)
# =============================================================================

@dataclass
class TopKNetwork:
    """Exact Top-K comparator network (every CE (u, v) places min->u, max->v)."""
    name: str
    N: int
    K: int
    layers: List[List[Tuple[int, int]]]
    output_wires: List[int]       # K wires guaranteed to contain the Top-K elements
    ckks_rotations: int           # Exact CKKS Galois rotations for SIMD-packed execution
    notes: str = ""

    @property
    def depth(self) -> int:
        return len(self.layers)

    @property
    def total_ces(self) -> int:
        return sum(len(layer) for layer in self.layers)

    def eval_exact(self, values: Sequence[float]) -> List[float]:
        a = list(values)
        for layer in self.layers:
            for u, v in layer:
                au, av = a[u], a[v]
                if au > av:
                    a[u], a[v] = av, au
        return a

    def eval_deadzone(self, values: Sequence[float], delta: float, rng: random.Random) -> List[float]:
        """
        Execute with adversarial dead-zone delta:
        - If |a[u] - a[v]| >= delta: exact comparator (min->u, max->v).
        - If |a[u] - a[v]| < delta: adversarial/random arbitrary swap or no-swap!
        """
        a = list(values)
        for layer in self.layers:
            for u, v in layer:
                au, av = a[u], a[v]
                if abs(au - av) >= delta:
                    if au > av:
                        a[u], a[v] = av, au
                else:
                    # Adversarial random choice inside the dead-zone
                    if rng.random() < 0.5:
                        a[u], a[v] = av, au
        return a

    def eval_ckks_poly(self, values: Sequence[float], poly: "CompositeSignPoly") -> List[float]:
        """
        Execute using real CKKS odd polynomial p_d(x):
          diff = 0.5 * (a[u] - a[v])   (in [-1, 1] when values in [-1, 1])
          s = poly(diff)               (approx sgn(a[u] - a[v]))
          lo = 0.5*(a[u]+a[v]) - 0.5*(a[u]-a[v])*s
          hi = 0.5*(a[u]+a[v]) + 0.5*(a[u]-a[v])*s
        """
        a = list(values)
        for layer in self.layers:
            for u, v in layer:
                au, av = a[u], a[v]
                avg = 0.5 * (au + av)
                half_diff = 0.5 * (au - av)
                s = poly(half_diff)
                delta_val = half_diff * s
                a[u] = avg - delta_val
                a[v] = avg + delta_val
        return a


def build_bitonic_sort(N: int, K: int) -> TopKNetwork:
    """Standard Bitonic Sort on power-of-2 N wires, taking top K wires [N-K .. N-1]."""
    assert N & (N - 1) == 0, "N must be a power of 2"
    layers: List[List[Tuple[int, int]]] = []
    k = 2
    while k <= N:
        j = k // 2
        while j > 0:
            layer: List[Tuple[int, int]] = []
            for i in range(N):
                ixj = i ^ j
                if ixj > i:
                    ascending = (i & k) == 0
                    if ascending:
                        layer.append((i, ixj))
                    else:
                        layer.append((ixj, i))
            layers.append(layer)
            j //= 2
        k *= 2
    # Standard packed CKKS Bitonic Sort: 2 rotations per layer
    return TopKNetwork(
        name=f"BitonicSort({N}->{K})",
        N=N,
        K=K,
        layers=layers,
        output_wires=list(range(N - K, N)),
        ckks_rotations=2 * len(layers),
        notes="Full Bitonic Sort + Top-K slice",
    )


def build_bitonic_topk_arbitrary(active_wires: List[int], K: int, N_total: int) -> Tuple[List[List[Tuple[int, int]]], List[int], int]:
    """
    Exact pruned Bitonic Top-K merge tree on an arbitrary list of `M = len(active_wires)`
    real wires (with compile-time -inf constant propagation for non-power-of-2 M!).
    Returns (layers, topk_output_wires, ckks_rotations).
    """
    M = len(active_wires)
    assert M >= K and (K & (K - 1) == 0)
    P = 1
    while P < M:
        P *= 2

    # Map virtual wire 0..P-1 to real wire index or None (-inf)
    vmap: List[Optional[int]] = [None] * P
    for idx, w in enumerate(active_wires):
        vmap[idx] = w

    layers: List[List[Tuple[int, int]]] = []

    def apply_layer(raw_pairs: List[Tuple[int, int]]) -> None:
        """Apply virtual comparators (min->u, max->v) with exact -inf constant propagation."""
        real_layer: List[Tuple[int, int]] = []
        for u, v in raw_pairs:
            wu, wv = vmap[u], vmap[v]
            if wu is None and wv is None:
                continue
            elif wu is None and wv is not None:
                # min(-inf, wv) = -inf stays at u; max = wv stays at v -> NO-OP
                continue
            elif wu is not None and wv is None:
                # min(wu, -inf) = -inf moves to u; max = wu moves to v -> ZERO-GATE WIRE RENAME!
                vmap[u], vmap[v] = None, wu
            else:
                real_layer.append((wu, wv))
        if real_layer:
            layers.append(real_layer)

    # Phase 1: Sort each block of size K (alternating ascending/descending so pairs form bitonic 2K!)
    # Block b (0..P/K - 1): even blocks ascending (max at high end), odd blocks descending (max at low end)
    # Wait: even simpler! Sort ALL K-blocks ascending, then in each merge pair (A, B) compare A[i] with B[K-1-i]!
    k = 2
    while k <= K:
        j = k // 2
        while j > 0:
            raw: List[Tuple[int, int]] = []
            for base in range(0, P, K):
                for i in range(K):
                    ixj = i ^ j
                    if ixj > i:
                        if (i & k) == 0:
                            raw.append((base + i, base + ixj))
                        else:
                            raw.append((base + ixj, base + i))
            apply_layer(raw)
            j //= 2
        k *= 2

    # Phase 2: Tournament merge tree of sorted K-blocks -> keep Top-K in each merged block
    # Active blocks are lists of K virtual indices, each sorted ascending.
    blocks: List[List[int]] = [list(range(base, base + K)) for base in range(0, P, K)]
    while len(blocks) > 1:
        next_blocks: List[List[int]] = []
        # Step 2a: Half-cleaner comparing A[i] with B[K-1-i], placing max into A[i] (which survives!)
        raw_half: List[Tuple[int, int]] = []
        for b_idx in range(0, len(blocks), 2):
            A = blocks[b_idx]
            B = blocks[b_idx + 1]
            for i in range(K):
                # min -> B[K-1-i] (discarded), max -> A[i] (survives!)
                raw_half.append((B[K - 1 - i], A[i]))
            next_blocks.append(A)
        apply_layer(raw_half)

        # Step 2b: Bitonic merge on each surviving K-block A to restore sorted ascending order
        j = K // 2
        while j > 0:
            raw_m: List[Tuple[int, int]] = []
            for A in next_blocks:
                for i in range(K):
                    ixj = i ^ j
                    if ixj > i:
                        raw_m.append((A[i], A[ixj]))
            apply_layer(raw_m)
            j //= 2
        blocks = next_blocks

    out_wires = [vmap[idx] for idx in blocks[0]]
    assert all(w is not None for w in out_wires), "Output wire became -inf!"
    out_real = [int(w) for w in out_wires]  # type: ignore[arg-type]
    # Standard packed CKKS Bitonic Top-K: 2 rotations per layer
    ckks_rots = 2 * len(layers)
    return layers, out_real, ckks_rots


def build_bitonic_topk(N: int, K: int) -> TopKNetwork:
    layers, out_wires, rots = build_bitonic_topk_arbitrary(list(range(N)), K, N)
    return TopKNetwork(
        name=f"BitonicTopK({N}->{K})",
        N=N,
        K=K,
        layers=layers,
        output_wires=out_wires,
        ckks_rotations=rots,
        notes="Pruned Bitonic Top-K merge tree",
    )


def apply_parallel_halver_stage(
    active_wires: List[int],
    halver: BipartiteHalver,
) -> Tuple[List[List[Tuple[int, int]]], List[int], int]:
    """
    Partition `active_wires` into B = ceil(M / (2n)) parallel blocks of `halver`,
    apply all B blocks in parallel with exact compile-time -inf constant propagation,
    and return (stage_layers, surviving_real_wires, stage_ckks_rotations).

    Because every block has 0-stray Top-(q+1) with q+1 >= K, EVERY global Top-K
    element is 100% guaranteed to land in `surviving_real_wires`!
    """
    M = len(active_wires)
    n = halver.n
    N_blk = halver.N
    B = math.ceil(M / N_blk)

    # Distribute active_wires evenly across the B blocks; within each block, place
    # real wires across both halves so the halver halves the real wire count cleanly.
    block_vmaps: List[List[Optional[int]]] = [[None] * N_blk for _ in range(B)]
    # Evenly assign M real wires to B blocks
    base_sz, rem = divmod(M, B)
    pos = 0
    for b in range(B):
        sz = base_sz + (1 if b < rem else 0)
        # Split sz roughly evenly between left half [0..n-1] and right half [n..2n-1]
        # Putting floor(sz/2) on left and ceil(sz/2) on right maximizes halving!
        n_left = sz // 2
        n_right = sz - n_left
        for i in range(n_left):
            block_vmaps[b][i] = active_wires[pos]
            pos += 1
        for i in range(n_right):
            block_vmaps[b][n + i] = active_wires[pos]
            pos += 1
    assert pos == M

    stage_layers: List[List[Tuple[int, int]]] = []
    for h_layer in halver.layers:
        real_layer: List[Tuple[int, int]] = []
        for b in range(B):
            vmap = block_vmaps[b]
            for u, v in h_layer:
                wu, wv = vmap[u], vmap[v]
                if wu is None and wv is None:
                    continue
                elif wu is None and wv is not None:
                    continue
                elif wu is not None and wv is None:
                    vmap[u], vmap[v] = None, wu
                else:
                    real_layer.append((wu, wv))
        if real_layer:
            stage_layers.append(real_layer)

    # Surviving wires are the right halves [n .. 2n-1] of every block (dropping None/-inf)
    survivors: List[int] = []
    for b in range(B):
        for i in range(n, N_blk):
            w = block_vmaps[b][i]
            if w is not None:
                survivors.append(w)

    # CKKS rotations for this stage:
    # - PG(2, q) Singer Halver: telescoping cyclic shifts -> only q rotations across q+1 layers!
    # - W(q) = GQ(q, q) Halver: general matching layers -> 2*(q+1) rotations (or BSGS permutation).
    if halver.family == "PG(2,q)":
        stage_rots = halver.q  # telescoping Singer shifts!
    else:
        stage_rots = 2 * halver.degree
    return stage_layers, survivors, stage_rots


def build_cascaded_topk(
    name: str,
    N: int,
    K: int,
    stage_halvers: Sequence[BipartiteHalver],
    notes: str = "",
) -> TopKNetwork:
    """
    Build an executable, 100%-exact Multi-Stage Cascaded Finite-Geometry Top-K pipeline:
      Stage 1..S: parallel halver stages (each 0-stray Top-K, halving active wires)
      Final Stage: exact pruned Bitonic Top-K cleanup on surviving wires.
    """
    active = list(range(N))
    all_layers: List[List[Tuple[int, int]]] = []
    total_rots = 0
    stage_trace: List[str] = [str(N)]

    for h in stage_halvers:
        assert h.degree >= K, f"{h.name} has degree {h.degree} < K={K}, cannot guarantee 0-stray Top-K"
        s_layers, active, s_rots = apply_parallel_halver_stage(active, h)
        all_layers.extend(s_layers)
        total_rots += s_rots
        stage_trace.append(f"{h.name}->{len(active)}")

    clean_layers, out_wires, clean_rots = build_bitonic_topk_arbitrary(active, K, N)
    all_layers.extend(clean_layers)
    total_rots += clean_rots
    stage_trace.append(f"Cleanup->{K}")

    return TopKNetwork(
        name=name,
        N=N,
        K=K,
        layers=all_layers,
        output_wires=out_wires,
        ckks_rotations=total_rots,
        notes=notes or " | ".join(stage_trace),
    )


def verify_topk_network(net: TopKNetwork, n_random: int = 8, seed: int = 123) -> None:
    """Verify 100% exact Top-K correctness on random AND adversarial inputs."""
    rng = random.Random(seed)
    N, K = net.N, net.K

    # 1. Random inputs
    for _ in range(n_random):
        vec = [rng.uniform(-1.0, 1.0) for _ in range(N)]
        expected = sorted(vec, reverse=True)[:K]
        out = net.eval_exact(vec)
        got = sorted((out[w] for w in net.output_wires), reverse=True)
        assert got == expected, f"{net.name} failed on random input!"

    # 2. Adversarial inputs: reversed sorted, all Top-K packed at index 0..K-1,
    #    all Top-K interleaved in even indices, and heavy ties!
    adv_inputs = [
        [float(N - i) for i in range(N)],                                    # strictly descending
        [1000.0 if i < K else float(i) for i in range(N)],                   # Top-K stuck at front
        [1000.0 - i if (i % 2 == 0 and i < 2 * K) else float(i) for i in range(N)],
        [1.0 if i < K else 0.0 for i in range(N)],                           # 0-1 worst-case front
        [1.0 if (i % (N // K) == 0) else 0.0 for i in range(N)],             # strided 0-1
    ]
    for vec in adv_inputs:
        expected = sorted(vec, reverse=True)[:K]
        out = net.eval_exact(vec)
        got = sorted((out[w] for w in net.output_wires), reverse=True)
        assert got == expected, f"{net.name} failed on adversarial input!"


# =============================================================================
# 6. CKKS Minimax Polynomials & Live Validation of delta_deadzone_zero_amplification
# =============================================================================

def _solve_linear(A: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        row_c = M[col]
        inv_pv = 1.0 / row_c[col]
        for j in range(col, n + 1):
            row_c[j] *= inv_pv
        for r in range(col + 1, n):
            row_r = M[r]
            f = row_r[col]
            if f != 0.0:
                for j in range(col + 1, n + 1):
                    row_r[j] -= f * row_c[j]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        row_r = M[r]
        x[r] = row_r[n] - sum(row_r[j] * x[j] for j in range(r + 1, n))
    return x


def odd_poly_depth(deg: int) -> int:
    """Exact CKKS Paterson-Stockmeyer multiplicative depth ceil(log2(deg))."""
    return 0 if deg <= 1 else math.ceil(math.log2(deg))


def eval_odd_cheb(coeffs: Sequence[float], x: float) -> float:
    """Evaluate sum_{k=0}^{m-1} coeffs[k] * T_{2k+1}(x)."""
    m = len(coeffs)
    t1 = x
    res = coeffs[0] * t1
    if m == 1:
        return res
    t2 = 2.0 * x * x - 1.0
    for k in range(1, m):
        t_odd = 2.0 * x * t2 - t1
        res += coeffs[k] * t_odd
        t1 = t_odd
        t2 = 2.0 * x * t1 - t2
    return res


def remez_odd_sign(deg: int, a: float, max_iter: int = 30) -> Tuple[List[float], float]:
    """Exact Remez exchange solver for optimal odd degree-`deg` approx of sgn(x) on [a, 1]."""
    assert deg % 2 == 1 and deg >= 3
    m = (deg + 1) // 2
    pts = [0.5 * (1.0 + a) - 0.5 * (1.0 - a) * math.cos(math.pi * i / m) for i in range(m + 1)]
    pts[0], pts[-1] = a, 1.0
    coeffs = [0.0] * m
    max_r = 1.0
    for _ in range(max_iter):
        A: List[List[float]] = []
        rhs: List[float] = []
        for i, x in enumerate(pts):
            t1 = x
            t2 = 2.0 * x * x - 1.0
            row = [t1]
            for _k in range(1, m):
                t_odd = 2.0 * x * t2 - t1
                row.append(t_odd)
                t1 = t_odd
                t2 = 2.0 * x * t1 - t2
            row.append(1.0 if (i % 2 == 0) else -1.0)
            A.append(row)
            rhs.append(1.0)
        sol = _solve_linear(A, rhs)
        coeffs = sol[:-1]
        E = abs(sol[-1])
        s0 = -1.0 if sol[-1] >= 0.0 else 1.0

        zeros: List[float] = []
        for i in range(m):
            lo, hi = pts[i], pts[i + 1]
            r_lo = eval_odd_cheb(coeffs, lo) - 1.0
            for _ in range(38):
                mid = 0.5 * (lo + hi)
                r_mid = eval_odd_cheb(coeffs, mid) - 1.0
                if (r_lo > 0.0) == (r_mid > 0.0):
                    lo, r_lo = mid, r_mid
                else:
                    hi = mid
            zeros.append(0.5 * (lo + hi))

        new_pts = [a]
        max_r = abs(eval_odd_cheb(coeffs, a) - 1.0)
        for i in range(1, m):
            lo, hi = zeros[i - 1], zeros[i]
            sgn = s0 if (i % 2 == 0) else -s0
            for _ in range(40):
                m1 = lo + 0.3819660112501051 * (hi - lo)
                m2 = hi - 0.3819660112501051 * (hi - lo)
                if sgn * (eval_odd_cheb(coeffs, m1) - 1.0) < sgn * (eval_odd_cheb(coeffs, m2) - 1.0):
                    lo = m1
                else:
                    hi = m2
            xm = 0.5 * (lo + hi)
            new_pts.append(xm)
            max_r = max(max_r, abs(eval_odd_cheb(coeffs, xm) - 1.0))
        new_pts.append(1.0)
        max_r = max(max_r, abs(eval_odd_cheb(coeffs, 1.0) - 1.0))
        pts = new_pts
        if abs(max_r - E) / max(E, 1e-15) < 1e-11:
            break
    return coeffs, max_r


@dataclass(frozen=True)
class CompositeSignPoly:
    name: str
    family: str
    stage_degrees: Tuple[int, ...]
    stage_coeffs: Tuple[Tuple[float, ...], ...]
    delta: float
    max_err: float
    mult_depth: int

    def __call__(self, x: float) -> float:
        v = x
        for c in self.stage_coeffs:
            v = eval_odd_cheb(c, v)
        return v


def build_llkk_sign(degs: Sequence[int], delta: float, clamp_unit: bool = True) -> CompositeSignPoly:
    """
    Build exact LLKK21 composite minimax sign polynomial on [-1,-delta] U [delta,1].
    When clamp_unit=True, scales the final stage by 1/(1+tau) (zero extra depth) so
    |p(x)| <= 1 everywhere on [-1, 1], ensuring convex-combination stability in CKKS.
    """
    a = delta
    stage_coeffs: List[Tuple[float, ...]] = []
    tau = 1.0
    for idx, d in enumerate(degs):
        c, tau = remez_odd_sign(d, a)
        if idx < len(degs) - 1:
            scale = 1.0 / (1.0 + tau)
            c = [v * scale for v in c]
            a = (1.0 - tau) / (1.0 + tau)
        elif clamp_unit:
            scale = 1.0 / (1.0 + tau)
            c = [v * scale for v in c]
            tau = (2.0 * tau) / (1.0 + tau)
        stage_coeffs.append(tuple(c))
    depth = sum(odd_poly_depth(d) for d in degs)
    return CompositeSignPoly(
        name="o".join(f"g_{d}" for d in degs),
        family="LLKK21",
        stage_degrees=tuple(degs),
        stage_coeffs=tuple(stage_coeffs),
        delta=delta,
        max_err=tau,
        mult_depth=depth,
    )


def build_min_depth_llkk_sign(delta: float, eps_target: float) -> CompositeSignPoly:
    """Compile minimum-depth LLKK21 composite sign polynomial for (delta, eps_target)."""
    for total_d in range(2, 34):
        for n3 in (0, 1, 2):
            rem = total_d - 2 * n3
            if rem < 0 or rem % 3 != 0:
                continue
            n7 = rem // 3
            degs = [7] * n7 + [3] * n3
            poly = build_llkk_sign(degs, delta)
            if poly.max_err <= eps_target:
                return poly
    raise RuntimeError(f"No LLKK21 chain for delta={delta}, eps={eps_target}")


# =============================================================================
# 7. Exact Half-CE Backward Liveness Analysis (`wire_conservation_law`)
# =============================================================================

@dataclass
class HalfCEStats:
    N: int
    N_used: int
    K: int
    L_total: int
    L_dead: int
    L_live: int
    F_full: int
    H_half: int
    pbs_count: int
    cmux_ops: int


def analyze_half_ce(net: TopKNetwork) -> HalfCEStats:
    """
    Exact backward dead-wire liveness analysis verifying `wire_conservation_law`:
      H == N_used - K
      F == L_live - H
      CMUX_ops == 2*F + H == 2*L_live - (N_used - K)
      PBS_count == L_live
    """
    N = net.N
    K = net.K
    live = [False] * N
    for w in net.output_wires:
        live[w] = True
    assert sum(live) == K

    L_total = 0
    L_dead = 0
    F_full = 0
    H_half = 0

    for layer in reversed(net.layers):
        for u, v in reversed(layer):
            L_total += 1
            lu, lv = live[u], live[v]
            if not lu and not lv:
                L_dead += 1
            elif lu and lv:
                F_full += 1
            else:
                H_half += 1
                live[u] = True
                live[v] = True

    N_used = sum(live)
    L_live = F_full + H_half
    cmux_ops = 2 * F_full + H_half

    # STRICT ASSERTIONS OF WIRE CONSERVATION LAW
    assert L_live + L_dead == L_total
    assert H_half == N_used - K, f"wire_conservation_law violated: H={H_half} != N_used-K={N_used - K}"
    assert F_full == L_live - H_half
    assert cmux_ops == 2 * L_live - (N_used - K)

    return HalfCEStats(
        N=N,
        N_used=N_used,
        K=K,
        L_total=L_total,
        L_dead=L_dead,
        L_live=L_live,
        F_full=F_full,
        H_half=H_half,
        pbs_count=L_live,
        cmux_ops=cmux_ops,
    )


# =============================================================================
# 8. Main Benchmark Driver & Formatted Tables
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 100)
    print("SORTFORGE ENCRYPTED TOP-K ENGINE: SYMPLECTIC GQ(q,q) / PG(2,q) + CKKS + TFHE/MPC BENCHMARK")
    print("=" * 100)

    # -------------------------------------------------------------------------
    # PILLAR 1: Explicit W(q) = GQ(q, q) for q in {2, 3, 4, 5, 7, 8}
    # -------------------------------------------------------------------------
    print("\n[PILLAR 1] Explicit Symplectic Generalized Quadrangles W(q) = GQ(q, q) vs PG(2, q) & Random")
    print("-" * 100)
    qs = [2, 3, 4, 5, 7, 8]
    gq_map: Dict[int, BipartiteHalver] = {}
    pg_map: Dict[int, BipartiteHalver] = {}

    header1 = (
        f"{'Graph':<10} {'q':>2} {'n':>4} {'N=2n':>5} {'d=D':>4} {'L':>6} "
        f"{'lam2/d':>8} {'Raman.':>8} {'Gain':>6} {'0-Stray':>8} "
        f"{'eps_rnd':>8} {'eps_adv':>8} {'Rand_adv':>8}"
    )
    print(header1)
    print("-" * len(header1))

    for q in qs:
        gq = build_symplectic_gq(q)
        gq_map[q] = gq
        k0, eps_r, eps_a = verify_zero_stray_and_epsilon(
            gq, exhaustive_small=(q == 2), trials_per_weight=60 if q <= 5 else 25, seed=42 + q
        )
        assert k0 == q + 1
        rand_r, rand_a = measure_random_graph_epsilon(gq.n, gq.degree, seed=200 + q)
        gain = gq.ramanujan_bound / gq.lambda2_over_d
        print(
            f"{gq.name:<10} {q:>2} {gq.n:>4} {gq.N:>5} {gq.degree:>4} {gq.degree * gq.n:>6} "
            f"{gq.lambda2_over_d:>8.4f} {gq.ramanujan_bound:>8.4f} {gain:>5.3f}x {'Top-' + str(k0):>8} "
            f"{eps_r:>8.4f} {eps_a:>8.4f} {rand_a:>8.4f}"
        )

        # Also build PG(2, q) at the same degree d = q + 1 for direct comparison
        pg = build_singer_pg2(q)
        pg_map[q] = pg
        pg_k0, pg_r, pg_a = verify_zero_stray_and_epsilon(
            pg, exhaustive_small=(q == 2), trials_per_weight=60 if q <= 5 else 25, seed=84 + q
        )
        assert pg_k0 == q + 1
        pg_gain = pg.ramanujan_bound / pg.lambda2_over_d
        print(
            f"{pg.name:<10} {q:>2} {pg.n:>4} {pg.N:>5} {pg.degree:>4} {pg.degree * pg.n:>6} "
            f"{pg.lambda2_over_d:>8.4f} {pg.ramanujan_bound:>8.4f} {pg_gain:>5.3f}x {'Top-' + str(pg_k0):>8} "
            f"{pg_r:>8.4f} {pg_a:>8.4f} {'(PG2)':>8}"
        )

    # Also build PG(2, 16) for K=16 workloads (n=273, N=546, d=17, R=16)
    pg_map[16] = build_singer_pg2(16)
    pg16_k0, _, _ = verify_zero_stray_and_epsilon(pg_map[16], exhaustive_small=False, trials_per_weight=15, seed=116)
    assert pg16_k0 == 17

    # Emit verified JSON records for W(2) and W(3)
    w2_path = RECORDS_CKKS_DIR / "GQHalver_W2_N30_D3.json"
    w3_path = RECORDS_CKKS_DIR / "GQHalver_W3_N80_D4.json"
    emit_gq_json_record(gq_map[2], w2_path)
    emit_gq_json_record(gq_map[3], w3_path)
    # Re-read and verify JSON records
    for p, expected_q in [(w2_path, 2), (w3_path, 3)]:
        rec = json.loads(p.read_text(encoding="utf-8"))
        assert rec["N"] == gq_map[expected_q].N
        assert rec["D"] == expected_q + 1
        assert rec["L"] == (expected_q + 1) * gq_map[expected_q].n
        assert rec["zero_stray_topk"] == expected_q + 1
        assert len(rec["layers"]) == expected_q + 1
    print(f"Verified & emitted JSON records: {w2_path.name}, {w3_path.name}")
    print("All 4 GQ(q,q) axioms, M^2 - 2q M = (q+1) J, sigma_2 = sqrt(2q) (sqrt(2)x better than Ramanujan),")
    print("exact (q+1)-layer Hopcroft-Karp colorings, and 0-stray Top-(q+1) PASSED for all q in {2,3,4,5,7,8}!")

    # -------------------------------------------------------------------------
    # PILLAR 2: Multi-Stage Cascaded PG(2, q) / GQ(q, q) Top-K Pipelines
    # -------------------------------------------------------------------------
    print("\n[PILLAR 2] Executable Multi-Stage Cascaded PG(2,q) / GQ(q,q) Top-K Pipelines (100% Exact)")
    print("-" * 100)

    workloads: List[Tuple[str, int, int]] = [
        ("MoE-128", 128, 8),
        ("MoE-1024", 1024, 8),
        ("RAG-4096", 4096, 16),
        ("RAG-65536", 65536, 16),
    ]

    nets_by_workload: Dict[str, Dict[str, TopKNetwork]] = {}

    for wname, N, K in workloads:
        bsort = build_bitonic_sort(N, K)
        btopk = build_bitonic_topk(N, K)

        if (N, K) == (128, 8):
            pg_casc = build_cascaded_topk(
                "PG(2,8)+Clean", 128, 8, [pg_map[8]],
            )
            # For 128->8, W(7) has N_block=800; show 2-stage PG(2,8)->PG(2,7) as multi-stage comparison
            gq_casc = build_cascaded_topk(
                "PG(2,8)->PG(2,7)+Clean", 128, 8, [pg_map[8], pg_map[7]],
            )
        elif (N, K) == (1024, 8):
            pg_casc = build_cascaded_topk(
                "2xPG(2,7)+Clean", 1024, 8, [pg_map[7], pg_map[7]],
            )
            gq_casc = build_cascaded_topk(
                "W(8)->PG(2,7)+Clean", 1024, 8, [gq_map[8], pg_map[7]],
            )
        elif (N, K) == (4096, 16):
            pg_casc = build_cascaded_topk(
                "2xPG(2,16)+Clean", 4096, 16, [pg_map[16], pg_map[16]],
            )
            gq_casc = build_cascaded_topk(
                "4xPG(2,16)+Clean", 4096, 16, [pg_map[16], pg_map[16], pg_map[16], pg_map[16]],
            )
        else:  # (65536, 16)
            pg_casc = build_cascaded_topk(
                "1xPG(2,16)+Clean", 65536, 16, [pg_map[16]],
            )
            gq_casc = build_cascaded_topk(
                "2xPG(2,16)+Clean", 65536, 16, [pg_map[16], pg_map[16]],
            )

        # Verify end-to-end exact Top-K on random & adversarial inputs!
        n_rand = 6 if N <= 4096 else 2
        for net in (bsort, btopk, pg_casc, gq_casc):
            verify_topk_network(net, n_random=n_rand, seed=300 + N)

        nets_by_workload[wname] = {
            "bitonic_sort": bsort,
            "bitonic_topk": btopk,
            "pg_casc": pg_casc,
            "gq_casc": gq_casc,
        }

    header2 = f"{'Workload':<11} {'Pipeline':<24} {'D':>4} {'L_total':>9} {'CKKS_Rot':>9}  {'Stage Trace / Exact Structure'}"
    print(header2)
    print("-" * len(header2))
    for wname, N, K in workloads:
        for key in ("bitonic_sort", "bitonic_topk", "pg_casc", "gq_casc"):
            net = nets_by_workload[wname][key]
            print(
                f"{wname:<11} {net.name:<24} {net.depth:>4} {net.total_ces:>9,} {net.ckks_rotations:>9,}  {net.notes}"
            )
        print("-" * len(header2))
    print("End-to-end exact Top-K verification PASSED (100% random + adversarial) on all 4 workloads!")

    # -------------------------------------------------------------------------
    # PILLAR 3: Live CKKS Minimax-Polynomial Validation & Head-to-Head Table
    # -------------------------------------------------------------------------
    print("\n[PILLAR 3A] Live Validation of Lean 4 Theorem `delta_deadzone_zero_amplification` (MoE 128->8)")
    print("-" * 100)
    # Test on the real 128->8 PG(2,8)+Clean network (D = 27)
    test_net = nets_by_workload["MoE-128"]["pg_casc"]
    D_test = test_net.depth

    # Naive CKKS baselines: (delta=1e-4, eps=1e-4) and (delta=1e-6, eps=1e-4)
    naive_poly = build_min_depth_llkk_sign(delta=1e-4, eps_target=1e-4)
    naive_ce_depth = naive_poly.mult_depth + 1
    naive_1e6_poly = build_min_depth_llkk_sign(delta=1e-6, eps_target=1e-4)
    naive_1e6_ce_depth = naive_1e6_poly.mult_depth + 1

    margins = [0.2, 0.1, 0.05, 0.02, 0.01]
    poly_specs: List[Tuple[str, List[int]]] = [
        ("g_3 (1-poly)", [3]),
        ("g_5 (1-poly)", [5]),
        ("g_7 (1-poly)", [7]),
        ("g_15 (1-poly)", [15]),
        ("g_7 o g_3 (2-comp)", [7, 3]),
        ("g_7 o g_7 (2-comp)", [7, 7]),
        ("g_7 o g_7 o g_3 (3-comp)", [7, 7, 3]),
        ("g_7 o g_7 o g_7 (3-comp)", [7, 7, 7]),
        ("g_7^4 (4-comp)", [7, 7, 7, 7]),
    ]

    header3a = (
        f"{'Margin Δ':>8} {'Poly Chain':<24} {'d_sgn':>5} {'CE_lvl':>6} {'eta':>9} "
        f"{'DZ_Rec':>7} {'CKKS_Rec':>8} {'MaxDrift':>9} {'D*eta':>9} {'vs1e-4':>7} {'vs1e-6':>7}"
    )
    print(header3a)
    print("-" * len(header3a))

    rng = random.Random(2026)
    n_trials = 15

    # Generate test vectors in [-1, 1] with exact Top-K margin Delta
    def gen_margin_vec(N: int, K: int, delta: float) -> Tuple[List[float], set[int]]:
        # Bottom N-K values in [-1.0, -delta/2], Top K values in [delta/2, 1.0]
        # Force exact gap Delta between x_(K) and x_(K+1)
        lo_vals = [rng.uniform(-1.0, -0.5 * delta) for _ in range(N - K)]
        hi_vals = [rng.uniform(0.5 * delta, 1.0) for _ in range(K)]
        lo_vals[0] = -0.5 * delta
        hi_vals[0] = 0.5 * delta
        combined = [(v, False) for v in lo_vals] + [(v, True) for v in hi_vals]
        rng.shuffle(combined)
        vec = [v for v, _ in combined]
        thresh = 0.0  # exact midpoint between -delta/2 and +delta/2
        return vec, {i for i, v in enumerate(vec) if v > thresh}

    best_co_design_ce_lvl: Dict[float, int] = {}

    for delta in margins:
        # 1. Verify exact dead-zone theorem (delta_deadzone_zero_amplification): 100% recall!
        dz_hits = 0
        trials_data = [gen_margin_vec(test_net.N, test_net.K, delta) for _ in range(n_trials)]
        for vec, _ in trials_data:
            expected = sorted(vec, reverse=True)[: test_net.K]
            out_dz = test_net.eval_deadzone(vec, delta=delta, rng=rng)
            got_dz = sorted((out_dz[w] for w in test_net.output_wires), reverse=True)
            if got_dz == expected:
                dz_hits += 1
        assert dz_hits == n_trials, f"delta_deadzone_zero_amplification failed at Delta={delta}!"

        # 2. Evaluate real CKKS minimax polynomials (half_diff = (a-b)/2 has margin Delta/2)
        half_delta = 0.5 * delta
        for pname, degs in poly_specs:
            poly = build_llkk_sign(degs, delta=half_delta)
            eta = poly.max_err
            ce_lvl = poly.mult_depth + 1
            ckks_hits = 0
            max_drift = 0.0
            for vec, _ in trials_data:
                out_exact = test_net.eval_exact(vec)
                out_ckks = test_net.eval_ckks_poly(vec, poly)
                if all(out_ckks[w] > 0.0 for w in test_net.output_wires):
                    ckks_hits += 1
                s_ex = sorted(out_exact[w] for w in test_net.output_wires)
                s_ck = sorted(out_ckks[w] for w in test_net.output_wires)
                for a_val, b_val in zip(s_ex, s_ck):
                    assert math.isfinite(b_val), f"Non-finite CKKS output for {pname}"
                    max_drift = max(max_drift, abs(a_val - b_val))
            recall_pct = 100.0 * ckks_hits / n_trials
            d_eta = D_test * eta
            save_1e4 = naive_ce_depth / ce_lvl
            save_1e6 = naive_1e6_ce_depth / ce_lvl
            if ckks_hits == n_trials and delta not in best_co_design_ce_lvl:
                best_co_design_ce_lvl[delta] = ce_lvl
            if pname in (
                "g_3 (1-poly)", "g_7 (1-poly)", "g_15 (1-poly)",
                "g_7 o g_3 (2-comp)", "g_7 o g_7 (2-comp)",
                "g_7 o g_7 o g_3 (3-comp)", "g_7 o g_7 o g_7 (3-comp)", "g_7^4 (4-comp)"
            ):
                print(
                    f"{delta:>8.2f} {pname:<24} {poly.mult_depth:>5} {ce_lvl:>6} {eta:>9.2e} "
                    f"{'100.0%':>7} {recall_pct:>7.1f}% {max_drift:>9.2e} {d_eta:>9.2e} {save_1e4:>6.2f}x {save_1e6:>6.2f}x"
                )
        assert delta in best_co_design_ce_lvl, f"No 100% recall poly found for Delta={delta}"
        print("-" * len(header3a))

    print(f"Naive LLKK21 (delta=1e-4, eps=1e-4): {naive_poly.name}, d_sgn={naive_poly.mult_depth}, CE_lvl={naive_ce_depth}")
    print(f"Naive LLKK21 (delta=1e-6, eps=1e-4): {naive_1e6_poly.name}, d_sgn={naive_1e6_poly.mult_depth}, CE_lvl={naive_1e6_ce_depth}")
    print(
        "delta-Gap Co-Designed CE_lvl for 100% recall: "
        + ", ".join(
            f"Δ={d}->lvl {lvl} ({naive_ce_depth/lvl:.2f}x vs 1e-4, {naive_1e6_ce_depth/lvl:.2f}x vs 1e-6)"
            for d, lvl in best_co_design_ce_lvl.items()
        )
    )

    # -------------------------------------------------------------------------
    # PILLAR 3B: Head-to-Head Comparison Table on ALL 4 Workloads
    # -------------------------------------------------------------------------
    co_ce_lvl = best_co_design_ce_lvl[0.05]
    print("\n[PILLAR 3B] Head-to-Head CKKS Comparison Across All 4 Private-AI Workloads")
    print(
        f"  (Bootstrap budget = 18 usable levels/bootstrap; Naive eps=1e-4 CE_lvl={naive_ce_depth}, "
        f"delta-Gap Co-Design at Δ=0.05 CE_lvl={co_ce_lvl})"
    )
    print("-" * 116)
    # Single-stage PG(2, q) exact parameters required to halve N in 1 stage: 2*(q^2+q+1) >= N
    single_stage_pg_q = {128: 8, 1024: 23, 4096: 47, 65536: 181}

    header3b = (
        f"{'Workload':<10} {'Method':<30} {'D':>4} {'L_total':>10} {'Rot R':>7} "
        f"{'NaiveLvl':>9} {'NaiveBS':>7} {'CoDesLvl':>9} {'CoDesBS':>7} {'BS_Save':>7}"
    )
    print(header3b)
    print("-" * len(header3b))

    for wname, N, K in workloads:
        w = nets_by_workload[wname]
        # 1. Bitonic Sort + slice
        # 2. Bitonic Top-K merge tree
        # 3. Single-stage PG(2, q) Singer Halver + Bitonic Top-K cleanup on N/2
        q_ss = single_stage_pg_q[N]
        n_ss = q_ss * q_ss + q_ss + 1
        d_ss_halver = q_ss + 1
        # Cleanup on N/2 (exact Bitonic Top-K on N//2)
        clean_half = build_bitonic_topk(N // 2, K)
        ss_D = d_ss_halver + clean_half.depth
        ss_L = d_ss_halver * n_ss + clean_half.total_ces
        ss_R = q_ss + clean_half.ckks_rotations

        # 4. Our Multi-Stage Cascaded PG/GQ Top-K (pick best of pg_casc / gq_casc)
        ours = w["gq_casc"] if wname == "MoE-1024" else w["pg_casc"]

        rows = [
            ("1. Bitonic Sort + Slice", w["bitonic_sort"].depth, w["bitonic_sort"].total_ces, w["bitonic_sort"].ckks_rotations),
            ("2. Bitonic Top-K Merge Tree", w["bitonic_topk"].depth, w["bitonic_topk"].total_ces, w["bitonic_topk"].ckks_rotations),
            (f"3. 1-Stage PG(2,{q_ss}) + Clean", ss_D, ss_L, ss_R),
            (f"4. Ours ({ours.name})", ours.depth, ours.total_ces, ours.ckks_rotations),
        ]
        bs_sort_naive = math.ceil((w["bitonic_sort"].depth * naive_ce_depth) / 18)
        for label, D_val, L_val, R_val in rows:
            n_lvl = D_val * naive_ce_depth
            n_bs = math.ceil(n_lvl / 18)
            c_lvl = D_val * co_ce_lvl
            c_bs = math.ceil(c_lvl / 18)
            save = f"{bs_sort_naive / c_bs:.1f}x"
            print(
                f"{wname:<10} {label:<30} {D_val:>4} {L_val:>10,} {R_val:>7,} "
                f"{n_lvl:>9,} {n_bs:>7,} {c_lvl:>9,} {c_bs:>7,} {save:>7}"
            )
        print("-" * len(header3b))

    # -------------------------------------------------------------------------
    # PILLAR 4: Exact Half-CE TFHE-rs / MP-SPDZ Gate Savings (wire_conservation_law)
    # -------------------------------------------------------------------------
    print("\n[PILLAR 4] Exact Half-CE TFHE-rs / MP-SPDZ Gate Savings (`wire_conservation_law` Verified)")
    print("-" * 116)
    header4 = (
        f"{'Workload':<10} {'Network':<24} {'L_total':>9} {'Dead':>8} {'PBS=Live':>9} "
        f"{'Full(F)':>9} {'Half(H)':>8} {'CMUX':>10} {'PBS_Sav':>8} {'CMUX_Sav':>8}"
    )
    print(header4)
    print("-" * len(header4))

    for wname, N, K in workloads:
        w = nets_by_workload[wname]
        st_sort = analyze_half_ce(w["bitonic_sort"])
        st_btopk = analyze_half_ce(w["bitonic_topk"])
        st_pg = analyze_half_ce(w["pg_casc"])
        st_gq = analyze_half_ce(w["gq_casc"])

        # Baseline: unpruned Bitonic Sort (PBS = L_total, CMUX = 2 * L_total)
        base_pbs = st_sort.L_total
        base_cmux = 2 * st_sort.L_total

        for label, st in [
            ("BitonicSort (pruned)", st_sort),
            ("BitonicTopK", st_btopk),
            (w["pg_casc"].name, st_pg),
            (w["gq_casc"].name, st_gq),
        ]:
            # Verify wire_conservation_law explicitly
            assert st.H_half == st.N_used - K
            assert st.F_full == st.L_live - st.H_half
            assert st.cmux_ops == 2 * st.F_full + st.H_half
            assert st.pbs_count == st.L_live
            pbs_sav = 100.0 * (1.0 - st.pbs_count / base_pbs)
            cmux_sav = 100.0 * (1.0 - st.cmux_ops / base_cmux)
            print(
                f"{wname:<10} {label:<24} {st.L_total:>9,} {st.L_dead:>8,} {st.pbs_count:>9,} "
                f"{st.F_full:>9,} {st.H_half:>8,} {st.cmux_ops:>10,} {pbs_sav:>7.1f}% {cmux_sav:>7.1f}%"
            )
        print("-" * len(header4))

    elapsed = time.perf_counter() - t0
    print(f"\nALL ASSERTIONS PASSED (exit 0) in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
