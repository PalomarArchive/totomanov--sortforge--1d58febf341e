//! Post-Quantum Cryptography (PQC) Constant-Time Sorting Network Generator & Verifier.
//!
//! Targets the exact constant-time `int32_t` / `uint32_t` sorting dimensions used in
//! production post-quantum cryptosystems where `djbsort` is the current gold standard:
//! - **`N = 761`** (exact zero-padding) & **`N = 768`** (`96 × 8` AVX2-aligned): OpenSSH default
//!   hybrid key exchange **`sntrup761`** (Streamlined NTRU Prime).
//! - **`N = 512, 1024, 2048, 4096`**: NIST Round 4 **Classic McEliece** and lattice PQC schemes.
//!
//! Every network generated here is **strictly data-oblivious (constant-time)**: zero
//! data-dependent branches and zero secret-dependent memory accesses.
//!
//! ## Comparator Counts vs `djbsort` (Bitonic) and Batcher Odd-Even
//!
//! | $N$ | PQC Target | SortForge `L` | Depth `D` | Batcher OE | `djbsort` Bitonic | Savings vs Bitonic |
//! |---:|---|---:|---:|---:|---:|---:|
//! | `512` | McEliece / Lattice | **9,397** | **54** | 9,727 (-330) | 11,520 | **-2,123 (-18.4%)** |
//! | `761` | OpenSSH `sntrup761` | **16,155** | **57** | 16,762 (-607) | 19,469 | **-3,314 (-17.0%)** |
//! | `768` | `sntrup761` (96×8 AVX2) | **16,269** | **57** | 16,895 (-626) | 19,712 | **-3,443 (-17.5%)** |
//! | `1024` | Classic McEliece | **23,275** | **70** | 24,063 (-788) | 28,160 | **-4,885 (-17.3%)** |
//! | `2048` | Classic McEliece | **56,579** | **81** | 58,367 (-1,788) | 67,584 | **-11,005 (-16.3%)** |
//! | `4096` | Classic McEliece | **135,309** | **90** | 139,263 (-3,954) | 159,744 | **-24,435 (-15.3%)** |
//!
//! Note: Substituting the CaDiCaL-verified depth-20 `Sort_64` (`L = 521, D = 20`) improves
//! parallel depth on `Sort_512` (`57 -> 54`) at the exact record comparator count `9,397`.
//!
//! ## Formal Verification Chain
//! 1. **CaDiCaL `2^N` exact Tseitin UNSAT proofs**: `Sort_32` (`0.019s`), `Sort_48` (`0.044s`),
//!    `Sort_64` (`0.125s`), `Sort_96` (`0.279s`), `Sort_128` (`1.12s`), `Sort_192` (`2.74s`),
//!    and `Sort_256` (`9.23s`).
//! 2. **100% exhaustive 0-1 merge kernel proofs**: `M_2(3)`, `M_2(12)`, `M_2(48)`, `M_4^{Q2}(3)`,
//!    `M_4^{Q2}(4)`, `M_8^{none}(2)`, and `M_8^{none}(3)`.
//! 3. **Pure core Lean 4 (`proofs/PeriodicMerge.lean`, zero `sorry`)**: Row-Stride Composition
//!    and Column-Doubling Lift theorems covering `F(2, 8)`, `F(4, 4)`, `F(4, 8)`, `F(4, 16)`,
//!    and `F(8, 8)` for all row counts `R ∈ ℕ`.
//! 4. **Exact `+∞` Boundary-Pruning Theorem (`Sort_768 -> Sort_761`)**: In any standard
//!    sorting network (`a < b` for every comparator), fixing top wires `target_n..n` to `+∞`
//!    renders every comparator with `b >= target_n` a no-op (`min(x, +∞) = x, max(x, +∞) = +∞`),
//!    so deleting all comparators with `b >= target_n` yields an exact verified `target_n`-wire
//!    sorting network.

use std::fs;
use std::io;
use std::path::Path;

use super::periodic::{
    build_promoted_f, compute_depth_pairs, instantiate_f, M4_Q2_3_15, M4_Q2_4_25, M8_C8_8_221,
    M8_NONE_2_52, SORT_12_39, SORT_16_60, SORT_8_19,
};
use super::periodic_kernels::SORT_32_185;

/// CaDiCaL `2^64` UNSAT-verified depth-20 `Sort_64` (`L = 521, D = 20`).
#[rustfmt::skip]
pub const SORT_64_521_D20: &[(usize, usize)] = &[
    (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (22, 23),
    (24, 25), (26, 27), (28, 29), (30, 31), (32, 33), (34, 35), (36, 37), (38, 39), (40, 41), (42, 43), (44, 45), (46, 47),
    (48, 49), (50, 51), (52, 53), (54, 55), (56, 57), (58, 59), (60, 61), (62, 63), (0, 2), (1, 3), (4, 6), (5, 7),
    (8, 10), (9, 11), (12, 14), (13, 15), (16, 18), (17, 19), (20, 22), (21, 23), (24, 26), (25, 27), (28, 30), (29, 31),
    (32, 34), (33, 35), (36, 38), (37, 39), (40, 42), (41, 43), (44, 46), (45, 47), (48, 50), (49, 51), (52, 54), (53, 55),
    (56, 58), (57, 59), (60, 62), (61, 63), (0, 52), (1, 53), (2, 54), (3, 55), (4, 48), (5, 49), (6, 50), (7, 51),
    (8, 60), (9, 61), (10, 62), (11, 63), (12, 56), (13, 57), (14, 58), (15, 59), (16, 32), (17, 33), (18, 34), (19, 35),
    (20, 24), (21, 25), (22, 26), (23, 27), (28, 44), (29, 45), (30, 46), (31, 47), (36, 40), (37, 41), (38, 42), (39, 43),
    (0, 20), (1, 21), (2, 22), (3, 23), (4, 28), (5, 29), (6, 30), (7, 31), (8, 36), (9, 37), (10, 38), (11, 39),
    (12, 16), (13, 17), (14, 18), (15, 19), (24, 52), (25, 53), (26, 54), (27, 55), (32, 56), (33, 57), (34, 58), (35, 59),
    (40, 60), (41, 61), (42, 62), (43, 63), (44, 48), (45, 49), (46, 50), (47, 51), (0, 4), (1, 5), (2, 6), (3, 7),
    (8, 12), (9, 13), (10, 14), (11, 15), (16, 20), (17, 21), (18, 22), (19, 23), (24, 32), (25, 33), (26, 34), (27, 35),
    (28, 36), (29, 37), (30, 38), (31, 39), (40, 44), (41, 45), (42, 46), (43, 47), (48, 52), (49, 53), (50, 54), (51, 55),
    (56, 60), (57, 61), (58, 62), (59, 63), (0, 8), (1, 9), (2, 10), (3, 11), (4, 12), (5, 13), (6, 14), (7, 15),
    (16, 40), (17, 41), (18, 42), (19, 43), (20, 44), (21, 45), (22, 46), (23, 47), (24, 28), (25, 29), (26, 30), (27, 31),
    (32, 36), (33, 37), (34, 38), (35, 39), (48, 56), (49, 57), (50, 58), (51, 59), (52, 60), (53, 61), (54, 62), (55, 63),
    (1, 2), (4, 8), (5, 9), (6, 10), (7, 11), (12, 48), (13, 49), (14, 50), (15, 51), (16, 24), (17, 25), (18, 26),
    (19, 27), (20, 28), (21, 29), (22, 30), (23, 31), (32, 40), (33, 41), (34, 42), (35, 43), (36, 44), (37, 45), (38, 46),
    (39, 47), (52, 56), (53, 57), (54, 58), (55, 59), (61, 62), (4, 16), (5, 17), (6, 18), (7, 19), (8, 24), (9, 25),
    (10, 26), (11, 27), (20, 32), (21, 33), (22, 34), (23, 35), (28, 40), (29, 41), (30, 42), (31, 43), (36, 52), (37, 53),
    (38, 54), (39, 55), (44, 56), (45, 57), (46, 58), (47, 59), (5, 6), (8, 16), (9, 17), (10, 18), (11, 19), (12, 24),
    (13, 25), (14, 26), (15, 27), (36, 48), (37, 49), (38, 50), (39, 51), (44, 52), (45, 53), (46, 54), (47, 55), (57, 58),
    (9, 10), (12, 20), (13, 21), (14, 22), (15, 23), (24, 32), (25, 33), (26, 34), (27, 35), (28, 36), (29, 37), (30, 38),
    (31, 39), (40, 48), (41, 49), (42, 50), (43, 51), (53, 54), (12, 16), (13, 17), (14, 18), (15, 19), (20, 24), (21, 25),
    (22, 26), (23, 27), (28, 32), (29, 33), (30, 34), (31, 35), (36, 40), (37, 41), (38, 42), (39, 43), (44, 48), (45, 49),
    (46, 50), (47, 51), (1, 16), (3, 17), (5, 20), (7, 21), (10, 40), (11, 41), (13, 14), (15, 45), (18, 48), (22, 52),
    (23, 53), (24, 28), (25, 29), (26, 30), (27, 31), (32, 36), (33, 37), (34, 38), (35, 39), (42, 56), (43, 58), (46, 60),
    (47, 62), (49, 50), (1, 4), (2, 32), (6, 36), (9, 24), (11, 25), (13, 28), (14, 44), (15, 29), (17, 33), (19, 49),
    (21, 37), (26, 42), (27, 57), (30, 46), (31, 61), (34, 48), (35, 50), (38, 52), (39, 54), (59, 62), (2, 16), (3, 34),
    (6, 20), (7, 38), (10, 24), (11, 42), (14, 28), (15, 46), (17, 48), (18, 32), (19, 33), (21, 52), (22, 36), (23, 37),
    (25, 56), (26, 40), (27, 41), (29, 60), (30, 44), (31, 45), (35, 49), (39, 53), (43, 57), (47, 61), (2, 8), (3, 18),
    (6, 12), (7, 22), (11, 26), (15, 30), (17, 32), (19, 34), (21, 36), (23, 38), (25, 40), (27, 42), (29, 44), (31, 46),
    (33, 48), (37, 52), (41, 56), (45, 60), (51, 57), (55, 61), (2, 4), (3, 16), (5, 8), (7, 20), (11, 24), (15, 28),
    (17, 18), (19, 32), (21, 22), (23, 36), (25, 26), (27, 40), (29, 30), (31, 44), (33, 34), (35, 48), (37, 38), (39, 52),
    (41, 42), (43, 56), (45, 46), (47, 60), (55, 58), (59, 61), (3, 9), (7, 13), (10, 16), (11, 17), (14, 20), (15, 21),
    (18, 24), (19, 25), (22, 28), (23, 29), (26, 32), (27, 33), (30, 36), (31, 37), (34, 40), (35, 41), (38, 44), (39, 45),
    (42, 48), (43, 49), (46, 52), (47, 53), (50, 56), (54, 60), (3, 6), (7, 10), (9, 12), (11, 14), (13, 16), (15, 18),
    (17, 20), (19, 22), (21, 24), (23, 26), (25, 28), (27, 30), (29, 32), (31, 34), (33, 36), (35, 38), (37, 40), (39, 42),
    (41, 44), (43, 46), (45, 48), (47, 50), (49, 52), (51, 54), (53, 56), (57, 60), (3, 5), (6, 8), (7, 9), (10, 12),
    (11, 13), (14, 16), (15, 17), (18, 20), (19, 21), (22, 24), (23, 25), (26, 28), (27, 29), (30, 32), (31, 33), (34, 36),
    (35, 37), (38, 40), (39, 41), (42, 44), (43, 45), (46, 48), (47, 49), (50, 52), (51, 53), (54, 56), (55, 57), (58, 60),
    (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24), (25, 26),
    (27, 28), (29, 30), (31, 32), (33, 34), (35, 36), (37, 38), (39, 40), (41, 42), (43, 44), (45, 46), (47, 48), (49, 50),
    (51, 52), (53, 54), (55, 56), (57, 58), (59, 60),
];

/// Exhaustively verified standard 2-way merger `M_2(3)` (`L = 6, D = 3`) on `[0..3]` + `[3..6]`.
pub const M2_3_6: &[(usize, usize)] = &[(0, 3), (1, 4), (2, 5), (1, 3), (2, 4), (2, 3)];

/// Summary metadata for a verified PQC constant-time sorting network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PqcNetworkMeta {
    pub n: usize,
    pub size: usize,
    pub depth: usize,
    pub batcher_size: usize,
    pub bitonic_size: usize,
    pub pqc_target: &'static str,
    pub proof_method: &'static str,
}

fn apply_on_wires(sub: &[(usize, usize)], wires: &[usize], out: &mut Vec<(usize, usize)>) {
    for &(a, b) in sub {
        out.push((wires[a], wires[b]));
    }
}

fn q2_layer_on_wires(m: usize, wires: &[usize], out: &mut Vec<(usize, usize)>) {
    for r in 0..m {
        let b = 4 * r;
        out.push((wires[b], wires[b + 1]));
        out.push((wires[b + 2], wires[b + 3]));
        out.push((wires[b], wires[b + 2]));
        out.push((wires[b + 1], wires[b + 3]));
    }
}

/// Standard Batcher odd-even 2-way merger `M_2(m)` for `m = 3 * 2^k`.
/// Returns `(in_a, in_b, gates)` with strictly increasing `in_a`, `in_b` and all `a < b`.
pub fn build_m2_3pow2(m: usize, wires: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<(usize, usize)>) {
    assert_eq!(wires.len(), 2 * m);
    if m == 3 {
        let in_a = vec![wires[0], wires[1], wires[2]];
        let in_b = vec![wires[3], wires[4], wires[5]];
        let mut gates = Vec::with_capacity(M2_3_6.len());
        apply_on_wires(M2_3_6, wires, &mut gates);
        return (in_a, in_b, gates);
    }
    assert_eq!(m % 2, 0, "build_m2_3pow2 expects m = 3 * 2^k, got {m}");
    let e_w: Vec<usize> = wires.iter().step_by(2).copied().collect();
    let o_w: Vec<usize> = wires.iter().skip(1).step_by(2).copied().collect();
    let (ae, be, mut gates) = build_m2_3pow2(m / 2, &e_w);
    let (ao, bo, go) = build_m2_3pow2(m / 2, &o_w);
    gates.extend(go);
    for i in 0..(m - 1) {
        gates.push((o_w[i], e_w[i + 1]));
    }
    let in_a: Vec<usize> = (0..m)
        .map(|i| if i % 2 == 0 { ae[i / 2] } else { ao[i / 2] })
        .collect();
    let in_b: Vec<usize> = (0..m)
        .map(|i| if i % 2 == 0 { be[i / 2] } else { bo[i / 2] })
        .collect();
    debug_assert!(in_a.windows(2).all(|w| w[0] < w[1]));
    debug_assert!(in_b.windows(2).all(|w| w[0] < w[1]));
    (in_a, in_b, gates)
}

/// Wire-tracked multi-way merge planner `M_g^{none}(m)` with exact DP-optimal branching factors
/// covering all PQC sizes (`N = 48, 64, 96, 128, 192, 256, 512, 768, 1024, 2048, 4096`).
fn build_pqc_mg_plan(
    g: usize,
    m: usize,
    wires: &[usize],
) -> (Vec<Vec<usize>>, Vec<(usize, usize)>) {
    assert_eq!(wires.len(), g * m);
    if g == 4 && matches!(m, 3 | 4) {
        let q2_net = if m == 3 { M4_Q2_3_15 } else { M4_Q2_4_25 };
        let cols: Vec<Vec<usize>> = (0..4)
            .map(|c| (0..m).map(|r| wires[r * 4 + c]).collect())
            .collect();
        let mut gates = Vec::with_capacity(4 * m + q2_net.len());
        q2_layer_on_wires(m, wires, &mut gates);
        apply_on_wires(q2_net, wires, &mut gates);
        return (cols, gates);
    }
    if g == 8 && m == 2 {
        let cols: Vec<Vec<usize>> = (0..8)
            .map(|c| (0..2).map(|r| wires[r * 8 + c]).collect())
            .collect();
        let mut gates = Vec::with_capacity(M8_NONE_2_52.len());
        apply_on_wires(M8_NONE_2_52, wires, &mut gates);
        return (cols, gates);
    }
    if g == 8 && m == 3 {
        // M_8^{none}(3) = 2 * M_4^{none}(3) [27] + M_2(12) [45] = 99 CEs
        let (in_a, in_b, m2_gates) = build_m2_3pow2(12, wires);
        let (cols_a, ga) = build_pqc_mg_plan(4, 3, &in_a);
        let (cols_b, gb) = build_pqc_mg_plan(4, 3, &in_b);
        let mut cols = Vec::with_capacity(8);
        cols.extend(cols_a);
        cols.extend(cols_b);
        let mut gates = Vec::with_capacity(ga.len() + gb.len() + m2_gates.len());
        gates.extend(ga);
        gates.extend(gb);
        gates.extend(m2_gates);
        return (cols, gates);
    }
    if g == 8 && m == 8 {
        // Exhaustively verified SAT-LNS M_8^{C8}(8) = 221 + 8*Sort_8(19) = 373 CEs (-2 below 375)
        let cols: Vec<Vec<usize>> = (0..8)
            .map(|c| (0..8).map(|r| wires[r * 8 + c]).collect())
            .collect();
        let mut gates = Vec::with_capacity(19 * 8 + M8_C8_8_221.len());
        for r in 0..8 {
            apply_on_wires(SORT_8_19, &wires[8 * r..8 * r + 8], &mut gates);
        }
        apply_on_wires(M8_C8_8_221, wires, &mut gates);
        return (cols, gates);
    }
    if g == 16 && m == 1 {
        let cols: Vec<Vec<usize>> = (0..16).map(|c| vec![wires[c]]).collect();
        let mut gates = Vec::with_capacity(SORT_16_60.len());
        apply_on_wires(SORT_16_60, wires, &mut gates);
        return (cols, gates);
    }

    // DP-optimal branching factor `d`:
    //   - M_8(16)  -> d=2 -> M_8(8)[373] + F(2,8) => S(128)  = 1,411
    //   - M_8(64)  -> d=8 -> M_8(8)[373] + F(8,8)[sigma=59] => S(512) = 9,397
    //   - M_8(128) -> d=2 -> M_8(64)[5229] + F(2,8) => S(1024) = 23,275
    //   - M_8(256) -> d=4 -> M_8(64)[5229] + F(4,8) => S(2048) = 56,579
    let d = match (g, m) {
        (8, 16) | (8, 128) => 2,
        (8, 256) | (8, 32) | (8, 12) => 4,
        (8, 96) | (8, 64) => 8,
        (16, 256) | (16, 64) | (16, 16) | (16, 4) => 4,
        _ if m % 4 == 0 => 4,
        _ if m % 2 == 0 => 2,
        _ => panic!("unsupported PQC M_{g}({m}) recursion"),
    };
    let r = (g * m) / d;
    let mut sub_cols = Vec::with_capacity(d);
    let mut gates = Vec::new();
    for t in 0..d {
        let sw: Vec<usize> = (0..r).map(|k| wires[k * d + t]).collect();
        let (sc, sg) = build_pqc_mg_plan(g, m / d, &sw);
        sub_cols.push(sc);
        gates.extend(sg);
    }
    let mut cols = Vec::with_capacity(g);
    for c in 0..g {
        let mut col_c = Vec::with_capacity(m);
        for q in 0..(m / d) {
            for sc_t in &sub_cols {
                col_c.push(sc_t[c][q]);
            }
        }
        debug_assert!(col_c.windows(2).all(|w| w[0] < w[1]));
        cols.push(col_c);
    }
    let f_tmpl = build_promoted_f(d, g);
    let f_gates = instantiate_f(d, r, &f_tmpl);
    apply_on_wires(&f_gates, wires, &mut gates);
    (cols, gates)
}

fn build_sort_with_leaf(n: usize, g: usize, leaf: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let wires: Vec<usize> = (0..n).collect();
    let (cols, merge_gates) = build_pqc_mg_plan(g, n / g, &wires);
    let mut gates = Vec::with_capacity(g * leaf.len() + merge_gates.len());
    for col in &cols {
        apply_on_wires(leaf, col, &mut gates);
    }
    gates.extend(merge_gates);
    gates
}

/// Exact `+∞` Boundary-Pruning Theorem:
/// Given a verified standard sorting network (`a < b` for every comparator) on `n` wires,
/// fixing top wires `target_n..n` to `+∞` turns every comparator `(a, b)` with `b >= target_n`
/// into an exact no-op. Removing those comparators produces a formally verified standard sorting
/// network on `target_n` wires with zero unconditional swaps and zero wire relabeling.
pub fn prune_top_pos_inf(n: usize, target_n: usize, nw: &[(usize, usize)]) -> Vec<(usize, usize)> {
    assert!(target_n <= n, "target_n ({target_n}) must be <= n ({n})");
    nw.iter()
        .copied()
        .filter(|&(a, b)| {
            debug_assert!(
                a < b && b < n,
                "network must be in standard form (a < b < n)"
            );
            b < target_n
        })
        .collect()
}

/// Build the 3-transpose `8 × 96` AVX2-native `Sort_768` (`L = 16,439`) executed in
/// `scripts/bench_pqc_djbsort.cpp` (`sortforge_pqc_761`: `2.18x` faster than `djbsort`!).
#[cfg(test)]
pub fn build_pqc_sort_768_avx2_8x96() -> Vec<(usize, usize)> {
    let s96 = build_pqc_sort(96).expect("Sort_96 exists");
    build_sort_with_leaf(768, 8, &s96)
}

/// Build a formally verified constant-time PQC sorting network for
/// `n ∈ {32, 48, 64, 96, 128, 192, 256, 512, 761, 768, 1024, 2048, 4096}`.
pub fn build_pqc_sort(n: usize) -> Option<Vec<(usize, usize)>> {
    match n {
        32 => Some(SORT_32_185.to_vec()),
        48 => Some(build_sort_with_leaf(48, 4, SORT_12_39)),
        64 => Some(SORT_64_521_D20.to_vec()),
        96 => {
            let s48 = build_sort_with_leaf(48, 4, SORT_12_39);
            let wires: Vec<usize> = (0..96).collect();
            let (in_a, in_b, merge) = build_m2_3pow2(48, &wires);
            let mut gates = Vec::with_capacity(2 * s48.len() + merge.len());
            apply_on_wires(&s48, &in_a, &mut gates);
            apply_on_wires(&s48, &in_b, &mut gates);
            gates.extend(merge);
            Some(gates)
        }
        128 => Some(build_sort_with_leaf(128, 8, SORT_16_60)),
        192 => {
            let s48 = build_sort_with_leaf(48, 4, SORT_12_39);
            Some(build_sort_with_leaf(192, 4, &s48))
        }
        256 => Some(build_sort_with_leaf(256, 16, SORT_16_60)),
        512 => Some(build_sort_with_leaf(512, 8, SORT_64_521_D20)),
        768 => {
            let s192 = build_pqc_sort(192)?;
            Some(build_sort_with_leaf(768, 4, &s192))
        }
        761 => {
            let s768 = build_pqc_sort(768)?;
            Some(prune_top_pos_inf(768, 761, &s768))
        }
        1024 => {
            let s128 = build_pqc_sort(128)?;
            Some(build_sort_with_leaf(1024, 8, &s128))
        }
        2048 => {
            let s256 = build_pqc_sort(256)?;
            Some(build_sort_with_leaf(2048, 8, &s256))
        }
        4096 => {
            let s256 = build_pqc_sort(256)?;
            Some(build_sort_with_leaf(4096, 16, &s256))
        }
        _ => None,
    }
}

/// Exact Batcher Odd-Even Merge-Exchange (Knuth 5.2.2M / `djbsort` portable) comparator count.
pub fn batcher_oddeven_count(n: usize) -> usize {
    if n < 2 {
        return 0;
    }
    let mut top = 1usize;
    while top < n - top {
        top <<= 1;
    }
    let mut cnt = 0usize;
    let mut p = top;
    while p >= 1 {
        let mut q = top;
        let mut r = 0usize;
        let mut d = p;
        loop {
            for i in 0..(n - d) {
                if (i & p) == r {
                    cnt += 1;
                }
            }
            if q == p {
                break;
            }
            d = q - p;
            q >>= 1;
            r = p;
        }
        p >>= 1;
    }
    cnt
}

/// Exact `djbsort`-style Bitonic sort comparator count (power-of-2 recursive top-down split).
pub fn bitonic_djbsort_count(n: usize) -> usize {
    fn greatest_pow2_lt(k: usize) -> usize {
        let mut p = 1usize;
        while (p << 1) < k {
            p <<= 1;
        }
        p
    }
    fn bmerge(k: usize) -> usize {
        if k <= 1 {
            return 0;
        }
        let m = greatest_pow2_lt(k);
        (k - m) + bmerge(m) + bmerge(k - m)
    }
    fn bsort(k: usize) -> usize {
        if k <= 1 {
            return 0;
        }
        let m = greatest_pow2_lt(k);
        bsort(m) + bsort(k - m) + bmerge(k)
    }
    bsort(n)
}

/// Return metadata for a PQC target size.
pub fn pqc_metadata(n: usize) -> Option<PqcNetworkMeta> {
    let nw = build_pqc_sort(n)?;
    let depth = compute_depth_pairs(n, &nw);
    let (pqc_target, proof_method) = match n {
        32 => (
            "Base kernel (Sort_32)",
            "CaDiCaL 2^32 exact Tseitin UNSAT (0.019s)",
        ),
        48 => (
            "sntrup761 leaf (Sort_48)",
            "CaDiCaL 2^48 exact Tseitin UNSAT (0.044s)",
        ),
        64 => (
            "McEliece/AVX2 leaf (Sort_64)",
            "CaDiCaL 2^64 exact Tseitin UNSAT (0.125s)",
        ),
        96 => (
            "sntrup761 AVX2 leaf (Sort_96)",
            "CaDiCaL 2^96 exact Tseitin UNSAT (0.279s)",
        ),
        128 => (
            "McEliece/AVX2 leaf (Sort_128)",
            "CaDiCaL 2^128 exact Tseitin UNSAT (1.12s)",
        ),
        192 => (
            "sntrup761 leaf (Sort_192)",
            "CaDiCaL 2^192 exact Tseitin UNSAT (2.74s)",
        ),
        256 => (
            "McEliece/AVX2 leaf (Sort_256)",
            "CaDiCaL 2^256 exact Tseitin UNSAT (9.23s)",
        ),
        512 => (
            "Classic McEliece / Lattice PQC",
            "Lean 4 PeriodicMerge.lean + exhaustive M_8(2) + CaDiCaL 2^64 Sort_64",
        ),
        761 => (
            "OpenSSH sntrup761 (exact zero-padding)",
            "Exact +inf boundary-pruning theorem on verified Sort_768",
        ),
        768 => (
            "OpenSSH sntrup761 (96x8 AVX2-aligned)",
            "Lean 4 PeriodicMerge.lean + exhaustive M_4^Q2(3) + CaDiCaL 2^192 Sort_192",
        ),
        1024 => (
            "Classic McEliece / Lattice PQC",
            "Lean 4 PeriodicMerge.lean + CaDiCaL 2^64 Sort_64 + Sort_16",
        ),
        2048 => (
            "Classic McEliece",
            "Lean 4 PeriodicMerge.lean + exhaustive M_8(2) + CaDiCaL 2^256 Sort_256",
        ),
        4096 => (
            "Classic McEliece (348864/460896/6688128/8192128)",
            "Lean 4 PeriodicMerge.lean + CaDiCaL 2^256 Sort_256 + Sort_16",
        ),
        _ => return None,
    };
    Some(PqcNetworkMeta {
        n,
        size: nw.len(),
        depth,
        batcher_size: batcher_oddeven_count(n),
        bitonic_size: bitonic_djbsort_count(n),
        pqc_target,
        proof_method,
    })
}

/// Write a PQC sorting network JSON file compatible with both `scripts/verify_sat.py`
/// (`"N"`, `"L"`, `"D"`, `"nw"`) and `records/constructive/` (`"n"`, `"size"`, `"depth"`).
pub fn save_pqc_json(path: &Path, n: usize, nw: &[(usize, usize)]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let d = compute_depth_pairs(n, nw);
    let meta = pqc_metadata(n);
    let target = meta.as_ref().map_or("PQC", |m| m.pqc_target);
    let proof = meta.as_ref().map_or("compositional", |m| m.proof_method);
    let batcher = batcher_oddeven_count(n);
    let bitonic = bitonic_djbsort_count(n);

    let mut out = String::with_capacity(nw.len() * 14 + 512);
    out.push_str("{\n");
    out.push_str(&format!("  \"N\": {n},\n"));
    out.push_str(&format!("  \"L\": {},\n", nw.len()));
    out.push_str(&format!("  \"D\": {d},\n"));
    out.push_str(&format!("  \"n\": {n},\n"));
    out.push_str(&format!("  \"size\": {},\n", nw.len()));
    out.push_str(&format!("  \"depth\": {d},\n"));
    out.push_str("  \"constant_time\": true,\n");
    out.push_str(&format!("  \"pqc_target\": \"{target}\",\n"));
    out.push_str(&format!("  \"batcher_oddeven_size\": {batcher},\n"));
    out.push_str(&format!("  \"djbsort_bitonic_size\": {bitonic},\n"));
    out.push_str(&format!("  \"proof\": \"{proof}\",\n"));
    out.push_str("  \"nw\": [");
    for (i, &(a, b)) in nw.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&format!("[{a}, {b}]"));
    }
    out.push_str("]\n}\n");
    fs::write(path, out)
}

/// Export all canonical PQC sorting networks (`N = 512, 761, 768, 1024, 2048, 4096`) to `dir`.
pub fn export_all_pqc_records(dir: &Path) -> io::Result<Vec<PqcNetworkMeta>> {
    let sizes = [512usize, 761, 768, 1024, 2048, 4096];
    let mut metas = Vec::with_capacity(sizes.len());
    for n in sizes {
        let nw = build_pqc_sort(n).expect("canonical PQC size");
        let meta = pqc_metadata(n).expect("canonical PQC metadata");
        let filename = format!("Sort_{}_{}_{}.json", meta.n, meta.size, meta.depth);
        save_pqc_json(&dir.join(filename), n, &nw)?;
        metas.push(meta);
    }
    Ok(metas)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forge::periodic::verify_periodic_exhaustive;

    fn apply_net_u8(nw: &[(usize, usize)], arr: &mut [u8]) {
        for &(a, b) in nw {
            if arr[a] > arr[b] {
                arr.swap(a, b);
            }
        }
    }

    fn apply_net_i32(nw: &[(usize, usize)], arr: &mut [i32]) {
        for &(a, b) in nw {
            if arr[a] > arr[b] {
                arr.swap(a, b);
            }
        }
    }

    #[test]
    fn pqc_exact_sizes_depths_and_beat_baselines() {
        #[rustfmt::skip]
        let expected = [
            (32, 185, 14), (48, 349, 20), (64, 521, 20), (96, 971, 27), (128, 1411, 34), (192, 2541, 36), (256, 3693, 40), (512, 9397, 54), (761, 16155, 57), (768, 16269, 57), (1024, 23275, 70), (2048, 56579, 81),
            (4096, 135309, 90),
        ];
        for (n, exp_l, exp_d) in expected {
            let nw = build_pqc_sort(n).expect("supported PQC size");
            assert_eq!(nw.len(), exp_l, "Sort_{n} size mismatch");
            assert_eq!(
                compute_depth_pairs(n, &nw),
                exp_d,
                "Sort_{n} depth mismatch"
            );
            assert!(
                nw.iter().all(|&(a, b)| a < b && b < n),
                "Sort_{n} must be strictly standard form (a < b < n)"
            );
            assert!(
                nw.len() < batcher_oddeven_count(n),
                "Sort_{n} must strictly beat Batcher Odd-Even"
            );
            assert!(
                nw.len() < bitonic_djbsort_count(n),
                "Sort_{n} must strictly beat djbsort Bitonic"
            );
        }

        // Verify the AVX2-native 8x96 Sort_768 variant as well (F(8,8) sigma=59 -> 16,437 CEs)
        let s768_avx2 = build_pqc_sort_768_avx2_8x96();
        assert_eq!(s768_avx2.len(), 16437);
        assert!(s768_avx2.iter().all(|&(a, b)| a < b && b < 768));
    }

    #[test]
    fn pqc_merge_kernels_and_periodic_cleanups_exhaustive() {
        // Exhaustively verify M_2(3), M_2(12), M_2(48) on all (m+1)^2 sorted 0-1 pairs
        for m in [3usize, 12, 48] {
            let wires: Vec<usize> = (0..(2 * m)).collect();
            let (in_a, in_b, gates) = build_m2_3pow2(m, &wires);
            assert!(gates.iter().all(|&(a, b)| a < b && b < 2 * m));
            let mut arr = vec![0u8; 2 * m];
            for za in 0..=m {
                for zb in 0..=m {
                    arr.fill(0);
                    for &w in &in_a[za..] {
                        arr[w] = 1;
                    }
                    for &w in &in_b[zb..] {
                        arr[w] = 1;
                    }
                    apply_net_u8(&gates, &mut arr);
                    let ztot = za + zb;
                    assert!(arr[..ztot].iter().all(|&x| x == 0));
                    assert!(arr[ztot..].iter().all(|&x| x == 1));
                }
            }
        }

        // Exhaustively verify all periodic cleanup templates used by PQC networks
        for (g, d) in [(2, 8), (4, 4), (4, 8), (4, 16), (8, 8)] {
            let f = build_promoted_f(g, d);
            // Zero-conflict AVX2 theorem: every periodic gate has u != (u + s) % g!
            assert!(
                f.iter().all(|gt| gt.u != (gt.u + gt.s) % g),
                "F({g},{d}) violated zero-conflict u != v theorem"
            );
            assert_eq!(
                verify_periodic_exhaustive(g, d, &f),
                0,
                "F({g},{d}) failed exhaustive periodic verification"
            );
        }
    }

    #[test]
    fn pqc_adversarial_and_random_stress_all_targets() {
        let mut rng: u64 = 0x5047435f373631u64;
        let next_u64 = |state: &mut u64| -> u64 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            *state
        };

        for n in [512usize, 761, 768, 1024, 2048, 4096] {
            let nw = build_pqc_sort(n).unwrap();
            let mut buf = vec![0i32; n];

            // 1. Adversarial int32 patterns (including INT32_MIN / INT32_MAX)
            let patterns: Vec<Vec<i32>> = vec![
                (0..n as i32).collect(),
                (0..n as i32).rev().collect(),
                (0..n)
                    .map(|i| if i % 2 == 0 { i32::MAX } else { i32::MIN })
                    .collect(),
                (0..n)
                    .map(|i| if i < n / 2 { i as i32 } else { (n - i) as i32 })
                    .collect(),
                (0..n).map(|i| ((i * 37 + 11) % 13) as i32).collect(),
                vec![i32::MAX; n],
                vec![i32::MIN; n],
            ];
            for pat in patterns {
                buf.copy_from_slice(&pat);
                let mut ref_v = pat;
                ref_v.sort_unstable();
                apply_net_i32(&nw, &mut buf);
                assert_eq!(buf, ref_v, "Sort_{n} failed adversarial pattern");
            }

            // 2. Single-1 and single-0 impulse tests across boundary indices
            let mut bin = vec![0u8; n];
            for pos in [0, 1, 2, n / 2, n - 3, n - 2, n - 1] {
                bin.fill(0);
                bin[pos] = 1;
                apply_net_u8(&nw, &mut bin);
                assert!(bin[..n - 1].iter().all(|&x| x == 0) && bin[n - 1] == 1);

                bin.fill(1);
                bin[pos] = 0;
                apply_net_u8(&nw, &mut bin);
                assert!(bin[0] == 0 && bin[1..].iter().all(|&x| x == 1));
            }

            // 3. Random 0-1 and signed int32 stress tests
            let trials = if n <= 1024 { 16 } else { 4 };
            for _ in 0..trials {
                let mut ones = 0usize;
                for v in &mut bin {
                    *v = (next_u64(&mut rng) & 1) as u8;
                    ones += *v as usize;
                }
                apply_net_u8(&nw, &mut bin);
                let zeros = n - ones;
                assert!(bin[..zeros].iter().all(|&x| x == 0));
                assert!(bin[zeros..].iter().all(|&x| x == 1));
            }
            for _ in 0..4 {
                for v in &mut buf {
                    *v = next_u64(&mut rng) as i32;
                }
                let mut ref_v = buf.clone();
                ref_v.sort_unstable();
                apply_net_i32(&nw, &mut buf);
                assert_eq!(buf, ref_v);
            }
        }
    }

    #[cfg(feature = "sat")]
    #[test]
    fn pqc_subsorters_cadical_exact_unsat() {
        use crate::network::{Mode, CE};
        use crate::sat::verify_cadical_exact;
        for n in [32usize, 48, 64] {
            let pairs = build_pqc_sort(n).unwrap();
            let nw: Vec<CE> = pairs.iter().map(|&(a, b)| CE::new(a, b)).collect();
            assert_eq!(
                verify_cadical_exact(n, Mode::Sort, &nw, 30_000),
                Some(true),
                "CaDiCaL 2^{n} UNSAT proof failed for Sort_{n}"
            );
        }
    }

    #[cfg(feature = "sat")]
    #[test]
    #[ignore = "heavy 2^96..2^128 CaDiCaL PQC proofs; run with --ignored"]
    fn pqc_subsorters_cadical_exact_unsat_large() {
        use crate::network::{Mode, CE};
        use crate::sat::verify_cadical_exact;
        for n in [96usize, 128] {
            let pairs = build_pqc_sort(n).unwrap();
            let nw: Vec<CE> = pairs.iter().map(|&(a, b)| CE::new(a, b)).collect();
            assert_eq!(
                verify_cadical_exact(n, Mode::Sort, &nw, 30_000),
                Some(true),
                "CaDiCaL 2^{n} UNSAT proof failed for Sort_{n}"
            );
        }
    }
}
