module

/-!
# Flip-Last-Layer `map_b` Decimated Medians and Singer Difference-Set Telescoping Halvers

Trusted statement surface for `CkksSingerMapB` (Anton Totomanov, *Sortforge* Paper 9,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/CkksSingerMapB.lean`.
-/

@[expose] public section

namespace CkksSingerMapB

/-! ### Layered Comparator Networks, Counting, and Wire Permutations -/

/-- Oriented compare-exchange gate on `Fin n` (places `min` at `lo` and `max` at `hi`). -/
structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

/-- Unsigned wire distance `|hi - lo|` of a compare-exchange gate. -/
def CE.stride {n : Nat} (c : CE n) : Nat :=
  if c.lo.val ≤ c.hi.val then c.hi.val - c.lo.val else c.lo.val - c.hi.val

/-- Action of a single compare-exchange gate on a Boolean wire vector `Fin n → Bool`. -/
def CE.apply {n : Nat} (c : CE n) (v : Fin n → Bool) : Fin n → Bool := fun w =>
  if w = c.lo then (v c.lo && v c.hi) else if w = c.hi then (v c.lo || v c.hi) else v w

/-- A single comparator layer on `n` wires. -/
abbrev Layer (n : Nat) := List (CE n)

/-- A layered comparator network on `n` wires. -/
abbrev Net (n : Nat) := List (Layer n)

/-- Sequential evaluation of a layer on `Fin n → Bool`. -/
def applyLayer {n : Nat} : Layer n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | c :: cs, v => applyLayer cs (c.apply v)

/-- Sequential evaluation of a layered network on `Fin n → Bool`. -/
def applyNet {n : Nat} : Net n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | l :: ls, v => applyNet ls (applyLayer l v)

/-- List of gate strides in a layer. -/
def layerStrides {n : Nat} (l : Layer n) : List Nat := l.map CE.stride

/-- Ascending 0-1 sorted vector on `Fin n` with `z` leading `false` bits. -/
def sortedVec (n z : Nat) : Fin n → Bool := fun w => decide (z ≤ w.val)

/-- Auxiliary prefix count of `true` entries of `p` below `k ≤ n`. -/
def countAux {n : Nat} (p : Fin n → Bool) : (k : Nat) → k ≤ n → Nat
  | 0, _ => 0
  | k + 1, hk => countAux p k (Nat.le_of_succ_le hk) + if p ⟨k, hk⟩ then 1 else 0

/-- Total count of `w : Fin n` satisfying `p w = true`. -/
def countPred {n : Nat} (p : Fin n → Bool) : Nat := countAux p n (Nat.le_refl n)

/-- Number of `true` entries in `v : Fin n → Bool`. -/
def countOnes {n : Nat} (v : Fin n → Bool) : Nat := countPred v

/-- Number of `false` entries in `v : Fin n → Bool`. -/
def countZeros {n : Nat} (v : Fin n → Bool) : Nat := countPred (fun w => !v w)

/-- A layer is disjoint when it has no self-comparators and all gate endpoints are pairwise distinct. -/
def DisjointLayer {n : Nat} (l : Layer n) : Prop :=
  (∀ c ∈ l, c.lo ≠ c.hi) ∧ l.Pairwise (fun c₁ c₂ => c₁.lo ≠ c₂.lo ∧ c₁.lo ≠ c₂.hi ∧ c₁.hi ≠ c₂.lo ∧ c₁.hi ≠ c₂.hi)

/-- Relabel a comparator's endpoints by `σ : Fin n → Fin n`. -/
def mapCE {n : Nat} (σ : Fin n → Fin n) (c : CE n) : CE n := ⟨σ c.lo, σ c.hi⟩

/-- Relabel every comparator in a layer by `σ`. -/
def mapLayer {n : Nat} (σ : Fin n → Fin n) (l : Layer n) : Layer n := l.map (mapCE σ)

/-- Relabel every layer in a network by `σ`. -/
def mapNet {n : Nat} (σ : Fin n → Fin n) (net : Net n) : Net n := net.map (mapLayer σ)

/-! ### Flip-Last-Layer `map_b` Wiring and Sorting Predicate -/

/-- Pure bound proofs for `revWire`, `mapB`, `fullStride1Asc`, and `decimated_median_exact`. -/
theorem revWire_lt {k : Nat} (x : Fin (2 * k)) : 2 * k - 1 - x.val < 2 * k :=
  Nat.lt_of_le_of_lt (Nat.sub_le (2 * k - 1) x.val)
    (Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le x.val) x.isLt) (Nat.succ_pos 0))

theorem mapB_lt {k : Nat} (x : Fin (2 * k)) : 2 * k - 2 - 2 * (x.val / 2) + x.val % 2 < 2 * k :=
  Nat.lt_of_lt_of_le
    (Nat.add_lt_add_of_le_of_lt (Nat.sub_le (2 * k - 2) (2 * (x.val / 2))) (Nat.mod_lt x.val (Nat.succ_pos 1)))
    (Nat.le_of_eq (Nat.sub_add_cancel
      (Nat.mul_le_mul_left 2 (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le x.val) x.isLt)))))

theorem two_mul_lt {k : Nat} (r : Fin k) : 2 * r.val < 2 * k :=
  Nat.mul_lt_mul_of_pos_left r.isLt (Nat.succ_pos 1)

theorem two_mul_succ_lt {k : Nat} (r : Fin k) : 2 * r.val + 1 < 2 * k :=
  Nat.le_trans (Nat.le_of_eq (Nat.mul_succ 2 r.val).symm) (Nat.mul_le_mul_left 2 r.isLt)

/-- Wire-reversal involution `x ↦ 2k - 1 - x` on `Fin (2 * k)`. -/
def revWire (k : Nat) (x : Fin (2 * k)) : Fin (2 * k) := ⟨2 * k - 1 - x.val, revWire_lt x⟩

/-- Parity-preserving block-reversal permutation `x ↦ (2k - 2 - 2*(x/2)) + x%2` on `Fin (2 * k)`. -/
def mapB (k : Nat) (x : Fin (2 * k)) : Fin (2 * k) := ⟨2 * k - 2 - 2 * (x.val / 2) + x.val % 2, mapB_lt x⟩

/-- Full ascending stride-1 comparator layer `(2r, 2r + 1)` for `r < k` on `2 * k` wires. -/
def fullStride1Asc (k : Nat) : Layer (2 * k) :=
  (List.finRange k).map fun r => ⟨⟨2 * r.val, two_mul_lt r⟩, ⟨2 * r.val + 1, two_mul_succ_lt r⟩⟩

/-- A Boolean sorting network on `n` wires maps every `v : Fin n → Bool` to `sortedVec n (countZeros v)`. -/
def IsSortingNet {n : Nat} (net : Net n) : Prop := ∀ v : Fin n → Bool, applyNet net v = sortedVec n (countZeros v)

/-! ### Singer Difference Sets and Telescoping Halvers -/

/-- Planar `(m, |D|, 1)` difference set in `ℤ/mℤ`: `0 < m`, `D ⊆ {0, ..., m - 1}` duplicate-free,
    and every nonzero residue `δ ∈ {1, ..., m - 1}` has a unique representation `(a - b) mod m = δ`
    with `a, b ∈ D`. -/
def IsSingerDiffSet (m : Nat) (D : List Nat) : Prop :=
  0 < m ∧ (∀ t ∈ D, t < m) ∧ D.Nodup ∧
  (∀ δ : Nat, 0 < δ → δ < m →
    (∃ a ∈ D, ∃ b ∈ D, (a + m - b) % m = δ) ∧
    (∀ a₁ ∈ D, ∀ b₁ ∈ D, ∀ a₂ ∈ D, ∀ b₂ ∈ D, (a₁ + m - b₁) % m = δ → (a₂ + m - b₂) % m = δ → a₁ = a₂ ∧ b₁ = b₂))

/-- Pure bound proofs for `singerLayer`, `rotB`, `splitA`, `splitB`, `joinAB`, and headline theorems. -/
theorem lt_two_mul {m : Nat} (i : Fin m) : i.val < 2 * m :=
  Nat.lt_of_lt_of_le i.isLt (Nat.le_mul_of_pos_left m (Nat.succ_pos 1))

theorem add_lt_two_mul {m : Nat} (i : Fin m) : m + i.val < 2 * m :=
  (Nat.two_mul m).symm ▸ Nat.add_lt_add_left i.isLt m

theorem add_mod_lt_two_mul {m : Nat} (hm : 0 < m) (t : Nat) (i : Fin m) : m + (i.val + t) % m < 2 * m :=
  (Nat.two_mul m).symm ▸ Nat.add_lt_add_left (Nat.mod_lt (i.val + t) hm) m

theorem rotB_lt {m : Nat} (hm : 0 < m) (s : Nat) (i : Fin m) : (i.val + s) % m < m :=
  Nat.mod_lt (i.val + s) hm

theorem sub_lt_of_not_lt {m : Nat} (w : Fin (2 * m)) (h : ¬ w.val < m) : w.val - m < m :=
  Nat.sub_lt_left_of_lt_add (Nat.le_of_not_lt h) (Nat.two_mul m ▸ w.isLt)

/-- One bipartite cyclic-shift comparator layer pairing `A[i]` with `B[(i + t) % m]` on `2 * m` wires. -/
def singerLayer (m : Nat) (hm : 0 < m) (t : Nat) : Layer (2 * m) :=
  (List.finRange m).map fun i => ⟨⟨i.val, lt_two_mul i⟩, ⟨m + (i.val + t) % m, add_mod_lt_two_mul hm t i⟩⟩

/-- Layered bipartite halver network built from a list of cyclic shifts `D`. -/
def singerHalverNet (m : Nat) (hm : 0 < m) (D : List Nat) : Net (2 * m) := D.map (singerLayer m hm)

/-- Cyclic shift of a length-`m` Boolean vector by `s` slots modulo `m`. -/
def rotB (m : Nat) (hm : 0 < m) (s : Nat) (b : Fin m → Bool) : Fin m → Bool := fun i => b ⟨(i.val + s) % m, rotB_lt hm s i⟩

/-- Lower-half projection `A` of a `2 * m`-wire vector. -/
def splitA {m : Nat} (v : Fin (2 * m) → Bool) : Fin m → Bool := fun i => v ⟨i.val, lt_two_mul i⟩

/-- Upper-half projection `B` of a `2 * m`-wire vector. -/
def splitB {m : Nat} (v : Fin (2 * m) → Bool) : Fin m → Bool := fun i => v ⟨m + i.val, add_lt_two_mul i⟩

/-- Concatenation of two length-`m` Boolean vectors into `Fin (2 * m) → Bool`. -/
def joinAB {m : Nat} (a b : Fin m → Bool) : Fin (2 * m) → Bool := fun w => if h : w.val < m then a ⟨w.val, h⟩ else b ⟨w.val - m, sub_lt_of_not_lt w h⟩

/-- Relative-frame telescoping evaluator returning `(aOut, bRotOut, finalFrame, rotCount)`. -/
def telescopingAux (m : Nat) (hm : 0 < m) :
    List Nat → (Fin m → Bool) → (Fin m → Bool) → Nat → Nat → (Fin m → Bool) × (Fin m → Bool) × Nat × Nat
  | [], a, b, cur, rots => (a, b, cur, rots)
  | t :: ts, a, b, cur, rots =>
    let Δ := (t % m + m - cur % m) % m
    let bRot := if Δ = 0 then b else rotB m hm Δ b
    telescopingAux m hm ts (fun i => a i && bRot i) (fun i => a i || bRot i) (t % m) (if Δ = 0 then rots else rots + 1)

/-- Entry point for relative-frame telescoping evaluation starting at frame `0` with `0` rotations. -/
def telescopingEval (m : Nat) (hm : 0 < m) (D : List Nat) (a b : Fin m → Bool) :
    (Fin m → Bool) × (Fin m → Bool) × Nat × Nat := telescopingAux m hm D a b 0 0

/-! ### Headline Theorems -/

/-- Flip-Last-Layer `map_b` Soundness Theorem: for any `k : Nat` and prefix `pref : Net (2 * k)`
    such that `pref ++ [fullStride1Asc k]` is a Boolean sorting network (`IsSortingNet`),
    `mapNet (revWire k) pref ++ [fullStride1Asc k]` preserves every layer's exact `layerStrides`
    list and outputs `sortedVec (2 * k) (countZeros v) ∘ mapB k` for every `v : Fin (2 * k) → Bool`. -/
theorem flipLastLayer_mapB_sound (k : Nat) (pref : Net (2 * k)) (hsort : IsSortingNet (pref ++ [fullStride1Asc k])) :
    (mapNet (revWire k) pref ++ [fullStride1Asc k]).map layerStrides = (pref ++ [fullStride1Asc k]).map layerStrides ∧
    ∀ v : Fin (2 * k) → Bool, applyNet (mapNet (revWire k) pref ++ [fullStride1Asc k]) v =
      fun w => sortedVec (2 * k) (countZeros v) (mapB k w) := by
  sorry

/-- Decimated Even-`4k` Boolean Median Soundness: for `1 ≤ k`, `zA ≤ 2 * k`, and `zB ≤ 2 * k`,
    given ascending `a := sortedVec (2 * k) zA` and `map_b`-permuted `b := sortedVec (2 * k) zB ∘ mapB k`,
    the odd-index OR-of-ANDs `wLo` and even-index AND-of-ORs `wHi` compute the exact unordered
    Boolean median pair for total zero count `zA + zB` (`(false, false)` when `zA + zB ≥ 2k + 1`,
    `(true, true)` when `zA + zB ≤ 2k - 1`, and `(false, true)` or `(true, false)` when `zA + zB = 2k`). -/
theorem decimated_median_exact (k : Nat) (hk : 1 ≤ k) (zA zB : Nat) (hzA : zA ≤ 2 * k) (hzB : zB ≤ 2 * k) :
    let a := sortedVec (2 * k) zA; let b := fun x => sortedVec (2 * k) zB (mapB k x)
    let wLo : Bool := (List.finRange k).any fun r => a ⟨2 * r.val + 1, two_mul_succ_lt r⟩ && b ⟨2 * r.val + 1, two_mul_succ_lt r⟩
    let wHi : Bool := (List.finRange k).all fun r => a ⟨2 * r.val, two_mul_lt r⟩ || b ⟨2 * r.val, two_mul_lt r⟩
    (zA + zB ≥ 2 * k + 1 → wLo = false ∧ wHi = false) ∧
    (zA + zB ≤ 2 * k - 1 → wLo = true ∧ wHi = true) ∧
    (zA + zB = 2 * k → (wLo = false ∧ wHi = true) ∨ (wLo = true ∧ wHi = false)) := by
  sorry

/-- Unique Common Neighbor Property of Singer Difference Sets: whenever `IsSingerDiffSet m D` holds,
    any two distinct vertices `a₁ ≠ a₂ : Fin m` share a unique common neighbor `b : Fin m` reachable
    via modular shifts in `D`. -/
theorem singer_unique_common_neighbor {m : Nat} {D : List Nat} (hs : IsSingerDiffSet m D) (a₁ a₂ : Fin m) (hne : a₁ ≠ a₂) :
    (∃ b : Fin m, (∃ t₁ ∈ D, (a₁.val + t₁) % m = b.val) ∧ (∃ t₂ ∈ D, (a₂.val + t₂) % m = b.val)) ∧
    (∀ b₁ b₂ : Fin m, (∃ t₁ ∈ D, (a₁.val + t₁) % m = b₁.val) → (∃ t₂ ∈ D, (a₂.val + t₂) % m = b₁.val) →
      (∃ s₁ ∈ D, (a₁.val + s₁) % m = b₂.val) → (∃ s₂ ∈ D, (a₂.val + s₂) % m = b₂.val) → b₁ = b₂) := by
  sorry

/-- Parallel Disjointness of Every Singer Layer: for any `0 < m` and any shift `t : Nat`,
    `singerLayer m hm t` is a `DisjointLayer` of `m` pairwise wire-disjoint comparators. -/
theorem singerLayer_disjoint (m : Nat) (hm : 0 < m) (t : Nat) : DisjointLayer (singerLayer m hm t) := by
  sorry

/-- Telescoping Rotation-Count Theorem: for any `0 < m`, any shift tail `ts : List Nat`, and
    `a b : Fin m → Bool`, `telescopingEval m hm (0 :: ts) a b` agrees bit-for-bit with
    `applyNet (singerHalverNet m hm (0 :: ts)) (joinAB a b)` on `A` (`res.1 = splitA out`) and on
    the rotated `B`-half in the final relative frame (`res.2.1 = rotB m hm res.2.2.1 (splitB out)`),
    while using at most `ts.length` rotations (`res.2.2.2 ≤ ts.length`). -/
theorem singer_telescoping_rotations (m : Nat) (hm : 0 < m) (ts : List Nat) (a b : Fin m → Bool) :
    let res := telescopingEval m hm (0 :: ts) a b
    let out := applyNet (singerHalverNet m hm (0 :: ts)) (joinAB a b)
    res.1 = splitA out ∧ res.2.1 = rotB m hm res.2.2.1 (splitB out) ∧ res.2.2.2 ≤ ts.length := by
  sorry

/-- Unconditional 0-Stray Top-`|D|` and Bottom-`|D|` Separation Theorem: for any `0 < m`, any
    duplicate-free shift list `D` with `∀ t ∈ D, t < m`, and any `v : Fin (2 * m) → Bool`,
    `singerHalverNet m hm D` leaves every `A`-wire `false` when `countOnes v ≤ D.length` and every
    `B`-wire `true` when `countZeros v ≤ D.length`. -/
theorem singerHalver_exact_top_bottom (m : Nat) (hm : 0 < m) (D : List Nat)
    (hlt : ∀ t ∈ D, t < m) (hnd : D.Nodup) (v : Fin (2 * m) → Bool) :
    let out := applyNet (singerHalverNet m hm D) v
    (countOnes v ≤ D.length → ∀ a : Fin m, out ⟨a.val, lt_two_mul a⟩ = false) ∧
    (countZeros v ≤ D.length → ∀ b : Fin m, out ⟨m + b.val, add_lt_two_mul b⟩ = true) := by
  sorry

/-- Kernel-certified `PG(2, 2)` Singer difference set `[0, 1, 3]` modulo `7`. -/
theorem pg2_2_singer : IsSingerDiffSet 7 [0, 1, 3] := by
  sorry

/-- Kernel-certified `PG(2, 3)` Singer difference set `[0, 1, 3, 9]` modulo `13`. -/
theorem pg2_3_singer : IsSingerDiffSet 13 [0, 1, 3, 9] := by
  sorry

/-- Kernel-certified `PG(2, 4)` Singer difference set `[0, 1, 4, 14, 16]` modulo `21`. -/
theorem pg2_4_singer : IsSingerDiffSet 21 [0, 1, 4, 14, 16] := by
  sorry

/-- Kernel-certified `PG(2, 5)` Singer difference set `[0, 1, 3, 8, 12, 18]` modulo `31`. -/
theorem pg2_5_singer : IsSingerDiffSet 31 [0, 1, 3, 8, 12, 18] := by
  sorry

/-- Pure positivity witnesses for `pg2_halvers_zero_stray`. -/
theorem zero_lt_7 : 0 < 7 := Nat.succ_pos 6
theorem zero_lt_13 : 0 < 13 := Nat.succ_pos 12
theorem zero_lt_21 : 0 < 21 := Nat.succ_pos 20
theorem zero_lt_31 : 0 < 31 := Nat.succ_pos 30

/-- Explicit 0-stray Top-`d` and Bottom-`d` separation corollaries for the four `PG(2, q)`
    Singer halvers (`q ∈ {2, 3, 4, 5}`, `m ∈ {7, 13, 21, 31}`, `d ∈ {3, 4, 5, 6}`). -/
theorem pg2_halvers_zero_stray :
    (∀ v, (countOnes v ≤ 3 → ∀ a : Fin 7, applyNet (singerHalverNet 7 zero_lt_7 [0, 1, 3]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 3 → ∀ b : Fin 7, applyNet (singerHalverNet 7 zero_lt_7 [0, 1, 3]) v ⟨7 + b.val, add_lt_two_mul b⟩ = true)) ∧
    (∀ v, (countOnes v ≤ 4 → ∀ a : Fin 13, applyNet (singerHalverNet 13 zero_lt_13 [0, 1, 3, 9]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 4 → ∀ b : Fin 13, applyNet (singerHalverNet 13 zero_lt_13 [0, 1, 3, 9]) v ⟨13 + b.val, add_lt_two_mul b⟩ = true)) ∧
    (∀ v, (countOnes v ≤ 5 → ∀ a : Fin 21, applyNet (singerHalverNet 21 zero_lt_21 [0, 1, 4, 14, 16]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 5 → ∀ b : Fin 21, applyNet (singerHalverNet 21 zero_lt_21 [0, 1, 4, 14, 16]) v ⟨21 + b.val, add_lt_two_mul b⟩ = true)) ∧
    (∀ v, (countOnes v ≤ 6 → ∀ a : Fin 31, applyNet (singerHalverNet 31 zero_lt_31 [0, 1, 3, 8, 12, 18]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 6 → ∀ b : Fin 31, applyNet (singerHalverNet 31 zero_lt_31 [0, 1, 3, 8, 12, 18]) v ⟨31 + b.val, add_lt_two_mul b⟩ = true)) := by
  sorry

end CkksSingerMapB

end
