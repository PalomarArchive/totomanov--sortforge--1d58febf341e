module

/-!
# Stride-Preserving Flip-Last-Layer `map_b` Networks and Decimated Even-`4k` Boolean Medians

Trusted statement surface for `CkksSingerMapB` (Anton Totomanov, *Sortforge* Paper 9,
Zenodo DOI `10.5281/zenodo.24969641`). Pure core Lean 4, zero external dependencies,
matching `proofs/CkksSingerMapB.lean`.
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

/-- A single comparator layer and a layered comparator network on `n` wires. -/
abbrev Layer (n : Nat) := List (CE n)
abbrev Net (n : Nat) := List (Layer n)

/-- Sequential evaluation of a layer and a layered network on `Fin n → Bool`. -/
def applyLayer {n : Nat} : Layer n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | c :: cs, v => applyLayer cs (c.apply v)

def applyNet {n : Nat} : Net n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | l :: ls, v => applyNet ls (applyLayer l v)

/-- List of unsigned gate strides in a layer. -/
def layerStrides {n : Nat} (l : Layer n) : List Nat := l.map CE.stride

/-- Ascending 0-1 sorted vector on `Fin n` with `z` leading `false` bits. -/
def sortedVec (n z : Nat) : Fin n → Bool := fun w => decide (z ≤ w.val)

/-- Auxiliary prefix count of `true` entries of `p` below `k ≤ n`. -/
def countAux {n : Nat} (p : Fin n → Bool) : (k : Nat) → k ≤ n → Nat
  | 0, _ => 0
  | k + 1, hk => countAux p k (Nat.le_of_succ_le hk) + if p ⟨k, hk⟩ then 1 else 0

/-- Total count of `w : Fin n` satisfying `p w = true`, and zero count of `v`. -/
def countPred {n : Nat} (p : Fin n → Bool) : Nat := countAux p n (Nat.le_refl n)
def countZeros {n : Nat} (v : Fin n → Bool) : Nat := countPred (fun w => !v w)

/-- Relabel comparator endpoints across a gate, layer, or layered network by `σ : Fin n → Fin n`. -/
def mapCE {n : Nat} (σ : Fin n → Fin n) (c : CE n) : CE n := ⟨σ c.lo, σ c.hi⟩
def mapLayer {n : Nat} (σ : Fin n → Fin n) (l : Layer n) : Layer n := l.map (mapCE σ)
def mapNet {n : Nat} (σ : Fin n → Fin n) (net : Net n) : Net n := net.map (mapLayer σ)

/-! ### Flip-Last-Layer `map_b` Wiring and Sorting Predicate -/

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

/-- End-to-End Flip-Last-Layer `map_b` Decimated Median Composition Theorem: for any `1 ≤ k`,
    any `2k`-wire Boolean sorting network `pref ++ [fullStride1Asc k]`, and any two Boolean
    inputs `vA, vB : Fin (2 * k) → Bool`, running the original network on `vA` and the
    stride-identical flipped-prefix network `mapNet (revWire k) pref ++ [fullStride1Asc k]`
    on `vB`, followed by odd-index OR-of-ANDs (`wLo`) and even-index AND-of-ORs (`wHi`),
    computes the exact unordered even-`4k` Boolean median pair while preserving every layer's
    exact `layerStrides` list. -/
theorem flipLastLayer_decimated_median_end_to_end (k : Nat) (hk : 1 ≤ k) (pref : Net (2 * k))
    (hsort : IsSortingNet (pref ++ [fullStride1Asc k])) (vA vB : Fin (2 * k) → Bool) :
    let netA := pref ++ [fullStride1Asc k]
    let netB := mapNet (revWire k) pref ++ [fullStride1Asc k]
    let a := applyNet netA vA
    let b := applyNet netB vB
    let wLo : Bool := (List.finRange k).any fun r => a ⟨2 * r.val + 1, two_mul_succ_lt r⟩ && b ⟨2 * r.val + 1, two_mul_succ_lt r⟩
    let wHi : Bool := (List.finRange k).all fun r => a ⟨2 * r.val, two_mul_lt r⟩ || b ⟨2 * r.val, two_mul_lt r⟩
    netB.map layerStrides = netA.map layerStrides ∧
    (countZeros vA + countZeros vB ≥ 2 * k + 1 → wLo = false ∧ wHi = false) ∧
    (countZeros vA + countZeros vB ≤ 2 * k - 1 → wLo = true ∧ wHi = true) ∧
    (countZeros vA + countZeros vB = 2 * k → (wLo = false ∧ wHi = true) ∨ (wLo = true ∧ wHi = false)) := by
  sorry

end CkksSingerMapB

end
