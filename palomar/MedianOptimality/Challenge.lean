module

/-!
# Lossless Search Reductions, Layered Standardization, and Double-Deletion Monotonicity for Median Selection Networks

Trusted statement surface for `MedianOptimality` (Anton Totomanov, *Sortforge* Paper 3,
Zenodo DOI `10.5281/zenodo.24969641`). Pure core Lean 4, zero external dependencies.
-/

@[expose] public section

namespace MedianOptimality

/-- Directed comparator `(lo, hi)` placing `min` on `lo` and `max` on `hi` (standard when `lo < hi`). -/
structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

def CE.isStandard {n : Nat} (c : CE n) : Prop := c.lo.val < c.hi.val
def CE.rev {n : Nat} (c : CE n) : CE n := ⟨c.hi, c.lo⟩

def CE.apply {n : Nat} (c : CE n) (v : Fin n → Bool) : Fin n → Bool := fun w =>
  if w = c.lo then (v c.lo && v c.hi)
  else if w = c.hi then (v c.lo || v c.hi)
  else v w

abbrev Net (n : Nat) := List (CE n)

def applyNet {n : Nat} : Net n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | c :: cs, v => applyNet cs (c.apply v)

def isStandardNet {n : Nat} (net : Net n) : Prop := ∀ c ∈ net, c.isStandard
def CE.permute {n : Nat} (pi : Fin n → Fin n) (c : CE n) : CE n := ⟨pi c.lo, pi c.hi⟩
def swapFin {n : Nat} (a b w : Fin n) : Fin n := if w = a then b else if w = b then a else w

theorem revFin_lt {n : Nat} (w : Fin n) : n - 1 - w.val < n :=
  Nat.lt_of_le_of_lt (Nat.sub_le (n - 1) w.val)
    (Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le w.val) w.isLt) Nat.zero_lt_one)

def revFin {n : Nat} (w : Fin n) : Fin n := ⟨n - 1 - w.val, revFin_lt w⟩
def CE.stdDual {n : Nat} (c : CE n) : CE n := (c.permute revFin).rev

/-- Number of `true` entries in `v` across indices `< m`, and total Hamming weight `countOnes`. -/
def countOnesUpTo {n : Nat} (v : Fin n → Bool) : (m : Nat) → m ≤ n → Nat
  | 0, _ => 0
  | m + 1, h => countOnesUpTo v m (Nat.le_of_succ_le h) + if v ⟨m, h⟩ then 1 else 0

def countOnes {n : Nat} (v : Fin n → Bool) : Nat :=
  countOnesUpTo v n (Nat.le_refl n)

theorem oddMid_lt (k : Nat) : k < 2 * k + 1 :=
  Nat.lt_succ_of_le (Nat.le_mul_of_pos_left k (Nat.zero_lt_two))

theorem evenMidLo_lt {k : Nat} (hk : 1 ≤ k) : k - 1 < 2 * k :=
  Nat.lt_of_lt_of_le (Nat.sub_lt hk Nat.zero_lt_one) (Nat.le_mul_of_pos_left k (Nat.zero_lt_two))

theorem evenMidHi_lt {k : Nat} (hk : 1 ≤ k) : k < 2 * k :=
  Nat.lt_of_lt_of_le (Nat.lt_add_of_pos_left hk) (Nat.le_of_eq (Nat.two_mul k).symm)

theorem interior_sub_one_lt {n x : Nat} (h1 : 1 ≤ x) (h2 : x ≤ n) : x - 1 < n :=
  Nat.sub_lt_left_of_lt_add h1 (Nat.add_comm n 1 ▸ Nat.lt_succ_of_le h2)

/-- Canonical central wires: `k` for odd `2k + 1`, and `{k - 1, k}` for even `2k` (`1 ≤ k`). -/
def oddMid (k : Nat) : Fin (2 * k + 1) := ⟨k, oddMid_lt k⟩
def evenMidLo {k : Nat} (hk : 1 ≤ k) : Fin (2 * k) := ⟨k - 1, evenMidLo_lt hk⟩
def evenMidHi {k : Nat} (hk : 1 ≤ k) : Fin (2 * k) := ⟨k, evenMidHi_lt hk⟩

/-- Exact Boolean odd-median specification: wire `m` outputs `true` iff `countOnes v ≥ k + 1`. -/
def IsOddMedianNet {k : Nat} (net : Net (2 * k + 1)) (m : Fin (2 * k + 1)) : Prop :=
  ∀ v : Fin (2 * k + 1) → Bool, applyNet net v m = decide (k + 1 ≤ countOnes v)

/-- Exact Boolean unordered even-median specification on distinct wires `{m1, m2}`. -/
def IsEvenMedianNet {k : Nat} (net : Net (2 * k)) (m1 m2 : Fin (2 * k)) : Prop :=
  m1 ≠ m2 ∧
  ∀ v : Fin (2 * k) → Bool,
    (applyNet net v m1 && applyNet net v m2) = decide (k + 1 ≤ countOnes v) ∧
    (applyNet net v m1 || applyNet net v m2) = decide (k ≤ countOnes v)

/-- Parallel layers and layered comparator networks (parallel depth = `L.length`). -/
abbrev Layer (n : Nat) := List (CE n)
abbrev LayeredNet (n : Nat) := List (Layer n)

def CE.disjoint {n : Nat} (c1 c2 : CE n) : Prop :=
  c1.lo ≠ c2.lo ∧ c1.lo ≠ c2.hi ∧ c1.hi ≠ c2.lo ∧ c1.hi ≠ c2.hi

def IsDisjointLayer {n : Nat} : Layer n → Prop
  | [] => True
  | c :: cs => (∀ d ∈ cs, c.disjoint d) ∧ IsDisjointLayer cs

def IsDisjointLayeredNet {n : Nat} (L : LayeredNet n) : Prop :=
  ∀ lay ∈ L, IsDisjointLayer lay

def IsStandardLayeredNet {n : Nat} (L : LayeredNet n) : Prop :=
  ∀ lay ∈ L, isStandardNet lay

def flattenLayers {n : Nat} : LayeredNet n → Net n
  | [] => []
  | lay :: rest => lay ++ flattenLayers rest

/-- Fuel-bounded sequential left-to-right tail standardization (`stdTail`). -/
def stdTailAux {n : Nat} : Nat → Net n → Net n × (Fin n → Fin n)
  | 0, _ => ([], id)
  | _ + 1, [] => ([], id)
  | fuel + 1, c :: cs =>
    if c.lo.val < c.hi.val then
      let (t, p) := stdTailAux fuel cs; (c :: t, p)
    else
      let sw := swapFin c.lo c.hi
      let (t, p) := stdTailAux fuel (cs.map (CE.permute sw))
      (c.rev :: t, fun w => p (sw w))

def stdTail {n : Nat} (net : Net n) : Net n × (Fin n → Fin n) := stdTailAux net.length net

/-- In-place standardization of a wire-disjoint layer and fuel-bounded layered standardization. -/
def stdLayer {n : Nat} : Layer n → Layer n × (Fin n → Fin n)
  | [] => ([], id)
  | c :: cs =>
    let (cs', p) := stdLayer cs
    if c.lo.val < c.hi.val then
      (c :: cs', p)
    else
      (c.rev :: cs', fun w => p (swapFin c.lo c.hi w))

def stdLayeredAux {n : Nat} : Nat → LayeredNet n → LayeredNet n × (Fin n → Fin n)
  | 0, _ => ([], id)
  | _ + 1, [] => ([], id)
  | fuel + 1, lay :: rest =>
    let (lay', p1) := stdLayer lay
    let (rest', p2) := stdLayeredAux fuel (rest.map (List.map (CE.permute p1)))
    (lay' :: rest', fun w => p2 (p1 w))

def stdLayered {n : Nat} (L : LayeredNet n) : LayeredNet n × (Fin n → Fin n) :=
  stdLayeredAux L.length L

/-- Boundary-wire pruning deleting comparators touching `0` or `n + 1` and shifting interior wires by `-1`. -/
def shiftDownCE {n : Nat} (c : CE (n + 2)) : Option (CE n) :=
  if h1 : 1 ≤ c.lo.val then
    if h2 : c.lo.val ≤ n then
      if h3 : 1 ≤ c.hi.val then
        if h4 : c.hi.val ≤ n then
          some ⟨⟨c.lo.val - 1, interior_sub_one_lt h1 h2⟩, ⟨c.hi.val - 1, interior_sub_one_lt h3 h4⟩⟩
        else none
      else none
    else none
  else none

def pruneBoundaryLayer {n : Nat} (lay : Layer (n + 2)) : Layer n := lay.filterMap shiftDownCE
def pruneBoundaryLayered {n : Nat} (L : LayeredNet (n + 2)) : LayeredNet n := L.map pruneBoundaryLayer

/-! ### Headline Theorems -/

/-- Length preservation of sequential tail standardization `stdTail`. -/
theorem stdTail_length {n : Nat} (net : Net n) : (stdTail net).1.length = net.length := by
  sorry

/-- Standardization soundness of `stdTail` for non-degenerate networks (`∀ c ∈ net, c.lo ≠ c.hi`). -/
theorem stdTail_isStandard {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) :
    isStandardNet (stdTail net).1 := by
  sorry

/-- Bijectivity of the output wire-tracking map `(stdTail net).2`. -/
theorem stdTail_perm_bijective {n : Nat} (net : Net n) :
    (∀ x y, (stdTail net).2 x = (stdTail net).2 y → x = y) ∧
    (∀ y, ∃ x, (stdTail net).2 x = y) := by
  sorry

/-- Exact semantic equivalence of `stdTail`: reading `(stdTail net).2 w` on `(stdTail net).1` equals `applyNet net v w`. -/
theorem stdTail_equiv {n : Nat} (net : Net n) (v : Fin n → Bool) (w : Fin n) :
    applyNet (stdTail net).1 v ((stdTail net).2 w) = applyNet net v w := by
  sorry

/-- Layered standardization preserves parallel depth, comparator count, layer disjointness,
    converts every gate to standard orientation, and preserves Boolean semantics via a bijection. -/
theorem stdLayered_sound {n : Nat} (L : LayeredNet n)
    (hdisj : IsDisjointLayeredNet L) (hneq : ∀ lay ∈ L, ∀ c ∈ lay, c.lo ≠ c.hi) :
    (stdLayered L).1.length = L.length ∧
    (flattenLayers (stdLayered L).1).length = (flattenLayers L).length ∧
    IsDisjointLayeredNet (stdLayered L).1 ∧
    IsStandardLayeredNet (stdLayered L).1 ∧
    (∃ inv : Fin n → Fin n,
      (∀ w, inv ((stdLayered L).2 w) = w) ∧ (∀ w, (stdLayered L).2 (inv w) = w)) ∧
    (∀ (v : Fin n → Bool) (w : Fin n),
      applyNet (flattenLayers (stdLayered L).1) v ((stdLayered L).2 w) =
        applyNet (flattenLayers L) v w) := by
  sorry

/-- Lossless canonical search reduction for odd median networks (`2k + 1` wires): any wire-disjoint,
    non-degenerate layered odd-median network reduces to a standard layered network of identical
    depth and comparator count pinned to `oddMid k`. -/
theorem odd_median_canonical_reduction {k : Nat} (L : LayeredNet (2 * k + 1))
    (hdisj : IsDisjointLayeredNet L) (hneq : ∀ lay ∈ L, ∀ c ∈ lay, c.lo ≠ c.hi)
    (m : Fin (2 * k + 1)) (hmed : IsOddMedianNet (flattenLayers L) m) :
    let L' := (stdLayered L).1
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsOddMedianNet (flattenLayers L') (oddMid k) := by
  sorry

/-- Lossless canonical search reduction for even median networks (`2k` wires, `1 ≤ k`): any
    wire-disjoint, non-degenerate layered even-median network reduces to a standard layered
    network of identical depth and comparator count pinned to `{evenMidLo hk, evenMidHi hk}`. -/
theorem even_median_canonical_reduction {k : Nat} (hk : 1 ≤ k) (L : LayeredNet (2 * k))
    (hdisj : IsDisjointLayeredNet L) (hneq : ∀ lay ∈ L, ∀ c ∈ lay, c.lo ≠ c.hi)
    (m1 m2 : Fin (2 * k)) (hmed : IsEvenMedianNet (flattenLayers L) m1 m2) :
    let L' := (stdLayered L).1
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsEvenMedianNet (flattenLayers L') (evenMidLo hk) (evenMidHi hk) := by
  sorry

/-- Final-layer dead-edge elimination: deleting a trailing comparator on `{m1, m2}` preserves `IsEvenMedianNet`. -/
theorem even_median_drop_last_mid {k : Nat} (net : Net (2 * k)) (m1 m2 : Fin (2 * k))
    (c : CE (2 * k)) (hc : (c.lo = m1 ∧ c.hi = m2) ∨ (c.lo = m2 ∧ c.hi = m1))
    (hmed : IsEvenMedianNet (net ++ [c]) m1 m2) :
    IsEvenMedianNet net m1 m2 := by
  sorry

/-- Final-layer off-target elimination: deleting a trailing comparator disjoint from `{m1, m2}` preserves `IsEvenMedianNet`. -/
theorem even_median_drop_last_disjoint {k : Nat} (net : Net (2 * k)) (m1 m2 : Fin (2 * k))
    (c : CE (2 * k)) (h1 : m1 ≠ c.lo ∧ m1 ≠ c.hi) (h2 : m2 ≠ c.lo ∧ m2 ≠ c.hi)
    (hmed : IsEvenMedianNet (net ++ [c]) m1 m2) :
    IsEvenMedianNet net m1 m2 := by
  sorry

/-- Self-dual symmetry soundness for pinned odd median networks under layerwise `CE.stdDual`. -/
theorem odd_median_stdDual_preserves {k : Nat} (L : LayeredNet (2 * k + 1))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsOddMedianNet (flattenLayers L) (oddMid k)) :
    let L' := L.map (List.map CE.stdDual)
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsOddMedianNet (flattenLayers L') (oddMid k) := by
  sorry

/-- Self-dual symmetry soundness for pinned even median networks (`1 ≤ k`) under layerwise `CE.stdDual`. -/
theorem even_median_stdDual_preserves {k : Nat} (hk : 1 ≤ k) (L : LayeredNet (2 * k))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsEvenMedianNet (flattenLayers L) (evenMidLo hk) (evenMidHi hk)) :
    let L' := L.map (List.map CE.stdDual)
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsEvenMedianNet (flattenLayers L') (evenMidLo hk) (evenMidHi hk) := by
  sorry

/-- Unconditional double-deletion monotonicity for odd median networks (`2*(k+1)+1 → 2*k+1`). -/
theorem odd_median_double_deletion {k : Nat} (L : LayeredNet (2 * (k + 1) + 1))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsOddMedianNet (flattenLayers L) (oddMid (k + 1))) :
    let L' := pruneBoundaryLayered L
    L'.length = L.length ∧
    (flattenLayers L').length ≤ (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsOddMedianNet (flattenLayers L') (oddMid k) := by
  sorry

/-- Unconditional double-deletion monotonicity for even median networks (`2*(k+1) → 2*k`, `1 ≤ k`). -/
theorem even_median_double_deletion {k : Nat} (hk : 1 ≤ k) (L : LayeredNet (2 * (k + 1)))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsEvenMedianNet (flattenLayers L) (evenMidLo (Nat.le_succ_of_le hk))
      (evenMidHi (Nat.le_succ_of_le hk))) :
    let L' := pruneBoundaryLayered L
    L'.length = L.length ∧
    (flattenLayers L').length ≤ (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsEvenMedianNet (flattenLayers L') (evenMidLo hk) (evenMidHi hk) := by
  sorry

end MedianOptimality

end
