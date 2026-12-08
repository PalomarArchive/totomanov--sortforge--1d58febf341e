module

/-!
# Structural Symmetry, Duality, Output Pinning, and Tail Standardization for Median Selection Networks

Trusted statement surface for `MedianOptimality` (Anton Totomanov, *Sortforge* Paper 3,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/MedianOptimality.lean`.
-/

@[expose] public section

namespace MedianOptimality

/-! ### Boolean Comparator Networks and Dualities -/

/-- A directed comparator `(lo, hi)` puts `min` on wire `lo` and `max` on wire `hi`.
    It is *standard* when `lo.val < hi.val`. -/
structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

/-- Standard orientation predicate `lo.val < hi.val`. -/
def CE.isStandard {n : Nat} (c : CE n) : Prop := c.lo.val < c.hi.val

/-- Reverse the orientation of comparator `c` from `(lo, hi)` to `(hi, lo)`. -/
def CE.rev {n : Nat} (c : CE n) : CE n := ⟨c.hi, c.lo⟩

/-- Single compare-exchange gate `c` evaluated on a Boolean wire array. -/
def CE.apply {n : Nat} (c : CE n) (v : Fin n → Bool) : Fin n → Bool := fun w =>
  if w = c.lo then (v c.lo && v c.hi)
  else if w = c.hi then (v c.lo || v c.hi)
  else v w

/-- A comparator network represented as a list of sequential comparators. -/
abbrev Net (n : Nat) := List (CE n)

/-- Sequential evaluation of a comparator network on a Boolean wire array. -/
def applyNet {n : Nat} : Net n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | c :: cs, v => applyNet cs (c.apply v)

/-- Reverse every comparator in `net`. -/
def revNet {n : Nat} (net : Net n) : Net n := net.map CE.rev

/-- Every comparator in `net` is standard (`c.lo.val < c.hi.val`). -/
def isStandardNet {n : Nat} (net : Net n) : Prop := ∀ c ∈ net, c.isStandard

/-- Bitwise Boolean complement of wire vector `v`. -/
def compVec {n : Nat} (v : Fin n → Bool) : Fin n → Bool := fun w => !(v w)

/-- Componentwise Boolean order `u ≤ v` (`u w = true → v w = true` for all wires `w`). -/
def leVec {n : Nat} (u v : Fin n → Bool) : Prop := ∀ w : Fin n, u w = true → v w = true

/-- Sorted Boolean vector with `t` leading `false` bits and trailing `true` bits. -/
def sortedVec (n t : Nat) : Fin n → Bool := fun w => decide (t ≤ w.val)

/-! ### Wire Permutations, Left-to-Right Tail Standardization, and Standard Dual -/

/-- Pullback of Boolean wire vector `v` along wire index map `pi`. -/
def permVec {n : Nat} (pi : Fin n → Fin n) (v : Fin n → Bool) : Fin n → Bool := fun w => v (pi w)

/-- Relabel both endpoints of comparator `c` by wire map `pi`. -/
def CE.permute {n : Nat} (pi : Fin n → Fin n) (c : CE n) : CE n := ⟨pi c.lo, pi c.hi⟩

/-- Wire transposition swapping `a` and `b`. -/
def swapFin {n : Nat} (a b w : Fin n) : Fin n := if w = a then b else if w = b then a else w

/-- Fuel-bounded helper for left-to-right tail standardization. -/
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

/-- Left-to-right standardization of a comparator list `net`, returning the standardized network
    and the accumulated wire-tracking map. -/
def stdTail {n : Nat} (net : Net n) : Net n × (Fin n → Fin n) := stdTailAux net.length net

/-- Index bound for wire-order reversal `w ↦ n - 1 - w`. -/
theorem revFin_lt {n : Nat} (w : Fin n) : n - 1 - w.val < n :=
  Nat.lt_of_le_of_lt (Nat.sub_le (n - 1) w.val)
    (Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le w.val) w.isLt) Nat.zero_lt_one)

/-- Reverse wire index `w ↦ n - 1 - w`. -/
def revFin {n : Nat} (w : Fin n) : Fin n := ⟨n - 1 - w.val, revFin_lt w⟩

/-- Simultaneous wire-order reversal and bitwise Boolean complement. -/
def revCompVec {n : Nat} (v : Fin n → Bool) : Fin n → Bool := compVec (permVec revFin v)

/-- Standard dual of comparator `c`: reverse wire indices via `revFin` and flip orientation. -/
def CE.stdDual {n : Nat} (c : CE n) : CE n := (c.permute revFin).rev

/-! ### Headline Theorems -/

/-- Monotonicity: for any comparator network `net` and vectors `u, v` with `leVec u v`,
    `leVec (applyNet net u) (applyNet net v)`. -/
theorem net_monotone {n : Nat} (net : Net n) {u v : Fin n → Bool} (h : leVec u v) :
    leVec (applyNet net u) (applyNet net v) := by
  sorry

/-- `0 ↔ 1` duality: for any non-degenerate network `net` (`∀ c ∈ net, c.lo ≠ c.hi`) and vector `v`,
    evaluating `revNet net` on `compVec v` equals `compVec (applyNet net v)`. -/
theorem net_comp_dual {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (v : Fin n → Bool) :
    applyNet (revNet net) (compVec v) = compVec (applyNet net v) := by
  sorry

/-- Sorted-vector fixed point: for any standard network `net` (`isStandardNet net`) and `t : Nat`,
    `applyNet net (sortedVec n t) = sortedVec n t`. -/
theorem net_sorted_fix {n : Nat} (net : Net n) (hstd : isStandardNet net) (t : Nat) :
    applyNet net (sortedVec n t) = sortedVec n t := by
  sorry

/-- Odd median wire pinning: for any standard network `net` on `2 * k + 1` wires (`isStandardNet net`)
    and wire `m` outputting `false` on `sortedVec (2 * k + 1) (k + 1)` and `true` on
    `sortedVec (2 * k + 1) k`, necessarily `m.val = k`. -/
theorem odd_median_wire_pinned {k : Nat} (net : Net (2 * k + 1)) (hstd : isStandardNet net)
    (m : Fin (2 * k + 1))
    (h_lo : applyNet net (sortedVec (2 * k + 1) (k + 1)) m = false)
    (h_hi : applyNet net (sortedVec (2 * k + 1) k) m = true) :
    m.val = k := by
  sorry

/-- Even median wire pinning: for `1 ≤ k`, any standard network `net` on `2 * k` wires
    (`isStandardNet net`), and distinct wires `m1 ≠ m2` that both output `false` on
    `sortedVec (2 * k) (k + 1)` and both output `true` on `sortedVec (2 * k) (k - 1)`,
    necessarily `{m1.val, m2.val} = {k - 1, k}`. -/
theorem even_median_wires_pinned {k : Nat} (hk : 1 ≤ k) (net : Net (2 * k))
    (hstd : isStandardNet net) (m1 m2 : Fin (2 * k)) (hdiff : m1 ≠ m2)
    (h_lo1 : applyNet net (sortedVec (2 * k) (k + 1)) m1 = false)
    (h_lo2 : applyNet net (sortedVec (2 * k) (k + 1)) m2 = false)
    (h_hi1 : applyNet net (sortedVec (2 * k) (k - 1)) m1 = true)
    (h_hi2 : applyNet net (sortedVec (2 * k) (k - 1)) m2 = true) :
    (m1.val = k - 1 ∧ m2.val = k) ∨ (m1.val = k ∧ m2.val = k - 1) := by
  sorry

/-- Final-layer dead-edge invariance: for distinct wires `a ≠ b` and any Boolean vector `v`,
    applying comparator `⟨a, b⟩` preserves both the all-`false` and all-`true` predicates on `{a, b}`. -/
theorem even_last_layer_mid_redundant {n : Nat} (a b : Fin n) (hab : a ≠ b) (v : Fin n → Bool) :
    let c : CE n := ⟨a, b⟩
    ((c.apply v a = false ∧ c.apply v b = false) ↔ (v a = false ∧ v b = false)) ∧
    ((c.apply v a = true ∧ c.apply v b = true) ↔ (v a = true ∧ v b = true)) := by
  sorry

/-- Single-comparator flip identity: for any non-degenerate comparator `c` (`c.lo ≠ c.hi`) and vector `v`,
    `c.rev.apply v = permVec (swapFin c.lo c.hi) (c.apply v)`. -/
theorem ce_flip_eq_swap {n : Nat} (c : CE n) (hneq : c.lo ≠ c.hi) (v : Fin n → Bool) :
    c.rev.apply v = permVec (swapFin c.lo c.hi) (c.apply v) := by
  sorry

/-- Length preservation of `stdTail`: for any network `net`, `(stdTail net).1.length = net.length`. -/
theorem stdTail_length {n : Nat} (net : Net n) : (stdTail net).1.length = net.length := by
  sorry

/-- Standardization soundness of `stdTail`: for any non-degenerate network `net`
    (`∀ c ∈ net, c.lo ≠ c.hi`), `(stdTail net).1` is a standard network (`isStandardNet`). -/
theorem stdTail_isStandard {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) :
    isStandardNet (stdTail net).1 := by
  sorry

/-- Wire-permutation equivariance: for any bijection `(pi, piInv)` on `Fin n` satisfying
    `∀ w, pi (piInv w) = w` and `∀ w, piInv (pi w) = w`, any network `net`, and any vector `v`,
    `applyNet (net.map (CE.permute pi)) (permVec piInv v) = permVec piInv (applyNet net v)`. -/
theorem net_permute_commute {n : Nat} (pi piInv : Fin n → Fin n)
    (h1 : ∀ w, pi (piInv w) = w) (h2 : ∀ w, piInv (pi w) = w)
    (net : Net n) (v : Fin n → Bool) :
    applyNet (net.map (CE.permute pi)) (permVec piInv v) = permVec piInv (applyNet net v) := by
  sorry

/-- Standard-dual orientation preservation: if comparator `c` is standard (`c.isStandard`),
    then `c.stdDual` is also standard. -/
theorem ce_stdDual_isStandard {n : Nat} (c : CE n) (hstd : c.isStandard) : c.stdDual.isStandard := by
  sorry

/-- Self-dual network equivariance: for any non-degenerate network `net` (`∀ c ∈ net, c.lo ≠ c.hi`)
    and vector `v`, `applyNet (net.map CE.stdDual) (revCompVec v) = revCompVec (applyNet net v)`. -/
theorem net_stdDual_commute {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (v : Fin n → Bool) :
    applyNet (net.map CE.stdDual) (revCompVec v) = revCompVec (applyNet net v) := by
  sorry

end MedianOptimality

end
