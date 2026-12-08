module

/-
  Machine-checked Lean 4 formalization of the universal reduction, standardization,
  duality, dead-edge, backward-cone, and double-deletion monotonicity theorems for
  Median Selection Network Optimality (`DM(N)` and `M_D(N)`).

  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace MedianOptimality

/-- A directed comparator `(lo, hi)` puts `min` on wire `lo` and `max` on wire `hi`.
    It is *standard* when `lo < hi`. -/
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

/-- A comparator network represented as a list of sequential comparators. -/
abbrev Net (n : Nat) := List (CE n)

def applyNet {n : Nat} : Net n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | c :: cs, v => applyNet cs (c.apply v)

def revNet {n : Nat} (net : Net n) : Net n := net.map CE.rev
def isStandardNet {n : Nat} (net : Net n) : Prop := ∀ c ∈ net, c.isStandard
def compVec {n : Nat} (v : Fin n → Bool) : Fin n → Bool := fun w => !(v w)
def leVec {n : Nat} (u v : Fin n → Bool) : Prop := ∀ w : Fin n, u w = true → v w = true

/-- Universal network functoriality: any single-comparator equivariance law lifts to networks. -/
private theorem applyNet_commute {n : Nat} {P : CE n → Prop} (f : CE n → CE n)
    (φ : (Fin n → Bool) → (Fin n → Bool))
    (hstep : ∀ c, P c → ∀ v, (f c).apply (φ v) = φ (c.apply v))
    (net : Net n) (hnet : ∀ c ∈ net, P c) (v : Fin n → Bool) :
    applyNet (net.map f) (φ v) = φ (applyNet net v) := by
  induction net generalizing v with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.map_cons, applyNet]
    rw [hstep c (hnet c (List.mem_cons_self ..)) v]
    exact ih (fun x hx => hnet x (List.mem_cons_of_mem c hx)) (c.apply v)

/-- Theorem 1: Every comparator (and every comparator network) is componentwise monotone. -/
theorem ce_monotone {n : Nat} (c : CE n) {u v : Fin n → Bool} (h : leVec u v) :
    leVec (c.apply u) (c.apply v) := by
  intro w; unfold CE.apply leVec at *; grind

theorem net_monotone {n : Nat} (net : Net n) {u v : Fin n → Bool} (h : leVec u v) :
    leVec (applyNet net u) (applyNet net v) := by
  induction net generalizing u v with
  | nil => exact h
  | cons c cs ih => exact ih (ce_monotone c h)

/-- Theorem 2 (`0 <-> 1` Duality): Complementing inputs and reversing every comparator
    commutes exactly with network evaluation. -/
theorem ce_comp_dual {n : Nat} (c : CE n) (hneq : c.lo ≠ c.hi) (v : Fin n → Bool) :
    c.rev.apply (compVec v) = compVec (c.apply v) := by
  funext w; unfold CE.apply CE.rev compVec; grind

theorem net_comp_dual {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (v : Fin n → Bool) :
    applyNet (revNet net) (compVec v) = compVec (applyNet net v) :=
  applyNet_commute CE.rev compVec ce_comp_dual net hneq v

/-- Theorem 3 (Sorted-Vector Fixed Point): Every standard comparator network leaves every
    already-sorted Boolean vector `0^t 1^{n-t}` completely unchanged. -/
def sortedVec (n t : Nat) : Fin n → Bool := fun w => decide (t ≤ w.val)

theorem ce_sorted_fix {n : Nat} (c : CE n) (hstd : c.isStandard) (t : Nat) :
    c.apply (sortedVec n t) = sortedVec n t := by
  funext w; unfold CE.apply CE.isStandard sortedVec at *; grind

theorem net_sorted_fix {n : Nat} (net : Net n) (hstd : isStandardNet net) (t : Nat) :
    applyNet net (sortedVec n t) = sortedVec n t := by
  induction net with
  | nil => rfl
  | cons c cs ih =>
    simp only [applyNet, ce_sorted_fix c (hstd c (List.mem_cons_self ..)) t]
    exact ih (fun x hx => hstd x (List.mem_cons_of_mem c hx))

/-- Theorem 4 (Standard Median Output Pinning):
    - Odd `n = 2k + 1`: any standard median network outputting on `m` MUST have `m = k`.
    - Even `n = 2k`: any standard median network outputting on distinct `{m1, m2}`
      MUST have `{m1, m2} = {k - 1, k}`. -/
theorem odd_median_wire_pinned {k : Nat} (net : Net (2 * k + 1)) (hstd : isStandardNet net)
    (m : Fin (2 * k + 1))
    (h_lo : applyNet net (sortedVec (2 * k + 1) (k + 1)) m = false)
    (h_hi : applyNet net (sortedVec (2 * k + 1) k) m = true) :
    m.val = k := by
  rw [net_sorted_fix net hstd (k + 1)] at h_lo
  rw [net_sorted_fix net hstd k] at h_hi
  unfold sortedVec at h_lo h_hi; grind

theorem even_median_wires_pinned {k : Nat} (hk : 1 ≤ k) (net : Net (2 * k))
    (hstd : isStandardNet net) (m1 m2 : Fin (2 * k)) (hdiff : m1 ≠ m2)
    (h_lo1 : applyNet net (sortedVec (2 * k) (k + 1)) m1 = false)
    (h_lo2 : applyNet net (sortedVec (2 * k) (k + 1)) m2 = false)
    (h_hi1 : applyNet net (sortedVec (2 * k) (k - 1)) m1 = true)
    (h_hi2 : applyNet net (sortedVec (2 * k) (k - 1)) m2 = true) :
    (m1.val = k - 1 ∧ m2.val = k) ∨ (m1.val = k ∧ m2.val = k - 1) := by
  rw [net_sorted_fix net hstd (k + 1)] at h_lo1 h_lo2
  rw [net_sorted_fix net hstd (k - 1)] at h_hi1 h_hi2
  unfold sortedVec at h_lo1 h_lo2 h_hi1 h_hi2
  have hne : m1.val ≠ m2.val := fun h => hdiff (Fin.ext h)
  grind

/-- Theorem 5 (Even-N Final-Layer Dead-Edge Elimination):
    A comparator `(a, b)` in the final layer preserves both all-0 and all-1 on `{a, b}`. -/
theorem even_last_layer_mid_redundant {n : Nat} (a b : Fin n) (hab : a ≠ b) (v : Fin n → Bool) :
    let c : CE n := ⟨a, b⟩
    ((c.apply v a = false ∧ c.apply v b = false) ↔ (v a = false ∧ v b = false)) ∧
    ((c.apply v a = true ∧ c.apply v b = true) ↔ (v a = true ∧ v b = true)) := by
  dsimp only; unfold CE.apply; grind

/-- Wire permutation action on vectors and comparators, plus transpositions. -/
def permVec {n : Nat} (pi : Fin n → Fin n) (v : Fin n → Bool) : Fin n → Bool := fun w => v (pi w)
def CE.permute {n : Nat} (pi : Fin n → Fin n) (c : CE n) : CE n := ⟨pi c.lo, pi c.hi⟩
def swapFin {n : Nat} (a b w : Fin n) : Fin n := if w = a then b else if w = b then a else w

theorem swapFin_involutive {n : Nat} (a b w : Fin n) : swapFin a b (swapFin a b w) = w := by
  unfold swapFin; grind

theorem ce_permute_commute {n : Nat} (pi piInv : Fin n → Fin n)
    (h1 : ∀ w, pi (piInv w) = w) (h2 : ∀ w, piInv (pi w) = w)
    (c : CE n) (v : Fin n → Bool) :
    (c.permute pi).apply (permVec piInv v) = permVec piInv (c.apply v) := by
  funext w; unfold CE.apply CE.permute permVec; grind

/-- Theorem 6 (Left-to-Right Tail Standardization):
    Flipping a reversed comparator equals applying it standardly and swapping the remaining tail. -/
theorem ce_flip_eq_swap {n : Nat} (c : CE n) (hneq : c.lo ≠ c.hi) (v : Fin n → Bool) :
    c.rev.apply v = permVec (swapFin c.lo c.hi) (c.apply v) := by
  funext w; unfold CE.apply CE.rev permVec swapFin; grind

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

/-- Left-to-right standardization of ANY tail `net` without touching any preceding prefix. -/
def stdTail {n : Nat} (net : Net n) : Net n × (Fin n → Fin n) := stdTailAux net.length net

private theorem stdTailAux_length {n : Nat} :
    ∀ (fuel : Nat) (net : Net n), net.length = fuel → (stdTailAux fuel net).1.length = net.length
  | 0, [], _ => rfl
  | 0, _ :: _, h => nomatch h
  | _ + 1, [], h => nomatch h
  | fuel + 1, c :: cs, h => by
    have hcs : cs.length = fuel := Nat.succ.inj h
    unfold stdTailAux; split
    · simp [stdTailAux_length fuel cs hcs]
    · simp [stdTailAux_length fuel (cs.map (CE.permute (swapFin c.lo c.hi))) (by simp [List.length_map, hcs])]

theorem stdTail_length {n : Nat} (net : Net n) : (stdTail net).1.length = net.length :=
  stdTailAux_length net.length net rfl

private theorem stdTailAux_isStandard {n : Nat} :
    ∀ (fuel : Nat) (net : Net n), net.length = fuel → (∀ c ∈ net, c.lo ≠ c.hi) →
      isStandardNet (stdTailAux fuel net).1
  | 0, [], _, _ => fun _ hx => by simp [stdTailAux] at hx
  | 0, _ :: _, h, _ => nomatch h
  | _ + 1, [], h, _ => nomatch h
  | fuel + 1, c :: cs, h, hneq => by
    have hcs : cs.length = fuel := Nat.succ.inj h
    unfold stdTailAux; split
    · rename_i hlt; intro x hx
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact hlt
      · exact stdTailAux_isStandard fuel cs hcs (fun y hy => hneq y (List.mem_cons_of_mem c hy)) x hx'
    · rename_i hnot
      have hne := hneq c (List.mem_cons_self ..)
      have hrev : c.rev.isStandard := by
        unfold CE.isStandard CE.rev; dsimp only; have : c.lo.val ≠ c.hi.val := fun h => hne (Fin.ext h); omega
      let sw := swapFin c.lo c.hi
      have hneq' : ∀ y ∈ cs.map (CE.permute sw), y.lo ≠ y.hi := by
        intro y hy; rcases List.mem_map.mp hy with ⟨z, hz, rfl⟩; intro heq
        exact hneq z (List.mem_cons_of_mem c hz) (by simpa [CE.permute, sw, swapFin_involutive] using congrArg sw heq)
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact hrev
      · exact stdTailAux_isStandard fuel (cs.map (CE.permute sw)) (by simp [List.length_map, hcs]) hneq' x hx'

theorem stdTail_isStandard {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) :
    isStandardNet (stdTail net).1 :=
  stdTailAux_isStandard net.length net rfl hneq

/-- Theorem 7 (Double-Deletion Monotonicity Corollaries for `DM(13..16)`). -/
theorem dm_monotonicity_corollary {dm14 dm16 : Nat}
    (h_mono : dm14 ≤ dm16) (h_lb : 8 ≤ dm14) (h_ub14 : dm14 ≤ 8) (h_ub16 : dm16 ≤ 8) :
    dm14 = 8 ∧ dm16 = 8 := by omega

theorem dm13_dm15_corollary {dm13 dm15 : Nat}
    (h_mono : dm13 ≤ dm15) (h_lb : 9 ≤ dm13) (h_ub13 : dm13 ≤ 9) (h_ub15 : dm15 ≤ 9) :
    dm13 = 9 ∧ dm15 = 9 := by omega

/-- Theorem 8 (Channel-Permutation Equivariance for Prefix Window Optimization). -/
theorem net_permute_commute {n : Nat} (pi piInv : Fin n → Fin n)
    (h1 : ∀ w, pi (piInv w) = w) (h2 : ∀ w, piInv (pi w) = w)
    (net : Net n) (v : Fin n → Bool) :
    applyNet (net.map (CE.permute pi)) (permVec piInv v) = permVec piInv (applyNet net v) :=
  applyNet_commute (P := fun _ => True) (CE.permute pi) (permVec piInv)
    (fun c _ => ce_permute_commute pi piInv h1 h2 c) net (fun _ _ => trivial) v

/-- Index bound for wire-order reversal `w ↦ n - 1 - w`. -/
theorem revFin_lt {n : Nat} (w : Fin n) : n - 1 - w.val < n :=
  Nat.lt_of_le_of_lt (Nat.sub_le (n - 1) w.val)
    (Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le w.val) w.isLt) Nat.zero_lt_one)

/-- Reverse wire index `w ↦ n - 1 - w`, complement-reversal, and standard dual comparator. -/
def revFin {n : Nat} (w : Fin n) : Fin n := ⟨n - 1 - w.val, revFin_lt w⟩
theorem revFin_involutive {n : Nat} (w : Fin n) : revFin (revFin w) = w := by
  apply Fin.ext; simp only [revFin]; omega

def revCompVec {n : Nat} (v : Fin n → Bool) : Fin n → Bool := compVec (permVec revFin v)
def CE.stdDual {n : Nat} (c : CE n) : CE n := (c.permute revFin).rev

theorem ce_stdDual_isStandard {n : Nat} (c : CE n) (hstd : c.isStandard) : c.stdDual.isStandard := by
  unfold CE.stdDual CE.isStandard CE.rev CE.permute revFin at *; dsimp only; omega

/-- Theorem 9 (Self-Dual Last-Layer Symmetry for Odd Median). -/
theorem ce_stdDual_commute {n : Nat} (c : CE n) (hneq : c.lo ≠ c.hi) (v : Fin n → Bool) :
    c.stdDual.apply (revCompVec v) = revCompVec (c.apply v) := by
  unfold CE.stdDual revCompVec
  have hneq' : (c.permute revFin).lo ≠ (c.permute revFin).hi := fun heq =>
    hneq (by simpa [CE.permute, revFin_involutive] using congrArg revFin heq)
  rw [ce_comp_dual (c.permute revFin) hneq' (permVec revFin v),
      ce_permute_commute revFin revFin revFin_involutive revFin_involutive c v]

theorem net_stdDual_commute {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (v : Fin n → Bool) :
    applyNet (net.map CE.stdDual) (revCompVec v) = revCompVec (applyNet net v) :=
  applyNet_commute CE.stdDual revCompVec ce_stdDual_commute net hneq v

/-! ### Theorem 6b: Bijectivity and Exact Semantic Equivalence of `stdTail` -/

private theorem ce_flip_eq_swap_any {n : Nat} (c : CE n) (v : Fin n → Bool) :
    c.rev.apply v = permVec (swapFin c.lo c.hi) (c.apply v) := by
  funext w; unfold CE.apply CE.rev permVec swapFin; grind

private theorem stdTailAux_perm_inv {n : Nat} :
    ∀ (fuel : Nat) (net : Net n),
      ∃ inv : Fin n → Fin n,
        (∀ w, inv ((stdTailAux fuel net).2 w) = w) ∧
        (∀ w, (stdTailAux fuel net).2 (inv w) = w)
  | 0, _ => ⟨id, fun _ => rfl, fun _ => rfl⟩
  | _ + 1, [] => ⟨id, fun _ => rfl, fun _ => rfl⟩
  | fuel + 1, c :: cs => by
    unfold stdTailAux; split
    · exact stdTailAux_perm_inv fuel cs
    · let sw := swapFin c.lo c.hi
      rcases stdTailAux_perm_inv fuel (cs.map (CE.permute sw)) with ⟨pInv, h1, h2⟩
      exact ⟨fun w => sw (pInv w),
             fun w => by dsimp only; rw [h1 (sw w)]; exact swapFin_involutive c.lo c.hi w,
             fun w => by dsimp only; rw [swapFin_involutive c.lo c.hi (pInv w), h2 w]⟩

/-- The output wire map `(stdTail net).2` has an explicit two-sided inverse. -/
theorem stdTail_perm_inv {n : Nat} (net : Net n) :
    ∃ inv : Fin n → Fin n,
      (∀ w, inv ((stdTail net).2 w) = w) ∧
      (∀ w, (stdTail net).2 (inv w) = w) :=
  stdTailAux_perm_inv net.length net

/-- The output wire map `(stdTail net).2` is bijective (injective and surjective). -/
theorem stdTail_perm_bijective {n : Nat} (net : Net n) :
    (∀ x y, (stdTail net).2 x = (stdTail net).2 y → x = y) ∧
    (∀ y, ∃ x, (stdTail net).2 x = y) := by
  rcases stdTail_perm_inv net with ⟨inv, h1, h2⟩
  exact ⟨fun x y h => by simpa [h1] using congrArg inv h, fun y => ⟨inv y, h2 y⟩⟩

private theorem stdTailAux_equiv {n : Nat} :
    ∀ (fuel : Nat) (net : Net n), net.length = fuel →
      ∀ (v : Fin n → Bool) (w : Fin n),
        applyNet (stdTailAux fuel net).1 v ((stdTailAux fuel net).2 w) = applyNet net v w
  | 0, [], _, _, _ => rfl
  | 0, _ :: _, h, _, _ => nomatch h
  | _ + 1, [], h, _, _ => nomatch h
  | fuel + 1, c :: cs, h, v, w => by
    have hcs : cs.length = fuel := Nat.succ.inj h
    unfold stdTailAux; split
    · simp only [applyNet]
      exact stdTailAux_equiv fuel cs hcs (c.apply v) w
    · let sw := swapFin c.lo c.hi
      have hlen' : (cs.map (CE.permute sw)).length = fuel := by simp [List.length_map, hcs]
      simp only [applyNet]
      rw [ce_flip_eq_swap_any c v,
          stdTailAux_equiv fuel (cs.map (CE.permute sw)) hlen' (permVec sw (c.apply v)) (sw w),
          net_permute_commute sw sw (swapFin_involutive c.lo c.hi) (swapFin_involutive c.lo c.hi) cs (c.apply v)]
      simp only [permVec, sw, swapFin_involutive]

/-- Exact semantic equivalence of left-to-right tail standardization:
    evaluating `(stdTail net).1` on any input `v` and reading wire `(stdTail net).2 w`
    yields the exact output of `net` on wire `w`. -/
theorem stdTail_equiv {n : Nat} (net : Net n) (v : Fin n → Bool) (w : Fin n) :
    applyNet (stdTail net).1 v ((stdTail net).2 w) = applyNet net v w :=
  stdTailAux_equiv net.length net rfl v w

#print axioms stdTail_perm_inv
#print axioms stdTail_perm_bijective
#print axioms stdTail_equiv

/-! ### Theorem 10: Formal Boolean Median Specification, Layered Standardization, and Lossless Search Reductions -/

/-- Number of `true` entries in `v` across indices `< m`. -/
def countOnesUpTo {n : Nat} (v : Fin n → Bool) : (m : Nat) → m ≤ n → Nat
  | 0, _ => 0
  | m + 1, h => countOnesUpTo v m (Nat.le_of_succ_le h) + if v ⟨m, h⟩ then 1 else 0

/-- Total number of `true` entries (Hamming weight) of Boolean wire vector `v`. -/
def countOnes {n : Nat} (v : Fin n → Bool) : Nat :=
  countOnesUpTo v n (Nat.le_refl n)

/-- Pure index bound `k < 2 * k + 1`. -/
theorem oddMid_lt (k : Nat) : k < 2 * k + 1 :=
  Nat.lt_succ_of_le (Nat.le_mul_of_pos_left k (Nat.zero_lt_two))

/-- Pure index bound `k - 1 < 2 * k` for `1 ≤ k`. -/
theorem evenMidLo_lt {k : Nat} (hk : 1 ≤ k) : k - 1 < 2 * k :=
  Nat.lt_of_lt_of_le (Nat.sub_lt hk Nat.zero_lt_one) (Nat.le_mul_of_pos_left k (Nat.zero_lt_two))

/-- Pure index bound `k < 2 * k` for `1 ≤ k`. -/
theorem evenMidHi_lt {k : Nat} (hk : 1 ≤ k) : k < 2 * k :=
  Nat.lt_of_lt_of_le (Nat.lt_add_of_pos_left hk)
    (Nat.le_of_eq (Nat.two_mul k).symm)

/-- Pure index bound `x - 1 < n` when `1 ≤ x` and `x ≤ n`. -/
theorem interior_sub_one_lt {n x : Nat} (h1 : 1 ≤ x) (h2 : x ≤ n) : x - 1 < n :=
  Nat.sub_lt_left_of_lt_add h1 (Nat.add_comm n 1 ▸ Nat.lt_succ_of_le h2)

/-- Canonical central wire `k` for odd `n = 2 * k + 1`. -/
def oddMid (k : Nat) : Fin (2 * k + 1) := ⟨k, oddMid_lt k⟩

/-- Canonical lower central wire `k - 1` for even `n = 2 * k` (`1 ≤ k`). -/
def evenMidLo {k : Nat} (hk : 1 ≤ k) : Fin (2 * k) := ⟨k - 1, evenMidLo_lt hk⟩

/-- Canonical upper central wire `k` for even `n = 2 * k` (`1 ≤ k`). -/
def evenMidHi {k : Nat} (hk : 1 ≤ k) : Fin (2 * k) := ⟨k, evenMidHi_lt hk⟩

/-- Exact Boolean odd-median specification: for every Boolean input `v`, wire `m` outputs `true`
    iff `v` has at least `k + 1` ones (equivalently, outputs the exact median of `2 * k + 1` bits). -/
def IsOddMedianNet {k : Nat} (net : Net (2 * k + 1)) (m : Fin (2 * k + 1)) : Prop :=
  ∀ v : Fin (2 * k + 1) → Bool, applyNet net v m = decide (k + 1 ≤ countOnes v)

/-- Exact Boolean unordered even-median specification: distinct wires `{m1, m2}` output `{false, false}`
    when `countOnes v ≤ k - 1`, `{false, true}` when `countOnes v = k`, and `{true, true}` when
    `countOnes v ≥ k + 1`. Equivalently, `out m1 && out m2` and `out m1 || out m2` equal the two
    central threshold predicates `k + 1 ≤ countOnes v` and `k ≤ countOnes v`. -/
def IsEvenMedianNet {k : Nat} (net : Net (2 * k)) (m1 m2 : Fin (2 * k)) : Prop :=
  m1 ≠ m2 ∧
  ∀ v : Fin (2 * k) → Bool,
    (applyNet net v m1 && applyNet net v m2) = decide (k + 1 ≤ countOnes v) ∧
    (applyNet net v m1 || applyNet net v m2) = decide (k ≤ countOnes v)

/-- A single parallel layer of comparators, and a layered comparator network (depth = `L.length`). -/
abbrev Layer (n : Nat) := List (CE n)
abbrev LayeredNet (n : Nat) := List (Layer n)

/-- Two comparators are wire-disjoint when they share no endpoint wires. -/
def CE.disjoint {n : Nat} (c1 c2 : CE n) : Prop :=
  c1.lo ≠ c2.lo ∧ c1.lo ≠ c2.hi ∧ c1.hi ≠ c2.lo ∧ c1.hi ≠ c2.hi

/-- A layer is wire-disjoint when all its comparators are pairwise wire-disjoint. -/
def IsDisjointLayer {n : Nat} : Layer n → Prop
  | [] => True
  | c :: cs => (∀ d ∈ cs, c.disjoint d) ∧ IsDisjointLayer cs

/-- Every layer of a layered network is wire-disjoint. -/
def IsDisjointLayeredNet {n : Nat} (L : LayeredNet n) : Prop :=
  ∀ lay ∈ L, IsDisjointLayer lay

/-- Every comparator in every layer of `L` is standard (`lo < hi`). -/
def IsStandardLayeredNet {n : Nat} (L : LayeredNet n) : Prop :=
  ∀ lay ∈ L, isStandardNet lay

/-- Flatten a layered comparator network into a sequential comparator list. -/
def flattenLayers {n : Nat} : LayeredNet n → Net n
  | [] => []
  | lay :: rest => lay ++ flattenLayers rest

/-- Standardize one wire-disjoint layer in place, returning the standardized layer and its
    accumulated product of disjoint transpositions. -/
def stdLayer {n : Nat} : Layer n → Layer n × (Fin n → Fin n)
  | [] => ([], id)
  | c :: cs =>
    let (cs', p) := stdLayer cs
    if c.lo.val < c.hi.val then
      (c :: cs', p)
    else
      (c.rev :: cs', fun w => p (swapFin c.lo c.hi w))

/-- Fuel-bounded helper for left-to-right layered standardization (preserving both parallel depth
    and total comparator count). -/
def stdLayeredAux {n : Nat} : Nat → LayeredNet n → LayeredNet n × (Fin n → Fin n)
  | 0, _ => ([], id)
  | _ + 1, [] => ([], id)
  | fuel + 1, lay :: rest =>
    let (lay', p1) := stdLayer lay
    let (rest', p2) := stdLayeredAux fuel (rest.map (List.map (CE.permute p1)))
    (lay' :: rest', fun w => p2 (p1 w))

/-- Left-to-right layered standardization of `L`, returning a standardized layered network of
    identical depth and comparator count along with its bijective output wire map. -/
def stdLayered {n : Nat} (L : LayeredNet n) : LayeredNet n × (Fin n → Fin n) :=
  stdLayeredAux L.length L

/-- Double-sided constant padding of an `n`-wire Boolean vector with leading `false` (wire `0`)
    and trailing `true` (wire `n + 1`). -/
def pad01 {n : Nat} (v : Fin n → Bool) : Fin (n + 2) → Bool := fun w =>
  if h1 : 1 ≤ w.val then
    if h2 : w.val ≤ n then v ⟨w.val - 1, interior_sub_one_lt h1 h2⟩
    else true
  else false

/-- Prune a comparator touching boundary wires `0` or `n + 1`, shifting interior wires down by `1`. -/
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

/-- Boundary-wire pruning on a single layer and on a layered network. -/
def pruneBoundaryLayer {n : Nat} (lay : Layer (n + 2)) : Layer n :=
  lay.filterMap shiftDownCE

def pruneBoundaryLayered {n : Nat} (L : LayeredNet (n + 2)) : LayeredNet n :=
  L.map pruneBoundaryLayer

/-! #### Internal Helper Lemmas for `countOnes`, `stdLayer`, `stdLayered`, and `pad01` -/

private theorem applyNet_append {n : Nat} (a b : Net n) (v : Fin n → Bool) :
    applyNet (a ++ b) v = applyNet b (applyNet a v) := by
  induction a generalizing v with
  | nil => rfl
  | cons c cs ih => exact ih (c.apply v)

private theorem countOnesUpTo_sortedVec (n t : Nat) :
    ∀ (m : Nat) (hm : m ≤ n), countOnesUpTo (sortedVec n t) m hm = m - min m t
  | 0, _ => rfl
  | m + 1, hm => by
    unfold countOnesUpTo
    rw [countOnesUpTo_sortedVec n t m (Nat.le_of_succ_le hm)]
    unfold sortedVec; dsimp only
    by_cases h : t ≤ m <;> simp [h] <;> omega

private theorem countOnes_sortedVec (n t : Nat) (ht : t ≤ n) :
    countOnes (sortedVec n t) = n - t := by
  unfold countOnes
  rw [countOnesUpTo_sortedVec n t n (Nat.le_refl n)]
  omega

private theorem countOnesUpTo_add_comp {n : Nat} (v : Fin n → Bool) :
    ∀ (m : Nat) (hm : m ≤ n),
      countOnesUpTo v m hm + countOnesUpTo (compVec v) m hm = m
  | 0, _ => rfl
  | m + 1, hm => by
    have ih := countOnesUpTo_add_comp v m (Nat.le_of_succ_le hm)
    change countOnesUpTo v m (Nat.le_of_succ_le hm) + (if v ⟨m, hm⟩ then 1 else 0) +
      (countOnesUpTo (compVec v) m (Nat.le_of_succ_le hm) + (if !(v ⟨m, hm⟩) then 1 else 0)) = m + 1
    cases v ⟨m, hm⟩ <;> simp <;> omega

private theorem countOnesUpTo_rev_aux {n : Nat} (v : Fin n → Bool) :
    ∀ (a b : Nat) (ha : a ≤ n) (hb : b ≤ n), a + b = n →
      countOnesUpTo (permVec revFin v) a ha + countOnesUpTo v b hb = countOnesUpTo v n (Nat.le_refl n)
  | 0, b, _, hb, hab => by
    have hbn : b = n := by omega
    subst hbn; simp [countOnesUpTo]
  | a + 1, b, ha, hb, hab => by
    have hb1 : b + 1 ≤ n := by omega
    have ih := countOnesUpTo_rev_aux v a (b + 1) (Nat.le_of_succ_le ha) hb1 (by omega)
    have hstep1 : countOnesUpTo (permVec revFin v) (a + 1) ha =
        countOnesUpTo (permVec revFin v) a (Nat.le_of_succ_le ha) + if permVec revFin v ⟨a, ha⟩ then 1 else 0 := rfl
    have hstep2 : countOnesUpTo v (b + 1) hb1 =
        countOnesUpTo v b hb + if v ⟨b, hb1⟩ then 1 else 0 := rfl
    have hidx : revFin ⟨a, ha⟩ = ⟨b, hb1⟩ := by
      apply Fin.ext; unfold revFin; dsimp only; omega
    rw [hstep1]
    rw [hstep2] at ih
    simp only [permVec, hidx]
    omega

private theorem countOnes_perm_revFin {n : Nat} (v : Fin n → Bool) :
    countOnes (permVec revFin v) = countOnes v := by
  unfold countOnes
  have h := countOnesUpTo_rev_aux v n 0 (Nat.le_refl n) (Nat.zero_le n) (by omega)
  simp [countOnesUpTo] at h
  exact h

private theorem countOnes_revCompVec {n : Nat} (v : Fin n → Bool) :
    countOnes (revCompVec v) = n - countOnes v := by
  unfold revCompVec countOnes
  have hsum := countOnesUpTo_add_comp (permVec revFin v) n (Nat.le_refl n)
  have hrev := countOnes_perm_revFin v
  unfold countOnes at hrev
  omega

private theorem countOnesUpTo_pad01_inner {n : Nat} (v : Fin n → Bool) :
    ∀ (m : Nat) (hm : m ≤ n),
      countOnesUpTo (pad01 v) (m + 1) (by omega) = countOnesUpTo v m hm
  | 0, _ => by
    simp [countOnesUpTo, pad01]
  | m + 1, hm => by
    unfold countOnesUpTo
    rw [countOnesUpTo_pad01_inner v m (Nat.le_of_succ_le hm)]
    unfold pad01
    have h1 : 1 ≤ m + 1 := by omega
    have h2 : m + 1 ≤ n := hm
    simp [h1, h2]

private theorem countOnes_pad01 {n : Nat} (v : Fin n → Bool) :
    countOnes (pad01 v) = countOnes v + 1 := by
  unfold countOnes
  have hstep : countOnesUpTo (pad01 v) (n + 2) (Nat.le_refl _) =
      countOnesUpTo (pad01 v) (n + 1) (by omega) + if pad01 v ⟨n + 1, by omega⟩ then 1 else 0 := rfl
  rw [hstep, countOnesUpTo_pad01_inner v n (Nat.le_refl n)]
  unfold pad01
  have h1 : 1 ≤ n + 1 := by omega
  have h2 : ¬ (n + 1 ≤ n) := by omega
  simp [h1, h2]

private theorem stdLayer_length {n : Nat} (lay : Layer n) : (stdLayer lay).1.length = lay.length := by
  induction lay with
  | nil => rfl
  | cons c cs ih =>
    unfold stdLayer; dsimp only; split <;> simp [ih]

private theorem stdLayer_isStandard {n : Nat} (lay : Layer n) (hneq : ∀ c ∈ lay, c.lo ≠ c.hi) :
    isStandardNet (stdLayer lay).1 := by
  induction lay with
  | nil => intro _ hx; simp [stdLayer] at hx
  | cons c cs ih =>
    unfold stdLayer; dsimp only; split
    · rename_i hlt; intro x hx
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact hlt
      · exact ih (fun y hy => hneq y (List.mem_cons_of_mem c hy)) x hx'
    · rename_i hnot
      have hne := hneq c (List.mem_cons_self ..)
      have hrev : c.rev.isStandard := by
        unfold CE.isStandard CE.rev; dsimp only
        have : c.lo.val ≠ c.hi.val := fun h => hne (Fin.ext h); omega
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx'
      · exact hrev
      · exact ih (fun y hy => hneq y (List.mem_cons_of_mem c hy)) x hx'

private theorem stdLayer_mem_endpoints {n : Nat} :
    ∀ (lay : Layer n) (d : CE n), d ∈ (stdLayer lay).1 →
      ∃ c ∈ lay, (d = c ∨ d = c.rev)
  | [], _, h => by simp [stdLayer] at h
  | c :: cs, d, h => by
    unfold stdLayer at h; dsimp only at h; split at h
    · rcases List.mem_cons.mp h with heq | h'
      · exact ⟨c, List.mem_cons_self .., Or.inl heq⟩
      · rcases stdLayer_mem_endpoints cs d h' with ⟨c0, hc0, hd⟩
        exact ⟨c0, List.mem_cons_of_mem c hc0, hd⟩
    · rcases List.mem_cons.mp h with heq | h'
      · exact ⟨c, List.mem_cons_self .., Or.inr heq⟩
      · rcases stdLayer_mem_endpoints cs d h' with ⟨c0, hc0, hd⟩
        exact ⟨c0, List.mem_cons_of_mem c hc0, hd⟩

private theorem ce_disjoint_rev_left {n : Nat} {c1 c2 : CE n} (h : c1.disjoint c2) : c1.rev.disjoint c2 := by
  unfold CE.disjoint CE.rev at *; dsimp only; exact ⟨h.2.2.1, h.2.2.2, h.1, h.2.1⟩

private theorem ce_disjoint_rev_right {n : Nat} {c1 c2 : CE n} (h : c1.disjoint c2) : c1.disjoint c2.rev := by
  unfold CE.disjoint CE.rev at *; dsimp only; exact ⟨h.2.1, h.1, h.2.2.2, h.2.2.1⟩

private theorem stdLayer_isDisjoint {n : Nat} :
    ∀ (lay : Layer n), IsDisjointLayer lay → IsDisjointLayer (stdLayer lay).1
  | [], _ => trivial
  | c :: cs, ⟨hdisj, hcs⟩ => by
    unfold stdLayer; dsimp only; split
    · refine ⟨?_, stdLayer_isDisjoint cs hcs⟩
      intro d hd
      rcases stdLayer_mem_endpoints cs d hd with ⟨c0, hc0, heq | heq⟩
      · rw [heq]; exact hdisj c0 hc0
      · rw [heq]; exact ce_disjoint_rev_right (hdisj c0 hc0)
    · refine ⟨?_, stdLayer_isDisjoint cs hcs⟩
      intro d hd
      rcases stdLayer_mem_endpoints cs d hd with ⟨c0, hc0, heq | heq⟩
      · rw [heq]; exact ce_disjoint_rev_left (hdisj c0 hc0)
      · rw [heq]; exact ce_disjoint_rev_left (ce_disjoint_rev_right (hdisj c0 hc0))

private theorem stdLayer_fixes_disjoint {n : Nat} :
    ∀ (lay : Layer n) (w : Fin n),
      (∀ d ∈ lay, w ≠ d.lo ∧ w ≠ d.hi) → (stdLayer lay).2 w = w
  | [], _, _ => rfl
  | c :: cs, w, hw => by
    have hwc := hw c (List.mem_cons_self ..)
    have ih := stdLayer_fixes_disjoint cs w (fun d hd => hw d (List.mem_cons_of_mem c hd))
    unfold stdLayer; dsimp only; split
    · exact ih
    · dsimp only
      have hsw : swapFin c.lo c.hi w = w := by unfold swapFin; grind
      rw [hsw]; exact ih

private theorem stdLayer_involutive {n : Nat} :
    ∀ (lay : Layer n), IsDisjointLayer lay → ∀ w : Fin n, (stdLayer lay).2 ((stdLayer lay).2 w) = w
  | [], _, _ => rfl
  | c :: cs, ⟨hdisj, hcs⟩, w => by
    have ih := stdLayer_involutive cs hcs
    have hp_lo : (stdLayer cs).2 c.lo = c.lo :=
      stdLayer_fixes_disjoint cs c.lo (fun d hd => ⟨(hdisj d hd).1, (hdisj d hd).2.1⟩)
    have hp_hi : (stdLayer cs).2 c.hi = c.hi :=
      stdLayer_fixes_disjoint cs c.hi (fun d hd => ⟨(hdisj d hd).2.2.1, (hdisj d hd).2.2.2⟩)
    unfold stdLayer; dsimp only; split
    · exact ih w
    · dsimp only
      by_cases hw1 : w = c.lo
      · subst hw1
        have hs1 : swapFin c.lo c.hi c.lo = c.hi := by unfold swapFin; simp
        have hs2 : swapFin c.lo c.hi c.hi = c.lo := by unfold swapFin; grind
        rw [hs1, hp_hi, hs2, hp_lo]
      · by_cases hw2 : w = c.hi
        · subst hw2
          have hs1 : swapFin c.lo c.hi c.hi = c.lo := by unfold swapFin; grind
          have hs2 : swapFin c.lo c.hi c.lo = c.hi := by unfold swapFin; simp
          rw [hs1, hp_lo, hs2, hp_hi]
        · have hs1 : swapFin c.lo c.hi w = w := by unfold swapFin; grind
          have hpw_ne_lo : (stdLayer cs).2 w ≠ c.lo := fun h =>
            hw1 (by have := congrArg (stdLayer cs).2 h; rw [ih w, hp_lo] at this; exact this)
          have hpw_ne_hi : (stdLayer cs).2 w ≠ c.hi := fun h =>
            hw2 (by have := congrArg (stdLayer cs).2 h; rw [ih w, hp_hi] at this; exact this)
          have hs2 : swapFin c.lo c.hi ((stdLayer cs).2 w) = (stdLayer cs).2 w := by
            unfold swapFin; grind
          rw [hs1, hs2, ih w]

private theorem map_permute_disjoint_id {n : Nat} (a b : Fin n) :
    ∀ (cs : Layer n), (∀ d ∈ cs, a ≠ d.lo ∧ a ≠ d.hi ∧ b ≠ d.lo ∧ b ≠ d.hi) →
      cs.map (CE.permute (swapFin a b)) = cs
  | [], _ => rfl
  | d :: ds, h => by
    have hd := h d (List.mem_cons_self ..)
    have hperm : d.permute (swapFin a b) = d := by
      cases d; unfold CE.permute swapFin; simp [hd.1.symm, hd.2.1.symm, hd.2.2.1.symm, hd.2.2.2.symm]
    simp [List.map_cons, hperm, map_permute_disjoint_id a b ds (fun x hx => h x (List.mem_cons_of_mem d hx))]

private theorem stdLayer_equiv {n : Nat} :
    ∀ (lay : Layer n), IsDisjointLayer lay →
      ∀ (v : Fin n → Bool) (w : Fin n),
        applyNet (stdLayer lay).1 v ((stdLayer lay).2 w) = applyNet lay v w
  | [], _, _, _ => rfl
  | c :: cs, ⟨hdisj, hcs⟩, v, w => by
    unfold stdLayer; dsimp only; split
    · simp only [applyNet]
      exact stdLayer_equiv cs hcs (c.apply v) w
    · let sw := swapFin c.lo c.hi
      simp only [applyNet]
      rw [ce_flip_eq_swap_any c v, stdLayer_equiv cs hcs (permVec sw (c.apply v)) (sw w)]
      have hmap : cs.map (CE.permute sw) = cs :=
        map_permute_disjoint_id c.lo c.hi cs hdisj
      have hcomm := net_permute_commute sw sw (swapFin_involutive c.lo c.hi) (swapFin_involutive c.lo c.hi) cs (c.apply v)
      rw [hmap] at hcomm
      rw [hcomm]
      simp [permVec, sw, swapFin_involutive]

private theorem stdLayer_apply_eq_permVec {n : Nat} (lay : Layer n) (hdisj : IsDisjointLayer lay)
    (v : Fin n → Bool) :
    applyNet (stdLayer lay).1 v = permVec (stdLayer lay).2 (applyNet lay v) := by
  funext w
  have hinv := stdLayer_involutive lay hdisj w
  have heq := stdLayer_equiv lay hdisj v ((stdLayer lay).2 w)
  rw [hinv] at heq
  exact heq

private theorem isDisjointLayer_map_permute {n : Nat} (pi piInv : Fin n → Fin n)
    (hinv : ∀ w, piInv (pi w) = w) :
    ∀ (lay : Layer n), IsDisjointLayer lay → IsDisjointLayer (lay.map (CE.permute pi))
  | [], _ => trivial
  | c :: cs, ⟨hdisj, hcs⟩ => by
    refine ⟨?_, isDisjointLayer_map_permute pi piInv hinv cs hcs⟩
    intro d hd
    rcases List.mem_map.mp hd with ⟨d0, hd0, rfl⟩
    have h0 := hdisj d0 hd0
    have hinj : ∀ x y, pi x = pi y → x = y := fun x y h => by simpa [hinv] using congrArg piInv h
    unfold CE.disjoint CE.permute at *; dsimp only
    exact ⟨fun h => h0.1 (hinj _ _ h), fun h => h0.2.1 (hinj _ _ h),
           fun h => h0.2.2.1 (hinj _ _ h), fun h => h0.2.2.2 (hinj _ _ h)⟩

private theorem stdLayeredAux_depth {n : Nat} :
    ∀ (fuel : Nat) (L : LayeredNet n), L.length = fuel → (stdLayeredAux fuel L).1.length = L.length
  | 0, [], _ => rfl
  | 0, _ :: _, h => nomatch h
  | _ + 1, [], h => nomatch h
  | fuel + 1, lay :: rest, h => by
    have hr : rest.length = fuel := Nat.succ.inj h
    unfold stdLayeredAux; dsimp only
    simp [stdLayeredAux_depth fuel (rest.map (List.map (CE.permute (stdLayer lay).2))) (by simp [hr])]

private theorem flattenLayers_map_permute {n : Nat} (pi : Fin n → Fin n) :
    ∀ (L : LayeredNet n),
      flattenLayers (L.map (List.map (CE.permute pi))) = (flattenLayers L).map (CE.permute pi)
  | [] => rfl
  | lay :: rest => by
    simp [flattenLayers, List.map_append, flattenLayers_map_permute pi rest]

private theorem stdLayeredAux_size {n : Nat} :
    ∀ (fuel : Nat) (L : LayeredNet n), L.length = fuel →
      (flattenLayers (stdLayeredAux fuel L).1).length = (flattenLayers L).length
  | 0, [], _ => rfl
  | 0, _ :: _, h => nomatch h
  | _ + 1, [], h => nomatch h
  | fuel + 1, lay :: rest, h => by
    have hr : rest.length = fuel := Nat.succ.inj h
    unfold stdLayeredAux; dsimp only
    simp only [flattenLayers, List.length_append, stdLayer_length]
    rw [stdLayeredAux_size fuel (rest.map (List.map (CE.permute (stdLayer lay).2))) (by simp [hr]),
        flattenLayers_map_permute, List.length_map]

private theorem stdLayeredAux_isDisjoint {n : Nat} :
    ∀ (fuel : Nat) (L : LayeredNet n), L.length = fuel →
      IsDisjointLayeredNet L → IsDisjointLayeredNet (stdLayeredAux fuel L).1
  | 0, [], _, _ => fun _ hx => nomatch hx
  | 0, _ :: _, h, _ => nomatch h
  | _ + 1, [], h, _ => nomatch h
  | fuel + 1, lay :: rest, h, hdisj => by
    have hr : rest.length = fuel := Nat.succ.inj h
    have hlay : IsDisjointLayer lay := hdisj lay (List.mem_cons_self ..)
    have hrest : IsDisjointLayeredNet rest := fun x hx => hdisj x (List.mem_cons_of_mem lay hx)
    have hrest' : IsDisjointLayeredNet (rest.map (List.map (CE.permute (stdLayer lay).2))) := by
      intro x hx
      rcases List.mem_map.mp hx with ⟨y, hy, rfl⟩
      exact isDisjointLayer_map_permute (stdLayer lay).2 (stdLayer lay).2 (stdLayer_involutive lay hlay) y (hrest y hy)
    unfold stdLayeredAux; dsimp only
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx'
    · exact stdLayer_isDisjoint lay hlay
    · exact stdLayeredAux_isDisjoint fuel _ (by simp [hr]) hrest' x hx'

private theorem stdLayeredAux_isStandard {n : Nat} :
    ∀ (fuel : Nat) (L : LayeredNet n), L.length = fuel →
      IsDisjointLayeredNet L → (∀ lay ∈ L, ∀ c ∈ lay, c.lo ≠ c.hi) →
      IsStandardLayeredNet (stdLayeredAux fuel L).1
  | 0, [], _, _, _ => fun _ hx => nomatch hx
  | 0, _ :: _, h, _, _ => nomatch h
  | _ + 1, [], h, _, _ => nomatch h
  | fuel + 1, lay :: rest, h, hdisj, hneq => by
    have hr : rest.length = fuel := Nat.succ.inj h
    have hlay : IsDisjointLayer lay := hdisj lay (List.mem_cons_self ..)
    have hinv := stdLayer_involutive lay hlay
    have hrest : IsDisjointLayeredNet rest := fun x hx => hdisj x (List.mem_cons_of_mem lay hx)
    have hrest' : IsDisjointLayeredNet (rest.map (List.map (CE.permute (stdLayer lay).2))) := by
      intro x hx; rcases List.mem_map.mp hx with ⟨y, hy, rfl⟩
      exact isDisjointLayer_map_permute _ _ hinv y (hrest y hy)
    have hneq' : ∀ x ∈ rest.map (List.map (CE.permute (stdLayer lay).2)), ∀ c ∈ x, c.lo ≠ c.hi := by
      intro x hx c hc
      rcases List.mem_map.mp hx with ⟨y, hy, rfl⟩
      rcases List.mem_map.mp hc with ⟨c0, hc0, rfl⟩
      intro heq
      have h0 := hneq y (List.mem_cons_of_mem lay hy) c0 hc0
      exact h0 (by simpa [CE.permute, hinv] using congrArg (stdLayer lay).2 heq)
    unfold stdLayeredAux; dsimp only
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx'
    · exact stdLayer_isStandard lay (hneq lay (List.mem_cons_self ..))
    · exact stdLayeredAux_isStandard fuel _ (by simp [hr]) hrest' hneq' x hx'

private theorem stdLayeredAux_perm_inv {n : Nat} :
    ∀ (fuel : Nat) (L : LayeredNet n), L.length = fuel → IsDisjointLayeredNet L →
      ∃ inv : Fin n → Fin n,
        (∀ w, inv ((stdLayeredAux fuel L).2 w) = w) ∧
        (∀ w, (stdLayeredAux fuel L).2 (inv w) = w)
  | 0, [], _, _ => ⟨id, fun _ => rfl, fun _ => rfl⟩
  | 0, _ :: _, h, _ => nomatch h
  | _ + 1, [], h, _ => nomatch h
  | fuel + 1, lay :: rest, h, hdisj => by
    have hr : rest.length = fuel := Nat.succ.inj h
    have hlay : IsDisjointLayer lay := hdisj lay (List.mem_cons_self ..)
    have hinv1 := stdLayer_involutive lay hlay
    have hrest' : IsDisjointLayeredNet (rest.map (List.map (CE.permute (stdLayer lay).2))) := by
      intro x hx; rcases List.mem_map.mp hx with ⟨y, hy, rfl⟩
      exact isDisjointLayer_map_permute _ _ hinv1 y (hdisj y (List.mem_cons_of_mem lay hy))
    rcases stdLayeredAux_perm_inv fuel _ (by simp [hr]) hrest' with ⟨inv2, h1, h2⟩
    unfold stdLayeredAux; dsimp only
    exact ⟨fun w => (stdLayer lay).2 (inv2 w),
           fun w => by dsimp only; rw [h1 ((stdLayer lay).2 w), hinv1 w],
           fun w => by dsimp only; rw [hinv1 (inv2 w), h2 w]⟩

private theorem stdLayeredAux_equiv {n : Nat} :
    ∀ (fuel : Nat) (L : LayeredNet n), L.length = fuel → IsDisjointLayeredNet L →
      ∀ (v : Fin n → Bool) (w : Fin n),
        applyNet (flattenLayers (stdLayeredAux fuel L).1) v ((stdLayeredAux fuel L).2 w) =
          applyNet (flattenLayers L) v w
  | 0, [], _, _, _, _ => rfl
  | 0, _ :: _, h, _, _, _ => nomatch h
  | _ + 1, [], h, _, _, _ => nomatch h
  | fuel + 1, lay :: rest, h, hdisj, v, w => by
    have hr : rest.length = fuel := Nat.succ.inj h
    have hlay : IsDisjointLayer lay := hdisj lay (List.mem_cons_self ..)
    have hinv1 := stdLayer_involutive lay hlay
    have hrest' : IsDisjointLayeredNet (rest.map (List.map (CE.permute (stdLayer lay).2))) := by
      intro x hx; rcases List.mem_map.mp hx with ⟨y, hy, rfl⟩
      exact isDisjointLayer_map_permute _ _ hinv1 y (hdisj y (List.mem_cons_of_mem lay hy))
    unfold stdLayeredAux; dsimp only
    simp only [flattenLayers, applyNet_append]
    rw [stdLayeredAux_equiv fuel _ (by simp [hr]) hrest' (applyNet (stdLayer lay).1 v) ((stdLayer lay).2 w),
        stdLayer_apply_eq_permVec lay hlay v,
        flattenLayers_map_permute,
        net_permute_commute (stdLayer lay).2 (stdLayer lay).2 hinv1 hinv1 (flattenLayers rest) (applyNet lay v)]
    simp only [permVec, hinv1]

private theorem isStandardNet_flattenLayers {n : Nat} {L : LayeredNet n}
    (h : IsStandardLayeredNet L) : isStandardNet (flattenLayers L) := by
  induction L with
  | nil => intro _ hx; nomatch hx
  | cons lay rest ih =>
    intro c hc
    rcases List.mem_append.mp hc with h1 | h2
    · exact h lay (List.mem_cons_self ..) c h1
    · exact ih (fun x hx => h x (List.mem_cons_of_mem lay hx)) c h2

private theorem stdDual_disjoint {n : Nat} {c1 c2 : CE n} (h : c1.disjoint c2) :
    c1.stdDual.disjoint c2.stdDual := by
  have hinj : ∀ x y : Fin n, revFin x = revFin y → x = y := fun x y heq => by
    simpa [revFin_involutive] using congrArg revFin heq
  unfold CE.disjoint CE.stdDual CE.rev CE.permute at *; dsimp only
  exact ⟨fun heq => h.2.2.2 (hinj _ _ heq), fun heq => h.2.2.1 (hinj _ _ heq),
         fun heq => h.2.1 (hinj _ _ heq), fun heq => h.1 (hinj _ _ heq)⟩

private theorem isDisjointLayer_map_stdDual {n : Nat} :
    ∀ (lay : Layer n), IsDisjointLayer lay → IsDisjointLayer (lay.map CE.stdDual)
  | [], _ => trivial
  | c :: cs, ⟨hdisj, hcs⟩ => by
    refine ⟨?_, isDisjointLayer_map_stdDual cs hcs⟩
    intro d hd; rcases List.mem_map.mp hd with ⟨d0, hd0, rfl⟩
    exact stdDual_disjoint (hdisj d0 hd0)

private theorem flattenLayers_map_stdDual {n : Nat} :
    ∀ (L : LayeredNet n),
      flattenLayers (L.map (List.map CE.stdDual)) = (flattenLayers L).map CE.stdDual
  | [] => rfl
  | lay :: rest => by simp [flattenLayers, List.map_append, flattenLayers_map_stdDual rest]

private theorem ce_apply_pad01 {n : Nat} (c : CE (n + 2)) (hstd : c.isStandard) (v : Fin n → Bool) :
    c.apply (pad01 v) =
      match shiftDownCE c with
      | some c' => pad01 (c'.apply v)
      | none => pad01 v := by
  unfold CE.isStandard at hstd
  by_cases h1 : 1 ≤ c.lo.val
  · have h3 : 1 ≤ c.hi.val := by omega
    by_cases h4 : c.hi.val ≤ n
    · have h2 : c.lo.val ≤ n := by omega
      have hsd : shiftDownCE c =
          some ⟨⟨c.lo.val - 1, interior_sub_one_lt h1 h2⟩, ⟨c.hi.val - 1, interior_sub_one_lt h3 h4⟩⟩ := by
        unfold shiftDownCE; simp [h1, h2, h3, h4]
      rw [hsd]; dsimp only
      funext w
      unfold CE.apply pad01
      by_cases hw1 : 1 ≤ w.val
      · by_cases hw2 : w.val ≤ n
        · simp only [hw1, hw2, h1, h2, h3, h4, ↓reduceDIte]
          by_cases hwl : w = c.lo
          · subst hwl; simp
          · have hwl' : (⟨w.val - 1, interior_sub_one_lt hw1 hw2⟩ : Fin n) ≠ ⟨c.lo.val - 1, interior_sub_one_lt h1 h2⟩ := by
              intro heq; apply hwl; apply Fin.ext; have := congrArg Fin.val heq; dsimp only at this; omega
            by_cases hwh : w = c.hi
            · subst hwh; simp [hwl, hwl']
            · have hwh' : (⟨w.val - 1, interior_sub_one_lt hw1 hw2⟩ : Fin n) ≠ ⟨c.hi.val - 1, interior_sub_one_lt h3 h4⟩ := by
                intro heq; apply hwh; apply Fin.ext; have := congrArg Fin.val heq; dsimp only at this; omega
              simp [hwl, hwl', hwh, hwh']
        · have hwl : w ≠ c.lo := fun h => hw2 (h ▸ h2)
          have hwh : w ≠ c.hi := fun h => hw2 (h ▸ h4)
          simp [hw1, hw2, hwl, hwh]
      · have hwl : w ≠ c.lo := fun h => hw1 (h ▸ h1)
        have hwh : w ≠ c.hi := fun h => hw1 (h ▸ h3)
        simp [hw1, hwl, hwh]
    · have hsd : shiftDownCE c = none := by
        unfold shiftDownCE; by_cases h2 : c.lo.val ≤ n <;> simp [h1, h2, h3, h4]
      rw [hsd]; dsimp only
      have hhi : pad01 v c.hi = true := by unfold pad01; simp [h3, h4]
      funext w; unfold CE.apply
      by_cases hwl : w = c.lo
      · subst hwl; simp [hhi]
      · by_cases hwh : w = c.hi
        · subst hwh; simp [hwl, hhi]
        · simp [hwl, hwh]
  · have hsd : shiftDownCE c = none := by unfold shiftDownCE; simp [h1]
    rw [hsd]; dsimp only
    have hlo : pad01 v c.lo = false := by unfold pad01; simp [h1]
    funext w; unfold CE.apply
    by_cases hwl : w = c.lo
    · subst hwl; simp [hlo]
    · by_cases hwh : w = c.hi
      · subst hwh; simp [hwl, hlo]
      · simp [hwl, hwh]

private theorem applyNet_pruneBoundaryLayer {n : Nat} (lay : Layer (n + 2))
    (hstd : isStandardNet lay) (v : Fin n → Bool) :
    applyNet lay (pad01 v) = pad01 (applyNet (pruneBoundaryLayer lay) v) := by
  induction lay generalizing v with
  | nil => rfl
  | cons c cs ih =>
    have hc := hstd c (List.mem_cons_self ..)
    have hcs : isStandardNet cs := fun x hx => hstd x (List.mem_cons_of_mem c hx)
    simp only [applyNet, pruneBoundaryLayer, List.filterMap_cons]
    rw [ce_apply_pad01 c hc v]
    cases hsd : shiftDownCE c with
    | none => exact ih hcs v
    | some c' => exact ih hcs (c'.apply v)

private theorem applyNet_pruneBoundaryLayered {n : Nat} (L : LayeredNet (n + 2))
    (hstd : IsStandardLayeredNet L) (v : Fin n → Bool) :
    applyNet (flattenLayers L) (pad01 v) = pad01 (applyNet (flattenLayers (pruneBoundaryLayered L)) v) := by
  induction L generalizing v with
  | nil => rfl
  | cons lay rest ih =>
    simp only [pruneBoundaryLayered, List.map_cons, flattenLayers, applyNet_append]
    rw [applyNet_pruneBoundaryLayer lay (hstd lay (List.mem_cons_self ..)) v]
    exact ih (fun x hx => hstd x (List.mem_cons_of_mem lay hx)) (applyNet (pruneBoundaryLayer lay) v)

private theorem length_filterMap_le {α β : Type} (f : α → Option β) :
    ∀ (xs : List α), (xs.filterMap f).length ≤ xs.length
  | [] => Nat.le_refl 0
  | x :: xs => by
    simp only [List.filterMap_cons, List.length_cons]
    cases f x with
    | none => exact Nat.le_trans (length_filterMap_le f xs) (Nat.le_succ _)
    | some _ => exact Nat.succ_le_succ (length_filterMap_le f xs)

private theorem shiftDownCE_isStandard {n : Nat} {c : CE (n + 2)} {c' : CE n}
    (hstd : c.isStandard) (hsd : shiftDownCE c = some c') : c'.isStandard := by
  unfold shiftDownCE at hsd
  split at hsd
  · split at hsd
    · split at hsd
      · split at hsd
        · cases hsd; unfold CE.isStandard at *; dsimp only at *; omega
        · cases hsd
      · cases hsd
    · cases hsd
  · cases hsd

private theorem shiftDownCE_disjoint {n : Nat} {c1 c2 : CE (n + 2)} {d1 d2 : CE n}
    (h : c1.disjoint c2) (hs1 : shiftDownCE c1 = some d1) (hs2 : shiftDownCE c2 = some d2) :
    d1.disjoint d2 := by
  unfold shiftDownCE at hs1 hs2
  split at hs1 <;> try cases hs1
  split at hs1 <;> try cases hs1
  split at hs1 <;> try cases hs1
  split at hs1 <;> try cases hs1
  split at hs2 <;> try cases hs2
  split at hs2 <;> try cases hs2
  split at hs2 <;> try cases hs2
  split at hs2 <;> try cases hs2
  unfold CE.disjoint at *; dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩ <;> intro heq
  · exact h.1 (Fin.ext (by have := congrArg Fin.val heq; dsimp only at this; omega))
  · exact h.2.1 (Fin.ext (by have := congrArg Fin.val heq; dsimp only at this; omega))
  · exact h.2.2.1 (Fin.ext (by have := congrArg Fin.val heq; dsimp only at this; omega))
  · exact h.2.2.2 (Fin.ext (by have := congrArg Fin.val heq; dsimp only at this; omega))

private theorem pruneBoundaryLayer_isDisjoint {n : Nat} :
    ∀ (lay : Layer (n + 2)), IsDisjointLayer lay → IsDisjointLayer (pruneBoundaryLayer lay)
  | [], _ => trivial
  | c :: cs, ⟨hdisj, hcs⟩ => by
    unfold pruneBoundaryLayer
    simp only [List.filterMap_cons]
    cases hsd : shiftDownCE c with
    | none => exact pruneBoundaryLayer_isDisjoint cs hcs
    | some d =>
      refine ⟨?_, pruneBoundaryLayer_isDisjoint cs hcs⟩
      intro d2 hd2
      rcases List.mem_filterMap.mp hd2 with ⟨c2, hc2, hsd2⟩
      exact shiftDownCE_disjoint (hdisj c2 hc2) hsd hsd2

/-! #### Headline Theorems: Layered Standardization, Canonical Median Search Reductions, Dead-Edge Elimination, Self-Dual Symmetry, and Unconditional Double-Deletion Monotonicity -/

/-- Layered standardization preserves parallel depth, total comparator count, layer disjointness,
    converts all gates to standard orientation, and preserves exact network semantics via a
    bijective output wire map. -/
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
        applyNet (flattenLayers L) v w) :=
  ⟨stdLayeredAux_depth L.length L rfl,
   stdLayeredAux_size L.length L rfl,
   stdLayeredAux_isDisjoint L.length L rfl hdisj,
   stdLayeredAux_isStandard L.length L rfl hdisj hneq,
   stdLayeredAux_perm_inv L.length L rfl hdisj,
   stdLayeredAux_equiv L.length L rfl hdisj⟩

/-- Complete lossless search-space reduction for odd median networks (`2 * k + 1` wires):
    any non-degenerate layered odd-median network on an arbitrary output wire `m` transforms
    into a standard-oriented layered network of identical parallel depth and identical comparator
    count whose median output is pinned to the central wire `oddMid k` (`k`). -/
theorem odd_median_canonical_reduction {k : Nat} (L : LayeredNet (2 * k + 1))
    (hdisj : IsDisjointLayeredNet L) (hneq : ∀ lay ∈ L, ∀ c ∈ lay, c.lo ≠ c.hi)
    (m : Fin (2 * k + 1)) (hmed : IsOddMedianNet (flattenLayers L) m) :
    let L' := (stdLayered L).1
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsOddMedianNet (flattenLayers L') (oddMid k) := by
  dsimp only
  have hsound := stdLayered_sound L hdisj hneq
  rcases hsound with ⟨hdep, hsiz, hdisj', hstd', _, hequiv⟩
  have hstdFlat : isStandardNet (flattenLayers (stdLayered L).1) := isStandardNet_flattenLayers hstd'
  let m' := (stdLayered L).2 m
  have hmed' : IsOddMedianNet (flattenLayers (stdLayered L).1) m' := by
    intro v
    rw [hequiv v m]
    exact hmed v
  have hlo : applyNet (flattenLayers (stdLayered L).1) (sortedVec (2 * k + 1) (k + 1)) m' = false := by
    rw [hmed' (sortedVec (2 * k + 1) (k + 1)), countOnes_sortedVec (2 * k + 1) (k + 1) (by omega)]
    simp; omega
  have hhi : applyNet (flattenLayers (stdLayered L).1) (sortedVec (2 * k + 1) k) m' = true := by
    rw [hmed' (sortedVec (2 * k + 1) k), countOnes_sortedVec (2 * k + 1) k (by omega)]
    simp; omega
  have hval : m'.val = k := odd_median_wire_pinned (flattenLayers (stdLayered L).1) hstdFlat m' hlo hhi
  have hm' : m' = oddMid k := Fin.ext hval
  rw [hm'] at hmed'
  exact ⟨hdep, hsiz, hdisj', hstd', hmed'⟩

/-- Complete lossless search-space reduction for even median networks (`2 * k` wires, `1 ≤ k`):
    any non-degenerate layered even-median network on an arbitrary distinct pair `{m1, m2}`
    transforms into a standard-oriented layered network of identical parallel depth and identical
    comparator count whose median pair is pinned to `{evenMidLo hk, evenMidHi hk}` (`{k - 1, k}`). -/
theorem even_median_canonical_reduction {k : Nat} (hk : 1 ≤ k) (L : LayeredNet (2 * k))
    (hdisj : IsDisjointLayeredNet L) (hneq : ∀ lay ∈ L, ∀ c ∈ lay, c.lo ≠ c.hi)
    (m1 m2 : Fin (2 * k)) (hmed : IsEvenMedianNet (flattenLayers L) m1 m2) :
    let L' := (stdLayered L).1
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsEvenMedianNet (flattenLayers L') (evenMidLo hk) (evenMidHi hk) := by
  dsimp only
  rcases stdLayered_sound L hdisj hneq with ⟨hdep, hsiz, hdisj', hstd', ⟨inv, hinv1, _⟩, hequiv⟩
  have hstdFlat : isStandardNet (flattenLayers (stdLayered L).1) := isStandardNet_flattenLayers hstd'
  let m1' := (stdLayered L).2 m1
  let m2' := (stdLayered L).2 m2
  have hdiff' : m1' ≠ m2' := fun heq =>
    hmed.1 (by simpa [m1', m2', hinv1] using congrArg inv heq)
  have hmed' : IsEvenMedianNet (flattenLayers (stdLayered L).1) m1' m2' := by
    refine ⟨hdiff', fun v => ?_⟩
    rw [hequiv v m1, hequiv v m2]
    exact hmed.2 v
  have hlo_both : applyNet (flattenLayers (stdLayered L).1) (sortedVec (2 * k) (k + 1)) m1' = false ∧
      applyNet (flattenLayers (stdLayered L).1) (sortedVec (2 * k) (k + 1)) m2' = false := by
    have hspec := (hmed'.2 (sortedVec (2 * k) (k + 1))).2
    rw [countOnes_sortedVec (2 * k) (k + 1) (by omega)] at hspec
    have hlt : ¬ (k ≤ 2 * k - (k + 1)) := by omega
    simp only [hlt, decide_false, Bool.or_eq_false_iff] at hspec
    exact hspec
  have hhi_both : applyNet (flattenLayers (stdLayered L).1) (sortedVec (2 * k) (k - 1)) m1' = true ∧
      applyNet (flattenLayers (stdLayered L).1) (sortedVec (2 * k) (k - 1)) m2' = true := by
    have hspec := (hmed'.2 (sortedVec (2 * k) (k - 1))).1
    rw [countOnes_sortedVec (2 * k) (k - 1) (by omega)] at hspec
    have hge : k + 1 ≤ 2 * k - (k - 1) := by omega
    simp only [hge, decide_true, Bool.and_eq_true] at hspec
    exact hspec
  have hpin := even_median_wires_pinned hk (flattenLayers (stdLayered L).1) hstdFlat m1' m2' hdiff'
    hlo_both.1 hlo_both.2 hhi_both.1 hhi_both.2
  have hpair : IsEvenMedianNet (flattenLayers (stdLayered L).1) (evenMidLo hk) (evenMidHi hk) := by
    rcases hpin with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · have hm1 : m1' = evenMidLo hk := Fin.ext h1
      have hm2 : m2' = evenMidHi hk := Fin.ext h2
      rwa [hm1, hm2] at hmed'
    · have hm1 : m1' = evenMidHi hk := Fin.ext h1
      have hm2 : m2' = evenMidLo hk := Fin.ext h2
      rw [hm1, hm2] at hmed'
      refine ⟨hmed'.1.symm, fun v => ?_⟩
      have hv := hmed'.2 v
      rw [Bool.and_comm, Bool.or_comm] at hv
      exact hv
  exact ⟨hdep, hsiz, hdisj', hstd', hpair⟩

/-- Final-layer dead-edge elimination for even median networks: deleting a trailing comparator
    connecting `{m1, m2}` preserves `IsEvenMedianNet` while strictly reducing comparator count. -/
theorem even_median_drop_last_mid {k : Nat} (net : Net (2 * k)) (m1 m2 : Fin (2 * k))
    (c : CE (2 * k)) (hc : (c.lo = m1 ∧ c.hi = m2) ∨ (c.lo = m2 ∧ c.hi = m1))
    (hmed : IsEvenMedianNet (net ++ [c]) m1 m2) :
    IsEvenMedianNet net m1 m2 := by
  refine ⟨hmed.1, fun v => ?_⟩
  have hv := hmed.2 v
  simp only [applyNet_append, applyNet] at hv
  have hne := hmed.1
  rcases hc with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · unfold CE.apply at hv; grind
  · unfold CE.apply at hv; grind

/-- Final-layer off-target elimination for even median networks: deleting a trailing comparator
    disjoint from `{m1, m2}` preserves `IsEvenMedianNet` while strictly reducing comparator count. -/
theorem even_median_drop_last_disjoint {k : Nat} (net : Net (2 * k)) (m1 m2 : Fin (2 * k))
    (c : CE (2 * k)) (h1 : m1 ≠ c.lo ∧ m1 ≠ c.hi) (h2 : m2 ≠ c.lo ∧ m2 ≠ c.hi)
    (hmed : IsEvenMedianNet (net ++ [c]) m1 m2) :
    IsEvenMedianNet net m1 m2 := by
  refine ⟨hmed.1, fun v => ?_⟩
  have hv := hmed.2 v
  simp only [applyNet_append, applyNet] at hv
  unfold CE.apply at hv; grind

/-- Self-dual symmetry soundness for odd median networks: applying `CE.stdDual` layerwise
    preserves depth, comparator count, layer disjointness, standard orientation, and pinned
    odd-median correctness on `oddMid k`. -/
theorem odd_median_stdDual_preserves {k : Nat} (L : LayeredNet (2 * k + 1))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsOddMedianNet (flattenLayers L) (oddMid k)) :
    let L' := L.map (List.map CE.stdDual)
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsOddMedianNet (flattenLayers L') (oddMid k) := by
  dsimp only
  have hneq : ∀ c ∈ flattenLayers L, c.lo ≠ c.hi := fun c hc heq => by
    have hlt := isStandardNet_flattenLayers hstd c hc
    unfold CE.isStandard at hlt; rw [heq] at hlt; exact Nat.lt_irrefl _ hlt
  refine ⟨List.length_map .., ?_, ?_, ?_, ?_⟩
  · rw [flattenLayers_map_stdDual, List.length_map]
  · intro lay hlay; rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    exact isDisjointLayer_map_stdDual lay0 (hdisj lay0 hlay0)
  · intro lay hlay c hc
    rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    rcases List.mem_map.mp hc with ⟨c0, hc0, rfl⟩
    exact ce_stdDual_isStandard c0 (hstd lay0 hlay0 c0 hc0)
  · intro v
    rw [flattenLayers_map_stdDual]
    have hrv : revCompVec (revCompVec v) = v := by
      funext w; unfold revCompVec compVec permVec; simp [revFin_involutive]
    have hcomm := net_stdDual_commute (flattenLayers L) hneq (revCompVec v)
    rw [hrv] at hcomm
    rw [hcomm]
    change (!(applyNet (flattenLayers L) (revCompVec v) (revFin (oddMid k)))) = decide (k + 1 ≤ countOnes v)
    have hmid : revFin (oddMid k) = oddMid k := by
      apply Fin.ext; unfold revFin oddMid; dsimp only; omega
    rw [hmid, hmed (revCompVec v), countOnes_revCompVec]
    have hbound : countOnes v ≤ 2 * k + 1 := by
      have := countOnesUpTo_add_comp v (2 * k + 1) (Nat.le_refl _)
      unfold countOnes; omega
    by_cases h : k + 1 ≤ countOnes v <;> simp [h] <;> omega

/-- Self-dual symmetry soundness for even median networks (`1 ≤ k`): applying `CE.stdDual`
    layerwise preserves depth, comparator count, layer disjointness, standard orientation, and
    pinned even-median correctness on `{evenMidLo hk, evenMidHi hk}`. -/
theorem even_median_stdDual_preserves {k : Nat} (hk : 1 ≤ k) (L : LayeredNet (2 * k))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsEvenMedianNet (flattenLayers L) (evenMidLo hk) (evenMidHi hk)) :
    let L' := L.map (List.map CE.stdDual)
    L'.length = L.length ∧
    (flattenLayers L').length = (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsEvenMedianNet (flattenLayers L') (evenMidLo hk) (evenMidHi hk) := by
  dsimp only
  have hneq : ∀ c ∈ flattenLayers L, c.lo ≠ c.hi := fun c hc heq => by
    have hlt := isStandardNet_flattenLayers hstd c hc
    unfold CE.isStandard at hlt; rw [heq] at hlt; exact Nat.lt_irrefl _ hlt
  refine ⟨List.length_map .., ?_, ?_, ?_, ?_⟩
  · rw [flattenLayers_map_stdDual, List.length_map]
  · intro lay hlay; rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    exact isDisjointLayer_map_stdDual lay0 (hdisj lay0 hlay0)
  · intro lay hlay c hc
    rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    rcases List.mem_map.mp hc with ⟨c0, hc0, rfl⟩
    exact ce_stdDual_isStandard c0 (hstd lay0 hlay0 c0 hc0)
  · refine ⟨hmed.1, fun v => ?_⟩
    rw [flattenLayers_map_stdDual]
    have hrv : revCompVec (revCompVec v) = v := by
      funext w; unfold revCompVec compVec permVec; simp [revFin_involutive]
    have hcomm := net_stdDual_commute (flattenLayers L) hneq (revCompVec v)
    rw [hrv] at hcomm
    rw [hcomm]
    change (!(applyNet (flattenLayers L) (revCompVec v) (revFin (evenMidLo hk))) &&
            !(applyNet (flattenLayers L) (revCompVec v) (revFin (evenMidHi hk)))) = decide (k + 1 ≤ countOnes v) ∧
           (!(applyNet (flattenLayers L) (revCompVec v) (revFin (evenMidLo hk))) ||
            !(applyNet (flattenLayers L) (revCompVec v) (revFin (evenMidHi hk)))) = decide (k ≤ countOnes v)
    have hlo : revFin (evenMidLo hk) = evenMidHi hk := by
      apply Fin.ext; unfold revFin evenMidLo evenMidHi; dsimp only; omega
    have hhi : revFin (evenMidHi hk) = evenMidLo hk := by
      apply Fin.ext; unfold revFin evenMidLo evenMidHi; dsimp only; omega
    rw [hlo, hhi]
    have hspec := hmed.2 (revCompVec v)
    rw [countOnes_revCompVec] at hspec
    have hbound : countOnes v ≤ 2 * k := by
      have := countOnesUpTo_add_comp v (2 * k) (Nat.le_refl _)
      unfold countOnes; omega
    constructor
    · rw [← Bool.not_or, Bool.or_comm, hspec.2]
      by_cases h : k + 1 ≤ countOnes v <;> simp [h] <;> omega
    · rw [← Bool.not_and, Bool.and_comm, hspec.1]
      by_cases h : k ≤ countOnes v <;> simp [h] <;> omega

private theorem pruneBoundaryLayered_size_le {n : Nat} :
    ∀ (L : LayeredNet (n + 2)),
      (flattenLayers (pruneBoundaryLayered L)).length ≤ (flattenLayers L).length
  | [] => Nat.le_refl 0
  | lay :: rest => by
    simp only [pruneBoundaryLayered, List.map_cons, flattenLayers, List.length_append]
    exact Nat.add_le_add (length_filterMap_le shiftDownCE lay) (pruneBoundaryLayered_size_le rest)

/-- Unconditional double-deletion monotonicity for odd median networks (`2*(k+1)+1 → 2*k+1`):
    fixing boundary wires `0 = false` and `2k+2 = true` and pruning all incident comparators
    produces a standard layered odd-median network on `2*k+1` wires with depth `= L.length` and
    comparator count `≤ (flattenLayers L).length`. Hence `DM(2k+1) ≤ DM(2k+3)` and
    `M_D(2k+1) ≤ M_D(2k+3)` for every `k` and `D`. -/
theorem odd_median_double_deletion {k : Nat} (L : LayeredNet (2 * (k + 1) + 1))
    (hdisj : IsDisjointLayeredNet L) (hstd : IsStandardLayeredNet L)
    (hmed : IsOddMedianNet (flattenLayers L) (oddMid (k + 1))) :
    let L' := pruneBoundaryLayered L
    L'.length = L.length ∧
    (flattenLayers L').length ≤ (flattenLayers L).length ∧
    IsDisjointLayeredNet L' ∧
    IsStandardLayeredNet L' ∧
    IsOddMedianNet (flattenLayers L') (oddMid k) := by
  dsimp only
  refine ⟨List.length_map .., pruneBoundaryLayered_size_le L, ?_, ?_, ?_⟩
  · intro lay hlay; rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    exact pruneBoundaryLayer_isDisjoint lay0 (hdisj lay0 hlay0)
  · intro lay hlay c hc
    rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    rcases List.mem_filterMap.mp hc with ⟨c0, hc0, hsd⟩
    exact shiftDownCE_isStandard (hstd lay0 hlay0 c0 hc0) hsd
  · intro v
    have hev := congrFun (applyNet_pruneBoundaryLayered L hstd v) (oddMid (k + 1))
    have hmid : pad01 (applyNet (flattenLayers (pruneBoundaryLayered L)) v) (oddMid (k + 1)) =
        applyNet (flattenLayers (pruneBoundaryLayered L)) v (oddMid k) := by
      unfold pad01 oddMid
      have h1 : 1 ≤ k + 1 := by omega
      have h2 : k + 1 ≤ 2 * k + 1 := by omega
      simp [h1, h2]
    rw [hmid] at hev
    rw [← hev, hmed (pad01 v), countOnes_pad01]
    by_cases h : k + 1 ≤ countOnes v <;> simp [h] <;> omega

/-- Unconditional double-deletion monotonicity for even median networks (`2*(k+1) → 2*k`, `1 ≤ k`):
    fixing boundary wires `0 = false` and `2k+1 = true` and pruning all incident comparators
    produces a standard layered even-median network on `2*k` wires with depth `= L.length` and
    comparator count `≤ (flattenLayers L).length`. Hence `DM(2k) ≤ DM(2k+2)` and
    `M_D(2k) ≤ M_D(2k+2)` for every `k ≥ 1` and `D`. -/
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
  dsimp only
  refine ⟨List.length_map .., pruneBoundaryLayered_size_le L, ?_, ?_, ?_⟩
  · intro lay hlay; rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    exact pruneBoundaryLayer_isDisjoint lay0 (hdisj lay0 hlay0)
  · intro lay hlay c hc
    rcases List.mem_map.mp hlay with ⟨lay0, hlay0, rfl⟩
    rcases List.mem_filterMap.mp hc with ⟨c0, hc0, hsd⟩
    exact shiftDownCE_isStandard (hstd lay0 hlay0 c0 hc0) hsd
  · refine ⟨by intro h; have := congrArg Fin.val h; unfold evenMidLo evenMidHi at this; dsimp only at this; omega, fun v => ?_⟩
    have hevLo := congrFun (applyNet_pruneBoundaryLayered L hstd v) (evenMidLo (Nat.le_succ_of_le hk))
    have hevHi := congrFun (applyNet_pruneBoundaryLayered L hstd v) (evenMidHi (Nat.le_succ_of_le hk))
    have hlo : pad01 (applyNet (flattenLayers (pruneBoundaryLayered L)) v) (evenMidLo (Nat.le_succ_of_le hk)) =
        applyNet (flattenLayers (pruneBoundaryLayered L)) v (evenMidLo hk) := by
      unfold pad01 evenMidLo
      have h1 : 1 ≤ k := hk
      have h2 : k ≤ 2 * k := by omega
      simp [h1, h2]
    have hhi : pad01 (applyNet (flattenLayers (pruneBoundaryLayered L)) v) (evenMidHi (Nat.le_succ_of_le hk)) =
        applyNet (flattenLayers (pruneBoundaryLayered L)) v (evenMidHi hk) := by
      unfold pad01 evenMidHi
      have h2 : k + 1 ≤ 2 * k := by omega
      simp [h2]
    rw [hlo] at hevLo; rw [hhi] at hevHi
    rw [← hevLo, ← hevHi]
    have hspec := hmed.2 (pad01 v)
    rw [countOnes_pad01] at hspec
    constructor
    · rw [hspec.1]; by_cases h : k + 1 ≤ countOnes v <;> simp [h] <;> omega
    · rw [hspec.2]; by_cases h : k ≤ countOnes v <;> simp [h] <;> omega

#print axioms stdLayered_sound
#print axioms odd_median_canonical_reduction
#print axioms even_median_canonical_reduction
#print axioms even_median_drop_last_mid
#print axioms even_median_drop_last_disjoint
#print axioms odd_median_stdDual_preserves
#print axioms even_median_stdDual_preserves
#print axioms odd_median_double_deletion
#print axioms even_median_double_deletion

end MedianOptimality


end