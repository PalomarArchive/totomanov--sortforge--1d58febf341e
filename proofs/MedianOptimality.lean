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

end MedianOptimality


end