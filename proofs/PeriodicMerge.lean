module

/-
  Machine-checked Lean 4 formalization of the Row-Stride Composition Theorem,
  Column-Doubling Lift, Exact Finite Comparator Count Formula, Double-Sided
  Constant-Padding Soundness, 2D Young-Diagram Quarter-Split, and Infinite
  Promoted Periodic Merge Cleanup Families F(g, d^m).
  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace PeriodicMerge

/-! ### Part 1: Periodic Cleanup Templates & Row-Shift Sum `sigma` -/

structure PGate where
  u : Nat
  s : Nat
  deriving DecidableEq, Repr

def PGate.WellFormed (g : Nat) (gt : PGate) : Prop := gt.u < g ∧ 0 < gt.s
def PGate.delta (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) / g
def sigma (g : Nat) : List PGate → Nat
  | [] => 0
  | gt :: rest => gt.delta g + sigma g rest
theorem sigma_append (g : Nat) (a b : List PGate) : sigma g (a ++ b) = sigma g a + sigma g b := by
  induction a with | nil => simp [sigma] | cons x xs ih => simp [sigma, ih, Nat.add_assoc]

/-! ### Part 2: Exact Finite Instantiation & Comparator Count `C * R - sigma` -/

def instantiateOne (g R : Nat) (gt : PGate) : List (Nat × Nat) :=
  (List.range R).filterMap fun k =>
    let a := gt.u + k * g; let b := a + gt.s
    if b < g * R then some (a, b) else none
def instantiate (g R : Nat) (net : List PGate) : List (Nat × Nat) := net.flatMap (instantiateOne g R)

private theorem div_mod_mul_add {g q r : Nat} (hg : 0 < g) (hr : r < g) :
    (q * g + r) / g = q ∧ (q * g + r) % g = r := by
  rw [Nat.mul_comm q g]
  exact ⟨by rw [Nat.mul_add_div hg, Nat.div_eq_of_lt hr, Nat.add_zero],
         by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr]⟩
private theorem filterMap_congr {α β} (xs : List α) (f1 f2 : α → Option β)
    (h : ∀ x ∈ xs, f1 x = f2 x) : xs.filterMap f1 = xs.filterMap f2 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [List.filterMap_cons, h x (List.mem_cons_self ..), ih fun y hy => h y (List.mem_cons_of_mem _ hy)]
private theorem filterMap_some {α β} (xs : List α) (f : α → β) : xs.filterMap (fun x => some (f x)) = xs.map f := by
  induction xs with | nil => rfl | cons x xs ih => simp [ih]

/-- Filter-mapping `List.range N` by a band predicate `lo ≤ k < hi` yields `(List.range (hi - lo)).map (f (lo + ·))`. -/
private theorem range_filterMap_band {α} (N lo hi : Nat) (P : Nat → Prop) [DecidablePred P]
    (f : Nat → α) (hlo : lo ≤ hi) (hhi : hi ≤ N) (hP : ∀ k, k < N → (P k ↔ lo ≤ k ∧ k < hi)) :
    (List.range N).filterMap (fun k => if P k then some (f k) else none) =
      (List.range (hi - lo)).map fun j => f (lo + j) := by
  induction N generalizing lo hi with
  | zero => simp [show hi - lo = 0 by omega]
  | succ m ih =>
    rw [List.range_succ, List.filterMap_append]; simp only [List.filterMap_cons, List.filterMap_nil]
    by_cases hm : hi ≤ m
    · simp [show ¬ P m by rw [hP m (by omega)]; omega, ih lo hi hlo hm fun k hk => hP k (by omega)]
    · have hmeq : hi = m + 1 := by omega
      subst hmeq
      by_cases hlm : lo ≤ m
      · rw [show m + 1 - lo = (m - lo) + 1 by omega, List.range_succ, List.map_append, List.map_cons,
            List.map_nil, show lo + (m - lo) = m by omega,
            ← ih lo m hlm (Nat.le_refl m) fun k hk => by rw [hP k (by omega)]; omega]
        simp [(hP m (by omega)).mpr ⟨hlm, by omega⟩]
      · simp [show m + 1 - lo = 0 by omega, show ¬ P m by rw [hP m (by omega)]; omega,
              ih m m (Nat.le_refl m) (Nat.le_refl m) fun k hk => by rw [hP k (by omega)]; omega]

private theorem gate_lt_rows_iff (g R k : Nat) (hg : 0 < g) (gt : PGate) :
    gt.u + k * g + gt.s < g * R ↔ gt.delta g + k < R := by
  unfold PGate.delta
  rw [show gt.u + k * g + gt.s = gt.u + gt.s + k * g by omega,
      Nat.mul_comm g R, ← Nat.div_lt_iff_lt_mul hg, Nat.add_mul_div_right _ _ hg]
private theorem instantiateOne_eq_map (g R : Nat) (hg : 0 < g) (gt : PGate) :
    instantiateOne g R gt = (List.range (R - gt.delta g)).map fun k => (gt.u + k * g, gt.u + k * g + gt.s) := by
  unfold instantiateOne
  simpa using range_filterMap_band R 0 (R - gt.delta g)
    (fun k => gt.u + k * g + gt.s < g * R) (fun k => (gt.u + k * g, gt.u + k * g + gt.s))
    (Nat.zero_le _) (Nat.sub_le R _) (fun k _ => by rw [gate_lt_rows_iff g R k hg gt]; omega)
theorem instantiateOne_length (g R : Nat) (hg : 0 < g) (gt : PGate) (_hdel : gt.delta g ≤ R) :
    (instantiateOne g R gt).length = R - gt.delta g := by
  rw [instantiateOne_eq_map g R hg gt, List.length_map, List.length_range]
theorem instantiate_length (g R : Nat) (hg : 0 < g) (net : List PGate)
    (hdel : ∀ gt ∈ net, gt.delta g ≤ R) : (instantiate g R net).length + sigma g net = net.length * R := by
  induction net with
  | nil => simp [instantiate, sigma]
  | cons gt rest ih =>
    have hgt := hdel gt (List.mem_cons_self ..)
    have h1 := instantiateOne_length g R hg gt hgt
    have h2 := ih fun x hx => hdel x (List.mem_cons_of_mem _ hx)
    simp only [instantiate, List.flatMap_cons, List.length_append, sigma, List.length_cons, Nat.succ_mul] at h2 ⊢; omega

/-! ### Part 3: Bit-Array Semantics, Monotone Profiles & Span-1 Staircase Lemma -/

def applyCE (a b : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun w => if w = a then (v a && v b) else if w = b then (v a || v b) else v w
def applyCEs : List (Nat × Nat) → (Nat → Bool) → (Nat → Bool)
  | [], v => v
  | (a, b) :: rest, v => applyCEs rest (applyCE a b v)
theorem applyCEs_append (xs ys : List (Nat × Nat)) (v : Nat → Bool) :
    applyCEs (xs ++ ys) v = applyCEs ys (applyCEs xs v) := by
  induction xs generalizing v with | nil => rfl | cons x xs ih => exact ih (applyCE x.1 x.2 v)
def applyPGate (g R : Nat) (gt : PGate) (v : Nat → Bool) : Nat → Bool := applyCEs (instantiateOne g R gt) v
def applyPNet (g R : Nat) (net : List PGate) (v : Nat → Bool) : Nat → Bool := applyCEs (instantiate g R net) v
theorem applyPNet_append (g R : Nat) (a b : List PGate) (v : Nat → Bool) :
    applyPNet g R (a ++ b) v = applyPNet g R b (applyPNet g R a v) := by
  unfold applyPNet instantiate; rw [List.flatMap_append, applyCEs_append]
private theorem applyPNet_cons (g R : Nat) (gt : PGate) (rest : List PGate) (v : Nat → Bool) :
    applyPNet g R (gt :: rest) v = applyPNet g R rest (applyPGate g R gt v) := by
  unfold applyPNet applyPGate instantiate; rw [List.flatMap_cons, applyCEs_append]
private theorem applyCEs_congr (W : Nat) (cs : List (Nat × Nat)) (u1 u2 : Nat → Bool)
    (hb : ∀ p ∈ cs, p.1 < W ∧ p.2 < W) (heq : ∀ w, w < W → u1 w = u2 w) :
    ∀ w, w < W → applyCEs cs u1 w = applyCEs cs u2 w := by
  induction cs generalizing u1 u2 with
  | nil => exact heq
  | cons p rest ih =>
    have hp := hb p (List.mem_cons_self ..)
    refine ih _ _ (fun q hq => hb q (List.mem_cons_of_mem _ hq)) fun w hw => ?_
    unfold applyCE; rw [heq p.1 hp.1, heq p.2 hp.2, heq w hw]

def ProfileInit (g : Nat) (z : Nat → Nat) : Nat → Bool := fun w => decide (z (w % g) ≤ w / g)
def IsMonotoneProfile (g d R : Nat) (z : Nat → Nat) : Prop :=
  (∀ c1 c2, c1 ≤ c2 → c2 < g → z c2 ≤ z c1) ∧ (0 < g → z 0 ≤ R) ∧ (0 < g → z 0 ≤ z (g - 1) + d)
def IsSortedWithZeros (W Z : Nat) (v : Nat → Bool) : Prop :=
  Z ≤ W ∧ ∀ w, w < W → v w = decide (Z ≤ w)
def sumRange (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumRange f n + f n
def ValidPeriodic (g d : Nat) (net : List PGate) : Prop :=
  ∀ R z, IsMonotoneProfile g d R z → IsSortedWithZeros (g * R) (sumRange z g) (applyPNet g R net (ProfileInit g z))

private theorem sumRange_congr {f1 f2 : Nat → Nat} {n : Nat}
    (h : ∀ i, i < n → f1 i = f2 i) : sumRange f1 n = sumRange f2 n := by
  induction n with | zero => rfl | succ m ih => simp only [sumRange, ih fun i hi => h i (by omega), h m (by omega)]
private theorem sumRange_mono (f g : Nat → Nat) (n : Nat) (h : ∀ i, i < n → f i ≤ g i) : sumRange f n ≤ sumRange g n := by
  induction n with | zero => exact Nat.le_refl 0 | succ m ih =>
    have := ih fun i hi => h i (by omega); have := h m (by omega); simp only [sumRange]; omega
private theorem sumRange_add (f1 f2 : Nat → Nat) (n : Nat) :
    sumRange (fun i => f1 i + f2 i) n = sumRange f1 n + sumRange f2 n := by
  induction n with | zero => rfl | succ m ih => simp only [sumRange, ih]; omega
private theorem sumRange_const (c n : Nat) : sumRange (fun _ => c) n = n * c := by
  induction n with | zero => simp [sumRange] | succ m ih => simp [sumRange, ih, Nat.succ_mul]
private theorem sumRange_swap (f : Nat → Nat → Nat) (a b : Nat) :
    sumRange (fun i => sumRange (fun j => f i j) b) a = sumRange (fun j => sumRange (fun i => f i j) a) b := by
  induction a with
  | zero => simp only [sumRange]; exact ((sumRange_const 0 b).trans (Nat.mul_zero b)).symm
  | succ n ih => simp only [sumRange, ih, ← sumRange_add]
private theorem sumRange_le_add_const (f h : Nat → Nat) (n c : Nat)
    (hle : ∀ i, i < n → f i ≤ h i + c) : sumRange f n ≤ sumRange h n + n * c := by
  have h1 := sumRange_mono f (fun i => h i + c) n hle; rwa [sumRange_add, sumRange_const] at h1
private theorem sumRange_lt (n k : Nat) (hk : k ≤ n) : sumRange (fun j => if j < k then 1 else 0) n = k := by
  induction n generalizing k with
  | zero => have h0 : k = 0 := by omega
            subst h0; rfl
  | succ m ih =>
    simp only [sumRange]
    by_cases hkm : k ≤ m
    · simp [ih k hkm, show ¬ (m < k) by omega]
    · have hkeq : k = m + 1 := by omega
      subst hkeq
      rw [sumRange_congr (f2 := fun j => if j < m then 1 else 0) fun j hj => by simp [hj, Nat.lt_succ_of_lt hj],
          ih m (Nat.le_refl m)]; simp
private theorem sumRange_indicator (n t : Nat) (ht : t < n) : sumRange (fun j => if t = j then 1 else 0) n = 1 := by
  have h1 := sumRange_lt n (t + 1) (by omega)
  have h2 : sumRange (fun j => if j < t + 1 then 1 else 0) n =
      sumRange (fun j => (if j < t then 1 else 0) + (if t = j then 1 else 0)) n := sumRange_congr fun _ _ => by grind
  rw [h2, sumRange_add, sumRange_lt n t (by omega)] at h1; omega

/-- **Span-1 Staircase Equivalence:** for non-increasing `f` on `[0, n)` with span `≤ 1`,
    `q < f t ↔ q * n + t < sumRange f n`. Unifies `empty_valid_d1` and `rowStrideCompose_valid`. -/
private theorem staircase_iff (n q t : Nat) (f : Nat → Nat) (ht : t < n)
    (hmono : ∀ i j, i ≤ j → j < n → f j ≤ f i) (hspan : ∀ i j, i ≤ j → j < n → f i ≤ f j + 1) :
    q < f t ↔ q * n + t < sumRange f n := by
  constructor
  · intro hqt
    have hlow := sumRange_mono (fun j => q + if j < t + 1 then 1 else 0) f n fun j hj => by
      split
      · have := hmono j t (by omega) ht; omega
      · have := hspan t j (by omega) hj; omega
    rw [sumRange_add, sumRange_const, sumRange_lt n (t + 1) (by omega), Nat.mul_comm n q] at hlow; omega
  · intro hlt; refine Nat.lt_of_not_le fun hft => ?_
    have hhi := sumRange_mono f (fun j => q + if j < t then 1 else 0) n fun j hj => by
      split
      · have := hspan j t (by omega) ht; omega
      · have := hmono t j (by omega) hj; omega
    rw [sumRange_add, sumRange_const, sumRange_lt n t (by omega), Nat.mul_comm n q] at hhi; omega
private theorem sumRange_le_mul_of_mono (g d R : Nat) (hg : 0 < g) (z : Nat → Nat) (hz : IsMonotoneProfile g d R z) :
    sumRange z g ≤ g * R := by
  rw [← sumRange_const R g]
  exact sumRange_mono z _ g fun c hc => Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.1 hg)
theorem empty_valid_d1 (g : Nat) (hg : 0 < g) : ValidPeriodic g 1 [] := by
  intro R z hz
  refine ⟨sumRange_le_mul_of_mono g 1 R hg z hz, fun w _ => ?_⟩
  show ProfileInit g z w = decide (sumRange z g ≤ w); unfold ProfileInit
  have hw_eq : (w / g) * g + w % g = w := by rw [Nat.mul_comm]; exact Nat.div_add_mod w g
  have hkey := staircase_iff g (w / g) (w % g) z (Nat.mod_lt w hg) hz.1 fun i j _ hj => by
    have := hz.1 0 i (Nat.zero_le i) (by omega); have := hz.1 j (g - 1) (by omega) (by omega); have := hz.2.2 hg; omega
  rw [hw_eq] at hkey; exact decide_eq_decide.mpr (by omega)

/-! ### Part 4: Double-Sided `(k_top, k_bot)` Constant-Padding Soundness Theorem -/

def padVec (N kTop : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun w => if w < kTop then false else if w < kTop + N then v (w - kTop) else true
def pruneDoubleSided (kTop hi : Nat) (net : List (Nat × Nat)) : List (Nat × Nat) :=
  net.filterMap fun p => if kTop ≤ p.1 ∧ p.2 < hi then some (p.1 - kTop, p.2 - kTop) else none

private theorem applyCE_padVec_outside (N kTop a b : Nat) (hab : a < b)
    (hout : a < kTop ∨ kTop + N ≤ b) (v : Nat → Bool) : applyCE a b (padVec N kTop v) = padVec N kTop v := by
  funext w; unfold applyCE padVec; rcases hout with ha | hb <;> grind
private theorem applyCE_padVec_mid (N kTop a b : Nat) (ha : kTop ≤ a) (hb : b < kTop + N)
    (hab : a < b) (v : Nat → Bool) :
    applyCE a b (padVec N kTop v) = padVec N kTop (applyCE (a - kTop) (b - kTop) v) := by
  funext w; unfold applyCE padVec; grind
theorem doubleSidedPad_comm (N kTop : Nat) (net : List (Nat × Nat))
    (hstd : ∀ p ∈ net, p.1 < p.2) (v : Nat → Bool) :
    applyCEs net (padVec N kTop v) = padVec N kTop (applyCEs (pruneDoubleSided kTop (kTop + N) net) v) := by
  induction net generalizing v with
  | nil => rfl
  | cons p rest ih =>
    have hp := hstd p (List.mem_cons_self ..); have hrest := fun q hq => hstd q (List.mem_cons_of_mem _ hq)
    simp only [applyCEs, pruneDoubleSided, List.filterMap_cons]
    by_cases hmid : kTop ≤ p.1 ∧ p.2 < kTop + N
    · simp only [hmid, and_self, ↓reduceIte, applyCEs]
      rw [applyCE_padVec_mid N kTop p.1 p.2 hmid.1 hmid.2 hp v]; exact ih hrest _
    · simp only [hmid, ↓reduceIte]
      rw [applyCE_padVec_outside N kTop p.1 p.2 hp (by omega) v]; exact ih hrest v
theorem doubleSidedPad_sorts (N kTop kBot z : Nat) (net : List (Nat × Nat))
    (hstd : ∀ p ∈ net, p.1 < p.2) (v : Nat → Bool)
    (hsorts : IsSortedWithZeros (kTop + N + kBot) (kTop + z) (applyCEs net (padVec N kTop v))) :
    IsSortedWithZeros N z (applyCEs (pruneDoubleSided kTop (kTop + N) net) v) := by
  have hzN : z ≤ N := by
    by_cases hk : kBot = 0
    · have := hsorts.1; omega
    · have htop := hsorts.2 (kTop + N) (by omega)
      rw [doubleSidedPad_comm N kTop net hstd v] at htop; unfold padVec at htop
      simp only [show ¬ (kTop + N < kTop) by omega, show ¬ (kTop + N < kTop + N) by omega, ↓reduceIte] at htop
      have hdec : kTop + z ≤ kTop + N := of_decide_eq_true htop.symm
      omega
  refine ⟨hzN, fun w hw => ?_⟩
  have hfull := hsorts.2 (kTop + w) (by omega)
  rw [doubleSidedPad_comm N kTop net hstd v] at hfull; unfold padVec at hfull
  simp only [show ¬ (kTop + w < kTop) by omega, show kTop + w < kTop + N by omega,
    show kTop + w - kTop = w by omega, ↓reduceIte] at hfull
  rw [hfull]; exact decide_eq_decide.mpr (by omega)

/-! ### Part 5: Shift-Invariance Reduction (`R = d` suffices for ALL `R : Nat`!) -/

private theorem instantiate_bounds (g R : Nat) (net : List PGate) :
    ∀ p ∈ instantiate g R net, p.1 ≤ p.2 ∧ p.2 < g * R := by
  intro p hp; rcases List.mem_flatMap.mp hp with ⟨gt, _, hmem⟩
  rcases List.mem_filterMap.mp hmem with ⟨k, _, hsome⟩; dsimp only at hsome
  split at hsome
  · rename_i hlt; injection hsome with h; subst h; exact ⟨by omega, hlt⟩
  · cases hsome
private theorem instantiate_std (g R : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) : ∀ p ∈ instantiate g R net, p.1 < p.2 := by
  intro p hp; rcases List.mem_flatMap.mp hp with ⟨gt, hgt, hmem⟩
  rw [instantiateOne_eq_map g R hg gt] at hmem; rcases List.mem_map.mp hmem with ⟨k, _, rfl⟩
  have := (hwf gt hgt).2; omega
private theorem pruneDoubleSided_instantiateOne (g R base d : Nat) (hg : 0 < g) (gt : PGate)
    (hgt : gt.WellFormed g) (hbound : base + d ≤ R) :
    pruneDoubleSided (g * base) (g * base + g * d) (instantiateOne g R gt) = instantiateOne g d gt := by
  rw [instantiateOne_eq_map g R hg gt, instantiateOne_eq_map g d hg gt]
  unfold pruneDoubleSided; rw [List.filterMap_map]; simp only [Function.comp_def]
  let lo := min base (R - gt.delta g); let hi := min (base + (d - gt.delta g)) (R - gt.delta g)
  have hcond : ∀ k, k < R - gt.delta g →
      (g * base ≤ gt.u + k * g ∧ gt.u + k * g + gt.s < g * base + g * d ↔ lo ≤ k ∧ k < hi) := fun k hk => by
    have hlo : g * base ≤ gt.u + k * g ↔ base ≤ k := by
      rw [Nat.mul_comm g base, ← Nat.le_div_iff_mul_le hg, Nat.add_comm, (div_mod_mul_add hg hgt.1).1]
    have hhi : gt.u + k * g + gt.s < g * base + g * d ↔ gt.delta g + k < base + d := by
      rw [← Nat.mul_add, gate_lt_rows_iff g (base + d) k hg gt]
    omega
  rw [range_filterMap_band (R - gt.delta g) lo hi
        (fun k => g * base ≤ gt.u + k * g ∧ gt.u + k * g + gt.s < g * base + g * d)
        (fun k => (gt.u + k * g - g * base, gt.u + k * g + gt.s - g * base)) (by omega) (by omega) hcond,
      show hi - lo = d - gt.delta g by omega]
  refine List.map_congr_left fun j hj => ?_
  have hj' := List.mem_range.mp hj; have hlo_eq : lo = base := by omega
  have ha : gt.u + (lo + j) * g = g * base + (gt.u + j * g) := by rw [hlo_eq, Nat.add_mul, Nat.mul_comm base g]; omega
  simp only [Prod.mk.injEq]; omega
private theorem applyPNet_padVec (g R base d : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) (hbound : base + d ≤ R) (u : Nat → Bool) :
    applyPNet g R net (padVec (g * d) (g * base) u) = padVec (g * d) (g * base) (applyPNet g d net u) := by
  unfold applyPNet
  rw [doubleSidedPad_comm (g * d) (g * base) (instantiate g R net) (instantiate_std g R hg net hwf) u]; congr 2
  induction net with
  | nil => rfl
  | cons gt rest ih =>
    have h1 := pruneDoubleSided_instantiateOne g R base d hg gt (hwf gt (List.mem_cons_self ..)) hbound
    have h2 := ih fun x hx => hwf x (List.mem_cons_of_mem _ hx)
    change pruneDoubleSided (g * base) (g * base + g * d) (instantiateOne g R gt ++ instantiate g R rest) =
      instantiateOne g d gt ++ instantiate g d rest
    unfold pruneDoubleSided at h1 h2 ⊢; rw [List.filterMap_append, h1, h2]
private theorem profileInit_eq_padVec (g base m : Nat) (hg : 0 < g) (z : Nat → Nat)
    (hlo : ∀ c, c < g → base ≤ z c) (hhi : ∀ c, c < g → z c ≤ base + m) :
    ProfileInit g z = padVec (g * m) (g * base) (ProfileInit g fun c => z c - base) := by
  funext w; unfold padVec ProfileInit; have hc := Nat.mod_lt w hg
  by_cases h1 : w < g * base
  · have := (Nat.div_lt_iff_lt_mul hg).mpr (by rw [Nat.mul_comm]; exact h1)
    have := hlo (w % g) hc; simp [h1, show ¬ (z (w % g) ≤ w / g) by omega]
  · by_cases h2 : w < g * base + g * m
    · let w' := w - g * base
      have hw : w = g * base + w' := by omega
      have := hlo (w' % g) (Nat.mod_lt w' hg)
      simp only [h1, h2, ↓reduceIte]; rw [hw, Nat.add_sub_cancel_left, Nat.mul_add_div hg, Nat.mul_add_mod]
      exact decide_eq_decide.mpr (by omega)
    · have hdiv : base + m ≤ w / g := (Nat.le_div_iff_mul_le hg).mpr (by rw [Nat.mul_comm, Nat.mul_add]; omega)
      simp [h1, h2, Nat.le_trans (hhi (w % g) hc) hdiv]

theorem validPeriodic_of_bounded (g d : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g)
    (hfin : ∀ z, IsMonotoneProfile g d d z → z (g - 1) = 0 →
      IsSortedWithZeros (g * d) (sumRange z g) (applyPNet g d net (ProfileInit g z))) :
    ValidPeriodic g d net := by
  intro R z hz
  let base := z (g - 1); let R' := max R (base + d); let zn : Nat → Nat := fun c => z c - base
  have hbase_le : ∀ c, c < g → base ≤ z c := fun c hc => hz.1 c (g - 1) (by omega) (by omega)
  have hpadR := profileInit_eq_padVec g 0 R hg z (fun _ _ => Nat.zero_le _)
    (fun c hc => by simpa using Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.1 hg))
  have hpadB := profileInit_eq_padVec g base d hg z hbase_le
    (fun c hc => Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.2 hg))
  have hstep1 := applyPNet_padVec g R' 0 R hg net hwf (by omega) (ProfileInit g z)
  have hstep2 := applyPNet_padVec g R' base d hg net hwf (Nat.le_max_right R (base + d)) (ProfileInit g zn)
  simp only [Nat.sub_zero] at hpadR; rw [← hpadR] at hstep1; rw [← hpadB] at hstep2
  have hzn_mono : IsMonotoneProfile g d d zn :=
    ⟨fun c1 c2 h12 hc2 => by have := hz.1 c1 c2 h12 hc2; simp only [zn]; omega,
     fun _ => by have := hz.2.2 hg; simp only [zn]; omega, fun _ => by have := hz.2.2 hg; simp only [zn]; omega⟩
  have hsorted := hfin zn hzn_mono (by simp [zn, base])
  have hsum_z : sumRange z g = sumRange zn g + g * base := by
    rw [← sumRange_const base g, ← sumRange_add]
    exact sumRange_congr fun c hc => by have := hbase_le c hc; simp only [zn]; omega
  have hzn_le : sumRange zn g ≤ g * d := by
    rw [← sumRange_const d g]
    exact sumRange_mono zn _ g fun c hc => Nat.le_trans (hzn_mono.1 0 c (Nat.zero_le c) hc) (hzn_mono.2.1 hg)
  refine ⟨sumRange_le_mul_of_mono g d R hg z hz, fun w hw => ?_⟩
  have heqR : applyPNet g R net (ProfileInit g z) w = applyPNet g R' net (ProfileInit g z) w := by
    have := congrFun hstep1 w; unfold padVec at this; simp [hw] at this; exact this.symm
  rw [heqR, hstep2]; unfold padVec
  by_cases h1 : w < g * base
  · simp [h1, show ¬ (sumRange z g ≤ w) by omega]
  · by_cases h2 : w < g * base + g * d
    · simp only [h1, h2, ↓reduceIte, hsorted.2 (w - g * base) (by omega), hsum_z]
      exact decide_eq_decide.mpr (by omega)
    · simp [h1, h2, show sumRange z g ≤ w by omega]

/-! ### Part 6: Row-Stride Lift — Algebra & Exact Soundness Theorem -/

def liftRowStrideOne (g mult : Nat) (gt : PGate) : PGate :=
  { u := gt.u, s := mult * ((gt.u + gt.s) / g) * g + (gt.u + gt.s) % g - gt.u }
def liftRowStride (g mult : Nat) (net : List PGate) : List PGate := net.map (liftRowStrideOne g mult)
theorem liftRowStride_length (g mult : Nat) (net : List PGate) : (liftRowStride g mult net).length = net.length := by simp [liftRowStride]
private theorem mul_le_lift (g mult q : Nat) (hm : 1 ≤ mult) : g * q ≤ mult * q * g := by
  rw [Nat.mul_comm g q, Nat.mul_assoc]; simpa [Nat.one_mul, Nat.mul_assoc] using Nat.mul_le_mul_right (q * g) hm
theorem liftRowStrideOne_add (g mult : Nat) (hm : 1 ≤ mult) (gt : PGate) (_hgt : gt.WellFormed g) :
    (liftRowStrideOne g mult gt).u + (liftRowStrideOne g mult gt).s = mult * gt.delta g * g + (gt.u + gt.s) % g := by
  unfold liftRowStrideOne PGate.delta; dsimp only
  have := Nat.div_add_mod (gt.u + gt.s) g; have := mul_le_lift g mult ((gt.u + gt.s) / g) hm; omega
theorem liftRowStrideOne_wf (g mult : Nat) (hm : 1 ≤ mult) (gt : PGate) (hgt : gt.WellFormed g) :
    (liftRowStrideOne g mult gt).WellFormed g := by
  have hadd := liftRowStrideOne_add g mult hm gt hgt
  have := Nat.div_add_mod (gt.u + gt.s) g; have := mul_le_lift g mult (gt.delta g) hm
  unfold PGate.delta at hadd this; have hu : (liftRowStrideOne g mult gt).u = gt.u := rfl
  exact ⟨hgt.1, by have := hgt.2; omega⟩
theorem liftRowStride_wf (g mult : Nat) (hm : 1 ≤ mult) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) : ∀ gt ∈ liftRowStride g mult net, gt.WellFormed g := by
  intro gt hgt; rcases List.mem_map.mp hgt with ⟨x, hx, rfl⟩; exact liftRowStrideOne_wf g mult hm x (hwf x hx)
theorem liftRowStrideOne_delta (g mult : Nat) (hg : 0 < g) (hm : 1 ≤ mult)
    (gt : PGate) (hgt : gt.WellFormed g) : (liftRowStrideOne g mult gt).delta g = mult * gt.delta g := by
  unfold PGate.delta; rw [liftRowStrideOne_add g mult hm gt hgt, (div_mod_mul_add hg (Nat.mod_lt _ hg)).1]; rfl
theorem liftRowStride_sigma (g mult : Nat) (hg : 0 < g) (hm : 1 ≤ mult) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g) : sigma g (liftRowStride g mult net) = mult * sigma g net := by
  induction net with
  | nil => simp [liftRowStride, sigma]
  | cons gt rest ih =>
    have h2 := ih fun x hx => hwf x (List.mem_cons_of_mem _ hx)
    simp only [liftRowStride, List.map_cons, sigma, Nat.mul_add] at h2 ⊢
    rw [liftRowStrideOne_delta g mult hg hm gt (hwf gt (List.mem_cons_self ..)), h2]
theorem rowStrideCompose_sigma (g d2 : Nat) (hg : 0 < g) (hd2 : 1 ≤ d2) (n1 n2 : List PGate)
    (hwf1 : ∀ gt ∈ n1, gt.WellFormed g) : sigma g (liftRowStride g d2 n1 ++ n2) = d2 * sigma g n1 + sigma g n2 := by
  rw [sigma_append, liftRowStride_sigma g d2 hg hd2 n1 hwf1]

def embedClass (g d2 t w : Nat) : Nat := ((w / g) * d2 + t) * g + w % g
def sliceClass (g d2 t : Nat) (v : Nat → Bool) : Nat → Bool := fun w => v (embedClass g d2 t w)
def classRows (R d2 t : Nat) : Nat := (R + d2 - 1 - t) / d2
private def projClass (g d2 w : Nat) : Nat := (w / g / d2) * g + w % g
private def filterClass (g d2 t : Nat) (cs : List (Nat × Nat)) : List (Nat × Nat) :=
  cs.filterMap fun p => if (p.1 / g) % d2 = t then some (projClass g d2 p.1, projClass g d2 p.2) else none
private theorem nat_eq_of_lt_iff {a b : Nat} (h : ∀ q, q < a ↔ q < b) : a = b := by have := h a; have := h b; omega
private theorem embedClass_div_mod (g d2 t w : Nat) (hg : 0 < g) :
    embedClass g d2 t w / g = (w / g) * d2 + t ∧ embedClass g d2 t w % g = w % g := div_mod_mul_add hg (Nat.mod_lt w hg)
private theorem embedClass_eq_iff (g d2 t w1 w2 : Nat) (hg : 0 < g) (hd2 : 0 < d2) :
    embedClass g d2 t w1 = embedClass g d2 t w2 ↔ w1 = w2 := by
  refine ⟨fun heq => ?_, congrArg _⟩
  have h1 := embedClass_div_mod g d2 t w1 hg; have h2 := embedClass_div_mod g d2 t w2 hg
  have hadd : (w1 / g) * d2 + t = (w2 / g) * d2 + t := by rw [← h1.1, ← h2.1, heq]
  have hq : w1 / g = w2 / g := Nat.eq_of_mul_eq_mul_right hd2 (by omega)
  have hm : w1 % g = w2 % g := by rw [← h1.2, ← h2.2, heq]
  have := Nat.div_add_mod w1 g; have := Nat.div_add_mod w2 g; rw [hq, hm] at *; omega
private theorem embedClass_projClass (g d2 t w : Nat) (hg : 0 < g) (hmod : (w / g) % d2 = t) :
    embedClass g d2 t (projClass g d2 w) = w := by
  unfold embedClass projClass; have hdm := div_mod_mul_add (q := w / g / d2) hg (Nat.mod_lt w hg)
  rw [hdm.1, hdm.2, show (w / g / d2) * d2 + t = w / g by rw [← hmod, Nat.mul_comm]; exact Nat.div_add_mod (w / g) d2,
      Nat.mul_comm]; exact Nat.div_add_mod w g

private theorem sliceClass_applyCEs (g d2 t : Nat) (hg : 0 < g) (hd2 : 0 < d2) (ht : t < d2)
    (cs : List (Nat × Nat)) (hsame : ∀ p ∈ cs, (p.1 / g) % d2 = (p.2 / g) % d2) (v : Nat → Bool) :
    sliceClass g d2 t (applyCEs cs v) = applyCEs (filterClass g d2 t cs) (sliceClass g d2 t v) := by
  induction cs generalizing v with
  | nil => rfl
  | cons p rest ih =>
    have hp := hsame p (List.mem_cons_self ..); have hrest := fun q hq => hsame q (List.mem_cons_of_mem _ hq)
    simp only [applyCEs, filterClass, List.filterMap_cons]
    by_cases h : (p.1 / g) % d2 = t
    · simp only [h, ↓reduceIte, applyCEs]; rw [ih hrest]; congr 1
      have hs : sliceClass g d2 t (applyCE (embedClass g d2 t (projClass g d2 p.1))
          (embedClass g d2 t (projClass g d2 p.2)) v) =
          applyCE (projClass g d2 p.1) (projClass g d2 p.2) (sliceClass g d2 t v) := by
        funext w; unfold sliceClass applyCE; simp [embedClass_eq_iff g d2 t _ _ hg hd2]
      rwa [embedClass_projClass g d2 t p.1 hg h, embedClass_projClass g d2 t p.2 hg (hp ▸ h)] at hs
    · simp only [h, ↓reduceIte]; rw [ih hrest]; congr 1
      funext w; unfold sliceClass applyCE
      have hmod : (embedClass g d2 t w / g) % d2 = t := by rw [(embedClass_div_mod g d2 t w hg).1, (div_mod_mul_add hd2 ht).2]
      simp [show embedClass g d2 t w ≠ p.1 from fun heq => h (heq ▸ hmod),
            show embedClass g d2 t w ≠ p.2 from fun heq => (hp ▸ h) (heq ▸ hmod)]

private theorem classRows_iff (R d2 t q : Nat) (hd2 : 0 < d2) (ht : t < d2) :
    q * d2 + t < R ↔ q < classRows R d2 t := by
  unfold classRows
  rw [show q < (R + d2 - 1 - t) / d2 ↔ q + 1 ≤ (R + d2 - 1 - t) / d2 by omega, Nat.le_div_iff_mul_le hd2, Nat.add_mul, Nat.one_mul]; omega
private theorem classRows_sub_mul (R d2 t k : Nat) (hd2 : 0 < d2) (ht : t < d2) :
    classRows (R - d2 * k) d2 t = classRows R d2 t - k :=
  nat_eq_of_lt_iff fun q => by
    rw [← classRows_iff (R - d2 * k) d2 t q hd2 ht, show q < classRows R d2 t - k ↔ q + k < classRows R d2 t by omega,
        ← classRows_iff R d2 t (q + k) hd2 ht, Nat.add_mul, Nat.mul_comm k d2]; omega
private theorem classRows_le_add {x y k d t1 t2 : Nat} (hd : 0 < d) (ht2 : t2 < d)
    (h : x + t2 ≤ y + t1 + k * d) : classRows x d t1 ≤ classRows y d t2 + k := by
  unfold classRows
  have hle := Nat.div_le_div_right (c := d) (show x + d - 1 - t1 ≤ (y + d - 1 - t2) + k * d by omega)
  rwa [Nat.add_mul_div_right _ _ hd] at hle
private theorem classRows_le_of_mul {x y d : Nat} (hd : 0 < d) (h : x ≤ d * y) : classRows x d 0 ≤ y := by
  unfold classRows
  have hle := Nat.div_le_div_right (c := d) (show x + d - 1 - 0 ≤ y * d + (d - 1) by rw [Nat.mul_comm]; omega)
  rwa [(div_mod_mul_add hd (by omega : d - 1 < d)).1] at hle
private theorem classRows_succ (m d2 t : Nat) (hd2 : 0 < d2) (ht : t < d2) :
    classRows (m + 1) d2 t = classRows m d2 t + (if m % d2 = t then 1 else 0) ∧
    (m % d2 = t → classRows m d2 t = m / d2) := by
  have hdiv := Nat.div_add_mod m d2; rw [Nat.mul_comm d2 (m / d2)] at hdiv
  by_cases h : m % d2 = t
  · have hcm : classRows m d2 t = m / d2 := nat_eq_of_lt_iff fun q => by
      rw [← classRows_iff m d2 t q hd2 ht]
      have : q * d2 < (m / d2) * d2 ↔ q < m / d2 := ⟨Nat.lt_of_mul_lt_mul_right, fun h => Nat.mul_lt_mul_of_pos_right h hd2⟩; omega
    have hcs : classRows (m + 1) d2 t = m / d2 + 1 := nat_eq_of_lt_iff fun q => by
      rw [← classRows_iff (m + 1) d2 t q hd2 ht]
      have : q * d2 ≤ (m / d2) * d2 ↔ q ≤ m / d2 := ⟨fun h => Nat.le_of_mul_le_mul_right h hd2, Nat.mul_le_mul_right d2⟩; omega
    exact ⟨by simp [h, hcm, hcs], fun _ => hcm⟩
  · have hceq : classRows (m + 1) d2 t = classRows m d2 t := nat_eq_of_lt_iff fun q => by
      rw [← classRows_iff (m + 1) d2 t q hd2 ht, ← classRows_iff m d2 t q hd2 ht]
      have : q * d2 + t ≠ m := fun heq => h (by rw [← heq, (div_mod_mul_add hd2 ht).2]); omega
    exact ⟨by simp [h, hceq], fun hm => absurd hm h⟩
private theorem sumRange_classRows (d2 : Nat) (hd2 : 0 < d2) (x : Nat) : sumRange (fun t => classRows x d2 t) d2 = x := by
  induction x with
  | zero => rw [sumRange_congr (f2 := fun _ => 0) fun t ht => by unfold classRows; exact Nat.div_eq_of_lt (by omega), sumRange_const]; simp
  | succ m ih => rw [sumRange_congr fun t ht => (classRows_succ m d2 t hd2 ht).1, sumRange_add, ih, sumRange_indicator d2 (m % d2) (Nat.mod_lt m hd2)]
private theorem range_filterMap_mod (R d2 t : Nat) (hd2 : 0 < d2) (ht : t < d2) :
    (List.range R).filterMap (fun k => if k % d2 = t then some (k / d2) else none) = List.range (classRows R d2 t) := by
  induction R with
  | zero => have h0 : classRows 0 d2 t = 0 := Nat.div_eq_of_lt (by omega); simp [h0]
  | succ m ih =>
    have ⟨hsucc, hdiv⟩ := classRows_succ m d2 t hd2 ht
    rw [List.range_succ, List.filterMap_append, ih, hsucc]; simp only [List.filterMap_cons, List.filterMap_nil]
    by_cases h : m % d2 = t <;> simp [h, List.range_succ]; exact (hdiv h).symm
private theorem sliceClass_applyPGate_lift (g R d2 t : Nat) (hg : 0 < g) (hd2 : 0 < d2) (ht : t < d2)
    (gt : PGate) (hgt : gt.WellFormed g) (v : Nat → Bool) :
    sliceClass g d2 t (applyPGate g R (liftRowStrideOne g d2 gt) v) =
      applyPGate g (classRows R d2 t) gt (sliceClass g d2 t v) := by
  unfold applyPGate; let gt' := liftRowStrideOne g d2 gt
  have hadd : gt'.u + gt'.s = d2 * gt.delta g * g + (gt.u + gt.s) % g := liftRowStrideOne_add g d2 hd2 gt hgt
  have hdel := liftRowStrideOne_delta g d2 hg hd2 gt hgt
  have ha_dm : ∀ k, (gt'.u + k * g) / g = k ∧ (gt'.u + k * g) % g = gt.u := fun k => by
    change (gt.u + k * g) / g = k ∧ (gt.u + k * g) % g = gt.u; rw [Nat.add_comm]; exact div_mod_mul_add hg hgt.1
  have hb_dm : ∀ k, (gt'.u + k * g + gt'.s) / g = k + d2 * gt.delta g ∧
      (gt'.u + k * g + gt'.s) % g = (gt.u + gt.s) % g := fun k => by
    rw [show gt'.u + k * g + gt'.s = (k + d2 * gt.delta g) * g + (gt.u + gt.s) % g by
        have := Nat.add_mul k (d2 * gt.delta g) g; omega]
    exact div_mod_mul_add hg (Nat.mod_lt _ hg)
  change sliceClass g d2 t (applyCEs (instantiateOne g R gt') v) = _
  rw [instantiateOne_eq_map g R hg gt', instantiateOne_eq_map g (classRows R d2 t) hg gt, hdel]
  have hsame : ∀ p ∈ (List.range (R - d2 * gt.delta g)).map (fun k => (gt'.u + k * g, gt'.u + k * g + gt'.s)),
      (p.1 / g) % d2 = (p.2 / g) % d2 := by
    intro p hp; rcases List.mem_map.mp hp with ⟨k, _, rfl⟩; rw [(ha_dm k).1, (hb_dm k).1, Nat.add_comm, Nat.mul_add_mod]
  rw [sliceClass_applyCEs g d2 t hg hd2 ht _ hsame v]; congr 1; unfold filterClass
  rw [List.filterMap_map, ← classRows_sub_mul R d2 t (gt.delta g) hd2 ht,
      ← range_filterMap_mod (R - d2 * gt.delta g) d2 t hd2 ht, ← filterMap_some, List.filterMap_filterMap]
  refine filterMap_congr _ _ _ fun k _ => ?_
  by_cases hkt : k % d2 = t
  · have hpa : projClass g d2 (gt'.u + k * g) = gt.u + (k / d2) * g := by unfold projClass; rw [(ha_dm k).1, (ha_dm k).2, Nat.add_comm]
    have hpb : projClass g d2 (gt'.u + k * g + gt'.s) = gt.u + (k / d2) * g + gt.s := by
      unfold projClass; rw [(hb_dm k).1, (hb_dm k).2, Nat.add_comm k _, Nat.mul_add_div hd2, Nat.add_mul]
      have := Nat.div_add_mod (gt.u + gt.s) g; unfold PGate.delta; rw [Nat.mul_comm ((gt.u + gt.s) / g) g]; omega
    simp [Function.comp, hkt, (ha_dm k).1, hpa, hpb]
  · simp [Function.comp, hkt, (ha_dm k).1]
private theorem sliceClass_applyPNet_lift (g R d2 t : Nat) (hg : 0 < g) (hd2 : 0 < d2) (ht : t < d2)
    (net : List PGate) (hwf : ∀ gt ∈ net, gt.WellFormed g) (v : Nat → Bool) :
    sliceClass g d2 t (applyPNet g R (liftRowStride g d2 net) v) =
      applyPNet g (classRows R d2 t) net (sliceClass g d2 t v) := by
  induction net generalizing v with
  | nil => rfl
  | cons gt rest ih =>
    have h2 := ih (fun x hx => hwf x (List.mem_cons_of_mem _ hx)) (applyPGate g R (liftRowStrideOne g d2 gt) v)
    change sliceClass g d2 t (applyPNet g R (liftRowStrideOne g d2 gt :: liftRowStride g d2 rest) v) = _
    rw [applyPNet_cons, applyPNet_cons, h2, sliceClass_applyPGate_lift g R d2 t hg hd2 ht gt (hwf gt (List.mem_cons_self ..)) v]

/-- **THE ROW-STRIDE COMPOSITION THEOREM (Exact Semantic Soundness!)** -/
theorem rowStrideCompose_valid (g d1 d2 : Nat) (hg : 0 < g) (hd2 : 0 < d2)
    (n1 n2 : List PGate) (hwf1 : ∀ gt ∈ n1, gt.WellFormed g)
    (h1 : ValidPeriodic g d1 n1) (h2 : ValidPeriodic g d2 n2) :
    ValidPeriodic g (d1 * d2) (liftRowStride g d2 n1 ++ n2) := by
  intro R z hz; rw [applyPNet_append]
  let v1 := applyPNet g R (liftRowStride g d2 n1) (ProfileInit g z)
  let zt : Nat → Nat → Nat := fun t c => classRows (z c) d2 t
  let Zt : Nat → Nat := fun t => sumRange (zt t) g
  let z' : Nat → Nat := fun c => sumRange (fun t => classRows (Zt t) g c) d2
  have hclass_sorted : ∀ t, t < d2 → IsSortedWithZeros (g * classRows R d2 t) (Zt t) (sliceClass g d2 t v1) := by
    intro t ht; dsimp only [v1]; rw [sliceClass_applyPNet_lift g R d2 t hg hd2 ht n1 hwf1]
    have hinit : sliceClass g d2 t (ProfileInit g z) = ProfileInit g (zt t) := by
      funext w; unfold sliceClass ProfileInit; rw [(embedClass_div_mod g d2 t w hg).1, (embedClass_div_mod g d2 t w hg).2]
      have := classRows_iff (z (w % g)) d2 t (w / g) hd2 ht; exact decide_eq_decide.mpr (by dsimp only [zt]; omega)
    rw [hinit]
    exact h1 (classRows R d2 t) (zt t)
      ⟨fun c1 c2 h12 hc2 => Nat.div_le_div_right (by have := hz.1 c1 c2 h12 hc2; omega),
       fun _ => Nat.div_le_div_right (by have := hz.2.1 hg; omega),
       fun _ => classRows_le_add hd2 ht (by have := hz.2.2 hg; omega)⟩
  have hZt_mono : ∀ t1 t2, t1 ≤ t2 → t2 < d2 → Zt t2 ≤ Zt t1 := fun t1 t2 _ _ =>
    sumRange_mono _ _ g fun _ _ => Nat.div_le_div_right (by omega)
  have hZt_span : ∀ t1 t2, t1 ≤ t2 → t2 < d2 → Zt t1 ≤ Zt t2 + g := fun t1 t2 _ ht2 => by
    simpa [Nat.mul_one] using sumRange_le_add_const (zt t1) (zt t2) g 1 fun _ _ => classRows_le_add (k := 1) hd2 ht2 (by omega)
  have hv1_eq : ∀ w, w < g * R → v1 w = ProfileInit g z' w := by
    intro w hw; let r := w / g; let c := w % g; let q := r / d2; let t := r % d2
    have hc : c < g := Nat.mod_lt w hg; have ht : t < d2 := Nat.mod_lt r hd2
    have hr_lt : r < R := (Nat.div_lt_iff_lt_mul hg).mpr (by rw [Nat.mul_comm]; exact hw)
    have hr_eq : r = q * d2 + t := by have := (Nat.div_add_mod r d2).symm; rw [Nat.mul_comm] at this; exact this
    have hidx_lt : q * g + c < g * classRows R d2 t := by
      have := Nat.mul_le_mul_left g ((classRows_iff R d2 t q hd2 ht).mp (by omega))
      rw [Nat.mul_succ, Nat.mul_comm g q] at this; omega
    have hv1w : v1 w = decide (Zt t ≤ q * g + c) := by
      rw [← embedClass_projClass g d2 t w hg rfl]; exact (hclass_sorted t ht).2 _ hidx_lt
    rw [hv1w]; unfold ProfileInit; let f : Nat → Nat := fun s => classRows (Zt s) g c
    have hkey := staircase_iff d2 q t f ht
      (fun s1 s2 h12 hs2 => Nat.div_le_div_right (by have := hZt_mono s1 s2 h12 hs2; omega))
      (fun s1 s2 h12 hs2 => classRows_le_add (k := 1) hg hc (by have := hZt_span s1 s2 h12 hs2; omega))
    have hcr : q * g + c < Zt t ↔ q < f t := classRows_iff (Zt t) g c q hg hc
    change decide (Zt t ≤ q * g + c) = decide (sumRange f d2 ≤ r)
    exact decide_eq_decide.mpr (by rw [hr_eq]; omega)
  have hz'_mono : IsMonotoneProfile g d2 R z' :=
    ⟨fun c1 c2 _ _ => sumRange_mono _ _ d2 fun _ _ => Nat.div_le_div_right (by omega),
     fun _ => by
       have hle := sumRange_mono (fun t => classRows (Zt t) g 0) (fun t => classRows R d2 t) d2 fun t _ =>
         classRows_le_of_mul hg (by
           rw [← sumRange_const (classRows R d2 t) g]
           exact sumRange_mono (zt t) _ g fun c hc =>
             Nat.div_le_div_right (by have := Nat.le_trans (hz.1 0 c (Nat.zero_le c) hc) (hz.2.1 hg); omega))
       rwa [sumRange_classRows d2 hd2 R] at hle,
     fun _ => by
       simpa [Nat.mul_one] using sumRange_le_add_const (fun t => classRows (Zt t) g 0)
         (fun t => classRows (Zt t) g (g - 1)) d2 1 fun _ _ => classRows_le_add (k := 1) hg (by omega) (by omega)⟩
  have hz'_sum : sumRange z' g = sumRange z g := by
    unfold z'; rw [sumRange_swap, sumRange_congr fun t _ => sumRange_classRows g hg (Zt t)]
    dsimp only [Zt, zt]; rw [sumRange_swap, sumRange_congr fun c _ => sumRange_classRows d2 hd2 (z c)]
  have hfinal := h2 R z' hz'_mono; rw [hz'_sum] at hfinal
  refine ⟨hfinal.1, fun w hw => ?_⟩
  change applyCEs (instantiate g R n2) v1 w = _
  rw [applyCEs_congr (g * R) (instantiate g R n2) v1 (ProfileInit g z')
    (fun p hp => by have := instantiate_bounds g R n2 p hp; exact ⟨by omega, this.2⟩) hv1_eq w hw]; exact hfinal.2 w hw

/-! ### Part 7: Column-Doubling Lift Exact Shift-Sum Theorem `F(g, 2^k) → F(2g, 2^k)` -/

def eoStage (g s : Nat) : List PGate := (List.range g).map fun m => { u := 2 * m + 1, s := 2 * s - 1 }
def eoMerge (g : Nat) : Nat → List PGate
  | 0 => []
  | k + 1 => eoStage g (2 ^ k) ++ eoMerge g k
def colDoubleLift (g k : Nat) (net : List PGate) : List PGate :=
  net.flatMap (fun gt => [{ u := 2 * gt.u, s := 2 * gt.s }, { u := 2 * gt.u + 1, s := 2 * gt.s }]) ++ eoMerge g k

private theorem double_delta_odd (g : Nat) (gt : PGate) :
    ({ u := 2 * gt.u + 1, s := 2 * gt.s } : PGate).delta (2 * g) = gt.delta g := by
  unfold PGate.delta; by_cases hg : g = 0
  · subst hg; simp
  · have hgpos : 0 < g := Nat.pos_of_ne_zero hg
    have := Nat.div_add_mod (gt.u + gt.s) g; have := Nat.mod_lt (gt.u + gt.s) hgpos
    have : ((gt.u + gt.s) / g) * (2 * g) = 2 * (g * ((gt.u + gt.s) / g)) := by rw [Nat.mul_comm _ (2 * g), Nat.mul_assoc]
    rw [show 2 * gt.u + 1 + 2 * gt.s = ((gt.u + gt.s) / g) * (2 * g) + (2 * ((gt.u + gt.s) % g) + 1) by omega,
        (div_mod_mul_add (by omega : 0 < 2 * g) (by omega)).1]
private theorem sigma_double_templates (g : Nat) (net : List PGate) :
    sigma (2 * g) (net.flatMap fun gt =>
      [{ u := 2 * gt.u, s := 2 * gt.s }, { u := 2 * gt.u + 1, s := 2 * gt.s }]) = 2 * sigma g net := by
  induction net with
  | nil => rfl
  | cons gt rest ih =>
    have hev : ({ u := 2 * gt.u, s := 2 * gt.s } : PGate).delta (2 * g) = gt.delta g := by
      unfold PGate.delta; rw [show 2 * gt.u + 2 * gt.s = 2 * (gt.u + gt.s) by omega, Nat.mul_div_mul_left _ _ (by omega)]
    simp only [List.flatMap_cons, sigma_append, sigma, Nat.add_zero]; rw [hev, double_delta_odd, ih]; omega
private theorem sigma_const {α} (g c : Nat) (xs : List α) (f : α → PGate)
    (h : ∀ x ∈ xs, (f x).delta g = c) : sigma g (xs.map f) = xs.length * c := by
  induction xs with | nil => simp [sigma] | cons x xs ih =>
    simp only [List.map_cons, sigma, List.length_cons, Nat.succ_mul]
    rw [h x (List.mem_cons_self ..), ih fun y hy => h y (List.mem_cons_of_mem _ hy)]; omega
theorem eoStage_sigma (g s : Nat) (hs : 1 ≤ s) (hsg : s ≤ g) : sigma (2 * g) (eoStage g s) = s := by
  unfold eoStage
  have hsplit : List.range g = List.range (g - s) ++ (List.range s).map ((g - s) + ·) := by rw [← List.range_add, show g - s + s = g by omega]
  rw [hsplit, List.map_append, sigma_append]
  have h1 := sigma_const (2 * g) 0 (List.range (g - s)) (fun m => { u := 2 * m + 1, s := 2 * s - 1 }) fun m hm => by
    have := List.mem_range.mp hm; unfold PGate.delta
    rw [show 2 * m + 1 + (2 * s - 1) = 2 * (m + s) by omega, Nat.mul_div_mul_left _ _ (by omega), Nat.div_eq_of_lt (by omega)]
  have h2 := sigma_const (2 * g) 1 ((List.range s).map ((g - s) + ·))
    (fun m => { u := 2 * m + 1, s := 2 * s - 1 }) fun m hm => by
      rcases List.mem_map.mp hm with ⟨j, hj, rfl⟩; have := List.mem_range.mp hj; unfold PGate.delta
      rw [show 2 * (g - s + j) + 1 + (2 * s - 1) = 2 * (1 * g + j) by omega,
          Nat.mul_div_mul_left _ _ (by omega), (div_mod_mul_add (by omega : 0 < g) (by omega)).1]
  rw [h1, h2, List.length_map, List.length_range, List.length_range]; omega
theorem eoMerge_sigma (g k : Nat) (hk : 2 ^ k ≤ 2 * g) : sigma (2 * g) (eoMerge g k) = 2 ^ k - 1 := by
  induction k with
  | zero => rfl
  | succ m ih =>
    have hpow : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
    have hge1 : 1 ≤ 2 ^ m := Nat.one_le_pow m 2 (by omega)
    simp only [eoMerge, sigma_append]; rw [eoStage_sigma g (2 ^ m) hge1 (by omega), ih (by omega)]; omega
theorem colDoubleLift_sigma (g k : Nat) (hk : 2 ^ k ≤ 2 * g) (net : List PGate) :
    sigma (2 * g) (colDoubleLift g k net) = 2 * sigma g net + (2 ^ k - 1) := by
  unfold colDoubleLift; rw [sigma_append, sigma_double_templates, eoMerge_sigma g k hk]

/-! ### Part 8: Parametric Iterated Lift & Unified Decidable Kernel Verifiers -/

def iteratedLift (g d : Nat) (base : List PGate) : Nat → List PGate
  | 0 => []
  | m + 1 => liftRowStride g d (iteratedLift g d base m) ++ base
theorem iteratedLift_length (g d : Nat) (base : List PGate) (m : Nat) :
    (iteratedLift g d base m).length = base.length * m := by
  induction m with | zero => simp [iteratedLift] | succ k ih => simp [iteratedLift, liftRowStride_length, ih, Nat.mul_succ]
theorem iteratedLift_wf (g d : Nat) (hd : 1 ≤ d) (base : List PGate)
    (hwf : ∀ gt ∈ base, gt.WellFormed g) (m : Nat) : ∀ gt ∈ iteratedLift g d base m, gt.WellFormed g := by
  induction m with
  | zero => intro _ h; cases h
  | succ k ih => intro gt hgt; rcases List.mem_append.mp hgt with h1 | h2
                 · exact liftRowStride_wf g d hd _ ih gt h1
                 · exact hwf gt h2
theorem iteratedLift_valid (g d : Nat) (hg : 0 < g) (hd : 0 < d) (base : List PGate)
    (hwf : ∀ gt ∈ base, gt.WellFormed g) (hvalid : ValidPeriodic g d base) (m : Nat) :
    ValidPeriodic g (d ^ m) (iteratedLift g d base m) := by
  induction m with
  | zero => exact empty_valid_d1 g hg
  | succ k ih => rw [Nat.pow_succ]; exact rowStrideCompose_valid g (d ^ k) d hg hd _ base (iteratedLift_wf g d hd base hwf k) ih hvalid
theorem iteratedLift_sigma (g d : Nat) (hg : 0 < g) (hd : 1 ≤ d) (base : List PGate)
    (hwf : ∀ gt ∈ base, gt.WellFormed g) (m : Nat) :
    (d - 1) * sigma g (iteratedLift g d base m) = sigma g base * (d ^ m - 1) := by
  induction m with
  | zero => simp [iteratedLift, sigma]
  | succ k ih =>
    rw [iteratedLift, rowStrideCompose_sigma g d hg hd _ _ (iteratedLift_wf g d hd base hwf k), Nat.pow_succ, Nat.mul_comm (d ^ k) d]
    have hge1 : 1 ≤ d ^ k := Nat.one_le_pow k d hd
    calc (d - 1) * (d * sigma g (iteratedLift g d base k) + sigma g base)
        = d * ((d - 1) * sigma g (iteratedLift g d base k)) + (d - 1) * sigma g base := by
            rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm (d - 1) d, Nat.mul_assoc]
      _ = sigma g base * (d * (d ^ k - 1) + (d - 1)) := by
            rw [ih, ← Nat.mul_assoc, Nat.mul_comm d (sigma g base), Nat.mul_assoc, Nat.mul_comm (d - 1) (sigma g base), ← Nat.mul_add]
      _ = sigma g base * (d * d ^ k - 1) := by
            congr 1; rw [Nat.mul_sub_left_distrib, Nat.mul_one]; have := Nat.le_mul_of_pos_right d hge1; omega

private def checkWf (g : Nat) (net : List PGate) : Bool := net.all fun x => decide (x.u < g) && decide (0 < x.s)
private theorem wf_of_checkWf {g : Nat} {net : List PGate} (h : checkWf g net = true) :
    ∀ gt ∈ net, gt.WellFormed g := fun gt hgt => by
  have h1 := List.all_eq_true.mp h gt hgt; simp only [Bool.and_eq_true, decide_eq_true_eq] at h1; exact h1
private def checkMono (g d : Nat) (net : List PGate) : Nat → Nat → Nat → (Nat → Nat) → Nat → Bool
  | 0, _, _, u, Z => (List.range (g * d)).all fun w => applyPNet g d net (ProfileInit g u) w == decide (Z ≤ w)
  | rem + 1, idx, hi, u, Z => (List.range (hi + 1)).all fun x =>
      checkMono g d net rem (idx + 1) x (fun c => if c = idx then x else u c) (Z + x)
private def checkAllProfiles (g d : Nat) (net : List PGate) : Bool := checkMono g d net (g - 1) 0 d (fun _ => 0) 0
private theorem checkAllProfiles_sound (g d : Nat) (hg : 0 < g) (net : List PGate)
    (hok : checkAllProfiles g d net = true) :
    ∀ z, IsMonotoneProfile g d d z → z (g - 1) = 0 →
      IsSortedWithZeros (g * d) (sumRange z g) (applyPNet g d net (ProfileInit g z)) := by
  intro z hz hzlast
  have hrec : ∀ rem idx hi u Z, idx + rem = g - 1 → checkMono g d net rem idx hi u Z = true →
      (∀ c, c < g → u c = if c < idx then z c else 0) → Z = sumRange z idx → (0 < rem → z idx ≤ hi) →
      IsSortedWithZeros (g * d) (sumRange z g) (applyPNet g d net (ProfileInit g z)) := by
    intro rem; induction rem with
    | zero =>
      intro idx hi u Z hsum_idx hchk hu hZ _
      have hinit : ProfileInit g z = ProfileInit g u := by
        funext w; unfold ProfileInit; have hc := Nat.mod_lt w hg; rw [hu (w % g) hc]
        by_cases h : w % g < idx
        · simp [h]
        · simp [show w % g = g - 1 by omega, hzlast]
      have hsum : sumRange z g = Z := by
        have hstep : sumRange z ((g - 1) + 1) = sumRange z (g - 1) + z (g - 1) := rfl
        rw [show (g - 1) + 1 = g by omega] at hstep; rw [show idx = g - 1 by omega] at hZ; omega
      rw [hinit, hsum]
      refine ⟨hsum ▸ sumRange_le_mul_of_mono g d d hg z hz, fun w hw => ?_⟩
      exact beq_iff_eq.mp (List.all_eq_true.mp hchk w (List.mem_range.mpr hw))
    | succ r ih =>
      intro idx hi u Z hsum_idx hchk hu hZ hhi
      have hnext := List.all_eq_true.mp hchk (z idx) (List.mem_range.mpr (by have := hhi (by omega); omega))
      exact ih (idx + 1) (z idx) _ (Z + z idx) (by omega) hnext
        (fun c hc => by have := hu c hc; grind) (by rw [sumRange, hZ]) (fun _ => hz.1 idx (idx + 1) (by omega) (by omega))
  exact hrec (g - 1) 0 d (fun _ => 0) 0 (by omega) hok (fun _ _ => by simp) rfl (fun _ => hz.2.1 hg)

/-! ### Part 9: Base Kernels, Infinite Promoted Families & Record Corollaries -/

def f4_2 : List PGate := [{ u := 2, s := 2 }, { u := 3, s := 2 }, { u := 1, s := 1 }, { u := 3, s := 1 }]
def f4_4 : List PGate :=
  [ { u := 2, s := 6 }, { u := 3, s := 6 }, { u := 1, s := 3 }, { u := 3, s := 3 }
  , { u := 3, s := 5 }, { u := 2, s := 2 }, { u := 3, s := 2 }, { u := 3, s := 1 } ]
theorem f4_2_sigma : sigma 4 f4_2 = 3 := by decide
theorem f4_4_sigma : sigma 4 f4_4 = 11 := by decide
theorem f4_2_wf : ∀ gt ∈ f4_2, gt.WellFormed 4 := wf_of_checkWf (by decide)
theorem f4_4_wf : ∀ gt ∈ f4_4, gt.WellFormed 4 := wf_of_checkWf (by decide)
theorem f4_2_valid : ValidPeriodic 4 2 f4_2 :=
  validPeriodic_of_bounded 4 2 (by omega) f4_2 f4_2_wf (checkAllProfiles_sound 4 2 (by omega) f4_2 (by decide))
theorem f4_4_valid : ValidPeriodic 4 4 f4_4 :=
  validPeriodic_of_bounded 4 4 (by omega) f4_4 f4_4_wf (checkAllProfiles_sound 4 4 (by omega) f4_4 (by decide))

def promotedF4Pow4 : Nat → List PGate := iteratedLift 4 4 f4_4
theorem promotedF4Pow4_length (m : Nat) : (promotedF4Pow4 m).length = 8 * m := iteratedLift_length 4 4 f4_4 m
theorem promotedF4Pow4_wf (m : Nat) : ∀ gt ∈ promotedF4Pow4 m, gt.WellFormed 4 := iteratedLift_wf 4 4 (by omega) f4_4 f4_4_wf m
theorem promotedF4Pow4_valid (m : Nat) : ValidPeriodic 4 (4 ^ m) (promotedF4Pow4 m) :=
  iteratedLift_valid 4 4 (by omega) (by omega) f4_4 f4_4_wf f4_4_valid m
theorem promotedF4Pow4_sigma (m : Nat) : 3 * sigma 4 (promotedF4Pow4 m) = 11 * (4 ^ m - 1) := by
  simpa [promotedF4Pow4, f4_4_sigma] using iteratedLift_sigma 4 4 (by omega) (by omega) f4_4 f4_4_wf m
def promotedF4Odd (m : Nat) : List PGate := liftRowStride 4 2 (promotedF4Pow4 m) ++ f4_2
theorem promotedF4Odd_valid (m : Nat) : ValidPeriodic 4 (4 ^ m * 2) (promotedF4Odd m) :=
  rowStrideCompose_valid 4 (4 ^ m) 2 (by omega) (by omega) (promotedF4Pow4 m) f4_2 (promotedF4Pow4_wf m) (promotedF4Pow4_valid m) f4_2_valid
theorem promotedF4Odd_sigma (m : Nat) : 3 * sigma 4 (promotedF4Odd m) = 22 * 4 ^ m - 13 := by
  unfold promotedF4Odd; rw [rowStrideCompose_sigma 4 2 (by omega) (by omega) _ f4_2 (promotedF4Pow4_wf m), f4_2_sigma]
  have := promotedF4Pow4_sigma m; have : 1 ≤ 4 ^ m := Nat.one_le_pow m 4 (by omega); omega

def promotedF4_8   : List PGate := promotedF4Odd 1
def promotedF4_16  : List PGate := promotedF4Pow4 2
def promotedF4_32  : List PGate := promotedF4Odd 2
def promotedF4_64  : List PGate := promotedF4Pow4 3
def promotedF8_4   : List PGate := colDoubleLift 4 2 f4_4
def promotedF8_8   : List PGate := colDoubleLift 4 3 promotedF4_8
def promotedF16_4  : List PGate := colDoubleLift 8 2 promotedF8_4
def promotedF16_16 : List PGate := liftRowStride 16 4 promotedF16_4 ++ promotedF16_4
theorem cor_f4_8_sigma   : sigma 4 promotedF4_8 = 25 := by decide
theorem cor_f4_16_sigma  : sigma 4 promotedF4_16 = 55 := by decide
theorem cor_f4_32_sigma  : sigma 4 promotedF4_32 = 113 := by decide
theorem cor_f4_64_sigma  : sigma 4 promotedF4_64 = 231 := by decide
theorem cor_f8_4_sigma   : sigma 8 promotedF8_4 = 25 := by decide
theorem cor_f8_8_sigma   : sigma 8 promotedF8_8 = 57 := by decide
theorem cor_f16_4_sigma  : sigma 16 promotedF16_4 = 53 := by decide
theorem cor_f16_16_sigma : sigma 16 promotedF16_16 = 265 := by
  unfold promotedF16_16; rw [rowStrideCompose_sigma 16 4 (by omega) (by omega) _ _ (wf_of_checkWf (by decide)), cor_f16_4_sigma]
theorem cor_f4_8_valid  : ValidPeriodic 4 8 promotedF4_8 := promotedF4Odd_valid 1
theorem cor_f4_16_valid : ValidPeriodic 4 16 promotedF4_16 := promotedF4Pow4_valid 2
theorem cor_f4_32_valid : ValidPeriodic 4 32 promotedF4_32 := promotedF4Odd_valid 2
theorem cor_f4_64_valid : ValidPeriodic 4 64 promotedF4_64 := promotedF4Pow4_valid 3

def f3_3 : List PGate := [{ u := 2, s := 4 }, { u := 1, s := 2 }, { u := 2, s := 2 }, { u := 2, s := 1 }]
theorem f3_3_sigma : sigma 3 f3_3 = 5 := by decide
theorem f3_3_wf : ∀ gt ∈ f3_3, gt.WellFormed 3 := wf_of_checkWf (by decide)
theorem f3_3_valid : ValidPeriodic 3 3 f3_3 :=
  validPeriodic_of_bounded 3 3 (by omega) f3_3 f3_3_wf (checkAllProfiles_sound 3 3 (by omega) f3_3 (by decide))
def promotedF3Pow3 : Nat → List PGate := iteratedLift 3 3 f3_3
theorem promotedF3Pow3_length (m : Nat) : (promotedF3Pow3 m).length = 4 * m := iteratedLift_length 3 3 f3_3 m
theorem promotedF3Pow3_wf (m : Nat) : ∀ gt ∈ promotedF3Pow3 m, gt.WellFormed 3 := iteratedLift_wf 3 3 (by omega) f3_3 f3_3_wf m
theorem promotedF3Pow3_valid (m : Nat) : ValidPeriodic 3 (3 ^ m) (promotedF3Pow3 m) :=
  iteratedLift_valid 3 3 (by omega) (by omega) f3_3 f3_3_wf f3_3_valid m
theorem promotedF3Pow3_sigma (m : Nat) : 2 * sigma 3 (promotedF3Pow3 m) = 5 * (3 ^ m - 1) := by
  simpa [promotedF3Pow3, f3_3_sigma] using iteratedLift_sigma 3 3 (by omega) (by omega) f3_3 f3_3_wf m

def f8_8_59 : List PGate :=
  [ { u := 6, s := 28 }, { u := 7, s := 28 }, { u := 4, s := 28 }, { u := 5, s := 28 }, { u := 6, s := 14 }, { u := 7, s := 14 }
  , { u := 6, s := 26 }, { u := 7, s := 26 }, { u := 2, s := 14 }, { u := 3, s := 14 }, { u := 6, s := 12 }, { u := 7, s := 12 }
  , { u := 4, s := 12 }, { u := 5, s := 12 }, { u := 6, s := 10 }, { u := 7, s := 10 }, { u := 1, s := 7  }, { u := 5, s := 7  }
  , { u := 5, s := 4  }, { u := 4, s := 4  }, { u := 7, s := 7  }, { u := 3, s := 7  }, { u := 6, s := 4  }, { u := 7, s := 4  }
  , { u := 5, s := 1  }, { u := 3, s := 5  }, { u := 7, s := 5  }, { u := 3, s := 2  }, { u := 1, s := 1  }, { u := 7, s := 3  }
  , { u := 5, s := 3  }, { u := 2, s := 2  }, { u := 3, s := 1  }, { u := 7, s := 2  }, { u := 6, s := 2  }, { u := 7, s := 1  } ]
theorem f8_8_59_length : f8_8_59.length = 36 := rfl
theorem f8_8_59_sigma  : sigma 8 f8_8_59 = 59 := by decide
theorem f8_8_59_wf : ∀ gt ∈ f8_8_59, gt.WellFormed 8 := wf_of_checkWf (by decide)
def promotedF8Pow8 : Nat → List PGate := iteratedLift 8 8 f8_8_59
theorem promotedF8Pow8_length (m : Nat) : (promotedF8Pow8 m).length = 36 * m := iteratedLift_length 8 8 f8_8_59 m
theorem promotedF8Pow8_wf (m : Nat) : ∀ gt ∈ promotedF8Pow8 m, gt.WellFormed 8 := iteratedLift_wf 8 8 (by omega) f8_8_59 f8_8_59_wf m
theorem promotedF8Pow8_valid (hf88 : ValidPeriodic 8 8 f8_8_59) (m : Nat) :
    ValidPeriodic 8 (8 ^ m) (promotedF8Pow8 m) := iteratedLift_valid 8 8 (by omega) (by omega) f8_8_59 f8_8_59_wf hf88 m
theorem promotedF8Pow8_sigma (m : Nat) : 7 * sigma 8 (promotedF8Pow8 m) = 59 * (8 ^ m - 1) := by
  simpa [promotedF8Pow8, f8_8_59_sigma] using iteratedLift_sigma 8 8 (by omega) (by omega) f8_8_59 f8_8_59_wf m
def promotedF8_32  : List PGate := liftRowStride 8 4 f8_8_59 ++ promotedF8_4
def promotedF8_64  : List PGate := promotedF8Pow8 2
def promotedF16_8  : List PGate := colDoubleLift 8 3 f8_8_59
def promotedF16_32 : List PGate := liftRowStride 16 4 promotedF16_8 ++ promotedF16_4
def promotedF16_64 : List PGate := liftRowStride 16 8 promotedF16_8 ++ promotedF16_8
private theorem promotedF16_8_wf : ∀ gt ∈ promotedF16_8, gt.WellFormed 16 := wf_of_checkWf (by decide)
theorem cor_f8_32_sigma : sigma 8 promotedF8_32 = 261 := by
  unfold promotedF8_32; rw [rowStrideCompose_sigma 8 4 (by omega) (by omega) _ _ f8_8_59_wf, f8_8_59_sigma, cor_f8_4_sigma]
theorem cor_f8_64_sigma : sigma 8 promotedF8_64 = 531 := by have := promotedF8Pow8_sigma 2; unfold promotedF8_64; omega
theorem cor_f16_8_sigma : sigma 16 promotedF16_8 = 125 := by unfold promotedF16_8; rw [colDoubleLift_sigma 8 3 (by decide) f8_8_59, f8_8_59_sigma]
theorem cor_f16_32_sigma : sigma 16 promotedF16_32 = 553 := by
  unfold promotedF16_32; rw [rowStrideCompose_sigma 16 4 (by omega) (by omega) _ _ promotedF16_8_wf, cor_f16_8_sigma, cor_f16_4_sigma]
theorem cor_f16_64_sigma : sigma 16 promotedF16_64 = 1125 := by
  unfold promotedF16_64; rw [rowStrideCompose_sigma 16 8 (by omega) (by omega) _ _ promotedF16_8_wf, cor_f16_8_sigma]

def f16_4_55 : List PGate :=
  [ { u := 8, s := 24 }, { u := 9, s := 24 }, { u := 10, s := 24 }, { u := 11, s := 24 }, { u := 12, s := 24 }, { u := 13, s := 24 }
  , { u := 14, s := 24 }, { u := 15, s := 24 }, { u := 4, s := 12 }, { u := 5, s := 12 }, { u := 6, s := 12 }, { u := 7, s := 12 }
  , { u := 12, s := 12 }, { u := 13, s := 12 }, { u := 14, s := 12 }, { u := 15, s := 12 }, { u := 12, s := 20 }, { u := 13, s := 20 }
  , { u := 14, s := 20 }, { u := 15, s := 20 }, { u := 8, s := 8 }, { u := 9, s := 8 }, { u := 10, s := 8 }, { u := 11, s := 8 }
  , { u := 12, s := 8 }, { u := 13, s := 8 }, { u := 14, s := 8 }, { u := 15, s := 8 }, { u := 12, s := 4 }, { u := 13, s := 4 }
  , { u := 14, s := 4 }, { u := 15, s := 4 }, { u := 14, s := 6 }, { u := 7, s := 6 }, { u := 10, s := 6 }, { u := 15, s := 6 }
  , { u := 11, s := 6 }, { u := 6, s := 6 }, { u := 2, s := 6 }, { u := 1, s := 3 }, { u := 15, s := 3 }, { u := 3, s := 6 }
  , { u := 7, s := 2 }, { u := 2, s := 2 }, { u := 11, s := 3 }, { u := 15, s := 3 }, { u := 15, s := 2 }, { u := 6, s := 2 }
  , { u := 13, s := 3 }, { u := 10, s := 2 }, { u := 3, s := 2 }, { u := 11, s := 2 }, { u := 7, s := 3 }, { u := 9, s := 3 }
  , { u := 3, s := 3 }, { u := 9, s := 1 }, { u := 5, s := 3 }, { u := 5, s := 1 }, { u := 11, s := 1 }, { u := 3, s := 1 }
  , { u := 7, s := 1 }, { u := 13, s := 3 }, { u := 14, s := 2 }, { u := 15, s := 1 } ]
theorem f16_4_55_length : f16_4_55.length = 64 := rfl
theorem f16_4_55_sigma  : sigma 16 f16_4_55 = 55 := by decide
theorem f16_4_55_wf : ∀ gt ∈ f16_4_55, gt.WellFormed 16 := wf_of_checkWf (by decide)
def promotedF16Pow4 : Nat → List PGate := iteratedLift 16 4 f16_4_55
theorem promotedF16Pow4_length (m : Nat) : (promotedF16Pow4 m).length = 64 * m := iteratedLift_length 16 4 f16_4_55 m
theorem promotedF16Pow4_wf (m : Nat) : ∀ gt ∈ promotedF16Pow4 m, gt.WellFormed 16 := iteratedLift_wf 16 4 (by omega) f16_4_55 f16_4_55_wf m
theorem promotedF16Pow4_valid (hf164 : ValidPeriodic 16 4 f16_4_55) (m : Nat) :
    ValidPeriodic 16 (4 ^ m) (promotedF16Pow4 m) := iteratedLift_valid 16 4 (by omega) (by omega) f16_4_55 f16_4_55_wf hf164 m
theorem promotedF16Pow4_sigma (m : Nat) : 3 * sigma 16 (promotedF16Pow4 m) = 55 * (4 ^ m - 1) := by
  simpa [promotedF16Pow4, f16_4_55_sigma] using iteratedLift_sigma 16 4 (by omega) (by omega) f16_4_55 f16_4_55_wf m
def promotedF16_2    : List PGate := colDoubleLift 8 1 (colDoubleLift 4 1 f4_2)
def promotedF16_16_2 : List PGate := promotedF16Pow4 2
def promotedF16_32_2 : List PGate := liftRowStride 16 2 (promotedF16Pow4 2) ++ promotedF16_2
def promotedF16_64_2 : List PGate := promotedF16Pow4 3
def promotedF16_256  : List PGate := promotedF16Pow4 4
def promotedF32_4    : List PGate := colDoubleLift 16 2 f16_4_55
def promotedF32_16   : List PGate := colDoubleLift 16 4 (promotedF16Pow4 2)
theorem cor_f16_2_sigma  : sigma 16 promotedF16_2 = 15 := by decide
theorem cor_f16_16_275   : sigma 16 (promotedF16Pow4 2) = 275 := by have := promotedF16Pow4_sigma 2; omega
theorem cor_f16_32_565   : sigma 16 promotedF16_32_2 = 565 := by
  unfold promotedF16_32_2; rw [rowStrideCompose_sigma 16 2 (by omega) (by omega) _ _ (promotedF16Pow4_wf 2), cor_f16_16_275, cor_f16_2_sigma]
theorem cor_f16_64_1155  : sigma 16 promotedF16_64_2 = 1155 := by have := promotedF16Pow4_sigma 3; unfold promotedF16_64_2; omega
theorem cor_f16_256_4675 : sigma 16 promotedF16_256 = 4675 := by have := promotedF16Pow4_sigma 4; unfold promotedF16_256; omega
theorem cor_f32_4_113    : sigma 32 promotedF32_4 = 113 := by unfold promotedF32_4; rw [colDoubleLift_sigma 16 2 (by decide) f16_4_55, f16_4_55_sigma]
theorem cor_f32_16_565   : sigma 32 promotedF32_16 = 565 := by unfold promotedF32_16; rw [colDoubleLift_sigma 16 4 (by decide) (promotedF16Pow4 2), cor_f16_16_275]

/-! ### Part 10: 2D Young-Diagram Quarter-Split, Coupled Corner, Dual Symmetry & Residue Split -/

def IsYoungDiagram (R C : Nat) (M : Nat → Nat → Bool) : Prop :=
  ∀ r1 r2 c1 c2, r1 ≤ r2 → r2 < R → c1 ≤ c2 → c2 < C → M r1 c1 = true → M r2 c2 = true
def countZeros1D (n : Nat) (f : Nat → Bool) : Nat := sumRange (fun i => if f i = false then 1 else 0) n
def countZeros2D (R C : Nat) (M : Nat → Nat → Bool) : Nat := sumRange (fun r => countZeros1D C (M r)) R

theorem countZeros1D_le (n : Nat) (f : Nat → Bool) : countZeros1D n f ≤ n := by
  simpa [countZeros1D, sumRange_const] using sumRange_mono (fun i => if f i = false then 1 else 0) (fun _ => 1) n fun i _ => by cases f i <;> decide
theorem countZeros2D_le (R C : Nat) (M : Nat → Nat → Bool) : countZeros2D R C M ≤ R * C := by
  rw [countZeros2D, ← sumRange_const C R]; exact sumRange_mono _ _ R fun r _ => countZeros1D_le C (M r)
theorem countZeros1D_mono (n : Nat) (f g : Nat → Bool) (h : ∀ i, i < n → f i = true → g i = true) :
    countZeros1D n g ≤ countZeros1D n f :=
  sumRange_mono _ _ n fun i hi => by have := h i hi; cases hf : f i <;> cases hg : g i <;> simp_all
theorem countZeros2D_mono (R C : Nat) (M N : Nat → Nat → Bool)
    (h : ∀ r c, r < R → c < C → M r c = true → N r c = true) : countZeros2D R C N ≤ countZeros2D R C M :=
  sumRange_mono _ _ R fun r hr => countZeros1D_mono C (M r) (N r) fun c hc => h r c hr hc
theorem countZeros1D_eq_self (n : Nat) (f : Nat → Bool) (h : ∀ i, i < n → f i = false) : countZeros1D n f = n := by
  rw [countZeros1D, sumRange_congr (f2 := fun _ => 1) fun i hi => by simp [h i hi], sumRange_const, Nat.mul_one]
theorem countZeros2D_swap (R C : Nat) (M : Nat → Nat → Bool) : countZeros2D R C M = countZeros2D C R (fun c r => M r c) :=
  sumRange_swap (fun r c => if M r c = false then 1 else 0) R C

theorem countZeros1D_stride_bounds (d n t1 t2 : Nat) (f : Nat → Bool)
    (ht : t1 < t2) (ht2 : t2 < d) (hmono : ∀ i j, i ≤ j → j < d * n → f i = true → f j = true) :
    countZeros1D n (fun k => f (d * k + t2)) ≤ countZeros1D n (fun k => f (d * k + t1)) ∧
    countZeros1D n (fun k => f (d * k + t1)) ≤ countZeros1D n (fun k => f (d * k + t2)) + 1 := by
  induction n with
  | zero => simp [countZeros1D, sumRange]
  | succ m ih =>
    obtain ⟨hlo, hhi⟩ := ih fun i j hij hj => hmono i j hij (Nat.lt_of_lt_of_le hj (Nat.mul_le_mul_left d (Nat.le_succ m)))
    have hlt1 : d * m + t1 < d * (m + 1) := by rw [Nat.mul_succ]; omega
    have hlt2 : d * m + t2 < d * (m + 1) := by rw [Nat.mul_succ]; omega
    simp only [countZeros1D, sumRange] at hlo hhi ⊢
    by_cases h1 : f (d * m + t1) = false <;> by_cases h2 : f (d * m + t2) = false
    · simp only [h1, h2, ↓reduceIte]; omega
    · have hall : countZeros1D m (fun k => f (d * k + t2)) = m := countZeros1D_eq_self m _ fun k hk => by
        by_cases hfk : f (d * k + t2) = false
        · exact hfk
        · have hle : d * k + t2 ≤ d * m + t1 := by have := Nat.mul_le_mul_left d hk; rw [Nat.mul_succ] at this; omega
          have := hmono _ _ hle hlt1 (by cases hf : f (d * k + t2) <;> simp_all); rw [h1] at this; cases this
      have hle1 := countZeros1D_le m (fun k => f (d * k + t1))
      simp only [countZeros1D] at hall hle1; simp [h1, h2]; omega
    · have := hmono (d * m + t1) (d * m + t2) (by omega) hlt2 (by cases hf : f (d * m + t1) <;> simp_all); rw [h2] at this; cases this
    · simp [h1, h2]; omega

theorem countZeros1D_parity_bounds (c : Nat) (f : Nat → Bool)
    (hmono : ∀ i j, i ≤ j → j < 2 * c → f i = true → f j = true) :
    countZeros1D c (fun k => f (2 * k + 1)) ≤ countZeros1D c (fun k => f (2 * k)) ∧
    countZeros1D c (fun k => f (2 * k)) ≤ countZeros1D c (fun k => f (2 * k + 1)) + 1 := by
  simpa only [Nat.add_zero] using countZeros1D_stride_bounds 2 c 0 1 f (by omega) (by omega) hmono
private theorem young_rowParity_bounds (r c off : Nat) (M : Nat → Nat → Bool)
    (hoff : off < 2) (hY : IsYoungDiagram (2 * r) (2 * c) M) :
    countZeros2D r c (fun i j => M (2 * i + off) (2 * j + 1)) ≤ countZeros2D r c (fun i j => M (2 * i + off) (2 * j)) ∧
    countZeros2D r c (fun i j => M (2 * i + off) (2 * j)) ≤ countZeros2D r c (fun i j => M (2 * i + off) (2 * j + 1)) + r := by
  have hrow := fun i (hi : i < r) => countZeros1D_parity_bounds c (M (2 * i + off))
    fun a b hab hb => hY _ _ a b (Nat.le_refl _) (by omega) hab hb
  unfold countZeros2D
  exact ⟨sumRange_mono _ _ r fun i hi => (hrow i hi).1, by simpa [Nat.mul_one] using sumRange_le_add_const _ _ r 1 fun i hi => (hrow i hi).2⟩
private theorem young_colParity_bounds (r c off : Nat) (M : Nat → Nat → Bool)
    (hoff : off < 2) (hY : IsYoungDiagram (2 * r) (2 * c) M) :
    countZeros2D r c (fun i j => M (2 * i + 1) (2 * j + off)) ≤ countZeros2D r c (fun i j => M (2 * i) (2 * j + off)) ∧
    countZeros2D r c (fun i j => M (2 * i) (2 * j + off)) ≤ countZeros2D r c (fun i j => M (2 * i + 1) (2 * j + off)) + c := by
  rw [countZeros2D_swap r c (fun i j => M (2 * i + 1) (2 * j + off)), countZeros2D_swap r c (fun i j => M (2 * i) (2 * j + off))]
  exact young_rowParity_bounds c r off (fun i j => M j i) hoff fun r1 r2 c1 c2 hr hr2 hc hc2 => hY c1 c2 r1 r2 hc hc2 hr hr2
theorem youngQuarterSplit_skew (r c : Nat) (M : Nat → Nat → Bool) (hY : IsYoungDiagram (2 * r) (2 * c) M) :
    let M00 := fun i j => M (2 * i) (2 * j);     let M01 := fun i j => M (2 * i) (2 * j + 1)
    let M10 := fun i j => M (2 * i + 1) (2 * j); let M11 := fun i j => M (2 * i + 1) (2 * j + 1)
    let z00 := countZeros2D r c M00; let z01 := countZeros2D r c M01
    let z10 := countZeros2D r c M10; let z11 := countZeros2D r c M11
    IsYoungDiagram r c M00 ∧ IsYoungDiagram r c M01 ∧ IsYoungDiagram r c M10 ∧ IsYoungDiagram r c M11 ∧
    (z01 ≤ z00 ∧ z00 ≤ z01 + r) ∧ (z11 ≤ z10 ∧ z10 ≤ z11 + r) ∧
    (z10 ≤ z00 ∧ z00 ≤ z10 + c) ∧ (z11 ≤ z01 ∧ z01 ≤ z11 + c) ∧
    (z10 + z11 ≤ z00 + z01 ∧ z00 + z01 ≤ z10 + z11 + 2 * c) := by
  have hsub : ∀ ro co, ro < 2 → co < 2 → IsYoungDiagram r c (fun i j => M (2 * i + ro) (2 * j + co)) :=
    fun ro co _ _ r1 r2 c1 c2 hr hr2 hc hc2 => hY _ _ _ _ (by omega) (by omega) (by omega) (by omega)
  have h01 := young_rowParity_bounds r c 0 M (by omega) hY; have h11 := young_rowParity_bounds r c 1 M (by omega) hY
  have h10 := young_colParity_bounds r c 0 M (by omega) hY; have h11c := young_colParity_bounds r c 1 M (by omega) hY
  simp only [Nat.add_zero] at h01 h10
  exact ⟨by simpa using hsub 0 0 (by omega) (by omega), by simpa using hsub 0 1 (by omega) (by omega),
         by simpa using hsub 1 0 (by omega) (by omega), by simpa using hsub 1 1 (by omega) (by omega), h01, h11, h10, h11c, by omega⟩
theorem youngQuarterSplit_coupledCorner (r c : Nat) (M : Nat → Nat → Bool)
    (hY : IsYoungDiagram (2 * r) (2 * c) M)
    (hz01 : countZeros2D r c (fun i j => M (2 * i) (2 * j + 1)) = 0) :
    countZeros2D r c (fun i j => M (2 * i + 1) (2 * j + 1)) = 0 ∧
    countZeros2D r c (fun i j => M (2 * i) (2 * j)) ≤ r ∧
    countZeros2D r c (fun i j => M (2 * i + 1) (2 * j)) ≤ r := by
  obtain ⟨_, _, _, _, ⟨_, h01_hi⟩, ⟨_, h11_hi⟩, _, ⟨h11c_lo, _⟩, _⟩ := youngQuarterSplit_skew r c M hY; omega
theorem youngDiagram_dual (R C : Nat) (M : Nat → Nat → Bool) (hY : IsYoungDiagram R C M) :
    IsYoungDiagram R C (fun r c => !(M (R - 1 - r) (C - 1 - c))) := by
  intro r1 r2 c1 c2 hr hr2 hc hc2 h1; dsimp only at h1 ⊢
  cases hm2 : M (R - 1 - r2) (C - 1 - c2)
  · rfl
  · have hm1 := hY (R - 1 - r2) (R - 1 - r1) (C - 1 - c2) (C - 1 - c1) (by omega) (by omega) (by omega) (by omega) hm2
    rw [hm1] at h1; cases h1

def padColOnes (m : Nat) (col : Nat → Bool) (i : Nat) : Bool := if i < m then col i else true
theorem padColOnes_sorted (m M : Nat) (col : Nat → Bool) (hcol : ∀ i j, i ≤ j → j < m → col i = true → col j = true) :
    ∀ i j, i ≤ j → j < M → padColOnes m col i = true → padColOnes m col j = true := by
  intro i j hij _ hi; unfold padColOnes at hi ⊢
  by_cases hjm : j < m
  · simp only [show i < m by omega, hjm, ↓reduceIte] at hi ⊢; exact hcol i j hij hjm hi
  · simp [hjm]
theorem residueSplit_tailConstOne (d q r t : Nat) (col : Nat → Bool) (ht : r ≤ t) :
    padColOnes (d * q + r) col (d * q + t) = true := by unfold padColOnes; simp [show ¬ (d * q + t < d * q + r) by omega]
theorem residueSplit_colSkew (d q r t1 t2 : Nat) (col : Nat → Bool)
    (hcol : ∀ i j, i ≤ j → j < d * q + r → col i = true → col j = true) (ht : t1 < t2) (ht2 : t2 < d) :
    let f := padColOnes (d * q + r) col
    countZeros1D (q + 1) (fun k => f (d * k + t2)) ≤ countZeros1D (q + 1) (fun k => f (d * k + t1)) ∧
    countZeros1D (q + 1) (fun k => f (d * k + t1)) ≤ countZeros1D (q + 1) (fun k => f (d * k + t2)) + 1 :=
  countZeros1D_stride_bounds d (q + 1) t1 t2 (padColOnes (d * q + r) col) ht ht2
    (padColOnes_sorted (d * q + r) (d * (q + 1)) col hcol)

/-! ### Part 11: Diagonal-Clamp Periodic Young4 Theorem & Skew-Pruned `F(3, 16)` Corollary -/

/-- A 4-quarter Young-diagram zero profile `(z00, z10, z01, z11)` of skew `d` on `R` rows
    (matching the 4-quarter bounds proved in `youngQuarterSplit_skew` when `r = c = d`). -/
def IsYoung4Profile (d R : Nat) (z : Nat → Nat) : Prop :=
  z 0 ≤ R ∧
  z 1 ≤ z 0 ∧ z 0 ≤ z 1 + d ∧
  z 2 ≤ z 0 ∧ z 0 ≤ z 2 + d ∧
  z 3 ≤ z 1 ∧ z 1 ≤ z 3 + d ∧
  z 3 ≤ z 2 ∧ z 2 ≤ z 3 + d

/-- Diagonal-Clamp periodic Young4 network: `(3, 4d - 3) :: (1, 1) :: f4`. -/
def diagClampNet (d : Nat) (f4 : List PGate) : List PGate :=
  { u := 3, s := 4 * d - 3 } :: { u := 1, s := 1 } :: f4

private theorem applyCEs_disjoint_range (n : Nat) (a b : Nat → Nat)
    (hdisj : ∀ i j, i < n → j < n → a i ≠ b j ∧ (i ≠ j → a i ≠ a j ∧ b i ≠ b j))
    (v : Nat → Bool) :
    ∀ w, applyCEs ((List.range n).map fun k => (a k, b k)) v w =
      match (List.range n).find? (fun k => decide (w = a k ∨ w = b k)) with
      | none => v w
      | some k => if w = a k then (v (a k) && v (b k)) else (v (a k) || v (b k)) := by
  induction n generalizing v with
  | zero => intro w; simp [applyCEs]
  | succ m ih =>
    intro w
    rw [List.range_succ, List.map_append, applyCEs_append, List.map_cons, List.map_nil, applyCEs, applyCEs]
    have hdisj_m : ∀ i j, i < m → j < m → a i ≠ b j ∧ (i ≠ j → a i ≠ a j ∧ b i ≠ b j) :=
      fun i j hi hj => hdisj i j (by omega) (by omega)
    have hprev := ih hdisj_m v
    have hm_ne : ∀ i, i < m → a m ≠ a i ∧ a m ≠ b i ∧ b m ≠ a i ∧ b m ≠ b i := fun i hi =>
      ⟨(hdisj m i (by omega) (by omega)).2 (by omega) |>.1,
       (hdisj m i (by omega) (by omega)).1,
       ((hdisj i m (by omega) (by omega)).1).symm,
       (hdisj m i (by omega) (by omega)).2 (by omega) |>.2⟩
    have hfind_none : ∀ u, (∀ i, i < m → u ≠ a i ∧ u ≠ b i) →
        (List.range m).find? (fun k => decide (u = a k ∨ u = b k)) = none := fun u hu =>
      List.find?_eq_none.mpr fun k hk => by
        have hk' := List.mem_range.mp hk; have := hu k hk'; simp [this.1, this.2]
    have ham_val : applyCEs ((List.range m).map fun k => (a k, b k)) v (a m) = v (a m) := by
      rw [hprev (a m), hfind_none (a m) fun i hi => ⟨(hm_ne i hi).1, (hm_ne i hi).2.1⟩]
    have hbm_val : applyCEs ((List.range m).map fun k => (a k, b k)) v (b m) = v (b m) := by
      rw [hprev (b m), hfind_none (b m) fun i hi => ⟨(hm_ne i hi).2.2.1, (hm_ne i hi).2.2.2⟩]
    have hfind_app : (List.range m ++ [m]).find? (fun k => decide (w = a k ∨ w = b k)) =
        ((List.range m).find? (fun k => decide (w = a k ∨ w = b k))).or
          ([m].find? (fun k => decide (w = a k ∨ w = b k))) := List.find?_append
    rw [hfind_app]
    cases hf : (List.range m).find? (fun k => decide (w = a k ∨ w = b k)) with
    | some k =>
      have hk_mem := List.mem_range.mp (List.mem_of_find?_eq_some hf)
      have hk_pred : w = a k ∨ w = b k := by
        have := List.find?_some hf; simpa [decide_eq_true_eq] using this
      have hne_m : w ≠ a m ∧ w ≠ b m := by
        have := hm_ne k hk_mem; rcases hk_pred with rfl | rfl <;> exact ⟨by omega, by omega⟩
      simp only [applyCE, hne_m.1, hne_m.2, ↓reduceIte]
      rw [hprev w, hf]; rfl
    | none =>
      simp only [Option.none_or, List.find?_cons]
      by_cases hwa : w = a m
      · subst hwa; simp only [true_or, decide_true, applyCE, ↓reduceIte, ham_val, hbm_val]
      · by_cases hwb : w = b m
        · subst hwb
          have hne : b m ≠ a m := (hdisj m m (by omega) (by omega)).1.symm
          simp only [or_true, decide_true, applyCE, hne, ↓reduceIte, ham_val, hbm_val]
        · simp only [hwa, hwb, or_self, decide_false, List.find?_nil, applyCE, ↓reduceIte]
          rw [hprev w, hf]

private theorem applyPGate_diagClamp_profile (d R : Nat) (hd : 0 < d) (z : Nat → Nat)
    (hz : IsYoung4Profile d R z) :
    let z' : Nat → Nat := fun c =>
      if c = 0 then min (z 0) (z 3 + d)
      else if c = 3 then max (z 3) (z 0 - d)
      else z c
    ∀ w, w < 4 * R → applyPGate 4 R { u := 3, s := 4 * d - 3 } (ProfileInit 4 z) w = ProfileInit 4 z' w := by
  intro z' w hw
  have hgt_del : ({ u := 3, s := 4 * d - 3 } : PGate).delta 4 = d := by
    simp only [PGate.delta]; omega
  unfold applyPGate
  rw [instantiateOne_eq_map 4 R (by omega), hgt_del]
  have hmap : ((List.range (R - d)).map fun k => (3 + k * 4, 3 + k * 4 + (4 * d - 3))) =
      ((List.range (R - d)).map fun k => (4 * k + 3, 4 * (k + d))) := by
    congr 1; funext k; ext <;> omega
  rw [hmap]
  have hstep := applyCEs_disjoint_range (R - d) (fun k => 4 * k + 3) (fun k => 4 * (k + d))
    (fun i j _ _ => ⟨by omega, fun hij => ⟨by omega, by omega⟩⟩) (ProfileInit 4 z) w
  rw [hstep]
  have hz0_le : z 0 ≤ R := hz.1
  cases hf : (List.range (R - d)).find? (fun k => decide (w = 4 * k + 3 ∨ w = 4 * (k + d))) with
  | some k =>
    have hk_lt : k < R - d := List.mem_range.mp (List.mem_of_find?_eq_some hf)
    have hk_pred : w = 4 * k + 3 ∨ w = 4 * (k + d) := by
      have := List.find?_some hf; simpa [decide_eq_true_eq] using this
    rcases hk_pred with rfl | rfl
    · simp only [↓reduceIte, ProfileInit, z']
      have hmod1 : (4 * k + 3) % 4 = 3 := by omega
      have hdiv1 : (4 * k + 3) / 4 = k := by omega
      have hmod2 : (4 * (k + d)) % 4 = 0 := by omega
      have hdiv2 : (4 * (k + d)) / 4 = k + d := by omega
      rw [hmod1, hdiv1, hmod2, hdiv2]; simp only [show (3 : Nat) ≠ 0 by omega, ↓reduceIte]
      cases h1 : decide (z 3 ≤ k) <;> cases h2 : decide (z 0 ≤ k + d) <;>
        cases h3 : decide (max (z 3) (z 0 - d) ≤ k) <;>
        simp_all only [Bool.and_true, Bool.and_false, decide_eq_true_eq, decide_eq_false_iff_not] <;> omega
    · have hne : 4 * (k + d) ≠ 4 * k + 3 := by omega
      simp only [hne, ↓reduceIte, ProfileInit, z']
      have hmod1 : (4 * k + 3) % 4 = 3 := by omega
      have hdiv1 : (4 * k + 3) / 4 = k := by omega
      have hmod2 : (4 * (k + d)) % 4 = 0 := by omega
      have hdiv2 : (4 * (k + d)) / 4 = k + d := by omega
      rw [hmod1, hdiv1, hmod2, hdiv2]; simp only [↓reduceIte]
      cases h1 : decide (z 3 ≤ k) <;> cases h2 : decide (z 0 ≤ k + d) <;>
        cases h3 : decide (min (z 0) (z 3 + d) ≤ k + d) <;>
        simp_all only [Bool.or_true, Bool.or_false, decide_eq_true_eq, decide_eq_false_iff_not] <;> omega
  | none =>
    have hnone := List.find?_eq_none.mp hf
    unfold ProfileInit; dsimp only [z']
    by_cases hm0 : w % 4 = 0
    · simp only [hm0, ↓reduceIte]
      have hwd : w / 4 < d :=
        Nat.lt_of_not_le fun hge => by
          have hbad := hnone (w / 4 - d) (List.mem_range.mpr (by omega))
          exact hbad (decide_eq_true (Or.inr (by omega)))
      exact decide_eq_decide.mpr (by omega)
    · by_cases hm3 : w % 4 = 3
      · simp only [hm3, show (3 : Nat) ≠ 0 by omega, ↓reduceIte]
        have hwd : R ≤ w / 4 + d :=
          Nat.le_of_not_lt fun hlt => by
            have hbad := hnone (w / 4) (List.mem_range.mpr (by omega))
            exact hbad (decide_eq_true (Or.inl (by omega)))
        exact decide_eq_decide.mpr (by omega)
      · simp [hm0, hm3]

private theorem applyPGate_swap12_profile (R : Nat) (z : Nat → Nat) :
    let z'' : Nat → Nat := fun c =>
      if c = 1 then max (z 1) (z 2)
      else if c = 2 then min (z 1) (z 2)
      else z c
    ∀ w, w < 4 * R → applyPGate 4 R { u := 1, s := 1 } (ProfileInit 4 z) w = ProfileInit 4 z'' w := by
  intro z'' w hw
  have hgt_del : ({ u := 1, s := 1 } : PGate).delta 4 = 0 := by decide
  unfold applyPGate
  rw [instantiateOne_eq_map 4 R (by omega), hgt_del, Nat.sub_zero]
  have hmap : ((List.range R).map fun k => (1 + k * 4, 1 + k * 4 + 1)) =
      ((List.range R).map fun k => (4 * k + 1, 4 * k + 2)) := by
    congr 1; funext k; ext <;> omega
  rw [hmap]
  have hstep := applyCEs_disjoint_range R (fun k => 4 * k + 1) (fun k => 4 * k + 2)
    (fun i j _ _ => ⟨by omega, fun hij => ⟨by omega, by omega⟩⟩) (ProfileInit 4 z) w
  rw [hstep]
  cases hf : (List.range R).find? (fun k => decide (w = 4 * k + 1 ∨ w = 4 * k + 2)) with
  | some k =>
    have hk_pred : w = 4 * k + 1 ∨ w = 4 * k + 2 := by
      have := List.find?_some hf; simpa [decide_eq_true_eq] using this
    rcases hk_pred with rfl | rfl
    · simp only [↓reduceIte, ProfileInit, z'']
      have h1 : (4 * k + 1) % 4 = 1 := by omega
      have h2 : (4 * k + 1) / 4 = k := by omega
      have h3 : (4 * k + 2) % 4 = 2 := by omega
      have h4 : (4 * k + 2) / 4 = k := by omega
      rw [h1, h2, h3, h4]; simp only [↓reduceIte]
      cases h1b : decide (z 1 ≤ k) <;> cases h2b : decide (z 2 ≤ k) <;>
        cases h3b : decide (max (z 1) (z 2) ≤ k) <;>
        simp_all only [Bool.and_true, Bool.and_false, decide_eq_true_eq, decide_eq_false_iff_not] <;> omega
    · have hne : 4 * k + 2 ≠ 4 * k + 1 := by omega
      simp only [hne, ↓reduceIte, ProfileInit, z'']
      have h1 : (4 * k + 1) % 4 = 1 := by omega
      have h2 : (4 * k + 1) / 4 = k := by omega
      have h3 : (4 * k + 2) % 4 = 2 := by omega
      have h4 : (4 * k + 2) / 4 = k := by omega
      rw [h1, h2, h3, h4]; simp only [show (2 : Nat) ≠ 1 by omega, ↓reduceIte]
      cases h1b : decide (z 1 ≤ k) <;> cases h2b : decide (z 2 ≤ k) <;>
        cases h3b : decide (min (z 1) (z 2) ≤ k) <;>
        simp_all only [Bool.or_true, Bool.or_false, decide_eq_true_eq, decide_eq_false_iff_not] <;> omega
  | none =>
    have hnone := List.find?_eq_none.mp hf
    unfold ProfileInit; dsimp only [z'']
    have hne1 : w % 4 ≠ 1 := fun h =>
      hnone (w / 4) (List.mem_range.mpr (by omega)) (decide_eq_true (Or.inl (by omega)))
    have hne2 : w % 4 ≠ 2 := fun h =>
      hnone (w / 4) (List.mem_range.mpr (by omega)) (decide_eq_true (Or.inr (by omega)))
    simp [hne1, hne2]

/-- **Diagonal-Clamp Periodic Young4 Sorting Theorem:**
    For ANY `d ≥ 1`, ANY `R`, ANY valid `F(4, d)` periodic cleanup `f4`, and ANY 4-quarter
    Young-diagram zero profile `z` of skew `d`, `(3, 4d - 3) :: (1, 1) :: f4` globally sorts
    all `4 * R` wires! -/
theorem diagClampNet_sorts_young4 (d R : Nat) (hd : 0 < d) (f4 : List PGate)
    (hf4 : ValidPeriodic 4 d f4) (z : Nat → Nat) (hz : IsYoung4Profile d R z) :
    IsSortedWithZeros (4 * R) (sumRange z 4) (applyPNet 4 R (diagClampNet d f4) (ProfileInit 4 z)) := by
  let z' : Nat → Nat := fun c =>
    if c = 0 then min (z 0) (z 3 + d)
    else if c = 3 then max (z 3) (z 0 - d)
    else z c
  let z'' : Nat → Nat := fun c =>
    if c = 1 then max (z' 1) (z' 2)
    else if c = 2 then min (z' 1) (z' 2)
    else z' c
  have h1 : ∀ w, w < 4 * R →
      applyPGate 4 R { u := 3, s := 4 * d - 3 } (ProfileInit 4 z) w = ProfileInit 4 z' w :=
    applyPGate_diagClamp_profile d R hd z hz
  have h2 : ∀ w, w < 4 * R →
      applyPGate 4 R { u := 1, s := 1 } (applyPGate 4 R { u := 3, s := 4 * d - 3 } (ProfileInit 4 z)) w =
      ProfileInit 4 z'' w := fun w hw => by
    have hcongr := applyCEs_congr (4 * R) (instantiateOne 4 R { u := 1, s := 1 }) _ _
      (fun p hp => by
        have := instantiate_bounds 4 R [{ u := 1, s := 1 }] p (by simpa [instantiate] using hp)
        exact ⟨by omega, this.2⟩) h1 w hw
    exact hcongr.trans (applyPGate_swap12_profile R z' w hw)
  have hmono : IsMonotoneProfile 4 d R z'' := by
    obtain ⟨hz0R, h10, h01, h20, h02, h31, h13, h32, h23⟩ := hz
    refine ⟨fun c1 c2 hc12 hc2 => ?_, fun _ => by simp [z'', z']; omega, fun _ => by simp [z'', z']; omega⟩
    have : c1 = 0 ∨ c1 = 1 ∨ c1 = 2 ∨ c1 = 3 := by omega
    have : c2 = 0 ∨ c2 = 1 ∨ c2 = 2 ∨ c2 = 3 := by omega
    rcases ‹c1 = 0 ∨ _› with rfl | rfl | rfl | rfl <;> rcases ‹c2 = 0 ∨ _› with rfl | rfl | rfl | rfl <;>
      simp [z'', z'] <;> omega
  have hsum : sumRange z'' 4 = sumRange z 4 := by
    simp [sumRange, z'', z']; obtain ⟨_, h10, _, _, _, h31, _, _, _⟩ := hz; omega
  have hsort := hf4 R z'' hmono
  rw [hsum] at hsort
  refine ⟨hsort.1, fun w hw => ?_⟩
  unfold diagClampNet
  rw [applyPNet_cons, applyPNet_cons]
  have hcongr2 := applyCEs_congr (4 * R) (instantiate 4 R f4) _ _
    (fun p hp => by have := instantiate_bounds 4 R f4 p hp; exact ⟨by omega, this.2⟩) h2 w hw
  exact hcongr2.trans (hsort.2 w hw)

/-- Exact boundary-savings formula: `sigma 4 (diagClampNet d f4) = d + sigma 4 f4`. -/
theorem diagClampNet_sigma (d : Nat) (hd : 0 < d) (f4 : List PGate) :
    sigma 4 (diagClampNet d f4) = d + sigma 4 f4 := by
  simp only [diagClampNet, sigma, PGate.delta]; omega

/-- **Strict Dominance over Classical Two-Step Young4 (`sigma = 4d - 3`) for EVERY `d = 2^k` (`k ≥ 2`):**
    Both `d = 4^m` (`m ≥ 1`) via `promotedF4Pow4` and `d = 2 * 4^m` (`m ≥ 1`) via `promotedF4Odd`
    strictly beat `4 * d - 3` (`33 > 29` at `16×16`, `71 > 61` at `32×32`, `145 > 125` at `64×64`, ...)! -/
theorem diagClampNet_strictlyBeats_even (m : Nat) (hm : 1 ≤ m) :
    4 * (4 ^ m) - 3 < sigma 4 (diagClampNet (4 ^ m) (promotedF4Pow4 m)) := by
  have h4m : 4 ≤ 4 ^ m := by
    calc 4 = 4 ^ 1 := by decide
      _ ≤ 4 ^ m := Nat.pow_le_pow_right (by omega) hm
  rw [diagClampNet_sigma (4 ^ m) (by omega)]; have := promotedF4Pow4_sigma m; omega

theorem diagClampNet_strictlyBeats_odd (m : Nat) (hm : 1 ≤ m) :
    4 * (4 ^ m * 2) - 3 < sigma 4 (diagClampNet (4 ^ m * 2) (promotedF4Odd m)) := by
  have hd : 0 < 4 ^ m * 2 := by have : 1 ≤ 4 ^ m := Nat.one_le_pow m 4 (by omega); omega
  have h4m : 4 ≤ 4 ^ m := by
    calc 4 = 4 ^ 1 := by decide
      _ ≤ 4 ^ m := Nat.pow_le_pow_right (by omega) hm
  rw [diagClampNet_sigma (4 ^ m * 2) hd]; have := promotedF4Odd_sigma m; omega

/-- **Skew-Pruned `F(3, 16)` & `F(3, 8)` Corollaries:**
    Dropping the redundant leading gate `(2, 52)` (`delta = 18`) from `promotedF3Pow3 3` yields
    a valid 11-gate `F(3, 16)` template with `sigma = 47` (`129` gates on `R = 16`, giving
    `M_16(3) = 309` and `M_3(16) = 177`); and `promotedF3Pow3 2` gives `F(3, 8)` (`C = 8, sigma = 20`,
    `M_8(3) = 101`). -/
def f3_16 : List PGate := (promotedF3Pow3 3).tail
theorem f3_16_length : f3_16.length = 11 := by decide
theorem f3_16_sigma : sigma 3 f3_16 = 47 := by decide
theorem f3_8_valid : ValidPeriodic 3 8 (promotedF3Pow3 2) := by
  intro R z hz
  exact promotedF3Pow3_valid 2 R z ⟨hz.1, hz.2.1, fun h => by have := hz.2.2 h; omega⟩

theorem f3_16_valid : ValidPeriodic 3 16 f3_16 := by
  intro R z hz
  have hcons : promotedF3Pow3 3 = { u := 2, s := 52 } :: f3_16 := by decide
  have h27 := promotedF3Pow3_valid 3 R z ⟨hz.1, hz.2.1, fun h => by have := hz.2.2 h; omega⟩
  rw [hcons, applyPNet_cons] at h27
  have hid : applyPGate 3 R { u := 2, s := 52 } (ProfileInit 3 z) = ProfileInit 3 z := by
    have hstep : ∀ cs : List (Nat × Nat),
        (∀ p ∈ cs, ProfileInit 3 z p.1 = true → ProfileInit 3 z p.2 = true) →
        applyCEs cs (ProfileInit 3 z) = ProfileInit 3 z := by
      intro cs hcs
      induction cs with
      | nil => rfl
      | cons p rest ih =>
        have hp := hcs p (List.mem_cons_self ..)
        have heq : applyCE p.1 p.2 (ProfileInit 3 z) = ProfileInit 3 z := by
          funext w; unfold applyCE
          cases h1 : ProfileInit 3 z p.1
          · simp only [Bool.false_and, Bool.false_or]; by_cases hwa : w = p.1 <;> by_cases hwb : w = p.2 <;> simp_all
          · have h2 := hp h1; simp only [h2, Bool.and_true, Bool.true_or]
            by_cases hwa : w = p.1 <;> by_cases hwb : w = p.2 <;> simp_all
        rw [applyCEs, heq]; exact ih fun q hq => hcs q (List.mem_cons_of_mem _ hq)
    refine hstep _ fun p hp h1 => ?_
    rw [instantiateOne_eq_map 3 R (by omega)] at hp
    rcases List.mem_map.mp hp with ⟨k, _, rfl⟩
    simp only [ProfileInit, decide_eq_true_eq] at h1 ⊢
    have hmod1 : (2 + k * 3) % 3 = 2 := by omega
    have hdiv1 : (2 + k * 3) / 3 = k := by omega
    have hmod2 : (2 + k * 3 + 52) % 3 = 0 := by omega
    have hdiv2 : (2 + k * 3 + 52) / 3 = k + 18 := by omega
    rw [hmod1, hdiv1] at h1; rw [hmod2, hdiv2]
    have hspan : z 0 ≤ z 2 + 16 := hz.2.2 (by omega)
    omega
  rwa [hid] at h27

end PeriodicMerge


end
#print axioms PeriodicMerge.instantiate_length
#print axioms PeriodicMerge.validPeriodic_of_bounded
#print axioms PeriodicMerge.rowStrideCompose_valid
#print axioms PeriodicMerge.colDoubleLift_sigma
#print axioms PeriodicMerge.f4_4_valid
#print axioms PeriodicMerge.promotedF4Pow4_valid
#print axioms PeriodicMerge.promotedF3Pow3_valid
#print axioms PeriodicMerge.promotedF8Pow8_valid
#print axioms PeriodicMerge.promotedF16Pow4_valid
#print axioms PeriodicMerge.doubleSidedPad_sorts
#print axioms PeriodicMerge.youngQuarterSplit_skew
#print axioms PeriodicMerge.youngQuarterSplit_coupledCorner
#print axioms PeriodicMerge.youngDiagram_dual
#print axioms PeriodicMerge.residueSplit_colSkew
#print axioms PeriodicMerge.diagClampNet_sorts_young4
#print axioms PeriodicMerge.diagClampNet_strictlyBeats_even
#print axioms PeriodicMerge.diagClampNet_strictlyBeats_odd
#print axioms PeriodicMerge.f3_8_valid
#print axioms PeriodicMerge.f3_16_valid
