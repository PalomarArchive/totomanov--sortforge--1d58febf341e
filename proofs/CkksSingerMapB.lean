module

/-
  Machine-checked Lean 4 formalization of:
    1. Flip-Last-Layer `map_b` Decimated Median Theorem: zero extra CKKS Galois
       rotations, exact parity-preserving `map_b` upper-half output, and exact
       even-`4k` decimated median soundness for all `k ≥ 1`.
    2. Super-Ramanujan `PG(2, q)` Singer Difference-Set Telescoping Halvers:
       unique common-neighbor overlap (`A^T A = qI + J`, `λ₂ = √q`), exact
       relative-frame telescoping equivalence in `|D| - 1` (= `q`) Galois
       rotations, unconditional 0-stray Top-`d` and Bottom-`d` separation, and
       kernel-verified instantiations for `PG(2, 2)`, `PG(2, 3)`, `PG(2, 4)`,
       and `PG(2, 5)`.

  100% pure core Lean 4.35.0 — zero external dependencies, zero `sorry`.
-/

@[expose] public section

namespace CkksSingerMapB

/-! ## 0. Layered Comparator Networks, Counting, and Disjoint-Layer Semantics -/

structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

def CE.stride {n : Nat} (c : CE n) : Nat :=
  if c.lo.val ≤ c.hi.val then c.hi.val - c.lo.val else c.lo.val - c.hi.val

def CE.apply {n : Nat} (c : CE n) (v : Fin n → Bool) : Fin n → Bool := fun w =>
  if w = c.lo then (v c.lo && v c.hi) else if w = c.hi then (v c.lo || v c.hi) else v w

abbrev Layer (n : Nat) := List (CE n)
abbrev Net (n : Nat) := List (Layer n)

def applyLayer {n : Nat} : Layer n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | c :: cs, v => applyLayer cs (c.apply v)

def applyNet {n : Nat} : Net n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | l :: ls, v => applyNet ls (applyLayer l v)

def layerStrides {n : Nat} (l : Layer n) : List Nat := l.map CE.stride
def sortedVec (n z : Nat) : Fin n → Bool := fun w => decide (z ≤ w.val)

theorem applyNet_append {n : Nat} (p q : Net n) (v : Fin n → Bool) :
    applyNet (p ++ q) v = applyNet q (applyNet p v) := by
  induction p generalizing v with | nil => rfl | cons l ls ih => exact ih (applyLayer l v)

def countAux {n : Nat} (p : Fin n → Bool) : (k : Nat) → k ≤ n → Nat
  | 0, _ => 0
  | k + 1, hk => countAux p k (Nat.le_of_succ_le hk) + if p ⟨k, hk⟩ then 1 else 0

def countPred {n : Nat} (p : Fin n → Bool) : Nat := countAux p n (Nat.le_refl n)
def countOnes {n : Nat} (v : Fin n → Bool) : Nat := countPred v
def countZeros {n : Nat} (v : Fin n → Bool) : Nat := countPred (fun w => !v w)

private theorem countAux_add_not {n : Nat} (p : Fin n → Bool) (k : Nat) (hk : k ≤ n) :
    countAux p k hk + countAux (fun w => !p w) k hk = k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [countAux]; have := ih (by omega)
    by_cases h : p ⟨k, hk⟩ = true <;> simp only [h, Bool.not_true, Bool.not_false, Bool.false_eq_true, ↓reduceIte] <;> omega

theorem countOnes_add_countZeros {n : Nat} (v : Fin n → Bool) : countOnes v + countZeros v = n :=
  countAux_add_not v n (Nat.le_refl n)

private theorem countAux_clear {n : Nat} (a : Fin n) (p : Fin n → Bool) (k : Nat) (hk : k ≤ n) :
    countAux p k hk = countAux (fun w => if w = a then false else p w) k hk + if a.val < k ∧ p a then 1 else 0 := by
  induction k with
  | zero => simp [countAux]
  | succ k ih =>
    simp only [countAux]; have hrec := ih (by omega)
    by_cases hak : (⟨k, hk⟩ : Fin n) = a
    · have hval : a.val = k := (congrArg Fin.val hak).symm; rw [hak]
      have h1 : ¬ (a.val < k) := by omega
      have h2 : a.val < k + 1 := by omega
      by_cases hpa : p a = true
      · simp only [hpa, h1, h2, false_and, true_and, ↓reduceIte, Bool.false_eq_true] at hrec ⊢; omega
      · simp only [hpa, h1, h2, and_false, ↓reduceIte, Bool.false_eq_true] at hrec ⊢; omega
    · have hne : a.val ≠ k := fun h => hak (Fin.ext h.symm)
      have hiff : a.val < k + 1 ↔ a.val < k := by omega
      simp only [hak, ↓reduceIte, hiff]; omega

theorem countPred_clear {n : Nat} (a : Fin n) (p : Fin n → Bool) :
    countPred p = countPred (fun w => if w = a then false else p w) + if p a then 1 else 0 := by
  simpa [countPred, a.isLt] using countAux_clear a p n (Nat.le_refl n)

theorem ce_countOnes {n : Nat} (c : CE n) (v : Fin n → Bool) : countOnes (c.apply v) = countOnes v := by
  unfold countOnes
  by_cases hab : c.lo = c.hi
  · rw [show c.apply v = v from funext fun w => by unfold CE.apply; grind]
  · rw [countPred_clear c.lo (c.apply v), countPred_clear c.hi (fun w => if w = c.lo then false else c.apply v w),
        countPred_clear c.lo v, countPred_clear c.hi (fun w => if w = c.lo then false else v w)]
    have hrem : (fun w => if w = c.hi then false else if w = c.lo then false else c.apply v w) =
                (fun w => if w = c.hi then false else if w = c.lo then false else v w) := funext fun w => by unfold CE.apply; grind
    have h1 : c.apply v c.lo = (v c.lo && v c.hi) := by simp [CE.apply]
    have h2 : c.apply v c.hi = (v c.lo || v c.hi) := by simp [CE.apply, Ne.symm hab]
    have hne : c.hi ≠ c.lo := Ne.symm hab
    rw [hrem, h1, h2]; simp only [hne, ↓reduceIte]; cases v c.lo <;> cases v c.hi <;> simp

theorem applyLayer_countOnes {n : Nat} (l : Layer n) (v : Fin n → Bool) : countOnes (applyLayer l v) = countOnes v := by
  induction l generalizing v with | nil => rfl | cons c cs ih => rw [applyLayer, ih, ce_countOnes]

theorem applyNet_countOnes {n : Nat} (net : Net n) (v : Fin n → Bool) : countOnes (applyNet net v) = countOnes v := by
  induction net generalizing v with | nil => rfl | cons l ls ih => rw [applyNet, ih, applyLayer_countOnes]

theorem applyNet_countZeros {n : Nat} (net : Net n) (v : Fin n → Bool) : countZeros (applyNet net v) = countZeros v := by
  have := countOnes_add_countZeros (applyNet net v); have := countOnes_add_countZeros v
  have := applyNet_countOnes net v; omega

theorem countPred_ge_of_nodup {n : Nat} (s : List (Fin n)) (hnd : s.Nodup)
    (p : Fin n → Bool) (hp : ∀ x ∈ s, p x = true) : s.length ≤ countPred p := by
  induction s generalizing p with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd; rw [countPred_clear x p, hp x (List.mem_cons_self ..)]
    have hrec := ih hnd.2 (fun w => if w = x then false else p w) fun y hy => by
      have hne : y ≠ x := fun h => hnd.1 (h ▸ hy); simp [hne, hp y (List.mem_cons_of_mem x hy)]
    simp only [List.length_cons, ↓reduceIte]; omega

def DisjointLayer {n : Nat} (l : Layer n) : Prop :=
  (∀ c ∈ l, c.lo ≠ c.hi) ∧ l.Pairwise (fun c₁ c₂ => c₁.lo ≠ c₂.lo ∧ c₁.lo ≠ c₂.hi ∧ c₁.hi ≠ c₂.lo ∧ c₁.hi ≠ c₂.hi)

private theorem applyLayer_untouched {n : Nat} (l : Layer n) (v : Fin n → Bool) (w : Fin n)
    (h : ∀ c ∈ l, w ≠ c.lo ∧ w ≠ c.hi) : applyLayer l v w = v w := by
  induction l generalizing v with
  | nil => rfl
  | cons c cs ih =>
    have hc := h c (List.mem_cons_self ..)
    rw [applyLayer, ih (c.apply v) (fun x hx => h x (List.mem_cons_of_mem c hx))]; simp [CE.apply, hc.1, hc.2]

theorem applyLayer_disjoint {n : Nat} {l : Layer n} (hd : DisjointLayer l) {c : CE n} (hc : c ∈ l) (v : Fin n → Bool) :
    applyLayer l v c.lo = (v c.lo && v c.hi) ∧ applyLayer l v c.hi = (v c.lo || v c.hi) := by
  induction l generalizing v with
  | nil => cases hc
  | cons c₀ cs ih =>
    rcases hd with ⟨hneq, hpw⟩; rw [List.pairwise_cons] at hpw
    rcases List.mem_cons.mp hc with rfl | hcs
    · have hlo := applyLayer_untouched cs (c.apply v) c.lo fun x hx => ⟨(hpw.1 x hx).1, (hpw.1 x hx).2.1⟩
      have hhi := applyLayer_untouched cs (c.apply v) c.hi fun x hx => ⟨(hpw.1 x hx).2.2.1, (hpw.1 x hx).2.2.2⟩
      simp [applyLayer, hlo, hhi, CE.apply, Ne.symm (hneq c (List.mem_cons_self ..))]
    · have hres := ih ⟨fun x hx => hneq x (List.mem_cons_of_mem c₀ hx), hpw.2⟩ hcs (c₀.apply v)
      have hdis := hpw.1 c hcs
      have h1 : c₀.apply v c.lo = v c.lo := by simp [CE.apply, Ne.symm hdis.1, Ne.symm hdis.2.2.1]
      have h2 : c₀.apply v c.hi = v c.hi := by simp [CE.apply, Ne.symm hdis.2.1, Ne.symm hdis.2.2.2]
      simpa [applyLayer, h1, h2] using hres

def mapCE {n : Nat} (σ : Fin n → Fin n) (c : CE n) : CE n := ⟨σ c.lo, σ c.hi⟩
def mapLayer {n : Nat} (σ : Fin n → Fin n) (l : Layer n) : Layer n := l.map (mapCE σ)
def mapNet {n : Nat} (σ : Fin n → Fin n) (net : Net n) : Net n := net.map (mapLayer σ)

theorem applyLayer_map_invol {n : Nat} (σ : Fin n → Fin n) (hinvol : ∀ x, σ (σ x) = x)
    (l : Layer n) (v : Fin n → Bool) :
    applyLayer (mapLayer σ l) (fun w => v (σ w)) = fun w => applyLayer l v (σ w) := by
  induction l generalizing v with
  | nil => rfl
  | cons c cs ih =>
    simp only [mapLayer, List.map_cons, applyLayer]
    rw [show (mapCE σ c).apply (fun w => v (σ w)) = fun w => c.apply v (σ w) from funext fun w => by unfold mapCE CE.apply; grind]
    exact ih (c.apply v)

theorem applyNet_map_invol {n : Nat} (σ : Fin n → Fin n) (hinvol : ∀ x, σ (σ x) = x)
    (net : Net n) (v : Fin n → Bool) :
    applyNet (mapNet σ net) (fun w => v (σ w)) = fun w => applyNet net v (σ w) := by
  induction net generalizing v with
  | nil => rfl
  | cons l ls ih => simp only [mapNet, List.map_cons, applyNet]; rw [applyLayer_map_invol σ hinvol l v]; exact ih (applyLayer l v)

/-! ## 1. Theorem 1: Flip-Last-Layer `map_b` Decimated Median Theorem -/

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

def revWire (k : Nat) (x : Fin (2 * k)) : Fin (2 * k) := ⟨2 * k - 1 - x.val, revWire_lt x⟩
def swapPair (k : Nat) (x : Fin (2 * k)) : Fin (2 * k) := ⟨if x.val % 2 = 0 then x.val + 1 else x.val - 1, by split <;> omega⟩
def mapB (k : Nat) (x : Fin (2 * k)) : Fin (2 * k) := ⟨2 * k - 2 - 2 * (x.val / 2) + x.val % 2, mapB_lt x⟩

theorem revWire_invol (k : Nat) (x : Fin (2 * k)) : revWire k (revWire k x) = x := Fin.ext (by simp only [revWire]; omega)
theorem swapPair_invol (k : Nat) (x : Fin (2 * k)) : swapPair k (swapPair k x) = x := Fin.ext (by unfold swapPair; grind)
theorem revWire_swapPair_comm (k : Nat) (x : Fin (2 * k)) : revWire k (swapPair k x) = swapPair k (revWire k x) := Fin.ext (by unfold revWire swapPair; grind)
theorem mapB_eq_swapPair_revWire (k : Nat) (x : Fin (2 * k)) : mapB k x = swapPair k (revWire k x) := Fin.ext (by unfold mapB swapPair revWire; grind)
theorem mapB_parity (k : Nat) (x : Fin (2 * k)) : (mapB k x).val % 2 = x.val % 2 := by simp only [mapB]; omega

theorem mapLayer_revWire_strides (k : Nat) (l : Layer (2 * k)) : layerStrides (mapLayer (revWire k) l) = layerStrides l := by
  unfold layerStrides mapLayer; rw [List.map_map]
  exact List.map_congr_left fun c _ => by unfold mapCE CE.stride revWire; grind

def fullStride1Asc (k : Nat) : Layer (2 * k) :=
  (List.finRange k).map fun r => ⟨⟨2 * r.val, two_mul_lt r⟩, ⟨2 * r.val + 1, two_mul_succ_lt r⟩⟩

theorem fullStride1Asc_disjoint (k : Nat) : DisjointLayer (fullStride1Asc k) := by
  refine ⟨fun c hc => by rcases List.mem_map.mp hc with ⟨r, _, rfl⟩; intro h; have := congrArg Fin.val h; dsimp at this; omega,
    List.pairwise_map.mpr ((List.nodup_finRange k).imp fun {r₁ r₂} hne => ?_)⟩
  have hv : r₁.val ≠ r₂.val := fun h => hne (Fin.ext h)
  refine ⟨?_, ?_, ?_, ?_⟩ <;> (intro h; have := congrArg Fin.val h; dsimp at this; omega)

theorem applyLayer_fullStride1Asc (k : Nat) (v : Fin (2 * k) → Bool) (w : Fin (2 * k)) :
    applyLayer (fullStride1Asc k) v w = if w.val % 2 = 0 then (v w && v (swapPair k w)) else (v (swapPair k w) || v w) := by
  let r : Fin k := ⟨w.val / 2, by omega⟩
  have hres := applyLayer_disjoint (fullStride1Asc_disjoint k)
    (c := ⟨⟨2 * r.val, by omega⟩, ⟨2 * r.val + 1, by omega⟩⟩) (List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩) v
  by_cases hp : w.val % 2 = 0
  · have hlo : (⟨2 * r.val, by omega⟩ : Fin (2 * k)) = w := Fin.ext (by dsimp [r]; omega)
    have hhi : (⟨2 * r.val + 1, by omega⟩ : Fin (2 * k)) = swapPair k w := Fin.ext (by simp [r, swapPair, hp]; omega)
    simpa [hp, hlo, hhi] using hres.1
  · have hhi : (⟨2 * r.val + 1, by omega⟩ : Fin (2 * k)) = w := Fin.ext (by dsimp [r]; omega)
    have hlo : (⟨2 * r.val, by omega⟩ : Fin (2 * k)) = swapPair k w := Fin.ext (by simp [r, swapPair, hp]; omega)
    simpa [hp, hlo, hhi] using hres.2

/-- Flipping ONLY the final `stride = 1` layer from descending (`revWire`) to ascending
    equals permuting the descending output by `swapPair`. -/
theorem flipLast_eq_swapPair_desc (k : Nat) (y : Fin (2 * k) → Bool) :
    applyLayer (fullStride1Asc k) y = fun w => applyLayer (mapLayer (revWire k) (fullStride1Asc k)) y (swapPair k w) := by
  funext w
  have hdesc := applyLayer_map_invol (revWire k) (revWire_invol k) (fullStride1Asc k) (fun u => y (revWire k u))
  rw [show (fun u => y (revWire k (revWire k u))) = y from funext fun u => by rw [revWire_invol]] at hdesc
  rw [congrFun hdesc (swapPair k w), applyLayer_fullStride1Asc, applyLayer_fullStride1Asc]
  have hsw : swapPair k (revWire k (swapPair k w)) = revWire k w := by rw [revWire_swapPair_comm, swapPair_invol]
  have hpar : (revWire k (swapPair k w)).val % 2 = w.val % 2 := by simp only [revWire, swapPair]; split <;> omega
  by_cases hp : w.val % 2 = 0 <;> simp [hp, hpar, hsw, revWire_invol, Bool.and_comm, Bool.or_comm]

def IsSortingNet {n : Nat} (net : Net n) : Prop := ∀ v : Fin n → Bool, applyNet net v = sortedVec n (countZeros v)

private theorem countZeros_sortedVec_rev (k z : Nat) (hz : z ≤ 2 * k) :
    countZeros (fun w => sortedVec (2 * k) z (revWire k w)) = z := by
  unfold countZeros countPred
  have haux : ∀ (m : Nat) (hm : m ≤ 2 * k),
      countAux (fun w => !sortedVec (2 * k) z (revWire k w)) m hm = if m ≤ 2 * k - z then 0 else m - (2 * k - z) := by
    intro m hm; induction m with
    | zero => simp [countAux]
    | succ m ih =>
      simp only [countAux]; rw [ih (by omega)]; simp only [sortedVec, revWire]
      by_cases hc : z ≤ 2 * k - 1 - m
      · simp only [hc, decide_true, Bool.not_true, Bool.false_eq_true, ↓reduceIte]; split <;> split <;> omega
      · simp only [hc, decide_false, Bool.not_false, ↓reduceIte]; split <;> split <;> omega
  have h2k := haux (2 * k) (Nat.le_refl _)
  change countAux (fun w => !sortedVec (2 * k) z (revWire k w)) (2 * k) (Nat.le_refl _) = z
  rw [h2k]; split <;> omega

/-- Theorem 1 (Flip-Last-Layer `map_b` Theorem):
    For ANY sorting network `pref ++ [fullStride1Asc k]` on `M = 2k` wires, running
    `mapNet (revWire k) pref ++ [fullStride1Asc k]` preserves every layer's exact stride
    list (`0` extra CKKS rotations) and outputs `sortedVec (2k) (countZeros v) ∘ mapB k`. -/
theorem flipLastLayer_mapB_sound (k : Nat) (pref : Net (2 * k)) (hsort : IsSortingNet (pref ++ [fullStride1Asc k])) :
    (mapNet (revWire k) pref ++ [fullStride1Asc k]).map layerStrides = (pref ++ [fullStride1Asc k]).map layerStrides ∧
    ∀ v : Fin (2 * k) → Bool, applyNet (mapNet (revWire k) pref ++ [fullStride1Asc k]) v =
      fun w => sortedVec (2 * k) (countZeros v) (mapB k w) := by
  constructor
  · simp only [List.map_append, List.map_cons, List.map_nil, mapNet, List.map_map]
    congr 1; exact List.map_congr_left fun l _ => mapLayer_revWire_strides k l
  · intro v
    have hfull := applyNet_map_invol (revWire k) (revWire_invol k) (pref ++ [fullStride1Asc k]) (fun u => v (revWire k u))
    rw [show (fun u => v (revWire k (revWire k u))) = v from funext fun u => by rw [revWire_invol]] at hfull
    have hcz : countZeros (fun u => v (revWire k u)) = countZeros v := by
      have h1 := applyNet_countZeros (mapNet (revWire k) (pref ++ [fullStride1Asc k])) v
      have hzle : countZeros (fun u => v (revWire k u)) ≤ 2 * k := by have := countOnes_add_countZeros (fun u => v (revWire k u)); omega
      rw [hfull, hsort, countZeros_sortedVec_rev k _ hzle] at h1; exact h1
    rw [applyNet_append, applyNet, applyNet, flipLast_eq_swapPair_desc]
    have hfull' : applyLayer (mapLayer (revWire k) (fullStride1Asc k)) (applyNet (mapNet (revWire k) pref) v) =
        fun w => applyNet (pref ++ [fullStride1Asc k]) (fun u => v (revWire k u)) (revWire k w) := by
      simpa [mapNet, List.map_append, applyNet_append, applyNet] using hfull
    funext w; rw [congrFun hfull' (swapPair k w), hsort, hcz, mapB_eq_swapPair_revWire, revWire_swapPair_comm]

/-- Theorem 1 (End-to-End Decimated Median Soundness):
    Pairing ascending `a` with `map_b`-decimated `b` across stride `2k`, then reducing
    `A_odd` by `max` and `B_even` by `min`, computes the exact unordered even-`4k` median pair. -/
theorem decimated_median_exact (k : Nat) (hk : 1 ≤ k) (zA zB : Nat) (hzA : zA ≤ 2 * k) (hzB : zB ≤ 2 * k) :
    let a := sortedVec (2 * k) zA; let b := fun x => sortedVec (2 * k) zB (mapB k x)
    let wLo : Bool := (List.finRange k).any fun r => a ⟨2 * r.val + 1, two_mul_succ_lt r⟩ && b ⟨2 * r.val + 1, two_mul_succ_lt r⟩
    let wHi : Bool := (List.finRange k).all fun r => a ⟨2 * r.val, two_mul_lt r⟩ || b ⟨2 * r.val, two_mul_lt r⟩
    (zA + zB ≥ 2 * k + 1 → wLo = false ∧ wHi = false) ∧
    (zA + zB ≤ 2 * k - 1 → wLo = true ∧ wHi = true) ∧
    (zA + zB = 2 * k → (wLo = false ∧ wHi = true) ∨ (wLo = true ∧ wHi = false)) := by
  intro a b wLo wHi
  have hLo : wLo = true ↔ zA / 2 + zB / 2 < k := by
    simp only [wLo, a, b, sortedVec, mapB, List.any_eq_true, List.mem_finRange, true_and, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨fun ⟨r, h1, h2⟩ => by have := r.isLt; grind, fun hlt => ⟨⟨zA / 2, by omega⟩, by grind, by grind⟩⟩
  have hHi : wHi = false ↔ (zA + 1) / 2 + (zB + 1) / 2 > k := by
    simp only [wHi, a, b, sortedVec, mapB, List.all_eq_false, List.mem_finRange, true_and, Bool.not_eq_true, Bool.or_eq_false_iff, decide_eq_false_iff_not]
    exact ⟨fun ⟨r, h1, h2⟩ => by have := r.isLt; grind, fun hgt => ⟨⟨(zA + 1) / 2 - 1, by omega⟩, by grind, by grind⟩⟩
  have hLoF : wLo = false ↔ ¬ (zA / 2 + zB / 2 < k) := by grind
  have hHiT : wHi = true ↔ ¬ ((zA + 1) / 2 + (zB + 1) / 2 > k) := by grind
  refine ⟨fun h => ⟨hLoF.mpr (by omega), hHi.mpr (by omega)⟩, fun h => ⟨hLo.mpr (by omega), hHiT.mpr (by omega)⟩, fun h => ?_⟩
  by_cases hp : zA % 2 = 0
  · exact Or.inl ⟨hLoF.mpr (by omega), hHiT.mpr (by omega)⟩
  · exact Or.inr ⟨hLo.mpr (by omega), hHi.mpr (by omega)⟩

/-- End-to-End Flip-Last-Layer `map_b` Decimated Median Composition Theorem:
    for any `1 ≤ k`, any `2k`-wire Boolean sorting network `pref ++ [fullStride1Asc k]`,
    and any two `2k`-wire Boolean inputs `vA, vB`, running the original network on `vA`
    and the stride-identical flipped-prefix network `mapNet (revWire k) pref ++ [fullStride1Asc k]`
    on `vB`, followed by odd-index OR-of-ANDs (`wLo`) and even-index AND-of-ORs (`wHi`),
    computes the exact unordered even-`4k` Boolean median pair while preserving every layer's
    unsigned gate-stride list `layerStrides`. -/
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
  have hflip := flipLastLayer_mapB_sound k pref hsort
  have hzA : countZeros vA ≤ 2 * k := by have := countOnes_add_countZeros vA; omega
  have hzB : countZeros vB ≤ 2 * k := by have := countOnes_add_countZeros vB; omega
  refine ⟨hflip.1, ?_⟩
  simpa only [hsort vA, hflip.2 vB] using decimated_median_exact k hk (countZeros vA) (countZeros vB) hzA hzB

/-! ## 2. Theorem 2: Super-Ramanujan `PG(2, q)` Singer Difference-Set Telescoping Halvers -/

private theorem mod_lt_two {m x : Nat} (hx : x < 2 * m) : x % m = if x < m then x else x - m := by
  by_cases h : x < m
  · simp only [h, ↓reduceIte]; exact Nat.mod_eq_of_lt h
  · simp only [h, ↓reduceIte]
    calc x % m = ((x - m) + m) % m := by congr 1; omega
      _ = (x - m) % m := Nat.add_mod_right _ _
      _ = x - m := Nat.mod_eq_of_lt (by omega)

private theorem mod_add_mod {m a b : Nat} : (a + b % m) % m = (a + b) % m := by rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

private theorem mod_add_cancel {m a b t : Nat} (hm : 0 < m) (ha : a < m) (hb : b < m) (h : (a + t) % m = (b + t) % m) : a = b := by
  have ht := Nat.mod_lt t hm
  have h1 : (a + t % m) % m = (b + t % m) % m := by rw [mod_add_mod, mod_add_mod, h]
  rw [mod_lt_two (x := a + t % m) (by omega), mod_lt_two (x := b + t % m) (by omega)] at h1; split at h1 <;> split at h1 <;> omega

private theorem mod_sub_add_cancel {m x t : Nat} (hm : 0 < m) (hx : x < m) : ((x + m - t % m) % m + t) % m = x := by
  have ht := Nat.mod_lt t hm; rw [← mod_add_mod]
  have h1 : (x + m - t % m) % m = if x + m - t % m < m then x + m - t % m else x + m - t % m - m := mod_lt_two (by omega)
  rw [h1]; split <;> rw [mod_lt_two (by omega)] <;> split <;> omega

def IsSingerDiffSet (m : Nat) (D : List Nat) : Prop :=
  0 < m ∧ (∀ t ∈ D, t < m) ∧ D.Nodup ∧
  (∀ δ : Nat, 0 < δ → δ < m →
    (∃ a ∈ D, ∃ b ∈ D, (a + m - b) % m = δ) ∧
    (∀ a₁ ∈ D, ∀ b₁ ∈ D, ∀ a₂ ∈ D, ∀ b₂ ∈ D, (a₁ + m - b₁) % m = δ → (a₂ + m - b₂) % m = δ → a₁ = a₂ ∧ b₁ = b₂))

/-- Combinatorial `A^T A = q I + J` (`λ₂ = √q`) overlap theorem: every two distinct
    vertices `a₁ ≠ a₂ ∈ A` share a UNIQUE common neighbor `b ∈ B`. -/
theorem singer_unique_common_neighbor {m : Nat} {D : List Nat} (hs : IsSingerDiffSet m D) (a₁ a₂ : Fin m) (hne : a₁ ≠ a₂) :
    (∃ b : Fin m, (∃ t₁ ∈ D, (a₁.val + t₁) % m = b.val) ∧ (∃ t₂ ∈ D, (a₂.val + t₂) % m = b.val)) ∧
    (∀ b₁ b₂ : Fin m, (∃ t₁ ∈ D, (a₁.val + t₁) % m = b₁.val) → (∃ t₂ ∈ D, (a₂.val + t₂) % m = b₁.val) →
      (∃ s₁ ∈ D, (a₁.val + s₁) % m = b₂.val) → (∃ s₂ ∈ D, (a₂.val + s₂) % m = b₂.val) → b₁ = b₂) := by
  rcases hs with ⟨hm, hlt, _, hcov⟩; let δ := (a₁.val + m - a₂.val) % m; have ha1 := a₁.isLt; have ha2 := a₂.isLt
  have hδ_eq : δ = if a₁.val + m - a₂.val < m then a₁.val + m - a₂.val else a₁.val + m - a₂.val - m := mod_lt_two (by omega)
  have hδ0 : 0 < δ := by have : a₁.val ≠ a₂.val := fun h => hne (Fin.ext h); split at hδ_eq <;> omega
  rcases hcov δ hδ0 (Nat.mod_lt _ hm) with ⟨⟨t₂, ht₂, t₁, ht₁, hdiff⟩, huniq⟩
  constructor
  · refine ⟨⟨(a₁.val + t₁) % m, Nat.mod_lt _ hm⟩, ⟨t₁, ht₁, rfl⟩, ⟨t₂, ht₂, ?_⟩⟩
    simp only; have := hlt t₁ ht₁; have := hlt t₂ ht₂
    rw [mod_lt_two (by omega)] at hdiff; rw [mod_lt_two (by omega), mod_lt_two (by omega)]
    split at hδ_eq <;> split at hdiff <;> split <;> split <;> omega
  · rintro b₁ b₂ ⟨t₁, ht₁, hb11⟩ ⟨t₂, ht₂, hb12⟩ ⟨s₁, hs₁, hb21⟩ ⟨s₂, hs₂, hb22⟩
    have hdiff_eq : ∀ u v, u < m → v < m → (a₁.val + u) % m = (a₂.val + v) % m → (v + m - u) % m = δ := fun u v hu hv heq => by
      rw [mod_lt_two (by omega), mod_lt_two (by omega)] at heq; rw [mod_lt_two (by omega)]
      split at hδ_eq <;> split at heq <;> split at heq <;> split <;> omega
    have ⟨_, hts1⟩ := huniq t₂ ht₂ t₁ ht₁ s₂ hs₂ s₁ hs₁
      (hdiff_eq t₁ t₂ (hlt t₁ ht₁) (hlt t₂ ht₂) (hb11.trans hb12.symm))
      (hdiff_eq s₁ s₂ (hlt s₁ hs₁) (hlt s₂ hs₂) (hb21.trans hb22.symm))
    exact Fin.ext (by rw [← hb11, ← hb21, hts1])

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

def singerLayer (m : Nat) (hm : 0 < m) (t : Nat) : Layer (2 * m) :=
  (List.finRange m).map fun i => ⟨⟨i.val, lt_two_mul i⟩, ⟨m + (i.val + t) % m, add_mod_lt_two_mul hm t i⟩⟩

def singerHalverNet (m : Nat) (hm : 0 < m) (D : List Nat) : Net (2 * m) := D.map (singerLayer m hm)

theorem singerLayer_disjoint (m : Nat) (hm : 0 < m) (t : Nat) : DisjointLayer (singerLayer m hm t) := by
  refine ⟨fun c hc => by rcases List.mem_map.mp hc with ⟨i, _, rfl⟩; intro h; have := congrArg Fin.val h; dsimp at this; omega,
    List.pairwise_map.mpr ((List.nodup_finRange m).imp fun {i₁ i₂} hne => ?_)⟩
  have hv : i₁.val ≠ i₂.val := fun h => hne (Fin.ext h)
  refine ⟨fun h => by have := congrArg Fin.val h; dsimp at this; exact hv this,
          fun h => by have := congrArg Fin.val h; dsimp at this; omega,
          fun h => by have := congrArg Fin.val h; dsimp at this; omega, fun h => ?_⟩
  have hval := congrArg Fin.val h; simp only at hval; exact hv (mod_add_cancel hm i₁.isLt i₂.isLt (t := t) (by omega))

theorem applyLayer_singerA (m : Nat) (hm : 0 < m) (t : Nat) (v : Fin (2 * m) → Bool) (a : Fin m) :
    applyLayer (singerLayer m hm t) v ⟨a.val, by omega⟩ =
      (v ⟨a.val, by omega⟩ && v ⟨m + (a.val + t) % m, by have := Nat.mod_lt (a.val + t) hm; omega⟩) :=
  (applyLayer_disjoint (singerLayer_disjoint m hm t) (List.mem_map.mpr ⟨a, List.mem_finRange a, rfl⟩) v).1

theorem applyLayer_singerB (m : Nat) (hm : 0 < m) (t : Nat) (v : Fin (2 * m) → Bool) (b : Fin m) :
    applyLayer (singerLayer m hm t) v ⟨m + b.val, by omega⟩ =
      (v ⟨(b.val + m - t % m) % m, by have := Nat.mod_lt (b.val + m - t % m) hm; omega⟩ || v ⟨m + b.val, by omega⟩) := by
  let a : Fin m := ⟨(b.val + m - t % m) % m, Nat.mod_lt _ hm⟩
  have hinv : (a.val + t) % m = b.val := mod_sub_add_cancel hm b.isLt
  have hres := (applyLayer_disjoint (singerLayer_disjoint m hm t) (List.mem_map.mpr ⟨a, List.mem_finRange a, rfl⟩) v).2
  have hhi : (⟨m + (a.val + t) % m, by have := Nat.mod_lt (a.val + t) hm; omega⟩ : Fin (2 * m)) = ⟨m + b.val, by omega⟩ :=
    Fin.ext (by dsimp; omega)
  rw [hhi] at hres; exact hres

/-! ### 2A. Telescoping Rotation-Count Theorem (`|D| - 1` = `q` Galois Rotations) -/

def rotB (m : Nat) (hm : 0 < m) (s : Nat) (b : Fin m → Bool) : Fin m → Bool := fun i => b ⟨(i.val + s) % m, rotB_lt hm s i⟩
def splitA {m : Nat} (v : Fin (2 * m) → Bool) : Fin m → Bool := fun i => v ⟨i.val, lt_two_mul i⟩
def splitB {m : Nat} (v : Fin (2 * m) → Bool) : Fin m → Bool := fun i => v ⟨m + i.val, add_lt_two_mul i⟩
def joinAB {m : Nat} (a b : Fin m → Bool) : Fin (2 * m) → Bool := fun w => if h : w.val < m then a ⟨w.val, h⟩ else b ⟨w.val - m, sub_lt_of_not_lt w h⟩

theorem rotB_add (m : Nat) (hm : 0 < m) (s₁ s₂ : Nat) (b : Fin m → Bool) :
    rotB m hm s₂ (rotB m hm s₁ b) = rotB m hm ((s₁ + s₂) % m) b := by
  funext i; unfold rotB; congr 1; apply Fin.ext
  have : ((i.val + s₂) % m + s₁) % m = (i.val + (s₁ + s₂) % m) % m := by
    rw [Nat.add_comm ((i.val + s₂) % m) s₁, mod_add_mod, mod_add_mod]; congr 1; omega
  exact this

def telescopingAux (m : Nat) (hm : 0 < m) :
    List Nat → (Fin m → Bool) → (Fin m → Bool) → Nat → Nat → (Fin m → Bool) × (Fin m → Bool) × Nat × Nat
  | [], a, b, cur, rots => (a, b, cur, rots)
  | t :: ts, a, b, cur, rots =>
    let Δ := (t % m + m - cur % m) % m
    let bRot := if Δ = 0 then b else rotB m hm Δ b
    telescopingAux m hm ts (fun i => a i && bRot i) (fun i => a i || bRot i) (t % m) (if Δ = 0 then rots else rots + 1)

def telescopingEval (m : Nat) (hm : 0 < m) (D : List Nat) (a b : Fin m → Bool) :
    (Fin m → Bool) × (Fin m → Bool) × Nat × Nat := telescopingAux m hm D a b 0 0

private theorem telescopingAux_equiv (m : Nat) (hm : 0 < m) (D : List Nat) (v : Fin (2 * m) → Bool) (cur rots : Nat) :
    let res := telescopingAux m hm D (splitA v) (rotB m hm cur (splitB v)) cur rots
    let out := applyNet (singerHalverNet m hm D) v
    res.1 = splitA out ∧ res.2.1 = rotB m hm res.2.2.1 (splitB out) := by
  induction D generalizing v cur rots with
  | nil => simp [telescopingAux, singerHalverNet, applyNet]
  | cons t ts ih =>
    simp only [telescopingAux, singerHalverNet, List.map_cons, applyNet]
    let Δ := (t % m + m - cur % m) % m
    have hadd : (cur + Δ) % m = t % m := by rw [Nat.add_comm cur Δ]; exact mod_sub_add_cancel hm (Nat.mod_lt t hm)
    have hrot : (if Δ = 0 then rotB m hm cur (splitB v) else rotB m hm Δ (rotB m hm cur (splitB v))) =
        rotB m hm (t % m) (splitB v) := by
      by_cases h0 : Δ = 0
      · simp only [h0, ↓reduceIte]; funext i; unfold rotB; congr 1; apply Fin.ext; simp only
        rw [h0, Nat.add_zero] at hadd; rw [← mod_add_mod (b := cur), hadd]
      · simp only [h0, ↓reduceIte, rotB_add, hadd]
    have ha_eq : (fun i => splitA v i && rotB m hm (t % m) (splitB v) i) = splitA (applyLayer (singerLayer m hm t) v) := by
      funext i; simp only [splitA, splitB, rotB, applyLayer_singerA]; congr 2; apply Fin.ext; dsimp; rw [mod_add_mod]
    have hb_eq : (fun i => splitA v i || rotB m hm (t % m) (splitB v) i) =
        rotB m hm (t % m) (splitB (applyLayer (singerLayer m hm t) v)) := by
      funext i; simp only [splitA, splitB, rotB]; rw [applyLayer_singerB m hm t v ⟨(i.val + t % m) % m, Nat.mod_lt _ hm⟩]
      have hback : ((i.val + t % m) % m + m - t % m) % m = i.val := by
        have hi := i.isLt; have ht := Nat.mod_lt t hm
        have h1 : (i.val + t % m) % m = if i.val + t % m < m then i.val + t % m else i.val + t % m - m := mod_lt_two (by omega)
        rw [h1]; split <;> rw [mod_lt_two (by omega)] <;> split <;> omega
      congr 1; congr 1; exact Fin.ext hback.symm
    have hstep := ih (applyLayer (singerLayer m hm t) v) (t % m) (if Δ = 0 then rots else rots + 1)
    unfold singerHalverNet at hstep; simpa [Δ, hrot, ha_eq, hb_eq] using hstep

private theorem telescopingAux_rots_le (m : Nat) (hm : 0 < m) (D : List Nat) (a b : Fin m → Bool) (cur rots : Nat) :
    (telescopingAux m hm D a b cur rots).2.2.2 ≤ rots + D.length := by
  induction D generalizing a b cur rots with
  | nil => simp [telescopingAux]
  | cons t ts ih =>
    simp only [telescopingAux, List.length_cons]
    let Δ := (t % m + m - cur % m) % m; let bRot := if Δ = 0 then b else rotB m hm Δ b
    have h := ih (fun i => a i && bRot i) (fun i => a i || bRot i) (t % m) (if Δ = 0 then rots else rots + 1)
    by_cases h0 : Δ = 0 <;> simp only [Δ, bRot, h0, ↓reduceIte] at h ⊢ <;> omega

/-- Theorem 2A (Telescoping Rotation-Count Theorem):
    Starting from `t₀ = 0`, all `|D|` layers of `singerHalverNet m hm (0 :: ts)` execute
    bit-for-bit in the relative frame of `B` using AT MOST `|D| - 1` (= `q`) Galois rotations. -/
theorem singer_telescoping_rotations (m : Nat) (hm : 0 < m) (ts : List Nat) (a b : Fin m → Bool) :
    let res := telescopingEval m hm (0 :: ts) a b
    let out := applyNet (singerHalverNet m hm (0 :: ts)) (joinAB a b)
    res.1 = splitA out ∧ res.2.1 = rotB m hm res.2.2.1 (splitB out) ∧ res.2.2.2 ≤ ts.length := by
  have hspA : splitA (joinAB a b) = a := funext fun i => by simp [splitA, joinAB, i.isLt]
  have hspB : rotB m hm 0 (splitB (joinAB a b)) = b := funext fun i => by
    simp only [rotB, splitB, joinAB, Nat.add_zero, Nat.mod_eq_of_lt i.isLt]
    have hnot : ¬ (m + i.val < m) := by omega
    simp [hnot]
  have heq := telescopingAux_equiv m hm (0 :: ts) (joinAB a b) 0 0; rw [hspA, hspB] at heq
  refine ⟨heq.1, heq.2, ?_⟩
  simp only [telescopingEval, telescopingAux, Nat.zero_mod, Nat.zero_add, Nat.sub_zero, Nat.mod_self, ↓reduceIte]
  have := telescopingAux_rots_le m hm ts (fun i => a i && b i) (fun i => a i || b i) 0 0; omega

/-! ### 2B. Exact 0-Stray Top-`d` & Bottom-`d` Separation Theorem -/

private theorem singer_A_anti_mono (m : Nat) (hm : 0 < m) (D : List Nat) (v : Fin (2 * m) → Bool) (a : Fin m) :
    applyNet (singerHalverNet m hm D) v ⟨a.val, by omega⟩ = true → v ⟨a.val, by omega⟩ = true := by
  induction D generalizing v with
  | nil => exact id
  | cons t ts ih => intro h; have h1 := ih (applyLayer (singerLayer m hm t) v) h; rw [applyLayer_singerA] at h1; exact (Bool.and_eq_true _ _ |>.mp h1).1

private theorem singer_B_mono (m : Nat) (hm : 0 < m) (D : List Nat) (v : Fin (2 * m) → Bool) (b : Fin m) :
    v ⟨m + b.val, by omega⟩ = true → applyNet (singerHalverNet m hm D) v ⟨m + b.val, by omega⟩ = true := by
  induction D generalizing v with
  | nil => exact id
  | cons t ts ih => intro h; apply ih; rw [applyLayer_singerB]; simp [h]

private theorem singer_A_true_forces_B (m : Nat) (hm : 0 < m) (D : List Nat) (v : Fin (2 * m) → Bool) (a : Fin m)
    (hA : applyNet (singerHalverNet m hm D) v ⟨a.val, by omega⟩ = true) :
    ∀ t ∈ D, applyNet (singerHalverNet m hm D) v ⟨m + (a.val + t) % m, by have := Nat.mod_lt (a.val + t) hm; omega⟩ = true := by
  induction D generalizing v with
  | nil => intro _ h; cases h
  | cons t₀ ts ih =>
    intro t ht; simp only [singerHalverNet, List.map_cons, applyNet] at hA ⊢
    rcases List.mem_cons.mp ht with heq | hts
    · subst heq; have h1 := singer_A_anti_mono m hm ts (applyLayer (singerLayer m hm t) v) a hA
      rw [applyLayer_singerA] at h1
      have hb : applyLayer (singerLayer m hm t) v ⟨m + (a.val + t) % m, by have := Nat.mod_lt (a.val + t) hm; omega⟩ = true := by
        rw [applyLayer_singerB m hm t v ⟨(a.val + t) % m, Nat.mod_lt _ hm⟩]; simp [(Bool.and_eq_true _ _ |>.mp h1).2]
      exact singer_B_mono m hm ts _ ⟨(a.val + t) % m, Nat.mod_lt _ hm⟩ hb
    · exact ih (applyLayer (singerLayer m hm t₀) v) hA t hts

private theorem singer_B_false_forces_A (m : Nat) (hm : 0 < m) (D : List Nat) (v : Fin (2 * m) → Bool) (b : Fin m)
    (hB : applyNet (singerHalverNet m hm D) v ⟨m + b.val, by omega⟩ = false) :
    ∀ t ∈ D, applyNet (singerHalverNet m hm D) v ⟨(b.val + m - t % m) % m, by have := Nat.mod_lt (b.val + m - t % m) hm; omega⟩ = false := by
  induction D generalizing v with
  | nil => intro _ h; cases h
  | cons t₀ ts ih =>
    intro t ht; simp only [singerHalverNet, List.map_cons, applyNet] at hB ⊢
    rcases List.mem_cons.mp ht with heq | hts
    · subst heq
      have h1 : applyLayer (singerLayer m hm t) v ⟨m + b.val, by omega⟩ = false := by
        cases h : applyLayer (singerLayer m hm t) v ⟨m + b.val, by omega⟩
        · rfl
        · have := singer_B_mono m hm ts (applyLayer (singerLayer m hm t) v) b h; unfold singerHalverNet at this; rw [hB] at this; cases this
      rw [applyLayer_singerB] at h1
      have ha : applyLayer (singerLayer m hm t) v ⟨(b.val + m - t % m) % m, by have := Nat.mod_lt (b.val + m - t % m) hm; omega⟩ = false := by
        rw [applyLayer_singerA m hm t v ⟨(b.val + m - t % m) % m, Nat.mod_lt _ hm⟩]; simp [(Bool.or_eq_false_iff.mp h1).1]
      cases ho : applyNet (singerHalverNet m hm ts) (applyLayer (singerLayer m hm t) v) ⟨(b.val + m - t % m) % m, by have := Nat.mod_lt (b.val + m - t % m) hm; omega⟩
      · exact ho
      · have := singer_A_anti_mono m hm ts _ ⟨(b.val + m - t % m) % m, Nat.mod_lt _ hm⟩ ho; rw [ha] at this; cases this
    · exact ih (applyLayer (singerLayer m hm t₀) v) hB t hts

private theorem nodup_map_injOn {α β : Type} {f : α → β} {l : List α} (hnd : l.Nodup) (hinj : ∀ a ∈ l, ∀ b ∈ l, f a = f b → a = b) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    refine List.nodup_cons.mpr ⟨fun hmem => by rcases List.mem_map.mp hmem with ⟨y, hy, heq⟩; exact hnd.1 (hinj y (List.mem_cons_of_mem x hy) x (List.mem_cons_self ..) heq ▸ hy),
      ih hnd.2 fun a ha b hb => hinj a (List.mem_cons_of_mem x ha) b (List.mem_cons_of_mem x hb)⟩

/-- Theorem 2B (Unconditional 0-Stray Top-`d` & Bottom-`d` Separation):
    For ANY `m > 0` and ANY `d = |D|` distinct shifts `D ⊆ {0..m-1}`:
      1. Every weight-`≤ d` input has ZERO `1`s remaining in `A` (0-stray Top-`d`).
      2. Every input with `≤ d` zeros has ZERO `0`s remaining in `B` (0-stray Bottom-`d`). -/
theorem singerHalver_exact_top_bottom (m : Nat) (hm : 0 < m) (D : List Nat)
    (hlt : ∀ t ∈ D, t < m) (hnd : D.Nodup) (v : Fin (2 * m) → Bool) :
    let out := applyNet (singerHalverNet m hm D) v
    (countOnes v ≤ D.length → ∀ a : Fin m, out ⟨a.val, lt_two_mul a⟩ = false) ∧
    (countZeros v ≤ D.length → ∀ b : Fin m, out ⟨m + b.val, add_lt_two_mul b⟩ = true) := by
  intro out; constructor
  · intro hw a; cases ha : out ⟨a.val, by omega⟩
    · rfl
    · exfalso; let aW : Fin (2 * m) := ⟨a.val, by omega⟩
      let bWs : List (Fin (2 * m)) := D.map fun t => ⟨m + (a.val + t) % m, by have := Nat.mod_lt (a.val + t) hm; omega⟩
      have hnd_b : bWs.Nodup := nodup_map_injOn hnd fun t₁ ht₁ t₂ ht₂ heq => by
        have hval := congrArg Fin.val heq; dsimp at hval
        exact mod_add_cancel hm (hlt t₁ ht₁) (hlt t₂ ht₂) (t := a.val) (by rw [Nat.add_comm t₁, Nat.add_comm t₂]; omega)
      have ha_not : aW ∉ bWs := fun hmem => by rcases List.mem_map.mp hmem with ⟨_, _, heq⟩; have hval := congrArg Fin.val heq; dsimp [aW] at hval; omega
      have hge := countPred_ge_of_nodup (aW :: bWs) (List.nodup_cons.mpr ⟨ha_not, hnd_b⟩) out fun x hx => by
        rcases List.mem_cons.mp hx with rfl | hxb
        · exact ha
        · rcases List.mem_map.mp hxb with ⟨t, ht, rfl⟩; exact singer_A_true_forces_B m hm D v a ha t ht
      have hco : countOnes out = countOnes v := applyNet_countOnes _ v
      have hlen : (aW :: bWs).length = D.length + 1 := by simp [bWs]
      change countPred out = countOnes v at hco; omega
  · intro hz b; cases hb : out ⟨m + b.val, by omega⟩
    · exfalso; let bW : Fin (2 * m) := ⟨m + b.val, by omega⟩
      let aWs : List (Fin (2 * m)) := D.map fun t => ⟨(b.val + m - t % m) % m, by have := Nat.mod_lt (b.val + m - t % m) hm; omega⟩
      have hnd_a : aWs.Nodup := nodup_map_injOn hnd fun t₁ ht₁ t₂ ht₂ heq => by
        have h1 := hlt t₁ ht₁; have h2 := hlt t₂ ht₂; have := b.isLt; have hval := congrArg Fin.val heq; dsimp at hval
        rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2, mod_lt_two (by omega), mod_lt_two (by omega)] at hval
        split at hval <;> split at hval <;> omega
      have hb_not : bW ∉ aWs := fun hmem => by
        rcases List.mem_map.mp hmem with ⟨t, _, heq⟩; have hval := congrArg Fin.val heq; dsimp [bW] at hval
        have := Nat.mod_lt (b.val + m - t % m) hm; omega
      have hge := countPred_ge_of_nodup (bW :: aWs) (List.nodup_cons.mpr ⟨hb_not, hnd_a⟩) (fun w => !out w) fun x hx => by
        rcases List.mem_cons.mp hx with rfl | hxa
        · simp [bW, hb]
        · rcases List.mem_map.mp hxa with ⟨t, ht, rfl⟩
          have hfa := singer_B_false_forces_A m hm D v b hb t ht
          change (!applyNet (singerHalverNet m hm D) v ⟨(b.val + m - t % m) % m, _⟩) = true; rw [hfa]; rfl
      have hcz : countZeros out = countZeros v := applyNet_countZeros _ v
      have hlen : (bW :: aWs).length = D.length + 1 := by simp [aWs]
      change countPred (fun w => !out w) = countZeros v at hcz; omega
    · rfl

/-! ### 2C. Kernel-Verified (`decide`) `PG(2, q)` Singer Difference-Set Instantiations -/

def isNodupB : List Nat → Bool | [] => true | x :: xs => !(xs.elem x) && isNodupB xs

private theorem nodup_of_isNodupB : ∀ l : List Nat, isNodupB l = true → l.Nodup
  | [], _ => List.nodup_nil
  | x :: xs, h => by
    simp only [isNodupB, Bool.and_eq_true, Bool.not_eq_true', List.elem_eq_mem, decide_eq_false_iff_not] at h
    exact List.nodup_cons.mpr ⟨h.1, nodup_of_isNodupB xs h.2⟩

def diffPairs (m δ : Nat) (D : List Nat) : List (Nat × Nat) :=
  D.flatMap fun a => D.filterMap fun b => if (a + m - b) % m == δ then some (a, b) else none

def isSingerDiffSetB (m : Nat) (D : List Nat) : Bool :=
  decide (0 < m) && D.all (fun t => decide (t < m)) && isNodupB D &&
  (List.range m).all fun δ => if δ == 0 then true else (diffPairs m δ D).length == 1

private theorem mem_diffPairs_iff {m δ a b : Nat} {D : List Nat} :
    (a, b) ∈ diffPairs m δ D ↔ a ∈ D ∧ b ∈ D ∧ (a + m - b) % m = δ := by
  unfold diffPairs; simp only [List.mem_flatMap, List.mem_filterMap]
  constructor
  · rintro ⟨x, hx, y, hy, hif⟩
    by_cases he : (x + m - y) % m == δ
    · simp only [he, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hif; rcases hif with ⟨rfl, rfl⟩; exact ⟨hx, hy, eq_of_beq he⟩
    · simp [he] at hif
  · rintro ⟨ha, hb, hd⟩; exact ⟨a, ha, b, hb, by simp [hd]⟩

theorem isSingerDiffSet_of_bool {m : Nat} {D : List Nat} (h : isSingerDiffSetB m D = true) : IsSingerDiffSet m D := by
  unfold isSingerDiffSetB at h; simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  rcases h with ⟨⟨⟨hm, hlt⟩, hndB⟩, hcovB⟩
  refine ⟨hm, hlt, nodup_of_isNodupB D hndB, fun δ hδ0 hδm => ?_⟩
  have h1 := hcovB δ (List.mem_range.mpr hδm)
  simp only [beq_false_of_ne (by omega : δ ≠ 0), Bool.false_eq_true, ↓reduceIte, beq_iff_eq] at h1
  cases hp : diffPairs m δ D with
  | nil => simp [hp] at h1
  | cons p ps =>
    cases ps with
    | nil =>
      rcases mem_diffPairs_iff.mp (hp ▸ List.mem_cons_self ..) with ⟨ha, hb, hd⟩
      refine ⟨⟨p.1, ha, p.2, hb, hd⟩, fun a₁ ha₁ b₁ hb₁ a₂ ha₂ b₂ hb₂ hd₁ hd₂ => ?_⟩
      have hm1 : (a₁, b₁) ∈ diffPairs m δ D := mem_diffPairs_iff.mpr ⟨ha₁, hb₁, hd₁⟩
      have hm2 : (a₂, b₂) ∈ diffPairs m δ D := mem_diffPairs_iff.mpr ⟨ha₂, hb₂, hd₂⟩
      rw [hp, List.mem_singleton] at hm1 hm2; have h12 := hm1.trans hm2.symm
      exact ⟨congrArg Prod.fst h12, congrArg Prod.snd h12⟩
    | cons _ _ => simp [hp] at h1

theorem pg2_2_singer : IsSingerDiffSet 7 [0, 1, 3] := isSingerDiffSet_of_bool (by decide)
theorem pg2_3_singer : IsSingerDiffSet 13 [0, 1, 3, 9] := isSingerDiffSet_of_bool (by decide)
theorem pg2_4_singer : IsSingerDiffSet 21 [0, 1, 4, 14, 16] := isSingerDiffSet_of_bool (by decide)
theorem pg2_5_singer : IsSingerDiffSet 31 [0, 1, 3, 8, 12, 18] := isSingerDiffSet_of_bool (by decide)

theorem zero_lt_7 : 0 < 7 := Nat.succ_pos 6
theorem zero_lt_13 : 0 < 13 := Nat.succ_pos 12
theorem zero_lt_21 : 0 < 21 := Nat.succ_pos 20
theorem zero_lt_31 : 0 < 31 := Nat.succ_pos 30

theorem pg2_halvers_zero_stray :
    (∀ v, (countOnes v ≤ 3 → ∀ a : Fin 7, applyNet (singerHalverNet 7 zero_lt_7 [0, 1, 3]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 3 → ∀ b : Fin 7, applyNet (singerHalverNet 7 zero_lt_7 [0, 1, 3]) v ⟨7 + b.val, add_lt_two_mul b⟩ = true)) ∧
    (∀ v, (countOnes v ≤ 4 → ∀ a : Fin 13, applyNet (singerHalverNet 13 zero_lt_13 [0, 1, 3, 9]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 4 → ∀ b : Fin 13, applyNet (singerHalverNet 13 zero_lt_13 [0, 1, 3, 9]) v ⟨13 + b.val, add_lt_two_mul b⟩ = true)) ∧
    (∀ v, (countOnes v ≤ 5 → ∀ a : Fin 21, applyNet (singerHalverNet 21 zero_lt_21 [0, 1, 4, 14, 16]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 5 → ∀ b : Fin 21, applyNet (singerHalverNet 21 zero_lt_21 [0, 1, 4, 14, 16]) v ⟨21 + b.val, add_lt_two_mul b⟩ = true)) ∧
    (∀ v, (countOnes v ≤ 6 → ∀ a : Fin 31, applyNet (singerHalverNet 31 zero_lt_31 [0, 1, 3, 8, 12, 18]) v ⟨a.val, lt_two_mul a⟩ = false) ∧
          (countZeros v ≤ 6 → ∀ b : Fin 31, applyNet (singerHalverNet 31 zero_lt_31 [0, 1, 3, 8, 12, 18]) v ⟨31 + b.val, add_lt_two_mul b⟩ = true)) :=
  ⟨fun v => singerHalver_exact_top_bottom 7 zero_lt_7 [0, 1, 3] pg2_2_singer.2.1 pg2_2_singer.2.2.1 v,
   fun v => singerHalver_exact_top_bottom 13 zero_lt_13 [0, 1, 3, 9] pg2_3_singer.2.1 pg2_3_singer.2.2.1 v,
   fun v => singerHalver_exact_top_bottom 21 zero_lt_21 [0, 1, 4, 14, 16] pg2_4_singer.2.1 pg2_4_singer.2.2.1 v,
   fun v => singerHalver_exact_top_bottom 31 zero_lt_31 [0, 1, 3, 8, 12, 18] pg2_5_singer.2.1 pg2_5_singer.2.2.1 v⟩

end CkksSingerMapB


end
#print axioms CkksSingerMapB.flipLastLayer_mapB_sound
#print axioms CkksSingerMapB.decimated_median_exact
#print axioms CkksSingerMapB.singer_unique_common_neighbor
#print axioms CkksSingerMapB.singer_telescoping_rotations
#print axioms CkksSingerMapB.singerHalver_exact_top_bottom
#print axioms CkksSingerMapB.pg2_2_singer
#print axioms CkksSingerMapB.pg2_3_singer
#print axioms CkksSingerMapB.pg2_4_singer
#print axioms CkksSingerMapB.pg2_5_singer
#print axioms CkksSingerMapB.pg2_halvers_zero_stray
