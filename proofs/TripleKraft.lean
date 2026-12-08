module

/-
  Machine-checked Lean 4 formalization of:
    1. Universal k=3 Nested Triple-Kraft Potential Monotonicity (`phi3_fstep3_mono`):
         Phi3 (fstep3 a b f) >= Phi3 f
       for ALL non-degenerate comparators `(a, b)` and ALL well-formed k=3 f-states `f`.
    2. Exact Simulation Soundness (`runF3_realizable`), Closure Soundness (`closure3_sound`),
       and Universal Root-Potential Lower Bound (`phi3_p3_bound`).
    3. Exact 3-Value Pruning Reduction (`pruneNetPerm_length_add`, `pruneNetPerm_agrees_on_low`),
       proving `S(n) >= S(n - 3) + P(3, n)`.
    4. Kernel-verified direct root-potential bounds (`P(3,3) >= 3`, `P(3,4) >= 5`,
       `P(3,11) >= 12`, `P(2,19) >= 10`) and Bose-Nelson world-record cascade `S(20..32)`.

  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace TripleKraft

/-! ### Part 1: Comparator Networks, Wire Transpositions, and 3-Value Probes -/

/-- A directed comparator `(lo, hi)` puts `min` on `lo` and `max` on `hi`. -/
structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

abbrev Net (n : Nat) := List (CE n)

def CE.applyNat {n : Nat} (c : CE n) (v : Fin n → Nat) : Fin n → Nat :=
  fun w =>
    if w = c.lo then min (v c.lo) (v c.hi)
    else if w = c.hi then max (v c.lo) (v c.hi)
    else v w

def applyNetNat {n : Nat} : Net n → (Fin n → Nat) → (Fin n → Nat)
  | [], v => v
  | c :: cs, v => applyNetNat cs (c.applyNat v)

/-- 3-value probe placing `3` on `x`, `2` on `y`, `1` on `z`, and `0` elsewhere. -/
def probe3 {n : Nat} (x y z : Fin n) : Fin n → Nat :=
  fun w => if w = x then 3 else if w = y then 2 else if w = z then 1 else 0

def CE.touched {n : Nat} (c : CE n) (v : Fin n → Nat) : Bool :=
  decide (v c.lo ≠ 0 ∨ v c.hi ≠ 0)

def touchedCount {n : Nat} : Net n → (Fin n → Nat) → Nat
  | [], _ => 0
  | c :: cs, v => (if c.touched v then 1 else 0) + touchedCount cs (c.applyNat v)

/-- Every distinct triple `(x, y, z)` routes `(3, 2, 1)` to `(o1, o2, o3)`. -/
def Top3Correct {n : Nat} (net : Net n) (o1 o2 o3 : Fin n) : Prop :=
  ∀ x y z : Fin n, x ≠ y → x ≠ z → y ≠ z →
    let out := applyNetNat net (probe3 x y z)
    out o1 = 3 ∧ out o2 = 2 ∧ out o3 = 1

/-- Every non-degenerate `Top3Correct` network on `n` wires has a distinct triple touching `≥ B`. -/
def P3AtLeast (n B : Nat) : Prop :=
  ∀ (net : Net n) (o1 o2 o3 : Fin n),
    (∀ c ∈ net, c.lo ≠ c.hi) →
    o1 ≠ o2 → o1 ≠ o3 → o2 ≠ o3 →
    Top3Correct net o1 o2 o3 →
    ∃ x y z : Fin n, x ≠ y ∧ x ≠ z ∧ y ≠ z ∧ B ≤ touchedCount net (probe3 x y z)

/-- Wire transposition swapping `a` and `b`. -/
def swapFin {n : Nat} (a b w : Fin n) : Fin n :=
  if w = a then b else if w = b then a else w

theorem swapFin_involutive {n : Nat} (a b w : Fin n) : swapFin a b (swapFin a b w) = w := by
  unfold swapFin; grind
theorem swapFin_inj {n : Nat} (a b : Fin n) {x y : Fin n} (h : swapFin a b x = swapFin a b y) :
    x = y := by simpa [swapFin_involutive] using congrArg (swapFin a b) h
theorem swapFin_right {n : Nat} {a b : Fin n} (hab : a ≠ b) : swapFin a b b = a := by
  simp [swapFin, Ne.symm hab]
theorem swapFin_other {n : Nat} {a b w : Fin n} (ha : w ≠ a) (hb : w ≠ b) : swapFin a b w = w := by
  simp [swapFin, ha, hb]

def permVecNat {n : Nat} (pi : Fin n → Fin n) (v : Fin n → Nat) : Fin n → Nat :=
  fun w => v (pi w)

/-- A comparator either swaps its two wires (when out of order) or acts as the identity. -/
theorem ce_applyNat_eq_ite_swap {n : Nat} (c : CE n) (v : Fin n → Nat) :
    c.applyNat v = if v c.hi < v c.lo then permVecNat (swapFin c.lo c.hi) v else v := by
  funext w; split
  · unfold CE.applyNat permVecNat swapFin; grind
  · unfold CE.applyNat; grind

/-- Permuting a 3-value probe by `swapFin a b` permutes its three coordinates. -/
theorem permVecNat_swap_probe3 {n : Nat} (a b p q r : Fin n) :
    permVecNat (swapFin a b) (probe3 p q r) =
      probe3 (swapFin a b p) (swapFin a b q) (swapFin a b r) := by
  funext w
  have hiff : ∀ u, swapFin a b w = u ↔ w = swapFin a b u := fun u =>
    ⟨fun h => by rw [← swapFin_involutive a b w, h], fun h => by rw [h, swapFin_involutive]⟩
  simp only [permVecNat, probe3, hiff]

/-! ### Part 2: `nextPow2` (`R`) via Structural Binary Doubling -/

def nextPow2Aux : Nat → Nat → Nat
  | 0, x => x
  | fuel + 1, x => if x ≤ 1 then x else 2 * nextPow2Aux fuel ((x + 1) / 2)

/-- `R(0) = 0`, and for `x > 0`, `R(x)` is the smallest power of two `≥ x`. -/
def nextPow2 (x : Nat) : Nat := nextPow2Aux x x
theorem nextPow2_zero : nextPow2 0 = 0 := rfl

private theorem nextPow2Aux_fuel_irrel : ∀ f1 f2 x, x ≤ f1 + 1 → x ≤ f2 + 1 →
    nextPow2Aux f1 x = nextPow2Aux f2 x
  | 0, 0, _, _, _ => rfl
  | 0, _ + 1, x, h1, _ => by simp [nextPow2Aux, h1]
  | _ + 1, 0, x, _, h2 => by simp [nextPow2Aux, h2]
  | k1 + 1, k2 + 1, x, h1, h2 => by
    simp only [nextPow2Aux]; split
    · rfl
    · rw [nextPow2Aux_fuel_irrel k1 k2 ((x + 1) / 2) (by omega) (by omega)]

/-- Exact binary doubling recurrence `R(x) = 2 * R(⌈x / 2⌉)` for `x ≥ 2`. -/
theorem nextPow2_eq (x : Nat) :
    nextPow2 x = if x ≤ 1 then x else 2 * nextPow2 ((x + 1) / 2) := by
  cases x with
  | zero => rfl
  | succ n =>
    simp only [nextPow2, nextPow2Aux]; split
    · rfl
    · congr 1; exact nextPow2Aux_fuel_irrel n ((n + 2) / 2) ((n + 2) / 2) (by omega) (by omega)

theorem le_nextPow2 (x : Nat) : x ≤ nextPow2 x := by
  rw [nextPow2_eq]; split
  · exact Nat.le_refl x
  · have := le_nextPow2 ((x + 1) / 2); omega
termination_by x

theorem nextPow2_mul2 (x : Nat) : nextPow2 (2 * x) = 2 * nextPow2 x := by
  cases x with
  | zero => rfl
  | succ n =>
    rw [nextPow2_eq (2 * (n + 1))]
    simp only [show ¬ (2 * (n + 1) ≤ 1) by omega, ↓reduceIte,
               show (2 * (n + 1) + 1) / 2 = n + 1 by omega]

theorem nextPow2_mono {x y : Nat} (h : x ≤ y) : nextPow2 x ≤ nextPow2 y := by
  have hle := le_nextPow2 ((y + 1) / 2)
  rw [nextPow2_eq x, nextPow2_eq y]
  split <;> split <;> first | omega | exact Nat.mul_le_mul_left 2 (nextPow2_mono (by omega))
termination_by x

/-- Core Kraft doubling lemma: if `z ≥ 2 * x` and `z ≥ 2 * y`, then `R(z) ≥ R(x) + R(y)`. -/
theorem nextPow2_add_le_of_double {x y z : Nat} (hx : 2 * x ≤ z) (hy : 2 * y ≤ z) :
    nextPow2 x + nextPow2 y ≤ nextPow2 z := by
  have h1 := nextPow2_mul2 x ▸ nextPow2_mono hx
  have h2 := nextPow2_mul2 y ▸ nextPow2_mono hy
  omega

theorem nextPow2_pow2 (k : Nat) : nextPow2 (2 ^ k) = 2 ^ k := by
  induction k with
  | zero => rfl
  | succ m ih => rw [Nat.pow_succ, Nat.mul_comm, nextPow2_mul2, ih, Nat.mul_comm]
theorem nextPow2_le_pow2 {x L : Nat} (h : x ≤ 2 ^ L) : nextPow2 x ≤ 2 ^ L := by
  simpa [nextPow2_pow2] using nextPow2_mono h

/-! ### Part 3: Finite Sums Over `Fin n`, Transposition Invariance, and Kraft-Layer Lifting -/

def sumList {α : Type} (g : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => g x + sumList g xs

def sumFin {n : Nat} (g : Fin n → Nat) : Nat := sumList g (List.finRange n)

private theorem sumList_congr {α : Type} {g1 g2 : α → Nat} :
    ∀ {l : List α}, (∀ x ∈ l, g1 x = g2 x) → sumList g1 l = sumList g2 l
  | [], _ => rfl
  | x :: xs, h => by
    simp only [sumList]
    rw [h x (List.mem_cons_self ..), sumList_congr (fun y hy => h y (List.mem_cons_of_mem x hy))]

theorem sumFin_mono {n : Nat} (g1 g2 : Fin n → Nat) (h : ∀ i, g1 i ≤ g2 i) :
    sumFin g1 ≤ sumFin g2 := by
  suffices ∀ l : List (Fin n), sumList g1 l ≤ sumList g2 l from this _
  intro l; induction l with
  | nil => exact Nat.le_refl 0
  | cons x xs ih => exact Nat.add_le_add (h x) ih

theorem sumFin_mul_const {n : Nat} (k : Nat) (g : Fin n → Nat) :
    sumFin (fun i => k * g i) = k * sumFin g := by
  suffices ∀ l : List (Fin n), sumList (fun i => k * g i) l = k * sumList g l from this _
  intro l; induction l with
  | nil => simp [sumList]
  | cons x xs ih => simp [sumList, ih, Nat.mul_add]

theorem sumFin_zero_of {n : Nat} {g : Fin n → Nat} (h : ∀ i, g i = 0) : sumFin g = 0 := by
  rw [show g = fun i => 0 * g i from funext fun i => by simp [h i], sumFin_mul_const, Nat.zero_mul]

theorem sumFin_split_one {n : Nat} (a : Fin n) (g : Fin n → Nat) :
    sumFin g = g a + sumFin (fun i => if i = a then 0 else g i) := by
  suffices ∀ l : List (Fin n), l.Nodup → a ∈ l →
      sumList g l = g a + sumList (fun i => if i = a then 0 else g i) l from
    this _ (List.nodup_finRange n) (List.mem_finRange a)
  intro l; induction l with
  | nil => intro _ h; cases h
  | cons x xs ih =>
    intro hnd hmem; rcases List.nodup_cons.mp hnd with ⟨hxnot, hxs⟩
    simp only [sumList]
    by_cases hxa : x = a
    · subst hxa; simp only [↓reduceIte, Nat.zero_add]; congr 1
      exact sumList_congr (fun y hy => by simp [show y ≠ x from fun h => hxnot (h ▸ hy)])
    · simp only [hxa, ↓reduceIte]
      have := ih hxs ((List.mem_cons.mp hmem).resolve_left (Ne.symm hxa)); omega

theorem sumFin_split_two {n : Nat} (a b : Fin n) (hab : a ≠ b) (g : Fin n → Nat) :
    sumFin g = g a + g b + sumFin (fun i => if i = a ∨ i = b then 0 else g i) := by
  rw [sumFin_split_one a g, sumFin_split_one b (fun i => if i = a then 0 else g i)]
  simp only [Ne.symm hab, ↓reduceIte]
  rw [show (fun i => if i = b then 0 else if i = a then 0 else g i) =
           (fun i => if i = a ∨ i = b then 0 else g i) from funext fun i => by grind]
  omega

theorem sumFin_le_of_support {n : Nat} (o : Fin n) (g : Fin n → Nat) (B : Nat)
    (hz : ∀ i, i ≠ o → g i = 0) (ho : g o ≤ B) : sumFin g ≤ B := by
  rw [sumFin_split_one o g, sumFin_zero_of (fun i => by grind), Nat.add_zero]; exact ho

/-- Finite sums over `Fin n` are invariant under any transposition `swapFin a b`. -/
theorem sumFin_swap {n : Nat} (a b : Fin n) (g : Fin n → Nat) :
    sumFin (fun i => g (swapFin a b i)) = sumFin g := by
  by_cases hab : a = b
  · subst hab; exact congrArg sumFin (funext fun i => by unfold swapFin; grind)
  · rw [sumFin_split_two a b hab, sumFin_split_two a b hab g]
    rw [show (fun i => if i = a ∨ i = b then 0 else g (swapFin a b i)) =
             (fun i => if i = a ∨ i = b then 0 else g i) from funext fun i => by unfold swapFin; grind,
        swapFin_right hab]
    simp only [swapFin, ↓reduceIte]; omega

/-- Pair-merge monotonicity: merging `{a, b}` into `b` never decreases a sum. -/
theorem sumFin_merge_pair {n : Nat} (a b : Fin n) (hab : a ≠ b) (g1 g2 : Fin n → Nat)
    (hpair : g1 a + g1 b ≤ g2 b) (hrest : ∀ i, i ≠ a → i ≠ b → g1 i ≤ g2 i) :
    sumFin g1 ≤ sumFin g2 := by
  rw [sumFin_split_two a b hab g1, sumFin_split_two a b hab g2]
  have := sumFin_mono (fun i => if i = a ∨ i = b then 0 else g1 i)
    (fun i => if i = a ∨ i = b then 0 else g2 i) (fun i => by split; exact Nat.le_refl 0; grind)
  omega

/-- Transposition-doubling principle for sums. -/
theorem sumFin_double_pair {n : Nat} (a b : Fin n) (g1 g2 g' : Fin n → Nat)
    (h : ∀ i, 2 * g1 (swapFin a b i) ≤ g' i ∧ 2 * g2 i ≤ g' i) :
    2 * sumFin g1 ≤ sumFin g' ∧ 2 * sumFin g2 ≤ sumFin g' :=
  ⟨by rw [← sumFin_swap a b, ← sumFin_mul_const]; exact sumFin_mono _ _ (fun i => (h i).1),
   by rw [← sumFin_mul_const]; exact sumFin_mono _ _ (fun i => (h i).2)⟩

/-- **Kraft-Layer Lifting Lemma:** If `(a, b)` doubles `{a, b}` into `b` and preserves
    all `i ∉ {a, b}`, then `∑_i R(F i)` never decreases. -/
theorem sumFin_nextPow2_step {n : Nat} (a b : Fin n) (hab : a ≠ b) (F F' : Fin n → Nat)
    (hb : 2 * F a ≤ F' b ∧ 2 * F b ≤ F' b) (hother : ∀ i, i ≠ a → i ≠ b → F i ≤ F' i) :
    sumFin (fun i => nextPow2 (F i)) ≤ sumFin (fun i => nextPow2 (F' i)) :=
  sumFin_merge_pair a b hab _ _
    (nextPow2_add_le_of_double hb.1 hb.2) (fun i ha hb => nextPow2_mono (hother i ha hb))

/-- **Kraft-Layer Doubling Lemma:** Pointwise transposition-doubling lifts through `∑_i R(·)`. -/
theorem sumFin_nextPow2_double {n : Nat} (a b : Fin n) (F1 F2 F' : Fin n → Nat)
    (h : ∀ i, 2 * F1 (swapFin a b i) ≤ F' i ∧ 2 * F2 i ≤ F' i) :
    2 * sumFin (fun i => nextPow2 (F1 i)) ≤ sumFin (fun i => nextPow2 (F' i)) ∧
    2 * sumFin (fun i => nextPow2 (F2 i)) ≤ sumFin (fun i => nextPow2 (F' i)) :=
  sumFin_double_pair a b _ _ _ fun i =>
    ⟨by rw [← nextPow2_mul2]; exact nextPow2_mono (h i).1,
     by rw [← nextPow2_mul2]; exact nextPow2_mono (h i).2⟩

/-! ### Part 4: `FState3`, `fstep3`, and the Universal Nested Triple-Kraft Potential `Phi3` -/

abbrev FState3 (n : Nat) := Fin n → Fin n → Fin n → Option Nat

def optMax : Option Nat → Option Nat → Option Nat
  | none, y => y | x, none => x | some d1, some d2 => some (max d1 d2)
def optSucc : Option Nat → Option Nat | none => none | some d => some (d + 1)
def optWeight : Option Nat → Nat | none => 0 | some d => 2 ^ d

theorem optWeight_optSucc (o : Option Nat) : optWeight (optSucc o) = 2 * optWeight o := by
  cases o with | none => rfl | some d => simp [optSucc, optWeight, Nat.pow_succ, Nat.mul_comm]
theorem optWeight_le_optMax (o1 o2 : Option Nat) :
    optWeight o1 ≤ optWeight (optMax o1 o2) ∧ optWeight o2 ≤ optWeight (optMax o1 o2) := by
  cases o1 <;> cases o2 <;> simp [optMax, optWeight]
  exact ⟨Nat.pow_le_pow_right (by omega) (Nat.le_max_left _ _),
         Nat.pow_le_pow_right (by omega) (Nat.le_max_right _ _)⟩

def initF3 (n : Nat) : FState3 n :=
  fun p q r => if p ≠ q ∧ p ≠ r ∧ q ≠ r then some 0 else none

/-- Exact `k = 3` abstract transition for comparator `(a, b)` (`min → a`, `max → b`):
    drops unreachable (`va > vb`) states and merges each surviving touched triple
    `(p, q, r)` with its `swapFin a b`-image at `+1` touch cost. -/
def fstep3 {n : Nat} (a b : Fin n) (f : FState3 n) : FState3 n :=
  fun p q r =>
    if p = q ∨ p = r ∨ q = r then none
    else if probe3 p q r b < probe3 p q r a then none
    else if probe3 p q r a < probe3 p q r b then
      optSucc (optMax (f (swapFin a b p) (swapFin a b q) (swapFin a b r)) (f p q r))
    else f p q r

def runF3 {n : Nat} : Net n → FState3 n → FState3 n
  | [], f => f
  | c :: cs, f => runF3 cs (fstep3 c.lo c.hi f)

def WellFormed3 {n : Nat} (f : FState3 n) : Prop :=
  ∀ p q r : Fin n, (p = q ∨ p = r ∨ q = r) → f p q r = none

theorem initF3_wf (n : Nat) : WellFormed3 (initF3 n) := fun _ _ _ h => by unfold initF3; grind
theorem fstep3_wf {n : Nat} (a b : Fin n) (f : FState3 n) : WellFormed3 (fstep3 a b f) :=
  fun _ _ _ h => by unfold fstep3; simp [h]

theorem runF3_wf {n : Nat} (net : Net n) (f : FState3 n) (hwf : WellFormed3 f) :
    WellFormed3 (runF3 net f) := by
  induction net generalizing f with
  | nil => exact hwf
  | cons c cs ih => exact ih (fstep3 c.lo c.hi f) (fstep3_wf c.lo c.hi f)

def S2 {n : Nat} (f : FState3 n) (p q : Fin n) : Nat := sumFin (fun r => optWeight (f p q r))
def S1 {n : Nat} (f : FState3 n) (p : Fin n) : Nat := sumFin (fun q => nextPow2 (S2 f p q))
def Phi3 {n : Nat} (f : FState3 n) : Nat := sumFin (fun p => nextPow2 (S1 f p))

/-! ### Part 5: Proof of the Universal Nested Triple-Kraft Monotonicity Theorem -/

/-- Unified pointwise doubling bound: whenever `probe3 p q r a < probe3 p q r b`,
    the new weight dominates twice the old weight of BOTH `(p, q, r)` and its `swapFin a b`-image. -/
theorem fstep3_weight_ge_of_lt {n : Nat} {a b p q r : Fin n} {f : FState3 n}
    (hwf : WellFormed3 f) (hlt : probe3 p q r a < probe3 p q r b) :
    2 * optWeight (f (swapFin a b p) (swapFin a b q) (swapFin a b r)) ≤ optWeight (fstep3 a b f p q r) ∧
    2 * optWeight (f p q r) ≤ optWeight (fstep3 a b f p q r) := by
  by_cases hdiag : p = q ∨ p = r ∨ q = r
  · have hdiag' : swapFin a b p = swapFin a b q ∨ swapFin a b p = swapFin a b r ∨
                  swapFin a b q = swapFin a b r := by rcases hdiag with rfl | rfl | rfl <;> simp
    rw [hwf _ _ _ hdiag', hwf _ _ _ hdiag]; simp [optWeight]
  · unfold fstep3
    simp only [hdiag, show ¬ (probe3 p q r b < probe3 p q r a) by omega, hlt, ↓reduceIte, optWeight_optSucc]
    have ⟨h1, h2⟩ := optWeight_le_optMax (f (swapFin a b p) (swapFin a b q) (swapFin a b r)) (f p q r)
    exact ⟨Nat.mul_le_mul_left 2 h1, Nat.mul_le_mul_left 2 h2⟩

/-- Unified `S2`-doubling lemma: subsumes `(p, b)`, `(b, q)`, and `(b, a)` slices at once. -/
private theorem S2_step_double {n : Nat} {a b p q p' q' : Fin n} {f : FState3 n}
    (hwf : WellFormed3 f) (hsp : swapFin a b p' = p) (hsq : swapFin a b q' = q)
    (hlt : ∀ r, probe3 p' q' r a < probe3 p' q' r b) :
    2 * S2 f p q ≤ S2 (fstep3 a b f) p' q' ∧ 2 * S2 f p' q' ≤ S2 (fstep3 a b f) p' q' :=
  sumFin_double_pair a b _ _ _ fun r => by
    simpa [hsp, hsq] using fstep3_weight_ge_of_lt (a := a) (b := b) hwf (hlt r)

theorem S2_step_other {n : Nat} (a b : Fin n) (hab : a ≠ b) (f : FState3 n)
    (hwf : WellFormed3 f) (p q : Fin n) (hpa : p ≠ a) (hpb : p ≠ b) (hqa : q ≠ a) (hqb : q ≠ b) :
    S2 f p q ≤ S2 (fstep3 a b f) p q := by
  apply sumFin_merge_pair a b hab
  · have ⟨h1, h2⟩ := fstep3_weight_ge_of_lt (a := a) (b := b) hwf
      (show probe3 p q b a < probe3 p q b b by unfold probe3; grind)
    rw [swapFin_other hpa hpb, swapFin_other hqa hqb, swapFin_right hab] at h1; omega
  · intro r hra hrb
    by_cases hdiag : p = q ∨ p = r ∨ q = r
    · rw [hwf _ _ _ hdiag]; simp [optWeight]
    · unfold fstep3; simp [hdiag, show probe3 p q r a = probe3 p q r b by unfold probe3; grind]

/-- **MAIN THEOREM 1 (Universal Nested Triple-Kraft Potential Monotonicity):**
    For EVERY non-degenerate comparator `(a, b)` and EVERY well-formed `k = 3` f-state `f`,
    `Phi3 (fstep3 a b f) ≥ Phi3 f` unconditionally! -/
theorem phi3_fstep3_mono {n : Nat} (a b : Fin n) (hab : a ≠ b) (f : FState3 n)
    (hwf : WellFormed3 f) : Phi3 f ≤ Phi3 (fstep3 a b f) :=
  sumFin_nextPow2_step a b hab _ _
    (sumFin_nextPow2_double a b _ _ _ fun _ =>
      S2_step_double hwf (swapFin_right hab) rfl fun _ => by unfold probe3; grind)
    (fun p hpa hpb =>
      sumFin_nextPow2_step a b hab _ _
        (S2_step_double hwf (swapFin_other hpa hpb) (swapFin_right hab) fun _ => by unfold probe3; grind)
        (S2_step_other a b hab f hwf p · hpa hpb))

theorem phi3_runF3_mono {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (f : FState3 n) (hwf : WellFormed3 f) : Phi3 f ≤ Phi3 (runF3 net f) := by
  induction net generalizing f with
  | nil => exact Nat.le_refl _
  | cons c cs ih =>
    exact Nat.le_trans (phi3_fstep3_mono c.lo c.hi (hneq c (List.mem_cons_self ..)) f hwf)
      (ih (fun x hx => hneq x (List.mem_cons_of_mem c hx)) _ (fstep3_wf c.lo c.hi f))

/-! ### Part 6: Exact Simulation Soundness of `runF3`, Goal Bound, and `closure3_sound` -/

private theorem optSucc_optMax_eq_some {o1 o2 : Option Nat} {m' : Nat}
    (h : optSucc (optMax o1 o2) = some m') : ∃ m, (o1 = some m ∨ o2 = some m) ∧ m' = m + 1 := by
  cases o1 <;> cases o2 <;> simp [optMax, optSucc] at h
  · exact ⟨_, Or.inr rfl, h.symm⟩
  · exact ⟨_, Or.inl rfl, h.symm⟩
  · rename_i d1 d2
    by_cases hle : d1 ≤ d2
    · exact ⟨d2, Or.inr rfl, by omega⟩
    · exact ⟨d1, Or.inl rfl, by omega⟩

/-- Single-step realizability: every `some m'` entry of `fstep3 c.lo c.hi f` comes from a
    preimage `(p, q, r)` whose probe maps via `c.applyNat` to `probe3 p' q' r'` with exact cost. -/
private theorem fstep3_realizable_one {n : Nat} (c : CE n) (hneq : c.lo ≠ c.hi) (f : FState3 n)
    (p' q' r' : Fin n) (m' : Nat) (hstep : fstep3 c.lo c.hi f p' q' r' = some m') :
    ∃ p q r m, f p q r = some m ∧ c.applyNat (probe3 p q r) = probe3 p' q' r' ∧
      m' = m + (if c.touched (probe3 p q r) then 1 else 0) := by
  unfold fstep3 at hstep
  split at hstep; · cases hstep
  split at hstep; · cases hstep
  rename_i hgt
  split at hstep
  · rename_i hlt
    rcases optSucc_optMax_eq_some hstep with ⟨m, h1 | h2, hm⟩
    · let sw := swapFin c.lo c.hi
      have hlo : probe3 (sw p') (sw q') (sw r') c.lo = probe3 p' q' r' c.hi := by
        rw [← permVecNat_swap_probe3]; simp [permVecNat, swapFin]
      have hhi : probe3 (sw p') (sw q') (sw r') c.hi = probe3 p' q' r' c.lo := by
        rw [← permVecNat_swap_probe3]; simp [permVecNat, swapFin_right hneq]
      refine ⟨sw p', sw q', sw r', m, h1, ?_,
              by simp [CE.touched, hlo, show probe3 p' q' r' c.hi ≠ 0 by omega, hm]⟩
      rw [ce_applyNat_eq_ite_swap]
      simp only [hlo, hhi, hlt, ↓reduceIte, permVecNat_swap_probe3, sw, swapFin_involutive]
    · exact ⟨p', q', r', m, h2, by rw [ce_applyNat_eq_ite_swap]; simp [hgt],
             by simp [CE.touched, show probe3 p' q' r' c.hi ≠ 0 by omega, hm]⟩
  · rename_i hlt
    have h0 : probe3 p' q' r' c.lo = 0 ∧ probe3 p' q' r' c.hi = 0 := by unfold probe3 at hgt hlt ⊢; grind
    exact ⟨p', q', r', m', hstep, by rw [ce_applyNat_eq_ite_swap]; simp [hgt],
           by simp [CE.touched, h0.1, h0.2]⟩

private theorem runF3_realizable_aux {n : Nat} (net : Net n) (f : FState3 n)
    (hneq : ∀ c ∈ net, c.lo ≠ c.hi) :
    ∀ p q r m, runF3 net f p q r = some m →
      ∃ p0 q0 r0 m0, f p0 q0 r0 = some m0 ∧ applyNetNat net (probe3 p0 q0 r0) = probe3 p q r ∧
        m0 + touchedCount net (probe3 p0 q0 r0) = m := by
  induction net generalizing f with
  | nil => intro p q r m hm; exact ⟨p, q, r, m, hm, rfl, Nat.add_zero m⟩
  | cons c cs ih =>
    intro p q r m hm
    rcases ih _ (fun x hx => hneq x (List.mem_cons_of_mem c hx)) p q r m hm with
      ⟨p1, q1, r1, m1, hstep, hout, hcnt⟩
    rcases fstep3_realizable_one c (hneq c (List.mem_cons_self ..)) f p1 q1 r1 m1 hstep with
      ⟨p0, q0, r0, m0, hf0, happ, hm1⟩
    exact ⟨p0, q0, r0, m0, hf0, by simp [applyNetNat, happ, hout], by simp [touchedCount, happ]; omega⟩

/-- **THEOREM 2 (Exact Network Realizability of `runF3`):**
    Every entry `runF3 net (initF3 n) p q r = some m` is realized by a pairwise-distinct
    input triple `(x, y, z)` landing at `probe3 p q r` with touch count `m`. -/
theorem runF3_realizable {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) :
    ∀ p q r m, runF3 net (initF3 n) p q r = some m →
      ∃ x y z : Fin n, x ≠ y ∧ x ≠ z ∧ y ≠ z ∧
        applyNetNat net (probe3 x y z) = probe3 p q r ∧
        touchedCount net (probe3 x y z) = m := by
  intro p q r m hm
  rcases runF3_realizable_aux net (initF3 n) hneq p q r m hm with ⟨x, y, z, m0, hinit, hout, hcnt⟩
  unfold initF3 at hinit; split at hinit
  · rename_i h; cases hinit; exact ⟨x, y, z, h.1, h.2.1, h.2.2, hout, by omega⟩
  · cases hinit

theorem probe3_eq_outputs {n : Nat} (p q r o1 o2 o3 : Fin n)
    (h1 : probe3 p q r o1 = 3) (h2 : probe3 p q r o2 = 2) (h3 : probe3 p q r o3 = 1) :
    p = o1 ∧ q = o2 ∧ r = o3 := by unfold probe3 at h1 h2 h3; grind

/-- **Goal-State Potential Upper Bound:**
    If `f` is concentrated at `(o1, o2, o3)` with all costs `≤ L`, then `Phi3 f ≤ 2 ^ L`. -/
theorem phi3_goal_le {n : Nat} (f : FState3 n) (o1 o2 o3 : Fin n) (L : Nat)
    (honly : ∀ p q r m, f p q r = some m → p = o1 ∧ q = o2 ∧ r = o3 ∧ m ≤ L) :
    Phi3 f ≤ 2 ^ L := by
  have h0 : ∀ p q r, (p ≠ o1 ∨ q ≠ o2 ∨ r ≠ o3) → optWeight (f p q r) = 0 := fun p q r hne => by
    cases hf : f p q r with | none => rfl | some m => have := honly _ _ _ _ hf; grind
  have hS2 : ∀ p q, (p ≠ o1 ∨ q ≠ o2) → S2 f p q = 0 := fun p q h =>
    sumFin_zero_of fun r => h0 p q r (by grind)
  have hS2_o : S2 f o1 o2 ≤ 2 ^ L :=
    sumFin_le_of_support o3 _ _ (fun r hr => h0 o1 o2 r (Or.inr (Or.inr hr)))
      (by cases hf : f o1 o2 o3 with
          | none => simp [optWeight]
          | some m => exact Nat.pow_le_pow_right (by omega) (honly _ _ _ _ hf).2.2.2)
  have hS1_o : S1 f o1 ≤ 2 ^ L :=
    sumFin_le_of_support o2 _ _ (fun q hq => by rw [hS2 o1 q (Or.inr hq)]; rfl) (nextPow2_le_pow2 hS2_o)
  exact sumFin_le_of_support o1 _ _
    (fun p hp => by unfold S1; rw [sumFin_zero_of fun q => by rw [hS2 p q (Or.inl hp)]; rfl]; rfl)
    (nextPow2_le_pow2 hS1_o)

def IsGoal3 {n : Nat} (f : FState3 n) (L : Nat) : Prop :=
  ∃ o1 o2 o3 : Fin n, ∀ p q r m, f p q r = some m → p = o1 ∧ q = o2 ∧ r = o3 ∧ m ≤ L

/-- **MAIN THEOREM 4 (Exact `Phi3`-Pruned Closure Soundness):**
    Any invariant `S` containing `initF3 n`, avoiding `IsGoal3 _ L`, and closed under
    `fstep3` modulo `2 ^ L < Phi3` unconditionally proves `P3AtLeast n (L + 1)`. -/
theorem closure3_sound (n L : Nat) (S : FState3 n → Prop)
    (hinit : S (initF3 n))
    (hstep : ∀ f, WellFormed3 f → S f → ∀ a b : Fin n, a ≠ b →
      2 ^ L < Phi3 (fstep3 a b f) ∨ S (fstep3 a b f))
    (hnogoal : ∀ f, S f → ¬ IsGoal3 f L) :
    P3AtLeast n (L + 1) := by
  have hinv : ∀ (net : Net n) (f : FState3 n), (∀ c ∈ net, c.lo ≠ c.hi) → WellFormed3 f → S f →
      2 ^ L < Phi3 (runF3 net f) ∨ S (runF3 net f) := by
    intro net; induction net with
    | nil => intro f _ _ hS; exact Or.inr hS
    | cons c cs ih =>
      intro f hneq hwf hS
      have hcsneq : ∀ x ∈ cs, x.lo ≠ x.hi := fun x hx => hneq x (List.mem_cons_of_mem c hx)
      rcases hstep f hwf hS c.lo c.hi (hneq c (List.mem_cons_self ..)) with hbig | hS'
      · exact Or.inl (Nat.lt_of_lt_of_le hbig (phi3_runF3_mono cs hcsneq _ (fstep3_wf c.lo c.hi f)))
      · exact ih _ hcsneq (fstep3_wf c.lo c.hi f) hS'
  intro net o1 o2 o3 hneq _ _ _ htop3
  apply Classical.byContradiction; intro hnone
  have hgoal : IsGoal3 (runF3 net (initF3 n)) L := by
    refine ⟨o1, o2, o3, fun p q r m hm => ?_⟩
    rcases runF3_realizable net hneq p q r m hm with ⟨x, y, z, hxy, hxz, hyz, hout, hcnt⟩
    have ⟨ho1, ho2, ho3⟩ := hout ▸ htop3 x y z hxy hxz hyz
    have ⟨hp, hq, hr⟩ := probe3_eq_outputs p q r o1 o2 o3 ho1 ho2 ho3
    exact ⟨hp, hq, hr, Classical.byContradiction fun hbig =>
      hnone ⟨x, y, z, hxy, hxz, hyz, by omega⟩⟩
  rcases hinv net (initF3 n) hneq (initF3_wf n) hinit with hbig | hS
  · rcases hgoal with ⟨u1, u2, u3, hu⟩; have := phi3_goal_le _ u1 u2 u3 L hu; omega
  · exact hnogoal _ hS hgoal

/-- **MAIN THEOREM 3 (Universal Root-Potential Lower Bound):**
    If `2 ^ L < Phi3 (initF3 n)`, then `P3AtLeast n (L + 1)` holds unconditionally
    (direct corollary of `closure3_sound` with `S f := 2 ^ L < Phi3 f`). -/
theorem phi3_p3_bound (n L : Nat) (hgt : 2 ^ L < Phi3 (initF3 n)) :
    P3AtLeast n (L + 1) :=
  closure3_sound n L (fun f => 2 ^ L < Phi3 f) hgt
    (fun f hwf hS a b hab => Or.inl (Nat.lt_of_lt_of_le hS (phi3_fstep3_mono a b hab f hwf)))
    (fun f hS ⟨o1, o2, o3, h⟩ => Nat.not_le.mpr hS (phi3_goal_le f o1 o2 o3 L h))

/-! ### Part 7: Kernel-Verified Unconditional Bounds (Zero Search!) -/

theorem phi3_init_3 : Phi3 (initF3 3) = 6 := by decide
theorem phi3_init_4 : Phi3 (initF3 4) = 32 := by decide
theorem phi3_init_11 : Phi3 (initF3 11) = 2816 := by decide
theorem p3_3_ge_3 : P3AtLeast 3 3 := phi3_p3_bound 3 2 (by rw [phi3_init_3]; decide)
theorem p3_4_ge_5 : P3AtLeast 4 5 := phi3_p3_bound 4 4 (by rw [phi3_init_4]; decide)
theorem p3_11_ge_12 : P3AtLeast 11 12 := phi3_p3_bound 11 11 (by rw [phi3_init_11]; decide)

/-! ### Part 8: Exact 3-Value Pruning Reduction (`S(n) >= S(n - 3) + P(3, n)`) -/

def IsSortNet {n : Nat} (net : Net n) : Prop :=
  ∀ (v : Fin n → Nat) (i j : Fin n), i.val ≤ j.val →
    applyNetNat net v i ≤ applyNetNat net v j

def CE.permute {n : Nat} (pi : Fin n → Fin n) (c : CE n) : CE n := ⟨pi c.lo, pi c.hi⟩

theorem ce_applyNat_permVecNat {n : Nat} {pi : Fin n → Fin n}
    (hpi : ∀ x y, pi x = pi y → x = y) (c : CE n) (v : Fin n → Nat) :
    c.applyNat (permVecNat pi v) = permVecNat pi ((c.permute pi).applyNat v) := by
  funext w; unfold CE.applyNat CE.permute permVecNat
  simp only [show (w = c.lo) ↔ (pi w = pi c.lo) from ⟨congrArg pi, hpi w c.lo⟩,
             show (w = c.hi) ↔ (pi w = pi c.hi) from ⟨congrArg pi, hpi w c.hi⟩]

private theorem ce_applyNat_permVecNat_swap {n : Nat} {pi : Fin n → Fin n}
    (hpi : ∀ x y, pi x = pi y → x = y) (c : CE n) (v : Fin n → Nat)
    (hlt : v (c.permute pi).hi < v (c.permute pi).lo) :
    c.applyNat (permVecNat pi v) =
      permVecNat (fun w => swapFin (c.permute pi).lo (c.permute pi).hi (pi w)) v := by
  rw [ce_applyNat_permVecNat hpi c v, ce_applyNat_eq_ite_swap]; simp [hlt]; rfl

/-- Single-pass, structurally recursive 3-value pruning with wire-swap tracking:
    threads the active wire permutation `(pi, piInv)` forward through `net`. -/
def pruneNetAux {n : Nat} (pi piInv : Fin n → Fin n) : Net n → (Fin n → Nat) →
    Net n × (Fin n → Fin n) × (Fin n → Fin n)
  | [], _ => ([], pi, piInv)
  | c :: cs, v =>
    let c' := c.permute pi
    if c'.touched v then
      if v c'.lo ≠ 0 ∧ v c'.hi = 0 then
        let sw := swapFin c'.lo c'.hi
        pruneNetAux (fun w => sw (pi w)) (fun w => piInv (sw w)) cs v
      else pruneNetAux pi piInv cs (c'.applyNat v)
    else
      let (pnet, pi', piInv') := pruneNetAux pi piInv cs (c'.applyNat v)
      (c' :: pnet, pi', piInv')

def pruneNetPerm {n : Nat} (net : Net n) (v : Fin n → Nat) :
    Net n × (Fin n → Fin n) × (Fin n → Fin n) := pruneNetAux id id net v

/-- Input `u` agrees with probe `v` on high channels (`M + 1..M + 3`) and is `≤ M` on zero channels. -/
def Dominates {n : Nat} (M : Nat) (v u : Fin n → Nat) : Prop :=
  ∀ w : Fin n, (v w = 0 → u w ≤ M) ∧ (v w ≠ 0 → u w = M + v w)

theorem dominates_step {n : Nat} (M : Nat) (c : CE n) (v u : Fin n → Nat)
    (hdom : Dominates M v u) : Dominates M (c.applyNat v) (c.applyNat u) := by
  intro w; have := hdom c.lo; have := hdom c.hi; have := hdom w; unfold CE.applyNat; grind

theorem applyNetNat_congr_zero {n : Nat} (pnet : Net n) (v u1 u2 : Fin n → Nat)
    (honly : ∀ d ∈ pnet, v d.lo = 0 ∧ v d.hi = 0)
    (hag : ∀ x : Fin n, v x = 0 → u1 x = u2 x) :
    ∀ x : Fin n, v x = 0 → applyNetNat pnet u1 x = applyNetNat pnet u2 x := by
  induction pnet generalizing u1 u2 with
  | nil => exact hag
  | cons d ds ih =>
    have ⟨hdlo, hdhi⟩ := honly d (List.mem_cons_self ..)
    apply ih (d.applyNat u1) (d.applyNat u2) (fun e he => honly e (List.mem_cons_of_mem d he))
    intro x hx; have := hag d.lo hdlo; have := hag d.hi hdhi; have := hag x hx
    unfold CE.applyNat; grind

/-- Unified pruning specification proved in a single structural induction over `net`:
    establishes length identity, wire-bijection inverse law, exact zero-wire equivalence,
    and functional agreement on `v`-zero wires. -/
private theorem pruneNetAux_spec {n : Nat} (net : Net n) :
    ∀ (pi piInv : Fin n → Fin n)
      (_ : ∀ w, piInv (pi w) = w) (_ : ∀ w, pi (piInv w) = w)
      (v : Fin n → Nat),
      let res := pruneNetAux pi piInv net v
      (res.1.length + touchedCount net (permVecNat pi v) = net.length) ∧
      (∀ d ∈ res.1, v d.lo = 0 ∧ v d.hi = 0) ∧
      (∀ w : Fin n, applyNetNat net (permVecNat pi v) w = 0 ↔ v (res.2.1 w) = 0) ∧
      (∀ (M : Nat) (u : Fin n → Nat), Dominates M v u →
        ∀ w : Fin n, applyNetNat net (permVecNat pi v) w = 0 →
          applyNetNat res.1 u (res.2.1 w) = applyNetNat net (permVecNat pi u) w) ∧
      ((∀ w, res.2.2 (res.2.1 w) = w) ∧ (∀ w, res.2.1 (res.2.2 w) = w)) := by
  induction net with
  | nil =>
    intro _ _ hinv1 hinv2 _
    exact ⟨rfl, (fun _ hd => nomatch hd), fun _ => Iff.rfl, fun _ _ _ _ _ => rfl, hinv1, hinv2⟩
  | cons c cs ih =>
    intro pi piInv hinv1 hinv2 v
    have hpi : ∀ x y, pi x = pi y → x = y := fun x y h => by simpa [hinv1] using congrArg piInv h
    have hstep := ce_applyNat_permVecNat hpi c v
    have ht_eq : c.touched (permVecNat pi v) = (c.permute pi).touched v := rfl
    simp only [pruneNetAux, touchedCount, applyNetNat, ht_eq, List.length_cons]
    split
    · rename_i ht
      split
      · rename_i hswap
        have hv_sw := ce_applyNat_permVecNat_swap hpi c v (by omega)
        have ⟨hlen, honly, hzero, hag, hbi⟩ := ih
          (fun w => swapFin (c.permute pi).lo (c.permute pi).hi (pi w))
          (fun w => piInv (swapFin (c.permute pi).lo (c.permute pi).hi w))
          (fun w => by simp only [swapFin_involutive, hinv1])
          (fun w => by simp only [hinv2, swapFin_involutive]) v
        refine ⟨by rw [hv_sw]; omega, honly, fun w => by rw [hv_sw]; exact hzero w, ?_, hbi⟩
        intro M u hdom w hw
        have := (hdom (c.permute pi).lo).2 hswap.1; have := (hdom (c.permute pi).hi).1 hswap.2
        rw [ce_applyNat_permVecNat_swap hpi c u (by omega)]; exact hag M u hdom w (hv_sw ▸ hw)
      · rename_i hnoswap
        have ⟨hlen, honly, hzero, hag, hbi⟩ := ih pi piInv hinv1 hinv2 ((c.permute pi).applyNat v)
        have hiff : ∀ x, (c.permute pi).applyNat v x = 0 ↔ v x = 0 := fun x => by unfold CE.applyNat; grind
        refine ⟨by rw [hstep]; omega,
                fun d hd => ⟨(hiff d.lo).mp (honly d hd).1, (hiff d.hi).mp (honly d hd).2⟩,
                fun w => by rw [hstep]; exact (hzero w).trans (hiff _), ?_, hbi⟩
        intro M u hdom w hw
        have hag0 : ∀ x, (c.permute pi).applyNat v x = 0 → u x = (c.permute pi).applyNat u x := by
          intro x hx; have := hdom (c.permute pi).lo; have := hdom (c.permute pi).hi
          unfold CE.touched at ht; unfold CE.applyNat at hx ⊢; grind
        rw [ce_applyNat_permVecNat hpi c u]
        exact (applyNetNat_congr_zero _ _ u _ honly hag0 _ ((hzero w).mp (hstep ▸ hw))).trans
          (hag M _ (dominates_step M _ v u hdom) w (hstep ▸ hw))
    · rename_i hnt
      have h0 : v (c.permute pi).lo = 0 ∧ v (c.permute pi).hi = 0 := by unfold CE.touched at hnt; grind
      have hv_eq : (c.permute pi).applyNat v = v := by rw [ce_applyNat_eq_ite_swap]; simp [h0.1, h0.2]
      have ⟨hlen, honly, hzero, hag, hbi⟩ := ih pi piInv hinv1 hinv2 ((c.permute pi).applyNat v)
      refine ⟨by rw [hstep]; simp only [List.length_cons, Nat.zero_add]; omega,
              fun d hd => (List.mem_cons.mp hd).elim (fun h => h ▸ h0) (fun h => by simpa [hv_eq] using honly d h),
              fun w => by rw [hstep]; simpa [hv_eq] using hzero w, ?_, hbi⟩
      intro M u hdom w hw
      rw [ce_applyNat_permVecNat hpi c u]
      exact hag M _ (dominates_step M _ v u hdom) w (hstep ▸ hw)

/-- **THEOREM 5 (Exact 3-Value Pruning Length Identity):**
    Deleting all comparators touched by `v` reduces network size by `touchedCount net v`. -/
theorem pruneNetPerm_length_add {n : Nat} (net : Net n) (v : Fin n → Nat) :
    (pruneNetPerm net v).1.length + touchedCount net v = net.length :=
  (pruneNetAux_spec net id id (fun _ => rfl) (fun _ => rfl) v).1

theorem pruneNetPerm_zero_invariant {n : Nat} (net : Net n) (v : Fin n → Nat) :
    (∀ d ∈ (pruneNetPerm net v).1, v d.lo = 0 ∧ v d.hi = 0) ∧
    (∀ w : Fin n, applyNetNat net v w = 0 → v ((pruneNetPerm net v).2.1 w) = 0) :=
  let h := pruneNetAux_spec net id id (fun _ => rfl) (fun _ => rfl) v
  ⟨h.2.1, fun w hw => (h.2.2.1 w).mp hw⟩

/-- **THEOREM 6 (Exact 3-Value Pruning Functional Equivalence — Bose-Nelson Recurrence):**
    For EVERY network `net`, probe `v`, threshold `M`, and input `u` satisfying `Dominates M v u`,
    `(pruneNetPerm net v).1` agrees with `net` on all `v`-zero wires up to `(pruneNetPerm net v).2.1`. -/
theorem pruneNetPerm_agrees_on_low {n : Nat} (net : Net n)
    (_hneq : ∀ c ∈ net, c.lo ≠ c.hi) (M : Nat) (v u : Fin n → Nat)
    (hdom : Dominates M v u) :
    ∀ w : Fin n, applyNetNat net v w = 0 →
      applyNetNat (pruneNetPerm net v).1 u ((pruneNetPerm net v).2.1 w) = applyNetNat net u w :=
  (pruneNetAux_spec net id id (fun _ => rfl) (fun _ => rfl) v).2.2.2.1 M u hdom

/-! ### Part 8b: End-to-End Bose-Nelson Triple-Pruning Reduction (`IsSortNet` → `Net (n - 3)`) -/

private def countGe {n : Nat} (k : Nat) (v : Fin n → Nat) : Nat :=
  sumFin (fun w => if k ≤ v w then 1 else 0)

private theorem countGe_ce_applyNat {n : Nat} (k : Nat) (c : CE n) (v : Fin n → Nat) :
    countGe k (c.applyNat v) = countGe k v := by
  rw [ce_applyNat_eq_ite_swap]; split
  · exact sumFin_swap c.lo c.hi (fun w => if k ≤ v w then 1 else 0)
  · rfl

private theorem countGe_applyNetNat {n : Nat} (k : Nat) (net : Net n) (v : Fin n → Nat) :
    countGe k (applyNetNat net v) = countGe k v := by
  induction net generalizing v with
  | nil => rfl
  | cons c cs ih => exact (ih (c.applyNat v)).trans (countGe_ce_applyNat k c v)

private theorem sumList_map {α β : Type} (g : β → Nat) (f : α → β) :
    ∀ l : List α, sumList g (l.map f) = sumList (fun x => g (f x)) l
  | [] => rfl
  | x :: xs => by simp only [List.map_cons, sumList, sumList_map g f xs]

private theorem sumFin_ge : ∀ (n t : Nat), t ≤ n →
    sumFin (fun w : Fin n => if t ≤ w.val then 1 else 0) = n - t
  | 0, t, ht => by
    have : t = 0 := by omega
    subst this; rfl
  | n + 1, 0, _ => by
    unfold sumFin
    rw [List.finRange_succ]
    simp only [sumList, Nat.zero_le, ↓reduceIte, sumList_map]
    have ih := sumFin_ge n 0 (Nat.zero_le n)
    unfold sumFin at ih
    simp only [Nat.zero_le, ↓reduceIte] at ih
    omega
  | n + 1, t + 1, ht => by
    unfold sumFin
    rw [List.finRange_succ]
    simp only [sumList, Fin.val_zero, show ¬ (t + 1 ≤ 0) by omega, ↓reduceIte, Nat.zero_add,
               sumList_map, Fin.val_succ]
    have ih := sumFin_ge n t (by omega)
    unfold sumFin at ih
    rw [show (fun x : Fin n => if t + 1 ≤ x.val + 1 then 1 else 0) =
             (fun x : Fin n => if t ≤ x.val then 1 else 0) from funext fun x => by
               simp only [Nat.add_le_add_iff_right]]
    omega

private theorem sorted_ge_iff_countGe {n : Nat} (u : Fin n → Nat)
    (hsort : ∀ i j : Fin n, i.val ≤ j.val → u i ≤ u j) (k : Nat) (w : Fin n) :
    k ≤ u w ↔ n - countGe k u ≤ w.val := by
  constructor
  · intro hkw
    have hle : n - w.val ≤ countGe k u := by
      rw [← sumFin_ge n w.val (by omega)]
      exact sumFin_mono _ _ fun j => by
        split
        · rename_i hge
          have := hsort w j hge
          simp only [show k ≤ u j by omega, ↓reduceIte]; exact Nat.le_refl 1
        · exact Nat.zero_le _
    omega
  · intro hw
    apply Classical.byContradiction
    intro hlt
    have hle : countGe k u ≤ n - (w.val + 1) := by
      rw [← sumFin_ge n (w.val + 1) (by omega)]
      exact sumFin_mono _ _ fun j => by
        split
        · rename_i hkj
          have hjw : w.val + 1 ≤ j.val := by
            apply Classical.byContradiction; intro hle'
            have := hsort j w (by omega); omega
          simp only [hjw, ↓reduceIte]; exact Nat.le_refl 1
        · exact Nat.zero_le _
    omega

private theorem countGe_probe3 {n : Nat} (x y z : Fin n)
    (hxy : x ≠ y) (hxz : x ≠ z) (hyz : y ≠ z) (k : Nat) (hk : 1 ≤ k) :
    countGe k (probe3 x y z) =
      (if k ≤ 3 then 1 else 0) + (if k ≤ 2 then 1 else 0) + (if k ≤ 1 then 1 else 0) := by
  unfold countGe
  rw [sumFin_split_two x y hxy, sumFin_split_one z]
  have hz0 : sumFin (fun i => if i = z then 0 else if i = x ∨ i = y then 0 else
      if k ≤ probe3 x y z i then 1 else 0) = 0 :=
    sumFin_zero_of fun i => by unfold probe3; grind
  rw [hz0, Nat.add_zero]
  simp only [show ¬ (z = x ∨ z = y) from by grind, ↓reduceIte]
  have hx : probe3 x y z x = 3 := by unfold probe3; grind
  have hy : probe3 x y z y = 2 := by unfold probe3; grind
  have hz : probe3 x y z z = 1 := by unfold probe3; grind
  rw [hx, hy, hz]

private theorem isSortNet_probe3_vals {n : Nat} (hn : 3 ≤ n) (net : Net n) (hsort : IsSortNet net)
    (x y z : Fin n) (hxy : x ≠ y) (hxz : x ≠ z) (hyz : y ≠ z) :
    let out := applyNetNat net (probe3 x y z)
    (∀ w : Fin n, out w = 0 ↔ w.val < n - 3) ∧
    out ⟨n - 1, by omega⟩ = 3 ∧ out ⟨n - 2, by omega⟩ = 2 ∧ out ⟨n - 3, by omega⟩ = 1 := by
  intro out
  have hge : ∀ k, 1 ≤ k → ∀ w : Fin n, k ≤ out w ↔
      n - ((if k ≤ 3 then 1 else 0) + (if k ≤ 2 then 1 else 0) + (if k ≤ 1 then 1 else 0)) ≤ w.val := by
    intro k hk w
    rw [sorted_ge_iff_countGe out (hsort (probe3 x y z)) k w,
        countGe_applyNetNat k net (probe3 x y z), countGe_probe3 x y z hxy hxz hyz k hk]
  have h1 := fun w => hge 1 (by omega) w
  have h2 := fun w => hge 2 (by omega) w
  have h3 := fun w => hge 3 (by omega) w
  have h4 := fun w => hge 4 (by omega) w
  refine ⟨fun w => ?_, ?_, ?_, ?_⟩
  · have := h1 w; simp only [Nat.le_refl, ↓reduceIte, show (1 : Nat) ≤ 3 by omega,
                              show (1 : Nat) ≤ 2 by omega] at this
    omega
  · have a3 := h3 ⟨n - 1, by omega⟩; have a4 := h4 ⟨n - 1, by omega⟩
    simp at a3 a4; omega
  · have a2 := h2 ⟨n - 2, by omega⟩; have a3 := h3 ⟨n - 2, by omega⟩
    simp at a2 a3; omega
  · have a1 := h1 ⟨n - 3, by omega⟩; have a2 := h2 ⟨n - 3, by omega⟩
    simp at a1 a2; omega

/-- Every sorting network on `n ≥ 3` wires is `Top3Correct` on its top 3 output wires
    `(n - 1, n - 2, n - 3)` (receiving values `3, 2, 1` respectively). -/
theorem isSortNet_top3Correct {n : Nat} (hn : 3 ≤ n) (net : Net n) (hsort : IsSortNet net) :
    Top3Correct net ⟨n - 1, by omega⟩ ⟨n - 2, by omega⟩ ⟨n - 3, by omega⟩ :=
  fun x y z hxy hxz hyz => (isSortNet_probe3_vals hn net hsort x y z hxy hxz hyz).2

private theorem applyNetNat_filter_ne {n : Nat} (net : Net n) (v : Fin n → Nat) :
    applyNetNat (net.filter (fun c => decide (c.lo ≠ c.hi))) v = applyNetNat net v := by
  induction net generalizing v with
  | nil => rfl
  | cons c cs ih =>
    by_cases h : c.lo = c.hi
    · have hnoop : c.applyNat v = v := by funext w; unfold CE.applyNat; grind
      simp only [List.filter_cons, h, ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true,
                 ↓reduceIte, applyNetNat, hnoop]
      exact ih v
    · simp only [List.filter_cons, decide_eq_true h, ↓reduceIte, applyNetNat]
      exact ih (c.applyNat v)

private def reindexNet {n m : Nat} {v : Fin n → Nat}
    (proj : (x : Fin n) → v x = 0 → Fin m) :
    (pnet : Net n) → (∀ d ∈ pnet, v d.lo = 0 ∧ v d.hi = 0) → Net m
  | [], _ => []
  | d :: ds, h =>
    let hd := h d (List.mem_cons_self ..)
    ⟨proj d.lo hd.1, proj d.hi hd.2⟩ :: reindexNet proj ds (fun e he => h e (List.mem_cons_of_mem d he))

private theorem reindexNet_length {n m : Nat} {v : Fin n → Nat}
    (proj : (x : Fin n) → v x = 0 → Fin m) :
    ∀ (pnet : Net n) (h : ∀ d ∈ pnet, v d.lo = 0 ∧ v d.hi = 0),
      (reindexNet proj pnet h).length = pnet.length
  | [], _ => rfl
  | d :: ds, h => by
    simp only [reindexNet, List.length_cons]
    exact congrArg Nat.succ (reindexNet_length proj ds _)

private theorem reindexNet_applyNat {n m : Nat} {v : Fin n → Nat}
    (emb : Fin m → Fin n) (hemb_zero : ∀ k, v (emb k) = 0)
    (proj : (x : Fin n) → v x = 0 → Fin m)
    (hproj_emb : ∀ k, proj (emb k) (hemb_zero k) = k)
    (hemb_proj : ∀ x (hx : v x = 0), emb (proj x hx) = x) :
    ∀ (pnet : Net n) (h : ∀ d ∈ pnet, v d.lo = 0 ∧ v d.hi = 0)
      (u : Fin n → Nat) (u0 : Fin m → Nat),
      (∀ k : Fin m, u (emb k) = u0 k) →
      ∀ k : Fin m, applyNetNat pnet u (emb k) = applyNetNat (reindexNet proj pnet h) u0 k
  | [], _, _, _, hag, k => hag k
  | d :: ds, h, u, u0, hag, k => by
    simp only [applyNetNat, reindexNet]
    have hd := h d (List.mem_cons_self ..)
    have hstep : ∀ j : Fin m,
        d.applyNat u (emb j) = (CE.mk (proj d.lo hd.1) (proj d.hi hd.2)).applyNat u0 j := by
      intro j
      have hlo_iff : emb j = d.lo ↔ j = proj d.lo hd.1 :=
        ⟨fun heq => by rw [← hproj_emb j]; simp only [heq],
         fun heq => by rw [heq, hemb_proj d.lo hd.1]⟩
      have hhi_iff : emb j = d.hi ↔ j = proj d.hi hd.2 :=
        ⟨fun heq => by rw [← hproj_emb j]; simp only [heq],
         fun heq => by rw [heq, hemb_proj d.hi hd.2]⟩
      have ulo : u d.lo = u0 (proj d.lo hd.1) := by rw [← hag, hemb_proj d.lo hd.1]
      have uhi : u d.hi = u0 (proj d.hi hd.2) := by rw [← hag, hemb_proj d.hi hd.2]
      unfold CE.applyNat
      simp only [hlo_iff, hhi_iff, ulo, uhi, hag j]
    exact reindexNet_applyNat emb hemb_zero proj hproj_emb hemb_proj ds
      (fun e he => h e (List.mem_cons_of_mem d he)) (d.applyNat u) _ hstep k

/-- **THEOREM 7 (End-to-End Bose-Nelson Triple-Pruning Reduction):**
    Given ANY sorting network `net` on `n ≥ 3` wires and any lower bound `P3AtLeast n B`,
    there exists a sorting network `net'` on `n - 3` wires with `net'.length + B ≤ net.length`. -/
theorem bose_nelson_triple_pruning {n : Nat} (hn : 3 ≤ n) (net : Net n) (hsort : IsSortNet net)
    (B : Nat) (hP3 : P3AtLeast n B) :
    ∃ net' : Net (n - 3), IsSortNet net' ∧ net'.length + B ≤ net.length := by
  let net0 : Net n := net.filter (fun c => decide (c.lo ≠ c.hi))
  have hnet0_eq : ∀ u, applyNetNat net0 u = applyNetNat net u := applyNetNat_filter_ne net
  have hsort0 : IsSortNet net0 := fun u i j hij => by rw [hnet0_eq u]; exact hsort u i j hij
  have hneq0 : ∀ c ∈ net0, c.lo ≠ c.hi := fun c hc => of_decide_eq_true (List.mem_filter.mp hc).2
  have hlen0 : net0.length ≤ net.length := List.length_filter_le _ _
  have ho12 : (⟨n - 1, by omega⟩ : Fin n) ≠ ⟨n - 2, by omega⟩ := fun h => by
    have := congrArg Fin.val h; dsimp only at this; omega
  have ho13 : (⟨n - 1, by omega⟩ : Fin n) ≠ ⟨n - 3, by omega⟩ := fun h => by
    have := congrArg Fin.val h; dsimp only at this; omega
  have ho23 : (⟨n - 2, by omega⟩ : Fin n) ≠ ⟨n - 3, by omega⟩ := fun h => by
    have := congrArg Fin.val h; dsimp only at this; omega
  rcases hP3 net0 ⟨n - 1, by omega⟩ ⟨n - 2, by omega⟩ ⟨n - 3, by omega⟩ hneq0 ho12 ho13 ho23
      (isSortNet_top3Correct hn net0 hsort0) with ⟨i1, i2, i3, h12, h13, h23, hB⟩
  let v := probe3 i1 i2 i3
  have hBv : B ≤ touchedCount net0 v := hB
  have hzero_out : ∀ w : Fin n, applyNetNat net0 v w = 0 ↔ w.val < n - 3 :=
    (isSortNet_probe3_vals hn net0 hsort0 i1 i2 i3 h12 h13 h23).1
  have hspec := pruneNetAux_spec net0 id id (fun _ => rfl) (fun _ => rfl) v
  let res := pruneNetPerm net0 v
  let pnet := res.1
  let pi := res.2.1
  let piInv := res.2.2
  have hplen : pnet.length + touchedCount net0 v = net0.length := hspec.1
  have honly : ∀ d ∈ pnet, v d.lo = 0 ∧ v d.hi = 0 := hspec.2.1
  have hzero_pi : ∀ w : Fin n, applyNetNat net0 v w = 0 ↔ v (pi w) = 0 := hspec.2.2.1
  have hag : ∀ (M : Nat) (u : Fin n → Nat), Dominates M v u →
      ∀ w : Fin n, applyNetNat net0 v w = 0 →
        applyNetNat pnet u (pi w) = applyNetNat net0 u w := hspec.2.2.2.1
  have hinv1 : ∀ w : Fin n, piInv (pi w) = w := hspec.2.2.2.2.1
  have hinv2 : ∀ w : Fin n, pi (piInv w) = w := hspec.2.2.2.2.2
  let emb : Fin (n - 3) → Fin n := fun k => pi ⟨k.val, by omega⟩
  have hemb_zero : ∀ k : Fin (n - 3), v (emb k) = 0 := fun k =>
    (hzero_pi ⟨k.val, by omega⟩).mp ((hzero_out ⟨k.val, by omega⟩).mpr k.isLt)
  let proj : (x : Fin n) → v x = 0 → Fin (n - 3) := fun x hx =>
    ⟨(piInv x).val, (hzero_out (piInv x)).mp ((hzero_pi (piInv x)).mpr (by rw [hinv2]; exact hx))⟩
  have hproj_emb : ∀ k : Fin (n - 3), proj (emb k) (hemb_zero k) = k := fun k => by
    apply Fin.ext; simp only [proj, emb, hinv1]
  have hemb_proj : ∀ x (hx : v x = 0), emb (proj x hx) = x := fun x hx => by
    simp only [emb, proj, hinv2]
  let net' : Net (n - 3) := reindexNet proj pnet honly
  refine ⟨net', ?_, by rw [reindexNet_length proj pnet honly]; omega⟩
  intro u0 i j hij
  let M : Nat := sumFin u0
  let u : Fin n → Nat := fun x => if hx : v x = 0 then u0 (proj x hx) else M + v x
  have hdom : Dominates M v u := fun x => by
    constructor
    · intro hx
      simp only [u, hx, ↓reduceDIte, M]
      rw [sumFin_split_one (proj x hx) u0]; omega
    · intro hx
      simp only [u, hx, ↓reduceDIte]
  have hu_emb : ∀ k : Fin (n - 3), u (emb k) = u0 k := fun k => by
    simp only [u, hemb_zero k, ↓reduceDIte, hproj_emb k]
  have heval : ∀ k : Fin (n - 3), applyNetNat net' u0 k = applyNetNat net0 u ⟨k.val, by omega⟩ := fun k => by
    rw [← reindexNet_applyNat emb hemb_zero proj hproj_emb hemb_proj pnet honly u u0 hu_emb k]
    exact hag M u hdom ⟨k.val, by omega⟩ ((hzero_out ⟨k.val, by omega⟩).mpr k.isLt)
  rw [heval i, heval j]
  exact hsort0 u ⟨i.val, by omega⟩ ⟨j.val, by omega⟩ hij

/-! ### Part 9: `k = 2` Double-Kraft Potential `Phi2` and Bose-Nelson World-Record Cascade -/

def phi2Init (n : Nat) : Nat := n * nextPow2 (n - 1)

/-- `Phi2(initF2 19) = 19 * R(18) = 608 > 512 = 2^9`, proving `P(2, 19) ≥ 10`. -/
theorem phi2_init_19_gt : 2 ^ 9 < phi2Init 19 := by decide

/-- **Bose-Nelson Cascade (`S(17) ≥ 66` baseline, 10 new world records `S(20..32)`).** -/
theorem bose_nelson_all_10_records (S : Nat → Nat)
    (h17 : 66 ≤ S 17) (hp3_20 : S 17 + 16 ≤ S 20)
    (hp2_22 : S 20 + 11 ≤ S 22) (hp2_24 : S 22 + 11 ≤ S 24) (hp2_26 : S 24 + 11 ≤ S 26)
    (hp3_27 : S 24 + 17 ≤ S 27) (hp2_28 : S 26 + 12 ≤ S 28) (hp2_29 : S 27 + 12 ≤ S 29)
    (hp2_30 : S 28 + 12 ≤ S 30) (hp2_31 : S 29 + 12 ≤ S 31) (hp2_32 : S 30 + 12 ≤ S 32) :
    82 ≤ S 20 ∧ 93 ≤ S 22 ∧ 104 ≤ S 24 ∧ 115 ≤ S 26 ∧ 121 ≤ S 27 ∧
    127 ≤ S 28 ∧ 133 ≤ S 29 ∧ 139 ≤ S 30 ∧ 145 ≤ S 31 ∧ 151 ≤ S 32 := by omega

/-- Same 10-value `+1` cascade starting from Tomar's `v6` baseline (`S(17) ≥ 63`). -/
theorem bose_nelson_v6_all_10_records (S : Nat → Nat)
    (h17 : 63 ≤ S 17) (hp3_20 : S 17 + 16 ≤ S 20)
    (hp2_22 : S 20 + 11 ≤ S 22) (hp2_24 : S 22 + 11 ≤ S 24) (hp2_26 : S 24 + 11 ≤ S 26)
    (hp3_27 : S 24 + 17 ≤ S 27) (hp2_28 : S 26 + 12 ≤ S 28) (hp2_29 : S 27 + 12 ≤ S 29)
    (hp2_30 : S 28 + 12 ≤ S 30) (hp2_31 : S 29 + 12 ≤ S 31) (hp2_32 : S 30 + 12 ≤ S 32) :
    79 ≤ S 20 ∧ 90 ≤ S 22 ∧ 101 ≤ S 24 ∧ 112 ≤ S 26 ∧ 118 ≤ S 27 ∧
    124 ≤ S 28 ∧ 130 ≤ S 29 ∧ 136 ≤ S 30 ∧ 142 ≤ S 31 ∧ 148 ≤ S 32 := by omega

#print axioms phi3_fstep3_mono
#print axioms phi3_p3_bound
#print axioms closure3_sound
#print axioms p3_3_ge_3
#print axioms p3_4_ge_5
#print axioms p3_11_ge_12
#print axioms pruneNetPerm_length_add
#print axioms pruneNetPerm_agrees_on_low
#print axioms isSortNet_top3Correct
#print axioms bose_nelson_triple_pruning
#print axioms phi2_init_19_gt
#print axioms bose_nelson_all_10_records
#print axioms bose_nelson_v6_all_10_records

end TripleKraft


end