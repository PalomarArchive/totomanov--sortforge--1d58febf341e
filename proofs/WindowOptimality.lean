module

/-
  Machine-checked Lean 4 formalization of the Three Structural Theorems of Pillar 5
  (Window-Forge: Precondition-Aware 1D, 2D, 3D & Joint Multi-Pixel Sliding-Window Medians):
    1. Wire-Conservation Law of Half-CEs (`wire_conservation_law`, `pruned_eval_eq_full_eval`,
       `ops_2D_3x3_of_L_ge_10`)
    2. Value-Multiplicity Conservation & Fan-Out-1 Joint Overlapping Median Impossibility
       (`joint_overlapping_median_impossible`, `joint2_3x3_impossible`)
    3. Read-Once `MergeMed(S+1, S)` Soundness & Exact `2S` Arbitrary-Fanout DAG Optimality
       (`readOnceMed_correct`, `readOnceMergeMedNet_correct`, `readOnceMergeMedNet_pruned_exact`,
        `binary_dag_lower_bound`, `mergeMed_dag_lower_bound`)
  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace WindowOptimality

/-! ### Part 1: Finite Counting Utilities & Comparator Networks -/

def countTrue {n : Nat} (p : Fin n → Bool) : Nat := (List.finRange n).countP p

/-- Single-point update law for `countP` on any `Nodup` list. -/
private theorem countP_update {α : Type} [DecidableEq α] :
    ∀ (l : List α), l.Nodup → ∀ (p : α → Bool) (a : α), a ∈ l → ∀ (b : Bool),
      l.countP (fun x => if x = a then b else p x) + (if p a then 1 else 0) =
      l.countP p + (if b then 1 else 0)
  | [], _, _, _, h, _ => by cases h
  | x :: xs, hnd, p, a, ha, b => by
    rw [List.nodup_cons] at hnd; simp only [List.countP_cons]
    if hxa : x = a then
      subst hxa
      rw [List.countP_congr (p := fun y => if y = x then b else p y) (q := p) fun y hy => by
        simp [show y ≠ x from fun h => hnd.1 (h ▸ hy)]]; simp; omega
    else
      have := countP_update xs hnd.2 p a ((List.mem_cons.mp ha).elim (fun h => absurd h.symm hxa) id) b
      simp [hxa]; omega

private theorem countTrue_update {n : Nat} (p : Fin n → Bool) (a : Fin n) (b : Bool) :
    countTrue (fun w => if w = a then b else p w) + (if p a then 1 else 0) =
    countTrue p + (if b then 1 else 0) :=
  countP_update (List.finRange n) (List.nodup_finRange n) p a (List.mem_finRange a) b

/-- Two-point update law for `countTrue` on distinct wires `a ≠ b`. -/
private theorem countTrue_update_two {n : Nat} (p : Fin n → Bool) {a b : Fin n} (hab : a ≠ b) (ba bb : Bool) :
    countTrue (fun w => if w = a then ba else if w = b then bb else p w) + (if p a then 1 else 0) + (if p b then 1 else 0) =
    countTrue p + (if ba then 1 else 0) + (if bb then 1 else 0) := by
  have h1 := countTrue_update (fun w => if w = b then bb else p w) a ba
  have h2 := countTrue_update p b bb; simp only [hab, ↓reduceIte] at h1; omega

structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

def CE.applyBool {n : Nat} (c : CE n) (v : Fin n → Bool) (w : Fin n) : Bool :=
  if w = c.lo then v c.lo && v c.hi else if w = c.hi then v c.lo || v c.hi else v w
def applyNetBool {n : Nat} : List (CE n) → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v | c :: cs, v => applyNetBool cs (c.applyBool v)
def CE.applyNat {n : Nat} (c : CE n) (v : Fin n → Nat) (w : Fin n) : Nat :=
  if w = c.lo then min (v c.lo) (v c.hi) else if w = c.hi then max (v c.lo) (v c.hi) else v w
def applyNetNat {n : Nat} : List (CE n) → (Fin n → Nat) → (Fin n → Nat)
  | [], v => v | c :: cs, v => applyNetNat cs (c.applyNat v)

/-! ### Part 2: Theorem 1 — Wire-Conservation Law of Half-CEs -/

inductive OpKind where | dead | minOnly | maxOnly | full deriving DecidableEq, Repr

def applyKindBool {n : Nat} (c : CE n) : OpKind → (Fin n → Bool) → (Fin n → Bool)
  | .dead, v => v
  | .minOnly, v => fun w => if w = c.lo then v c.lo && v c.hi else v w
  | .maxOnly, v => fun w => if w = c.hi then v c.lo || v c.hi else v w
  | .full, v => c.applyBool v

def backwardStep {n : Nat} (c : CE n) (live : Fin n → Bool) : OpKind × (Fin n → Bool) :=
  match live c.lo, live c.hi with
  | false, false => (.dead, live)
  | true, false => (.minOnly, fun w => if w = c.hi then true else live w)
  | false, true => (.maxOnly, fun w => if w = c.lo then true else live w)
  | true, true => (.full, live)

def analyzeBackward {n : Nat} : List (CE n) → (Fin n → Bool) → List (CE n × OpKind) × (Fin n → Bool)
  | [], liveOut => ([], liveOut)
  | c :: cs, liveOut =>
    let (rest, la) := analyzeBackward cs liveOut; let (k, lb) := backwardStep c la; ((c, k) :: rest, lb)

def countFull {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .full) :: r => 1 + countFull r | _ :: r => countFull r
def countHalf {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .minOnly) :: r => 1 + countHalf r | (_, .maxOnly) :: r => 1 + countHalf r | _ :: r => countHalf r
def countLiveCEs {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .dead) :: r => countLiveCEs r | _ :: r => 1 + countLiveCEs r
def totalOps {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .dead) :: r => totalOps r | (_, .full) :: r => 2 + totalOps r | _ :: r => 1 + totalOps r
def applyTaggedBool {n : Nat} : List (CE n × OpKind) → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v | (c, k) :: r, v => applyTaggedBool r (applyKindBool c k v)

/-- **LANDMARK THEOREM 1A (Wire-Conservation Law of Half-CEs):** -/
theorem wire_conservation_law {n : Nat} (net : List (CE n))
    (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (liveOut : Fin n → Bool) :
    let res := analyzeBackward net liveOut; let tagged := res.1
    let N_used := countTrue res.2; let O_cnt := countTrue liveOut
    let F := countFull tagged; let H := countHalf tagged
    let L := countLiveCEs tagged; let ops := totalOps tagged
    O_cnt ≤ N_used ∧ H = N_used - O_cnt ∧ L = F + H ∧
    ops = 2 * F + H ∧ ops = 2 * L - (N_used - O_cnt) := by
  induction net with
  | nil => simp [analyzeBackward, countFull, countHalf, countLiveCEs, totalOps]
  | cons c cs ih =>
    have hcs := ih fun x hx => hneq x (List.mem_cons_of_mem c hx)
    dsimp only at hcs ⊢; simp only [analyzeBackward]
    cases hlo : (analyzeBackward cs liveOut).2 c.lo <;> cases hhi : (analyzeBackward cs liveOut).2 c.hi <;>
      simp only [backwardStep, hlo, hhi, countFull, countHalf, countLiveCEs, totalOps]
    · omega
    · have := countTrue_update (analyzeBackward cs liveOut).2 c.lo true
      simp only [hlo, Bool.false_eq_true, ↓reduceIte] at this; omega
    · have := countTrue_update (analyzeBackward cs liveOut).2 c.hi true
      simp only [hhi, Bool.false_eq_true, ↓reduceIte] at this; omega
    · omega

/-- **LANDMARK THEOREM 1B (Soundness of Dead-Output Half-CE Pruning):** -/
theorem pruned_eval_eq_full_eval {n : Nat} (net : List (CE n)) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (liveOut : Fin n → Bool) (v : Fin n → Bool) :
    ∀ w : Fin n, liveOut w = true →
      applyTaggedBool (analyzeBackward net liveOut).1 v w = applyNetBool net v w := by
  suffices ∀ (u1 u2 : Fin n → Bool), (∀ w, (analyzeBackward net liveOut).2 w = true → u1 w = u2 w) →
      ∀ w, liveOut w = true → applyTaggedBool (analyzeBackward net liveOut).1 u1 w = applyNetBool net u2 w from
    this v v fun _ _ => rfl
  induction net with
  | nil => exact fun _ _ h w hw => h w hw
  | cons c cs ih =>
    intro u1 u2 hagree w hw; simp only [analyzeBackward, applyTaggedBool, applyNetBool]
    apply ih (fun x hx => hneq x (List.mem_cons_of_mem c hx)) _ _ _ w hw
    intro z hz; simp only [analyzeBackward] at hagree; unfold backwardStep at hagree ⊢
    have h1 := hagree c.lo; have h2 := hagree c.hi; have h3 := hagree z
    have hc := hneq c (List.mem_cons_self ..)
    cases hlo : (analyzeBackward cs liveOut).2 c.lo <;> cases hhi : (analyzeBackward cs liveOut).2 c.hi <;>
      simp only [hlo, hhi, applyKindBool, CE.applyBool] at h1 h2 h3 ⊢ <;>
      by_cases hz1 : z = c.lo <;> by_cases hz2 : z = c.hi <;> simp_all

/-- Immediate Corollary (`2D_3x3` exact ops bound): `N_used = 9, |O| = 1, L ≥ 10 → ops ≥ 12`. -/
theorem ops_2D_3x3_of_L_ge_10 {n : Nat} (net : List (CE n))
    (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (liveOut : Fin n → Bool)
    (hN : countTrue (analyzeBackward net liveOut).2 = 9) (hO : countTrue liveOut = 1)
    (hL : 10 ≤ countLiveCEs (analyzeBackward net liveOut).1) :
    12 ≤ totalOps (analyzeBackward net liveOut).1 := by
  have hlaw := wire_conservation_law net hneq liveOut; dsimp only at hlaw; omega

/-! ### Part 3: Theorem 2 — Value-Multiplicity Conservation & Joint Overlapping Median Impossibility -/

def countVal {n : Nat} (v : Fin n → Nat) (x : Nat) : Nat := countTrue fun w => decide (v w = x)

theorem ce_countVal_eq {n : Nat} (c : CE n) (hneq : c.lo ≠ c.hi) (v : Fin n → Nat) (x : Nat) :
    countVal (c.applyNat v) x = countVal v x := by
  have heq : countVal (c.applyNat v) x = countTrue (fun w =>
      if w = c.lo then decide (min (v c.lo) (v c.hi) = x)
      else if w = c.hi then decide (max (v c.lo) (v c.hi) = x) else decide (v w = x)) :=
    List.countP_congr fun w _ => by
      dsimp only [CE.applyNat]; by_cases h1 : w = c.lo <;> by_cases h2 : w = c.hi <;> simp [h1, h2, hneq.symm]
  have h2 := countTrue_update_two (fun w => decide (v w = x)) hneq
    (decide (min (v c.lo) (v c.hi) = x)) (decide (max (v c.lo) (v c.hi) = x))
  rw [heq]; unfold countVal
  by_cases hle : v c.lo ≤ v c.hi
  · rw [Nat.min_eq_left hle, Nat.max_eq_right hle] at h2 ⊢; omega
  · rw [Nat.min_eq_right (by omega), Nat.max_eq_left (by omega)] at h2 ⊢; omega

theorem netNat_countVal_eq {n : Nat} : ∀ (net : List (CE n)), (∀ c ∈ net, c.lo ≠ c.hi) →
    ∀ (v : Fin n → Nat) (x : Nat), countVal (applyNetNat net v) x = countVal v x
  | [], _, _, _ => rfl
  | c :: cs, hneq, v, x => by
    rw [applyNetNat, netNat_countVal_eq cs (fun y hy => hneq y (List.mem_cons_of_mem c hy))]
    exact ce_countVal_eq c (hneq c (List.mem_cons_self ..)) v x

theorem countVal_ge_two_of_two_wires {n : Nat} (out : Fin n → Nat) (o0 o1 : Fin n)
    (hdiff : o0 ≠ o1) (x : Nat) (h0 : out o0 = x) (h1 : out o1 = x) : 2 ≤ countVal out x := by
  have h := countTrue_update_two (fun w => decide (out w = x)) hdiff false false
  simp only [h0, h1, decide_true, Bool.false_eq_true, ↓reduceIte] at h; unfold countVal; omega

def IsWindowMedian {n : Nat} (W : List (Fin n)) (v : Fin n → Nat) (x : Nat) : Prop :=
  (∃ w ∈ W, v w = x) ∧ W.countP (fun w => decide (v w < x)) ≤ W.length / 2 ∧
  W.countP (fun w => decide (x < v w)) ≤ W.length / 2

private theorem list_cover_countP {α : Type} (p q : α → Bool) :
    ∀ (l : List α), (∀ w ∈ l, p w = true ∨ q w = true) → l.length ≤ l.countP p + l.countP q
  | [], _ => Nat.le_refl 0
  | a :: as, hcov => by
    have ha := hcov a (List.mem_cons_self ..)
    have ih := list_cover_countP p q as fun w hw => hcov w (List.mem_cons_of_mem a hw)
    simp only [List.length_cons, List.countP_cons]; cases hp : p a <;> cases hq : q a <;> simp_all <;> omega

theorem isWindowMedian_unique {n : Nat} (W : List (Fin n)) (k : Nat) (hlen : W.length = 2 * k + 1)
    (v : Fin n → Nat) (x y : Nat) (hx : IsWindowMedian W v x) (hy : IsWindowMedian W v y) : x = y := by
  have hnotlt (a b : Nat) (ha : IsWindowMedian W v a) (hb : IsWindowMedian W v b) (hlt : a < b) : False := by
    have := list_cover_countP (fun w => decide (v w < b)) (fun w => decide (a < v w)) W fun w _ =>
      if h : v w < b then Or.inl (decide_eq_true h) else Or.inr (decide_eq_true (by omega))
    rcases ha with ⟨_, _, _⟩; rcases hb with ⟨_, _, _⟩; omega
  exact Nat.le_antisymm (Nat.le_of_not_lt (hnotlt y x hy hx)) (Nat.le_of_not_lt (hnotlt x y hx hy))

/-- **LANDMARK THEOREM 2A (General Fan-Out-1 Joint Overlapping Median Impossibility):** -/
theorem joint_overlapping_median_impossible {n : Nat}
    (Pre : (Fin n → Nat) → Prop) (W0 W1 : List (Fin n)) (k0 k1 : Nat)
    (hlen0 : W0.length = 2 * k0 + 1) (hlen1 : W1.length = 2 * k1 + 1)
    (vStar : Fin n → Nat) (xStar : Nat) (hPre : Pre vStar) (hmult : countVal vStar xStar = 1)
    (hmed0 : IsWindowMedian W0 vStar xStar) (hmed1 : IsWindowMedian W1 vStar xStar)
    (net : List (CE n)) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (o0 o1 : Fin n) (hdiff : o0 ≠ o1) :
    ¬ (∀ v, Pre v →
        IsWindowMedian W0 v (applyNetNat net v o0) ∧ IsWindowMedian W1 v (applyNetNat net v o1)) := by
  intro hsol; have ⟨ho0, ho1⟩ := hsol vStar hPre
  have hge2 := countVal_ge_two_of_two_wires (applyNetNat net vStar) o0 o1 hdiff xStar
    (isWindowMedian_unique W0 k0 hlen0 vStar _ xStar ho0 hmed0)
    (isWindowMedian_unique W1 k1 hlen1 vStar _ xStar ho1 hmed1)
  rw [netNat_countVal_eq net hneq vStar xStar] at hge2; omega

def Joint2_3x3_Pre (v : Fin 12 → Nat) : Prop :=
  (v 0 ≤ v 1 ∧ v 1 ≤ v 2) ∧ (v 3 ≤ v 4 ∧ v 4 ≤ v 5) ∧
  (v 6 ≤ v 7 ∧ v 7 ≤ v 8) ∧ (v 9 ≤ v 10 ∧ v 10 ≤ v 11)
def joint2_W0 : List (Fin 12) := [0, 1, 2, 3, 4, 5, 6, 7, 8]
def joint2_W1 : List (Fin 12) := [3, 4, 5, 6, 7, 8, 9, 10, 11]
def joint2_witness : Fin 12 → Nat
  | ⟨0, _⟩ => 0 | ⟨1, _⟩ => 1 | ⟨2, _⟩ => 10 | ⟨3, _⟩ => 2 | ⟨4, _⟩ => 6 | ⟨5, _⟩ => 11
  | ⟨6, _⟩ => 3 | ⟨7, _⟩ => 12 | ⟨8, _⟩ => 13 | ⟨9, _⟩ => 4 | ⟨10, _⟩ => 5 | ⟨11, _⟩ => 14

/-- **LANDMARK THEOREM 2B (`Joint2_3x3` Unconditional Fan-Out-1 Impossibility):** -/
theorem joint2_3x3_impossible (net : List (CE 12)) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (o0 o1 : Fin 12) (hdiff : o0 ≠ o1) :
    ¬ (∀ v, Joint2_3x3_Pre v →
        IsWindowMedian joint2_W0 v (applyNetNat net v o0) ∧
        IsWindowMedian joint2_W1 v (applyNetNat net v o1)) :=
  joint_overlapping_median_impossible Joint2_3x3_Pre joint2_W0 joint2_W1 4 4 rfl rfl
    joint2_witness 6 (by unfold Joint2_3x3_Pre joint2_witness; decide) (by decide)
    ⟨⟨4, by decide, rfl⟩, by decide, by decide⟩
    ⟨⟨4, by decide, rfl⟩, by decide, by decide⟩ net hneq o0 o1 hdiff

/-! ### Part 4: Theorem 3 — Read-Once `MergeMed(S+1, S)` Soundness & Pruned Exactness -/

theorem lt_succ_of_fin {S : Nat} (i : Fin S) : i.val < S + 1 :=
  Nat.lt_succ_of_lt i.isLt

theorem rev_idx_lt {S : Nat} (i : Fin S) : S - 1 - i.val < S :=
  Nat.lt_of_le_of_lt (Nat.sub_le (S - 1) i.val)
    (Nat.sub_lt (Nat.lt_of_le_of_lt (Nat.zero_le i.val) i.isLt) (Nat.succ_pos 0))

theorem lt_two_mul_succ {S : Nat} (r : Fin S) : r.val < 2 * S + 1 :=
  Nat.lt_succ_of_lt (Nat.lt_of_lt_of_le r.isLt (Nat.le_mul_of_pos_left S (Nat.succ_pos 1)))

theorem sub_lt_two_mul_succ {S : Nat} (r : Fin S) : 2 * S - r.val < 2 * S + 1 :=
  Nat.lt_succ_of_le (Nat.sub_le (2 * S) r.val)

theorem self_lt_two_mul_succ (S : Nat) : S < 2 * S + 1 :=
  Nat.lt_succ_of_le (Nat.le_mul_of_pos_left S (Nat.succ_pos 1))

theorem succ_fin_lt_two_mul_succ {S : Nat} (i : Fin (S + 1)) : i.val < 2 * S + 1 :=
  Nat.lt_of_lt_of_le i.isLt (Nat.succ_le_succ (Nat.le_mul_of_pos_left S (Nat.succ_pos 1)))

theorem hi_fin_lt_two_mul_succ {S : Nat} (j : Fin S) : S + 1 + j.val < 2 * S + 1 :=
  (Nat.two_mul S).symm ▸ Nat.add_right_comm S j.val 1 ▸ Nat.succ_lt_succ (Nat.add_lt_add_left j.isLt S)

def IsSortedRun {n : Nat} (z : Nat) (v : Fin n → Bool) : Prop := z ≤ n ∧ ∀ i : Fin n, v i = decide (z ≤ i.val)
def readOnceMed (S : Nat) (c : Fin (S + 1) → Bool) (a : Fin S → Bool) : Bool :=
  c ⟨S, Nat.lt_succ_self S⟩ && (List.finRange S).all fun i => c ⟨i.val, lt_succ_of_fin i⟩ || a ⟨S - 1 - i.val, rev_idx_lt i⟩

/-- **LANDMARK THEOREM 3A (Read-Once `MergeMed(S+1, S)` Universal Soundness):** -/
theorem readOnceMed_correct (S zc za : Nat) (_hS : 1 ≤ S)
    (c : Fin (S + 1) → Bool) (a : Fin S → Bool) (hc : IsSortedRun zc c) (ha : IsSortedRun za a) :
    readOnceMed S c a = decide (zc + za ≤ S) := by
  apply Bool.eq_iff_iff.mpr
  simp only [readOnceMed, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq]
  rcases hc with ⟨hzc_le, hc_eq⟩; rcases ha with ⟨hza_le, ha_eq⟩
  constructor
  · intro ⟨hlast, hall⟩
    have hzc_S : zc ≤ S := by simpa [hc_eq] using hlast
    if hzc0 : zc = 0 then omega
    else have h := hall ⟨zc - 1, by omega⟩; simp only [hc_eq, ha_eq, Bool.or_eq_true, decide_eq_true_eq] at h; omega
  · intro hsum
    exact ⟨by simp only [hc_eq, decide_eq_true_eq]; omega, fun i => by
      simp only [hc_eq, ha_eq, Bool.or_eq_true, decide_eq_true_eq]; omega⟩

def stage0PairMax (S : Nat) : List (CE (2 * S + 1)) :=
  (List.finRange S).map fun r => ⟨⟨r.val, lt_two_mul_succ r⟩, ⟨2 * S - r.val, sub_lt_two_mul_succ r⟩⟩
def stage1MinReduce (S : Nat) : List (CE (2 * S + 1)) :=
  (List.finRange S).map fun r => ⟨⟨S, self_lt_two_mul_succ S⟩, ⟨2 * S - r.val, sub_lt_two_mul_succ r⟩⟩
def readOnceMergeMedNet (S : Nat) : List (CE (2 * S + 1)) := stage0PairMax S ++ stage1MinReduce S

private theorem applyNetBool_append {n : Nat} : ∀ (n1 n2 : List (CE n)) (u : Fin n → Bool),
    applyNetBool (n1 ++ n2) u = applyNetBool n2 (applyNetBool n1 u)
  | [], _, _ => rfl | _ :: gs, n2, _ => applyNetBool_append gs n2 _

private theorem apply_pairMax (S : Nat) : ∀ (l : List (Fin S)), l.Nodup →
    ∀ (v : Fin (2 * S + 1) → Bool),
      let u := applyNetBool (l.map fun r => ⟨⟨r.val, by omega⟩, ⟨2 * S - r.val, by omega⟩⟩) v
      u ⟨S, by omega⟩ = v ⟨S, by omega⟩ ∧
      ∀ r : Fin S, u ⟨2 * S - r.val, by omega⟩ =
        if r ∈ l then (v ⟨r.val, by omega⟩ || v ⟨2 * S - r.val, by omega⟩) else v ⟨2 * S - r.val, by omega⟩
  | [], _, _ => ⟨rfl, fun _ => rfl⟩
  | a :: as, hnd, v => by
    rw [List.nodup_cons] at hnd
    have ⟨hS, hhi⟩ := apply_pairMax S as hnd.2 ((CE.mk ⟨a.val, by omega⟩ ⟨2 * S - a.val, by omega⟩).applyBool v)
    refine ⟨by simpa [applyNetBool, CE.applyBool, Fin.ext_iff, show S ≠ a.val by omega,
      show S ≠ 2 * S - a.val by omega] using hS, fun r => ?_⟩
    simp only [List.map_cons, applyNetBool, List.mem_cons, hhi r, CE.applyBool, Fin.ext_iff]
    if hra : r = a then subst hra; simp [hnd.1, show 2 * S - r.val ≠ r.val by omega]
    else
      have : r.val ≠ a.val := fun h => hra (Fin.ext h)
      simp [this, show r.val ≠ 2 * S - a.val by omega,
        show 2 * S - r.val ≠ a.val by omega, show 2 * S - r.val ≠ 2 * S - a.val by omega]

private theorem apply_minReduce (S : Nat) : ∀ (l : List (Fin S)), l.Nodup →
    ∀ (v : Fin (2 * S + 1) → Bool),
      applyNetBool (l.map fun r => ⟨⟨S, by omega⟩, ⟨2 * S - r.val, by omega⟩⟩) v ⟨S, by omega⟩ = true ↔
        v ⟨S, by omega⟩ = true ∧ ∀ r ∈ l, v ⟨2 * S - r.val, by omega⟩ = true
  | [], _, _ => by simp [applyNetBool]
  | a :: as, hnd, v => by
    rw [List.nodup_cons] at hnd
    simp only [List.map_cons, applyNetBool, apply_minReduce S as hnd.2, CE.applyBool, Fin.ext_iff,
      ↓reduceIte, Bool.and_eq_true, List.mem_cons]
    have hother (r : Fin S) (hr : r ∈ as) :
        (if 2 * S - r.val = S then v ⟨S, by omega⟩ && v ⟨2 * S - a.val, by omega⟩
         else if 2 * S - r.val = 2 * S - a.val then v ⟨S, by omega⟩ || v ⟨2 * S - a.val, by omega⟩
         else v ⟨2 * S - r.val, by omega⟩) = v ⟨2 * S - r.val, by omega⟩ := by
      have : r.val ≠ a.val := fun h => hnd.1 (Fin.ext h ▸ hr)
      simp [show 2 * S - r.val ≠ S by omega, show 2 * S - r.val ≠ 2 * S - a.val by omega]
    exact ⟨fun ⟨⟨hvS, hva⟩, hrest⟩ => ⟨hvS, fun r hr => hr.elim (fun h => by rw [Fin.ext h]; exact hva)
        fun h => hother r h ▸ hrest r h⟩,
      fun ⟨hvS, hall⟩ => ⟨⟨hvS, hall a (Or.inl rfl)⟩, fun r hr => (hother r hr).symm ▸ hall r (Or.inr hr)⟩⟩

/-- **LANDMARK THEOREM 3B (Exact Comparator Network Soundness):** -/
theorem readOnceMergeMedNet_correct (S zc za : Nat) (hS : 1 ≤ S)
    (v : Fin (2 * S + 1) → Bool)
    (hc : IsSortedRun zc (fun i : Fin (S + 1) => v ⟨i.val, succ_fin_lt_two_mul_succ i⟩))
    (ha : IsSortedRun za (fun j : Fin S => v ⟨S + 1 + j.val, hi_fin_lt_two_mul_succ j⟩)) :
    applyNetBool (readOnceMergeMedNet S) v ⟨S, self_lt_two_mul_succ S⟩ = decide (zc + za ≤ S) := by
  rw [← readOnceMed_correct S zc za hS _ _ hc ha]; apply Bool.eq_iff_iff.mpr
  rw [readOnceMergeMedNet, applyNetBool_append, stage1MinReduce, apply_minReduce S _ (List.nodup_finRange S)]
  have ⟨h0S, h0hi⟩ := apply_pairMax S (List.finRange S) (List.nodup_finRange S) v
  simp only [readOnceMed, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, true_implies,
    stage0PairMax, h0S, h0hi, ↓reduceIte]
  simp only [show ∀ r : Fin S, (⟨2 * S - r.val, by omega⟩ : Fin (2 * S + 1)) =
    ⟨S + 1 + (S - 1 - r.val), by omega⟩ from fun r => Fin.ext (by dsimp; omega)]

private theorem analyzeBackward_mono {n : Nat} : ∀ (net : List (CE n)) (lo : Fin n → Bool) (w : Fin n),
    lo w = true → (analyzeBackward net lo).2 w = true
  | [], _, _, hw => hw
  | c :: cs, lo, w, hw => by
    have := analyzeBackward_mono cs lo w hw; simp only [analyzeBackward]; unfold backwardStep
    cases hlo : (analyzeBackward cs lo).2 c.lo <;> cases hhi : (analyzeBackward cs lo).2 c.hi <;> simp_all

private theorem analyzeBackward_prop {n : Nat} : ∀ (net : List (CE n)) (lo : Fin n → Bool) (c : CE n),
    c ∈ net → (lo c.lo = true → (analyzeBackward net lo).2 c.hi = true) ∧
      (lo c.hi = true → (analyzeBackward net lo).2 c.lo = true)
  | [], _, _, h => by cases h
  | g :: gs, lo, c, hc => by
    rcases List.mem_cons.mp hc with rfl | hmem
    · simp only [analyzeBackward]; unfold backwardStep
      exact ⟨fun h => by have := analyzeBackward_mono gs lo c.lo h; cases hhi : (analyzeBackward gs lo).2 c.hi <;> simp_all,
             fun h => by have := analyzeBackward_mono gs lo c.hi h; cases hlo : (analyzeBackward gs lo).2 c.lo <;> simp_all⟩
    · have ⟨h1, h2⟩ := analyzeBackward_prop gs lo c hmem
      exact ⟨fun h => analyzeBackward_mono [g] _ _ (h1 h), fun h => analyzeBackward_mono [g] _ _ (h2 h)⟩

private theorem countLiveCEs_le_len {n : Nat} : ∀ (net : List (CE n)) lo,
    countLiveCEs (analyzeBackward net lo).1 ≤ net.length
  | [], _ => Nat.le_refl 0
  | g :: gs, lo => by
    have := countLiveCEs_le_len gs lo; simp only [analyzeBackward, List.length_cons]
    cases (backwardStep g (analyzeBackward gs lo).2).1 <;> simp only [countLiveCEs] <;> omega

/-- **LANDMARK THEOREM 3B' (`readOnceMergeMedNet` Achieves Exact `F = 0, H = L = ops = 2S`):** -/
theorem readOnceMergeMedNet_pruned_exact (S : Nat) :
    let liveOut : Fin (2 * S + 1) → Bool := fun w => decide (w.val = S)
    let res := analyzeBackward (readOnceMergeMedNet S) liveOut
    countFull res.1 = 0 ∧ countHalf res.1 = 2 * S ∧
    countLiveCEs res.1 = 2 * S ∧ totalOps res.1 = 2 * S := by
  intro liveOut res
  have hO : countTrue liveOut = 1 := by
    have h0 := countTrue_update (fun _ : Fin (2 * S + 1) => false) ⟨S, by omega⟩ true
    rw [show countTrue liveOut = countTrue (fun w : Fin (2 * S + 1) => if w = ⟨S, by omega⟩ then true else false)
      from List.countP_congr fun w _ => by simp [liveOut, Fin.ext_iff]]
    have hz : countTrue (fun _ : Fin (2 * S + 1) => false) = 0 := by simp [countTrue]
    simp only [hz, Bool.false_eq_true, ↓reduceIte] at h0; omega
  have hL_le : countLiveCEs res.1 ≤ 2 * S :=
    Nat.le_trans (countLiveCEs_le_len _ _) (by simp [readOnceMergeMedNet, stage0PairMax, stage1MinReduce]; omega)
  have hnondeg : ∀ c ∈ readOnceMergeMedNet S, c.lo ≠ c.hi := fun c hc => by
    simp only [readOnceMergeMedNet, stage0PairMax, stage1MinReduce, List.mem_append, List.mem_map] at hc
    rcases hc with ⟨r, _, rfl⟩ | ⟨r, _, rfl⟩ <;> simp [Fin.ext_iff] <;> omega
  have happ (n1 n2 : List (CE (2 * S + 1))) lo :
      (analyzeBackward (n1 ++ n2) lo).2 = (analyzeBackward n1 (analyzeBackward n2 lo).2).2 := by
    induction n1 with | nil => rfl | cons _ _ ih => simp [analyzeBackward, ih]
  have hmid (w : Fin (2 * S + 1)) (hw : S ≤ w.val) : (analyzeBackward (stage1MinReduce S) liveOut).2 w = true := by
    if hS : w.val = S then exact analyzeBackward_mono _ _ w (decide_eq_true hS)
    else exact (analyzeBackward_prop _ liveOut ⟨⟨S, by omega⟩, w⟩ (List.mem_map.mpr
      ⟨⟨2 * S - w.val, by omega⟩, List.mem_finRange _, by congr 1; exact Fin.ext (by dsimp; omega)⟩)).1 (decide_eq_true rfl)
  have hall (w : Fin (2 * S + 1)) : res.2 w = true := by
    dsimp only [res]; rw [readOnceMergeMedNet, happ]
    if hS : S ≤ w.val then exact analyzeBackward_mono _ _ w (hmid w hS)
    else exact (analyzeBackward_prop _ _ ⟨w, ⟨2 * S - w.val, by omega⟩⟩ (List.mem_map.mpr
      ⟨⟨w.val, by omega⟩, List.mem_finRange _, by congr 1⟩)).2 (hmid ⟨2 * S - w.val, by omega⟩ (by dsimp; omega))
  have hN : countTrue res.2 = 2 * S + 1 := by
    simpa [countTrue, List.length_finRange] using (List.countP_eq_length (p := res.2) (l := List.finRange (2 * S + 1))).mpr fun w _ => hall w
  have hlaw := wire_conservation_law (readOnceMergeMedNet S) hnondeg liveOut
  dsimp only [res] at *; omega

/-! ### Part 5: Exact `2S` Lower Bound for Arbitrary-Fanout Binary `min`/`max` DAGs -/

structure BinGate where
  a : Nat
  b : Nat
  op : Bool → Bool → Bool

def evalDAGAux : List BinGate → (Nat → Bool) → Nat → Nat → Bool
  | [], state, _ => state
  | g :: gs, state, idx => evalDAGAux gs (fun k => if k = idx then g.op (state g.a) (state g.b) else state k) (idx + 1)

def evalDAG {N : Nat} (gates : List BinGate) (v : Fin N → Bool) : Nat → Bool :=
  evalDAGAux gates (fun k => if h : k < N then v ⟨k, h⟩ else false) N

def ValidDAG : List BinGate → Nat → Prop
  | [], _ => True | g :: gs, idx => g.a < idx ∧ g.b < idx ∧ ValidDAG gs (idx + 1)

/-- Backward node support list: replacing live node `idx` by `g.a, g.b` grows length by `≤ 1` per gate. -/
private def dagSupport : List BinGate → Nat → List Nat → List Nat
  | [], _, live => live
  | g :: gs, idx, live => let l := dagSupport gs (idx + 1) live; if idx ∈ l then g.a :: g.b :: l.erase idx else l

private theorem dagSupport_bound_and_sound :
    ∀ (gates : List BinGate) (idx : Nat), ValidDAG gates idx → ∀ (live : List Nat),
      (dagSupport gates idx live).length ≤ live.length + gates.length ∧
      ∀ s1 s2 : Nat → Bool,
        (∀ k ∈ dagSupport gates idx live, k < idx → s1 k = s2 k) →
        ∀ k ∈ live, k < idx + gates.length → evalDAGAux gates s1 idx k = evalDAGAux gates s2 idx k
  | [], _, _, _ => ⟨Nat.le_refl _, fun _ _ h k hk hlt => h k hk hlt⟩
  | g :: gs, idx, ⟨ha, hb, hgs⟩, live => by
    have ⟨hlen, hsound⟩ := dagSupport_bound_and_sound gs (idx + 1) hgs live
    constructor
    · simp only [dagSupport, List.length_cons]
      if hm : idx ∈ dagSupport gs (idx + 1) live then
        simp only [hm, ↓reduceIte, List.length_cons]
        have := List.length_erase_of_mem hm; have := List.length_pos_of_mem hm; omega
      else simp only [hm, ↓reduceIte]; omega
    · intro s1 s2 hagree k hk hlt
      apply hsound _ _ _ k hk (by simp [List.length_cons] at hlt; omega)
      intro j hj hjlt
      if hjx : j = idx then
        subst hjx; simp only [dagSupport, hj, ↓reduceIte] at hagree ⊢
        rw [hagree g.a (List.mem_cons_self ..) ha, hagree g.b (List.mem_cons_of_mem _ (List.mem_cons_self ..)) hb]
      else
        simp only [hjx, ↓reduceIte]; apply hagree j _ (by omega); simp only [dagSupport]
        if hmem : idx ∈ dagSupport gs (idx + 1) live then
          simpa [hmem] using List.mem_cons_of_mem g.a (List.mem_cons_of_mem g.b ((List.mem_erase_of_ne hjx).mpr hj))
        else simpa [hmem] using hj

private theorem nodup_length_le_of_subset {α : Type} [DecidableEq α] :
    ∀ {m l : List α}, m.Nodup → (∀ x ∈ m, x ∈ l) → m.length ≤ l.length
  | [], _, _, _ => Nat.zero_le _
  | x :: xs, l, hnd, hsub => by
    rw [List.nodup_cons] at hnd; have hx := hsub x (List.mem_cons_self ..)
    have ih := nodup_length_le_of_subset hnd.2 fun y hy =>
      (List.mem_erase_of_ne (show y ≠ x from fun h => hnd.1 (h ▸ hy))).mpr (hsub y (List.mem_cons_of_mem x hy))
    have := List.length_erase_of_mem hx; have := List.length_pos_of_mem hx; simp only [List.length_cons]; omega

/-- **LANDMARK THEOREM 3C (Universal Arbitrary-Fanout Binary DAG Lower Bound):** -/
theorem binary_dag_lower_bound {N : Nat} (gates : List BinGate) (hval : ValidDAG gates N)
    (root : Nat) (hroot : root < N + gates.length)
    (hess : ∀ i : Fin N, ∃ u v : Fin N → Bool,
      (∀ j : Fin N, j ≠ i → u j = v j) ∧ evalDAG gates u root ≠ evalDAG gates v root) :
    N ≤ gates.length + 1 := by
  have ⟨hlen, hsound⟩ := dagSupport_bound_and_sound gates N hval [root]
  have hall : ∀ k ∈ List.range N, k ∈ dagSupport gates N [root] := fun k hk => by
    if hmem : k ∈ dagSupport gates N [root] then exact hmem
    else
      obtain ⟨u, v, hdiff, hneq⟩ := hess ⟨k, List.mem_range.mp hk⟩
      exact absurd (hsound _ _ (fun j hj hjN => by
        simp only [hjN, ↓reduceDIte]
        exact hdiff ⟨j, hjN⟩ fun heq => hmem ((show j = k from congrArg Fin.val heq) ▸ hj))
        root (List.mem_cons_self ..) hroot) hneq
  have hle := nodup_length_le_of_subset List.nodup_range hall
  simp only [List.length_range, List.length_cons, List.length_nil] at hle hlen; omega

/-- **LANDMARK THEOREM 3D (Exact `2S` Binary-Op Lower Bound for `MergeMed(S+1, S)`):** -/
theorem mergeMed_dag_lower_bound (S : Nat) (_hS : 1 ≤ S)
    (gates : List BinGate) (hval : ValidDAG gates (2 * S + 1))
    (root : Nat) (hroot : root < (2 * S + 1) + gates.length)
    (hcorrect : ∀ (zc za : Nat) (v : Fin (2 * S + 1) → Bool),
      IsSortedRun zc (fun i : Fin (S + 1) => v ⟨i.val, succ_fin_lt_two_mul_succ i⟩) →
      IsSortedRun za (fun j : Fin S => v ⟨S + 1 + j.val, hi_fin_lt_two_mul_succ j⟩) →
      evalDAG gates v root = decide (zc + za ≤ S)) :
    2 * S ≤ gates.length := by
  let vec (zc za : Nat) (x : Fin (2 * S + 1)) : Bool :=
    if x.val ≤ S then decide (zc ≤ x.val) else decide (za ≤ x.val - (S + 1))
  have hev (zc za : Nat) (hzc : zc ≤ S + 1) (hza : za ≤ S) :
      evalDAG gates (vec zc za) root = decide (zc + za ≤ S) :=
    hcorrect zc za (vec zc za) ⟨hzc, fun x => by dsimp only [vec]; simp [show x.val ≤ S by omega]⟩
      ⟨hza, fun x => by dsimp only [vec]; simp [show ¬ (S + 1 + x.val ≤ S) by omega,
        show S + 1 + x.val - (S + 1) = x.val by omega]⟩
  have hN := binary_dag_lower_bound gates hval root hroot fun w => by
    if hwc : w.val ≤ S then
      refine ⟨vec (w.val + 1) (S - w.val), vec w.val (S - w.val), fun j hj => by
        have : j.val ≠ w.val := fun h => hj (Fin.ext h)
        dsimp only [vec]; by_cases h : j.val ≤ S <;> simp only [h, ↓reduceIte, decide_eq_decide] <;> omega, by
        rw [hev _ _ (by omega) (by omega), hev _ _ (by omega) (by omega)]
        simp [show ¬ (w.val + 1 + (S - w.val) ≤ S) by omega, show w.val + (S - w.val) ≤ S by omega]⟩
    else
      let j := w.val - (S + 1); have : j < S := by have := w.isLt; omega
      refine ⟨vec (S - j) (j + 1), vec (S - j) j, fun x hx => by
        have : x.val ≠ w.val := fun h => hx (Fin.ext h)
        dsimp only [vec]; by_cases h : x.val ≤ S <;> simp only [h, ↓reduceIte, decide_eq_decide] <;> omega, by
        rw [hev _ _ (by omega) (by omega), hev _ _ (by omega) (by omega)]
        simp [show ¬ (S - j + (j + 1) ≤ S) by omega, show S - j + j ≤ S by omega]⟩
  omega

end WindowOptimality


end
#print axioms WindowOptimality.wire_conservation_law
#print axioms WindowOptimality.pruned_eval_eq_full_eval
#print axioms WindowOptimality.ops_2D_3x3_of_L_ge_10
#print axioms WindowOptimality.joint_overlapping_median_impossible
#print axioms WindowOptimality.joint2_3x3_impossible
#print axioms WindowOptimality.readOnceMed_correct
#print axioms WindowOptimality.readOnceMergeMedNet_correct
#print axioms WindowOptimality.readOnceMergeMedNet_pruned_exact
#print axioms WindowOptimality.binary_dag_lower_bound
#print axioms WindowOptimality.mergeMed_dag_lower_bound
