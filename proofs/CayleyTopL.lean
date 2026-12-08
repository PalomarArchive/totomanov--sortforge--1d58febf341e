module

/-
  Machine-checked Lean 4 formalization of the Exact-Optimal ℤ_{L/4} × ℤ_4 Zero-Blend
  Cyclic Top-L Theorem:
    1. Complete Characterization (`schedule_topL_iff_covering`)
    2. Exact Round-Count Lower Bound (`zero_blend_rounds_lower_bound`)
    3. Universal Transitive-Cycle Soundness (`cyclic_schedule_topL_sound`)
    4. Exact Cross-Block Shuffle Lower Bound (`cross_block_lower_bound`)
    5. Exact-Optimal ℤ_B × ℤ_4 Cayley Schedule (`cayley_ZBxZ4_topL_sound`,
       `cayley_ZBxZ4_exact_optimal`, `avx2_2x8_exact_optimal`, `avx512_2x16_exact_optimal`)
  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace CayleyTopL

/-! ### Part 1: Bijections on `Fin L`, Hamming Weight, and Finite Counting -/

structure Bij (L : Nat) where
  toFun : Fin L → Fin L
  invFun : Fin L → Fin L
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ y, toFun (invFun y) = y

def Bij.id (L : Nat) : Bij L := ⟨fun x => x, fun x => x, fun _ => rfl, fun _ => rfl⟩

theorem Bij.comp_left_inv {L : Nat} (f g : Bij L) (x : Fin L) :
    g.invFun (f.invFun (f.toFun (g.toFun x))) = x :=
  Eq.trans (congrArg g.invFun (f.left_inv (g.toFun x))) (g.left_inv x)

theorem Bij.comp_right_inv {L : Nat} (f g : Bij L) (y : Fin L) :
    f.toFun (g.toFun (g.invFun (f.invFun y))) = y :=
  Eq.trans (congrArg f.toFun (g.right_inv (f.invFun y))) (f.right_inv y)

def Bij.comp {L : Nat} (f g : Bij L) : Bij L :=
  ⟨fun x => f.toFun (g.toFun x), fun y => g.invFun (f.invFun y),
   Bij.comp_left_inv f g, Bij.comp_right_inv f g⟩

theorem Bij.injective {L : Nat} (f : Bij L) {x y : Fin L} (h : f.toFun x = f.toFun y) : x = y := by
  simpa [f.left_inv] using congrArg f.invFun h

/-- Hamming weight (number of `true` lanes) of a Boolean register `r : Fin L → Bool`. -/
def weight {L : Nat} (r : Fin L → Bool) : Nat := (List.finRange L).countP r

/-- Reindexing a Boolean register by any bijection preserves its Hamming weight. -/
theorem weight_reindex {L : Nat} (π : Bij L) (r : Fin L → Bool) :
    weight (fun i => r (π.toFun i)) = weight r := by
  have hnd : ((List.finRange L).map π.toFun).Nodup :=
    (List.nodup_finRange L).map (f := π.toFun) fun _ _ hne h => hne (π.injective h)
  have hperm : ((List.finRange L).map π.toFun).Perm (List.finRange L) := by
    rw [List.perm_ext_iff_of_nodup hnd (List.nodup_finRange L)]
    exact fun y => ⟨fun _ => List.mem_finRange y,
      fun _ => List.mem_map.mpr ⟨π.invFun y, List.mem_finRange _, π.right_inv y⟩⟩
  simpa [weight, List.countP_map, Function.comp_def] using hperm.countP_eq r

/-- Pigeonhole on `List`: any `Nodup` list contained in `l` has length `≤ l.length`. -/
private theorem nodup_length_le_of_subset {α : Type} [DecidableEq α] :
    ∀ {m l : List α}, m.Nodup → (∀ x ∈ m, x ∈ l) → m.length ≤ l.length
  | [], _, _, _ => Nat.zero_le _
  | x :: xs, l, hnd, hsub => by
    rw [List.nodup_cons] at hnd
    have hx := hsub x (List.mem_cons_self ..)
    have ih := nodup_length_le_of_subset hnd.2 fun y hy =>
      (List.mem_erase_of_ne (show y ≠ x from fun h => hnd.1 (h ▸ hy))).mpr
        (hsub y (List.mem_cons_of_mem x hy))
    have := List.length_erase_of_mem hx
    have := List.length_pos_of_mem hx
    simp only [List.length_cons]; omega

/-! ### Part 2: Zero-Blend 2-Register SIMD Model & Weight Conservation -/

def step2Reg {L : Nat} (π : Bij L) (st : (Fin L → Bool) × (Fin L → Bool)) :
    (Fin L → Bool) × (Fin L → Bool) :=
  (fun i => st.1 i && st.2 (π.toFun i), fun i => st.1 i || st.2 (π.toFun i))

def runSchedule {L : Nat} : List (Bij L) → (Fin L → Bool) × (Fin L → Bool) →
    (Fin L → Bool) × (Fin L → Bool)
  | [], st => st
  | π :: rest, st => runSchedule rest (step2Reg π st)

def IsTopL {L : Nat} (r0 r1 out0 out1 : Fin L → Bool) : Prop :=
  weight out0 + weight out1 = weight r0 + weight r1 ∧
  weight out1 = min L (weight r0 + weight r1)

def SolvesTopL {L : Nat} (sched : List (Bij L)) : Prop :=
  ∀ r0 r1 : Fin L → Bool, let out := runSchedule sched (r0, r1); IsTopL r0 r1 out.1 out.2

private theorem countP_and_add_or {α : Type} (p q : α → Bool) : ∀ l : List α,
    l.countP (fun x => p x && q x) + l.countP (fun x => p x || q x) = l.countP p + l.countP q
  | [] => rfl
  | x :: xs => by
    have ih := countP_and_add_or p q xs
    simp only [List.countP_cons]; cases p x <;> cases q x <;> simp <;> omega

theorem runSchedule_weight {L : Nat} : ∀ (sched : List (Bij L)) (r0 r1 : Fin L → Bool),
    weight (runSchedule sched (r0, r1)).1 + weight (runSchedule sched (r0, r1)).2 =
    weight r0 + weight r1
  | [], _, _ => rfl
  | π :: rest, r0, r1 => by
    rw [runSchedule, runSchedule_weight rest]
    dsimp only [step2Reg, weight]
    rw [countP_and_add_or]
    exact congrArg (weight r0 + ·) (weight_reindex π r1)

/-- Equivalent characterization of `IsTopL` under weight conservation: no `(true, false)` inversion. -/
theorem isTopL_iff_no_inversion {L : Nat} (r0 r1 out0 out1 : Fin L → Bool)
    (hwt : weight out0 + weight out1 = weight r0 + weight r1) :
    IsTopL r0 r1 out0 out1 ↔ ∀ i j : Fin L, out0 i = true → out1 j = true := by
  have hle1 : weight out1 ≤ L := by
    simpa [weight, List.length_finRange] using List.countP_le_length (p := out1) (l := List.finRange L)
  have h0iff : weight out0 = 0 ↔ ∀ i : Fin L, out0 i = false := by simp [weight, List.countP_eq_zero]
  have hLiff : weight out1 = L ↔ ∀ j : Fin L, out1 j = true := by
    simpa [weight, List.length_finRange] using List.countP_eq_length (p := out1) (l := List.finRange L)
  constructor
  · intro ⟨_, hmin⟩ i j hi
    by_cases hsum : weight r0 + weight r1 ≤ L
    · have := h0iff.mp (by omega) i; simp [hi] at this
    · exact hLiff.mp (by omega) j
  · intro hno
    refine ⟨hwt, ?_⟩
    by_cases hzero : ∀ i : Fin L, out0 i = false
    · have := h0iff.mpr hzero; omega
    · have hall : ∀ j : Fin L, out1 j = true := fun j =>
        Classical.byContradiction fun hj => hzero fun i =>
          Bool.eq_false_iff.mpr fun hi => hj (hno i j hi)
      have := hLiff.mpr hall; omega

/-! ### Part 3: Unpermuted Coordinate View & Exact Covering `iff` Characterization -/

def stepUnperm {L : Nat} (φ : Bij L) (st : (Fin L → Bool) × (Fin L → Bool)) :
    (Fin L → Bool) × (Fin L → Bool) :=
  (fun i => st.1 i && st.2 (φ.toFun i), fun j => st.1 (φ.invFun j) || st.2 j)

def cumBijs {L : Nat} (acc : Bij L) : List (Bij L) → List (Bij L)
  | [] => []
  | π :: rest => let acc' := acc.comp π; acc' :: cumBijs acc' rest

def finalBij {L : Nat} (acc : Bij L) : List (Bij L) → Bij L
  | [] => acc
  | π :: rest => finalBij (acc.comp π) rest

def runUnperm {L : Nat} : List (Bij L) → (Fin L → Bool) × (Fin L → Bool) →
    (Fin L → Bool) × (Fin L → Bool)
  | [], st => st
  | φ :: rest, st => runUnperm rest (stepUnperm φ st)

/-- Exact coordinate-change equivalence between `runSchedule` and `runUnperm`. -/
theorem runSchedule_eq_runUnperm {L : Nat} : ∀ (sched : List (Bij L)) (acc : Bij L)
    (r0 r1 : Fin L → Bool),
    let out := runSchedule sched (r0, fun i => r1 (acc.toFun i))
    let uout := runUnperm (cumBijs acc sched) (r0, r1)
    out.1 = uout.1 ∧ out.2 = fun i => uout.2 ((finalBij acc sched).toFun i)
  | [], _, _, _ => ⟨rfl, rfl⟩
  | π :: rest, acc, r0, r1 => by
    simp only [runSchedule, cumBijs, finalBij, runUnperm, step2Reg, stepUnperm]
    let acc' := acc.comp π
    have h2 : (fun i => r0 i || r1 (acc.toFun (π.toFun i))) =
        fun i => (fun j => r0 (acc'.invFun j) || r1 j) (acc'.toFun i) := by
      funext i; simp [acc', Bij.comp, acc.left_inv, π.left_inv]
    rw [h2]
    exact runSchedule_eq_runUnperm rest acc'
      (fun i => r0 i && r1 (acc'.toFun i)) (fun j => r0 (acc'.invFun j) || r1 j)

private theorem runUnperm_mono_A {L : Nat} : ∀ (φs : List (Bij L)) {A B : Fin L → Bool} {i},
    (runUnperm φs (A, B)).1 i = true → A i = true
  | [], _, _, _, h => h
  | _ :: rest, _, _, _, h => ((Bool.and_eq_true ..).mp (runUnperm_mono_A rest h)).1

private theorem runUnperm_mono_B {L : Nat} : ∀ (φs : List (Bij L)) {A B : Fin L → Bool} {j},
    B j = true → (runUnperm φs (A, B)).2 j = true
  | [], _, _, _, h => h
  | _ :: rest, _, _, _, h => runUnperm_mono_B rest ((Bool.or_eq_true ..).mpr (Or.inr h))

private theorem runUnperm_pair_eliminated {L : Nat} : ∀ (φs : List (Bij L)) {A B : Fin L → Bool}
    {i j : Fin L}, (∃ φ ∈ φs, φ.toFun i = j) →
    (runUnperm φs (A, B)).1 i = true → (runUnperm φs (A, B)).2 j = true
  | [], _, _, _, _, ⟨_, h, _⟩, _ => by cases h
  | _ :: rest, A, _, i, _, ⟨ψ, hmem, hψ⟩, hA => by
    rcases List.mem_cons.mp hmem with rfl | hrest
    · have hAi : A i = true := ((Bool.and_eq_true ..).mp (runUnperm_mono_A rest hA)).1
      apply runUnperm_mono_B rest
      simp only [← hψ, ψ.left_inv, hAi, Bool.true_or]
    · exact runUnperm_pair_eliminated rest ⟨ψ, hrest, hψ⟩ hA

private theorem runUnperm_uncovered_fixed {L : Nat} : ∀ (φs : List (Bij L)) (i0 j0 : Fin L),
    (∀ φ ∈ φs, φ.toFun i0 ≠ j0) →
    runUnperm φs (fun i => decide (i = i0), fun j => decide (j ≠ j0)) =
      (fun i => decide (i = i0), fun j => decide (j ≠ j0))
  | [], _, _, _ => rfl
  | φ :: rest, i0, j0, hmiss => by
    have hneq := hmiss φ (List.mem_cons_self ..)
    have hinv : φ.invFun j0 ≠ i0 := fun h => hneq (by rw [← h, φ.right_inv])
    have hstep : stepUnperm φ (fun i => decide (i = i0), fun j => decide (j ≠ j0)) =
        (fun i => decide (i = i0), fun j => decide (j ≠ j0)) :=
      Prod.ext (funext fun x => by simp only [stepUnperm]; by_cases h : x = i0 <;> simp [h, hneq])
        (funext fun x => by simp only [stepUnperm]; by_cases h : x = j0 <;> simp [h, hinv])
    simp only [runUnperm, hstep]
    exact runUnperm_uncovered_fixed rest i0 j0 fun ψ hψ => hmiss ψ (List.mem_cons_of_mem φ hψ)

/-- **MAIN THEOREM 1 (Complete `iff` Characterization of Zero-Blend 2-Register `Top-L`):** -/
theorem schedule_topL_iff_covering {L : Nat} (sched : List (Bij L)) :
    SolvesTopL sched ↔ ∀ i j : Fin L, ∃ φ ∈ cumBijs (Bij.id L) sched, φ.toFun i = j := by
  have hcoord (r0 r1 : Fin L → Bool) :
      (runSchedule sched (r0, r1)).1 = (runUnperm (cumBijs (Bij.id L) sched) (r0, r1)).1 ∧
      (runSchedule sched (r0, r1)).2 = fun i =>
        (runUnperm (cumBijs (Bij.id L) sched) (r0, r1)).2 ((finalBij (Bij.id L) sched).toFun i) :=
    runSchedule_eq_runUnperm sched (Bij.id L) r0 r1
  constructor
  · intro hsol i0 j0
    exact Classical.byContradiction fun hex => by
      let A : Fin L → Bool := fun i => decide (i = i0)
      let B : Fin L → Bool := fun j => decide (j ≠ j0)
      have ⟨h1, h2⟩ := hcoord A B
      have hfix := runUnperm_uncovered_fixed (cumBijs (Bij.id L) sched) i0 j0 fun φ hφ h => hex ⟨φ, hφ, h⟩
      have hno := (isTopL_iff_no_inversion A B _ _ (runSchedule_weight sched A B)).mp (hsol A B)
      let k0 := (finalBij (Bij.id L) sched).invFun j0
      have hB := hno i0 k0 (by rw [congrFun h1 i0, hfix]; simp)
      rw [congrFun h2 k0, hfix, (finalBij (Bij.id L) sched).right_inv] at hB; simp at hB
  · intro hcov r0 r1
    rw [isTopL_iff_no_inversion r0 r1 _ _ (runSchedule_weight sched r0 r1)]
    intro i k hi; have ⟨h1, h2⟩ := hcoord r0 r1
    rw [congrFun h1 i] at hi; rw [congrFun h2 k]
    exact runUnperm_pair_eliminated _ (hcov i _) hi

/-! ### Part 4: Exact Round-Count Lower Bound (`R < L` Is Impossible) -/

/-- **MAIN THEOREM 2 (Exact Round-Count Lower Bound: `R < L` Is Impossible):** -/
theorem zero_blend_rounds_lower_bound {L : Nat} (hL : 1 ≤ L) (sched : List (Bij L))
    (hshort : sched.length < L) : ¬ SolvesTopL sched := by
  intro hsol
  have hlen : ∀ (acc : Bij L) (s : List (Bij L)), (cumBijs acc s).length = s.length := fun acc s => by
    induction s generalizing acc with | nil => rfl | cons _ _ ih => simp [cumBijs, ih]
  let i0 : Fin L := ⟨0, by omega⟩
  have hcov := (schedule_topL_iff_covering sched).mp hsol
  have hle := nodup_length_le_of_subset (List.nodup_finRange L)
    (l := (cumBijs (Bij.id L) sched).map (·.toFun i0))
    fun j _ => let ⟨φ, hφ, hmap⟩ := hcov i0 j; List.mem_map.mpr ⟨φ, hφ, hmap⟩
  simp only [List.length_finRange, List.length_map, hlen] at hle; omega

/-! ### Part 5: Universal Soundness for Any Transitive `L`-Cycle `σ` -/

def Bij.pow {L : Nat} (σ : Bij L) : Nat → Bij L
  | 0 => Bij.id L
  | t + 1 => σ.comp (σ.pow t)

def cyclicSchedule {L : Nat} (σ : Bij L) : List (Bij L) :=
  match L with | 0 => [] | m + 1 => Bij.id (m + 1) :: List.replicate m σ

private theorem cumBijs_replicate {L : Nat} (σ : Bij L) :
    ∀ (k : Nat) (acc : Bij L) (t : Nat), t < k →
      acc.comp (σ.pow (t + 1)) ∈ cumBijs acc (List.replicate k σ)
  | 0, _, _, ht => by omega
  | _ + 1, _, 0, _ => List.mem_cons_self ..
  | m + 1, acc, r + 1, ht => List.mem_cons_of_mem _ (cumBijs_replicate σ m (acc.comp σ) r (by omega))

/-- **MAIN THEOREM 3 (Universal Transitive `L`-Cycle Soundness):** -/
theorem cyclic_schedule_topL_sound {L : Nat} (hL : 1 ≤ L) (σ : Bij L)
    (htrans : ∀ i j : Fin L, ∃ t, t < L ∧ (σ.pow t).toFun i = j) :
    SolvesTopL (cyclicSchedule σ) := by
  rw [schedule_topL_iff_covering]
  match L with
  | 0 => omega
  | m + 1 =>
    intro i j; obtain ⟨t, ht, hmap⟩ := htrans i j
    simp only [cyclicSchedule, cumBijs, List.mem_cons]
    match t with
    | 0 => exact ⟨Bij.id (m + 1), Or.inl rfl, hmap⟩
    | r + 1 => exact ⟨(Bij.id (m + 1)).comp (σ.pow (r + 1)),
        Or.inr (cumBijs_replicate σ m (Bij.id (m + 1)) r (by omega)), hmap⟩

/-! ### Part 6: Exact Cross-Block Shuffle Lower Bound -/

theorem blockOf_lt {W B : Nat} (x : Fin (W * B)) : x.val / W < B :=
  Nat.div_lt_of_lt_mul x.isLt

def blockOf {W B : Nat} (_hW : 1 ≤ W) (x : Fin (W * B)) : Fin B :=
  ⟨x.val / W, blockOf_lt x⟩

def IsIntraBlock {W B : Nat} (hW : 1 ≤ W) (π : Bij (W * B)) : Prop :=
  ∀ x : Fin (W * B), blockOf hW (π.toFun x) = blockOf hW x

def isCrossBlockBool {W B : Nat} (hW : 1 ≤ W) (π : Bij (W * B)) : Bool :=
  (List.finRange (W * B)).any (fun x => decide (blockOf hW (π.toFun x) ≠ blockOf hW x))

theorem isCrossBlockBool_false_iff {W B : Nat} (hW : 1 ≤ W) (π : Bij (W * B)) :
    isCrossBlockBool hW π = false ↔ IsIntraBlock hW π := by simp [isCrossBlockBool, IsIntraBlock]

def crossBlockCount {W B : Nat} (hW : 1 ≤ W) (sched : List (Bij (W * B))) : Nat :=
  sched.countP (isCrossBlockBool hW)

/-- Tracking `blockOf (φ.invFun j0)` across `acc :: cumBijs acc sched` hits at most
    `1 + crossBlockCount hW sched` distinct blocks. -/
private theorem block_trajectory_covered {W B : Nat} (hW : 1 ≤ W) (j0 : Fin (W * B)) :
    ∀ (sched : List (Bij (W * B))) (acc : Bij (W * B)),
      ∃ bs : List (Fin B),
        bs.length ≤ 1 + crossBlockCount hW sched ∧
        ∀ φ ∈ acc :: cumBijs acc sched, blockOf hW (φ.invFun j0) ∈ bs
  | [], acc => ⟨[blockOf hW (acc.invFun j0)], by simp [crossBlockCount], by simp [cumBijs]⟩
  | π :: rest, acc => by
    obtain ⟨bs, hlen, hrest⟩ := block_trajectory_covered hW j0 rest (acc.comp π)
    cases hcross : isCrossBlockBool hW π
    · have hsame : blockOf hW (acc.invFun j0) = blockOf hW ((acc.comp π).invFun j0) := by
        have := (isCrossBlockBool_false_iff hW π).mp hcross (π.invFun (acc.invFun j0))
        rwa [π.right_inv] at this
      refine ⟨bs, by simpa [crossBlockCount, List.countP_cons, hcross] using hlen, fun φ hφ =>
        (List.mem_cons.mp hφ).elim (fun h => by rw [h, hsame]; exact hrest _ (List.mem_cons_self ..)) (hrest φ)⟩
    · refine ⟨blockOf hW (acc.invFun j0) :: bs, by
        simp only [List.length_cons, crossBlockCount, List.countP_cons, hcross, ↓reduceIte] at hlen ⊢; omega,
        fun φ hφ => (List.mem_cons.mp hφ).elim (fun h => h ▸ List.mem_cons_self ..)
          fun hm => List.mem_cons_of_mem _ (hrest φ hm)⟩

/-- **MAIN THEOREM 4 (Exact Cross-Block Shuffle Lower Bound):** -/
theorem cross_block_lower_bound {W B : Nat} (hW : 1 ≤ W) (hB : 1 ≤ B)
    (sched : List (Bij (W * B))) (hsol : SolvesTopL sched) :
    B - 1 ≤ crossBlockCount hW sched := by
  have hcov := (schedule_topL_iff_covering sched).mp hsol
  let j0 : Fin (W * B) := ⟨0, by have := Nat.mul_le_mul hW hB; omega⟩
  obtain ⟨bs, hlen, hmem⟩ := block_trajectory_covered hW j0 sched (Bij.id (W * B))
  have hall : ∀ b ∈ List.finRange B, b ∈ bs := fun b _ => by
    let rep : Fin (W * B) := ⟨W * b.val, by
      have := Nat.mul_le_mul_left W (show b.val + 1 ≤ B from b.isLt)
      rw [Nat.mul_add, Nat.mul_one] at this; omega⟩
    obtain ⟨φ, hφ, hmap⟩ := hcov rep j0
    have hblk : blockOf hW (φ.invFun j0) = b := by
      rw [← hmap, φ.left_inv]; exact Fin.ext (Nat.mul_div_right b.val (by omega))
    exact hblk ▸ hmem φ (List.mem_cons_of_mem _ hφ)
  have hge := nodup_length_le_of_subset (List.nodup_finRange B) hall
  rw [List.length_finRange] at hge; omega

/-! ### Part 7: The Exact-Optimal ℤ_B × ℤ_4 Cayley Schedule (`L = 4 * B`) -/

theorem cayleyAction_lt (B q r : Nat) (x : Fin (4 * B)) :
    4 * ((x.val / 4 + q) % B) + (x.val % 4 + r) % 4 < 4 * B :=
  Nat.lt_of_lt_of_le
    (Nat.add_lt_add_left (Nat.mod_lt (x.val % 4 + r) (Nat.succ_pos 3)) (4 * ((x.val / 4 + q) % B)))
    ((Nat.mul_succ 4 ((x.val / 4 + q) % B)).symm ▸
      Nat.mul_le_mul_left 4 (Nat.mod_lt (x.val / 4 + q)
        (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le x.val) x.isLt))))

/-- Action of `(q, r) ∈ ℤ_B × ℤ_4` on `Fin (4 * B)`: `(b, w) ↦ ((b + q) % B, (w + r) % 4)`. -/
def cayleyAction (B q r : Nat) (x : Fin (4 * B)) : Fin (4 * B) :=
  ⟨4 * ((x.val / 4 + q) % B) + (x.val % 4 + r) % 4, cayleyAction_lt B q r x⟩

theorem cayleyAction_div (B q r : Nat) (x : Fin (4 * B)) :
    (cayleyAction B q r x).val / 4 = (x.val / 4 + q) % B :=
  Eq.trans
    (Nat.mul_add_div (Nat.succ_pos 3) ((x.val / 4 + q) % B) ((x.val % 4 + r) % 4))
    (Eq.trans
      (congrArg ((x.val / 4 + q) % B + ·) (Nat.div_eq_of_lt (Nat.mod_lt (x.val % 4 + r) (Nat.succ_pos 3))))
      (Nat.add_zero ((x.val / 4 + q) % B)))

theorem mod_add_mod_comm (m a b c : Nat) : ((a + b) % m + c) % m = (a + (c + b)) % m :=
  Eq.trans (Nat.add_mod ((a + b) % m) c m)
    (Eq.trans (congrArg (fun t => (t + c % m) % m) (Nat.mod_mod (a + b) m))
      (Eq.trans (Nat.add_mod (a + b) c m).symm
        (congrArg (· % m) (Eq.trans (Nat.add_assoc a b c) (congrArg (a + ·) (Nat.add_comm b c))))))

theorem cayleyAction_comp (B q1 r1 q2 r2 : Nat) (x : Fin (4 * B)) :
    cayleyAction B q1 r1 (cayleyAction B q2 r2 x) = cayleyAction B (q1 + q2) (r1 + r2) x :=
  let h1 := congrArg (4 * ·)
    (Eq.trans (congrArg (fun t => (t + q1) % B) (cayleyAction_div B q2 r2 x))
      (mod_add_mod_comm B (x.val / 4) q2 q1))
  let hmod4 := Eq.trans
    (Nat.mul_add_mod 4 ((x.val / 4 + q2) % B) ((x.val % 4 + r2) % 4))
    (Nat.mod_eq_of_lt (Nat.mod_lt (x.val % 4 + r2) (Nat.succ_pos 3)))
  let h2 := Eq.trans (congrArg (fun t => (t + r1) % 4) hmod4) (mod_add_mod_comm 4 (x.val % 4) r2 r1)
  Fin.ext (Eq.trans (congrArg (· + ((cayleyAction B q2 r2 x).val % 4 + r1) % 4) h1)
    (congrArg (4 * ((x.val / 4 + (q1 + q2)) % B) + ·) h2))

theorem add_mod_eq_of_mod_eq_zero {a d m : Nat} (ha : a < m) (hd : d % m = 0) : (a + d) % m = a :=
  Eq.trans (Nat.add_mod a d m)
    (Eq.trans (congrArg (fun t => (a % m + t) % m) hd)
      (Eq.trans (congrArg (· % m) (Nat.add_zero (a % m)))
        (Eq.trans (Nat.mod_mod a m) (Nat.mod_eq_of_lt ha))))

theorem cayleyAction_id_of_dvd (B q r : Nat) (x : Fin (4 * B))
    (hq : q % B = 0) (hr : r % 4 = 0) : cayleyAction B q r x = x :=
  let h1 := add_mod_eq_of_mod_eq_zero (Nat.div_lt_of_lt_mul x.isLt) hq
  let h2 := add_mod_eq_of_mod_eq_zero (Nat.mod_lt x.val (Nat.succ_pos 3)) hr
  Fin.ext (Eq.trans (congrArg (fun t => 4 * t + (x.val % 4 + r) % 4) h1)
    (Eq.trans (congrArg (4 * (x.val / 4) + ·) h2) (Nat.div_add_mod x.val 4)))

theorem mod_add_diff (m a b : Nat) (hm : 0 < m) (hb : b < m) :
    (a + (b + m - a % m) % m) % m = b :=
  let hle : a % m ≤ b + m := Nat.le_trans (Nat.le_of_lt (Nat.mod_lt a hm)) (Nat.le_add_left m b)
  let hsum : a + (b + m - a % m) = m * (a / m + 1) + b :=
    Eq.trans (congrArg (· + (b + m - a % m)) (Nat.div_add_mod a m).symm)
      (Eq.trans (Nat.add_assoc (m * (a / m)) (a % m) (b + m - a % m))
        (Eq.trans (congrArg (m * (a / m) + ·) (Nat.add_sub_of_le hle))
          (Eq.trans (congrArg (m * (a / m) + ·) (Nat.add_comm b m))
            (Eq.trans (Nat.add_assoc (m * (a / m)) m b).symm
              (congrArg (· + b) (Nat.mul_succ m (a / m)).symm)))))
  Eq.trans (Nat.add_mod a ((b + m - a % m) % m) m)
    (Eq.trans (congrArg (fun t => (a % m + t) % m) (Nat.mod_mod (b + m - a % m) m))
      (Eq.trans (Nat.add_mod a (b + m - a % m) m).symm
        (Eq.trans (congrArg (· % m) hsum)
          (Eq.trans (Nat.mul_add_mod m (a / m + 1) b) (Nat.mod_eq_of_lt hb)))))

theorem cayleyBij_left_inv (B q r : Nat) (x : Fin (4 * B)) :
    cayleyAction B ((0 + B - q % B) % B) ((0 + 4 - r % 4) % 4) (cayleyAction B q r x) = x :=
  let hB : 0 < B := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le x.val) x.isLt)
  Eq.trans
    (cayleyAction_comp B ((0 + B - q % B) % B) ((0 + 4 - r % 4) % 4) q r x)
    (Eq.trans
      (Eq.trans
        (congrArg (fun t => cayleyAction B t ((0 + 4 - r % 4) % 4 + r) x) (Nat.add_comm ((0 + B - q % B) % B) q))
        (congrArg (fun t => cayleyAction B (q + (0 + B - q % B) % B) t x) (Nat.add_comm ((0 + 4 - r % 4) % 4) r)))
      (cayleyAction_id_of_dvd B (q + (0 + B - q % B) % B) (r + (0 + 4 - r % 4) % 4) x
        (mod_add_diff B q 0 hB hB)
        (mod_add_diff 4 r 0 (Nat.succ_pos 3) (Nat.succ_pos 3))))

theorem cayleyBij_right_inv (B q r : Nat) (y : Fin (4 * B)) :
    cayleyAction B q r (cayleyAction B ((0 + B - q % B) % B) ((0 + 4 - r % 4) % 4) y) = y :=
  let hB : 0 < B := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le y.val) y.isLt)
  Eq.trans
    (cayleyAction_comp B q r ((0 + B - q % B) % B) ((0 + 4 - r % 4) % 4) y)
    (cayleyAction_id_of_dvd B (q + (0 + B - q % B) % B) (r + (0 + 4 - r % 4) % 4) y
      (mod_add_diff B q 0 hB hB)
      (mod_add_diff 4 r 0 (Nat.succ_pos 3) (Nat.succ_pos 3)))

/-- Every `(q, r) ∈ ℤ_B × ℤ_4` defines a lane bijection on `Fin (4 * B)`. -/
def cayleyBij (B q r : Nat) : Bij (4 * B) where
  toFun := cayleyAction B q r
  invFun := cayleyAction B ((0 + B - q % B) % B) ((0 + 4 - r % 4) % 4)
  left_inv := cayleyBij_left_inv B q r
  right_inv := cayleyBij_right_inv B q r

def intraRot4 (B : Nat) : Bij (4 * B) := cayleyBij B 0 1
def crossRot4 (B : Nat) (_hB : 1 ≤ B) : Bij (4 * B) := cayleyBij B 1 0

def cayleyTail (B : Nat) (hB : 1 ≤ B) : Nat → List (Bij (4 * B))
  | 0 => [intraRot4 B, intraRot4 B, intraRot4 B]
  | k + 1 => intraRot4 B :: intraRot4 B :: intraRot4 B :: crossRot4 B hB :: cayleyTail B hB k

/-- **The Exact-Optimal ℤ_B × ℤ_4 Cayley Top-(4B) Schedule:** -/
def cayleySchedule (B : Nat) (hB : 1 ≤ B) : List (Bij (4 * B)) :=
  Bij.id (4 * B) :: cayleyTail B hB (B - 1)

theorem cayleySchedule_length (B : Nat) (hB : 1 ≤ B) : (cayleySchedule B hB).length = 4 * B := by
  have htail : ∀ k, (cayleyTail B hB k).length = 4 * k + 3 := fun k => by
    induction k with | zero => rfl | succ m ih => simp [cayleyTail, ih]; omega
  simp [cayleySchedule, htail]; omega

theorem cayleySchedule_crossBlockCount (B : Nat) (hB : 1 ≤ B) :
    crossBlockCount (W := 4) (B := B) (by omega) (cayleySchedule B hB) ≤ B - 1 := by
  have hintra : isCrossBlockBool (W := 4) (B := B) (by omega) (intraRot4 B) = false :=
    (isCrossBlockBool_false_iff _ _).mpr fun x => Fin.ext <| by
      simp only [blockOf, intraRot4, cayleyBij, cayleyAction_div, Nat.add_zero]
      exact Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul x.isLt)
  have htail : ∀ k, crossBlockCount (W := 4) (B := B) (by omega) (cayleyTail B hB k) ≤ k := fun k => by
    induction k with
    | zero => simp [cayleyTail, crossBlockCount, hintra]
    | succ m ih =>
      simp only [cayleyTail, crossBlockCount, List.countP_cons, hintra, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at ih ⊢
      cases isCrossBlockBool (W := 4) (B := B) (by omega) (crossRot4 B hB) <;> simp <;> omega
  have hid : isCrossBlockBool (W := 4) (B := B) (by omega) (Bij.id (4 * B)) = false :=
    (isCrossBlockBool_false_iff _ _).mpr fun _ => rfl
  simpa [cayleySchedule, crossBlockCount, List.countP_cons, hid] using htail (B - 1)

private theorem cayleyTail_hits (B : Nat) (hB : 1 ≤ B) :
    ∀ dq k (acc : Bij (4 * B)) (q0 r0 dr : Nat),
      (∀ x, acc.toFun x = cayleyAction B q0 r0 x) → dq ≤ k → dr < 4 →
      ∃ φ ∈ acc :: cumBijs acc (cayleyTail B hB k),
        ∀ x, φ.toFun x = cayleyAction B (q0 + dq) (r0 + 3 * dq + dr) x
  | 0, k, acc, q0, r0, dr, hacc, _, hdr => by
    have hstep (f : Bij (4 * B)) r (hf : ∀ x, f.toFun x = cayleyAction B q0 r x) x :
        (f.comp (intraRot4 B)).toFun x = cayleyAction B q0 (r + 1) x := by
      change f.toFun (cayleyAction B 0 1 x) = _; rw [hf, cayleyAction_comp, Nat.add_zero]
    have h1 := hstep acc r0 hacc; have h2 := hstep _ _ h1; have h3 := hstep _ _ h2
    have hmem rest : ∃ φ ∈ acc :: cumBijs acc (intraRot4 B :: intraRot4 B :: intraRot4 B :: rest),
        ∀ x, φ.toFun x = cayleyAction B q0 (r0 + dr) x := by
      simp only [cumBijs, List.mem_cons]
      match dr with
      | 0 => exact ⟨acc, Or.inl rfl, hacc⟩
      | 1 => exact ⟨_, Or.inr (Or.inl rfl), h1⟩
      | 2 => exact ⟨_, Or.inr (Or.inr (Or.inl rfl)), h2⟩
      | 3 => exact ⟨_, Or.inr (Or.inr (Or.inr (Or.inl rfl))), h3⟩
      | _ + 4 => omega
    cases k <;> simpa [cayleyTail] using hmem _
  | dq' + 1, 0, _, _, _, _, _, hdq, _ => by omega
  | dq' + 1, m + 1, acc, q0, r0, dr, hacc, hdq, hdr => by
    let accNext := (((acc.comp (intraRot4 B)).comp (intraRot4 B)).comp (intraRot4 B)).comp (crossRot4 B hB)
    have hnext x : accNext.toFun x = cayleyAction B (q0 + 1) (r0 + 3) x := by
      simp only [accNext, Bij.comp, intraRot4, crossRot4, cayleyBij, hacc, cayleyAction_comp]
    obtain ⟨φ, hφ, hact⟩ := cayleyTail_hits B hB dq' m accNext (q0 + 1) (r0 + 3) dr hnext (by omega) hdr
    refine ⟨φ, ?_, fun x => by rw [hact x]; congr 1 <;> omega⟩
    simp only [cayleyTail, cumBijs, List.mem_cons] at hφ ⊢
    exact Or.inr (Or.inr (Or.inr (Or.inr hφ)))

/-- **MAIN THEOREM 5 (Exact-Optimal ℤ_B × ℤ_4 Cayley Top-(4B) Soundness):** -/
theorem cayley_ZBxZ4_topL_sound (B : Nat) (hB : 1 ≤ B) : SolvesTopL (cayleySchedule B hB) := by
  rw [schedule_topL_iff_covering]
  intro i j
  let dq := (j.val / 4 + B - (i.val / 4) % B) % B
  let dr := (j.val % 4 + 4 - (i.val % 4 + 3 * dq) % 4) % 4
  obtain ⟨φ, hφ, hact⟩ := cayleyTail_hits B hB dq (B - 1) (Bij.id (4 * B)) 0 0 dr
    (fun x => (cayleyAction_id_of_dvd B 0 0 x (Nat.zero_mod B) rfl).symm)
    (by have := Nat.mod_lt (j.val / 4 + B - (i.val / 4) % B) (by omega : 0 < B); omega)
    (Nat.mod_lt _ (by omega))
  refine ⟨φ, by simpa [cayleySchedule, cumBijs, Bij.comp, Bij.id] using hφ, ?_⟩
  rw [hact i]; apply Fin.ext; simp only [cayleyAction, Nat.zero_add]
  have hblk := mod_add_diff B (i.val / 4) (j.val / 4) (by omega) (Nat.div_lt_of_lt_mul j.isLt)
  have hlane : (i.val % 4 + (3 * dq + dr)) % 4 = j.val % 4 := by
    rw [← Nat.add_assoc]
    exact mod_add_diff 4 (i.val % 4 + 3 * dq) (j.val % 4) (by omega) (Nat.mod_lt _ (by omega))
  rw [hblk, hlane, Nat.div_add_mod]

theorem one_le_two : 1 ≤ 2 := Nat.succ_pos 1
theorem one_le_four : 1 ≤ 4 := Nat.succ_pos 3

/-- **MAIN THEOREM 6 (Exact Simultaneous Optimality of ℤ_B × ℤ_4 Cayley):** -/
theorem cayley_ZBxZ4_exact_optimal (B : Nat) (hB : 1 ≤ B) :
    SolvesTopL (cayleySchedule B hB) ∧
    (cayleySchedule B hB).length = 4 * B ∧
    crossBlockCount (W := 4) (B := B) one_le_four (cayleySchedule B hB) = B - 1 :=
  have hsound := cayley_ZBxZ4_topL_sound B hB
  ⟨hsound, cayleySchedule_length B hB,
   Nat.le_antisymm (cayleySchedule_crossBlockCount B hB)
     (cross_block_lower_bound (W := 4) (B := B) one_le_four hB (cayleySchedule B hB) hsound)⟩

theorem avx2_2x8_exact_optimal :
    SolvesTopL (cayleySchedule 2 one_le_two) ∧
    (cayleySchedule 2 one_le_two).length = 8 ∧
    crossBlockCount (W := 4) (B := 2) one_le_four (cayleySchedule 2 one_le_two) = 1 :=
  cayley_ZBxZ4_exact_optimal 2 one_le_two

theorem avx512_2x16_exact_optimal :
    SolvesTopL (cayleySchedule 4 one_le_four) ∧
    (cayleySchedule 4 one_le_four).length = 16 ∧
    crossBlockCount (W := 4) (B := 4) one_le_four (cayleySchedule 4 one_le_four) = 3 :=
  cayley_ZBxZ4_exact_optimal 4 one_le_four

end CayleyTopL


end
#print axioms CayleyTopL.schedule_topL_iff_covering
#print axioms CayleyTopL.zero_blend_rounds_lower_bound
#print axioms CayleyTopL.cyclic_schedule_topL_sound
#print axioms CayleyTopL.cross_block_lower_bound
#print axioms CayleyTopL.cayley_ZBxZ4_topL_sound
#print axioms CayleyTopL.cayley_ZBxZ4_exact_optimal
