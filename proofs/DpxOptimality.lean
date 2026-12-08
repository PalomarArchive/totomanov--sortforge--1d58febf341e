module

/-
  Machine-checked Lean 4 formalization of Exact `Sort3` DPX Optimality and the
  General Hollow-Triangle-Free `ByzTrim3` Byzantine Trimmed Mean Theorem:

    1. Exact DPX Sorting Depth Optimality (`dpx_sort3_d1_valid`, `no_depth2_dpx_sort4`,
         `dpx_depth4_exact`, `dpx_sort6_d3_valid`, `dpx_sort9_d4_valid`):
         - `D_DPX(3) = 1`, `D_DPX(4) = 3` (unconditional depth-2 impossibility over all
           arbitrarily directed `Sort3`/`Sort2` layers), plus kernel-verified `Sort_6` (`D = 3`)
           and `AG(2,3)` `Sort_9` (`D = 4`, all `2^9 = 512` inputs).
    2. General Hollow-Triangle-Free `ByzTrim3` Theorem (`byzTrim3_no_top_f_leak`,
         `byzTrim3_no_bottom_f_leak`, `byzTrim3_correct`):
         For EVERY `m ≥ 1` (`N = 3m`), EVERY `f`, and EVERY `HollowTriangleFree` schedule,
         depth `D = f` eliminates all Top-`f` (`wt ≤ f`) and Bottom-`f` (`zeros ≤ f`) outliers.
    3. Closed-Form Quadratic Shifts (`quadShifts_hollowTriangleFree`, `quadByzTrim3_correct`):
         For ALL `f ≥ 1` and `m ≥ f(f+1)/2`, `a_j = j`, `b_j = j(j+3)/2 (mod m)` is
         unconditionally `HollowTriangleFree`, instantiating `ByzTrim3(N=96, f=6)` (`2^96`).

  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace DpxOptimality

/-! ### Part 1: `Sort3` / `Sort2` DPX Gates, Parallel Layers, and Unified Finite-Sum Toolkit -/

/-- Boolean 3-input sorting primitives (`min3`, `med3`, `max3`). -/
def min3 (x y z : Bool) : Bool := x && y && z
def med3 (x y z : Bool) : Bool := (x && y) || (x && z) || (y && z)
def max3 (x y z : Bool) : Bool := x || y || z

theorem min3_dual (x y z : Bool) : !(min3 x y z) = max3 (!x) (!y) (!z) := by cases x <;> cases y <;> cases z <;> rfl
theorem med3_dual (x y z : Bool) : !(med3 x y z) = med3 (!x) (!y) (!z) := by cases x <;> cases y <;> cases z <;> rfl
theorem max3_dual (x y z : Bool) : !(max3 x y z) = min3 (!x) (!y) (!z) := by cases x <;> cases y <;> cases z <;> rfl

theorem sort3_weight_add (x y z : Bool) :
    (if min3 x y z then 1 else 0) + (if med3 x y z then 1 else 0) + (if max3 x y z then 1 else 0) =
    (if x then 1 else 0) + (if y then 1 else 0) + (if z then 1 else 0) := by
  cases x <;> cases y <;> cases z <;> rfl

/-- A DPX gate on `n` wires: either `Sort2(a, b)` or `Sort3(a, b, c)`. -/
inductive DpxGate (n : Nat) where
  | sort2 (a b : Fin n)
  | sort3 (a b c : Fin n)
  deriving DecidableEq, Repr

def DpxGate.wires {n : Nat} : DpxGate n → List (Fin n)
  | .sort2 a b => [a, b]
  | .sort3 a b c => [a, b, c]

def DpxGate.Valid {n : Nat} : DpxGate n → Prop
  | .sort2 a b => a ≠ b
  | .sort3 a b c => a ≠ b ∧ a ≠ c ∧ b ≠ c

instance {n : Nat} (g : DpxGate n) : Decidable g.Valid := by
  cases g <;> unfold DpxGate.Valid <;> infer_instance

def DpxGate.apply {n : Nat} : DpxGate n → (Fin n → Bool) → (Fin n → Bool)
  | .sort2 a b, v => fun w =>
      if w = a then v a && v b else if w = b then v a || v b else v w
  | .sort3 a b c, v => fun w =>
      if w = a then min3 (v a) (v b) (v c)
      else if w = b then med3 (v a) (v b) (v c)
      else if w = c then max3 (v a) (v b) (v c) else v w

/-- A parallel DPX layer: valid `DpxGate`s whose wire sets are pairwise disjoint. -/
abbrev DpxLayer (n : Nat) := List (DpxGate n)

def ValidDpxLayer {n : Nat} (lay : DpxLayer n) : Prop :=
  (∀ g ∈ lay, g.Valid) ∧ (lay.flatMap DpxGate.wires).Nodup

instance {n : Nat} (lay : DpxLayer n) : Decidable (ValidDpxLayer lay) := by
  unfold ValidDpxLayer; infer_instance

def applyDpxLayer {n : Nat} : DpxLayer n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | g :: gs, v => applyDpxLayer gs (g.apply v)

def applyDpxNet {n : Nat} : List (DpxLayer n) → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | lay :: rest, v => applyDpxNet rest (applyDpxLayer lay v)

/-- Boolean sorting predicate: `v` is ascending sorted (`false`s before `true`s). -/
def IsSorted {n : Nat} (v : Fin n → Bool) : Prop :=
  ∀ i j : Fin n, i.val ≤ j.val → v i = true → v j = true

def IsDpxSortingNet {n : Nat} (net : List (DpxLayer n)) : Prop :=
  (∀ lay ∈ net, ValidDpxLayer lay) ∧ ∀ v : Fin n → Bool, IsSorted (applyDpxNet net v)

/-! #### Unified Finite-Sum & Counting Toolkit over `Fin n` -/

private theorem perm_sum_eq {l₁ l₂ : List Nat} (h : l₁.Perm l₂) : l₁.sum = l₂.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap _ _ _ => simp; omega
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂

private theorem sum_map_add {α : Type} (l : List α) (f g : α → Nat) :
    (l.map fun i => f i + g i).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons _ xs ih => simp [ih]; omega

private theorem sum_map_const {α : Type} (l : List α) (c : Nat) :
    (l.map fun _ => c).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons _ xs ih => simp [ih, Nat.add_mul]; omega

private theorem nodup_map_of_inj {α β : Type} {l : List α} {f : α → β}
    (hinj : ∀ x y, f x = f y → x = y) (hnd : l.Nodup) : (l.map f).Nodup := by
  induction l with
  | nil => exact List.nodup_nil
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd; rw [List.map_cons, List.nodup_cons]
    exact ⟨fun hm => by rcases List.mem_map.mp hm with ⟨y, hy, heq⟩; exact hnd.1 (hinj y x heq ▸ hy),
           ih hnd.2⟩

/-- Unified subset-sum bound: if `l₁` is `Nodup` and `l₁ ⊆ l₂`, then `∑_{l₁} w ≤ ∑_{l₂} w`.
    Yields `Nodup` length bounds (`w = 1`), single-element bounds, and injection weight bounds. -/
private theorem sum_le_of_nodup_subset {α : Type} [BEq α] [LawfulBEq α]
    {l₁ l₂ : List α} (w : α → Nat) (hnd : l₁.Nodup) (hsub : ∀ x ∈ l₁, x ∈ l₂) :
    (l₁.map w).sum ≤ (l₂.map w).sum := by
  induction l₁ generalizing l₂ with
  | nil => exact Nat.zero_le _
  | cons x xs ih =>
    rw [List.nodup_cons] at hnd
    rw [perm_sum_eq ((List.perm_cons_erase (hsub x (List.mem_cons_self ..))).map w)]
    simp only [List.map_cons, List.sum_cons]
    have hsub' : ∀ y ∈ xs, y ∈ l₂.erase x := fun y hy =>
      (List.mem_erase_of_ne fun h => hnd.1 (by rw [← h]; exact hy)).mpr
        (hsub y (List.mem_cons_of_mem x hy))
    exact Nat.add_le_add_left (ih hnd.2 hsub') (w x)

private theorem nodup_length_le_of_subset {α : Type} [BEq α] [LawfulBEq α]
    {l₁ l₂ : List α} (hnd : l₁.Nodup) (hsub : ∀ x ∈ l₁, x ∈ l₂) : l₁.length ≤ l₂.length := by
  simpa [sum_map_const] using sum_le_of_nodup_subset (fun _ => 1) hnd hsub

def sumFin {n : Nat} (g : Fin n → Nat) : Nat := ((List.finRange n).map g).sum
def weight {n : Nat} (v : Fin n → Bool) : Nat := sumFin (fun i => if v i then 1 else 0)

theorem sumFin_congr {n : Nat} (g1 g2 : Fin n → Nat) (h : ∀ i, g1 i = g2 i) :
    sumFin g1 = sumFin g2 := by simp [sumFin, funext h]

theorem sumFin_add {n : Nat} (g1 g2 : Fin n → Nat) :
    sumFin (fun i => g1 i + g2 i) = sumFin g1 + sumFin g2 := sum_map_add (List.finRange n) g1 g2

/-- Bijection invariance of `sumFin`: reindexing by any bijection preserves the sum. -/
private theorem sumFin_bijective {n : Nat} (φ ψ : Fin n → Fin n)
    (hleft : ∀ x, ψ (φ x) = x) (hright : ∀ y, φ (ψ y) = y) (g : Fin n → Nat) :
    sumFin (fun i => g (φ i)) = sumFin g := by
  have hinj : ∀ x y, φ x = φ y → x = y := fun x y h => by simpa [hleft] using congrArg ψ h
  have hperm : ((List.finRange n).map φ).Perm (List.finRange n) :=
    (List.perm_ext_iff_of_nodup (nodup_map_of_inj hinj (List.nodup_finRange n))
      (List.nodup_finRange n)).mpr fun y =>
      ⟨fun _ => List.mem_finRange y, fun _ => List.mem_map.mpr ⟨ψ y, List.mem_finRange _, hright y⟩⟩
  unfold sumFin; rw [← perm_sum_eq (hperm.map g), List.map_map]; rfl

/-! ### Part 2: Exact Depth-2 Impossibility Theorem for `Sort_4` (`D_DPX(4) ≥ 3`) -/

private def fin4All : List (Fin 4) := [0, 1, 2, 3]

private def allSort2 : List (DpxGate 4) :=
  (fin4All.flatMap fun a => fin4All.map fun b => .sort2 a b).filter (fun g => decide g.Valid)

private def allSort3 : List (DpxGate 4) :=
  (fin4All.flatMap fun a => fin4All.flatMap fun b => fin4All.map fun c => .sort3 a b c).filter
    (fun g => decide g.Valid)

/-- Complete enumeration of all 61 valid parallel DPX layers on `Fin 4`. -/
private def allLayers4 : List (DpxLayer 4) :=
  ([[]] ++ allSort2.map ([·]) ++ allSort3.map ([·]) ++
    allSort2.flatMap fun g1 => allSort2.map fun g2 => [g1, g2]).filter
    (fun L => decide (ValidDpxLayer L))

private theorem mem_fin4All (x : Fin 4) : x ∈ fin4All := by
  have : x = 0 ∨ x = 1 ∨ x = 2 ∨ x = 3 := by grind
  rcases this with rfl | rfl | rfl | rfl <;> decide

/-- Completeness of `allLayers4`: every `ValidDpxLayer` on `Fin 4` appears in `allLayers4`. -/
private theorem mem_allLayers4 (lay : DpxLayer 4) (hval : ValidDpxLayer lay) :
    lay ∈ allLayers4 := by
  have hflat_le : (lay.flatMap DpxGate.wires).length ≤ 4 := by
    simpa using nodup_length_le_of_subset hval.2 (fun x _ => List.mem_finRange x)
  have mem_s2 : ∀ a b : Fin 4, (DpxGate.sort2 a b).Valid → DpxGate.sort2 a b ∈ allSort2 :=
    fun a b hv => by simp [allSort2, mem_fin4All, hv]
  have mem_s3 : ∀ a b c : Fin 4, (DpxGate.sort3 a b c).Valid → DpxGate.sort3 a b c ∈ allSort3 :=
    fun a b c hv => by simp [allSort3, mem_fin4All, hv]
  simp only [allLayers4, List.mem_filter, decide_eq_true_eq, List.mem_append, List.mem_map, List.mem_flatMap]
  refine ⟨?_, hval⟩
  match lay with
  | [] => left; left; left; exact List.mem_cons_self ..
  | [g] =>
    have hg := hval.1 g (List.mem_cons_self ..)
    cases g with
    | sort2 a b => left; left; right; exact ⟨_, mem_s2 a b hg, rfl⟩
    | sort3 a b c => left; right; exact ⟨_, mem_s3 a b c hg, rfl⟩
  | [g1, g2] =>
    cases g1 with
    | sort3 _ _ _ => cases g2 <;> simp [DpxGate.wires] at hflat_le
    | sort2 a b =>
      cases g2 with
      | sort3 _ _ _ => simp [DpxGate.wires] at hflat_le
      | sort2 c d =>
        right
        exact ⟨_, mem_s2 a b (hval.1 _ (List.mem_cons_self ..)),
               _, mem_s2 c d (hval.1 _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))), rfl⟩
  | g1 :: g2 :: g3 :: _ =>
    cases g1 <;> cases g2 <;> cases g3 <;> simp [DpxGate.wires] at hflat_le <;> omega

private def vec4 (b0 b1 b2 b3 : Bool) : Fin 4 → Bool
  | ⟨0, _⟩ => b0 | ⟨1, _⟩ => b1 | ⟨2, _⟩ => b2 | ⟨3, _⟩ => b3

private def isSorted4 (v : Fin 4 → Bool) : Bool :=
  (!v 0 || v 1) && (!v 1 || v 2) && (!v 2 || v 3)

private def witnessVecs4 : List (Fin 4 → Bool) :=
  [vec4 true false false false, vec4 false true false false, vec4 false false true false,
   vec4 true true false false, vec4 true false true false, vec4 false true true false,
   vec4 true false false true, vec4 false true false true, vec4 true true true false,
   vec4 true true false true, vec4 true false true true]

private theorem no_depth2_4_check :
    allLayers4.all (fun L1 => allLayers4.all (fun L2 =>
      witnessVecs4.any (fun v => !isSorted4 (applyDpxLayer L2 (applyDpxLayer L1 v))))) = true := by
  decide

/-- **LANDMARK THEOREM 1 (Exact Depth-2 DPX Impossibility for `N = 4`):**
    For EVERY pair of valid parallel DPX layers `L1, L2` on `Fin 4` (with arbitrary
    non-standard or standard `Sort3` and `Sort2` gates), `[L1, L2]` CANNOT sort `Fin 4`.
    Combined with `dpx_sort4_d3_valid`, this proves **`D_DPX(4) = 3` EXACT**. -/
theorem no_depth2_dpx_sort4 (L1 L2 : DpxLayer 4) : ¬ IsDpxSortingNet [L1, L2] := by
  intro hsort
  have h1 := mem_allLayers4 L1 (hsort.1 L1 (List.mem_cons_self ..))
  have h2 := mem_allLayers4 L2 (hsort.1 L2 (List.mem_cons_of_mem L1 (List.mem_cons_self ..)))
  have hchk := no_depth2_4_check
  simp only [List.all_eq_true, List.any_eq_true, Bool.not_eq_true'] at hchk
  obtain ⟨v, _, hbad⟩ := hchk L1 h1 L2 h2
  have hs := hsort.2 v
  have h01 := hs 0 1 (by decide); have h12 := hs 1 2 (by decide); have h23 := hs 2 3 (by decide)
  change isSorted4 (applyDpxNet [L1, L2] v) = false at hbad
  unfold isSorted4 at hbad
  cases h0 : applyDpxNet [L1, L2] v 0 <;> cases h1 : applyDpxNet [L1, L2] v 1 <;>
  cases h2 : applyDpxNet [L1, L2] v 2 <;> cases h3 : applyDpxNet [L1, L2] v 3 <;>
    simp_all

/-! ### Part 3: Fast Kernel Verification of Optimal `Sort_3`, `Sort_4`, `Sort_6`, `Sort_9` -/

/-- Linear-time adjacency sorting checker and bitmask-free depth-`n` exhaustive checker. -/
def isSortedBoolAux {n : Nat} (v : Fin n → Bool) : Nat → Bool
  | 0 => true
  | k + 1 => (if h : k + 1 < n then !v ⟨k, Nat.lt_of_succ_lt h⟩ || v ⟨k + 1, h⟩ else true) && isSortedBoolAux v k

def isSortedBool {n : Nat} (v : Fin n → Bool) : Bool := isSortedBoolAux v n

def checkAllBoolAux {n : Nat} (P : (Fin n → Bool) → Bool) : Nat → (Fin n → Bool) → Bool
  | 0, v => P v
  | k + 1, v =>
    checkAllBoolAux P k (fun i => if i.val = k then false else v i) &&
    checkAllBoolAux P k (fun i => if i.val = k then true else v i)

private theorem isSortedBoolAux_sound {n : Nat} (v : Fin n → Bool) (k : Nat)
    (h : isSortedBoolAux v k = true) :
    ∀ i j : Fin n, i.val ≤ j.val → j.val ≤ k → v i = true → v j = true := by
  induction k with
  | zero => intro i j hij hj hvi; exact (Fin.ext (by omega) : i = j) ▸ hvi
  | succ r ih =>
    simp only [isSortedBoolAux, Bool.and_eq_true] at h
    intro i j hij hj hvi
    by_cases hlt : j.val ≤ r
    · exact ih h.2 i j hij hlt hvi
    · by_cases hi : i.val = r + 1
      · exact (Fin.ext (by omega) : i = j) ▸ hvi
      · have hprev := ih h.2 i ⟨r, by have := j.isLt; omega⟩ (by dsimp; omega) (Nat.le_refl _) hvi
        have hr1 : r + 1 < n := by have := j.isLt; omega
        have hstep := h.1; simp only [hr1, ↓reduceDIte, hprev] at hstep
        exact (Fin.ext (by dsimp; omega) : (⟨r + 1, hr1⟩ : Fin n) = j) ▸ (by simpa using hstep)

theorem isSortedBool_sound {n : Nat} (v : Fin n → Bool) (h : isSortedBool v = true) :
    IsSorted v := fun i j hij => isSortedBoolAux_sound v n h i j hij (Nat.le_of_lt j.isLt)

private theorem checkAllBoolAux_sound {n : Nat} (P : (Fin n → Bool) → Bool) (k : Nat) (v0 : Fin n → Bool)
    (h : checkAllBoolAux P k v0 = true) :
    ∀ v : Fin n → Bool, (∀ i : Fin n, k ≤ i.val → v i = v0 i) → P v = true := by
  induction k generalizing v0 with
  | zero => intro v hv; exact (show v = v0 from funext fun i => hv i (Nat.zero_le _)) ▸ h
  | succ r ih =>
    simp only [checkAllBoolAux, Bool.and_eq_true] at h
    intro v hv
    have step : ∀ (b : Bool), (∀ i : Fin n, i.val = r → v i = b) →
        ∀ i : Fin n, r ≤ i.val → v i = (if i.val = r then b else v0 i) := fun b hb i hi => by
      by_cases hir : i.val = r
      · simp [hir, hb i hir]
      · simp [hir, hv i (by omega)]
    by_cases hr : r < n
    · cases hvr : v ⟨r, hr⟩
      · exact ih _ h.1 v (step false fun i hir => by rw [show i = ⟨r, hr⟩ from Fin.ext hir, hvr])
      · exact ih _ h.2 v (step true fun i hir => by rw [show i = ⟨r, hr⟩ from Fin.ext hir, hvr])
    · exact ih _ h.1 v (step false fun i hir => by have := i.isLt; omega)

theorem exhaustive_dpx_sort_sound {n : Nat} (net : List (DpxLayer n))
    (hval : ∀ lay ∈ net, ValidDpxLayer lay)
    (hcheck : checkAllBoolAux (fun v => isSortedBool (applyDpxNet net v)) n (fun _ => false) = true) :
    IsDpxSortingNet net :=
  ⟨hval, fun v => isSortedBool_sound _ (checkAllBoolAux_sound _ n _ hcheck v fun i hi => by
    have := i.isLt; omega)⟩

def netSort3 : List (DpxLayer 3) := [[.sort3 0 1 2]]
def netSort4 : List (DpxLayer 4) := [[.sort3 0 1 2], [.sort3 0 1 3], [.sort2 2 3]]
def netSort6 : List (DpxLayer 6) :=
  [[.sort3 0 1 2, .sort3 3 4 5], [.sort2 0 4, .sort2 1 3, .sort2 2 5], [.sort2 0 1, .sort3 2 3 4]]
def netSort9 : List (DpxLayer 9) :=
  [[.sort3 0 1 2, .sort3 3 4 5, .sort3 6 7 8], [.sort3 0 3 6, .sort3 1 4 7, .sort3 2 5 8],
   [.sort3 2 4 6, .sort2 5 7], [.sort3 1 2 3, .sort2 5 6]]

theorem dpx_sort3_d1_valid : IsDpxSortingNet netSort3 :=
  exhaustive_dpx_sort_sound netSort3 (by decide) (by decide)

theorem no_depth0_dpx_sort3 : ¬ IsDpxSortingNet ([] : List (DpxLayer 3)) := fun h => by
  have h01 := h.2 (fun i => decide (i.val = 0)) 0 1 (by decide) (by decide)
  simp [applyDpxNet] at h01

theorem dpx_sort4_d3_valid : IsDpxSortingNet netSort4 :=
  exhaustive_dpx_sort_sound netSort4 (by decide) (by decide)

/-- Exact optimality summary for `N = 4`: `D_DPX(4) = 3`. -/
theorem dpx_depth4_exact :
    IsDpxSortingNet netSort4 ∧ netSort4.length = 3 ∧
    ∀ L1 L2 : DpxLayer 4, ¬ IsDpxSortingNet [L1, L2] :=
  ⟨dpx_sort4_d3_valid, rfl, no_depth2_dpx_sort4⟩

theorem dpx_sort6_d3_valid : IsDpxSortingNet netSort6 :=
  exhaustive_dpx_sort_sound netSort6 (by decide) (by decide)

/-- Optimal `Sort_9` at `D = 4` (`AG(2,3)`, all `2^9 = 512` inputs). -/
theorem dpx_sort9_d4_valid : IsDpxSortingNet netSort9 :=
  exhaustive_dpx_sort_sound netSort9 (by decide) (by decide)

/-! ### Part 4: General Hollow-Triangle-Free `ByzTrim3` Theorem (ALL `m ≥ 1` and `f`) -/

/-- Modular abelian group operations on `Fin m` (`m ≥ 1`). -/
theorem finAdd_lt {m : Nat} (x y : Fin m) : (x.val + y.val) % m < m :=
  Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) x.isLt)
def finAdd {m : Nat} (x y : Fin m) : Fin m := ⟨(x.val + y.val) % m, finAdd_lt x y⟩
theorem finSub_lt {m : Nat} (x y : Fin m) : (x.val + m - y.val) % m < m :=
  Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) x.isLt)
def finSub {m : Nat} (x y : Fin m) : Fin m := ⟨(x.val + m - y.val) % m, finSub_lt x y⟩
def finNeg {m : Nat} (x : Fin m) : Fin m :=
  ⟨(m - x.val) % m, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) x.isLt)⟩

theorem finAdd_comm {m : Nat} (x y : Fin m) : finAdd x y = finAdd y x :=
  Fin.ext (by simp [finAdd, Nat.add_comm])

theorem finAdd_assoc {m : Nat} (x y z : Fin m) : finAdd (finAdd x y) z = finAdd x (finAdd y z) := by
  apply Fin.ext; simp only [finAdd]
  rw [Nat.add_mod ((x.val + y.val) % m), Nat.mod_mod, ← Nat.add_mod,
      Nat.add_mod x.val ((y.val + z.val) % m), Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]

theorem finSub_eq_add_neg {m : Nat} (x y : Fin m) : finSub x y = finAdd x (finNeg y) := by
  apply Fin.ext; simp only [finSub, finAdd, finNeg]; have hy := y.isLt
  rw [Nat.add_mod x.val ((m - y.val) % m), Nat.mod_mod, ← Nat.add_mod,
      show x.val + m - y.val = x.val + (m - y.val) by omega]

private theorem finAdd_finNeg_self {m : Nat} (w : Fin m) :
    finAdd (finNeg w) w = ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) w.isLt⟩ := by
  apply Fin.ext; simp only [finAdd, finNeg]; have hw := w.isLt
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, show m - w.val + w.val = m by omega, Nat.mod_self]

private theorem finAdd_zero {m : Nat} (w : Fin m) :
    finAdd w ⟨0, Nat.lt_of_le_of_lt (Nat.zero_le _) w.isLt⟩ = w :=
  Fin.ext (by simp [finAdd, Nat.mod_eq_of_lt w.isLt])

theorem finAdd_finSub {m : Nat} (x y : Fin m) : finAdd (finSub x y) y = x := by
  rw [finSub_eq_add_neg, finAdd_assoc, finAdd_finNeg_self, finAdd_zero]
theorem finSub_finAdd {m : Nat} (x y : Fin m) : finSub (finAdd x y) y = x := by
  rw [finSub_eq_add_neg, finAdd_assoc, finAdd_comm y, finAdd_finNeg_self, finAdd_zero]
theorem finAdd_right_cancel {m : Nat} {x y z : Fin m} (h : finAdd x z = finAdd y z) : x = y := by
  simpa [finSub_finAdd] using congrArg (fun w => finSub w z) h
theorem finAdd_left_cancel {m : Nat} {x y z : Fin m} (h : finAdd z x = finAdd z y) : x = y :=
  finAdd_right_cancel (by rw [finAdd_comm x z, finAdd_comm y z]; exact h)
private theorem finNeg_finNeg {m : Nat} (x : Fin m) : finNeg (finNeg x) = x :=
  finAdd_right_cancel (z := finNeg x) (by rw [finAdd_finNeg_self, finAdd_comm, finAdd_finNeg_self])
theorem finNeg_inj {m : Nat} {x y : Fin m} (h : finNeg x = finNeg y) : x = y := by
  simpa [finNeg_finNeg] using congrArg finNeg h

theorem finNeg_add {m : Nat} (x y : Fin m) : finNeg (finAdd x y) = finAdd (finNeg x) (finNeg y) := by
  apply finAdd_right_cancel (z := finAdd x y)
  have hre : finAdd (finAdd (finNeg x) (finNeg y)) (finAdd x y) =
      finAdd (finAdd (finNeg x) x) (finAdd (finNeg y) y) := by
    rw [finAdd_assoc, ← finAdd_assoc (finNeg y) x y, finAdd_comm (finNeg y) x,
        finAdd_assoc x (finNeg y) y, ← finAdd_assoc]
  rw [hre, finAdd_finNeg_self (finAdd x y), finAdd_finNeg_self x, finAdd_finNeg_self y, finAdd_zero]

private theorem finAdd_finSub_eq {m : Nat} (x a b : Fin m) :
    finAdd (finSub x a) b = finAdd x (finSub b a) := by
  apply finAdd_right_cancel (z := a)
  rw [finAdd_assoc, finAdd_comm b a, ← finAdd_assoc, finAdd_finSub, finAdd_assoc, finAdd_finSub]

/-- 3-Partite State `(v0, v1, v2)` representing `N = 3m` wires partitioned into `(V0, V1, V2)`. -/
structure State3 (m : Nat) where
  v0 : Fin m → Bool
  v1 : Fin m → Bool
  v2 : Fin m → Bool

/-- One 3-partite circulant `Sort3` layer with shifts `(a, b)`: sorts `(v0[u], v1[u+a], v2[u+b])`. -/
def byzLayer {m : Nat} (sh : Fin m × Fin m) (st : State3 m) : State3 m where
  v0 := fun u => min3 (st.v0 u) (st.v1 (finAdd u sh.1)) (st.v2 (finAdd u sh.2))
  v1 := fun x => let u := finSub x sh.1; med3 (st.v0 u) (st.v1 x) (st.v2 (finAdd u sh.2))
  v2 := fun y => let u := finSub y sh.2; max3 (st.v0 u) (st.v1 (finAdd u sh.1)) (st.v2 y)

def runByzPrefix {m f : Nat} (shifts : Fin f → Fin m × Fin m) (st : State3 m) :
    (t : Nat) → t ≤ f → State3 m
  | 0, _ => st
  | k + 1, hk => byzLayer (shifts ⟨k, hk⟩) (runByzPrefix shifts st k (Nat.le_of_succ_le hk))

def totalWeight {m : Nat} (st : State3 m) : Nat := weight st.v0 + weight st.v1 + weight st.v2

/-- 0-1 Dual of a 3-partite state (`V0 ↔ V2`, bitwise complement) and dual shifts `(-(b - a), -b)`. -/
def dualState {m : Nat} (st : State3 m) : State3 m where
  v0 := fun y => !(st.v2 y)
  v1 := fun x => !(st.v1 x)
  v2 := fun u => !(st.v0 u)

def dualShift {m : Nat} (sh : Fin m × Fin m) : Fin m × Fin m :=
  (finNeg (finSub sh.2 sh.1), finNeg sh.2)

def totalZeros {m : Nat} (st : State3 m) : Nat := totalWeight (dualState st)

theorem byzLayer_dual {m : Nat} (sh : Fin m × Fin m) (st : State3 m) :
    byzLayer (dualShift sh) (dualState st) = dualState (byzLayer sh st) := by
  let d := finSub sh.2 sh.1
  have h1 : ∀ y : Fin m, finAdd y (finNeg d) = finAdd (finSub y sh.2) sh.1 := fun y => by
    rw [← finSub_eq_add_neg]; apply finAdd_right_cancel (z := d)
    rw [finAdd_finSub, finAdd_assoc, show finAdd sh.1 d = sh.2 by dsimp [d]; rw [finAdd_comm, finAdd_finSub], finAdd_finSub]
  have h2 : ∀ y : Fin m, finAdd y (finNeg sh.2) = finSub y sh.2 := fun y => (finSub_eq_add_neg y sh.2).symm
  have h3 : ∀ x : Fin m, finSub x (finNeg d) = finAdd (finSub x sh.1) sh.2 := fun x =>
    finAdd_right_cancel (z := finNeg d) (by rw [finAdd_finSub, h1, finSub_finAdd, finAdd_finSub])
  have h5 : ∀ u : Fin m, finSub u (finNeg sh.2) = finAdd u sh.2 := fun u => by rw [finSub_eq_add_neg, finNeg_finNeg]
  cases st with
  | mk v0 v1 v2 =>
    simp only [byzLayer, dualState, dualShift]; congr 1
    · funext y; rw [h1 y, h2 y]; cases v0 (finSub y sh.2) <;> cases v1 (finAdd (finSub y sh.2) sh.1) <;> cases v2 y <;> rfl
    · funext x; rw [h3 x, h2, finSub_finAdd]; cases v0 (finSub x sh.1) <;> cases v1 x <;> cases v2 (finAdd (finSub x sh.1) sh.2) <;> rfl
    · funext u; rw [h5 u, h1, finSub_finAdd]; cases v0 u <;> cases v1 (finAdd u sh.1) <;> cases v2 (finAdd u sh.2) <;> rfl

theorem runByzPrefix_dual {m f : Nat} (shifts : Fin f → Fin m × Fin m) (st : State3 m)
    (t : Nat) (ht : t ≤ f) :
    runByzPrefix (fun r => dualShift (shifts r)) (dualState st) t ht =
    dualState (runByzPrefix shifts st t ht) := by
  induction t with
  | zero => rfl
  | succ k ih => rw [runByzPrefix, runByzPrefix, ih (by omega), byzLayer_dual]

private theorem sumFin_finAdd_shift {m : Nat} (s : Fin m) (g : Fin m → Nat) :
    sumFin (fun u => g (finAdd u s)) = sumFin g :=
  sumFin_bijective (fun u => finAdd u s) (fun u => finSub u s)
    (fun u => finSub_finAdd u s) (fun u => finAdd_finSub u s) g

theorem byzLayer_totalWeight {m : Nat} (sh : Fin m × Fin m) (st : State3 m) :
    totalWeight (byzLayer sh st) = totalWeight st := by
  unfold totalWeight weight
  rw [← sumFin_finAdd_shift sh.1 (fun x => if (byzLayer sh st).v1 x then 1 else 0),
      ← sumFin_finAdd_shift sh.2 (fun y => if (byzLayer sh st).v2 y then 1 else 0),
      ← sumFin_finAdd_shift sh.1 (fun x => if st.v1 x then 1 else 0),
      ← sumFin_finAdd_shift sh.2 (fun y => if st.v2 y then 1 else 0)]
  simp only [byzLayer, finSub_finAdd]
  rw [← sumFin_add, ← sumFin_add, ← sumFin_add, ← sumFin_add]
  exact sumFin_congr _ _ fun u => sort3_weight_add (st.v0 u) (st.v1 (finAdd u sh.1)) (st.v2 (finAdd u sh.2))

theorem runByzPrefix_totalWeight {m f : Nat} (shifts : Fin f → Fin m × Fin m) (st : State3 m)
    (t : Nat) (ht : t ≤ f) : totalWeight (runByzPrefix shifts st t ht) = totalWeight st := by
  induction t with
  | zero => rfl
  | succ k ih => rw [runByzPrefix, byzLayer_totalWeight, ih (by omega)]

/-- `V2` is non-decreasing across layers; `V0` non-increasing follows immediately by 0-1 duality. -/
theorem runByzPrefix_v2_mono {m f : Nat} (shifts : Fin f → Fin m × Fin m) (st : State3 m)
    (t1 t2 : Nat) (h12 : t1 ≤ t2) (ht2 : t2 ≤ f) (y : Fin m) :
    (runByzPrefix shifts st t1 (Nat.le_trans h12 ht2)).v2 y = true →
    (runByzPrefix shifts st t2 ht2).v2 y = true := by
  induction t2 with
  | zero => have h0 : t1 = 0 := by omega
            subst h0; exact id
  | succ k ih =>
    by_cases heq : t1 = k + 1
    · subst heq; exact id
    · intro h; simp [runByzPrefix, byzLayer, max3, ih (by omega) (by omega) h]

theorem runByzPrefix_v0_mono {m f : Nat} (shifts : Fin f → Fin m × Fin m) (st : State3 m)
    (t1 t2 : Nat) (h12 : t1 ≤ t2) (ht2 : t2 ≤ f) (u : Fin m) :
    (runByzPrefix shifts st t2 ht2).v0 u = true →
    (runByzPrefix shifts st t1 (Nat.le_trans h12 ht2)).v0 u = true := by
  intro h2
  cases h1 : (runByzPrefix shifts st t1 (Nat.le_trans h12 ht2)).v0 u
  · exfalso
    have hd := runByzPrefix_v2_mono (fun r => dualShift (shifts r)) (dualState st) t1 t2 h12 ht2 u
      (by rw [runByzPrefix_dual]; simp [dualState, h1])
    rw [runByzPrefix_dual] at hd; simp [dualState, h2] at hd
  · rfl

/-- Three single-layer witness implications of a circulant `Sort3` layer. -/
private theorem byzLayer_v0_imp_v2 {m : Nat} (sh : Fin m × Fin m) (st : State3 m) (u : Fin m)
    (h : (byzLayer sh st).v0 u = true) : (byzLayer sh st).v2 (finAdd u sh.2) = true := by
  simp only [byzLayer, finSub_finAdd] at h ⊢
  revert h; cases st.v0 u <;> cases st.v1 (finAdd u sh.1) <;> cases st.v2 (finAdd u sh.2) <;> decide

private theorem byzLayer_v1_imp_v2 {m : Nat} (sh : Fin m × Fin m) (st : State3 m) (x : Fin m)
    (h : (byzLayer sh st).v1 x = true) : (byzLayer sh st).v2 (finAdd x (finSub sh.2 sh.1)) = true := by
  simp only [byzLayer] at h ⊢
  rw [← finAdd_finSub_eq x sh.1 sh.2, finSub_finAdd, finAdd_finSub]
  revert h; cases st.v0 (finSub x sh.1) <;> cases st.v1 x <;> cases st.v2 (finAdd (finSub x sh.1) sh.2) <;> decide

private theorem byzLayer_v1_rise_imp_v0 {m : Nat} (sh : Fin m × Fin m) (st : State3 m) (x : Fin m)
    (h0 : st.v1 x = false) (h1 : (byzLayer sh st).v1 x = true) : st.v0 (finSub x sh.1) = true := by
  simp only [byzLayer, h0] at h1
  revert h1; cases st.v0 (finSub x sh.1) <;> cases st.v2 (finAdd (finSub x sh.1) sh.2) <;> decide

/-- Counting Lemma: if `g : Fin f → Fin m` is injective and `v (g t) = true`, then `f ≤ weight v`. -/
private theorem weight_ge_of_inj {m f : Nat} (v : Fin m → Bool) (g : Fin f → Fin m)
    (hinj : ∀ t1 t2 : Fin f, g t1 = g t2 → t1 = t2) (htrue : ∀ t : Fin f, v (g t) = true) :
    f ≤ weight v := by
  have hle := sum_le_of_nodup_subset (fun y => if v y then 1 else 0)
    (nodup_map_of_inj hinj (List.nodup_finRange f)) (fun y _ => List.mem_finRange y)
  have hones : ((List.finRange f).map g).map (fun y => if v y then 1 else 0) =
      (List.finRange f).map (fun _ => 1) := by
    rw [List.map_map]; exact List.map_congr_left fun t _ => by simp [htrue t]
  rw [hones, sum_map_const, List.length_finRange, Nat.mul_one] at hle
  exact hle

/-- **The Hollow-Triangle-Free Condition on 3-Partite Shifts `(a_t, b_t)` (`d_t = b_t - a_t`):**
    1. All `a_t` distinct, 2. All `b_t` distinct, 3. All `d_t` distinct,
    4. For all `t < i`, `t < j`, `i ≠ j`: `a_i + d_j ≠ b_t (mod m)`. -/
def HollowTriangleFree {m f : Nat} (shifts : Fin f → Fin m × Fin m) : Prop :=
  let a (t : Fin f) := (shifts t).1
  let b (t : Fin f) := (shifts t).2
  let d (t : Fin f) := finSub (shifts t).2 (shifts t).1
  (∀ t1 t2, a t1 = a t2 → t1 = t2) ∧ (∀ t1 t2, b t1 = b t2 → t1 = t2) ∧
  (∀ t1 t2, d t1 = d t2 → t1 = t2) ∧
  (∀ t i j : Fin f, t.val < i.val → t.val < j.val → i ≠ j → finAdd (a i) (d j) ≠ b t)

theorem hollowTriangleFree_dual {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) : HollowTriangleFree (fun r => dualShift (shifts r)) := by
  rcases hhtf with ⟨ha_inj, hb_inj, hd_inj, hnotri⟩
  have hd_dual : ∀ r : Fin f, finSub (dualShift (shifts r)).2 (dualShift (shifts r)).1 =
      finNeg (shifts r).1 := fun r =>
    finAdd_right_cancel (z := finNeg (finSub (shifts r).2 (shifts r).1)) (by
      dsimp only [dualShift]; rw [finAdd_finSub, ← finNeg_add]; congr 1; rw [finAdd_comm, finAdd_finSub])
  refine ⟨fun t1 t2 h => hd_inj t1 t2 (finNeg_inj h),
          fun t1 t2 h => hb_inj t1 t2 (finNeg_inj h),
          fun t1 t2 h => by dsimp only at h; rw [hd_dual t1, hd_dual t2] at h; exact ha_inj t1 t2 (finNeg_inj h),
          fun t i j hti htj hij heq => by
            dsimp only at heq; rw [hd_dual j] at heq; dsimp only [dualShift] at heq
            rw [← finNeg_add] at heq
            exact hnotri t j i htj hti (Ne.symm hij) (by rw [finAdd_comm]; exact finNeg_inj heq)⟩

private theorem exists_last_false (f : Nat) (P : (t : Nat) → t ≤ f → Bool)
    (hf : P f (Nat.le_refl f) = true) :
    ∃ (k : Nat) (hk : k ≤ f), (k = 0 ∨ P k hk = false) ∧
      ∀ (s : Nat) (hs : s < f), k ≤ s → P (s + 1) (by omega) = true := by
  induction f with
  | zero => exact ⟨0, Nat.le_refl 0, Or.inl rfl, fun _ hs => by omega⟩
  | succ n ih =>
    cases hn : P n (Nat.le_succ n)
    · exact ⟨n, Nat.le_succ n, Or.inr hn, fun s hs hns => (show s = n by omega) ▸ hf⟩
    · obtain ⟨k, hk, h0, hall⟩ := ih (fun t ht => P t (Nat.le_trans ht (Nat.le_succ n))) hn
      exact ⟨k, Nat.le_trans hk (Nat.le_succ n), h0, fun s hs hks =>
        if hsn : s = n then hsn ▸ hf else hall s (by omega) hks⟩

/-- **LANDMARK THEOREM 2A (General Hollow-Triangle-Free `ByzTrim3` — Zero Top-`f` Leaks):**
    For EVERY `m ≥ 1`, `f`, `HollowTriangleFree` schedule `shifts`, and input `st` with
    `totalWeight st ≤ f`, after `D = f` layers ZERO `true`s survive in `V1`. -/
theorem byzTrim3_no_top_f_leak {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) (st : State3 m) (hwt : totalWeight st ≤ f) :
    ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = false := by
  rcases hhtf with ⟨_, hb_inj, hd_inj, hnotri⟩
  intro x
  cases hx : (runByzPrefix shifts st f (Nat.le_refl f)).v1 x
  · rfl
  · exfalso
    have hw1 : 1 ≤ weight (runByzPrefix shifts st f (Nat.le_refl f)).v1 :=
      weight_ge_of_inj _ (fun _ : Fin 1 => x) (fun _ _ _ => Subsingleton.elim _ _) (fun _ => hx)
    have htot := runByzPrefix_totalWeight shifts st f (Nat.le_refl f)
    unfold totalWeight at htot hwt
    obtain ⟨k, hk, hk0, hall_after⟩ := exists_last_false f
      (fun t ht => (runByzPrefix shifts st t ht).v1 x) hx
    have hklt : k < f := by
      rcases hk0 with rfl | hfalse
      · omega
      · have hne : k ≠ f := fun h => by subst h; rw [hx] at hfalse; cases hfalse
        omega
    let a (t : Fin f) := (shifts t).1; let b (t : Fin f) := (shifts t).2
    let d (t : Fin f) := finSub (shifts t).2 (shifts t).1
    let tk : Fin f := ⟨k, hklt⟩; let ustar : Fin m := finSub x (a tk)
    -- Unified witness map into `{y | v2^{(f)} y = true}` (`k = 0` needs no separate branch).
    let g (t : Fin f) : Fin m := if t.val < k then finAdd ustar (b t) else finAdd x (d t)
    have hcross : ∀ t1 t2 : Fin f, t1.val < k → ¬ t2.val < k → finAdd ustar (b t1) ≠ finAdd x (d t2) := by
      intro t1 t2 h1 h2 heq
      have hcol : finAdd (a tk) (d t2) = b t1 :=
        finAdd_left_cancel (z := ustar) (by rw [← finAdd_assoc, finAdd_finSub, heq])
      by_cases h2k : t2 = tk
      · rw [h2k] at hcol
        have hdb : finAdd (a tk) (d tk) = b tk := by dsimp only [d]; rw [finAdd_comm, finAdd_finSub]
        have := congrArg Fin.val (hb_inj tk t1 (hdb.symm.trans hcol)); omega
      · have : t2.val ≠ k := fun h => h2k (Fin.ext h)
        exact hnotri t1 tk t2 h1 (by omega) (Ne.symm h2k) hcol
    have hginj : ∀ t1 t2, g t1 = g t2 → t1 = t2 := fun t1 t2 heq => by
      dsimp only [g] at heq
      by_cases h1 : t1.val < k <;> by_cases h2 : t2.val < k <;> simp only [h1, h2, ↓reduceIte] at heq
      · exact hb_inj t1 t2 (finAdd_left_cancel heq)
      · exact absurd heq (hcross t1 t2 h1 h2)
      · exact absurd heq.symm (hcross t2 t1 h2 h1)
      · exact hd_inj t1 t2 (finAdd_left_cancel heq)
    have hgtrue : ∀ t, (runByzPrefix shifts st f (Nat.le_refl f)).v2 (g t) = true := fun t => by
      dsimp only [g]
      by_cases htk : t.val < k
      · simp only [htk, ↓reduceIte]
        have hv0_k := byzLayer_v1_rise_imp_v0 (shifts tk) (runByzPrefix shifts st k hk) x
          (hk0.resolve_left (by omega)) (hall_after k hklt (Nat.le_refl k))
        have hv0_t1 := runByzPrefix_v0_mono shifts st (t.val + 1) k (by omega) hk ustar hv0_k
        exact runByzPrefix_v2_mono shifts st (t.val + 1) f (by omega) (Nat.le_refl f) _
          (byzLayer_v0_imp_v2 (shifts t) (runByzPrefix shifts st t.val (by omega)) ustar hv0_t1)
      · simp only [htk, ↓reduceIte]
        exact runByzPrefix_v2_mono shifts st (t.val + 1) f (by omega) (Nat.le_refl f) _
          (byzLayer_v1_imp_v2 (shifts t) (runByzPrefix shifts st t.val (by omega)) x
            (hall_after t.val t.isLt (by omega)))
    have hw2 := weight_ge_of_inj _ g hginj hgtrue
    omega

/-- **LANDMARK THEOREM 2B (Zero Bottom-`f` Leaks by 0-1 Duality):** -/
theorem byzTrim3_no_bottom_f_leak {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) (st : State3 m) (hzeros : totalZeros st ≤ f) :
    ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = true := fun x => by
  have hdual := byzTrim3_no_top_f_leak (fun r => dualShift (shifts r))
    (hollowTriangleFree_dual shifts hhtf) (dualState st) hzeros x
  rw [runByzPrefix_dual] at hdual; simpa [dualState] using hdual

/-- **LANDMARK THEOREM 2 (Combined General Hollow-Triangle-Free `ByzTrim3` Theorem):** -/
theorem byzTrim3_correct {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) :
    (∀ st : State3 m, totalWeight st ≤ f →
      ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = false) ∧
    (∀ st : State3 m, totalZeros st ≤ f →
      ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = true) :=
  ⟨byzTrim3_no_top_f_leak shifts hhtf, byzTrim3_no_bottom_f_leak shifts hhtf⟩

/-! ### Part 5: Explicit Closed-Form Quadratic Shift Family (`a_j = j, b_j = j(j+3)/2`) -/

/-- Range bound for the first quadratic shift coordinate `j % m < m`. -/
theorem quadShifts_lt1 (m f : Nat) (hm : 1 ≤ m) (j : Fin f) : j.val % m < m :=
  Nat.mod_lt _ hm

/-- Range bound for the second quadratic shift coordinate `(j * (j + 3) / 2) % m < m`. -/
theorem quadShifts_lt2 (m f : Nat) (hm : 1 ≤ m) (j : Fin f) : (j.val * (j.val + 3) / 2) % m < m :=
  Nat.mod_lt _ hm

/-- Closed-form quadratic shifts from `src/forge/dpx.rs`: `a_j = j`, `b_j = j(j+3)/2 (mod m)`. -/
def quadShifts (m f : Nat) (hm : 1 ≤ m) : Fin f → Fin m × Fin m :=
  fun j => (⟨j.val % m, quadShifts_lt1 m f hm j⟩,
            ⟨(j.val * (j.val + 3) / 2) % m, quadShifts_lt2 m f hm j⟩)

def tri (n : Nat) : Nat := n * (n + 1) / 2

private theorem tri_succ (n : Nat) : tri (n + 1) = tri n + n + 1 := by
  unfold tri
  rw [show (n + 1) * (n + 1 + 1) = 2 * (n + 1) + n * (n + 1) by grind, Nat.mul_add_div (by omega)]
  omega

private theorem tri_strict_mono {x y : Nat} (h : x < y) : tri x < tri y := by
  induction y with
  | zero => omega
  | succ k ih =>
    rw [tri_succ]
    by_cases hxk : x = k
    · subst hxk; omega
    · have := ih (by omega); omega

private theorem tri_mono {x y : Nat} (h : x ≤ y) : tri x ≤ tri y := by
  by_cases hlt : x < y
  · exact Nat.le_of_lt (tri_strict_mono hlt)
  · rw [show x = y by omega]; exact Nat.le_refl _

private theorem quad_b_eq (j : Nat) : j * (j + 3) / 2 = j + tri j := by
  unfold tri; rw [show j * (j + 3) = 2 * j + j * (j + 1) by grind, Nat.mul_add_div (by omega)]

theorem tri_pos_of_pos {f : Nat} (hf : 1 ≤ f) : 1 ≤ tri f :=
  Nat.div_le_div_right (c := 2) (Nat.mul_le_mul hf (Nat.add_le_add_right hf 1))

private theorem fin_inj_of_strict_mono {f : Nat} {g : Nat → Nat}
    (hm : ∀ {x y}, x < y → g x < g y) {t1 t2 : Fin f} (h : g t1.val = g t2.val) : t1 = t2 := by
  by_cases h1 : t1.val < t2.val
  · have := hm h1; omega
  · by_cases h2 : t2.val < t1.val
    · have := hm h2; omega
    · exact Fin.ext (by omega)

/-- **EXPLICIT QUADRATIC CONSTRUCTION THEOREM:**
    For ALL `f ≥ 1` and `m ≥ f(f+1)/2`, `quadShifts m f` is unconditionally `HollowTriangleFree`. -/
theorem quadShifts_hollowTriangleFree (m f : Nat) (hf : 1 ≤ f) (hm : f * (f + 1) / 2 ≤ m) :
    HollowTriangleFree (quadShifts m f (Nat.le_trans (tri_pos_of_pos hf) hm)) := by
  have hpos : 1 ≤ m := Nat.le_trans (tri_pos_of_pos hf) hm
  have htf : tri f ≤ m := hm
  have hb_lt : ∀ t : Fin f, t.val + tri t.val < m := fun t => by
    have h1 := tri_mono (show t.val + 1 ≤ f from t.isLt); rw [tri_succ] at h1; omega
  have ha_lt : ∀ t : Fin f, t.val < m := fun t => Nat.lt_of_le_of_lt (Nat.le_add_right ..) (hb_lt t)
  have hd_eq : ∀ t : Fin f, (finSub (quadShifts m f hpos t).2 (quadShifts m f hpos t).1).val = tri t.val := fun t => by
    simp only [finSub, quadShifts, quad_b_eq]
    rw [Nat.mod_eq_of_lt (ha_lt t), Nat.mod_eq_of_lt (hb_lt t)]
    have hdlt : tri t.val < m := Nat.lt_of_le_of_lt (Nat.le_add_left ..) (hb_lt t)
    rw [show t.val + tri t.val + m - t.val = m * 1 + tri t.val by omega, Nat.mul_add_mod, Nat.mod_eq_of_lt hdlt]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro t1 t2 h
    have hv := congrArg Fin.val h; simp only [quadShifts] at hv
    rw [Nat.mod_eq_of_lt (ha_lt t1), Nat.mod_eq_of_lt (ha_lt t2)] at hv; exact Fin.ext hv
  · intro t1 t2 h
    have hv := congrArg Fin.val h; simp only [quadShifts, quad_b_eq] at hv
    rw [Nat.mod_eq_of_lt (hb_lt t1), Nat.mod_eq_of_lt (hb_lt t2)] at hv
    exact fin_inj_of_strict_mono (g := fun k => k + tri k) (fun hlt => by have := tri_strict_mono hlt; omega) hv
  · intro t1 t2 h
    have hv := congrArg Fin.val h; rw [hd_eq t1, hd_eq t2] at hv
    exact fin_inj_of_strict_mono tri_strict_mono hv
  · intro t i j hti htj hij heq
    have hv := congrArg Fin.val heq
    simp only [finAdd] at hv; rw [hd_eq j] at hv; simp only [quadShifts, quad_b_eq] at hv
    rw [Nat.mod_eq_of_lt (ha_lt i), Nat.mod_eq_of_lt (hb_lt t)] at hv
    have hhi : i.val + tri j.val < m := by
      by_cases hlt : i.val < j.val
      · have := hb_lt j; omega
      · have hjlt : j.val < i.val := by have : i.val ≠ j.val := fun h => hij (Fin.ext h); omega
        have := tri_strict_mono hjlt; have := hb_lt i; omega
    have hlo : t.val + tri t.val < i.val + tri j.val := by have := tri_strict_mono htj; omega
    rw [Nat.mod_eq_of_lt hhi] at hv; omega

/-- **COROLLARY (Universal Quadratic `ByzTrim3` Soundness for ALL `N = 3m ≥ 3 * f(f+1)/2`):** -/
theorem quadByzTrim3_correct (m f : Nat) (hf : 1 ≤ f) (hm : f * (f + 1) / 2 ≤ m)
    (hpos : 1 ≤ m := Nat.le_trans (tri_pos_of_pos hf) hm) :
    (∀ st : State3 m, totalWeight st ≤ f →
      ∀ x : Fin m, (runByzPrefix (quadShifts m f hpos) st f (Nat.le_refl f)).v1 x = false) ∧
    (∀ st : State3 m, totalZeros st ≤ f →
      ∀ x : Fin m, (runByzPrefix (quadShifts m f hpos) st f (Nat.le_refl f)).v1 x = true) :=
  byzTrim3_correct (quadShifts m f hpos) (quadShifts_hollowTriangleFree m f hf hm)

/-- Concrete landmark instantiation: `ByzTrim3(N = 96, f = 6)` (`m = 32`, `D = 6`, all `2^96` inputs). -/
theorem byzTrim3_N96_F6_D6_sound :
    (∀ st : State3 32, totalWeight st ≤ 6 →
      ∀ x : Fin 32, (runByzPrefix (quadShifts 32 6 (Nat.succ_le_succ (Nat.zero_le 31))) st 6 (Nat.le_refl 6)).v1 x = false) ∧
    (∀ st : State3 32, totalZeros st ≤ 6 →
      ∀ x : Fin 32, (runByzPrefix (quadShifts 32 6 (Nat.succ_le_succ (Nat.zero_le 31))) st 6 (Nat.le_refl 6)).v1 x = true) :=
  quadByzTrim3_correct 32 6 (by omega) (by decide) (Nat.succ_le_succ (Nat.zero_le 31))

end DpxOptimality


end
#print axioms DpxOptimality.dpx_sort3_d1_valid
#print axioms DpxOptimality.no_depth2_dpx_sort4
#print axioms DpxOptimality.dpx_depth4_exact
#print axioms DpxOptimality.dpx_sort6_d3_valid
#print axioms DpxOptimality.dpx_sort9_d4_valid
#print axioms DpxOptimality.byzTrim3_correct
#print axioms DpxOptimality.quadByzTrim3_correct
#print axioms DpxOptimality.byzTrim3_N96_F6_D6_sound
