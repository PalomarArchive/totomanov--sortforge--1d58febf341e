module

/-!
# Exact 3-Sorter DPX Depth Bounds and Hollow-Triangle-Free Byzantine Trimming

Trusted statement surface for `DpxOptimality` (Anton Totomanov, *Sortforge* Paper 4,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/DpxOptimality.lean`.
-/

@[expose] public section

namespace DpxOptimality

/-! ### 3-Input Sorting Primitives and Parallel DPX Networks -/

/-- Minimum of three Booleans. -/
def min3 (x y z : Bool) : Bool := x && y && z

/-- Median of three Booleans. -/
def med3 (x y z : Bool) : Bool := (x && y) || (x && z) || (y && z)

/-- Maximum of three Booleans. -/
def max3 (x y z : Bool) : Bool := x || y || z

/-- A DPX gate on `n` wires: either a 2-sorter `Sort2(a, b)` or a 3-sorter `Sort3(a, b, c)`. -/
inductive DpxGate (n : Nat) where
  | sort2 (a b : Fin n)
  | sort3 (a b c : Fin n)
  deriving DecidableEq, Repr

/-- List of wire indices touched by a DPX gate. -/
def DpxGate.wires {n : Nat} : DpxGate n → List (Fin n)
  | .sort2 a b => [a, b]
  | .sort3 a b c => [a, b, c]

/-- A DPX gate is valid when its wire indices are pairwise distinct (arbitrary orientation allowed). -/
def DpxGate.Valid {n : Nat} : DpxGate n → Prop
  | .sort2 a b => a ≠ b
  | .sort3 a b c => a ≠ b ∧ a ≠ c ∧ b ≠ c

/-- Semantics of a single DPX gate on a Boolean wire array `Fin n → Bool`. -/
def DpxGate.apply {n : Nat} : DpxGate n → (Fin n → Bool) → (Fin n → Bool)
  | .sort2 a b, v => fun w =>
      if w = a then v a && v b else if w = b then v a || v b else v w
  | .sort3 a b c, v => fun w =>
      if w = a then min3 (v a) (v b) (v c)
      else if w = b then med3 (v a) (v b) (v c)
      else if w = c then max3 (v a) (v b) (v c) else v w

/-- A parallel DPX layer: a list of gates applied in parallel on disjoint wire sets. -/
abbrev DpxLayer (n : Nat) := List (DpxGate n)

/-- A DPX layer is valid when every gate is valid and all gate wire sets are pairwise disjoint. -/
def ValidDpxLayer {n : Nat} (lay : DpxLayer n) : Prop :=
  (∀ g ∈ lay, g.Valid) ∧ (lay.flatMap DpxGate.wires).Nodup

/-- Evaluate a parallel DPX layer on a Boolean wire array. -/
def applyDpxLayer {n : Nat} : DpxLayer n → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | g :: gs, v => applyDpxLayer gs (g.apply v)

/-- Evaluate a sequence of parallel DPX layers on a Boolean wire array. -/
def applyDpxNet {n : Nat} : List (DpxLayer n) → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v
  | lay :: rest, v => applyDpxNet rest (applyDpxLayer lay v)

/-- Boolean sorting predicate: `false`s precede `true`s in wire index order. -/
def IsSorted {n : Nat} (v : Fin n → Bool) : Prop :=
  ∀ i j : Fin n, i.val ≤ j.val → v i = true → v j = true

/-- A list of DPX layers is a valid Boolean sorting network when every layer is valid and
    every Boolean input `Fin n → Bool` is mapped to a sorted output. -/
def IsDpxSortingNet {n : Nat} (net : List (DpxLayer n)) : Prop :=
  (∀ lay ∈ net, ValidDpxLayer lay) ∧ ∀ v : Fin n → Bool, IsSorted (applyDpxNet net v)

/-- Explicit depth-1 DPX sorting network on 3 wires. -/
def netSort3 : List (DpxLayer 3) := [[.sort3 0 1 2]]

/-- Explicit depth-3 DPX sorting network on 4 wires. -/
def netSort4 : List (DpxLayer 4) := [[.sort3 0 1 2], [.sort3 0 1 3], [.sort2 2 3]]

/-- Explicit depth-3 DPX sorting network on 6 wires. -/
def netSort6 : List (DpxLayer 6) :=
  [[.sort3 0 1 2, .sort3 3 4 5], [.sort2 0 4, .sort2 1 3, .sort2 2 5], [.sort2 0 1, .sort3 2 3 4]]

/-- Explicit depth-4 DPX sorting network on 9 wires. -/
def netSort9 : List (DpxLayer 9) :=
  [[.sort3 0 1 2, .sort3 3 4 5, .sort3 6 7 8], [.sort3 0 3 6, .sort3 1 4 7, .sort3 2 5 8],
   [.sort3 2 4 6, .sort2 5 7], [.sort3 1 2 3, .sort2 5 6]]

/-! ### 3-Partite Circulant `ByzTrim3` Model and Hollow-Triangle-Free Shifts -/

/-- Sum of `g` over `Fin n`. -/
def sumFin {n : Nat} (g : Fin n → Nat) : Nat := ((List.finRange n).map g).sum

/-- Hamming weight (number of `true` wires) of a Boolean vector `Fin n → Bool`. -/
def weight {n : Nat} (v : Fin n → Bool) : Nat := sumFin (fun i => if v i then 1 else 0)

/-- Range bound for modular addition on `Fin m`. -/
theorem finAdd_lt {m : Nat} (x y : Fin m) : (x.val + y.val) % m < m :=
  Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) x.isLt)

/-- Addition modulo `m` on `Fin m`. -/
def finAdd {m : Nat} (x y : Fin m) : Fin m := ⟨(x.val + y.val) % m, finAdd_lt x y⟩

/-- Range bound for modular subtraction on `Fin m`. -/
theorem finSub_lt {m : Nat} (x y : Fin m) : (x.val + m - y.val) % m < m :=
  Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) x.isLt)

/-- Subtraction modulo `m` on `Fin m`. -/
def finSub {m : Nat} (x y : Fin m) : Fin m := ⟨(x.val + m - y.val) % m, finSub_lt x y⟩

/-- 3-partite Boolean state `(v0, v1, v2)` representing `3 * m` wires in three parts of size `m`. -/
structure State3 (m : Nat) where
  v0 : Fin m → Bool
  v1 : Fin m → Bool
  v2 : Fin m → Bool

/-- One 3-partite circulant `Sort3` layer with shift pair `(a, b)`:
    sorts each triple `(v0[u], v1[u + a], v2[u + b])` modulo `m`. -/
def byzLayer {m : Nat} (sh : Fin m × Fin m) (st : State3 m) : State3 m where
  v0 := fun u => min3 (st.v0 u) (st.v1 (finAdd u sh.1)) (st.v2 (finAdd u sh.2))
  v1 := fun x => let u := finSub x sh.1; med3 (st.v0 u) (st.v1 x) (st.v2 (finAdd u sh.2))
  v2 := fun y => let u := finSub y sh.2; max3 (st.v0 u) (st.v1 (finAdd u sh.1)) (st.v2 y)

/-- Run the first `t ≤ f` layers of a 3-partite circulant shift schedule. -/
def runByzPrefix {m f : Nat} (shifts : Fin f → Fin m × Fin m) (st : State3 m) :
    (t : Nat) → t ≤ f → State3 m
  | 0, _ => st
  | k + 1, hk => byzLayer (shifts ⟨k, hk⟩) (runByzPrefix shifts st k (Nat.le_of_succ_le hk))

/-- Total number of `true` wires across `(v0, v1, v2)`. -/
def totalWeight {m : Nat} (st : State3 m) : Nat := weight st.v0 + weight st.v1 + weight st.v2

/-- Bitwise 0-1 dual of a 3-partite state swapping `v0` and `v2`. -/
def dualState {m : Nat} (st : State3 m) : State3 m where
  v0 := fun y => !(st.v2 y)
  v1 := fun x => !(st.v1 x)
  v2 := fun u => !(st.v0 u)

/-- Total number of `false` wires across `(v0, v1, v2)`. -/
def totalZeros {m : Nat} (st : State3 m) : Nat := totalWeight (dualState st)

/-- Hollow-Triangle-Free condition on shifts `(a_t, b_t)` with differences `d_t = b_t - a_t (mod m)`:
    all `a_t` distinct, all `b_t` distinct, all `d_t` distinct, and for all `t < i`, `t < j`, `i ≠ j`,
    `a_i + d_j ≠ b_t (mod m)`. -/
def HollowTriangleFree {m f : Nat} (shifts : Fin f → Fin m × Fin m) : Prop :=
  let a (t : Fin f) := (shifts t).1
  let b (t : Fin f) := (shifts t).2
  let d (t : Fin f) := finSub (shifts t).2 (shifts t).1
  (∀ t1 t2, a t1 = a t2 → t1 = t2) ∧ (∀ t1 t2, b t1 = b t2 → t1 = t2) ∧
  (∀ t1 t2, d t1 = d t2 → t1 = t2) ∧
  (∀ t i j : Fin f, t.val < i.val → t.val < j.val → i ≠ j → finAdd (a i) (d j) ≠ b t)

/-- Range bound for the first quadratic shift coordinate `j % m < m`. -/
theorem quadShifts_lt1 (m f : Nat) (hm : 1 ≤ m) (j : Fin f) : j.val % m < m :=
  Nat.mod_lt _ hm

/-- Range bound for the second quadratic shift coordinate `(j * (j + 3) / 2) % m < m`. -/
theorem quadShifts_lt2 (m f : Nat) (hm : 1 ≤ m) (j : Fin f) : (j.val * (j.val + 3) / 2) % m < m :=
  Nat.mod_lt _ hm

/-- Closed-form quadratic shift family: `a_j = j (mod m)`, `b_j = j(j+3)/2 (mod m)` for `1 ≤ m`. -/
def quadShifts (m f : Nat) (hm : 1 ≤ m) : Fin f → Fin m × Fin m :=
  fun j => (⟨j.val % m, quadShifts_lt1 m f hm j⟩,
            ⟨(j.val * (j.val + 3) / 2) % m, quadShifts_lt2 m f hm j⟩)

/-- Triangular number `n * (n + 1) / 2`. -/
def tri (n : Nat) : Nat := n * (n + 1) / 2

/-- Positivity helper: `1 ≤ f → 1 ≤ tri f`. -/
theorem tri_pos_of_pos {f : Nat} (hf : 1 ≤ f) : 1 ≤ tri f :=
  Nat.div_le_div_right (c := 2) (Nat.mul_le_mul hf (Nat.add_le_add_right hf 1))

/-! ### Headline Theorems -/

/-- `netSort3` is a valid depth-1 DPX sorting network on 3 Boolean wires. -/
theorem dpx_sort3_d1_valid : IsDpxSortingNet netSort3 := by
  sorry

/-- The empty depth-0 DPX network on 3 wires is not a sorting network (matching `dpx_sort3_d1_valid`). -/
theorem no_depth0_dpx_sort3 : ¬ IsDpxSortingNet ([] : List (DpxLayer 3)) := by
  sorry

/-- Depth-2 DPX impossibility for `n = 4`: for every pair of layers `L1, L2 : DpxLayer 4`
    (allowing arbitrarily oriented `Sort2` and `Sort3` gates), `[L1, L2]` is not a valid DPX sorting network. -/
theorem no_depth2_dpx_sort4 (L1 L2 : DpxLayer 4) : ¬ IsDpxSortingNet [L1, L2] := by
  sorry

/-- Exact depth-3 DPX sorting characterization for `n = 4`: `netSort4` is a valid DPX sorting network
    of length 3, and no 2-layer DPX network `[L1, L2]` sorts 4 Boolean wires. -/
theorem dpx_depth4_exact :
    IsDpxSortingNet netSort4 ∧ netSort4.length = 3 ∧
    ∀ L1 L2 : DpxLayer 4, ¬ IsDpxSortingNet [L1, L2] := by
  sorry

/-- `netSort6` is a valid depth-3 DPX sorting network on 6 Boolean wires. -/
theorem dpx_sort6_d3_valid : IsDpxSortingNet netSort6 := by
  sorry

/-- `netSort9` is a valid depth-4 DPX sorting network on 9 Boolean wires. -/
theorem dpx_sort9_d4_valid : IsDpxSortingNet netSort9 := by
  sorry

/-- General Hollow-Triangle-Free `ByzTrim3` top-`f` purge: for any `m, f : Nat`, any
    `HollowTriangleFree` schedule `shifts : Fin f → Fin m × Fin m`, and any Boolean state `st : State3 m`
    with `totalWeight st ≤ f`, after `f` layers every wire in `v1` is `false`. -/
theorem byzTrim3_no_top_f_leak {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) (st : State3 m) (hwt : totalWeight st ≤ f) :
    ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = false := by
  sorry

/-- General Hollow-Triangle-Free `ByzTrim3` bottom-`f` purge: for any `m, f : Nat`, any
    `HollowTriangleFree` schedule `shifts : Fin f → Fin m × Fin m`, and any Boolean state `st : State3 m`
    with `totalZeros st ≤ f`, after `f` layers every wire in `v1` is `true`. -/
theorem byzTrim3_no_bottom_f_leak {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) (st : State3 m) (hzeros : totalZeros st ≤ f) :
    ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = true := by
  sorry

/-- Combined `ByzTrim3` soundness: for any `m, f : Nat` and any `HollowTriangleFree` schedule `shifts`,
    after `f` layers every state with `totalWeight st ≤ f` has all `v1` wires `false` and every state
    with `totalZeros st ≤ f` has all `v1` wires `true`. -/
theorem byzTrim3_correct {m f : Nat} (shifts : Fin f → Fin m × Fin m)
    (hhtf : HollowTriangleFree shifts) :
    (∀ st : State3 m, totalWeight st ≤ f →
      ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = false) ∧
    (∀ st : State3 m, totalZeros st ≤ f →
      ∀ x : Fin m, (runByzPrefix shifts st f (Nat.le_refl f)).v1 x = true) := by
  sorry

/-- For all `1 ≤ f` and `f * (f + 1) / 2 ≤ m`, the closed-form quadratic shift family
    `quadShifts m f` satisfies `HollowTriangleFree`. -/
theorem quadShifts_hollowTriangleFree (m f : Nat) (hf : 1 ≤ f) (hm : f * (f + 1) / 2 ≤ m) :
    HollowTriangleFree (quadShifts m f (Nat.le_trans (tri_pos_of_pos hf) hm)) := by
  sorry

/-- Universal quadratic `ByzTrim3` soundness: for all `1 ≤ f` and `f * (f + 1) / 2 ≤ m`
    (with `hpos : 1 ≤ m`), `f` layers of `quadShifts m f hpos` purge all `v1` wires to `false`
    whenever `totalWeight st ≤ f` and to `true` whenever `totalZeros st ≤ f`. -/
theorem quadByzTrim3_correct (m f : Nat) (hf : 1 ≤ f) (hm : f * (f + 1) / 2 ≤ m)
    (hpos : 1 ≤ m := Nat.le_trans (tri_pos_of_pos hf) hm) :
    (∀ st : State3 m, totalWeight st ≤ f →
      ∀ x : Fin m, (runByzPrefix (quadShifts m f hpos) st f (Nat.le_refl f)).v1 x = false) ∧
    (∀ st : State3 m, totalZeros st ≤ f →
      ∀ x : Fin m, (runByzPrefix (quadShifts m f hpos) st f (Nat.le_refl f)).v1 x = true) := by
  sorry

/-- Concrete `ByzTrim3` instantiation at `m = 32` (`3 * m = 96` wires) and `f = 6`:
    6 layers of `quadShifts 32 6` force all 32 `v1` wires to `false` when `totalWeight st ≤ 6`
    and to `true` when `totalZeros st ≤ 6`. -/
theorem byzTrim3_N96_F6_D6_sound :
    (∀ st : State3 32, totalWeight st ≤ 6 →
      ∀ x : Fin 32, (runByzPrefix (quadShifts 32 6 (Nat.succ_le_succ (Nat.zero_le 31))) st 6 (Nat.le_refl 6)).v1 x = false) ∧
    (∀ st : State3 32, totalZeros st ≤ 6 →
      ∀ x : Fin 32, (runByzPrefix (quadShifts 32 6 (Nat.succ_le_succ (Nat.zero_le 31))) st 6 (Nat.le_refl 6)).v1 x = true) := by
  sorry

end DpxOptimality

end
