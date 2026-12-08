module

/-!
# Periodic Merge Cleanup Networks, Row-Stride Composition, and Diagonal-Clamp Young4 Bounds

Trusted statement surface for `PeriodicMerge` (Anton Totomanov, *Sortforge* Paper 1,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/PeriodicMerge.lean`.
-/

@[expose] public section

namespace PeriodicMerge

/-! ### Periodic Cleanup Templates and Finite Instantiation -/

/-- A periodic comparator template `(u, s)` on `g` columns: wire `u + k * g` compared
    with `u + k * g + s` for every row `k` whose upper endpoint stays below `g * R`. -/
structure PGate where
  u : Nat
  s : Nat
  deriving DecidableEq, Repr

/-- A template is well-formed on `g` columns when it starts in row 0 (`u < g`) with positive stride (`0 < s`). -/
def PGate.WellFormed (g : Nat) (gt : PGate) : Prop := gt.u < g ∧ 0 < gt.s

/-- Row-shift `delta = (u + s) / g` lost at the finite boundary by template `gt`. -/
def PGate.delta (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) / g

/-- Total boundary-savings sum `sigma` of a periodic template list on `g` columns. -/
def sigma (g : Nat) : List PGate → Nat
  | [] => 0
  | gt :: rest => gt.delta g + sigma g rest

/-- Finite instantiation of one periodic template on `g * R` wires. -/
def instantiateOne (g R : Nat) (gt : PGate) : List (Nat × Nat) :=
  (List.range R).filterMap fun k =>
    let a := gt.u + k * g; let b := a + gt.s
    if b < g * R then some (a, b) else none

/-- Finite instantiation of a periodic template list on `g * R` wires. -/
def instantiate (g R : Nat) (net : List PGate) : List (Nat × Nat) :=
  net.flatMap (instantiateOne g R)

/-! ### Boolean Comparator Semantics and Monotone Column Profiles -/

/-- Single compare-exchange gate `(a, b)` on a Boolean wire array. -/
def applyCE (a b : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun w => if w = a then (v a && v b) else if w = b then (v a || v b) else v w

/-- Sequential evaluation of a comparator list on a Boolean wire array. -/
def applyCEs : List (Nat × Nat) → (Nat → Bool) → (Nat → Bool)
  | [], v => v
  | (a, b) :: rest, v => applyCEs rest (applyCE a b v)

/-- Evaluation of one instantiated periodic template on `g * R` wires. -/
def applyPGate (g R : Nat) (gt : PGate) (v : Nat → Bool) : Nat → Bool :=
  applyCEs (instantiateOne g R gt) v

/-- Evaluation of an instantiated periodic network on `g * R` wires. -/
def applyPNet (g R : Nat) (net : List PGate) (v : Nat → Bool) : Nat → Bool :=
  applyCEs (instantiate g R net) v

/-- Column-sorted 0/1 array with `z c` zeros in column `c` (`w = row * g + c`). -/
def ProfileInit (g : Nat) (z : Nat → Nat) : Nat → Bool :=
  fun w => decide (z (w % g) ≤ w / g)

/-- Non-increasing `g`-column zero profile bounded by `R` rows and skew `d`. -/
def IsMonotoneProfile (g d R : Nat) (z : Nat → Nat) : Prop :=
  (∀ c1 c2, c1 ≤ c2 → c2 < g → z c2 ≤ z c1) ∧
  (0 < g → z 0 ≤ R) ∧
  (0 < g → z 0 ≤ z (g - 1) + d)

/-- Output array on `W` wires is sorted with `Z ≤ W` and exactly `Z` leading `false` bits. -/
def IsSortedWithZeros (W Z : Nat) (v : Nat → Bool) : Prop :=
  Z ≤ W ∧ ∀ w, w < W → v w = decide (Z ≤ w)

/-- Finite sum `∑_{i=0}^{n-1} f i`. -/
def sumRange (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => sumRange f n + f n

/-- A periodic cleanup template list `net` is valid for `(g, d)` if it sorts every
    `g`-column monotone profile of skew `≤ d` for all row counts `R : Nat`. -/
def ValidPeriodic (g d : Nat) (net : List PGate) : Prop :=
  ∀ R z, IsMonotoneProfile g d R z →
    IsSortedWithZeros (g * R) (sumRange z g) (applyPNet g R net (ProfileInit g z))

/-! ### Double-Sided Constant Padding, Row-Stride Lift, and Column-Doubling Lift -/

/-- Pad an `N`-wire Boolean array with `kTop` leading `false` bits and trailing `true` bits. -/
def padVec (N kTop : Nat) (v : Nat → Bool) : Nat → Bool :=
  fun w => if w < kTop then false else if w < kTop + N then v (w - kTop) else true

/-- Prune comparators touching constant-padded wires and re-index into `[0, hi - kTop)`. -/
def pruneDoubleSided (kTop hi : Nat) (net : List (Nat × Nat)) : List (Nat × Nat) :=
  net.filterMap fun p => if kTop ≤ p.1 ∧ p.2 < hi then some (p.1 - kTop, p.2 - kTop) else none

/-- Row-stride lift of a single template by factor `mult` (multiplying `delta` by `mult`). -/
def liftRowStrideOne (g mult : Nat) (gt : PGate) : PGate :=
  { u := gt.u, s := mult * ((gt.u + gt.s) / g) * g + (gt.u + gt.s) % g - gt.u }

/-- Row-stride lift of a periodic network by factor `mult`. -/
def liftRowStride (g mult : Nat) (net : List PGate) : List PGate :=
  net.map (liftRowStrideOne g mult)

/-- Iterated `m`-fold row-stride self-composition of base template `base` for `(g, d)`. -/
def iteratedLift (g d : Nat) (base : List PGate) : Nat → List PGate
  | 0 => []
  | m + 1 => liftRowStride g d (iteratedLift g d base m) ++ base

/-- One odd-even recombination stage of stride `2 * s - 1` on `2 * g` columns. -/
def eoStage (g s : Nat) : List PGate :=
  (List.range g).map fun m => { u := 2 * m + 1, s := 2 * s - 1 }

/-- `k`-stage odd-even recombination suffix for column doubling `g → 2 * g`. -/
def eoMerge (g : Nat) : Nat → List PGate
  | 0 => []
  | k + 1 => eoStage g (2 ^ k) ++ eoMerge g k

/-- Column-doubling lift `F(g, 2^k) → F(2g, 2^k)`. -/
def colDoubleLift (g k : Nat) (net : List PGate) : List PGate :=
  net.flatMap (fun gt => [{ u := 2 * gt.u, s := 2 * gt.s }, { u := 2 * gt.u + 1, s := 2 * gt.s }]) ++
    eoMerge g k

/-! ### Explicit Base Kernels and Infinite Promoted Families -/

/-- Explicit 4-template `F(4, 2)` periodic cleanup kernel (`sigma = 3`). -/
def f4_2 : List PGate :=
  [{ u := 2, s := 2 }, { u := 3, s := 2 }, { u := 1, s := 1 }, { u := 3, s := 1 }]

/-- Explicit 8-template `F(4, 4)` periodic cleanup kernel (`sigma = 11`). -/
def f4_4 : List PGate :=
  [ { u := 2, s := 6 }, { u := 3, s := 6 }, { u := 1, s := 3 }, { u := 3, s := 3 }
  , { u := 3, s := 5 }, { u := 2, s := 2 }, { u := 3, s := 2 }, { u := 3, s := 1 } ]

/-- Infinite promoted `F(4, 4^m)` family (`C = 8m`, `3 * sigma = 11 * (4^m - 1)`). -/
def promotedF4Pow4 : Nat → List PGate := iteratedLift 4 4 f4_4

/-- Infinite promoted `F(4, 2 * 4^m)` family (`C = 8m + 4`, `3 * sigma = 22 * 4^m - 13`). -/
def promotedF4Odd (m : Nat) : List PGate := liftRowStride 4 2 (promotedF4Pow4 m) ++ f4_2

/-- Explicit 4-template `F(3, 3)` periodic cleanup kernel (`sigma = 5`). -/
def f3_3 : List PGate :=
  [{ u := 2, s := 4 }, { u := 1, s := 2 }, { u := 2, s := 2 }, { u := 2, s := 1 }]

/-- Infinite promoted `F(3, 3^m)` family (`C = 4m`, `2 * sigma = 5 * (3^m - 1)`). -/
def promotedF3Pow3 : Nat → List PGate := iteratedLift 3 3 f3_3

/-! ### 2D Young Diagrams and Diagonal-Clamp Periodic Young4 Networks -/

/-- An `R × C` Boolean matrix is a Young diagram when `true` is upward-closed in both coordinates. -/
def IsYoungDiagram (R C : Nat) (M : Nat → Nat → Bool) : Prop :=
  ∀ r1 r2 c1 c2, r1 ≤ r2 → r2 < R → c1 ≤ c2 → c2 < C → M r1 c1 = true → M r2 c2 = true

/-- Number of `false` entries in `f 0, ..., f (n - 1)`. -/
def countZeros1D (n : Nat) (f : Nat → Bool) : Nat :=
  sumRange (fun i => if f i = false then 1 else 0) n

/-- Number of `false` entries in an `R × C` Boolean matrix. -/
def countZeros2D (R C : Nat) (M : Nat → Nat → Bool) : Nat :=
  sumRange (fun r => countZeros1D C (M r)) R

/-- 4-quarter Young-diagram zero profile `(z 0, z 1, z 2, z 3)` of skew `d` on `R` rows. -/
def IsYoung4Profile (d R : Nat) (z : Nat → Nat) : Prop :=
  z 0 ≤ R ∧
  z 1 ≤ z 0 ∧ z 0 ≤ z 1 + d ∧
  z 2 ≤ z 0 ∧ z 0 ≤ z 2 + d ∧
  z 3 ≤ z 1 ∧ z 1 ≤ z 3 + d ∧
  z 3 ≤ z 2 ∧ z 2 ≤ z 3 + d

/-- Diagonal-Clamp periodic Young4 network: `(3, 4d - 3) :: (1, 1) :: f4`. -/
def diagClampNet (d : Nat) (f4 : List PGate) : List PGate :=
  { u := 3, s := 4 * d - 3 } :: { u := 1, s := 1 } :: f4

/-! ### Headline Theorems -/

/-- Exact finite comparator count identity `|instantiate g R net| + sigma g net = |net| * R` for `0 < g` and `∀ gt ∈ net, gt.delta g ≤ R`. -/
theorem instantiate_length (g R : Nat) (hg : 0 < g) (net : List PGate)
    (hdel : ∀ gt ∈ net, gt.delta g ≤ R) :
    (instantiate g R net).length + sigma g net = net.length * R := by
  sorry

/-- Double-sided `(kTop, kBot)` constant-padding soundness theorem: requires every compare-exchange
    gate `(a, b)` to be standard-oriented (`a < b`, sending its minimum output to the lower-index
    wire), and shows that pruning gates touching padded wires preserves `z ≤ N` and sortedness. -/
theorem doubleSidedPad_sorts (N kTop kBot z : Nat) (net : List (Nat × Nat))
    (hstd : ∀ p ∈ net, p.1 < p.2) (v : Nat → Bool)
    (hsorts : IsSortedWithZeros (kTop + N + kBot) (kTop + z) (applyCEs net (padVec N kTop v))) :
    IsSortedWithZeros N z (applyCEs (pruneDoubleSided kTop (kTop + N) net) v) := by
  sorry

/-- Shift-invariance reduction: for `0 < g` and a well-formed template list (`u < g ∧ 0 < s` for every template),
    checking `R = d` with `z (g - 1) = 0` certifies `ValidPeriodic g d net` for all row counts `R`. -/
theorem validPeriodic_of_bounded (g d : Nat) (hg : 0 < g) (net : List PGate)
    (hwf : ∀ gt ∈ net, gt.WellFormed g)
    (hfin : ∀ z, IsMonotoneProfile g d d z → z (g - 1) = 0 →
      IsSortedWithZeros (g * d) (sumRange z g) (applyPNet g d net (ProfileInit g z))) :
    ValidPeriodic g d net := by
  sorry

/-- Row-Stride Composition Theorem (semantic soundness): for `0 < g`, positive multiplier `0 < d2`,
    and well-formed first template list `n1`, lifting `F(g, d1)` by `d2` followed by `F(g, d2)` is `F(g, d1 * d2)`. -/
theorem rowStrideCompose_valid (g d1 d2 : Nat) (hg : 0 < g) (hd2 : 0 < d2)
    (n1 n2 : List PGate) (hwf1 : ∀ gt ∈ n1, gt.WellFormed g)
    (h1 : ValidPeriodic g d1 n1) (h2 : ValidPeriodic g d2 n2) :
    ValidPeriodic g (d1 * d2) (liftRowStride g d2 n1 ++ n2) := by
  sorry

/-- Exact row-stride boundary-savings composition law `sigma = d2 * sigma(n1) + sigma(n2)` for `0 < g`, `1 ≤ d2`,
    and well-formed `n1`. -/
theorem rowStrideCompose_sigma (g d2 : Nat) (hg : 0 < g) (hd2 : 1 ≤ d2) (n1 n2 : List PGate)
    (hwf1 : ∀ gt ∈ n1, gt.WellFormed g) :
    sigma g (liftRowStride g d2 n1 ++ n2) = d2 * sigma g n1 + sigma g n2 := by
  sorry

/-- Exact column-doubling boundary-savings law `sigma_{2g} = 2 * sigma_g(net) + (2^k - 1)` when `2^k ≤ 2 * g`. -/
theorem colDoubleLift_sigma (g k : Nat) (hk : 2 ^ k ≤ 2 * g) (net : List PGate) :
    sigma (2 * g) (colDoubleLift g k net) = 2 * sigma g net + (2 ^ k - 1) := by
  sorry

/-- Unconditional validity of the infinite promoted `F(4, 4^m)` family for every `m : Nat`. -/
theorem promotedF4Pow4_valid (m : Nat) :
    ValidPeriodic 4 (4 ^ m) (promotedF4Pow4 m) := by
  sorry

/-- Closed-form boundary savings `3 * sigma 4 (promotedF4Pow4 m) = 11 * (4^m - 1)` for every `m : Nat`. -/
theorem promotedF4Pow4_sigma (m : Nat) :
    3 * sigma 4 (promotedF4Pow4 m) = 11 * (4 ^ m - 1) := by
  sorry

/-- Unconditional validity of the infinite promoted `F(4, 2 * 4^m)` family for every `m : Nat`. -/
theorem promotedF4Odd_valid (m : Nat) :
    ValidPeriodic 4 (4 ^ m * 2) (promotedF4Odd m) := by
  sorry

/-- Closed-form boundary savings `3 * sigma 4 (promotedF4Odd m) = 22 * 4^m - 13` for every `m : Nat`. -/
theorem promotedF4Odd_sigma (m : Nat) :
    3 * sigma 4 (promotedF4Odd m) = 22 * 4 ^ m - 13 := by
  sorry

/-- Unconditional validity of the infinite promoted `F(3, 3^m)` family for every `m : Nat`. -/
theorem promotedF3Pow3_valid (m : Nat) :
    ValidPeriodic 3 (3 ^ m) (promotedF3Pow3 m) := by
  sorry

/-- Closed-form boundary savings `2 * sigma 3 (promotedF3Pow3 m) = 5 * (3^m - 1)` for every `m : Nat`. -/
theorem promotedF3Pow3_sigma (m : Nat) :
    2 * sigma 3 (promotedF3Pow3 m) = 5 * (3 ^ m - 1) := by
  sorry

/-- 2D Young-diagram quarter-split: parity sub-matrices are Young diagrams with exact row/column zero skew bounds. -/
theorem youngQuarterSplit_skew (r c : Nat) (M : Nat → Nat → Bool) (hY : IsYoungDiagram (2 * r) (2 * c) M) :
    let M00 := fun i j => M (2 * i) (2 * j);     let M01 := fun i j => M (2 * i) (2 * j + 1)
    let M10 := fun i j => M (2 * i + 1) (2 * j); let M11 := fun i j => M (2 * i + 1) (2 * j + 1)
    let z00 := countZeros2D r c M00; let z01 := countZeros2D r c M01
    let z10 := countZeros2D r c M10; let z11 := countZeros2D r c M11
    IsYoungDiagram r c M00 ∧ IsYoungDiagram r c M01 ∧ IsYoungDiagram r c M10 ∧ IsYoungDiagram r c M11 ∧
    (z01 ≤ z00 ∧ z00 ≤ z01 + r) ∧ (z11 ≤ z10 ∧ z10 ≤ z11 + r) ∧
    (z10 ≤ z00 ∧ z00 ≤ z10 + c) ∧ (z11 ≤ z01 ∧ z01 ≤ z11 + c) ∧
    (z10 + z11 ≤ z00 + z01 ∧ z00 + z01 ≤ z10 + z11 + 2 * c) := by
  sorry

/-- Coupled-corner lemma: if quarter `M01` has zero `false` entries, then `M11` is all `true` and `z00, z10 ≤ r`. -/
theorem youngQuarterSplit_coupledCorner (r c : Nat) (M : Nat → Nat → Bool)
    (hY : IsYoungDiagram (2 * r) (2 * c) M)
    (hz01 : countZeros2D r c (fun i j => M (2 * i) (2 * j + 1)) = 0) :
    countZeros2D r c (fun i j => M (2 * i + 1) (2 * j + 1)) = 0 ∧
    countZeros2D r c (fun i j => M (2 * i) (2 * j)) ≤ r ∧
    countZeros2D r c (fun i j => M (2 * i + 1) (2 * j)) ≤ r := by
  sorry

/-- Diagonal-Clamp Periodic Young4 Sorting Theorem: for any `d ≥ 1` and any valid 4-column periodic cleanup `f4`
    (`ValidPeriodic 4 d f4`), `(3, 4d - 3) :: (1, 1) :: f4` sorts all `4 * R` wires for every Young4 profile of skew `d`. -/
theorem diagClampNet_sorts_young4 (d R : Nat) (hd : 0 < d) (f4 : List PGate)
    (hf4 : ValidPeriodic 4 d f4) (z : Nat → Nat) (hz : IsYoung4Profile d R z) :
    IsSortedWithZeros (4 * R) (sumRange z 4) (applyPNet 4 R (diagClampNet d f4) (ProfileInit 4 z)) := by
  sorry

/-- Strict boundary-savings inequality `4 * d - 3 < sigma 4 (diagClampNet d (promotedF4Pow4 m))` for `d = 4^m` (`m ≥ 1`). -/
theorem diagClampNet_strictlyBeats_even (m : Nat) (hm : 1 ≤ m) :
    4 * (4 ^ m) - 3 < sigma 4 (diagClampNet (4 ^ m) (promotedF4Pow4 m)) := by
  sorry

/-- Strict boundary-savings inequality `4 * d - 3 < sigma 4 (diagClampNet d (promotedF4Odd m))` for `d = 2 * 4^m` (`m ≥ 1`). -/
theorem diagClampNet_strictlyBeats_odd (m : Nat) (hm : 1 ≤ m) :
    4 * (4 ^ m * 2) - 3 < sigma 4 (diagClampNet (4 ^ m * 2) (promotedF4Odd m)) := by
  sorry

end PeriodicMerge

end
