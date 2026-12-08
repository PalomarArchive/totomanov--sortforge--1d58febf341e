module

/-!
# Zero-Conflict Column-Major Periodic SIMD Equivalence and Top-Sentinel Boundary Pruning

Trusted statement surface for `ZeroConflictPeriodic` (Anton Totomanov, *Sortforge* Paper 8,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/ZeroConflictPeriodic.lean`.
-/

@[expose] public section

namespace ZeroConflictPeriodic

/-! ### Top-Sentinel Carrier Abstraction -/

/-- Carrier with relation `le`, binary `min`/`max`, and top sentinel satisfying `min_top` and `max_top`. -/
structure BoundedLinOrd (α : Type) where
  le : α → α → Prop
  min : α → α → α
  max : α → α → α
  top : α
  min_top : ∀ x, min x top = x
  max_top : ∀ x, max x top = top

/-- Concrete Boolean instance of `BoundedLinOrd` with `top := true`. -/
def boolBoundedLinOrd : BoundedLinOrd Bool where
  le a b := a = false ∨ b = true
  min a b := a && b
  max a b := a || b
  top := true
  min_top x := by cases x <;> rfl
  max_top x := by cases x <;> rfl

/-! ### Periodic Templates, Column-Major Grid, and Masked Parallel Semantics -/

/-- Periodic comparator template `(u, s)` on a `g`-column grid. -/
structure PGate where
  u : Nat
  s : Nat
  deriving DecidableEq, Repr

/-- Target column `(u + s) % g`, row shift `(u + s) / g`, well-formedness (`u < g ∧ 0 < s`), and zero-conflict (`u % g ≠ (u + s) % g`). -/
def PGate.targetCol (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) % g
def PGate.rowShift (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) / g
def PGate.WellFormed (g : Nat) (gt : PGate) : Prop := gt.u < g ∧ 0 < gt.s
def ZeroConflict (g : Nat) (gt : PGate) : Prop := gt.u % g ≠ (gt.u + gt.s) % g

/-- Column-major 2D grid `(col, row) ↦ α` and top-sentinel padding on rows `r ≥ R`. -/
abbrev Grid (α : Type) := Nat → Nat → α
def TopPadded {α : Type} (B : BoundedLinOrd α) (R : Nat) (grid : Grid α) : Prop :=
  ∀ c r, R ≤ r → grid c r = B.top

/-- Unified masked parallel update for periodic gate `gt` on active row predicate `P`. -/
def applyPGateMask {α : Type} (B : BoundedLinOrd α) (g : Nat) (gt : PGate)
    (P : Nat → Prop) [DecidablePred P] (grid : Grid α) : Grid α :=
  fun c row =>
    if c = gt.u ∧ P row then B.min (grid gt.u row) (grid (gt.targetCol g) (row + gt.rowShift g))
    else if c = gt.targetCol g ∧ gt.rowShift g ≤ row ∧ P (row - gt.rowShift g) then
      B.max (grid gt.u (row - gt.rowShift g)) (grid (gt.targetCol g) row)
    else grid c row

/-- Single scalar row step, sequential scalar loop, simultaneous all-row semantics, and `W`-wide SIMD chunk loop. -/
def scalarRowStep {α : Type} (B : BoundedLinOrd α) (g R : Nat) (gt : PGate)
    (r : Nat) (grid : Grid α) : Grid α :=
  applyPGateMask B g gt (fun row => row = r ∧ r + gt.rowShift g < R) grid

def applyPGateScalarAux {α : Type} (B : BoundedLinOrd α) (g R : Nat) (gt : PGate) :
    Nat → Grid α → Grid α
  | 0, grid => grid
  | k + 1, grid => scalarRowStep B g R gt k (applyPGateScalarAux B g R gt k grid)

def applyPGateScalar {α : Type} (B : BoundedLinOrd α) (g R : Nat) (gt : PGate) (grid : Grid α) : Grid α :=
  applyPGateScalarAux B g R gt R grid

def applyPGateSimultaneous {α : Type} (B : BoundedLinOrd α) (g : Nat) (gt : PGate) (grid : Grid α) : Grid α :=
  applyPGateMask B g gt (fun _ => True) grid

def simdChunkStep {α : Type} (B : BoundedLinOrd α) (g W : Nat) (gt : PGate)
    (chunk : Nat) (grid : Grid α) : Grid α :=
  applyPGateMask B g gt (fun row => chunk * W ≤ row ∧ row < chunk * W + W) grid

def applyPGateSIMDAux {α : Type} (B : BoundedLinOrd α) (g W : Nat) (gt : PGate) :
    Nat → Grid α → Grid α
  | 0, grid => grid
  | k + 1, grid => simdChunkStep B g W gt k (applyPGateSIMDAux B g W gt k grid)

def applyPGateSIMD {α : Type} (B : BoundedLinOrd α) (g W numChunks : Nat) (gt : PGate) (grid : Grid α) : Grid α :=
  applyPGateSIMDAux B g W gt numChunks grid

def applyPNetScalar {α : Type} (B : BoundedLinOrd α) (g R : Nat) : List PGate → Grid α → Grid α
  | [], grid => grid
  | gt :: rest, grid => applyPNetScalar B g R rest (applyPGateScalar B g R gt grid)

def applyPNetSIMD {α : Type} (B : BoundedLinOrd α) (g W numChunks : Nat) : List PGate → Grid α → Grid α
  | [], grid => grid
  | gt :: rest, grid => applyPNetSIMD B g W numChunks rest (applyPGateSIMD B g W numChunks gt grid)

/-! ### Staged Periodic Kernels and Decidable Zero-Conflict / Disjoint-Stage Checker -/

def stages_F4_4 : List (List PGate) :=
  [[⟨2, 6⟩, ⟨3, 6⟩], [⟨1, 3⟩, ⟨3, 3⟩], [⟨3, 5⟩], [⟨2, 2⟩, ⟨3, 2⟩], [⟨3, 1⟩]]

def stages_F4_8 : List (List PGate) :=
  [[⟨2, 14⟩, ⟨3, 14⟩], [⟨1, 7⟩, ⟨3, 7⟩], [⟨3, 13⟩], [⟨2, 6⟩, ⟨3, 6⟩],
   [⟨3, 5⟩], [⟨2, 2⟩, ⟨3, 2⟩], [⟨1, 1⟩], [⟨3, 1⟩]]

def stages_F4_16 : List (List PGate) :=
  [[⟨2, 30⟩, ⟨3, 30⟩], [⟨1, 15⟩, ⟨3, 15⟩], [⟨3, 29⟩], [⟨2, 14⟩, ⟨3, 14⟩], [⟨3, 13⟩],
   [⟨2, 6⟩, ⟨3, 6⟩], [⟨1, 3⟩, ⟨3, 3⟩], [⟨3, 5⟩], [⟨2, 2⟩, ⟨3, 2⟩], [⟨3, 1⟩]]

def stages_F8_8 : List (List PGate) :=
  [[⟨4, 28⟩, ⟨5, 28⟩, ⟨6, 28⟩, ⟨7, 28⟩], [⟨2, 14⟩, ⟨3, 14⟩, ⟨6, 14⟩, ⟨7, 14⟩],
   [⟨6, 26⟩, ⟨7, 26⟩], [⟨4, 12⟩, ⟨5, 12⟩, ⟨6, 12⟩, ⟨7, 12⟩], [⟨6, 10⟩, ⟨7, 10⟩],
   [⟨4, 4⟩, ⟨5, 4⟩, ⟨6, 4⟩, ⟨7, 4⟩], [⟨2, 2⟩, ⟨3, 2⟩, ⟨6, 2⟩, ⟨7, 2⟩],
   [⟨1, 7⟩, ⟨3, 7⟩, ⟨5, 7⟩, ⟨7, 7⟩], [⟨1, 3⟩, ⟨3, 3⟩, ⟨5, 3⟩, ⟨7, 3⟩],
   [⟨1, 1⟩, ⟨3, 1⟩, ⟨5, 1⟩, ⟨7, 1⟩]]

def allDistinct : List Nat → Bool
  | [] => true
  | x :: xs => !(xs.contains x) && allDistinct xs

def stageZeroConflictAndDisjoint (g : Nat) (stage : List PGate) : Bool :=
  stage.all (fun gt => decide (gt.u < g ∧ 0 < gt.s ∧ gt.u % g ≠ (gt.u + gt.s) % g)) &&
  allDistinct (stage.flatMap (fun gt => [gt.u, gt.targetCol g]))

def kernelZeroConflict (g : Nat) (stages : List (List PGate)) : Bool :=
  stages.all (stageZeroConflictAndDisjoint g)

/-! ### Standard Comparator Networks and Top-Sentinel Boundary Pruning -/

/-- Every comparator `(a, b)` satisfies `a < b < N`. -/
def StandardNet (N : Nat) (net : List (Nat × Nat)) : Prop := ∀ c ∈ net, c.1 < c.2 ∧ c.2 < N

def applyCE {α : Type} (B : BoundedLinOrd α) (c : Nat × Nat) (v : Nat → α) : Nat → α := fun i =>
  if i = c.1 then B.min (v c.1) (v c.2)
  else if i = c.2 then B.max (v c.1) (v c.2)
  else v i

def applyNet {α : Type} (B : BoundedLinOrd α) : List (Nat × Nat) → (Nat → α) → (Nat → α)
  | [], v => v
  | c :: cs, v => applyNet B cs (applyCE B c v)

def padTop {α : Type} (B : BoundedLinOrd α) (M : Nat) (v : Nat → α) : Nat → α :=
  fun i => if i < M then v i else B.top

def pruneTopPosInf (M : Nat) (net : List (Nat × Nat)) : List (Nat × Nat) :=
  net.filter (fun c => decide (c.2 < M))

/-- Prefix `[0, K)` is pairwise non-decreasing under `B.le`. -/
def IsSortedPrefix {α : Type} (B : BoundedLinOrd α) (K : Nat) (v : Nat → α) : Prop :=
  ∀ i j, i < j → j < K → B.le (v i) (v j)

/-! ### Headline Theorems -/

/-- Flat-to-grid index identity: `r * g + gt.u + gt.s = (r + gt.rowShift g) * g + gt.targetCol g`. -/
theorem pgate_flat_index_eq (g r : Nat) (gt : PGate) :
    r * g + gt.u + gt.s = (r + gt.rowShift g) * g + gt.targetCol g := by
  sorry

/-- Disjoint-Union Law: when `gt.u ≠ gt.targetCol g` and row masks `P, Q` are pointwise disjoint
    (`∀ r, ¬ (P r ∧ Q r)`), sequential masked updates collapse to the union mask `P ∨ Q`. -/
theorem applyPGateMask_disjoint_union {α : Type} (B : BoundedLinOrd α) (g : Nat) (gt : PGate)
    (huv : gt.u ≠ gt.targetCol g)
    (P Q : Nat → Prop) [DecidablePred P] [DecidablePred Q]
    (hdisj : ∀ r, ¬ (P r ∧ Q r)) (grid : Grid α) :
    applyPGateMask B g gt Q (applyPGateMask B g gt P grid) =
    applyPGateMask B g gt (fun r => P r ∨ Q r) grid := by
  sorry

/-- Disjoint-Column Commutativity Law: masked updates for `g1, g2` commute for any masks `P1, P2`
    whenever `{g1.u, g1.targetCol g}` and `{g2.u, g2.targetCol g}` are disjoint (`hdisj`). -/
theorem applyPGateMask_commute {α : Type} (B : BoundedLinOrd α) (g : Nat) (g1 g2 : PGate)
    (hdisj : g1.u ≠ g2.u ∧ g1.u ≠ g2.targetCol g ∧
             g1.targetCol g ≠ g2.u ∧ g1.targetCol g ≠ g2.targetCol g)
    (P1 P2 : Nat → Prop) [DecidablePred P1] [DecidablePred P2] (grid : Grid α) :
    applyPGateMask B g g2 P2 (applyPGateMask B g g1 P1 grid) =
    applyPGateMask B g g1 P1 (applyPGateMask B g g2 P2 grid) := by
  sorry

/-- Single-Gate Zero-Conflict SIMD Equivalence: for `B : BoundedLinOrd α`, `R ≤ numChunks * W`,
    well-formed zero-conflict `gt`, and `TopPadded B R grid`, `applyPGateSIMD` agrees on `row < R`
    with `applyPGateScalar` and `applyPGateSimultaneous` and preserves `TopPadded B R`. -/
theorem zeroConflict_gate_simd_eq_scalar {α : Type} (B : BoundedLinOrd α)
    (g R W numChunks : Nat) (hcov : R ≤ numChunks * W)
    (gt : PGate) (hwf : gt.WellFormed g) (hzc : ZeroConflict g gt)
    (grid : Grid α) (hpad : TopPadded B R grid) :
    (∀ c row, row < R →
      applyPGateSIMD B g W numChunks gt grid c row = applyPGateScalar B g R gt grid c row) ∧
    (∀ c row, row < R →
      applyPGateSIMD B g W numChunks gt grid c row = applyPGateSimultaneous B g gt grid c row) ∧
    TopPadded B R (applyPGateSIMD B g W numChunks gt grid) := by
  sorry

/-- Full-Network Zero-Conflict SIMD Equivalence: for `B : BoundedLinOrd α`, `R ≤ numChunks * W`,
    every gate in `net` satisfying `WellFormed g ∧ ZeroConflict g`, and `TopPadded B R grid`,
    `applyPNetSIMD` agrees on `row < R` with `applyPNetScalar` and preserves `TopPadded B R`. -/
theorem zeroConflict_net_simd_eq_scalar {α : Type} (B : BoundedLinOrd α)
    (g R W numChunks : Nat) (hcov : R ≤ numChunks * W)
    (net : List PGate) (hnet : ∀ gt ∈ net, gt.WellFormed g ∧ ZeroConflict g gt)
    (grid : Grid α) (hpad : TopPadded B R grid) :
    (∀ c row, row < R →
      applyPNetSIMD B g W numChunks net grid c row = applyPNetScalar B g R net grid c row) ∧
    TopPadded B R (applyPNetSIMD B g W numChunks net grid) := by
  sorry

/-- Disjoint-Column SIMD Commutativity: for `B : BoundedLinOrd α`, well-formed zero-conflict
    gates `g1, g2` with disjoint column pairs (`hdisj`), and any `grid`, `applyPGateSIMD` commutes. -/
theorem disjoint_cols_simd_commute {α : Type} (B : BoundedLinOrd α)
    (g W numChunks : Nat) (g1 g2 : PGate)
    (hwf1 : g1.WellFormed g) (hzc1 : ZeroConflict g g1)
    (hwf2 : g2.WellFormed g) (hzc2 : ZeroConflict g g2)
    (hdisj : g1.u ≠ g2.u ∧ g1.u ≠ g2.targetCol g ∧
             g1.targetCol g ≠ g2.u ∧ g1.targetCol g ≠ g2.targetCol g)
    (grid : Grid α) :
    applyPGateSIMD B g W numChunks g2 (applyPGateSIMD B g W numChunks g1 grid) =
    applyPGateSIMD B g W numChunks g1 (applyPGateSIMD B g W numChunks g2 grid) := by
  sorry

/-- Conflict Counterexample: for `g = 1`, `gt = ⟨0, 1⟩`, `R = 3`, `W = 2`, `numChunks = 2` on
    `boolBoundedLinOrd`, `TopPadded` holds, `¬ ZeroConflict 1 gt`, and SIMD diverges from scalar at `(0, 2)`. -/
theorem conflict_breaks_simd :
    let gt : PGate := ⟨0, 1⟩
    let grid : Grid Bool := fun _ row => if row = 0 then true else if row < 3 then false else true
    TopPadded boolBoundedLinOrd 3 grid ∧
    ¬ ZeroConflict 1 gt ∧
    applyPGateSIMD boolBoundedLinOrd 1 2 2 gt grid 0 2 ≠
      applyPGateScalar boolBoundedLinOrd 1 3 gt grid 0 2 := by
  sorry

/-- Kernel-checked certification that `stages_F4_4`, `stages_F4_8`, `stages_F4_16` (`g = 4`)
    and `stages_F8_8` (`g = 8`) satisfy `kernelZeroConflict` (well-formed, zero-conflict, stage-disjoint). -/
theorem promoted_pqc_kernels_zero_conflict :
    kernelZeroConflict 4 stages_F4_4 = true ∧
    kernelZeroConflict 4 stages_F4_8 = true ∧
    kernelZeroConflict 4 stages_F4_16 = true ∧
    kernelZeroConflict 8 stages_F8_8 = true := by
  sorry

/-- Top-Sentinel Boundary-Pruning Simulation Lemma: for `B : BoundedLinOrd α`, `StandardNet N net`,
    and any `v`, `applyNet B net (padTop B M v)` agrees with `applyNet B (pruneTopPosInf M net) v`
    on `< M` and equals `B.top` on `≥ M`. -/
theorem applyNet_padTop_eq_prune {α : Type} (B : BoundedLinOrd α) (M N : Nat)
    (net : List (Nat × Nat)) (hstd : StandardNet N net) (v : Nat → α) :
    (∀ i, i < M → applyNet B net (padTop B M v) i = applyNet B (pruneTopPosInf M net) v i) ∧
    (∀ i, M ≤ i → applyNet B net (padTop B M v) i = B.top) := by
  sorry

/-- Boundary-Pruning Soundness for all `M ≤ N`: given `B : BoundedLinOrd α`, `M ≤ N`,
    `StandardNet N net`, and that `net` maps every `v` to `IsSortedPrefix B N`, `pruneTopPosInf M net`
    satisfies `StandardNet M`, length `≤ net.length`, and maps every `v` to `IsSortedPrefix B M`. -/
theorem pruneTopPosInf_sorts {α : Type} (B : BoundedLinOrd α) (M N : Nat) (hMN : M ≤ N)
    (net : List (Nat × Nat)) (hstd : StandardNet N net)
    (hsorts : ∀ v : Nat → α, IsSortedPrefix B N (applyNet B net v)) :
    StandardNet M (pruneTopPosInf M net) ∧
    (pruneTopPosInf M net).length ≤ net.length ∧
    (∀ v : Nat → α, IsSortedPrefix B M (applyNet B (pruneTopPosInf M net) v)) := by
  sorry

/-- Instantiation of `pruneTopPosInf_sorts` at `M = 761`, `N = 768` for any `B : BoundedLinOrd α`,
    `StandardNet 768 net`, and `hsorts : ∀ v, IsSortedPrefix B 768 (applyNet B net v)`. -/
theorem sort768_to_sort761_sound {α : Type} (B : BoundedLinOrd α)
    (net : List (Nat × Nat)) (hstd : StandardNet 768 net)
    (hsorts : ∀ v : Nat → α, IsSortedPrefix B 768 (applyNet B net v)) :
    StandardNet 761 (pruneTopPosInf 761 net) ∧
    (pruneTopPosInf 761 net).length ≤ net.length ∧
    (∀ v : Nat → α, IsSortedPrefix B 761 (applyNet B (pruneTopPosInf 761 net) v)) := by
  sorry

end ZeroConflictPeriodic

end
