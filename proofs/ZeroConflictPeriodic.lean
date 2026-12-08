module

/-!
# Zero-Conflict Column-Major Periodic SIMD & Exact `+∞` Boundary-Pruning Theorems

Pure core Lean 4.35.0 formalization (zero external dependencies, zero `sorry`,
standard axioms only) of the two structural theorems behind SortForge's Pillar 3
PQC / `djbsort`-killer kernels (`src/forge/pqc.rs`, `scripts/bench_pqc_djbsort.cpp`):

1. **Zero-Conflict Column-Major SIMD Execution Theorem (`zeroConflict_gate_simd_eq_scalar`,
   `zeroConflict_net_simd_eq_scalar`, `disjoint_cols_simd_commute`, `conflict_breaks_simd`,
   `promoted_pqc_kernels_zero_conflict`):**
   Every execution model (single scalar row, sequential scalar loop, single `W`-wide SIMD
   chunk, SIMD chunk loop, and simultaneous all-row semantics) is unified under a single
   masked parallel update operator `applyPGateMask`. Whenever `u % g ≠ (u + s) % g`,
   disjoint row masks compose by pure union (`applyPGateMask_disjoint_union`), yielding
   width- and order-independent bit-exact equivalence and `+∞` top-sentinel preservation.

2. **Exact `+∞` Boundary-Pruning Theorem (`applyNet_padTop_eq_prune`,
   `pruneTopPosInf_sorts`, `sort768_to_sort761_sound`):**
   Over any bounded totally ordered carrier with top sentinel (`Bool` or `Fin (K + 1)`),
   dropping comparators touching sentinel wires `≥ M` yields a sound `M`-wire sorting network.
-/

@[expose] public section

namespace ZeroConflictPeriodic

/-! ### Part 1: Bounded Totally Ordered Carrier with Top Sentinel (`+∞`) -/

structure BoundedLinOrd (α : Type) where
  le : α → α → Prop
  min : α → α → α
  max : α → α → α
  top : α
  min_top : ∀ x, min x top = x
  max_top : ∀ x, max x top = top

def boolBoundedLinOrd : BoundedLinOrd Bool where
  le a b := a = false ∨ b = true
  min a b := a && b
  max a b := a || b
  top := true
  min_top x := by cases x <;> rfl
  max_top x := by cases x <;> rfl

def finBoundedLinOrd (K : Nat) : BoundedLinOrd (Fin (K + 1)) where
  le a b := a.val ≤ b.val
  min a b := if a.val ≤ b.val then a else b
  max a b := if a.val ≤ b.val then b else a
  top := ⟨K, Nat.lt_succ_self K⟩
  min_top x := by have : x.val ≤ K := Nat.le_of_lt_succ x.isLt; simp [this]
  max_top x := by have : x.val ≤ K := Nat.le_of_lt_succ x.isLt; simp [this]

/-! ### Part 2: Zero-Conflict Column-Major SIMD Execution via Masked Parallel Union -/

structure PGate where
  u : Nat
  s : Nat
  deriving DecidableEq, Repr

def PGate.targetCol (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) % g
def PGate.rowShift (g : Nat) (gt : PGate) : Nat := (gt.u + gt.s) / g
def PGate.WellFormed (g : Nat) (gt : PGate) : Prop := gt.u < g ∧ 0 < gt.s

theorem pgate_flat_index_eq (g r : Nat) (gt : PGate) :
    r * g + gt.u + gt.s = (r + gt.rowShift g) * g + gt.targetCol g := by
  unfold PGate.rowShift PGate.targetCol
  have := Nat.div_add_mod (gt.u + gt.s) g
  rw [Nat.add_mul, Nat.add_assoc, Nat.mul_comm ((gt.u + gt.s) / g) g]; omega

/-- Zero-conflict condition: source column `u % g` and target column `(u + s) % g` are distinct. -/
def ZeroConflict (g : Nat) (gt : PGate) : Prop := gt.u % g ≠ (gt.u + gt.s) % g

instance (g : Nat) (gt : PGate) : Decidable (ZeroConflict g gt) :=
  inferInstanceAs (Decidable (gt.u % g ≠ (gt.u + gt.s) % g))

theorem zeroConflict_u_ne_v {g : Nat} {gt : PGate} (hwf : gt.WellFormed g)
    (hzc : ZeroConflict g gt) : gt.u ≠ gt.targetCol g := by
  unfold ZeroConflict at hzc; unfold PGate.targetCol; rwa [Nat.mod_eq_of_lt hwf.1] at hzc

abbrev Grid (α : Type) := Nat → Nat → α

def TopPadded {α : Type} (B : BoundedLinOrd α) (R : Nat) (grid : Grid α) : Prop :=
  ∀ c r, R ≤ r → grid c r = B.top

/-- Unified masked parallel update for periodic gate `gt` on active row set `P`:
    simultaneously updates `(u, r)` and `(v, r + q)` for every `r` satisfying `P r`. -/
def applyPGateMask {α : Type} (B : BoundedLinOrd α) (g : Nat) (gt : PGate)
    (P : Nat → Prop) [DecidablePred P] (grid : Grid α) : Grid α :=
  fun c row =>
    if c = gt.u ∧ P row then B.min (grid gt.u row) (grid (gt.targetCol g) (row + gt.rowShift g))
    else if c = gt.targetCol g ∧ gt.rowShift g ≤ row ∧ P (row - gt.rowShift g) then
      B.max (grid gt.u (row - gt.rowShift g)) (grid (gt.targetCol g) row)
    else grid c row

/-- **Core Disjoint-Union Law:** Under `u ≠ v`, sequential updates on disjoint row sets `P`
    and `Q` have zero read-after-write hazards and collapse to a single parallel update on `P ∨ Q`! -/
theorem applyPGateMask_disjoint_union {α : Type} (B : BoundedLinOrd α) (g : Nat) (gt : PGate)
    (huv : gt.u ≠ gt.targetCol g)
    (P Q : Nat → Prop) [DecidablePred P] [DecidablePred Q]
    (hdisj : ∀ r, ¬ (P r ∧ Q r)) (grid : Grid α) :
    applyPGateMask B g gt Q (applyPGateMask B g gt P grid) =
    applyPGateMask B g gt (fun r => P r ∨ Q r) grid := by
  funext c row; unfold applyPGateMask
  have h1 : ∀ r, Q r → ¬ P r := fun r hq hp => hdisj r ⟨hp, hq⟩
  grind

/-- **Disjoint-Column Commutativity Law:** Two zero-conflict masked updates on disjoint column
    pairs `{u1, v1} ∩ {u2, v2} = ∅` commute identically for ANY masks `P1, P2`! -/
theorem applyPGateMask_commute {α : Type} (B : BoundedLinOrd α) (g : Nat) (g1 g2 : PGate)
    (hdisj : g1.u ≠ g2.u ∧ g1.u ≠ g2.targetCol g ∧
             g1.targetCol g ≠ g2.u ∧ g1.targetCol g ≠ g2.targetCol g)
    (P1 P2 : Nat → Prop) [DecidablePred P1] [DecidablePred P2] (grid : Grid α) :
    applyPGateMask B g g2 P2 (applyPGateMask B g g1 P1 grid) =
    applyPGateMask B g g1 P1 (applyPGateMask B g g2 P2 grid) := by
  funext c row; unfold applyPGateMask; grind

private theorem applyPGateMask_ext {α : Type} (B : BoundedLinOrd α) (g : Nat) (gt : PGate)
    (P Q : Nat → Prop) [DecidablePred P] [DecidablePred Q] (h : ∀ r, P r ↔ Q r) (grid : Grid α) :
    applyPGateMask B g gt P grid = applyPGateMask B g gt Q grid := by
  funext c row; unfold applyPGateMask; grind

/-- Single scalar row step, sequential scalar loop, simultaneous semantics, and `W`-wide SIMD. -/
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

private theorem applyPGateScalarAux_eq {α : Type} (B : BoundedLinOrd α) (g R : Nat) (gt : PGate)
    (huv : gt.u ≠ gt.targetCol g) (k : Nat) (grid : Grid α) :
    applyPGateScalarAux B g R gt k grid =
      applyPGateMask B g gt (fun row => row < k ∧ row + gt.rowShift g < R) grid := by
  induction k with
  | zero => funext c row; unfold applyPGateScalarAux applyPGateMask; grind
  | succ m ih =>
    simp only [applyPGateScalarAux, scalarRowStep, ih]
    rw [applyPGateMask_disjoint_union B g gt huv _ _ (by intro r; omega)]
    exact applyPGateMask_ext B g gt _ _ (by intro r; omega) grid

private theorem applyPGateSIMDAux_eq {α : Type} (B : BoundedLinOrd α) (g W : Nat) (gt : PGate)
    (huv : gt.u ≠ gt.targetCol g) (k : Nat) (grid : Grid α) :
    applyPGateSIMDAux B g W gt k grid = applyPGateMask B g gt (fun row => row < k * W) grid := by
  induction k with
  | zero => funext c row; unfold applyPGateSIMDAux applyPGateMask; grind
  | succ m ih =>
    simp only [applyPGateSIMDAux, simdChunkStep, ih]
    rw [applyPGateMask_disjoint_union B g gt huv _ _ (by intro r; omega)]
    exact applyPGateMask_ext B g gt _ _ (by intro r; rw [Nat.succ_mul]; omega) grid

/-- **LANDMARK THEOREM 1A (Zero-Conflict Column-Major SIMD Execution Theorem — Single Gate):**
    Bit-exact scalar equivalence, simultaneous equivalence, and `+∞` invariant preservation. -/
theorem zeroConflict_gate_simd_eq_scalar {α : Type} (B : BoundedLinOrd α)
    (g R W numChunks : Nat) (hcov : R ≤ numChunks * W)
    (gt : PGate) (hwf : gt.WellFormed g) (hzc : ZeroConflict g gt)
    (grid : Grid α) (hpad : TopPadded B R grid) :
    (∀ c row, row < R →
      applyPGateSIMD B g W numChunks gt grid c row = applyPGateScalar B g R gt grid c row) ∧
    (∀ c row, row < R →
      applyPGateSIMD B g W numChunks gt grid c row = applyPGateSimultaneous B g gt grid c row) ∧
    TopPadded B R (applyPGateSIMD B g W numChunks gt grid) := by
  have huv := zeroConflict_u_ne_v hwf hzc
  unfold TopPadded at hpad ⊢
  simp only [applyPGateSIMD, applyPGateScalar, applyPGateSimultaneous,
    applyPGateSIMDAux_eq B g W gt huv, applyPGateScalarAux_eq B g R gt huv, applyPGateMask]
  have hmin := B.min_top; have hmax := B.max_top
  refine ⟨fun c row hrow => by grind, fun c row hrow => by grind, fun c row hrow => by grind⟩

def applyPNetScalar {α : Type} (B : BoundedLinOrd α) (g R : Nat) : List PGate → Grid α → Grid α
  | [], grid => grid
  | gt :: rest, grid => applyPNetScalar B g R rest (applyPGateScalar B g R gt grid)

def applyPNetSIMD {α : Type} (B : BoundedLinOrd α) (g W numChunks : Nat) : List PGate → Grid α → Grid α
  | [], grid => grid
  | gt :: rest, grid => applyPNetSIMD B g W numChunks rest (applyPGateSIMD B g W numChunks gt grid)

private theorem applyPGateScalar_congr_active {α : Type} (B : BoundedLinOrd α) (g R : Nat)
    (gt : PGate) (g1 g2 : Grid α) (h : ∀ c row, row < R → g1 c row = g2 c row) :
    ∀ c row, row < R → applyPGateScalar B g R gt g1 c row = applyPGateScalar B g R gt g2 c row := by
  suffices ∀ k c row, row < R →
      applyPGateScalarAux B g R gt k g1 c row = applyPGateScalarAux B g R gt k g2 c row from this R
  intro k; induction k with
  | zero => exact h
  | succ m ih => intro c row hrow; unfold applyPGateScalarAux scalarRowStep applyPGateMask; grind

/-- **LANDMARK THEOREM 1B (Zero-Conflict Column-Major SIMD Execution Theorem — Full Network).** -/
theorem zeroConflict_net_simd_eq_scalar {α : Type} (B : BoundedLinOrd α)
    (g R W numChunks : Nat) (hcov : R ≤ numChunks * W)
    (net : List PGate) (hnet : ∀ gt ∈ net, gt.WellFormed g ∧ ZeroConflict g gt)
    (grid : Grid α) (hpad : TopPadded B R grid) :
    (∀ c row, row < R →
      applyPNetSIMD B g W numChunks net grid c row = applyPNetScalar B g R net grid c row) ∧
    TopPadded B R (applyPNetSIMD B g W numChunks net grid) := by
  suffices ∀ gSimd gScal, (∀ c row, row < R → gSimd c row = gScal c row) → TopPadded B R gSimd →
      (∀ c row, row < R →
        applyPNetSIMD B g W numChunks net gSimd c row = applyPNetScalar B g R net gScal c row) ∧
      TopPadded B R (applyPNetSIMD B g W numChunks net gSimd) from
    this grid grid (fun _ _ _ => rfl) hpad
  induction net with
  | nil => intro _ _ hagree hpad'; exact ⟨hagree, hpad'⟩
  | cons gt rest ih =>
    intro gSimd gScal hagree hpad'
    have ⟨hwf, hzc⟩ := hnet gt (List.mem_cons_self ..)
    have ⟨hstep_eq, _, hstep_pad⟩ :=
      zeroConflict_gate_simd_eq_scalar B g R W numChunks hcov gt hwf hzc gSimd hpad'
    apply ih (fun x hx => hnet x (List.mem_cons_of_mem gt hx)) _ _ _ hstep_pad
    intro c row hrow
    rw [hstep_eq c row hrow]
    exact applyPGateScalar_congr_active B g R gt gSimd gScal hagree c row hrow

/-- **LANDMARK THEOREM 1C (Disjoint-Column Fused Parallel Stage Commutativity — `vgate2`/`vgate4`).** -/
theorem disjoint_cols_simd_commute {α : Type} (B : BoundedLinOrd α)
    (g W numChunks : Nat) (g1 g2 : PGate)
    (hwf1 : g1.WellFormed g) (hzc1 : ZeroConflict g g1)
    (hwf2 : g2.WellFormed g) (hzc2 : ZeroConflict g g2)
    (hdisj : g1.u ≠ g2.u ∧ g1.u ≠ g2.targetCol g ∧
             g1.targetCol g ≠ g2.u ∧ g1.targetCol g ≠ g2.targetCol g)
    (grid : Grid α) :
    applyPGateSIMD B g W numChunks g2 (applyPGateSIMD B g W numChunks g1 grid) =
    applyPGateSIMD B g W numChunks g1 (applyPGateSIMD B g W numChunks g2 grid) := by
  have huv1 := zeroConflict_u_ne_v hwf1 hzc1
  have huv2 := zeroConflict_u_ne_v hwf2 hzc2
  simp only [applyPGateSIMD, applyPGateSIMDAux_eq B g W g1 huv1, applyPGateSIMDAux_eq B g W g2 huv2]
  exact applyPGateMask_commute B g g1 g2 hdisj _ _ grid

/-- **Necessity Lemma (`conflict_breaks_simd`):**
    When `u % g = (u + s) % g`, `W = 2` SIMD diverges from scalar row-by-row execution. -/
theorem conflict_breaks_simd :
    let gt : PGate := ⟨0, 1⟩
    let grid : Grid Bool := fun _ row => if row = 0 then true else if row < 3 then false else true
    TopPadded boolBoundedLinOrd 3 grid ∧
    ¬ ZeroConflict 1 gt ∧
    applyPGateSIMD boolBoundedLinOrd 1 2 2 gt grid 0 2 ≠
      applyPGateScalar boolBoundedLinOrd 1 3 gt grid 0 2 :=
  ⟨fun _ r hr => by simp [show r ≠ 0 by omega, show ¬(r < 3) by omega, boolBoundedLinOrd],
   by decide, by decide⟩

/-! ### Part 2B: Kernel-Verified Zero-Conflict Check on ALL Promoted PQC Kernels -/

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

/-- **LANDMARK THEOREM 1D (Promoted PQC Kernels Verified Zero-Conflict & Stage-Disjoint).** -/
theorem promoted_pqc_kernels_zero_conflict :
    kernelZeroConflict 4 stages_F4_4 = true ∧
    kernelZeroConflict 4 stages_F4_8 = true ∧
    kernelZeroConflict 4 stages_F4_16 = true ∧
    kernelZeroConflict 8 stages_F8_8 = true := by decide

/-! ### Part 3: Exact `+∞` Boundary-Pruning Theorem (`Sort_768 → Sort_761`) -/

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

def IsSortedPrefix {α : Type} (B : BoundedLinOrd α) (K : Nat) (v : Nat → α) : Prop :=
  ∀ i j, i < j → j < K → B.le (v i) (v j)

/-- **Core Simulation Lemma (`applyNet_padTop_eq_prune`):**
    Running `net` on `padTop B M v` agrees with `pruneTopPosInf M net` on `< M` and preserves `+∞` on `≥ M`. -/
theorem applyNet_padTop_eq_prune {α : Type} (B : BoundedLinOrd α) (M N : Nat)
    (net : List (Nat × Nat)) (hstd : StandardNet N net) (v : Nat → α) :
    (∀ i, i < M → applyNet B net (padTop B M v) i = applyNet B (pruneTopPosInf M net) v i) ∧
    (∀ i, M ≤ i → applyNet B net (padTop B M v) i = B.top) := by
  suffices ∀ uFull uPruned, (∀ i, i < M → uFull i = uPruned i) → (∀ i, M ≤ i → uFull i = B.top) →
      (∀ i, i < M → applyNet B net uFull i = applyNet B (pruneTopPosInf M net) uPruned i) ∧
      (∀ i, M ≤ i → applyNet B net uFull i = B.top) from
    this (padTop B M v) v (fun i hi => by simp [padTop, hi])
      (fun i hi => by simp [padTop, show ¬(i < M) by omega])
  have hmin := B.min_top; have hmax := B.max_top
  induction net with
  | nil => intro _ _ hagree htop; exact ⟨hagree, htop⟩
  | cons c cs ih =>
    intro uFull uPruned hagree htop
    have ⟨hcab, _⟩ := hstd c (List.mem_cons_self ..)
    have hcs : StandardNet N cs := fun x hx => hstd x (List.mem_cons_of_mem c hx)
    by_cases hkeep : c.2 < M
    · simp only [pruneTopPosInf, List.filter_cons, decide_eq_true hkeep, applyNet]
      exact ih hcs (applyCE B c uFull) (applyCE B c uPruned)
        (fun i hi => by unfold applyCE; grind) (fun i hi => by unfold applyCE; grind)
    · have hnoop : applyCE B c uFull = uFull := by funext i; unfold applyCE; grind
      simp only [pruneTopPosInf, List.filter_cons, decide_eq_false hkeep, applyNet, hnoop]
      exact ih hcs uFull uPruned hagree htop

theorem pruneTopPosInf_standard (M N : Nat) (net : List (Nat × Nat)) (hstd : StandardNet N net) :
    StandardNet M (pruneTopPosInf M net) := fun c hc =>
  let ⟨hm, hk⟩ := List.mem_filter.mp hc
  ⟨(hstd c hm).1, of_decide_eq_true hk⟩

theorem pruneTopPosInf_length_le (M : Nat) (net : List (Nat × Nat)) :
    (pruneTopPosInf M net).length ≤ net.length := List.length_filter_le _ _

/-- **LANDMARK THEOREM 2A (Exact `+∞` Boundary-Pruning Soundness — ALL `M ≤ N`).** -/
theorem pruneTopPosInf_sorts {α : Type} (B : BoundedLinOrd α) (M N : Nat) (hMN : M ≤ N)
    (net : List (Nat × Nat)) (hstd : StandardNet N net)
    (hsorts : ∀ v : Nat → α, IsSortedPrefix B N (applyNet B net v)) :
    StandardNet M (pruneTopPosInf M net) ∧
    (pruneTopPosInf M net).length ≤ net.length ∧
    (∀ v : Nat → α, IsSortedPrefix B M (applyNet B (pruneTopPosInf M net) v)) :=
  ⟨pruneTopPosInf_standard M N net hstd, pruneTopPosInf_length_le M net, fun v i j hij hjM => by
    have ⟨heq, _⟩ := applyNet_padTop_eq_prune B M N net hstd v
    rw [← heq i (by omega), ← heq j hjM]
    exact hsorts (padTop B M v) i j hij (by omega)⟩

/-- **LANDMARK THEOREM 2B (`Sort_768 → Sort_761` OpenSSH `sntrup761` Instantiation).** -/
theorem sort768_to_sort761_sound {α : Type} (B : BoundedLinOrd α)
    (net : List (Nat × Nat)) (hstd : StandardNet 768 net)
    (hsorts : ∀ v : Nat → α, IsSortedPrefix B 768 (applyNet B net v)) :
    StandardNet 761 (pruneTopPosInf 761 net) ∧
    (pruneTopPosInf 761 net).length ≤ net.length ∧
    (∀ v : Nat → α, IsSortedPrefix B 761 (applyNet B (pruneTopPosInf 761 net) v)) :=
  pruneTopPosInf_sorts B 761 768 (by decide) net hstd hsorts

end ZeroConflictPeriodic


end
#print axioms ZeroConflictPeriodic.zeroConflict_gate_simd_eq_scalar
#print axioms ZeroConflictPeriodic.zeroConflict_net_simd_eq_scalar
#print axioms ZeroConflictPeriodic.disjoint_cols_simd_commute
#print axioms ZeroConflictPeriodic.conflict_breaks_simd
#print axioms ZeroConflictPeriodic.promoted_pqc_kernels_zero_conflict
#print axioms ZeroConflictPeriodic.applyNet_padTop_eq_prune
#print axioms ZeroConflictPeriodic.pruneTopPosInf_sorts
#print axioms ZeroConflictPeriodic.sort768_to_sort761_sound
