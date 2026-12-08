module

/-!
# Nested Triple-Kraft Potential, Closure Soundness, and 3-Value Pruning for Comparator Networks

Trusted statement surface for `TripleKraft` (Anton Totomanov, *Sortforge* Paper 2,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/TripleKraft.lean`.
-/

@[expose] public section

namespace TripleKraft

/-! ### Comparator Networks and 3-Value Probes -/

/-- A directed comparator `(lo, hi)` puts `min` on `lo` and `max` on `hi`. -/
structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

/-- A sequential comparator network on `n` wires. -/
abbrev Net (n : Nat) := List (CE n)

/-- Single compare-exchange gate `c` evaluated on a `Nat`-valued wire array. -/
def CE.applyNat {n : Nat} (c : CE n) (v : Fin n → Nat) : Fin n → Nat :=
  fun w =>
    if w = c.lo then min (v c.lo) (v c.hi)
    else if w = c.hi then max (v c.lo) (v c.hi)
    else v w

/-- Sequential evaluation of a comparator network on a `Nat`-valued wire array. -/
def applyNetNat {n : Nat} : Net n → (Fin n → Nat) → (Fin n → Nat)
  | [], v => v
  | c :: cs, v => applyNetNat cs (c.applyNat v)

/-- 3-value probe placing `3` on `x`, `2` on `y`, `1` on `z`, and `0` elsewhere. -/
def probe3 {n : Nat} (x y z : Fin n) : Fin n → Nat :=
  fun w => if w = x then 3 else if w = y then 2 else if w = z then 1 else 0

/-- Whether comparator `c` has at least one nonzero input wire on state `v`. -/
def CE.touched {n : Nat} (c : CE n) (v : Fin n → Nat) : Bool :=
  decide (v c.lo ≠ 0 ∨ v c.hi ≠ 0)

/-- Number of comparators in `net` touched by nonzero entries during execution from `v`. -/
def touchedCount {n : Nat} : Net n → (Fin n → Nat) → Nat
  | [], _ => 0
  | c :: cs, v => (if c.touched v then 1 else 0) + touchedCount cs (c.applyNat v)

/-- Every pairwise-distinct triple `(x, y, z)` routes `(3, 2, 1)` to `(o1, o2, o3)`. -/
def Top3Correct {n : Nat} (net : Net n) (o1 o2 o3 : Fin n) : Prop :=
  ∀ x y z : Fin n, x ≠ y → x ≠ z → y ≠ z →
    let out := applyNetNat net (probe3 x y z)
    out o1 = 3 ∧ out o2 = 2 ∧ out o3 = 1

/-- Every non-degenerate `Top3Correct` network on `n` wires with distinct outputs `(o1, o2, o3)`
    has some pairwise-distinct input triple `(x, y, z)` with `B ≤ touchedCount net (probe3 x y z)`. -/
def P3AtLeast (n B : Nat) : Prop :=
  ∀ (net : Net n) (o1 o2 o3 : Fin n),
    (∀ c ∈ net, c.lo ≠ c.hi) →
    o1 ≠ o2 → o1 ≠ o3 → o2 ≠ o3 →
    Top3Correct net o1 o2 o3 →
    ∃ x y z : Fin n, x ≠ y ∧ x ≠ z ∧ y ≠ z ∧ B ≤ touchedCount net (probe3 x y z)

/-- Wire transposition swapping `a` and `b`. -/
def swapFin {n : Nat} (a b w : Fin n) : Fin n :=
  if w = a then b else if w = b then a else w

/-! ### Binary-Rounded Potential `nextPow2` and Finite Sums -/

/-- Fuel-bounded recursive helper for binary rounding up to a power of two. -/
def nextPow2Aux : Nat → Nat → Nat
  | 0, x => x
  | fuel + 1, x => if x ≤ 1 then x else 2 * nextPow2Aux fuel ((x + 1) / 2)

/-- `nextPow2 0 = 0`, and for `x > 0`, `nextPow2 x` is the smallest power of two `≥ x`. -/
def nextPow2 (x : Nat) : Nat := nextPow2Aux x x

/-- Sum of `g` over a list. -/
def sumList {α : Type} (g : α → Nat) : List α → Nat
  | [] => 0
  | x :: xs => g x + sumList g xs

/-- Sum of `g` over all elements of `Fin n`. -/
def sumFin {n : Nat} (g : Fin n → Nat) : Nat := sumList g (List.finRange n)

/-! ### Abstract `k = 3` State Transition and Nested Triple-Kraft Potential `Phi3` -/

/-- Abstract `k = 3` state assigning an optional touch-cost lower bound to each wire triple. -/
abbrev FState3 (n : Nat) := Fin n → Fin n → Fin n → Option Nat

/-- Maximum on `Option Nat`, treating `none` as `-∞`. -/
def optMax : Option Nat → Option Nat → Option Nat
  | none, y => y | x, none => x | some d1, some d2 => some (max d1 d2)

/-- Increment a `some d` cost by `1`, preserving `none`. -/
def optSucc : Option Nat → Option Nat | none => none | some d => some (d + 1)

/-- Kraft weight `2 ^ d` for `some d`, and `0` for `none`. -/
def optWeight : Option Nat → Nat | none => 0 | some d => 2 ^ d

/-- Initial `k = 3` abstract state assigning `some 0` to pairwise-distinct triples and `none` elsewhere. -/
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

/-- Sequential evaluation of the abstract transition `fstep3` over a comparator network. -/
def runF3 {n : Nat} : Net n → FState3 n → FState3 n
  | [], f => f
  | c :: cs, f => runF3 cs (fstep3 c.lo c.hi f)

/-- A `k = 3` abstract state is well-formed when every non-distinct triple maps to `none`. -/
def WellFormed3 {n : Nat} (f : FState3 n) : Prop :=
  ∀ p q r : Fin n, (p = q ∨ p = r ∨ q = r) → f p q r = none

/-- Inner Kraft sum over the third coordinate `r` for fixed `(p, q)`. -/
def S2 {n : Nat} (f : FState3 n) (p q : Fin n) : Nat := sumFin (fun r => optWeight (f p q r))

/-- Middle binary-rounded Kraft sum over the second coordinate `q` for fixed `p`. -/
def S1 {n : Nat} (f : FState3 n) (p : Fin n) : Nat := sumFin (fun q => nextPow2 (S2 f p q))

/-- Outer nested binary-rounded Triple-Kraft potential `Phi3 f`. -/
def Phi3 {n : Nat} (f : FState3 n) : Nat := sumFin (fun p => nextPow2 (S1 f p))

/-- Goal predicate: all `some m` entries of `f` concentrate on a single triple `(o1, o2, o3)` with `m ≤ L`. -/
def IsGoal3 {n : Nat} (f : FState3 n) (L : Nat) : Prop :=
  ∃ o1 o2 o3 : Fin n, ∀ p q r m, f p q r = some m → p = o1 ∧ q = o2 ∧ r = o3 ∧ m ≤ L

/-! ### Wire-Permuting Probe Pruning -/

/-- Relabel both endpoints of comparator `c` by wire map `pi`. -/
def CE.permute {n : Nat} (pi : Fin n → Fin n) (c : CE n) : CE n := ⟨pi c.lo, pi c.hi⟩

/-- Single-pass, structurally recursive pruning with wire-swap tracking:
    threads the active wire permutation `(pi, piInv)` forward through `net`, deleting touched gates. -/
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

/-- Prune all comparators in `net` touched by probe `v`, returning `(prunedNet, pi, piInv)`. -/
def pruneNetPerm {n : Nat} (net : Net n) (v : Fin n → Nat) :
    Net n × (Fin n → Fin n) × (Fin n → Fin n) := pruneNetAux id id net v

/-- Input `u` agrees with probe `v` shifted by `M` on nonzero channels (`M + v w`) and is `≤ M` on zero channels. -/
def Dominates {n : Nat} (M : Nat) (v u : Fin n → Nat) : Prop :=
  ∀ w : Fin n, (v w = 0 → u w ≤ M) ∧ (v w ≠ 0 → u w = M + v w)

/-! ### Headline Theorems -/

/-- Universal Nested Triple-Kraft Potential Monotonicity: for every non-degenerate comparator `(a, b)`
    (`a ≠ b`) and every well-formed `k = 3` abstract state `f` (`WellFormed3 f`), `Phi3 f ≤ Phi3 (fstep3 a b f)`. -/
theorem phi3_fstep3_mono {n : Nat} (a b : Fin n) (hab : a ≠ b) (f : FState3 n)
    (hwf : WellFormed3 f) : Phi3 f ≤ Phi3 (fstep3 a b f) := by
  sorry

/-- Network-level `Phi3` monotonicity: for every non-degenerate network `net` (`∀ c ∈ net, c.lo ≠ c.hi`)
    and every well-formed state `f` (`WellFormed3 f`), `Phi3 f ≤ Phi3 (runF3 net f)`. -/
theorem phi3_runF3_mono {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (f : FState3 n) (hwf : WellFormed3 f) : Phi3 f ≤ Phi3 (runF3 net f) := by
  sorry

/-- Exact network realizability of `runF3`: for any non-degenerate network `net` (`∀ c ∈ net, c.lo ≠ c.hi`),
    every entry `runF3 net (initF3 n) p q r = some m` is realized by a pairwise-distinct input triple
    `(x, y, z)` landing at `probe3 p q r` with `touchedCount net (probe3 x y z) = m`. -/
theorem runF3_realizable {n : Nat} (net : Net n) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) :
    ∀ p q r m, runF3 net (initF3 n) p q r = some m →
      ∃ x y z : Fin n, x ≠ y ∧ x ≠ z ∧ y ≠ z ∧
        applyNetNat net (probe3 x y z) = probe3 p q r ∧
        touchedCount net (probe3 x y z) = m := by
  sorry

/-- Goal-state potential upper bound: if every `some m` entry of `f` lies at `(o1, o2, o3)` with `m ≤ L`,
    then `Phi3 f ≤ 2 ^ L`. -/
theorem phi3_goal_le {n : Nat} (f : FState3 n) (o1 o2 o3 : Fin n) (L : Nat)
    (honly : ∀ p q r m, f p q r = some m → p = o1 ∧ q = o2 ∧ r = o3 ∧ m ≤ L) :
    Phi3 f ≤ 2 ^ L := by
  sorry

/-- Exact `Phi3`-pruned closure soundness: any predicate `S` containing `initF3 n`, avoiding `IsGoal3 _ L`,
    and closed on well-formed states under every non-degenerate `fstep3 a b` (`a ≠ b`) modulo `2 ^ L < Phi3`
    unconditionally certifies `P3AtLeast n (L + 1)`. -/
theorem closure3_sound (n L : Nat) (S : FState3 n → Prop)
    (hinit : S (initF3 n))
    (hstep : ∀ f, WellFormed3 f → S f → ∀ a b : Fin n, a ≠ b →
      2 ^ L < Phi3 (fstep3 a b f) ∨ S (fstep3 a b f))
    (hnogoal : ∀ f, S f → ¬ IsGoal3 f L) :
    P3AtLeast n (L + 1) := by
  sorry

/-- Universal root-potential lower bound: if `2 ^ L < Phi3 (initF3 n)`, then `P3AtLeast n (L + 1)`. -/
theorem phi3_p3_bound (n L : Nat) (hgt : 2 ^ L < Phi3 (initF3 n)) :
    P3AtLeast n (L + 1) := by
  sorry

/-- Unconditional kernel-verified lower bound `P3AtLeast 3 3` (via `Phi3 (initF3 3) = 6 > 2 ^ 2`). -/
theorem p3_3_ge_3 : P3AtLeast 3 3 := by
  sorry

/-- Unconditional kernel-verified lower bound `P3AtLeast 4 5` (via `Phi3 (initF3 4) = 32 > 2 ^ 4`). -/
theorem p3_4_ge_5 : P3AtLeast 4 5 := by
  sorry

/-- Unconditional kernel-verified lower bound `P3AtLeast 11 12` (via `Phi3 (initF3 11) = 2816 > 2 ^ 11`). -/
theorem p3_11_ge_12 : P3AtLeast 11 12 := by
  sorry

/-- Exact probe-pruning length identity: for every network `net` and probe `v`,
    `(pruneNetPerm net v).1.length + touchedCount net v = net.length`. -/
theorem pruneNetPerm_length_add {n : Nat} (net : Net n) (v : Fin n → Nat) :
    (pruneNetPerm net v).1.length + touchedCount net v = net.length := by
  sorry

/-- Zero-wire invariant of `pruneNetPerm`: every comparator in `(pruneNetPerm net v).1` has both endpoints
    on `v`-zero wires, and `(pruneNetPerm net v).2.1` maps every output wire `w` with `applyNetNat net v w = 0`
    to a `v`-zero wire. -/
theorem pruneNetPerm_zero_invariant {n : Nat} (net : Net n) (v : Fin n → Nat) :
    (∀ d ∈ (pruneNetPerm net v).1, v d.lo = 0 ∧ v d.hi = 0) ∧
    (∀ w : Fin n, applyNetNat net v w = 0 → v ((pruneNetPerm net v).2.1 w) = 0) := by
  sorry

/-- Probe-pruning functional agreement: for any non-degenerate network `net` (`∀ c ∈ net, c.lo ≠ c.hi`),
    threshold `M`, probe `v`, and input `u` satisfying `Dominates M v u`, `(pruneNetPerm net v).1` agrees with
    `net` on every output wire `w` where `applyNetNat net v w = 0`, re-indexed by `(pruneNetPerm net v).2.1`. -/
theorem pruneNetPerm_agrees_on_low {n : Nat} (net : Net n)
    (_hneq : ∀ c ∈ net, c.lo ≠ c.hi) (M : Nat) (v u : Fin n → Nat)
    (hdom : Dominates M v u) :
    ∀ w : Fin n, applyNetNat net v w = 0 →
      applyNetNat (pruneNetPerm net v).1 u ((pruneNetPerm net v).2.1 w) = applyNetNat net u w := by
  sorry

end TripleKraft

end
