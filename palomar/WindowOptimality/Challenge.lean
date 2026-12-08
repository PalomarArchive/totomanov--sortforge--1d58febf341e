module

/-!
# Wire-Conservation Laws, Joint Overlapping Median Impossibility, and Exact Read-Once Merge-Median Bounds

Trusted statement surface for `WindowOptimality` (Anton Totomanov, *Sortforge* Paper 5,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/WindowOptimality.lean`.
-/

@[expose] public section

namespace WindowOptimality

/-! ### Comparator Networks and Backward Dead-Output Pruning -/

/-- Number of indices `i : Fin n` where `p i = true`. -/
def countTrue {n : Nat} (p : Fin n → Bool) : Nat := (List.finRange n).countP p

/-- A compare-exchange gate `(lo, hi)` on `n` wires. -/
structure CE (n : Nat) where
  lo : Fin n
  hi : Fin n
  deriving DecidableEq, Repr

/-- Boolean evaluation of a single compare-exchange gate. -/
def CE.applyBool {n : Nat} (c : CE n) (v : Fin n → Bool) (w : Fin n) : Bool :=
  if w = c.lo then v c.lo && v c.hi else if w = c.hi then v c.lo || v c.hi else v w

/-- Sequential Boolean evaluation of a comparator network. -/
def applyNetBool {n : Nat} : List (CE n) → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v | c :: cs, v => applyNetBool cs (c.applyBool v)

/-- `Nat`-valued evaluation of a single compare-exchange gate. -/
def CE.applyNat {n : Nat} (c : CE n) (v : Fin n → Nat) (w : Fin n) : Nat :=
  if w = c.lo then min (v c.lo) (v c.hi) else if w = c.hi then max (v c.lo) (v c.hi) else v w

/-- Sequential `Nat`-valued evaluation of a comparator network. -/
def applyNetNat {n : Nat} : List (CE n) → (Fin n → Nat) → (Fin n → Nat)
  | [], v => v | c :: cs, v => applyNetNat cs (c.applyNat v)

/-- Classification of a comparator after backward liveness pruning: dead (0 ops),
    half-comparator `minOnly`/`maxOnly` (1 op), or full compare-exchange (2 ops). -/
inductive OpKind where | dead | minOnly | maxOnly | full deriving DecidableEq, Repr

/-- Boolean evaluation of a pruned comparator according to its `OpKind`. -/
def applyKindBool {n : Nat} (c : CE n) : OpKind → (Fin n → Bool) → (Fin n → Bool)
  | .dead, v => v
  | .minOnly, v => fun w => if w = c.lo then v c.lo && v c.hi else v w
  | .maxOnly, v => fun w => if w = c.hi then v c.lo || v c.hi else v w
  | .full, v => c.applyBool v

/-- Single backward liveness step through comparator `c` given downstream liveness `live`. -/
def backwardStep {n : Nat} (c : CE n) (live : Fin n → Bool) : OpKind × (Fin n → Bool) :=
  match live c.lo, live c.hi with
  | false, false => (.dead, live)
  | true, false => (.minOnly, fun w => if w = c.hi then true else live w)
  | false, true => (.maxOnly, fun w => if w = c.lo then true else live w)
  | true, true => (.full, live)

/-- Backward dead-output liveness analysis of a comparator network for output mask `liveOut`,
    returning the tagged network and the resulting input wire liveness mask. -/
def analyzeBackward {n : Nat} : List (CE n) → (Fin n → Bool) → List (CE n × OpKind) × (Fin n → Bool)
  | [], liveOut => ([], liveOut)
  | c :: cs, liveOut =>
    let (rest, la) := analyzeBackward cs liveOut; let (k, lb) := backwardStep c la; ((c, k) :: rest, lb)

/-- Number of `.full` comparators in a tagged network. -/
def countFull {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .full) :: r => 1 + countFull r | _ :: r => countFull r

/-- Number of half-comparators (`.minOnly` or `.maxOnly`) in a tagged network. -/
def countHalf {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .minOnly) :: r => 1 + countHalf r | (_, .maxOnly) :: r => 1 + countHalf r | _ :: r => countHalf r

/-- Number of non-dead comparators in a tagged network. -/
def countLiveCEs {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .dead) :: r => countLiveCEs r | _ :: r => 1 + countLiveCEs r

/-- Total binary `min`/`max` operation count (`2` per `.full`, `1` per half-comparator, `0` per `.dead`). -/
def totalOps {n : Nat} : List (CE n × OpKind) → Nat
  | [] => 0 | (_, .dead) :: r => totalOps r | (_, .full) :: r => 2 + totalOps r | _ :: r => 1 + totalOps r

/-- Sequential Boolean evaluation of a backward-pruned tagged comparator network. -/
def applyTaggedBool {n : Nat} : List (CE n × OpKind) → (Fin n → Bool) → (Fin n → Bool)
  | [], v => v | (c, k) :: r, v => applyTaggedBool r (applyKindBool c k v)

/-! ### Window Medians and Overlapping 3x3 Windows -/

/-- Multiplicity of value `x : Nat` in a `Nat`-valued wire array `v : Fin n → Nat`. -/
def countVal {n : Nat} (v : Fin n → Nat) (x : Nat) : Nat := countTrue fun w => decide (v w = x)

/-- `x` is a median of `v` over wire list `W`: `x` occurs in `W`, and at most `W.length / 2`
    entries of `W` are strictly less than `x` and at most `W.length / 2` are strictly greater. -/
def IsWindowMedian {n : Nat} (W : List (Fin n)) (v : Fin n → Nat) (x : Nat) : Prop :=
  (∃ w ∈ W, v w = x) ∧ W.countP (fun w => decide (v w < x)) ≤ W.length / 2 ∧
  W.countP (fun w => decide (x < v w)) ≤ W.length / 2

/-- Column-presorted precondition on 12 wires (four sorted 3-element columns). -/
def Joint2_3x3_Pre (v : Fin 12 → Nat) : Prop :=
  (v 0 ≤ v 1 ∧ v 1 ≤ v 2) ∧ (v 3 ≤ v 4 ∧ v 4 ≤ v 5) ∧
  (v 6 ≤ v 7 ∧ v 7 ≤ v 8) ∧ (v 9 ≤ v 10 ∧ v 10 ≤ v 11)

/-- First 3x3 window (columns 0, 1, 2) inside 12 wires. -/
def joint2_W0 : List (Fin 12) := [0, 1, 2, 3, 4, 5, 6, 7, 8]

/-- Overlapping second 3x3 window (columns 1, 2, 3) inside 12 wires. -/
def joint2_W1 : List (Fin 12) := [3, 4, 5, 6, 7, 8, 9, 10, 11]

/-! ### Read-Once `MergeMed(S+1, S)` and Arbitrary-Fanout Binary Boolean DAGs -/

/-- A Boolean array of length `n` is a sorted run with `z` leading `false`s (`z ≤ n`). -/
def IsSortedRun {n : Nat} (z : Nat) (v : Fin n → Bool) : Prop := z ≤ n ∧ ∀ i : Fin n, v i = decide (z ≤ i.val)

/-- Pure bound proofs used by `readOnceMed`, `readOnceMergeMedNet`, and headline theorem types. -/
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

/-- Read-once Boolean formula computing the median of a sorted `(S+1)`-run `c` and a sorted `S`-run `a`. -/
def readOnceMed (S : Nat) (c : Fin (S + 1) → Bool) (a : Fin S → Bool) : Bool :=
  c ⟨S, Nat.lt_succ_self S⟩ && (List.finRange S).all fun i => c ⟨i.val, lt_succ_of_fin i⟩ || a ⟨S - 1 - i.val, rev_idx_lt i⟩

/-- Stage 0 of `readOnceMergeMedNet S`: `S` pairwise comparators pairing wire `r` with wire `2 * S - r`. -/
def stage0PairMax (S : Nat) : List (CE (2 * S + 1)) :=
  (List.finRange S).map fun r => ⟨⟨r.val, lt_two_mul_succ r⟩, ⟨2 * S - r.val, sub_lt_two_mul_succ r⟩⟩

/-- Stage 1 of `readOnceMergeMedNet S`: `S` comparators reducing wire `S` against wires `2 * S - r`. -/
def stage1MinReduce (S : Nat) : List (CE (2 * S + 1)) :=
  (List.finRange S).map fun r => ⟨⟨S, self_lt_two_mul_succ S⟩, ⟨2 * S - r.val, sub_lt_two_mul_succ r⟩⟩

/-- Explicit `2 * S`-comparator network `readOnceMergeMedNet S` on `2 * S + 1` wires. -/
def readOnceMergeMedNet (S : Nat) : List (CE (2 * S + 1)) := stage0PairMax S ++ stage1MinReduce S

/-- A binary Boolean gate reading node indices `a, b` and applying arbitrary `op : Bool → Bool → Bool`. -/
structure BinGate where
  a : Nat
  b : Nat
  op : Bool → Bool → Bool

/-- Sequential evaluation of a binary Boolean DAG starting at node index `idx`. -/
def evalDAGAux : List BinGate → (Nat → Bool) → Nat → Nat → Bool
  | [], state, _ => state
  | g :: gs, state, idx => evalDAGAux gs (fun k => if k = idx then g.op (state g.a) (state g.b) else state k) (idx + 1)

/-- Evaluate a binary Boolean DAG on `N` Boolean inputs (nodes `0, ..., N - 1`). -/
def evalDAG {N : Nat} (gates : List BinGate) (v : Fin N → Bool) : Nat → Bool :=
  evalDAGAux gates (fun k => if h : k < N then v ⟨k, h⟩ else false) N

/-- Acyclicity/well-formedness of a binary DAG: every gate at node `idx` reads only nodes `< idx`. -/
def ValidDAG : List BinGate → Nat → Prop
  | [], _ => True | g :: gs, idx => g.a < idx ∧ g.b < idx ∧ ValidDAG gs (idx + 1)

/-! ### Headline Theorems -/

/-- Wire-Conservation Law of Half-CEs: for any non-degenerate comparator network `net`
    (`∀ c ∈ net, c.lo ≠ c.hi`) and output liveness mask `liveOut`, backward pruning satisfies
    `O_cnt ≤ N_used`, `H = N_used - O_cnt`, `L = F + H`, `ops = 2 * F + H`, and
    `ops = 2 * L - (N_used - O_cnt)`. -/
theorem wire_conservation_law {n : Nat} (net : List (CE n))
    (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (liveOut : Fin n → Bool) :
    let res := analyzeBackward net liveOut; let tagged := res.1
    let N_used := countTrue res.2; let O_cnt := countTrue liveOut
    let F := countFull tagged; let H := countHalf tagged
    let L := countLiveCEs tagged; let ops := totalOps tagged
    O_cnt ≤ N_used ∧ H = N_used - O_cnt ∧ L = F + H ∧
    ops = 2 * F + H ∧ ops = 2 * L - (N_used - O_cnt) := by
  sorry

/-- Soundness of backward dead-output pruning: for any non-degenerate comparator network `net`
    (`∀ c ∈ net, c.lo ≠ c.hi`), output mask `liveOut`, and Boolean input `v`, every live output wire
    `w` (`liveOut w = true`) evaluates identically under the pruned network and the full network. -/
theorem pruned_eval_eq_full_eval {n : Nat} (net : List (CE n)) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (liveOut : Fin n → Bool) (v : Fin n → Bool) :
    ∀ w : Fin n, liveOut w = true →
      applyTaggedBool (analyzeBackward net liveOut).1 v w = applyNetBool net v w := by
  sorry

/-- Conditional `2D_3x3` operation-count corollary of wire conservation: for any non-degenerate
    comparator network `net` and mask `liveOut` with `N_used = 9`, `countTrue liveOut = 1`,
    and `10 ≤ countLiveCEs`, the pruned network uses at least `12` binary `min`/`max` operations. -/
theorem ops_2D_3x3_of_L_ge_10 {n : Nat} (net : List (CE n))
    (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (liveOut : Fin n → Bool)
    (hN : countTrue (analyzeBackward net liveOut).2 = 9) (hO : countTrue liveOut = 1)
    (hL : 10 ≤ countLiveCEs (analyzeBackward net liveOut).1) :
    12 ≤ totalOps (analyzeBackward net liveOut).1 := by
  sorry

/-- General fan-out-1 joint overlapping median impossibility: given precondition `Pre`, odd-length
    windows `W0` (`2 * k0 + 1`) and `W1` (`2 * k1 + 1`), and a witness `vStar` satisfying `Pre`
    whose unique-multiplicity value `xStar` (`countVal vStar xStar = 1`) is simultaneously the
    median of `W0` and `W1`, no non-degenerate comparator network `net` can output both window
    medians on distinct wires `o0 ≠ o1` for all inputs satisfying `Pre`. -/
theorem joint_overlapping_median_impossible {n : Nat}
    (Pre : (Fin n → Nat) → Prop) (W0 W1 : List (Fin n)) (k0 k1 : Nat)
    (hlen0 : W0.length = 2 * k0 + 1) (hlen1 : W1.length = 2 * k1 + 1)
    (vStar : Fin n → Nat) (xStar : Nat) (hPre : Pre vStar) (hmult : countVal vStar xStar = 1)
    (hmed0 : IsWindowMedian W0 vStar xStar) (hmed1 : IsWindowMedian W1 vStar xStar)
    (net : List (CE n)) (hneq : ∀ c ∈ net, c.lo ≠ c.hi) (o0 o1 : Fin n) (hdiff : o0 ≠ o1) :
    ¬ (∀ v, Pre v →
        IsWindowMedian W0 v (applyNetNat net v o0) ∧ IsWindowMedian W1 v (applyNetNat net v o1)) := by
  sorry

/-- Concrete fan-out-1 impossibility for two overlapping column-presorted 3x3 windows on 12 wires:
    no non-degenerate comparator network `net : List (CE 12)` can output the medians of `joint2_W0`
    and `joint2_W1` on distinct wires `o0 ≠ o1` for every input satisfying `Joint2_3x3_Pre`. -/
theorem joint2_3x3_impossible (net : List (CE 12)) (hneq : ∀ c ∈ net, c.lo ≠ c.hi)
    (o0 o1 : Fin 12) (hdiff : o0 ≠ o1) :
    ¬ (∀ v, Joint2_3x3_Pre v →
        IsWindowMedian joint2_W0 v (applyNetNat net v o0) ∧
        IsWindowMedian joint2_W1 v (applyNetNat net v o1)) := by
  sorry

/-- Soundness of the read-once Boolean median formula `readOnceMed`: for `1 ≤ S` and any sorted
    Boolean runs `c` of length `S + 1` (with `zc` zeros) and `a` of length `S` (with `za` zeros),
    `readOnceMed S c a = decide (zc + za ≤ S)`. -/
theorem readOnceMed_correct (S zc za : Nat) (_hS : 1 ≤ S)
    (c : Fin (S + 1) → Bool) (a : Fin S → Bool) (hc : IsSortedRun zc c) (ha : IsSortedRun za a) :
    readOnceMed S c a = decide (zc + za ≤ S) := by
  sorry

/-- Soundness of the explicit comparator network `readOnceMergeMedNet S`: for `1 ≤ S` and any
    Boolean input `v : Fin (2 * S + 1) → Bool` whose prefix `[0..S]` is a sorted run with `zc` zeros
    and suffix `[S+1..2S]` is a sorted run with `za` zeros, output wire `S` equals `decide (zc + za ≤ S)`. -/
theorem readOnceMergeMedNet_correct (S zc za : Nat) (hS : 1 ≤ S)
    (v : Fin (2 * S + 1) → Bool)
    (hc : IsSortedRun zc (fun i : Fin (S + 1) => v ⟨i.val, succ_fin_lt_two_mul_succ i⟩))
    (ha : IsSortedRun za (fun j : Fin S => v ⟨S + 1 + j.val, hi_fin_lt_two_mul_succ j⟩)) :
    applyNetBool (readOnceMergeMedNet S) v ⟨S, self_lt_two_mul_succ S⟩ = decide (zc + za ≤ S) := by
  sorry

/-- Exact backward-pruned cost of `readOnceMergeMedNet S` for output wire `S`: for every `S : Nat`,
    backward pruning yields `0` full comparators, `2 * S` half-comparators, `2 * S` live comparators,
    and `totalOps = 2 * S` binary `min`/`max` operations. -/
theorem readOnceMergeMedNet_pruned_exact (S : Nat) :
    let liveOut : Fin (2 * S + 1) → Bool := fun w => decide (w.val = S)
    let res := analyzeBackward (readOnceMergeMedNet S) liveOut
    countFull res.1 = 0 ∧ countHalf res.1 = 2 * S ∧
    countLiveCEs res.1 = 2 * S ∧ totalOps res.1 = 2 * S := by
  sorry

/-- Universal arbitrary-fanout binary Boolean DAG lower bound: if `gates` is a valid binary Boolean
    DAG on `N` inputs (`ValidDAG gates N`), `root < N + gates.length`, and every input coordinate
    `i : Fin N` is semantically essential for `evalDAG gates · root`, then `N ≤ gates.length + 1`. -/
theorem binary_dag_lower_bound {N : Nat} (gates : List BinGate) (hval : ValidDAG gates N)
    (root : Nat) (hroot : root < N + gates.length)
    (hess : ∀ i : Fin N, ∃ u v : Fin N → Bool,
      (∀ j : Fin N, j ≠ i → u j = v j) ∧ evalDAG gates u root ≠ evalDAG gates v root) :
    N ≤ gates.length + 1 := by
  sorry

/-- Exact `2 * S` gate-count lower bound for `MergeMed(S+1, S)` over arbitrary-fanout binary Boolean
    DAGs: for `1 ≤ S`, any valid binary DAG `gates` on `2 * S + 1` inputs with `root < (2 * S + 1) + gates.length`
    computing `decide (zc + za ≤ S)` on all pairs of sorted runs `(S + 1, S)` has `2 * S ≤ gates.length`,
    matching `readOnceMergeMedNet_pruned_exact`. -/
theorem mergeMed_dag_lower_bound (S : Nat) (_hS : 1 ≤ S)
    (gates : List BinGate) (hval : ValidDAG gates (2 * S + 1))
    (root : Nat) (hroot : root < (2 * S + 1) + gates.length)
    (hcorrect : ∀ (zc za : Nat) (v : Fin (2 * S + 1) → Bool),
      IsSortedRun zc (fun i : Fin (S + 1) => v ⟨i.val, succ_fin_lt_two_mul_succ i⟩) →
      IsSortedRun za (fun j : Fin S => v ⟨S + 1 + j.val, hi_fin_lt_two_mul_succ j⟩) →
      evalDAG gates v root = decide (zc + za ≤ S)) :
    2 * S ≤ gates.length := by
  sorry

end WindowOptimality

end
