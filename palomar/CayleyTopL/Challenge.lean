module

/-!
# Zero-Blend Cyclic Schedules and Exact `Z_B × Z_4` Cayley Bounds for Two-Register Top-`L` Selection

Trusted statement surface for `CayleyTopL` (Anton Totomanov, *Sortforge* Paper 6,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/CayleyTopL.lean`.
-/

@[expose] public section

namespace CayleyTopL

/-! ### Bijections on `Fin L` and Two-Register Zero-Blend Boolean Model -/

/-- A bijection on `L` lanes (`Fin L`), bundled with its explicit inverse. -/
structure Bij (L : Nat) where
  toFun : Fin L → Fin L
  invFun : Fin L → Fin L
  left_inv : ∀ x, invFun (toFun x) = x
  right_inv : ∀ y, toFun (invFun y) = y

/-- Identity bijection on `Fin L`. -/
def Bij.id (L : Nat) : Bij L := ⟨fun x => x, fun x => x, fun _ => rfl, fun _ => rfl⟩

/-- Pure proof that `Bij.comp` satisfies `left_inv`. -/
theorem Bij.comp_left_inv {L : Nat} (f g : Bij L) (x : Fin L) :
    g.invFun (f.invFun (f.toFun (g.toFun x))) = x :=
  Eq.trans (congrArg g.invFun (f.left_inv (g.toFun x))) (g.left_inv x)

/-- Pure proof that `Bij.comp` satisfies `right_inv`. -/
theorem Bij.comp_right_inv {L : Nat} (f g : Bij L) (y : Fin L) :
    f.toFun (g.toFun (g.invFun (f.invFun y))) = y :=
  Eq.trans (congrArg f.toFun (g.right_inv (f.invFun y))) (f.right_inv y)

/-- Composition `f ∘ g` of bijections on `Fin L`. -/
def Bij.comp {L : Nat} (f g : Bij L) : Bij L :=
  ⟨fun x => f.toFun (g.toFun x), fun y => g.invFun (f.invFun y),
   Bij.comp_left_inv f g, Bij.comp_right_inv f g⟩

/-- Hamming weight (number of `true` lanes) of a Boolean register `r : Fin L → Bool`. -/
def weight {L : Nat} (r : Fin L → Bool) : Nat := (List.finRange L).countP r

/-- One zero-blend 2-register compare-exchange round: permute `r1` by `π`, then apply
    uniform lane-wise `(min, max)` with `r0` (no per-lane blend masks). -/
def step2Reg {L : Nat} (π : Bij L) (st : (Fin L → Bool) × (Fin L → Bool)) :
    (Fin L → Bool) × (Fin L → Bool) :=
  (fun i => st.1 i && st.2 (π.toFun i), fun i => st.1 i || st.2 (π.toFun i))

/-- Sequential evaluation of a list of lane bijections on two Boolean registers. -/
def runSchedule {L : Nat} : List (Bij L) → (Fin L → Bool) × (Fin L → Bool) →
    (Fin L → Bool) × (Fin L → Bool)
  | [], st => st
  | π :: rest, st => runSchedule rest (step2Reg π st)

/-- Boolean Top-`L` output predicate: total weight is conserved and `out1` holds `min L (weight r0 + weight r1)` ones. -/
def IsTopL {L : Nat} (r0 r1 out0 out1 : Fin L → Bool) : Prop :=
  weight out0 + weight out1 = weight r0 + weight r1 ∧
  weight out1 = min L (weight r0 + weight r1)

/-- A schedule solves 2-register Boolean Top-`L` if `IsTopL` holds for all inputs `(r0, r1)`. -/
def SolvesTopL {L : Nat} (sched : List (Bij L)) : Prop :=
  ∀ r0 r1 : Fin L → Bool, let out := runSchedule sched (r0, r1); IsTopL r0 r1 out.1 out.2

/-- Cumulative prefix compositions `acc ∘ π_1, acc ∘ π_1 ∘ π_2, ...` of a schedule. -/
def cumBijs {L : Nat} (acc : Bij L) : List (Bij L) → List (Bij L)
  | [] => []
  | π :: rest => let acc' := acc.comp π; acc' :: cumBijs acc' rest

/-- `t`-fold power of a bijection `σ : Bij L`. -/
def Bij.pow {L : Nat} (σ : Bij L) : Nat → Bij L
  | 0 => Bij.id L
  | t + 1 => σ.comp (σ.pow t)

/-- Cyclic schedule of length `L`: `[id, σ, ..., σ]` (`L - 1` copies of `σ` for `L ≥ 1`). -/
def cyclicSchedule {L : Nat} (σ : Bij L) : List (Bij L) :=
  match L with | 0 => [] | m + 1 => Bij.id (m + 1) :: List.replicate m σ

/-! ### Block Structure and `Z_B × Z_4` Cayley Schedules -/

/-- Pure bound proof for `blockOf`. -/
theorem blockOf_lt {W B : Nat} (x : Fin (W * B)) : x.val / W < B :=
  Nat.div_lt_of_lt_mul x.isLt

/-- Block index `x / W : Fin B` of lane `x : Fin (W * B)` across `B` blocks of width `W`. -/
def blockOf {W B : Nat} (_hW : 1 ≤ W) (x : Fin (W * B)) : Fin B :=
  ⟨x.val / W, blockOf_lt x⟩

/-- Boolean test whether bijection `π` maps at least one lane across distinct `W`-lane blocks. -/
def isCrossBlockBool {W B : Nat} (hW : 1 ≤ W) (π : Bij (W * B)) : Bool :=
  (List.finRange (W * B)).any (fun x => decide (blockOf hW (π.toFun x) ≠ blockOf hW x))

/-- Number of cross-block bijections in a schedule on `W * B` lanes. -/
def crossBlockCount {W B : Nat} (hW : 1 ≤ W) (sched : List (Bij (W * B))) : Nat :=
  sched.countP (isCrossBlockBool hW)

/-- Pure bound proof for `cayleyAction`. -/
theorem cayleyAction_lt (B q r : Nat) (x : Fin (4 * B)) :
    4 * ((x.val / 4 + q) % B) + (x.val % 4 + r) % 4 < 4 * B :=
  Nat.lt_of_lt_of_le
    (Nat.add_lt_add_left (Nat.mod_lt (x.val % 4 + r) (Nat.succ_pos 3)) (4 * ((x.val / 4 + q) % B)))
    ((Nat.mul_succ 4 ((x.val / 4 + q) % B)).symm ▸
      Nat.mul_le_mul_left 4 (Nat.mod_lt (x.val / 4 + q)
        (Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le x.val) x.isLt))))

/-- Action of `(q, r) ∈ Z_B × Z_4` on `Fin (4 * B)`: `(b, w) ↦ ((b + q) % B, (w + r) % 4)`. -/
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

/-- Lane bijection on `Fin (4 * B)` induced by `(q, r) ∈ Z_B × Z_4`. -/
def cayleyBij (B q r : Nat) : Bij (4 * B) where
  toFun := cayleyAction B q r
  invFun := cayleyAction B ((0 + B - q % B) % B) ((0 + 4 - r % 4) % 4)
  left_inv := cayleyBij_left_inv B q r
  right_inv := cayleyBij_right_inv B q r

/-- Intra-block 4-lane rotation `(0, 1) ∈ Z_B × Z_4`. -/
def intraRot4 (B : Nat) : Bij (4 * B) := cayleyBij B 0 1

/-- Cross-block cyclic shift `(1, 0) ∈ Z_B × Z_4`. -/
def crossRot4 (B : Nat) (_hB : 1 ≤ B) : Bij (4 * B) := cayleyBij B 1 0

/-- Tail of the `Z_B × Z_4` Hamiltonian-walk schedule: `k` blocks of `[intra, intra, intra, cross]`
    followed by `[intra, intra, intra]`. -/
def cayleyTail (B : Nat) (hB : 1 ≤ B) : Nat → List (Bij (4 * B))
  | 0 => [intraRot4 B, intraRot4 B, intraRot4 B]
  | k + 1 => intraRot4 B :: intraRot4 B :: intraRot4 B :: crossRot4 B hB :: cayleyTail B hB k

/-- Explicit `Z_B × Z_4` Cayley Top-`(4 * B)` schedule of length `4 * B` for `1 ≤ B`. -/
def cayleySchedule (B : Nat) (hB : 1 ≤ B) : List (Bij (4 * B)) :=
  Bij.id (4 * B) :: cayleyTail B hB (B - 1)

/-! ### Headline Theorems -/

/-- Complete characterization of zero-blend 2-register Boolean Top-`L` selection:
    `SolvesTopL sched` holds if and only if for every ordered lane pair `(i, j) : Fin L × Fin L`,
    some cumulative bijection `φ ∈ cumBijs (Bij.id L) sched` satisfies `φ.toFun i = j`. -/
theorem schedule_topL_iff_covering {L : Nat} (sched : List (Bij L)) :
    SolvesTopL sched ↔ ∀ i j : Fin L, ∃ φ ∈ cumBijs (Bij.id L) sched, φ.toFun i = j := by
  sorry

/-- Exact round-count lower bound: for `1 ≤ L`, any zero-blend schedule `sched : List (Bij L)`
    with `sched.length < L` cannot solve 2-register Boolean Top-`L`. -/
theorem zero_blend_rounds_lower_bound {L : Nat} (hL : 1 ≤ L) (sched : List (Bij L))
    (hshort : sched.length < L) : ¬ SolvesTopL sched := by
  sorry

/-- Universal transitive-cycle soundness: for `1 ≤ L` and any bijection `σ : Bij L` whose powers
    `σ^t` (`t < L`) act transitively on `Fin L`, `cyclicSchedule σ` solves 2-register Boolean Top-`L`. -/
theorem cyclic_schedule_topL_sound {L : Nat} (hL : 1 ≤ L) (σ : Bij L)
    (htrans : ∀ i j : Fin L, ∃ t, t < L ∧ (σ.pow t).toFun i = j) :
    SolvesTopL (cyclicSchedule σ) := by
  sorry

/-- Exact cross-block shuffle lower bound: for `1 ≤ W` and `1 ≤ B`, every zero-blend schedule
    `sched : List (Bij (W * B))` satisfying `SolvesTopL sched` uses at least `B - 1` cross-block
    bijections (`B - 1 ≤ crossBlockCount hW sched`). -/
theorem cross_block_lower_bound {W B : Nat} (hW : 1 ≤ W) (hB : 1 ≤ B)
    (sched : List (Bij (W * B))) (hsol : SolvesTopL sched) :
    B - 1 ≤ crossBlockCount hW sched := by
  sorry

/-- Soundness of the `Z_B × Z_4` Cayley schedule: for every `1 ≤ B`, `cayleySchedule B hB`
    solves 2-register Boolean Top-`(4 * B)`. -/
theorem cayley_ZBxZ4_topL_sound (B : Nat) (hB : 1 ≤ B) : SolvesTopL (cayleySchedule B hB) := by
  sorry

/-- Pure positivity witnesses for headline theorem statements. -/
theorem one_le_two : 1 ≤ 2 := Nat.succ_pos 1
theorem one_le_four : 1 ≤ 4 := Nat.succ_pos 3

/-- Exact round and cross-block count of `cayleySchedule B hB`: for every `1 ≤ B`, `cayleySchedule B hB`
    solves 2-register Boolean Top-`(4 * B)` in `4 * B` rounds with `B - 1` cross-block bijections,
    matching the lower bounds proved in `zero_blend_rounds_lower_bound` and `cross_block_lower_bound`. -/
theorem cayley_ZBxZ4_exact_optimal (B : Nat) (hB : 1 ≤ B) :
    SolvesTopL (cayleySchedule B hB) ∧
    (cayleySchedule B hB).length = 4 * B ∧
    crossBlockCount (W := 4) (B := B) one_le_four (cayleySchedule B hB) = B - 1 := by
  sorry

/-- Instantiation of `cayley_ZBxZ4_exact_optimal` at `B = 2` (`L = 8` lanes, `W = 4`):
    8 rounds and 1 cross-block bijection in the abstract 2-register Boolean bijection model. -/
theorem avx2_2x8_exact_optimal :
    SolvesTopL (cayleySchedule 2 one_le_two) ∧
    (cayleySchedule 2 one_le_two).length = 8 ∧
    crossBlockCount (W := 4) (B := 2) one_le_four (cayleySchedule 2 one_le_two) = 1 := by
  sorry

/-- Instantiation of `cayley_ZBxZ4_exact_optimal` at `B = 4` (`L = 16` lanes, `W = 4`):
    16 rounds and 3 cross-block bijections in the abstract 2-register Boolean bijection model. -/
theorem avx512_2x16_exact_optimal :
    SolvesTopL (cayleySchedule 4 one_le_four) ∧
    (cayleySchedule 4 one_le_four).length = 16 ∧
    crossBlockCount (W := 4) (B := 4) one_le_four (cayleySchedule 4 one_le_four) = 3 := by
  sorry

end CayleyTopL

end
