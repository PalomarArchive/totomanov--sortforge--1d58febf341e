module

/-!
# Antipodal Mod-k 2-Way Merging: Spread-1 Collapse, Recursive Correctness, and Depth Recurrences

Trusted statement surface for `AntipodalModK` (Anton Totomanov, *Sortforge* Paper 4,
Zenodo DOI `10.5281/zenodo.24969641`). All definitions and headline theorems below are
pure core Lean 4 with zero external dependencies and match `proofs/AntipodalModK.lean`.
-/

@[expose] public section

namespace AntipodalModK

/-! ### Sorted Boolean Vectors and Zero-Counts -/

/-- Sorted Boolean vector with `z` leading `false` entries (`i < z`) and `true` for `z ≤ i`. -/
def sortedBool (z : Nat) (i : Nat) : Bool := decide (z ≤ i)

/-- Prefix `[0, n)` of `v` is sorted with `z ≤ n` and exactly `z` leading `false` entries. -/
def IsSortedWithZeros (n z : Nat) (v : Nat → Bool) : Prop :=
  z ≤ n ∧ ∀ i, i < n → v i = sortedBool z i

/-- Number of `false` entries in `v 0, ..., v (n - 1)`. -/
def countZeros (n : Nat) (v : Nat → Bool) : Nat :=
  match n with | 0 => 0 | m + 1 => countZeros m v + if v m = false then 1 else 0

/-- Number of `false` entries in the contiguous slice `[start, start + len)` of `v`. -/
abbrev countZerosSlice (start len : Nat) (v : Nat → Bool) : Nat := countZeros len (fun i => v (start + i))

/-! ### Antipodal Mod-k Decimation, Wire–Coordinate Bijection, and Row Cleanup -/

/-- Number of indices `i < m` with `i % k = r` (normal mod-`k` decimation). -/
def colCountNormal (k m r : Nat) : Nat := (m + k - 1 - r) / k

/-- Number of indices `j < m` with `k - 1 - (j % k) = r` (antipodal mod-`k` decimation). -/
def colCountAntipodal (k m r : Nat) : Nat := (m + r) / k

/-- Combined column-`r` count from normal decimation of `z1` and antipodal decimation of `z2`. -/
def antipodalColZeros (k z1 z2 r : Nat) : Nat := colCountNormal k z1 r + colCountAntipodal k z2 r

/-- Column residue `r < k` of global wire `x` under normal decimation on `[0, n1)` and
    antipodal decimation on `[n1, ∞)`. -/
def antipodalCol (k n1 x : Nat) : Nat :=
  if x < n1 then x % k else k - 1 - ((x - n1) % k)

/-- Row index of global wire `x` within its antipodal column. -/
def antipodalRow (k n1 x : Nat) : Nat :=
  if x < n1 then x / k else colCountNormal k n1 (antipodalCol k n1 x) + (x - n1) / k

/-- Global wire index corresponding to column `r` and row `q`. -/
def antipodalWire (k n1 r q : Nat) : Nat :=
  let m1 := colCountNormal k n1 r
  if q < m1 then k * q + r else n1 + k * (q - m1) + (k - 1 - r)

/-- Post-recursion Boolean wire array when each antipodal column `r` is sorted with
    `antipodalColZeros k z1 z2 r` leading `false` bits. -/
def postRecursionVec (k n1 z1 z2 : Nat) (x : Nat) : Bool :=
  sortedBool (antipodalColZeros k z1 z2 (antipodalCol k n1 x)) (x / k)

/-- Parallel row-cleanup layer sorting each contiguous row `[q * k, min((q + 1) * k, N))`. -/
def rowCleanupLayer (k N : Nat) (v : Nat → Bool) (x : Nat) : Bool :=
  if x < N then
    let start := (x / k) * k
    decide (countZerosSlice start (min k (N - start)) v ≤ x - start)
  else v x

/-! ### Recursive Antipodal Mod-k Merge and Depth Recurrences -/

/-- Fuel-bounded recursive antipodal mod-`k` 2-way merge helper. -/
def antipodalMergeAux (k : Nat) : Nat → Nat → Nat → (Nat → Bool) → Nat → Bool
  | 0, _, _, v => v
  | fuel + 1, n1, n2, v =>
    if 2 ≤ k then
      if n1 + n2 ≤ 1 then v
      else if n1 + n2 ≤ k then
        let z := countZeros (n1 + n2) v
        fun x => if x < n1 + n2 then sortedBool z x else v x
      else
        rowCleanupLayer k (n1 + n2) fun x =>
          if x < n1 + n2 then
            let r := antipodalCol k n1 x
            antipodalMergeAux k fuel (colCountNormal k n1 r) (colCountAntipodal k n2 r)
              (fun p => v (antipodalWire k n1 r p)) (x / k)
          else v x
    else v

/-- Recursive antipodal mod-`k` 2-way merge transformation on `[0, n1 + n2)`. -/
def antipodalMerge (k n1 n2 : Nat) (v : Nat → Bool) : Nat → Bool :=
  antipodalMergeAux k (n1 + n2) n1 n2 v

/-- Fuel-bounded helper computing `⌈log_k n⌉` as the least `d` with `n ≤ k ^ d`. -/
def ceilLogAux (k : Nat) : Nat → Nat → Nat → Nat
  | 0, _, d => d
  | fuel + 1, n, d => if n ≤ k ^ d then d else ceilLogAux k fuel n (d + 1)

/-- Ceiling base-`k` logarithm `ceilLog k n`. -/
def ceilLog (k n : Nat) : Nat := ceilLogAux k n n 0

/-- Fuel-bounded helper for the worst-case recursion-depth recurrence of `antipodalMerge`. -/
def antipodalMergeDepthAux (k : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, tot =>
    if 2 ≤ k then if tot ≤ 1 then 0 else antipodalMergeDepthAux k fuel ((tot + k - 1) / k) + 1 else 0

/-- Worst-case recursion-depth recurrence for `antipodalMerge` on `tot` wires:
    `0` for `tot ≤ 1` (or `k < 2`), otherwise `antipodalMergeDepth k ((tot + k - 1) / k) + 1`. -/
def antipodalMergeDepth (k : Nat) (tot : Nat) : Nat :=
  antipodalMergeDepthAux k tot tot

/-- Merge-sort depth recurrence on `2 ^ m` wires using `antipodalMergeDepth k` at each doubling stage. -/
def antipodalSortDepthPow2 (k : Nat) : Nat → Nat
  | 0 => 0 | m + 1 => antipodalSortDepthPow2 k m + antipodalMergeDepth k (2 ^ m + 2 ^ m)

/-- Closed-form sum `∑_{j=1}^{m} ceilLog k (2 ^ j)`. -/
def sumCeilLogPow2 (k : Nat) : Nat → Nat
  | 0 => 0 | m + 1 => sumCeilLogPow2 k m + ceilLog k (2 ^ (m + 1))

/-! ### Headline Theorems -/

/-- Exact quotient enclosure: for `2 ≤ k` and `r < k`,
    `(z1 + z2) / k ≤ antipodalColZeros k z1 z2 r ≤ (z1 + z2) / k + 1`. -/
theorem antipodal_col_zeros_bounds (k z1 z2 r : Nat) (hk : 2 ≤ k) (hr : r < k) :
    (z1 + z2) / k ≤ antipodalColZeros k z1 z2 r ∧
    antipodalColZeros k z1 z2 r ≤ (z1 + z2) / k + 1 := by
  sorry

/-- Spread-1 collapse: for `2 ≤ k` and any two column residues `r1 < k`, `r2 < k`,
    `antipodalColZeros k z1 z2 r1` and `antipodalColZeros k z1 z2 r2` differ by at most `1`. -/
theorem antipodal_spread_le_one (k z1 z2 r1 r2 : Nat) (hk : 2 ≤ k) (hr1 : r1 < k) (hr2 : r2 < k) :
    antipodalColZeros k z1 z2 r1 ≤ antipodalColZeros k z1 z2 r2 + 1 ∧
    antipodalColZeros k z1 z2 r2 ≤ antipodalColZeros k z1 z2 r1 + 1 := by
  sorry

/-- Contrast theorem: for every `2 ≤ k`, non-antipodal normal decimation of two 1-zero halves
    produces a column-zero spread of `2` between columns `0` and `1`. -/
theorem normal_decimation_spread_two (k : Nat) (hk : 2 ≤ k) :
    (colCountNormal k 1 0 + colCountNormal k 1 0) -
    (colCountNormal k 1 1 + colCountNormal k 1 1) = 2 := by
  sorry

/-- Exact row-alignment identity: for `2 ≤ k` and any `n1, x : Nat`, `antipodalRow k n1 x = x / k`. -/
theorem antipodal_row_eq_div (k n1 x : Nat) (hk : 2 ≤ k) : antipodalRow k n1 x = x / k := by
  sorry

/-- Zero conservation: for `2 ≤ k`, `z1 ≤ n1`, and `z2 ≤ n2`,
    `countZeros (n1 + n2) (postRecursionVec k n1 z1 z2) = z1 + z2`. -/
theorem countZeros_postRecursionVec (k n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) :
    countZeros (n1 + n2) (postRecursionVec k n1 z1 z2) = z1 + z2 := by
  sorry

/-- Single-layer row-cleanup completeness: for `2 ≤ k`, `z1 ≤ n1`, and `z2 ≤ n2`,
    applying one `rowCleanupLayer k (n1 + n2)` to `postRecursionVec k n1 z1 z2` yields
    `IsSortedWithZeros (n1 + n2) (z1 + z2)`. -/
theorem antipodal_step_sorts (k n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) :
    IsSortedWithZeros (n1 + n2) (z1 + z2)
      (rowCleanupLayer k (n1 + n2) (postRecursionVec k n1 z1 z2)) := by
  sorry

/-- End-to-end recursive merge correctness: for `2 ≤ k`, `z1 ≤ n1`, `z2 ≤ n2`, and any array `v`
    whose slices `[0, n1)` and `[n1, n1 + n2)` agree with `sortedBool z1` and `sortedBool z2`
    respectively, `antipodalMerge k n1 n2 v` satisfies `IsSortedWithZeros (n1 + n2) (z1 + z2)`. -/
theorem antipodalMerge_correct (k n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) (v : Nat → Bool)
    (hA : ∀ i, i < n1 → v i = sortedBool z1 i)
    (hB : ∀ j, j < n2 → v (n1 + j) = sortedBool z2 j) :
    IsSortedWithZeros (n1 + n2) (z1 + z2) (antipodalMerge k n1 n2 v) := by
  sorry

/-- Galois characterization of `ceilLog`: for `2 ≤ k`, `ceilLog k n ≤ d ↔ n ≤ k ^ d`. -/
theorem ceilLog_le_iff (k n d : Nat) (hk : 2 ≤ k) : ceilLog k n ≤ d ↔ n ≤ k ^ d := by
  sorry

/-- Exact threshold characterization of the merge-depth recurrence: for `2 ≤ k`,
    `antipodalMergeDepth k tot ≤ d ↔ tot ≤ k ^ d`. -/
theorem antipodalMergeDepth_le_iff (k tot d : Nat) (hk : 2 ≤ k) :
    antipodalMergeDepth k tot ≤ d ↔ tot ≤ k ^ d := by
  sorry

/-- Exact closed form for the antipodal merge recursion depth: for `2 ≤ k`,
    `antipodalMergeDepth k (n1 + n2) = ceilLog k (n1 + n2)`. -/
theorem antipodalMergeDepth_eq_ceilLog (k n1 n2 : Nat) (hk : 2 ≤ k) :
    antipodalMergeDepth k (n1 + n2) = ceilLog k (n1 + n2) := by
  sorry

/-- Exact power-of-two merge-sort depth recurrence: for `2 ≤ k` and every `m : Nat`,
    `antipodalSortDepthPow2 k m = sumCeilLogPow2 k m`. -/
theorem antipodalSortDepthPow2_eq_sum (k m : Nat) (hk : 2 ≤ k) :
    antipodalSortDepthPow2 k m = sumCeilLogPow2 k m := by
  sorry

end AntipodalModK

end
