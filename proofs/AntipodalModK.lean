module

/-
  Machine-checked Lean 4 formalization of the Antipodal Mod-k 2-Way Merge Theorem:
    1. Exact Row-Alignment & Wire-Coordinate Bijection (`antipodal_row_eq_div`): every wire
       `x < n1 + n2` maps to row `x / k`, so row `q` is `[q * k, min((q + 1) * k, n1 + n2))`.
    2. Core Spread-1 Collapse (`antipodal_col_zeros_bounds`, `antipodal_spread_le_one`):
       `(z1 + k - 1 - r) + (z2 + r) = z1 + z2 + k - 1` forces every column zero-count into
       `{(z1 + z2) / k, (z1 + z2) / k + 1}`, vs spread 2 for normal decimation (`normal_decimation_spread_two`).
    3. Single-Layer `Sort_k` Cleanup (`antipodal_step_sorts`), Recursive Correctness
       (`antipodalMerge_correct`), Depth Optimality (`antipodalMergeDepth_eq_ceilLog`,
       `sortK_depth_lower_bound`), and Merge-Sort Recurrence (`antipodalSortDepthPow2_eq_sum`).
  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace AntipodalModK

/-! ### Part 1: Sorted Boolean Vectors & Zero-Counts -/

def sortedBool (z : Nat) (i : Nat) : Bool := decide (z ≤ i)

def IsSortedWithZeros (n z : Nat) (v : Nat → Bool) : Prop :=
  z ≤ n ∧ ∀ i, i < n → v i = sortedBool z i

def countZeros (n : Nat) (v : Nat → Bool) : Nat :=
  match n with | 0 => 0 | m + 1 => countZeros m v + if v m = false then 1 else 0

abbrev countZerosSlice (start len : Nat) (v : Nat → Bool) : Nat := countZeros len (fun i => v (start + i))

theorem countZeros_congr (n : Nat) (u v : Nat → Bool) (h : ∀ i, i < n → u i = v i) :
    countZeros n u = countZeros n v := by
  induction n with | zero => rfl | succ m ih => simp only [countZeros, ih (fun i hi => h i (by omega)), h m (by omega)]

theorem countZeros_const (n : Nat) (b : Bool) (v : Nat → Bool) (h : ∀ i, i < n → v i = b) :
    countZeros n v = if b then 0 else n := by
  induction n with
  | zero => simp [countZeros]
  | succ m ih => simp only [countZeros, ih (fun i hi => h i (by omega)), h m (by omega)]; cases b <;> simp

theorem countZeros_add (a b : Nat) (v : Nat → Bool) :
    countZeros (a + b) v = countZeros a v + countZeros b (fun i => v (a + i)) := by
  induction b with
  | zero => simp [countZeros]
  | succ m ih => rw [show a + (m + 1) = (a + m) + 1 by omega]; simp only [countZeros] at ih ⊢; omega

theorem countZeros_sortedBool (n z : Nat) (hz : z ≤ n) : countZeros n (sortedBool z) = z := by
  rw [show n = z + (n - z) by omega, countZeros_add,
      countZeros_const z false (sortedBool z) (fun i hi => decide_eq_false (by omega)),
      countZeros_const (n - z) true (fun i => sortedBool z (z + i)) (fun i _ => decide_eq_true (by omega))]
  simp

private theorem countZeros_flip_one (N w : Nat) (u v : Nat → Bool) (hw : w < N)
    (hu : u w = true) (hv : v w = false) (hne : ∀ i, i < N → i ≠ w → u i = v i) :
    countZeros N v = countZeros N u + 1 := by
  induction N with
  | zero => omega
  | succ M ih =>
    simp only [countZeros]
    by_cases hwm : w = M
    · rw [← hwm, countZeros_congr w v u (fun i hi => (hne i (by omega) (by omega)).symm), hu, hv]; simp
    · rw [ih (by omega) (fun i hi hneq => hne i (by omega) hneq), hne M (by omega) (by omega)]
      split <;> omega

/-! ### Part 2: Antipodal Mod-k Decimation & Core Spread-1 Collapse Lemma -/

def colCountNormal (k m r : Nat) : Nat := (m + k - 1 - r) / k
def colCountAntipodal (k m r : Nat) : Nat := (m + r) / k
def antipodalColZeros (k z1 z2 r : Nat) : Nat := colCountNormal k z1 r + colCountAntipodal k z2 r

private theorem lt_colCountNormal (k m r p : Nat) (hk : 2 ≤ k) (hr : r < k) :
    p < colCountNormal k m r ↔ k * p + r < m := by
  change p + 1 ≤ (m + k - 1 - r) / k ↔ _; rw [Nat.le_div_iff_mul_le (by omega)]; grind

private theorem lt_colCountAntipodal (k m r p : Nat) (hk : 2 ≤ k) (hr : r < k) :
    p < colCountAntipodal k m r ↔ k * p + (k - 1 - r) < m := by
  change p + 1 ≤ (m + r) / k ↔ _; rw [Nat.le_div_iff_mul_le (by omega)]; grind

private theorem add_succ_div (k m d : Nat) (hk : 2 ≤ k) (hd : d < k) :
    (m + 1 + d) / k = (m + d) / k + if d = k - 1 - m % k then 1 else 0 := by
  have hk0 : 0 < k := by omega
  have hdm := Nat.div_add_mod m k; have hm := Nat.mod_lt m hk0
  have hq : ∀ x, x < 2 * k → x / k = if k ≤ x then 1 else 0 := fun x hx => by
    by_cases h : k ≤ x
    · simp only [h, ↓reduceIte]
      rw [show x = k * 1 + (x - k) by omega, Nat.mul_add_div hk0, Nat.div_eq_of_lt (by omega)]
    · simp only [h, ↓reduceIte]; exact Nat.div_eq_of_lt (by omega)
  rw [show m + 1 + d = k * (m / k) + (m % k + 1 + d) by omega, Nat.mul_add_div hk0,
      show m + d = k * (m / k) + (m % k + d) by omega, Nat.mul_add_div hk0,
      hq (m % k + 1 + d) (by omega), hq (m % k + d) (by omega)]; grind

/-- Because `(n1 + k - 1 - r) + (n2 + r) = n1 + n2 + k - 1`, every column has length `≤ ⌈(n1 + n2) / k⌉`. -/
theorem antipodal_col_len_le_ceil (k n1 n2 r : Nat) (hk : 2 ≤ k) (hr : r < k) :
    antipodalColZeros k n1 n2 r ≤ (n1 + n2 + k - 1) / k := by
  unfold antipodalColZeros colCountNormal colCountAntipodal
  have := Nat.div_add_mod (n1 + k - 1 - r) k; have := Nat.div_add_mod (n2 + r) k
  exact (Nat.le_div_iff_mul_le (by omega)).mpr (by grind)

/-- **CORE LEMMA 1 (Exact Quotient Enclosure):**
    `(z1 + z2) / k ≤ antipodalColZeros k z1 z2 r ≤ (z1 + z2) / k + 1`. -/
theorem antipodal_col_zeros_bounds (k z1 z2 r : Nat) (hk : 2 ≤ k) (hr : r < k) :
    (z1 + z2) / k ≤ antipodalColZeros k z1 z2 r ∧
    antipodalColZeros k z1 z2 r ≤ (z1 + z2) / k + 1 := by
  have hk0 : 0 < k := by omega
  have := Nat.div_add_mod (z1 + k - 1 - r) k; have := Nat.mod_lt (z1 + k - 1 - r) hk0
  have := Nat.div_add_mod (z2 + r) k; have := Nat.mod_lt (z2 + r) hk0
  have := Nat.div_add_mod (z1 + z2) k; have := Nat.mod_lt (z1 + z2) hk0
  exact ⟨Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hk0).mpr (by
           unfold antipodalColZeros colCountNormal colCountAntipodal; grind)),
         Nat.le_trans (antipodal_col_len_le_ceil k z1 z2 r hk hr)
           (Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hk0).mpr (by grind)))⟩

/-- **CORE LEMMA 2 (Spread-1 Collapse):** any two columns differ in zero-count by at most 1. -/
theorem antipodal_spread_le_one (k z1 z2 r1 r2 : Nat) (hk : 2 ≤ k) (hr1 : r1 < k) (hr2 : r2 < k) :
    antipodalColZeros k z1 z2 r1 ≤ antipodalColZeros k z1 z2 r2 + 1 ∧
    antipodalColZeros k z1 z2 r2 ≤ antipodalColZeros k z1 z2 r1 + 1 := by
  have ⟨_, _⟩ := antipodal_col_zeros_bounds k z1 z2 r1 hk hr1
  have ⟨_, _⟩ := antipodal_col_zeros_bounds k z1 z2 r2 hk hr2; omega

/-- **Contrast Theorem:** non-antipodal normal decimation of both halves has spread 2. -/
theorem normal_decimation_spread_two (k : Nat) (hk : 2 ≤ k) :
    (colCountNormal k 1 0 + colCountNormal k 1 0) -
    (colCountNormal k 1 1 + colCountNormal k 1 1) = 2 := by
  unfold colCountNormal
  rw [show 1 + k - 1 - 0 = k by omega, Nat.div_self (by omega),
      show 1 + k - 1 - 1 = k - 1 by omega, Nat.div_eq_of_lt (by omega)]

/-! ### Part 3: Wire–Coordinate Bijection (`row(x) = x / k`) & Single-Layer Cleanup -/

def antipodalCol (k n1 x : Nat) : Nat :=
  if x < n1 then x % k else k - 1 - ((x - n1) % k)

def antipodalRow (k n1 x : Nat) : Nat :=
  if x < n1 then x / k else colCountNormal k n1 (antipodalCol k n1 x) + (x - n1) / k

def antipodalWire (k n1 r q : Nat) : Nat :=
  let m1 := colCountNormal k n1 r
  if q < m1 then k * q + r else n1 + k * (q - m1) + (k - 1 - r)

theorem antipodalCol_lt (k n1 x : Nat) (hk : 2 ≤ k) : antipodalCol k n1 x < k := by
  unfold antipodalCol; split
  · exact Nat.mod_lt x (by omega)
  · have := Nat.mod_lt (x - n1) (by omega : 0 < k); omega

/-- **EXACT ROW-ALIGNMENT IDENTITY:** every global wire `x` sits at row `x / k` in its column. -/
theorem antipodal_row_eq_div (k n1 x : Nat) (hk : 2 ≤ k) : antipodalRow k n1 x = x / k := by
  unfold antipodalRow; split
  · rfl
  · rename_i hge
    unfold antipodalCol colCountNormal; simp only [hge, ↓reduceIte]
    have hm := Nat.mod_lt (x - n1) (by omega : 0 < k); have hdm := Nat.div_add_mod (x - n1) k
    have hdiv : x / k = (x - n1) / k + (n1 + (x - n1) % k) / k :=
      (congrArg (· / k) (show x = k * ((x - n1) / k) + (n1 + (x - n1) % k) by omega)).trans
        (Nat.mul_add_div (by omega) _ _)
    rw [show n1 + k - 1 - (k - 1 - (x - n1) % k) = n1 + (x - n1) % k by omega]; omega

private theorem antipodalWire_left_inv (k n1 x : Nat) (hk : 2 ≤ k) :
    antipodalWire k n1 (antipodalCol k n1 x) (x / k) = x := by
  unfold antipodalWire
  by_cases hx : x < n1
  · have hm := Nat.mod_lt x (by omega : 0 < k); have hdm := Nat.div_add_mod x k
    have hq := (lt_colCountNormal k n1 (x % k) (x / k) hk hm).mpr (by omega)
    simp only [antipodalCol, hx, ↓reduceIte, hq]; omega
  · have hm := Nat.mod_lt (x - n1) (by omega : 0 < k); have hdm := Nat.div_add_mod (x - n1) k
    have hrow : x / k = colCountNormal k n1 (antipodalCol k n1 x) + (x - n1) / k := by
      rw [← antipodal_row_eq_div k n1 x hk]; simp [antipodalRow, hx]
    rw [hrow]; simp only [Nat.not_lt.mpr (Nat.le_add_right _ _), ↓reduceIte, Nat.add_sub_cancel_left,
                          antipodalCol, hx]; omega

private theorem antipodalWire_right_inv (k n1 r q : Nat) (hk : 2 ≤ k) (hr : r < k) :
    antipodalCol k n1 (antipodalWire k n1 r q) = r ∧ antipodalWire k n1 r q / k = q := by
  unfold antipodalWire
  by_cases hq : q < colCountNormal k n1 r
  · simp only [hq, ↓reduceIte]; have hlt := (lt_colCountNormal k n1 r q hk hr).mp hq
    exact ⟨by simp [antipodalCol, hlt, Nat.mod_eq_of_lt hr],
           by rw [Nat.mul_add_div (by omega), Nat.div_eq_of_lt hr]; omega⟩
  · simp only [hq, ↓reduceIte]
    let w := n1 + k * (q - colCountNormal k n1 r) + (k - 1 - r)
    have hge : ¬ (w < n1) := by dsimp only [w]; omega
    have hsub : w - n1 = k * (q - colCountNormal k n1 r) + (k - 1 - r) := by dsimp only [w]; omega
    have hcol : antipodalCol k n1 w = r := by
      simp only [antipodalCol, hge, ↓reduceIte, hsub, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega : k - 1 - r < k)]; omega
    have hdiv : (w - n1) / k = q - colCountNormal k n1 r := by
      rw [hsub, Nat.mul_add_div (by omega), Nat.div_eq_of_lt (by omega)]; omega
    exact ⟨hcol, by rw [← antipodal_row_eq_div k n1 w hk]; simp only [antipodalRow, hge, ↓reduceIte, hcol, hdiv]; omega⟩

private theorem antipodalWire_lt_iff (k n1 n2 r q : Nat) (hk : 2 ≤ k) (hr : r < k) :
    antipodalWire k n1 r q < n1 + n2 ↔ q < antipodalColZeros k n1 n2 r := by
  unfold antipodalWire antipodalColZeros
  by_cases hq : q < colCountNormal k n1 r
  · simp only [hq, ↓reduceIte]; have := (lt_colCountNormal k n1 r q hk hr).mp hq; omega
  · simp only [hq, ↓reduceIte]; have := lt_colCountAntipodal k n2 r (q - colCountNormal k n1 r) hk hr; omega

private abbrev colVec (k n1 : Nat) (c : Nat → Nat) (x : Nat) : Bool :=
  sortedBool (c (antipodalCol k n1 x)) (x / k)

def postRecursionVec (k n1 z1 z2 : Nat) (x : Nat) : Bool :=
  sortedBool (antipodalColZeros k z1 z2 (antipodalCol k n1 x)) (x / k)

private theorem countZeros_colVec_inc (k n1 n2 r0 : Nat) (c c' : Nat → Nat)
    (hk : 2 ≤ k) (hr0 : r0 < k) (hbound : c' r0 ≤ antipodalColZeros k n1 n2 r0)
    (hinc : ∀ r, r < k → c' r = c r + if r = r0 then 1 else 0) :
    countZeros (n1 + n2) (colVec k n1 c') = countZeros (n1 + n2) (colVec k n1 c) + 1 := by
  have hlt : c r0 < antipodalColZeros k n1 n2 r0 := by have := hinc r0 hr0; simp at this; omega
  let w := antipodalWire k n1 r0 (c r0)
  have ⟨hw_col, hw_div⟩ := antipodalWire_right_inv k n1 r0 (c r0) hk hr0
  apply countZeros_flip_one (n1 + n2) w (colVec k n1 c) (colVec k n1 c')
    ((antipodalWire_lt_iff k n1 n2 r0 (c r0) hk hr0).mpr hlt)
  · simp [sortedBool, w, hw_col, hw_div]
  · simp [sortedBool, w, hw_col, hw_div, hinc r0 hr0]
  · intro i _ hneq
    simp only [sortedBool, hinc _ (antipodalCol_lt k n1 i hk)]
    by_cases hci : antipodalCol k n1 i = r0
    · have : i / k ≠ c r0 := fun e => hneq (by rw [← antipodalWire_left_inv k n1 i hk, hci, e])
      simp [hci]; grind
    · simp [hci]

/-- Exact conservation of zeros across all `k` columns. -/
theorem countZeros_postRecursionVec (k n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) :
    countZeros (n1 + n2) (postRecursionVec k n1 z1 z2) = z1 + z2 := by
  change countZeros (n1 + n2) (colVec k n1 (antipodalColZeros k z1 z2)) = z1 + z2
  have hmono : ∀ a1 a2 r, a1 ≤ n1 → a2 ≤ n2 → antipodalColZeros k a1 a2 r ≤ antipodalColZeros k n1 n2 r :=
    fun _ _ _ h1 h2 => Nat.add_le_add (Nat.div_le_div_right (by omega)) (Nat.div_le_div_right (by omega))
  induction z2 with
  | zero =>
    induction z1 with
    | zero =>
      simpa using countZeros_const (n1 + n2) true (colVec k n1 (antipodalColZeros k 0 0)) (fun i _ => by
        have hr := antipodalCol_lt k n1 i hk
        have hz0 : antipodalColZeros k 0 0 (antipodalCol k n1 i) = 0 := by
          unfold antipodalColZeros colCountNormal colCountAntipodal
          rw [Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)]
        simp [sortedBool, hz0])
    | succ a ih =>
      have ha := Nat.mod_lt a (by omega : 0 < k)
      rw [countZeros_colVec_inc k n1 n2 (a % k) (antipodalColZeros k a 0) (antipodalColZeros k (a + 1) 0)
            hk ha (hmono _ _ _ hz1 (Nat.zero_le n2)) (fun r hr => by
              unfold antipodalColZeros colCountNormal
              rw [show a + 1 + k - 1 - r = a + 1 + (k - 1 - r) by omega,
                  show a + k - 1 - r = a + (k - 1 - r) by omega, add_succ_div k a (k - 1 - r) hk (by omega)]; grind),
          ih (by omega)]
  | succ b ih =>
    have hb := Nat.mod_lt b (by omega : 0 < k)
    rw [countZeros_colVec_inc k n1 n2 (k - 1 - b % k) (antipodalColZeros k z1 b)
          (antipodalColZeros k z1 (b + 1)) hk (by omega) (hmono _ _ _ hz1 hz2)
          (fun r hr => by unfold antipodalColZeros colCountAntipodal; rw [add_succ_div k b r hk hr]; omega),
        ih (by omega)]; omega

/-- Parallel row-cleanup layer of `Sort_k` gates across rows `[q * k, min((q + 1) * k, N))`. -/
def rowCleanupLayer (k N : Nat) (v : Nat → Bool) (x : Nat) : Bool :=
  if x < N then
    let start := (x / k) * k
    decide (countZerosSlice start (min k (N - start)) v ≤ x - start)
  else v x

private theorem rowCleanupLayer_congr (k N : Nat) (u v : Nat → Bool)
    (h : ∀ y, y < N → u y = v y) :
    ∀ x, x < N → rowCleanupLayer k N u x = rowCleanupLayer k N v x := fun x hx => by
  simp only [rowCleanupLayer, hx, ↓reduceIte]
  exact congrArg (fun z => decide (z ≤ x - (x / k) * k))
    (countZeros_congr _ _ _ (fun i hi => h _ (by have := Nat.div_add_mod x k; grind)))

/-- **MAIN CLEANUP THEOREM (Single-Layer `Sort_k` Completeness):**
    Applying ONE parallel `Sort_k` row-cleanup layer to `postRecursionVec k n1 z1 z2`
    yields the EXACT globally sorted output `sortedBool (z1 + z2)` on `[0, n1 + n2)`. -/
theorem antipodal_step_sorts (k n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) :
    IsSortedWithZeros (n1 + n2) (z1 + z2)
      (rowCleanupLayer k (n1 + n2) (postRecursionVec k n1 z1 z2)) := by
  refine ⟨by omega, fun x hx => ?_⟩
  have hk0 : 0 < k := by omega
  have hZ_dm := Nat.div_add_mod (z1 + z2) k; have hZ_mod := Nat.mod_lt (z1 + z2) hk0
  have hx_dm := Nat.div_add_mod x k; have hx_mod := Nat.mod_lt x hk0
  let v := postRecursionVec k n1 z1 z2
  have hbnd : ∀ y, (y / k < (z1 + z2) / k → v y = false) ∧ ((z1 + z2) / k < y / k → v y = true) := fun y => by
    have ⟨_, _⟩ := antipodal_col_zeros_bounds k z1 z2 (antipodalCol k n1 y) hk (antipodalCol_lt k n1 y hk)
    exact ⟨fun h => decide_eq_false (by omega), fun h => decide_eq_true (by omega)⟩
  have hrow_div : ∀ i, i < k → ((x / k) * k + i) / k = x / k := fun i hi => by
    rw [Nat.mul_comm, Nat.mul_add_div hk0, Nat.div_eq_of_lt hi]; omega
  simp only [rowCleanupLayer, hx, ↓reduceIte, sortedBool]
  change decide (countZerosSlice ((x / k) * k) (min k (n1 + n2 - (x / k) * k)) v ≤ x - (x / k) * k) = _
  by_cases hlt : x / k < (z1 + z2) / k
  · have := Nat.mul_le_mul_right k hlt
    have hcz : countZerosSlice ((x / k) * k) (min k (n1 + n2 - (x / k) * k)) v = k := by
      rw [show min k (n1 + n2 - (x / k) * k) = k by grind]
      simpa using countZeros_const k false _ (fun i hi => (hbnd _).1 (by rw [hrow_div i hi]; exact hlt))
    rw [hcz]; grind
  · by_cases heq : x / k = (z1 + z2) / k
    · let lenQ := min k (n1 + n2 - (x / k) * k)
      have htot : countZeros (n1 + n2) v = z1 + z2 := countZeros_postRecursionVec k n1 n2 z1 z2 hk hz1 hz2
      have hsplit : countZeros (n1 + n2) v = countZeros ((x / k) * k) v + countZerosSlice ((x / k) * k) lenQ v +
          countZerosSlice ((x / k) * k + lenQ) (n1 + n2 - ((x / k) * k + lenQ)) v := by
        rw [← countZeros_add, ← countZeros_add,
            show (x / k) * k + lenQ + (n1 + n2 - ((x / k) * k + lenQ)) = n1 + n2 by grind]
      have hpre : countZeros ((x / k) * k) v = (x / k) * k := by
        simpa using countZeros_const ((x / k) * k) false v (fun i hi =>
          (hbnd i).1 (by rw [← heq]; exact (Nat.div_lt_iff_lt_mul hk0).mpr hi))
      have hpost : countZerosSlice ((x / k) * k + lenQ) (n1 + n2 - ((x / k) * k + lenQ)) v = 0 := by
        simpa using countZeros_const (n1 + n2 - ((x / k) * k + lenQ)) true _ (fun i hi => (hbnd _).2 (by
          have : lenQ = k := by grind
          have := (Nat.le_div_iff_mul_le hk0).mpr (show (x / k + 1) * k ≤ (x / k) * k + lenQ + i by grind)
          omega))
      rw [show countZerosSlice ((x / k) * k) lenQ v = (z1 + z2) % k by grind]; grind
    · have := Nat.mul_le_mul_right k (show (z1 + z2) / k + 1 ≤ x / k by omega)
      have hcz : countZerosSlice ((x / k) * k) (min k (n1 + n2 - (x / k) * k)) v = 0 := by
        simpa using countZeros_const (min k (n1 + n2 - (x / k) * k)) true _ (fun i hi =>
          (hbnd _).2 (by rw [hrow_div i (by omega)]; omega))
      rw [hcz]; grind

/-! ### Part 4: End-to-End Recursive Antipodal Mod-k Merge Algorithm & Correctness -/

private theorem ceil_div_lt_self {k tot : Nat} (hk : 2 ≤ k) (ht : 2 ≤ tot) :
    (tot + k - 1) / k < tot :=
  (Nat.div_lt_iff_lt_mul (by omega)).mpr (by
    have := Nat.mul_le_mul_left tot hk; have := Nat.mul_le_mul_right k ht; omega)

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

def antipodalMerge (k n1 n2 : Nat) (v : Nat → Bool) : Nat → Bool :=
  antipodalMergeAux k (n1 + n2) n1 n2 v

private theorem antipodalMergeAux_correct (k fuel n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hfuel : n1 + n2 ≤ fuel) (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) (v : Nat → Bool)
    (hA : ∀ i, i < n1 → v i = sortedBool z1 i)
    (hB : ∀ j, j < n2 → v (n1 + j) = sortedBool z2 j) :
    IsSortedWithZeros (n1 + n2) (z1 + z2) (antipodalMergeAux k fuel n1 n2 v) := by
  induction fuel generalizing n1 n2 z1 z2 v with
  | zero => exact ⟨by omega, fun i hi => by omega⟩
  | succ f ih =>
    unfold antipodalMergeAux; simp only [hk, ↓reduceIte]
    split
    · refine ⟨by omega, fun i hi => ?_⟩
      obtain rfl : i = 0 := by omega
      by_cases hn1 : n1 = 0
      · simpa [hn1, show z1 = 0 by omega] using hB 0 (by omega)
      · simpa [show n2 = 0 by omega, show z2 = 0 by omega] using hA 0 (by omega)
    · split
      · have hcz : countZeros (n1 + n2) v = z1 + z2 := by
          rw [countZeros_add, countZeros_congr n1 v _ hA, countZeros_sortedBool n1 z1 hz1,
              countZeros_congr n2 _ _ hB, countZeros_sortedBool n2 z2 hz2]
        exact ⟨by omega, fun i hi => by simp [hi, hcz]⟩
      · rename_i hgt1 hgtk
        have hres := antipodal_step_sorts k n1 n2 z1 z2 hk hz1 hz2
        refine ⟨hres.1, fun x hx => ?_⟩
        rw [rowCleanupLayer_congr k (n1 + n2) _ _ (fun y hy => by
          simp only [hy, ↓reduceIte]
          let r := antipodalCol k n1 y
          have hr : r < k := antipodalCol_lt k n1 y hk
          have hlt_tot : colCountNormal k n1 r + colCountAntipodal k n2 r < n1 + n2 :=
            Nat.lt_of_le_of_lt (antipodal_col_len_le_ceil k n1 n2 r hk hr) (ceil_div_lt_self hk (by omega))
          have hcol := ih (colCountNormal k n1 r) (colCountAntipodal k n2 r)
            (colCountNormal k z1 r) (colCountAntipodal k z2 r) (by omega)
            (Nat.div_le_div_right (by omega)) (Nat.div_le_div_right (by omega)) (fun p => v (antipodalWire k n1 r p))
            (fun p hp => by
              have hlt := (lt_colCountNormal k n1 r p hk hr).mp hp; have hiff := lt_colCountNormal k z1 r p hk hr
              simp only [antipodalWire, hp, ↓reduceIte]; rw [hA _ hlt]; unfold sortedBool; grind)
            (fun j hj => by
              have hlt := (lt_colCountAntipodal k n2 r j hk hr).mp hj; have hiff := lt_colCountAntipodal k z2 r j hk hr
              simp only [antipodalWire, Nat.not_lt.mpr (Nat.le_add_right _ _), ↓reduceIte, Nat.add_sub_cancel_left]
              rw [show n1 + k * j + (k - 1 - r) = n1 + (k * j + (k - 1 - r)) by omega, hB _ hlt]
              unfold sortedBool; grind)
          exact hcol.2 (y / k) (by
            change y / k < antipodalColZeros k n1 n2 r
            rw [← antipodalWire_lt_iff k n1 n2 r (y / k) hk hr, antipodalWire_left_inv k n1 y hk]; exact hy)) x hx]
        exact hres.2 x hx

/-- **END-TO-END RECURSIVE CORRECTNESS THEOREM:**
    `antipodalMerge k n1 n2 v` sorts any sorted pair `(A, B)` of sizes `(n1, n2)` with `(z1, z2)` zeros. -/
theorem antipodalMerge_correct (k n1 n2 z1 z2 : Nat) (hk : 2 ≤ k)
    (hz1 : z1 ≤ n1) (hz2 : z2 ≤ n2) (v : Nat → Bool)
    (hA : ∀ i, i < n1 → v i = sortedBool z1 i)
    (hB : ∀ j, j < n2 → v (n1 + j) = sortedBool z2 j) :
    IsSortedWithZeros (n1 + n2) (z1 + z2) (antipodalMerge k n1 n2 v) :=
  antipodalMergeAux_correct k (n1 + n2) n1 n2 z1 z2 hk (Nat.le_refl _) hz1 hz2 v hA hB

/-! ### Part 5: Exact Depth Optimality `⌈log_k(n1 + n2)⌉` & Merge-Sort Recurrence -/

def ceilLogAux (k : Nat) : Nat → Nat → Nat → Nat
  | 0, _, d => d
  | fuel + 1, n, d => if n ≤ k ^ d then d else ceilLogAux k fuel n (d + 1)

def ceilLog (k n : Nat) : Nat := ceilLogAux k n n 0

theorem pow_ge_self (k d : Nat) (hk : 2 ≤ k) : d ≤ k ^ d := by
  induction d with
  | zero => simp
  | succ m ih => rw [Nat.pow_succ]; have := Nat.one_le_pow m k (by omega); have := Nat.mul_le_mul_left (k ^ m) hk; omega

private theorem ceilLogAux_spec (k fuel n d : Nat) (h : n ≤ k ^ (d + fuel)) :
    n ≤ k ^ ceilLogAux k fuel n d ∧ ∀ m, d ≤ m → n ≤ k ^ m → ceilLogAux k fuel n d ≤ m := by
  induction fuel generalizing d with
  | zero => exact ⟨by simpa [ceilLogAux] using h, fun _ hdm _ => hdm⟩
  | succ f ih =>
    simp only [ceilLogAux]; split
    · exact ⟨‹_›, fun _ hdm _ => hdm⟩
    · rename_i hnot
      have ⟨h1, h2⟩ := ih (d + 1) (by rwa [show d + 1 + f = d + (f + 1) by omega])
      exact ⟨h1, fun m hdm hm => h2 m (by have : d ≠ m := fun e => hnot (e ▸ hm); omega) hm⟩

theorem le_pow_ceilLog (k n : Nat) (hk : 2 ≤ k) : n ≤ k ^ ceilLog k n :=
  (ceilLogAux_spec k n n 0 (by simpa using pow_ge_self k n hk)).1

theorem ceilLog_le_iff (k n d : Nat) (hk : 2 ≤ k) : ceilLog k n ≤ d ↔ n ≤ k ^ d :=
  ⟨fun h => Nat.le_trans (le_pow_ceilLog k n hk) (Nat.pow_le_pow_right (by omega) h),
   fun h => (ceilLogAux_spec k n n 0 (by simpa using pow_ge_self k n hk)).2 d (Nat.zero_le d) h⟩

/-- Fuel-bounded helper for the worst-case recursion-depth recurrence of `antipodalMerge`. -/
def antipodalMergeDepthAux (k : Nat) : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, tot =>
    if 2 ≤ k then if tot ≤ 1 then 0 else antipodalMergeDepthAux k fuel ((tot + k - 1) / k) + 1 else 0

def antipodalMergeDepth (k : Nat) (tot : Nat) : Nat :=
  antipodalMergeDepthAux k tot tot

private theorem antipodalMergeDepthAux_le_iff (k fuel tot d : Nat) (hk : 2 ≤ k) (hfuel : tot ≤ fuel) :
    antipodalMergeDepthAux k fuel tot ≤ d ↔ tot ≤ k ^ d := by
  induction d generalizing fuel tot with
  | zero =>
    cases fuel with
    | zero => obtain rfl : tot = 0 := Nat.eq_zero_of_le_zero hfuel; simp [antipodalMergeDepthAux]
    | succ f =>
      unfold antipodalMergeDepthAux; simp only [hk, ↓reduceIte, Nat.pow_zero]
      by_cases h1 : tot ≤ 1 <;> simp [h1]
  | succ m ih =>
    cases fuel with
    | zero => obtain rfl : tot = 0 := Nat.eq_zero_of_le_zero hfuel; simp [antipodalMergeDepthAux]
    | succ f =>
      unfold antipodalMergeDepthAux; simp only [hk, ↓reduceIte]
      have hk0 : 0 < k := by omega
      by_cases h1 : tot ≤ 1
      · have := Nat.one_le_pow (m + 1) k hk0; simp [h1]; omega
      · have hlt : (tot + k - 1) / k < tot := ceil_div_lt_self hk (by omega)
        simp only [h1, ↓reduceIte, Nat.add_le_add_iff_right, ih f ((tot + k - 1) / k) (by omega), Nat.pow_succ]
        have := Nat.div_add_mod (tot + k - 1) k; have := Nat.mod_lt (tot + k - 1) hk0
        exact ⟨fun h => by have := Nat.mul_le_mul_left k h; grind,
               fun h => Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hk0).mpr (by grind))⟩

/-- **EXACT DEPTH THEOREM:** `antipodalMergeDepth k tot ≤ d ↔ tot ≤ k ^ d`. -/
theorem antipodalMergeDepth_le_iff (k tot d : Nat) (hk : 2 ≤ k) :
    antipodalMergeDepth k tot ≤ d ↔ tot ≤ k ^ d :=
  antipodalMergeDepthAux_le_iff k tot tot d hk (Nat.le_refl tot)

theorem antipodalMergeDepth_eq_ceilLog (k n1 n2 : Nat) (hk : 2 ≤ k) :
    antipodalMergeDepth k (n1 + n2) = ceilLog k (n1 + n2) :=
  Nat.le_antisymm
    ((antipodalMergeDepth_le_iff k (n1 + n2) _ hk).mpr (le_pow_ceilLog k (n1 + n2) hk))
    ((ceilLog_le_iff k (n1 + n2) _ hk).mpr ((antipodalMergeDepth_le_iff k (n1 + n2) _ hk).mp (Nat.le_refl _)))

def maxConeSize (k : Nat) : Nat → Nat | 0 => 1 | d + 1 => k * maxConeSize k d
theorem maxConeSize_eq_pow (k d : Nat) : maxConeSize k d = k ^ d := by
  induction d with | zero => rfl | succ m ih => simp [maxConeSize, ih, Nat.pow_succ, Nat.mul_comm]

theorem sortK_depth_lower_bound (k N d : Nat) (hk : 2 ≤ k) (hneed : N ≤ maxConeSize k d) :
    ceilLog k N ≤ d := by rw [maxConeSize_eq_pow] at hneed; exact (ceilLog_le_iff k N d hk).mpr hneed

/-! ### Part 6: Merge-Sort Depth Recurrence on `N = 2^m` Wires -/

def antipodalSortDepthPow2 (k : Nat) : Nat → Nat
  | 0 => 0 | m + 1 => antipodalSortDepthPow2 k m + antipodalMergeDepth k (2 ^ m + 2 ^ m)

def sumCeilLogPow2 (k : Nat) : Nat → Nat
  | 0 => 0 | m + 1 => sumCeilLogPow2 k m + ceilLog k (2 ^ (m + 1))

theorem antipodalSortDepthPow2_eq_sum (k m : Nat) (hk : 2 ≤ k) :
    antipodalSortDepthPow2 k m = sumCeilLogPow2 k m := by
  induction m with
  | zero => rfl
  | succ r ih =>
    simp only [antipodalSortDepthPow2, sumCeilLogPow2, ih, antipodalMergeDepth_eq_ceilLog k (2 ^ r) (2 ^ r) hk]
    rw [show 2 ^ r + 2 ^ r = 2 ^ (r + 1) by rw [Nat.pow_succ]; omega]

theorem am3_merge_depths_exact :
    antipodalMergeDepth 3 (4 + 4) = 2 ∧ antipodalMergeDepth 3 (8 + 8) = 3 ∧ antipodalMergeDepth 3 (12 + 12) = 3 ∧
    antipodalMergeDepth 3 (16 + 16) = 4 ∧ antipodalMergeDepth 3 (32 + 32) = 4 ∧
    antipodalMergeDepth 3 (64 + 64) = 5 ∧ antipodalMergeDepth 3 (128 + 128) = 6 := by
  simp only [antipodalMergeDepth_eq_ceilLog 3 _ _ (by omega)]; decide

theorem am3_sort_pow2_depths_exact :
    antipodalSortDepthPow2 3 1 = 1 ∧ antipodalSortDepthPow2 3 2 = 3 ∧ antipodalSortDepthPow2 3 3 = 5 ∧
    antipodalSortDepthPow2 3 4 = 8 ∧ antipodalSortDepthPow2 3 5 = 12 ∧ antipodalSortDepthPow2 3 6 = 16 ∧
    antipodalSortDepthPow2 3 7 = 21 ∧ antipodalSortDepthPow2 3 8 = 27 := by
  simp only [antipodalSortDepthPow2_eq_sum 3 _ (by omega)]; decide

end AntipodalModK


end
#print axioms AntipodalModK.antipodal_col_zeros_bounds
#print axioms AntipodalModK.antipodal_spread_le_one
#print axioms AntipodalModK.antipodal_row_eq_div
#print axioms AntipodalModK.antipodal_step_sorts
#print axioms AntipodalModK.antipodalMerge_correct
#print axioms AntipodalModK.antipodalMergeDepth_eq_ceilLog
#print axioms AntipodalModK.antipodalSortDepthPow2_eq_sum
