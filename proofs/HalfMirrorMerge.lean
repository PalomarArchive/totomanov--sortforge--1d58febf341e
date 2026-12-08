module

/-
  Machine-checked Lean 4 formalization of the Half-Mirror Pure-XOR Multi-Way Top-K Merge Theorem:
    1. Bitwise XOR Identities (`xor_pow2_sub_one`, `xor_pow2_lo`, `xor_pow2_hi`): exact arithmetic
       for intra-block `i ^^^ 2^j` and half-mirror `i ^^^ (2^s - 1)` pairings.
    2. Cyclic-Interval Bitonic Abstraction & Half-Mirror Lemma (`halfMirror_block_topK_bitonic`):
       representing bitonic 0-1 blocks uniformly as `decide ((i + s) % len < w)` unifies both
       polarities (`0*1*0*` and `1*0*1*`); one half-mirror layer yields exact Top-K weight and
       a cyclic interval.
    3. Bitonic Cleanup (`bitonicCleanup_sorts`): `xorLayer H` pairs antipodal points on the circle
       of length `2*H`, mapping `(s, w)` to `(s, w - H)` and `(s, min w H)`; hence `[2^(b-1), ..., 1]`
       sorts any `2^b` bitonic block while preserving its exact weight.
    4. Multi-Way Top-K Schedules (`halfMirrorUnordered_correct`, `halfMirrorUnordered_length`,
       `halfMirrorSorted_correct`, `halfMirrorSorted_length`, `stream_schedules_exact`).
  Zero external dependencies (pure core Lean 4), zero `sorry`.
-/

@[expose] public section

namespace HalfMirrorMerge

/-! ### Part 1: Bitwise XOR Arithmetic Lemmas -/

private theorem testBit_sub_of_lt_pow2 (s r k : Nat) (hr : r < 2 ^ s) :
    (2 ^ s - 1 - r).testBit k = if k < s then !(r.testBit k) else false := by
  induction s generalizing r k with
  | zero => simp [show r = 0 by omega]
  | succ s ih =>
    have := Nat.one_le_pow s 2 (by omega)
    have hrew : 2 ^ (s + 1) - 1 - r = 2 * (2 ^ s - 1 - r / 2) + (1 - r % 2) := by rw [Nat.pow_succ]; omega
    cases k with
    | zero =>
      rw [hrew, Nat.testBit_zero, Nat.mul_add_mod, Nat.testBit_zero]
      rcases (show r % 2 = 0 ∨ r % 2 = 1 by omega) with h | h <;> simp [h]
    | succ k =>
      rw [Nat.testBit_succ, hrew, Nat.mul_add_div (by omega),
          Nat.div_eq_of_lt (by omega : 1 - r % 2 < 2), Nat.add_zero,
          ih (r / 2) k (by rw [Nat.pow_succ] at hr; omega)]
      simp [Nat.testBit_succ]

/-- **Bitwise Identity 1 (Half-Mirror Pairing):**
    `(q * 2^s + r) ^^^ (2^s - 1) = q * 2^s + (2^s - 1 - r)` for `r < 2^s`. -/
theorem xor_pow2_sub_one (q r s : Nat) (hr : r < 2 ^ s) :
    (q * 2 ^ s + r) ^^^ (2 ^ s - 1) = q * 2 ^ s + (2 ^ s - 1 - r) := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor, Nat.mul_comm q (2 ^ s), Nat.testBit_two_pow_mul_add q hr,
      Nat.testBit_two_pow_sub_one, Nat.testBit_two_pow_mul_add q (by omega : 2 ^ s - 1 - r < 2 ^ s),
      testBit_sub_of_lt_pow2 s r k hr]
  grind

/-- **Bitwise Identity 2 (Power-of-2 Pairing — Low Half).** -/
theorem xor_pow2_lo (q r j : Nat) (hr : r < 2 ^ j) :
    (q * 2 ^ (j + 1) + r) ^^^ (2 ^ j) = q * 2 ^ (j + 1) + 2 ^ j + r := by
  rw [show q * 2 ^ (j + 1) + r = 2 ^ j * (2 * q) + r by rw [Nat.pow_succ]; grind,
      show q * 2 ^ (j + 1) + 2 ^ j + r = 2 ^ j * (2 * q + 1) + r by rw [Nat.pow_succ]; grind]
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_xor, Nat.testBit_two_pow_mul_add (2 * q) hr,
      Nat.testBit_two_pow_mul_add (2 * q + 1) hr, Nat.testBit_two_pow]
  by_cases h : k < j
  · simp [h, show j ≠ k by omega]
  · obtain rfl | hgt : j = k ∨ j < k := by omega
    · simp [Nat.testBit_zero]
    · simp only [h, show j ≠ k by omega, ↓reduceIte, decide_false, Bool.xor_false]
      rw [show k - j = (k - j - 1) + 1 by omega, Nat.testBit_succ, Nat.testBit_succ]; congr 1; omega

/-- **Bitwise Identity 3 (Power-of-2 Pairing — High Half).** -/
theorem xor_pow2_hi (q r j : Nat) (hr : r < 2 ^ j) :
    (q * 2 ^ (j + 1) + 2 ^ j + r) ^^^ (2 ^ j) = q * 2 ^ (j + 1) + r := by
  rw [← xor_pow2_lo q r j hr, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-! ### Part 2: Pure-XOR Layers, Slice Weights, Sorted & Cyclic-Interval Bitonic Predicates -/

def xorLayer (mask : Nat) (v : Nat → Bool) (i : Nat) : Bool :=
  let p := i ^^^ mask
  if i < p then v i && v p else if p < i then v p || v i else v i

def applyXorNet : List Nat → (Nat → Bool) → (Nat → Bool)
  | [], v => v
  | m :: ms, v => applyXorNet ms (xorLayer m v)

theorem applyXorNet_append (n1 n2 : List Nat) (v : Nat → Bool) :
    applyXorNet (n1 ++ n2) v = applyXorNet n2 (applyXorNet n1 v) := by
  induction n1 generalizing v with | nil => rfl | cons _ _ ih => simp only [List.cons_append, applyXorNet, ih]

def weightSlice (base len : Nat) (v : Nat → Bool) : Nat :=
  match len with | 0 => 0 | n + 1 => weightSlice base n v + if v (base + n) then 1 else 0

theorem weightSlice_le (base len : Nat) (v : Nat → Bool) : weightSlice base len v ≤ len := by
  induction len with | zero => simp [weightSlice] | succ n ih => simp only [weightSlice]; cases v (base + n) <;> simp <;> omega

theorem weightSlice_add (base len1 len2 : Nat) (v : Nat → Bool) :
    weightSlice base (len1 + len2) v = weightSlice base len1 v + weightSlice (base + len1) len2 v := by
  induction len2 with
  | zero => simp [weightSlice]
  | succ n ih => rw [show len1 + (n + 1) = (len1 + n) + 1 by omega]; simp only [weightSlice, ih, show base + (len1 + n) = base + len1 + n by omega]; omega

private theorem weightSlice_const (base len : Nat) (b : Bool) (v : Nat → Bool)
    (h : ∀ i, i < len → v (base + i) = b) : weightSlice base len v = if b then len else 0 := by
  induction len with
  | zero => simp [weightSlice]
  | succ n ih => simp only [weightSlice, ih (fun i hi => h i (by omega)), h n (by omega)]; cases b <;> simp

private theorem weightSlice_prefix (base len m : Nat) (hm : m ≤ len) (v : Nat → Bool)
    (hv : ∀ i, i < len → v (base + i) = decide (i < m)) : weightSlice base len v = m := by
  rw [show len = m + (len - m) by omega, weightSlice_add,
      weightSlice_const base m true v (fun i hi => by rw [hv i (by omega)]; exact decide_eq_true hi),
      weightSlice_const (base + m) (len - m) false v (fun i hi => by
        rw [Nat.add_assoc, hv (m + i) (by omega)]; exact decide_eq_false (by omega))]
  simp

/-- Weight of any cyclic interval `decide ((i + s) % len < w)` on `[base, base + len)` is `w`. -/
theorem weightSlice_cyclic (base len s w : Nat) (hw : w ≤ len) (v : Nat → Bool)
    (hv : ∀ i, i < len → v (base + i) = decide ((i + s) % len < w)) :
    weightSlice base len v = w := by
  rcases Nat.eq_zero_or_pos len with rfl | hpos
  · simp [weightSlice]; omega
  · let s' := s % len; have hs' : s' < len := Nat.mod_lt s hpos; have hdm := Nat.div_add_mod s len
    rw [show len = (len - s') + s' by omega, weightSlice_add,
        weightSlice_prefix base (len - s') (min (len - s') (w - s')) (Nat.min_le_left _ _) v (fun i hi => by
          rw [hv i (by omega), show i + s = len * (s / len) + (i + s') by omega,
              Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega : i + s' < len)]; grind),
        weightSlice_prefix (base + (len - s')) s' (min s' w) (Nat.min_le_left _ _) v (fun j hj => by
          rw [Nat.add_assoc, hv (len - s' + j) (by omega),
              show len - s' + j + s = len * (s / len + 1) + j by rw [Nat.mul_add, Nat.mul_one]; omega,
              Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega : j < len)]; grind)]
    omega

def IsSortedSlice (base len : Nat) (v : Nat → Bool) : Prop :=
  ∃ z, z ≤ len ∧ ∀ i, i < len → v (base + i) = decide (z ≤ i)

theorem weightSlice_of_sorted (base len z : Nat) (hz : z ≤ len) (v : Nat → Bool)
    (hv : ∀ i, i < len → v (base + i) = decide (z ≤ i)) : weightSlice base len v = len - z := by
  rw [show len = z + (len - z) by omega, weightSlice_add,
      weightSlice_const base z false v (fun i hi => by rw [hv i (by omega)]; exact decide_eq_false (by omega)),
      weightSlice_const (base + z) (len - z) true v (fun i hi => by
        rw [Nat.add_assoc, hv (z + i) (by omega)]; exact decide_eq_true (by omega))]
  simp

/-- Boolean bitonic slice `[base, base + len)`: a cyclic interval of `w` `true`s. -/
def IsBitonicSlice (base len : Nat) (v : Nat → Bool) : Prop :=
  ∃ s w, w ≤ len ∧ ∀ i, i < len → v (base + i) = decide ((i + s) % len < w)

/-! ### Part 3: Core Half-Mirror Lemma (Single XOR Layer → Exact Top-K + Bitonic) -/

/-- **CORE HALF-MIRROR LEMMA:**
    Pairing two sorted runs `A, B` via `xorLayer (2^s - 1)` produces exact Top-K weight
    `min K (wt(A) + wt(B))` and a cyclic interval (bitonic sequence) in `[baseB, baseB + K)`. -/
theorem halfMirror_block_topK_bitonic (s K baseA baseB : Nat) (v : Nat → Bool)
    (hpair : ∀ j, j < K → (baseB + j) ^^^ (2 ^ s - 1) = baseA + (K - 1 - j) ∧
                          baseA + (K - 1 - j) < baseB + j)
    (hA : IsSortedSlice baseA K v) (hB : IsSortedSlice baseB K v) :
    weightSlice baseB K (xorLayer (2 ^ s - 1) v) =
      min K (weightSlice baseA K v + weightSlice baseB K v) ∧
    IsBitonicSlice baseB K (xorLayer (2 ^ s - 1) v) := by
  obtain ⟨a0, ha0_le, ha0⟩ := hA; obtain ⟨b0, hb0_le, hb0⟩ := hB
  let w := min K ((K - a0) + (K - b0))
  have hcyc : ∀ j, j < K → xorLayer (2 ^ s - 1) v (baseB + j) = decide ((j + (K - b0)) % K < w) := fun j hj => by
    obtain ⟨hxp, hlt⟩ := hpair j hj
    unfold xorLayer; rw [hxp]
    simp only [show ¬ (baseB + j < baseA + (K - 1 - j)) by omega, hlt, ↓reduceIte,
               ha0 (K - 1 - j) (by omega), hb0 j hj]
    by_cases hjb : b0 ≤ j
    · rw [show j + (K - b0) = K * 1 + (j - b0) by omega, Nat.mul_add_mod,
          Nat.mod_eq_of_lt (by omega : j - b0 < K)]; dsimp only [w]; grind
    · rw [Nat.mod_eq_of_lt (by omega : j + (K - b0) < K)]; dsimp only [w]; grind
  exact ⟨by rw [weightSlice_cyclic baseB K (K - b0) w (Nat.min_le_left _ _) _ hcyc,
                weightSlice_of_sorted baseA K a0 ha0_le v ha0,
                weightSlice_of_sorted baseB K b0 hb0_le v hb0],
         ⟨K - b0, w, Nat.min_le_left _ _, hcyc⟩⟩

/-! ### Part 4: Bitonic Cleanup Lemma (`[2^(b-1), ..., 1]` Sorts Any Bitonic Block of Size `2^b`) -/

def bitonicCleanup : Nat → List Nat
  | 0 => []
  | b + 1 => 2 ^ b :: bitonicCleanup b

theorem bitonicCleanup_length (b : Nat) : (bitonicCleanup b).length = b := by
  induction b with | zero => rfl | succ n ih => simp [bitonicCleanup, ih]

/-- Antipodal circle-doubling identity: `{x % (2*H), (x + H) % (2*H)} = {x % H, x % H + H}`. -/
private theorem mod_double_pair (H x : Nat) (hH : 0 < H) :
    (x % (2 * H) = x % H ∧ (x + H) % (2 * H) = x % H + H) ∨
    (x % (2 * H) = x % H + H ∧ (x + H) % (2 * H) = x % H) := by
  have h1 := Nat.div_add_mod x H; have hm := Nat.mod_lt x hH; have h2 := Nat.div_add_mod (x / H) 2
  have hmod : ∀ a t r, a = (2 * H) * t + r → r < 2 * H → a % (2 * H) = r := fun _ _ _ he hr => by
    rw [he, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
  rcases (show (x / H) % 2 = 0 ∨ (x / H) % 2 = 1 by omega) with h0 | h1'
  · exact Or.inl ⟨hmod _ (x / H / 2) _ (by grind) (by omega), hmod _ (x / H / 2) _ (by grind) (by omega)⟩
  · exact Or.inr ⟨hmod _ (x / H / 2) _ (by grind) (by omega), hmod _ (x / H / 2 + 1) _ (by grind) (by omega)⟩

/-- **Single Bitonic Split Step:** `xorLayer (2^b)` maps cyclic interval `(s, w)` of length
    `2^(b+1)` to `(s, w - 2^b)` on the lower half and `(s, min w (2^b))` on the upper half. -/
private theorem bitonic_split_step (b q s w : Nat) (hw : w ≤ 2 ^ (b + 1)) (v : Nat → Bool)
    (hv : ∀ i, i < 2 ^ (b + 1) → v (q * 2 ^ (b + 1) + i) = decide ((i + s) % 2 ^ (b + 1) < w)) :
    ∀ i, i < 2 ^ b →
      xorLayer (2 ^ b) v (q * 2 ^ (b + 1) + i) = decide ((i + s) % 2 ^ b < w - 2 ^ b) ∧
      xorLayer (2 ^ b) v (q * 2 ^ (b + 1) + 2 ^ b + i) = decide ((i + s) % 2 ^ b < min w (2 ^ b)) := by
  intro i hi
  have hH : 0 < 2 ^ b := Nat.one_le_pow b 2 (by omega)
  have h2H : 2 ^ (b + 1) = 2 * 2 ^ b := by rw [Nat.pow_succ, Nat.mul_comm]
  have hmod := Nat.mod_lt (i + s) hH
  have hL : v (q * 2 ^ (b + 1) + i) = decide ((i + s) % (2 * 2 ^ b) < w) := by rw [hv i (by omega), h2H]
  have hR : v (q * 2 ^ (b + 1) + 2 ^ b + i) = decide (((i + s) + 2 ^ b) % (2 * 2 ^ b) < w) := by
    rw [Nat.add_assoc, hv (2 ^ b + i) (by omega), h2H, show 2 ^ b + i + s = (i + s) + 2 ^ b by omega]
  unfold xorLayer
  rw [xor_pow2_lo q i b hi, xor_pow2_hi q i b hi]
  simp only [show q * 2 ^ (b + 1) + i < q * 2 ^ (b + 1) + 2 ^ b + i by omega,
             show ¬ (q * 2 ^ (b + 1) + 2 ^ b + i < q * 2 ^ (b + 1) + i) by omega, ↓reduceIte, hL, hR]
  rcases mod_double_pair (2 ^ b) (i + s) hH with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1, h2] <;> grind

/-- **BITONIC CLEANUP THEOREM:**
    `bitonicCleanup b` sorts any bitonic block `[q * 2^b, (q + 1) * 2^b)` and preserves its weight. -/
theorem bitonicCleanup_sorts (b : Nat) :
    ∀ (q : Nat) (v : Nat → Bool),
      IsBitonicSlice (q * 2 ^ b) (2 ^ b) v →
      IsSortedSlice (q * 2 ^ b) (2 ^ b) (applyXorNet (bitonicCleanup b) v) ∧
      weightSlice (q * 2 ^ b) (2 ^ b) (applyXorNet (bitonicCleanup b) v) =
        weightSlice (q * 2 ^ b) (2 ^ b) v := by
  induction b with
  | zero =>
    intro q v _; simp only [bitonicCleanup, applyXorNet, Nat.pow_zero, Nat.mul_one]
    refine ⟨?_, trivial⟩
    cases hq : v q
    · exact ⟨1, Nat.le_refl 1, fun i hi => by rw [show i = 0 by omega, Nat.add_zero, hq]; rfl⟩
    · exact ⟨0, Nat.zero_le 1, fun i hi => by rw [show i = 0 by omega, Nat.add_zero, hq]; rfl⟩
  | succ b' ih =>
    intro q v ⟨s, w, hw, hv⟩
    simp only [bitonicCleanup, applyXorNet]
    have h2H : 2 ^ (b' + 1) = 2 ^ b' + 2 ^ b' := by rw [Nat.pow_succ]; omega
    have hq_lo : q * 2 ^ (b' + 1) = (2 * q) * 2 ^ b' := by rw [Nat.pow_succ]; grind
    have hq_hi : q * 2 ^ (b' + 1) + 2 ^ b' = (2 * q + 1) * 2 ^ b' := by rw [Nat.add_mul, Nat.one_mul, ← hq_lo]
    have hsp := bitonic_split_step b' q s w hw v hv
    have hlo (i : Nat) (hi : i < 2 ^ b') := hq_lo ▸ (hsp i hi).1
    have hhi (i : Nat) (hi : i < 2 ^ b') := hq_hi ▸ (hsp i hi).2
    have ⟨⟨zL, hzL_le, hzL⟩, hlo_w⟩ := ih (2 * q) (xorLayer (2 ^ b') v) ⟨s, w - 2 ^ b', by omega, hlo⟩
    have ⟨⟨zH, hzH_le, hzH⟩, hhi_w⟩ := ih (2 * q + 1) (xorLayer (2 ^ b') v) ⟨s, min w (2 ^ b'), Nat.min_le_right _ _, hhi⟩
    have hwL := weightSlice_cyclic _ _ s (w - 2 ^ b') (by omega) _ hlo
    have hwH := weightSlice_cyclic _ _ s (min w (2 ^ b')) (Nat.min_le_right _ _) _ hhi
    have hzL_eq : zL = 2 ^ b' - (w - 2 ^ b') := by have := weightSlice_of_sorted _ _ zL hzL_le _ hzL; omega
    have hzH_eq : zH = 2 ^ b' - min w (2 ^ b') := by have := weightSlice_of_sorted _ _ zH hzH_le _ hzH; omega
    refine ⟨⟨2 ^ (b' + 1) - w, by omega, fun i hi => ?_⟩, ?_⟩
    · by_cases hlt : i < 2 ^ b'
      · rw [hq_lo, hzL i hlt, hzL_eq]; grind
      · rw [show q * 2 ^ (b' + 1) + i = (2 * q + 1) * 2 ^ b' + (i - 2 ^ b') by rw [← hq_hi]; omega,
            hzH (i - 2 ^ b') (by omega), hzH_eq]; grind
    · have hsplit := weightSlice_add (q * 2 ^ (b' + 1)) (2 ^ b') (2 ^ b')
        (applyXorNet (bitonicCleanup b') (xorLayer (2 ^ b') v))
      rw [← h2H] at hsplit
      rw [hsplit, hq_lo, hlo_w, hwL, ← hq_lo, hq_hi, hhi_w, hwH, weightSlice_cyclic _ _ s w hw v hv]; omega

/-! ### Part 5: Recursive Half-Mirror Multi-Way Top-K Merge (`M = 2^a`, `K = 2^b`) -/

def halfMirrorUnordered (a b : Nat) : List Nat :=
  match a with
  | 0 => []
  | 1 => [2 ^ (b + 1) - 1]
  | a' + 2 => (2 ^ (a' + 2 + b) - 1) :: (bitonicCleanup b ++ halfMirrorUnordered (a' + 1) b)

def halfMirrorSorted (a b : Nat) : List Nat := halfMirrorUnordered a b ++ bitonicCleanup b

/-- **EXACT DEPTH FORMULA 1 (Unordered `M × K → Top-K`):** `(a - 1) * b + a`. -/
theorem halfMirrorUnordered_length (a b : Nat) (ha : 1 ≤ a) :
    (halfMirrorUnordered a b).length = (a - 1) * b + a := by
  induction a with
  | zero => omega
  | succ a' ih =>
    cases a' with | zero => simp [halfMirrorUnordered] | succ a'' =>
      simp only [halfMirrorUnordered, List.length_cons, List.length_append, bitonicCleanup_length, ih (by omega)]
      rw [show a'' + 1 - 1 = a'' by omega, show a'' + 2 - 1 = a'' + 1 by omega, Nat.add_mul, Nat.one_mul]; omega

/-- **EXACT DEPTH FORMULA 2 (Sorted `M × K → SortedTop-K`):** `a * (b + 1)`. -/
theorem halfMirrorSorted_length (a b : Nat) (ha : 1 ≤ a) :
    (halfMirrorSorted a b).length = a * (b + 1) := by
  rw [halfMirrorSorted, List.length_append, halfMirrorUnordered_length a b ha, bitonicCleanup_length]
  cases a with | zero => omega | succ a' => rw [show a' + 1 - 1 = a' by omega, Nat.mul_add, Nat.add_mul]; omega

private theorem weightSlice_blocks_congr (base M K : Nat) (u v : Nat → Bool)
    (h : ∀ m, m < M → weightSlice (base + m * K) K u = weightSlice (base + m * K) K v) :
    weightSlice base (M * K) u = weightSlice base (M * K) v := by
  induction M with
  | zero => simp [weightSlice]
  | succ m ih => rw [Nat.add_mul, Nat.one_mul, weightSlice_add, weightSlice_add, ih (fun j hj => h j (by omega)), h m (by omega)]

/-- Summing paired mirror blocks preserves global `min K` weight. -/
private theorem min_weightSlice_mirror (base M K : Nat) (u v : Nat → Bool)
    (hpair : ∀ m, m < M → weightSlice (base + M * K + m * K) K u =
      min K (weightSlice (base + (M - 1 - m) * K) K v + weightSlice (base + M * K + m * K) K v)) :
    min K (weightSlice (base + M * K) (M * K) u) =
      min K (weightSlice base (M * K) v + weightSlice (base + M * K) (M * K) v) := by
  suffices ∀ t, t ≤ M →
      min K (weightSlice (base + M * K) (t * K) u) =
      min K (weightSlice (base + (M - t) * K) (t * K) v + weightSlice (base + M * K) (t * K) v) by
    simpa using this M (Nat.le_refl M)
  intro t; induction t with
  | zero => intro _; simp [weightSlice]
  | succ t' ih =>
    intro ht
    rw [Nat.add_mul, Nat.one_mul, weightSlice_add (base + M * K), weightSlice_add (base + M * K)]
    have hrev : base + (M - (t' + 1)) * K + K = base + (M - t') * K := by
      have : (M - (t' + 1) + 1) * K = (M - t') * K := by congr 1; omega
      rw [Nat.add_mul, Nat.one_mul] at this; omega
    have hA : weightSlice (base + (M - (t' + 1)) * K) (t' * K + K) v =
        weightSlice (base + (M - 1 - t') * K) K v + weightSlice (base + (M - t') * K) (t' * K) v := by
      rw [show t' * K + K = K + t' * K by omega, weightSlice_add, hrev, show M - (t' + 1) = M - 1 - t' by omega]
    rw [hA]; have := hpair t' (by omega); have := ih (by omega); omega

/-- Core Halving Step: ONE Half-Mirror layer `2^(a+1+b) - 1` produces `2^a` bitonic `K`-blocks
    in the upper half whose combined `min K` weight equals `min K` of the whole segment. -/
private theorem halfMirror_halve_step (a b Q : Nat) (v : Nat → Bool)
    (hblocks : ∀ m, m < 2 ^ (a + 1) → IsSortedSlice (Q * 2 ^ (a + 1 + b) + m * 2 ^ b) (2 ^ b) v) :
    (∀ m, m < 2 ^ a →
      IsBitonicSlice (Q * 2 ^ (a + 1 + b) + 2 ^ (a + b) + m * 2 ^ b) (2 ^ b) (xorLayer (2 ^ (a + 1 + b) - 1) v)) ∧
    min (2 ^ b) (weightSlice (Q * 2 ^ (a + 1 + b) + 2 ^ (a + b)) (2 ^ (a + b)) (xorLayer (2 ^ (a + 1 + b) - 1) v)) =
      min (2 ^ b) (weightSlice (Q * 2 ^ (a + 1 + b)) (2 ^ (a + 1 + b)) v) := by
  have hN : 2 ^ (a + 1 + b) = 2 ^ (a + b) + 2 ^ (a + b) := by
    rw [show a + 1 + b = (a + b) + 1 by omega, Nat.pow_succ]; omega
  have hhalf : 2 ^ (a + b) = 2 ^ a * 2 ^ b := Nat.pow_add 2 a b
  have hpair := fun m (hm : m < 2 ^ a) =>
    halfMirror_block_topK_bitonic (a + 1 + b) (2 ^ b)
      (Q * 2 ^ (a + 1 + b) + (2 ^ a - 1 - m) * 2 ^ b) (Q * 2 ^ (a + 1 + b) + 2 ^ (a + b) + m * 2 ^ b) v
      (fun j hj => by
        have hmul : (2 ^ a - 1 - m) * 2 ^ b + (m + 1) * 2 ^ b = 2 ^ a * 2 ^ b := by
          rw [← Nat.add_mul, show 2 ^ a - 1 - m + (m + 1) = 2 ^ a by omega]
        have hm1 := Nat.mul_le_mul_right (2 ^ b) (show m + 1 ≤ 2 ^ a by omega)
        have h1 := Nat.mul_le_mul_right (2 ^ b) (show 2 ^ a - 1 - m + 1 ≤ 2 ^ a by omega)
        rw [Nat.add_mul, Nat.one_mul] at hmul hm1 h1
        have hxp := xor_pow2_sub_one Q (2 ^ (a + b) + m * 2 ^ b + j) (a + 1 + b) (by omega)
        rw [show Q * 2 ^ (a + 1 + b) + 2 ^ (a + b) + m * 2 ^ b + j =
              Q * 2 ^ (a + 1 + b) + (2 ^ (a + b) + m * 2 ^ b + j) by omega, hxp]
        exact ⟨by omega, by omega⟩)
      (hblocks (2 ^ a - 1 - m) (by rw [Nat.pow_succ]; omega))
      (by have hB := hblocks (2 ^ a + m) (by rw [Nat.pow_succ]; omega)
          rwa [show Q * 2 ^ (a + 1 + b) + (2 ^ a + m) * 2 ^ b =
                Q * 2 ^ (a + 1 + b) + 2 ^ (a + b) + m * 2 ^ b by rw [Nat.add_mul, ← hhalf]; omega] at hB)
  refine ⟨fun m hm => (hpair m hm).2, ?_⟩
  have hsplit := weightSlice_add (Q * 2 ^ (a + 1 + b)) (2 ^ (a + b)) (2 ^ (a + b)) v
  rw [← hN] at hsplit; rw [hsplit]
  have hm := min_weightSlice_mirror (Q * 2 ^ (a + 1 + b)) (2 ^ a) (2 ^ b) (xorLayer (2 ^ (a + 1 + b) - 1) v) v
    (fun m hm => by rw [← hhalf]; exact (hpair m hm).1)
  rwa [← hhalf] at hm

/-- Generalized inductive correctness of `halfMirrorUnordered a b` on any `2^(a+b)`-aligned segment. -/
theorem halfMirrorUnordered_aligned_correct (a b : Nat) (ha : 1 ≤ a) :
    ∀ (Q : Nat) (v : Nat → Bool),
      (∀ m, m < 2 ^ a → IsSortedSlice (Q * 2 ^ (a + b) + m * 2 ^ b) (2 ^ b) v) →
      let out := applyXorNet (halfMirrorUnordered a b) v
      let topBase := Q * 2 ^ (a + b) + (2 ^ a - 1) * 2 ^ b
      weightSlice topBase (2 ^ b) out = min (2 ^ b) (weightSlice (Q * 2 ^ (a + b)) (2 ^ (a + b)) v) ∧
      IsBitonicSlice topBase (2 ^ b) out := by
  induction a with
  | zero => omega
  | succ a' ih =>
    cases a' with
    | zero =>
      intro Q v hblocks; simp only [halfMirrorUnordered, applyXorNet, Nat.zero_add, Nat.pow_one]
      have ⟨hbit, hwt⟩ := halfMirror_halve_step 0 b Q v (by simpa using hblocks)
      have hbit0 := hbit 0 (by omega)
      simp only [Nat.zero_add, Nat.zero_mul, Nat.add_zero] at hbit0 hwt
      rw [Nat.min_eq_right (weightSlice_le _ _ _)] at hwt
      rw [show (2 - 1) * 2 ^ b = 2 ^ b by simp, show b + 1 = 1 + b by omega]; exact ⟨hwt, hbit0⟩
    | succ a'' =>
      intro Q v hblocks; simp only [halfMirrorUnordered, applyXorNet, applyXorNet_append]
      have ⟨hbit_all, hwt_half⟩ := halfMirror_halve_step (a'' + 1) b Q v hblocks
      let v1 := xorLayer (2 ^ (a'' + 2 + b) - 1) v; let v2 := applyXorNet (bitonicCleanup b) v1
      let B := (2 * Q + 1) * 2 ^ (a'' + 1 + b)
      have hbase_eq : Q * 2 ^ (a'' + 2 + b) + 2 ^ (a'' + 1 + b) = B := by
        dsimp only [B]; rw [show a'' + 2 + b = (a'' + 1 + b) + 1 by omega, Nat.pow_succ]; grind
      have hv2_block := fun m (hm : m < 2 ^ (a'' + 1)) => show
          IsSortedSlice (B + m * 2 ^ b) (2 ^ b) v2 ∧
          weightSlice (B + m * 2 ^ b) (2 ^ b) v2 = weightSlice (B + m * 2 ^ b) (2 ^ b) v1 by
        have halign : B + m * 2 ^ b = ((2 * Q + 1) * 2 ^ (a'' + 1) + m) * 2 ^ b := by
          dsimp only [B]; symm; rw [Nat.add_mul, Nat.mul_assoc, ← Nat.pow_add]
        have hres := bitonicCleanup_sorts b ((2 * Q + 1) * 2 ^ (a'' + 1) + m) v1
          (by rw [← halign, ← hbase_eq]; exact hbit_all m hm)
        rwa [← halign] at hres
      have hv2_wt := weightSlice_blocks_congr B (2 ^ (a'' + 1)) (2 ^ b) v2 v1 (fun m hm => (hv2_block m hm).2)
      rw [← Nat.pow_add] at hv2_wt
      have hrec := ih (by omega) (2 * Q + 1) v2 (fun m hm => (hv2_block m hm).1)
      have htop_eq : Q * 2 ^ (a'' + 2 + b) + (2 ^ (a'' + 2) - 1) * 2 ^ b = B + (2 ^ (a'' + 1) - 1) * 2 ^ b := by
        rw [← hbase_eq, show 2 ^ (a'' + 2) - 1 = 2 ^ (a'' + 1) + (2 ^ (a'' + 1) - 1) by
              have := Nat.one_le_pow (a'' + 1) 2 (by omega); rw [Nat.pow_succ]; omega,
            Nat.add_mul, ← Nat.pow_add]; omega
      rw [htop_eq]; exact ⟨by rw [hrec.1, hv2_wt, ← hbase_eq, hwt_half], hrec.2⟩

/-- **MAIN THEOREM 1 (Half-Mirror Pure-XOR Multi-Way Unordered Top-K Merge).** -/
theorem halfMirrorUnordered_correct (a b : Nat) (ha : 1 ≤ a) (v : Nat → Bool)
    (hruns : ∀ m, m < 2 ^ a → IsSortedSlice (m * 2 ^ b) (2 ^ b) v) :
    let out := applyXorNet (halfMirrorUnordered a b) v
    let topBase := (2 ^ a - 1) * 2 ^ b
    weightSlice topBase (2 ^ b) out = min (2 ^ b) (weightSlice 0 (2 ^ (a + b)) v) ∧
    IsBitonicSlice topBase (2 ^ b) out := by
  simpa using halfMirrorUnordered_aligned_correct a b ha 0 v (by simpa using hruns)

/-- **MAIN THEOREM 2 (Half-Mirror Pure-XOR Multi-Way Sorted Top-K Merge).** -/
theorem halfMirrorSorted_correct (a b : Nat) (ha : 1 ≤ a) (v : Nat → Bool)
    (hruns : ∀ m, m < 2 ^ a → IsSortedSlice (m * 2 ^ b) (2 ^ b) v) :
    let out := applyXorNet (halfMirrorSorted a b) v
    let topBase := (2 ^ a - 1) * 2 ^ b
    IsSortedSlice topBase (2 ^ b) out ∧
    weightSlice topBase (2 ^ b) out = min (2 ^ b) (weightSlice 0 (2 ^ (a + b)) v) := by
  obtain ⟨hwt, hbit⟩ := halfMirrorUnordered_correct a b ha v hruns
  rw [halfMirrorSorted, applyXorNet_append]
  have ⟨hsort, hwt2⟩ := bitonicCleanup_sorts b (2 ^ a - 1) (applyXorNet (halfMirrorUnordered a b) v) hbit
  exact ⟨hsort, hwt2.trans hwt⟩

theorem stream_schedules_exact :
    halfMirrorUnordered 1 2 = [7] ∧ halfMirrorUnordered 1 3 = [15] ∧ halfMirrorUnordered 1 4 = [31] ∧
    halfMirrorUnordered 2 3 = [31, 4, 2, 1, 15] ∧ halfMirrorSorted 2 3 = [31, 4, 2, 1, 15, 4, 2, 1] ∧
    halfMirrorUnordered 3 2 = [31, 2, 1, 15, 2, 1, 7] ∧ halfMirrorSorted 3 2 = [31, 2, 1, 15, 2, 1, 7, 2, 1] ∧
    halfMirrorUnordered 2 4 = [63, 8, 4, 2, 1, 31] ∧ halfMirrorSorted 2 4 = [63, 8, 4, 2, 1, 31, 8, 4, 2, 1] := by
  decide

end HalfMirrorMerge


end
#print axioms HalfMirrorMerge.halfMirror_block_topK_bitonic
#print axioms HalfMirrorMerge.bitonicCleanup_sorts
#print axioms HalfMirrorMerge.halfMirrorUnordered_length
#print axioms HalfMirrorMerge.halfMirrorUnordered_correct
#print axioms HalfMirrorMerge.halfMirrorSorted_length
#print axioms HalfMirrorMerge.halfMirrorSorted_correct
