import GlimmerLora.Index
/-!
# Soundness, completeness and cost of the LoRA kernels
Numbers are exact here (`Int`): the theorems say which products are summed, not how fp32 rounds them. No axioms beyond Lean's own, no `sorry`.
-/
namespace GlimmerLora

/-- Sum of f 0 .. f (n - 1). -/
def sum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sum n f + f n

theorem sum_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) : sum n f = sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih (fun i hi => h i (by omega)), h n (by omega)]
theorem sum_zero (n : Nat) : sum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sum, ih]
theorem sum_add (n : Nat) (f g : Nat → Int) : sum n (fun i => f i + g i) = sum n f + sum n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum]; rw [ih]; omega
theorem sum_mul (n : Nat) (c : Int) (f : Nat → Int) : c * sum n f = sum n (fun i => c * f i) := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum]; rw [Int.mul_add, ih]
theorem sum_swap (n m : Nat) (f : Nat → Nat → Int) :
    sum n (fun i => sum m (fun j => f i j)) = sum m (fun j => sum n (fun i => f i j)) := by
  induction n with
  | zero => simp [sum, sum_zero]
  | succ n ih => simp only [sum]; rw [ih, sum_add]
theorem sum_split (a b : Nat) (f : Nat → Int) : sum (a + b) f = sum a f + sum b (fun i => f (a + i)) := by
  induction b with
  | zero => simp [sum]
  | succ b ih => rw [← Nat.add_assoc]; simp only [sum]; rw [ih]; omega
/-- Grouping: units of m, one after the other, are the whole sum. -/
theorem sum_units (n m : Nat) (f : Nat → Int) : sum (n * m) f = sum n (fun i => sum m (fun j => f (i * m + j))) := by
  induction n with
  | zero => simp [sum]
  | succ n ih => rw [Nat.succ_mul, sum_split, ih]; rfl

/-! ## Soundness: B (A x) is (B A) x -/
/-- What the two kernels compute for output row n is the row of the merged matrix B A times x. -/
theorem low_rank_sound (R K : Nat) (A : Nat → Nat → Int) (B : Nat → Nat → Int) (v : Nat → Int) (n : Nat) :
    sum R (fun r => B n r * sum K (fun k => A r k * v k)) = sum K (fun k => sum R (fun r => B n r * A r k) * v k) := by
  have h1 : sum R (fun r => B n r * sum K (fun k => A r k * v k)) = sum R (fun r => sum K (fun k => B n r * A r k * v k)) :=
    sum_congr fun r _ => by rw [sum_mul]; exact sum_congr fun k _ => by rw [Int.mul_assoc]
  rw [h1, sum_swap]
  exact sum_congr fun k _ => by
    rw [Int.mul_comm (sum R _), sum_mul]
    exact sum_congr fun r _ => by rw [Int.mul_comm]

/-! ## The order of the columns in an INT8 row (`x_pos` in format.h) -/
def xPos (k : Nat) : Nat := k / 64 * 64 + (k / 4 % 4 * 16 + k / 16 % 4 * 4 + k % 4)
theorem xPos_chunk : ∀ k, k < 64 → xPos k < 64 ∧ xPos (xPos k) = k := by decide
theorem xPos_split (i j : Nat) (h : j < 64) : xPos (i * 64 + j) = i * 64 + xPos j := by
  have h1 : (i * 64 + j) / 64 = i := by omega
  have h2 : (i * 64 + j) / 4 % 4 = j / 4 % 4 := by omega
  have h3 : (i * 64 + j) / 16 % 4 = j / 16 % 4 := by omega
  have h4 : (i * 64 + j) % 4 = j % 4 := by omega
  have h5 : j / 64 = 0 := by omega
  unfold xPos; rw [h1, h2, h3, h4, h5, Nat.zero_mul, Nat.zero_add]
/-- It is its own inverse: A stored in this order meets every column of x exactly once. -/
theorem xPos_involutive (k : Nat) : xPos (xPos k) = k := by
  have hk : k = k / 64 * 64 + k % 64 := by omega
  have h := xPos_chunk (k % 64) (Nat.mod_lt _ (by decide))
  rw [hk, xPos_split _ _ (Nat.mod_lt _ (by decide)), xPos_split _ _ h.1, h.2]
theorem xPos_injective {a b : Nat} (h : xPos a = xPos b) : a = b := by rw [← xPos_involutive a, h, xPos_involutive]
theorem xPos_lt {k c : Nat} (h : k < c * 64) : xPos k < c * 64 := by
  have hk : k = k / 64 * 64 + k % 64 := by omega
  have h1 := (xPos_chunk (k % 64) (Nat.mod_lt _ (by decide))).1
  rw [hk, xPos_split _ _ (Nat.mod_lt _ (by decide))]; omega

/-- The sum over the stored order is the sum over the columns: the two middle digits change places. -/
theorem xPos_digits (a b c : Nat) (ha : a < 4) (hb : b < 4) (hc : c < 4) : xPos ((a * 4 + b) * 4 + c) = (b * 4 + a) * 4 + c := by
  have h1 : ((a * 4 + b) * 4 + c) / 64 = 0 := by omega
  have h2 : ((a * 4 + b) * 4 + c) / 4 % 4 = b := by omega
  have h3 : ((a * 4 + b) * 4 + c) / 16 % 4 = a := by omega
  have h4 : ((a * 4 + b) * 4 + c) % 4 = c := by omega
  unfold xPos; rw [h1, h2, h3, h4]; omega
theorem sum_digits (g : Nat → Int) : sum 64 g = sum 4 (fun a => sum 4 (fun b => sum 4 (fun c => g ((a * 4 + b) * 4 + c)))) := by
  rw [show 64 = 16 * 4 from rfl, sum_units, show 16 = 4 * 4 from rfl, sum_units]
theorem sum_perm64 (f : Nat → Int) : sum 64 (fun k => f (xPos k)) = sum 64 f := by
  rw [sum_digits, sum_digits f, sum_swap 4 4 (fun a b => sum 4 (fun c => f ((a * 4 + b) * 4 + c)))]
  exact sum_congr fun a ha => sum_congr fun b hb => sum_congr fun c hc => by rw [xPos_digits a b c ha hb hc]
theorem sum_perm (c : Nat) (f : Nat → Int) : sum (c * 64) (fun k => f (xPos k)) = sum (c * 64) f := by
  rw [sum_units, sum_units]
  refine sum_congr fun i _ => ?_
  rw [sum_congr (g := fun j => (fun j => f (i * 64 + j)) (xPos j)) (fun j hj => by rw [xPos_split i j hj])]
  exact sum_perm64 (fun j => f (i * 64 + j))

/-! ## Completeness: who computes what. Each kernel's units, and exactly one (block, step, thread) for each -/
def Env.of (l : List (String × Nat)) : Ix.Env := fun s => (l.lookup s).getD 0

/-- Blocks T * P are the pairs (token, part), each once. -/
theorem blocks_complete (P t p : Nat) (hp : p < P) :
    ∃ g, (token.eval (Env.of [("gid", g), ("parts", P)]) = t ∧ part.eval (Env.of [("gid", g), ("parts", P)]) = p) ∧
      ∀ g', token.eval (Env.of [("gid", g'), ("parts", P)]) = t → part.eval (Env.of [("gid", g'), ("parts", P)]) = p → g' = g := by
  have hP : 0 < P := by omega
  refine ⟨t * P + p, ⟨?_, ?_⟩, ?_⟩
  · simp [token, Env.of, List.lookup]; rw [Nat.mul_comm, Nat.mul_add_div hP, Nat.div_eq_of_lt hp, Nat.add_zero]
  · simp [part, Env.of, List.lookup]; exact Nat.mod_eq_of_lt hp
  · intro g' h1 h2
    simp [token, part, Env.of, List.lookup] at h1 h2
    have := Nat.div_add_mod g' P
    rw [h1, h2] at this
    rw [← this, Nat.mul_comm]
theorem blocks_inside (T P g : Nat) (hg : g < T * P) : token.eval (Env.of [("gid", g), ("parts", P)]) < T := by
  simp [token, Env.of, List.lookup]; exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hg)

/-- lora_down: every unit of 8 columns has exactly one (step, thread). -/
theorem down_complete (u : Nat) :
    ∃ s t, t < 256 ∧ downUnit.eval (Env.of [("step", s), ("tid", t)]) = u ∧
      ∀ s' t', t' < 256 → downUnit.eval (Env.of [("step", s'), ("tid", t')]) = u → s' = s ∧ t' = t := by
  refine ⟨u / 256, u % 256, Nat.mod_lt _ (by decide), ?_, ?_⟩
  · simp [downUnit, Env.of, List.lookup]; omega
  · intro s' t' h h'; simp [downUnit, Env.of, List.lookup] at h'; omega
/-- lora_up and lora_glu: every word of the output has exactly one (part, thread), and none lies outside the W * 256 words. -/
theorem up_complete (W w : Nat) (hw : w < W * 256) :
    ∃ p t, p < W ∧ t < 256 ∧ upWord.eval (Env.of [("part", p), ("tid", t)]) = w ∧
      ∀ p' t', t' < 256 → upWord.eval (Env.of [("part", p'), ("tid", t')]) = w → p' = p ∧ t' = t := by
  refine ⟨w / 256, w % 256, by omega, Nat.mod_lt _ (by decide), ?_, ?_⟩
  · simp [upWord, Env.of, List.lookup]; omega
  · intro p' t' h h'; simp [upWord, Env.of, List.lookup] at h'; omega
theorem up_inside (W p t : Nat) (hp : p < W) (ht : t < 256) : upWord.eval (Env.of [("part", p), ("tid", t)]) < W * 256 := by
  simp [upWord, Env.of, List.lookup]; omega

/-- What the threads of a lora_down block add up is the whole row, in the stored order: c chunks of 64 columns = 8 c units of 8. -/
theorem down_sound (c : Nat) (a v : Nat → Int) :
    sum (c * 8) (fun u => sum 8 (fun e => a (xPos (u * 8 + e)) * v (xPos (u * 8 + e)))) = sum (c * 64) (fun k => a k * v k) := by
  rw [← sum_units (c * 8) 8 (fun k => a (xPos k) * v (xPos k)), Nat.mul_assoc]
  exact sum_perm c (fun k => a k * v k)

/-- The two stages behind the loop add every lane's partial sum of rank j once. -/
theorem reduce_sound (j : Nat) (hj : j < 8) (f : Nat → Int) :
    sum 8 (fun w => sum 32 (fun i => f (laneOf.eval (Env.of [("tid", w * 8 + j), ("i", i)])))) = sum 256 f := by
  rw [show 256 = 8 * 32 from rfl, sum_units]
  refine sum_congr fun w _ => sum_congr fun i _ => ?_
  simp [laneOf, Env.of, List.lookup]; congr 1; omega
/-- The lanes' shares are the sum over the units: S steps of 256. -/
theorem steps_sound (S : Nat) (f : Nat → Int) :
    sum 256 (fun t => sum S (fun s => f (downUnit.eval (Env.of [("step", s), ("tid", t)])))) = sum (S * 256) f := by
  rw [sum_swap, sum_units]
  exact sum_congr fun s _ => sum_congr fun t _ => by simp [downUnit, Env.of, List.lookup]
/-- The 8 threads that look for a block's largest value see all of its 256 words. -/
theorem tops_complete (k : Nat) (h : k < 256) : ∃ t i, t < 8 ∧ i < 32 ∧ t + i * 8 = k := ⟨k % 8, k / 8, by omega, by omega, by omega⟩

/-! ## Addresses inside their arrays, and no two alike -/
theorem downA_inside (R U r0 j u : Nat) (hr : r0 + j < R) (hu : u < U) :
    downA.eval (Env.of [("first", r0), ("j", j), ("units", U), ("unit", u)]) < R * U := by
  simp [downA, Env.of, List.lookup]
  calc (r0 + j) * U + u < (r0 + j) * U + U := by omega
    _ = (r0 + j + 1) * U := by rw [Nat.succ_mul]
    _ ≤ R * U := Nat.mul_le_mul_right _ hr
theorem downZ_inside (T R t r0 j : Nat) (ht : t < T) (hr : r0 + j < R) :
    downZ.eval (Env.of [("t", t), ("ranks", R), ("first", r0), ("j", j)]) < T * R := by
  simp [downZ, Env.of, List.lookup]
  calc t * R + (r0 + j) < t * R + R := by omega
    _ = (t + 1) * R := by rw [Nat.succ_mul]
    _ ≤ T * R := Nat.mul_le_mul_right _ ht
/-- Two rows of the output never share a word: no thread writes another one's. -/
theorem upY_injective (S t t' w w' : Nat) (hw : w < S) (hw' : w' < S)
    (h : upY.eval (Env.of [("t", t), ("stride", S), ("w", w)]) = upY.eval (Env.of [("t", t'), ("stride", S), ("w", w')])) : t = t' ∧ w = w' := by
  simp [upY, Env.of, List.lookup] at h
  have hS : 0 < S := by omega
  have e1 : (t * S + w) / S = t := by rw [Nat.mul_comm, Nat.mul_add_div hS, Nat.div_eq_of_lt hw, Nat.add_zero]
  have e2 : (t' * S + w') / S = t' := by rw [Nat.mul_comm, Nat.mul_add_div hS, Nat.div_eq_of_lt hw', Nat.add_zero]
  have : t = t' := by rw [← e1, h, e2]
  subst this; exact ⟨rfl, by omega⟩

/-- lora_up: the word loop takes every rank of the row's module once, with its own column of B. -/
theorem up_sound (h t R o : Nat) (b z : Nat → Int) :
    sum h (fun j => b (j * 2) * z (upZ.eval (Env.of [("t", t), ("ranks", R), ("off", o), ("j", j)]))
        + b (j * 2 + 1) * z (upZ.eval (Env.of [("t", t), ("ranks", R), ("off", o), ("j", j)]) + 1))
      = sum (h * 2) (fun r => b r * z (t * R + (o + r))) := by
  rw [sum_units]
  refine sum_congr fun j _ => ?_
  simp [sum, upZ, Env.of, List.lookup, Nat.add_assoc]

/-! ## The pair gate / up: 8 rows of each in turn (Packer::matrix, two) -/
/-- Stored row of row c of the gate (m = 0) or of up (m = 1). -/
def pairRow (m c : Nat) : Nat := c / 8 * 16 + m * 8 + c % 8
theorem glu_gate_sound (w e : Nat) (he : e < 2) : gluGate.eval (Env.of [("w", w)]) * 2 + e = pairRow 0 (2 * w + e) := by
  simp [gluGate, pairRow, Env.of, List.lookup]; omega
theorem glu_up_sound (w e : Nat) (he : e < 2) : gluUp.eval (Env.of [("w", w)]) * 2 + e = pairRow 1 (2 * w + e) := by
  simp [gluUp, pairRow, Env.of, List.lookup]; omega
/-- Every stored row belongs to exactly one row of the gate or of up. -/
theorem pair_complete (n : Nat) : ∃ m c, m < 2 ∧ pairRow m c = n ∧ ∀ m' c', m' < 2 → pairRow m' c' = n → m' = m ∧ c' = c := by
  refine ⟨n / 8 % 2, n / 16 * 8 + n % 8, Nat.mod_lt _ (by decide), ?_, ?_⟩
  · unfold pairRow; omega
  · intro m' c' h h'; unfold pairRow at h'; omega

/-! ## The first product: pieces of 128 rows of gate, q, k, v (config.h: gate and q of the first 16 heads, k v, k v, q and gate of the others) -/
/-- Module (0 gate, 1 q, 2 k, 3 v) and its piece, of piece s of the 68. -/
def rawPiece (s : Nat) : Nat × Nat :=
  if s < 16 then (0, s) else if s < 32 then (1, s - 16) else if s = 32 then (2, 0) else if s = 33 then (3, 0)
  else if s = 34 then (2, 1) else if s = 35 then (3, 1) else if s < 52 then (1, s - 20) else (0, s - 36)
def pieces (m : Nat) : Nat := if m < 2 then 32 else 2
theorem raw_sound : ∀ s, s < 68 → (rawPiece s).1 < 4 ∧ (rawPiece s).2 < pieces (rawPiece s).1 := by decide
set_option maxRecDepth 100000 in
theorem raw_injective : ∀ s, s < 68 → ∀ s', s' < 68 → rawPiece s = rawPiece s' → s = s' := by decide
set_option maxRecDepth 100000 in
theorem raw_complete : ∀ m, m < 4 → ∀ p, p < pieces m → ∃ s, s < 68 ∧ rawPiece s = (m, p) := by decide

/-! ## Cost -/
/-- Products of numbers per token: this way, and through the merged matrix. -/
def costLow (R N K : Nat) : Nat := R * (N + K)
def costFull (N K : Nat) : Nat := N * K
/-- A matrix N x K of rank R has R (N + K - R) free numbers. A method that takes any such matrix must use them all: this one uses them and R * R more. -/
theorem cost_near_bound (R N K : Nat) (h : R ≤ N + K) : costLow R N K = R * (N + K - R) + R * R := by
  unfold costLow; rw [← Nat.mul_add, Nat.sub_add_cancel h]
/-- Less work than the merged matrix as long as R (N + K) < N K; for the ranks in use, by far. -/
theorem cost_layer_rank16 : 100 * (costLow 16 4096 6656 + costLow 16 4096 6656 + costLow 16 256 6656 + costLow 16 256 6656 + costLow 16 6656 4096
      + costLow 16 19968 6656 + costLow 16 19968 6656 + costLow 16 6656 19968)
    < 1 * (costFull 4096 6656 + costFull 4096 6656 + costFull 256 6656 + costFull 256 6656 + costFull 6656 4096
      + costFull 19968 6656 + costFull 19968 6656 + costFull 6656 19968) := by decide
/-- Largest addresses of a step of 2,048 rows and rank 128 fit in 32 bits. -/
theorem fits_uint : 2048 * (39936 / 2) < 2 ^ 32 ∧ 2048 * (19968 / 8) < 2 ^ 32 ∧ 39936 * 64 < 2 ^ 32 ∧ 2048 * 512 < 2 ^ 32 := by decide

/-! ## What the proofs rest on: printed at every build -/
#print axioms low_rank_sound
#print axioms down_sound
#print axioms reduce_sound
#print axioms steps_sound
#print axioms up_sound
#print axioms down_complete
#print axioms up_complete
#print axioms pair_complete
#print axioms raw_complete
#print axioms raw_injective
end GlimmerLora
