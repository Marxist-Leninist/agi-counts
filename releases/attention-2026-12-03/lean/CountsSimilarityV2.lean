import Lean

/- AGI Counts (fixed native CNT1 byte base) versus a single global causal
   self-attention head. All rational claims below are exact; no Float,
   corpus-quality, or pretrained-transformer claims are assumed. -/
namespace CountsAttention

abbrev Step := Rat × Rat

/-- A sequence of affine updates, oldest to newest. -/
def run : List Step → Rat → Rat
  | [], p => p
  | (w, b) :: rest, p => run rest (w * p + b)

/-- Product of the backoff weights. -/
def product : List Step → Rat
  | [] => 1
  | (w, _) :: rest => w * product rest

/-- This is ∑_i b_i ∏_(j>i) w_j, expanded from oldest to newest. -/
def weightedSuffixSum : List Step → Rat
  | [] => 0
  | (_, b) :: rest => b * product rest + weightedSuffixSum rest

theorem affine_unroll (steps : List Step) (p : Rat) :
    run steps p = product steps * p + weightedSuffixSum steps := by
  induction steps generalizing p with
  | nil => simp [run, product, weightedSuffixSum, Rat.add_zero]
  | cons s ss ih =>
    obtain ⟨w, b⟩ := s
    simp only [run, ih, product, weightedSuffixSum]
    grind

/-- In the released CNT1 predictor a = alpha + 4 times the distinct
    continuations; c is the count for this byte, and n is the row total. -/
def cntStep (a c n : Rat) : Step := (a / (n+a), c/(n+a))

def skip : Step := (1,0)

theorem no_table_no_update (p : Rat) : run [skip] p = p := by
  simp [skip, run, Rat.add_zero]

/-- The affine step in the code and a normalized weighted read agree. -/
theorem cnt_affine_is_normalized_weighted_read (a c n p : Rat) :
    run [cntStep a c n] p = (a*p+c)/(n+a) := by
  simp only [run, cntStep]
  grind

def oneHot (label obs : Nat) : Rat := if obs == label then 1 else 0

theorem ordered_observations_sum_to_count (xs : List Nat) (label : Nat) :
    (xs.map (oneHot label)).sum = (xs.count label : Rat) := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.map_cons, List.sum_cons, ih, List.count_cons, oneHot]
    split <;> simp_all <;> grind

/-- Attention keeps the matched occurrences (one-hot values with unit
    unnormalized weights) and one virtual prior value with mass a.
    For a>0 its real softmax logits can be 0 and log(a) respectively. -/
def attentionOnMatches (a p : Rat) (label : Nat) (matched : List Nat) : Rat :=
  (a*p + (matched.map (oneHot label)).sum) / (a + (matched.length : Rat))

theorem one_exact_CNT1_stage_is_attention_on_matched_occurrences
    (a p : Rat) (label : Nat) (matched : List Nat) :
    run [cntStep a (matched.count label : Rat) (matched.length : Rat)] p =
      attentionOnMatches a p label matched := by
  rw [cnt_affine_is_normalized_weighted_read]
  simp only [attentionOnMatches, ordered_observations_sum_to_count]
  rw [Rat.add_comm a (matched.length : Rat)]

def lastEight (history : List Nat) : List Nat := (history.reverse.take 8).reverse

/-- Both contexts have eight identical final tokens; only their first token differs. -/
def s0 : List Nat := 0 :: List.replicate 8 2
def s1 : List Nat := 1 :: List.replicate 8 2

theorem suffix_collision : lastEight s0 = lastEight s1 := by decide +kernel

def suffixPredict (fixedTables : List Nat → Rat) (history : List Nat) : Rat :=
  fixedTables (lastEight history)

theorem any_fixed_suffix_predictor_collides (F : List Nat → Rat) :
    suffixPredict F s0 = suffixPredict F s1 := by
  unfold suffixPredict
  rw [suffix_collision]

/-- A causal head at the last position, with all allowed key/query scores
    zero, thus uniform attention. The value is 1 exactly on token 1. -/
def globalHead (history : List Nat) : Rat :=
  ((history.map (oneHot 1)).sum) / (history.length : Rat)

def affineScore (history : List Nat) : Rat := 18 * globalHead history - 1

theorem uniform_head_separates :
    globalHead s0 = 0 ∧ globalHead s1 = 1/9 := by decide +kernel

theorem affine_score_on_witnesses :
    affineScore s0 = -1 ∧ affineScore s1 = 1 := by decide +kernel

/-- Compare the two normalized logits: (0, ±log 3) yields unnormalized
    weights (1,1/3) or (1,3). This function normalizes a given weight. -/
def binaryReadout (expLogit : Rat) : Rat := expLogit / (1 + expLogit)

theorem binary_readout_values :
    binaryReadout (1/3) = 1/4 ∧ binaryReadout 3 = 3/4 := by decide +kernel

/-- TV distance of two binary distributions, parameterized by P(label=1). -/
def binaryTV (p q : Rat) : Rat := Rat.abs (p-q)

theorem witness_TV :
    binaryTV (binaryReadout (1/3)) (binaryReadout 3) = 1/2 := by decide +kernel

theorem tv_minimax (p : Rat) :
    1/4 ≤ max (binaryTV p (1/4)) (binaryTV p (3/4)) := by
  grind [binaryTV, Rat.abs]

theorem every_suffix_predictor_has_a_quarter_worst_case_error
    (F : List Nat → Rat) :
    1/4 ≤ max (binaryTV (suffixPredict F s0) (binaryReadout (1/3)))
              (binaryTV (suffixPredict F s1) (binaryReadout 3)) := by
  rw [← any_fixed_suffix_predictor_collides F,
    binary_readout_values.1, binary_readout_values.2]
  exact tv_minimax (suffixPredict F s0)

theorem lower_bound_is_sharp :
    max (binaryTV (1/2) (binaryReadout (1/3)))
        (binaryTV (1/2) (binaryReadout 3)) = 1/4 := by decide +kernel

/- A general exact formula for any two target Bernoulli probabilities
   falling in one fixed-suffix equivalence class. -/
theorem two_targets_minimax_lower_bound (p a b : Rat) (h : a ≤ b) :
    (b-a)/2 ≤ max (binaryTV p a) (binaryTV p b) := by
  grind [binaryTV, Rat.abs]

theorem two_targets_minimax_attained (a b : Rat) (h : a ≤ b) :
    max (binaryTV ((a+b)/2) a) (binaryTV ((a+b)/2) b) = (b-a)/2 := by
  grind [binaryTV, Rat.abs]

#print axioms two_targets_minimax_lower_bound
#print axioms two_targets_minimax_attained

#print axioms affine_unroll
#print axioms one_exact_CNT1_stage_is_attention_on_matched_occurrences
#print axioms uniform_head_separates
#print axioms affine_score_on_witnesses
#print axioms witness_TV
#print axioms every_suffix_predictor_has_a_quarter_worst_case_error
#print axioms lower_bound_is_sharp
/- Flatten the entire backoff hierarchy as one normalized mixture. A row
   (w,m) keeps fraction w of the prior state and adds fraction 1-w of
   its own empirical probability component m for the selected byte. -/
def mixRun : List Step → Rat → Rat
  | [], p => p
  | (w,m) :: rest, p => mixRun rest (w*p+(1-w)*m)

/-- Prior mass is product rows; these are the masses for each level,
    paired with the associated empirical probability component. -/
def flattenedLevels : List Step → List Step
  | [] => []
  | (w,m) :: rest => ((1-w)*product rest,m) :: flattenedLevels rest

def flatMass : List Step → Rat
  | [] => 0
  | (w,_) :: rest => w + flatMass rest

def flatDot : List Step → Rat
  | [] => 0
  | (w,m) :: rest => w*m + flatDot rest

def flattenedHierarchy (rows : List Step) (p : Rat) : List Step :=
  (product rows,p) :: flattenedLevels rows

theorem flattened_hierarchy_mass_one (rows : List Step) (p : Rat) :
    flatMass (flattenedHierarchy rows p) = 1 := by
  simp only [flattenedHierarchy, flatMass]
  induction rows with
  | nil => simp [product, flattenedLevels, flatMass, Rat.add_zero]
  | cons a rest ih =>
    obtain ⟨w,m⟩ := a
    simp only [product, flattenedLevels, flatMass]
    grind

theorem whole_hierarchy_equals_flattened_dot (rows : List Step) (p : Rat) :
    mixRun rows p = flatDot (flattenedHierarchy rows p) := by
  induction rows generalizing p with
  | nil => simp [mixRun, flattenedHierarchy, product, flattenedLevels, flatDot, Rat.add_zero]
  | cons a rest ih =>
    obtain ⟨w,m⟩ := a
    simp only [mixRun, ih, flattenedHierarchy, product, flattenedLevels, flatDot]
    grind

def normalizedRead (weightedValues : List Step) : Rat :=
  flatDot weightedValues / flatMass weightedValues

theorem whole_hierarchy_equals_one_normalized_read (rows : List Step) (p : Rat) :
    mixRun rows p = normalizedRead (flattenedHierarchy rows p) := by
  rw [normalizedRead, flattened_hierarchy_mass_one, whole_hierarchy_equals_flattened_dot]
  grind

theorem product_nonnegative (rows : List Step)
    (h : ∀ s ∈ rows, 0 ≤ s.1) : 0 ≤ product rows := by
  induction rows with
  | nil => decide +kernel
  | cons a rest ih =>
    obtain ⟨w,m⟩ := a
    simp only [product]
    exact Rat.mul_nonneg (h (w,m) (by simp))
      (ih (fun s hs => h s (by simp [hs])))

theorem flattened_hierarchy_nonnegative (rows : List Step) (p : Rat)
    (h : ∀ s ∈ rows, 0 ≤ s.1 ∧ s.1 ≤ 1) :
    ∀ s ∈ flattenedHierarchy rows p, 0 ≤ s.1 := by
  have levels : ∀ s ∈ flattenedLevels rows, 0 ≤ s.1 := by
    induction rows with
    | nil => simp [flattenedLevels]
    | cons a rest ih =>
      obtain ⟨w,m⟩ := a
      have hrest : ∀ s ∈ rest, 0 ≤ s.1 ∧ s.1 ≤ 1 :=
        fun s hs => h s (by simp [hs])
      intro s hs
      simp only [flattenedLevels, List.mem_cons] at hs
      obtain rfl | hs := hs
      · have hw := (h (w,m) (by simp)).2
        have hprod := product_nonnegative rest (fun s hs => (hrest s hs).1)
        exact Rat.mul_nonneg (by grind) hprod
      · exact ih hrest s hs
  intro s hs
  simp only [flattenedHierarchy, List.mem_cons] at hs
  obtain rfl | hs := hs
  · exact product_nonnegative rows (fun t ht => (h t ht).1)
  · exact levels s hs

theorem smoothing_as_empirical_mixture (a n c p : Rat)
    (hn : n ≠ 0) (hden : n+a ≠ 0) :
    run [cntStep a c n] p =
      mixRun [(a/(n+a), c/n)] p := by
  simp only [run, cntStep, mixRun]
  grind [Rat.div_def, Rat.mul_inv_cancel]

/-- Reverse conversion to an exact fixed-suffix lookup exists precisely
    when the target predictor is constant on each equivalence class.
    The fallback handles suffixes not in the domain. -/
theorem reverse_table_iff_constant_on_projection
    {History Suffix Output : Type} (project : History → Suffix)
    (F : History → Output) (fallback : Output) :
    (∃ table : Suffix → Output, ∀ x, table (project x) = F x) ↔
      (∀ x y, project x = project y → F x = F y) := by
  classical
  constructor
  · rintro ⟨table, ht⟩ x y hxy
    rw [← ht x, ← ht y, hxy]
  · intro h
    refine ⟨fun s => if hs : ∃ x, project x = s then F (Classical.choose hs) else fallback, ?_⟩
    intro x
    have hx : ∃ y, project y = project x := ⟨x,rfl⟩
    change (if hs : ∃ y, project y = project x then F (Classical.choose hs) else fallback) = F x
    rw [dite_eq_left hx]
    exact h (Classical.choose hx) x (Classical.choose_spec hx)

/-- A task-specific similarity index, not an intelligence metric. -/
def similarityOnPair (p0 p1 q0 q1 : Rat) : Rat :=
  100 * (1 - max (binaryTV p0 q0) (binaryTV p1 q1))

theorem index_identical_on_pair (p0 p1 : Rat) :
    similarityOnPair p0 p1 p0 p1 = 100 := by
  grind [similarityOnPair, binaryTV, Rat.abs]

theorem suffix_similarity_at_most_75 (F : List Nat → Rat) :
    similarityOnPair (suffixPredict F s0) (suffixPredict F s1)
      (binaryReadout (1/3)) (binaryReadout 3) ≤ 75 := by
  have h := every_suffix_predictor_has_a_quarter_worst_case_error F
  grind [similarityOnPair]

theorem suffix_similarity_75_attained :
    similarityOnPair (suffixPredict (fun _ => 1/2) s0)
      (suffixPredict (fun _ => 1/2) s1) (binaryReadout (1/3)) (binaryReadout 3)
      = 75 := by decide +kernel

theorem counterexample_not_convertible_to_exact_suffix_table :
    ¬ ∃ table : List Nat → Rat, ∀ x : Bool,
      table (lastEight (if x then s1 else s0)) =
        (if x then binaryReadout 3 else binaryReadout (1/3)) := by
  rintro ⟨tab, ht⟩
  have h1 := ht true
  have h0 := ht false
  simp only [Bool.false_eq_true, ite_false, ite_true] at h0 h1
  rw [← suffix_collision, h0] at h1
  exact (by decide +kernel : binaryReadout (1/3) ≠ binaryReadout 3) h1

theorem pair_index_bounds (p0 p1 q0 q1 : Rat)
    (hp0 : 0 ≤ p0 ∧ p0 ≤ 1) (hp1 : 0 ≤ p1 ∧ p1 ≤ 1)
    (hq0 : 0 ≤ q0 ∧ q0 ≤ 1) (hq1 : 0 ≤ q1 ∧ q1 ≤ 1) :
    0 ≤ similarityOnPair p0 p1 q0 q1 ∧
      similarityOnPair p0 p1 q0 q1 ≤ 100 := by
  grind [similarityOnPair, binaryTV, Rat.abs]

theorem optimal_common_prediction_similarity (p a b : Rat) (h : a ≤ b) :
    similarityOnPair p p a b ≤ 100*(1-(b-a)/2) := by
  have hm := two_targets_minimax_lower_bound p a b h
  grind [similarityOnPair]

theorem optimal_common_prediction_similarity_attained (a b : Rat) (h : a ≤ b) :
    similarityOnPair ((a+b)/2) ((a+b)/2) a b = 100*(1-(b-a)/2) := by
  rw [similarityOnPair, two_targets_minimax_attained a b h]

#print axioms pair_index_bounds
#print axioms optimal_common_prediction_similarity
#print axioms optimal_common_prediction_similarity_attained
#print axioms flattened_hierarchy_mass_one
#print axioms whole_hierarchy_equals_one_normalized_read
#print axioms flattened_hierarchy_nonnegative
#print axioms smoothing_as_empirical_mixture
#print axioms reverse_table_iff_constant_on_projection
#print axioms index_identical_on_pair
#print axioms suffix_similarity_at_most_75
#print axioms suffix_similarity_75_attained
#print axioms counterexample_not_convertible_to_exact_suffix_table

end CountsAttention
