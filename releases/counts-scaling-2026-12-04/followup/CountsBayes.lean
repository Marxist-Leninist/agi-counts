import Lean

set_option warningAsError true

namespace CountsBayes

structure Evidence where
  hier : Rat
  flat : Rat

def posterior (h f : Rat) : Rat := h / (h + f)

def odds (h f : Rat) : Rat := h / f

/-- For nonzero summed mass, the two expert weights sum exactly to one. -/
theorem normalized (h f : Rat) (hne : h + f ≠ 0) :
    posterior h f + posterior f h = 1 := by
  have ha : f + h = h + f := Rat.add_comm f h
  simp only [posterior, ha, Rat.div_def]
  grind [Rat.mul_inv_cancel]

/-- One application of Bayes multiplies odds by the observation likelihood ratio. -/
theorem odds_step (h f a b : Rat) (hf : f ≠ 0) (hb : b ≠ 0)
    (hfb : f * b ≠ 0) :
    odds (h * a) (f * b) = odds h f * odds a b := by
  have h1 : (f * b) * (f * b)⁻¹ = 1 := Rat.mul_inv_cancel _ hfb
  have h2 : f * f⁻¹ = 1 := Rat.mul_inv_cancel _ hf
  have h3 : b * b⁻¹ = 1 := Rat.mul_inv_cancel _ hb
  simp only [odds, Rat.div_def]
  grind

def product (xs : List Evidence) : Evidence :=
  match xs with
  | [] => ⟨1, 1⟩
  | e :: tail => let z := product tail; ⟨e.hier * z.hier, e.flat * z.flat⟩

def foldMass (h f : Rat) (xs : List Evidence) : Evidence :=
  match xs with
  | [] => ⟨h, f⟩
  | e :: tail => foldMass (h * e.hier) (f * e.flat) tail

/-- A finite sequence of updates is represented by two product totals, with no
intermediate normalization needed. This is the closed form of the recurrence. -/
theorem finite_mass (xs : List Evidence) (h f : Rat) :
    foldMass h f xs = ⟨h * (product xs).hier, f * (product xs).flat⟩ := by
  induction xs generalizing h f with
  | nil => grind [foldMass, product]
  | cons e tail ih =>
    simp only [foldMass, product, ih, Rat.mul_assoc]

/-- Convert the finite product totals into the hierarchical-expert weight. -/
theorem finite_posterior (xs : List Evidence) (h f : Rat) :
    posterior (foldMass h f xs).hier (foldMass h f xs).flat =
      (h * (product xs).hier) /
        (h * (product xs).hier + f * (product xs).flat) := by
  simp only [finite_mass, posterior]

/-- Predictions from normalized experts are still normalized under mixing.
The equality is stated using summed mass to apply to any finite vocabulary. -/
theorem mixture_mass (w mHier mFlat : Rat)
    (h : mHier = 1) (f : mFlat = 1) :
    w * mHier + (1 - w) * mFlat = 1 := by
  grind

/-- Check an exact finite example, not a floating point approximation. -/
example : posterior (foldMass 1 1 [⟨3/4, 1/4⟩, ⟨2/3, 1/3⟩]).hier
                    (foldMass 1 1 [⟨3/4, 1/4⟩, ⟨2/3, 1/3⟩]).flat = 6/7 := by
  decide +kernel

#print axioms normalized
#print axioms odds_step
#print axioms finite_mass
#print axioms finite_posterior
#print axioms mixture_mass

end CountsBayes
