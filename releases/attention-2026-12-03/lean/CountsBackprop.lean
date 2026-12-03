import Lean

namespace CountsBackprop

def norm (count mass : Rat) : Rat := count/mass
def squaredLoss (p y : Rat) : Rat := (p-y)*(p-y)/2

/-- Exact polynomial remainder. In one probability coordinate the linear
    coefficient, and hence the derivative, is p-y. -/
theorem squared_loss_finite_difference (p y h : Rat) :
    squaredLoss (p+h) y - squaredLoss p y = (p-y)*h+h*h/2 := by
  grind [squaredLoss]

theorem squared_loss_difference_quotient (p y h : Rat) (hne : h ≠ 0) :
    (squaredLoss (p+h) y - squaredLoss p y)/h = p-y+h/2 := by
  rw [squared_loss_finite_difference]
  grind [Rat.div_def, Rat.mul_inv_cancel]

/-- A normalized count update, holding the prior mass and shape fixed,
    is a gradient step in probability coordinates with rate 1/(N+1). -/
theorem count_increment_is_probability_gradient_step
    (c N y : Rat) (hN : N ≠ 0) (hplus : N+1 ≠ 0) :
    norm (c+y) (N+1) =
      norm c N - (1/(N+1))*(norm c N-y) := by
  have hcn : norm c N * N = c := Rat.div_mul_cancel hN
  simp only [norm] at *
  grind [Rat.div_def, Rat.mul_inv_cancel]

/-- The released CNT1 row at fixed depth: current count c, total count T,
    added mass a, and lower-order probability q for the same symbol. -/
def smoothed (c T a q : Rat) : Rat := (c+a*q)/(T+a)

/-- When a changes by delta and the lower-order probability changes to q',
    the exact numerator contains both correction terms. -/
theorem changing_support_and_prior_correction
    (c T a q y delta q' : Rat)
    (hD : T+a ≠ 0) (hD' : T+1+(a+delta) ≠ 0) :
    smoothed (c+y) (T+1) (a+delta) q' =
      smoothed c T a q +
      (y-smoothed c T a q + a*(q'-q) + delta*(q'-smoothed c T a q)) /
        (T+1+a+delta) := by
  have hOld : smoothed c T a q * (T+a) = c+a*q := Rat.div_mul_cancel hD
  have hD'' : T+1+a+delta ≠ 0 := by grind
  suffices H :
    (c+y+(a+delta)*q')/(T+1+(a+delta)) =
      smoothed c T a q +
      (y-smoothed c T a q + a*(q'-q) + delta*(q'-smoothed c T a q)) /
        (T+1+a+delta) by
    simpa only [smoothed] using H
  have hden : T+1+(a+delta) = T+1+a+delta := by grind
  rw [hden]
  grind [Rat.div_def, Rat.mul_inv_cancel]

def linearRead (w : Rat) : Rat := (1+w)/2

/-- Backpropagating through an affine reparametrization instead of
    treating probability as an independent parameter changes the
    linear coefficient to (linearRead w-y)/2. -/
theorem affine_reparametrized_loss_difference (w y h : Rat) :
    squaredLoss (linearRead (w+h)) y - squaredLoss (linearRead w) y =
      ((linearRead w-y)/2)*h + h*h/8 := by
  grind [squaredLoss, linearRead]

/-- Both start at p=1/2, observe y=1, and use learning rate 1/3.
    Backpropagation in the weight w leads to p=13/24, not p=2/3. -/
theorem chain_rule_update_differs_even_for_linear_readout :
    norm (1+1) (2+1) = 2/3 ∧
    linearRead (0-(1/3)*((linearRead 0-1)/2)) = 13/24 ∧
    (2/3 : Rat) ≠ 13/24 := by decide +kernel

/-- Softmax Jacobian expressed as a function of its output probabilities.
    This is numerical verification of the rational Jacobian entries and
    their contraction below, not formal differentiation of exp. -/
def logitJac (pi pj : Rat) (same : Bool) : Rat :=
    pi * ((if same then 1 else 0)-pj)

def symmetricLogitGradient (isSecond : Bool) : Rat :=
  (1/2 : Rat) * logitJac (1/2) (1/2) (!isSecond) +
  (1/2 - 1 : Rat) * logitJac (1/2) (1/2) isSecond

theorem two_logit_chain_rule_values :
    symmetricLogitGradient false = 1/4 ∧
    symmetricLogitGradient true = -1/4 ∧
    (0-(1/3)*symmetricLogitGradient true) -
      (0-(1/3)*symmetricLogitGradient false) = 1/6 := by decide +kernel

#print axioms squared_loss_finite_difference
#print axioms squared_loss_difference_quotient
#print axioms count_increment_is_probability_gradient_step
#print axioms changing_support_and_prior_correction
#print axioms affine_reparametrized_loss_difference
#print axioms chain_rule_update_differs_even_for_linear_readout
#print axioms two_logit_chain_rule_values
end CountsBackprop
