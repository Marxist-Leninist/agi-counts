import Lean

namespace CountsVsBackprop

def halfSquared (p y : Rat) : Rat := (p-y)*(p-y)/2

def probabilityStep (η p y : Rat) : Rat := p-η*(p-y)
def affineRead (w : Rat) : Rat := (1+w)/2
def affineGradient (w y : Rat) : Rat := (affineRead w-y)/2
def weightStep (η w y : Rat) : Rat := w-η*affineGradient w y

/-- Exact linear coefficient of the loss under an affine weight change,
    so the weight update really does use the chain-rule derivative. -/
theorem affine_gradient_identity (w y h : Rat) :
    halfSquared (affineRead (w+h)) y - halfSquared (affineRead w) y =
      affineGradient w y*h + h*h/8 := by
  grind [halfSquared, affineRead, affineGradient]

/-- For this factor-of-two affine coordinate change, a factor-of-four
    weight LR correction exactly matches probability-space GD. -/
theorem matched_effective_updates_agree (η w y : Rat) :
    affineRead (weightStep (4*η) w y) = probabilityStep η (affineRead w) y := by
  grind [affineRead, affineGradient, weightStep, probabilityStep]

def countRowA : Rat := (1+1)/(2+1)
def sameLRWeightRowA : Rat := affineRead (weightStep (1/3) 0 1)

theorem local_before_and_after_losses :
    halfSquared (1/2) 1 = 1/8 ∧
    countRowA = 2/3 ∧ sameLRWeightRowA = 13/24 ∧
    halfSquared countRowA 1 = 1/18 ∧
    halfSquared sameLRWeightRowA 1 = 121/1152 ∧
    halfSquared countRowA 1 < halfSquared sameLRWeightRowA 1 ∧
    halfSquared sameLRWeightRowA 1 < halfSquared (1/2) 1 := by decide +kernel

inductive Context where
  | A | B
  deriving DecidableEq

def before (_ : Context) : Rat := 1/2

/-- Two independent categorical rows with no shared smoothing or retrieval;
    updating A leaves B untouched. -/
def afterCounts (c : Context) : Rat :=
  match c with
  | .A => countRowA
  | .B => before .B

/-- Both contexts share one affine feature. Learning from A changes the
    output on B as well. The rate is matched to the effective Counts step. -/
def afterShared (_ : Context) : Rat := affineRead (weightStep (4/3) 0 1)

theorem matched_arms_tie_on_the_observed_context :
    afterCounts .A = afterShared .A ∧ afterShared .A = 2/3 := by decide +kernel

theorem correlated_held_out_context_favors_shared_weight :
    afterCounts .B = 1/2 ∧ afterShared .B = 2/3 ∧
    halfSquared (afterShared .B) 1 = 1/18 ∧
    halfSquared (afterCounts .B) 1 = 1/8 ∧
    halfSquared (afterShared .B) 1 < halfSquared (afterCounts .B) 1 := by decide +kernel

theorem contradictory_held_out_context_favors_counts :
    halfSquared (afterCounts .B) 0 = 1/8 ∧
    halfSquared (afterShared .B) 0 = 2/9 ∧
    halfSquared (afterCounts .B) 0 < halfSquared (afterShared .B) 0 := by decide +kernel

/-- Mean loss if fraction r of the held-out B cases have positive labels. -/
def meanHeldOut (r p : Rat) : Rat :=
    r*halfSquared p 1 + (1-r)*halfSquared p 0

theorem held_out_loss_gap_exact (r : Rat) :
    meanHeldOut r (afterCounts .B) - meanHeldOut r (afterShared .B) = (12*r-7)/72 := by
  have hC : afterCounts .B = 1/2 := by decide +kernel
  have hS : afterShared .B = 2/3 := by decide +kernel
  rw [hC,hS]
  grind [meanHeldOut, halfSquared]

theorem held_out_win_threshold (r : Rat) :
    meanHeldOut r (afterShared .B) < meanHeldOut r (afterCounts .B) ↔ 7/12 < r := by
  have h := held_out_loss_gap_exact r
  grind

#print axioms affine_gradient_identity
#print axioms matched_effective_updates_agree
#print axioms local_before_and_after_losses
#print axioms matched_arms_tie_on_the_observed_context
#print axioms correlated_held_out_context_favors_shared_weight
#print axioms contradictory_held_out_context_favors_counts
#print axioms held_out_loss_gap_exact
#print axioms held_out_win_threshold
end CountsVsBackprop
