import Lean

set_option warningAsError true
namespace CountsQuadratic

/-- Local quadratic change in log loss: g is the sum of relative probability
deltas and c is the sum of their squares. -/
def Q (g c t : Rat) : Rat := -(g*t) + c*t*t/2

/-- Completing the square is exact over rational inputs. It describes the
local quadratic surrogate, not the original logarithmic loss at finite steps. -/
theorem exact_gap (g c t : Rat) (hc : c ≠ 0) :
    Q g c t - Q g c (g/c) = (c/2)*(t-g/c)*(t-g/c) := by
  have hh : (g / c) * c = g := Rat.div_mul_cancel hc
  simp only [Q]
  grind [Rat.div_def, Rat.mul_inv_cancel]

theorem exact_gap_from_initial (g c w0 w : Rat) (hc : c ≠ 0) :
    Q g c (w-w0) - Q g c (g/c) =
      (c/2)*(w-(w0+g/c))*(w-(w0+g/c)) := by
  rw [exact_gap g c (w-w0) hc]
  grind

theorem degenerate_no_evidence (w : Rat) : Q 0 0 w = 0 := by
  grind [Q]

example : Q 2 8 (1/4) = -1/4 := by
  decide +kernel

#print axioms exact_gap
#print axioms exact_gap_from_initial
#print axioms degenerate_no_evidence

end CountsQuadratic
