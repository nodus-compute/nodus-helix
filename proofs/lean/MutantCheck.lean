import Refinement

/-!
# Mutant check: the refinement theorem catches an injected compiler bug

This is the differential milestone of the Lean work package: prove that
the machine-checked refinement is not vacuous by showing that a
deliberately broken compiler is *caught* by it.

The mutant `compileEmut` emits `.sub` where the correct compiler emits
`.add`. On the witness program `1 + 2` the correct machine computes the
evaluator's answer `3`, while the mutant machine computes `-1`. A
development that claimed `run (compileEmut e) fuel [] σ = ([], [], evalE e σ)`
for this program would be false, so any proof of it cannot exist: the
mutant is refuted by the same machinery that certifies the real compiler.
-/

/-- The mutant compiler: emits `.sub` where the correct compiler emits
`.add`. -/
def compileEmut : Expr → Prog
  | .const n => [.push n]
  | .var x => [.load x]
  | .add a b => compileEmut a ++ compileEmut b ++ [.sub]
  | .sub a b => compileEmut a ++ compileEmut b ++ [.sub]
  | .mul a b => compileEmut a ++ compileEmut b ++ [.mul]

/-- Positive control: the real compiler's machine computes the
evaluator's answer on the witness program. -/
theorem good_stack :
    (run (compileE (.add (.const 1) (.const 2))) 10 [] (fun _ => 0)).2.1 = [3] := rfl

/-- The mutant's machine computes `-1` on the same program. -/
theorem mutant_stack :
    (run (compileEmut (.add (.const 1) (.const 2))) 10 [] (fun _ => 0)).2.1 = [-1] := rfl

/-- The evaluator's answer for the witness program. -/
theorem eval_witness : evalE (.add (.const 1) (.const 2)) (fun _ => 0) = 3 := rfl

/-- The mutant breaks the refinement on the witness program: the mutant
machine's final stack `[-1]` differs from the evaluator's answer `[3]`,
so the differential check catches the injected `.add → .sub` bug. -/
theorem mutant_breaks_refinement :
    (run (compileEmut (.add (.const 1) (.const 2))) 10 [] (fun _ => 0)).2.1
      ≠ [evalE (.add (.const 1) (.const 2)) (fun _ => 0)] := by
  rw [eval_witness, mutant_stack]
  decide
