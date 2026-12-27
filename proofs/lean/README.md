# Lean refinement proofs (stage 3)

Machine-checked verification that the Helix VM honors the fragment
evaluator, built with Lean 4 (no Mathlib; `lakefile.toml`, toolchain
v4.37.1).

## What is proved

`Refinement.lean` defines the fragment's evaluator (`evalS`) and a
compiler (`compileS`) to flat bytecode executed by a code-carrying stack
machine (`run`), then proves, with no `sorry`:

* `evalE_lem` / `compileB_lem` — compiled expression/condition code
  consumes exactly its own length in instructions and pushes exactly the
  evaluated value (conditions push the C-style encoding `1`/`0`).
* `compile_exact` — a compiled statement run inside an arbitrary code
  context consumes at most `lenS s` instructions and lands on the
  continuation with the evaluated state and a balanced operand stack.
* `vm_refines_eval` — at the exact budget `lenS s`, the compiled program
  halts with exactly the evaluator's state.
* `vm_refines_eval_bounded` — any instruction budget ≥ `lenS s` gives the
  same result (the excess fuel is simply unused).

`MutantCheck.lean` is the differential milestone: the mutant compiler
`compileEmut` emits `.sub` where the real compiler emits `.add`, and
`mutant_breaks_refinement` shows the mutant machine computes `-1` on the
witness program `1 + 2` where the evaluator computes `3` — the injected
bug is caught by the same machinery that certifies the real compiler.
`good_stack` is the positive control.

Check axiom dependencies (expect only `propext`, `Classical.choice`,
`Quot.sound`, never `sorryAx`) with `lake env lean` on a file containing
`import Refinement` plus `#print axioms vm_refines_eval_bounded`.

## Declared scope boundary (read this before citing the theorem)

The machine-checked refinement covers the **loop-free** fragment:
`skip`, assignment, sequencing, and `if/else` over integer expressions
and `<`/`=` conditions. **Bounded loops are not machine-checked.** The
design intent (unroll a bounded `while` to its syntactic bound, or model
back-edges with a loop-fuel machine) is sketched in the design study, but
the Lean development above does not include it; the statement
`vm_refines_eval_bounded` says nothing about programs containing loops.
Helix's runtime-checked loop bounds are the pragmatic counterpart of this
gap and are enforced outside this proof.

Build: `lake build` (or `lake env lean Refinement.lean` for a fast
single-file check).
