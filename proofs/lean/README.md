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
* **R1 — bounded loops.** `Stmt.whileLoop c body bound` runs `body` at
  most `bound` times, checking the condition before each iteration
  (`evalWhile`). The compiler unrolls the bound: `bound` copies of
  `cond; jmpIfFalse exit; body`, with the exit offset skipping the body
  and the remaining unrolled iterations. `compile_exact` proves the
  loop case by induction on the bound (each iteration consumes
  `lenB c + 1 + used_body` instructions; the final failing condition
  consumes `lenB c + 1`), `while_lenS` states the exact budget
  `bound * (lenB c + 1 + lenS body)`, and `vm_refines_eval_while` is the
  corollary at that exact budget. `while_witness_eval` /
  `while_witness_run` are a concrete witness (`while i < 3: x += 1;
  i += 1` gives `x = 3`).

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

The machine-checked refinement covers the **integer fragment with
bounded loops**: `skip`, assignment, sequencing, `if/else`, and
`whileLoop` (a `while` with a syntactic trip-count bound) over integer
expressions and `<`/`=` conditions. The loop proof is by induction on
the bound over the unrolled compilation; it does not model a back-edge
machine, and it does not cover loops whose bound is not a static Nat.
Still outside: floats, lists, builtins, contracts, and the real VM's
bytecode (the Lean compiler is a model of the fragment, not the VM's
compiler). Helix's runtime-checked loop bounds remain the pragmatic
counterpart for the full language.

Build: `lake build` (or `lake env lean Refinement.lean` for a fast
single-file check).
