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

## R2 — bounds-elision soundness (`BoundsElision.lean`)

The Z3 gate (V2) elides the native bounds guard at an index site when the
discharge proves `0 ≤ i ∧ i < len(a)` under the function's `requires`
facts and the path condition at the site. `BoundsElision.lean` states and
proves the formal counterpart for the modeled fragment, with no `sorry`:

* `indexOp` — a compiled list-indexing operation (`none` when out of
  bounds, `some v` when in bounds).
* `requiresFacts` / `dischargedAt` — the requires facts (`len(a) = n`,
  `n ≥ 0`) and the index site's obligation under the path condition
  (`0 ≤ i`, `i < n`).
* `bounds_obligation_discharged` — under the requires facts and the path
  condition, the index is in bounds.
* `compiledSumGo_in_bounds` / `bounds_elision_sound` — for a counted loop
  `while i < n: acc = acc + a[i]; i = i + 1` with the bounds guard
  elided at the index site, every indexing operation in the compiled form
  is in bounds for any input satisfying the contracts: the compiled loop
  returns `some s`, never `none`.

Scope (declared): integer lists, a counted loop, one index site. The Z3
gate covers the general case (arbitrary expressions, 2-D lists, `forall`
quantifiers); the theorem is the formal counterpart of the gate for the
modeled fragment, not a replacement for it. THREAT_MODEL hole 12 cites
both.

Build: `lake build` (or `lake env lean Refinement.lean` for a fast
single-file check).

## N1–N3 — remote-run control flow (`RemoteGate.lean`)

A model of the `helix run --on nodus` driver (`crates/helix-cli/src/remote.rs`):
the order of Nodus API calls and the kill bookkeeping. Proved, with no `sorry`:

* `gate_refusal_sends_nothing` / `gate_refusal_never_creates` — N1: when
  the local gate refuses, the driver makes no API call, so no sandbox is
  created or billed.
* `created_then_killed`, `kill_is_last`, `at_most_one_kill`,
  `failed_create_ends` — N2: whichever step fails and wherever a Ctrl-C
  lands, a created sandbox gets exactly one kill and nothing after it,
  unless `--keep` was given without a Ctrl-C.
* `shared_kill_once` — N3: any interleaving of kill attempts by the worker
  thread, the Ctrl-C path and the panic path sends exactly one
  `sandbox.kill` once the sandbox ID is known.

Scope (declared): a separate model, not extracted from the Rust;
[docs/remote.md](../../docs/remote.md) maps each definition to the Rust it
models. HTTP, SDK retries, the runner script, SIGKILL of the client and a
kill the API rejects are outside it. `#print axioms` on each theorem
lists only `propext` (plus `Classical.choice` and `Quot.sound` for
`at_most_one_kill`).
