# Verification

The verification ladder in detail: what `helix check` proves, how discharge works, and what stays runtime-checked.

[Back to the README](../README.md)

### Verification is the default, not an opt-in pass

Verification is built into the language and its default toolchain: you do not run a separate checker to get it. `helix run`, `helix bench`, and `helix build` discharge every contract at compile time, print the per-clause rung report, and compile the proven checks out of the program; `helix check` is only the explicit report tool. A function's verified status is part of its identity in tool output — `helix dis` headers, runtime contract-violation notes, and bench tables all state it — and a function with no contracts is labeled `unchecked (no contracts)` plainly wherever it appears.

### Checked, not verified — the honest label

Every function in Helix falls in one of two classes, and the README of any Helix codebase should say which:

| Label | Meaning |
|---|---|
| **verified** (clause VERIFIED and total) | Z3 proved the clause for all inputs satisfying the `requires`; its runtime check is compiled out of both backends (the proof replaces the check). |
| **checked** (has contracts, clause not elided) | The clause is evaluated at runtime on every call. A violation is a precise, attributed runtime error. This is *testing with teeth*, not proof: it says nothing about inputs you did not feed it. |
| **unchecked** (no contracts) | Only the always-on runtime floor applies (bounds, zero-division, overflow, arity, type errors). |

Verification is not an optional pass you have to remember to run: `helix run`, `helix bench`, and `helix build` discharge every contract at compile time and print the per-clause rung report by default. A clause whose verdict is **VERIFIED** and whose runtime evaluation is **total** (cannot raise overflow, index-out-of-bounds, empty `maxof`, domain or type errors) has its runtime check compiled out of the VM and native paths; a VERIFIED clause that is not total keeps its runtime check, because eliding it would also remove the error its evaluation can raise. CHECKED and UNSUPPORTED clauses always keep their runtime checks. The honesty gate asserts, in the same compile, that every elided clause is backed by an actual Z3 `unsat` verdict. A machine-checked statement that the VM implements the evaluator (the exprc-style refinement, stated here only as tests) remains future work.

### What weak contracts let through

`examples/under_contracted.hx` contains a `mean` kernel whose only postcondition is `result >= 0.0` — true of the correct kernel and of several wrong ones. The harness injects three classic bugs into it (wrong accumulator init, skipped last element, flipped loop bound) and asserts that **all three slip through with changed outputs**. Contract strength is a design choice: had the clause been the definition (`result * n == sum(i, 0, n, xs[i])`), all three would be caught. Weaker contracts are not a stylistic variation; they are a different guarantee.

One finding from building the corpus is worth internalizing: `softmax`'s stability trick makes its output *shift-invariant* in the max estimate, so mutations that corrupt the max scan produce the same numbers and there is nothing to catch. The harness documents this and mutates the accumulation/output loops instead; the one max-scan mutation that bites (`<` → `<=`) walks off the end and is caught by the bounds floor.

## Static discharge: VERIFIED / CHECKED / UNSUPPORTED

`helix check <file.hx>` runs a Z3-backed discharge pass over every contract in the module and labels each obligation:

* **VERIFIED** — Z3 returned `unsat` for the negated obligation. No other condition produces this label.
* **CHECKED** — translated faithfully but not proven. Carries a Z3 counterexample, explicitly marked *a solver hint, not a run*: lists are summarized by length, so a hint is not an executable witness.
* **UNSUPPORTED** — outside the fragment, with the reason stated (`exp`/`log`/`sqrt` are transcendental; `%`, strings, `sum` over a symbolic range whose accumulator loop is not walked on some path, …). Unsupported is a fragment boundary, never a failure of the contract.

`--json` emits the same report machine-readably for the obligation-report gate.

### Verification is the compiler's default (V1)

`helix run`, `helix bench`, and `helix build` run the discharge pass at compile time, every time, with no flag:

* The **compile log** prints the per-clause rung report to stderr (VERIFIED / CHECKED / UNSUPPORTED with reasons and line numbers) plus the elision summary: how many clauses were VERIFIED and elided from runtime checks, and how many were kept at runtime.
* **Elision.** A clause is compiled out of the runtime checks (both the evaluator and the VM/native paths) iff its verdict is VERIFIED **and** its runtime evaluation is total. The elision plan is built from the same-compile report, and the honesty gate (`assert_elision_backed`) refuses to run a program if any elision is not backed by an unsat verdict in that report. CHECKED, UNSUPPORTED, and VERIFIED-but-not-total clauses keep their runtime checks.
* **Totality proofs (T1).** The proof obligation for elision is "the clause's runtime evaluation is total **and** the property holds". Totality is proved, not assumed from syntax: every integer arithmetic operation in the clause carries an overflow obligation (the mathematical result must fit in i64 — overflow is modeled as the VM's error, never loose math), every index carries an in-bounds obligation, `maxof` must be non-empty, division must be non-zero, and partial builtins (`exp`/`log`/`sqrt`, `abs(i64::MIN)`) are refused. A `sum(i, 0, n, g(i))` over a symbolic range is total when it is **body-backed** — it matches a counted accumulator loop in the body over the same range, so the clause replays operations the body already executed — and the accumulator types agree (a float summand is float arithmetic; an int summand needs an int body accumulator). List elements are modeled as `Real` but may be ints at runtime, so arithmetic on them carries an overflow obligation unless the module's call sites prove the list is a float list (a parameter is a float list only if every call site passes a float list literal or a list derived from one). Only VERIFIED **and** total clauses are elided; a VERIFIED clause whose totality fails keeps its runtime check and the compile log states the reason (e.g. `x + 1 > x` is VERIFIED but kept: integer overflow possible in clause arithmetic).
* **Elision counts on the examples (T1):** dot 2/2 clauses elided, matmul 4/5 (ensures #2 UNSUPPORTED: nested sum), bsearch 2/3 (ensures #1 CHECKED), relu 2/3 (ensures #2 CHECKED), softmax 1/3 (ensures UNSUPPORTED: `exp` is partial), under_contracted 2/3 (ensures #1 CHECKED) — **13 of 19 clauses elided**, up from 8 of 19 before totality proofs. The definitional clauses that discharge: dot's `result == sum(i, 0, n, a[i] * b[i])`, matmul's `forall(r, 0, n, len(A[r]) == n and len(B[r]) == n)`, bsearch's `forall(i, 0, len(a) - 1, a[i] <= a[i + 1])` and `result >= 0 implies (result < len(a) and a[result] == t)`, under_contracted's `forall(i, 0, n, xs[i] >= 0.0)`.
* **`helix build <file.hx> [-o out]`** compiles the module with the discharge plan, prints the compile log plus a one-line build summary (functions, instructions, clauses elided vs kept), and writes a **native executable** (C1). The executable embeds the Helix runtime (VM + Cranelift native codegen) and the program source; at startup the eligible functions are compiled to native code and the rest run in the embedded VM, with contracts checked at call boundaries. The build output labels the native/VM split per function (`native functions: ...`, `VM functions: ...`). This is a native binary that runs the program end to end, not a whole-program AOT compiler: the module chunk and non-eligible functions still execute in the embedded VM. Acceptance test: all seven examples build to native executables whose output is byte-identical to `helix run` (the evaluator).
* **`helix check`** stays as the explicit report tool for humans (table or `--json`).

### How discharge works

* **Ensures, module level.** The function body is walked symbolically: straight-line code, per-path `if`/`else` (with a sound havoc-join when several paths continue), and while loops in three regimes — exact unrolling when the trip count is concrete, a counting-loop summary (trip count `max(0, bound − start)`; list lengths tracked, contents havocked), and a full havoc otherwise. Counted accumulator loops of the form `acc = acc + g(i); i = i + 1` get an uninterpreted partial-sum function Σ with `Σ(0) = 0`; a definitional clause like `result == sum(i, 0, n, a[i] * b[i])` maps to the *same* Σ, so the obligation becomes an identity and discharges exactly. Translated `requires` clauses are assumed, as modular semantics allows.
* **Call sites.** Every call of a module function is checked against the callee's `requires` under the caller's argument terms — with exact facts for literal arguments (a literal list carries its exact contents into array theory). At call sites whose arguments are concrete, the body is **unrolled** (bounded, 64 iterations, step-capped) and the `ensures` clauses are discharged for those arguments; those labels are printed as `VERIFIED(bounded)` — verified for *these* arguments by bounded model checking, not a symbolic theorem.
* **Requires at module level** aggregate their call-site verdicts: all sites verified ⇒ VERIFIED; any site unsupported ⇒ UNSUPPORTED; any site checked ⇒ CHECKED; no call sites ⇒ CHECKED "no call sites in module; runtime-checked". Each function's `requires` conjunction is also checked for satisfiability so dead contracts are visible.

### List comprehensions in contracts (G1)

`len([x for x in xs if c])` in a contract is translated where the body witnesses the count:

* **Against a counting loop.** `while i < n: if xs[i] > 0.0: c = c + 1; i = i + 1` gets the conditional-accumulator summary `c = c0 + Σ(trip)` with summand `ite(xs[i] > 0.0, 1, 0)`; `len([x for x in xs if x > 0.0])` maps to the same Σ applied to `len(xs)`, so `@ensures(result == len([x for x in xs if x > 0.0]))` is an identity in Σ and VERIFIED. `len([x for x in xs])` is `len(xs)`, and the constant-1 summand has the closed form `Σ(trip) = trip`, so a counted loop `c = c + 1` discharges it too.
* **Against the comprehension itself.** A body that returns a comprehension (`return [x for x in xs if x > 0.0]`) is the counting loop: the result is a symbolic list whose length is the count term, and a later `len([x for x in xs if x > 0.0])` in the ensures finds the same Σ entry and maps to the same term. `return [x for x in xs]` is a copy with the iterable's length and elements.
* **Honest boundary.** A body that does not witness the count (`return xs` against a filtered-comprehension length, or a comprehension with a different filter) stays UNSUPPORTED at the function level and CHECKED with a counterexample at concrete call sites; element claims (`result == [x for x in xs if c]`) stay UNSUPPORTED because the elements of a filtered comprehension are uninterpreted. Tests: `crates/helix-check/tests/comprehensions.rs` (4 tests: counting-loop discharge, comprehension-return discharge, symbolic-length call site, wrong-claim honesty), `native_calls::comprehension_functions_compile_and_match_evaluator`, and three new differential-corpus programs.

### The corpus, honestly

| kernel | requires | ensures (module level) | driver call sites (bounded) |
|---|---|---|---|
| dot | #1 VERIFIED | #1 VERIFIED — the definitional sum, via the Σ encoding | requires VERIFIED; ensures VERIFIED |
| matmul | #1–#3 VERIFIED | #1 VERIFIED (length through the append loop); #2 UNSUPPORTED (its sum's accumulator is nested inside a summarized loop) | requires all VERIFIED; ensures both VERIFIED — the full definitional postcondition holds at the concrete call |
| softmax | #1 VERIFIED | #1–#2 UNSUPPORTED (`exp` is transcendental) | requires VERIFIED; ensures UNSUPPORTED |
| relu | #1 VERIFIED | #1 VERIFIED (length); #2 CHECKED (contents havocked after the loop; hint counterexample shown) | requires VERIFIED; ensures both VERIFIED |
| bsearch | #1 VERIFIED (sortedness enumerated at the concrete sites) | #1 CHECKED (absence needs more than the fragment); #2 VERIFIED (the hit postcondition, from the return-path conditions) | requires VERIFIED; hit targets VERIFIED, absent targets CHECKED |
| mean (deliberately under-contracted) | #1–#2 VERIFIED | #1 CHECKED | requires VERIFIED; ensures VERIFIED — the weak contract verifies on the weak driver input, exactly as designed |

Read the table as the ladder it is: length and shape properties verify; definitional scalar postconditions verify (dot fully, matmul at concrete sizes); loop-content postconditions verify only under bounded unrolling; transcendental and absence arguments stay runtime-checked. Nothing is claimed beyond the solver run that backs it.
