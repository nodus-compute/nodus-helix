# Typed counted loops (Wave N)

Helix's native backend compiles eligible functions with Cranelift. By
default the bytecode instructions are emitted one by one over the boxed
`Value` representation (64-bit NaN-boxed words, runtime helpers for
indexing, guards around every operation). The **typed counted-loop
lowering** replaces that per-instruction path for a whole loop at a time:
a counted `while` loop whose slots have static types `f64` / `i64` /
`bool` is compiled straight to machine code, with the induction variable
and the bound in registers, container slots resolved to raw pointers and
lengths once at loop entry, element access as raw pointer arithmetic, and
every value kept unboxed for the whole loop.

This is the general version of the raw-buffer kernel helpers (relu,
matmul, softmax, elementwise): instead of pattern-matching a fixed set of
kernel shapes, the lowering reads the loop from the AST and compiles
arbitrary supported bodies — multiple statements, `if` / `elif` / `else`,
nested counted loops, two-level row indexing, `exp` / `sqrt` — with no
per-iteration boxing.

## What is lowered

A loop at a `while` header is lowered when:

* the condition is `NAME < NAME` or `NAME <= NAME` and both slots are
  `i64` (the induction variable and the bound);
* the body's last statement is `i = i + 1` for the induction variable,
  and neither the induction variable nor the bound is written anywhere
  else in the body;
* every slot the loop uses resolves to one of these static kinds:
  * **F64** — a double; arithmetic `+ - * /`, comparisons, `neg`;
  * **I64** — an immediate int; arithmetic `+ - *` (overflow-checked),
    comparisons, `neg`;
  * **Bool** — `True` / `False`; `not`, `and`, `or`, `==`, `!=`;
  * **flat container** — a list or dense array read as `a[i]` and written
    as `out[i] = v` (element type `f64`);
  * **rows container** — a list of rows read as `A[r][k]` (a list of
    lists or arrays);
* every expression and statement in the body is inside that fragment.
  Integer literals in exact `f64` operand positions promote (`acc + 1`),
  but assignments are strictly typed (`acc = 0` into an `f64` slot is not
  lowered); `exp` and `sqrt` are the supported builtins.

Anything else leaves the loop on today's paths, honestly labelled: calls
to user functions, other builtins (`len`, `min`, `max`, `abs`, `zeros`,
`print`), list allocation or concatenation inside the loop (the outer
`result = result + [row]` loop of `matmul` stays generic while its inner
`c` and `k` loops lower), floor division / modulo, `int / int` division,
mixed `int`/`float` arithmetic without an exact literal, `str`/`None`,
`return` inside a loop, a loop-varying non-induction index with a
non-invariant base (keeps a per-access check), and a loop whose
induction variable is written inside the body.

## Entry guards and bail-out

The lowering is speculative, like the rest of the native path. At loop
entry, before any iteration, it checks once:

* every scalar slot's runtime value has its static type (double, immediate
  int, or bool); a slot that is definitely assigned before any read inside
  the body (e.g. `cell = 0.0` at the top of a loop) is **fresh** and needs
  no guard;
* every container slot holds an unborrowed list (tag 1) or dense array
  (tag 3), and its raw pointer and length are loaded into registers.

Inside the loop, guards are emitted only where the typed path can fail:
a bounds check at a non-hoisted site, a float check on a list element (a
list element is a `Value` word; an int/string/bool/None/handle element
bails so the VM's coercion and type errors stay authoritative), division
by a zero double, integer overflow (`sadd_overflow` / `ssub_overflow` /
`smul_overflow`), an integer result outside the immediate-int range at
exit, and an `exp` overflow / `sqrt` domain error.

Any guard failure jumps to the function's fallback block: the native
frame drops its owned values and returns `FALLBACK`, and the VM re-runs
the function body, producing the exact result, error text and span. This
is safe because eligible functions never mutate a container that existed
before the call (the same freshness gate the helpers rely on), so a bail
at any point — even after writing some elements of a fresh output — has
no observable side effect.

## Bounds policy

Each index site falls into one of three classes, and the compile log
reports the counts:

* **Discharged by proof** — the site's index expression span is in the
  same-compile Z3 bounds elision plan (`proto.bounds_elided`, produced by
  the `@requires` discharge and checked by `assert_bounds_backed`): no
  runtime check is emitted at all.
* **Hoisted at entry** — the index is the induction variable (the loop
  proves `i0 <= i < bound`, so `i0 >= 0` and `bound <= len` are checked
  once at loop entry), or the index is loop-invariant and the base is
  invariant (checked once against the length). Index stores (`out[i] = v`)
  are not index sites in the bounds report, so they are always hoisted or
  checked per access.
* **Per-access** — anything else (e.g. `B[k][c]` where the row varies
  with `k`) keeps a two-compare bounds check inside the loop.

## Registers, unrolling, and exit

The induction variable and the bound are Cranelift variables (registers);
every scalar slot the loop uses lives in a register for the duration of
the loop and is written back — boxed as a double / immediate int / bool —
only at the loop exit, and only for slots the loop modified. A loop that
runs zero times jumps straight past the exit block, so it writes nothing.

A loop body without a nested loop is unrolled: 8 copies for straight-line
bodies, 4 when the body contains an `if`, with a scalar epilogue loop for
the remainder (`i < n - 7` / `i < n - 3` for the main loop). Each copy runs
the body with `i = ib + k` in order, and the epilogue finishes the tail,
so the sequence of operations and every rounding step is unchanged. The
`<=` form and loops with nested loops are not unrolled.

The step budget is not ticked per iteration in a lowered loop (the same
as the whole-loop kernel helpers): a counted loop terminates, and the
budget's safety net is for non-terminating loops on the generic paths.

## Labels and switches

`HELIX_NATIVE_DEBUG=1` prints, per lowered loop:

```text
native: counted loop at 12 lowered (8 typed slots; bounds: 4 discharged by proof, 1 hoisted at entry, 0 per-access)
```

and a per-function summary:

```text
native: matmul counted loops lowered = 1 (bounds: 4 discharged by proof, 1 hoisted at entry, 0 per-access)
```

The discharged count is tied to the same-compile verdicts: with
`@requires(len(a) == n and len(b) == n and n >= 0)` the verify report says
`bounds: 2 of 2 index sites discharged` and the label says `2 discharged
by proof`; without contracts it says `0 discharged by proof, 2 hoisted at
entry`. The CLI test `crates/helix-cli/tests/typed_loops.rs` asserts both
directions on the dot and matmul kernels, plus four-way byte identity
(evaluator / typed native / boxed native / VM) on every accepted shape
and bail boundary.

* `HELIX_NO_TYPED_LOOPS=1` disables the lowering (the boxed native loop
  runs instead; used for paired A/B and the scalar comparison).
* `HELIX_NO_NATIVE=1` disables the whole native path (VM only).

## What this does not claim

* No vectorization: the typed path is exact scalar `f64`/`i64` code (the
  opt-in tolerance-gated SIMD paths are separate and unchanged). The
  default array dot stays bit-identical to the VM; the vectorized cells
  remain behind `HELIX_SIMD_REASSOC=1` / `HELIX_VEC_EXP=1`.
* Lists must hold floats for element access to stay on the typed path;
  int lists bail to the VM (which does the coercion exactly).
* `f64` arithmetic follows IEEE semantics with the same NaN handling as
  the boxed path; NaN results are canonicalized when they are boxed or
  stored into a list, so a negative-NaN bit pattern can never be mistaken
  for a handle.
* The lowering does not change the eligibility rules of the native path:
  functions with contracts are still compiled natively at the body level
  and called at the contract-checked boundary, and callees with contracts
  still stay on the VM.
