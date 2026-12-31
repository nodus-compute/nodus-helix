# THREAT_MODEL.md — what Helix trusts, checks, and proves

This document states the trust base explicitly, enumerates the holes,
and keeps proven / checked / trusted separate. Every verification claim in the README is meant to be traceable
to a line here. If a claim and this document disagree, this document wins
and the claim is a bug.

## The label vocabulary (L0–L4)

Every artifact and every claim carries one of these labels. A claim
without a label is treated as L0.

| label | meaning | what backs it |
|---|---|---|
| **L0 unverified** | no claim attached | nothing — the default |
| **L1 runtime-checked** | enforced on every execution | the runtime contract machinery, exercised on every run and by the mutation harness |
| **L2 statically discharged** | a solver settled the obligation, or said why it could not | Z3 `unsat` (**VERIFIED** only from an actual unsat), a translated-but-unproven **CHECKED** with a hint explicitly marked *not a run*, or **UNSUPPORTED** with a named fragment reason |
| **L3 proof-assistant-refined** | a machine-checked theorem over a stated fragment | Lean 4, no `sorry` (axiom check in `proofs/lean/README.md`) |
| **L4 backend-trust boundary declared** | the emitter states in writing what is trusted downstream | the boundary header in every emitted file, the module docs, and the CLI usage text |

## Per component: proven, checked, trusted

| component | rung | what exactly is claimed |
|---|---|---|
| Tree-walking evaluator (`interp.rs`) | L0 by role | it is the executable specification; nothing above it exists to check it against. It is *tested* (differential corpus), not verified. |
| Bytecode compiler + VM (`compile.rs`, `vm.rs`) | L1 | evaluator/VM agreement is **differential-tested** on a 46-program corpus (byte-identical stdout and error renderings), not proven in general |
| Runtime contract enforcement | L1 | every clause runs on every execution unless it was elided; violations name the clause |
| Discharge cache (T3) | L2 | keyed on the exact source text plus the checker and Z3 crate versions; a hit returns the same verdicts a fresh compile would produce; any byte change to the file invalidates the whole entry; `HELIX_NO_CACHE=1` bypasses |
| Bounds-check discharge + native guard elision (V2) | L2 | `@requires` facts and the path condition at each index site are assumed; a site's `0 <= idx < len(obj)` obligation is discharged only by a Z3 unsat; the native compiler skips the bounds guard at exactly the discharged sites; the honesty gate asserts every elision is backed by a discharged obligation in the same compile; the corpus is byte-identical with and without the plan |
| Compile-time discharge + elision (`helix run`/`bench`/`build`, V1) | L2 | the discharge pass runs on every compile and prints the per-clause rung report; a clause's runtime check is compiled out iff its verdict is VERIFIED **and** its runtime evaluation is total; the honesty gate asserts every elision is backed by an unsat verdict in the same compile; CHECKED, UNSUPPORTED, and VERIFIED-but-not-total clauses keep their runtime checks |
| Mutation harness | L1 | a fixed corpus of seeded bugs; the shipped catch rate is the measured number, printed with per-class counts |
| Z3 static discharge (`helix check`) | L2 | VERIFIED ⟸ an actual Z3 unsat for the negated obligation; CHECKED and UNSUPPORTED carry their reasons; bounded-model-checking labels are marked `VERIFIED(bounded)` |
| Lean refinement (`proofs/lean`) | L3 | `vm_refines_eval_bounded`: compiled bytecode run with any budget ≥ its length halts in exactly the evaluator's state — for the **loop-free fragment only** (skip/assign/seq/ite over i64, one comparison per condition). `mutant_breaks_refinement` shows an injected `.add → .sub` bug is caught. **Loops, floats, lists, calls, and the module glue are NOT covered** — stated in the proof header, the proofs README, and here. |
| MLIR emitter (`helix emit`) | L4 | emitted text is MLIR that `mlir-opt` parses and verifies; the boundary (what is emitted, what is refused, and the overflow-semantics divergence) is declared in the module docs, the CLI usage, and every emitted file's header. The emitter is **not verified**; it is differential-adjacent only in that it consumes the same AST and scope rule as the two checked backends. |
| `helix run --on nodus` (feature `nodus`, `remote.rs`) | L1 + L3 model | the local discharge, honesty gates and remote gate run before any network call; the sandbox's helix re-derives the verification manifest and refuses to run on a mismatch; `RemoteGate.lean` proves, for a model of the driver's call order, that a gate refusal sends no API call and that every created sandbox gets exactly one kill (unless `--keep`). The Rust is **not** extracted from or checked against the model; the correspondence is by inspection (docs/remote.md). Live runs are workflow evidence, not proof. |
| Trusted base | — | **trusted, not checked**: rustc and the LLVM backend, the `mlir-opt` binary, Z3 itself, the Lean 4 kernel and elaborator, libc and the OS, and any hardware the code ultimately runs on. A sound hole in any of these invalidates the corresponding rung. |

## Known holes (enumerated, not hidden)

1. **Overflow divergence.** The evaluator raises on i64 overflow; MLIR
   `arith` wraps. Declared in every emitted file's header. Values near
   the i64 limits may diverge between `helix run` and the emitted kernel.
2. **Division semantics.** `//` and `%` floor toward −∞ in Helix;
   MLIR `divsi` truncates toward zero. The emitter refuses to emit them
   rather than mistranslate — so emitted kernels cannot use them at all.
3. **Havocked loop contents.** After a summarized loop, Z3 discharge
   knows list lengths but not contents; CHECKED labels on content
   postconditions are backed by a hint, not a proof, and the hint is not
   an executable witness.
4. **Hints are not runs.** Every CHECKED counterexample is a solver
   model over an abstraction (lists summarized by length). It can be
   stale guidance, never evidence of a real failure.
5. **The Lean fragment boundary.** The L3 theorems are about the
   loop-free scalar fragment. Citing them as "the VM is verified" would
   be a lie; the honest citation is "the loop-free fragment of the VM is
   refined, machine-checked, with the boundary declared."
6. **Corpus finiteness.** The differential corpus is finite; two
   backends could agree everywhere tested and diverge elsewhere. The
   shared value module and shared spans shrink the space; nothing
   eliminates it.
7. **External effects.** `print`, timing, and anything non-deterministic
   are outside every static rung; they are runtime-only forever.
8. **Emitted GPU kernels: elementwise only for bit-exactness.** Helix
   emits MLIR text (not compiled or run) and, since N2, Triton kernels for
   four fp64 templates (elementwise, dot, softmax, matmul) that execute on
   a GPU box in `gpu/triton_differential.sh`. The byte-identical claim
   covers the elementwise kernel only; reduction kernels reorder
   floating-point adds on the GPU and are compared with a tolerance, never
   claimed byte-identical. Contracts are checked host-side by `helix run`,
   never on the GPU. No claim in this repo may imply otherwise.
9. **Labels are as good as their gate.** The honesty of L1/L2 labels is
   enforced by tests in this repo; if a test is deleted, the label is
   unaudited. The mutation harness is the canary.

10. **Elision requires a totality proof (T1).** A VERIFIED clause is
    elided only when its runtime evaluation is proved total: every integer
    arithmetic operation carries an overflow obligation (the mathematical
    result must fit in i64, matching the VM's error), every index an
    in-bounds obligation, `maxof` a non-empty range, division a non-zero
    divisor, and partial builtins (`exp`/`log`/`sqrt`, `abs(i64::MIN)`)
    are refused. A symbolic `sum` is total only when it is body-backed
    (matches a counted accumulator loop over the same range) and the
    accumulator types agree. The proof assumes the SMT sorts: list
    elements are modeled as `Real` but may be ints at runtime, so
    arithmetic on them carries an overflow obligation unless every call
    site in the module passes a float list (a module-level inference; a
    parameter with no call sites or any non-float call site stays
    unknown). A runtime value of the wrong sort (e.g. a float equal to an
    int) is outside the proof. The differential corpus is byte-identical
    with and without the elision plan on both backends.
11. **Out-of-range list selects are unconstrained in the SMT model.**
    The checker's array model gives an out-of-range index no value (it is
    unconstrained, so a clause that indexes out of bounds is CHECKED,
    never VERIFIED). This is a fragment boundary, not a proof of
    in-bounds indexing; the runtime bounds floor still applies.

12. **Bounds elision trusts the discharge.** The native path skips the
    bounds guard at discharged sites, so a soundness bug in the bounds
    discharge would be a memory-safety bug in native code, not a wrong
    answer. The discharge assumes the function's `requires` clauses (which
    are checked at runtime, or elided only when VERIFIED and total) and the
    path condition at the site; the differential corpus (with and without
    the plan) is the guard, and the honesty gate refuses unbacked elisions.
    R3 adds a proof-carrying artifact: `helix build` writes a manifest
    (`<binary>.manifest.json`) citing the discharge cache key and source
    SHA-256 for every elided check, and `helix verify --manifest` re-derives
    it from the source and rejects any mismatch. The manifest records what
    was proven and by which verdict; it does not make the solver sound.
    R2 states the formal counterpart for the modeled fragment
    (`proofs/lean/BoundsElision.lean`, no sorry): `bounds_elision_sound`
    proves that for a counted loop whose index site is discharged under
    the requires facts (`len(a) = n`, `n ≥ 0`) and the path condition
    (`0 ≤ i`, `i < n`), every indexing operation in the compiled form
    (bounds guard elided) is in bounds for any input satisfying the
    contracts — the `none` (out-of-bounds) branch is never taken. The
    Lean proof covers the modeled fragment (integer lists, counted loop,
    one index site); the Z3 gate covers the general case (arbitrary
    expressions, 2-D lists, forall quantifiers). Both are stated
    honestly: the theorem is the formal counterpart of the gate, not a
    replacement for it.
13. **Reassociated SIMD reductions are opt-in and tolerance-only.** The
    vectorized axpy loop (`HELIX_SIMD_REASSOC=1`) sums with four
    accumulators, so its result is not bit-identical to the scalar loop;
    the default path is scalar and byte-identical, and the flag is
    labeled tolerance-only (max relative error < 1e-12, like the GPU
    reduction path). Only the counted dot loop is vectorized; matmul and
    softmax are unchanged. The D5 raw-buffer helpers (relu, blocked
    matmul, softmax over arrays) preserve the scalar loop's operation
    order and are bit-identical (no tolerance gate); they bail to the VM
    on anything outside the fast path, and `HELIX_NO_ARRAY_HELPERS=1`
    disables them for paired A/B measurement. The E3/F1 vector-exp softmax
    path (`HELIX_VEC_EXP=1`) is opt-in and tolerance-only: its degree-10
    polynomial exp is within 3e-13 relative error of libm over [-700, 0]
    (inside the 1e-12 tolerance gate) and its sum is reassociated, so the
    output differs in the last bits; the default path stays bit-identical.
    The 8x4 matmul micro-kernel (NEON 2-wide, no FMA) keeps the per-cell k
    order and is bit-identical. The kernel skips per-operation
    canonicalization and canonicalizes each output cell once; any NaN in a
    cell's computation makes the cell NaN, which maps to +NaN exactly as
    the scalar loop's per-operation canonicalization does (a test covers
    negative-NaN, inf and inf*0 inputs bit-for-bit against the scalar
    loop). The threaded matmul splits rows only (static row-block
    assignment across a persistent pool; the calling thread runs its
    share), so every cell's k order is unchanged and the result is
    bit-identical to the serial path at every thread count (tested at
    1/2/4/8/auto). The default auto-picks threads at n >= 32 (up to 4 at
    n=32..127, up to 8 at n >= 128, capped by available cores);
    `HELIX_MATMUL_THREADS=N` overrides it and the debug label reports the
    chosen count. The pool's job slots are process-wide, so the parallel
    dispatch is serialized by a process-wide mutex (Helix programs are
    single-threaded; the lock only matters for concurrent host callers).
    Contract checks stay at the call boundary. The FMA
    matmul kernel (`HELIX_MATMUL_FMA=1`) is opt-in and tolerance-only:
    `vfmaq_f64` rounds once per multiply-add instead of twice, so its
    output differs from the scalar loop in the last bits (max relative
    error 2.1e-16 on the rounding test inputs, inside the 1e-12 gate); the
    default path keeps the exact no-FMA kernel and stays bit-identical.
    K1 adds an 8x6 FMA column blocking (24 accumulators, no register
    spills) with 8x4 and 8x2 column tails; `HELIX_MATMUL_8X8=1` selects
    the 8x8 variant (37 registers, spills on the serial path) for paired
    A/B. Per-cell k order is unchanged in every blocking, so the FMA path
    stays deterministic across thread counts and the exact path stays
    bit-identical.
    The pool's performance-core preference (J2) is scheduling only: an
    affinity tag where supported, else QoS USER_INTERACTIVE on the workers
    and the calling thread plus a preemptible real-time time-constraint
    band; `HELIX_NO_PIN=1` disables it and outputs are unchanged at every
    thread count. The row-buffer pool (J3) only reuses an array's f64
    buffer after its last reference is dropped (bounded per-thread pool,
    16..=4096 elements, at most 256 buffers), so live arrays never alias;
    `HELIX_NO_ROW_POOL=1` disables it and outputs are unchanged.
14. **The discharge cache key is the source text, not a semantic IR
    hash.** Any edit to a file invalidates its whole cache entry (no
    partial-function invalidation), and a 64-bit FNV-1a collision would
    return stale verdicts; the cache is bypassable with
    `HELIX_NO_CACHE=1`, and the honesty gates still run on cached reports.
15. **Step-budget span divergence on non-terminating loops.** The evaluator
    charges the step budget per statement/expression and the VM per
    instruction, so an infinite loop can exhaust the budget at a different
    span on the two backends (found while expanding the mutation corpus in
    N4: `while lo <= hi` in bsearch reports the budget at `mid = ...` on the
    evaluator and at `hi = mid` on the VM). The error kind and message are
    identical; the span is not. The differential corpus contains no
    non-terminating programs, and the mutation harness excludes
    infinite-loop mutants for this reason.

16. **Dense arrays are modeled like lists in the contract fragment.** The
    Z3 discharge treats an array as a list of `Real` (array theory); the
    Lean refinement (R1/R2) does not model arrays. Array bounds elision is
    guarded by the same honesty gates (`assert_bounds_backed`, the
    differential corpus with and without the plan) and by the native
    path's bail-to-VM on anything outside the fast path (non-array,
    non-double element, out-of-bounds, borrowed buffer). Arrays are `f64`
    only; there is no integer or generic array type.

17. **Native-to-native calls use a raw register ABI and borrowed
    parameter slots.** H1/H2 compile eligible functions to a fast
    `extern "C"` ABI (context pointer + up to 8 raw 64-bit argument words,
    raw result word) and the module chunk (driver loop) to a native entry
    that calls them directly without re-entering the VM or looking up the
    chunk. Arguments are raw `Value` words in registers: lists and arrays
    are borrowed (the callee's parameter slots alias the caller's handles
    and are not dropped on return), so there is no Rc clone or re-boxing
    per call; the result word is returned raw with ownership transferred
    to the caller. The eligibility check rejects functions that write a
    parameter slot, mutate a pre-existing list, have more than 8
    parameters, or keep contracts; the differential corpus (byte-identical
    output and error text with native on and off) and the `native_main`
    tests are the guards. A callee that is not eligible (contracts kept,
    defined later, rebound by a module-level assignment, > 8 params, or a
    runtime error inside the native code) bails out via the `FALLBACK`
    sentinel word (an invalid `Value` tag that no valid value can
    produce): the native frame drops its temporaries and returns
    `FALLBACK`, and the VM re-runs the call with the exact error/contract
    semantics. The native main bails at the start of the statement that
    bailed: every statement starts with an empty stack, the side effects
    before the bail are in the globals array (which the VM takes over),
    `MakeFunc`/`StoreName` bindings are replayed up to the resume ip
    (`stmt_resume`), `print` bails before printing, `SetIndex` either
    stores or returns an error without storing, and eligible callees are
    side-effect-free. A bug in the eligibility check or the fallback
    protocol would be a memory-safety or wrong-answer bug, not a contract
    violation; `HELIX_NO_NATIVE=1` disables the whole native path for
    paired A/B.

18. **Integer-reduction reassociation trusts the overflow discharge.**
    I1b runs a counted integer accumulator loop (`acc = acc + a[i] * b[i]`)
    with four accumulators only when the same-compile Z3 discharge proves
    `|acc0| + trip * max|g| <= i64::MAX` under the function's `@requires`
    facts (element bounds from `forall` facts, trip bound from the loop
    bound). Integer addition is exact when no partial sum overflows, so
    the reassociated result is bit-identical to the scalar loop; the
    honesty gate (`assert_overflow_backed`) refuses any loop not in the
    discharge report, and unprovable loops stay scalar. The element bound
    M is derived by interval arithmetic from the `forall` facts and then
    verified by Z3 (unsat of `|g(k)| > M` over the loop range); the verdict
    is the solver's. A soundness bug in the discharge (or in the interval
    bound) would be a wrong answer (a wrapped sum), not a memory-safety
    bug; the differential corpus (with and without the plan) is the guard.
    The helper still checks every element is an imm int and bails to the
    VM on non-int elements or a result outside the imm-int range (the VM
    boxes large ints or raises the exact overflow error). The default
    scalar integer path checks overflow with `smul_overflow`/
    `sadd_overflow` and bails to the VM on overflow or out-of-range
    results. The default exact elementwise helper (I1a) has no
    reassociation at all: each element uses the scalar loop's operations
    and rounding, so it needs no tolerance gate; it bails to the VM on
    non-array, borrowed, short, non-double-scalar or zero-divisor inputs.

19. **List elementwise raw-buffer path trusts the freshness analysis
    (K2).** A counted elementwise loop over a list output runs the
    raw-buffer helper (`helix_rt_ew_list`) only when the same-compile
    freshness analysis in `helix-check` proves the output slot holds a
    fresh, unshared local list (created in the function body; never a
    parameter, an alias, a captured reference, or a call result) at the
    loop header. The honesty gate (`assert_list_elementwise_backed`)
    refuses any span not in that report, and rejected loops stay scalar
    with a compile-log label naming the reason. A list of floats stores
    the raw double bits in its `Value` buffer, so the helper runs the same
    exact loop (no reassociation, no tolerance gate) over list storage;
    writing a canonicalized double word back into a `Value` slot is a
    valid Float value, so the element representation cannot be corrupted.
    Input lists are float-pre-scanned over the loop range before any
    write (`bits_is_float`: top 16 bits are never 0xFFFF for a Float) and
    bail to the VM on an int/string/bool/None/handle element, so the VM's
    coercion (`int * float`) and its exact type errors with the loop's
    spans stay authoritative; divisor pre-scans and bounds/borrow checks
    also run before any write, so the helper is all-or-nothing and a bail
    leaves the output untouched. A soundness bug in the freshness analysis
    would let a shared/aliased output list be written speculatively, but
    because the helper only writes the exact values the scalar loop would
    write (and never partially on bail), the observable result would still
    be the scalar loop's; a bug in the float pre-scan would be a
    wrong-answer bug, and the differential corpus (evaluator vs VM vs
    native, with and without the plan, including int-element and error
    cases) is the guard. `HELIX_NO_ARRAY_HELPERS=1` disables the list
    helper too (paired A/B and scalar fallback).

20. **Typed counted-loop lowering (Wave N) is speculative, like the rest
    of the native path.** A counted loop over `f64`/`i64`/`bool` slots is
    compiled to unboxed registers with raw pointer element access when
    its entry guards hold (slot types, container tags and borrow flags);
    every guard failure — a non-double scalar, an int list element, a
    bounds miss at a non-hoisted site, a zero double divisor, an i64
    overflow, an out-of-range int at exit, an `exp` overflow / `sqrt`
    domain error — bails to the VM, which re-runs the function and
    produces the exact result, error text and span. The bail is
    unobservable only because eligible functions never mutate a container
    that existed before the call (hole 17's eligibility check and the K2
    freshness analysis); a bug there would be a wrong-answer bug, and the
    141-program differential corpus (evaluator vs VM, native on; plus the
    `typed_loops` CLI tests running evaluator / typed native / boxed
    native / VM four ways) is the guard. The only proof-based elision is
    the same-compile Z3 bounds plan (`proto.bounds_elided`, checked by
    `assert_bounds_backed`); sites the plan does not cover are checked at
    loop entry (induction or invariant index) or per access (loop-varying
    index on a varying base), and the compile log reports the three counts.
    Two deliberate limits: the step budget is not ticked per iteration in
    a lowered loop (same as the whole-loop helpers; counted loops
    terminate), and list element access requires float elements (int
    lists bail to the VM's coercion). `HELIX_NO_TYPED_LOOPS=1` disables
    the lowering for paired A/B and the boxed-loop comparison.

21. **The remote gate is a hint filter, not a proof of safety.** `helix
    run --on nodus` refuses to create a sandbox when a call site's
    `requires` clause has a Z3 counterexample. By hole 4 that model can be
    spurious, so a correct program can be refused (`--allow-checked-calls`
    overrides). The gate also passes programs whose contracts fail only at
    run time (CHECKED with "unknown", UNSUPPORTED, or ensures clauses);
    those run remotely with their runtime checks and report the violation
    from the sandbox, after the sandbox was billed. The remote helix
    trusts the Nodus sandbox, the template snapshot built by `helix nodus
    prepare` (helix from git at a chosen revision, Ubuntu's Z3), and the
    Nodus API; the manifest check catches a different verification
    result, not a compromised sandbox. The kill-always guarantee does not
    survive SIGKILL of the client or a kill request the API rejects; the
    sandbox's own `timeout_seconds` (the run timeout plus 120 s) is the
    backstop.

## What a checked build guarantees — and does not

**Guarantees** (each with its rung):

* Every contract clause in the module was enforced on the run you made
  (L1), and a violation names the clause and shows the failing value.
* Every obligation `helix check` marks VERIFIED was settled by an actual
  Z3 unsat over the translated obligation (L2), under the fragment
  stated in the report.
* The evaluator and the VM agree byte-for-byte on the public
  differential corpus (L1), and the corpus ships in the repo.
* The loop-free fragment of the compiled bytecode is machine-checked to
  refine the evaluator, with any budget ≥ the code length (L3), and a
  deliberately broken compiler is provably caught (L3).
* Emitted MLIR parses and verifies under `mlir-opt`, and states its own
  boundary (L4).

**Does not guarantee:**

* That the VM is correct on programs outside the differential corpus
  (hole 6) — except for the loop-free fragment covered by L3.
* That CHECKED obligations hold (holes 3–4). CHECKED is "translated
  faithfully, not proven."
* That emitted MLIR computes what the evaluator computes (the emitter is
  L4, not L3; hole 8) — the emitted text is not executed by Helix at all.
* Anything about performance beyond the published tables.
* Anything about the trusted base (rustc, LLVM, mlir-opt, Z3, the Lean
  kernel, libc, hardware).

## NOT-CREDIBLE claims (the never-claim list)

Claiming any of these would damage the only asset that matters —
honesty. They are listed so nobody has to rediscover why:

1. **Never claim "verified" without a rung label.** L0 silence is the
   default; a bare "verified" is a lie by omission.
2. **Never claim Python compatibility beyond the documented subset.**
   Helix is a defined subset with named deviations, not a Python
   implementation; even Mojo retreated from the superset claim.
3. **Never claim GPU or throughput leadership over Triton/Mojo/CUDA.**
   That field is a multi-team, multi-year game; the winnable claim is
   published overhead-of-contracts numbers.
4. **Never imply proofs exist where only runtime checks run.** L1 is
   enforcement, not proof; the words matter.
5. **Never claim the backend (emitted MLIR, future Triton/PTX) is
   verified.** No validated formal model of PTX/Triton-IR of usable size
   exists in any production stack; the declared boundary (L4) is the
   honest substitute.
6. **Never claim proofs carried over from an external toolchain.**
   Helix's proof rungs are its own — the Z3 discharge (L2) and the Lean 4
   refinement theorem (L3) — and each covers only the fragment it states;
   no external prover's artifact is imported as evidence.
7. **Never claim proofs cover the emitted code end to end.** The L3
   theorems cover the loop-free fragment of the *Helix VM*; nothing
   connects them to LLVM, PTX, or silicon.
8. **Never claim every VERIFIED clause is elided.** Elision requires
   VERIFIED **and** a total runtime evaluation; a VERIFIED clause that
   can raise keeps its runtime check, and the compile log says so.
