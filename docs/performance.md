# Performance notes

Benchmark tables from `helix bench` and the pass-by-pass history of what each optimization changed and bought. The current cross-language matrix is in the [README](../README.md#how-helix-compares).

[Back to the README](../README.md)

## Benchmarks

_Regenerate this whole section with `helix bench` (flags: `--warmup N --runs N`); numbers below were produced by that exact command._

### Scaled kernels — Helix evaluator, Helix VM, CPython, NumPy

_All four columns run the kernel body without contract evaluation;
contract costs are measured separately below._

| kernel | verification | Helix evaluator | Helix VM | CPython (same loop) | NumPy (same math) | VM vs CPython |
|---|---|---|---|---|---|---|
| scaled-dot (n=256, 50 calls) | dot: VERIFIED 2/2 (elided) | 2446.0 [2563.0–2694.0] µs | 154.0 [168.0–183.0] µs | 639.7 µs | 15.3 µs | 4.2× (VM faster) |
| scaled-dot-bounds (n=256, 50 calls) | dot: VERIFIED 1/1 (elided) | 2319.0 [2669.0–2848.0] µs | 166.0 [169.0–181.0] µs | 579.2 µs | 15.3 µs | 3.5× (VM faster) |
| scaled-matmul (n=16, 5 calls) | matmul: 2/5 VERIFIED (2 elided), 3 kept at runtime | 4963.0 [5570.0–5693.0] µs | 410.0 [446.0–452.0] µs | 1323.9 µs | 8.8 µs | 3.2× (VM faster) |
| scaled-softmax (n=256, 5 calls) | softmax: 1/3 VERIFIED (1 elided), 2 kept at runtime | 717.0 [747.0–777.0] µs | 104.0 [115.0–130.0] µs | 205.3 µs | 12.9 µs | 2.0× (VM faster) |
| scaled-sumsq (n=256, 50 calls) | sq: unchecked (no contracts); sumsq: 1/2 VERIFIED (1 elided), 1 kept at runtime | 3300.0 [3707.0–3798.0] µs | 201.0 [218.0–227.0] µs | — | — | — |
| scaled-fib (fib(20), 5 calls) | fib: unchecked (no contracts) | 15924.0 [18352.0–18678.0] µs | 1084.0 [1183.0–1201.0] µs | — | — | — |

### Realistic sizes — Helix VM vs CPython and NumPy

_Same kernels as above at n=512 and n=2048 (matmul at n=32 and n=64: at n=512 one call is 134M multiply-adds, outside the runtime's 50M step budget). CPython runs the same loop; NumPy runs vectorized C with a different summation order (results cross-checked before timing)._

| kernel | Helix VM | CPython (same loop) | NumPy (same math) | VM vs CPython | VM vs NumPy |
|---|---|---|---|---|---|
| scaled-dot-512 (n=512, 50 calls) | 296.0 [343.0–352.0] µs | 1139.6 µs | 17.2 µs | 3.8× faster | 17.2× slower |
| scaled-dot-2048 (n=2048, 50 calls) | 1089.0 [1227.0–1341.0] µs | 4943.7 µs | 31.9 µs | 4.5× faster | 34.1× slower |
| scaled-matmul-32 (n=32, 5 calls) | 2233.0 [2700.0–2777.0] µs | 9966.0 µs | 10.7 µs | 4.5× faster | 208.1× slower |
| scaled-matmul-64 (n=64, 5 calls) | 16417.0 [17683.0–17985.0] µs | 79724.3 µs | 27.8 µs | 4.9× faster | 590.5× slower |
| scaled-softmax-512 (n=512, 5 calls) | 206.0 [207.0–214.0] µs | 500.1 µs | 18.4 µs | 2.4× faster | 11.2× slower |
| scaled-softmax-2048 (n=2048, 5 calls) | 774.0 [785.0–852.0] µs | 1935.3 µs | 41.9 µs | 2.5× faster | 18.5× slower |

_Where Helix closes on NumPy (VM within 2× of the vectorized C kernel): none of these cells. Where it does not: scaled-dot-512 (17.2×), scaled-dot-2048 (34.1×), scaled-matmul-32 (208.1×), scaled-matmul-64 (590.5×), scaled-softmax-512 (11.2×), scaled-softmax-2048 (18.5×). Helix is a scalar bytecode VM with no vector unit; the gap on the elementwise and reduction kernels is the cost of the per-element interpreter loop, and it grows with n. The dot row is the closest because the inner loop is a single multiply-add per iteration; softmax and matmul carry more per-element work (exp, division, nested indexing) that NumPy does in vectorized C._

### Example drivers as shipped (toy sizes)

| kernel | verification | Helix evaluator | Helix VM | VM speedup over evaluator |
|---|---|---|---|---|
| dot.hx | dot: VERIFIED 2/2 (elided) | 2.0 [2.0–3.0] µs | 0.0 [1.0–1.0] µs | — |
| matmul.hx | matmul: 4/5 VERIFIED (4 elided), 1 kept at runtime | 6.0 [7.0–8.0] µs | 2.0 [2.0–3.0] µs | 3.00× |
| softmax.hx | softmax: 1/3 VERIFIED (1 elided), 2 kept at runtime | 6.0 [7.0–8.0] µs | 2.0 [3.0–4.0] µs | 3.00× |

### Contract overhead, isolated (default compile: VERIFIED clauses elided by the Z3 discharge; CHECKED/UNSUPPORTED kept at runtime; compared against the same binary with clauses stripped from the AST)

| kernel | verification | evaluator with / without | VM with / without | overhead evaluator | overhead VM |
|---|---|---|---|---|---|
| dot.hx | dot: VERIFIED 2/2 (elided) | 2.0 / 2.0 µs | 0.0 / 0.0 µs | +0% | — |
| matmul.hx | matmul: 4/5 VERIFIED (4 elided), 1 kept at runtime | 10.0 / 6.0 µs | 3.0 / 2.0 µs | +67% | +50% |
| softmax.hx | softmax: 1/3 VERIFIED (1 elided), 2 kept at runtime | 13.0 / 6.0 µs | 10.0 / 2.0 µs | +117% | +400% |
| scaled-dot (n=256, 50 calls) | dot: VERIFIED 2/2 (elided) | 2341.0 / 2446.0 µs | 157.0 / 154.0 µs | within noise | +2% |
| scaled-dot-bounds (n=256, 50 calls) | dot: VERIFIED 1/1 (elided) | 2385.0 / 2319.0 µs | 157.0 / 166.0 µs | +3% | within noise |
| scaled-matmul (n=16, 5 calls) | matmul: 2/5 VERIFIED (2 elided), 3 kept at runtime | 7369.0 / 4963.0 µs | 2410.0 / 410.0 µs | +48% | +488% |
| scaled-softmax (n=256, 5 calls) | softmax: 1/3 VERIFIED (1 elided), 2 kept at runtime | (not runnable within the 50M step budget at this size) | — | — | — |
| scaled-sumsq (n=256, 50 calls) | sq: unchecked (no contracts); sumsq: 1/2 VERIFIED (1 elided), 1 kept at runtime | 3345.0 / 3300.0 µs | 227.0 / 201.0 µs | +1% | +13% |
| scaled-fib (fib(20), 5 calls) | fib: unchecked (no contracts) | 15982.0 / 15924.0 µs | 1029.0 / 1084.0 µs | +0% | within noise |
| scaled-dot-512 (n=512, 50 calls) | dot: VERIFIED 2/2 (elided) | 4741.0 / 4463.0 µs | 269.0 / 296.0 µs | +6% | within noise |
| scaled-dot-2048 (n=2048, 50 calls) | dot: VERIFIED 2/2 (elided) | 18024.0 / 18061.0 µs | 1085.0 / 1089.0 µs | within noise | within noise |
| scaled-matmul-32 (n=32, 5 calls) | matmul: 2/5 VERIFIED (2 elided), 3 kept at runtime | 51468.0 / 35178.0 µs | 17092.0 / 2233.0 µs | +46% | +665% |
| scaled-matmul-64 (n=64, 5 calls) | matmul: 2/5 VERIFIED (2 elided), 3 kept at runtime | 439527.0 / 291258.0 µs | 137571.0 / 16417.0 µs | +51% | +738% |
| scaled-softmax-512 (n=512, 5 calls) | softmax: 1/3 VERIFIED (1 elided), 2 kept at runtime | (not runnable within the 50M step budget at this size) | — | — | — |
| scaled-softmax-2048 (n=2048, 5 calls) | softmax: 1/3 VERIFIED (1 elided), 2 kept at runtime | (not runnable within the 50M step budget at this size) | — | — | — |

_Methodology: CPU time (user+system of the benchmarking process) on `Pranavs-Mac-Mini.local`, **release build** (`cargo build --release`), 10 warmup runs then 40 timed runs per cell; the headline is the minimum of the timed runs (contention only adds time, so the minimum is the cleanest estimate on a shared machine) and the bracketed range is the interquartile range of the same runs; each cell is measured in 3 rounds with the Helix cells and the CPython transcription interleaved in every round, and the reported number is the minimum across rounds of the per-round minimum (so the VM-vs-CPython ratio comes from measurements close in time); `cargo bench` (criterion) cross-checks the same cells. Contract overhead is measured on identical binaries with contract clauses stripped from the AST — kernel bodies are untouched; the contracted cells are compiled the default way, with every VERIFIED clause elided by the same-compile Z3 discharge and every CHECKED/UNSUPPORTED clause checked at runtime. CPython columns come from `benchmarks/python/*.py` transcriptions: same kernel body, same input construction, same driver loop, timed with `timeit`; they measure the same algorithm, not a tuned alternative. NumPy columns time the same math at the same sizes with vectorized kernels whose summation order differs; `numpy_bench.py` cross-checks every NumPy result against the transcription before timing. Timings are CPU time rather than wall time: CPU time is stable under concurrent load where wall time is not, and on a quiet machine the two agree for these compute-bound kernels. The before/after tables in the two optimization-pass sections below were measured with the binaries interleaved in one session (median of three pairs) so machine-load drift cancels. The design study's stage-2 milestone target of VM ≥10× over the tree-walker is **not met** by these numbers; the measured speedups and the honest gaps are published rather than tuned._

### VM optimization pass — what changed, what it bought

The pass was driven by measurement, not vibes: `sample` profiles of the hot loop, then **paired A/B benches** (the before and after binaries interleaved, median of three pairs, CPU time) so machine-load drift cancels. Four structural changes shipped, each kept only because the pairs justify it:

1. **Scalar fast paths in the dispatch.** Float/Float and Int/Int arithmetic and comparisons run inline in the VM loop with byte-identical semantics — same results, same error text, same spans; every other shape falls back to the dynamic `value::binop`.
2. **Superinstructions for the loop shapes.** `IncLocal` (`i = i + 1`), `OpLocal` (`acc = acc + e`, including fused-multiply forms), `GetIndexLL`/`GetIndexSL` (slot-indexed reads, including through computed objects), `SetIndexLL`, `CmpLocalJump` (compare-and-branch over two slots), and `AxpyStep` — the canonical numeric accumulate `acc = acc + a[i] * b[j]` as one instruction. Every fusion preserves the generic sequence's error order and spans through a fused-span side table; the 65-program differential corpus and the mutation harness pass byte-identically. The scaled-dot inner loop went from 18 dispatches per iteration to 3.
3. **Frame-holding dispatch loop.** The running frame (chunk, ip, slots, stack) lives in locals, so the hot loop performs no per-instruction frame lookups; calls and returns sync explicitly and call-depth accounting is unchanged.
4. **In-place slot reads in the fused index ops.** List accesses inside the fused ops borrow the slot's `Rc` instead of cloning it, removing refcount traffic from the innermost loops.

Paired medians against the pre-optimization VM: **dot 2.6×, matmul ~1.9×, softmax ~1.5×** faster. Against CPython 3.9 on the same transcriptions: **dot reaches parity** (within run-to-run noise, ±20%), while **matmul and softmax remain 1.2–1.6× behind**. The residual gap is per-instruction dispatch cost — roughly 10 ns per Helix instruction against CPython's ~2.6 ns per bytecode — rooted in the boxed `Value` representation and the bounds/refcount work each list access must do. Closing it means a register-based or NaN-boxed value design; that is recorded as future work here rather than claimed anywhere.

The design study's stage-2 milestone target of VM ≥ 10× over the tree-walking evaluator remains **not met** (the evaluator also got no slower; the ratio is what it is).

### Value-representation pass (P1) — what changed, what it bought

The stage-2b pass attributed its residual gap to the boxed `Value`
representation; this pass replaced it. Every Helix value is now one 64-bit
word: doubles are stored raw and bit-exact (the only rewrite is canonicalizing
−NaN patterns that collide with the tag band — invisible through the language:
`nan` formats identically, comparisons stay unordered, arithmetic propagates
NaN identically); ints are immediate two's-complement payloads for
|i| ≤ 2^46 − 1 and heap-boxed with identical semantics beyond that; bool/None
are sentinel patterns; lists and strings keep Python-style reference semantics
behind one `Rc` handle. Scalars need no allocation and no refcount traffic on
loads, stores, or arithmetic (the old representation copied a 16-byte enum and
matched a discriminant per scalar op).

Semantics are unchanged: the 65-program differential corpus, the mutation
harness, and all 78 tests pass byte-identically (same results, same error
text, same spans), and every `helix bench` invocation re-asserts backend
agreement on the kernels. GPU kit outputs are untouched.

Paired numbers — the pre-P1 and post-P1 release binaries interleaved in one
session, alternating order, minimum of six pairs, 5 warmup + 200 timed runs
per cell, CPU time (the machine was shared with sibling fuzz jobs; contention
only adds time, so the minimum is the cleanest estimate):

| kernel | VM before | VM after | VM gain | CPython (same session) | VM vs CPython |
|---|---|---|---|---|---|
| scaled-dot (n=256, 50 calls) | 575.0 µs | 554.0 µs | 1.04× | 657.1 µs | 1.19× (VM faster) |
| scaled-matmul (n=16, 5 calls) | 2033.0 µs | 1515.0 µs | 1.34× | 1391.7 µs | 0.92× (CPython faster) |
| scaled-softmax (n=256, 5 calls) | 375.0 µs | 312.0 µs | 1.20× | 229.3 µs | 0.74× (CPython faster) |

The tree-walking evaluator, which shares these value helpers, gained 1.06–1.11×
on the scaled kernels in the same pairing. Honest reading: the representation
change put dot ahead of CPython and cut matmul's gap from 1.46× to 1.09× and
softmax's from 1.64× to 1.36×, but the residual gap on those two is
per-instruction dispatch cost — matmul re-reads `A[r]` and `B[k]` through
generic index instructions every inner iteration, and softmax pays a builtin
call per `exp`. Fewer and cheaper dispatches per element is the P2 target;
each change there keeps its place only if paired A/B numbers justify it.

### Dispatch pass (P2) — what changed, what it bought

With scalars now unboxed, the residual gap was dispatch count and per-call
overhead. Three structural changes shipped, each kept only because paired
A/B numbers justify it (pre-change and post-change binaries interleaved,
alternating order, minimum of six pairs, 5 warmup + 200 timed runs per cell):

1. **Pre-resolved builtin calls (`CallBuiltin`).** The compiler resolves a
   builtin name at compile time (builtins always shadow user functions, so
   the resolution is exact) and emits the builtin id instead of a name
   constant. The VM no longer allocates a `String` and linearly scans the
   builtin table on every `exp()` call. Paired: softmax VM 375 → 290 µs
   (1.29×).
2. **`IncLocalJump`.** `i = i + 1` at the end of a `while` body is fused with
   the back-edge jump when no jump targets either position (so control flow
   is identical). Paired: dot VM 441 → 406 µs (1.09×).
3. **`MatmulStep`.** The two-level-indexed axpy `acc = acc + A[r][k] * B[k][c]`
   as one instruction, with the generic sequence's read order, error spans,
   and rounding (product rounded before the add). The matmul inner loop went
   from 7 dispatches per iteration to 3. Paired: matmul VM 1230 → 1068 µs
   (1.15×).

Two further candidates were implemented, measured, and **dropped** because
the pairs showed no gain: a single-dispatch list access (removing a second
tag test per index) and hoisting the step counter into a register. Both were
neutral within the noise floor (±5%), so they did not earn their place.

Cumulative P2 vs P1 (same pairing): **dot 1.07×, matmul 1.33×, softmax 1.18×**
faster VM. Against CPython in the same session: dot 1.36× and matmul 1.24×
ahead, softmax at parity (0.84–1.2× across sessions — the CPython softmax
transcription itself swings ~40% run to run on this shared machine). The
remaining softmax cost is the per-element `exp` builtin call and the
interpreter loop itself; native codegen is the P3 target.

### Native codegen pilot (P3) — what changed, what it bought

The VM's superinstructions are already tight, so the remaining cost is
dispatch and the interpreter loop itself. This pass adds a cranelift
(pure-Rust, no LLVM) native backend for the arithmetic kernel subset,
invoked at the contract-checked call boundary: the VM checks `requires`,
calls the compiled function, and checks `ensures` on the returned value.

Eligibility is conservative: no user calls, no globals, no strings, no
writes to parameter slots, and every `SetIndexLL` must target a list created
inside the call (proved by an abstract interpretation over the bytecode), so
a bail-out after a mutation cannot leave an observable side effect. Anything
outside the subset stays on the VM.

Execution is speculative. The native code implements only the fast paths —
doubles, in-range immediate ints, in-bounds list indices, no errors — and
bails out to the VM on anything else (uninitialized slot, boxed int, mixed
types, division by zero, bounds error, exhausted step budget). On bail-out
the VM runs the function body itself, so results, error text, and spans are
exactly the VM's. Values are the same 64-bit NaN-boxed words; the native
code manipulates them directly, inlines the list-index fast path against the
`#[repr(C)]` list cell (layout verified at runtime before any native code is
compiled), and calls small `extern "C"` helpers for heap operations.

Paired numbers — the same binary with `HELIX_NO_NATIVE=1` (VM only) and
without (native), interleaved, alternating order, minimum of six pairs, 3
warmup + 300 timed runs per cell:

| kernel | VM only | native | native speedup |
|---|---|---|---|
| scaled-dot (n=256, 50 calls) | 333.0 µs | 133.0 µs | 2.50× |
| scaled-matmul (n=16, 5 calls) | 779.0 µs | 322.0 µs | 2.42× |
| scaled-softmax (n=256, 5 calls) | 207.0 µs | 103.0 µs | 2.01× |

The tree-walking evaluator is unchanged (it has no native path). Against
CPython in the same session the native numbers are 7.2× (dot), 6.5×
(matmul), and 3.6× (softmax) faster. The 65-program differential corpus and
the mutation harness pass byte-identically with native code active: every
program either runs natively to the same result or bails out to the VM.

Scope, honestly: the pilot covers the arithmetic kernel subset (the three
scaled kernels and the shipped examples compile natively); functions with
user calls, globals, strings, or mutation of argument lists stay on the VM.
The native code is speculative, so a program that hits a slow path pays the
native attempt plus the VM run — the differential corpus exercises both
paths. N1 (below) lifts the user-call restriction.

### Native calls and recursion (N1) — what changed, what it bought

P3's native subset stopped at the function boundary: any function that
called another user function, or itself, stayed on the VM. N1 lifts that: a
function whose callees are defined at or before it in the module, carry no
contracts, and are themselves eligible compiles to native code, with direct
native-to-native calls.

* **Callee resolution.** A `Call` is eligible when the callee's index is at
  most the caller's (so it is already registered; self-recursion is
  allowed), the callee has no contracts (the native caller cannot run
  contract chunks), and the callee is itself eligible. Anything else — a
  callee defined later, a contracted callee, a callee outside the subset —
  keeps the caller on the VM.
* **Call sequence.** The caller pops the arguments into a contiguous
  temporary array, increments the shared `NativeCtx.depth`, checks it
  against the VM's `max_call_depth` (the VM seeds the depth with its own
  frame count, so the limit is the same total depth the VM enforces), calls
  the callee's native function directly (or the local function id for
  self-recursion), decrements the depth, drops the arguments it still owns,
  and bails to the VM if the callee returned non-zero.
* **Exact fallback.** A callee that bails (slow path, error, depth limit)
  returns 1, which propagates up the native call chain to the VM, which
  re-runs the top-level body on the VM. The depth guard fires before the
  arguments are popped, so the fallback path still owns and drops them.
  Results, error text, and spans are the VM's, byte for byte.

Paired numbers — the same binary with `HELIX_NO_NATIVE=1` (VM only) and
without (native), interleaved, alternating order, minimum of six pairs, 3
warmup + 300 timed runs per cell:

| kernel | VM only | native | native speedup |
|---|---|---|---|
| scaled-sumsq (n=256, 50 calls) | 1307.0 µs | 160.0 µs | 8.17× |
| scaled-fib (fib(20), 5 calls) | 11328.0 µs | 863.0 µs | 13.13× |

The helper-call kernel (`sumsq` calls `sq` once per element) is the case P3
left on the VM; the recursive kernel (`fib`) exercises self-recursion
through the native call path. The 65-program differential corpus, the
mutation harness, and the new `native_calls` tests pass byte-identically
with native calls active, including the depth-limit bail-out, which
reproduces the VM's recursion error text and span exactly.

### Typed counted loops (Wave N) — where the 10× was, and what it bought

**N0 — profile first.** A paired null-cost decomposition of Helix's default
native loop path (same binary, `HELIX_NO_TYPED_LOOPS=1` vs default, n=1024,
per iteration): a null counted loop costs 1.5 ns; adding one double add
3.0 ns; adding one index load 3.6 ns; the dot loop 5.5–6.1 ns; a
conditioned max-reduction loop 5.1 ns; an integer reduction `s = s + i`
5.8 ns; the boxed VM loop 25 ns. The raw-buffer helper path (elementwise
relu/scale) runs the same dot-shaped work at 0.49–0.71 ns per element,
and the scalar recursive-call path (fib) is only ~2× behind the VM — not
an order of magnitude. So the order of magnitude lived in the *generic*
loop path: every counted loop that no helper pattern matched ran
per-instruction over boxed `Value` words with a guard around every
operation, slot loads/stores through the frame, and re-boxing at every
step. The cost is spread across loop control, arithmetic and indexing
(1.5 + 1.5 + 2.5 ns), not one hotspot, so the fix is to compile the whole
loop, not to micro-optimize an instruction.

**N1 — typed counted-loop lowering ("zero-VM loops").** Every counted
`while i < n` / `while i <= n` loop whose slots have static types `f64` /
`i64` / `bool` (or are flat/rows containers) is compiled straight to
machine code from the loop AST: the induction variable and bound live in
registers, container slots are resolved once at loop entry to raw
pointer + length, element access is raw pointer arithmetic, and values
stay unboxed for the whole loop — no per-iteration boxing, no helper
pattern matching. Bodies are arbitrary supported statements: multiple
assignments, `if` / `elif` / `else`, nested counted loops (matmul's `c`
and `k` loops), two-level row indexing `A[r][k]`, `exp` / `sqrt`. Entry
guards check slot types and container tags once; any guard failure bails
to the VM, which re-runs the function and produces the exact result,
error text and span. Bounds are checked once at loop entry when the index
is the induction variable or a loop invariant, kept per access when the
base varies, and elided entirely at sites the same-compile Z3 discharge
proved (`proto.bounds_elided`, the existing honesty gate); the compile
log reports the three counts, and the `typed_loops` CLI tests assert they
equal the verify report's verdicts. Loop bodies without nested loops are
unrolled 8× (4× with an `if`) with a scalar epilogue, in the same
operation order, so results stay bit-identical. The full spec is in
[docs/typed-loops.md](typed-loops.md); `HELIX_NO_TYPED_LOOPS=1`
restores the boxed loop for A/B.

Paired A/B, n=1024, same binary with and without the lowering, 7
interleaved timed-vs-warm pairs (µs per kernel call):

| shape | boxed loop | typed loop | speedup |
|---|---|---|---|
| dot over lists | 5.49 µs | 0.600 µs | **9.2×** |
| dot over arrays | 5.71 µs | 0.598 µs | **9.5×** |
| max-reduction loop over lists (softmax scan) | 5.06 µs | 0.389 µs | **13.0×** |
| max-reduction loop over arrays | 5.14 µs | 0.303 µs | **16.9×** |
| integer reduction `s = s + i` (lists) | 5.89 µs | 0.244 µs | **24.1×** |
| null counted loop (loop control only) | 1.48 µs | 0.041 µs | **36.3×** |
| `acc = acc + 1.0` (double add) | 3.05 µs | 0.368 µs | 8.3× |
| `acc = acc + a[i]` (one index) | 3.69 µs | 0.527 µs | 7.0× |
| full softmax over lists (exp loops lowered too) | 31.7 µs | 5.66 µs | **5.6×** |

Nested matmul over lists (the `Helix native` matmul cells), paired A/B:
n=16 47.05 → 8.55 µs (5.5×), n=32 345.8 → 38.2 µs (9.1×), n=64 2854.7 →
336.6 µs (8.5×), n=128 22.8 → 3.07 ms (7.4×), n=256 171.8 → 23.3 ms
(7.4×). Array matmul is already on the raw-buffer helper and is unchanged
(~1.0×).

**Matrix cells that move** (the `Helix native` column over lists and the
default `Helix array` dot/softmax cells; the helpers and the opt-in
tolerance-gated columns are unchanged): dot `Helix native` 1.44/2.87/5.71
µs → 0.164/0.323/0.634 µs at n=256/512/1024 (8.8×/8.9×/9.0×) and `Helix
array` 1.48/3.01/6.06 µs → 0.147/0.305/0.615 µs (10.1×/9.9×/9.9×);
softmax `Helix native` 8.07/15.63/31.48 µs → 1.91/3.50/6.97 µs
(4.2×/4.5×/4.5×); matmul `Helix native` 48.67/357.73/2775.60/22090/172989
µs → 8.97/52.89/392.2/3045.7/23961 µs at n=16..256 (5.4×/6.8×/7.1×/7.3×/7.2×).
The default exact `Helix array` dot now matches the opt-in vectorized
`Helix array+vec` cell (0.615 vs 0.607 µs at n=1024) without any
reassociation, and `Helix native` dot is within 1.4× of Rust at n=1024
(0.634 vs 0.442 µs) instead of 13× behind.

**N2 — proof.** The differential corpus grew from 116 to 141 programs:
every accepted shape (dot over lists and arrays, `<=` loops, integer
reductions, conditioned reductions with ties/negatives, `if`/`elif`/
`else` with two stores, bool slots, `and`/`or`/`not`, nested rows
matmul over lists and over arrays, `exp`/`sqrt`, NaN/inf flow, unroll and
epilogue boundaries at n=0..5 and 17, negative and zero-trip starts) and
every bail boundary (int list elements, int accumulator, float induction
variable, zero divisor at the exact iteration, bounds error, integer
overflow to big ints, `exp` overflow, short-circuit whose right side
bails, non-float row element). `crates/helix-cli/tests/typed_loops.rs`
runs each program four ways — evaluator, typed native, boxed native
(`HELIX_NO_TYPED_LOOPS=1`), and VM (`HELIX_NO_NATIVE=1`) — and requires
identical stdout, stderr and exit code; its honesty-gate test asserts the
label's `discharged by proof` count equals the verify report's discharged
site count for contracted dot (2 of 2 → 2) and matmul (4 of 4 → 4), and
0 discharged / hoisted at entry when no contracts are present.

**Honest limits.** No vectorization (the typed path is exact scalar
`f64`/`i64`; the opt-in SIMD columns stay separate); list element access
requires float elements (int lists bail to the VM's coercion); `int /
int` division, floor division / modulo, other builtins and list
allocation inside a loop stay on the boxed path (so the full softmax
cell still pays the libm `exp` call per element); the step budget is not
ticked per iteration in a lowered loop (as with the whole-loop helpers;
counted loops terminate). THREAT_MODEL hole 20 records the trust base.

### Mutation corpus 4×, cross-tool runner, and list comprehensions (N4)

Three additions in one stage:

* **Mutation corpus 4× (25 → 100 injections).** The harness now injects 100 typed AST mutations across the six example kernels: the original five classes plus arithmetic-op flips (`+` → `-`/`*`), stride bumps (`i = i + 1` → `i + 2`), branch swaps, index offsets (`a[i]` → `a[i±1]`), literal bumps, and condition negation. Catch table: 58 caught by contract clauses, 32 by the always-on runtime floor, 10 documented slips (9 in the under-contracted `mean`, plus one honest finding: `bsearch`'s miss sentinel `-1` is not pinned by its contract, so `return -2` slips). By class: flipped comparison 20 (13 contract, 7 floor), off-by-one 22 (20, 2), wrong accumulator init 16 (12, 4), swapped operand 16 (13, 3), bounds violation 26 (0, 26).
* **Cross-tool runner (mypy / pyright).** `cargo test --release --test cross_tool -- --ignored` transcribes the same 100 mutants to typed Python (`tools/cross_tool/mutants/`, 106 files including the 6 correct kernels); `python3 tools/cross_tool/run.py` runs mypy 2.5.0 and pyright 1.1.414 over them. Result: **mypy 0/100, pyright 0/100** (all 6 correct kernels clean), against Helix's 58/100 by named contract clause and 90/100 including the runtime floor. Type checkers do not catch off-by-one accumulation logic; the number is measured, not assumed.
* **List comprehensions (specified first).** `docs/list-comprehensions.md` specifies the grammar, semantics, desugaring, and differential coverage before implementation: `[expr for x in iter if cond]` (one `for`, optional `if`; multiple `for` clauses are a syntax error), desugared to the specified loop with hidden temporaries, the loop variable scoped to the comprehension. Implemented in the parser, evaluator, compiler, and VM (one new `AssertList` instruction for the non-list iterable error); 14 new differential-corpus programs (65 total) cover mapping, filters, empty iterables, shadowing, nesting, comprehensions in contracts, and every error path, byte-identically on both backends.

### Contracts feed the compiler (V2)

`@requires` facts flow into the compiler as assumed facts inside function bodies and are used to discharge bounds checks (`0 <= idx < len(obj)`) at every index site, under the path condition at that site (loop conditions, `if` branches). The discharge is a Z3 unsat check per site; the native compiler skips the bounds guard at exactly the discharged sites (the honesty gate `assert_bounds_backed` refuses any elision not backed by a discharged obligation in the same compile).

* **Counts on the example kernels** (discharged / total index sites): dot 2/2 (`a[i]`, `b[i]`), matmul 4/4 (`A[r]`, `A[r][k]`, `B[k]`, `B[k][c]`), softmax 5/5 (`xs[0]`, `xs[i]` ×4), relu 2/2 (`xs[i]` ×2), bsearch 0/2 (`a[mid]`, `a[lo]` — its requires only says sortedness, so the index is not provably in bounds), clamp 0/0 (no indexing).
* **What it buys** (paired A/B, same binary, interleaved, min of 8 pairs, 300 runs): on `scaled-dot-bounds` (the dot body with only the shape precondition, so the requires check is elided and the bounds guards are the only difference), native with bounds elided **124.0 µs** vs guards kept **130.0 µs** — **1.048×** (median 1.040×). Native vs VM-only on the same kernel is 2.45× (319.0 → 130.0 µs). On `scaled-dot` (whose kept `ensures` sum check dominates the contracted cell) the bounds gain is 1.005× — the honest dilution.
* **Miscompile guard.** The corpus is the test: every corpus and example program runs byte-identically with and without the bounds plan on both backends (`elision_keeps_corpus_byte_identical`). If the discharge were unsound and elided a guard that can fire, the native path would skip the bounds check and the differential run would diverge from the evaluator; the corpus's out-of-bounds programs are the canary. `out_of_bounds_sites_are_never_discharged` pins that bsearch's sites and an out-of-bounds program keep their checks.

### Spec-level programs (T2): the whole-module verification report

Verification is reported for the whole file, not just clause by clause. `helix verify <file.hx>` is the single human-facing command: it prints the per-file summary (functions, clauses, rungs, elided checks, coverage %) followed by the per-clause detail and the bounds report. `helix build` prints the same summary after its build line and writes a **verification manifest** (`<binary>.manifest.json`, R3) next to the binary: a machine-readable JSON document listing every function, clause, rung, elided check, and bounds site with its exact backing evidence — the discharge cache key that identifies the unsat verdict, and the Lean lemma name (`vm_refines_eval_bounded`) where the machine-checked refinement covers the fragment. `helix verify <file.hx> --manifest <path>` re-derives the manifest from the source (fresh check, bypassing the discharge cache) and compares it byte for byte; a tampered manifest is rejected with the first differing line.

```text
Helix verification report — examples/dot.hx
  functions: 1 (1 with contracts, 0 unchecked)
  clauses: 2 — 2 VERIFIED (2 elided at runtime), 0 CHECKED, 0 UNSUPPORTED
  bounds: 2 of 2 index sites discharged (native guard elided)
  coverage: 100% of clauses proven (2/2); 100% elided at runtime (2/2)
  per function:
    dot  VERIFIED 2/2 (elided)
```

Coverage is stated as two honest fractions: **clauses proven** (VERIFIED / total clauses) and **elided at runtime** (checks compiled out / total clauses). A file with no contracts reports `coverage: no contracts (unchecked)` and every function is labeled `unchecked (no contracts)`.

### Verification speed (T3): the discharge cache

The compile-time discharge is cached on disk (`$HELIX_CACHE_DIR`, else `$XDG_CACHE_HOME/helix`, else `~/.cache/helix`). The cache key is the **exact source text plus the checker version and the Z3 crate version** — the source determines the contract IR, the body walk, and the module's call sites and facts, so any byte change to the file (or a checker/Z3 upgrade) invalidates the entry; there is no partial-function invalidation. A hit returns the same verdicts a fresh compile would produce (same checker, same Z3, same source); `HELIX_NO_CACHE=1` bypasses the cache. Compiling the full seven-example set with discharge on: **0.58 s cold, 0.06 s warm** (release build, this machine).

## Vectorized native codegen (C2)

The native path has one vectorized fast path: the counted axpy loop
(`while i < n: acc = acc + a[i] * b[i]; i = i + 1`, the `dot` kernel
shape). When `HELIX_SIMD_REASSOC=1` is set, the native compiler recognizes
the loop pattern (`AxpyStep` + `IncLocalJump` + `CmpLocalJump Lt`) and
calls a runtime helper (`helix_rt_axpy_loop`) that runs the whole loop
with four independent f64 accumulators (LLVM compiles it to NEON
`fmul.2d`/`fadd.2d` on aarch64), then writes the new `acc` and `i` back.
The helper bails to the VM on anything outside the fast path (non-double
elements, out of bounds, a borrowed list, `i != ib`).

**The reassociation is opt-in and labeled, never silent.** Four
accumulators change the floating-point summation order, so the result is
not bit-identical to the scalar loop; with the flag unset (the default)
the native path stays scalar and byte-identical to the VM. With the flag
set the result is tolerance-only (max relative error < 1e-12), the same
story as the GPU reduction path. Paired A/B (release build, CPU time of
the child process minus a `print(1)` baseline, 7 interleaved pairs,
minimum of the pairs):

| kernel | scalar native | reassociated | speedup | rel diff |
|---|---|---|---|---|
| dot n=256 (4000 calls) | 6687 µs | 2383 µs | 2.81× | 6.07e-15 |
| dot n=1024 (2000 calls) | 11176 µs | 2471 µs | 4.52× | 2.84e-15 |
| matmul n=16 (200 calls) | 11216 µs | 11318 µs | 0.99× | 0 |
| matmul n=32 (60 calls) | 22643 µs | 21816 µs | 1.04× | 0 |
| softmax n=256 (400 calls) | 16090 µs | 16157 µs | 1.00× | 0 |
| softmax n=1024 (200 calls) | 30916 µs | 30694 µs | 1.01× | 0 |

Only the counted dot loop is vectorized; matmul (nested 2-D indexing) and
softmax (exp reduction) have no vectorized path and are unchanged — the
0.99–1.04× cells are noise. The realistic-size tables above were measured
with the default scalar path (the flag is off), so they are unchanged.

## Dense typed arrays (D1)

`zeros(n)` returns a dense array: a contiguous, unboxed `f64` buffer with
the same indexing surface as lists (`a[i]`, `a[i] = v`, `len(a)`, `print(a)`
formats like a list of floats). Elements are raw 8-byte doubles, not
NaN-boxed `Value` words; the native path reads and writes the buffer
directly, with the bounds guard elided exactly where the V2 discharge
proves the index in bounds and checked otherwise (same honesty gates).
Arrays are modeled like lists of `Real` in the contract fragment, so
`len(a) == n`, `a[i]`, and `forall(i, 0, n, a[i] >= 0.0)` work, `zeros(n)`
in a body is modeled as length `n` with `0.0` elements, and `helix verify`
/ the verification manifest cover array programs and array bounds sites.
The full spec (surface, semantics, error messages, representation,
contract interaction, scope) is in [docs/arrays.md](arrays.md).

**D2 — vectorized kernels over arrays.** The C2 vectorized axpy helper now
has an array fast path: it reads the raw f64 buffers directly with four
independent accumulators (LLVM emits NEON `fmul.2d`/`fadd.2d`), gated by
`HELIX_SIMD_REASSOC=1` and tolerance-only like the list path. Paired A/B
(release, child CPU time minus a one-call baseline, min of 3 interleaved
pairs, per kernel call):

| kernel | n | list native | array native | array + vectorized | array→vec |
|---|---|---|---|---|---|
| dot | 256 | 1.48 µs | 1.51 µs | 0.30 µs | 5.1× |
| dot | 512 | 2.73 µs | 2.83 µs | 0.36 µs | 7.8× |
| dot | 1024 | 5.29 µs | 5.42 µs | 0.52 µs | 10.5× |
| matmul | 16 | 49.6 µs | 47.1 µs | 46.8 µs | 1.0× |
| matmul | 64 | 2426 µs | 2398 µs | 2390 µs | 1.0× |
| softmax | 256 | 8.30 µs | 8.29 µs | 8.32 µs | 1.0× |
| softmax | 1024 | 33.3 µs | 32.6 µs | 32.8 µs | 1.0× |

The dense-array representation alone does not speed up the scalar native
path (the fused `AxpyStep`/`MatmulStep` still box and unbox each element
through the index fast path); the vectorized dot loop is where the gain
is. Elementwise loops and matmul over arrays run the scalar native path
(no vectorization or register blocking yet) — stated honestly rather than
claimed.

**D4 — verification over arrays.** Array index sites go through the same
V2 bounds discharge: `dot` over arrays discharges 2 of 2 sites under
`len(a) == n and len(b) == n`, `relu` 2 of 2, `softmax` 5 of 5, `matmul`
4 of 4, and the `@requires` clauses are VERIFIED and elided; `helix verify`
prints the array bounds report and the verification manifest lists the
array bounds sites with their discharge keys. The differential corpus
covers 30 array programs (evaluator/VM/native byte-identical) and the list
corpus is unchanged.

**D5 — raw-buffer kernel paths.** The native compiler recognizes three
counted-loop shapes over dense arrays and runs them in `extern "C"`
helpers that read and write the raw `f64` buffers directly (no NaN-boxing
per element); anything outside the fast path — a list instead of an array,
a borrowed array, a short buffer, a negative bound, an exp overflow, a
division by zero — returns 1 and the VM runs the original loop, so
semantics and error text stay the VM's:

- **Elementwise relu** (`out[i] = if xs[i] > 0.0 { xs[i] } else { 0.0 }`):
  exact, no reassociation, no tolerance gate. Mask/select shapes that do
  not match this loop stay on the scalar native path (stated honestly:
  only the relu-shaped if/else is matched).
- **Blocked matmul** over row arrays: register-blocked 4×4 i-k-j over the
  raw buffers, sequential, no BLAS, no threads. Each cell accumulates over
  k in increasing order — the same order as the scalar triple loop — so
  the result is bit-identical to the loop (no tolerance gate). The helper
  builds the result list of row arrays and the native code stores it into
  the `result` slot.
- **Softmax** over an array: max scan, sum of `exp(x - m)`, and normalize
  run over the raw buffer in the scalar loop's order; `exp` stays the
  scalar libm call per element (no vector exp), so the result is
  bit-identical to the loop (no tolerance gate).

Paired A/B (release, child CPU time minus a one-call baseline, min of 3
interleaved pairs, per kernel call; `HELIX_NO_ARRAY_HELPERS=1` runs the
scalar native loops, default runs the helpers; outputs identical):

| kernel | n | scalar native loop | raw-buffer helper | speedup |
|---|---|---|---|---|
| relu | 256 | 2.85 µs | 0.29 µs | 9.9× |
| relu | 512 | 5.63 µs | 0.38 µs | 14.8× |
| relu | 1024 | 11.15 µs | 0.53 µs | 20.9× |
| matmul | 16 | 53.3 µs | 7.10 µs | 7.5× |
| matmul | 32 | 384.1 µs | 31.9 µs | 12.1× |
| matmul | 64 | 2782 µs | 195 µs | 14.3× |
| softmax | 256 | 9.57 µs | 2.16 µs | 4.4× |
| softmax | 512 | 17.58 µs | 4.15 µs | 4.2× |
| softmax | 1024 | 38.30 µs | 8.17 µs | 4.7× |

The differential corpus gains the three kernel shapes over arrays (relu,
softmax, blocked matmul) plus the list relu (scalar path), all
byte-identical across evaluator, VM, and native; the bounds-discharge
counts above include relu's 2 of 2 sites, and `helix verify` / the
manifest cover the new kernels (relu 2 + softmax 5 + matmul 4 = 11 array
index sites discharged in the CLI test).

**E3 — softmax vector exp and the 8×4 matmul micro-kernel.** Two opt-in
variants on the D5 raw-buffer helpers:

- **Vector exp for softmax** (`HELIX_VEC_EXP=1`, tolerance-only like the
  reassociation gate): a branchless range-reduced polynomial exp
  (`x = k·ln2 + r`, degree-13 Taylor on `|r| ≤ ln2/2`, bit-built `2^k`
  scale) with max error **1 ulp** over [-700, 10] (verified by a test),
  plus four sum accumulators (reassociated sum). The default path keeps
  the scalar libm exp and stays bit-identical. Paired A/B (5 interleaved
  pairs, baseline-subtracted, per call): softmax n=256 2.79 → 2.38 µs
  (1.18×), n=512 4.48 → 4.99 µs (0.90×), n=1024 10.29 → 9.59 µs (1.07×)
  — a modest ~1.0–1.2× gain, within noise on a shared machine: Apple's
  libm exp is already fast, and the max scan and memory traffic dominate.
  The vec-exp softmax is tolerance-gated (max rel error < 1e-12 in the
  CLI test; outputs differ in the last bits).
- **8×4 matmul micro-kernel** (now the default; `HELIX_MATMUL_4X4=1`
  selects the old 4×4 for A/B): 8 rows × 4 columns per block, the 4 B
  values loaded once per k and reused across the 8 rows, 32 fp64
  accumulators; per-cell k order is unchanged, so it stays bit-identical
  to the scalar loop. Paired A/B (5 interleaved pairs): n=16 6.27 → 5.88
  µs (1.07×), n=32 26.56 → 14.63 µs (1.82×), n=64 180.1 → 73.8 µs
  (2.44×); a 3-pair run gave 1.30×/2.96×/3.50× — the machine is shared,
  but 8×4 won every pair, so it is kept.

## Cross-language matrix: pass-by-pass history

**F1 — softmax vector exp (tolerance-gated).** The opt-in `HELIX_VEC_EXP=1`
path now uses a shorter degree-10 polynomial (max relative error 3.0e-13
over [-700, 0], inside the 1e-12 tolerance gate; the degree-13 1-ulp
polynomial is kept in the history), a four-lane max scan with the same `>`
comparison semantics (bit-identical max), four sum accumulators
(reassociated sum) and a vectorizable normalize pass. Paired A/B (wall
time, long runs, 5 interleaved pairs, per call): softmax n=256 2.45 → 1.24
µs (1.97×), n=512 4.82 → 2.38 µs (2.03×), n=1024 9.69 → 4.51 µs (2.15×)
over the scalar libm path. Against Rust in the matrix: 0.934 vs 1.022 µs
(1.09×), 1.826 vs 2.179 µs (1.19×), 3.632 vs 4.170 µs (1.15×) — Helix
wins the softmax cells at all three sizes (and beats Codon, Julia, Numba,
NumPy, CPython there). The default path keeps the scalar libm exp and
stays bit-identical; the vec-exp path is covered by a tolerance test
(max rel error < 1e-12) and the 3e-13 accuracy test.

**F2 — threaded matmul (opt-in, labeled).** `HELIX_MATMUL_THREADS=N`
(default 1 = serial) splits the rows of the raw-buffer matmul across a
lazy persistent worker pool (the calling thread runs one row block); each
cell still accumulates over k in increasing order, so the result is
bit-identical to the serial path (a CLI test checks it). The serial path
also gained a 2-wide NEON 8×4 micro-kernel (separate vmulq + vaddq, no
FMA, so rounding is unchanged) and a no-canonicalization fast path when
the inputs contain no NaN (invalid operations produce the positive default
NaN, so the `Value::Float` canonicalization is a no-op; NaN inputs take
the canonicalizing path). Serial matmul improved from 57.3/391/3096 µs to
28.8/227/1916 µs at n=64/128/256. Paired wall-time numbers for the
threads (7 interleaved pairs, long runs): n=64 30.9 µs serial vs 35.3 µs
at 4 threads (0.88× — dispatch overhead ~15–20 µs ≈ the work, so the
threshold is n ≥ 128); n=128 227 → 115 µs (1.98× at 4t); n=256 1916 →
645 µs (2.97× at 4t), 379 µs (5.06× at 8t). Against NumPy's BLAS in the
matrix: matmul n=16 0.879 vs 1.632 µs (Helix wins), n=32 3.62 vs 1.79 µs
(2.0× behind), n=64 22.56 vs 3.18 µs (7.1× behind — single-digit).

**F3 — small-n dot overhead, diagnosed (resolved by H3).** A null kernel
(no loop) cost 0.260 µs/call through the VM call boundary; removing the
per-call String/Vec/arg_bits allocations (Rc name clone, stack args for
≤ 8 args, stack arg bits, direct-match builtin lookup) cut it to
0.182 µs/call (30%). At D5 the dot loop itself at n=256 was ~0.10 µs, so
the 3× deficit at n=256 (0.33 vs 0.11 µs) was the per-call VM boundary
overhead. Wave H (H1/H2/H3) removed that boundary: the null call is now
0.009 µs (H3) and the vectorized array dot is 0.076/0.138/0.255 µs at
n=256/512/1024 vs Rust 0.080/0.182/0.438 µs. The remaining dot deficit is
the default scalar list/array loop (1.45/2.87/5.39 µs and 1.50/2.86/5.66
µs), not the call boundary.

**H1/H2 — native-to-native calls and a native driver loop.** Eligible
functions compile to a fast `extern "C"` ABI (context pointer + up to 8
raw 64-bit argument words in registers, raw result word) and the module
chunk (the driver loop) compiles to a native entry that calls them
directly — no VM re-entry, no chunk lookup. Arguments are borrowed raw
`Value` words (lists/arrays are handles passed without Rc clone or
re-boxing; the callee's parameter slots alias the caller's handles and are
never written or dropped), and the result word is returned raw with
ownership transferred. A callee that is not eligible (contracts kept,
> 8 params, writes a parameter, defined later, rebound by a module-level
assignment, or a runtime error) bails out via the `FALLBACK` sentinel; the
native main bails at the start of the statement that bailed (every
statement starts with an empty stack, side effects before the bail are in
the globals array, `MakeFunc`/`StoreName` bindings are replayed up to the
resume ip) and the VM continues with the exact error/contract semantics.
The differential corpus stays byte-identical with native on and off;
`HELIX_NO_NATIVE=1` disables the path; THREAT_MODEL hole 17 documents the
ABI and the fallback protocol.

**H3 — null-call cost and dot, measured.** Paired A/B (old binary at
751f235 vs the H binary, 7 interleaved pairs, child CPU time minus a
one-call warm run, min of pairs, per call): null kernel (no loop,
contract-free) 0.183 → 0.009 µs (21.6×); null kernel with a kept contract
0.188 → 0.008 µs (24.3×) — both well under the 0.05 µs target (earlier
5-pair runs gave 0.011/0.013 µs). The list dot cells: n=256 1.593 → 1.393
µs (1.14×), n=512 3.000 → 2.770 µs (1.08×), n=1024 5.719 → 5.498 µs
(1.04×) — the call overhead was a small fraction of the scalar list loop.
The full [README matrix](../README.md#how-helix-compares) was re-measured in one session with the H binary;
the Helix columns moved as follows (paired A/B, old vs new): dot array+vec
0.267 → 0.074 µs at n=256 (3.6×), 0.353 → 0.146 (2.4×) at n=512, 0.454 →
0.259 (1.75×) at n=1024; matmul array n=16 1.036 → 0.837 µs (1.24×);
softmax array+vec n=256 1.116 → 0.936 µs (1.19×); the VM column is
unchanged (0.97–1.00×, noise). Where n=256 lands vs Rust: the vectorized
array dot is 0.076 µs vs Rust 0.080 µs in the matrix (a tie within noise;
the D5 session's Rust cell was 0.11 µs), while the default scalar list dot
is 1.45 µs vs Rust 0.080 µs (18× behind — the scalar loop, not the call
boundary).

**I1 — default exact elementwise vectorization and proof-gated integer
reductions.** Two default-path vectorizations, both exact (no tolerance
gate):

- **I1a — f64 elementwise loops over arrays.** Counted loops of the form
  `while i < n: out[i] = <expr>(a[i], b[i], s); i += 1` over dense arrays
  (copy, neg, add/sub/mul/div array-array, array-scalar, scalar-array,
  `a*s + b`, `a + b*s`) run in a raw-buffer helper (`helix_rt_ew_array`)
  by default. Each element uses the scalar loop's operations and rounding
  (no reassociation), so the result is bit-identical; LLVM auto-vectorizes
  the loops. The helper canonicalizes inputs/outputs like `Value::Float`,
  pre-scans divisors so a zero-divisor bail leaves no partial writes, and
  bails to the VM on anything outside the fast path (non-array, borrowed,
  short, non-double scalar). Paired A/B (helper vs scalar native loop,
  `HELIX_NO_ARRAY_HELPERS=1`, 5 interleaved pairs, per call): scale 1.90 →
  0.084 / 3.73 → 0.139 / 7.42 → 0.244 µs at n=256/512/1024 (22.6–30.4×);
  add 2.22 → 0.099 / 4.38 → 0.169 / 8.72 → 0.309 (22.3–28.2×); saxpy 2.60
  → 0.108 / 5.16 → 0.187 / 10.18 → 0.355 (24.2–28.7×). Outputs identical
  to the scalar loop and the evaluator; the corpus gains scale/add/saxpy/
  neg/div over arrays plus the list version (scalar path).
- **I1b — integer reductions, reassociated only where the discharge proves
  overflow-freedom.** A counted integer accumulator loop
  (`acc = acc + a[i] * b[i]`) runs with four accumulators only when the
  same-compile Z3 discharge proves `|acc0| + trip * max|g| <= i64::MAX`
  under the function's `@requires` facts (element bounds from `forall`
  facts, trip bound from the loop bound). Integer addition is exact when
  no partial sum overflows, so the reassociated result is bit-identical to
  the scalar loop; the honesty gate (`assert_overflow_backed`) ties the
  vectorization to the unsat verdict, and unprovable loops stay scalar.
  The element bound is derived by interval arithmetic from the `forall`
  facts and then verified by Z3 (unsat of `|g(k)| > M` over the loop
  range). The helper checks every element is an imm int and bails to the
  VM on non-int elements or a result outside the imm-int range (the VM
  boxes large ints or raises the exact overflow error); the default scalar
  integer path checks overflow with `smul_overflow`/`sadd_overflow` and
  bails to the VM on overflow. Paired A/B (vectorized int helper vs scalar
  int path, 5 interleaved pairs, per call): n=256 1.374 → 0.227 µs (6.05×),
  n=512 2.716 → 0.334 µs (8.13×), n=1024 5.428 → 0.652 µs (8.33×); the VM
  is 6.47/11.89/23.54 µs. `helix run` prints the overflow report
  (`OVERFLOW DISCHARGED` / `integer reduction stays scalar`); the forall
  enumeration cap was raised from 512 to 4096 so constant-range foralls at
  n=1024 verify at the call site, and the discharge cache version was
  bumped. THREAT_MODEL hole 18 documents the trust boundary.

**I2 — matmul: thread auto-pick, static row-block pool, direct row
writes.** The raw-buffer matmul helper now picks its thread count from the
problem size by default: serial below n=32 (dispatch would cost more than
the work), up to 4 threads at n=32..127, up to 8 threads at n >= 128
(capped by the available cores; the 4/8 split was re-measured in J2: with
FMA+pin, n=64 is 6.1 µs at 4 threads vs 6.9 µs at 8, and n=128 is 20.4 µs
at 8 vs 31.3 µs at 4).
`HELIX_MATMUL_THREADS=N` still overrides it (clamped 1..=16), and the
`HELIX_NATIVE_DEBUG` label reports the chosen count (`native: matmul n=64
threads=8 blocks=8` / `native: matmul n=32 serial`). The persistent pool
uses static row-block assignment (the calling thread runs blocks 0, T, 2T,
...; worker w runs w, w+T, ...) with one completion decrement per worker,
so there are no per-block atomics; a lost-wakeup race in the park path
(notify before the worker slept) was found at 16 threads on a 15-core
machine and fixed by holding the park mutex across the generation bump and
notify. The 8x4 NEON micro-kernel (4x4 for 4-row blocks; `HELIX_MATMUL_4X4=1`
selects 4x4 for A/B) writes directly into the result row arrays — no
intermediate n×n buffer or copy — and canonicalizes each output cell once
instead of per operation; rows with no NaN skip the pass, and a test
covers negative-NaN, inf and inf*0 inputs bit-for-bit against the scalar
loop. Per-cell k order is unchanged, so the result is bit-identical to the
serial path at every thread count (tested at 1/2/4/8/auto and against the
evaluator). Paired wall-time A/B (serial vs auto, 7 interleaved pairs, min
of pairs, per call): n=64 20.4 → 8.10 µs (2.5×; across runs serial
20.3–22.3 µs, auto 8.0–9.4 µs — the machine is shared and the parallel
cells are noisy); n=32 3.29 → 1.96 µs at 4 threads (1.68×; 8 threads is
worse, 2.95 µs, so n=32..127 caps at 4); n=16 stays serial (0.72 µs vs
0.86 µs at 4 threads). Against NumPy's BLAS in the matrix: n=32 1.96
vs 1.81 µs (1.08× behind, within 2×); n=64 8.10 vs 3.21 µs (2.52× behind
— the 2× target of ≤ 6.35 µs was not met in this session; the best
observed run was 6.5–6.7 µs, 2.05–2.1× behind). The non-FMA NEON kernel is at ~90% of the non-FMA instruction
limit (FMA would halve the ops but change rounding, so it is not used),
and the remaining gap is the E-core placement of some workers on the
5P+10E machine plus the result-list allocation (64 row arrays per call).

**J1 — FMA matmul micro-kernel (opt-in, tolerance-gated).**
`HELIX_MATMUL_FMA=1` selects a fused-multiply-add NEON kernel
(`vfmaq_f64`, 8x4 and 4x4) that computes `acc + a*b` with one rounding
instead of two, halving the multiply+add instruction traffic. It is not
bit-identical to the scalar loop, so it is opt-in and tolerance-gated
exactly like the vectorized dot: max relative error 2.1e-16 on the
rounding test inputs (well inside the 1e-12 gate; 1646 of 4096 cells
differ in the last bits), deterministic across thread counts, and the
default path keeps the exact no-FMA kernel and stays byte-identical to the
evaluator. Paired A/B (exact vs FMA, 7 interleaved pairs, per call):
serial n=16 0.81 → 0.64 µs (1.27×), n=32 3.32 → 2.47 (1.34×), n=64 21.18
→ 13.72 (1.54×); with the auto-picked threads n=16 0.77 → 0.71 (1.08×),
n=32 2.19 → 2.02 (1.08×), n=64 8.25 → 7.20 (1.15×). The FMA kernel has
~1.6× fewer instructions than the no-FMA kernel (the vdup and loads do
not halve), and the parallel cells are dominated by sync and E-core
placement, which J2 addresses. In the final J matrix (with J2 pinning and
J3 pooling), the FMA column is 0.606/1.792/6.226 µs vs the exact array
0.716/2.119/7.952 µs at n=16/32/64.

**J2 — performance-core preference for the pool workers (scheduling
only).** macOS has no public hard P-core pin (`THREAD_AFFINITY_POLICY`
returns `KERN_NOT_SUPPORTED` = 46 on Apple Silicon, verified at runtime),
so the pool tries, in order: (1) an affinity tag where the kernel supports
it (Intel Macs), (2) `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE)`
on the workers and the calling thread (the supported P-core preference
hint), (3) a preemptible `THREAD_TIME_CONSTRAINT_POLICY` real-time band
(the RT band runs on P-cores) when the affinity tag is unsupported.
`HELIX_NO_PIN=1` disables it for paired A/B; the debug label reports the
status (`native: matmul worker pinning: affinity_rc=46 qos_rc=0 rt_rc=0`).
Outputs are unchanged at every thread count (tested with and without
pinning). Paired A/B (pinned vs `HELIX_NO_PIN=1`, 9 interleaved pairs, per
call): n=32 exact 2.25 vs 3.53 µs (1.57×), FMA 2.08 vs 3.46 (1.66×); n=64
exact 8.73 vs 8.76 (no change), FMA 7.12 vs 8.07 (1.13×). The n=32 win is
mostly the calling thread's QoS (it was default QoS while the workers were
USER_INTERACTIVE, so the main thread was deprioritized). With pinning +
FMA, the n=64 auto-pick moved to 4 threads (6.12 µs at 4 vs 6.88 at 8;
n=128 8 threads 20.4 vs 4 threads 31.3), so the threshold is now n=32..127
→ 4 threads, n >= 128 → 8.

**J3 — row-buffer pooling for the matmul result rows.** The matmul helper
builds n row arrays per call; each `ArrayCell` owns its f64 buffer
exclusively and returns it to a bounded per-thread pool on drop (16..=4096
elements, at most 256 buffers), and the helper takes row buffers from the
pool instead of allocating fresh ones (`HELIX_NO_ROW_POOL=1` disables it
for paired A/B). Semantics are unchanged: the pool only reuses memory
after an array's last reference is dropped, so two live results never
alias (tested by mutating one result's row and checking the other is
unchanged), and outputs match the evaluator with and without the pool.
Paired A/B (pool vs `HELIX_NO_ROW_POOL=1`, 9 interleaved pairs, per call):
n=16 exact 0.69 vs 0.80 µs (1.16×), FMA 0.62 vs 0.76 (1.23×); n=32 exact
2.56 vs 4.56 (1.78×), FMA 2.30 vs 3.67 (1.60×); n=64 exact 9.34 vs 10.70
(1.15×), FMA 6.20 vs 8.20 (1.32×).

**Wave J result vs NumPy BLAS** (15 interleaved pairs, same session,
per call): n=32 exact 1.91 vs 1.82 µs (1.05× behind), FMA 1.81 vs 1.82
(parity); n=64 exact 8.25 vs 3.20 µs (2.58× behind), FMA 6.19 vs 3.20
(1.94× behind — within the 2× target, the 1.5× stretch was not met). The
default path stays the exact no-FMA kernel (bit-identical); the FMA path
is opt-in and tolerance-gated.

**K1 — large-n matmul (n=128/256 cells, 8×6 FMA blocking, 8-thread
auto-pick).** The matrix now covers matmul at n=128 and n=256 for every
language. Row blocking stays 8 rows per job over the persistent worker
pool and the auto-pick already scaled to 8 threads at n >= 128 (I2/J2);
the micro-kernel work is the FMA column blocking. The J1 8×4 FMA kernel
was compared with an 8×8 FMA kernel (32 accumulators + 3 B + 1 A = 37
registers, spills) and an 8×6 FMA kernel (24 accumulators, no spills),
paired A/B (7 interleaved pairs, long runs, per call, µs):
parallel (auto-picked 8 threads) n=128 8×4 23.82, 8×6 22.36, 8×8 22.74;
n=256 8×4 161.08, 8×6 141.95, 8×8 139.81 — 8×6 and 8×8 are within the
shared machine's noise, and 8×6 beats 8×4 by 11% at n=256; serial
(`HELIX_MATMUL_THREADS=1`) n=128 8×4 98.00, 8×6 93.89, 8×8 110.19; n=256
8×4 766.37, 8×6 727.96, 8×8 861.84 — 8×8's spills cost 13–16% on the
serial path. The default is 8×6 with 8×4 and 8×2 column tails
(`HELIX_MATMUL_8X8=1` selects the 8×8 kernel for paired A/B); per-cell k
order is unchanged, so the exact default path stays bit-identical to the
scalar loop at n=7/13/14/16/128/256 (core test: covers the 1/2/3-column
scalar tails and full 4-column blocks on rounding inputs), and the FMA
path is deterministic across thread counts and within the 1e-12 gate at
n=16/128/256 (CLI test: covers the 8×4, 8×2 and scalar column tails).
Against NumPy's BLAS in the K3 matrix (median of 3 sessions): n=128 FMA
22.84 vs 12.70 µs (1.80× behind — within 2×), n=256 FMA 145.89 vs
84.07 µs (1.74× behind — within 2×); the default exact path is 34.90 vs
12.70 (2.75× behind) and 234.18 vs 84.07 (2.79× behind) — the exact path
cannot use FMA without changing rounding, so it stays 2.8× behind. Helix
wins every n=128/256 matmul cell against the scalar implementations (next
best Julia broadcast 51.18 / 222.20 µs; Rust 1091 / 10982 µs; CPython
98342 / 808484 µs). The `Helix array mt` column (4 threads) is 44.69 /
342.07 µs vs the 8-thread auto-pick 34.90 / 234.18 µs (8 threads is 1.28×
/ 1.46× faster at n=128/256, which justifies the n >= 128 auto-pick to
8). Two harness corrections shipped with K1: the F4 warm files for the
Helix array matmul cells accidentally ran 101 kernel calls instead of the
documented one-call warm run, which made the F4/J array/fma/mt matmul
cells at n=64 about 5% low (and would have made n=128/256 10%/20% low) —
the K1 rows use fixed one-call warm files; and `helix run --max-steps N`
(default 50,000,000) lets the scalar list matmul cells at n >= 128 run,
because a single n=256 list matmul does 16.7M inner iterations and
exceeds the default safety net (the default limits are unchanged).

**K2 — list elementwise loops: freshness-gated raw-buffer path (default,
exact).** The I1a raw-buffer elementwise helper required dense arrays; the
same counted loop over lists (`out = [0.0] * n; out[i] = a[i] * 2.0`)
stayed on the scalar loop. The freshness analysis in `helix-check`
(`discharge_list_elementwise`) now proves whether the output list is a
fresh, unshared local list — created in the function body (list literal,
list repeat, list concat, comprehension) and never a parameter, never
aliased by another name, never captured (stored into another list or
passed to a call), never a call result — with a meet at branches and a
fixpoint at loops. Every counted elementwise loop gets a compile-log
label: `raw-buffer list loop (fresh unshared list 'out')`, or
`list loop stays scalar (<reason>)` with the reason spelled out
(`output 'a' is a parameter (aliased argument)`, `shared (aliased by
another name)`, `captured (stored in another list or passed to a call)`,
`not a proven fresh local list`); the summary line is `list elementwise:
N of M loops on the raw-buffer path (fresh, unshared output list)`. The
accepted assignment spans go into a same-compile plan (honesty gate
`assert_list_elementwise_backed`), and the native compiler calls
`helix_rt_ew_list` at exactly those loops; rejected loops call the
array-only helper and fall back to the VM scalar loop. A list of floats
stores the raw double bits in its `Value` buffer, so the exact same
elementwise loop (no reassociation, no tolerance gate) runs over list
storage directly. List inputs are float-pre-scanned over the loop range
before any write and bail to the VM when an element is an int, string,
bool, None, or handle — so `a[i] * 2.0` on int elements keeps the VM's
coercion, and type, zero-division, and bounds errors stay the VM's with
the loop's spans; divisor pre-scans and bounds/borrow checks also run
before any write, so the helper is all-or-nothing and a bail leaves the
output untouched. Corpus: 13 new programs cover the accept boundary
(scale, add, saxpy, fresh local input, in-place on a fresh list, partial
range, branch-merged fresh lists, int-element and NaN/inf inputs), the
reject boundary (parameter output, alias, captured in a list, captured
by a call, call result, aliased argument, branch meet), and the runtime
errors (string element, zero division, bounds); a differential test runs
the whole corpus with the plan and asserts the accepted and rejected
loops are both exercised, byte-identical across evaluator, VM, and
native. Paired A/B (helper vs `HELIX_NO_ARRAY_HELPERS=1` scalar loop, 5
interleaved pairs, per call, µs): scale 0.239/0.407/0.745 vs
2.012/3.942/7.670 at n=256/512/1024 (8.4×/9.7×/10.3×); add
0.326/0.568/1.046 vs 2.357/4.622/9.140 (7.2×/8.1×/8.7×); saxpy
0.332/0.577/1.072 vs 2.690/5.295/10.496 (8.1×/9.2×/9.8×). The list path
is slower than the array helper (scale n=1024: 0.745 vs 0.244 µs)
because of the input float pre-scan and the list allocation; the win over
the scalar list loop is the claim.

**K3 — full matrix rerun and regenerated charts.** The [README matrix](../README.md#how-helix-compares) is a
full rerun of every kernel, every size (matmul now n=16..256), and every
column with the K3 binary: median of three complete same-session runs, 3
interleaved pairs per cell, fixed one-call warm files, scalar list matmul
cells at n >= 128 with `--max-steps 1000000000` (methodology in the README). The
four static SVGs in `benchmarks/xlang/charts/` are regenerated from the
updated table by `generate_charts.py` (`matmul.svg` now has five panels,
`speedup_vs_cpython.svg` 11 categories), so the charts and the table carry
the same numbers. Stated plainly, with the best variant per kernel
(`array+vec` for dot/softmax, `array fma` for matmul): Helix wins or ties
every cell against the compiled tier (Rust, Codon, Julia loops, Julia
broadcast, Numba, NumPy) **except matmul at n=64/128/256**, where NumPy's
multithreaded Accelerate BLAS is 1.68×/1.80×/1.74× faster than the FMA
path (and 2.22×/2.75×/2.79× faster than the default exact path); at n=32
the FMA path is 1.04× ahead of NumPy (1.70 vs 1.77 µs) and the exact path
is 1.06× behind (1.88 vs 1.77 µs). Win/tie margins vs the best compiled
cell: dot 0.99×/0.74×/0.67× (Helix/best-compiled), softmax
0.91×/0.91×/0.92×, matmul n=16 0.96× (vs Julia broadcast) and n=32 0.96×
(vs NumPy). On the default exact path the honest losses are larger: dot
1.48/3.01/6.06 µs is 16–20× behind the compiled tier (the scalar loop);
matmul is 1.12× behind Julia broadcast at n=16, 1.06× behind NumPy at
n=32, and 2.22×/2.75×/2.79× behind NumPy at n=64/128/256; softmax is
1.92×/1.99×/2.04× behind Rust. Helix's scalar list columns (`native`,
`VM`) remain 4–5× ahead of CPython on matmul and far behind the compiled
tier, as expected for a bytecode/boxed-list path.

**What "beat all languages" means measurably here.** On the same
algorithms, source-file implementations and single toolchain, Helix now
wins every softmax cell at n=256/512/1024 (vs Rust, Codon, Julia, Numba,
NumPy, CPython), wins every matmul cell at n=16..256 against the scalar
implementations (Rust, Codon, Julia loops, Numba, CPython), and wins the
dot cells at n=256/512/1024 with the opt-in vectorized array path
(`Helix array+vec`, tolerance-gated: 0.076/0.138/0.255 µs vs Rust
0.080/0.182/0.438 µs — a tie at n=256 and 1.3–1.5× ahead at n=512/1024).
Honest losses that remain: the default scalar dot paths (lists and arrays:
1.44/2.87/5.71 µs and 1.48/3.01/6.06 µs) are 13–20× behind Rust/Codon/Julia
at all three sizes — the scalar loop, not the call boundary (now 0.009 µs,
H3); matmul against NumPy's multithreaded BLAS is 1.06×/2.22×/2.75×/2.79×
behind at n=32/64/128/256 on the default exact path (outside 2× from n=64),
and with the opt-in tolerance-gated FMA kernel (J1/K1) Helix is 2.63×
ahead at n=16, 1.04× ahead at n=32, and 1.68×/1.80×/1.74× behind at
n=64/128/256 (within 2× at all three; the 1.5× stretch was not met);
Helix is 1.12× behind Julia's broadcast at n=16 on the exact path (FMA
wins at n=16) and wins vs Julia broadcast at n=32..256; and no language
beats hand-tuned BLAS/cuBLAS on its home turf — that is never claimed.

**Verification story, one line each.** Helix: contracts checked at
runtime, Z3 discharge with VERIFIED/CHECKED/UNSUPPORTED labels and
unsat-backed elision, Lean refinement (bounded loops) and bounds-elision
soundness for the modeled fragment, verification manifest per build,
bounds discharge over array index sites. CPython / NumPy / Numba / Codon
/ Julia: none (optional asserts, type annotations, or JIT type checks
only). Rust: type system and borrow checker, no contracts
(`debug_assert!` is optional and unchecked by the compiler's proof
story). Dafny / F*: machine-checked contracts, but not benchmarked here.
