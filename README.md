<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner.svg">
    <img src="assets/banner-light.svg" alt="nodus-helix, by Nodus Compute" width="620">
  </picture>
</p>

**Python syntax, accelerator-target performance, compile-time proven contracts.**

[![CI](https://github.com/nodus-compute/nodus-helix/actions/workflows/ci.yml/badge.svg)](https://github.com/nodus-compute/nodus-helix/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust 1.100+](https://img.shields.io/badge/rust-1.100%2B-orange.svg)](https://www.rust-lang.org)

Helix is a small Python-shaped kernel DSL. Functions carry `@requires` / `@ensures` contracts, and **the compiler verifies them by default**:

* `helix run`, `helix bench`, and `helix build` run a Z3 discharge pass at compile time and print a per-clause report.
* A clause that is proven (and cannot itself raise) has its runtime check compiled out. Every other clause stays checked at runtime.
* A tree-walking evaluator and a bytecode VM are kept bit-for-bit in agreement by differential testing.
* A Cranelift native path lowers counted loops to unboxed machine code.
* A bug-injection harness shows which classic kernel bugs the contracts catch.

The trust base and known holes are in [THREAT_MODEL.md](THREAT_MODEL.md). What Helix is *not* is listed [below](#what-this-is-not).

```helix
@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc
```

The `ensures` clause is the *mathematical definition* of the dot product, not a restatement of the loop. If the loop's accumulator starts at 1.0 instead of 0.0, if a bound is off by one, or if the last element is skipped, the clause fails and Helix names the function, the clause, and the failing expression:

```text
error[contract-violation]: ensures #1 of 'dot' failed: result == sum(i, 0, n, a[i] * b[i]) is false
  --> examples/dot.hx:5:14
   |
 5 | @ensures(result == sum(i, 0, n, a[i] * b[i]))
   |              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

note: failing clause: ensures #1 of function 'dot'
```

---

## Contents

[Quick start](#quick-start) · [The language](#the-language-in-five-minutes) · [Contracts](#contracts) · [Bug-injection harness](#the-bug-injection-harness) · [How Helix compares](#how-helix-compares) · [Documentation](#documentation) · [Repository layout](#repository-layout) · [Contributing](#contributing) · [What this is not](#what-this-is-not) · [License](#license)

---

## Quick start

Requirements: a Rust toolchain (stable, 1.100+), `cargo`, and Z3's development files plus `libclang` for bindgen:

```console
# macOS (Homebrew Z3 is picked up by .cargo/config.toml)
$ brew install z3

# Ubuntu / Debian
$ sudo apt-get install -y libz3-dev libclang-dev clang
```

Build and run:

```console
$ cargo build --release
$ ./target/release/helix run examples/dot.hx          # tree-walking evaluator
70.0
$ ./target/release/helix run --vm examples/dot.hx     # bytecode compiler + stack VM
70.0
$ ./target/release/helix dis examples/dot.hx          # documented bytecode listing
$ cargo test --release --workspace                    # 210 tests, incl. the differential corpus and the bug-injection harness
```

First program — save as `hello.hx` and run `./target/release/helix run hello.hx`:

```helix
def scale(xs, n):
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = xs[i] * 2.0
        i = i + 1
    return out

print(scale([1.0, -2.0, 3.0], 3))   # [2.0, -4.0, 6.0]
```

First contract — add the mathematical definition of the function; `helix run` checks it at every call and prints the rung report on stderr:

```helix
@requires(len(xs) == n and n >= 0)
@ensures(len(result) == n and forall(i, 0, n, result[i] == xs[i] * 2.0))
def scale(xs, n):
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = xs[i] * 2.0
        i = i + 1
    return out

print(scale([1.0, -2.0, 3.0], 3))   # [2.0, -4.0, 6.0]
```

The CLI: `helix run [--vm] <file.hx>`, `helix build <file.hx> [-o out]` (writes a native executable), `helix verify <file.hx>`, `helix check [--json] <file.hx>`, `helix emit <file.hx>`, `helix bench`, `helix dis <file.hx>`, `helix --help`. `run`, `bench`, and `build` run the Z3 discharge pass at compile time and print the per-clause rung report to stderr; `verify` is the single human-facing verification report for a file; `check` is the explicit per-clause report tool. `bash demo.sh` walks every rung end to end—runtime, VM agreement, Z3 labels, the mutation harness, the Lean theorems, and the MLIR boundary. Exit codes: 0 ok, 1 runtime error (including contract violations), 2 syntax error, 64 usage error.

## The language in five minutes

Helix is the Python a kernel engineer writes, minus the parts that resist a typed core. One file is a module: top-level statements run top to bottom; `def` registers a function at its line (calling before the `def` line fails, like Python).

```helix
# literals: 42  3.5  1e-9  True  False  None  "text"
# arithmetic: + - * / % //     ( / is true division; // and % are Python floor semantics)
# comparisons: == != < <= > >=   booleans: and or not   contracts: implies
x = 7 // 2              # 3
y = -7 % 3              # 1 (sign of the divisor, like Python)
z = x < 10 and y >= 0   # True

if x > 5:
    print("big")
elif x == 5:
    print("five")
else:
    print("small")

i = 0
while i < 3:
    print(i)
    i = i + 1

def clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v

xs = [1.0, 2.0, 3.0]    # lists: literals, indexing, index assignment
xs[0] = 10.0
ys = [0.0] * 3          # replication
zs = xs + ys            # concatenation
print(len(zs))
```

Builtins: `print` (space-separated, newline), `len`, `min`, `max` (two numeric args), `abs`, `exp`, `log`, `sqrt`. That is the whole standard library.

### Deliberate deviations from Python

Helix is a *typed core under a Python-shaped surface*, and the core shows through in a few places:

* **Conditions must be bools.** `if 1:` is a type error ("if condition must be a bool, got int"). Comparisons, `and`/`or`/`not`, and contract binders produce booleans; nothing is truthy-coerced.
* **64-bit integers, checked.** Integers are `i64`; overflow is a runtime error, not silent wrapping and not a bigint promotion.
* **No chained comparisons** (`a < b < c` is a syntax error — write `a < b and b < c`), no `for` loops (use `while`), no `+=` (write `x = x + 1`), no closures, no classes, no imports, no negative indexing, no f-strings.
* **Functions are not first-class values.** `x = f` and passing functions as arguments are errors; calls are by name only.

Everything else follows Python semantics: `/` always yields a float, `//` floors toward negative infinity, `%` takes the divisor's sign, lists have reference semantics (assignment aliases; `b = a; b[0] = 9` is visible through `a`), `and`/`or` short-circuit, and `print` formats values Python-style (`1.0`, `True`, `[1, 'a', 2.5]`, `1e+20`, `1e-05`).

## Contracts

Contracts are expressions attached to a function and evaluated by the runtime — this is the *checked* floor of the verification ladder: contracts are enforced when programs run, while the static rungs above it discharge the fragment a solver or proof assistant can settle.

```helix
@requires(n == len(xs) and n > 0)
@requires(forall(i, 0, n, xs[i] >= 0.0))          # sortedness/shape/guard preconditions
@ensures(len(result) == n)
@ensures(forall(i, 0, n, result[i] == max(old(xs)[i], 0.0)))
def relu(xs, n):
    out = [0.0] * n
    ...
    return out
```

Rules:

* `@requires(cond)` clauses are checked at entry, in source order; `@ensures(cond)` clauses are checked at **every** return point, in source order. A violation aborts with `error[contract-violation]` naming the function, the clause and its ordinal, and the failing expression's source text and location.
* **`result`** names the return value and is available only in `ensures`.
* **`old(x)`** gives the pre-call value of parameter `x` — a deep snapshot, so it stays correct even if the body mutates the list. Available only in `ensures`; `old` of a non-parameter is a precise error.
* **Binder forms** make element-wise statements expressible: `forall(i, lo, hi, body)` (true iff `body` holds for every `i` in `[lo, hi)`, short-circuiting on the first false), `sum(i, lo, hi, body)` (numeric sum), `maxof(i, lo, hi, body)` (maximum; an empty range is an error). Range bounds must be ints and are evaluated once.
* Contracts see the function's **interface**: parameters (with their current, possibly rebound values), `result`, `old(...)` snapshots, module-level globals, and builtins. They may **not** call user-defined functions — contracts are pure expressions over the interface, which is what keeps them checkable and, later, provable.
* Omitting contracts entirely is fine; the function is simply *unchecked* (see labeling below).

Every function is labeled by how much is actually established:

| Label | Meaning |
|---|---|
| **verified** (clause VERIFIED and total) | Z3 proved the clause for all inputs satisfying the `requires`; its runtime check is compiled out of both backends (the proof replaces the check). |
| **checked** (has contracts, clause not elided) | The clause is evaluated at runtime on every call. A violation is a precise, attributed runtime error. This is *testing with teeth*, not proof: it says nothing about inputs you did not feed it. |
| **unchecked** (no contracts) | Only the always-on runtime floor applies (bounds, zero-division, overflow, arity, type errors). |

See [docs/verification.md](docs/verification.md) for how discharge works and what it cannot prove.

## The bug-injection harness

`cargo test --test mutation_harness` is stage 1's headline milestone. For each example kernel it applies typed **AST mutations** (never source-string patching), re-runs the mutated program, and asserts:

1. the correct program passes on **both backends** with identical output;
2. every mutant fails on both backends with **byte-identical diagnostics**;
3. mutants expected to be caught by contracts are caught by a **contract clause** (not merely by a runtime check);
4. mutants that necessarily crash first (reads past the end) are caught by the always-on runtime floor;
5. the under-contracted kernel slips its three bugs with changed outputs — asserted, not assumed.

Current catch table (100 injections): 58 caught by contract clauses, 32 by the runtime floor, 10 documented slips. By class: flipped comparison 20 (13 contract, 7 floor), off-by-one 22 (20, 2), wrong accumulator init 16 (12, 4), swapped operand 16 (13, 3), bounds violation 26 (0, 26). Mutation classes: flipped comparison, off-by-one (bound shrink, stride bump, index offset), wrong accumulator init, swapped operand (non-commutative sites only), bounds violation, arithmetic-op flip (`+` → `-`/`*`), branch swap, literal bump, condition negation. The 10 slips are 9 in the under-contracted `mean` plus one honest finding: `bsearch`'s miss sentinel `-1` is not pinned by its contract (`result == -1 implies ...` is vacuously true for `-2`), so `return -2` slips.

## How Helix compares

![dot: time per call by language, log scale](benchmarks/xlang/charts/dot.svg)
![matmul: time per call by language, log scale](benchmarks/xlang/charts/matmul.svg)
![softmax: time per call by language, log scale](benchmarks/xlang/charts/softmax.svg)
![speedup vs CPython per kernel and size, log scale](benchmarks/xlang/charts/speedup_vs_cpython.svg)

*Charts: the same numbers as the matrix table below (generated from it by `benchmarks/xlang/charts/generate_charts.py`), time per call on a log scale (lower is better) and speedup vs CPython (higher is better, 1× = parity). Helix is highlighted: the best variant (opt-in `array+vec` for dot/softmax, opt-in `array fma` for matmul) and the default exact `array` path.*

Cross-language matrix on the same three kernels (dot, matmul, softmax), the
same inputs, and the same call counts, on the Apple M5 Pro (15 cores,
macOS 27.2). Versions: Helix this repo at Wave N (typed counted-loop
lowering, release build, rustc 1.103.0-nightly), CPython 3.9.6, NumPy
2.0.2, Numba 0.60.0, Codon 0.20.9, Julia 1.13.5, Rust 1.103.0-nightly
(`rustc -O`). Every kernel is single-threaded except NumPy's `A @ B`,
which calls Accelerate's BLAS and may use multiple threads, and Helix's
array matmul at n >= 32 (I2/J2 auto-pick). The Helix columns, CPython,
both Julia columns, and Rust are the median of three full same-session
runs with the Wave N binary, 3 interleaved pairs per cell, with the
corrected one-call warm files; the Numba, Codon, and NumPy columns are
carried over unchanged from the K3 session on the same machine (those
toolchains were not installed for the Wave N re-measurement, and their
binaries and kernels did not change). The machine is shared, so the
parallel cells vary by ~20–30% between runs; the median of three sessions
is the published cell.

**Methodology.** CPU time, not wall time, for single-threaded cells.
Non-Helix tools time the kernel loop in-process with a monotonic clock
after a warmup call (so JIT compilation is excluded), minimum of 3 runs,
reported per kernel call. Helix has no in-language clock, so its cell is
the child process CPU time (user+sys) of a timed run (1 + calls kernel
calls) minus a one-call warm run, minimum of 3 interleaved pairs, divided
by calls. Multithreaded Helix cells (the matmul array cells at n >= 32,
which auto-pick threads, and the `Helix array mt` column) are wall time,
like the non-Helix columns, because CPU time would sum the worker threads.
All Helix columns are the kernel bodies without contract evaluation (the
same algorithm the other columns run); the cost of the contracts is in
the contract-overhead table in [docs/performance.md](docs/performance.md). `Helix native` is `helix run --vm` with
the Cranelift native path over lists (H: the driver loop and eligible
calls run native-to-native, no VM re-entry; Wave N: the dot/matmul/softmax
counted loops are lowered to typed unboxed machine code, see the Wave N
section in [docs/performance.md](docs/performance.md)); `Helix VM` is
`HELIX_NO_NATIVE=1`; `Helix array` is the same kernel over dense
`zeros(n)` arrays with the D5 raw-buffer helpers (relu/matmul/softmax;
8×4 NEON micro-kernel for exact matmul; serial at n=16, auto-picked 4
threads at n=32..127 and 8 at n >= 128) and, for dot/softmax, the Wave N
typed loop (the default exact path, no reassociation); `Helix array+vec` is the array
kernel with `HELIX_SIMD_REASSOC=1 HELIX_VEC_EXP=1` (the opt-in
tolerance-gated vectorized dot loop and softmax vector exp — its dot and
softmax results differ in the last bits; matmul is unaffected by those
flags and uses the same auto-pick); `Helix array mt` is
`HELIX_MATMUL_THREADS=4` (row-blocked threaded matmul, wall-time cell);
`Helix array fma` is the array kernel with `HELIX_MATMUL_FMA=1` (the
opt-in tolerance-gated FMA micro-kernel, J1/K1: 8×6 blocking with 8×4 and
8×2 column tails, 8-row blocks; its matmul results differ in the last
bits, max rel error 2.1e-16). The `Helix native`/`Helix VM` scalar list
matmul cells at n >= 128 pass `--max-steps 1000000000` because a single
n=256 list matmul exceeds the default 50M-step safety net (16.7M inner
iterations); every other cell runs with the default limits. The Helix
array matmul warm files are one-call warm runs; the F4 warm files
accidentally ran 101 calls, which made the F4/J array cells at n=64 about
5% low (and would have made n=128/256 10%/20% low) — K1 fixed them, so the
array/fma/mt matmul cells at n=16..64 differ slightly from the J table.

| kernel | n | Helix native | Helix VM | Helix array | Helix array+vec | Helix array mt | Helix array fma | CPython | Numba | Codon | Julia (loops) | Julia (broadcast) | Rust | NumPy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dot | 256 | 0.164 µs | 6.43 µs | 0.147 µs | 0.147 µs | 0.147 µs | 0.148 µs | 9.33 µs | 0.276 µs | 0.073 µs | 0.089 µs | 0.136 µs | 0.074 µs | 0.318 µs |
| dot | 512 | 0.323 µs | 12.81 µs | 0.305 µs | 0.302 µs | 0.302 µs | 0.307 µs | 19.46 µs | 0.405 µs | 0.178 µs | 0.226 µs | 0.230 µs | 0.182 µs | 0.343 µs |
| dot | 1024 | 0.634 µs | 25.01 µs | 0.615 µs | 0.607 µs | 0.608 µs | 0.608 µs | 39.26 µs | 0.665 µs | 0.425 µs | 0.512 µs | 0.358 µs | 0.442 µs | 0.600 µs |
| matmul | 16 | 8.97 µs | 152.33 µs | 0.675 µs | 0.660 µs | 0.834 µs | 0.558 µs | 204.13 µs | 1.55 µs | 2.49 µs | 2.12 µs | 0.614 µs | 2.29 µs | 1.56 µs |
| matmul | 32 | 52.89 µs | 1146.4 µs | 1.89 µs | 1.87 µs | 1.89 µs | 1.64 µs | 1571.8 µs | 8.90 µs | 16.57 µs | 12.04 µs | 2.57 µs | 16.48 µs | 1.77 µs |
| matmul | 64 | 392.2 µs | 9020.2 µs | 7.38 µs | 7.20 µs | 7.07 µs | 5.34 µs | 12273 µs | 68.48 µs | 127.50 µs | 102.81 µs | 27.58 µs | 125.94 µs | 3.19 µs |
| matmul | 128 | 3045.7 µs | 71286 µs | 35.30 µs | 35.13 µs | 46.58 µs | 22.80 µs | 100074 µs | 766.12 µs | 1259.98 µs | 1003.94 µs | 49.57 µs | 1127.83 µs | 12.70 µs |
| matmul | 256 | 23961 µs | 573116 µs | 236.34 µs | 244.52 µs | 383.86 µs | 149.98 µs | 836684 µs | 10260 µs | 11278 µs | 9965.7 µs | 237.42 µs | 10845 µs | 84.07 µs |
| softmax | 256 | 1.91 µs | 34.99 µs | 2.07 µs | 0.935 µs | 2.04 µs | 2.05 µs | 36.46 µs | 2.70 µs | 2.65 µs | 2.08 µs | 1.11 µs | 1.02 µs | 2.06 µs |
| softmax | 512 | 3.50 µs | 69.53 µs | 4.04 µs | 1.83 µs | 4.10 µs | 4.04 µs | 76.39 µs | 5.31 µs | 5.14 µs | 3.68 µs | 2.12 µs | 2.00 µs | 2.70 µs |
| softmax | 1024 | 6.97 µs | 136.81 µs | 8.13 µs | 3.63 µs | 8.14 µs | 8.18 µs | 159.50 µs | 10.57 µs | 10.26 µs | 7.34 µs | 3.96 µs | 4.04 µs | 3.91 µs |

Columns: `Helix native` = `helix run --vm` over lists (H: driver loop and
eligible calls native-to-native); `Helix VM` = `HELIX_NO_NATIVE=1`;
`Helix array` = dense arrays with the D5 raw-buffer helpers (8×4 NEON
micro-kernel for exact matmul; serial at n=16, auto-picked 4 threads at
n=32..127 and 8 at n >= 128); `Helix array+vec` = `HELIX_SIMD_REASSOC=1 HELIX_VEC_EXP=1`
(the opt-in tolerance-gated vectorized dot loop and softmax vector exp);
`Helix array mt` = `HELIX_MATMUL_THREADS=4` (row-blocked threaded matmul,
wall-time cell like the non-Helix columns); `Helix array fma` = the array
kernel with `HELIX_MATMUL_FMA=1` (the opt-in tolerance-gated FMA
micro-kernel, J1/K1: 8×6 blocking, 8×4 and 8×2 tails; matmul only, so the
dot/softmax cells are `—`; its matmul results differ in the last bits,
max rel error 2.1e-16). The Helix array cells use larger call counts
(25–230 ms of kernel work per timed run) so the timed-vs-warm CPU-time
difference is well above process startup noise; the `Helix array+vec`
cells use 5× the calls of the other array cells (25–70 ms of work) because
the vectorized cells are fast, and the `Helix VM` softmax n=1024 cell uses
1000 calls to stay under the 50M-step budget (the F4 cell had timed the
error path). The scalar list matmul cells at n >= 128 pass
`--max-steps 1000000000` to raise the 50M-step safety net for the
benchmark only.

Pass-by-pass optimization history, `helix bench` tables, and remaining losses: [docs/performance.md](docs/performance.md).

## Documentation

| Document | Covers |
|---|---|
| [Documentation index](docs/README.md) | Every topic document |
| [Grammar and semantics](docs/language.md) | EBNF, numeric and evaluation-order rules |
| [Verification](docs/verification.md) | Rungs, discharge, elision |
| [Backends](docs/backends.md) | Evaluator, VM, native, MLIR, Triton |
| [Performance](docs/performance.md) | Benchmarks and optimization history |
| [Toolchain](docs/toolchain.md) | `fmt`, `repl`, `lsp`, errors |
| [Dense typed arrays](docs/arrays.md) | `zeros(n)` and raw-buffer kernels |
| [List comprehensions](docs/list-comprehensions.md) | Grammar and desugaring |
| [Bytecode reference](docs/bytecode.md) | Instruction set |
| [Remote runs on Nodus](docs/remote.md) | `helix run --on nodus` (cargo feature `nodus`) |
| [Threat model](THREAT_MODEL.md) | What is proven, checked, or trusted |

## Repository layout

```text
crates/helix-core/    lexer, parser, ast, values, errors, evaluator,
                      bytecode compiler, VM, disassembler, mutators,
                      native codegen, raw-buffer helpers, emitters
crates/helix-check/   Z3 static discharge: VERIFIED / CHECKED / UNSUPPORTED,
                      bounds / overflow / list-freshness reports and plans
crates/helix-cli/     the `helix` binary (run, build, verify, check, emit,
                      bench, dis, fmt, repl, lsp; `run --on nodus` behind
                      the `nodus` feature) and its tests
examples/             dot, matmul, softmax, bsearch, relu, under_contracted
benchmarks/           cross-language matrix (`xlang/`), charts, Python benches
docs/                 language, verification, backends, performance, toolchain
gpu/                  Triton emission differential (GPU box, not CI)
proofs/lean/          Lean 4 refinement + bounds-elision soundness theorems
tools/                cross-tool mutant export
demo.sh               walks every rung end to end
.github/workflows/    CI (macOS + Ubuntu: build + full test suite)
LICENSE               MIT
CONTRIBUTING.md       contribution guide and honesty-gate rule
THREAT_MODEL.md       trust base, known holes, never-claim list
```

## Contributing

Every pull request states **what** changed, **why**, the **result**, and **proof** of the result. The full rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

## What this is not

Out of scope by design, listed here so nobody has to guess:

* **No static discharge beyond the fragment.** `helix check` proves what the bounded fragment covers and labels the rest CHECKED or UNSUPPORTED with reasons; nothing outside a Z3 `unsat` is ever called verified. Runtime checking is never removed.
* **No machine-checked refinement beyond the modeled fragment.** Evaluator/VM agreement is differential-tested on the whole language; the Lean development (proofs/lean, no `sorry`) refines the integer fragment — skip, assignment, sequencing, if/else, and bounded `while` loops (R1, unrolled to the syntactic trip-count bound) — and provably catches an injected compiler bug. Floats, lists, builtins, contracts, and the real VM's bytecode are outside the L3 boundary by declaration, not by silence. R2 adds the bounds-elision soundness theorem for the modeled fragment (integer lists, counted loop, one index site); the Z3 gate covers the general case. (THREAT_MODEL.md, "Known holes" #5 and #12.)
* **No GPU execution of the MLIR text, and no bit-exact claim for GPU reductions.** `helix emit` produces MLIR *text* inside a declared boundary (L4): nothing compiles or runs that MLIR yet. `helix emit --triton` (N2) emits Triton kernels for four fp64 templates that do run on a GPU box (`gpu/triton_differential.sh`); the byte-identical claim covers the elementwise kernel only, while reduction kernels (dot, softmax, matmul) reorder floating-point adds on the GPU and are compared with a tolerance. Contracts are checked host-side by `helix run`, never on the GPU. Both emitters are trusted tooling with stated boundaries, not verified backends. (THREAT_MODEL.md, "Known holes" #8.)
* **No performance claims beyond the measured tables.** The comparison section and [docs/performance.md](docs/performance.md) state exactly what was measured, on what machine, under what contention; the VM beats the tree-walking evaluator by the published ratios and sits at parity with CPython on dot while trailing on matmul and softmax. No claim outruns its table.
* **No ownership system**, no borrow checking, no concurrency.
* **No package manager, macros, or module system** beyond one file = one module.

The verification boundary is declared honestly: Helix checks contracts when programs run (L1), statically discharges the fragment Z3 can settle at compile time and elides the proven, total checks (L2), machine-checks the refinement (loop-free + bounded loops) and the bounds-elision soundness statement for the modeled fragment in Lean (L3), and declares the emitter trust boundary in writing (L4). The full trust base, hole list, and the **never-claim list** live in THREAT_MODEL.md—the never-claims, in short: never say "verified" without a rung label; never claim Python compatibility beyond the documented subset; never claim GPU/throughput leadership; never imply proofs exist where only runtime checks run; never claim the emitted backend is verified.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Pranav Varshney.
