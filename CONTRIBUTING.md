# Contributing to Helix

Thanks for taking a look. Helix is a small Python-shaped kernel DSL with
compile-time contract discharge; the project's most valuable asset is
honesty in its labels, so contributions are judged first on whether they
keep the evidence and the claims in step.

## The four rules

Every pull request and every commit that changes behavior, performance, or a
claim answers these four, in this order. A pull request missing any of them is
not reviewed.

| # | Section | What it must contain | Not accepted |
|---|---|---|---|
| 1 | **What changed** | The files, functions, or behavior you changed. One change per pull request. | "Various fixes", unrelated edits bundled together |
| 2 | **Why** | The bug, limitation, or measurement that made the change necessary. Link the issue if there is one. | "Cleanup", "should be faster" |
| 3 | **Result** | What is different now, stated as before and after. Include losses and regressions. | Expected or estimated outcomes |
| 4 | **Proof** | Evidence anyone can check, from the commit under review. | "Works on my machine", results from an older commit |

What counts as proof:

| Change | Proof required |
|---|---|
| Bug fix | A test that fails without the fix and passes with it, plus a green CI run |
| Language feature or fast path | Corpus programs on both the accept and reject boundary, plus a green CI run |
| Performance | Paired A/B numbers from real runs, with machine, build, pair count, and the command |
| Verification label or optimization plan | Green honesty gates and a byte-identical corpus |
| Docs only | The source for any claim or number (file, test, or run link) |

Example:

```markdown
## What changed
`IncLocalJump` fuses `i = i + 1` with the loop back-edge (`compile.rs`).

## Why
Profiling showed two dispatches per iteration that always run together.

## Result
scaled-dot VM: 441 -> 406 us (1.09x). Other kernels unchanged.

## Proof
CI run: <link>. 6 interleaved A/B pairs, 300 runs per cell, <machine>, release build.
```

## Build and test

Requirements: a Rust toolchain (stable, tested on 1.100+), `cargo`, and
Z3's development files plus `libclang` for bindgen.

```console
# macOS (Homebrew Z3 is picked up by .cargo/config.toml)
$ brew install z3
$ cargo build --release

# Ubuntu / Debian
$ sudo apt-get install -y libz3-dev libclang-dev clang
$ Z3_SYS_Z3_HEADER=/usr/include/z3.h cargo build --release
```

The full suite (unit, differential, checker, CLI, charts):

```console
$ cargo test --release --workspace
```

CI runs the same two commands on macOS and Ubuntu for every push and
pull request (`.github/workflows/ci.yml`); there are no GPU steps.

## The differential corpus

`crates/helix-core/tests/common/corpus.rs` is the shared corpus: one
program per language feature, error kind, contract mechanism, and kernel
shape. `cargo test --release -p helix-core --test vm_differential` runs
every program on the tree-walking evaluator and the bytecode VM and
asserts identical stdout and byte-identical error renderings. The same
corpus is run with and without the compile-time elision plans
(`elision_keeps_corpus_byte_identical`,
`list_elementwise_plan_keeps_corpus_byte_identical`), so a plan that
changes observable behavior fails the suite.

When you add a language feature or a fast path, add a corpus program that
exercises both the accept boundary and the reject boundary (see the K2
list elementwise programs for the pattern), and keep the existing
programs byte-identical.

## The mutation harness

`cargo test --release -p helix-core --test mutation_harness` injects
typed AST mutations into the example kernels and checks that the
contracts catch the classic kernel bugs, with every catch byte-identical
across the evaluator and the VM. `crates/helix-core/tests/cross_tool.rs`
checks the committed cross-tool mutant export matches the exporter.

## Honesty gates

Every optimization that could change observable behavior must either be
provably semantics-preserving (bit-identical, tested) or be opt-in and
tolerance-gated with a stated bound. The compile-time plans are backed by
honesty gates that refuse an elision the same compile did not prove:

* `assert_elision_backed` — VERIFIED clauses only (Z3 `unsat`);
* `assert_bounds_backed` — discharged bounds sites only;
* `assert_overflow_backed` — overflow-free integer reductions only;
* `assert_list_elementwise_backed` — fresh, unshared list outputs only.

**Rule: any change to a label, a plan, or an optimization must keep the
honesty gates green and the corpus byte-identical on the default paths.**
If a label would outrun its evidence, change the label or the evidence,
not the gate. Compile-log labels and README, `docs/`, and THREAT_MODEL claims must
match what the code actually does; update `THREAT_MODEL.md` when a trust
boundary or a known hole changes.

## Pull request checklist

* Fill in all four sections of the pull request template.
* CI is green on macOS and Ubuntu for the latest commit.
* No existing test is weakened or deleted to make a change pass. New behavior
  has tests, including its bail and error paths.
* If you change the benchmark matrix in `README.md`, regenerate the charts with
  `python3 benchmarks/xlang/charts/generate_charts.py` and commit the SVGs.
* Benchmark numbers come from actual runs on the stated machine. Never tune,
  extrapolate, or hand-edit a measured cell.
* No scratch files, secrets, or machine-specific paths (other than the
  documented Homebrew defaults in `.cargo/config.toml`).
* Commit messages say what changed, why, and what was measured.
