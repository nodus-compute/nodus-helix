# Contributing to Helix

Thanks for taking a look. Helix is a small Python-shaped kernel DSL with
compile-time contract discharge; the project's most valuable asset is
honesty in its labels, so contributions are judged first on whether they
keep the evidence and the claims in step.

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
not the gate. Compile-log labels and README/THREAT_MODEL claims must
match what the code actually does; update `THREAT_MODEL.md` when a trust
boundary or a known hole changes.

## Pull requests

* One focused change per PR; keep the workspace suite green
  (`cargo test --release --workspace`) and the charts test green.
* If you change the benchmark matrix in `README.md`, regenerate the
  charts with `python3 benchmarks/xlang/charts/generate_charts.py` and
  commit the updated SVGs; the charts are generated from the table.
* Benchmark numbers must come from actual runs on the stated machine;
  never tune, extrapolate, or hand-edit a measured cell. State the
  measurement conditions (sessions, pairs, machine) and any loss plainly.
* Do not weaken or delete an existing test to make a change pass. Add
  tests for the new behavior, including its bail/error paths.
* Keep scratch files out of commits; do not commit secrets or
  machine-specific paths outside `.cargo/config.toml`'s documented
  Homebrew defaults.
* Commit messages should say what changed, why, and what was measured
  (the existing history is the template).
