# Helix documentation

Start with the top-level [README](../README.md) for the language tour and
the cross-language matrix.

Topic documents:

* [Grammar and semantics](language.md) — EBNF, numeric edge cases, evaluation order.
* [Verification](verification.md) — rungs, discharge, elision.
* [Backends and emitters](backends.md) — evaluator, VM, native, MLIR, Triton.
* [Performance notes](performance.md) — benchmarks and optimization history.
* [Toolchain](toolchain.md) — `fmt`, `repl`, `lsp`, error rendering.
* [Dense typed arrays](arrays.md) — `zeros(n)`, the raw `f64` buffer
  representation, array semantics across the evaluator / VM / native path,
  contracts and bounds discharge for arrays, and the raw-buffer kernel
  helpers (relu, blocked matmul, softmax).
* [Typed counted loops](typed-loops.md) — the Wave N zero-VM loop
  lowering: the typed fragment, entry guards and bail-out, the bounds
  policy tied to the same-compile discharge verdicts, unrolling, labels
  and switches.
* [List comprehensions](list-comprehensions.md) — the grammar, semantics,
  normative desugaring, scoping rules, and differential coverage of
  `[expr for x in iter if cond]`.
* [Bytecode reference](bytecode.md) — the chunk layout, the full
  instruction set (including the fused superinstructions), the
  disassembly format, and the semantics guarantees.
* [Remote runs on Nodus](remote.md) — `helix run --on nodus`: the local
  gate, the sandbox lifecycle, setup, timings and the live workflow.
* [Threat model](../THREAT_MODEL.md) — the label vocabulary (L0–L4), what
  is proven / checked / trusted per component, the enumerated known holes,
  and the never-claim list.

Project documents:

* [Contributing](../CONTRIBUTING.md) — build and test, the differential
  corpus and mutation harness, the honesty-gate rule, and PR conventions.
* [License](../LICENSE) — MIT.
