# Helix documentation

Start with the top-level [README](../README.md) for the language tour,
verification story, benchmarks, and the cross-language matrix.

Topic documents:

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
* [Threat model](../THREAT_MODEL.md) — the label vocabulary (L0–L4), what
  is proven / checked / trusted per component, the enumerated known holes,
  and the never-claim list.

Project documents:

* [Contributing](../CONTRIBUTING.md) — build and test, the differential
  corpus and mutation harness, the honesty-gate rule, and PR conventions.
* [License](../LICENSE) — MIT.
