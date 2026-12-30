# Backends and emitters

The evaluator, the bytecode VM, native codegen, and the MLIR and Triton emitters.

[Back to the README](../README.md)

## Two backends, one semantics

* **Evaluator** (`interp.rs`): walks the AST directly. It is the executable specification; every construct's meaning is defined by what it does here.
* **Compiler + VM** (`compile.rs`, `vm.rs`): lowers the same AST to bytecode for a stack machine. Contracts compile into their own chunks — `requires` chunks run in a prologue, `ensures` chunks run at every `Ret` — using the same slot layout in both backends (params, `$result`, `old:param` snapshots, binder temporaries).
* **Native codegen** (`native.rs`, P3 + N1 + Wave N): eligible functions (the arithmetic kernel subset, including calls to eligible callees defined earlier with no contracts, and self-recursion) are compiled with cranelift and called at the contract-checked boundary, speculatively — any slow path bails out to the VM, so semantics are exactly the VM's. Counted loops over `f64`/`i64`/`bool` slots are lowered to unboxed registers with raw pointer element access (typed counted loops, [docs/typed-loops.md](typed-loops.md)). See the P3, N1 and Wave N sections under Benchmarks.

Agreement is not accidental: both backends call the **same** value module (`value.rs`) for arithmetic, comparison, indexing, formatting, and error construction, carry **the same spans**, and run **the same limits**. `cargo test --release -p helix-core --test vm_differential` runs the 141-program differential corpus — every feature, every error kind, every contract mechanism — and asserts evaluator and VM produce identical stdout and byte-identical error renderings (and the same with the compile-time elision plans). The example kernels and all caught mutants are differential-tested the same way.

### Bytecode

47 opcodes; the full reference (operands, stack effects, superinstruction
shapes, disassembly format) is in [docs/bytecode.md](bytecode.md), and
`helix dis` prints a module's listing. A sketch of the set:

```text
constants/names   Const(idx) Null LoadLocal(s) StoreLocal(s) LoadName(n) StoreName(n)
data              MakeList(n) GetIndex SetIndex Pop
arithmetic        Add Sub Mul Div FloorDiv Mod Neg
comparison        Eq Ne Lt Le Gt Ge Not
control           Jump(t) JumpIfFalsePop(t) JumpIfFalseOrPop(t) JumpIfTrueOrPop(t) JumpIfTruePop(t)
checks            BoolCheck(ctx) AssertInt AssertList FailName(msg) FailType(msg)
calls             MakeFunc(name) Call(name, argc) CallBuiltin(id, argc) Ret
superinstructions IncLocal IncLocalJump OpLocal GetIndexLL GetIndexSL SetIndexLL
                  AxpyStep MatmulStep CmpLocalJump
```

Design notes:

* **Module scope is dynamic**: `LoadName`/`StoreName` against the globals map (with function bindings released on reassignment), exactly like the evaluator's name resolution. **Function scope uses slots**: parameters and assigned names (computed by the same `collect_assigned_names` rule the evaluator uses); other names fall back to `LoadName`.
* **Short-circuiting is compiled**, not evaluated eagerly: `and`/`or`/`implies` emit `BoolCheck` on each operand before the branch, so the strict-bool errors and evaluation order match the evaluator exactly. `a implies b` compiles as `(not a) or b`.
* **Binders compile to plain slot loops with jumps** — no special opcodes. `forall` early-exits on the first false body, matching the evaluator.
* **`MakeFunc` registers functions at their `def` line**, so a call that textually precedes its definition fails at the same program point as in the evaluator.
* **Uninitialized slots** (locals read before assignment) raise the evaluator's name error, with the slot's name recovered from the chunk's slot table.
* **Contract chunks** run in a single-frame loop (contracts cannot call user functions, so no nesting is possible); a non-bool contract result is the same `contract condition must be a bool` error the evaluator raises.

`helix dis` prints every chunk (module, functions, contracts) with constants, slot tables, jump targets, and source lines.

## MLIR emission (declared boundary)

`helix emit <file.hx>` lowers each top-level `def` to MLIR text (`func.func` over `i64`, `arith` + `scf`) that `mlir-opt` parses and verifies. The emitted file carries its own boundary header, and the boundary is deliberately narrow:

* **Inside**: straight-line + `if`/`elif`/`else` over `i64` scalars — assignment, `pass`, one comparison per condition, a single trailing `return`. `elif` chains lower to nested `scf.if`; variables assigned on some arms are yielded by every region so the post-`if` SSA state is exact.
* **Outside** (rejected with a named reason, never silently approximated): `while` loops; lists and indexing; calls; floats, strings, bools; `/ // %` (Helix floors toward −∞, MLIR `divsi` truncates toward zero — they disagree on negatives, so they are not emitted); `and`/`or`/`not` (Helix short-circuits, `arith` is eager); `return` except as the last statement.
* **Divergence declared in the header**: MLIR `arith` wraps on overflow where `helix run` raises, so values near the i64 limits may differ between the two.

Verification: the emitted module parses and canonicalizes under LLVM's `mlir-opt` — e.g. the emitted `clamp` reduces to the canonical `arith.maxsi`/`arith.minsi` idiom. Emission shares the evaluator's parser and scope rule (`collect_assigned_names`), so what is emitted is the same fragment the Lean refinement (stage 3) machine-checks; loops sit outside both boundaries by design.

## Triton emission (declared boundary, N2)

`helix emit --triton <file.hx>` lowers the four shipped kernel templates to Triton (Python) kernels plus a small driver, consuming the same parsed AST that feeds the MLIR emitter. The emitted file carries its own boundary header, and the structural validator (`validate_triton`) checks the output before it is printed: boundary header, `@triton.jit` kernel signature, `tl.load`/`tl.store`/`mask` skeleton, balanced delimiters, no dynamic-execution constructs, and the driver entry point.

* **Inside** (emitted): elementwise kernels over fp64 lists and dense arrays (`out = [0.0] * n` or `out = zeros(n)`; `while i < n: out[i] = <expr of xs[i]>`, including an `if`/`else` per element — `relu`); dot-product reductions (`acc = 0.0; while i < n: acc = acc + a[i] * b[i]` — `dot`); softmax (max scan, `sum exp(x - m)`, then `exp(x - m) / s`); matmul (the triple loop over `A[r][k] * B[k][c]`, rows as lists or dense arrays). **E1 — array-fed emission**: the emitted kernels take the dense array buffers directly — a contiguous f64 pointer per array plus the length `n` as a kernel arg — and the driver passes contiguous f64 buffers (for matmul, the row arrays are flattened into one contiguous `n*n` buffer and `n` is passed explicitly). The committed `gpu/emitted/*.py` are emitted from the array kernels in `gpu/array_kernels/`; the differential drivers in `gpu/triton_inputs/*.hx` build dense arrays (`zeros(n)`) from the literal inputs and produce the same committed VM references.
* **Outside** (rejected with a named reason): scalar/control-flow functions (`clamp`, `bsearch`), integer kernels, user calls, and anything that is not one of the four templates. Contracts are checked host-side by `helix run`, never on the GPU, and are not emitted.
* **Claim under test** (`gpu/triton_differential.sh`, run on the GPU box): the emitted elementwise kernel's output is **byte-identical** to the Helix VM reference on the same input (IEEE-754 elementwise fp64 ops are exact and deterministic); the emitted reduction kernels are compared with a **tolerance** (max relative error < 1e-12) and are never claimed byte-identical, because GPU tree-reductions reorder floating-point adds. The committed `gpu/emitted/*.py` files are exactly what `helix emit --triton` produces (a test enforces it), and the reference outputs are captured from `helix run --vm` on the same inputs.
* **C4/E2 templates** (tile sizes and launch hints): elementwise `BLOCK=1024, num_warps=4`; dot is a multi-block reduction (`BLOCK=1024`, one block per tile, `tl.sum` per tile, `tl.atomic_add` into the fp64 accumulator — works at 1M–16M elements); softmax is a two-pass multi-block kernel (stats kernel per 1024-element block, a reduce kernel combining block max/sum, a normalize kernel — works at 1M–16M elements); matmul is a tiled 2D kernel (`BLOCK_M=32, BLOCK_N=32, BLOCK_K=16, num_warps=4`) with masked 2D loads and an outer-product accumulate (`tl.sum(a[:, :, None] * b[None, :, :], axis=1)` — Triton 3.3's `tl.dot` rejects fp64, so the tile product is a broadcast multiply + sum). GPU differential on the RTX A6000 box (torch 2.7.0, triton 3.3.0, CUDA 12.8), array-fed emitted kernels vs the Helix VM references: relu fixed/random byte-identical; dot max rel error 0 / 1.935e-15; softmax 0 / 5.751e-16; matmul 0 / 8.723e-14 — all reductions TOLERANCE-AGREE (< 1e-12).
* **E2 throughput** (`gpu/throughput_bench.py`, RTX A6000, CUDA-event median of 20 runs after 5 warmups, clocks 1800→1920 MHz SM / 8001→7601 MHz mem, 30→35 °C; emitted vs hand-written reference Triton in `gpu/reference_triton.py` vs PyTorch eager, fp64, same inputs):

| kernel | n | emitted ms | ref Triton ms | PyTorch ms | emitted/ref | emitted/PyTorch | emitted GFLOP/s | max rel err vs PyTorch |
|---|---|---|---|---|---|---|---|---|
| dot | 1M | 0.0594 | 0.0584 | 0.0451 | 1.02× | 1.32× | 35.3 | 1.13e-15 |
| dot | 4M | 0.1311 | 0.1311 | 0.1167 | 1.00× | 1.12× | 64.0 | 1.76e-16 |
| dot | 16M | 0.4137 | 0.4135 | 0.3994 | 1.00× | 1.04× | 81.1 | 6.16e-16 |
| softmax | 1M | 0.2417 | 0.2417 | 13.4113 | 1.00× | 0.02× | 21.7 | 0.00e+00 |
| softmax | 4M | 0.7453 | 0.7444 | 53.5777 | 1.00× | 0.01× | 28.1 | 5.88e-16 |
| softmax | 16M | 2.8334 | 2.8334 | 214.2679 | 1.00× | 0.01× | 29.6 | 7.56e-16 |
| matmul | 512 | 1.5421 | 1.5401 | 0.6636 | 1.00× | 2.32× | 174.1 | 8.93e-11 |
| matmul | 1024 | 9.6480 | 9.6707 | 4.4861 | 1.00× | 2.15× | 222.6 | 1.71e-09 |
| matmul | 2048 | 72.0742 | 72.0558 | 31.8525 | 1.00× | 2.26× | 238.4 | 2.07e-09 |

Honest read: the emitted kernels are the same algorithms as the hand-written reference Triton (1.00–1.02×), so the emitted-vs-reference column measures codegen parity, not a win. Against PyTorch eager: dot is within 1.04–1.32× of cuBLAS; matmul is 2.15–2.32× slower than cuBLAS DGEMM (fp64 `tl.dot` is unsupported in Triton 3.3, so the Triton tile product is a broadcast multiply + sum; 174–238 GFLOP/s vs cuBLAS ~450–520); softmax is 55–76× faster than PyTorch eager's fp64 softmax on this box (13.4/53.6/214 ms for 1M/4M/16M — PyTorch's fp64 softmax is very slow here; outputs agree to 0–7.6e-16 relative error). The matmul max per-element relative error vs PyTorch (8.9e-11–2.1e-9) is cancellation-dominated on near-zero cells of random matrices, not a precision loss in the kernel.
