# GPU differential runs — hand-written pilot (stage 6) and emitted Triton (N2)

Two differentials live here:

* **Stage 6 (pilot):** `gpu/pilot_relu.py` is a **hand-written** Triton kernel
  mirroring `examples/relu.hx`. `gpu/differential.sh` runs it on the GPU box
  and diffs against `gpu/reference/relu*.expected` (captured from the Helix
  VM). Status: RUN — PASSED on the RTX A6000 box (2026-12-27), fixed input
  and a 4096-element seeded-random round both byte-identical.
* **N2 (emitted code):** `gpu/emitted/{relu,dot,softmax,matmul}_triton.py`
  are produced by `helix emit --triton examples/<kernel>.hx` (a test enforces
  they are exactly the emitter's output). `gpu/triton_differential.sh` runs
  them on the GPU box against the Helix VM references in
  `gpu/reference/*_triton_*.expected`, with inputs from
  `gpu/triton_inputs/` (regenerate with `python3 gpu/gen_triton_inputs.py`,
  seed 20261227).

## What is claimed — and what is not

* **Elementwise (relu): byte-identical.** IEEE-754 elementwise fp64 ops are
  exact and deterministic, so the emitted elementwise kernel's output is
  expected to match the Helix VM byte for byte on the same input.
* **Reductions (dot, softmax, matmul): tolerance only.** GPU tree-reductions
  reorder floating-point additions, so bit-exact agreement is not expected
  and is never claimed; the differential compares with a max relative error
  below 1e-12 and labels the result TOLERANCE-AGREE, not byte-identical.
* **Contracts stay host-side.** `@requires`/`@ensures` are checked by
  `helix run`; they are not emitted and never run on the GPU.
* **The MLIR emitter still produces text only.** `helix emit` (no flag) emits
  MLIR that nothing compiles or runs yet (THREAT_MODEL.md, "Known holes" #8).

The VM reference outputs are committed (`gpu/reference/`), so the GPU-side
check is independent of where Helix itself runs.

## Run (on the GPU box, from the repo root)

```console
$ bash gpu/differential.sh          # stage 6 hand-written pilot
$ bash gpu/triton_differential.sh   # N2 emitted Triton kernels
```

Each script prints the box's GPU name, driver, torch/triton/CUDA versions,
the per-kernel verdicts, and a final PASS/MISMATCH line. Any mismatch is a
real result: file it, do not tune the test until it passes.
