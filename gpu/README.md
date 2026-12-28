# GPU differential runs — hand-written pilot (stage 6) and emitted Triton (N2)

Two differentials live here:

* **Stage 6 (pilot):** `gpu/pilot_relu.py` is a **hand-written** Triton kernel
  mirroring `examples/relu.hx`. `gpu/differential.sh` runs it on the GPU box
  and diffs against `gpu/reference/relu*.expected` (captured from the Helix
  VM). Status: RUN — PASSED on the RTX A6000 box (2026-12-27), fixed input
  and a 4096-element seeded-random round both byte-identical.
* **N2 (emitted code):** `gpu/emitted/{relu,dot,softmax,matmul}_triton.py`
  are produced by `helix emit --triton gpu/array_kernels/<kernel>.hx` (a
  test enforces they are exactly the emitter's output). `gpu/triton_differential.sh`
  runs them on the GPU box against the Helix VM references in
  `gpu/reference/*_triton_*.expected`, with inputs from
  `gpu/triton_inputs/` (regenerate with `python3 gpu/gen_triton_inputs.py`,
  seed 20261227).
* **E1 (array-fed emission):** the emitted kernels take the dense array
  buffers directly — a contiguous f64 pointer per array plus the length `n`
  as a kernel arg — matching the D1 representation. The committed emitted
  files are generated from the array kernels in `gpu/array_kernels/`, and
  the differential drivers in `gpu/triton_inputs/*.hx` build dense arrays
  (`zeros(n)`) from the literal inputs (the VM references are unchanged:
  the array kernels are bit-identical to the list kernels).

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

## C4 — improved templates and the differential result

The emitted templates now carry tile sizes and launch hints: elementwise
`BLOCK=1024, num_warps=4`; dot is a tiled reduction (`BLOCK=1024`, loop
over tiles, one final `tl.sum`, `num_warps=4`); softmax is one block sized
`next_power_of_2(n)` with `num_warps=4` (8 above 4096); matmul is a tiled
2D kernel (`BLOCK_M=32, BLOCK_N=32, BLOCK_K=16, num_warps=4`) with masked
2D loads and an outer-product accumulate (`tl.sum(a[:, :, None] *
b[None, :, :], axis=1)`; Triton 3.3's `tl.dot` rejects fp64, so the tile
product is a broadcast multiply + sum).

Differential run on the RTX A6000 box (68.209.107.211, torch 2.7.0,
triton 3.3.0, CUDA 12.8), `bash gpu/triton_differential.sh`:

| kernel | case | result |
|---|---|---|
| relu | fixed / random | BYTE-IDENTICAL / BYTE-IDENTICAL |
| dot | fixed / random | TOLERANCE-AGREE, max rel error 0.000e+00 / 1.787e-15 |
| softmax | fixed / random | TOLERANCE-AGREE, max rel error 2.164e-16 / 4.039e-16 |
| matmul | fixed / random | TOLERANCE-AGREE, max rel error 0.000e+00 / 8.723e-14 |

`TRITON DIFFERENTIAL: PASS — elementwise byte-identical; reductions agree
within 1e-12 relative error`. The first attempt used `tl.dot` for matmul
and failed on the box with `Unsupported lhs dtype fp64`; the template was
changed to the broadcast multiply + sum and the differential re-run.

## Run (on the GPU box, from the repo root)

```console
$ bash gpu/differential.sh          # stage 6 hand-written pilot
$ bash gpu/triton_differential.sh   # N2 emitted Triton kernels
```

Each script prints the box's GPU name, driver, torch/triton/CUDA versions,
the per-kernel verdicts, and a final PASS/MISMATCH line. Any mismatch is a
real result: file it, do not tune the test until it passes.
