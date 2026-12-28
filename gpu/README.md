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


## E2 — array-fed differential and first throughput numbers

Run on the RTX A6000 box (68.209.104.84, torch 2.7.0, triton 3.3.0, CUDA
12.8, driver 580.105.08), `bash gpu/triton_differential.sh` then
`python3 gpu/throughput_bench.py`:

* **Differential (array-fed emitted kernels vs Helix VM references):**
  relu fixed/random BYTE-IDENTICAL; dot max rel error 0 / 1.935e-15;
  softmax 0 / 5.751e-16; matmul 0 / 8.723e-14 — all reductions
  TOLERANCE-AGREE (< 1e-12). `TRITON DIFFERENTIAL: PASS`.
* **Templates for realistic sizes:** the emitted dot kernel is now a
  multi-block atomic reduction (one block per 1024-element tile,
  `tl.atomic_add` into the fp64 accumulator) and softmax is a two-pass
  multi-block kernel (stats / reduce / normalize over 1024-element
  blocks); the old one-block softmax could not run at 1M elements.
* **Throughput** (CUDA-event median of 20 runs after 5 warmups; clocks
  1800→1920 MHz SM, 8001→7601 MHz mem, 30→35 °C; emitted vs hand-written
  reference Triton in `gpu/reference_triton.py` vs PyTorch eager, fp64):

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

Honest read: emitted vs reference Triton is 1.00–1.02× (same algorithms,
codegen parity). Against PyTorch eager: dot within 1.04–1.32× of cuBLAS;
matmul 2.15–2.32× slower than cuBLAS DGEMM (fp64 `tl.dot` unsupported in
Triton 3.3, so the tile product is broadcast multiply + sum); softmax
55–76× faster than PyTorch eager's fp64 softmax on this box (outputs
agree to 0–7.6e-16 rel error). Matmul max per-element relative error vs
PyTorch is cancellation-dominated on near-zero cells of random matrices.
