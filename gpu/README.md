# Stage 6 — GPU differential runs (pilot kernels vs the Helix VM)

**Status: RUN — PASSED.** The original box (68.209.104.183) was terminated on cost
grounds; the Captain provided a replacement (RTX A6000, ubuntu@68.209.104.245,
torch 2.7.0 / triton 3.3.0 / CUDA 12.8). `gpu/differential.sh` ran there on
2026-12-27: fixed input AND a 4096-element seeded-random round (seed 20261227)
both **byte-identical** to the Helix VM reference.

## What is claimed here — and what is not

`gpu/pilot_relu.py` is a **hand-written** Triton kernel mirroring
`examples/relu.hx` (elementwise `max(x, 0.0)` on doubles). It is a bridge for
this differential experiment, **not emitted code**: `helix emit` produces MLIR
text only, and no Helix path compiles or executes GPU code (see
THREAT_MODEL.md, "Known holes" #8).

The claim under test is deliberately narrow:

* an **elementwise** fp64 kernel on the GPU produces **byte-identical** output
  to the Helix VM on the same input. This is a fair comparison because
  IEEE-754 elementwise ops are exact and deterministic — the thing that
  normally differs across devices (reduction order) is not involved.
* Reduction kernels (dot, matmul, softmax) are **excluded** from the
  byte-identical claim: GPU tree-reductions reorder floating-point adds, so
  bit-exact agreement is not expected and will not be claimed. They would
  need a tolerance-based comparison, labeled as such.

The VM reference output is committed (`gpu/reference/relu.expected`, captured
from `helix run examples/relu.hx` on the reference machine), so the GPU-side
check is independent of where Helix itself runs.

## Run (on the GPU box, from the repo root)

```console
$ bash gpu/differential.sh
== box ==
...
DIFFERENTIAL: BYTE-IDENTICAL — GPU output matches the Helix VM on the pilot kernel
```

The script prints the box's GPU name, driver, torch/triton/CUDA versions, the
kernel's output, and the diff verdict. Any mismatch is a real result: file it,
do not tune the test until it passes.
