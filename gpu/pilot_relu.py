#!/usr/bin/env python3
"""Stage 6 pilot: relu semantics on the GPU via a hand-written Triton kernel.

Honest framing (see gpu/README.md): this kernel is WRITTEN BY HAND to mirror
examples/relu.hx (elementwise max(x, 0.0) on doubles). `helix emit` does not
produce Triton; nothing here claims emitted-code execution. The claim under
test is narrower: an elementwise fp64 kernel on the GPU produces byte-identical
output to the Helix VM on the same input, because IEEE-754 elementwise ops are
exact and reduction order (the thing that differs across devices) is not
involved.

Usage: pilot_relu.py [inputs_file]
  no argument  -> the fixed 4-element input from examples/relu.hx
  inputs_file  -> a Python-literal list of floats (gpu/random_inputs.txt)
"""
import ast
import sys
import torch
import triton
import triton.language as tl


@triton.jit
def relu_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x < 0.0, 0.0, x)
    tl.store(out_ptr + offs, y, mask=mask)


def helix_repr(xs: list) -> str:
    # Match Helix's float display: integral values keep a trailing `.0`.
    return "[" + ", ".join(repr(v) for v in xs) + "]"


def main() -> int:
    if not torch.cuda.is_available():
        print("gpu differential: no CUDA device visible", file=sys.stderr)
        return 2
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            xs = ast.literal_eval(f.read().strip())
    else:
        xs = [-2.0, 3.0, -0.5, 7.0]  # exactly examples/relu.hx's input
    x = torch.tensor(xs, dtype=torch.float64, device="cuda")
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, 1024),)
    relu_kernel[grid](x, out, n, BLOCK=1024)
    print(helix_repr(out.cpu().tolist()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
