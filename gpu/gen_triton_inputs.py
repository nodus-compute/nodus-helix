#!/usr/bin/env python3
"""Generate the Triton differential inputs and the Helix reference drivers.

Deterministic: the random cases use seed 20261227. Writes
gpu/triton_inputs/<kernel>_<case>.txt (Python literals) and
gpu/triton_inputs/<kernel>_<case>.hx (the Helix driver that produces the
reference output). Run from the repo root.
"""
import os
import random

SEED = 20261227
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "triton_inputs")
EXAMPLES = os.path.join(HERE, "..", "examples")


def kernel_def(name: str) -> str:
    lines = open(os.path.join(EXAMPLES, f"{name}.hx")).read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("def "))
    # include the contract lines above the def
    while start > 0 and lines[start - 1].startswith("@"):
        start -= 1
    end = start
    while end < len(lines) and lines[end].strip() != "":
        end += 1
    return "\n".join(lines[start:end])


def write(case: str, kernel: str, data, driver: str) -> None:
    with open(os.path.join(OUT, f"{kernel}_{case}.txt"), "w") as f:
        f.write(repr(data) + "\n")
    with open(os.path.join(OUT, f"{kernel}_{case}.hx"), "w") as f:
        f.write(kernel_def(kernel) + "\n\n" + driver + "\n")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)

    relu_fixed = [-2.0, 3.0, -0.5, 7.0]
    relu_random = [round(rng.uniform(-4.0, 4.0), 6) for _ in range(4096)]
    write("fixed", "relu", relu_fixed, "xs = %r\nprint(relu(xs, len(xs)))" % relu_fixed)
    write("random", "relu", relu_random, "xs = %r\nprint(relu(xs, len(xs)))" % relu_random)

    dot_fixed = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    dot_random = [
        [round(rng.uniform(-2.0, 2.0), 6) for _ in range(4096)],
        [round(rng.uniform(-2.0, 2.0), 6) for _ in range(4096)],
    ]
    write(
        "fixed",
        "dot",
        dot_fixed,
        "a = %r\nb = %r\nprint(dot(a, b, len(a)))" % (dot_fixed[0], dot_fixed[1]),
    )
    write(
        "random",
        "dot",
        dot_random,
        "a = %r\nb = %r\nprint(dot(a, b, len(a)))" % (dot_random[0], dot_random[1]),
    )

    softmax_fixed = [1.0, 2.0, 3.0, 4.0]
    # 128 elements: softmax's definitional ensures is O(n^3) in the contract
    # evaluator (forall i, sum j, maxof k), and larger sizes exceed the 50M
    # step budget.
    softmax_random = [round(rng.uniform(-2.0, 2.0), 6) for _ in range(128)]
    write("fixed", "softmax", softmax_fixed, "xs = %r\nprint(softmax(xs, len(xs)))" % softmax_fixed)
    write(
        "random",
        "softmax",
        softmax_random,
        "xs = %r\nprint(softmax(xs, len(xs)))" % softmax_random,
    )

    matmul_fixed = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    matmul_random = [
        [[round(rng.uniform(-2.0, 2.0), 6) for _ in range(16)] for _ in range(16)],
        [[round(rng.uniform(-2.0, 2.0), 6) for _ in range(16)] for _ in range(16)],
    ]
    write(
        "fixed",
        "matmul",
        matmul_fixed,
        "A = %r\nB = %r\nprint(matmul(A, B, len(A)))" % (matmul_fixed[0], matmul_fixed[1]),
    )
    write(
        "random",
        "matmul",
        matmul_random,
        "A = %r\nB = %r\nprint(matmul(A, B, len(A)))" % (matmul_random[0], matmul_random[1]),
    )


if __name__ == "__main__":
    main()
