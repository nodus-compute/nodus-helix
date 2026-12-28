#!/usr/bin/env python3
"""Generate the Triton differential inputs and the Helix reference drivers.

Deterministic: the random cases use seed 20261227. Writes
gpu/triton_inputs/<kernel>_<case>.txt (Python literals) and
gpu/triton_inputs/<kernel>_<case>.hx (the Helix driver that produces the
reference output). E1: the kernels are the dense-array versions in
gpu/array_kernels/ and the drivers build dense arrays (zeros(n)) from the
literal inputs, matching the D1 representation the emitted Triton kernels
take directly. Run from the repo root.
"""
import os
import random

SEED = 20261227
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "triton_inputs")
ARRAY_KERNELS = os.path.join(HERE, "array_kernels")


def kernel_def(name: str) -> str:
    lines = open(os.path.join(ARRAY_KERNELS, f"{name}.hx")).read().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("def "))
    # include the contract lines above the def
    while start > 0 and lines[start - 1].startswith("@"):
        start -= 1
    end = start
    while end < len(lines) and lines[end].strip() != "":
        end += 1
    return "\n".join(lines[start:end])


def fill_array(name: str, data) -> str:
    return (
        f"{name}_data = {data!r}\n"
        f"{name} = zeros(len({name}_data))\n"
        f"i = 0\n"
        f"while i < len({name}_data):\n"
        f"    {name}[i] = {name}_data[i]\n"
        f"    i = i + 1\n"
    )


def fill_rows(name: str, rows) -> str:
    return (
        f"{name}_rows = {rows!r}\n"
        f"{name} = []\n"
        f"r = 0\n"
        f"while r < len({name}_rows):\n"
        f"    row = zeros(len({name}_rows[r]))\n"
        f"    c = 0\n"
        f"    while c < len({name}_rows[r]):\n"
        f"        row[c] = {name}_rows[r][c]\n"
        f"        c = c + 1\n"
        f"    {name} = {name} + [row]\n"
        f"    r = r + 1\n"
    )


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
    write("fixed", "relu", relu_fixed, fill_array("xs", relu_fixed) + "print(relu(xs, len(xs)))")
    write("random", "relu", relu_random, fill_array("xs", relu_random) + "print(relu(xs, len(xs)))")

    dot_fixed = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    dot_random = [
        [round(rng.uniform(-2.0, 2.0), 6) for _ in range(4096)],
        [round(rng.uniform(-2.0, 2.0), 6) for _ in range(4096)],
    ]
    write(
        "fixed",
        "dot",
        dot_fixed,
        fill_array("a", dot_fixed[0]) + fill_array("b", dot_fixed[1]) + "print(dot(a, b, len(a)))",
    )
    write(
        "random",
        "dot",
        dot_random,
        fill_array("a", dot_random[0]) + fill_array("b", dot_random[1]) + "print(dot(a, b, len(a)))",
    )

    softmax_fixed = [1.0, 2.0, 3.0, 4.0]
    # 128 elements: softmax's definitional ensures is O(n^3) in the contract
    # evaluator (forall i, sum j, maxof k), and larger sizes exceed the 50M
    # step budget.
    softmax_random = [round(rng.uniform(-2.0, 2.0), 6) for _ in range(128)]
    write("fixed", "softmax", softmax_fixed, fill_array("xs", softmax_fixed) + "print(softmax(xs, len(xs)))")
    write(
        "random",
        "softmax",
        softmax_random,
        fill_array("xs", softmax_random) + "print(softmax(xs, len(xs)))",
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
        fill_rows("A", matmul_fixed[0]) + fill_rows("B", matmul_fixed[1]) + "print(matmul(A, B, len(A)))",
    )
    write(
        "random",
        "matmul",
        matmul_random,
        fill_rows("A", matmul_random[0]) + fill_rows("B", matmul_random[1]) + "print(matmul(A, B, len(A)))",
    )


if __name__ == "__main__":
    main()
