# NumPy reference timings for the same math as the scaled kernels. NumPy is
# a different implementation of the same operations (vectorized C, pairwise
# summation order), not a transcription of the Helix loops; the table
# compares wall time for the same mathematical result at the same sizes.
#
# Prints nine numbers in this order: dot n=256, matmul n=16, softmax n=256,
# dot n=512, dot n=2048, matmul n=32, matmul n=64, softmax n=512,
# softmax n=2048. Every result is cross-checked against the pure-Python
# transcription before timing.
import math
import time
import timeit
import numpy as np


def make_dot(n):
    xs = np.array([((i % 7) * 0.5) for i in range(n)])
    ys = np.array([((i % 5) * 0.25) for i in range(n)])

    def run():
        k = 0
        r = 0.0
        while k < 50:
            r = float(np.dot(xs, ys))
            k = k + 1
        return r

    def ref():
        r = 0.0
        for i in range(n):
            r = r + float(xs[i]) * float(ys[i])
        return r

    return run, ref


def make_matmul(m):
    A = np.array([[((r * m + c) % 7) * 0.5 for c in range(m)] for r in range(m)])
    B = np.array([[((r + c) % 5) * 0.25 for c in range(m)] for r in range(m)])

    def run():
        k = 0
        C = None
        while k < 5:
            # errstate: Apple Accelerate's matmul kernel trips spurious
            # divide-by-zero flags on this platform; results are cross-checked
            # against the pure-Python transcription below.
            with np.errstate(all="ignore"):
                C = A @ B
            k = k + 1
        return C

    def ref():
        R = [[0.0] * m for _ in range(m)]
        for r in range(m):
            for c in range(m):
                acc = 0.0
                for k in range(m):
                    acc = acc + float(A[r][k]) * float(B[k][c])
                R[r][c] = acc
        return R

    return run, ref


def make_softmax(n):
    xs = np.array([((i * 13) % 29) * 0.1 - 1.4 for i in range(n)])

    def run():
        k = 0
        p = None
        while k < 5:
            e = np.exp(xs - xs.max())
            p = e / e.sum()
            k = k + 1
        return p

    def ref():
        mm = float(xs.max())
        ex = [math.exp(float(x) - mm) for x in xs]
        s = sum(ex)
        return [e / s for e in ex]

    return run, ref


cases = [
    ("dot256", make_dot(256), 200, 1e-6, "scalar"),
    ("matmul16", make_matmul(16), 200, 1e-9, "matrix"),
    ("softmax256", make_softmax(256), 200, 1e-12, "vector"),
    ("dot512", make_dot(512), 100, 1e-6, "scalar"),
    ("dot2048", make_dot(2048), 30, 1e-6, "scalar"),
    ("matmul32", make_matmul(32), 30, 1e-9, "matrix"),
    ("matmul64", make_matmul(64), 5, 1e-9, "matrix"),
    ("softmax512", make_softmax(512), 100, 1e-12, "vector"),
    ("softmax2048", make_softmax(2048), 30, 1e-12, "vector"),
]

out = []
for name, (run, ref), number, tol, shape in cases:
    got = run()
    want = ref()
    if shape == "scalar":
        assert abs(float(got) - float(want)) < tol, f"numpy {name} disagrees with transcription"
    elif shape == "matrix":
        m = len(want)
        assert all(abs(float(got[r][c]) - want[r][c]) < tol for r in range(m) for c in range(m)), (
            f"numpy {name} disagrees with transcription"
        )
    else:
        assert all(abs(float(a) - b) < tol for a, b in zip(got, want)), (
            f"numpy {name} disagrees with transcription"
        )
    t = timeit.timeit(run, number=number, timer=time.process_time) / number * 1e6
    out.append(t)

print(" ".join(f"{t:.2f}" for t in out))
