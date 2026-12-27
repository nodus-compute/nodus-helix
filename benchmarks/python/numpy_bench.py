# NumPy reference timings for the same math as the scaled kernels. NumPy is
# a different implementation of the same operations (vectorized C, pairwise
# summation order), not a transcription of the Helix loops; the table
# compares wall time for the same mathematical result at the same sizes.
import math
import time
import timeit
import numpy as np

n = 256
xs = np.array([((i % 7) * 0.5) for i in range(n)])
ys = np.array([((i % 5) * 0.25) for i in range(n)])

def scaled_dot():
    k = 0
    r = 0.0
    while k < 50:
        r = float(np.dot(xs, ys))
        k = k + 1
    return r

m = 16
A = np.array([[((r * m + c) % 7) * 0.5 for c in range(m)] for r in range(m)])
B = np.array([[((r + c) % 5) * 0.25 for c in range(m)] for r in range(m)])

def scaled_matmul():
    k = 0
    while k < 5:
        # errstate: Apple Accelerate's matmul kernel trips spurious
        # divide-by-zero flags on this platform; results are cross-checked
        # against the pure-Python transcription below.
        with np.errstate(all="ignore"):
            C = A @ B
        k = k + 1
    return C

sn = 256
sxs = np.array([((i * 13) % 29) * 0.1 - 1.4 for i in range(sn)])

def scaled_softmax():
    k = 0
    while k < 5:
        e = np.exp(sxs - sxs.max())
        p = e / e.sum()
        k = k + 1
    return p

# Cross-check the three NumPy results against the same-math pure-Python
# transcriptions before timing anything.
def _py_dot():
    r = 0.0
    for i in range(n):
        r = r + float(xs[i]) * float(ys[i])
    return r

def _py_matmul():
    R = [[0.0] * m for _ in range(m)]
    for r in range(m):
        for c in range(m):
            acc = 0.0
            for k in range(m):
                acc = acc + float(A[r][k]) * float(B[k][c])
            R[r][c] = acc
    return R

def _py_softmax():
    mm = float(sxs.max())
    ex = [math.exp(float(x) - mm) for x in sxs]
    s = sum(ex)
    return [e / s for e in ex]

assert abs(_py_dot() - scaled_dot()) < 1e-6, "numpy dot disagrees with transcription"
Cnp = scaled_matmul()
Cpy = _py_matmul()
assert all(abs(Cnp[r][c] - Cpy[r][c]) < 1e-9 for r in range(m) for c in range(m)), "numpy matmul disagrees with transcription"
assert all(abs(a - b) < 1e-12 for a, b in zip(_py_softmax(), scaled_softmax())), "numpy softmax disagrees with transcription"
d = timeit.timeit(scaled_dot, number=200, timer=time.process_time) / 200 * 1e6
mm = timeit.timeit(scaled_matmul, number=200, timer=time.process_time) / 200 * 1e6
so = timeit.timeit(scaled_softmax, number=200, timer=time.process_time) / 200 * 1e6
print(f"{d:.2f} {mm:.2f} {so:.2f}")
