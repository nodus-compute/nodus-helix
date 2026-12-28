import sys, math, time
import numpy as np
from numba import njit

@njit
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

@njit
def matmul(A, B, n):
    result = np.zeros((n, n), dtype=np.float64)
    r = 0
    while r < n:
        c = 0
        while c < n:
            cell = 0.0
            k = 0
            while k < n:
                cell = cell + A[r, k] * B[k, c]
                k = k + 1
            result[r, c] = cell
            c = c + 1
        r = r + 1
    return result

@njit
def softmax(xs, n):
    m = xs[0]
    i = 1
    while i < n:
        if xs[i] > m:
            m = xs[i]
        i = i + 1
    s = 0.0
    i = 0
    while i < n:
        s = s + math.exp(xs[i] - m)
        i = i + 1
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = math.exp(xs[i] - m) / s
        i = i + 1
    return out

def build(kernel, n):
    if kernel == "dot":
        xs = np.array([(i % 7) * 0.5 for i in range(n)], dtype=np.float64)
        ys = np.array([(i % 5) * 0.25 for i in range(n)], dtype=np.float64)
        return (xs, ys)
    if kernel == "matmul":
        A = np.array([[((r * n + c) % 7) * 0.5 for c in range(n)] for r in range(n)], dtype=np.float64)
        B = np.array([[((r + c) % 5) * 0.25 for c in range(n)] for r in range(n)], dtype=np.float64)
        return (A, B)
    xs = np.array([((i * 13) % 29) * 0.1 - 1.4 for i in range(n)], dtype=np.float64)
    return (xs,)

def call(kernel, args, n):
    if kernel == "dot":
        return dot(args[0], args[1], n)
    if kernel == "matmul":
        return matmul(args[0], args[1], n)
    return softmax(args[0], n)

kernel, n, calls, warm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
args = build(kernel, n)
r = call(kernel, args, n)  # warmup (JIT compiles here)
t0 = time.perf_counter_ns()
for _ in range(calls):
    r = call(kernel, args, n)
t1 = time.perf_counter_ns()
if kernel == "matmul":
    res = r[0][0] + r[n - 1][n - 1]
elif kernel == "softmax":
    res = r[0]
else:
    res = r
print(res, (t1 - t0) / 1000.0)
