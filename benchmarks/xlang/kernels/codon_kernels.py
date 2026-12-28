import sys
from math import exp
from time import time_ns

def dot(a: list[float], b: list[float], n: int) -> float:
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

def matmul(A: list[list[float]], B: list[list[float]], n: int) -> list[list[float]]:
    result = []
    r = 0
    while r < n:
        row = [0.0] * n
        c = 0
        while c < n:
            cell = 0.0
            k = 0
            while k < n:
                cell = cell + A[r][k] * B[k][c]
                k = k + 1
            row[c] = cell
            c = c + 1
        result.append(row)
        r = r + 1
    return result

def softmax(xs: list[float], n: int) -> list[float]:
    m = xs[0]
    i = 1
    while i < n:
        if xs[i] > m:
            m = xs[i]
        i = i + 1
    s = 0.0
    i = 0
    while i < n:
        s = s + exp(xs[i] - m)
        i = i + 1
    out = [0.0] * n
    i = 0
    while i < n:
        out[i] = exp(xs[i] - m) / s
        i = i + 1
    return out

kernel = sys.argv[1]
n = int(sys.argv[2])
calls = int(sys.argv[3])
warm = int(sys.argv[4])
if kernel == "dot":
    xs = [float(i % 7) * 0.5 for i in range(n)]
    ys = [float(i % 5) * 0.25 for i in range(n)]
    r = dot(xs, ys, n)
    t0 = time_ns()
    for _ in range(calls):
        r = dot(xs, ys, n)
    t1 = time_ns()
    print(r, float(t1 - t0) / 1000.0)
elif kernel == "matmul":
    A = [[float((r * n + c) % 7) * 0.5 for c in range(n)] for r in range(n)]
    B = [[float((r + c) % 5) * 0.25 for c in range(n)] for r in range(n)]
    r = matmul(A, B, n)
    t0 = time_ns()
    for _ in range(calls):
        r = matmul(A, B, n)
    t1 = time_ns()
    print(r[0][0] + r[n - 1][n - 1], float(t1 - t0) / 1000.0)
else:
    xs = [float((i * 13) % 29) * 0.1 - 1.4 for i in range(n)]
    r = softmax(xs, n)
    t0 = time_ns()
    for _ in range(calls):
        r = softmax(xs, n)
    t1 = time_ns()
    print(r[0], float(t1 - t0) / 1000.0)
