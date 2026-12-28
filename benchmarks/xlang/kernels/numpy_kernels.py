import sys, time
import numpy as np

def build(kernel, n):
    if kernel == "dot":
        xs = np.array([(i % 7) * 0.5 for i in range(n)])
        ys = np.array([(i % 5) * 0.25 for i in range(n)])
        return (xs, ys)
    if kernel == "matmul":
        A = np.array([[((r * n + c) % 7) * 0.5 for c in range(n)] for r in range(n)])
        B = np.array([[((r + c) % 5) * 0.25 for c in range(n)] for r in range(n)])
        return (A, B)
    xs = np.array([((i * 13) % 29) * 0.1 - 1.4 for i in range(n)])
    return (xs,)

def call(kernel, args, n):
    if kernel == "dot":
        return float(np.dot(args[0], args[1]))
    if kernel == "matmul":
        with np.errstate(all="ignore"):
            return args[0] @ args[1]
    xs = args[0]
    e = np.exp(xs - xs.max())
    return e / e.sum()

kernel, n, calls, warm = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
args = build(kernel, n)
r = call(kernel, args, n)
t0 = time.perf_counter_ns()
for _ in range(calls):
    r = call(kernel, args, n)
t1 = time.perf_counter_ns()
if kernel == "matmul":
    res = float(r[0][0] + r[n - 1][n - 1])
elif kernel == "softmax":
    res = float(r[0])
else:
    res = float(r)
print(res, (t1 - t0) / 1000.0)
