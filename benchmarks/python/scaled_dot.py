# Transcription of the scaled dot driver: n=256 inputs built once, then the
# kernel called 50 times — the same workload as `helix bench`'s scaled row.
import time
import timeit

def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

n = 256
xs = [0.0] * n
ys = [0.0] * n
for i in range(n):
    xs[i] = (i % 7) * 0.5
    ys[i] = (i % 5) * 0.25

def once():
    k = 0
    r = 0.0
    while k < 50:
        r = dot(xs, ys, n)
        k = k + 1
    return r

assert once() is not None
print(timeit.timeit(once, number=20, timer=time.process_time) / 20 * 1e6)
