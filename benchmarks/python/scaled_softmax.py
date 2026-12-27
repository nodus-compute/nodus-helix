# Transcription of the scaled softmax workload (n=256, 5 calls): same
# numerically stable kernel body, same input construction, timeit.
import time
import timeit
import math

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

n = 256
xs = [0.0] * n
for i in range(n):
    xs[i] = ((i * 13) % 29) * 0.1 - 1.4

def once():
    k = 0
    while k < 5:
        p = softmax(xs, n)
        k = k + 1
    return p

assert once() is not None
print(timeit.timeit(once, number=10, timer=time.process_time) / 10 * 1e6)
