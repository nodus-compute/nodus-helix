# Transcription of the scaled matmul driver at n=32: inputs built once, then
# the kernel called 5 times — the same workload as `helix bench`'s
# scaled-matmul-32 row.
import time
import timeit

def matmul(A, B, n):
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
        result = result + [row]
        r = r + 1
    return result

n = 32
A = []
r = 0
while r < n:
    row = [0.0] * n
    c = 0
    while c < n:
        row[c] = ((r * n + c) % 7) * 0.5
        c = c + 1
    A = A + [row]
    r = r + 1
B = []
r = 0
while r < n:
    row = [0.0] * n
    c = 0
    while c < n:
        row[c] = ((r + c) % 5) * 0.25
        c = c + 1
    B = B + [row]
    r = r + 1

def once():
    k = 0
    C = None
    while k < 5:
        C = matmul(A, B, n)
        k = k + 1
    return C

assert once() is not None
print(timeit.timeit(once, number=10, timer=time.process_time) / 10 * 1e6)
