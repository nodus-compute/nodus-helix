# Transcription of the scaled matmul workload (n=16, 5 calls): same kernel
# body, same input construction, timed with timeit.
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

n = 16
A = [[0.0] * n for _ in range(n)]
B = [[0.0] * n for _ in range(n)]
for r in range(n):
    for c in range(n):
        A[r][c] = ((r * n + c) % 7) * 0.5
        B[r][c] = ((r + c) % 5) * 0.25

def once():
    k = 0
    while k < 5:
        C = matmul(A, B, n)
        k = k + 1
    return C

assert once() is not None
print(timeit.timeit(once, number=10, timer=time.process_time) / 10 * 1e6)
