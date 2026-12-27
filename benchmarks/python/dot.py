# Transcription of examples/dot.hx for the cross-language benchmark table.
# Same kernel body, same driver inputs, timed with timeit (median of repeats
# handled by the caller via number=...; this prints microseconds per call).
import time
import timeit

def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc

a = [1.0, 2.0, 3.0, 4.0]
b = [5.0, 6.0, 7.0, 8.0]
assert dot(a, b, 4) == 70.0
print(timeit.timeit(lambda: dot(a, b, 4), number=5000, timer=time.process_time) / 5000 * 1e6)
