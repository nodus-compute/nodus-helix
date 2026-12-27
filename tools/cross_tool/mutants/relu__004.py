# Helix kernel relu transcribed to typed Python (cross-tool runner, N4)
# mutation: loop bound i < n -> i < n+1 (reads past the end)
# class: bounds-violation
from math import exp, log, sqrt
def relu(xs: list[float], n: int) -> list[float]:
    out: list[float] = ([0.0] * n)
    i: int = 0
    while (i < (n + 1)):
        if (xs[i] < 0.0):
            out[i] = 0.0
        else:
            out[i] = xs[i]
        i = (i + 1)
    return out

