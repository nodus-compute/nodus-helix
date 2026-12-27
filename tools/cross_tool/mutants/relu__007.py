# Helix kernel relu transcribed to typed Python (cross-tool runner, N4)
# mutation: xs[i] -> xs[i+1] in the else branch (reads past the end)
# class: bounds-violation
from math import exp, log, sqrt
def relu(xs: list[float], n: int) -> list[float]:
    out: list[float] = ([0.0] * n)
    i: int = 0
    while (i < n):
        if (xs[i] < 0.0):
            out[i] = 0.0
        else:
            out[i] = xs[(i + 1)]
        i = (i + 1)
    return out

