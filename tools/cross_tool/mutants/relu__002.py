# Helix kernel relu transcribed to typed Python (cross-tool runner, N4)
# mutation: negative branch writes 1.0 instead of 0.0
# class: wrong-accumulator-init
from math import exp, log, sqrt
def relu(xs: list[float], n: int) -> list[float]:
    out: list[float] = ([0.0] * n)
    i: int = 0
    while (i < n):
        if (xs[i] < 0.0):
            out[i] = 1.0
        else:
            out[i] = xs[i]
        i = (i + 1)
    return out

