# Helix kernel relu transcribed to typed Python (cross-tool runner, N4)
# mutation: if/else branches swapped (relu becomes -relu)
# class: swapped-operand
from math import exp, log, sqrt
def relu(xs: list[float], n: int) -> list[float]:
    out: list[float] = ([0.0] * n)
    i: int = 0
    while (i < n):
        if (xs[i] < 0.0):
            out[i] = xs[i]
        else:
            out[i] = 0.0
        i = (i + 1)
    return out

