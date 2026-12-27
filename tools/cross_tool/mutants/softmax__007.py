# Helix kernel softmax transcribed to typed Python (cross-tool runner, N4)
# mutation: sum loop bound i < n -> i < n+1 (reads past the end)
# class: bounds-violation
from math import exp, log, sqrt
def softmax(xs: list[float], n: int) -> list[float]:
    m: float = xs[0]
    i: int = 1
    while (i < n):
        if (xs[i] > m):
            m = xs[i]
        i = (i + 1)
    s: float = 0.0
    i = 0
    while (i < (n + 1)):
        s = (s + exp((xs[i] - m)))
        i = (i + 1)
    out: list[float] = ([0.0] * n)
    i = 0
    while (i < n):
        out[i] = (exp((xs[i] - m)) / s)
        i = (i + 1)
    return out

