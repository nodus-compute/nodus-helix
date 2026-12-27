# Helix kernel mean transcribed to typed Python (cross-tool runner, N4)
# mutation: xs[i] -> xs[i+1] (reads past the end)
# class: bounds-violation
from math import exp, log, sqrt
def mean(xs: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 0
    while (i < n):
        acc = (acc + xs[(i + 1)])
        i = (i + 1)
    return (acc / n)

