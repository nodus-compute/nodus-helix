# Helix kernel dot transcribed to typed Python (cross-tool runner, N4)
# mutation: b[i] -> b[i-1] (negative index at i=0)
# class: bounds-violation
from math import exp, log, sqrt
def dot(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 0
    while (i < n):
        acc = (acc + (a[i] * b[(i + -1)]))
        i = (i + 1)
    return acc

