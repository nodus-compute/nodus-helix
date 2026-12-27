# Helix kernel dot transcribed to typed Python (cross-tool runner, N4)
# mutation: stride i = i + 1 -> i + 2 (skips elements)
# class: off-by-one
from math import exp, log, sqrt
def dot(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 0
    while (i < n):
        acc = (acc + (a[i] * b[i]))
        i = (i + 2)
    return acc

