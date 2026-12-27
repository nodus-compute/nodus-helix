# Helix kernel dot transcribed to typed Python (cross-tool runner, N4)
# mutation: accumulator init 0.0 -> 1.0
# class: wrong-accumulator-init
from math import exp, log, sqrt
def dot(a: list[float], b: list[float], n: int) -> float:
    acc: float = 1.0
    i: int = 0
    while (i < n):
        acc = (acc + (a[i] * b[i]))
        i = (i + 1)
    return acc

