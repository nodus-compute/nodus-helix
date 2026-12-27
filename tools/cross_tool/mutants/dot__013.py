# Helix kernel dot transcribed to typed Python (cross-tool runner, N4)
# mutation: loop condition negated (loop never runs)
# class: flipped-comparison
from math import exp, log, sqrt
def dot(a: list[float], b: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 0
    while (not (i < n)):
        acc = (acc + (a[i] * b[i]))
        i = (i + 1)
    return acc

