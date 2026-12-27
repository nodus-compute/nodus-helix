# Helix kernel mean transcribed to typed Python (cross-tool runner, N4)
# mutation: loop condition negated (returns 0.0, slips by design)
# class: flipped-comparison
from math import exp, log, sqrt
def mean(xs: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 0
    while (not (i < n)):
        acc = (acc + xs[i])
        i = (i + 1)
    return (acc / n)

