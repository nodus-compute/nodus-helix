# Helix kernel mean transcribed to typed Python (cross-tool runner, N4)
# mutation: loop bound skips last element (slips by design)
# class: off-by-one
from math import exp, log, sqrt
def mean(xs: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 0
    while (i < (n - 1)):
        acc = (acc + xs[i])
        i = (i + 1)
    return (acc / n)

