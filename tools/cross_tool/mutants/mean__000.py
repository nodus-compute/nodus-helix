# Helix kernel mean transcribed to typed Python (cross-tool runner, N4)
# mutation: accumulator init 0.0 -> 1.0 (slips by design)
# class: wrong-accumulator-init
from math import exp, log, sqrt
def mean(xs: list[float], n: int) -> float:
    acc: float = 1.0
    i: int = 0
    while (i < n):
        acc = (acc + xs[i])
        i = (i + 1)
    return (acc / n)

