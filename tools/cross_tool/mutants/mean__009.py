# Helix kernel mean transcribed to typed Python (cross-tool runner, N4)
# mutation: counter init 0 -> 1 (skips first element, slips)
# class: wrong-accumulator-init
from math import exp, log, sqrt
def mean(xs: list[float], n: int) -> float:
    acc: float = 0.0
    i: int = 1
    while (i < n):
        acc = (acc + xs[i])
        i = (i + 1)
    return (acc / n)

