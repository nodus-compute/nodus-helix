# Helix kernel bsearch transcribed to typed Python (cross-tool runner, N4)
# mutation: lo init 0 -> 1 (skips index 0)
# class: wrong-accumulator-init
from math import exp, log, sqrt
def bsearch(a: list[int], target: float) -> int:
    lo: int = 1
    hi: int = len(a)
    while (lo < hi):
        mid: int = ((lo + hi) // 2)
        if (a[mid] < target):
            lo = (mid + 1)
        else:
            hi = mid
    if ((lo < len(a)) and (a[lo] == target)):
        return lo
    return (-1)

