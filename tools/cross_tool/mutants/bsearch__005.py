# Helix kernel bsearch transcribed to typed Python (cross-tool runner, N4)
# mutation: loop bound lo < hi -> lo < hi - 1 (misses the last gap)
# class: off-by-one
from math import exp, log, sqrt
def bsearch(a: list[int], target: float) -> int:
    lo: int = 0
    hi: int = len(a)
    while (lo < (hi + -1)):
        mid: int = ((lo + hi) // 2)
        if (a[mid] < target):
            lo = (mid + 1)
        else:
            hi = mid
    if ((lo < len(a)) and (a[lo] == target)):
        return lo
    return (-1)

