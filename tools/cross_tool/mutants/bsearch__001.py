# Helix kernel bsearch transcribed to typed Python (cross-tool runner, N4)
# mutation: lo = mid + 1 -> mid + 2 (off-by-one stride)
# class: off-by-one
from math import exp, log, sqrt
def bsearch(a: list[int], target: float) -> int:
    lo: int = 0
    hi: int = len(a)
    while (lo < hi):
        mid: int = ((lo + hi) // 2)
        if (a[mid] < target):
            lo = (mid + 2)
        else:
            hi = mid
    if ((lo < len(a)) and (a[lo] == target)):
        return lo
    return (-1)

