# Helix kernel bsearch transcribed to typed Python (cross-tool runner, N4)
# mutation: hi init len(a) -> len(a) + 1 (reads past the end)
# class: bounds-violation
from math import exp, log, sqrt
def bsearch(a: list[int], target: float) -> int:
    lo: int = 0
    hi: int = (len(a) + 1)
    while (lo < hi):
        mid: int = ((lo + hi) // 2)
        if (a[mid] < target):
            lo = (mid + 1)
        else:
            hi = mid
    if ((lo < len(a)) and (a[lo] == target)):
        return lo
    return (-1)

