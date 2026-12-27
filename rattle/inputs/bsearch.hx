# Binary search: adjacent-pair sortedness as the requires; hit/miss ensures.
@requires(forall(i, 0, len(xs) - 1, xs[i] <= xs[i + 1]))
@ensures(result >= 0 implies (result < len(xs) and xs[result] == key))
@ensures(result == -1 implies forall(i, 0, len(xs), xs[i] != key))
def bsearch(xs, key):
    lo = 0
    hi = len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < key:
            lo = mid + 1
        elif xs[mid] > key:
            hi = mid
        else:
            return mid
    return -1
