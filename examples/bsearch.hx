# Binary search over a sorted list, with the sortedness precondition stated
# as a contract (the callee cannot check it cheaply; the caller must know).
# ensures #1: a miss (-1) is only allowed when the target really is absent.
# ensures #2: a hit is in bounds and really points at the target.

@requires(forall(i, 0, len(a) - 1, a[i] <= a[i + 1]))
@ensures(result == -1 implies forall(i, 0, len(a), a[i] != target))
@ensures(result >= 0 implies (result < len(a) and a[result] == target))
def bsearch(a, target):
    lo = 0
    hi = len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(a) and a[lo] == target:
        return lo
    return -1

a = [2.0, 5.0, 8.0, 12.0, 16.0, 23.0]
print(bsearch(a, 23.0))   # 5 — the last element
print(bsearch(a, 7.0))    # -1 — absent, between elements
print(bsearch(a, 2.0))    # 0 — the first element (wrong-init sentinel)
print(bsearch(a, 16.0))   # 4 — mid-list (off-by-one sentinel)
print(bsearch(a, 30.0))   # -1 — absent, above every element (bounds sentinel)
