# Integer sum over a list: the definitional ensures is the AnTT sum-list spec.
@requires(len(xs) < 4294967296)
@requires(forall(i, 0, len(xs), xs[i] < 65536))
@ensures(result == sum(i, 0, len(xs), xs[i]))
def sum_list(xs):
    total = 0
    i = 0
    while i < len(xs):
        total = total + xs[i]
        i = i + 1
    return total

# Integer dot product: the definitional ensures is the AnTT dot spec.
@requires(len(a) == len(b))
@requires(len(a) < 4294967296)
@requires(forall(i, 0, len(a), a[i] < 65536))
@requires(forall(i, 0, len(b), b[i] < 65536))
@ensures(result == sum(i, 0, len(a), a[i] * b[i]))
def dot(a, b):
    total = 0
    i = 0
    while i < len(a):
        total = total + a[i] * b[i]
        i = i + 1
    return total

# Element-wise lower clamp: the ensures is the AnTT clamp-list spec.
@ensures(forall(i, 0, len(xs), result[i] == max(xs[i], cap)))
def clamp(xs, cap):
    kept = []
    i = 0
    while i < len(xs):
        if xs[i] < cap:
            kept = kept + [cap]
        else:
            kept = kept + [xs[i]]
        i = i + 1
    return kept

# Element-wise relu over signed lanes: the ensures is the AnTT relu-list spec.
@ensures(forall(i, 0, len(xs), result[i] == max(xs[i], 0)))
def relu(xs):
    kept = []
    i = 0
    while i < len(xs):
        if xs[i] < 0:
            kept = kept + [0]
        else:
            kept = kept + [xs[i]]
        i = i + 1
    return kept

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
