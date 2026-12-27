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
