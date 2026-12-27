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
