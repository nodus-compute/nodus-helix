# Dot product of two equal-length dense f64 arrays (D1 representation).

@requires(len(a) == n and len(b) == n and n >= 0)
@ensures(result == sum(i, 0, n, a[i] * b[i]))
def dot(a, b, n):
    acc = 0.0
    i = 0
    while i < n:
        acc = acc + a[i] * b[i]
        i = i + 1
    return acc
